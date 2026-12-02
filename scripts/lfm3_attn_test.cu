// Gate for the LFM3 attention layer (slice 4).
//
// Three checks:
//   1. qk_norm_rope - the fused per-head RMSNorm + full 128-dim NEOX RoPE
//                     matches a double-precision CPU reference;
//   2. attention    - with a CPU-built KV cache from the real weights, the
//                     decode step (attention + per-head gate + o_proj) matches;
//   3. sliding      - the same on a sliding layer with N > 256, so the window
//                     bound is exercised.
//
// The KV cache is filled on the CPU from the file's packed Q4_K blocks, so the
// cache contents are real (not synthetic) and independent of the GPU path.
//
// Build: powershell -ExecutionPolicy Bypass -File scripts\build_attn_test.ps1
// Run:   scripts\test_attn.exe weights\lfm3_q4_k_m.gguf [layer] [N]

#include "../src/runners/velox_lfm3_layout.h"
#include "../src/runners/velox_lfm3_gemv.cuh"
#include "../src/runners/velox_lfm3_attn.cuh"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

static float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15) << 31;
    const uint32_t exp  = (h >> 10) & 0x1F;
    const uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            uint32_t e = 0, m = mant;
            while ((m & 0x400) == 0) { m <<= 1; ++e; }
            bits = sign | ((127 - 15 - e + 1) << 23) | ((m & 0x3FF) << 13);
        }
    } else if (exp == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((exp + 112) << 23) | (mant << 13);
    float f; memcpy(&f, &bits, 4); return f;
}

static double cpu_q4k_row(const uint8_t* data, int blocks_per_row, int row, int k) {
    const int b = k / 256;
    const uint8_t* blk = data + ((size_t)row * blocks_per_row + b) * 144;
    const int kk = k % 256;
    const float d    = half_to_float((uint16_t)(blk[0] | (blk[1] << 8)));
    const float dmin = half_to_float((uint16_t)(blk[2] | (blk[3] << 8)));
    const int h = kk / 32, g = h / 2, l = kk % 32;
    uint8_t sc = 0, mn = 0;
    velox_lfm3_q4k_scale_min(h, blk + 4, &sc, &mn);
    const uint8_t byte = blk[16 + g * 32 + l];
    const int q = (h & 1) ? (byte >> 4) : (byte & 0x0F);
    return (d * (double)sc) * (double)q - (dmin * (double)mn);
}

static void split_q4k(const uint8_t* data, int rows, int bpr,
                      std::vector<uint8_t>& w, std::vector<uint8_t>& p) {
    const size_t blocks = (size_t)rows * bpr;
    w.resize(blocks * 128); p.resize(blocks * 20);
    for (size_t b = 0; b < blocks; ++b)
        velox_lfm3_q4k_split_block(data + b * 144, w.data() + b * 128, p.data() + b * 20);
}

struct LayerTensors {
    const uint8_t *q, *k, *v, *gate, *out;
    int q_bpr, k_bpr, v_bpr, gate_bpr, out_bpr;
    int q_rows, k_rows, v_rows, gate_rows, out_rows;
    float q_norm[128], k_norm[128];
};

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <model.gguf> [layer] [N]\n", argv[0]); return 2; }
    const int layer = (argc > 2) ? atoi(argv[2]) : 6;
    const int N = (argc > 3) ? atoi(argv[3]) : 8;
    const int iters = 100;

    Win32GgufMap map;
    if (!win32_gguf_open(argv[1], &map)) { fprintf(stderr, "open failed\n"); return 2; }
    uint8_t sliding[VELOX_LFM3_MAX_LAYERS]; memset(sliding, 0, sizeof(sliding));
    const uint32_t sn = win32_gguf_kv_u8_array(&map, "lfm3.attention.sliding_window_pattern", sliding, VELOX_LFM3_MAX_LAYERS);
    VeloxLfm3Layout layout;
    if (!velox_lfm3_build_layout(&map, sliding, sn, &layout)) { fprintf(stderr, "layout: %s\n", layout.error); return 2; }

    const bool is_conv = layout.layers[layer].kind == VELOX_LFM3_LAYER_CONV;
    const bool is_swa  = layout.layers[layer].kind == VELOX_LFM3_LAYER_SLIDING;
    if (is_conv) { fprintf(stderr, "layer %d is conv\n", layer); return 2; }
    const int window = is_swa ? 256 : 0;

    auto get = [&](int role) -> const GgufTensorEntry* {
        const VeloxLfm3Tensor* t = velox_lfm3_role_tensor(&layout, layer, role);
        return t ? win32_gguf_find_tensor(&map, t->name) : nullptr;
    };
    const GgufTensorEntry* gq = get(VELOX_LFM3_ROLE_ATTN_Q);
    const GgufTensorEntry* gk = get(VELOX_LFM3_ROLE_ATTN_K);
    const GgufTensorEntry* gv = get(VELOX_LFM3_ROLE_ATTN_V);
    const GgufTensorEntry* gg = get(VELOX_LFM3_ROLE_ATTN_GATE);
    const GgufTensorEntry* go = get(VELOX_LFM3_ROLE_ATTN_OUTPUT);
    const GgufTensorEntry* gqn = get(VELOX_LFM3_ROLE_ATTN_Q_NORM);
    const GgufTensorEntry* gkn = get(VELOX_LFM3_ROLE_ATTN_K_NORM);
    if (!gq || !gk || !gv || !gg || !go || !gqn || !gkn) { fprintf(stderr, "tensor missing\n"); return 2; }
    if (gv->type != VELOX_GGML_TYPE_Q4_K) { fprintf(stderr, "attn_v is type %u (Q6_K not implemented yet)\n", gv->type); return 2; }

    const int n_embd = 2048, n_head = 16, n_kv = 4, head_dim = 128;
    LayerTensors T;
    T.q = map.base_ptr + map.tensor_data_start + gq->offset; T.q_rows = gq->dims[1]; T.q_bpr = n_embd / 256;
    T.k = map.base_ptr + map.tensor_data_start + gk->offset; T.k_rows = gk->dims[1]; T.k_bpr = n_embd / 256;
    T.v = map.base_ptr + map.tensor_data_start + gv->offset; T.v_rows = gv->dims[1]; T.v_bpr = n_embd / 256;
    T.gate = map.base_ptr + map.tensor_data_start + gg->offset; T.gate_rows = gg->dims[1]; T.gate_bpr = n_embd / 256;
    T.out = map.base_ptr + map.tensor_data_start + go->offset; T.out_rows = go->dims[1]; T.out_bpr = n_embd / 256;
    memcpy(T.q_norm, map.base_ptr + map.tensor_data_start + gqn->offset, 128 * sizeof(float));
    memcpy(T.k_norm, map.base_ptr + map.tensor_data_start + gkn->offset, 128 * sizeof(float));

    const float* rope_freqs = (const float*)(map.base_ptr + map.tensor_data_start +
        velox_lfm3_global_tensor(&layout, VELOX_LFM3_ROLE_ROPE_FREQS)->offset);
    const double freq_base = is_swa ? 1e4 : 1e6;
    const float eps = 1e-5f;
    const float scale = 1.0f / sqrtf((float)head_dim);

    printf("layer %d (%s)  N=%d  window=%d\n", layer, is_swa ? "sliding" : "full", N, window);

    // Split Q4_K tensors.
    std::vector<uint8_t> qw, qp, kw, kp, vw, vp, gw, gp, ow, op;
    split_q4k(T.q, T.q_rows, T.q_bpr, qw, qp);
    split_q4k(T.k, T.k_rows, T.k_bpr, kw, kp);
    split_q4k(T.v, T.v_rows, T.v_bpr, vw, vp);
    split_q4k(T.gate, T.gate_rows, T.gate_bpr, gw, gp);
    split_q4k(T.out, T.out_rows, T.out_bpr, ow, op);

    // Deterministic embeddings for N prefill tokens + 1 query.
    std::vector<std::vector<float>> emb(N + 1, std::vector<float>(n_embd));
    unsigned rng = 0x1234567u;
    auto nextf = [&rng]() { rng = rng * 1664525u + 1013904223u; return ((float)((rng >> 8) & 0xFFFF) / 32768.0f) - 1.0f; };
    for (int t = 0; t <= N; ++t) for (int i = 0; i < n_embd; ++i) emb[t][i] = 0.5f * nextf();

    // CPU helpers.
    auto cpu_matvec = [&](const uint8_t* d, int rows, int bpr, const std::vector<float>& x) {
        std::vector<double> y(rows);
        for (int r = 0; r < rows; ++r) {
            double a = 0.0;
            for (int k = 0; k < n_embd; ++k) a += cpu_q4k_row(d, bpr, r, k) * (double)x[k];
            y[r] = a;
        }
        return y;
    };
    auto cpu_norm_rope = [&](std::vector<double>& v, int pos) {
        double ss = 0.0;
        for (int i = 0; i < head_dim; ++i) ss += v[i] * v[i];
        const double rms = sqrt(ss / head_dim + eps);
        for (int i = 0; i < head_dim; ++i) v[i] = v[i] / rms * (double)T.q_norm[i];
        for (int i = 0; i < head_dim / 2; ++i) {
            const double ff = is_swa ? 1.0 : (double)rope_freqs[i];
            const double th = (double)pos * pow(freq_base, -2.0 * i / head_dim) / ff;
            const double c = cos(th), s = sin(th);
            const double x0 = v[i], x1 = v[i + head_dim / 2];
            v[i] = x0 * c - x1 * s;
            v[i + head_dim / 2] = x0 * s + x1 * c;
        }
    };

    // Build the CPU KV cache from real weights.
    const int max_seq = N + 1;
    std::vector<double> Kc((size_t)n_kv * max_seq * head_dim), Vc((size_t)n_kv * max_seq * head_dim);
    std::vector<std::vector<double>> qcpu(N + 1, std::vector<double>(n_head * head_dim));
    std::vector<std::vector<double>> qraw(N + 1, std::vector<double>(n_head * head_dim));
    for (int t = 0; t <= N; ++t) {
        std::vector<double> q = cpu_matvec(T.q, T.q_rows, T.q_bpr, emb[t]);
        std::vector<double> k = cpu_matvec(T.k, T.k_rows, T.k_bpr, emb[t]);
        std::vector<double> v = cpu_matvec(T.v, T.v_rows, T.v_bpr, emb[t]);
        for (int h = 0; h < n_head; ++h) {
            std::vector<double> qh(q.begin() + h * head_dim, q.begin() + (h + 1) * head_dim);
            for (int d = 0; d < head_dim; ++d) qraw[t][h * head_dim + d] = qh[d];
            cpu_norm_rope(qh, t);
            for (int d = 0; d < head_dim; ++d) qcpu[t][h * head_dim + d] = qh[d];
        }
        for (int h = 0; h < n_kv; ++h) {
            std::vector<double> kh(k.begin() + h * head_dim, k.begin() + (h + 1) * head_dim);
            double ss = 0.0; for (int i = 0; i < head_dim; ++i) ss += kh[i] * kh[i];
            const double rms = sqrt(ss / head_dim + eps);
            for (int i = 0; i < head_dim; ++i) kh[i] = kh[i] / rms * (double)T.k_norm[i];
            for (int i = 0; i < head_dim / 2; ++i) {
                const double ff = is_swa ? 1.0 : (double)rope_freqs[i];
                const double th = (double)t * pow(freq_base, -2.0 * i / head_dim) / ff;
                const double c = cos(th), s = sin(th);
                const double x0 = kh[i], x1 = kh[i + head_dim / 2];
                kh[i] = x0 * c - x1 * s; kh[i + head_dim / 2] = x0 * s + x1 * c;
            }
            for (int d = 0; d < head_dim; ++d) Kc[((size_t)h * max_seq + t) * head_dim + d] = kh[d];
        }
        for (int h = 0; h < n_kv; ++h)
            for (int d = 0; d < head_dim; ++d)
                Vc[((size_t)h * max_seq + t) * head_dim + d] = v[h * head_dim + d];
    }

    int failures = 0;

    // --- 1. qk_norm_rope kernel vs CPU ------------------------------------
    {
        std::vector<float> hq((size_t)n_head * head_dim), hk((size_t)n_kv * head_dim);
        for (int i = 0; i < n_head * head_dim; ++i) hq[i] = (float)qraw[N][i];
        // random k for the kernel check
        for (int i = 0; i < n_kv * head_dim; ++i) hk[i] = 0.5f * nextf();
        std::vector<double> kref((size_t)n_kv * head_dim);
        for (int h = 0; h < n_kv; ++h) {
            std::vector<double> kh(hk.begin() + h * head_dim, hk.begin() + (h + 1) * head_dim);
            double ss = 0.0; for (int i = 0; i < head_dim; ++i) ss += kh[i] * kh[i];
            const double rms = sqrt(ss / head_dim + eps);
            for (int i = 0; i < head_dim; ++i) kh[i] = kh[i] / rms * (double)T.k_norm[i];
            for (int i = 0; i < head_dim / 2; ++i) {
                const double ff = is_swa ? 1.0 : (double)rope_freqs[i];
                const double th = (double)N * pow(freq_base, -2.0 * i / head_dim) / ff;
                const double c = cos(th), s = sin(th);
                const double x0 = kh[i], x1 = kh[i + head_dim / 2];
                kh[i] = x0 * c - x1 * s; kh[i + head_dim / 2] = x0 * s + x1 * c;
            }
            for (int d = 0; d < head_dim; ++d) kref[h * head_dim + d] = kh[d];
        }

        float *dq, *dk, *dqn, *dkn, *dcos, *dsin;
        cudaMalloc(&dq, hq.size() * sizeof(float)); cudaMalloc(&dk, hk.size() * sizeof(float));
        cudaMalloc(&dqn, 128 * sizeof(float)); cudaMalloc(&dkn, 128 * sizeof(float));
        cudaMalloc(&dcos, 64 * sizeof(float)); cudaMalloc(&dsin, 64 * sizeof(float));
        cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dqn, T.q_norm, 128 * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dkn, T.k_norm, 128 * sizeof(float), cudaMemcpyHostToDevice);
        std::vector<float> cs(64), sn2(64);
        for (int i = 0; i < 64; ++i) {
            const double ff = is_swa ? 1.0 : (double)rope_freqs[i];
            const double th = (double)N * pow(freq_base, -2.0 * i / head_dim) / ff;
            cs[i] = (float)cos(th); sn2[i] = (float)sin(th);
        }
        cudaMemcpy(dcos, cs.data(), 64 * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dsin, sn2.data(), 64 * sizeof(float), cudaMemcpyHostToDevice);

        velox_lfm3_qk_norm_rope_kernel<<<n_head + n_kv, 128>>>(dq, dk, dqn, dkn, dcos, dsin, n_head, n_kv, head_dim, eps);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) { fprintf(stderr, "qk kernel: %s\n", cudaGetErrorString(err)); return 2; }
        std::vector<float> hq2(hq.size()), hk2(hk.size());
        cudaMemcpy(hq2.data(), dq, hq.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(hk2.data(), dk, hk.size() * sizeof(float), cudaMemcpyDeviceToHost);
        double mq = 0, mk = 0;
        for (int i = 0; i < n_head * head_dim; ++i) mq = fmax(mq, fabs((double)hq2[i] - qcpu[N][i]));
        for (int i = 0; i < n_kv * head_dim; ++i) mk = fmax(mk, fabs((double)hk2[i] - kref[i]));
        const bool ok = mq < 1e-5 && mk < 1e-5;
        printf("  qk_norm_rope     max_abs q=%.3e k=%.3e  %s\n", mq, mk, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
        cudaFree(dq); cudaFree(dk); cudaFree(dqn); cudaFree(dkn); cudaFree(dcos); cudaFree(dsin);
    }

    // --- 2/3. full decode step vs CPU -------------------------------------
    {
        const int pos = N;
        const int lo = (window > 0 && pos - window + 1 > 0) ? pos - window + 1 : 0;
        const int npos = pos - lo + 1;

        // CPU attention + gate + o_proj.
        std::vector<double> attn((size_t)n_head * head_dim);
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / (n_head / n_kv);
            std::vector<double> sc(npos);
            double mx = -1e300;
            for (int idx = 0; idx < npos; ++idx) {
                double a = 0.0;
                for (int d = 0; d < head_dim; ++d)
                    a += qcpu[pos][h * head_dim + d] * Kc[((size_t)kvh * max_seq + lo + idx) * head_dim + d];
                sc[idx] = a * scale; mx = fmax(mx, sc[idx]);
            }
            double sum = 0.0;
            for (int idx = 0; idx < npos; ++idx) { sc[idx] = exp(sc[idx] - mx); sum += sc[idx]; }
            for (int idx = 0; idx < npos; ++idx) sc[idx] /= sum;
            for (int d = 0; d < head_dim; ++d) {
                double o = 0.0;
                for (int idx = 0; idx < npos; ++idx)
                    o += sc[idx] * Vc[((size_t)kvh * max_seq + lo + idx) * head_dim + d];
                attn[h * head_dim + d] = o;
            }
        }
        std::vector<double> gate = cpu_matvec(T.gate, T.gate_rows, T.gate_bpr, emb[pos]);
        for (int h = 0; h < n_head; ++h) {
            const double g = 1.0 / (1.0 + exp(-gate[h]));
            for (int d = 0; d < head_dim; ++d) attn[h * head_dim + d] *= g;
        }
        const std::vector<double> ref = cpu_matvec(T.out, T.out_rows, T.out_bpr,
            [&]{ std::vector<float> a(attn.begin(), attn.end()); return a; }());

        // GPU: upload cache, run qkv GEMV for the query, qk_norm_rope, write k/v,
        // attention, gate, o_proj.
        int maxs = max_seq;
        float *dK, *dV, *dq, *dk, *dv, *dattn, *dgate, *dcur, *dout, *dqn, *dkn, *dcos, *dsin;
        cudaMalloc(&dK, Kc.size() * sizeof(float)); cudaMalloc(&dV, Vc.size() * sizeof(float));
        cudaMalloc(&dq, (size_t)n_head * head_dim * sizeof(float));
        cudaMalloc(&dk, (size_t)n_kv * head_dim * sizeof(float));
        cudaMalloc(&dv, (size_t)n_kv * head_dim * sizeof(float));
        cudaMalloc(&dattn, (size_t)n_head * head_dim * sizeof(float));
        cudaMalloc(&dgate, (size_t)n_head * sizeof(float));
        cudaMalloc(&dcur, (size_t)n_embd * sizeof(float));
        cudaMalloc(&dout, (size_t)n_embd * sizeof(float));
        cudaMalloc(&dqn, 128 * sizeof(float)); cudaMalloc(&dkn, 128 * sizeof(float));
        cudaMalloc(&dcos, 64 * sizeof(float)); cudaMalloc(&dsin, 64 * sizeof(float));
        std::vector<float> hKc(Kc.begin(), Kc.end()), hVc(Vc.begin(), Vc.end());
        cudaMemcpy(dK, hKc.data(), Kc.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dV, hVc.data(), Vc.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dcur, emb[pos].data(), (size_t)n_embd * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dqn, T.q_norm, 128 * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dkn, T.k_norm, 128 * sizeof(float), cudaMemcpyHostToDevice);
        std::vector<float> cs(64), sn2(64);
        for (int i = 0; i < 64; ++i) {
            const double ff = is_swa ? 1.0 : (double)rope_freqs[i];
            const double th = (double)pos * pow(freq_base, -2.0 * i / head_dim) / ff;
            cs[i] = (float)cos(th); sn2[i] = (float)sin(th);
        }
        cudaMemcpy(dcos, cs.data(), 64 * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dsin, sn2.data(), 64 * sizeof(float), cudaMemcpyHostToDevice);

        // q, k, v GEMVs
        uint8_t *dqw, *dqp, *dkw, *dkp, *dvw, *dvp, *dgw, *dgp, *dow, *dop;
        cudaMalloc(&dqw, qw.size()); cudaMalloc(&dqp, qp.size());
        cudaMalloc(&dkw, kw.size()); cudaMalloc(&dkp, kp.size());
        cudaMalloc(&dvw, vw.size()); cudaMalloc(&dvp, vp.size());
        cudaMalloc(&dgw, gw.size()); cudaMalloc(&dgp, gp.size());
        cudaMalloc(&dow, ow.size()); cudaMalloc(&dop, op.size());
        cudaMemcpy(dqw, qw.data(), qw.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dqp, qp.data(), qp.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dkw, kw.data(), kw.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dkp, kp.data(), kp.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dvw, vw.data(), vw.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dvp, vp.data(), vp.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dgw, gw.data(), gw.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dgp, gp.data(), gp.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dow, ow.data(), ow.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dop, op.data(), op.size(), cudaMemcpyHostToDevice);
        auto step = [&]() {
            velox_lfm3_gemv_q4k_kernel<<<(T.q_rows + 3) / 4, 128>>>(dqw, dqp, dcur, dq, T.q_rows, n_embd);
            velox_lfm3_gemv_q4k_kernel<<<(T.k_rows + 3) / 4, 128>>>(dkw, dkp, dcur, dk, T.k_rows, n_embd);
            velox_lfm3_gemv_q4k_kernel<<<(T.v_rows + 3) / 4, 128>>>(dvw, dvp, dcur, dv, T.v_rows, n_embd);
            velox_lfm3_qk_norm_rope_kernel<<<n_head + n_kv, 128>>>(dq, dk, dqn, dkn, dcos, dsin, n_head, n_kv, head_dim, eps);
            for (int h = 0; h < n_kv; ++h) {
                cudaMemcpy(dK + ((size_t)h * maxs + pos) * head_dim,
                           dk + (size_t)h * head_dim,
                           (size_t)head_dim * sizeof(float), cudaMemcpyDeviceToDevice);
                cudaMemcpy(dV + ((size_t)h * maxs + pos) * head_dim,
                           dv + (size_t)h * head_dim,
                           (size_t)head_dim * sizeof(float), cudaMemcpyDeviceToDevice);
            }
            velox_lfm3_attn_kernel<<<n_head, 128, npos * sizeof(float)>>>(dq, dK, dV, dattn, n_head, n_kv, head_dim, maxs, lo, npos, scale);
            velox_lfm3_gemv_q4k_kernel<<<(T.gate_rows + 3) / 4, 128>>>(dgw, dgp, dcur, dgate, T.gate_rows, n_embd);
            velox_lfm3_attn_gate_kernel<<<n_head, 128>>>(dattn, dgate, n_head, head_dim);
            velox_lfm3_gemv_q4k_kernel<<<(T.out_rows + 3) / 4, 128>>>(dow, dop, dattn, dout, T.out_rows, n_embd);
        };
        step();
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) { fprintf(stderr, "attn: %s\n", cudaGetErrorString(err)); return 2; }
        std::vector<float> hout(n_embd);
        cudaMemcpy(hout.data(), dout, (size_t)n_embd * sizeof(float), cudaMemcpyDeviceToHost);
        double max_rel = 0, max_abs = 0;
        for (int r = 0; r < n_embd; ++r) {
            const double diff = fabs((double)hout[r] - ref[r]);
            const double rel = (fabs(ref[r]) > 1e-8) ? diff / fabs(ref[r]) : diff;
            max_rel = fmax(max_rel, rel); max_abs = fmax(max_abs, diff);
        }
        const bool ok = max_rel < 1e-3 || max_abs < 1e-6;
        printf("  %-16s max_rel=%.3e max_abs=%.3e  %s\n", is_swa ? "sliding window" : "full window",
               max_rel, max_abs, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;

        // Throughput of the whole layer step.
        for (int i = 0; i < 300; ++i) step();
        cudaDeviceSynchronize();
        cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
        cudaEventRecord(t0);
        for (int i = 0; i < iters; ++i) step();
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms = 0.0f; cudaEventElapsedTime(&ms, t0, t1); ms /= (float)iters;
        const double bytes = (double)(qw.size() + qp.size() + kw.size() + kp.size() +
                                      vw.size() + vp.size() + gw.size() + gp.size() +
                                      ow.size() + op.size());
        printf("  throughput       %.3f ms  %.1f GB/s  (layer %d, %s)\n",
               ms, bytes / (ms * 1e6), layer, is_swa ? "sliding" : "full");
        cudaEventDestroy(t0); cudaEventDestroy(t1);

        cudaFree(dK); cudaFree(dV); cudaFree(dq); cudaFree(dk); cudaFree(dv);
        cudaFree(dattn); cudaFree(dgate); cudaFree(dcur); cudaFree(dout);
        cudaFree(dqn); cudaFree(dkn); cudaFree(dcos); cudaFree(dsin);
        cudaFree(dqw); cudaFree(dqp); cudaFree(dkw); cudaFree(dkp);
        cudaFree(dvw); cudaFree(dvp); cudaFree(dgw); cudaFree(dgp);
        cudaFree(dow); cudaFree(dop);
    }

    win32_gguf_close(&map);
    if (failures) { printf("RESULT: FAIL (%d)\n", failures); return 1; }
    printf("RESULT: PASS\n");
    return 0;
}