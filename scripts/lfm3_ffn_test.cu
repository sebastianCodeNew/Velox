// Gate for the LFM3 dense FFN layer (slice 5).
//
// Runs gate/up/down for one layer and compares against a double-precision CPU
// reference. Exercises both down types: Q4_K (layer 0) and Q6_K (layer 2).
//
// Build: powershell -ExecutionPolicy Bypass -File scripts\build_ffn_test.ps1
// Run:   scripts\test_ffn.exe weights\lfm3_q4_k_m.gguf [layer] [iters]

#include "../src/runners/velox_lfm3_layout.h"
#include "../src/runners/velox_lfm3_gemv.cuh"
#include "../src/runners/velox_lfm3_gemv_q6k.cuh"
#include "../src/runners/velox_lfm3_swiglu.cuh"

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
        else { uint32_t e = 0, m = mant; while ((m & 0x400) == 0) { m <<= 1; ++e; } bits = sign | ((127 - 15 - e + 1) << 23) | ((m & 0x3FF) << 13); }
    } else if (exp == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((exp + 112) << 23) | (mant << 13);
    float f; memcpy(&f, &bits, 4); return f;
}

static double cpu_q4k(const uint8_t* row, int bpr, int k) {
    const uint8_t* blk = row + (size_t)(k / 256) * 144;
    const int kk = k % 256;
    const float d = half_to_float((uint16_t)(blk[0] | (blk[1] << 8)));
    const float dmin = half_to_float((uint16_t)(blk[2] | (blk[3] << 8)));
    const int h = kk / 32, g = h / 2, l = kk % 32;
    uint8_t sc = 0, mn = 0;
    velox_lfm3_q4k_scale_min(h, blk + 4, &sc, &mn);
    const uint8_t byte = blk[16 + g * 32 + l];
    const int q = (h & 1) ? (byte >> 4) : (byte & 0x0F);
    return (d * (double)sc) * q - (dmin * (double)mn);
}

static double cpu_q6k(const uint8_t* row, int k) {
    const uint8_t* b = row + (size_t)(k / 256) * 210;
    const int kk = k % 256;
    const float dv = half_to_float((uint16_t)(b[208] | (b[209] << 8)));
    const int h = kk >> 4, d = kk & 15;
    const int n = h >> 3, rem = h & 7, is = rem & 1, which = rem >> 1;
    const int l = is * 16 + d;
    const uint8_t qlb = b[n * 64 + l + ((which & 1) ? 32 : 0)];
    const uint8_t qhb = b[128 + n * 32 + l];
    const int q = ((qlb >> ((which >> 1) ? 4 : 0)) & 0x0F) | (((qhb >> (which * 2)) & 3) << 4);
    const int8_t sc = (int8_t)b[192 + h];
    return dv * (double)sc * (double)(q - 32);
}

static void split_q4k(const uint8_t* data, int rows, int bpr, std::vector<uint8_t>& w, std::vector<uint8_t>& p) {
    const size_t blocks = (size_t)rows * bpr;
    w.resize(blocks * 128); p.resize(blocks * 20);
    for (size_t b = 0; b < blocks; ++b)
        velox_lfm3_q4k_split_block(data + b * 144, w.data() + b * 128, p.data() + b * 20);
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <model.gguf> [layer] [iters]\n", argv[0]); return 2; }
    const int layer = (argc > 2) ? atoi(argv[2]) : 0;
    const int iters = (argc > 3) ? atoi(argv[3]) : 100;

    Win32GgufMap map;
    if (!win32_gguf_open(argv[1], &map)) { fprintf(stderr, "open failed\n"); return 2; }
    uint8_t sliding[VELOX_LFM3_MAX_LAYERS]; memset(sliding, 0, sizeof(sliding));
    const uint32_t sn = win32_gguf_kv_u8_array(&map, "lfm3.attention.sliding_window_pattern", sliding, VELOX_LFM3_MAX_LAYERS);
    VeloxLfm3Layout layout;
    if (!velox_lfm3_build_layout(&map, sliding, sn, &layout)) { fprintf(stderr, "layout: %s\n", layout.error); return 2; }

    auto get = [&](int role) -> const GgufTensorEntry* {
        const VeloxLfm3Tensor* t = velox_lfm3_role_tensor(&layout, layer, role);
        return t ? win32_gguf_find_tensor(&map, t->name) : nullptr;
    };
    const GgufTensorEntry* gg = get(VELOX_LFM3_ROLE_FFN_GATE);
    const GgufTensorEntry* gu = get(VELOX_LFM3_ROLE_FFN_UP);
    const GgufTensorEntry* gd = get(VELOX_LFM3_ROLE_FFN_DOWN);
    if (!gg || !gu || !gd) { fprintf(stderr, "ffn tensor missing\n"); return 2; }

    const int n_embd = (int)gg->dims[0];
    const int n_ff = (int)gg->dims[1];
    const int bpr = n_embd / 256;
    const int down_bpr = n_ff / 256;
    const bool down_q6k = (gd->type == VELOX_GGML_TYPE_Q6_K);
    printf("layer %d ffn  gate/up %dx%d  down %dx%d (%s)\n",
           layer, n_ff, n_embd, gd->dims[1], n_embd, down_q6k ? "Q6_K" : "Q4_K");

    const uint8_t *gd_data = map.base_ptr + map.tensor_data_start + gg->offset;
    const uint8_t *gu_data = map.base_ptr + map.tensor_data_start + gu->offset;
    const uint8_t *dd_data = map.base_ptr + map.tensor_data_start + gd->offset;

    std::vector<uint8_t> g_w, g_p, u_w, u_p, d_w, d_p;
    split_q4k(gd_data, n_ff, bpr, g_w, g_p);
    split_q4k(gu_data, n_ff, bpr, u_w, u_p);
    std::vector<uint8_t> d_blocks;
    if (down_q6k) {
        d_blocks.resize((size_t)gd->dims[1] * down_bpr * 210);
        memcpy(d_blocks.data(), dd_data, d_blocks.size());
    } else {
        split_q4k(dd_data, (int)gd->dims[1], down_bpr, d_w, d_p);
    }

    std::vector<float> h_cur(n_embd);
    unsigned rng = 0x7654321u;
    auto nextf = [&rng]() { rng = rng * 1664525u + 1013904223u; return ((float)((rng >> 8) & 0xFFFF) / 32768.0f) - 1.0f; };
    for (int i = 0; i < n_embd; ++i) h_cur[i] = 0.5f * nextf();

    // CPU reference.
    std::vector<double> gate(n_ff), up(n_ff);
    for (int r = 0; r < n_ff; ++r) {
        double a = 0, b = 0;
        for (int k = 0; k < n_embd; ++k) {
            a += cpu_q4k(gd_data + (size_t)r * bpr * 144, bpr, k) * h_cur[k];
            b += cpu_q4k(gu_data + (size_t)r * bpr * 144, bpr, k) * h_cur[k];
        }
        gate[r] = a; up[r] = b;
    }
    std::vector<double> h(n_ff);
    for (int r = 0; r < n_ff; ++r) h[r] = (gate[r] / (1.0 + exp(-gate[r]))) * up[r];
    std::vector<double> ref(gd->dims[1]);
    for (int r = 0; r < (int)gd->dims[1]; ++r) {
        double a = 0;
        const uint8_t* row = dd_data + (size_t)r * down_bpr * (down_q6k ? 210 : 144);
        for (int k = 0; k < n_ff; ++k)
            a += (down_q6k ? cpu_q6k(row, k) : cpu_q4k(row, bpr, k)) * h[k];
        ref[r] = a;
    }

    // GPU.
    uint8_t *dgw, *dgp, *duw, *dup, *ddw, *ddp, *ddb;
    float *dcur, *dgate, *dup_, *dh, *dout;
    cudaMalloc(&dgw, g_w.size()); cudaMalloc(&dgp, g_p.size());
    cudaMalloc(&duw, u_w.size()); cudaMalloc(&dup, u_p.size());
    cudaMalloc(&dcur, (size_t)n_embd * sizeof(float));
    cudaMalloc(&dgate, (size_t)n_ff * sizeof(float));
    cudaMalloc(&dup_, (size_t)n_ff * sizeof(float));
    cudaMalloc(&dh, (size_t)n_ff * sizeof(float));
    cudaMalloc(&dout, (size_t)gd->dims[1] * sizeof(float));
    cudaMemcpy(dgw, g_w.data(), g_w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dgp, g_p.data(), g_p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(duw, u_w.data(), u_w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dup, u_p.data(), u_p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dcur, h_cur.data(), (size_t)n_embd * sizeof(float), cudaMemcpyHostToDevice);
    if (down_q6k) {
        cudaMalloc(&ddb, d_blocks.size());
        cudaMemcpy(ddb, d_blocks.data(), d_blocks.size(), cudaMemcpyHostToDevice);
        ddw = ddp = nullptr;
    } else {
        cudaMalloc(&ddw, d_w.size()); cudaMalloc(&ddp, d_p.size());
        cudaMemcpy(ddw, d_w.data(), d_w.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(ddp, d_p.data(), d_p.size(), cudaMemcpyHostToDevice);
        ddb = nullptr;
    }

    auto step = [&]() {
        velox_lfm3_gemv_q4k_kernel<<<(n_ff + 3) / 4, 128>>>(dgw, dgp, dcur, dgate, n_ff, n_embd);
        velox_lfm3_gemv_q4k_kernel<<<(n_ff + 3) / 4, 128>>>(duw, dup, dcur, dup_, n_ff, n_embd);
        velox_lfm3_swiglu_kernel<<<(n_ff + 255) / 256, 256>>>(dgate, dup_, dh, n_ff);
        if (down_q6k)
            velox_lfm3_gemv_q6k_kernel<<<(gd->dims[1] + 3) / 4, 128>>>(ddb, dh, dout, (int)gd->dims[1], n_ff);
        else
            velox_lfm3_gemv_q4k_kernel<<<(gd->dims[1] + 3) / 4, 128>>>(ddw, ddp, dh, dout, (int)gd->dims[1], n_ff);
    };

    step();
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { fprintf(stderr, "kernel: %s\n", cudaGetErrorString(err)); return 2; }
    std::vector<float> hout(gd->dims[1]);
    cudaMemcpy(hout.data(), dout, (size_t)gd->dims[1] * sizeof(float), cudaMemcpyDeviceToHost);
    double mr = 0, ma = 0;
    for (int r = 0; r < (int)gd->dims[1]; ++r) {
        const double diff = fabs((double)hout[r] - ref[r]);
        const double rel = (fabs(ref[r]) > 1e-8) ? diff / fabs(ref[r]) : diff;
        if (rel > mr) mr = rel;
        if (diff > ma) ma = diff;
    }
    const bool ok = mr < 1e-3 || ma < 1e-6;
    printf("  ffn out          max_rel=%.3e max_abs=%.3e  %s\n", mr, ma, ok ? "PASS" : "FAIL");

    for (int i = 0; i < 300; ++i) step();
    cudaDeviceSynchronize();
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventRecord(t0);
    for (int i = 0; i < iters; ++i) step();
    cudaEventRecord(t1); cudaEventSynchronize(t1);
    float ms = 0; cudaEventElapsedTime(&ms, t0, t1); ms /= (float)iters;
    const double bytes = (double)(g_w.size() + g_p.size() + u_w.size() + u_p.size() +
                                  (down_q6k ? d_blocks.size() : d_w.size() + d_p.size()));
    printf("  throughput       %.3f ms  %.1f GB/s  (layer %d)\n", ms, bytes / (ms * 1e6), layer);

    cudaFree(dgw); cudaFree(dgp); cudaFree(duw); cudaFree(dup);
    cudaFree(dcur); cudaFree(dgate); cudaFree(dup_); cudaFree(dh); cudaFree(dout);
    if (down_q6k) cudaFree(ddb); else { cudaFree(ddw); cudaFree(ddp); }
    win32_gguf_close(&map);
    if (!ok) { printf("RESULT: FAIL\n"); return 1; }
    printf("RESULT: PASS\n");
    return 0;
}