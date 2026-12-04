// Gate for the batched Q4_K GEMM: N=4 batched output must match 4 sequential
// GEMV calls (same weights, same Q8_1 activations) to < 1e-5.
//
// Build: powershell -ExecutionPolicy Bypass -File scripts\build_q8_check.ps1
// Run:   scripts\q8_check.exe weights\lfm3_q4_k_m.gguf
#include "../src/runners/velox_lfm3_layout.h"
#include "../src/runners/velox_lfm3_q8_1.cuh"
#include "../src/runners/velox_lfm3_gemv.cuh"
#include "../src/runners/velox_lfm3_gemv_q6k.cuh"
#include "../src/runners/velox_lfm3_attn.cuh"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

static float cos_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.size(); ++i) { ab += (double)a[i]*b[i]; aa += (double)a[i]*a[i]; bb += (double)b[i]*b[i]; }
    return (float)(ab / (sqrt(aa) * sqrt(bb)));
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]); return 2; }
    Win32GgufMap map;
    if (!win32_gguf_open(argv[1], &map)) { fprintf(stderr, "open failed\n"); return 2; }

    const GgufTensorEntry* te = win32_gguf_find_tensor(&map, "blk.0.ffn_gate.weight");
    if (!te) { fprintf(stderr, "ffn_gate-0 missing\n"); return 2; }
    const int cols = (int)te->dims[0], rows = (int)te->dims[1];
    const int nb = cols / 256;

    std::vector<uint8_t> hw((size_t)rows * nb * 128), hp((size_t)rows * nb * 20);
    const uint8_t* src = map.base_ptr + map.tensor_data_start + te->offset;
    for (int j = 0; j < rows; ++j)
        for (int b = 0; b < nb; ++b)
            velox_lfm3_q4k_split_block(src + ((size_t)j * nb + b) * 144,
                                       hw.data() + ((size_t)j * nb + b) * 128,
                                       hp.data() + ((size_t)j * nb + b) * 20);
    uint8_t *dw = nullptr, *dp = nullptr;
    float* dy = nullptr;
    cudaMalloc(&dw, hw.size()); cudaMalloc(&dp, hp.size());
    cudaMalloc(&dy, (size_t)rows * sizeof(float));
    cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dp, hp.data(), hp.size(), cudaMemcpyHostToDevice);

    const int N = 4;
    std::vector<float> hx((size_t)N * cols);
    for (int i = 0; i < N * cols; ++i)
        hx[i] = 0.7f * sinf(0.017f * (float)i) + 0.3f * cosf(0.031f * (float)i);

    float* dx = nullptr;
    int8_t *dxq = nullptr, *dxq_batch = nullptr;
    __half *dxd = nullptr, *dxd_batch = nullptr;
    float* dy_batch = nullptr;
    cudaMalloc(&dx, (size_t)N * cols * sizeof(float));
    cudaMalloc(&dxq, cols); cudaMalloc(&dxd, (cols / 32) * sizeof(__half));
    cudaMalloc(&dxq_batch, (size_t)N * cols);
    cudaMalloc(&dxd_batch, (size_t)N * (cols / 32) * sizeof(__half));
    cudaMalloc(&dy_batch, (size_t)N * rows * sizeof(float));
    cudaMemcpy(dx, hx.data(), (size_t)N * cols * sizeof(float), cudaMemcpyHostToDevice);

    const int qb = (cols / 32 + 7) / 8;
    velox_lfm3_quantize_q8_1_batch_kernel<<<qb, 256>>>(dx, dxq_batch, dxd_batch, cols, N);
    velox_lfm3_gemm_q4k_kernel<<<(rows + 3) / 4, 128>>>(dw, dp, dxq_batch, dxd_batch, dy_batch, rows, cols, N);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { printf("batched error: %s\n", cudaGetErrorString(err)); return 2; }

    std::vector<float> got((size_t)N * rows);
    cudaMemcpy(got.data(), dy_batch, (size_t)N * rows * sizeof(float), cudaMemcpyDeviceToHost);

    // Sequential GEMV reference.
    std::vector<float> ref((size_t)N * rows);
    for (int t = 0; t < N; ++t) {
        cudaMemcpy(dx, hx.data() + (size_t)t * cols, (size_t)cols * sizeof(float), cudaMemcpyHostToDevice);
        velox_lfm3_quantize_q8_1_kernel<<<qb, 256>>>(dx, dxq, dxd, cols);
        velox_lfm3_gemv_q4k_kernel<<<(rows + 3) / 4, 128>>>(dw, dp, dxq, dxd, dy, rows, cols);
        cudaDeviceSynchronize();
        cudaMemcpy(ref.data() + (size_t)t * rows, dy, (size_t)rows * sizeof(float), cudaMemcpyDeviceToHost);
    }

    double mx = 0;
    for (int t = 0; t < N; ++t) {
        std::vector<float> g(got.begin() + (size_t)t * rows, got.begin() + (size_t)(t + 1) * rows);
        std::vector<float> r(ref.begin() + (size_t)t * rows, ref.begin() + (size_t)(t + 1) * rows);
        printf("  token %d  cos %.9f  max_abs %.3e\n", t, cos_sim(g, r), [&]{ double m=0; for(size_t i=0;i<g.size();++i) m=fmax(m,fabs((double)g[i]-r[i])); return m; }());
        for (size_t i = 0; i < g.size(); ++i) mx = fmax(mx, fabs((double)g[i] - r[i]));
    }
    printf("batched GEMM N=%d vs sequential: max_abs %.3e  %s\n", N, mx, mx < 1e-5 ? "PASS" : "FAIL");

    // --- Q6_K batched vs sequential -----------------------------------
    const GgufTensorEntry* te6 = win32_gguf_find_tensor(&map, "blk.2.attn_v.weight");
    if (te6) {
        const int cols6 = (int)te6->dims[0], rows6 = (int)te6->dims[1];
        const size_t bytes6 = (size_t)rows6 * (cols6 / 256) * 210;
        uint8_t* dblk = nullptr;
        float* dy6 = nullptr;
        cudaMalloc(&dblk, bytes6);
        cudaMalloc(&dy6, (size_t)rows6 * sizeof(float));
        cudaMemcpy(dblk, map.base_ptr + map.tensor_data_start + te6->offset, bytes6, cudaMemcpyHostToDevice);

        std::vector<float> hx6((size_t)N * cols6);
        for (int i = 0; i < N * cols6; ++i)
            hx6[i] = 0.7f * sinf(0.017f * (float)i) + 0.3f * cosf(0.031f * (float)i);
        float* dx6 = nullptr;
        int8_t *dxq6 = nullptr, *dxq6_batch = nullptr;
        __half *dxd6 = nullptr, *dxd6_batch = nullptr;
        float* dy6_batch = nullptr;
        cudaMalloc(&dx6, (size_t)N * cols6 * sizeof(float));
        cudaMalloc(&dxq6, cols6); cudaMalloc(&dxd6, (cols6 / 32) * sizeof(__half));
        cudaMalloc(&dxq6_batch, (size_t)N * cols6);
        cudaMalloc(&dxd6_batch, (size_t)N * (cols6 / 32) * sizeof(__half));
        cudaMalloc(&dy6_batch, (size_t)N * rows6 * sizeof(float));
        cudaMemcpy(dx6, hx6.data(), (size_t)N * cols6 * sizeof(float), cudaMemcpyHostToDevice);

        const int qb6 = (cols6 / 32 + 7) / 8;
        velox_lfm3_quantize_q8_1_batch_kernel<<<qb6, 256>>>(dx6, dxq6_batch, dxd6_batch, cols6, N);
        velox_lfm3_gemm_q6k_kernel<<<(rows6 + 3) / 4, 128>>>(dblk, dxq6_batch, dxd6_batch, dy6_batch, rows6, cols6, N);
        err = cudaDeviceSynchronize();
        if (err != cudaSuccess) { printf("batched q6k error: %s\n", cudaGetErrorString(err)); return 2; }
        std::vector<float> got6((size_t)N * rows6);
        cudaMemcpy(got6.data(), dy6_batch, (size_t)N * rows6 * sizeof(float), cudaMemcpyDeviceToHost);

        std::vector<float> ref6((size_t)N * rows6);
        for (int t = 0; t < N; ++t) {
            cudaMemcpy(dx6, hx6.data() + (size_t)t * cols6, (size_t)cols6 * sizeof(float), cudaMemcpyHostToDevice);
            velox_lfm3_quantize_q8_1_kernel<<<qb6, 256>>>(dx6, dxq6, dxd6, cols6);
            velox_lfm3_gemv_q6k_kernel<<<(rows6 + 3) / 4, 128>>>(dblk, dxq6, dxd6, dy6, rows6, cols6);
            cudaDeviceSynchronize();
            cudaMemcpy(ref6.data() + (size_t)t * rows6, dy6, (size_t)rows6 * sizeof(float), cudaMemcpyDeviceToHost);
        }
        double mx6 = 0;
        for (int t = 0; t < N; ++t) {
            std::vector<float> g(got6.begin() + (size_t)t * rows6, got6.begin() + (size_t)(t + 1) * rows6);
            std::vector<float> r(ref6.begin() + (size_t)t * rows6, ref6.begin() + (size_t)(t + 1) * rows6);
            printf("  Q6_K token %d  cos %.9f\n", t, cos_sim(g, r));
            for (size_t i = 0; i < g.size(); ++i) mx6 = fmax(mx6, fabs((double)g[i] - r[i]));
        }
        printf("batched Q6_K GEMM N=%d vs sequential: max_abs %.3e  %s\n", N, mx6, mx6 < 1e-5 ? "PASS" : "FAIL");
        mx = fmax(mx, mx6);
        cudaFree(dblk); cudaFree(dy6); cudaFree(dx6); cudaFree(dxq6); cudaFree(dxd6);
        cudaFree(dxq6_batch); cudaFree(dxd6_batch); cudaFree(dy6_batch);
    }

    cudaFree(dw); cudaFree(dp); cudaFree(dy); cudaFree(dx);
    cudaFree(dxq); cudaFree(dxd); cudaFree(dxq_batch); cudaFree(dxd_batch); cudaFree(dy_batch);

    // --- Batched attention vs sequential --------------------------------
    {
        const int n_head = 16, n_kv = 4, hd = 128, max_seq = 64;
        std::vector<float> hq((size_t)N * n_head * hd);
        std::vector<__half> hk((size_t)n_kv * max_seq * hd), hv((size_t)n_kv * max_seq * hd);
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = 0.1f * sinf(0.03f * (float)i);
        for (size_t i = 0; i < hk.size(); ++i) { hk[i] = __float2half_rn(0.1f * cosf(0.02f*(float)i)); hv[i] = __float2half_rn(0.1f * sinf(0.04f*(float)i)); }
        float *dq = nullptr, *dout = nullptr, *dout_batch = nullptr;
        __half *dK = nullptr, *dV = nullptr;
        cudaMalloc(&dq, hq.size() * sizeof(float));
        cudaMalloc(&dK, hk.size() * sizeof(__half));
        cudaMalloc(&dV, hv.size() * sizeof(__half));
        cudaMalloc(&dout, (size_t)n_head * hd * sizeof(float));
        cudaMalloc(&dout_batch, (size_t)N * n_head * hd * sizeof(float));
        cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dK, hk.data(), hk.size() * sizeof(__half), cudaMemcpyHostToDevice);
        cudaMemcpy(dV, hv.data(), hv.size() * sizeof(__half), cudaMemcpyHostToDevice);
        const float sc = 1.0f / sqrtf((float)hd);
        const int lo = 0;

        velox_lfm3_attn_batch_kernel<<<dim3(n_head, N), 128, (N + 1) * sizeof(float)>>>(
            dq, dK, dV, dout_batch, n_head, n_kv, hd, max_seq, lo, N, sc);
        err = cudaDeviceSynchronize();
        if (err != cudaSuccess) { printf("attn batch error: %s\n", cudaGetErrorString(err)); return 2; }
        std::vector<float> gotb((size_t)N * n_head * hd);
        cudaMemcpy(gotb.data(), dout_batch, gotb.size() * sizeof(float), cudaMemcpyDeviceToHost);

        std::vector<float> refs((size_t)N * n_head * hd);
        for (int t = 0; t < N; ++t) {
            velox_lfm3_attn_kernel<<<n_head, 128, (t + 1) * sizeof(float)>>>(
                dq + (size_t)t * n_head * hd, dK, dV, dout, n_head, n_kv, hd, max_seq, lo, t + 1, sc);
            cudaDeviceSynchronize();
            cudaMemcpy(refs.data() + (size_t)t * n_head * hd, dout, (size_t)n_head * hd * sizeof(float), cudaMemcpyDeviceToHost);
        }
        double mxa = 0;
        for (int t = 0; t < N; ++t) {
            std::vector<float> g(gotb.begin() + (size_t)t * n_head * hd, gotb.begin() + (size_t)(t + 1) * n_head * hd);
            std::vector<float> r(refs.begin() + (size_t)t * n_head * hd, refs.begin() + (size_t)(t + 1) * n_head * hd);
            printf("  attn token %d  cos %.9f\n", t, cos_sim(g, r));
            for (size_t i = 0; i < g.size(); ++i) mxa = fmax(mxa, fabs((double)g[i] - r[i]));
        }
        printf("batched attention N=%d vs sequential: max_abs %.3e  %s\n", N, mxa, mxa < 1e-5 ? "PASS" : "FAIL");
        cudaFree(dq); cudaFree(dK); cudaFree(dV); cudaFree(dout); cudaFree(dout_batch);

        // --- Batched QK-norm+RoPE vs sequential -------------------------
        {
            const int nh = 16, nkv = 4, hd = 128;
            std::vector<float> hq((size_t)N * nh * hd), hk((size_t)N * nkv * hd);
            std::vector<float> hqn(hd), hkn(hd), hcos((size_t)N * hd / 2), hsin((size_t)N * hd / 2);
            for (size_t i = 0; i < hq.size(); ++i) hq[i] = 0.1f * sinf(0.03f * (float)i);
            for (size_t i = 0; i < hk.size(); ++i) hk[i] = 0.1f * cosf(0.02f * (float)i);
            for (int i = 0; i < hd; ++i) { hqn[i] = 1.0f + 0.01f*i; hkn[i] = 1.0f + 0.01f*i; }
            for (int t = 0; t < N; ++t) for (int i = 0; i < hd/2; ++i) { hcos[t*(hd/2)+i] = cosf(0.1f*t*i); hsin[t*(hd/2)+i] = sinf(0.1f*t*i); }
            float *dq = nullptr, *dk = nullptr;
            __half *dK = nullptr;
            cudaMalloc(&dq, hq.size()*sizeof(float)); cudaMalloc(&dk, hk.size()*sizeof(float));
            cudaMalloc(&dK, hk.size()*sizeof(__half));
            cudaMemcpy(dq, hq.data(), hq.size()*sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dk, hk.data(), hk.size()*sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dK, hk.data(), hk.size()*sizeof(__half), cudaMemcpyHostToDevice);
            // weights
            float *dqn = nullptr, *dkn = nullptr, *dcos = nullptr, *dsin = nullptr;
            cudaMalloc(&dqn, hd*sizeof(float)); cudaMalloc(&dkn, hd*sizeof(float));
            cudaMalloc(&dcos, hcos.size()*sizeof(float)); cudaMalloc(&dsin, hsin.size()*sizeof(float));
            cudaMemcpy(dqn, hqn.data(), hd*sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dkn, hkn.data(), hd*sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dcos, hcos.data(), hcos.size()*sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dsin, hsin.data(), hsin.size()*sizeof(float), cudaMemcpyHostToDevice);

            // batched
            velox_lfm3_qk_norm_rope_batch_kernel<<<dim3(nh+nkv, N), 128>>>(
                dq, dk, dqn, dkn, dcos, dsin, nh, nkv, hd, N, 1e-5f);
            cudaDeviceSynchronize();
            std::vector<float> gotq((size_t)N*nh*hd), gotk((size_t)N*nkv*hd);
            cudaMemcpy(gotq.data(), dq, gotq.size()*sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(gotk.data(), dk, gotk.size()*sizeof(float), cudaMemcpyDeviceToHost);

            // sequential
            std::vector<float> refq((size_t)N*nh*hd), refk((size_t)N*nkv*hd);
            for (int t = 0; t < N; ++t) {
                cudaMemcpy(dq, hq.data()+(size_t)t*nh*hd, (size_t)nh*hd*sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(dk, hk.data()+(size_t)t*nkv*hd, (size_t)nkv*hd*sizeof(float), cudaMemcpyHostToDevice);
                velox_lfm3_qk_norm_rope_kernel<<<nh+nkv, 128>>>(
                    dq, dk, dqn, dkn, dcos+(size_t)t*(hd/2), dsin+(size_t)t*(hd/2), nh, nkv, hd, 1e-5f);
                cudaDeviceSynchronize();
                cudaMemcpy(refq.data()+(size_t)t*nh*hd, dq, (size_t)nh*hd*sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(refk.data()+(size_t)t*nkv*hd, dk, (size_t)nkv*hd*sizeof(float), cudaMemcpyDeviceToHost);
            }
            double mxq = 0;
            for (int t = 0; t < N; ++t) {
                std::vector<float> g(gotq.begin()+(size_t)t*nh*hd, gotq.begin()+(size_t)(t+1)*nh*hd);
                std::vector<float> r(refq.begin()+(size_t)t*nh*hd, refq.begin()+(size_t)(t+1)*nh*hd);
                printf("  qkrope token %d  cos %.9f\n", t, cos_sim(g, r));
                for (size_t i = 0; i < g.size(); ++i) mxq = fmax(mxq, fabs((double)g[i]-r[i]));
            }
            printf("batched qk-norm+rope N=%d vs sequential: max_abs %.3e  %s\n", N, mxq, mxq < 1e-5 ? "PASS" : "FAIL");
            cudaFree(dq); cudaFree(dk); cudaFree(dK); cudaFree(dqn); cudaFree(dkn); cudaFree(dcos); cudaFree(dsin);

            // --- Batched KV store vs sequential -------------------------
            {
                const int nkv = 4, hd = 128, ms = 64;
                std::vector<float> hsrc((size_t)N * nkv * hd);
                for (size_t i = 0; i < hsrc.size(); ++i) hsrc[i] = 0.1f * sinf(0.03f * (float)i);
                float* dsrc = nullptr;
                __half *dK = nullptr;
                cudaMalloc(&dsrc, hsrc.size()*sizeof(float));
                cudaMalloc(&dK, (size_t)nkv * ms * hd * sizeof(__half));
                cudaMemset(dK, 0, (size_t)nkv * ms * hd * sizeof(__half));
                cudaMemcpy(dsrc, hsrc.data(), hsrc.size()*sizeof(float), cudaMemcpyHostToDevice);
                const int pos0 = 0;

                velox_lfm3_f32_to_f16_batch_kernel<<<dim3(N, nkv), 128>>>(
                    dsrc, dK, nkv, ms, pos0, hd, N);
                cudaDeviceSynchronize();
                std::vector<__half> gotk((size_t)nkv * ms * hd);
                cudaMemcpy(gotk.data(), dK, gotk.size()*sizeof(__half), cudaMemcpyDeviceToHost);

                cudaMemset(dK, 0, (size_t)nkv * ms * hd * sizeof(__half));
                for (int t = 0; t < N; ++t) {
                    cudaMemcpy(dsrc, hsrc.data()+(size_t)t*nkv*hd, (size_t)nkv*hd*sizeof(float), cudaMemcpyHostToDevice);
                    velox_lfm3_f32_to_f16_kernel<<<nkv, 128>>>(
                        dsrc, dK, nkv, ms, pos0+t, hd);
                    cudaDeviceSynchronize();
                }
                std::vector<__half> refk((size_t)nkv * ms * hd);
                cudaMemcpy(refk.data(), dK, refk.size()*sizeof(__half), cudaMemcpyDeviceToHost);

                double mxk = 0;
                for (size_t i = 0; i < gotk.size(); ++i) {
                    const double a = __half2float(gotk[i]), b = __half2float(refk[i]);
                    mxk = fmax(mxk, fabs(a-b));
                }
                printf("batched kv store N=%d vs sequential: max_abs %.3e  %s\n", N, mxk, mxk < 1e-5 ? "PASS" : "FAIL");
                cudaFree(dsrc); cudaFree(dK);

                // --- Batched gate vs sequential ---------------------------
                {
                    const int nh = 16, hd = 128;
                    std::vector<float> hattn((size_t)N * nh * hd), hgate((size_t)N * nh);
                    for (size_t i = 0; i < hattn.size(); ++i) hattn[i] = 0.1f * sinf(0.03f * (float)i);
                    for (size_t i = 0; i < hgate.size(); ++i) hgate[i] = 0.1f * cosf(0.02f * (float)i);
                    float *dattn = nullptr, *dgate = nullptr;
                    cudaMalloc(&dattn, hattn.size() * sizeof(float));
                    cudaMalloc(&dgate, hgate.size() * sizeof(float));
                    cudaMemcpy(dattn, hattn.data(), hattn.size()*sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(dgate, hgate.data(), hgate.size()*sizeof(float), cudaMemcpyHostToDevice);

                    velox_lfm3_attn_gate_batch_kernel<<<dim3(nh, N), 128>>>(
                        dattn, dgate, nh, hd, N);
                    cudaDeviceSynchronize();
                    std::vector<float> gotb(hattn.size());
                    cudaMemcpy(gotb.data(), dattn, gotb.size()*sizeof(float), cudaMemcpyDeviceToHost);

                    cudaMemcpy(dattn, hattn.data(), hattn.size()*sizeof(float), cudaMemcpyHostToDevice);
                    for (int t = 0; t < N; ++t)
                        velox_lfm3_attn_gate_kernel<<<nh, 128>>>(
                            dattn + (size_t)t*nh*hd, dgate + (size_t)t*nh, nh, hd);
                    cudaDeviceSynchronize();
                    std::vector<float> refb(hattn.size());
                    cudaMemcpy(refb.data(), dattn, refb.size()*sizeof(float), cudaMemcpyDeviceToHost);

                    double mxg = 0;
                    for (size_t i = 0; i < gotb.size(); ++i) mxg = fmax(mxg, fabs((double)gotb[i]-refb[i]));
                    printf("batched gate N=%d vs sequential: max_abs %.3e  %s\n", N, mxg, mxg < 1e-5 ? "PASS" : "FAIL");
                    cudaFree(dattn); cudaFree(dgate);
                }
            }
        }
    }

    win32_gguf_close(&map);
    return mx < 1e-5 ? 0 : 1;
}