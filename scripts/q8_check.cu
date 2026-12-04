// Gate for the batched Q4_K GEMM: N=4 batched output must match 4 sequential
// GEMV calls (same weights, same Q8_1 activations) to < 1e-5.
//
// Build: powershell -ExecutionPolicy Bypass -File scripts\build_q8_check.ps1
// Run:   scripts\q8_check.exe weights\lfm3_q4_k_m.gguf
#include "../src/runners/velox_lfm3_layout.h"
#include "../src/runners/velox_lfm3_q8_1.cuh"
#include "../src/runners/velox_lfm3_gemv.cuh"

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

    cudaFree(dw); cudaFree(dp); cudaFree(dy); cudaFree(dx);
    cudaFree(dxq); cudaFree(dxd); cudaFree(dxq_batch); cudaFree(dxd_batch); cudaFree(dy_batch);
    win32_gguf_close(&map);
    return mx < 1e-5 ? 0 : 1;
}