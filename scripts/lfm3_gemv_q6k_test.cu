// Gate and benchmark for the LFM3 native Q6_K GEMV.
//
//   1. dequant parity - the kernel's per-weight values match a CPU dequant of
//                       the same 210-byte ggml block;
//   2. dot product    - y[j] matches a double-precision CPU dot;
//   3. throughput     - ms and GB/s for the real tensor shape.
//
// Build: powershell -ExecutionPolicy Bypass -File scripts\build_gemv_q6k_test.ps1
// Run:   scripts\test_gemv_q6k.exe weights\lfm3_q4_k_m.gguf [tensor] [iters]

#include "../src/runners/velox_lfm3_layout.h"
#include "../src/runners/velox_lfm3_gemv_q6k.cuh"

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

// Reference weight k of a 210-byte Q6_K block, reading only the packed bytes.
static float cpu_q6k_weight(const uint8_t* b, int k) {
    const float dv = half_to_float((uint16_t)(b[208] | (b[209] << 8)));
    const int h = k >> 4, d = k & 15;
    const int n = h >> 3, rem = h & 7, is = rem & 1, which = rem >> 1;
    const int l = is * 16 + d;
    const uint8_t qlb = b[n * 64 + l + ((which & 1) ? 32 : 0)];
    const uint8_t qhb = b[128 + n * 32 + l];
    const int q = ((qlb >> ((which >> 1) ? 4 : 0)) & 0x0F) | (((qhb >> (which * 2)) & 3) << 4);
    const int8_t sc = (int8_t)b[192 + h];
    return dv * (float)sc * (float)(q - 32);
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <model.gguf> [tensor] [iters]\n", argv[0]); return 2; }
    const char* tensor_name = (argc > 2) ? argv[2] : "blk.0.ffn_down.weight";
    const int iters = (argc > 3) ? atoi(argv[3]) : 100;

    Win32GgufMap map;
    if (!win32_gguf_open(argv[1], &map)) { fprintf(stderr, "open failed\n"); return 2; }
    uint8_t sliding[VELOX_LFM3_MAX_LAYERS]; memset(sliding, 0, sizeof(sliding));
    const uint32_t sn = win32_gguf_kv_u8_array(&map, "lfm3.attention.sliding_window_pattern", sliding, VELOX_LFM3_MAX_LAYERS);
    VeloxLfm3Layout layout;
    if (!velox_lfm3_build_layout(&map, sliding, sn, &layout)) { fprintf(stderr, "layout: %s\n", layout.error); return 2; }

    const GgufTensorEntry* te = win32_gguf_find_tensor(&map, tensor_name);
    if (!te) { fprintf(stderr, "tensor not found: %s\n", tensor_name); return 2; }
    if (te->type != VELOX_GGML_TYPE_Q6_K) { fprintf(stderr, "%s is type %u, not Q6_K\n", tensor_name, te->type); return 2; }

    const int cols = (int)te->dims[0];
    const int rows = (int)te->dims[1];
    const int bpr = cols / 256;
    const size_t blocks = (size_t)rows * bpr;
    const size_t bytes = blocks * 210;

    printf("%s\n", tensor_name);
    printf("  rows=%d cols=%d blocks=%zu  bytes=%.2f MiB\n", rows, cols, blocks, bytes / 1048576.0);

    const uint8_t* data = map.base_ptr + map.tensor_data_start + te->offset;
    std::vector<float> h_x(cols);
    for (int i = 0; i < cols; ++i) h_x[i] = 0.1f * sinf(0.017f * i) + 0.05f * cosf(0.031f * i);

    uint8_t* d_blocks; float *d_x, *d_y, *d_deq;
    cudaMalloc(&d_blocks, bytes);
    cudaMalloc(&d_x, (size_t)cols * sizeof(float));
    cudaMalloc(&d_y, (size_t)rows * sizeof(float));
    cudaMalloc(&d_deq, 256 * sizeof(float));
    cudaMemcpy(d_blocks, data, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), (size_t)cols * sizeof(float), cudaMemcpyHostToDevice);

    int failures = 0;

    // 1. dequant parity
    {
        double ma = 0, mr = 0;
        for (int b = 0; b < 4; ++b) {
            velox_lfm3_dequant_q6k_kernel<<<1, 256>>>(d_blocks, cols, 0, b, d_deq);
            cudaError_t err = cudaDeviceSynchronize();
            if (err != cudaSuccess) { fprintf(stderr, "dequant: %s\n", cudaGetErrorString(err)); return 2; }
            std::vector<float> h(256);
            cudaMemcpy(h.data(), d_deq, 256 * sizeof(float), cudaMemcpyDeviceToHost);
            for (int k = 0; k < 256; ++k) {
                const double ref = cpu_q6k_weight(data + (size_t)b * 210, k);
                const double diff = fabs((double)h[k] - ref);
                const double rel = (fabs(ref) > 1e-8) ? diff / fabs(ref) : diff;
                if (diff > ma) ma = diff;
                if (rel > mr) mr = rel;
            }
        }
        const bool ok = ma < 1e-6 || mr < 1e-5;
        printf("  dequant parity   max_abs=%.3e max_rel=%.3e over 4 blocks  %s\n", ma, mr, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }

    // 2. dot product
    {
        const int grid = (rows + 3) / 4;
        velox_lfm3_gemv_q6k_kernel<<<grid, 128>>>(d_blocks, d_x, d_y, rows, cols);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) { fprintf(stderr, "gemv: %s\n", cudaGetErrorString(err)); return 2; }
        std::vector<float> h_y(rows);
        cudaMemcpy(h_y.data(), d_y, (size_t)rows * sizeof(float), cudaMemcpyDeviceToHost);
        double mr = 0;
        const int ref_rows = rows < 4 ? rows : 4;
        for (int j = 0; j < ref_rows; ++j) {
            double acc = 0.0;
            const uint8_t* row = data + (size_t)j * bpr * 210;
            for (int k = 0; k < cols; ++k)
                acc += (double)cpu_q6k_weight(row + (size_t)(k / 256) * 210, k % 256) * (double)h_x[k];
            const double diff = fabs((double)h_y[j] - acc);
            const double rel = (fabs(acc) > 1e-8) ? diff / fabs(acc) : diff;
            if (rel > mr) mr = rel;
        }
        const bool ok = mr < 1e-3;
        printf("  dot vs double    max_rel=%.3e over %d rows  %s\n", mr, ref_rows, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }

    // 3. throughput
    {
        const int grid = (rows + 3) / 4;
        for (int i = 0; i < 300; ++i) velox_lfm3_gemv_q6k_kernel<<<grid, 128>>>(d_blocks, d_x, d_y, rows, cols);
        cudaDeviceSynchronize();
        cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
        cudaEventRecord(t0);
        for (int i = 0; i < iters; ++i) velox_lfm3_gemv_q6k_kernel<<<grid, 128>>>(d_blocks, d_x, d_y, rows, cols);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms = 0; cudaEventElapsedTime(&ms, t0, t1); ms /= (float)iters;
        printf("  throughput       %.3f ms  %.1f GB/s  %.1f GFLOP/s\n",
               ms, bytes / (ms * 1e6), 2.0 * rows * cols / (ms * 1e6));
        cudaEventDestroy(t0); cudaEventDestroy(t1);
    }

    cudaFree(d_blocks); cudaFree(d_x); cudaFree(d_y); cudaFree(d_deq);
    win32_gguf_close(&map);
    if (failures) { printf("RESULT: FAIL (%d)\n", failures); return 1; }
    printf("RESULT: PASS\n");
    return 0;
}