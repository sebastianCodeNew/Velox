// Gate and benchmark for the LFM3 native-layout Q4_K GEMV.
//
// Three checks, in increasing strength:
//   1. dequant parity  - the kernel's per-weight values match a CPU dequant of
//                        the same 144-byte ggml block (fp32 rounding only);
//   2. dot-product     - y[j] matches a double-precision CPU dot over the
//                        dequantized row, within fp32 summation error;
//   3. throughput      - ms and GB/s for the real tensor shape, so the decode
//                        path can be compared against the bandwidth roofline.
//
// The CPU reference reads the GGUF block directly with ggml's packed formula,
// independently of the split representation the GPU consumes. If the split
// loses anything, check 1 fails.
//
// Build: powershell -ExecutionPolicy Bypass -File scripts\build_gemv_test.ps1
// Run:   scripts\test_gemv_q4k.exe weights\lfm3_q4_k_m.gguf [tensor] [iters]

#include "../src/runners/velox_lfm3_layout.h"
#include "../src/runners/velox_lfm3_gemv.cuh"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

static float half_to_float(uint16_t h) {
    // fp16 -> fp32 without depending on CUDA headers on the host side.
    const uint32_t sign = (uint32_t)(h >> 15) << 31;
    const uint32_t exp  = (h >> 10) & 0x1F;
    const uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // subnormal: normalize
            uint32_t e = 0, m = mant;
            while ((m & 0x400) == 0) { m <<= 1; ++e; }
            bits = sign | ((127 - 15 - e + 1) << 23) | ((m & 0x3FF) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// Reference: dequantize weight k of a 144-byte ggml Q4_K block, reading only
// the file's packed bytes.
static float cpu_q4k_weight(const uint8_t* blk, int k) {
    const float d    = half_to_float((uint16_t)(blk[0] | (blk[1] << 8)));
    const float dmin = half_to_float((uint16_t)(blk[2] | (blk[3] << 8)));
    const uint8_t* scales = blk + 4;
    const uint8_t* qs = blk + 16;

    const int h = k / 32;          // half-group 0..7
    const int g = h / 2;           // 64-weight group 0..3
    const int l = k % 32;
    uint8_t sc = 0, mn = 0;
    velox_lfm3_q4k_scale_min(h, scales, &sc, &mn);

    const uint8_t byte = qs[g * 32 + l];
    const int q = (h & 1) ? (byte >> 4) : (byte & 0x0F);
    return (d * (float)sc) * (float)q - (dmin * (float)mn);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf> [tensor] [iters]\n", argv[0]);
        return 2;
    }
    const char* tensor_name = (argc > 2) ? argv[2] : "blk.0.ffn_gate.weight";
    const int iters = (argc > 3) ? atoi(argv[3]) : 100;

    Win32GgufMap map;
    if (!win32_gguf_open(argv[1], &map)) {
        fprintf(stderr, "failed to open %s\n", argv[1]);
        return 2;
    }

    uint8_t sliding[VELOX_LFM3_MAX_LAYERS];
    memset(sliding, 0, sizeof(sliding));
    const uint32_t sliding_n = win32_gguf_kv_u8_array(
        &map, "lfm3.attention.sliding_window_pattern", sliding, VELOX_LFM3_MAX_LAYERS);

    VeloxLfm3Layout layout;
    if (!velox_lfm3_build_layout(&map, sliding, sliding_n, &layout)) {
        fprintf(stderr, "layout failed: %s\n", layout.error);
        return 2;
    }

    const GgufTensorEntry* te = win32_gguf_find_tensor(&map, tensor_name);
    if (!te) {
        fprintf(stderr, "tensor not found: %s\n", tensor_name);
        return 2;
    }
    if (te->type != VELOX_GGML_TYPE_Q4_K) {
        fprintf(stderr, "%s is type %u, not Q4_K\n", tensor_name, te->type);
        return 2;
    }

    const int cols = (int)te->dims[0];
    const int rows = (int)te->dims[1];
    const int blocks_per_row = cols / 256;
    const size_t blocks = (size_t)rows * blocks_per_row;
    const size_t words_bytes = blocks * 128;
    const size_t params_bytes = blocks * 20;

    printf("%s\n", tensor_name);
    printf("  rows=%d cols=%d blocks=%zu  words=%.2f MiB params=%.2f MiB\n",
           rows, cols, blocks, words_bytes / 1048576.0, params_bytes / 1048576.0);

    // Split every block from the file into the arena representation.
    std::vector<uint8_t> h_words(words_bytes);
    std::vector<uint8_t> h_params(params_bytes);
    const uint8_t* data = map.base_ptr + map.tensor_data_start + te->offset;
    for (size_t b = 0; b < blocks; ++b) {
        velox_lfm3_q4k_split_block(data + b * 144,
                                   h_words.data() + b * 128,
                                   h_params.data() + b * 20);
    }

    std::vector<float> h_x((size_t)cols);
    for (int i = 0; i < cols; ++i) {
        h_x[i] = 0.1f * sinf(0.017f * (float)i) + 0.05f * cosf(0.031f * (float)i);
    }

    uint8_t* d_words = nullptr;
    uint8_t* d_params = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    float* d_deq = nullptr;
    cudaMalloc(&d_words, words_bytes);
    cudaMalloc(&d_params, params_bytes);
    cudaMalloc(&d_x, (size_t)cols * sizeof(float));
    cudaMalloc(&d_y, (size_t)rows * sizeof(float));
    cudaMalloc(&d_deq, 256 * sizeof(float));
    cudaMemcpy(d_words, h_words.data(), words_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_params, h_params.data(), params_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), (size_t)cols * sizeof(float), cudaMemcpyHostToDevice);

    int failures = 0;

    // --- 1. dequant parity on one block -----------------------------------
    {
        velox_lfm3_dequant_q4k_kernel<<<1, 256>>>(d_words, d_params, cols, 0, 0, d_deq);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            fprintf(stderr, "dequant kernel failed: %s\n", cudaGetErrorString(err));
            return 2;
        }
        std::vector<float> h_deq(256);
        cudaMemcpy(h_deq.data(), d_deq, 256 * sizeof(float), cudaMemcpyDeviceToHost);

        double max_abs = 0.0, max_rel = 0.0;
        for (int k = 0; k < 256; ++k) {
            const float ref = cpu_q4k_weight(data, k);
            const double diff = fabs((double)h_deq[k] - (double)ref);
            const double rel = (fabs((double)ref) > 1e-8) ? diff / fabs((double)ref) : diff;
            if (diff > max_abs) max_abs = diff;
            if (rel > max_rel) max_rel = rel;
        }
        const bool ok = (max_rel < 1e-5) || (max_abs < 1e-6);
        printf("  dequant parity   max_abs=%.3e max_rel=%.3e  %s\n",
               max_abs, max_rel, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }

    // --- 2. dot product against a double-precision reference ---------------
    const int ref_rows = (rows < 4) ? rows : 4;
    std::vector<float> h_y((size_t)rows);
    {
        const int warps_per_block = 4;
        const int grid = (rows + warps_per_block - 1) / warps_per_block;
        velox_lfm3_gemv_q4k_kernel<<<grid, 128>>>(d_words, d_params, d_x, d_y, rows, cols);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            fprintf(stderr, "gemv kernel failed: %s\n", cudaGetErrorString(err));
            return 2;
        }
        cudaMemcpy(h_y.data(), d_y, (size_t)rows * sizeof(float), cudaMemcpyDeviceToHost);

        double max_rel = 0.0;
        for (int j = 0; j < ref_rows; ++j) {
            const uint8_t* row = data + (size_t)j * blocks_per_row * 144;
            double acc = 0.0;
            for (int k = 0; k < cols; ++k) {
                acc += (double)cpu_q4k_weight(row + (k / 256) * 144, k % 256) * (double)h_x[k];
            }
            const double diff = fabs((double)h_y[j] - acc);
            const double rel = (fabs(acc) > 1e-8) ? diff / fabs(acc) : diff;
            if (rel > max_rel) max_rel = rel;
        }
        const bool ok = max_rel < 1e-3;
        printf("  dot vs double    max_rel=%.3e over %d rows  %s\n",
               max_rel, ref_rows, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }

    // --- 3. throughput ------------------------------------------------------
    // The GPU idles at ~480 MHz and takes tens of milliseconds to reach the
    // sustained clock, so a short warmup measures the ramp, not the kernel.
    // 300 iterations is ~20 ms of work, enough to be at steady state.
    {
        const int warps_per_block = 4;
        const int grid = (rows + warps_per_block - 1) / warps_per_block;
        for (int i = 0; i < 300; ++i) {
            velox_lfm3_gemv_q4k_kernel<<<grid, 128>>>(d_words, d_params, d_x, d_y, rows, cols);
        }
        cudaDeviceSynchronize();

        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        cudaEventRecord(t0);
        for (int i = 0; i < iters; ++i) {
            velox_lfm3_gemv_q4k_kernel<<<grid, 128>>>(d_words, d_params, d_x, d_y, rows, cols);
        }
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, t0, t1);
        ms /= (float)iters;

        const double our_bytes = (double)(words_bytes + params_bytes);
        const double file_bytes = (double)blocks * 144.0;
        const double gflops = 2.0 * (double)rows * (double)cols / (ms * 1e6);
        printf("  throughput       %.3f ms  %.1f GB/s (ours)  %.1f GB/s (file bytes)  %.1f GFLOP/s\n",
               ms, our_bytes / (ms * 1e6), file_bytes / (ms * 1e6), gflops);
        cudaEventDestroy(t0);
        cudaEventDestroy(t1);
    }

    cudaFree(d_words);
    cudaFree(d_params);
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_deq);
    win32_gguf_close(&map);

    if (failures) {
        printf("RESULT: FAIL (%d)\n", failures);
        return 1;
    }
    printf("RESULT: PASS\n");
    return 0;
}
