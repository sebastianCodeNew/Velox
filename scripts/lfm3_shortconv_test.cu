// Gate for the LFM3 short-conv layer (slice 3).
//
// Runs the real decode path for layer 0 -- in_proj GEMV, the depthwise conv
// with rolling state, out_proj GEMV -- and compares against a CPU reference
// that dequantizes the file's packed Q4_K blocks independently and evaluates
// the same semantics in double precision.
//
// Two checks:
//   1. single step  - out matches the CPU reference;
//   2. three steps  - the rolling state evolves identically, so the cache
//                     update is verified, not just the first token.
//
// Build: powershell -ExecutionPolicy Bypass -File scripts\build_shortconv_test.ps1
// Run:   scripts\test_shortconv.exe weights\lfm3_q4_k_m.gguf [layer] [iters]

#include "../src/runners/velox_lfm3_layout.h"
#include "../src/runners/velox_lfm3_gemv.cuh"
#include "../src/runners/velox_lfm3_shortconv.cuh"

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
        if (mant == 0) {
            bits = sign;
        } else {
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

// Dequantize weight k of row `row` from the file's packed Q4_K blocks.
static double cpu_q4k_row(const uint8_t* data, int blocks_per_row, int row, int k) {
    const int b = k / 256;
    const uint8_t* blk = data + ((size_t)row * blocks_per_row + b) * 144;
    const int kk = k % 256;
    const float d    = half_to_float((uint16_t)(blk[0] | (blk[1] << 8)));
    const float dmin = half_to_float((uint16_t)(blk[2] | (blk[3] << 8)));
    const uint8_t* scales = blk + 4;
    const uint8_t* qs = blk + 16;
    const int h = kk / 32;
    const int g = h / 2;
    const int l = kk % 32;
    uint8_t sc = 0, mn = 0;
    velox_lfm3_q4k_scale_min(h, scales, &sc, &mn);
    const uint8_t byte = qs[g * 32 + l];
    const int q = (h & 1) ? (byte >> 4) : (byte & 0x0F);
    return (d * (double)sc) * (double)q - (dmin * (double)mn);
}

// Split a Q4_K tensor from the file into the arena representation.
static void split_q4k(const uint8_t* data, int rows, int blocks_per_row,
                      std::vector<uint8_t>& words, std::vector<uint8_t>& params) {
    const size_t blocks = (size_t)rows * blocks_per_row;
    words.resize(blocks * 128);
    params.resize(blocks * 20);
    for (size_t b = 0; b < blocks; ++b) {
        velox_lfm3_q4k_split_block(data + b * 144,
                                   words.data() + b * 128,
                                   params.data() + b * 20);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf> [layer] [iters]\n", argv[0]);
        return 2;
    }
    const int layer = (argc > 2) ? atoi(argv[2]) : 0;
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
    if (layout.layers[layer].kind != VELOX_LFM3_LAYER_CONV) {
        fprintf(stderr, "layer %d is not a conv layer\n", layer);
        return 2;
    }

    const VeloxLfm3Tensor* t_in  = velox_lfm3_role_tensor(&layout, layer, VELOX_LFM3_ROLE_SHORTCONV_IN);
    const VeloxLfm3Tensor* t_out = velox_lfm3_role_tensor(&layout, layer, VELOX_LFM3_ROLE_SHORTCONV_OUT);
    const VeloxLfm3Tensor* t_conv = velox_lfm3_role_tensor(&layout, layer, VELOX_LFM3_ROLE_SHORTCONV_KERNEL);
    if (!t_in || !t_out || !t_conv) {
        fprintf(stderr, "short-conv tensors missing on layer %d\n", layer);
        return 2;
    }

    const GgufTensorEntry* g_in  = win32_gguf_find_tensor(&map, t_in->name);
    const GgufTensorEntry* g_out = win32_gguf_find_tensor(&map, t_out->name);
    const GgufTensorEntry* g_conv = win32_gguf_find_tensor(&map, t_conv->name);
    if (!g_in || !g_out || !g_conv) {
        fprintf(stderr, "GGUF lookup failed\n");
        return 2;
    }

    const int n_embd = (int)g_in->dims[0];          // 2048
    const int in_rows = (int)g_in->dims[1];         // 6144
    const int out_rows = (int)g_out->dims[1];       // 2048
    const int d_conv = (int)g_conv->dims[0];        // 7
    const int in_bpr = n_embd / 256;
    const int out_bpr = n_embd / 256;

    printf("layer %d short-conv\n", layer);
    printf("  in_proj %dx%d  out_proj %dx%d  conv d_conv=%d  n_embd=%d\n",
           in_rows, n_embd, out_rows, n_embd, d_conv, n_embd);

    const uint8_t* in_data  = map.base_ptr + map.tensor_data_start + g_in->offset;
    const uint8_t* out_data = map.base_ptr + map.tensor_data_start + g_out->offset;
    const float* conv_data  = (const float*)(map.base_ptr + map.tensor_data_start + g_conv->offset);

    std::vector<uint8_t> in_words, in_params, out_words, out_params;
    split_q4k(in_data, in_rows, in_bpr, in_words, in_params);
    split_q4k(out_data, out_rows, out_bpr, out_words, out_params);

    // Deterministic pseudo-random inputs, in a range that keeps fp32 sane.
    std::vector<float> h_cur(n_embd), h_state((size_t)(d_conv - 1) * n_embd);
    unsigned rng = 0x9E3779B9u;
    auto nextf = [&rng]() {
        rng = rng * 1664525u + 1013904223u;
        return ((float)((rng >> 8) & 0xFFFF) / 32768.0f) - 1.0f;
    };
    for (int i = 0; i < n_embd; ++i) h_cur[i] = 0.5f * nextf();
    for (size_t i = 0; i < h_state.size(); ++i) h_state[i] = 0.5f * nextf();

    uint8_t *d_in_w, *d_in_p, *d_out_w, *d_out_p;
    float *d_bcx, *d_y, *d_cur, *d_state, *d_out, *d_conv_w;
    cudaMalloc(&d_in_w, in_words.size());
    cudaMalloc(&d_in_p, in_params.size());
    cudaMalloc(&d_out_w, out_words.size());
    cudaMalloc(&d_out_p, out_params.size());
    cudaMalloc(&d_bcx, (size_t)in_rows * sizeof(float));
    cudaMalloc(&d_y, (size_t)n_embd * sizeof(float));
    cudaMalloc(&d_cur, (size_t)n_embd * sizeof(float));
    cudaMalloc(&d_state, h_state.size() * sizeof(float));
    cudaMalloc(&d_out, (size_t)out_rows * sizeof(float));
    cudaMalloc(&d_conv_w, (size_t)d_conv * n_embd * sizeof(float));
    cudaMemcpy(d_in_w, in_words.data(), in_words.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_in_p, in_params.data(), in_params.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_out_w, out_words.data(), out_words.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_out_p, out_params.data(), out_params.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cur, h_cur.data(), (size_t)n_embd * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_state, h_state.data(), h_state.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_conv_w, conv_data, (size_t)d_conv * n_embd * sizeof(float), cudaMemcpyHostToDevice);

    int failures = 0;

    // --- CPU reference for one step ---------------------------------------
    auto cpu_step = [&](const std::vector<float>& cur, std::vector<double>& state) {
        std::vector<double> bcx((size_t)in_rows);
        for (int r = 0; r < in_rows; ++r) {
            double acc = 0.0;
            for (int k = 0; k < n_embd; ++k) {
                acc += cpu_q4k_row(in_data, in_bpr, r, k) * (double)cur[k];
            }
            bcx[r] = acc;
        }
        std::vector<double> y(n_embd);
        for (int i = 0; i < n_embd; ++i) {
            const double b = bcx[i];
            const double c = bcx[n_embd + i];
            const double x = bcx[2 * n_embd + i];
            const double bx = b * x;
            double acc = 0.0;
            for (int t = 0; t < d_conv - 1; ++t) {
                acc += (double)state[(size_t)t * n_embd + i] * (double)conv_data[(size_t)t * n_embd + i];
            }
            acc += bx * (double)conv_data[(size_t)(d_conv - 1) * n_embd + i];
            y[i] = c * acc;
            (void)x;
        }
        std::vector<double> out(out_rows);
        for (int r = 0; r < out_rows; ++r) {
            double acc = 0.0;
            for (int k = 0; k < n_embd; ++k) {
                acc += cpu_q4k_row(out_data, out_bpr, r, k) * y[k];
            }
            out[r] = acc;
        }
        // state update: shift left, append b*x
        std::vector<double> new_state(state.size());
        for (int i = 0; i < n_embd; ++i) {
            const double bx = bcx[i] * bcx[2 * n_embd + i];
            for (int t = 0; t < d_conv - 2; ++t) {
                new_state[(size_t)t * n_embd + i] = state[(size_t)(t + 1) * n_embd + i];
            }
            new_state[(size_t)(d_conv - 2) * n_embd + i] = bx;
        }
        state.swap(new_state);
        return out;
    };

    auto gpu_step = [&]() {
        const int in_grid = (in_rows + 3) / 4;
        velox_lfm3_gemv_q4k_kernel<<<in_grid, 128>>>(d_in_w, d_in_p, d_cur, d_bcx, in_rows, n_embd);
        const int conv_blocks = (n_embd + 255) / 256;
        velox_lfm3_shortconv_kernel<<<conv_blocks, 256>>>(d_bcx, d_state, d_conv_w, d_y, n_embd, d_conv);
        const int out_grid = (out_rows + 3) / 4;
        velox_lfm3_gemv_q4k_kernel<<<out_grid, 128>>>(d_out_w, d_out_p, d_y, d_out, out_rows, n_embd);
    };

    // --- 1. single step ---------------------------------------------------
    {
        std::vector<double> ref_state(h_state.begin(), h_state.end());
        const std::vector<double> ref = cpu_step(h_cur, ref_state);
        gpu_step();
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            fprintf(stderr, "kernel failed: %s\n", cudaGetErrorString(err));
            return 2;
        }
        std::vector<float> h_out(out_rows);
        cudaMemcpy(h_out.data(), d_out, (size_t)out_rows * sizeof(float), cudaMemcpyDeviceToHost);

        double max_rel = 0.0, max_abs = 0.0;
        int worst = -1;
        for (int r = 0; r < out_rows; ++r) {
            const double diff = fabs((double)h_out[r] - ref[r]);
            const double rel = (fabs(ref[r]) > 1e-8) ? diff / fabs(ref[r]) : diff;
            if (rel > max_rel) { max_rel = rel; worst = r; }
            if (diff > max_abs) max_abs = diff;
        }
        const bool ok = max_rel < 1e-3;
        printf("  single step      max_rel=%.3e max_abs=%.3e (row %d)  %s\n",
               max_rel, max_abs, worst, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }

    // --- 2. three steps, state must track ---------------------------------
    {
        // Test 1 left the device state advanced by one step; reset it.
        cudaMemcpy(d_state, h_state.data(), h_state.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_cur, h_cur.data(), (size_t)n_embd * sizeof(float), cudaMemcpyHostToDevice);
        std::vector<double> ref_state(h_state.begin(), h_state.end());
        std::vector<float> cur = h_cur;
        bool ok = true;
        double worst_rel = 0.0, worst_abs = 0.0;
        for (int s = 0; s < 3 && ok; ++s) {
            const std::vector<double> ref = cpu_step(cur, ref_state);
            gpu_step();
            cudaError_t err = cudaDeviceSynchronize();
            if (err != cudaSuccess) { ok = false; break; }
            std::vector<float> h_out(out_rows);
            cudaMemcpy(h_out.data(), d_out, (size_t)out_rows * sizeof(float), cudaMemcpyDeviceToHost);
            double max_rel = 0.0, max_abs = 0.0;
            for (int r = 0; r < out_rows; ++r) {
                const double diff = fabs((double)h_out[r] - ref[r]);
                const double rel = (fabs(ref[r]) > 1e-8) ? diff / fabs(ref[r]) : diff;
                if (rel > max_rel) max_rel = rel;
                if (diff > max_abs) max_abs = diff;
            }
            if (max_rel > worst_rel) worst_rel = max_rel;
            if (max_abs > worst_abs) worst_abs = max_abs;
            // Relative error is undefined near zero, so accept a small absolute
            // error as well -- same criterion as the dequant gate.
            if (!(max_rel < 1e-3 || max_abs < 1e-6)) ok = false;
            // feed the GPU's own output back in, as decode does
            cur.assign(h_out.begin(), h_out.end());
            cudaMemcpy(d_cur, cur.data(), (size_t)n_embd * sizeof(float), cudaMemcpyHostToDevice);
        }
        printf("  three steps      worst max_rel=%.3e max_abs=%.3e  %s\n",
               worst_rel, worst_abs, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }

    // --- 3. throughput of the layer (in_proj + conv + out_proj) -----------
    {
        for (int i = 0; i < 300; ++i) gpu_step();
        cudaDeviceSynchronize();
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        cudaEventRecord(t0);
        for (int i = 0; i < iters; ++i) gpu_step();
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, t0, t1);
        ms /= (float)iters;
        const double bytes = (double)(in_words.size() + in_params.size() +
                                      out_words.size() + out_params.size() +
                                      (size_t)d_conv * n_embd * sizeof(float) +
                                      (size_t)(d_conv - 1) * n_embd * sizeof(float));
        printf("  throughput       %.3f ms  %.1f GB/s  (layer %d)\n",
               ms, bytes / (ms * 1e6), layer);
        cudaEventDestroy(t0);
        cudaEventDestroy(t1);
    }

    cudaFree(d_in_w); cudaFree(d_in_p); cudaFree(d_out_w); cudaFree(d_out_p);
    cudaFree(d_bcx); cudaFree(d_y); cudaFree(d_cur); cudaFree(d_state); cudaFree(d_out);
    cudaFree(d_conv_w);
    win32_gguf_close(&map);

    if (failures) {
        printf("RESULT: FAIL (%d)\n", failures);
        return 1;
    }
    printf("RESULT: PASS\n");
    return 0;
}