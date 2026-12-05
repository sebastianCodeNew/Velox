// Velox LFM3 GEMV kernels: decode-shaped matrix-vector products over the
// native weight layout defined by velox_lfm3_layout.h.
//
// Layout recap, per 256 weights:
//   words[128]   4-bit nibbles in ggml order. Group g (0..3) occupies bytes
//                [32g, 32g+32); byte l holds weight 64g+l in the low nibble
//                and weight 64g+32+l in the high nibble.
//   params[20]   fp16 d, fp16 dmin, uint8 sc[8], uint8 m[8]. Half-group h
//                (0..7) covers 32 weights with x = (d*sc[h])*q - (dmin*m[h]).
//
// The params are pre-unpacked at load time so the inner loop never does the
// 6-bit bit-twiddling ggml performs per block. That is what makes the dequant
// exact rather than a re-quantization: the nibbles and the scale products are
// ggml's own, so x reproduces ggml's value to fp32 rounding.
//
// Decode arithmetic follows llama.cpp's CUDA MMVQ exactly: the activation is
// quantized to Q8_1 (see velox_lfm3_q8_1.cuh) and each 32-weight half-group is
// an integer dp4a dot scaled by fp16(d) * sc, with the min term scaled by
// fp16(d) * m and the integer sum of the same 32 activation quants. That
// reproduces vec_dot_q4_K_q8_1_impl_vmmq, whose output differs from a plain
// F32 multiply by ~1e-3 -- enough to flip greedy near-ties downstream.

#ifndef VELOX_LFM3_GEMV_CUH
#define VELOX_LFM3_GEMV_CUH

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <string.h>

#define VELOX_LFM3_Q4K_BLOCK_BYTES   144
#define VELOX_LFM3_Q4K_WORDS_BYTES   128
#define VELOX_LFM3_Q4K_PARAMS_BYTES   20
#define VELOX_LFM3_Q6K_BLOCK_BYTES   210
#define VELOX_LFM3_QBLOCK_WEIGHTS    256

// ggml's Q4_K 6-bit scale/min unpack, verbatim from llama.cpp so the values
// are identical by construction.
static inline void velox_lfm3_q4k_scale_min(int j, const uint8_t* q,
                                            uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4));
    }
}

// Convert one 144-byte ggml Q4_K block into the split representation.
// Host-side: used by the loader and by the test harness.
static inline void velox_lfm3_q4k_split_block(const uint8_t* ggml_block,
                                              uint8_t* words_out,
                                              uint8_t* params_out) {
    memcpy(words_out, ggml_block + 16, VELOX_LFM3_Q4K_WORDS_BYTES);
    memcpy(params_out, ggml_block, 4);  // d, dmin
    for (int h = 0; h < 8; ++h) {
        uint8_t sc = 0, mn = 0;
        velox_lfm3_q4k_scale_min(h, ggml_block + 4, &sc, &mn);
        params_out[4 + h] = sc;
        params_out[12 + h] = mn;
    }
}

#ifdef __CUDACC__

// --- Dequantization reference kernel ---------------------------------------
// Writes 256 floats for one (row, block). Used by the parity gate to compare
// against a CPU dequant of the same block; not part of the decode path.
__global__ void velox_lfm3_dequant_q4k_kernel(
    const uint8_t* __restrict__ words,
    const uint8_t* __restrict__ params,
    int cols,
    int row,
    int block,
    float* __restrict__ out)
{
    const int idx = threadIdx.x;
    if (idx >= VELOX_LFM3_QBLOCK_WEIGHTS) return;

    const int blocks_per_row = cols / VELOX_LFM3_QBLOCK_WEIGHTS;
    const uint8_t* w = words + ((size_t)row * blocks_per_row + block) * VELOX_LFM3_Q4K_WORDS_BYTES;
    const uint8_t* p = params + ((size_t)row * blocks_per_row + block) * VELOX_LFM3_Q4K_PARAMS_BYTES;

    half d_h, dmin_h;
    memcpy(&d_h, p, 2);
    memcpy(&dmin_h, p + 2, 2);
    const float d = __half2float(d_h);
    const float dmin = __half2float(dmin_h);

    const int h = idx / 32;            // half-group 0..7
    const int l = idx % 32;            // position within the half-group
    const int group = h >> 1;
    const uint8_t byte = w[group * 32 + l];
    const int q = (h & 1) ? (byte >> 4) : (byte & 0x0F);

    const float scale = d * (float)p[4 + h];
    const float mn = dmin * (float)p[12 + h];
    out[idx] = scale * (float)q - mn;
}

// --- Decode GEMV: Q4_K ------------------------------------------------------
//
// One warp per output row. Each of the 32 lanes owns 8 consecutive weights of
// one 32-weight half-group (4 lanes per half-group, 8 half-groups per block),
// so a lane needs exactly one (scale, min, d8) per block and the warp covers
// the 256 weights with coalesced reads.
//
// Per half-group and block the kernel evaluates llama.cpp's
// vec_dot_q4_K_q8_1_impl_vmmq:
//
//   dot  = sum(q4 * q8)            (dp4a, 32 values split over 4 lanes)
//   sum  = sum(q8)                 (dp4a with ones)
//   acc += d * (d8 * (dot * sc)) - dmin * (d8 * (sum * m))
//
// where d/dmin are the block's fp16 halfs, sc/m the 6-bit unpacked scales and
// d8 = fp16(amax / 127) of the 32-value activation block.
__global__ void __launch_bounds__(128) velox_lfm3_gemv_q4k_kernel(
    const uint8_t* __restrict__ words,
    const uint8_t* __restrict__ params,
    const int8_t* __restrict__ xq,
    const __half* __restrict__ xd,
    float* __restrict__ y,
    int rows,
    int cols)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int j = blockIdx.x * 4 + warp;
    if (j >= rows) return;

    const int h    = lane >> 2;         // half-group 0..7
    const int sub  = lane & 3;          // which 8 of the 32 weights
    const int g    = h >> 1;            // 64-weight group 0..3
    const bool hi  = (h & 1) != 0;      // low or high nibble of each byte
    const int k0   = h * 32 + sub * 8;  // weight offset within a 256-block

    const int blocks = cols / VELOX_LFM3_QBLOCK_WEIGHTS;
    const uint8_t* wrow = words + (size_t)j * blocks * VELOX_LFM3_Q4K_WORDS_BYTES;
    const uint8_t* prow = params + (size_t)j * blocks * VELOX_LFM3_Q4K_PARAMS_BYTES;

    float acc = 0.0f;

    for (int b = 0; b < blocks; ++b) {
        const uint8_t* p = wrow + b * VELOX_LFM3_Q4K_WORDS_BYTES + g * 32 + sub * 8;
        uint32_t w0 = __ldg(reinterpret_cast<const uint32_t*>(p));
        uint32_t w1 = __ldg(reinterpret_cast<const uint32_t*>(p + 4));
        if (hi) { w0 >>= 4; w1 >>= 4; }
        const int q0 = (int)(w0 & 0x0F0F0F0Fu);
        const int q1 = (int)(w1 & 0x0F0F0F0Fu);

        const int u0 = __ldg(reinterpret_cast<const int*>(xq + b * 256 + k0));
        const int u1 = __ldg(reinterpret_cast<const int*>(xq + b * 256 + k0 + 4));

        int dot = __dp4a(q0, u0, 0);
        dot = __dp4a(q1, u1, dot);
        int sx = __dp4a(0x01010101, u0, 0);
        sx = __dp4a(0x01010101, u1, sx);

        const uint8_t* pr = prow + b * 20;
        const float dh   = __half2float(xd[b * 8 + h]);
        const float d    = __half2float(*reinterpret_cast<const __half*>(pr));
        const float dmin = __half2float(*reinterpret_cast<const __half*>(pr + 2));
        const float sc   = (float)pr[4 + h];
        const float mn   = (float)pr[12 + h];

        acc += d    * (dh * ((float)dot * sc))
             - dmin * (dh * ((float)sx  * mn));
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[j] = acc;
}

// Batched Q4_K GEMM: N tokens share one weight load. Each warp handles one
// output row; each lane owns 8 weights of a 256-block and accumulates N dot
// products (one per token) in registers, amortizing the 128-byte weight read
// across N tokens. xq/xd hold [N][cols] Q8_1 activations; y holds [N][rows].
// N must be <= 8.
__global__ void __launch_bounds__(128) velox_lfm3_gemm_q4k_kernel(
    const uint8_t* __restrict__ words,
    const uint8_t* __restrict__ params,
    const int8_t* __restrict__ xq,
    const __half* __restrict__ xd,
    float* __restrict__ y,
    int rows,
    int cols,
    int n_tokens)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int j = blockIdx.x * 4 + warp;
    if (j >= rows) return;

    const int h    = lane >> 2;
    const int sub  = lane & 3;
    const int g    = h >> 1;
    const bool hi  = (h & 1) != 0;
    const int k0   = h * 32 + sub * 8;

    const int blocks = cols / VELOX_LFM3_QBLOCK_WEIGHTS;
    const uint8_t* wrow = words + (size_t)j * blocks * VELOX_LFM3_Q4K_WORDS_BYTES;
    const uint8_t* prow = params + (size_t)j * blocks * VELOX_LFM3_Q4K_PARAMS_BYTES;
    const int d8_stride = cols / 32;

    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;

    for (int b = 0; b < blocks; ++b) {
        const uint8_t* p = wrow + b * VELOX_LFM3_Q4K_WORDS_BYTES + g * 32 + sub * 8;
        uint32_t w0 = *reinterpret_cast<const uint32_t*>(p);
        uint32_t w1 = *reinterpret_cast<const uint32_t*>(p + 4);
        if (hi) { w0 >>= 4; w1 >>= 4; }
        const int q0 = (int)(w0 & 0x0F0F0F0Fu);
        const int q1 = (int)(w1 & 0x0F0F0F0Fu);

        const uint8_t* pr = prow + b * 20;
        const float d    = __half2float(*reinterpret_cast<const __half*>(pr));
        const float dmin = __half2float(*reinterpret_cast<const __half*>(pr + 2));
        const float sc   = (float)pr[4 + h];
        const float mn   = (float)pr[12 + h];

        for (int t = 0; t < 8; ++t) {
            if (t >= n_tokens) break;
            const int u0 = *reinterpret_cast<const int*>(xq + (size_t)t * cols + b * 256 + k0);
            const int u1 = *reinterpret_cast<const int*>(xq + (size_t)t * cols + b * 256 + k0 + 4);
            int dot = __dp4a(q0, u0, 0);
            dot = __dp4a(q1, u1, dot);
            int sx = __dp4a(0x01010101, u0, 0);
            sx = __dp4a(0x01010101, u1, sx);
            const float dh = __half2float(xd[(size_t)t * d8_stride + b * 8 + h]);
            acc[t] += d * (dh * ((float)dot * sc)) - dmin * (dh * ((float)sx * mn));
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        #pragma unroll
        for (int t = 0; t < 8; ++t)
            acc[t] += __shfl_down_sync(0xffffffffu, acc[t], off);
    if (lane == 0)
        #pragma unroll
        for (int t = 0; t < 8; ++t)
            if (t < n_tokens) y[(size_t)t * rows + j] = acc[t];
}

#endif // __CUDACC__

#endif // VELOX_LFM3_GEMV_CUH
