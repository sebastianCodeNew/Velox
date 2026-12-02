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

// (a & b) | c -- the compiler emits a single LOP3 for this pattern.
static __device__ __forceinline__ uint32_t velox_lfm3_lop3(uint32_t a, uint32_t b, uint32_t c) {
    return (a & b) | c;
}

// Expand two nibbles into two fp16 values at once: mask the nibbles into the
// low half of each 16-bit lane and OR in 1024.0. For a value in [1024, 2048)
// fp16 has unit spacing, so the nibble lands in the mantissa exactly and one
// half2 subtract recovers it. Four nibbles per two instructions instead of one
// I2F per nibble.
static __device__ __forceinline__ float2 velox_lfm3_nibbles_to_float2(
    uint32_t packed, uint32_t mask, uint32_t bias, half2 bias_h2)
{
    const uint32_t bits = velox_lfm3_lop3(packed, mask, bias);
    return __half22float2(__hsub2(*reinterpret_cast<const half2*>(&bits), bias_h2));
}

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
// so a lane needs exactly one (scale, min) pair per block and the warp covers
// the 256 weights with coalesced 32-byte reads.
//
//   y[j] = sum over blocks, half-groups:  scale * (q . x) - min * sum(x)
__global__ void __launch_bounds__(128) velox_lfm3_gemv_q4k_kernel(
    const uint8_t* __restrict__ words,
    const uint8_t* __restrict__ params,
    const float* __restrict__ x,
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

    const uint32_t mask = 0x000F000Fu;
    const uint32_t bias = 0x64006400u;
    const half2 bias_h2 = *reinterpret_cast<const half2*>(&bias);

    float acc = 0.0f;

    for (int b = 0; b < blocks; ++b) {
        const uint8_t* p = wrow + b * VELOX_LFM3_Q4K_WORDS_BYTES + g * 32 + sub * 8;
        uint32_t lo = *reinterpret_cast<const uint32_t*>(p);
        uint32_t hw = *reinterpret_cast<const uint32_t*>(p + 4);
        if (hi) { lo >>= 4; hw >>= 4; }

        // f0 = (w0, w2), f1 = (w1, w3), f2 = (w4, w6), f3 = (w5, w7)
        const float2 f0 = velox_lfm3_nibbles_to_float2(lo,      mask, bias, bias_h2);
        const float2 f1 = velox_lfm3_nibbles_to_float2(lo >> 8, mask, bias, bias_h2);
        const float2 f2 = velox_lfm3_nibbles_to_float2(hw,      mask, bias, bias_h2);
        const float2 f3 = velox_lfm3_nibbles_to_float2(hw >> 8, mask, bias, bias_h2);

        const float4 x0 = *reinterpret_cast<const float4*>(x + b * 256 + k0);
        const float4 x1 = *reinterpret_cast<const float4*>(x + b * 256 + k0 + 4);

        const float dot = f0.x * x0.x + f0.y * x0.z
                        + f1.x * x0.y + f1.y * x0.w
                        + f2.x * x1.x + f2.y * x1.z
                        + f3.x * x1.y + f3.y * x1.w;
        const float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

        const float d    = __half2float(*reinterpret_cast<const half*>(prow + b * 20));
        const float dmin = __half2float(*reinterpret_cast<const half*>(prow + b * 20 + 2));
        const float scale = d * (float)prow[b * 20 + 4 + h];
        const float mn    = dmin * (float)prow[b * 20 + 12 + h];
        acc += scale * dot - mn * sx;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[j] = acc;
}

#endif // __CUDACC__

#endif // VELOX_LFM3_GEMV_CUH
