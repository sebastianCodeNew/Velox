// Q8_1 activation quantization for the decode GEMV path.
//
// llama.cpp's CUDA decode matmul (MMVQ) never multiplies quantized weights by
// F32 activations: it first quantizes the activation row to Q8_1, 32 values at
// a time, and then accumulates integer dot products. That rounding is visible
// in the output at the 1e-3 level, which is larger than the drift left by the
// native weight layout, so Velox must reproduce it exactly.
//
// This mirrors quantize_q8_1 in ggml/src/ggml-cuda/quantize.cu at llama.cpp
// 372dc5ca1:
//
//   amax = warp max |x|                  (one warp per 32 values)
//   d    = amax / 127.0f                 (IEEE fp32 division)
//   q    = amax == 0 ? 0 : roundf(x / d) (round half away from zero)
//   ds   = make_half2(d, d * sum(q))
//
// Only the low half (d) is consumed by the Q4_K/Q6_K vec-dot kernels; the
// high half (d * sum) is not used by those llama.cpp paths, so it is not
// materialized here.
//
// The build uses --use_fast_math, which lowers `/` to div.approx.f32. The
// explicit __fdiv_rn calls keep the quantizer bit-exact with llama.cpp's
// default (prec-div=true) compilation.

#ifndef VELOX_LFM3_Q8_1_CUH
#define VELOX_LFM3_Q8_1_CUH

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define VELOX_LFM3_Q8_1_BLOCK 32

// x: n floats (n a multiple of 32).
// qs: n int8 quants, block b occupies [32b, 32b + 32).
// ds: n/32 fp16 scales, ds[b] = fp16(d) for block b.
__global__ void velox_lfm3_quantize_q8_1_kernel(
    const float* __restrict__ x,
    int8_t* __restrict__ qs,
    __half* __restrict__ ds,
    int n)
{
    const int lane = threadIdx.x & 31;
    const int blk  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int base = blk * VELOX_LFM3_Q8_1_BLOCK;
    if (base >= n) return;

    const float xi = x[base + lane];

    float amax = fabsf(xi);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));

    const float d = __fdiv_rn(amax, 127.0f);
    const int8_t q = (amax == 0.0f) ? (int8_t)0
                                    : (int8_t)roundf(__fdiv_rn(xi, d));
    qs[base + lane] = q;

    if (lane == 0) ds[blk] = __float2half_rn(d);
}

// Batched Q8_1 quantization: N rows of n floats each.
// x: [N][n] floats; qs: [N][n] int8; ds: [N][n/32] fp16.
__global__ void velox_lfm3_quantize_q8_1_batch_kernel(
    const float* __restrict__ x,
    int8_t* __restrict__ qs,
    __half* __restrict__ ds,
    int n,
    int n_tokens)
{
    const int lane = threadIdx.x & 31;
    const int blk  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int base = blk * VELOX_LFM3_Q8_1_BLOCK;
    if (base >= n) return;
    const int d8_stride = n / 32;

    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= n_tokens) break;
        const float xi = x[(size_t)t * n + base + lane];
        float amax = fabsf(xi);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float d = __fdiv_rn(amax, 127.0f);
        const int8_t q = (amax == 0.0f) ? (int8_t)0
                                        : (int8_t)roundf(__fdiv_rn(xi, d));
        qs[(size_t)t * n + base + lane] = q;
        if (lane == 0) ds[(size_t)t * d8_stride + blk] = __float2half_rn(d);
    }
}

#endif // VELOX_LFM3_Q8_1_CUH
