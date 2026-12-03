// Velox LFM3 Q6_K GEMV: decode-shaped matrix-vector products over native
// ggml Q6_K blocks (210 B per 256 weights).
//
// Block layout (ggml-quants.c dequantize_row_q6_K):
//   ql[128]  lower 4 bits, 64 per 128-weight sub-block
//   qh[64]   upper 2 bits, 32 per sub-block
//   sc[16]   int8 scales, 8 per sub-block
//   d        one fp16 for the whole 256-weight block
//
// For sub-block n (0 or 1), l in 0..31, is = l/16, which = 0..3:
//   weight y[n*128 + which*32 + is*16 + l] =
//       d * sc[n*8 + is + 2*which] * (q - 32)
//   q = ((ql[n*64 + l + (which&1)*32] >> ((which&1)*4)) & 0xF)
//       | ((qh[n*32 + l] >> (which*2)) & 3) << 4
//
// So the 16 half-groups are indexed by h = n*8 + is + 2*which = the scale
// index itself, and half-group h covers the 16 weights
// {n*128 + which*32 + is*16 + d : d = 0..15}.
//
// One warp per output row: lane owns 8 consecutive weights of one half-group
// (2 lanes per half-group, 16 half-groups), so the 32 lanes cover all 256
// weights with exactly one scale per lane.

#ifndef VELOX_LFM3_GEMV_Q6K_CUH
#define VELOX_LFM3_GEMV_Q6K_CUH

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define VELOX_LFM3_Q6K_BLOCK_BYTES 210
#define VELOX_LFM3_QBLOCK_WEIGHTS  256

// Reference dequant: 256 floats for one (row, block). Gate only.
__global__ void velox_lfm3_dequant_q6k_kernel(
    const uint8_t* __restrict__ blocks,
    int cols,
    int row,
    int block,
    float* __restrict__ out)
{
    const int idx = threadIdx.x;
    if (idx >= VELOX_LFM3_QBLOCK_WEIGHTS) return;
    const int blocks_per_row = cols / VELOX_LFM3_QBLOCK_WEIGHTS;
    const uint8_t* b = blocks + ((size_t)row * blocks_per_row + block) * VELOX_LFM3_Q6K_BLOCK_BYTES;

    const int h = idx >> 4;          // half-group 0..15 == scale index
    const int d = idx & 15;
    const int n = h >> 3;
    const int rem = h & 7;
    const int is = rem & 1;
    const int which = rem >> 1;
    const int l = is * 16 + d;

    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t*  sc = (const int8_t*)(b + 192);
    const float dv = __half2float(*reinterpret_cast<const __half*>(b + 208));

    const uint8_t qlb = ql[n * 64 + l + ((which & 1) ? 32 : 0)];
    const uint8_t qhb = qh[n * 32 + l];
    const int q = ((qlb >> ((which >> 1) ? 4 : 0)) & 0x0F)
                | (((qhb >> (which * 2)) & 0x03) << 4);
    out[idx] = dv * (float)sc[h] * (float)(q - 32);
}

// Decode GEMV: one warp per output row.
__global__ void __launch_bounds__(128) velox_lfm3_gemv_q6k_kernel(
    const uint8_t* __restrict__ blocks,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int j = blockIdx.x * 4 + warp;
    if (j >= rows) return;

    const int h = lane >> 1;          // half-group 0..15 == scale index
    const int sub = lane & 1;         // which 8 of the 16 weights
    const int n = h >> 3;
    const int rem = h & 7;
    const int is = rem & 1;
    const int which = rem >> 1;
    const int k0 = n * 128 + which * 32 + is * 16 + sub * 8;

    const int blocks_per_row = cols / VELOX_LFM3_QBLOCK_WEIGHTS;
    const uint8_t* bbase = blocks + (size_t)j * blocks_per_row * VELOX_LFM3_Q6K_BLOCK_BYTES;

    float acc = 0.0f;
    for (int b = 0; b < blocks_per_row; ++b) {
        const uint8_t* blk = bbase + (size_t)b * VELOX_LFM3_Q6K_BLOCK_BYTES;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t*  sc = (const int8_t*)(blk + 192);
        const float dv = __half2float(*reinterpret_cast<const __half*>(blk + 208));
        const float s = dv * (float)sc[h];

        const int l0 = is * 16 + sub * 8;
        const uint8_t* qlp = ql + n * 64 + l0 + ((which & 1) ? 32 : 0);
        const uint8_t* qhp = qh + n * 32 + l0;
        const int shift = (which >> 1) ? 4 : 0;
        const int qshift = which * 2;

        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            const int q = (((qlp[d] >> shift) & 0x0F)
                        | (((qhp[d] >> qshift) & 0x03) << 4)) - 32;
            acc += s * (float)q * x[(size_t)b * 256 + k0 + d];
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[j] = acc;
}

#endif // VELOX_LFM3_GEMV_Q6K_CUH