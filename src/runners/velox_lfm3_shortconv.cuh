// Velox LFM3 short-conv layer (decode, single token).
//
// Reference: llama.cpp src/models/lfm-base.cpp build_lfm_shortconv, causal path.
//
//   bcx = in_proj(cur)                 {3*n_embd}  = {b, c, x}
//   bx  = b * x                        elementwise
//   bx_full = concat(state[0..5], bx)  {d_conv, n_embd}, d_conv = l_cache = 7
//   conv_out[i] = sum_t bx_full[t][i] * conv[t][i]      (ggml_ssm_conv)
//   y   = c * conv_out
//   state_new[t] = bx_full[t+1]  (t = 0..5)   i.e. shift left, append bx
//   out = out_proj(y)
//
// ggml_ssm_conv tap order (ggml-cpu/ops.cpp ggml_compute_forward_ssm_conv_f32):
// tap 0 is the oldest element of bx_full, tap d_conv-1 is the newest.
//
// The GGUF conv tensor is ggml ne0 = d_conv, ne1 = n_embd (dims [7, 2048]), so
// its fastest-varying dimension is the tap: tap t of channel ch lives at flat
// offset ch*d_conv + t. Reading it as [tap][channel] (t*n_embd + ch) transposes
// the kernel; verified against llama.cpp's captured conv-0: correct layout
// matches to 7e-9, transposed layout gives cosine -0.12.
//
// The state is the last d_conv-1 = 6 values of bx, so the rolling cache is
// 6 * n_embd floats = 48 KiB per layer.

#ifndef VELOX_LFM3_SHORTCONV_CUH
#define VELOX_LFM3_SHORTCONV_CUH

#include <cuda_runtime.h>
#include <stdint.h>

// One block of 256 threads, 8 channels per thread.
__global__ void __launch_bounds__(256) velox_lfm3_shortconv_kernel(
    const float* __restrict__ bcx,      // 3 * n_embd
    float* __restrict__ state,          // (d_conv-1) * n_embd, in/out
    const float* __restrict__ conv,     // d_conv * n_embd
    float* __restrict__ y,              // n_embd
    int n_embd,
    int d_conv)
{
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= n_embd) return;

    const float b = bcx[ch];
    const float c = bcx[n_embd + ch];
    const float x = bcx[2 * n_embd + ch];
    const float bx = b * x;

    // conv_out = sum over taps; state[t] holds bx_full[t], bx_full[d_conv-1] = bx.
    // The kernel is tap-fastest per channel: conv[ch*d_conv + t].
    const size_t kbase = (size_t)ch * d_conv;
    float acc = 0.0f;
    for (int t = 0; t < d_conv - 1; ++t) {
        acc += state[(size_t)t * n_embd + ch] * conv[kbase + t];
    }
    acc += bx * conv[kbase + (d_conv - 1)];

    y[ch] = c * acc;

    // Shift the rolling cache: state[t] = bx_full[t+1]. Each thread owns `ch`,
    // so the in-place low-to-high shift reads only not-yet-overwritten slots.
    for (int t = 0; t < d_conv - 2; ++t) {
        state[(size_t)t * n_embd + ch] = state[(size_t)(t + 1) * n_embd + ch];
    }
    state[(size_t)(d_conv - 2) * n_embd + ch] = bx;
}

#endif // VELOX_LFM3_SHORTCONV_CUH