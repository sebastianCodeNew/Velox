// Velox LFM3 dense FFN (decode, single token).
//
// Reference: llama.cpp src/models/lfm-base.cpp build_lfm_dense_ffn, which is
// build_ffn(..., LLM_FFN_SILU, LLM_FFN_PAR, ...):
//   gate = gate_proj(cur)      {n_ff}
//   up   = up_proj(cur)        {n_ff}
//   h    = silu(gate) * up     elementwise
//   out  = down_proj(h)        {n_embd}
//
// gate/up are Q4_K on every layer; down is Q4_K on 12 layers and Q6_K on 12.
// All three projections reuse the slice-2 GEMVs, so the only new op is the
// elementwise SwiGLU.

#ifndef VELOX_LFM3_SWIGLU_CUH
#define VELOX_LFM3_SWIGLU_CUH

#include <cuda_runtime.h>

__global__ void __launch_bounds__(256) velox_lfm3_swiglu_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + __expf(-g))) * up[i];
}

#endif // VELOX_LFM3_SWIGLU_CUH