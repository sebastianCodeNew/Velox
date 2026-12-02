// Velox LFM3 attention layer (decode, single token).
//
// Reference: llama.cpp src/models/lfm3.cpp build_attn_block and
// src/models/lfm-base.cpp build_attn_block, plus ggml-cpu/ops.cpp
// ggml_compute_forward_rope_flt (NEOX) and ggml_compute_forward_ssm_conv_f32.
//
// Per decode step:
//   q = q_proj(cur)   {n_head*head_dim}      k = k_proj(cur)  {n_kv*head_dim}
//   v = v_proj(cur)   {n_kv*head_dim}
//   q = rms_norm(q, q_norm)  per head over head_dim
//   k = rms_norm(k, k_norm)  per head over head_dim
//   q, k = rope(q, pos), rope(k, pos)   full 128-dim NEOX, pairs (i, i+64)
//   cache[pos] = (k, v)
//   attn[h] = softmax_i(q[h].K[kvh][i] * scale) . V[kvh][i]
//   gate = sigmoid(attn_gate . cur)   {n_head}
//   attn[h] *= gate[h]
//   out = o_proj(attn)
//
// RoPE (NEOX): theta_i = pos * freq_base^(-2i/head_dim) / ff_i, i = 0..head_dim/2-1
//   full layers:    freq_base = 1e6, ff = rope_freqs[i]
//   sliding layers: freq_base = 1e4, ff = 1
//   rotate pairs (i, i+head_dim/2): out[i] = x0*cos - x1*sin, out[i+hd/2] = x0*sin + x1*cos

#ifndef VELOX_LFM3_ATTN_CUH
#define VELOX_LFM3_ATTN_CUH

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// RMSNorm + RoPE on q and k, one block per head.
// q: n_head*head_dim, k: n_kv*head_dim (in/out). norm weights: head_dim each.
// cos/sin tables: precomputed per position for [2] layer types (full, sliding),
// each head_dim/2 entries. Pass the pointer for this layer's type.
__global__ void __launch_bounds__(128) velox_lfm3_qk_norm_rope_kernel(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int n_head,
    int n_kv,
    int head_dim,
    float eps)
{
    const int h = blockIdx.x;      // 0..n_head+n_kv-1
    const int t = threadIdx.x;     // dim 0..head_dim-1
    if (t >= head_dim) return;
    const bool is_q = (h < n_head);
    const int row = is_q ? h : (h - n_head);
    float* __restrict__ x = is_q ? q : k;
    const float* __restrict__ w = is_q ? q_norm : k_norm;
    float* __restrict__ xv = x + (size_t)row * head_dim;

    __shared__ float s_sum[4];
    __shared__ float s_rms;

    // Sum of squares over head_dim.
    float v = xv[t];
    float sq = v * v;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
    const int lane = t & 31, warp = t >> 5;
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    if (t == 0) {
        s_rms = sqrtf((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / (float)head_dim + eps);
    }
    __syncthreads();

    // Phase A: RMSNorm on every element.
    xv[t] = (v / s_rms) * w[t];
    __syncthreads();  // RoPE reads the normed values written by other threads

    // Phase B: RoPE on pairs (i, i+head_dim/2); only the low half drives each
    // pair, so the upper-half elements are written by exactly one thread.
    const int half = head_dim / 2;
    if (t < half) {
        const float c = cos_tab[t];
        const float s = sin_tab[t];
        const float x0 = xv[t];
        const float x1 = xv[t + half];
        xv[t]        = x0 * c - x1 * s;
        xv[t + half] = x0 * s + x1 * c;
    }
}

// Decode attention, one block per query head.
// K/V cache layout: [(n_kv * max_seq + pos) * head_dim + dim].
// s_scores is dynamic shared memory, n floats (n = number of positions).
__global__ void __launch_bounds__(128) velox_lfm3_attn_kernel(
    const float* __restrict__ q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ out,
    int n_head,
    int n_kv,
    int head_dim,
    int max_seq,
    int lo,
    int n,
    float scale)
{
    extern __shared__ float s_scores[];
    const int h = blockIdx.x;
    const int t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int kvh = h / (n_head / n_kv);
    const float* __restrict__ qh = q + (size_t)h * head_dim;

    // Phase 1: scores, four warps each taking every fourth position.
    for (int idx = warp; idx < n; idx += 4) {
        const int i = lo + idx;
        const float* __restrict__ ki = K + ((size_t)kvh * max_seq + i) * head_dim;
        float a = 0.0f;
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int dim = lane * 4 + d;
            a += qh[dim] * ki[dim];
        }
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0) s_scores[idx] = a * scale;
    }
    __syncthreads();

    // Phase 2: softmax. Each thread handles idx = t, t+128, ...
    float mx = -INFINITY;
    for (int idx = t; idx < n; idx += 128) mx = fmaxf(mx, s_scores[idx]);
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    __shared__ float s_max[4];
    if (lane == 0) s_max[warp] = mx;
    __syncthreads();
    if (t == 0) s_max[0] = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    __syncthreads();
    const float m = s_max[0];

    float sum = 0.0f;
    for (int idx = t; idx < n; idx += 128) {
        const float e = expf(s_scores[idx] - m);
        s_scores[idx] = e;
        sum += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    __shared__ float s_sum[4];
    if (lane == 0) s_sum[warp] = sum;
    __syncthreads();
    if (t == 0) s_sum[0] = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
    __syncthreads();
    const float inv = 1.0f / s_sum[0];
    for (int idx = t; idx < n; idx += 128) s_scores[idx] *= inv;
    __syncthreads();  // phase 3 reads s_scores written by other threads

    // Phase 3: weighted sum of V.
    const float* __restrict__ vlo = V + ((size_t)kvh * max_seq + lo) * head_dim;
    float o = 0.0f;
    for (int idx = 0; idx < n; ++idx) {
        o += s_scores[idx] * vlo[(size_t)idx * head_dim + t];
    }
    out[(size_t)h * head_dim + t] = o;
}

// Per-head sigmoid gate: out[h] = sigmoid(g[h]) * attn[h].
__global__ void __launch_bounds__(128) velox_lfm3_attn_gate_kernel(
    float* __restrict__ attn,
    const float* __restrict__ gate,
    int n_head,
    int head_dim)
{
    const int h = blockIdx.x;
    const int t = threadIdx.x;
    if (t >= head_dim) return;
    const float g = gate[h];
    const float s = 1.0f / (1.0f + __expf(-g));
    attn[(size_t)h * head_dim + t] *= s;
}

#endif // VELOX_LFM3_ATTN_CUH