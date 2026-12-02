# LFM3-1.7B port plan (Velox)

Derived from `weights/lfm3_q4_k_m.gguf` with `scripts/gguf_inspect.py`, not from
the model card or from a summary. Every shape below is read from the file.

## Verified architecture

24 layers, `hidden 2048`, `intermediate 7680`, `16 q heads`, `4 kv heads`,
`head_dim 128`, `vocab 128,000`, `context 262,144`, RMS eps 1e-5,
`shortconv.l_cache 7`, `rope_freqs` precomputed at 64 dims.

Per-layer type, from `lfm3.attention.head_count_kv` (0 = no attention) and
`lfm3.attention.sliding_window_pattern`:

| Kind | Count | Layers |
|---|---:|---|
| `conv` (short-conv) | 13 | 0, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23 |
| `full` attention | 6 | 2, 6, 10, 14, 18, 22 |
| `sliding` attention (256) | 5 | 4, 8, 12, 16, 20 |

## Tensor inventory

| Tensor | Shape | Type | Bytes |
|---|---|---|---:|
| `token_embd` | [2048, 128000] | **Q6_K** | 215,040,000 |
| `output_norm` | [2048] | F32 | 8,192 |
| `rope_freqs` | [64] | F32 | 256 |
| **per layer** | | | |
| `attn_norm` | [2048] | F32 | 8,192 |
| `post_attention_norm` | [2048] | F32 | 8,192 |
| `ffn_norm` | [2048] | F32 | 8,192 |
| `post_ffw_norm` | [2048] | F32 | 8,192 |
| `ffn_gate` | [2048, 7680] | Q4_K | 8,847,360 |
| `ffn_up` | [2048, 7680] | Q4_K | 8,847,360 |
| `ffn_down` | [7680, 2048] | Q4_K **or Q6_K** | 8,847,360 / 12,902,400 |
| **conv layers only** | | | |
| `shortconv.in_proj` | [2048, 6144] | Q4_K | 7,077,888 |
| `shortconv.conv` | [7, 2048] | F32 | 57,344 |
| `shortconv.out_proj` | [2048, 2048] | Q4_K | 2,359,296 |
| **attention layers only** | | | |
| `attn_q` | [2048, 2048] | Q4_K | 2,359,296 |
| `attn_k` | [2048, 512] | Q4_K | 589,824 |
| `attn_v` | [2048, 512] | Q4_K **or Q6_K** | 589,824 / 860,160 |
| `attn_gate` | [2048, 16] | Q4_K | 18,432 |
| `attn_q_norm` | [128] | F32 | 512 |
| `attn_k_norm` | [128] | F32 | 512 |
| `attn_output` | [2048, 2048] | Q4_K | 2,359,296 |

Total 287 tensors, 1040.82 MiB. File 1048.8 MiB including the 8.2 MiB header.

## Three things the earlier estimate missed

The plan carried into this document assumed LFM3 was "13 conv + 5 sliding +
6 full, sandwich norm, partial RoPE". That was incomplete in three ways:

1. **`attn_gate` [2048, 16] exists on every attention layer.** A 2048→16
   projection, i.e. one scalar per head — gated attention. Cheap in weights
   (18 KiB per layer) but it is a new op in the attention path.
2. **`attn_q_norm` and `attn_k_norm` [128] exist.** Per-head RMSNorm over
   `head_dim` on Q and K, before RoPE (Qwen3-style). Not present in K2.
3. **`shortconv.in_proj` is [2048, 6144], not [2048, 2048].** Three 2048-wide
   outputs (the LFM2 `B`, `C`, `x` gates), with the depthwise conv applied to
   `x` only. The conv itself is `[7, 2048]` F32 — depthwise, 7 taps.

Each of these is small in isolation and fatal to token parity if omitted.

## Quant distribution decides a kernel

| Type | Tensors | MiB | Share |
|---|---:|---:|---:|
| Q4_K | 136 | 682.51 | 65.6% |
| **Q6_K** | 18 | **356.84** | **34.3%** |
| F32 | 133 | 1.48 | 0.1% |

Q6_K is concentrated in `token_embd` (205.08 MiB), `ffn_down` on 12 of 24
layers (147.66 MiB) and `attn_v` on 5 layers (4.10 MiB).

**This forces a native Q6_K GEMV.** K2's runner unpacks its Q6_K head and
re-packs it to 4-bit group-64, and prints its own warning that cross-engine
comparisons are then not quantization-fair. On LFM3 that shortcut would touch
34.3% of the model, including the output head, so it is not available: a fair
comparison against llama.cpp requires reading Q6_K natively.

## Where the time will actually go

| Component | MiB | Share of decode stream |
|---|---:|---:|
| FFN (`gate` + `up` + `down`) | 653.91 | **62.8%** |
| `token_embd` / lm_head | 205.08 | **19.7%** |
| short-conv (`in_proj` + `out_proj` + `conv`) | 117.71 | 11.3% |
| attention (`q` + `k` + `v` + `out` + `gate`) | 63.36 | 6.1% |
| norms | 0.77 | 0.1% |

Decode is weight-streaming bound, so this table is the decode budget.
**The FFN plus the output head are 82.5% of it, and both reuse kernels Velox
already has.** The part that needs genuinely new work — sliding window, partial
RoPE, gated attention, QK-norm — is 6.1% of the stream.

That is the opposite of the K2 situation, where attention was the expensive
part. It is why the port is tractable.

## Slices

Each slice ends in a measurable gate, and no slice lands without one.

1. **Layout from the file.** ✅ **Landed.** Replace K2's hand-computed arena
   offsets with a table derived by walking the GGUF tensor list. See the result
   section below.
2. **Q4_K GEMV.** ✅ **Landed.** Native read, no re-pack. Gate: bit-exact
   dequant and double-precision dot product.
2b. **Q6_K GEMV.** ✅ **Landed.** Native 210 B blocks, no re-pack. Gate: bit-exact
   dequant and double-precision dot product; the output head runs at 71 GB/s.
3. **Short-conv layer.** ✅ **Landed.** `in_proj` (Q4_K) → 3-way split →
   depthwise k=7 with a 6-value rolling cache → `out_proj`. Gate: layer output
   vs a CPU reference, single step and three steps.
4. **Attention layer.** QKV → QK-norm → RoPE → per-head gate → sliding or full
   window → out_proj. Gate: same, per layer type.
5. **FFN.** Reuse the existing SwiGLU kernels, with Q6_K on the 12 layers whose
   `down` is Q6_K.
6. **Layer loop + tokenizer + CLI.** Dispatch on the 24-entry type table.
7. **Token parity.** Greedy 64 tokens against `llama-cli` on the same GGUF.
   Gate: identical token ids, then throughput measured on both.

Slices 1–3 are model-agnostic and also retire the hardcoded-offset class of bug
that produced the 12.2 GB DAG offsets and the `--batch 2` corruption.

## Slice 2 result: native Q4_K and Q6_K GEMV

`src/runners/velox_lfm3_gemv.cuh` (Q4_K) and `src/runners/velox_lfm3_gemv_q6k.cuh`
(Q6_K), gated by `scripts/lfm3_gemv_test.cu` and
`scripts/lfm3_gemv_q6k_test.cu` (`scripts/build_gemv_test.ps1`,
`scripts/build_gemv_q6k_test.ps1`). Both use one warp per output row, each lane
owning 8 consecutive weights of one half-group, so a warp covers a 256-weight
block with one scale per lane. Q4_K expands nibbles via LOP3 + 1024.0-bias
half2; Q6_K reads the native 210-byte blocks (byte reads, since a block is 2
mod 4 and 32-bit loads would misalign). ptxas: 35 registers Q4_K, 37 Q6_K, 0
spill.

Gate: dequant parity `max_abs = 0.000e+00` (bit-exact against a CPU dequant of
the file's packed blocks, independently of the split representation), dot
product `max_rel <= 5.9e-06` against double. Q4_K throughput 124 GB/s on
`blk.0.ffn_gate.weight` (7680×2048), 66% of the ~188 GB/s L2 peak. Q6_K
throughput 57–71 GB/s; the output head `token_embd` (128000×2048, 205 MiB) runs
at 71 GB/s / 3.0 ms.

## Slice 3 result: short-conv layer

`src/runners/velox_lfm3_shortconv.cuh`, gated by `scripts/lfm3_shortconv_test.cu`
(`scripts/build_shortconv_test.ps1`). The kernel fuses the elementwise `b*x`,
the 7-tap depthwise conv, the `c ⊙ conv_out` gate and the rolling-cache shift;
`in_proj` and `out_proj` reuse the slice-2 GEMV. ptxas: 40 registers, 0 spill.

Reference semantics were read from llama.cpp, not guessed:
`src/models/lfm-base.cpp` `build_lfm_shortconv` (causal path) and
`ggml-cpu/ops.cpp` `ggml_compute_forward_ssm_conv_f32`. Tap 0 is the oldest
element, tap `d_conv-1` the newest; the conv kernel is channel-major
(`conv[t*n_embd + i]`); the state is the last `d_conv-1 = 6` values of `b*x`.

Gate on layers 0, 1, 3, 11, 23: single-step `max_rel <= 4.6e-04`,
`max_abs <= 4.2e-08`; three-step worst `max_abs` equals the single-step value
exactly, so the cache update is verified, not just the first token. Throughput
0.082 ms / 119 GB/s for the whole layer.

## RoPE: resolved, full 128-dim

The earlier "partial, 64 of 128 dims" reading was **wrong**. llama.cpp
`llama-model.cpp` throws `invalid n_rot` unless `n_rot_full ==
n_embd_head_k_full`, and the GGUF's `rope.dimension_count` is 128, so the
rotation covers all 128 dims. `rope_freqs.weight` has 64 entries because a
128-dim NEOX rotation needs one frequency per pair.

Exact form (llama.cpp `ggml_rope_cache_init` + `rotate_pairs`, NEOX):
`theta_i = pos * freq_base^(-2i/128) / ff_i` for `i = 0..63`, `ff_i` from
`rope_freqs` on full layers (NULL on sliding layers), `freq_base = 1e6` on full
layers and `1e4` on sliding layers; pairs are `(i, i+64)`.

## Slice 1 result: layout derived from the file

`src/runners/velox_lfm3_layout.h` builds the arena table from the GGUF tensor
list, and `scripts/gguf_layout_dump.cpp` is its gate (build with
`scripts/build_layout_dump.ps1`). On `weights/lfm3_q4_k_m.gguf` all fifteen
checks pass, including two that are cross-checks rather than restatements:

- **conv layers agree with `head_count_kv == 0`** — the classification comes
  from tensor presence, and the model metadata independently says the same
  thing.
- **layer count matches `lfm3.block_count`** — 24, read from the file.

Storage, measured:

| Family | MiB | Notes |
|---|---:|---|
| Q4_K nibbles | 606.67 | 128 B per 256 weights |
| Q4_K params | 94.79 | 20 B per 256 weights |
| Q6_K native | 356.84 | untouched |
| F32/F16 | 1.48 | norms, `rope_freqs`, conv taps |
| **total** | **1059.78** | file tensors are 1040.82 |

The 18.96 MiB (1.8%) delta is Q4_K's parameter representation. ggml packs eight
6-bit scales and eight 6-bit mins into 12 bytes per block; the layout stores them
unpacked as `sc[8]` + `m[8]` (16 B) next to `d` and `dmin` (4 B), so the kernel
computes `(d*sc)*q - (dmin*m)` in fp32 exactly as ggml does, with no
re-quantization and no bit-twiddling in the inner loop. K2 instead re-quantizes
each 64-group onto a fresh 4-bit grid with an fp16 scale; that is lossy, and it
is not acceptable here because token parity is the port's gate. The cost is
1.8% more bytes, and decode is bandwidth-bound, so the trade is explicit.

Verified neutral for K2: `velox_gguf.h` was extracted from the K2 runner and
extended with a metadata table, and the layer-0 fingerprint is still
`sum=0.380322`.

## Hyperparameters, read from the file

Nothing here should become a constant in the runner:

| Key | Value |
|---|---|
| `lfm3.block_count` | 24 |
| `lfm3.embedding_length` | 2048 |
| `lfm3.feed_forward_length` | 7680 |
| `lfm3.attention.head_count` | 16 |
| `lfm3.attention.head_count_kv` | `[0,0,4,0,4,...]` (0 = no attention) |
| `lfm3.attention.key_length` / `value_length` | 128 / 128 |
| `lfm3.attention.sliding_window` | 256 |
| `lfm3.attention.sliding_window_pattern` | 24 bools, true on 4,8,12,16,20 |
| `lfm3.rope.freq_base` | 1e6 |
| `lfm3.rope.freq_base_swa` | 1e4 |
| `lfm3.rope.dimension_count` | **128** |
| `lfm3.attention.layer_norm_rms_epsilon` | 1e-5 |
| `lfm3.shortconv.l_cache` | 7 |
| `lfm3.context_length` | 262144 |

**Resolved for slice 4.** The earlier survey said "partial RoPE, 64 of 128
dims", taken from the HF config. That was wrong: llama.cpp throws `invalid
n_rot` unless `n_rot_full == n_embd_head_k_full`, and the GGUF's
`rope.dimension_count` is 128, so the rotation is full 128-dim. See the RoPE
section above for the exact form.

## What is deliberately not in scope

The prefill GEMM rewrite (`q8_1` + `mma.sync`) is orthogonal and still required;
it is tracked in `docs/model_selection_k2_vs_lfm3.md`. The port must not wait for
it, and it must not be attempted inside the port.
