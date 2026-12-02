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

1. **Layout from the file.** Replace K2's hand-computed arena offsets with a
   table derived by walking the GGUF tensor list (offset, type, bytes, 256 B
   aligned). Gate: the computed table's total matches `1040.82 MiB` and every
   tensor's `data_offset` is consistent.
2. **Q6_K GEMV.** Native read, no re-pack. Gate: bit-comparable against a
   reference dequant of one tensor.
3. **Short-conv layer.** `in_proj` (Q4_K) → 3-way split → depthwise k=7 with a
   6-token rolling cache → `out_proj`. Gate: layer-0 output vs a CPU reference.
4. **Attention layer.** QKV → QK-norm → partial RoPE (64 dims, precomputed
   freqs, two thetas) → per-head gate → sliding or full window → out_proj.
   Gate: same, per layer type.
5. **FFN.** Reuse the existing SwiGLU kernels, with Q6_K on the 12 layers whose
   `down` is Q6_K.
6. **Layer loop + tokenizer + CLI.** Dispatch on the 24-entry type table.
7. **Token parity.** Greedy 64 tokens against `llama-cli` on the same GGUF.
   Gate: identical token ids, then throughput measured on both.

Slices 1–2 are model-agnostic and also retire the hardcoded-offset class of bug
that produced the 12.2 GB DAG offsets and the `--batch 2` corruption.

## What is deliberately not in scope

The prefill GEMM rewrite (`q8_1` + `mma.sync`) is orthogonal and still required;
it is tracked in `docs/model_selection_k2_vs_lfm3.md`. The port must not wait for
it, and it must not be attempted inside the port.
