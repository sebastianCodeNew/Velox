# K2-Horizon-3.7B vs LFM3-1.7B: which model should Velox target?

Two questions that are usually conflated, kept apart here:

1. **Which model is better?** Answered by the model cards. Quoted, not measured
   in this repository.
2. **Which model can this machine actually run?** Answered by measurement here
   plus arithmetic on the 4 GB VRAM and 188 GB/s budget.

The answer to (1) and the answer to (2) point in opposite directions, and that
is the whole finding.

## Sources

- Card figures: `IFM/K2-Horizon-3.7B` and `LiquidAI/LFM3-1.7B` model cards,
  retrieved 2026-12-02, with each card's own evaluation settings.
- Machine figures: measured in this repository. Throughput and perplexity come
  from `benchmarks/lfm3_quant_bench.py` and `benchmarks/lfm3_perplexity.py`
  (see `docs/lfm3_quant_selection.md`); tool-call accuracy from
  `benchmarks/bfcl_toolcall_eval.py`.
- Hardware: RTX 3050 Laptop, 4095 MiB, sm_86, 2048 CUDA cores, max SM clock
  2100 MHz, max memory clock 5871 MHz (≈188 GB/s; 192 GB/s nominal).

## Card vs card

| Benchmark | LFM3-1.7B | K2-Horizon-3.7B | Winner |
|---|---:|---:|---|
| BFCL v4 (tool calls) | **71.39** | 64.6 | LFM3 +6.8 |
| LiveCodeBench v6 | **73.46** | 64.5 | LFM3 +9.0 |
| IFEval | **96.66** | 83.6 (loose) | not comparable |
| IFBench | **73.03** | 47.7 (loose) | not comparable |
| IFStruct | **93.72** | — | — |
| GPQA Diamond | 63.37 | **68.9** | K2 +5.5 |
| Humanity's Last Exam (text) | 7.17 | **14.0** | K2 ≈2× |
| AIME 2026 | — | **89.5** | — |
| HMMT Feb 2026 | — | **75.2** | — |
| SciCode | **28.47** | 25.8 | LFM3 +2.7 |
| τ³-bench Banking | — | **17.7** | — |
| SWE-bench Verified | 43.40 (OpenCode) | **65.6** (mini-swe-agent) | K2 +22.2 |
| Terminal-Bench 2.1 | 12.92 (OpenCode) | **39.7** (terminus-2) | K2 3.1× |

K2 is the stronger model. The two places it loses (tool calls, instruction
following) are the two places LFM3 is explicitly tuned, and the two places it
wins by a wide margin (SWE-bench, Terminal-Bench) are agentic coding, where the
LFM3 card itself says it is "not recommended for agentic coding or complex
multi-step reasoning."

## Why these numbers are not directly comparable

- **K2's evals spend reasoning tokens this GPU cannot pay for.** The card states
  all results use `reasoning_effort="high"` and at least 32,768 output tokens,
  and that "truncated reasoning is a failed response, not a shorter one." The
  reported output budgets are 500k tokens for AIME, HMMT Feb 2025, IFEval,
  IFBench, LiveCodeBench and OJBench, and 256k for HMMT Feb 2026, GPQA Diamond
  and HLE.
- **Different harnesses.** K2's SWE-bench uses mini-swe-agent, LFM3's uses
  OpenCode. Cross-model gaps are directional, not precise.
- **IFEval and IFBench are not comparable.** K2 reports the "loose" variant;
  LFM3's card does not state which. Do not subtract those two rows.
- **K2's BFCL v4 was run at temperature 0.01 with a dedicated parser; LFM3's
  with greedy decoding.** Both at up to 32,768 output tokens.

## What the machine can execute

Measured throughput on this card, both Q4_K_M, `llama.cpp` build 12199:

| | K2-Horizon-3.7B | LFM3-1.7B | Ratio |
|---|---:|---:|---:|
| Weights | 2.94 GiB | 1.02 GiB | 2.88× |
| Prefill 1024 | 539 ms | 206 ms | 2.62× |
| Decode @d1024 | 46.5 t/s | 118.8 t/s | 2.55× |
| Decode effective BW | 146.8 GB/s | 131.9 GB/s | — |
| KV per token | 144 KiB | 22 KiB | 6.55× |

**Time to answer one request, at each model's own recommended output length:**

| | Output tokens | Wall clock |
|---|---:|---:|
| K2, card-required budget | 32,768 | **11.7 min** |
| LFM3, equal budget | 32,768 | 4.6 min |
| LFM3, typical chat/tool answer | 2,048 | **17.2 s** |

At an equal 32,768-token budget the ratio is 2.55×, which is just the decode
speed ratio. The 41× figure is the ratio between K2's *required* budget and
LFM3's *typical* one; it is real for agentic use but it is not a speed
measurement, and it is stated here with that assumption visible.

**Context does not fit on either model, but the failure is 13× apart:**

| | Rated context | KV at rated context | Fits in 4095 MiB? |
|---|---:|---:|---|
| K2 | 524,288 | 72 GiB | no |
| LFM3 | 262,144 | 5.5 GiB | no |

The useful comparison is what fits in the 576 MiB that buys K2 its 4096
positions: **LFM3 gets 26,810 positions for the same memory.**

## Measured on this machine, not quoted

- **LFM3 Q4_K_M: 360/400 = 90.0%** on BFCL v4 `simple_python` (temp 0, GGUF's
  own jinja template). Failure buckets: 21 args, 18 calls, 1 bad JSON. The
  card's aggregate is 71.39 over all BFCL categories; 90.0% on the easiest
  category is consistent with that, not evidence against it.
- **K2 Q4_K_M: no tool call.** A single BFCL case through `llama-server` with
  `tool_choice: auto` returned `tool_calls: null` and answered in prose. This is
  one case, not 400, and it is reported as a probe rather than a score.
  The mechanism is in the card: K2's default `tool_call_format` is `xml`, and
  `--tool-call-parser k2_horizon` is a vLLM/SGLang plugin. `llama.cpp` has no
  equivalent parser, so the XML never becomes a `tool_calls` array. K2's 64.6 is
  therefore unreachable in this runtime without writing that parser.

## Decision

**LFM3-1.7B is the model to target on this machine — by elimination, not by
merit.**

K2 is the better model by a wide margin on agentic coding (SWE-bench 65.6 vs
43.4), and that margin is real. But it is purchased with a reasoning budget of
32,768+ tokens per answer, which at 46.5 t/s is 11.7 minutes, on a card that
cannot hold its 512K context. And its tool-call path does not exist in
`llama.cpp` at all. A model whose rated configuration is unreachable is not a
candidate, regardless of its ceiling.

LFM3 is the model that works today: 90.0% tool-call accuracy measured here,
118.8 t/s, 22 KiB/token, 26,810 positions in the memory K2 spends on 4096.

## If Velox targets LFM3: what the port actually is

Surveyed against the current runner, not estimated from the outside.

| Requirement | Status |
|---|---|
| Name-based GGUF loader, Q4_K/Q6_K dequant | **exists**, model-agnostic |
| SwiGLU MLP GEMM (the dominant cost) | **exists** |
| RMSNorm | **exists** |
| Full attention, RoPE | **exists**, but full-dimension rotation with one fixed theta |
| Tied embeddings (`output.weight` → `token_embd.weight`) | **exists** — the loader already aliases them |
| Tokenizer | **exists** — `tokenizer.rs` loads any `tokenizer.json` |
| **Partial RoPE (64 of 128 dims; theta 1e6 full / 1e4 sliding)** | missing |
| **Sliding-window attention (window 256)** | missing — the kernel takes `pos`/`max_s` but has no lower bound |
| **Depthwise causal conv1d (kernel 7) with rolling state** | missing entirely; no conv code in the runner |
| **Sandwich norm** (norm after each sublayer, before the residual add) | missing — two extra launches |
| **Per-layer type dispatch** (13 conv / 5 sliding / 6 full) | missing — the loop is `layer < 36` with one body |

That is **four small kernels plus a dispatch**, not a new engine. The conv is a
7-tap depthwise filter over a 6-token rolling cache: 48 KiB per layer per
sequence, 624 KiB per sequence across all 13 conv layers, and ~28K FLOPs per
token per layer. It is cheaper than the attention it replaces.

Two real risks, both measurable:

1. **The 128k vocab `lm_head`.** 128,256 × 2048 = 263M parameters ≈ 15% of the
   weight stream, paid every token. Decode is weight-streaming bound, so this is
   15% of the floor before any other kernel runs. llama.cpp fuses the vocab GEMV
   with argmax; Velox must do the same or the decode ceiling drops.
2. **Per-tensor quant types.** The runner addresses the arena through hardcoded
   offsets from a generated constants file, and K2's layout assumes a particular
   per-tensor format mix. LFM3's GGUF has its own mix (embeddings and output
   often at a higher precision than the block weights) and its own tensor names.

## The blocker is not the port — it is prefill, and it is shared

Prefill arithmetic, 1024 tokens:

| | Time | FLOPs (2·N·T) | Achieved | vs FP32 CUDA peak |
|---|---:|---:|---:|---:|
| llama.cpp | 539 ms | 7.58 TFLOP | **14.1 TFLOP/s** | 1.63× |
| Velox | 8488 ms | 7.58 TFLOP | **0.89 TFLOP/s** | 0.10× |

The FP32 CUDA-core ceiling at this card's 2100 MHz max clock is
2048 × 2 × 2.1 GHz = **8.60 TFLOP/s**, and sustained is lower. llama.cpp's
14.1 TFLOP/s is *above* what the FP32 cores can do at all, which is proof it is
on tensor cores. Velox at 0.89 TFLOP/s is at 10% of the FP32 ceiling — the
signature of scalar Q4_K dequant with no tensor-core path.

That is confirmed directly from the binaries. `cuobjdump -sass` over
`tools/llama-cpp-cuda/ggml-cuda.dll` counts **164,632 `HMMA` and 122,544
`IMMA`** instructions; the same scan over Velox's runner counts **zero** of
either. The absence of `QMMA` (INT4 tensor cores) also shows ggml is not
multiplying Q4_K on INT4 hardware — it dequantizes to q8 and uses the INT8
path, which is what the `q8_1` activation quantization exists for.

The instruction stream explains why tuning this kernel cannot close the gap.
The `gate_up` k-loop body is **601 SASS instructions per 256 MACs — 2.35
instructions per MAC**:

| Instruction group | Count | Share |
|---|---:|---:|
| `FFMA` (the multiply-accumulate) | 256 | 42.6% |
| `FADD` + `FMUL` (Q4_K's `min·Σx` correction) | 208 | 34.6% |
| dequant (`LOP3`, `HADD2`, shifts) | 48 | 8.0% |
| address/index arithmetic | 51 | 8.5% |
| loads | 36 | 6.0% |

Two consequences. **Dequant is 8%**, so the five rejected SwiGLU variants
(int8 per-row, int8 per-64-group, half2 FP32-accumulate, half2 FP16-accumulate,
half2 inline conversion) were all optimizing 8% of the work — which is why two
of them were measurably slower. And **Q4_K's asymmetry costs 34.6%**, because
`scale·q + min` needs a separate `Σx` per token; ggml gets that for free from
the q8_1 block's `s` field.

Even at 100% issue efficiency, 2.35 instructions/MAC caps this kernel at
8.60 / 2.35 = **3.66 TFLOP/s**, so **3.85× of the 15.7× gap is provable from the
instruction mix alone**. The measured 0.89 is a further 4.1× lost to stalls,
which `ncu` cannot attribute on this machine (`ERR_NVGPUCTRPERM`).

The chunking hypothesis was tested and rejected on its structural prediction.
Halving the prefill chunk to 8 tokens doubles weight traffic, so a
weight-bandwidth-bound kernel would have run ~2× slower; it did not. Prefill is
instruction-bound, not memory-bound.

The exact percentage is not resolvable, and the earlier write-up of it was
overstated. Chunk 8 measured 7997/8022 ms while the chunk-16 reference of
8300 ms came from a different thermal window. Re-measured back to back today,
chunk 16 gives 10,541/10,670 ms on the refactored source and 10,600/10,690 ms on
the pre-refactor source, with `nvidia-smi` reporting 1740–1950 MHz sustained SM
clock at 69–74 °C. Absolute prefill time on this laptop therefore drifts ~27%
between windows. A 2× regression would still be unmistakable, which is why the
structural conclusion stands; a 4% delta is not measurable without a same-window
A/B, and any timing recorded here must carry the SM clock it was taken at.

**That kernel is the same for both models.** It is the gate_up/down/qkv GEMM.
Porting LFM3 does not touch it, and the gap does not shrink because the model is
smaller:

```
LFM3 prefill on Velox ≈ 206 ms × (8488 / 539) ≈ 3.2 s per 1024 tokens
```

At 26,810 tokens of context that is minutes of prefill for one prompt. That is
disqualifying for the workload LFM3 exists to serve.

## Recommendation

**Fix the GEMM first, then port.** Gate: K2 prefill within 2× of llama.cpp,
i.e. ≤1.1 s for 1024 tokens (currently 8.49 s). The port is cheap and bounded;
landing it on the one kernel that is 15.7× off would produce a second backend
that is correct and unusable.

**The counter-case is legitimate.** LFM3 is the better testbed for the GEMM
work: its prefill is 4× cheaper per token (0.20 vs 0.53 ms), and 13 of 24 layers
have no attention at all, so the MLP is a larger share of the work and the
measurement is cleaner. If the goal is to *use* the model rather than to win a
benchmark, port first — every GEMM improvement then lands on the model that
ships, instead of on a model that cannot run in its rated configuration.

What tips it: the GEMM fix is the only work that improves both models, and it is
the only place Velox is catastrophically behind rather than modestly ahead.

## Reproduction

```powershell
# Throughput and perplexity for all three LFM3 quants
python benchmarks\lfm3_quant_bench.py --reps 5
python benchmarks\lfm3_perplexity.py --chunks 26

# Tool-call accuracy (fetches BFCL v4 data on first run)
python benchmarks\fetch_bfcl_data.py
python benchmarks\bfcl_toolcall_eval.py --model Q4_K_M --temp 0
```
