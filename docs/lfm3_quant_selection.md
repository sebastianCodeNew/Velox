# LFM3-1.7B quant selection on the RTX 3050 Laptop (4 GB)

Which GGUF quant variant should this machine run? Measured, not argued.

Hardware: NVIDIA GeForce RTX 3050 Laptop, 4095 MiB VRAM, compute capability 8.6.
Toolchain: `llama.cpp` build 12199 (`372dc5ca1`) with the CUDA backend.

## Method

- `benchmarks/lfm3_quant_bench.py` drives `llama-bench` over a fixed matrix,
  `-ngl 99`, 5 repetitions per case, one process at a time (no GPU contention).
- `benchmarks/lfm3_perplexity.py` runs `llama-perplexity` at `ctx=512`, 26 chunks
  over `benchmarks/corpus/lfm3_ppl_corpus.txt`, a corpus frozen from this
  repository's own prose (documentation plus the benchmark reports). It is frozen
  rather than regenerated because deriving it from the live doc set shifts chunk
  boundaries whenever a document is added, which silently moves every variant's
  perplexity. All variants see byte-identical input.
- Prefill is reported as wall time for the full prompt (`tokens / tokens_per_sec`),
  which is the same quantity as Velox's TTFT.
- Decode is `tg128` at increasing KV depth.

## Throughput

| Variant | Size | pp512 | pp1024 | tg d0 | tg d32 | tg d256 | tg d512 | tg d1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q4_K_M | 1044 MiB | 105 ms | 206 ms | 120.5 t/s | 121.0 t/s | 120.5 t/s | 119.2 t/s | 118.8 t/s |
| QAD-Q4_0 | 993 MiB | 101 ms | 202 ms | 131.1 t/s | 132.2 t/s | 131.5 t/s | 129.7 t/s | 129.0 t/s |
| Q6_K | 1352 MiB | 112 ms | 224 ms | 102.7 t/s | 103.1 t/s | 102.4 t/s | 101.7 t/s | 101.4 t/s |

Decode is flat with depth — the 22 KiB/token KV cache is not a factor at these
depths, which is the expected behaviour for a 11-attention-layer hybrid.

## Quality

| Variant | Perplexity | 95% CI |
|---|---:|---|
| Q4_K_M | 33.35 | [31.91, 34.79] |
| QAD-Q4_0 | 40.57 | [38.74, 42.39] |
| Q6_K | 31.61 | [30.24, 32.97] |

Perplexity is a proxy, so the two candidates were also measured on the task the
model is sold for. See the next section.

## Tool-call accuracy (BFCL v4 `simple_python`, 400 cases)

`benchmarks/bfcl_toolcall_eval.py` runs the 400 single-turn BFCL v4 cases through
`llama-server` with the GGUF's own jinja chat template and tool-call parser.
Scoring: exactly one call, exact function name, every provided argument must match
a ground-truth acceptable value, required arguments present, no hallucinated
arguments. Temperature 0.

| Variant | AST match | 95% CI | args | calls | bad json |
|---|---:|---|---:|---:|---:|
| Q4_K_M | 360/400 = **90.0%** | ±2.94 pp | 21 | 18 | 1 |
| Q6_K | 357/400 = 89.2% | ±3.04 pp | 23 | 18 | 2 |

Difference: **+0.75 pp in favour of Q4_K_M**, SE 2.16 pp, z = 0.35, p = 0.73.
There is no detectable accuracy difference between the two, and both fail on the
same buckets with near-identical counts.

**A 5.2% perplexity improvement produced no measurable task improvement.** The
failure buckets are identical in shape, so the errors are model behaviour, not
quantization damage. A representative `args` failure is `^` versus `**` notation:
the model emits `x^2` where the ground truth enumerates only `x**2`, and BFCL's
own AST checker fails those too.

Caveat on the absolute number: `simple_python` is the easiest BFCL v4 category
(single-turn, single call). The model card's headline BFCL V4 = 71.39 is an
aggregate over `multiple`, `parallel`, `irrelevance`, `live_*` and `multi_turn`,
which are materially harder. 90.0% on `simple` is consistent with ~71 overall; it
is not evidence of beating the card.

## Effective bandwidth (decode)

`bytes_per_token * tokens_per_second`, with the llama-bench reported size:

| Variant | Bytes/token | Decode | Effective BW |
|---|---:|---:|---:|
| Q4_K_M | 1.095 GB | 120.5 t/s | 131.9 GB/s |
| QAD-Q4_0 | 1.041 GB | 131.1 t/s | 136.6 GB/s |
| Q6_K | 1.418 GB | 102.7 t/s | 145.6 GB/s |

All three land in 132–146 GB/s, i.e. 69–76% of the ~192 GB/s theoretical peak of
this card. Decode is purely weight-streaming bound, so **decode speed is a
function of file size** and nothing else: the format-level differences between
Q4_K_M, Q4_0 and Q6_K do not produce a speed advantage per byte.

## Decision

**Q4_K_M.**

- **QAD-Q4_0 is rejected despite being the fastest.** It is 8.8% faster than
  Q4_K_M, but 21.6% worse in perplexity, and the confidence intervals do not
  overlap (38.74–42.39 vs 31.91–34.79). It is a checkpoint trained to recover
  *Q4_0* loss, and Q4_0 carries fewer bits of fidelity than Q4_K_M to begin with
  (single scale per 32 weights vs super-block scales plus 6-bit tensors). Speed
  does not buy back a 21.6% fidelity loss on a model sold for tool calling and
  structured output, where quantization damage surfaces first.
- **Q6_K is rejected, now on task evidence rather than proxy evidence.** It has
  the best perplexity (31.61, 5.2% under Q4_K_M) but scores 89.2% on BFCL
  `simple_python` against Q4_K_M's 90.0% — a difference of 0.75 pp with p = 0.73,
  i.e. none. Its perplexity advantage does not reach the task, while it costs
  14.8% of decode speed and 308 MiB. There is no longer a case for keeping it as
  a fallback: the accuracy check it was being held in reserve for has been run,
  and it did not win.
- **Q4_K_M sits at the knee:** 33.35 perplexity, 118.8 t/s at 1024 depth, and
  1044 MiB of weights.

VRAM was never the binding constraint: all three variants fit with more than
2 GiB to spare. The trade-off is fidelity against bandwidth, and bandwidth is
the scarce resource on this card.

## How this compares to the K2 baseline

Same card, same harness, both Q4_K_M:

| Metric | K2 Horizon 3.7B | LFM3-1.7B | Ratio |
|---|---:|---:|---:|
| Weights | 2.94 GiB | 1.02 GiB | 2.88× smaller |
| Prefill 1024 | 539 ms | 206 ms | 2.62× faster |
| Decode @d1024 | 46.5 t/s | 118.8 t/s | 2.56× faster |
| Prefill efficiency | 14.1 TFLOP/s | 17.2 TFLOP/s | +22% |
| Decode effective BW | 146.8 GB/s | 131.9 GB/s | −10% |

The honest decomposition:

- The **decode** advantage is essentially the size ratio (2.56× vs 2.88×), and
  LFM3 is actually *less* efficient per byte. The hybrid architecture contributes
  nothing to decode throughput here.
- The **prefill** advantage (2.62×) exceeds the parameter ratio (2.14×), so there
  is a real ~22% per-parameter gain from the 13 conv layers and 5 windowed
  attention layers removing work at 1024 context. That gain should widen with
  context, but it is not measured beyond 1024 here.

The durable architectural win is memory, not speed: 22 KiB/token of KV versus
144 KiB/token means the 576 MiB that buys K2 4096 positions buys LFM3 roughly
26,000 — which is what makes continuous batching cheap instead of a
context-splitting trade-off.

## Reproduction

```powershell
python benchmarks\lfm3_quant_bench.py --reps 5
python benchmarks\lfm3_perplexity.py --chunks 26
```
