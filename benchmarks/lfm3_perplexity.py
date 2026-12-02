"""Perplexity comparison for the LFM3-1.7B GGUF quant variants.

The corpus is frozen at ``benchmarks/corpus/lfm3_ppl_corpus.txt`` so the numbers
stay comparable over time: regenerating it from the live documentation set would
shift chunk boundaries every time a doc is added or edited, which silently moves
the perplexity of every variant. Pass ``--rebuild`` to regenerate it on purpose,
and record the new baseline if you do.

Same corpus, same context, same chunk count => the numbers are directly
comparable across quant levels of the same base model.

Usage:
    python benchmarks/lfm3_perplexity.py [--chunks N] [--ctx N] [--rebuild]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "tools" / "llama-cpp-cuda" / "llama-perplexity.exe"
CORPUS = ROOT / "benchmarks" / "corpus" / "lfm3_ppl_corpus.txt"

MODELS: dict[str, Path] = {
    "Q4_K_M": ROOT / "weights" / "lfm3_q4_k_m.gguf",
    "QAD-Q4_0": ROOT / "weights" / "lfm3_qad_q4_0.gguf",
    "Q6_K": ROOT / "weights" / "lfm3_q6_k.gguf",
}

PPL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*([\d.]+)\s*\+/-\s*([\d.]+)")

# The results document is deliberately excluded: a corpus that contains the
# numbers it is measuring is circular.
SOURCES = [
    "VELOX_CUDA_RTX3050_EMPIRICAL_BENCHMARK_REPORT.md",
    "VELOX_SOTA_ROOFLINE_BENCHMARK_REPORT.md",
]
EXCLUDE = {"lfm3_quant_selection.md"}


def build_corpus() -> str:
    paths = [ROOT / s for s in SOURCES]
    paths += [p for p in sorted((ROOT / "docs").glob("*.md")) if p.name not in EXCLUDE]
    parts: list[str] = []
    for path in paths:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        text = re.sub(r"```.*?```", " ", text, flags=re.S)   # drop fenced code
        text = re.sub(r"^\s*\|.*$", " ", text, flags=re.M)   # drop tables
        text = re.sub(r"[#*_`>\[\]()]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) > 200:
            parts.append(text)
    return "\n\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=26)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    if args.rebuild or not CORPUS.exists():
        corpus = build_corpus()
        if not corpus:
            print("corpus is empty", file=sys.stderr)
            return 1
        CORPUS.parent.mkdir(parents=True, exist_ok=True)
        CORPUS.write_text(corpus, encoding="utf-8")
        print(f"rebuilt corpus: {len(corpus)} chars", flush=True)

    corpus = CORPUS.read_text(encoding="utf-8")
    print(f"corpus: {CORPUS.relative_to(ROOT)} ({len(corpus)} chars)", flush=True)

    missing = [n for n, p in MODELS.items() if not p.exists()]
    if missing:
        print(f"missing weights: {missing}", file=sys.stderr)
        return 1

    print(f"\n| Variant | PPL (ctx={args.ctx}, {args.chunks} chunks) | 95% CI |", flush=True)
    print("|---|---:|---:|")
    for name, path in MODELS.items():
        cmd = [
            str(EXE), "-m", str(path), "-ngl", "99",
            "-f", str(CORPUS),
            "-c", str(args.ctx), "--chunks", str(args.chunks),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        out = proc.stdout + proc.stderr
        m = PPL_RE.search(out)
        if not m:
            print(f"| {name} | parse failed | - |")
            print("\n".join(out.splitlines()[-6:]), file=sys.stderr)
            continue
        ppl, ci = float(m.group(1)), float(m.group(2))
        print(f"| {name} | {ppl:.2f} | [{ppl - ci:.2f}, {ppl + ci:.2f}] |", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
