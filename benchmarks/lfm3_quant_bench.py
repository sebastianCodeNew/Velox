"""Quant-level benchmark for LFM3-1.7B on the RTX 3050 Laptop.

Runs llama.cpp's llama-bench over a fixed matrix (prefill 512/1024, decode at
several KV depths) for each GGUF variant and prints one consolidated markdown
table. All numbers come from llama-bench's own timing; nothing is estimated.

Usage:
    python benchmarks/lfm3_quant_bench.py [--reps N]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "tools" / "llama-cpp-cuda" / "llama-bench.exe"

MODELS: dict[str, Path] = {
    "Q4_K_M": ROOT / "weights" / "lfm3_q4_k_m.gguf",
    "QAD-Q4_0": ROOT / "weights" / "lfm3_qad_q4_0.gguf",
    "Q6_K": ROOT / "weights" / "lfm3_q6_k.gguf",
}

# (label, prompt tokens, gen tokens, depth)
CASES: list[tuple[str, int, int, int]] = [
    ("pp512", 512, 0, 0),
    ("pp1024", 1024, 0, 0),
    ("tg128 d0", 0, 128, 0),
    ("tg128 d32", 0, 128, 32),
    ("tg128 d256", 0, 128, 256),
    ("tg128 d512", 0, 128, 512),
    ("tg128 d1024", 0, 128, 1024),
]

SIZE_RE = re.compile(r"([\d.]+)\s*(GiB|MiB)")
TPS_RE = re.compile(r"([\d.]+)")


@dataclass
class Result:
    tps: float
    model_size_mib: float = 0.0
    params_m: float = 0.0
    raw: str = field(default="")


def run_bench(model: Path, prompt: int, gen: int, depth: int, reps: int) -> Result:
    cmd = [
        str(BENCH),
        "-m", str(model),
        "-ngl", "99",
        "-p", str(prompt),
        "-n", str(gen),
        "-d", str(depth),
        "-r", str(reps),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    out = proc.stdout + proc.stderr
    for line in out.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        # cells: model, size, params, backend, ngl, test, t/s
        if len(cells) != 7 or cells[0] == "model":
            continue
        m = TPS_RE.match(cells[-1])
        if not m:
            continue
        size_mib = params_m = 0.0
        sm = SIZE_RE.search(cells[1])
        if sm:
            value, unit = float(sm.group(1)), sm.group(2)
            size_mib = value * 1024.0 if unit == "GiB" else value
        try:
            params_m = float(cells[2].split()[0])
        except (IndexError, ValueError):
            pass
        return Result(float(m.group(1)), size_mib, params_m, line)
    raise RuntimeError(f"no result parsed for {model.name} {prompt}/{gen}/{depth}\n{out[-2000:]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    args = ap.parse_args()

    missing = [n for n in args.models if not MODELS[n].exists()]
    if missing:
        print(f"missing weights: {missing}", file=sys.stderr)
        return 1

    data: dict[str, dict[str, Result]] = {}
    for name in args.models:
        path = MODELS[name]
        print(f"== {name} ({path.stat().st_size / 2**30:.3f} GiB) ==", flush=True)
        data[name] = {}
        for label, p, n, d in CASES:
            r = run_bench(path, p, n, d, args.reps)
            data[name][label] = r
            print(f"   {label:12s} {r.tps:9.2f} t/s", flush=True)

    print()
    header = "| Variant | Size | " + " | ".join(lbl for lbl, *_ in CASES) + " |"
    sep = "|---|---:|" + "---:|" * len(CASES)
    print(header)
    print(sep)
    for name in args.models:
        r0 = data[name][CASES[0][0]]
        cells = []
        for lbl, p, _n, _d in CASES:
            tps = data[name][lbl].tps
            if p:
                cells.append(f"{1000.0 * p / tps:.0f} ms")
            else:
                cells.append(f"{tps:.1f} tok/s")
        print(f"| {name} | {r0.model_size_mib:.0f} MiB | " + " | ".join(cells) + " |")

    print("\nRaw:")
    for name in args.models:
        for lbl, *_ in CASES:
            print(f"  {name:9s} {lbl:12s} {data[name][lbl].raw}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
