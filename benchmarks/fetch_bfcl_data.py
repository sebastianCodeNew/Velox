"""Fetch the BFCL v4 single-turn data used by bfcl_toolcall_eval.py.

Downloads the ``simple_python`` questions and ground truth into ``eval/bfcl/``.
The files are not committed: they are third-party benchmark data, pinned here to
a specific upstream path so the evaluation is reproducible from a clean clone.

Usage:
    python benchmarks/fetch_bfcl_data.py
"""

from __future__ import annotations

import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval" / "bfcl"
BASE = ("https://raw.githubusercontent.com/ShishirPatil/gorilla/main/"
        "berkeley-function-call-leaderboard/bfcl_eval/data")

FILES = {
    "questions_simple_python.json": f"{BASE}/BFCL_v4_simple_python.json",
    "answers_simple_python.json": f"{BASE}/possible_answer/BFCL_v4_simple_python.json",
}


def fetch(url: str, dest: Path, attempts: int = 3) -> None:
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                dest.write_bytes(resp.read())
            return
        except (urllib.error.URLError, TimeoutError) as exc:
            last = exc
            print(f"  attempt {attempt}/{attempts} failed: {exc}", file=sys.stderr)
    raise SystemExit(f"could not download {url}: {last}")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        dest = OUT / name
        if dest.exists() and dest.stat().st_size > 1000:
            print(f"present {name} ({dest.stat().st_size} bytes)")
            continue
        print(f"fetch   {name}")
        fetch(url, dest)
        print(f"        {dest.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
