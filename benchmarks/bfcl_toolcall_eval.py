"""BFCL v4 single-turn tool-call accuracy for LFM3-1.7B GGUF variants.

Runs the BFCL v4 ``simple_python`` category (400 single-turn cases) through
``llama-server`` with the GGUF's own jinja chat template and tool-call parser,
then scores each response AST-style.

Scoring rules (documented so the number is interpretable):
  * exactly one tool call must be emitted;
  * the function name must match the ground truth exactly;
  * every argument present in the response must appear in the ground truth and
    match one of its acceptable values;
  * every *required* argument must be present;
  * numbers compare numerically (10 == 10.0), booleans compare as booleans,
    strings compare after strip(). No case folding, no fuzzy matching.

This is an independent reimplementation of BFCL's AST check, not the official
harness, so the score is reported as "AST match under the rules above" rather
than as an official BFCL number.

BFCL's schemas use Python type names (``dict``, ``float``) which llama-server's
JSON-schema parser rejects, so they are converted to JSON Schema on the way in.

Usage:
    python benchmarks/bfcl_toolcall_eval.py [--limit N] [--temp T]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT / "tools" / "llama-cpp-cuda" / "llama-server.exe"
DATA = ROOT / "eval" / "bfcl"

MODELS: dict[str, Path] = {
    "Q4_K_M": ROOT / "weights" / "lfm3_q4_k_m.gguf",
    "Q6_K": ROOT / "weights" / "lfm3_q6_k.gguf",
}

TYPE_MAP = {
    "dict": "object",
    "list": "array",
    "tuple": "array",
    "float": "number",
    "int": "integer",
    "str": "string",
    "bool": "boolean",
    "set": "array",
}


def to_json_schema(node: object) -> object:
    """Convert BFCL's Python-flavoured schema to JSON Schema."""
    if isinstance(node, dict):
        out: dict[str, object] = {}
        for k, v in node.items():
            if k == "type" and isinstance(v, str):
                mapped = TYPE_MAP.get(v, v)
                if mapped == "any":
                    continue
                out[k] = mapped
            elif k == "properties" and isinstance(v, dict):
                out[k] = {pk: to_json_schema(pv) for pk, pv in v.items()}
            elif k in ("items", "additionalProperties") and isinstance(v, dict):
                out[k] = to_json_schema(v)
            else:
                out[k] = to_json_schema(v) if isinstance(v, (dict, list)) else v
        if "properties" in out and "type" not in out:
            out["type"] = "object"
        return out
    if isinstance(node, list):
        return [to_json_schema(x) for x in node]
    return node


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def norm(value: object) -> object:
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        return ("num", float(value))
    if isinstance(value, str):
        s = value.strip()
        low = s.lower()
        if low in ("true", "false"):
            return ("bool", low == "true")
        return ("str", s)
    if isinstance(value, list):
        return ("list", [norm(v) for v in value])
    if isinstance(value, dict):
        return ("dict", {k: norm(v) for k, v in sorted(value.items())})
    return ("other", value)


def args_match(provided: dict, ground_truth: dict, required: list[str]) -> bool:
    for name, acceptable in ground_truth.items():
        if name not in provided:
            if name in required:
                return False
            continue
        if norm(provided[name]) not in [norm(a) for a in acceptable]:
            return False
    return not (set(provided) - set(ground_truth))


def wait_healthy(port: int, timeout_s: int = 180) -> bool:
    for _ in range(timeout_s):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            return True
        except Exception:
            time.sleep(1)
    return False


def score_case(port: int, case: dict, truth: dict, temperature: float) -> tuple[bool, str]:
    funcs = case["function"]
    tools = [{"type": "function", "function": {**f, "parameters": to_json_schema(f["parameters"])}}
             for f in funcs]
    body = json.dumps({
        "messages": case["question"][0],
        "tools": tools,
        "tool_choice": "auto",
        "temperature": temperature,
        "max_tokens": 768,
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        resp = json.loads(urllib.request.urlopen(req, timeout=180).read())
    except urllib.error.HTTPError as exc:
        return False, f"http {exc.code}"

    calls = resp["choices"][0]["message"].get("tool_calls") or []
    if len(calls) != 1:
        return False, f"calls={len(calls)}"

    fn = calls[0]["function"]
    name = fn.get("name")
    raw_args = fn.get("arguments")
    try:
        provided = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
    except json.JSONDecodeError:
        return False, "bad json args"

    gt_list = truth["ground_truth"]
    if not gt_list:
        return False, "no gt"
    gt = gt_list[0]
    if name not in gt:
        return False, f"name={name}"
    required = next((f.get("parameters", {}).get("required", []) for f in funcs
                     if f["name"] == name), [])
    if not args_match(provided, gt[name], required):
        return False, "args"
    return True, "ok"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="0 = all cases")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--model", default="Q4_K_M", choices=list(MODELS))
    ap.add_argument("--port", type=int, default=8199)
    args = ap.parse_args()

    cases = load_jsonl(DATA / "questions_simple_python.json")
    truths = {t["id"]: t for t in load_jsonl(DATA / "answers_simple_python.json")}
    if args.limit:
        cases = cases[: args.limit]

    log = open(ROOT / "eval" / "bfcl" / "server.log", "w", encoding="utf-8")
    srv = subprocess.Popen(
        [str(SERVER), "-m", str(MODELS[args.model]), "-ngl", "99",
         "-c", "4096", "--port", str(args.port), "--no-webui"],
        stdout=log, stderr=subprocess.STDOUT)
    try:
        if not wait_healthy(args.port):
            print("server failed to start", file=__import__("sys").stderr)
            return 1
        ok = 0
        fails: dict[str, int] = {}
        started = time.time()
        for i, case in enumerate(cases, 1):
            passed, reason = score_case(args.port, case, truths[case["id"]], args.temp)
            ok += passed
            if not passed:
                fails[reason.split("=")[0]] = fails.get(reason.split("=")[0], 0) + 1
            if i % 25 == 0 or i == len(cases):
                print(f"  {i}/{len(cases)}  acc={ok / i:.3f}  {time.time() - started:.0f}s", flush=True)
        print(f"\n{args.model}: {ok}/{len(cases)} = {ok / len(cases):.1%} AST match (temp={args.temp})")
        if fails:
            print("failures:", ", ".join(f"{k}={v}" for k, v in sorted(fails.items(), key=lambda x: -x[1])))
        return 0
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=20)
        except Exception:
            srv.kill()
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
