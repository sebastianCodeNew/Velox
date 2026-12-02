"""Inspect a GGUF file: full metadata (no truncation) and the complete tensor table.

Written for the LFM3 port. The existing ``scripts/test_gguf_*`` tools truncate
arrays at ten elements and print only the first eight tensors, which is not
enough to derive a weight layout. This reads the whole file header and reports
everything, so an arena layout can be computed from the file instead of
hand-computed per model.

The tensor data region is never touched: only the header is read.

Usage:
    python tools/gguf_inspect.py weights/lfm3_q4_k_m.gguf
    python tools/gguf_inspect.py weights/lfm3_q4_k_m.gguf --json
    python tools/gguf_inspect.py weights/lfm3_q4_k_m.gguf --layers
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

# GGUF value type ids -> (struct format, size) for scalars.
SCALARS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # uint8
    1: ("<b", 1),   # int8
    2: ("<H", 2),   # uint16
    3: ("<h", 2),   # int16
    4: ("<I", 4),   # uint32
    5: ("<i", 4),   # int32
    6: ("<f", 4),   # float32
    7: ("<?", 1),   # bool
    10: ("<Q", 8),  # uint64
    11: ("<q", 8),  # int64
    12: ("<d", 8),  # float64
}
T_STRING = 8
T_ARRAY = 9

# GGML tensor type ids that matter for this model family.
TENSOR_TYPES: dict[int, tuple[str, float]] = {
    0: ("F32", 4.0),
    1: ("F16", 2.0),
    2: ("Q4_0", 18 / 32),
    3: ("Q4_1", 20 / 32),
    6: ("Q5_0", 22 / 32),
    7: ("Q5_1", 24 / 32),
    8: ("Q8_0", 34 / 32),
    10: ("Q2_K", 84 / 256),
    11: ("Q3_K", 110 / 256),
    12: ("Q4_K", 144 / 256),
    13: ("Q5_K", 176 / 256),
    14: ("Q6_K", 210 / 256),
    15: ("Q8_K", 292 / 256),
}


class Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def take(self, n: int) -> bytes:
        out = self.data[self.pos:self.pos + n]
        if len(out) != n:
            raise ValueError(f"truncated header at offset {self.pos}")
        self.pos += n
        return out

    def unpack(self, fmt: str) -> object:
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.take(size))[0]

    def string(self) -> str:
        n = self.unpack("<Q")
        return self.take(n).decode("utf-8", errors="replace")

    def value(self, vtype: int) -> object:
        if vtype == T_STRING:
            return self.string()
        if vtype == T_ARRAY:
            etype = self.unpack("<I")
            count = self.unpack("<Q")
            return [self.value(etype) for _ in range(count)]
        if vtype not in SCALARS:
            raise ValueError(f"unknown GGUF value type {vtype} at offset {self.pos}")
        fmt, _ = SCALARS[vtype]
        return self.unpack(fmt)


def tensor_nbytes(ttype: int, dims: list[int]) -> int | None:
    """Exact packed size in bytes, or None for a type we do not model."""
    if ttype not in TENSOR_TYPES:
        return None
    name, bits = TENSOR_TYPES[ttype]
    n = 1
    for d in dims:
        n *= d
    if name == "F32":
        return n * 4
    if name == "F16":
        return n * 2
    if name in ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0"):
        block = {"Q4_0": 32, "Q4_1": 32, "Q5_0": 32, "Q5_1": 32, "Q8_0": 32}[name]
        return (n // block) * int(bits * block)
    return (n // 256) * int(bits * 256)


def parse(path: Path) -> dict:
    raw = path.read_bytes()
    r = Reader(raw)
    magic = r.take(4)
    if magic != b"GGUF":
        raise SystemExit(f"{path}: not a GGUF file (magic {magic!r})")
    version = r.unpack("<I")
    tensor_count = r.unpack("<Q")
    kv_count = r.unpack("<Q")

    kv: dict[str, object] = {}
    for _ in range(kv_count):
        key = r.string()
        vtype = r.unpack("<I")
        kv[key] = r.value(vtype)

    tensors = []
    for _ in range(tensor_count):
        name = r.string()
        n_dims = r.unpack("<I")
        dims = [r.unpack("<Q") for _ in range(n_dims)]
        ttype = r.unpack("<I")
        offset = r.unpack("<Q")
        tensors.append({
            "name": name,
            "dims": dims,
            "type": ttype,
            "type_name": TENSOR_TYPES.get(ttype, (f"type{ttype}", 0.0))[0],
            "offset": offset,
            "nbytes": tensor_nbytes(ttype, dims),
        })

    alignment = int(kv.get("general.alignment", 32))
    header_end = r.pos
    data_start = header_end + (-header_end % alignment)

    return {
        "path": str(path),
        "version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "alignment": alignment,
        "header_end": header_end,
        "data_start": data_start,
        "kv": kv,
        "tensors": tensors,
    }


def layer_map(kv: dict) -> list[dict]:
    """Derive the per-layer attention type from the model's own metadata.

    LFM3 stores ``attention.head_count_kv`` per layer, where 0 means the layer
    has no attention (it is a short-conv layer), and
    ``attention.sliding_window_pattern`` as a per-layer boolean.
    """
    arch = str(kv.get("general.architecture", ""))
    n_layer = int(kv.get(f"{arch}.block_count", 0))
    kv_heads = kv.get(f"{arch}.attention.head_count_kv")
    sliding = kv.get(f"{arch}.attention.sliding_window_pattern")
    if not isinstance(kv_heads, list) or not isinstance(sliding, list):
        return []
    if len(kv_heads) != n_layer or len(sliding) != n_layer:
        raise SystemExit(
            f"per-layer arrays do not match block_count: "
            f"kv={len(kv_heads)} sliding={len(sliding)} blocks={n_layer}"
        )
    out = []
    for i, (h, sw) in enumerate(zip(kv_heads, sliding)):
        if h == 0:
            kind = "conv"
        elif sw:
            kind = "sliding"
        else:
            kind = "full"
        out.append({"layer": i, "kind": kind, "kv_heads": int(h), "sliding": bool(sw)})
    return out


def main() -> int:
    # Windows consoles default to a legacy codepage; GGUF metadata (chat
    # templates, token lists) is UTF-8 and must not crash the dump.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", type=Path)
    ap.add_argument("--json", action="store_true", help="emit the full header as JSON")
    ap.add_argument("--layers", action="store_true", help="print the derived layer map")
    args = ap.parse_args()

    info = parse(args.gguf)

    if args.json:
        print(json.dumps(info, indent=2))
        return 0

    print(f"{info['path']}")
    print(f"  version={info['version']}  tensors={info['tensor_count']}  "
          f"kv={info['kv_count']}  alignment={info['alignment']}  "
          f"data_start={info['data_start']}")

    arch = info["kv"].get("general.architecture", "?")
    print(f"  architecture={arch}")

    print("\nmetadata:")
    for key, value in info["kv"].items():
        if isinstance(value, list):
            shown = value if len(value) <= 32 else value[:32] + ["..."]
            print(f"  {key:46s} [{len(value)}] {shown}")
        elif isinstance(value, str) and len(value) > 80:
            print(f"  {key:46s} str[{len(value)}] {value[:60]!r}...")
        else:
            print(f"  {key:46s} {value}")

    lm = layer_map(info["kv"])
    if lm:
        counts: dict[str, int] = {}
        for e in lm:
            counts[e["kind"]] = counts.get(e["kind"], 0) + 1
        print(f"\nlayer map ({len(lm)} layers): " +
              ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
        if args.layers:
            for e in lm:
                print(f"  layer {e['layer']:2d}: {e['kind']:8s} kv_heads={e['kv_heads']}")

    # Tensor inventory: group by suffix so a layout can be derived.
    by_suffix: dict[str, list[dict]] = {}
    total_bytes = 0
    for t in info["tensors"]:
        suffix = t["name"].split(".", 2)[-1] if t["name"].startswith("blk.") else t["name"]
        by_suffix.setdefault(suffix, []).append(t)
        if t["nbytes"]:
            total_bytes += t["nbytes"]

    print("\ntensor inventory (name suffix -> count, types, bytes):")
    for suffix in sorted(by_suffix):
        group = by_suffix[suffix]
        types = sorted({t["type_name"] for t in group})
        nbytes = sum(t["nbytes"] or 0 for t in group)
        print(f"  {suffix:32s} n={len(group):3d}  {','.join(types):10s} "
              f"{nbytes/1024/1024:9.2f} MiB")

    unknown = [t for t in info["tensors"] if t["nbytes"] is None]
    if unknown:
        print(f"\nWARNING: {len(unknown)} tensors of unmodelled type:")
        for t in unknown[:8]:
            print(f"  {t['name']} type={t['type']} dims={t['dims']}")

    print(f"\ntotal tensor bytes: {total_bytes/1024/1024:.2f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
