# Tests the hypothesis that llama.cpp's CUDA decode GEMV (MMVQ) quantizes the
# activation to Q8_1 and accumulates integer dots per 32-value block, rather
# than multiplying dequantized weights by F32 activations.
#
# Ground truth: llama.cpp's own ffn_gate-0 output captured by
# scripts/llama_layer_dump.cpp; input: its operator_norm-0 capture.
import numpy as np
import struct

path = "weights/lfm3_q4_k_m.gguf"
f = open(path, "rb")


def rd(fmt):
    sz = struct.calcsize(fmt)
    return struct.unpack(fmt, f.read(sz))[0]


def rstr():
    n = rd("<Q")
    return f.read(n).decode("utf-8", "replace")


def rval(t):
    if t == 0: return rd("<B")
    if t == 1: return rd("<b")
    if t == 2: return rd("<H")
    if t == 3: return rd("<h")
    if t == 4: return rd("<I")
    if t == 5: return rd("<i")
    if t == 6: return rd("<f")
    if t == 7: return rd("<?")
    if t == 8: return rstr()
    if t == 9:
        et = rd("<I"); n = rd("<Q")
        return [rval(et) for _ in range(n)]
    if t == 10: return rd("<Q")
    if t == 11: return rd("<q")
    if t == 12: return rd("<d")
    raise ValueError(t)


assert f.read(4) == b"GGUF"
rd("<I"); n_tensors = rd("<Q"); n_kv = rd("<Q")
for _ in range(n_kv):
    rstr(); rval(rd("<I"))
tensors = {}
for _ in range(n_tensors):
    name = rstr(); nd = rd("<I"); dims = [rd("<Q") for _ in range(nd)]
    tt = rd("<I"); off = rd("<Q")
    tensors[name] = (dims, tt, off)
data_start = f.tell()
f.seek(data_start + (32 - (data_start % 32)) % 32)
base = f.read()

name = "blk.0.ffn_gate.weight"
dims, tt, off = tensors[name]
cols, rows = dims[0], dims[1]
nb = rows * (cols // 256)
raw = np.frombuffer(base, dtype=np.uint8, count=nb * 144, offset=off).reshape(nb, 144)
d_h = np.frombuffer(raw[:, 0:2].copy().tobytes(), dtype=np.float16)[:, None]
dmin_h = np.frombuffer(raw[:, 2:4].copy().tobytes(), dtype=np.float16)[:, None]
d = d_h.astype(np.float32)
dmin = dmin_h.astype(np.float32)
scales = raw[:, 4:16].astype(np.int32)
qs = raw[:, 16:144].astype(np.int32)


def scale_min(scales, h):
    if h < 4:
        return scales[:, h] & 63, scales[:, h + 4] & 63
    return ((scales[:, h + 4] & 0xF) | ((scales[:, h - 4] >> 6) << 4),
            (scales[:, h + 4] >> 4) | ((scales[:, h] >> 6) << 4))


q4 = np.zeros((nb, 256), np.uint8)   # nibble values 0..15
sc = np.zeros((nb, 8), np.uint8)
mn = np.zeros((nb, 8), np.uint8)
for h in range(8):
    g = h // 2
    high = h % 2
    qb = qs[:, 32 * g:32 * g + 32]
    q4[:, 32 * h:32 * h + 32] = ((qb >> 4) if high else (qb & 0xF)).astype(np.uint8)
    a, b = scale_min(scales, h)
    sc[:, h] = a.astype(np.uint8)
    mn[:, h] = b.astype(np.uint8)
q4 = q4.reshape(rows, cols)
sc = sc.reshape(rows, 8 * (cols // 256))
mn = mn.reshape(rows, 8 * (cols // 256))
drow = d.reshape(rows, cols // 256)
dminrow = dmin.reshape(rows, cols // 256)

x = np.fromfile("llama_dump/full.model.layers.{}.ffn_norm-0.bin",
                dtype=np.float32).reshape(5, 2048)
ref = np.fromfile("llama_dump/full.ffn_gate-0.bin", dtype=np.float32).reshape(5, 7680)


def q8_1(xrow):
    """llama.cpp quantize_q8_1: per 32 values, d = amax/127, q = roundf(x/d),
    and the stored scale is fp16(d)."""
    blocks = xrow.reshape(-1, 32)
    amax = np.abs(blocks).max(axis=1)
    dd = np.where(amax == 0.0, 0.0, amax / 127.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.trunc(blocks / dd[:, None] + np.copysign(0.5, blocks))
    q = np.nan_to_num(q, nan=0.0).astype(np.int32)
    return q, dd.astype(np.float16).astype(np.float32)


def gemm_q8(t):
    q8, d8 = q8_1(x[t])                      # [64,32], [64]
    out = np.zeros(rows, np.float32)
    for blk in range(cols // 256):
        sumf_d = np.zeros(rows, np.float32)
        sumf_m = np.zeros(rows, np.float32)
        for h in range(8):
            q8h = q8[blk * 8 + h]
            dot1 = q4[:, blk * 256 + h * 32:blk * 256 + h * 32 + 32] @ q8h
            dot2 = int(q8h.sum())
            sumf_d += d8[blk * 8 + h] * (dot1.astype(np.float32) * sc[:, blk * 8 + h])
            sumf_m += d8[blk * 8 + h] * (dot2 * mn[:, blk * 8 + h].astype(np.int32)).astype(np.float32)
        out += drow[:, blk] * sumf_d - dminrow[:, blk] * sumf_m
    return out


def dequant_f32():
    nbk = cols // 256
    q4r = q4.reshape(rows, nbk, 8, 32).astype(np.float32)
    scr = sc.reshape(rows, nbk, 8)
    mnr = mn.reshape(rows, nbk, 8)
    w = (drow[:, :, None, None] * scr[:, :, :, None] * q4r
         - dminrow[:, :, None, None] * mnr[:, :, :, None])
    return w.reshape(rows, cols)


def cmp(tag, a, b):
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    cos = float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))
    print(f"{tag:34s} cos {cos:.9f} max_abs {np.abs(a - b).max():.3e}")


w = dequant_f32()
Wf = w @ x.T
for t in range(5):
    cmp(f"F32 dequant x, token {t}", Wf[:, t], ref[t])
    cmp(f"Q8_1 int dot, token {t}", gemm_q8(t), ref[t])
