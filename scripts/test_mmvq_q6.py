# Validates the Q6_K MMVQ formula (Q8_1 activation, 16-value scales) against
# llama.cpp's own Vcur-2 capture, whose input operator_norm-2 was also captured.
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

name = "blk.2.attn_v.weight"
dims, tt, off = tensors[name]
cols, rows = dims[0], dims[1]
nb = rows * (cols // 256)
raw = np.frombuffer(base, dtype=np.uint8, count=nb * 210, offset=off).reshape(nb, 210)
dv = np.frombuffer(raw[:, 208:210].copy().tobytes(), dtype=np.float16).astype(np.float32)
ql = raw[:, 0:128].astype(np.int32)
qh = raw[:, 128:192].astype(np.int32)
sc = raw[:, 192:208].astype(np.int8).astype(np.int32)

q6 = np.zeros((nb, 256), np.int32)
for n in range(2):
    for l in range(32):
        is_ = l // 16
        q1 = (ql[:, n * 64 + l] & 0xF) | ((qh[:, n * 32 + l] & 3) << 4)
        q2 = (ql[:, n * 64 + l + 32] & 0xF) | (((qh[:, n * 32 + l] >> 2) & 3) << 4)
        q3 = (ql[:, n * 64 + l] >> 4) | (((qh[:, n * 32 + l] >> 4) & 3) << 4)
        q4 = (ql[:, n * 64 + l + 32] >> 4) | (((qh[:, n * 32 + l] >> 6) & 3) << 4)
        q6[:, n * 128 + l] = q1
        q6[:, n * 128 + l + 32] = q2
        q6[:, n * 128 + l + 64] = q3
        q6[:, n * 128 + l + 96] = q4

x = np.fromfile("llama_dump/full.model.layers.{}.operator_norm-2.bin",
                dtype=np.float32).reshape(5, 2048)
ref = np.fromfile("llama_dump/full.Vcur-2.bin", dtype=np.float32).reshape(5, 512)


def q8_1(xrow):
    blocks = xrow.reshape(-1, 32)
    amax = np.abs(blocks).max(axis=1)
    dd = np.where(amax == 0.0, 0.0, amax / 127.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.trunc(blocks / dd[:, None] + np.copysign(0.5, blocks))
    q = np.nan_to_num(q, nan=0.0).astype(np.int32)
    return q, dd.astype(np.float16).astype(np.float32)


def f32_dequant():
    B = cols // 256
    q6b = q6.reshape(rows, B, 256)
    scb = sc.reshape(rows, B, 16)
    db = dv.reshape(rows, B)
    w = (db[:, :, None, None] * scb[:, :, :, None]
         * (q6b.reshape(rows, B, 16, 16) - 32))
    return w.reshape(rows, cols)


def gemm_q8(t):
    B = cols // 256
    q6b = q6.reshape(rows, B, 256)
    scb = sc.reshape(rows, B, 16)
    db = dv.reshape(rows, B)
    xq, xd = q8_1(x[t])
    out = np.zeros(rows, np.float32)
    for b in range(B):
        for k in range(8):
            q8 = xq[b * 8 + k]
            d8 = xd[b * 8 + k]
            wq = q6b[:, b, k * 32:(k + 1) * 32] - 32
            dot0 = (wq[:, :16] * q8[:16]).sum(axis=1)
            dot1 = (wq[:, 16:] * q8[16:]).sum(axis=1)
            out += db[:, b] * d8 * (dot0 * scb[:, b, 2 * k]
                                    + dot1 * scb[:, b, 2 * k + 1])
    return out


def cmp(tag, a, b):
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    cos = float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))
    print(f"{tag:32s} cos {cos:.9f} max_abs {np.abs(a - b).max():.3e}")


w = f32_dequant()
for t in range(5):
    cmp(f"F32 dequant, token {t}", w @ x[t], ref[t])
    cmp(f"Q8_1 16-scale, token {t}", gemm_q8(t), ref[t])
