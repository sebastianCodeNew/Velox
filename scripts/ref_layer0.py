import numpy as np, struct, sys

path = "weights/lfm3_q4_k_m.gguf"
f = open(path, "rb")
def rd(fmt):
    sz = struct.calcsize(fmt); return struct.unpack(fmt, f.read(sz))[0]
def rstr():
    n = rd("<Q"); return f.read(n).decode("utf-8", "replace")
def rval(t):
    if t==0: return rd("<B")
    if t==1: return rd("<b")
    if t==2: return rd("<H")
    if t==3: return rd("<h")
    if t==4: return rd("<I")
    if t==5: return rd("<i")
    if t==6: return rd("<f")
    if t==7: return rd("<?")
    if t==8: return rstr()
    if t==9:
        et = rd("<I"); n = rd("<Q"); return [rval(et) for _ in range(n)]
    if t==10: return rd("<Q")
    if t==11: return rd("<q")
    if t==12: return rd("<d")
    raise ValueError(t)
assert f.read(4) == b"GGUF"
ver = rd("<I"); n_tensors = rd("<Q"); n_kv = rd("<Q")
kv = {}
for _ in range(n_kv):
    k = rstr(); t = rd("<I"); kv[k] = rval(t)
tensors = {}
for _ in range(n_tensors):
    name = rstr(); nd = rd("<I"); dims = [rd("<Q") for _ in range(nd)]
    tt = rd("<I"); off = rd("<Q")
    tensors[name] = (dims, tt, off)
data_start = f.tell()
# align to 32
align = 32
pad = (align - (data_start % align)) % align
f.seek(data_start + pad)
data_start = f.tell()
base = f.read()

def fp16(b):
    return np.frombuffer(b, dtype=np.float16).astype(np.float32)

def scale_min(scales, h):
    if h < 4:
        return scales[:, h] & 63, scales[:, h+4] & 63
    sc = (scales[:, h+4] & 0xF) | ((scales[:, h-4] >> 6) << 4)
    mn = (scales[:, h+4] >> 4) | ((scales[:, h] >> 6) << 4)
    return sc, mn

def dequant_q4k(dims, tt, off):
    cols, rows = dims[0], dims[1]
    bpr = cols // 256
    nb = rows * bpr
    raw = np.frombuffer(base, dtype=np.uint8, count=nb*144, offset=off).reshape(nb, 144)
    d = fp16(raw[:, 0:2].copy())[:, None]
    dmin = fp16(raw[:, 2:4].copy())[:, None]
    scales = raw[:, 4:16].astype(np.int32)
    qs = raw[:, 16:144].astype(np.int32)
    out = np.zeros((nb, 256), dtype=np.float32)
    for h in range(8):
        g = h // 2; high = h % 2
        qb = qs[:, 32*g:32*g+32]
        q = (qb >> 4) if high else (qb & 0xF)
        sc, mn = scale_min(scales, h)
        out[:, 32*h:32*h+32] = d * sc[:, None] * q - dmin * mn[:, None]
    return out.reshape(rows, cols)

def dequant_q6k(dims, tt, off):
    cols, rows = dims[0], dims[1]
    bpr = cols // 256
    nb = rows * bpr
    raw = np.frombuffer(base, dtype=np.uint8, count=nb*210, offset=off).reshape(nb, 210)
    d = fp16(raw[:, 208:210].copy())[:, None]
    ql = raw[:, 0:128].astype(np.int32)
    qh = raw[:, 128:192].astype(np.int32)
    sc = raw[:, 192:208].astype(np.int8).astype(np.int32)
    out = np.zeros((nb, 256), dtype=np.float32)
    for n in range(2):
        for l in range(32):
            is_ = l // 16
            q1 = (ql[:, n*64+l] & 0xF) | ((qh[:, n*32+l] & 3) << 4)
            q2 = (ql[:, n*64+l+32] & 0xF) | (((qh[:, n*32+l] >> 2) & 3) << 4)
            q3 = (ql[:, n*64+l] >> 4) | (((qh[:, n*32+l] >> 4) & 3) << 4)
            q4 = (ql[:, n*64+l+32] >> 4) | (((qh[:, n*32+l] >> 6) & 3) << 4)
            out[:, n*128+l] = d[:,0] * sc[:, n*8+is_] * (q1-32)
            out[:, n*128+l+32] = d[:,0] * sc[:, n*8+is_+2] * (q2-32)
            out[:, n*128+l+64] = d[:,0] * sc[:, n*8+is_+4] * (q3-32)
            out[:, n*128+l+96] = d[:,0] * sc[:, n*8+is_+6] * (q4-32)
    return out.reshape(rows, cols)

def get(name):
    dims, tt, off = tensors[name]
    if tt == 12: return dequant_q4k(dims, tt, off)
    if tt == 14: return dequant_q6k(dims, tt, off)
    if tt == 0:
        n = 1
        for d in dims: n *= d
        return np.frombuffer(base, dtype=np.float32, count=n, offset=off).reshape(dims).copy()
    raise ValueError(tt)

def rms(x, w, eps=1e-5):
    return x / np.sqrt((x*x).mean(-1, keepdims=True) + eps) * w

# 5-token prefill, layer 0 only.
tokens = [597, 5205, 302, 3980, 355]
emb = get("token_embd.weight")
cur = emb[tokens].copy()  # [5,2048]
prev = cur.copy()
an = get("blk.0.attn_norm.weight")
fn = get("blk.0.ffn_norm.weight")
pan = get("blk.0.post_attention_norm.weight")
pfn = get("blk.0.post_ffw_norm.weight")
in_proj = get("blk.0.shortconv.in_proj.weight")   # [6144,2048]
out_proj = get("blk.0.shortconv.out_proj.weight") # [2048,2048]
conv = get("blk.0.shortconv.conv.weight")         # [7,2048]
gate_w = get("blk.0.ffn_gate.weight")             # [7680,2048]
up_w = get("blk.0.ffn_up.weight")
down_w = get("blk.0.ffn_down.weight")             # [2048,7680]

x = rms(cur, an)  # [5,2048]
bcx = x @ in_proj.T  # [5,6144]
b, c, xx = bcx[:, :2048], bcx[:, 2048:4096], bcx[:, 4096:]
bx = b * xx  # [5,2048]
# causal conv with state (6 zeros) prepended per sequence
state = np.zeros((6, 2048))
bx_full = np.concatenate([state, bx], axis=0)  # [11,2048]; token t uses rows t..t+6
conv_out = np.zeros_like(bx)
for t in range(5):
    conv_out[t] = (bx_full[t:t+7] * conv).sum(0)
y = c * conv_out
op = y @ out_proj.T  # [5,2048]
op = rms(op, pan)
cur = prev + op
ffn_in = rms(cur, fn)
g = ffn_in @ gate_w.T
u = ffn_in @ up_w.T
h = (g / (1.0 + np.exp(-g))) * u
ffn = h @ down_w.T
ffn = rms(ffn, pfn)
cur = cur + ffn

raw = np.fromfile("my_layers.bin", dtype=np.float32)
gpu_emb = raw[:2048]
ref = raw[2048:].reshape(24, 4, 2048)
print("emb max_abs", np.abs(emb[355]-gpu_emb).max())
i = int(np.abs(emb[355]-gpu_emb).argmax())
print("emb worst", i, emb[355][i], gpu_emb[i])
for name, arr in [("attn_norm", x[-1]), ("op", op[-1]), ("ffn", ffn[-1]), ("cur", cur[-1])]:
    pass
print("attn_norm max_abs", np.abs(x[-1]-ref[0,0]).max())
print("op max_abs", np.abs(op[-1]-ref[0,1]).max())
print("ffn max_abs", np.abs(ffn[-1]-ref[0,2]).max())
print("cur max_abs", np.abs(cur[-1]-ref[0,3]).max())
print("cpu op[0..3]", op[-1][:4], "gpu", ref[0,1][:4])
print("cpu ffn[0..3]", ffn[-1][:4], "gpu", ref[0,2][:4])