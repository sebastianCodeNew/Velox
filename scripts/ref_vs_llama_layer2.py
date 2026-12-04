# Compares the numpy layer-2 reference against llama.cpp's own per-tensor
# dumps (captured by scripts/llama_layer_dump.cpp with the trailing "-<il>"
# layer index parsed correctly).
#
# Usage:
#   python scripts/llama_layer_dump.py   # build/run separately, prefix llama_dump/full
#   python scripts/ref_vs_llama_layer2.py
import numpy as np

src = open("scripts/ref_all_layers.py").read().split("cur = emb[tokens]")[0]
exec(src)

T = 5
tokens = [597, 5205, 302, 3980, 355]
PREFIX = "llama_dump/full"
layers = np.fromfile("my_layers.bin", dtype=np.float32).reshape(T, 24, 2048)


def dump(name, shape):
    # ggml tensors are ne0-fastest; numpy row-major reshape is the same
    # element order for [ne0, ne1, ...] -> [..., ne1, ne0].
    a = np.fromfile(f"{PREFIX}.{name}.bin", dtype=np.float32)
    return a.reshape(shape)


def cmp(tag, a, b):
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    cos = float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))
    print(f"{tag:28s} cos {cos:.7f} max_abs {np.abs(a - b).max():.3e}")


def conv_layer(cur, il):
    prev = cur.copy()
    an = get(f"blk.{il}.attn_norm.weight")
    pan = get(f"blk.{il}.post_attention_norm.weight")
    ip = get(f"blk.{il}.shortconv.in_proj.weight")
    opj = get(f"blk.{il}.shortconv.out_proj.weight")
    cv = get(f"blk.{il}.shortconv.conv.weight").T.copy()  # [7, 2048] tap-major
    x = rms(cur, an)
    bcx = x @ ip.T
    b, c, xx = bcx[:, :2048], bcx[:, 2048:4096], bcx[:, 4096:]
    bx = b * xx
    bxf = np.concatenate([np.zeros((6, 2048)), bx], 0)
    co = np.zeros_like(bx)
    for t in range(T):
        co[t] = (bxf[t:t + 7] * cv).sum(0)
    return ffn(prev + rms((c * co) @ opj.T, pan), il)


cur = emb[tokens].copy()
cur = conv_layer(cur, 0)
cur = conv_layer(cur, 1)

il = 2
prev = cur.copy()
an = get(f"blk.{il}.attn_norm.weight")
pan = get(f"blk.{il}.post_attention_norm.weight")
qn = get(f"blk.{il}.attn_q_norm.weight")
kn = get(f"blk.{il}.attn_k_norm.weight")
qw = get(f"blk.{il}.attn_q.weight")
kw = get(f"blk.{il}.attn_k.weight")
vw = get(f"blk.{il}.attn_v.weight")
gw = get(f"blk.{il}.attn_gate.weight")
ow = get(f"blk.{il}.attn_output.weight")

x = rms(cur, an)
q_pre = x @ qw.T
k_pre = x @ kw.T
v_pre = x @ vw.T
q = per_head_rms(q_pre.reshape(T, 16, 128), qn)
k = per_head_rms(k_pre.reshape(T, 4, 128), kn)
q_r = rope(q, False)
k_r = rope(k, False)

scale = 1.0 / np.sqrt(128)
attn = np.zeros((T, 16, 128))
for t in range(T):
    for h in range(16):
        kvh = h // 4
        sc = np.array([np.dot(q_r[t, h], k_r[i, kvh]) * scale for i in range(0, t + 1)])
        sc = np.exp(sc - sc.max())
        sc /= sc.sum()
        attn[t, h] = sum(sc[i] * v_pre[i, kvh] for i in range(0, t + 1))
gate = 1.0 / (1.0 + np.exp(-(x @ gw.T)))
gated = attn * gate[:, :, None]
out_proj = gated.reshape(T, 2048) @ ow.T
post = rms(out_proj, pan)
l_out = ffn(prev + post, il)

cmp("x vs operator_norm-2", x, dump("model.layers.{}.operator_norm-2", (T, 2048)))
cmp("q_pre vs Qcur-2", q_pre, dump("Qcur-2", (T, 2048)))
cmp("k_pre vs Kcur-2", k_pre, dump("Kcur-2", (T, 512)))
cmp("v_pre vs Vcur-2", v_pre, dump("Vcur-2", (T, 512)))
cmp("q_norm vs q_layernorm-2", q, dump("model.layers.{}.self_attn.q_layernorm-2", (T, 16, 128)))
cmp("k_norm vs k_layernorm-2", k, dump("model.layers.{}.self_attn.k_layernorm-2", (T, 4, 128)))
cmp("attn vs attn_out-2", attn, dump("attn_out-2", (T, 2048)).reshape(T, 16, 128))
cmp("gate vs gate-2", gate, dump("model.layers.{}.self_attn.gate-2", (T, 16)))
cmp("out_proj vs out_proj-2", out_proj, dump("model.layers.{}.self_attn.out_proj-2", (T, 2048)))
cmp("post vs post_operator_norm-2", post, dump("model.layers.{}.post_operator_norm-2", (T, 2048)))
cmp("l_out vs l_out-2", l_out, dump("l_out-2", (T, 2048)))
cmp("l_out vs velox layer 2", l_out, layers[:, 2, :])
