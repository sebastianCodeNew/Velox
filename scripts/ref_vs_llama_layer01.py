# Compares numpy per-tensor stage outputs against llama.cpp's own dumps for
# layers 0 and 1 (conv layers), where divergence is now proven to begin.
#
# Usage: python scripts/ref_vs_llama_layer01.py
import numpy as np

src = open("scripts/ref_all_layers.py").read().split("cur = emb[tokens]")[0]
exec(src)

T = 5
tokens = [597, 5205, 302, 3980, 355]
PREFIX = "llama_dump/full"
layers = np.fromfile("my_layers.bin", dtype=np.float32).reshape(T, 24, 2048)


def dump(name):
    # ggml tensors are ne0-fastest; a [ne0, ne1] tensor reshaped to
    # (ne1, ne0) in numpy row-major has identical element order.
    return np.fromfile(f"{PREFIX}.{name}.bin", dtype=np.float32)


def cmp(tag, a, b):
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    cos = float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    print(f"{tag:40s} cos {cos:.7f} max_abs {np.abs(a - b).max():.3e}")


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
    op = rms((c * co) @ opj.T, pan)
    return prev + op, ffn(prev + op, il)


cur = emb[tokens].copy()
cmp("embd vs model.embed_tokens", cur, dump("model.embed_tokens").reshape(5, 2048))

for il in (0, 1):
    prev = cur.copy()
    an = get(f"blk.{il}.attn_norm.weight")
    pan = get(f"blk.{il}.post_attention_norm.weight")
    ip = get(f"blk.{il}.shortconv.in_proj.weight")
    opj = get(f"blk.{il}.shortconv.out_proj.weight")
    cv = get(f"blk.{il}.shortconv.conv.weight").T.copy()  # [7, 2048] tap-major
    x = rms(cur, an)
    cmp(f"[{il}] x vs operator_norm-{il}", x, dump(f"model.layers.{{}}.operator_norm-{il}"))
    bcx = x @ ip.T
    cmp(f"[{il}] in_proj vs in_proj-{il}", bcx, dump(f"model.layers.{{}}.conv.in_proj-{il}"))
    b, c, xx = bcx[:, :2048], bcx[:, 2048:4096], bcx[:, 4096:]
    bx = b * xx
    bxf = np.concatenate([np.zeros((6, 2048)), bx], 0)
    co = np.zeros_like(bx)
    for t in range(T):
        co[t] = (bxf[t:t + 7] * cv).sum(0)
    cmp(f"[{il}] conv out vs conv-{il}", co, dump(f"model.layers.{{}}.conv.conv-{il}"))
    prod = c * co
    o = prod @ opj.T
    cmp(f"[{il}] out_proj vs out_proj-{il}", o, dump(f"model.layers.{{}}.conv.out_proj-{il}"))
    post = rms(o, pan)
    cmp(f"[{il}] post vs post_operator_norm-{il}", post, dump(f"model.layers.{{}}.post_operator_norm-{il}"))
    fn = get(f"blk.{il}.ffn_norm.weight")
    fi = rms(prev + post, fn)
    cmp(f"[{il}] ffn_in vs ffn_norm-{il}", fi, dump(f"model.layers.{{}}.ffn_norm-{il}"))
    gw = get(f"blk.{il}.ffn_gate.weight")
    uw = get(f"blk.{il}.ffn_up.weight")
    dw = get(f"blk.{il}.ffn_down.weight")
    g = fi @ gw.T
    u = fi @ uw.T
    cmp(f"[{il}] ffn_gate vs ffn_gate-{il}", g, dump(f"ffn_gate-{il}"))
    cmp(f"[{il}] ffn_up vs ffn_up-{il}", u, dump(f"ffn_up-{il}"))
    h = (g / (1 + np.exp(-g))) * u
    cmp(f"[{il}] ffn_swiglu vs ffn_swiglu-{il}", h, dump(f"ffn_swiglu-{il}"))
    ff = h @ dw.T
    pfn = get(f"blk.{il}.post_ffw_norm.weight")
    postffn = rms(ff, pfn)
    cmp(f"[{il}] post_ffn vs post_ffn_norm-{il}", postffn, dump(f"model.layers.{{}}.post_ffn_norm-{il}"))
    cur = prev + post + postffn
    cmp(f"[{il}] l_out vs l_out-{il}", cur, dump(f"l_out-{il}"))
    cmp(f"[{il}] l_out vs velox layer {il}", cur, layers[:, il, :])
