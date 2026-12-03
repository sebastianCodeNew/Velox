# Compare llama.cpp N-layer final hidden states against the Velox numpy reference.
import numpy as np, sys

src = open("scripts/ref_all_layers.py").read().split("cur = emb[tokens]")[0]
exec(src)

emb = get("token_embd.weight")
on = get("output_norm.weight")
cur = emb[[597, 5205, 302, 3980, 355]].copy()
T = 5

def conv_layer(cur, il):
    prev = cur.copy()
    an = get(f"blk.{il}.attn_norm.weight"); pan = get(f"blk.{il}.post_attention_norm.weight")
    ip = get(f"blk.{il}.shortconv.in_proj.weight"); opj = get(f"blk.{il}.shortconv.out_proj.weight")
    cv = get(f"blk.{il}.shortconv.conv.weight")
    x = rms(cur, an); bcx = x @ ip.T
    b, c, xx = bcx[:, :2048], bcx[:, 2048:4096], bcx[:, 4096:]
    bx = b * xx; bxf = np.concatenate([np.zeros((6, 2048)), bx], 0); co = np.zeros_like(bx)
    for t in range(T): co[t] = (bxf[t:t+7] * cv).sum(0)
    return ffn(prev + rms((c * co) @ opj.T, pan), il)

for il in range(24):
    is_conv = il in (0,1,3,5,7,9,11,13,15,17,19,21,23)
    if is_conv:
        cur = conv_layer(cur, il)
    else:
        is_swa = il in (4,8,12,16,20)
        prev = cur.copy(); an = get(f"blk.{il}.attn_norm.weight"); pan = get(f"blk.{il}.post_attention_norm.weight")
        qw = get(f"blk.{il}.attn_q.weight"); kw = get(f"blk.{il}.attn_k.weight"); vw = get(f"blk.{il}.attn_v.weight")
        ow = get(f"blk.{il}.attn_output.weight"); gw = get(f"blk.{il}.attn_gate.weight")
        qn = get(f"blk.{il}.attn_q_norm.weight"); kn = get(f"blk.{il}.attn_k_norm.weight")
        x = rms(cur, an); q = (x @ qw.T).reshape(T,16,128); k = (x @ kw.T).reshape(T,4,128); v = (x @ vw.T).reshape(T,4,128)
        q = per_head_rms(q, qn); k = per_head_rms(k, kn)
        base = 1e4 if is_swa else 1e6
        for t in range(T):
            for i in range(64):
                th = t * (base ** (-2.0*i/128)) / rope_freqs[i]; c, s = np.cos(th), np.sin(th)
                x0 = q[t,:,i].copy(); x1 = q[t,:,i+64].copy(); q[t,:,i] = x0*c-x1*s; q[t,:,i+64] = x0*s+x1*c
                x0 = k[t,:,i].copy(); x1 = k[t,:,i+64].copy(); k[t,:,i] = x0*c-x1*s; k[t,:,i+64] = x0*s+x1*c
        attn = np.zeros((T,16,128))
        for t in range(T):
            lo = max(0, t-255) if is_swa else 0
            for h in range(16):
                kvh = h//4; sc = np.array([np.dot(q[t,h], k[i,kvh])/np.sqrt(128) for i in range(lo,t+1)])
                sc = np.exp(sc-sc.max()); sc /= sc.sum()
                attn[t,h] = sum(sc[i-lo]*v[i,kvh] for i in range(lo,t+1))
        gate = 1/(1+np.exp(-(x @ gw.T))); attn *= gate[:,:,None]
        cur = ffn(prev + rms((attn.reshape(T,2048)) @ ow.T, pan), il)
    if il+1 in (5,6,7,8,9,10):
        normed = rms(cur[-1], on)
        try:
            llama = np.fromfile(f"l{il+1}.bin.embd", dtype=np.float32)
            cos = float((normed*llama).sum()/(np.linalg.norm(normed)*np.linalg.norm(llama)))
            print(f"N={il+1} (after L{il}): cos {cos:.4f} max_abs {np.abs(normed-llama).max():.3e}")
        except Exception as e:
            print(f"N={il+1}: no dump ({e})")