import numpy as np, struct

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
pad = (32 - (data_start % 32)) % 32
f.seek(data_start + pad); data_start = f.tell()
base = f.read()

def fp16(b): return np.frombuffer(b, dtype=np.float16).astype(np.float32)
def scale_min(scales, h):
    if h < 4: return scales[:, h] & 63, scales[:, h+4] & 63
    return (scales[:, h+4] & 0xF) | ((scales[:, h-4] >> 6) << 4), (scales[:, h+4] >> 4) | ((scales[:, h] >> 6) << 4)
def dequant_q4k(dims, tt, off):
    cols, rows = dims[0], dims[1]; bpr = cols//256; nb = rows*bpr
    raw = np.frombuffer(base, dtype=np.uint8, count=nb*144, offset=off).reshape(nb,144)
    d = fp16(raw[:,0:2].copy())[:,None]; dmin = fp16(raw[:,2:4].copy())[:,None]
    scales = raw[:,4:16].astype(np.int32); qs = raw[:,16:144].astype(np.int32)
    out = np.zeros((nb,256), np.float32)
    for h in range(8):
        g=h//2; high=h%2; qb=qs[:,32*g:32*g+32]; q=(qb>>4) if high else (qb&0xF)
        sc,mn=scale_min(scales,h); out[:,32*h:32*h+32]=d*sc[:,None]*q-dmin*mn[:,None]
    return out.reshape(rows,cols)
def dequant_q6k(dims, tt, off):
    cols, rows = dims[0], dims[1]; bpr = cols//256; nb = rows*bpr
    raw = np.frombuffer(base, dtype=np.uint8, count=nb*210, offset=off).reshape(nb,210)
    d = fp16(raw[:,208:210].copy())[:,None]
    ql=raw[:,0:128].astype(np.int32); qh=raw[:,128:192].astype(np.int32); sc=raw[:,192:208].astype(np.int8).astype(np.int32)
    out=np.zeros((nb,256),np.float32)
    for n in range(2):
        for l in range(32):
            is_=l//16
            q1=(ql[:,n*64+l]&0xF)|((qh[:,n*32+l]&3)<<4)
            q2=(ql[:,n*64+l+32]&0xF)|(((qh[:,n*32+l]>>2)&3)<<4)
            q3=(ql[:,n*64+l]>>4)|(((qh[:,n*32+l]>>4)&3)<<4)
            q4=(ql[:,n*64+l+32]>>4)|(((qh[:,n*32+l]>>6)&3)<<4)
            out[:,n*128+l]=d[:,0]*sc[:,n*8+is_]*(q1-32)
            out[:,n*128+l+32]=d[:,0]*sc[:,n*8+is_+2]*(q2-32)
            out[:,n*128+l+64]=d[:,0]*sc[:,n*8+is_+4]*(q3-32)
            out[:,n*128+l+96]=d[:,0]*sc[:,n*8+is_+6]*(q4-32)
    return out.reshape(rows,cols)
def get(name):
    dims, tt, off = tensors[name]
    if tt==12: return dequant_q4k(dims,tt,off)
    if tt==14: return dequant_q6k(dims,tt,off)
    if tt==0:
        n=1
        for d in dims: n*=d
        # GGUF stores ne0 fastest, i.e. the reverse of numpy's row-major order:
        # dims [7, 2048] (7 taps, 2048 channels) is a (2048, 7) numpy array.
        return np.frombuffer(base,dtype=np.float32,count=n,offset=off).reshape(dims[::-1]).copy()
    raise ValueError(tt)
def rms(x,w,eps=1e-5): return x/np.sqrt((x*x).mean(-1,keepdims=True)+eps)*w

rope_freqs = get("rope_freqs.weight")
raw = np.fromfile("my_layers.bin", dtype=np.float32)
ref = raw.reshape(5, 24, 2048)
emb = get("token_embd.weight")
on = get("output_norm.weight")
tokens = [597, 5205, 302, 3980, 355]
T = 5

def per_head_rms(x, w):
    # x [T, H, 128]
    return x / np.sqrt((x*x).mean(-1, keepdims=True) + 1e-5) * w

def rope(x, is_swa):
    # x [T, H, 128]; positions 0..T-1
    base = 1e4 if is_swa else 1e6
    out = x.copy()
    for t in range(T):
        for i in range(64):
            ff = 1.0 if is_swa else rope_freqs[i]
            th = t * (base ** (-2.0*i/128)) / ff
            c, s = np.cos(th), np.sin(th)
            x0 = x[t,:,i]; x1 = x[t,:,i+64]
            out[t,:,i] = x0*c - x1*s
            out[t,:,i+64] = x0*s + x1*c
    return out

def ffn(cur, il):
    fn=get(f"blk.{il}.ffn_norm.weight"); pfn=get(f"blk.{il}.post_ffw_norm.weight")
    gw=get(f"blk.{il}.ffn_gate.weight"); uw=get(f"blk.{il}.ffn_up.weight"); dw=get(f"blk.{il}.ffn_down.weight")
    fi=rms(cur,fn); g=fi@gw.T; u=fi@uw.T; h=(g/(1+np.exp(-g)))*u; ff=h@dw.T
    return cur+rms(ff,pfn)

def attn_layer(cur, il, is_swa):
    prev=cur.copy()
    an=get(f"blk.{il}.attn_norm.weight"); qn=get(f"blk.{il}.attn_q_norm.weight"); kn=get(f"blk.{il}.attn_k_norm.weight")
    pan=get(f"blk.{il}.post_attention_norm.weight")
    qw=get(f"blk.{il}.attn_q.weight"); kw=get(f"blk.{il}.attn_k.weight"); vw=get(f"blk.{il}.attn_v.weight")
    gw=get(f"blk.{il}.attn_gate.weight"); ow=get(f"blk.{il}.attn_output.weight")
    x=rms(cur,an)
    q=(x@qw.T).reshape(T,16,128); k=(x@kw.T).reshape(T,4,128); v=(x@vw.T).reshape(T,4,128)
    q=per_head_rms(q,qn); k=per_head_rms(k,kn)
    q=rope(q,is_swa); k=rope(k,is_swa)
    scale=1.0/np.sqrt(128)
    attn=np.zeros((T,16,128))
    for t in range(T):
        lo=max(0,t-256+1) if is_swa else 0
        for h in range(16):
            kvh=h//4
            sc=np.array([np.dot(q[t,h],k[i,kvh])*scale for i in range(lo,t+1)])
            sc=np.exp(sc-sc.max()); sc/=sc.sum()
            attn[t,h]=sum(sc[i-lo]*v[i,kvh] for i in range(lo,t+1))
    gate=1/(1+np.exp(-(x@gw.T)))
    attn=attn*gate[:,:,None]
    op=attn.reshape(T,2048)@ow.T
    op=rms(op,pan)
    return ffn(prev+op, il)

cur = emb[tokens].copy()
for il in range(24):
    is_conv = il in (0,1,3,5,7,9,11,13,15,17,19,21,23)
    is_swa = il in (4,8,12,16,20)
    if is_conv:
        # reuse conv_layer from the conv script
        prev=cur.copy()
        an=get(f"blk.{il}.attn_norm.weight"); fn=get(f"blk.{il}.ffn_norm.weight")
        pan=get(f"blk.{il}.post_attention_norm.weight")
        in_proj=get(f"blk.{il}.shortconv.in_proj.weight"); out_proj=get(f"blk.{il}.shortconv.out_proj.weight")
        conv=get(f"blk.{il}.shortconv.conv.weight").T.copy()  # [7, 2048] tap-major
        x=rms(cur,an); bcx=x@in_proj.T; b,c,xx=bcx[:,:2048],bcx[:,2048:4096],bcx[:,4096:]
        bx=b*xx; state=np.zeros((6,2048)); bxf=np.concatenate([state,bx],0)
        co=np.zeros_like(bx)
        for t in range(T): co[t]=(bxf[t:t+7]*conv).sum(0)
        op=rms((c*co)@out_proj.T,pan); cur=ffn(prev+op, il)
        if il+1 in (2,5,6,7,8,9,10): np.array(cur,dtype=np.float32).tofile(f"n{il+1}.bin")
        d=np.abs(cur-ref[:,il]).max()
        print(f"layer {il:2d} conv  max_abs {d:.3e}")
    else:
        cur=attn_layer(cur, il, is_swa)
        if il+1 in (2,5,6,7,8,9,10): np.array(cur,dtype=np.float32).tofile(f"n{il+1}.bin")
        d=np.abs(cur-ref[:,il]).max()
        print(f"layer {il:2d} attn{' swa' if is_swa else '    '} max_abs {d:.3e}")