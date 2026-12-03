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
        return np.frombuffer(base,dtype=np.float32,count=n,offset=off).reshape(dims).copy()
    raise ValueError(tt)
def rms(x,w,eps=1e-5): return x/np.sqrt((x*x).mean(-1,keepdims=True)+eps)*w

raw = np.fromfile("my_layers.bin", dtype=np.float32)
ref = raw.reshape(5, 24, 2048)   # [pos, layer, hidden]
emb = get("token_embd.weight")
tokens = [597, 5205, 302, 3980, 355]

def conv_layer(cur, il):
    prev = cur.copy()
    an=get(f"blk.{il}.attn_norm.weight"); fn=get(f"blk.{il}.ffn_norm.weight")
    pan=get(f"blk.{il}.post_attention_norm.weight"); pfn=get(f"blk.{il}.post_ffw_norm.weight")
    in_proj=get(f"blk.{il}.shortconv.in_proj.weight"); out_proj=get(f"blk.{il}.shortconv.out_proj.weight")
    conv=get(f"blk.{il}.shortconv.conv.weight")
    gw=get(f"blk.{il}.ffn_gate.weight"); uw=get(f"blk.{il}.ffn_up.weight"); dw=get(f"blk.{il}.ffn_down.weight")
    x=rms(cur,an); bcx=x@in_proj.T; b,c,xx=bcx[:,:2048],bcx[:,2048:4096],bcx[:,4096:]
    bx=b*xx; state=np.zeros((6,2048)); bxf=np.concatenate([state,bx],0)
    co=np.zeros_like(bx)
    for t in range(cur.shape[0]): co[t]=(bxf[t:t+7]*conv).sum(0)
    op=(c*co)@out_proj.T; op=rms(op,pan); cur=prev+op
    fi=rms(cur,fn); g=fi@gw.T; u=fi@uw.T; h=(g/(1+np.exp(-g)))*u; ff=h@dw.T; ff=rms(ff,pfn)
    return cur+ff

cur = emb[tokens].copy()
for il in range(24):
    if il in (0,1,3,5,7,9,11,13,15,17,19,21,23):
        cur = conv_layer(cur, il)
        d = np.abs(cur - ref[:,il]).max()
        print(f"layer {il:2d} conv  max_abs {d:.3e}")
    else:
        # attention layer: use the GPU's output as the next input (not verified here)
        cur = ref[:,il].copy()
        print(f"layer {il:2d} attn  (skipped)")