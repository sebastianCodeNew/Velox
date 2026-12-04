# Truncate an LFM3 GGUF to the first N layers (plus globals) so llama.cpp can
# emit the hidden state after N layers via llama_get_embeddings. Used to bisect
# the Velox port against llama.cpp layer by layer.
import struct, sys

def parse(path):
    f = open(path, "rb")
    def rd(fmt):
        sz = struct.calcsize(fmt); return struct.unpack(fmt, f.read(sz))[0]
    def rstr():
        n = rd("<Q"); return f.read(n)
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
            et = rd("<I"); n = rd("<Q"); return (et, [rval(et) for _ in range(n)])
        if t==10: return rd("<Q")
        if t==11: return rd("<q")
        if t==12: return rd("<d")
        raise ValueError(t)
    assert f.read(4) == b"GGUF"
    ver = rd("<I"); n_tensors = rd("<Q"); n_kv = rd("<Q")
    kv = []
    for _ in range(n_kv):
        k = rstr(); t = rd("<I"); v = rval(t); kv.append((k, t, v))
    tensors = []
    for _ in range(n_tensors):
        name = rstr(); nd = rd("<I"); dims = [rd("<Q") for _ in range(nd)]
        tt = rd("<I"); off = rd("<Q"); tensors.append((name, dims, tt, off))
    data_start = f.tell()
    pad = (32 - (data_start % 32)) % 32
    f.seek(data_start + pad)
    data = f.read()
    return ver, kv, tensors, data

def enc_str(b):
    return struct.pack("<Q", len(b)) + b

def enc_val(t, v):
    if t==0: return struct.pack("<B", v)
    if t==1: return struct.pack("<b", v)
    if t==2: return struct.pack("<H", v)
    if t==3: return struct.pack("<h", v)
    if t==4: return struct.pack("<I", v)
    if t==5: return struct.pack("<i", v)
    if t==6: return struct.pack("<f", v)
    if t==7: return struct.pack("<?", v)
    if t==8: return enc_str(v)
    if t==9:
        et, lst = v
        out = struct.pack("<I", et) + struct.pack("<Q", len(lst))
        for x in lst: out += enc_val(et, x)
        return out
    if t==10: return struct.pack("<Q", v)
    if t==11: return struct.pack("<q", v)
    if t==12: return struct.pack("<d", v)
    raise ValueError(t)

def write(path, ver, kv, tensors, data):
    f = open(path, "wb")
    f.write(b"GGUF"); f.write(struct.pack("<I", ver))
    f.write(struct.pack("<Q", len(tensors))); f.write(struct.pack("<Q", len(kv)))
    for k, t, v in kv:
        f.write(enc_str(k)); f.write(struct.pack("<I", t)); f.write(enc_val(t, v))
    for name, dims, tt, off in tensors:
        f.write(enc_str(name)); f.write(struct.pack("<I", len(dims)))
        for d in dims: f.write(struct.pack("<Q", d))
        f.write(struct.pack("<I", tt)); f.write(struct.pack("<Q", off))
    pos = f.tell()
    pad = (32 - (pos % 32)) % 32
    f.write(b"\x00" * pad)
    f.write(data)
    f.close()

src, dst, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
# `--swa-first` marks the first (conv) layer as sliding-window so llama.cpp's
# "LFM3 requires sliding window attention layers" check passes for N < 5.
# Conv layers never run attention, so this does not change their math.
patch_swa = len(sys.argv) > 4 and sys.argv[4] == "--swa-first"
ver, kv, tensors, data = parse(src)
# filter tensors: keep globals + layers < N
def layer_of(name):
    if isinstance(name, bytes): name = name.decode("utf-8", "replace")
    if name.startswith("blk."):
        p = 4
        while p < len(name) and name[p].isdigit(): p += 1
        return int(name[4:p])
    return -1
kept = [t for t in tensors if layer_of(t[0]) < 0 or layer_of(t[0]) < N]
# set block_count
kv2 = []
for k, t, v in kv:
    ks = k.decode("utf-8", "replace") if isinstance(k, bytes) else k
    if ks == "lfm3.block_count": v = N
    if t == 9 and ks in ("lfm3.attention.head_count_kv", "lfm3.attention.sliding_window_pattern"):
        et, lst = v; v = (et, lst[:N])
    kv2.append((k, t, v))
if patch_swa:
    for i, (k, t, v) in enumerate(kv2):
        ks = k.decode("utf-8", "replace") if isinstance(k, bytes) else k
        if ks == "lfm3.attention.sliding_window_pattern":
            et, lst = v
            lst = list(lst); lst[0] = True
            kv2[i] = (k, t, (et, lst))
# rebuild offsets, 32-aligned, in the kept order
off = 0
new_tensors = []
for name, dims, tt, _ in kept:
    n = 1
    for d in dims: n *= d
    # tensor byte size by type
    if tt == 0: sz = n * 4
    elif tt == 12: sz = (n // 256) * 144
    elif tt == 14: sz = (n // 256) * 210
    else: raise ValueError(tt)
    new_tensors.append((name, dims, tt, off))
    off += sz
    off = (off + 31) // 32 * 32
# build data blob
blob = bytearray(off)
for name, dims, tt, o in new_tensors:
    # find original
    orig = next(t for t in tensors if t[0] == name)
    n = 1
    for d in dims: n *= d
    sz = n*4 if tt==0 else (n//256)*144 if tt==12 else (n//256)*210
    blob[o:o+sz] = data[orig[3]:orig[3]+sz]
write(dst, ver, kv2, new_tensors, bytes(blob))
print(f"wrote {dst}: {len(new_tensors)} tensors, {N} layers, {off} data bytes")