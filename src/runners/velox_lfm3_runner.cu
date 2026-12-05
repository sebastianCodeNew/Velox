// Velox LFM3 runner: end-to-end decode over the native weight layout.
//
// Loads weights/lfm3_q4_k_m.gguf, uploads every tensor once, then runs the
// 24-layer decode loop one token at a time:
//
//   prev = cur
//   cur  = rms_norm(cur, attn_norm)
//   cur  = shortconv(cur)  or  attention(cur)        (updates KV / conv state)
//   cur  = rms_norm(cur, post_attention_norm)         if present
//   cur  = prev + cur
//   cur  = rms_norm(cur, ffn_norm)
//   cur  = ffn(cur)                                   (SwiGLU)
//   cur  = rms_norm(cur, post_ffw_norm)               if present
//   cur  = cur + ffn
//
// then output_norm and the tied Q6_K head. Decode is B=1: every projection is
// a GEMV. This is the production path.
//
// Build: powershell -ExecutionPolicy Bypass -File scripts\build_lfm3_runner.ps1
// Run:   velox_lfm3_runner.exe --tokens 1,2,3 --steps 8
//        velox_lfm3_runner.exe --tokens 1,2,3 --dump-logits out.bin

#include "velox_gguf.h"
#include "velox_lfm3_layout.h"
#include "velox_lfm3_q8_1.cuh"
#include "velox_lfm3_gemv.cuh"
#include "velox_lfm3_gemv_q6k.cuh"
#include "velox_lfm3_shortconv.cuh"
#include "velox_lfm3_attn.cuh"
#include "velox_lfm3_swiglu.cuh"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

#define N_EMBD   2048
#define N_HEAD   16
#define N_KV     4
#define HEAD_DIM 128
#define N_FF     7680
#define N_LAYER  24
#define VOCAB    128000
#define D_CONV   7
#define MAX_SEQ  4096

struct DevTensor {
    uint8_t* words = nullptr;
    uint8_t* params = nullptr;
    float* f32 = nullptr;
    size_t words_bytes = 0, params_bytes = 0, f32_bytes = 0;
};

static DevTensor g_dev[512];

static __half *g_kvcache;
static float *g_convstate;
static float *g_prev, *g_cur, *g_norm, *g_op, *g_ffn, *g_bcx, *g_y;
static float *g_q, *g_k, *g_v, *g_attn, *g_gate, *g_logits;
static float *g_ffn_gate, *g_ffn_up, *g_ffn_h;
static double g_weight_bytes = 0.0;  // bytes of quantized weights streamed per decode step
static int8_t* g_xq;   // Q8_1 quants for the current GEMV input (max N_FF)
static __half* g_xd;   // Q8_1 fp16 scales, one per 32 values
// Dedicated batched-prefill scratch (N<=8); decode path untouched.
static float *g_p_cur, *g_p_norm, *g_p_prev, *g_p_op, *g_p_y, *g_p_attn, *g_p_gate;
static float *g_p_ffn, *g_p_ffn_gate, *g_p_ffn_up, *g_p_ffn_h;
static int8_t *g_p_xq;
static __half *g_p_xd;
static int* g_p_rows;

static void die(const char* m) { fprintf(stderr, "%s\n", m); exit(2); }

static void upload_all(const Win32GgufMap* map, const VeloxLfm3Layout* L) {
    for (uint32_t t = 0; t < L->tensor_count; ++t) {
        const VeloxLfm3Tensor* lt = &L->tensors[t];
        const GgufTensorEntry* ge = win32_gguf_find_tensor(map, lt->name);
        if (!ge) die("tensor lookup failed");
        const uint8_t* src = map->base_ptr + map->tensor_data_start + ge->offset;
        DevTensor& d = g_dev[t];
        const int cols = (int)lt->cols, rows = (int)lt->rows;
        if (lt->family == VELOX_LFM3_FAMILY_Q4K_WORDS) {
            const size_t blocks = (size_t)rows * (cols / 256);
            d.words_bytes = blocks * 256; d.params_bytes = blocks * 20;
            g_weight_bytes += (double)(d.words_bytes + d.params_bytes);
            cudaMalloc(&d.words, d.words_bytes);
            cudaMalloc(&d.params, d.params_bytes);
            std::vector<uint8_t> hw(d.words_bytes), hp(d.params_bytes), htemp(blocks * 128);
            for (size_t b = 0; b < blocks; ++b)
                velox_lfm3_q4k_split_block(src + b * 144, htemp.data() + b * 128, hp.data() + b * 20);
            for (size_t b = 0; b < blocks; ++b) {
                const uint8_t* srcb = htemp.data() + b * 128;
                for (int lane = 0; lane < 32; ++lane) {
                    const int h = lane >> 2;
                    const int sub = lane & 3;
                    const int g = h >> 1;
                    size_t dst_off = ((size_t)lane * blocks + b) * 8;
                    size_t src_off = g * 32 + sub * 8;
                    for (int i = 0; i < 8; ++i) hw[dst_off + i] = srcb[src_off + i];
                }
            }
            cudaMemcpy(d.words, hw.data(), d.words_bytes, cudaMemcpyHostToDevice);
            cudaMemcpy(d.params, hp.data(), d.params_bytes, cudaMemcpyHostToDevice);
        } else if (lt->family == VELOX_LFM3_FAMILY_Q6K) {
            d.words_bytes = (size_t)rows * (cols / 256) * 210;
            g_weight_bytes += (double)d.words_bytes;
            cudaMalloc(&d.words, d.words_bytes);
            cudaMemcpy(d.words, src, d.words_bytes, cudaMemcpyHostToDevice);
        } else {
            d.f32_bytes = (size_t)rows * cols * sizeof(float);
            g_weight_bytes += (double)d.f32_bytes;
            cudaMalloc(&d.f32, d.f32_bytes);
            cudaMemcpy(d.f32, src, d.f32_bytes, cudaMemcpyHostToDevice);
        }
    }
}

static int tindex(const VeloxLfm3Layout* L, int layer, int role) {
    const VeloxLfm3Tensor* t = velox_lfm3_role_tensor(L, layer, role);
    return t ? (int)(t - L->tensors) : -1;
}
static int gindex(const VeloxLfm3Layout* L, int role) {
    const VeloxLfm3Tensor* t = velox_lfm3_global_tensor(L, role);
    return t ? (int)(t - L->tensors) : -1;
}
static uint8_t* tw(const VeloxLfm3Layout* L, int layer, int role) { int i = tindex(L, layer, role); return i < 0 ? nullptr : g_dev[i].words; }
static uint8_t* tp(const VeloxLfm3Layout* L, int layer, int role) { int i = tindex(L, layer, role); return i < 0 ? nullptr : g_dev[i].params; }
static float* tf(const VeloxLfm3Layout* L, int layer, int role) { int i = tindex(L, layer, role); return i < 0 ? nullptr : g_dev[i].f32; }
static float* gf(const VeloxLfm3Layout* L, int role) { int i = gindex(L, role); return i < 0 ? nullptr : g_dev[i].f32; }

// Quantize one activation row to Q8_1 in the shared decode scratch. Every
// projection input in the graph is a multiple of 32 floats wide.
static void quantize_act(const float* x, int n) {
    const int blocks = n / VELOX_LFM3_Q8_1_BLOCK;
    velox_lfm3_quantize_q8_1_kernel<<<(blocks + 7) / 8, 256>>>(x, g_xq, g_xd, n);
}

// RMSNorm over n (<= 2048) elements, one block of 1024 threads (2 elements each).
__global__ void __launch_bounds__(1024) rms_norm_kernel(const float* x, const float* w, float* out, int n, float eps) {
    const int t = threadIdx.x;  // 0..1023
    __shared__ float s[32];
    __shared__ float rms;
    const float v0 = x[t];
    const float v1 = (n > 1024) ? x[t + 1024] : 0.0f;
    float sq = v0 * v0 + v1 * v1;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
    if ((t & 31) == 0) s[t >> 5] = sq;
    __syncthreads();
    if (t == 0) {
        float sum = 0.0f;
        for (int i = 0; i < 32; ++i) sum += s[i];
        rms = sqrtf(sum / (float)n + eps);
    }
    __syncthreads();
    out[t] = (v0 / rms) * w[t];
    if (n > 1024) out[t + 1024] = (v1 / rms) * w[t + 1024];
}

__global__ void add_kernel(const float* a, const float* b, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

// Diagnostic tensor dump (named like llama.cpp's graph callback tensors) so
// every intermediate can be diffed against llama_layer_dump output. Gated by
// --dump-debug; never touched on the production path.
static int g_dbg_layer = -1;

static void debug_dump(const char* dir, int pos, const char* name, const float* dev, int n) {
    if (!dir) return;
    char path[1024];
    if (g_dbg_layer >= 0)
        snprintf(path, sizeof(path), "%s/p%d.l%02d.%s.bin", dir, pos, g_dbg_layer, name);
    else
        snprintf(path, sizeof(path), "%s/p%d.%s.bin", dir, pos, name);
    std::vector<float> h((size_t)n);
    cudaMemcpy(h.data(), dev, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost);
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "debug dump: cannot write %s\n", path); return; }
    fwrite(h.data(), sizeof(float), (size_t)n, f);
    fclose(f);
}

static void debug_dump_layer(const char* dir, int pos, int il, const char* suffix,
                             const float* dev, int n) {
    if (!dir) return;
    char name[256];
    snprintf(name, sizeof(name), "model.layers.{}.%s-%d", suffix, il);
    debug_dump(dir, pos, name, dev, n);
}

static void debug_dump_op(const char* dir, int pos, int il, const char* op,
                          const float* dev, int n) {
    if (!dir) return;
    char name[256];
    snprintf(name, sizeof(name), "%s-%d", op, il);
    debug_dump(dir, pos, name, dev, n);
}

// Embedding row gather from Q6_K token_embd (8 blocks of 256).
__global__ void embed_q6k_kernel(const uint8_t* blocks, int row, float* out) {
    const int w = threadIdx.x;  // 0..255
    const int h = w >> 4, d = w & 15;
    const int n = h >> 3, rem = h & 7, is = rem & 1, which = rem >> 1;
    const int l = is * 16 + d;
    const uint8_t* base = blocks + (size_t)row * 8 * 210;
    for (int bb = 0; bb < 8; ++bb) {
        const uint8_t* b = base + (size_t)bb * 210;
        const uint8_t qlb = b[n * 64 + l + ((which & 1) ? 32 : 0)];
        const uint8_t qhb = b[128 + n * 32 + l];
        const int q = ((qlb >> ((which >> 1) ? 4 : 0)) & 0x0F) | (((qhb >> (which * 2)) & 3) << 4);
        const int8_t sc = (int8_t)b[192 + h];
        const float dv = __half2float(*reinterpret_cast<const __half*>(b + 208));
        out[(size_t)bb * 256 + w] = dv * (float)sc * (float)(q - 32);
    }
}

// Batched embedding gather: N tokens, one block per token.
__global__ void embed_q6k_batch_kernel(const uint8_t* blocks, const int* rows,
                                       float* out, int n_tokens) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int row = rows[t];
    const int w = threadIdx.x;
    const int h = w >> 4, d = w & 15;
    const int n = h >> 3, rem = h & 7, is = rem & 1, which = rem >> 1;
    const int l = is * 16 + d;
    const uint8_t* base = blocks + (size_t)row * 8 * 210;
    for (int bb = 0; bb < 8; ++bb) {
        const uint8_t* b = base + (size_t)bb * 210;
        const uint8_t qlb = b[n * 64 + l + ((which & 1) ? 32 : 0)];
        const uint8_t qhb = b[128 + n * 32 + l];
        const int q = ((qlb >> ((which >> 1) ? 4 : 0)) & 0x0F) | (((qhb >> (which * 2)) & 3) << 4);
        const int8_t sc = (int8_t)b[192 + h];
        const float dv = __half2float(*reinterpret_cast<const __half*>(b + 208));
        out[(size_t)t * 2048 + bb * 256 + w] = dv * (float)sc * (float)(q - 32);
    }
}

int main(int argc, char** argv) {
    const char* model = "weights/lfm3_q4_k_m.gguf";
    std::vector<int> tokens;
    int steps = 0;
    bool no_head = false;
    const char* dump = nullptr;
    const char* dump_layers = nullptr;
    const char* dump_debug = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--tokens") && i + 1 < argc) {
            const char* s = argv[++i];
            while (*s) { char* e; long v = strtol(s, &e, 10); if (e == s) break; tokens.push_back((int)v); s = e; if (*s == ',') ++s; }
        } else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dump-logits") && i + 1 < argc) dump = argv[++i];
        else if (!strcmp(argv[i], "--no-head")) no_head = true;
        else if (!strcmp(argv[i], "--dump-layers") && i + 1 < argc) dump_layers = argv[++i];
        else if (!strcmp(argv[i], "--dump-debug") && i + 1 < argc) dump_debug = argv[++i];
        else if (!strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
    }
    if (tokens.empty()) { fprintf(stderr, "usage: %s --tokens 1,2,3 [--steps N] [--dump-logits F]\n", argv[0]); return 2; }

    Win32GgufMap map;
    if (!win32_gguf_open(model, &map)) die("open failed");
    uint8_t sliding[VELOX_LFM3_MAX_LAYERS]; memset(sliding, 0, sizeof(sliding));
    const uint32_t sn = win32_gguf_kv_u8_array(&map, "lfm3.attention.sliding_window_pattern", sliding, VELOX_LFM3_MAX_LAYERS);
    VeloxLfm3Layout L;
    if (!velox_lfm3_build_layout(&map, sliding, sn, &L)) die(L.error);
    if (L.layer_count != N_LAYER) die("layer count mismatch");

    upload_all(&map, &L);
    const size_t kv_elems = (size_t)N_LAYER * 2 * N_KV * MAX_SEQ * HEAD_DIM;
    cudaMalloc(&g_kvcache, kv_elems * sizeof(__half));
    cudaMemset(g_kvcache, 0, kv_elems * sizeof(__half));
    cudaMalloc(&g_convstate, (size_t)N_LAYER * (D_CONV - 1) * N_EMBD * sizeof(float));
    cudaMemset(g_convstate, 0, (size_t)N_LAYER * (D_CONV - 1) * N_EMBD * sizeof(float));

    cudaMalloc(&g_prev, N_EMBD * sizeof(float));
    cudaMalloc(&g_cur, N_EMBD * sizeof(float));
    cudaMalloc(&g_norm, N_EMBD * sizeof(float));
    cudaMalloc(&g_op, N_EMBD * sizeof(float));
    cudaMalloc(&g_ffn, N_EMBD * sizeof(float));
    cudaMalloc(&g_bcx, 3 * N_EMBD * sizeof(float));
    cudaMalloc(&g_y, N_EMBD * sizeof(float));
    // 8x (N-token) batched-prefill scratch; decode uses the first slot.
    cudaMalloc(&g_q, 8 * N_HEAD * HEAD_DIM * sizeof(float));
    cudaMalloc(&g_k, 8 * N_KV * HEAD_DIM * sizeof(float));
    cudaMalloc(&g_v, 8 * N_KV * HEAD_DIM * sizeof(float));
    cudaMalloc(&g_attn, 8 * N_HEAD * HEAD_DIM * sizeof(float));
    cudaMalloc(&g_gate, 8 * N_HEAD * sizeof(float));
    cudaMalloc(&g_logits, (size_t)VOCAB * sizeof(float));
    cudaMalloc(&g_ffn_gate, 8 * N_FF * sizeof(float));
    cudaMalloc(&g_ffn_up, 8 * N_FF * sizeof(float));
    cudaMalloc(&g_ffn_h, 8 * N_FF * sizeof(float));
    cudaMalloc(&g_xq, N_FF * sizeof(int8_t));
    cudaMalloc(&g_xd, (N_FF / VELOX_LFM3_Q8_1_BLOCK) * sizeof(__half));

    // cos/sin tables [2][MAX_SEQ][64].
    float *cos_full, *sin_full, *cos_swa, *sin_swa;
    cudaMalloc(&cos_full, (size_t)MAX_SEQ * 64 * sizeof(float));
    cudaMalloc(&sin_full, (size_t)MAX_SEQ * 64 * sizeof(float));
    cudaMalloc(&cos_swa, (size_t)MAX_SEQ * 64 * sizeof(float));
    cudaMalloc(&sin_swa, (size_t)MAX_SEQ * 64 * sizeof(float));
    // Dedicated batched-prefill scratch.
    cudaMalloc(&g_p_cur, 8 * N_EMBD * sizeof(float));
    cudaMalloc(&g_p_norm, 8 * N_EMBD * sizeof(float));
    cudaMalloc(&g_p_prev, 8 * N_EMBD * sizeof(float));
    cudaMalloc(&g_p_op, 8 * N_EMBD * sizeof(float));
    cudaMalloc(&g_p_y, 8 * N_EMBD * sizeof(float));
    cudaMalloc(&g_p_attn, 8 * N_HEAD * HEAD_DIM * sizeof(float));
    cudaMalloc(&g_p_gate, 8 * N_HEAD * sizeof(float));
    cudaMalloc(&g_p_ffn, 8 * N_EMBD * sizeof(float));
    cudaMalloc(&g_p_ffn_gate, 8 * N_FF * sizeof(float));
    cudaMalloc(&g_p_ffn_up, 8 * N_FF * sizeof(float));
    cudaMalloc(&g_p_ffn_h, 8 * N_FF * sizeof(float));
    cudaMalloc(&g_p_xq, 8 * N_FF * sizeof(int8_t));
    cudaMalloc(&g_p_xd, 8 * (N_FF / 32) * sizeof(__half));
    cudaMalloc(&g_p_rows, 8 * sizeof(int));
    {
        const VeloxLfm3Tensor* rt = velox_lfm3_global_tensor(&L, VELOX_LFM3_ROLE_ROPE_FREQS);
        const int rt_idx = (int)(rt - L.tensors);
        std::vector<float> hf(64), cs(MAX_SEQ * 64), sn2(MAX_SEQ * 64), cs2(MAX_SEQ * 64), sn3(MAX_SEQ * 64);
        cudaMemcpy(hf.data(), g_dev[rt_idx].f32, 64 * sizeof(float), cudaMemcpyDeviceToHost);
        for (int p = 0; p < MAX_SEQ; ++p)
            for (int i = 0; i < 64; ++i) {
                const double thf = (double)p * pow(1e6, -2.0 * i / HEAD_DIM) / (double)hf[i];
                const double ths = (double)p * pow(1e4, -2.0 * i / HEAD_DIM);
                cs[p * 64 + i] = (float)cos(thf); sn2[p * 64 + i] = (float)sin(thf);
                cs2[p * 64 + i] = (float)cos(ths); sn3[p * 64 + i] = (float)sin(ths);
            }
        cudaMemcpy(cos_full, cs.data(), cs.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(sin_full, sn2.data(), sn2.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(cos_swa, cs2.data(), cs2.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(sin_swa, sn3.data(), sn3.size() * sizeof(float), cudaMemcpyHostToDevice);
    }

    const float eps = 1e-5f;
    const float scale = 1.0f / sqrtf((float)HEAD_DIM);
    FILE* layer_file = dump_layers ? fopen(dump_layers, "wb") : nullptr;
    if (dump_layers && !layer_file) die("cannot write layer dump");
    const int emb_idx = gindex(&L, VELOX_LFM3_ROLE_TOKEN_EMBD);
    const int out_idx = emb_idx;  // tied head
    if (emb_idx < 0 || !g_dev[emb_idx].words) die("token_embd missing");

    auto decode_step = [&](int tok, int pos) {
        embed_q6k_kernel<<<1, 256>>>(g_dev[emb_idx].words, tok, g_cur);
        debug_dump(dump_debug, pos, "model.embed_tokens", g_cur, N_EMBD);

        for (int il = 0; il < N_LAYER; ++il) {
            const bool is_conv = L.layers[il].kind == VELOX_LFM3_LAYER_CONV;
            const bool is_swa  = L.layers[il].kind == VELOX_LFM3_LAYER_SLIDING;

            g_dbg_layer = il;
            cudaMemcpy(g_prev, g_cur, N_EMBD * sizeof(float), cudaMemcpyDeviceToDevice);
            debug_dump_op(dump_debug, pos, il, "layer_in", g_cur, N_EMBD);
            rms_norm_kernel<<<1, 1024>>>(g_cur, tf(&L, il, VELOX_LFM3_ROLE_ATTN_NORM), g_norm, N_EMBD, eps);
            debug_dump_layer(dump_debug, pos, il, "operator_norm", g_norm, N_EMBD);
            quantize_act(g_norm, N_EMBD);

            if (is_conv) {
                velox_lfm3_gemv_q4k_kernel<<<(3 * N_EMBD + 3) / 4, 128>>>(tw(&L, il, VELOX_LFM3_ROLE_SHORTCONV_IN), tp(&L, il, VELOX_LFM3_ROLE_SHORTCONV_IN), g_xq, g_xd, g_bcx, 3 * N_EMBD, N_EMBD);
                debug_dump_layer(dump_debug, pos, il, "conv.in_proj", g_bcx, 3 * N_EMBD);
                float* cst = g_convstate + (size_t)il * (D_CONV - 1) * N_EMBD;
                velox_lfm3_shortconv_kernel<<<(N_EMBD + 255) / 256, 256>>>(g_bcx, cst, tf(&L, il, VELOX_LFM3_ROLE_SHORTCONV_KERNEL), g_op, N_EMBD, D_CONV);
                quantize_act(g_op, N_EMBD);
                velox_lfm3_gemv_q4k_kernel<<<(N_EMBD + 3) / 4, 128>>>(tw(&L, il, VELOX_LFM3_ROLE_SHORTCONV_OUT), tp(&L, il, VELOX_LFM3_ROLE_SHORTCONV_OUT), g_xq, g_xd, g_y, N_EMBD, N_EMBD);
                debug_dump_layer(dump_debug, pos, il, "conv.out_proj", g_y, N_EMBD);
            } else {
                velox_lfm3_gemv_q4k_kernel<<<(N_HEAD * HEAD_DIM + 3) / 4, 128>>>(tw(&L, il, VELOX_LFM3_ROLE_ATTN_Q), tp(&L, il, VELOX_LFM3_ROLE_ATTN_Q), g_xq, g_xd, g_q, N_HEAD * HEAD_DIM, N_EMBD);
                velox_lfm3_gemv_q4k_kernel<<<(N_KV * HEAD_DIM + 3) / 4, 128>>>(tw(&L, il, VELOX_LFM3_ROLE_ATTN_K), tp(&L, il, VELOX_LFM3_ROLE_ATTN_K), g_xq, g_xd, g_k, N_KV * HEAD_DIM, N_EMBD);
                debug_dump_op(dump_debug, pos, il, "Qcur", g_q, N_HEAD * HEAD_DIM);
                debug_dump_op(dump_debug, pos, il, "Kcur", g_k, N_KV * HEAD_DIM);
                const int v_idx = tindex(&L, il, VELOX_LFM3_ROLE_ATTN_V);
                if (g_dev[v_idx].params) {
                    velox_lfm3_gemv_q4k_kernel<<<(N_KV * HEAD_DIM + 3) / 4, 128>>>(g_dev[v_idx].words, g_dev[v_idx].params, g_xq, g_xd, g_v, N_KV * HEAD_DIM, N_EMBD);
                } else {
                    velox_lfm3_gemv_q6k_kernel<<<(N_KV * HEAD_DIM + 3) / 4, 128>>>(g_dev[v_idx].words, g_xq, g_xd, g_v, N_KV * HEAD_DIM, N_EMBD);
                }
                debug_dump_layer(dump_debug, pos, il, "self_attn.qk_pre_rope", g_q, N_HEAD * HEAD_DIM);
                debug_dump_layer(dump_debug, pos, il, "self_attn.kk_pre_rope", g_k, N_KV * HEAD_DIM);
                const float* ct = (is_swa ? cos_swa : cos_full) + (size_t)pos * 64;
                const float* st = (is_swa ? sin_swa : sin_full) + (size_t)pos * 64;
                velox_lfm3_qk_norm_rope_kernel<<<N_HEAD + N_KV, 128>>>(g_q, g_k,
                    tf(&L, il, VELOX_LFM3_ROLE_ATTN_Q_NORM), tf(&L, il, VELOX_LFM3_ROLE_ATTN_K_NORM),
                    ct, st, N_HEAD, N_KV, HEAD_DIM, eps);
                debug_dump_layer(dump_debug, pos, il, "self_attn.q_layernorm", g_q, N_HEAD * HEAD_DIM);
                debug_dump_layer(dump_debug, pos, il, "self_attn.k_layernorm", g_k, N_KV * HEAD_DIM);
                __half* kc = g_kvcache + ((size_t)il * 2 + 0) * N_KV * MAX_SEQ * HEAD_DIM;
                __half* vc = g_kvcache + ((size_t)il * 2 + 1) * N_KV * MAX_SEQ * HEAD_DIM;
                velox_lfm3_f32_to_f16_kernel<<<N_KV, 128>>>(
                    g_k, kc, N_KV, MAX_SEQ, pos, HEAD_DIM);
                velox_lfm3_f32_to_f16_kernel<<<N_KV, 128>>>(
                    g_v, vc, N_KV, MAX_SEQ, pos, HEAD_DIM);
                const int lo = (is_swa && pos - 256 + 1 > 0) ? pos - 256 + 1 : 0;
                const int npos = pos - lo + 1;
                velox_lfm3_attn_kernel<<<N_HEAD, 128, npos * sizeof(float)>>>(g_q, kc, vc, g_attn, N_HEAD, N_KV, HEAD_DIM, MAX_SEQ, lo, npos, scale);
                debug_dump_op(dump_debug, pos, il, "attn_out", g_attn, N_EMBD);
                debug_dump_op(dump_debug, pos, il, "Vcur", g_v, N_KV * HEAD_DIM);
                velox_lfm3_gemv_q4k_kernel<<<(N_HEAD + 3) / 4, 128>>>(tw(&L, il, VELOX_LFM3_ROLE_ATTN_GATE), tp(&L, il, VELOX_LFM3_ROLE_ATTN_GATE), g_xq, g_xd, g_gate, N_HEAD, N_EMBD);
                debug_dump_op(dump_debug, pos, il, "gate_logit", g_gate, N_HEAD);
                velox_lfm3_attn_gate_kernel<<<N_HEAD, 128>>>(g_attn, g_gate, N_HEAD, HEAD_DIM);
                debug_dump_op(dump_debug, pos, il, "attn_gated", g_attn, N_EMBD);
                quantize_act(g_attn, N_EMBD);
                velox_lfm3_gemv_q4k_kernel<<<(N_EMBD + 3) / 4, 128>>>(tw(&L, il, VELOX_LFM3_ROLE_ATTN_OUTPUT), tp(&L, il, VELOX_LFM3_ROLE_ATTN_OUTPUT), g_xq, g_xd, g_y, N_EMBD, N_EMBD);
                debug_dump_layer(dump_debug, pos, il, "self_attn.out_proj", g_y, N_EMBD);
            }
            // operator output is in g_y; move to g_op.
            cudaMemcpy(g_op, g_y, N_EMBD * sizeof(float), cudaMemcpyDeviceToDevice);

            float* post_attn = tf(&L, il, VELOX_LFM3_ROLE_POST_ATTENTION_NORM);
            if (post_attn) rms_norm_kernel<<<1, 1024>>>(g_op, post_attn, g_op, N_EMBD, eps);
            add_kernel<<<N_EMBD / 256, 256>>>(g_prev, g_op, g_cur, N_EMBD);
            debug_dump(dump_debug, pos, "post_op_add", g_cur, N_EMBD);

            // FFN.
            rms_norm_kernel<<<1, 1024>>>(g_cur, tf(&L, il, VELOX_LFM3_ROLE_FFN_NORM), g_norm, N_EMBD, eps);
            debug_dump_op(dump_debug, pos, il, "ffn_norm", g_norm, N_EMBD);
            quantize_act(g_norm, N_EMBD);
            velox_lfm3_gemv_q4k_kernel<<<(N_FF + 3) / 4, 128>>>(tw(&L, il, VELOX_LFM3_ROLE_FFN_GATE), tp(&L, il, VELOX_LFM3_ROLE_FFN_GATE), g_xq, g_xd, g_ffn_gate, N_FF, N_EMBD);
            velox_lfm3_gemv_q4k_kernel<<<(N_FF + 3) / 4, 128>>>(tw(&L, il, VELOX_LFM3_ROLE_FFN_UP), tp(&L, il, VELOX_LFM3_ROLE_FFN_UP), g_xq, g_xd, g_ffn_up, N_FF, N_EMBD);
            debug_dump_op(dump_debug, pos, il, "ffn_gate", g_ffn_gate, N_FF);
            debug_dump_op(dump_debug, pos, il, "ffn_up", g_ffn_up, N_FF);
            velox_lfm3_swiglu_kernel<<<(N_FF + 255) / 256, 256>>>(g_ffn_gate, g_ffn_up, g_ffn_h, N_FF);
            debug_dump_op(dump_debug, pos, il, "ffn_swiglu", g_ffn_h, N_FF);
            quantize_act(g_ffn_h, N_FF);
            const int d_idx = tindex(&L, il, VELOX_LFM3_ROLE_FFN_DOWN);
            if (g_dev[d_idx].params)
                velox_lfm3_gemv_q4k_kernel<<<(N_EMBD + 3) / 4, 128>>>(g_dev[d_idx].words, g_dev[d_idx].params, g_xq, g_xd, g_ffn, N_EMBD, N_FF);
            else
                velox_lfm3_gemv_q6k_kernel<<<(N_EMBD + 3) / 4, 128>>>(g_dev[d_idx].words, g_xq, g_xd, g_ffn, N_EMBD, N_FF);
            debug_dump_op(dump_debug, pos, il, "ffn_down", g_ffn, N_EMBD);

            float* post_ffw = tf(&L, il, VELOX_LFM3_ROLE_POST_FFW_NORM);
            if (post_ffw) rms_norm_kernel<<<1, 1024>>>(g_ffn, post_ffw, g_ffn, N_EMBD, eps);
            debug_dump_op(dump_debug, pos, il, "ffn_post_norm", g_ffn, N_EMBD);
            g_dbg_layer = -1;
            add_kernel<<<N_EMBD / 256, 256>>>(g_cur, g_ffn, g_cur, N_EMBD);
            char dbg_lout[64];
            snprintf(dbg_lout, sizeof(dbg_lout), "l_out-%d", il);
            debug_dump_op(dump_debug, pos, -1, dbg_lout, g_cur, N_EMBD);
            if (layer_file) {
                std::vector<float> h(N_EMBD);
                cudaMemcpy(h.data(), g_cur, N_EMBD * sizeof(float), cudaMemcpyDeviceToHost);
                fwrite(h.data(), sizeof(float), N_EMBD, layer_file);   // cur after this layer, this pos
            }
        }

        rms_norm_kernel<<<1, 1024>>>(g_cur, gf(&L, VELOX_LFM3_ROLE_OUTPUT_NORM), g_norm, N_EMBD, eps);
        quantize_act(g_norm, N_EMBD);
        if (!no_head) velox_lfm3_gemv_q6k_kernel<<<(VOCAB + 3) / 4, 128>>>(g_dev[out_idx].words, g_xq, g_xd, g_logits, VOCAB, N_EMBD);
    };

    bool prefill_batch = false;
    for (int i = 1; i < argc; ++i) if (!strcmp(argv[i], "--prefill-batch")) prefill_batch = true;

    auto prefill_step = [&](const std::vector<int>& toks, int pos0) {
        const int N = (int)toks.size();
        std::vector<int> hrows(N);
        for (int t = 0; t < N; ++t) hrows[t] = toks[t];
        cudaMemcpy(g_p_rows, hrows.data(), N * sizeof(int), cudaMemcpyHostToDevice);
        embed_q6k_batch_kernel<<<N, 256>>>(g_dev[emb_idx].words, g_p_rows, g_p_cur, N);

        for (int il = 0; il < N_LAYER; ++il) {
            const bool is_conv = L.layers[il].kind == VELOX_LFM3_LAYER_CONV;
            const bool is_swa  = L.layers[il].kind == VELOX_LFM3_LAYER_SLIDING;
            cudaMemcpy(g_p_prev, g_p_cur, (size_t)N*N_EMBD*sizeof(float), cudaMemcpyDeviceToDevice);
            if (is_conv) {
                for (int t = 0; t < N; ++t) {
                    rms_norm_kernel<<<1, 1024>>>(g_p_cur + (size_t)t*N_EMBD,
                        tf(&L, il, VELOX_LFM3_ROLE_ATTN_NORM), g_p_norm, N_EMBD, eps);
                    velox_lfm3_quantize_q8_1_kernel<<<(N_EMBD/32+7)/8, 256>>>(
                        g_p_norm, g_p_xq, g_p_xd, N_EMBD);
                    velox_lfm3_gemv_q4k_kernel<<<(3*N_EMBD+3)/4, 128>>>(
                        tw(&L, il, VELOX_LFM3_ROLE_SHORTCONV_IN), tp(&L, il, VELOX_LFM3_ROLE_SHORTCONV_IN),
                        g_p_xq, g_p_xd, g_bcx, 3*N_EMBD, N_EMBD);
                    float* cst = g_convstate + (size_t)il*(D_CONV-1)*N_EMBD;
                    velox_lfm3_shortconv_kernel<<<(N_EMBD+255)/256, 256>>>(
                        g_bcx, cst, tf(&L, il, VELOX_LFM3_ROLE_SHORTCONV_KERNEL), g_p_op, N_EMBD, D_CONV);
                    velox_lfm3_quantize_q8_1_kernel<<<(N_EMBD/32+7)/8, 256>>>(
                        g_p_op, g_p_xq, g_p_xd, N_EMBD);
                    velox_lfm3_gemv_q4k_kernel<<<(N_EMBD+3)/4, 128>>>(
                        tw(&L, il, VELOX_LFM3_ROLE_SHORTCONV_OUT), tp(&L, il, VELOX_LFM3_ROLE_SHORTCONV_OUT),
                        g_p_xq, g_p_xd, g_p_y + (size_t)t*N_EMBD, N_EMBD, N_EMBD);
                }
                cudaMemcpy(g_p_op, g_p_y, (size_t)N*N_EMBD*sizeof(float), cudaMemcpyDeviceToDevice);
            } else {
                for (int t = 0; t < N; ++t)
                    rms_norm_kernel<<<1, 1024>>>(g_p_cur + (size_t)t*N_EMBD,
                        tf(&L, il, VELOX_LFM3_ROLE_ATTN_NORM), g_p_norm + (size_t)t*N_EMBD, N_EMBD, eps);
                velox_lfm3_quantize_q8_1_batch_kernel<<<(N_EMBD/32+7)/8, 256>>>(
                    g_p_norm, g_p_xq, g_p_xd, N_EMBD, N);
                velox_lfm3_gemm_q4k_kernel<<<(N_HEAD*HEAD_DIM+3)/4, 128>>>(
                    tw(&L, il, VELOX_LFM3_ROLE_ATTN_Q), tp(&L, il, VELOX_LFM3_ROLE_ATTN_Q),
                    g_p_xq, g_p_xd, g_q, N_HEAD*HEAD_DIM, N_EMBD, N);
                velox_lfm3_gemm_q4k_kernel<<<(N_KV*HEAD_DIM+3)/4, 128>>>(
                    tw(&L, il, VELOX_LFM3_ROLE_ATTN_K), tp(&L, il, VELOX_LFM3_ROLE_ATTN_K),
                    g_p_xq, g_p_xd, g_k, N_KV*HEAD_DIM, N_EMBD, N);
                const int v_idx = tindex(&L, il, VELOX_LFM3_ROLE_ATTN_V);
                if (g_dev[v_idx].params)
                    velox_lfm3_gemm_q4k_kernel<<<(N_KV*HEAD_DIM+3)/4, 128>>>(
                        g_dev[v_idx].words, g_dev[v_idx].params, g_p_xq, g_p_xd, g_v, N_KV*HEAD_DIM, N_EMBD, N);
                else
                    velox_lfm3_gemm_q6k_kernel<<<(N_KV*HEAD_DIM+3)/4, 128>>>(
                        g_dev[v_idx].words, g_p_xq, g_p_xd, g_v, N_KV*HEAD_DIM, N_EMBD, N);
                for (int t = 0; t < N; ++t) {
                    const float* ct = (is_swa ? cos_swa : cos_full) + (size_t)(pos0+t)*64;
                    const float* st = (is_swa ? sin_swa : sin_full) + (size_t)(pos0+t)*64;
                    velox_lfm3_qk_norm_rope_kernel<<<N_HEAD+N_KV, 128>>>(
                        g_q + (size_t)t*N_HEAD*HEAD_DIM, g_k + (size_t)t*N_KV*HEAD_DIM,
                        tf(&L, il, VELOX_LFM3_ROLE_ATTN_Q_NORM), tf(&L, il, VELOX_LFM3_ROLE_ATTN_K_NORM),
                        ct, st, N_HEAD, N_KV, HEAD_DIM, eps);
                }
                __half* kc = g_kvcache + ((size_t)il*2+0)*N_KV*MAX_SEQ*HEAD_DIM;
                __half* vc = g_kvcache + ((size_t)il*2+1)*N_KV*MAX_SEQ*HEAD_DIM;
                velox_lfm3_f32_to_f16_batch_kernel<<<dim3(N, N_KV), 128>>>(
                    g_k, kc, N_KV, MAX_SEQ, pos0, HEAD_DIM, N);
                velox_lfm3_f32_to_f16_batch_kernel<<<dim3(N, N_KV), 128>>>(
                    g_v, vc, N_KV, MAX_SEQ, pos0, HEAD_DIM, N);
                velox_lfm3_attn_batch_kernel<<<dim3(N_HEAD, N), 128, (N+1)*sizeof(float)>>>(
                    g_q, kc, vc, g_p_attn, N_HEAD, N_KV, HEAD_DIM, MAX_SEQ, pos0, N, scale);
                velox_lfm3_gemm_q4k_kernel<<<(N_HEAD+3)/4, 128>>>(
                    tw(&L, il, VELOX_LFM3_ROLE_ATTN_GATE), tp(&L, il, VELOX_LFM3_ROLE_ATTN_GATE),
                    g_p_xq, g_p_xd, g_p_gate, N_HEAD, N_EMBD, N);
                velox_lfm3_attn_gate_batch_kernel<<<dim3(N_HEAD, N), 128>>>(
                    g_p_attn, g_p_gate, N_HEAD, HEAD_DIM, N);
                velox_lfm3_quantize_q8_1_batch_kernel<<<(N_EMBD/32+7)/8, 256>>>(
                    g_p_attn, g_p_xq, g_p_xd, N_EMBD, N);
                // o_proj: rows = N*N_EMBD (all N tokens).
                velox_lfm3_gemm_q4k_kernel<<<(N_EMBD+3)/4, 128>>>(
                    tw(&L, il, VELOX_LFM3_ROLE_ATTN_OUTPUT), tp(&L, il, VELOX_LFM3_ROLE_ATTN_OUTPUT),
                    g_p_xq, g_p_xd, g_p_op, N_EMBD, N_EMBD, N);
            }
            add_kernel<<<N*N_EMBD/256, 256>>>(g_p_prev, g_p_op, g_p_cur, N*N_EMBD);
            for (int t = 0; t < N; ++t)
                rms_norm_kernel<<<1, 1024>>>(g_p_cur + (size_t)t*N_EMBD,
                    tf(&L, il, VELOX_LFM3_ROLE_FFN_NORM), g_p_norm + (size_t)t*N_EMBD, N_EMBD, eps);
            velox_lfm3_quantize_q8_1_batch_kernel<<<(N_EMBD/32+7)/8, 256>>>(
                g_p_norm, g_p_xq, g_p_xd, N_EMBD, N);
            velox_lfm3_gemm_q4k_kernel<<<(N_FF+3)/4, 128>>>(
                tw(&L, il, VELOX_LFM3_ROLE_FFN_GATE), tp(&L, il, VELOX_LFM3_ROLE_FFN_GATE),
                g_p_xq, g_p_xd, g_p_ffn_gate, N_FF, N_EMBD, N);
            velox_lfm3_gemm_q4k_kernel<<<(N_FF+3)/4, 128>>>(
                tw(&L, il, VELOX_LFM3_ROLE_FFN_UP), tp(&L, il, VELOX_LFM3_ROLE_FFN_UP),
                g_p_xq, g_p_xd, g_p_ffn_up, N_FF, N_EMBD, N);
            velox_lfm3_swiglu_kernel<<<N*N_FF/256, 256>>>(g_p_ffn_gate, g_p_ffn_up, g_p_ffn_h, N*N_FF);
            velox_lfm3_quantize_q8_1_batch_kernel<<<(N_FF/32+7)/8, 256>>>(
                g_p_ffn_h, g_p_xq, g_p_xd, N_FF, N);
            const int d_idx = tindex(&L, il, VELOX_LFM3_ROLE_FFN_DOWN);
            // ffn_down: rows = N*N_EMBD (all N tokens).
            if (g_dev[d_idx].params)
                velox_lfm3_gemm_q4k_kernel<<<(N_EMBD+3)/4, 128>>>(
                    g_dev[d_idx].words, g_dev[d_idx].params, g_p_xq, g_p_xd, g_p_ffn, N_EMBD, N_FF, N);
            else
                velox_lfm3_gemm_q6k_kernel<<<(N_EMBD+3)/4, 128>>>(
                    g_dev[d_idx].words, g_p_xq, g_p_xd, g_p_ffn, N_EMBD, N_FF, N);
            add_kernel<<<N*N_EMBD/256, 256>>>(g_p_cur, g_p_ffn, g_p_cur, N*N_EMBD);
        }
        rms_norm_kernel<<<1, 1024>>>(g_p_cur + (size_t)(N-1)*N_EMBD,
            gf(&L, VELOX_LFM3_ROLE_OUTPUT_NORM), g_p_norm, N_EMBD, eps);
        velox_lfm3_quantize_q8_1_kernel<<<(N_EMBD/32+7)/8, 256>>>(
            g_p_norm, g_p_xq, g_p_xd, N_EMBD);
        if (!no_head) velox_lfm3_gemv_q6k_kernel<<<(VOCAB+3)/4, 128>>>(
            g_dev[out_idx].words, g_p_xq, g_p_xd, g_logits, VOCAB, N_EMBD);
    };

    int pos = 0;
    cudaDeviceSynchronize();
    const auto pt0 = std::chrono::high_resolution_clock::now();
    for (int t : tokens) { decode_step(t, pos); ++pos; }
    cudaDeviceSynchronize();
    const auto pt1 = std::chrono::high_resolution_clock::now();
    const double prefill_s = std::chrono::duration<double>(pt1 - pt0).count();
    if (!tokens.empty()) {
        const double prefill_tok_s = tokens.size() / prefill_s;
        fprintf(stderr, "[prefill] %zu tokens in %.3f s = %.2f tok/s (%.1f GB/s)\n",
                tokens.size(), prefill_s, prefill_tok_s,
                g_weight_bytes * prefill_tok_s / 1e9);
    }

    // Batched prefill (N<=8): re-run the prompt through prefill_step and
    // report the speedup vs the tokenwise prefill above.
    if (prefill_batch && tokens.size() > 1 && tokens.size() <= 8) {
        cudaDeviceSynchronize();
        const auto bt0 = std::chrono::high_resolution_clock::now();
        prefill_step(tokens, 0);
        cudaDeviceSynchronize();
        const auto bt1 = std::chrono::high_resolution_clock::now();
        const double bs = std::chrono::duration<double>(bt1 - bt0).count();
        fprintf(stderr, "[prefill-batch] %zu tokens in %.3f s = %.2f tok/s (%.1f GB/s)\n",
                tokens.size(), bs, tokens.size() / bs,
                g_weight_bytes * (tokens.size() / bs) / 1e9);
    }

    if (dump) {
        std::vector<float> h(VOCAB);
        cudaMemcpy(h.data(), g_logits, VOCAB * sizeof(float), cudaMemcpyDeviceToHost);
        FILE* f = fopen(dump, "wb");
        if (!f) die("cannot write dump");
        fwrite(h.data(), sizeof(float), VOCAB, f);
        fclose(f);
        printf("dumped %d logits (last pos %d)\n", VOCAB, pos - 1);
    }

    // Decode benchmark: time `steps` single-token decode steps on THIS GPU.
    // Reports tok/s and effective DRAM bandwidth against the RTX 3050's
    // ~190 GB/s roofline, so every optimization is measured, not guessed.
    cudaDeviceSynchronize();
    double t_copy = 0.0, t_decode = 0.0;
    const auto t0 = std::chrono::high_resolution_clock::now();
    for (int s = 0; s < steps; ++s) {
        const auto a0 = std::chrono::high_resolution_clock::now();
        std::vector<float> h(VOCAB);
        cudaMemcpy(h.data(), g_logits, VOCAB * sizeof(float), cudaMemcpyDeviceToHost);
        int best = 0; float bv = h[0];
        for (int i = 1; i < VOCAB; ++i) if (h[i] > bv) { bv = h[i]; best = i; }
        const auto a1 = std::chrono::high_resolution_clock::now();
        printf("%d ", best);
        decode_step(best, pos); ++pos;
        cudaDeviceSynchronize();
        const auto a2 = std::chrono::high_resolution_clock::now();
        t_copy += std::chrono::duration<double>(a1 - a0).count();
        t_decode += std::chrono::duration<double>(a2 - a1).count();
    }
    const auto t1 = std::chrono::high_resolution_clock::now();
    fprintf(stdout, "[split] copy+argmax %.3f s, decode+sync %.3f s\n", t_copy, t_decode);
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    if (steps > 0) {
        fprintf(stdout, "[weights] %.2f MB streamed per step\n", g_weight_bytes / 1e6);
        const double tok_s = steps / sec;
        const double gbs = g_weight_bytes * tok_s / 1e9;
        printf("\n[bench] %d steps in %.3f s = %.2f tok/s, %.1f GB/s (%.1f%% of 190 GB/s roofline)\n",
               steps, sec, tok_s, gbs, 100.0 * gbs / 190.0);
    }
    printf("\n");
    win32_gguf_close(&map);
    return 0;
}
