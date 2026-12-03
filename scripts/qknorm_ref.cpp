// Manual single-layer ggml reference: computes layer 2's QK-norm directly from
// the model weights, bypassing the scheduler. Input `cur` (the layer-1 hidden,
// [n_embd, n_tokens] row-major from numpy) is read from a file.
//
// Build: see build_qknorm_ref.ps1
// Run:   qknorm_ref.exe model.gguf input.bin out.bin [layer]
#include "llama.h"
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model input.bin out.bin [layer]\n", argv[0]); return 2; }
    const char* model = argv[1];
    const char* input = argv[2];
    const char* out = argv[3];
    int il = (argc > 4) ? atoi(argv[4]) : 2;

    // Read input: [n_embd, n_tokens] floats (numpy row-major).
    FILE* fi = fopen(input, "rb");
    if (!fi) { fprintf(stderr, "open input failed\n"); return 2; }
    std::vector<float> cur;
    float buf[4096];
    size_t n;
    while ((n = fread(buf, sizeof(float), 4096, fi)) > 0) cur.insert(cur.end(), buf, buf + n);
    fclose(fi);
    int n_tokens = 5;
    int n_embd = (int)cur.size() / n_tokens;
    fprintf(stderr, "n_embd=%d n_tokens=%d\n", n_embd, n_tokens);

    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    struct llama_model* m = llama_model_load_from_file(model, mp);
    if (!m) { fprintf(stderr, "load failed\n"); return 2; }
    (void)m;

    struct ggml_init_params ip = { 1024*1024*1024, NULL, false };
    struct ggml_context* ctx = ggml_init(ip);
    struct ggml_cgraph* gf = ggml_new_graph(ctx);

    auto load_f32 = [](const char* path, std::vector<float>& out) {
        FILE* f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "open %s failed\n", path); exit(2); }
        float b[4096]; size_t n;
        while ((n = fread(b, sizeof(float), 4096, f)) > 0) out.insert(out.end(), b, b+n);
        fclose(f);
    };
    std::vector<float> w_an, wq, wqn;
    load_f32("blk_2_attn_norm_weight.bin", w_an);
    load_f32("blk_2_attn_q_weight.bin", wq);
    load_f32("blk_2_attn_q_norm_weight.bin", wqn);

    ggml_tensor* w_an_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, w_an.size());
    memcpy(w_an_t->data, w_an.data(), w_an.size()*sizeof(float));
    ggml_tensor* wq_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 2048);
    memcpy(wq_t->data, wq.data(), wq.size()*sizeof(float));
    ggml_tensor* wqn_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, wqn.size());
    memcpy(wqn_t->data, wqn.data(), wqn.size()*sizeof(float));
    ggml_tensor* w_an2 = w_an_t; ggml_tensor* wq2 = wq_t; ggml_tensor* wqn2 = wqn_t;

    ggml_tensor* cur_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    memcpy(cur_t->data, cur.data(), cur.size()*sizeof(float));

    ggml_tensor* an = ggml_rms_norm(ctx, cur_t, 1e-5f);
    ggml_tensor* an_raw = an;
    an = ggml_mul(ctx, an, w_an2);

    // Second graph: rms_norm only, to force materialization of the intermediate.
    struct ggml_cgraph* gf2 = ggml_new_graph(ctx);
    ggml_tensor* an2 = ggml_rms_norm(ctx, cur_t, 1e-5f);
    ggml_build_forward_expand(gf2, an2);
    ggml_graph_compute_with_ctx(ctx, gf2, 4);
    {
        FILE* fr = fopen("an_raw.bin", "wb");
        fwrite(an2->data, sizeof(float), ggml_nelements(an2), fr);
        fclose(fr);
    }
    ggml_tensor* q = ggml_mul_mat(ctx, wq2, an);
    ggml_tensor* q3 = ggml_reshape_3d(ctx, q, 128, 16, n_tokens);
    ggml_tensor* qn = ggml_rms_norm(ctx, q3, 1e-5f);
    qn = ggml_mul(ctx, qn, wqn2);
    // RoPE (NEOX, full 128 dims).
    ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    {
        int32_t pv[64]; for (int i = 0; i < n_tokens; ++i) pv[i] = i;
        memcpy(pos->data, pv, sizeof(int32_t) * n_tokens);
    }
    ggml_tensor* qr = ggml_rope_ext(ctx, qn, pos, nullptr, 128, GGML_ROPE_TYPE_NEOX, 0, 1e6, 1.0, 0, 1.0, 0, 0);

    ggml_build_forward_expand(gf, qr);
    ggml_graph_compute_with_ctx(ctx, gf, 4);

    {
        FILE* fa = fopen("an_ref.bin", "wb");
        fwrite(an->data, sizeof(float), ggml_nelements(an), fa);
        fclose(fa);
        FILE* fq = fopen("q_ref.bin", "wb");
        fwrite(q->data, sizeof(float), ggml_nelements(q), fq);
        fclose(fq);
        FILE* fr = fopen("qr_ref.bin", "wb");
        fwrite(qr->data, sizeof(float), ggml_nelements(qr), fr);
        fclose(fr);
    }

    FILE* fo = fopen(out, "wb");
    if (!fo) { fprintf(stderr, "open out failed\n"); return 2; }
    fwrite(qr->data, sizeof(float), ggml_nelements(qr), fo);
    fclose(fo);
    fprintf(stderr, "wrote %zu floats\n", ggml_nelements(qr));

    ggml_free(ctx);
    llama_model_free(m);
    llama_backend_free();
    return 0;
}