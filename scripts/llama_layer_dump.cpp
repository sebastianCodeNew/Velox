// llama.cpp per-layer hidden dumper: uses the graph-eval callback to copy the
// last tensor of each layer (l_out) to host, for diffing against Velox.
#include "llama.h"
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>

static FILE* g_out = nullptr;
static int g_layer = -1;
static std::vector<std::pair<std::string, std::vector<float>>> g_captured;

static bool eval_cb(ggml_tensor* t, bool ask, void* ud) {
    if (ask) return true;
    // t->name is truncated to 15 chars: "model.layers.N."
    if (strncmp(t->name, "model.layers.", 13) == 0) {
        int il = atoi(t->name + 13);
        if (il >= 0 && il < 24) {
            size_t n = ggml_nelements(t);
            std::vector<float> buf(n);
            ggml_backend_tensor_get(t, buf.data(), 0, n * sizeof(float));
            g_captured.push_back({t->name, std::move(buf)});
        }
    }
    // Capture the ssm_conv input (bx) and weight, tagged by op.
    if (t->op == GGML_OP_SSM_CONV) {
        static int ssm_idx = 0;
        int my = ssm_idx++;
        for (int s = 0; s < 2; ++s) {
            ggml_tensor* in = t->src[s];
            if (!in) continue;
            size_t n = ggml_nelements(in);
            std::vector<float> buf(n);
            ggml_backend_tensor_get(in, buf.data(), 0, n * sizeof(float));
            char nm2[64];
            snprintf(nm2, sizeof(nm2), "ssmconv.in%d-%d", s, my);
            g_captured.push_back({nm2, std::move(buf)});
        }
    }
    // Capture the concat that feeds ssm_conv (state ++ bx).
    if (t->op == GGML_OP_CONCAT && t->ne[0] == 11) {
        static int cat_idx = 0;
        int my = cat_idx++;
        if (my < 2) {
            for (int s = 0; s < 2; ++s) {
                ggml_tensor* in = t->src[s];
                if (!in) continue;
                size_t n = ggml_nelements(in);
                std::vector<float> buf(n);
                ggml_backend_tensor_get(in, buf.data(), 0, n * sizeof(float));
                char nm[64];
                snprintf(nm, sizeof(nm), "cat%d.in%d", my, s);
                g_captured.push_back({nm, std::move(buf)});
            }
        }
    }
    // Capture the first few MUL nodes with output [2048,5] (bx = b*x, then c*conv_out).
    if (t->op == GGML_OP_MUL && t->ne[0] == 2048 && t->ne[1] == 5) {
        static int mul_idx = 0;
        int my = mul_idx++;
        if (my < 2) {
            for (int s = 0; s < 2; ++s) {
                ggml_tensor* in = t->src[s];
                if (!in) continue;
                size_t n = ggml_nelements(in);
                std::vector<float> buf(n);
                ggml_backend_tensor_get(in, buf.data(), 0, n * sizeof(float));
                char nm[64];
                snprintf(nm, sizeof(nm), "mul%d.in%d", my, s);
                g_captured.push_back({nm, std::move(buf)});
            }
            size_t n = ggml_nelements(t);
            std::vector<float> buf(n);
            ggml_backend_tensor_get(t, buf.data(), 0, n * sizeof(float));
            char nm[64];
            snprintf(nm, sizeof(nm), "mul%d.out", my);
            g_captured.push_back({nm, std::move(buf)});
        }
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s <model> <prompt> <out_prefix>\n", argv[0]); return 2; }
    const char* model = argv[1];
    const char* prompt = argv[2];
    const char* out = argv[3];

    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    struct llama_model* m = llama_model_load_from_file(model, mp);
    if (!m) { fprintf(stderr, "load failed\n"); return 2; }

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = 64;
    cp.n_ubatch = 64;
    cp.cb_eval = eval_cb;
    struct llama_context* ctx = llama_new_context_with_model(m, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 2; }

    const struct llama_vocab* vocab = llama_model_get_vocab(m);
    int32_t toks[64];
    int n = llama_tokenize(vocab, prompt, (int32_t)strlen(prompt), toks, 64, false, false);
    if (n <= 0) { fprintf(stderr, "tokenize failed\n"); return 2; }

    struct llama_batch batch;
    batch.n_tokens = n; batch.token = toks; batch.embd = nullptr;
    batch.pos = (llama_pos*)malloc(sizeof(llama_pos) * n);
    batch.n_seq_id = (int32_t*)malloc(sizeof(int32_t) * n);
    batch.seq_id = (llama_seq_id**)malloc(sizeof(llama_seq_id*) * n);
    batch.logits = (int8_t*)calloc(n, sizeof(int8_t));
    for (int i = 0; i < n; ++i) {
        batch.pos[i] = i; batch.n_seq_id[i] = 1;
        batch.seq_id[i] = (llama_seq_id*)malloc(sizeof(llama_seq_id));
        batch.seq_id[i][0] = 0;
    }
    batch.logits[n - 1] = 1;
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed\n"); return 2; }

    // Write captured tensors: one file per (layer, name), last wins.
    for (auto& kv : g_captured) {
        char path[512];
        snprintf(path, sizeof(path), "%s.%s.bin", out, kv.first.c_str());
        FILE* f = fopen(path, "wb");
        if (f) { fwrite(kv.second.data(), sizeof(float), kv.second.size(), f); fclose(f); }
    }
    fprintf(stderr, "captured %zu tensors\n", g_captured.size());

    for (int i = 0; i < n; ++i) free(batch.seq_id[i]);
    free(batch.seq_id); free(batch.n_seq_id); free(batch.pos); free(batch.logits);
    llama_free(ctx); llama_model_free(m); llama_backend_free();
    return 0;
}