// llama.cpp named-tensor dumper: uses the graph-eval callback to copy every
// named layer tensor to host, for diffing against Velox.
//
// Tensor names are formatted by llama_context::graph_get_cb as
// "<template>-<il>", e.g. "model.layers.{}.self_attn.q_layernorm-2": the
// template keeps a literal "{}" and the real layer index is the trailing
// "-<il>". This tool parses that suffix (the previous version parsed the
// prefix, which always yielded 0).
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct Capture {
    std::string name;
    int op;
    int64_t ne[4];
    std::vector<float> data;
};

static std::vector<Capture> g_captured;
static bool g_capture = true;

static bool want_tensor(const char* name) {
    if (!name || !name[0]) return false;
    if (strncmp(name, "model.layers.", 13) == 0) return true;
    if (strcmp(name, "model.embed_tokens") == 0 ||
        strcmp(name, "embd") == 0 ||
        strcmp(name, "result_norm") == 0 ||
        strcmp(name, "result_output") == 0) return true;
    // Named ops called with cb(..., il): "Qcur-2", "attn_out-2", "kq_soft_max-2", ...
    if (strncmp(name, "node_", 5) == 0) return false;
    const char* dash = strrchr(name, '-');
    if (!dash || !dash[1]) return false;
    char* end = nullptr;
    const long il = strtol(dash + 1, &end, 10);
    return end && *end == '\0' && il >= 0 && il < 64;
}

static bool eval_cb(ggml_tensor* t, bool ask, void* ud) {
    (void)ud;
    if (ask) return true;
    if (!g_capture) return true;
    if (!want_tensor(t->name)) return true;
    if (t->type != GGML_TYPE_F32) return true;

    Capture c;
    c.name = t->name;
    c.op = (int)t->op;
    for (int i = 0; i < 4; ++i) c.ne[i] = t->ne[i];
    const size_t n = (size_t)ggml_nelements(t);
    c.data.resize(n);
    ggml_backend_tensor_get(t, c.data.data(), 0, n * sizeof(float));
    g_captured.push_back(std::move(c));
    return true;
}

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s <model> <prompt|@ids> <out_prefix> [batch|tokenwise]\n", argv[0]); return 2; }
    const char* model = argv[1];
    const char* prompt = argv[2];
    const char* out = argv[3];
    const bool tokenwise = argc >= 5 && strcmp(argv[4], "tokenwise") == 0;

    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    struct llama_model* m = llama_model_load_from_file(model, mp);
    if (!m) { fprintf(stderr, "load failed\n"); return 2; }

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = 256;
    cp.n_ubatch = 256;
    cp.cb_eval = eval_cb;
    struct llama_context* ctx = llama_new_context_with_model(m, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 2; }

    const struct llama_vocab* vocab = llama_model_get_vocab(m);
    int32_t toks[256];
    int n = 0;
    if (prompt[0] == '@') {
        const char* p = prompt + 1;
        while (*p && n < 256) {
            char* end = nullptr;
            const long v = strtol(p, &end, 10);
            if (end == p) break;
            toks[n++] = (int32_t)v;
            p = end;
            if (*p == ',') ++p;
        }
        if (n <= 0) { fprintf(stderr, "bad token id list\n"); return 2; }
    } else {
        n = llama_tokenize(vocab, prompt, (int32_t)strlen(prompt), toks, 256, false, false);
        if (n <= 0) { fprintf(stderr, "tokenize failed\n"); return 2; }
    }

    struct llama_batch batch;
    batch.embd = nullptr;
    batch.pos = (llama_pos*)malloc(sizeof(llama_pos) * 256);
    batch.n_seq_id = (int32_t*)malloc(sizeof(int32_t) * 256);
    batch.seq_id = (llama_seq_id**)malloc(sizeof(llama_seq_id*) * 256);
    batch.logits = (int8_t*)calloc(256, sizeof(int8_t));
    for (int i = 0; i < 256; ++i) {
        batch.seq_id[i] = (llama_seq_id*)malloc(sizeof(llama_seq_id));
        batch.seq_id[i][0] = 0;
    }

    if (tokenwise) {
        // Decode one prompt token at a time so the captured tensors come from
        // the same (MMVQ) arithmetic the Velox runner uses. Only the final
        // decode is captured.
        for (int i = 0; i < n; ++i) {
            g_capture = (i == n - 1);
            batch.n_tokens = 1;
            batch.token = &toks[i];
            batch.pos[0] = i;
            batch.n_seq_id[0] = 1;
            batch.logits[0] = 1;
            if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed at token %d\n", i); return 2; }
        }
    } else {
        batch.n_tokens = n;
        batch.token = toks;
        for (int i = 0; i < n; ++i) {
            batch.pos[i] = i; batch.n_seq_id[i] = 1;
            batch.logits[i] = 0;
        }
        batch.logits[n - 1] = 1;
        if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed\n"); return 2; }
    }

    char manifest_path[512];
    snprintf(manifest_path, sizeof(manifest_path), "%s.manifest.txt", out);
    FILE* mf = fopen(manifest_path, "w");
    if (mf) fprintf(mf, "name\top\tne0\tne1\tne2\tne3\tfile\n");

    // Write captured tensors: one file per named tensor. Repeats (same name
    // evaluated more than once) are suffixed with their capture index.
    std::vector<int> seen(g_captured.size(), 0);
    for (size_t i = 0; i < g_captured.size(); ++i) {
        const Capture& c = g_captured[i];
        int dup = 0;
        for (size_t j = 0; j < i; ++j)
            if (g_captured[j].name == c.name) ++dup;

        std::string fname = c.name;
        for (char& ch : fname) if (ch == '/' || ch == '\\' || ch == ':') ch = '_';
        char path[1024];
        if (dup == 0) snprintf(path, sizeof(path), "%s.%s.bin", out, fname.c_str());
        else          snprintf(path, sizeof(path), "%s.%s.%d.bin", out, fname.c_str(), dup);

        FILE* f = fopen(path, "wb");
        if (!f) { fprintf(stderr, "cannot write %s\n", path); continue; }
        fwrite(c.data.data(), sizeof(float), c.data.size(), f);
        fclose(f);
        if (mf) fprintf(mf, "%s\t%d\t%lld\t%lld\t%lld\t%lld\t%s\n", c.name.c_str(), c.op,
                        (long long)c.ne[0], (long long)c.ne[1], (long long)c.ne[2], (long long)c.ne[3], path);
    }
    if (mf) fclose(mf);
    fprintf(stderr, "captured %zu tensors\n", g_captured.size());

    for (int i = 0; i < 256; ++i) free(batch.seq_id[i]);
    free(batch.seq_id); free(batch.n_seq_id); free(batch.pos); free(batch.logits);
    llama_free(ctx); llama_model_free(m); llama_backend_free();
    return 0;
}
