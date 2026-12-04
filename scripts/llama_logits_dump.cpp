// Minimal llama.cpp logit dumper: load model, decode a prompt, write fp32 logits.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s <model> <prompt> <out.bin>\n", argv[0]); return 2; }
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
    cp.embeddings = true;
    struct llama_context* ctx = llama_new_context_with_model(m, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 2; }

    const struct llama_vocab* vocab = llama_model_get_vocab(m);
    int32_t toks[64];
    int n = llama_tokenize(vocab, prompt, (int32_t)strlen(prompt), toks, 64, false, false);
    if (n <= 0) { fprintf(stderr, "tokenize failed\n"); return 2; }
    fprintf(stderr, "n_tokens %d\n", n);

    struct llama_batch batch;
    batch.n_tokens = n;
    batch.token = toks;
    batch.embd = nullptr;
    batch.pos = (llama_pos*)malloc(sizeof(llama_pos) * n);
    batch.n_seq_id = (int32_t*)malloc(sizeof(int32_t) * n);
    batch.seq_id = (llama_seq_id**)malloc(sizeof(llama_seq_id*) * n);
    batch.logits = (int8_t*)calloc(n, sizeof(int8_t));
    for (int i = 0; i < n; ++i) {
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i] = (llama_seq_id*)malloc(sizeof(llama_seq_id));
        batch.seq_id[i][0] = 0;
    }
    batch.logits[n - 1] = 1;

    int rc = llama_decode(ctx, batch);
    if (rc != 0) { fprintf(stderr, "decode failed rc=%d\n", rc); return 2; }

    float* logits = llama_get_logits_ith(ctx, -1);
    if (!logits) { fprintf(stderr, "no last-token logits\n"); return 2; }
    int nv = llama_vocab_n_tokens(vocab);
    fprintf(stderr, "n_vocab %d\n", nv);
    FILE* f = fopen(out, "wb");
    if (!f) { fprintf(stderr, "open out failed\n"); return 2; }
    fwrite(logits, sizeof(float), nv, f);
    fclose(f);

    // Final hidden states (after output_norm, before the head), one per token.
    int n_out = n;
    {
        char path[512];
        snprintf(path, sizeof(path), "%s.embd", out);
        FILE* g = fopen(path, "wb");
        if (g) {
            int n_written = 0;
            for (int i = 0; i < n_out; ++i) {
                float* e = llama_get_embeddings_ith(ctx, i);
                if (!e) { fprintf(stderr, "no embedding for output %d\n", i); break; }
                fwrite(e, sizeof(float), 2048, g);
                ++n_written;
            }
            fclose(g);
            fprintf(stderr, "wrote %s (%d x 2048)\n", path, n_written);
        }
    }

    for (int i = 0; i < n; ++i) free(batch.seq_id[i]);
    free(batch.seq_id); free(batch.n_seq_id); free(batch.pos); free(batch.logits);
    llama_free(ctx);
    llama_model_free(m);
    llama_backend_free();
    return 0;
}