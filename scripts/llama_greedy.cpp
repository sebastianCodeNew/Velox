// Greedy-decode oracle: runs llama.cpp itself for N steps and prints the token
// ids it selects (argmax on the last-token logits), for exact parity gating
// against the Velox runner.
//
// Usage: llama_greedy <model> <prompt> <n_steps> [dump_step dump_path]
//        [batch|tokenwise] [auto|off]
// With dump_step/dump_path, the 128000 logits seen at that step (i.e. the
// distribution the step's token is chosen from) are written to dump_path.
// "tokenwise" feeds the prompt one token per llama_decode call, mirroring the
// Velox runner's decode loop; "batch" (default) feeds it as one ubatch.
// "off" disables flash attention so the same binary can A/B the attention
// arithmetic. A prompt of the form @1,2,3 is parsed as token ids.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <model> <prompt> <n_steps> [dump_step dump_path] [batch|tokenwise] [auto|off]\n", argv[0]);
        return 2;
    }
    const char* model_path = argv[1];
    const char* prompt     = argv[2];
    const int   n_steps    = atoi(argv[3]);
    const int   dump_step  = argc >= 5 ? atoi(argv[4]) : -1;
    const char* dump_path  = argc >= 6 ? argv[5] : nullptr;
    const bool  tokenwise  = argc >= 7 && strcmp(argv[6], "tokenwise") == 0;
    const bool  flash_off  = argc >= 8 && strcmp(argv[7], "off") == 0;

    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    struct llama_model* m = llama_model_load_from_file(model_path, mp);
    if (!m) { fprintf(stderr, "load failed\n"); return 2; }

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx    = 256;
    cp.n_batch  = 256;
    cp.n_ubatch = 256;
    if (flash_off) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    struct llama_context* ctx = llama_new_context_with_model(m, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 2; }

    const struct llama_vocab* vocab = llama_model_get_vocab(m);
    int32_t toks[256];
    int n_prompt = 0;
    if (prompt[0] == '@') {
        const char* p = prompt + 1;
        while (*p && n_prompt < 256) {
            char* end = nullptr;
            const long v = strtol(p, &end, 10);
            if (end == p) break;
            toks[n_prompt++] = (int32_t)v;
            p = end;
            if (*p == ',') ++p;
        }
        if (n_prompt <= 0) { fprintf(stderr, "bad token id list\n"); return 2; }
    } else {
        n_prompt = llama_tokenize(vocab, prompt, (int32_t)strlen(prompt), toks, 256, false, false);
        if (n_prompt <= 0) { fprintf(stderr, "tokenize failed\n"); return 2; }
    }

    struct llama_batch batch = llama_batch_init(256, 0, 1);
    if (tokenwise) {
        // Mirror Velox: one decode per prompt token, keeping only the last
        // logits. This deliberately avoids llama's MMQ prompt batch path.
        for (int i = 0; i < n_prompt; ++i) {
            batch.n_tokens = 1;
            batch.token[0] = toks[i];
            batch.pos[0] = i;
            batch.n_seq_id[0] = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0] = (i == n_prompt - 1);
            if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed at prompt token %d\n", i); return 2; }
        }
    } else {
        for (int i = 0; i < n_prompt; ++i) {
            batch.token[i] = toks[i];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 0;
        }
        batch.n_tokens = n_prompt;
        batch.logits[n_prompt - 1] = 1;
        if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed\n"); return 2; }
    }

    const float* logits = llama_get_logits_ith(ctx, -1);
    int pos = n_prompt;
    for (int s = 0; s < n_steps; ++s) {
        if (s == dump_step && dump_path) {
            FILE* f = fopen(dump_path, "wb");
            if (!f) { fprintf(stderr, "cannot write %s\n", dump_path); return 2; }
            fwrite(logits, sizeof(float), 128000, f);
            fclose(f);
            fprintf(stderr, "dumped step %d logits to %s\n", s, dump_path);
        }
        int best = 0;
        for (int i = 1; i < 128000; ++i) {
            if (logits[i] > logits[best]) best = i;
        }
        printf("%d%c", best, s + 1 == n_steps ? '\n' : ' ');
        fflush(stdout);

        batch.n_tokens = 1;
        batch.token[0] = best;
        batch.pos[0] = pos++;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;
        if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed at step %d\n", s); return 2; }
        logits = llama_get_logits_ith(ctx, -1);
    }

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(m);
    llama_backend_free();
    return 0;
}
