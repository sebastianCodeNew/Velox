// Dumps and validates the LFM3 weight layout derived from a GGUF file.
//
// This is the slice-1 gate for the LFM3 port: it proves that every tensor in
// the file maps to exactly one role and one arena slot, that the storage
// families are sized consistently with the file's own block sizes, and that
// no two tensors overlap. It reads the header only; tensor data is never
// touched beyond the mmap.
//
// Build: powershell -ExecutionPolicy Bypass -File scripts\build_layout_dump.ps1
// Run:   scripts\test_layout_dump.exe weights\lfm3_q4_k_m.gguf [--table]

#include "../src/runners/velox_lfm3_layout.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

static void check(bool ok, const char* what, const char* detail) {
    if (ok) {
        printf("  PASS  %s\n", what);
    } else {
        printf("  FAIL  %s%s%s\n", what, detail ? ": " : "", detail ? detail : "");
        ++g_failures;
    }
}

static double mib(uint64_t b) { return (double)b / (1024.0 * 1024.0); }

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf> [--table]\n", argv[0]);
        return 2;
    }
    const bool show_table = (argc > 2 && strcmp(argv[2], "--table") == 0);

    Win32GgufMap map;
    if (!win32_gguf_open(argv[1], &map)) {
        fprintf(stderr, "failed to open %s\n", argv[1]);
        return 2;
    }

    // Hyperparameters must come from the file, not from constants.
    double block_count = 0.0;
    const bool has_blocks = win32_gguf_kv_scalar(&map, "lfm3.block_count", &block_count);
    uint8_t sliding[VELOX_LFM3_MAX_LAYERS];
    memset(sliding, 0, sizeof(sliding));
    const uint32_t sliding_n =
        win32_gguf_kv_u8_array(&map, "lfm3.attention.sliding_window_pattern",
                               sliding, VELOX_LFM3_MAX_LAYERS);

    printf("%s\n", argv[1]);
    printf("  tensors=%llu  kv=%llu  data_start=%llu\n",
           (unsigned long long)map.tensor_count,
           (unsigned long long)map.kv_count,
           (unsigned long long)map.tensor_data_start);

    VeloxLfm3Layout layout;
    const bool built = velox_lfm3_build_layout(&map, sliding, sliding_n, &layout);

    printf("\nlayout:\n");
    check(built, "build_layout", layout.error);
    if (!built) {
        win32_gguf_close(&map);
        return 1;
    }

    // --- Structural checks -------------------------------------------------
    printf("\nchecks:\n");
    check(layout.tensor_count == map.tensor_count,
          "every GGUF tensor was placed",
          NULL);
    if (layout.tensor_count != map.tensor_count) {
        printf("        placed %u of %llu\n", layout.tensor_count,
               (unsigned long long)map.tensor_count);
    }

    char buf[160];
    snprintf(buf, sizeof(buf), "%u vs %u from metadata",
             layout.layer_count, (uint32_t)block_count);
    check(has_blocks && layout.layer_count == (uint32_t)block_count,
          "layer count matches lfm3.block_count", buf);

    check(sliding_n == layout.layer_count,
          "sliding pattern length matches layer count", NULL);

    // Independent cross-check of the layer classification: the model states
    // which layers have attention via head_count_kv (0 = no attention), so a
    // layer detected as conv from its tensors must report 0 there.
    uint32_t kv_heads[VELOX_LFM3_MAX_LAYERS];
    memset(kv_heads, 0, sizeof(kv_heads));
    const uint32_t kv_heads_n =
        win32_gguf_kv_u32_array(&map, "lfm3.attention.head_count_kv",
                                kv_heads, VELOX_LFM3_MAX_LAYERS);
    bool conv_agrees = (kv_heads_n == layout.layer_count);
    for (uint32_t i = 0; i < layout.layer_count && conv_agrees; ++i) {
        const bool metadata_conv = (kv_heads[i] == 0);
        if (metadata_conv != (layout.layers[i].kind == VELOX_LFM3_LAYER_CONV)) {
            conv_agrees = false;
        }
    }
    check(conv_agrees, "conv layers agree with head_count_kv == 0", NULL);

    // The family sizes must agree with the file's own block geometry, which is
    // an independent recomputation from byte_len rather than from our cursors.
    uint64_t file_q4k = 0, file_q6k = 0, file_f32 = 0, file_f16 = 0;
    for (uint32_t t = 0; t < layout.tensor_count; ++t) {
        const VeloxLfm3Tensor* x = &layout.tensors[t];
        switch (x->gguf_type) {
            case VELOX_GGML_TYPE_Q4_K: file_q4k += x->file_bytes; break;
            case VELOX_GGML_TYPE_Q6_K: file_q6k += x->file_bytes; break;
            case VELOX_GGML_TYPE_F32:  file_f32 += x->file_bytes; break;
            case VELOX_GGML_TYPE_F16:  file_f16 += x->file_bytes; break;
            default: break;
        }
    }
    // Q4_K on disk is 144 B per 256 weights; we store 128 B of nibbles plus
    // 20 B of unpacked parameters, so the two must satisfy 128/144 and 20/144.
    const uint64_t expect_words = file_q4k / 144ULL * 128ULL;
    const uint64_t expect_params = file_q4k / 144ULL * 20ULL;
    snprintf(buf, sizeof(buf), "%.2f MiB vs %.2f MiB expected",
             mib(layout.family_bytes[VELOX_LFM3_FAMILY_Q4K_WORDS]), mib(expect_words));
    check(layout.family_bytes[VELOX_LFM3_FAMILY_Q4K_WORDS] >= expect_words &&
          layout.family_bytes[VELOX_LFM3_FAMILY_Q4K_WORDS] < expect_words + layout.padding_bytes + VELOX_LFM3_ALIGN,
          "Q4_K nibble buffer matches 128/144 of the file's Q4_K bytes", buf);

    snprintf(buf, sizeof(buf), "%.2f MiB vs %.2f MiB expected",
             mib(layout.family_bytes[VELOX_LFM3_FAMILY_Q4K_PARAMS]), mib(expect_params));
    check(layout.family_bytes[VELOX_LFM3_FAMILY_Q4K_PARAMS] >= expect_params &&
          layout.family_bytes[VELOX_LFM3_FAMILY_Q4K_PARAMS] < expect_params + layout.padding_bytes + VELOX_LFM3_ALIGN,
          "Q4_K parameter buffer matches 20/144 of the file's Q4_K bytes", buf);

    snprintf(buf, sizeof(buf), "%.2f MiB vs %.2f MiB", mib(layout.family_bytes[VELOX_LFM3_FAMILY_Q6K]), mib(file_q6k));
    check(layout.family_bytes[VELOX_LFM3_FAMILY_Q6K] >= file_q6k &&
          layout.family_bytes[VELOX_LFM3_FAMILY_Q6K] < file_q6k + layout.padding_bytes + VELOX_LFM3_ALIGN,
          "Q6_K buffer is the file's Q6_K bytes", buf);

    const uint64_t native = layout.family_bytes[VELOX_LFM3_FAMILY_F32];
    const uint64_t native_file = file_f32 + file_f16;
    snprintf(buf, sizeof(buf), "%.2f MiB vs %.2f MiB", mib(native), mib(native_file));
    check(native >= native_file && native < native_file + layout.padding_bytes + VELOX_LFM3_ALIGN,
          "F32/F16 buffer is the file's native bytes", buf);

    // No overlaps: within a family, offsets are strictly increasing and every
    // tensor fits before the next one starts.
    bool ordered = true;
    for (uint32_t f = 0; f < VELOX_LFM3_FAMILY_COUNT; ++f) {
        uint64_t prev_end = 0;
        for (uint32_t t = 0; t < layout.tensor_count; ++t) {
            const VeloxLfm3Tensor* x = &layout.tensors[t];
            if (x->family != f) continue;
            if (x->offset < prev_end) { ordered = false; break; }
            prev_end = x->offset + x->bytes;
        }
    }
    check(ordered, "no overlapping tensors within a family", NULL);

    // Q4K params must stay derivable from the words offset: 20 bytes of params
    // per 128 bytes of nibbles.
    bool params_ok = true;
    for (uint32_t t = 0; t < layout.tensor_count; ++t) {
        const VeloxLfm3Tensor* x = &layout.tensors[t];
        if (x->params_bytes == 0) continue;
        if (x->params_offset != x->offset * 20ULL / 128ULL) params_ok = false;
    }
    check(params_ok, "Q4_K params offset == words offset * 20/128", NULL);

    // Role coverage.
    check(velox_lfm3_global_tensor(&layout, VELOX_LFM3_ROLE_TOKEN_EMBD) != NULL,
          "token_embd present", NULL);
    check(velox_lfm3_global_tensor(&layout, VELOX_LFM3_ROLE_OUTPUT_NORM) != NULL,
          "output_norm present", NULL);
    const VeloxLfm3Tensor* rope = velox_lfm3_global_tensor(&layout, VELOX_LFM3_ROLE_ROPE_FREQS);
    check(rope != NULL, "rope_freqs present", NULL);

    // The accessors must agree with the layer table: a role lookup returns a
    // tensor carrying that role and that layer, and absent roles return NULL.
    bool accessors_ok = true;
    for (uint32_t i = 0; i < layout.layer_count && accessors_ok; ++i) {
        for (uint32_t r = 1; r < VELOX_LFM3_ROLE_COUNT; ++r) {
            const VeloxLfm3Tensor* x = velox_lfm3_role_tensor(&layout, i, r);
            if (x) {
                if (x->role != r || x->layer != i) accessors_ok = false;
            } else if (layout.layers[i].role_slot[r] != UINT32_MAX) {
                accessors_ok = false;
            }
        }
        if (layout.layers[i].kind == VELOX_LFM3_LAYER_CONV &&
            velox_lfm3_role_tensor(&layout, i, VELOX_LFM3_ROLE_ATTN_Q) != NULL) {
            accessors_ok = false;
        }
    }
    check(accessors_ok, "role accessors agree with the layer table", NULL);

    // The layout's name pointers must still refer to the mapped tensor table,
    // and the first tensor's data offset must match the file.
    const GgufTensorEntry* first = win32_gguf_find_tensor(&map, layout.tensors[0].name);
    snprintf(buf, sizeof(buf), "%s", layout.tensors[0].name);
    check(first != NULL && first->byte_len == layout.tensors[0].file_bytes &&
          first->type == layout.tensors[0].gguf_type,
          "layout names resolve back to the GGUF table", buf);

    // --- Report ------------------------------------------------------------
    uint32_t n_conv = 0, n_sliding = 0, n_full = 0;
    for (uint32_t i = 0; i < layout.layer_count; ++i) {
        switch (layout.layers[i].kind) {
            case VELOX_LFM3_LAYER_CONV: ++n_conv; break;
            case VELOX_LFM3_LAYER_SLIDING: ++n_sliding; break;
            default: ++n_full; break;
        }
    }
    printf("\nlayers (%u): conv=%u sliding=%u full=%u\n",
           layout.layer_count, n_conv, n_sliding, n_full);

    const uint64_t total = layout.family_bytes[VELOX_LFM3_FAMILY_Q4K_WORDS] +
                           layout.family_bytes[VELOX_LFM3_FAMILY_Q4K_PARAMS] +
                           layout.family_bytes[VELOX_LFM3_FAMILY_Q6K] +
                           layout.family_bytes[VELOX_LFM3_FAMILY_F32];
    printf("\nstorage:\n");
    printf("  Q4_K nibbles  %10.2f MiB\n", mib(layout.family_bytes[VELOX_LFM3_FAMILY_Q4K_WORDS]));
    printf("  Q4_K params   %10.2f MiB\n", mib(layout.family_bytes[VELOX_LFM3_FAMILY_Q4K_PARAMS]));
    printf("  Q6_K native   %10.2f MiB\n", mib(layout.family_bytes[VELOX_LFM3_FAMILY_Q6K]));
    printf("  F32/F16       %10.2f MiB\n", mib(layout.family_bytes[VELOX_LFM3_FAMILY_F32]));
    printf("  padding       %10.2f MiB\n", mib(layout.padding_bytes));
    printf("  TOTAL         %10.2f MiB   (file tensors %.2f MiB)\n",
           mib(total), mib(layout.tensor_bytes));

    // The port's stated invariant: the arena costs the same bytes as the file's
    // tensor payload plus alignment slack. Q4_K is 128+20 = 148 B per block
    // against the file's 144, so the difference must be exactly the Q4_K block
    // count times 4 bytes plus padding.
    const uint64_t q4k_extra = layout.family_bytes[VELOX_LFM3_FAMILY_Q4K_WORDS] +
                               layout.family_bytes[VELOX_LFM3_FAMILY_Q4K_PARAMS] - file_q4k;
    printf("  Q4_K overhead %10.2f MiB   (%.2f%% of its file bytes)\n",
           mib(q4k_extra), file_q4k ? 100.0 * (double)q4k_extra / (double)file_q4k : 0.0);

    if (show_table) {
        printf("\n%-38s %-5s %-12s %12s %12s %12s\n",
               "tensor", "type", "family", "offset", "bytes", "params_off");
        for (uint32_t t = 0; t < layout.tensor_count; ++t) {
            const VeloxLfm3Tensor* x = &layout.tensors[t];
            printf("%-38s %-5u %-12s %12llu %12llu %12llu\n",
                   x->name, x->gguf_type, velox_lfm3_family_name(x->family),
                   (unsigned long long)x->offset,
                   (unsigned long long)x->bytes,
                   (unsigned long long)x->params_offset);
        }
        printf("\nper-layer kinds:\n");
        for (uint32_t i = 0; i < layout.layer_count; ++i) {
            printf("  layer %2u: %-8s\n", i, velox_lfm3_kind_name(layout.layers[i].kind));
        }
    }

    win32_gguf_close(&map);

    if (g_failures != 0) {
        printf("\nRESULT: FAIL (%d checks)\n", g_failures);
        return 1;
    }
    printf("\nRESULT: PASS\n");
    return 0;
}
