// Velox LFM3 weight layout: derive every tensor's arena offset from the GGUF
// tensor table instead of hand-computing it.
//
// K2's runner carries hand-computed byte offsets with per-layer strides
// (320798720ULL + l * 5242880ULL and so on). That class of constant produced
// the 12.2 GB DAG offsets in src/ir.rs and the --batch 2 corruption, so the
// LFM3 runner does not repeat it: offsets come from the file.
//
// Storage families. A tensor goes to exactly one family, and within a family
// the builder packs tensors back to back at 256-byte alignment:
//
//   Q4K_WORDS   4-bit nibbles, 128 B per 256 weights, in native ggml order:
//               byte l of a 64-weight group holds weight l in the low nibble
//               and weight l+32 in the high nibble.
//   Q4K_PARAMS  per 256 weights: fp16 d, fp16 dmin, uint8 sc[8], uint8 m[8]
//               = 20 B. This is ggml's Q4_K dequant kept in a form that is
//               bit-exact rather than re-quantized: x = (d*sc)*q - (dmin*m)
//               with the products formed in fp32, exactly as ggml does.
//               K2 instead re-quantizes to a fresh 4-bit grid with an fp16
//               scale, which is lossy; LFM3's parity gate needs exactness.
//   Q6K         native 210 B per 256 weights, untouched.
//   F32         native, untouched (norms, rope_freqs, the conv taps).
//
// Q6_K is 34.3% of LFM3's bytes, including the output head, so it cannot be
// re-packed without making a comparison against llama.cpp quantization-unfair.
//
// Layout only: this header computes sizes and offsets and validates the tensor
// set. It performs no uploads and knows nothing about CUDA.

#ifndef VELOX_LFM3_LAYOUT_H
#define VELOX_LFM3_LAYOUT_H

#include "velox_gguf.h"

#define VELOX_LFM3_MAX_TENSORS 512
#define VELOX_LFM3_MAX_LAYERS   64
#define VELOX_LFM3_ALIGN       256ULL

// GGML tensor type ids this layout models.
#define VELOX_GGML_TYPE_F32  0
#define VELOX_GGML_TYPE_F16  1
#define VELOX_GGML_TYPE_Q4_K 12
#define VELOX_GGML_TYPE_Q6_K 14

typedef enum {
    VELOX_LFM3_FAMILY_Q4K_WORDS = 0,
    VELOX_LFM3_FAMILY_Q4K_PARAMS,
    VELOX_LFM3_FAMILY_Q6K,
    VELOX_LFM3_FAMILY_F32,
    VELOX_LFM3_FAMILY_COUNT
} VeloxLfm3Family;

typedef enum {
    VELOX_LFM3_ROLE_NONE = 0,
    // global
    VELOX_LFM3_ROLE_TOKEN_EMBD,
    VELOX_LFM3_ROLE_OUTPUT_NORM,
    VELOX_LFM3_ROLE_ROPE_FREQS,
    // every layer
    VELOX_LFM3_ROLE_ATTN_NORM,
    VELOX_LFM3_ROLE_POST_ATTENTION_NORM,
    VELOX_LFM3_ROLE_FFN_NORM,
    VELOX_LFM3_ROLE_POST_FFW_NORM,
    VELOX_LFM3_ROLE_FFN_GATE,
    VELOX_LFM3_ROLE_FFN_UP,
    VELOX_LFM3_ROLE_FFN_DOWN,
    // short-conv layers
    VELOX_LFM3_ROLE_SHORTCONV_IN,
    VELOX_LFM3_ROLE_SHORTCONV_KERNEL,
    VELOX_LFM3_ROLE_SHORTCONV_OUT,
    // attention layers
    VELOX_LFM3_ROLE_ATTN_Q,
    VELOX_LFM3_ROLE_ATTN_K,
    VELOX_LFM3_ROLE_ATTN_V,
    VELOX_LFM3_ROLE_ATTN_GATE,
    VELOX_LFM3_ROLE_ATTN_Q_NORM,
    VELOX_LFM3_ROLE_ATTN_K_NORM,
    VELOX_LFM3_ROLE_ATTN_OUTPUT,
    VELOX_LFM3_ROLE_COUNT
} VeloxLfm3Role;

typedef enum {
    VELOX_LFM3_LAYER_CONV = 0,     // short-conv, no attention
    VELOX_LFM3_LAYER_SLIDING = 1,  // attention limited to a sliding window
    VELOX_LFM3_LAYER_FULL = 2      // attention over the whole context
} VeloxLfm3LayerKind;

typedef struct {
    const char* name;
    uint32_t gguf_type;
    uint32_t role;
    uint32_t layer;        // UINT32_MAX for a global tensor
    uint32_t family;
    uint64_t offset;       // byte offset into the family's buffer
    uint64_t params_offset;// Q4K only: byte offset into the Q4K_PARAMS buffer
    size_t bytes;          // bytes occupied in the primary buffer
    size_t params_bytes;   // Q4K only: bytes occupied in the Q4K_PARAMS buffer
    size_t file_bytes;     // bytes this tensor occupies in the GGUF file
    size_t elems;          // logical element count
    uint32_t rows;         // ggml dims[1] (output features), 1 for a vector
    uint32_t cols;         // ggml dims[0] (input features)
} VeloxLfm3Tensor;

typedef struct {
    uint32_t kind;
    uint32_t role_slot[VELOX_LFM3_ROLE_COUNT];  // index into layout->tensors, UINT32_MAX if absent
} VeloxLfm3Layer;

typedef struct {
    VeloxLfm3Tensor tensors[VELOX_LFM3_MAX_TENSORS];
    uint32_t tensor_count;
    uint32_t global_slot[VELOX_LFM3_ROLE_COUNT];

    uint64_t family_bytes[VELOX_LFM3_FAMILY_COUNT];
    uint64_t padding_bytes;   // alignment slack, for the accounting check
    uint64_t tensor_bytes;    // sum of the file's tensor payloads

    uint32_t layer_count;
    VeloxLfm3Layer layers[VELOX_LFM3_MAX_LAYERS];

    char error[256];
} VeloxLfm3Layout;

// suffix (after "blk.N.") -> role
typedef struct {
    const char* suffix;
    uint32_t role;
    bool per_layer;
} VeloxLfm3RoleMap;

static const VeloxLfm3RoleMap VELOX_LFM3_ROLE_MAP[] = {
    { "token_embd.weight",          VELOX_LFM3_ROLE_TOKEN_EMBD,          false },
    { "output_norm.weight",         VELOX_LFM3_ROLE_OUTPUT_NORM,         false },
    { "rope_freqs.weight",          VELOX_LFM3_ROLE_ROPE_FREQS,          false },
    { "attn_norm.weight",           VELOX_LFM3_ROLE_ATTN_NORM,           true  },
    { "post_attention_norm.weight", VELOX_LFM3_ROLE_POST_ATTENTION_NORM, true  },
    { "ffn_norm.weight",            VELOX_LFM3_ROLE_FFN_NORM,            true  },
    { "post_ffw_norm.weight",       VELOX_LFM3_ROLE_POST_FFW_NORM,       true  },
    { "ffn_gate.weight",            VELOX_LFM3_ROLE_FFN_GATE,            true  },
    { "ffn_up.weight",              VELOX_LFM3_ROLE_FFN_UP,              true  },
    { "ffn_down.weight",            VELOX_LFM3_ROLE_FFN_DOWN,            true  },
    { "shortconv.in_proj.weight",   VELOX_LFM3_ROLE_SHORTCONV_IN,        true  },
    { "shortconv.conv.weight",      VELOX_LFM3_ROLE_SHORTCONV_KERNEL,    true  },
    { "shortconv.out_proj.weight",  VELOX_LFM3_ROLE_SHORTCONV_OUT,       true  },
    { "attn_q.weight",              VELOX_LFM3_ROLE_ATTN_Q,              true  },
    { "attn_k.weight",              VELOX_LFM3_ROLE_ATTN_K,              true  },
    { "attn_v.weight",              VELOX_LFM3_ROLE_ATTN_V,              true  },
    { "attn_gate.weight",           VELOX_LFM3_ROLE_ATTN_GATE,           true  },
    { "attn_q_norm.weight",         VELOX_LFM3_ROLE_ATTN_Q_NORM,         true  },
    { "attn_k_norm.weight",         VELOX_LFM3_ROLE_ATTN_K_NORM,         true  },
    { "attn_output.weight",         VELOX_LFM3_ROLE_ATTN_OUTPUT,         true  },
};

static uint32_t velox_lfm3_family_of(uint32_t gguf_type) {
    switch (gguf_type) {
        case VELOX_GGML_TYPE_Q4_K: return VELOX_LFM3_FAMILY_Q4K_WORDS;
        case VELOX_GGML_TYPE_Q6_K: return VELOX_LFM3_FAMILY_Q6K;
        case VELOX_GGML_TYPE_F32:  return VELOX_LFM3_FAMILY_F32;
        case VELOX_GGML_TYPE_F16:  return VELOX_LFM3_FAMILY_F32;  // same buffer, native
        default:                   return VELOX_LFM3_FAMILY_COUNT;
    }
}

static uint64_t velox_lfm3_align_up(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

// Bytes this tensor occupies in its primary family buffer, and in Q4K_PARAMS.
static bool velox_lfm3_tensor_bytes(uint32_t gguf_type, size_t elems,
                                    size_t* primary, size_t* params) {
    *params = 0;
    switch (gguf_type) {
        case VELOX_GGML_TYPE_Q4_K:
            if (elems % 256 != 0) return false;
            *primary = (elems / 256) * 128;   // nibbles
            *params  = (elems / 256) * 20;    // d, dmin, sc[8], m[8]
            return true;
        case VELOX_GGML_TYPE_Q6_K:
            if (elems % 256 != 0) return false;
            *primary = (elems / 256) * 210;   // native block, untouched
            return true;
        case VELOX_GGML_TYPE_F32:
            *primary = elems * 4;
            return true;
        case VELOX_GGML_TYPE_F16:
            *primary = elems * 2;
            return true;
        default:
            return false;
    }
}

static const VeloxLfm3RoleMap* velox_lfm3_lookup_suffix(const char* name, uint32_t* layer_out) {
    // Global names carry no "blk." prefix.
    if (strncmp(name, "blk.", 4) != 0) {
        *layer_out = UINT32_MAX;
        for (size_t i = 0; i < sizeof(VELOX_LFM3_ROLE_MAP) / sizeof(VELOX_LFM3_ROLE_MAP[0]); ++i) {
            if (!VELOX_LFM3_ROLE_MAP[i].per_layer &&
                strcmp(VELOX_LFM3_ROLE_MAP[i].suffix, name) == 0) {
                return &VELOX_LFM3_ROLE_MAP[i];
            }
        }
        return NULL;
    }
    // "blk.<n>.<suffix>"
    const char* p = name + 4;
    uint32_t layer = 0;
    if (*p < '0' || *p > '9') return NULL;
    while (*p >= '0' && *p <= '9') {
        layer = layer * 10u + (uint32_t)(*p - '0');
        if (layer >= VELOX_LFM3_MAX_LAYERS) return NULL;
        ++p;
    }
    if (*p != '.') return NULL;
    const char* suffix = p + 1;
    *layer_out = layer;
    for (size_t i = 0; i < sizeof(VELOX_LFM3_ROLE_MAP) / sizeof(VELOX_LFM3_ROLE_MAP[0]); ++i) {
        if (VELOX_LFM3_ROLE_MAP[i].per_layer &&
            strcmp(VELOX_LFM3_ROLE_MAP[i].suffix, suffix) == 0) {
            return &VELOX_LFM3_ROLE_MAP[i];
        }
    }
    return NULL;
}

static bool velox_lfm3_fail(VeloxLfm3Layout* out, const char* msg, const char* detail) {
    snprintf(out->error, sizeof(out->error), "%s%s%s", msg, detail ? ": " : "", detail ? detail : "");
    return false;
}

// Build the layout from the GGUF tensor table.
//
// `sliding_pattern` is the per-layer sliding-window flag from the model
// metadata (lfm3.attention.sliding_window_pattern). It is needed because a
// sliding-attention layer and a full-attention layer carry an identical tensor
// set; only the metadata distinguishes them. Pass NULL to treat every
// attention layer as full.
static bool velox_lfm3_build_layout(const Win32GgufMap* map,
                                    const uint8_t* sliding_pattern,
                                    uint32_t pattern_len,
                                    VeloxLfm3Layout* out) {
    memset(out, 0, sizeof(*out));
    out->error[0] = '\0';
    for (uint32_t r = 0; r < VELOX_LFM3_ROLE_COUNT; ++r) {
        out->global_slot[r] = UINT32_MAX;
    }
    for (uint32_t i = 0; i < VELOX_LFM3_MAX_LAYERS; ++i) {
        out->layers[i].kind = VELOX_LFM3_LAYER_CONV;
        for (uint32_t r = 0; r < VELOX_LFM3_ROLE_COUNT; ++r) {
            out->layers[i].role_slot[r] = UINT32_MAX;
        }
    }

    if (!map || !map->tensors) return velox_lfm3_fail(out, "no tensor table", NULL);
    if (map->tensor_count > VELOX_LFM3_MAX_TENSORS) {
        return velox_lfm3_fail(out, "tensor count exceeds VELOX_LFM3_MAX_TENSORS", NULL);
    }

    uint64_t cursor[VELOX_LFM3_FAMILY_COUNT] = { 0, 0, 0, 0 };
    uint32_t max_layer_plus_one = 0;

    for (uint64_t t = 0; t < map->tensor_count; ++t) {
        const GgufTensorEntry* te = &map->tensors[t];
        VeloxLfm3Tensor* slot = &out->tensors[out->tensor_count];

        uint32_t layer = UINT32_MAX;
        const VeloxLfm3RoleMap* rm = velox_lfm3_lookup_suffix(te->name, &layer);
        if (!rm) return velox_lfm3_fail(out, "unrecognised tensor name", te->name);

        size_t elems = 1;
        for (uint32_t d = 0; d < te->n_dims; ++d) elems *= (size_t)te->dims[d];

        size_t primary = 0, params = 0;
        if (!velox_lfm3_tensor_bytes(te->type, elems, &primary, &params)) {
            return velox_lfm3_fail(out, "unsupported type or element count", te->name);
        }
        // The GGUF entry's byte_len is the on-disk size: Q4_K is 144 B per
        // 256 weights, while `primary` holds only the 128 B of nibbles.
        const size_t file_bytes = (te->type == VELOX_GGML_TYPE_Q4_K)
                                  ? (primary / 128) * 144
                                  : primary;
        if (file_bytes != te->byte_len) {
            return velox_lfm3_fail(out, "computed size disagrees with the GGUF entry", te->name);
        }

        const uint32_t family = velox_lfm3_family_of(te->type);

        slot->name = te->name;
        slot->gguf_type = te->type;
        slot->role = rm->role;
        slot->layer = layer;
        slot->family = family;
        slot->file_bytes = file_bytes;
        slot->elems = elems;
        slot->rows = (te->n_dims >= 2) ? (uint32_t)te->dims[1] : 1u;
        slot->cols = (te->n_dims >= 1) ? (uint32_t)te->dims[0] : 0u;

        if (family == VELOX_LFM3_FAMILY_Q4K_WORDS) {
            // Q4_K advances a block cursor, not a byte cursor, because its two
            // buffers have a fixed 128:20 ratio per 256-weight block. Aligning
            // the nibble cursor to 256 B is equivalent to aligning the params
            // cursor to 40 B (256 * 20/128), so both stay derivable from one
            // cursor and no block is ever split.
            const uint64_t blocks = elems / 256;
            const uint64_t words_off = velox_lfm3_align_up(cursor[family], VELOX_LFM3_ALIGN);
            const uint64_t params_off = words_off * 20ULL / 128ULL;
            out->padding_bytes += words_off - cursor[family];

            slot->offset = words_off;
            slot->bytes = blocks * 128;
            slot->params_offset = params_off;
            slot->params_bytes = blocks * 20;

            cursor[family] = words_off + blocks * 128;
            cursor[VELOX_LFM3_FAMILY_Q4K_PARAMS] = params_off + blocks * 20;
        } else {
            const uint64_t aligned = velox_lfm3_align_up(cursor[family], VELOX_LFM3_ALIGN);
            out->padding_bytes += aligned - cursor[family];
            slot->offset = aligned;
            slot->bytes = primary;
            slot->params_offset = 0;
            slot->params_bytes = 0;
            cursor[family] = aligned + primary;
        }

        if (layer == UINT32_MAX) {
            if (out->global_slot[rm->role] != UINT32_MAX) {
                return velox_lfm3_fail(out, "duplicate global tensor", te->name);
            }
            out->global_slot[rm->role] = out->tensor_count;
        } else {
            VeloxLfm3Layer* L = &out->layers[layer];
            if (L->role_slot[rm->role] != UINT32_MAX) {
                return velox_lfm3_fail(out, "duplicate per-layer tensor", te->name);
            }
            L->role_slot[rm->role] = out->tensor_count;
            if (layer + 1 > max_layer_plus_one) max_layer_plus_one = layer + 1;
        }

        out->tensor_bytes += te->byte_len;
        out->tensor_count++;
    }

    out->layer_count = max_layer_plus_one;
    if (out->layer_count == 0) return velox_lfm3_fail(out, "no layers found", NULL);

    // Classify layers from their tensor sets, then apply the metadata pattern.
    for (uint32_t i = 0; i < out->layer_count; ++i) {
        VeloxLfm3Layer* L = &out->layers[i];
        const bool has_conv = L->role_slot[VELOX_LFM3_ROLE_SHORTCONV_IN] != UINT32_MAX;
        const bool has_attn = L->role_slot[VELOX_LFM3_ROLE_ATTN_Q] != UINT32_MAX;
        if (has_conv == has_attn) {
            return velox_lfm3_fail(out, "layer is neither conv nor attention, or both",
                                   NULL);
        }
        if (has_conv) {
            L->kind = VELOX_LFM3_LAYER_CONV;
        } else {
            const bool sliding = (sliding_pattern != NULL) &&
                                 (i < pattern_len) && (sliding_pattern[i] != 0);
            L->kind = sliding ? VELOX_LFM3_LAYER_SLIDING : VELOX_LFM3_LAYER_FULL;
        }
    }
    if (sliding_pattern != NULL && pattern_len != out->layer_count) {
        return velox_lfm3_fail(out, "sliding pattern length != layer count", NULL);
    }

    // Every layer must carry the seven tensors common to all layer kinds.
    static const uint32_t core[] = {
        VELOX_LFM3_ROLE_ATTN_NORM, VELOX_LFM3_ROLE_POST_ATTENTION_NORM,
        VELOX_LFM3_ROLE_FFN_NORM, VELOX_LFM3_ROLE_POST_FFW_NORM,
        VELOX_LFM3_ROLE_FFN_GATE, VELOX_LFM3_ROLE_FFN_UP, VELOX_LFM3_ROLE_FFN_DOWN,
    };
    for (uint32_t i = 0; i < out->layer_count; ++i) {
        for (size_t c = 0; c < sizeof(core) / sizeof(core[0]); ++c) {
            if (out->layers[i].role_slot[core[c]] == UINT32_MAX) {
                snprintf(out->error, sizeof(out->error),
                         "layer %u is missing a core tensor (role %u)", i, core[c]);
                return false;
            }
        }
        if (out->layers[i].kind == VELOX_LFM3_LAYER_CONV) {
            const uint32_t conv_roles[] = {
                VELOX_LFM3_ROLE_SHORTCONV_IN,
                VELOX_LFM3_ROLE_SHORTCONV_KERNEL,
                VELOX_LFM3_ROLE_SHORTCONV_OUT,
            };
            for (size_t c = 0; c < 3; ++c) {
                if (out->layers[i].role_slot[conv_roles[c]] == UINT32_MAX) {
                    snprintf(out->error, sizeof(out->error),
                             "conv layer %u is missing role %u", i, conv_roles[c]);
                    return false;
                }
            }
        } else {
            const uint32_t attn_roles[] = {
                VELOX_LFM3_ROLE_ATTN_Q, VELOX_LFM3_ROLE_ATTN_K,
                VELOX_LFM3_ROLE_ATTN_V, VELOX_LFM3_ROLE_ATTN_GATE,
                VELOX_LFM3_ROLE_ATTN_Q_NORM, VELOX_LFM3_ROLE_ATTN_K_NORM,
                VELOX_LFM3_ROLE_ATTN_OUTPUT,
            };
            for (size_t c = 0; c < 7; ++c) {
                if (out->layers[i].role_slot[attn_roles[c]] == UINT32_MAX) {
                    snprintf(out->error, sizeof(out->error),
                             "attention layer %u is missing role %u", i, attn_roles[c]);
                    return false;
                }
            }
        }
    }

    // Global tensors.
    if (out->global_slot[VELOX_LFM3_ROLE_TOKEN_EMBD] == UINT32_MAX ||
        out->global_slot[VELOX_LFM3_ROLE_OUTPUT_NORM] == UINT32_MAX) {
        return velox_lfm3_fail(out, "missing token_embd or output_norm", NULL);
    }

    for (uint32_t f = 0; f < VELOX_LFM3_FAMILY_COUNT; ++f) {
        out->family_bytes[f] = cursor[f];
    }
    return true;
}

static const VeloxLfm3Tensor* velox_lfm3_role_tensor(const VeloxLfm3Layout* l,
                                                     uint32_t layer,
                                                     uint32_t role) {
    if (!l || layer >= l->layer_count || role >= VELOX_LFM3_ROLE_COUNT) return NULL;
    const uint32_t idx = l->layers[layer].role_slot[role];
    if (idx == UINT32_MAX || idx >= l->tensor_count) return NULL;
    return &l->tensors[idx];
}

static const VeloxLfm3Tensor* velox_lfm3_global_tensor(const VeloxLfm3Layout* l, uint32_t role) {
    if (!l || role >= VELOX_LFM3_ROLE_COUNT) return NULL;
    const uint32_t idx = l->global_slot[role];
    if (idx == UINT32_MAX || idx >= l->tensor_count) return NULL;
    return &l->tensors[idx];
}

static const char* velox_lfm3_kind_name(uint32_t kind) {
    switch (kind) {
        case VELOX_LFM3_LAYER_CONV:    return "conv";
        case VELOX_LFM3_LAYER_SLIDING: return "sliding";
        case VELOX_LFM3_LAYER_FULL:    return "full";
        default:                       return "?";
    }
}

static const char* velox_lfm3_family_name(uint32_t family) {
    switch (family) {
        case VELOX_LFM3_FAMILY_Q4K_WORDS:  return "q4k_nibbles";
        case VELOX_LFM3_FAMILY_Q4K_PARAMS: return "q4k_params";
        case VELOX_LFM3_FAMILY_Q6K:        return "q6k";
        case VELOX_LFM3_FAMILY_F32:        return "f32";
        default:                           return "?";
    }
}

#endif // VELOX_LFM3_LAYOUT_H
