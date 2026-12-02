// Velox GGUF loader: Win32 zero-copy memory-mapped header + tensor table.
//
// Model-agnostic. It parses the GGUF header (metadata is skipped, not decoded),
// records every tensor's name, shape, type and data offset, and exposes a
// linear search by name. Tensor payloads are never copied: callers read from
// `map->base_ptr + map->tensor_data_start + entry->offset` directly, or stream
// from there into a staging buffer.
//
// Extracted verbatim from velox_cuda_runner_k2.cu so the LFM3 runner can share
// one loader instead of carrying a second copy.

#ifndef VELOX_GGUF_H
#define VELOX_GGUF_H

#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

typedef struct {
    char name[128];
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t type;
    uint64_t offset;
    size_t byte_len;
} GgufTensorEntry;

// One metadata entry, kept so callers can read hyperparameters instead of
// hardcoding them per model. Only the position is recorded; values are decoded
// on demand by the readers below.
typedef struct {
    char key[128];
    uint32_t vtype;
    size_t value_pos;
} GgufKvEntry;

typedef struct {
    HANDLE hFile;
    HANDLE hMapping;
    const uint8_t* base_ptr;
    size_t file_size;
    uint32_t version;
    uint64_t tensor_count;
    uint64_t kv_count;
    size_t tensor_data_start;
    GgufTensorEntry* tensors;
    GgufKvEntry* kvs;
} Win32GgufMap;

static bool skip_gguf_val(const uint8_t* base, size_t* pos, size_t file_sz, uint32_t vtype) {
    switch (vtype) {
        case 0: case 1: case 7:
            *pos += 1; return (*pos <= file_sz);
        case 2: case 3:
            *pos += 2; return (*pos <= file_sz);
        case 4: case 5: case 6:
            *pos += 4; return (*pos <= file_sz);
        case 8: {
            if (*pos + 8 > file_sz) return false;
            uint64_t slen = *(const uint64_t*)(base + *pos);
            *pos += 8 + (size_t)slen;
            return (*pos <= file_sz);
        }
        case 10: case 11: case 12:
            *pos += 8; return (*pos <= file_sz);
        case 9: {
            if (*pos + 12 > file_sz) return false;
            uint32_t elem_type = *(const uint32_t*)(base + *pos);
            uint64_t arr_len = *(const uint64_t*)(base + *pos + 4);
            *pos += 12;
            for (uint64_t a = 0; a < arr_len; ++a) {
                if (!skip_gguf_val(base, pos, file_sz, elem_type)) return false;
            }
            return (*pos <= file_sz);
        }
        default:
            return false;
    }
}

static bool win32_gguf_open(const char* filepath, Win32GgufMap* map) {
    memset(map, 0, sizeof(*map));
    int wlen = MultiByteToWideChar(CP_UTF8, 0, filepath, -1, NULL, 0);
    if (wlen <= 0) return false;
    wchar_t* wpath = (wchar_t*)malloc(wlen * sizeof(wchar_t));
    if (!wpath) return false;
    MultiByteToWideChar(CP_UTF8, 0, filepath, -1, wpath, wlen);

    map->hFile = CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    free(wpath);
    if (map->hFile == INVALID_HANDLE_VALUE) return false;

    LARGE_INTEGER sz;
    if (!GetFileSizeEx(map->hFile, &sz) || sz.QuadPart < 24) {
        CloseHandle(map->hFile);
        return false;
    }
    map->file_size = (size_t)sz.QuadPart;

    map->hMapping = CreateFileMappingW(map->hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!map->hMapping) { CloseHandle(map->hFile); return false; }

    map->base_ptr = (const uint8_t*)MapViewOfFile(map->hMapping, FILE_MAP_READ, 0, 0, 0);
    if (!map->base_ptr) { CloseHandle(map->hMapping); CloseHandle(map->hFile); return false; }

    if (*(const uint32_t*)map->base_ptr != 0x46554747u) {
        UnmapViewOfFile(map->base_ptr);
        CloseHandle(map->hMapping);
        CloseHandle(map->hFile);
        return false;
    }

    size_t pos = 4;
    map->version = *(const uint32_t*)(map->base_ptr + pos); pos += 4;
    map->tensor_count = *(const uint64_t*)(map->base_ptr + pos); pos += 8;
    map->kv_count = *(const uint64_t*)(map->base_ptr + pos); pos += 8;

    map->kvs = (GgufKvEntry*)malloc((size_t)map->kv_count * sizeof(GgufKvEntry));
    if (!map->kvs) return false;

    for (uint64_t k = 0; k < map->kv_count; ++k) {
        if (pos + 8 > map->file_size) return false;
        uint64_t klen = *(const uint64_t*)(map->base_ptr + pos); pos += 8;
        if (pos + (size_t)klen + 4 > map->file_size) return false;
        if (map->kvs) {
            GgufKvEntry* kv = &map->kvs[k];
            size_t copylen = klen < 127 ? (size_t)klen : 127;
            memcpy(kv->key, map->base_ptr + pos, copylen);
            kv->key[copylen] = '\0';
        }
        pos += (size_t)klen;
        uint32_t vtype = *(const uint32_t*)(map->base_ptr + pos); pos += 4;
        if (map->kvs) {
            map->kvs[k].vtype = vtype;
            map->kvs[k].value_pos = pos;
        }
        if (!skip_gguf_val(map->base_ptr, &pos, map->file_size, vtype)) return false;
    }

    map->tensors = (GgufTensorEntry*)malloc(map->tensor_count * sizeof(GgufTensorEntry));
    if (!map->tensors) return false;

    for (uint64_t t = 0; t < map->tensor_count; ++t) {
        GgufTensorEntry* te = &map->tensors[t];
        memset(te, 0, sizeof(*te));
        if (pos + 8 > map->file_size) return false;
        uint64_t nlen = *(const uint64_t*)(map->base_ptr + pos); pos += 8;
        size_t copylen = nlen < 127 ? (size_t)nlen : 127;
        memcpy(te->name, map->base_ptr + pos, copylen);
        te->name[copylen] = '\0';
        pos += (size_t)nlen;

        te->n_dims = *(const uint32_t*)(map->base_ptr + pos); pos += 4;
        size_t nelem = 1;
        for (uint32_t d = 0; d < te->n_dims; ++d) {
            te->dims[d] = *(const uint64_t*)(map->base_ptr + pos); pos += 8;
            nelem *= (size_t)te->dims[d];
        }
        te->type = *(const uint32_t*)(map->base_ptr + pos); pos += 4;
        te->offset = *(const uint64_t*)(map->base_ptr + pos); pos += 8;

        if (te->type == 0) te->byte_len = nelem * 4;
        else if (te->type == 1) te->byte_len = nelem * 2;
        else if (te->type == 12) te->byte_len = (nelem / 256) * 144;
        else if (te->type == 14) te->byte_len = (nelem / 256) * 210;
        else te->byte_len = nelem;
    }

    map->tensor_data_start = (pos + 31) & ~31ULL;
    return true;
}

static const GgufTensorEntry* win32_gguf_find_tensor(const Win32GgufMap* map, const char* name) {
    if (!map || !map->tensors) return NULL;
    for (uint64_t t = 0; t < map->tensor_count; ++t) {
        if (strcmp(map->tensors[t].name, name) == 0) {
            return &map->tensors[t];
        }
    }
    return NULL;
}

static const GgufKvEntry* win32_gguf_find_kv(const Win32GgufMap* map, const char* key) {
    if (!map || !map->kvs) return NULL;
    for (uint64_t k = 0; k < map->kv_count; ++k) {
        if (strcmp(map->kvs[k].key, key) == 0) return &map->kvs[k];
    }
    return NULL;
}

// Read a scalar metadata value as double. Handles the integer, float and bool
// types; returns false for strings, arrays and unknown types.
static bool win32_gguf_kv_scalar(const Win32GgufMap* map, const char* key, double* out) {
    const GgufKvEntry* kv = win32_gguf_find_kv(map, key);
    if (!kv) return false;
    const uint8_t* p = map->base_ptr + kv->value_pos;
    switch (kv->vtype) {
        case 0:  *out = (double)(*(const uint8_t*)p);  return true;
        case 1:  *out = (double)(*(const int8_t*)p);   return true;
        case 2:  *out = (double)(*(const uint16_t*)p); return true;
        case 3:  *out = (double)(*(const int16_t*)p);  return true;
        case 4:  *out = (double)(*(const uint32_t*)p); return true;
        case 5:  *out = (double)(*(const int32_t*)p);  return true;
        case 6:  *out = (double)(*(const float*)p);    return true;
        case 7:  *out = (double)(*(const uint8_t*)p);  return true;
        case 10: *out = (double)(*(const uint64_t*)p); return true;
        case 11: *out = (double)(*(const int64_t*)p);  return true;
        case 12: *out = *(const double*)p;             return true;
        default: return false;
    }
}

// Read an array of small integers (i32, u32 or bool elements) into `out`,
// collapsing each element to 0/1. Returns the element count, or 0 on a type
// mismatch.
static uint32_t win32_gguf_kv_u8_array(const Win32GgufMap* map, const char* key,
                                       uint8_t* out, uint32_t max_out) {
    const GgufKvEntry* kv = win32_gguf_find_kv(map, key);
    if (!kv || kv->vtype != 9) return 0;
    const uint8_t* p = map->base_ptr + kv->value_pos;
    const uint32_t etype = *(const uint32_t*)p;
    const uint64_t count = *(const uint64_t*)(p + 4);
    if (etype != 7 && etype != 4 && etype != 5 && etype != 0 && etype != 1) return 0;
    if (count > max_out) return 0;
    const uint8_t* v = p + 12;
    const size_t elem = (etype == 7 || etype == 0 || etype == 1) ? 1u : 4u;
    for (uint64_t i = 0; i < count; ++i) {
        if (etype == 7 || etype == 0) out[i] = v[i * elem];
        else if (etype == 1) out[i] = (uint8_t)(((const int8_t*)v)[i]);
        else if (etype == 4) out[i] = (uint8_t)(((const uint32_t*)v)[i] != 0);
        else out[i] = (uint8_t)(((const int32_t*)v)[i] != 0);
    }
    return (uint32_t)count;
}

// Read an integer array (i32 or u32 elements) into `out`. Returns the element
// count, or 0 on a type mismatch.
static uint32_t win32_gguf_kv_u32_array(const Win32GgufMap* map, const char* key,
                                        uint32_t* out, uint32_t max_out) {
    const GgufKvEntry* kv = win32_gguf_find_kv(map, key);
    if (!kv || kv->vtype != 9) return 0;
    const uint8_t* p = map->base_ptr + kv->value_pos;
    const uint32_t etype = *(const uint32_t*)p;
    const uint64_t count = *(const uint64_t*)(p + 4);
    if (etype != 4 && etype != 5) return 0;
    if (count > max_out) return 0;
    const uint8_t* v = p + 12;
    for (uint64_t i = 0; i < count; ++i) {
        out[i] = (etype == 4) ? ((const uint32_t*)v)[i]
                              : (uint32_t)((const int32_t*)v)[i];
    }
    return (uint32_t)count;
}

static void win32_gguf_close(Win32GgufMap* map) {
    if (map->tensors) free(map->tensors);
    if (map->kvs) free(map->kvs);
    if (map->base_ptr) UnmapViewOfFile(map->base_ptr);
    if (map->hMapping) CloseHandle(map->hMapping);
    if (map->hFile && map->hFile != INVALID_HANDLE_VALUE) CloseHandle(map->hFile);
    memset(map, 0, sizeof(*map));
}

#endif // VELOX_GGUF_H
