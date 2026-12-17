// Minimal GGUF v3 reader: mmap the file, index metadata and tensors.
#pragma once
#include <stddef.h>
#include <stdint.h>

enum { GT_F32 = 0, GT_F16 = 1, GT_Q4_K = 12, GT_Q6_K = 14 };

typedef struct {
    const char *name;   // points into a heap copy (NUL-terminated)
    int type;           // ggml type id
    int ndim;
    uint64_t dims[4];   // dims[0] = innermost (row length)
    uint64_t nbytes;
    const uint8_t *data;
} GTensor;

typedef struct {
    const char *key;
    int type;           // gguf value type
    const uint8_t *val; // raw pointer to value bytes in the mmap
    int arr_type;       // for arrays
    uint64_t arr_n;
} GKV;

typedef struct {
    int fd;
    const uint8_t *base;
    size_t size;
    int nkv, nt;
    GKV *kv;
    GTensor *t;
} GGUF;

int gguf_open(GGUF *g, const char *path);
void gguf_close(GGUF *g);
const GKV *gguf_kv(const GGUF *g, const char *key);
int64_t gguf_int(const GGUF *g, const char *key, int64_t dflt);
double gguf_float(const GGUF *g, const char *key, double dflt);
const GTensor *gguf_tensor(const GGUF *g, const char *name);
// array iteration: string element i (length via *len), int element i
const char *gguf_arr_str(const GKV *kv, uint64_t i, uint64_t *len);
// string arrays are variable-length: build an index once for O(1) access
const uint8_t **gguf_str_index(const GKV *kv);
uint64_t gguf_type_row_bytes(int type, uint64_t n);
