#define _GNU_SOURCE
#include "gguf.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static const int SCALAR_SIZE[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};

typedef struct { const uint8_t *p, *end; } Cur;
static uint64_t u64(Cur *c) { uint64_t v; memcpy(&v, c->p, 8); c->p += 8; return v; }
static uint32_t u32(Cur *c) { uint32_t v; memcpy(&v, c->p, 4); c->p += 4; return v; }
static char *str(Cur *c) { uint64_t n = u64(c); char *s = malloc(n + 1); memcpy(s, c->p, n); s[n] = 0; c->p += n; return s; }

static void skip_val(Cur *c, int t) {
    if (t == 8) { uint64_t n = u64(c); c->p += n; return; }
    if (t == 9) {
        int et = u32(c); uint64_t n = u64(c);
        if (et == 8) for (uint64_t i = 0; i < n; i++) { uint64_t l = u64(c); c->p += l; }
        else c->p += n * SCALAR_SIZE[et];
        return;
    }
    c->p += SCALAR_SIZE[t];
}

uint64_t gguf_type_row_bytes(int type, uint64_t n) {
    switch (type) {
    case GT_F32: return n * 4;
    case GT_F16: return n * 2;
    case GT_Q4_K: return n / 256 * 144;
    case GT_Q6_K: return n / 256 * 210;
    default: fprintf(stderr, "unsupported ggml type %d\n", type); exit(1);
    }
}

int gguf_open(GGUF *g, const char *path) {
    memset(g, 0, sizeof *g);
    g->fd = open(path, O_RDONLY);
    if (g->fd < 0) { perror(path); return -1; }
    struct stat st; fstat(g->fd, &st); g->size = st.st_size;
    g->base = mmap(NULL, g->size, PROT_READ, MAP_SHARED, g->fd, 0);
    if (g->base == MAP_FAILED) { perror("mmap"); return -1; }
    Cur c = {g->base, g->base + g->size};
    if (memcmp(c.p, "GGUF", 4)) { fprintf(stderr, "not GGUF\n"); return -1; }
    c.p += 4;
    if (u32(&c) != 3) { fprintf(stderr, "GGUF version != 3\n"); return -1; }
    g->nt = (int)u64(&c); g->nkv = (int)u64(&c);
    g->kv = calloc(g->nkv, sizeof(GKV)); g->t = calloc(g->nt, sizeof(GTensor));
    for (int i = 0; i < g->nkv; i++) {
        GKV *kv = &g->kv[i];
        kv->key = str(&c); kv->type = u32(&c);
        if (kv->type == 9) {
            kv->arr_type = u32(&c); kv->arr_n = u64(&c); kv->val = c.p;
            if (kv->arr_type == 8) for (uint64_t k = 0; k < kv->arr_n; k++) { uint64_t l = u64(&c); c.p += l; }
            else c.p += kv->arr_n * SCALAR_SIZE[kv->arr_type];
        } else { kv->val = c.p; skip_val(&c, kv->type); }
    }
    uint64_t align = (uint64_t)gguf_int(g, "general.alignment", 32);
    uint64_t *offs = malloc(sizeof(uint64_t) * g->nt);
    for (int i = 0; i < g->nt; i++) {
        GTensor *t = &g->t[i];
        t->name = str(&c); t->ndim = u32(&c);
        uint64_t ne = 1;
        for (int d = 0; d < 4; d++) t->dims[d] = 1;
        for (int d = 0; d < t->ndim; d++) { t->dims[d] = u64(&c); ne *= t->dims[d]; }
        t->type = u32(&c); offs[i] = u64(&c);
        t->nbytes = gguf_type_row_bytes(t->type, t->dims[0]) * (ne / t->dims[0]);
    }
    uint64_t data = ((uint64_t)(c.p - g->base) + align - 1) / align * align;
    for (int i = 0; i < g->nt; i++) g->t[i].data = g->base + data + offs[i];
    free(offs);
    return 0;
}

void gguf_close(GGUF *g) { munmap((void *)g->base, g->size); close(g->fd); }

const GKV *gguf_kv(const GGUF *g, const char *key) {
    for (int i = 0; i < g->nkv; i++) if (!strcmp(g->kv[i].key, key)) return &g->kv[i];
    return NULL;
}

int64_t gguf_int(const GGUF *g, const char *key, int64_t d) {
    const GKV *kv = gguf_kv(g, key); if (!kv) return d;
    switch (kv->type) {
    case 0: return *(uint8_t *)kv->val; case 1: return *(int8_t *)kv->val;
    case 2: return *(uint16_t *)kv->val; case 3: return *(int16_t *)kv->val;
    case 4: return *(uint32_t *)kv->val; case 5: return *(int32_t *)kv->val;
    case 10: return *(uint64_t *)kv->val; case 11: return *(int64_t *)kv->val;
    case 7: return *(uint8_t *)kv->val;
    }
    return d;
}

double gguf_float(const GGUF *g, const char *key, double d) {
    const GKV *kv = gguf_kv(g, key); if (!kv) return d;
    if (kv->type == 6) { float f; memcpy(&f, kv->val, 4); return f; }
    if (kv->type == 12) { double f; memcpy(&f, kv->val, 8); return f; }
    return (double)gguf_int(g, key, (int64_t)d);
}

const GTensor *gguf_tensor(const GGUF *g, const char *name) {
    for (int i = 0; i < g->nt; i++) if (!strcmp(g->t[i].name, name)) return &g->t[i];
    return NULL;
}

const uint8_t **gguf_str_index(const GKV *kv) {
    const uint8_t **ix = malloc(sizeof(*ix) * kv->arr_n);
    const uint8_t *p = kv->val;
    for (uint64_t i = 0; i < kv->arr_n; i++) { ix[i] = p; uint64_t l; memcpy(&l, p, 8); p += 8 + l; }
    return ix;
}

const char *gguf_arr_str(const GKV *kv, uint64_t i, uint64_t *len) {
    const uint8_t *p = kv->val;
    for (uint64_t k = 0; k < i; k++) { uint64_t l; memcpy(&l, p, 8); p += 8 + l; }
    memcpy(len, p, 8); return (const char *)p + 8;
}
