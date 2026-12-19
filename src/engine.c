#define _GNU_SOURCE
#include "engine.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <signal.h>
#include <stdint.h>

// The PTX kernels, assembled by ptxas at build time (build/*.cubin), are embedded LZMA-compressed (tools/pack_cubin.py:
// u32 count, u32 size of each cubin, u32 lc|lp<<8|pb<<16, the raw LZMA1 stream) and decoded at start (lzma_dec).
__asm__(".section .rodata\n.balign 8\n.global qe_ptx\nqe_ptx:\n.incbin \"build/kernels.lz\"\n"
        ".global qe_ptx_end\nqe_ptx_end:\n.byte 0\n.previous\n");
extern const char qe_ptx[], qe_ptx_end[];
// Raw LZMA1 decoder (after Igor Pavlov's LzmaSpec.cpp): decodes exactly n bytes into d; returns bytes consumed
// from s, or 0 on a malformed stream. lc + lp <= 4.
typedef struct { const uint8_t *s, *e; uint32_t r, c; } Rc;
static void rc_norm(Rc *k) { if (k->r < 1u << 24) { k->r <<= 8; k->c = k->c << 8 | (k->s < k->e ? *k->s++ : 0); } }
static unsigned rc_bit(Rc *k, uint16_t *p) {
    uint32_t b = (k->r >> 11) * *p; unsigned v = k->c >= b;
    if (v) { k->r -= b; k->c -= b; *p -= *p >> 5; } else { k->r = b; *p += (2048 - *p) >> 5; }
    rc_norm(k); return v;
}
static unsigned rc_tree(Rc *k, uint16_t *p, int n) { unsigned m = 1; for (int i = 0; i < n; i++) m = m << 1 | rc_bit(k, p + m); return m - (1u << n); }
static unsigned rc_rtree(Rc *k, uint16_t *p, int n) {
    unsigned m = 1, s = 0;
    for (int i = 0; i < n; i++) { unsigned b = rc_bit(k, p + m); m = m << 1 | b; s |= b << i; }
    return s;
}
typedef struct { uint16_t ch, ch2, lo[16][8], mid[16][8], hi[256]; } LzLen;
static unsigned rc_len(Rc *k, LzLen *l, unsigned ps) {
    if (!rc_bit(k, &l->ch)) return rc_tree(k, l->lo[ps], 3);
    if (!rc_bit(k, &l->ch2)) return 8 + rc_tree(k, l->mid[ps], 3);
    return 16 + rc_tree(k, l->hi, 8);
}
typedef struct {
    uint16_t match[12 << 4], rep[12], g0[12], g1[12], g2[12], long0[12 << 4], slot[4][64], pos[115], align[16];
    LzLen ml, rl; uint16_t lit[0x300 << 4];
} LzP;
static size_t lzma_dec(const uint8_t *s, size_t sn, uint8_t *d, size_t n, unsigned lc, unsigned lp, unsigned pb) {
    if (lc + lp > 4 || pb > 4 || sn < 5 || s[0]) return 0;
    LzP *P = malloc(sizeof *P); if (!P) return 0;
    for (uint16_t *q = (uint16_t *)P; q < (uint16_t *)(P + 1); q++) *q = 1024;
    Rc k = { s + 5, s + sn, 0xFFFFFFFFu, (uint32_t)s[1] << 24 | s[2] << 16 | s[3] << 8 | s[4] };
    size_t o = 0; uint32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0; unsigned st = 0, pm = (1u << pb) - 1, lm = (1u << lp) - 1;
    while (o < n) {
        unsigned ps = o & pm, len;
        if (!rc_bit(&k, &P->match[st << 4 | ps])) {
            uint16_t *p = P->lit + 0x300 * (((o & lm) << lc) + (o ? d[o - 1] >> (8 - lc) : 0));
            unsigned y = 1;
            if (st >= 7) {
                if (r0 >= o) break;
                unsigned mb = d[o - r0 - 1];
                do { unsigned b = mb >> 7 & 1, v; mb <<= 1; v = rc_bit(&k, p + ((1 + b) << 8) + y); y = y << 1 | v; if (v != b) break; }
                while (y < 0x100);
            }
            while (y < 0x100) y = y << 1 | rc_bit(&k, p + y);
            d[o++] = (uint8_t)y; st = st < 4 ? 0 : st < 10 ? st - 3 : st - 6;
            continue;
        }
        if (rc_bit(&k, &P->rep[st])) {
            if (!o) break;
            if (!rc_bit(&k, &P->g0[st])) {
                if (!rc_bit(&k, &P->long0[st << 4 | ps])) { st = st < 7 ? 9 : 11; d[o] = d[o - r0 - 1]; o++; continue; }
            } else {
                uint32_t t;
                if (!rc_bit(&k, &P->g1[st])) t = r1;
                else { if (!rc_bit(&k, &P->g2[st])) t = r2; else { t = r3; r3 = r2; } r2 = r1; }
                r1 = r0; r0 = t;
            }
            len = rc_len(&k, &P->rl, ps); st = st < 7 ? 8 : 11;
        } else {
            r3 = r2; r2 = r1; r1 = r0;
            len = rc_len(&k, &P->ml, ps); st = st < 7 ? 7 : 10;
            unsigned sl = rc_tree(&k, P->slot[len < 3 ? len : 3], 6);
            if (sl < 4) r0 = sl;
            else {
                unsigned nd = (sl >> 1) - 1; r0 = (2 | (sl & 1)) << nd;
                if (sl < 14) r0 += rc_rtree(&k, P->pos + r0 - sl, nd);
                else {
                    uint32_t v = 0;
                    for (nd -= 4; nd--;) { k.r >>= 1; uint32_t t = k.c >= k.r; if (t) k.c -= k.r; v = v << 1 | t; rc_norm(&k); }
                    r0 += v << 4; r0 += rc_rtree(&k, P->align, 4);
                }
            }
            if (r0 == 0xFFFFFFFFu) break;   // end marker
        }
        if (r0 >= o) break;
        for (len += 2; len-- && o < n; o++) d[o] = d[o - r0 - 1];   // a match may overlap its own output
    }
    free(P);
    return o == n ? (size_t)(k.s - s) : 0;
}

// ---------------- resident weights (qe --serve / --attach) ----------------
// A server process loads the weights once and exports the device arena (CUDA IPC); a client maps it instead of
// uploading 4.3 GB. The handle file says which model file (size, mtime, inode) and which build (hash of the
// embedded kernels, which fix the weight layout) the arena holds; any mismatch falls back to a normal load.
// The arena also holds a raw copy of token_embd (the normal load keeps it in pinned host memory).
int qe_resident, qe_pin_embd; Cu *qe_share_cu;
#define RES_MAGIC 0x3152455349444e54ULL
typedef struct { uint64_t magic, build, fsize, fmtime, fino, arena, embd_off; int64_t pid; CUipcMemHandle h; } ResHdr;
static void res_path(char *p, size_t n) { const char *d = getenv("XDG_RUNTIME_DIR"); snprintf(p, n, "%s/qe-resident", d && *d ? d : "/tmp"); }
static uint64_t res_build(void) {
    uint64_t h = 1469598103934665603ULL + sizeof(ResHdr);
    for (const char *c = qe_ptx; c < qe_ptx_end; c++) h = (h ^ (uint8_t)*c) * 1099511628211ULL;
    return h;
}
static void res_ident(const char *model, ResHdr *r) {
    struct stat st; memset(r, 0, sizeof *r);
    if (stat(model, &st) == 0) { r->fsize = st.st_size; r->fmtime = st.st_mtime; r->fino = st.st_ino; }
    r->magic = RES_MAGIC; r->build = res_build();
}
// a live server's header for this model, build and arena size; else 0 and *why
static int res_find(const char *model, uint64_t arena, ResHdr *out, const char **why) {
    char p[512]; res_path(p, sizeof p); ResHdr want; res_ident(model, &want);
    FILE *f = fopen(p, "rb");
    if (!f) { *why = "no server running"; return 0; }
    int ok = fread(out, sizeof *out, 1, f) == 1; fclose(f);
    if (!ok || out->magic != RES_MAGIC) { *why = "bad handle file"; return 0; }
    if (out->build != want.build) { *why = "server is a different qe build"; return 0; }
    if (out->fsize != want.fsize || out->fmtime != want.fmtime || out->fino != want.fino) { *why = "server holds a different model file"; return 0; }
    if (out->arena != arena) { *why = "server arena size differs"; return 0; }
    if (kill((pid_t)out->pid, 0) != 0) { *why = "server process is gone"; return 0; }
    return 1;
}
int engine_serve(Engine *e, const char *model) {
    engine_upload_join(e);
    ResHdr r; res_ident(model, &r);
    r.arena = e->res_arena; r.embd_off = e->res_embd_off; r.pid = getpid();
    CK(cuIpcGetMemHandle(&r.h, e->arena));
    char p[512], tmp[600]; res_path(p, sizeof p); snprintf(tmp, sizeof tmp, "%s.%d", p, (int)getpid());
    sigset_t ss; sigemptyset(&ss); sigaddset(&ss, SIGINT); sigaddset(&ss, SIGTERM); sigaddset(&ss, SIGHUP);
    pthread_sigmask(SIG_BLOCK, &ss, NULL);   // before the file appears: a stop request is never lost
    FILE *f = fopen(tmp, "wb");
    if (!f || fwrite(&r, sizeof r, 1, f) != 1 || fclose(f) || chmod(tmp, 0600) || rename(tmp, p)) { perror(p); return 1; }
    fprintf(stderr, "[qe] serving %.2f GB of weights (%s); qe --attach maps them. Stop with SIGINT/SIGTERM once no client runs.\n",
            r.arena / 1e9, p);
    int sig; sigwait(&ss, &sig);
    ResHdr cur; f = fopen(p, "rb");   // remove the handle only if it is still ours
    if (f) { if (fread(&cur, sizeof cur, 1, f) == 1 && cur.pid == r.pid) unlink(p); fclose(f); }
    fprintf(stderr, "[qe] server stopped (signal %d)\n", sig);
    return 0;
}

// Single-stream speculative decoding by prompt lookup: draft tokens are what followed the latest earlier occurrence of
// the last n tokens (n = 4..2) of prompt + output; else the n-gram table's chain (below); else the most frequent
// follower of the last token in the text. One step of 1 + d rows (slot 0, positions pos..pos+d) checks them.
// Rows are independent and bit-identical to single-row steps, so the output is exactly the plain greedy one; a
// rejected row's K/V is rewritten by the step that next reaches its position, before any row attends to it.
#define SPEC_ROWS 4
// rows a step may run: speculative steps add draft rows (single stream: up to SPEC_ROWS; batches of <= 8: up to 4 per
// sequence, at most 32), so logits, state and history are sized for that many rows
// (a lone stream: SPEC_LONG, for long in-text matches)
#define SPEC_LONG 8
static int spec_rmax(int bmax) { return bmax == 1 ? SPEC_LONG : bmax <= 8 ? 4 * bmax : bmax; }
// n-gram draft table (tools/gen_ngram.py, embedded after the cubins): the most frequent next token after 1, 2 or 3
// tokens in qe's own output on 2,921 prompts unrelated to the bench's. Sorted keys, binary search.
// A fallback section (n0) holds the most frequent next token after every other corpus token, at any share: spec_draft
// drafts it only when nothing else does.
static uint32_t ng_n0, *ng_k0, *ng_v0; static int ng_nofb, ng_fb;   // ng_fb: single stream only (batches of 4: -0.8%)
static uint32_t ng_n1, ng_n2, ng_n3, *ng_k1, *ng_v1, *ng_v2, *ng_v3; static uint64_t *ng_k2, *ng_k3; static int ng_off, ng_last;
static const uint8_t *ng_keys(const uint8_t *p, const uint8_t *e, uint32_t n, uint32_t *k32, uint64_t *k64) {
    uint64_t x = 0;   // n varint deltas of sorted keys
    for (uint32_t i = 0; i < n; i++) {
        uint64_t v = 0; int sh = 0;
        do { if (p >= e || sh > 63) return NULL; v |= (uint64_t)(*p & 127) << sh; sh += 7; } while (*p++ & 128);
        x += v;
        if (k32) k32[i] = (uint32_t)x; else k64[i] = x;
    }
    return p;
}
static const uint8_t *ng_vals(const uint8_t *p, const uint8_t *e, uint32_t n, uint32_t *v) {
    if (!p || (size_t)(e - p) < 3 * (size_t)n) return NULL;   // n 3-byte token ids
    for (uint32_t i = 0; i < n; i++, p += 3) v[i] = p[0] | p[1] << 8 | (uint32_t)p[2] << 16;
    return p;
}
static void ngram_load(const uint8_t *p, size_t n) {
    const uint8_t *e = p + n; uint32_t n1, n2, n3;
    if (n < 12 || ng_k1) return;   // (a second engine: the table is loaded)
    memcpy(&n1, p, 4); memcpy(&n2, p + 4, 4); memcpy(&n3, p + 8, 4); p += 12;
    ng_k1 = malloc(4 * (size_t)n1 + 1); ng_v1 = malloc(4 * (size_t)n1 + 1); ng_k2 = malloc(8 * (size_t)n2 + 1); ng_v2 = malloc(4 * (size_t)n2 + 1);
    ng_k3 = malloc(8 * (size_t)n3 + 1); ng_v3 = malloc(4 * (size_t)n3 + 1);
    p = ng_keys(p, e, n1, ng_k1, NULL); p = ng_vals(p, e, n1, ng_v1);
    if (p) p = ng_keys(p, e, n2, NULL, ng_k2);
    p = ng_vals(p, e, n2, ng_v2);
    if (p) p = ng_keys(p, e, n3, NULL, ng_k3);
    if (!(p = ng_vals(p, e, n3, ng_v3))) return;   // no table: drafts fall back to the text
    ng_n1 = n1, ng_n2 = n2, ng_n3 = n3;
    uint32_t n0;
    ng_nofb = getenv("QE_NOFALLBACK") != NULL;
    if ((size_t)(e - p) < 4) return;
    memcpy(&n0, p, 4); p += 4;
    ng_k0 = malloc(4 * (size_t)n0 + 1); ng_v0 = malloc(4 * (size_t)n0 + 1);
    if (ng_vals(ng_keys(p, e, n0, ng_k0, NULL), e, n0, ng_v0)) ng_n0 = n0;
}
static int ngram_fallback(int b) {   // the fallback section's next token after b, else -1
    uint32_t lo = 0, hi = ng_n0;
    while (lo < hi) { uint32_t m = (lo + hi) / 2; if (ng_k0[m] < (uint32_t)b) lo = m + 1; else hi = m; }
    return lo < ng_n0 && ng_k0[lo] == (uint32_t)b ? (int)ng_v0[lo] : -1;
}
static int ngram_next(int z, int a, int b) {   // next token after (z, a, b) (z >= 0), else after (a, b), else after b, else -1
    uint64_t k = (uint64_t)a * 151936 + (uint64_t)b; uint32_t lo = 0, hi = ng_n3;
    if (z >= 0) {
        uint64_t k3 = (uint64_t)z * 151936 * 151936 + k;
        while (lo < hi) { uint32_t m = (lo + hi) / 2; if (ng_k3[m] < k3) lo = m + 1; else hi = m; }
        if (lo < ng_n3 && ng_k3[lo] == k3) return (int)ng_v3[lo];
    }
    lo = 0; hi = ng_n2;
    while (lo < hi) { uint32_t m = (lo + hi) / 2; if (ng_k2[m] < k) lo = m + 1; else hi = m; }
    if (lo < ng_n2 && ng_k2[lo] == k) return (int)ng_v2[lo];
    lo = 0; hi = ng_n1;
    while (lo < hi) { uint32_t m = (lo + hi) / 2; if (ng_k1[m] < (uint32_t)b) lo = m + 1; else hi = m; }
    return lo < ng_n1 && ng_k1[lo] == (uint32_t)b ? (int)ng_v1[lo] : -1;
}
static int hist_follow(const int *h, int n) {   // the most frequent follower of h[n-1] in h, latest 256 occurrences,
    for (int j = n - 2; j >= 0; j--) {               // latest on ties; -1 if it never occurred
        if (h[j] != h[n - 1]) continue;
        int f[256], nf = 0, best = h[j + 1], bc = 0;
        for (int i = j; i >= 0 && nf < 256; i--) if (h[i] == h[n - 1]) f[nf++] = h[i + 1];
        for (int x = 0; x < nf; x++) {
            int c = 0; for (int y = 0; y < nf; y++) c += f[y] == f[x];
            if (c > bc) bc = c, best = f[x];
        }
        return best;
    }
    return -1;
}
static int sp_text, sp_chain, sp_fb;   // the last spec_draft: from an in-text match; its table chain's length (d holds it)
static int spec_draft(const int *h, int n, int *d, int lmax) {   // lmax: drafts allowed for an in-text match of >= 3
    ng_last = 0; sp_text = 1; sp_chain = 0; sp_fb = 0;
    for (int m = n - 1 < 4 ? n - 1 : 4; m >= 2; m--)
        for (int j = n - m - 1; j >= 0; j--) {
            int k = 0; while (k < m && h[j + k] == h[n - m + k]) k++;
            if (k < m) continue;
            int len = m >= 3 ? lmax : SPEC_ROWS - 1, a = n - (j + m);
            if (len > a) len = a;
            memcpy(d, h + j + m, sizeof(int) * len);
            return len;
        }
    sp_text = 0;
    if (!ng_off && n >= 2) {   // a chain of 3 drafts a 4-row step; 1 or 2 draft a 2-row step
        int k = 0, z = n >= 3 ? h[n - 3] : -1, a = h[n - 2], b = h[n - 1];
        for (; k < SPEC_ROWS - 1; k++) { int t = ngram_next(z, a, b); if (t < 0) break; d[k] = t; z = a; a = b; b = t; }
        sp_chain = k;
        if (k) return ng_last = 1, k == SPEC_ROWS - 1 ? k : 1;
    }
    int t = hist_follow(h, n);   // 1 token (2-row step): the in-text follower of the last token
    if (t < 0 && ng_fb && !ng_off && !ng_nofb && n >= 1) t = ngram_fallback(h[n - 1]), sp_fb = t >= 0;
    if (t < 0) return 0;
    d[0] = t;
    return 1;
}
// tree speculation: a second candidate for the first draft token (!= first), checked by one leaf row at the same
// position; from the n-gram table, else (not after an in-text draft: hit rate 7%, build/sim15.py) the last token's
// in-text follower, else the in-text match. -1: none
static int spec_alt(const int *h, int n, int first) {
    if (!ng_off && n >= 2) { int t = ngram_next(n >= 3 ? h[n - 3] : -1, h[n - 2], h[n - 1]); if (t >= 0 && t != first) return t; }
    if (sp_text && !getenv("QE_TREEALL")) return -1;
    int t = hist_follow(h, n); if (t >= 0 && t != first) return t;
    for (int m = n - 1 < 4 ? n - 1 : 4; m >= 2; m--)
        for (int j = n - m - 1; j >= 0; j--) {
            int k = 0; while (k < m && h[j + k] == h[n - m + k]) k++;
            if (k == m) return h[j + m] != first ? h[j + m] : -1;
        }
    return -1;
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static const int GRAPH_B[QE_NGRAPH] = {1, 2, 4, 8, 16, 32, 64};
// smallest graph batch >= B (B <= 64)
static int graph_round(int B) { int i = 0; while (i < QE_NGRAPH - 1 && GRAPH_B[i] < B) i++; return GRAPH_B[i]; }

// Weights are sub-allocated from one device arena; uploads are queued and run in bulk (cu_upload_all).
static UpJob up_jobs[512]; static int up_n, up_group; static CUdeviceptr up_next;
// the kernel images are decoded on their own thread while cu_init_thread creates the context
static uint8_t *lz_img; static pthread_t lz_th;
static void *lz_thread(void *a) {
    (void)a; const uint32_t *h = (const uint32_t *)qe_ptx;
    size_t raw = 0, hl = 4 * (2 + (size_t)h[0]);
    for (uint32_t i = 0; i < h[0]; i++) raw += h[1 + i];
    uint32_t pr = h[1 + h[0]];
    lz_img = aligned_alloc(16, raw);
    if (h[0] != 4 || !lzma_dec((const uint8_t *)qe_ptx + hl, (size_t)(qe_ptx_end - qe_ptx) - hl, lz_img, raw,
                               pr & 255, pr >> 8 & 255, pr >> 16 & 255)) {
        fprintf(stderr, "qe: corrupt embedded kernels\n"); exit(1);
    }
    return NULL;
}
static void *cu_init_thread(void *a) {
    Engine *e = a; const uint32_t *h = (const uint32_t *)qe_ptx;
    if (qe_share_cu) {   // a draft model: the target's context and kernels (no second context: -0.1 s, -90 MiB)
        cu_ctx_share(&e->cu, qe_share_cu);
        pthread_join(lz_th, NULL); free(lz_img); lz_img = NULL;
        return NULL;
    }
    cu_ctx(&e->cu);
    pthread_join(lz_th, NULL);
    cu_modules(&e->cu, (const char *)lz_img, (const char *)lz_img + h[1], (const char *)lz_img + h[1] + h[2]);
    ngram_load(lz_img + h[1] + h[2] + h[3], h[4]);
    free(lz_img); lz_img = NULL;   // cuModuleLoadData copied the images
    return NULL;
}

static CUdeviceptr up(Engine *e, const GTensor *t, int *type) {
    if (type) *type = t->type;
    e->weight_bytes += t->nbytes;
    CUdeviceptr d = up_next; up_next += (t->nbytes + 255) & ~(size_t)255;
    up_jobs[up_n++] = (UpJob){t, d, up_group};
    return d;
}

// Cold page cache: the disk (3.6 GB/s through LUKS here) is the bottleneck, and it
// would sit idle while cuInit runs. A prefetch thread starts right after the header parse and pread 2 MB pieces in
// file order into the page cache, skipping pieces mincore reports resident, so a warm start does no extra work.
#define PF_PIECE ((size_t)2 << 20)
static struct { int fd; const uint8_t *base; size_t *off; int n; int next; } pf;
static void pf_add(const GTensor *t) {
    size_t a = (size_t)(t->data - pf.base) & ~(PF_PIECE - 1), b = (size_t)(t->data - pf.base) + t->nbytes;
    for (; a < b; a += PF_PIECE) if (!pf.n || pf.off[pf.n - 1] != a) pf.off[pf.n++] = a;
}
static int pf_cmp(const void *x, const void *y) { size_t a = *(const size_t *)x, b = *(const size_t *)y; return a < b ? -1 : a > b; }
static void *pf_thread(void *arg) {
    (void)arg; uint8_t *buf = malloc(PF_PIECE); unsigned char vec[PF_PIECE / 4096];
    for (;;) {
        int i = __atomic_fetch_add(&pf.next, 1, __ATOMIC_RELAXED);
        if (i >= pf.n) break;
        if (mincore((void *)(pf.base + pf.off[i]), PF_PIECE, vec) == 0) {
            int all = 1; for (size_t k = 0; k < PF_PIECE / 4096; k++) all &= vec[k] & 1;
            if (all) continue;
        }
        if (pread(pf.fd, buf, PF_PIECE, pf.off[i]) < 0) break;
    }
    free(buf); return NULL;
}

// host-fed embeddings (e->hfed): stage token tok's row for position pos of KV slot seq (row seq * ctx + pos; row
// bmax * ctx: a tree leaf's, with its own host and device row); returns state[0], the device row. The device keeps a ring of e->ering rows per slot
// (position mod e->ering): every copy and every step is on cu.st, so the copy of position p + ering runs after the
// steps that read position p, and one launch reads at most PF_PIPE * PF_ROWS = 256 consecutive positions of a slot
// (prefill), far below the ring (2.3 KB of VRAM per position less: --kv8 fits ~2.8% more ctx).
// The host rows are a ring of e->hring rows per slot (all of ctx up to 4,096: 9.4 MB, not 94 MB at ctx 40,960): position p
// of a slot uses host row p mod hring. Each 256-row block remembers which wrap of the ring wrote it last and an event after its last copy;
// staging a position of a later wrap waits for that event first (only a prefill more than hring positions ahead of
// the GPU ever waits). Rewriting a position of the same wrap (a rewind) is ordered by the step syncs, as before.
static int embd_row(Engine *e, int tok, int row) {   // token_embd row of tok staged for row (slot * ctx + position)
    if (!e->hfed) return tok;
    int leaf = row == e->bmax * e->ctx, s = row / e->ctx, p = row % e->ctx, hr = leaf ? e->bmax * e->hring : s * e->hring + p % e->hring;
    int blk = leaf ? -1 : s * ((e->hring + 255) / 256) + p % e->hring / 256, gen = p / e->hring;
    if (blk >= 0 && e->hgen[blk] != gen) { if (e->hgen[blk] >= 0) CK(cuEventSynchronize(e->hev[blk])); e->hgen[blk] = gen; }
    uint8_t *h = e->estage + (size_t)hr * e->erowb;
    if (pread(e->efd, h, e->erowb, e->eoff + (size_t)tok * e->erowb) != (ssize_t)e->erowb) { perror("pread token_embd row"); exit(1); }
    int dr = leaf ? e->bmax * e->ering : s * e->ering + p % e->ering;
    CK(cuMemcpyHtoDAsync(e->embd + (size_t)dr * e->erowb, h, e->erowb, e->cu.st));
    if (blk >= 0) CK(cuEventRecord(e->hev[blk], e->cu.st));
    return dr;
}
static int embd_at(Engine *e, int tok, int seq, int pos) { return embd_row(e, tok, seq * e->ctx + pos); }
// token_embd -> mapped pinned host memory (a decode step reads one 2.3 KB row of its 350 MB), filled by
// pread on its own thread from t = 0 (no context needed: it overlaps cuInit); pinned once the context exists
static void *embd_fill(void *a) {
    Engine *e = a; const GTensor *t = e->w.embd;
    e->embd_host = cu_thp_alloc(t->nbytes);
    size_t off = (size_t)(t->data - e->g.base), got = 0;
    while (got < t->nbytes) {
        ssize_t r = pread(e->g.fd, (uint8_t *)e->embd_host + got, t->nbytes - got, off + got);
        if (r <= 0) { perror("pread token_embd"); exit(1); }
        got += r;
    }
    return NULL;
}
// a batch whose steps feed themselves (no speculative steps: QE_NOSPEC, QE_STEPWISE, one token) needs the whole table:
// read and pin it now, and drop the graphs (they hold the staging buffer's address)
static void graphs_drop(Engine *e) {   // the captured step and prefill graphs (they hold buffer addresses)
    for (int i = 0; i < QE_NGRAPH; i++) if (e->step[i]) { CK(cuGraphExecDestroy(e->step[i])); e->step[i] = 0; }
    for (int m = 0; m < 2; m++) for (int i = 0; i < QE_NGRAPH; i++) if (e->lstep[m][i]) { CK(cuGraphExecDestroy(e->lstep[m][i])); e->lstep[m][i] = 0; }
    for (int i = 0; i < 10; i++) if (e->pre[i]) { CK(cuGraphExecDestroy(e->pre[i])); e->pre[i] = 0; }
}
static void hring_free(Engine *e) {
    int nb = e->bmax * ((e->hring + 255) / 256);
    for (int i = 0; i < nb && e->hev; i++) CK(cuEventDestroy(e->hev[i]));
    free(e->hev); free(e->hgen); e->hev = NULL; e->hgen = NULL;
}
static void hfed_off(Engine *e) {
    const GTensor *t = e->w.embd;
    e->embd_host = cu_thp_alloc(t->nbytes);
    for (size_t got = 0; got < t->nbytes;) {
        ssize_t r = pread(e->efd, (uint8_t *)e->embd_host + got, t->nbytes - got, e->eoff + got);
        if (r <= 0) { perror("pread token_embd"); exit(1); }
        got += r;
    }
    cu_thp_pin(e->embd_host, t->nbytes, 1);
    CK(cuStreamSynchronize(e->cu.st)); CK(cuMemFree(e->embd)); CK(cuMemFreeHost(e->estage)); e->estage = NULL; hring_free(e);
    CK(cuMemHostGetDevicePointer(&e->embd, e->embd_host, 0));
    graphs_drop(e);
    close(e->efd); e->hfed = 0;
}

// Sampling and penalties for the next engine_generate calls (qe --listen: per request). The step graphs hold them as
// kernel parameters, so a change drops those graphs (captured again on first use, a few ms each); the tree leaf runs
// only greedy without penalties.
void engine_sampling(Engine *e, float invt, float lminp, unsigned seed, unsigned topk, float topp, int pwin, float rep,
                     float freq, float pres) {
    if (!(invt > 0)) invt = 0, lminp = 0, seed = 0, topk = 0, topp = 0;
    if (!pwin) rep = freq = pres = 0;
    if (e->invt == invt && e->lminp == lminp && e->seed == seed && e->topk == topk && e->topp == topp && e->pwin == pwin &&
        e->prep == rep && e->pfreq == freq && e->ppres == pres) return;
    e->invt = invt; e->lminp = lminp; e->seed = seed; e->topk = topk; e->topp = topp;
    e->pwin = pwin; e->prep = rep; e->pfreq = freq; e->ppres = pres;
    if (pwin && !e->penw) e->penw = cu_alloc(4 * (size_t)spec_rmax(e->bmax) * 256);
    e->cu.leaf = e->bmax == 1 && !e->cu.kv8 && !e->cu.fa && !invt && !pwin && !e->masked && !getenv("QE_NOTREE");
    CK(cuStreamSynchronize(e->cu.st));
    for (int i = 0; i < QE_NGRAPH; i++) if (e->step[i]) { CK(cuGraphExecDestroy(e->step[i])); e->step[i] = 0; }
    for (int m = 0; m < 2; m++) for (int i = 0; i < QE_NGRAPH; i++) if (e->lstep[m][i]) { CK(cuGraphExecDestroy(e->lstep[m][i])); e->lstep[m][i] = 0; }
}

void engine_mask(Engine *e, int on) {
    if (on && !e->mask) { size_t nb = 4 * (size_t)((e->w.c.vocab + 31) / 32); e->mask = calloc(1, nb); e->maskd = cu_alloc(nb); }
    if (e->masked == on) return;
    e->masked = on;
    e->cu.leaf = e->bmax == 1 && !e->cu.kv8 && !e->cu.fa && !e->invt && !e->pwin && !on && !getenv("QE_NOTREE");
    CK(cuStreamSynchronize(e->cu.st));
    for (int i = 0; i < QE_NGRAPH; i++) if (e->step[i]) { CK(cuGraphExecDestroy(e->step[i])); e->step[i] = 0; }
    for (int m = 0; m < 2; m++) for (int i = 0; i < QE_NGRAPH; i++) if (e->lstep[m][i]) { CK(cuGraphExecDestroy(e->lstep[m][i])); e->lstep[m][i] = 0; }
}
// Slot 0's K/V of positions 0..n-1 to / from host memory (qe --listen's prompt stash). Every cache kind stores one row
// per position (f16: 2 KVD bytes; int8: KVD + KVD / 16; 4-bit V: KVD / 2 + KVD / 16), slot 0 first, so a prefix is
// the first n rows of each layer's K and V. Loading makes the draft model's K/V stale (it holds another history): its
// window is prefilled again on the next call.
size_t engine_kv_bytes(const Engine *e, int n) {
    size_t kvd = (size_t)e->w.c.n_kv * e->w.c.head_dim;
    size_t rk = e->cu.kv8 ? kvd + kvd / 16 : 2 * kvd, rv = e->cu.kv8 == 2 ? kvd / 2 + kvd / 16 : rk;
    return (size_t)n * (rk + rv) * e->w.c.n_layer;
}
static void kv_copy(Engine *e, int n, int ns, void *h, int load) {   // positions 0..n-1; h holds ns >= n per layer
    size_t kvd = (size_t)e->w.c.n_kv * e->w.c.head_dim;
    size_t rk = e->cu.kv8 ? kvd + kvd / 16 : 2 * kvd, rv = e->cu.kv8 == 2 ? kvd / 2 + kvd / 16 : rk;
    char *p = h;
    cu_use(&e->cu); CK(cuStreamSynchronize(e->cu.st));
    for (int l = 0; l < e->w.c.n_layer; l++) {
        if (load) { CK(cuMemcpyHtoD(e->kc[l], p, n * rk)); CK(cuMemcpyHtoD(e->vc[l], p + ns * rk, n * rv)); }
        else { CK(cuMemcpyDtoH(p, e->kc[l], n * rk)); CK(cuMemcpyDtoH(p + ns * rk, e->vc[l], n * rv)); }
        p += ns * (rk + rv);
    }
    if (load) CK(cuCtxSynchronize());   // a pageable copy may return before its DMA lands; cu.st does not wait for it
}
void engine_kv_save(Engine *e, int n, void *h) { kv_copy(e, n, n, h, 0); }
void engine_kv_load(Engine *e, int n, int ns, const void *h) {   // the first n of the ns positions h holds
    kv_copy(e, n, ns, (void *)h, 1);
    if (e->draft) ((Engine *)e->draft)->dpos = 0;
}
static void mask_upload(Engine *e) {
    if (e->masked) CK(cuMemcpyHtoDAsync(e->maskd, e->mask, 4 * (size_t)((e->w.c.vocab + 31) / 32), e->cu.st));
}

// y[B][rows] (+)= W x. The int8 tensor-core GEMM for B in {8, 16, 32, 64}, the ordered lane-per-row matvec otherwise;
// both sum every output in the same fp32 order (tools/gen_ord.py), so a sequence's tokens do not depend on B.
static void mm(Engine *e, int B, int type, CUdeviceptr w, int rows, int cols, CUdeviceptr y, int acc) {
    if (B == 8 || B == 16 || B == 32 || B == 64) k_gemm(&e->cu, type, w, rows, cols, B, e->hq, y, acc);
    else k_matvec_nt(&e->cu, type, w, rows, cols, B, e->hq, y, acc);
}

// QE_PROFILE: one un-captured step with an event after every launch, summed per kernel kind
static int prof_on, prof_n; static CUevent prof_ev[1024]; static const char *prof_name[1024];
static void prof(Engine *e, const char *name) {
    if (!prof_on) return;
    if (!prof_ev[prof_n]) CK(cuEventCreate(&prof_ev[prof_n], 0));
    prof_name[prof_n] = name; CK(cuEventRecord(prof_ev[prof_n++], e->cu.st));
}

// Independent GEMMs (k and v beside q, up beside gate) run on side branches of the step: at B = 32 the q GEMM's
// last wave and gate/up's tails leave SMs idle (+0.8% each, B = 8 and 32). Only for the GEMM batch sizes whose q, k
// and v split-K partials fit side by side in the workspace (the matvec path shares its arrival counters).
// QE_NOPAR=1 keeps them serial. Same kernels and inputs, so the same bits.
static int side_ok(Engine *e, int B) {
    static int off = -1; if (off < 0) off = getenv("QE_NOPAR") != NULL;
    const Qwen3Cfg *c = &e->w.c; int D = c->dim, QD = c->n_head * c->head_dim, KVD = c->n_kv * c->head_dim;
    size_t need = (size_t)split_for(QD, D / 256) * B * QD * 4 + 256 + 2 * ((size_t)split_for(KVD, D / 256) * B * KVD * 4 + 256);
    return !off && !prof_on && (B == 8 || B == 16 || B == 32 || B == 64) && need <= e->cu.ws_bytes;
}
// Layer l for B rows whose residual stream is x ([B][dim] f32); state as in enqueue_body
static void enqueue_layer(Engine *e, int B, CUdeviceptr state, int head, int l, CUdeviceptr x) {
    // gate/up GEMMs + silu*up + q8 in one launch (k_gemm_gu) for B = 8..32 (QE_GUMAX: largest B, 0 = off)
    const int gu_max = getenv("QE_GUMAX") ? atoi(getenv("QE_GUMAX")) : 32;
    Cu *cu = &e->cu; const Qwen3Cfg *c = &e->w.c;
    const int D = c->dim, F = c->ffn, HD = c->head_dim, QD = c->n_head * HD, KVD = c->n_kv * HD, ctx = e->ctx;
    DevLayer *L = &e->L[l];
    if (B < 8 && !getenv("QE_NOMULTI")) {   // q, k, v in one launch; at B = 1 with the rmsnorm inside it
        CUdeviceptr ww[3] = {L->q, L->k, L->v}, yy[3] = {e->q, e->k, e->v}; int rr[3] = {QD, KVD, KVD}, ty[3] = {L->tq, L->tk, L->tv};
        if (B == 1) k_matvec_multi_norm(cu, 3, D, x, L->attn_norm, c->eps, ty, ww, rr, yy);
        else { k_rmsnorm_q8(cu, B, x, L->attn_norm, D, c->eps, e->hq); prof(e, "rmsnorm"); k_matvec_multi(cu, 3, B, D, e->hq, ty, ww, rr, yy); }
        prof(e, "mm_qkv");
    } else {
        k_rmsnorm_q8(cu, B, x, L->attn_norm, D, c->eps, e->hq);
        prof(e, "rmsnorm");
        if (side_ok(e, B)) {   // k and v GEMMs on side branches beside q's (independent; own workspace slices)
            CUstream s0 = cu->st; CUdeviceptr w0 = cu->ws;
            size_t oq = (size_t)split_for(QD, D / 256) * B * QD * 4, ok = (size_t)split_for(KVD, D / 256) * B * KVD * 4;
            int o = 2 * cu->set;
            CK(cuEventRecord(cu->evf[cu->set], s0));
            for (int i = 0; i < 2; i++) {
                CK(cuStreamWaitEvent(cu->st2[o + i], cu->evf[cu->set], 0));
                cu->st = cu->st2[o + i]; cu->ws = w0 + ((oq + i * ok + 255) & ~(size_t)255);
                if (i == 0) mm(e, B, L->tk, L->k, KVD, D, e->k, 0); else mm(e, B, L->tv, L->v, KVD, D, e->v, 0);
                CK(cuEventRecord(cu->evj[o + i], cu->st2[o + i]));
            }
            cu->st = s0; cu->ws = w0;
            mm(e, B, L->tq, L->q, QD, D, e->q, 0);
            for (int i = 0; i < 2; i++) CK(cuStreamWaitEvent(s0, cu->evj[o + i], 0));
            prof(e, "mm_qkv");
        } else {
        mm(e, B, L->tq, L->q, QD, D, e->q, 0);
        prof(e, "mm_q");
        mm(e, B, L->tk, L->k, KVD, D, e->k, 0);
        prof(e, "mm_k");
        mm(e, B, L->tv, L->v, KVD, D, e->v, 0);
        prof(e, "mm_v");
        }
    }
    if (head && B == 1 && !cu->kv8 && ctx <= 4096 && !cu->asc && !getenv("QE_NOFUSE") && !getenv("QE_NOFUSE2")) {   // rope + attention, one launch
        k_attn_rope(cu, B, ctx, e->q, e->k, e->v, L->q_norm, L->k_norm, e->rope, state, e->kc[l], e->vc[l], c->eps,
                    c->n_head, c->n_kv, 1.0f / sqrtf((float)HD), &e->hq, e->att);
        prof(e, "attn_rope");
    } else {
    k_qk_norm_rope(cu, B, ctx, e->q, e->k, e->v, L->q_norm, L->k_norm, e->rope, state, e->kc[l], e->vc[l], c->eps, c->n_head, c->n_kv);
    prof(e, "qknorm_rope");
    if (e->kv_rec) CK(cuEventRecord(e->kv_rec, cu->st));         // prefill pair: this chunk's layer-l K/V is written
    if (e->kv_wait) CK(cuStreamWaitEvent(cu->st, e->kv_wait, 0));   // prefill pair: the first chunk's is
    // prefill (no head): two heads of a kv group per CTA share K/V reads (bit-identical; 3,400-token prefill -15%).
    // Decode keeps one head per CTA: the 512-thread CTA's 40 KB of shared memory leaves fewer warps per SM (B = 32 -1%).
    cu->attn_w2 = (!head || e->lmode == 2) && !getenv("QE_NOW2");
    // prefill, and single-stream steps of 2-8 rows past R2_POS (lstep graphs): two rows per CTA share K/V loads
    // (tools/gen_attnr.py)
    cu->attn_r2 = (!head || e->lmode == 1) && !getenv("QE_NOR2");
    if (!getenv("QE_NOFUSE")) {   // attention writes its output as q8 itself
        k_attn(cu, B, ctx, e->q, e->kc[l], e->vc[l], state, e->att, c->n_head, c->n_kv, 1.0f / sqrtf((float)HD), &e->hq);
        prof(e, "attn_q8");
    } else {
        k_attn(cu, B, ctx, e->q, e->kc[l], e->vc[l], state, e->att, c->n_head, c->n_kv, 1.0f / sqrtf((float)HD), NULL);
        prof(e, "attn");
        k_q8_act(cu, B, 0, e->att, 0, QD, e->hq);
        prof(e, "q8_act");
    }
    }
    mm(e, B, L->to, L->o, D, QD, x, 1);
    prof(e, "mm_o");
    if (B < 8 && L->tg == GT_Q4_K && L->tu == GT_Q4_K && split_for(F, D / 256) == 1 && !getenv("QE_NOMULTI")) {
        // gate, up, silu*up and q8 in one launch; the normed x goes to a second q8 view of hq (after 8 * F)
        Q8Buf hx = {e->hq.q + (size_t)8 * F, e->hq.d + (size_t)F, e->hq.s + (size_t)F};
        static int gun = -1; if (gun < 0) gun = getenv("QE_GUNORM") ? atoi(getenv("QE_GUNORM")) : 1024;   // largest dim (0.6B: 545 -> 566 tok/s; 8B, 4096: 80.1 -> 79.2)
        if (B == 1 && D <= gun) k_ffn_gu_norm(cu, L->gate, L->up, F, D, x, L->ffn_norm, c->eps, e->hq);   // rmsnorm inside
        else {
            k_rmsnorm_q8(cu, B, x, L->ffn_norm, D, c->eps, hx);
            prof(e, "rmsnorm");
            k_ffn_gu(cu, B, L->gate, L->up, F, D, hx, e->hq);
        }
        prof(e, "ffn_gu");
    } else if ((B == 8 || B == 16 || B == 32) && B <= gu_max && L->tg == GT_Q4_K && L->tu == GT_Q4_K && split_for(F, D / 256) == 1) {
        // gate, up, silu*up and q8 in one GEMM launch (k_gemm_gu): x's q8 goes to hx, h to hq
        k_rmsnorm_q8(cu, B, x, L->ffn_norm, D, c->eps, e->hx);
        prof(e, "rmsnorm");
        k_gemm_gu(cu, L->gate, L->up, F, D, B, e->hx, e->hq);
        prof(e, "gemm_gu");
    } else if (B == 64 && 32 <= gu_max && L->tg == GT_Q4_K && L->tu == GT_Q4_K && split_for(F, D / 256) == 1) {
        // B = 64: two 32-row k_gemm_gu launches (gate + up 584 + silu 28 -> 510 us per layer, the same bits)
        k_rmsnorm_q8(cu, B, x, L->ffn_norm, D, c->eps, e->hx);
        prof(e, "rmsnorm");
        for (int h = 0; h < 2; h++) {
            Q8Buf xh = {e->hx.q + (size_t)h * 32 * D, e->hx.d + (size_t)h * 32 * D / 32 * 4, e->hx.s + (size_t)h * 32 * D / 32 * 4};
            Q8Buf hh = {e->hq.q + (size_t)h * 32 * F, e->hq.d + (size_t)h * 32 * F / 32 * 4, e->hq.s + (size_t)h * 32 * F / 32 * 4};
            k_gemm_gu(cu, L->gate, L->up, F, D, 32, xh, hh);
        }
        prof(e, "gemm_gu");
    } else {
        k_rmsnorm_q8(cu, B, x, L->ffn_norm, D, c->eps, e->hq);
        prof(e, "rmsnorm");
        if (side_ok(e, B) && split_for(F, D / 256) == 1) {   // up's GEMM on a side branch beside gate's (split 1: no workspace)
            int o = 2 * cu->set;
            CK(cuEventRecord(cu->evf[cu->set], cu->st)); CK(cuStreamWaitEvent(cu->st2[o], cu->evf[cu->set], 0));
            CUstream s0 = cu->st; cu->st = cu->st2[o];
            mm(e, B, L->tu, L->up, F, D, e->ubuf, 0);
            CK(cuEventRecord(cu->evj[o], cu->st)); cu->st = s0;
            mm(e, B, L->tg, L->gate, F, D, e->gbuf, 0);
            CK(cuStreamWaitEvent(s0, cu->evj[o], 0));
            prof(e, "mm_gate_up");
        } else {
        mm(e, B, L->tg, L->gate, F, D, e->gbuf, 0);
        prof(e, "mm_gate");
        mm(e, B, L->tu, L->up, F, D, e->ubuf, 0);
        prof(e, "mm_up");
        }
        k_q8_act(cu, B, 1, e->gbuf, e->ubuf, F, e->hq);
        prof(e, "silu_q8");
    }
    mm(e, B, L->td, L->down, D, F, x, 1);
    prof(e, "mm_down");
}
// One forward step for B rows. state: [B][4] (tok, pos, cache slot, n_prompt); slot s's KV cache starts at s * ctx
// rows (prefill rows of one sequence share a slot). head: output + argmax.
static void enqueue_body(Engine *e, int B, CUdeviceptr state, int head) {
    Cu *cu = &e->cu; const Qwen3Cfg *c = &e->w.c;
    const int D = c->dim;
    k_embed(cu, B, e->embd, D / 256, state, e->x);
    prof(e, "embed");
    for (int l = 0; l < c->n_layer; l++) {
        enqueue_layer(e, B, state, head, l, e->x);
    }
    if (!head) return;
    k_rmsnorm_q8(cu, B, e->x, e->out_norm, D, c->eps, e->hq);
    prof(e, "rmsnorm");
    mm(e, B, e->t_out, e->out, c->vocab, D, e->logits, 0);
    prof(e, "mm_output");
    if (e->pwin) k_penalize(cu, B, e->logits, c->vocab, e->penw, e->pwin, e->prep, e->pfreq, e->ppres);
    if (e->masked) k_mask_logits(cu, B, e->logits, c->vocab, e->maskd);
    k_argmax_step(cu, B, e->ctx, e->logits, c->vocab, state, e->prompt, e->hist, e->invt, e->lminp, e->seed, e->topk, e->topp);
    prof(e, "argmax");
}
static void enqueue_step(Engine *e, int B) { enqueue_body(e, B, e->state, 1); }

// QE_PROFILE: plain (un-captured) steps from the current state, per-kernel times; the caller restores state. The
// first QE_PROFILE_WARM (default 100) steps only bring the clocks to their sustained level (one cold step reads
// ffn_gu at 154 us, against 139 us inside the decode graph); the next QE_PROFILE_N (default 20) are averaged.
static void prof_step(Engine *e, int B) {
    int warm = getenv("QE_PROFILE_WARM") ? atoi(getenv("QE_PROFILE_WARM")) : 100;
    int n = getenv("QE_PROFILE_N") ? atoi(getenv("QE_PROFILE_N")) : 20;
    unsigned st[4 * 64]; cu_d2h(st, e->state, (size_t)B * 16);
    const char *kinds[32]; double sum[32]; int cnt[32], nk = 0; double tot = 0;
    for (int it = 0; it < warm + n; it++) {
        int on = it >= warm;
        prof_on = on; prof_n = 0; prof(e, "start"); enqueue_step(e, B); prof_on = 0;
        CK(cuStreamSynchronize(e->cu.st)); cu_h2d(e->state, st, (size_t)B * 16);
        for (int i = 1; on && i < prof_n; i++) {
            float ms; CK(cuEventElapsedTime(&ms, prof_ev[i - 1], prof_ev[i])); ms /= n; tot += ms;
            int k = 0; while (k < nk && strcmp(kinds[k], prof_name[i])) k++;
            if (k == nk) { kinds[nk] = prof_name[i]; sum[nk] = 0; cnt[nk++] = 0; }
            sum[k] += ms; cnt[k]++;
        }
    }
    for (int k = 0; k < nk; k++) cnt[k] /= n;
    for (int k = 0; k < nk; k++) fprintf(stderr, "[prof] %-12s %4d x %8.1f us = %7.3f ms (%4.1f%%)\n", kinds[k], cnt[k], sum[k] * 1e3 / cnt[k], sum[k], 100 * sum[k] / tot);
    fprintf(stderr, "[prof] total %.3f ms (B = %d, un-graphed, events between launches)\n", tot, B);
}

// prefill rows for a chunk of m positions: 2, 4, or a GEMM batch (8, 16, 32, 64)
// pipelined load (engine_load returns while the weights upload): wait for the rest of the upload, then drop the file
void engine_upload_join(Engine *e) {
    if (!e->up) return;
    cu_upload_finish(e->up); e->up = NULL;   // the workers synchronize their streams: every weight is on the device
    gguf_close(&e->g);
    e->load_s = now() - e->t_load0;
}
static int prefill_rows(int m) { int B = 2; while (B < m) B *= 2; return B; }
// Prefill graph for B consecutive prompt positions of sequence 0 (state in e->pstate)
static CUgraphExec prefill_graph(Engine *e, int B) {
    int i = B == 2 ? 0 : B == 4 ? 1 : 1 + B / 8;
    if (!e->pre[i]) {
        CUgraph graph;
        CK(cuStreamBeginCapture(e->cu.st, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        enqueue_body(e, B, e->pstate, 0);
        CK(cuStreamEndCapture(e->cu.st, &graph));
        CK(cuGraphInstantiate(&e->pre[i], graph, 0));
        CK(cuGraphDestroy(graph));
    }
    return e->pre[i];
}

// Writes the KV cache of positions 0..np[s]-2 of sequences s = 0..ns-1 (tokens p[s][..], cache slot s), packed
// sequence-major and position-ascending into graphs of up to PF_ROWS rows (state field 2 = a row's cache slot). A row's
// K/V is written before any row of its graph attends, so every row sees positions 0..pos of its own sequence:
// bit-identical to single-token steps (every matmul sums in the same order at every B). Padding rows repeat the
// last real row (same slot, same values).
// PF_ROWS: a 64-row step costs more than two 32-row steps (49.2 vs 2 x 22.8 ms at B = 64 / 32), and padding the
// last chunk to a power of two costs less than splitting it (QE_PROFILE step totals)
#define PF_ROWS 32
// Prefill pairs (graph mode, after the upload): two full PF_ROWS chunks in one graph, the second on a branch of its own
// with its own residual stream, state, scratch, split-K workspace and side streams. Its layer-l attention waits for the
// first chunk's layer-l K/V write (an event between the branches); nothing else is shared, so every row's arithmetic
// is the one-chunk graph's. One chunk's GEMMs then overlap the other's attention. QE_NOPAIR=1: one chunk per graph.
static void swap_pair(Engine *e) {
#define SW(f) { CUdeviceptr t = e->f; e->f = e->p2.f; e->p2.f = t; }
    SW(q) SW(k) SW(v) SW(att) SW(gbuf) SW(ubuf)
#undef SW
    Q8Buf t = e->hq; e->hq = e->p2.hq; e->p2.hq = t;
    t = e->hx; e->hx = e->p2.hx; e->p2.hx = t;
    CUdeviceptr w = e->cu.ws; e->cu.ws = e->p2.ws; e->p2.ws = w;
    w = e->cu.asc; e->cu.asc = e->p2.asc; e->p2.asc = w;   // attn_fa's partials (0 = none)
    CUstream s = e->cu.st; e->cu.st = e->p2.st; e->p2.st = s;
    e->cu.set ^= 1;
}
// w = 1: the attention is attn_fa_w (a row quad per warp; the same per-row results as attn_fa), used once every row of
// both chunks is at position QE_FAW_POS (default 2,048) or later: it has a CTA per 32 rows x 2,048 positions, too few
// CTAs for short prefixes. 15,346-token prompt: prefill 16.3 -> 13.3 s; 9,342: 8.2 -> 7.3 s (--kv8 9.0 -> 7.4 s);
// 30,288 with --kv8: 56.0 -> 35.0 s; 6,565: 5.34 -> 4.93 s; 2,411: same (1.72 s)
static CUgraphExec prefill_pair_graph(Engine *e, int w) {
    CUgraphExec *pg = w ? &e->p2.gw : &e->p2.g;
    if (*pg) return *pg;
    Cu *cu = &e->cu; const Qwen3Cfg *c = &e->w.c; const int B = PF_ROWS, D = c->dim, F = c->ffn;
    const int QD = c->n_head * c->head_dim, KVD = c->n_kv * c->head_dim;
    if (!e->p2.x) {
    e->p2.x = cu_alloc(4 * B * D); e->p2.q = cu_alloc(4 * B * QD); e->p2.k = cu_alloc(4 * B * KVD); e->p2.v = cu_alloc(4 * B * KVD);
    e->p2.att = cu_alloc(4 * B * QD); e->p2.gbuf = cu_alloc(4 * B * F); e->p2.ubuf = cu_alloc(4 * B * F);
    e->p2.hq = cu_q8_alloc(B * (F > QD ? F : QD)); e->p2.hx = cu_q8_alloc(B * D); e->p2.state = cu_alloc(16 * B); e->p2.ws = cu_alloc(cu->ws_bytes);
    CK(cuStreamCreate(&e->p2.st, CU_STREAM_NON_BLOCKING));
    CK(cuEventCreate(&e->p2.evf, CU_EVENT_DISABLE_TIMING)); CK(cuEventCreate(&e->p2.evk, CU_EVENT_DISABLE_TIMING));
    CK(cuEventCreate(&e->p2.evj, CU_EVENT_DISABLE_TIMING));
    }
    if (cu->fa && !e->p2.asc) e->p2.asc = cu_alloc((size_t)528 * (B + 4) * c->n_head * ((e->ctx + 2047) / 2048));
    CUgraph graph;
    cu->faw = w;
    CK(cuStreamBeginCapture(cu->st, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
    k_embed(cu, B, e->embd, D / 256, e->pstate, e->x);
    CK(cuEventRecord(e->p2.evf, cu->st)); CK(cuStreamWaitEvent(e->p2.st, e->p2.evf, 0));
    swap_pair(e); k_embed(cu, B, e->embd, D / 256, e->p2.state, e->p2.x); swap_pair(e);
    // QE_PAIR_DELAY=n (tests): n embeds into the first chunk's attention scratch before each of its layers (overwritten
    // by its attention), so the second chunk runs ahead and a missing K/V wait shows up as different ids
    int delay = getenv("QE_PAIR_DELAY") ? atoi(getenv("QE_PAIR_DELAY")) : 0;
    for (int l = 0; l < c->n_layer; l++) {
        for (int i = 0; i < delay; i++) k_embed(cu, B, e->embd, D / 256, e->pstate, e->att);
        e->kv_rec = e->p2.evk; enqueue_layer(e, B, e->pstate, 0, l, e->x); e->kv_rec = NULL;
        swap_pair(e); e->kv_wait = e->p2.evk; enqueue_layer(e, B, e->p2.state, 0, l, e->p2.x); e->kv_wait = NULL; swap_pair(e);
    }
    CK(cuEventRecord(e->p2.evj, e->p2.st)); CK(cuStreamWaitEvent(cu->st, e->p2.evj, 0));
    CK(cuStreamEndCapture(cu->st, &graph));
    cu->faw = 0;
    CK(cuGraphInstantiate(pg, graph, 0));
    CK(cuGraphDestroy(graph));
    return *pg;
}
static int pair_on(void) { static int v = -1; if (v < 0) v = !getenv("QE_NOPAIR"); return v; }
static int faw_pos(void) { static int v = -1; if (v < 0) v = getenv("QE_FAW_POS") ? atoi(getenv("QE_FAW_POS")) : 2048; return v; }

// capture the prefill graphs that prefill() will use for npre rows from position j0, outside any timing
static void prefill_capture(Engine *e, int j0, int npre) {
    if (npre >= PF_ROWS) prefill_graph(e, PF_ROWS);
    if (npre >= 2 * PF_ROWS && pair_on() && (!e->cu.asc || e->cu.fa)) prefill_pair_graph(e, 0);
    if (npre >= 2 * PF_ROWS && j0 + npre >= faw_pos() + 2 * PF_ROWS && pair_on() && e->cu.fa) prefill_pair_graph(e, 1);
    if (npre % PF_ROWS) prefill_graph(e, prefill_rows(npre % PF_ROWS));
}
// Pipelined load (engine_load returned while the weights upload): the first PF_PIPE chunks run un-captured, layer by
// layer, each layer once its weights land. Chunk i > 0 has its own residual stream and state (e->pbuf); the other
// activations are per-layer scratch, so chunk-major per layer equals running the chunks one after another (a chunk's
// layer-l attention reads only the layer-l K/V of earlier chunks, already written).
#define PF_PIPE 8
static void prefill_piped(Engine *e, int nc, const int *st, const int *Bc, const int *mc) {
    Cu *cu = &e->cu; const Qwen3Cfg *c = &e->w.c; const int D = c->dim;
    size_t xb = 4 * (size_t)PF_ROWS * D;
    if (nc > 1) CK(cuMemAlloc(&e->pbuf, (nc - 1) * (xb + 16 * PF_ROWS)));
    CUdeviceptr xs[PF_PIPE], ss[PF_PIPE];
    for (int i = 0; i < nc; i++) {
        xs[i] = i ? e->pbuf + (i - 1) * xb : e->x;
        ss[i] = i ? e->pbuf + (nc - 1) * xb + (i - 1) * 16 * PF_ROWS : e->pstate;
        CK(cuMemcpyHtoDAsync(ss[i], st + i * PF_ROWS * 4, 16 * Bc[i], cu->st));   // pageable: staged before return
        k_embed(cu, Bc[i], e->embd, D / 256, ss[i], xs[i]);
    }
    if (!e->wev) {
        e->wev = malloc(sizeof(CUevent) * 2 * c->n_layer);
        for (int l = 0; l < 2 * c->n_layer; l++) CK(cuEventCreate(&e->wev[l], 0));
    }
    for (int l = 0; l < c->n_layer; l++) {   // events around each wait: engine_generate excludes it from prefill time
        CK(cuEventRecord(e->wev[2 * l], cu->st)); cu_upload_wait_group(e->up, l, cu->st); CK(cuEventRecord(e->wev[2 * l + 1], cu->st));
        for (int i = 0; i < nc; i++) enqueue_layer(e, Bc[i], ss[i], 0, l, xs[i]);
    }
    e->pipe_waited = 1;
    e->pf_last = xs[nc - 1] + 4 * (size_t)(mc[nc - 1] - 1) * D;   // the last real row's residual stream
    engine_upload_join(e);
}
// positions j0[s]..np[s]-2 of sequence s (j0 NULL: from 0) into KV cache slot slot[s] (NULL: s)
static void prefill(Engine *e, int ns, const int *const *p, const int *np, const int *j0, const int *slot) {
    int st[PF_PIPE * PF_ROWS * 4], Bc[PF_PIPE], mc[PF_PIPE], nc = 0, m = 0, s = 0, j = j0 && ns ? j0[0] : 0;
    int *cur = st, pend[PF_ROWS * 4], npend = 0;   // pend: a full chunk waiting for a second one (prefill pairs)
    for (;;) {
        while (s < ns && j >= np[s] - 1) { s++; j = j0 && s < ns ? j0[s] : 0; }
        if (s < ns && m < PF_ROWS) {
            cur[4 * m] = embd_at(e, p[s][j], slot ? slot[s] : s, j); cur[4 * m + 1] = j; cur[4 * m + 2] = slot ? slot[s] : s; cur[4 * m + 3] = 0; m++; j++;
            continue;
        }
        if (!m && !nc && !npend) break;
        int B = m ? prefill_rows(m) : 0;
        for (int i = m; i < B; i++) memcpy(cur + 4 * i, cur + 4 * (m - 1), 16);
        if (e->up) {   // collect up to PF_PIPE chunks, then run them pipelined
            if (m) { Bc[nc] = B; mc[nc] = m; nc++; }
            if (m && nc < PF_PIPE && s < ns) { cur = st + nc * PF_ROWS * 4; m = 0; continue; }
            prefill_piped(e, nc, st, Bc, mc);
            nc = 0; cur = st; m = 0;
            continue;
        }
        if (m == PF_ROWS && pair_on() && (!e->cu.asc || e->cu.fa) && !npend) { memcpy(pend, cur, sizeof pend); npend = 1; m = 0; continue; }
        if (npend && m == PF_ROWS) {   // two full chunks: one pair graph
            CK(cuMemcpyHtoDAsync(e->pstate, pend, sizeof pend, e->cu.st));
            int lo = pend[1];
            for (int i = 0; i < PF_ROWS; i++) { if (pend[4 * i + 1] < lo) lo = pend[4 * i + 1]; if (cur[4 * i + 1] < lo) lo = cur[4 * i + 1]; }
            CUgraphExec g = prefill_pair_graph(e, e->cu.fa && lo >= faw_pos());
            CK(cuMemcpyHtoDAsync(e->p2.state, cur, 16 * B, e->cu.st));
            CK(cuGraphLaunch(g, e->cu.st));
            npend = 0; m = 0;
            continue;
        }
        if (npend) {   // a lone full chunk
            CK(cuMemcpyHtoDAsync(e->pstate, pend, sizeof pend, e->cu.st));
            CK(cuGraphLaunch(prefill_graph(e, PF_ROWS), e->cu.st));
            npend = 0;
        }
        if (!m) break;
        CK(cuMemcpyHtoDAsync(e->pstate, cur, 16 * B, e->cu.st));   // pageable: staged before return, st reusable
        CK(cuGraphLaunch(prefill_graph(e, B), e->cu.st));
        m = 0;
    }
}

static CUgraphExec graph_for(Engine *e, int B) {
    int i = 0; while (i < QE_NGRAPH && GRAPH_B[i] != B) i++;
    if (i == QE_NGRAPH || B > spec_rmax(e->bmax)) { fprintf(stderr, "batch %d unsupported (bmax %d)\n", B, e->bmax); exit(1); }
    if (!e->step[i]) {
        CUgraph graph;
        CK(cuStreamBeginCapture(e->cu.st, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        enqueue_step(e, B);
        CK(cuStreamEndCapture(e->cu.st, &graph));
        CK(cuGraphInstantiate(&e->step[i], graph, 0));
        CK(cuGraphDestroy(graph));
    }
    return e->step[i];
}
// Speculative steps past R2_POS: the rows (consecutive positions of a sequence) attend with attn_prefill_r2w2, two
// rows per CTA sharing every K/V load, and without the tree leaf (its kernels and its pass of its own cost more than
// it gains there). Bit-identical to the step graphs. Single stream at ctx 2,300: 81 -> 91 tok/s; short contexts
// lose ~1%, the 512-thread CTAs being slower than attn_decode's while attention is small.
// Plain batched steps (rows of different sequences) past W2_POS: attn_decode_w2, two heads of a kv group per CTA so
// L1 serves the second head's K/V reads (B = 16 at ctx ~600-900: 699 -> 740 tok/s, B = 32 at ~300-420: 1024 ->
// 1054; neutral at ~150-280, -0.5% at short contexts).
// Batched speculation switches earlier (R2B_POS): B = 4 at positions ~300-620 +1.7%, while from position 0 the
// bench prompts' B = 4 / 8 lose 0.4-0.6%.
#define R2_POS 512
#define R2B_POS 256
#define W2_POS 320
static int r2_pos(const Engine *e, int def) {   // (f16 or int8 cache: attn_prefill_r2w2 / _kv8)
    if (getenv("QE_NOR2")) return 1 << 30;
    return getenv("QE_R2POS") ? atoi(getenv("QE_R2POS")) : def;
}
static int w2_pos(const Engine *e) {
    if (e->cu.kv8 || getenv("QE_NOW2")) return 1 << 30;
    return getenv("QE_W2POS") ? atoi(getenv("QE_W2POS")) : W2_POS;
}
static CUgraphExec lgraph_for(Engine *e, int B, int mode) {   // mode 1: rows share K/V (r2), 2: two heads (w2)
    int i = 0; while (i < QE_NGRAPH && GRAPH_B[i] != B) i++;
    if (B == 1) return graph_for(e, 1);
    CUgraphExec *g = &e->lstep[mode - 1][i];
    if (!*g) {
        int leaf = e->cu.leaf; e->cu.leaf = 0; e->lmode = mode;
        CUgraph graph;
        CK(cuStreamBeginCapture(e->cu.st, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        enqueue_step(e, B);
        CK(cuStreamEndCapture(e->cu.st, &graph));
        CK(cuGraphInstantiate(g, graph, 0));
        CK(cuGraphDestroy(graph));
        e->cu.leaf = leaf; e->lmode = 0;
    }
    return *g;
}

// KV cache, RoPE table, prompt and history buffers for ctx positions per sequence. Sized per request by the CLI
// (prompt + tokens to generate), so a short chat does not reserve 4096 slots of KV. Re-sizing drops the graphs.
int engine_ctx(Engine *e, int ctx) {
    const int cmax = e->yarn * QE_YARN_ORIG > QE_CTX_MAX ? (int)(e->yarn * QE_YARN_ORIG) : QE_CTX_MAX;   // F <= 64 (main.c)
    if (ctx > cmax) {
        fprintf(stderr, "ctx %d > %d not supported (%s)\n", ctx, cmax, e->yarn > 0 ? "--yarn F allows max(40,960, F x 32,768)" : "the model's trained context; --yarn F extends it to F x 32,768");
        engine_upload_join(e);   // pipelined load: the caller exits on this error
        return -1;
    }
    if (ctx <= e->ctx) return 0;
    const Qwen3Cfg *c = &e->w.c;
    const int HD = c->head_dim, KVD = c->n_kv * HD, bmax = e->bmax;
    // Attention: the tensor-core kernels (tools/gen_fa.py) at every ctx, their partials in cu.asc; the int8 cache
    // (--kv8) too, attn_fa_kv8 (9,342-token prompt: prefill 22.0 -> 8.9 s, decode 52.4 -> 82.4 tok/s).
    // Against the fp32 kernels: 15,346-token prompt, prefill 51.2 -> 17.7 s, decode 37.4 -> 69.3 tok/s; 9,342: 20.5 ->
    // 8.9 s, 58.3 -> 85.6; 6,565: 11.5 -> 5.7 s, 64.4 -> 84.4; 2,411: 2.31 -> 1.82 s; bench prompt 0 decode 96.9 ->
    // 99.7 tok/s; B = 32 (256 tokens) 6.73 -> 6.47 s; llama.cpp greedy agreement 52 / 37 / 56 -> 52 / 37 / 64 tokens.
    // QE_FA=0: the fp32 kernels, scores in shared memory up to QE_CTX_SHARED and past it (or QE_ATTNLONG=1)
    // in cu.asc, one ctx'-float slice per (row, head) for every activation row (as many as e->att holds; the prefill
    // pairs, which would share it, are off then): two rows per CTA (attn_prefill_r2_long) beat the one-row shared
    // kernels past 8,176 (9,342-token prompt: prefill 31.3 -> 24.8 s, decode 45.4 -> 54.5 tok/s; at 6,565 tokens the
    // shared ones win, 11.7 vs 13.5 s).
    const int fa = !(getenv("QE_FA") && !atoi(getenv("QE_FA"))) && c->n_head == 4 * c->n_kv;   // attn_fa: 4 query heads per kv head
    if (e->cu.kv8 == 2 && !fa) { fprintf(stderr, "--kv4 needs the tensor-core attention (QE_FA=0, or a model without 4 query heads per kv head)\n"); return -1; }
    const int lng = fa || ctx > QE_CTX_SHARED || getenv("QE_ATTNLONG");
    const size_t arows = (bmax < PF_ROWS ? PF_ROWS : bmax) + 1;   // + 1: attn_prefill_r2_long's slices are row pairs
    if (e->ctx) {   // grow: free the old buffers and every captured graph (they hold the old pointers)
        CK(cuMemFree(e->kvmem));
        CK(cuMemFree(e->rope)); CK(cuMemFree(e->prompt)); CK(cuMemFree(e->hist));
        for (int i = 0; i < QE_NGRAPH; i++) if (e->step[i]) { CK(cuGraphExecDestroy(e->step[i])); e->step[i] = 0; }
    for (int m = 0; m < 2; m++) for (int i = 0; i < QE_NGRAPH; i++) if (e->lstep[m][i]) { CK(cuGraphExecDestroy(e->lstep[m][i])); e->lstep[m][i] = 0; }
        for (int i = 0; i < 10; i++) if (e->pre[i]) { CK(cuGraphExecDestroy(e->pre[i])); e->pre[i] = 0; }
        if (e->p2.g) { CK(cuGraphExecDestroy(e->p2.g)); e->p2.g = 0; }
        if (e->p2.gw) { CK(cuGraphExecDestroy(e->p2.gw)); e->p2.gw = 0; }
        if (e->cu.asc) { CK(cuMemFree(e->cu.asc)); e->cu.asc = 0; }
        if (e->p2.asc) { CK(cuMemFree(e->p2.asc)); e->p2.asc = 0; }
    } else {
        e->kc = calloc(c->n_layer, sizeof(CUdeviceptr)); e->vc = calloc(c->n_layer, sizeof(CUdeviceptr));
    }
    for (int kv0 = e->cu.kv8;;) {   // the KV cache must fit in what is free (after freeing the old one): say how far it can go
        // K + V bytes per position and layer: f16; int8 + an f16 scale per 32 (--kv8); int8 K, 4-bit V (--kv4)
        size_t fr, tot, row = e->cu.kv8 == 2 ? (size_t)(KVD + KVD / 16) + (KVD / 2 + KVD / 16) : e->cu.kv8 ? (size_t)2 * (KVD + KVD / 16) : (size_t)4 * KVD, per = (size_t)c->n_layer * row * bmax;
        // + the attention scores of every activation row: fp32 kernels 4 B per position; attn_fa a 528-byte partial per
        // 2,048 positions (cu.asc), and as much again for the prefill pairs (p2.asc, PF_ROWS + 4 rows; allocated later).
        // Counting attn_fa at 4 B per position held back ~150 MiB at ctx 40,960 (~2,400 positions of --kv4)
        if (lng) per += fa ? ((size_t)528 * (arows + PF_ROWS + 4) * c->n_head + 2047) / 2048 : (size_t)4 * arows * c->n_head;
        per += (size_t)4 * HD + 8 * (size_t)spec_rmax(bmax);   // rope, prompt/hist (token_embd staging: in the reserve)
        CK(cuMemGetInfo(&fr, &tot));
        // + fixed buffers, graphs and the allocations after this check: 160 MiB, measured (at the limit this gives,
        // 2,411- and 15,346/30,288-token prompts run with f16 and --kv8; 100 MiB ran out of memory with f16)
        size_t rsv = ((size_t)160 << 20) + (e->hfed ? (size_t)bmax * 1024 * e->erowb : 0);   // + the token_embd staging ring
        size_t need = per * ctx + rsv, have = fr;
        if (need <= have) {
            if (e->cu.kv8 != kv0)
                fprintf(stderr, "[qe] ctx %d: the f16 KV cache does not fit in free VRAM; using the %s one (%s)\n", ctx,
                        e->cu.kv8 == 2 ? "int8 K / 4-bit V" : "int8", e->cu.kv8 == 2 ? "--kv4" : "--kv8");
            break;
        }
        if (e->kv_auto && (e->cu.kv8 == 0 || (e->cu.kv8 == 1 && fa))) { e->cu.kv8++; continue; }   // no cache flag: smaller kinds
        size_t fixed = rsv;
        long fit = have > fixed ? (long)((have - fixed) / per) : 0;
        fprintf(stderr, "ctx %d x %d sequence%s: the %s KV cache needs %zu MiB, %zu MiB of VRAM free: ctx <= %ld fits%s\n",
                ctx, bmax, bmax > 1 ? "s" : "", e->cu.kv8 == 2 ? "int8 K / 4-bit V" : e->cu.kv8 ? "int8" : "f16", need >> 20, have >> 20, fit,
                e->cu.kv8 == 2 ? "" : e->cu.kv8 ? (fa ? " (--kv4: 4-bit V, 24% less)" : "") : fa ? " (--kv8 halves the cache, --kv4 to 41%)" : " (--kv8 halves the cache)");
        engine_upload_join(e);
        return -1;
    }
    e->ctx = ctx;
    if (lng) e->cu.asc = cu_alloc(fa ? 528 * arows * c->n_head * (((size_t)ctx + 2047) / 2048) : 4 * arows * c->n_head * (((size_t)ctx + 3) & ~(size_t)3));
    e->cu.fa = fa;
    e->cu.leaf = bmax == 1 && !e->cu.kv8 && !fa && !e->invt && !e->pwin && !getenv("QE_NOTREE");   // tree speculation (single stream, f16 cache, greedy)
    {   // no zeroing: attention reads only written slots. One allocation: 72 per-layer ones each rounded up to 2 MiB
        // wasted up to 144 MiB (--kv8 ctx 32,500 -> 32,900 took 152 MiB more VRAM, not 30), the check reserved that
        // int8 + f16 per 32, or f16 with one more row: the scratch K/V of a tree-speculation leaf (row bmax * ctx)
        // (--kv4: V in 4 bits + an f16 scale per 32)
        size_t kvb = e->cu.kv8 ? (size_t)bmax * ctx * (KVD + KVD / 16) : (size_t)2 * (bmax * ctx + 1) * KVD;
        size_t vb = e->cu.kv8 == 2 ? (size_t)bmax * ctx * (KVD / 2 + KVD / 16) : kvb;
        kvb = (kvb + 255) & ~(size_t)255; vb = (vb + 255) & ~(size_t)255;
        CK(cuMemAlloc(&e->kvmem, (kvb + vb) * c->n_layer));
        for (int l = 0; l < c->n_layer; l++) e->kc[l] = e->kvmem + l * (kvb + vb), e->vc[l] = e->kc[l] + kvb;
    }
    // exact RoPE table, double precision on the host. --yarn F: YaRN as llama.cpp's rope_yarn and HF's "yarn" rope
    // (beta_fast 32, beta_slow 1, original context 32,768): the dims that turn fewer than beta_slow times over it are
    // interpolated (theta / F), those that turn more than beta_fast times kept, a linear ramp between; cos and sin
    // scaled by 1 + 0.1 ln F (on q and k, so the scores by its square)
    float *rope = malloc(sizeof(float) * 2 * ctx * (HD / 2));
    double lo = 0, hi = 0, ms = 1;
    if (e->yarn > 0) {
        double cd0 = HD * log(QE_YARN_ORIG / (32 * 2 * M_PI)) / (2 * log((double)c->rope_base));
        double cd1 = HD * log(QE_YARN_ORIG / (1 * 2 * M_PI)) / (2 * log((double)c->rope_base));
        lo = fmax(0, floor(cd0)); hi = fmin(HD - 1, ceil(cd1)); ms = 1 + 0.1 * log(e->yarn);
    }
    for (int p = 0; p < ctx; p++)
        for (int i = 0; i < HD / 2; i++) {
            double th = p * pow((double)c->rope_base, -2.0 * i / HD);
            if (e->yarn > 0) {
                double y = (i - lo) / fmax(0.001, hi - lo), ext = 1 - fmin(1, fmax(0, y));
                th = th / e->yarn * (1 - ext) + th * ext;
            }
            rope[(p * (HD / 2) + i) * 2] = (float)(cos(th) * ms); rope[(p * (HD / 2) + i) * 2 + 1] = (float)(sin(th) * ms);
        }
    if (getenv("QE_ROPE")) {   // the table (cos, sin per position and dim pair, f32), for tests/test_prefill.py
        FILE *f = fopen(getenv("QE_ROPE"), "wb");
        if (!f || fwrite(rope, sizeof(float) * 2 * (HD / 2), ctx, f) != (size_t)ctx) fprintf(stderr, "[qe] QE_ROPE: cannot write\n");
        if (f) fclose(f);
    }
    e->rope = cu_alloc(sizeof(float) * 2 * ctx * (HD / 2)); cu_h2d(e->rope, rope, sizeof(float) * 2 * ctx * (HD / 2)); free(rope);
    size_t hb = spec_rmax(bmax);   // argmax_step row r uses prompt/hist r (speculative steps)
    e->prompt = cu_alloc(4 * hb * ctx); e->hist = cu_alloc(4 * hb * ctx);
    if (e->pwin && !e->penw) e->penw = cu_alloc(4 * hb * 256);
    if (e->hfed) {   // staged token_embd rows: a device ring of ering and a host ring of hring rows per KV slot (embd_row)
        if (e->estage) { CK(cuStreamSynchronize(e->cu.st)); CK(cuMemFree(e->embd)); CK(cuMemFreeHost(e->estage)); hring_free(e); }
        e->ering = ctx < 1024 ? ctx : 1024; e->hring = getenv("QE_HRING") ? atoi(getenv("QE_HRING")) : 4096;   // tests: a smaller ring
        if (e->hring < 1 || e->hring > ctx) e->hring = ctx;
        e->embd = cu_alloc((size_t)(bmax * e->ering + 1) * e->erowb); CK(cuMemAllocHost((void **)&e->estage, (size_t)(bmax * e->hring + 1) * e->erowb));
        int nb = bmax * ((e->hring + 255) / 256); e->hgen = malloc(sizeof(int) * nb); e->hev = malloc(sizeof(CUevent) * nb);
        for (int i = 0; i < nb; i++) { e->hgen[i] = -1; CK(cuEventCreate(&e->hev[i], CU_EVENT_DISABLE_TIMING)); }
    }
    // token_embd in mapped pinned host memory (batches > 8, a draft model): moved to VRAM when it fits after the
    // cache with 256 MB to spare (B = 32: host RSS -350 MB); the step graphs hold its address, so they are dropped
    size_t fr, tot;
    if (!e->hfed && e->embd_host && !getenv("QE_PINEMBD") && !getenv("QE_DRAFT_PIN") && !cuMemGetInfo(&fr, &tot) && fr > e->w.embd->nbytes + ((size_t)256 << 20)) {
        CUdeviceptr d = cu_alloc(e->w.embd->nbytes);
        CK(cuStreamSynchronize(e->cu.st)); CK(cuMemcpyHtoD(d, e->embd_host, e->w.embd->nbytes));
        CK(cuMemHostUnregister(e->embd_host)); munmap(e->embd_host, e->w.embd->nbytes); e->embd_host = NULL; e->embd = d;
        graphs_drop(e);
    }
    graph_for(e, 1);
    return 0;
}

int engine_load(Engine *e, const char *path, int ctx, int bmax) {
    double t0 = now();
    memset(e, 0, sizeof *e);
    e->t_load0 = t0;
    if (bmax > 64) { fprintf(stderr, "bmax > 64 unsupported\n"); return -1; }
    bmax = graph_round(bmax);
    e->bmax = bmax;
    pthread_create(&lz_th, NULL, lz_thread, NULL);
    pthread_t cth; pthread_create(&cth, NULL, cu_init_thread, e);   // driver init + context overlap the parsing below
    if (gguf_open(&e->g, path)) return -1;
    qwen3_bind(&e->w, &e->g, 4096);
    size_t arena = 0;
    for (int i = 0; i < e->g.nt; i++) if (&e->g.t[i] != e->w.embd || e->w.out == e->w.embd) arena += (e->g.t[i].nbytes + 255) & ~(size_t)255;   // tied output head: uploaded as the head
    size_t embd_off = arena;
    if (qe_resident) arena += (e->w.embd->nbytes + 255) & ~(size_t)255;   // resident arenas hold token_embd too
    ResHdr rh; const char *why = ""; int attach = qe_resident == 2 && res_find(path, arena, &rh, &why);
    if (qe_resident == 2 && !attach) {
        fprintf(stderr, "[qe] --attach: %s; loading the weights\n", why);
        arena = embd_off;
    }
    int serve = qe_resident == 1;
    e->hfed = bmax <= 8 && !attach && !serve && !qe_pin_embd && !getenv("QE_PINEMBD");
    int npf = attach ? 0 : getenv("QE_PREFETCH") ? atoi(getenv("QE_PREFETCH")) : 1;
    pthread_t pth[16]; if (npf > 16) npf = 16;
    if (npf > 0) {
        const Qwen3Cfg *c0 = &e->w.c;
        pf.fd = e->g.fd; pf.base = e->g.base; pf.n = 0; pf.next = 0;
        pf.off = malloc(sizeof(size_t) * (e->g.size / PF_PIECE + 64 * (size_t)e->g.nt));
        pf_add(e->w.out); if (!e->hfed) pf_add(e->w.embd);
        for (int l = 0; l < c0->n_layer; l++) {
            const LayerW *W = &e->w.L[l];
            const GTensor *ts[] = {W->attn_norm, W->ffn_norm, W->q_norm, W->k_norm, W->q, W->k, W->v, W->o, W->gate, W->up, W->down};
            for (int k = 0; k < 11; k++) pf_add(ts[k]);
        }
        qsort(pf.off, pf.n, sizeof(size_t), pf_cmp);
        for (int i = 0; i < npf; i++) pthread_create(&pth[i], NULL, pf_thread, NULL);
    }
    pthread_t eth; if (!attach && !e->hfed) pthread_create(&eth, NULL, embd_fill, e);
    e->tok = tok_load(&e->g);
    double ta = now();
    pthread_join(cth, NULL);
    CK(cuCtxSetCurrent(e->cu.ctx));
    e->cu.emb6 = e->w.embd->type == GT_Q6_K;
    double tb = now();
    const Qwen3Cfg *c = &e->w.c;
    const int D = c->dim, F = c->ffn, HD = c->head_dim, QD = c->n_head * HD, KVD = c->n_kv * HD;
    if (attach) CK(cuIpcOpenMemHandle(&e->arena, rh.h, CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS));
    else CK(cuMemAlloc(&e->arena, arena));
    e->res_arena = arena; e->res_embd_off = embd_off; up_next = e->arena; up_n = 0;
    up_group = -1;
    e->out_norm = up(e, e->w.out_norm, NULL);
    e->out = up(e, e->w.out, &e->t_out);
    e->L = calloc(c->n_layer, sizeof(DevLayer));
    for (int l = 0; l < c->n_layer; l++) {
        const LayerW *W = &e->w.L[l]; DevLayer *L = &e->L[l];
        up_group = l;
        L->attn_norm = up(e, W->attn_norm, NULL); L->ffn_norm = up(e, W->ffn_norm, NULL);
        L->q_norm = up(e, W->q_norm, NULL); L->k_norm = up(e, W->k_norm, NULL);
        L->q = up(e, W->q, &L->tq); L->k = up(e, W->k, &L->tk); L->v = up(e, W->v, &L->tv); L->o = up(e, W->o, &L->to);
        L->gate = up(e, W->gate, &L->tg); L->up = up(e, W->up, &L->tu); L->down = up(e, W->down, &L->td);
    }
    double tu = now();
    // pipelined load: return while uploading; the first prefill runs each layer once its weights land (engine_upload_join)
    int pipe = !attach && !serve && !getenv("QE_NOPIPE");
    if (!attach) {
        e->up = cu_upload_start(&e->cu, e->g.fd, e->g.base, up_jobs, up_n, getenv("QE_UPTHREADS") ? atoi(getenv("QE_UPTHREADS")) : 2, c->n_layer);
        if (!pipe) { cu_upload_finish(e->up); e->up = NULL; }
    }
    double tj = now();
    if (!attach && !e->hfed) pthread_join(eth, NULL);
    for (int i = 0; i < npf; i++) pthread_join(pth[i], NULL);
    if (npf > 0) free(pf.off);
    if (getenv("QE_TIMING")) fprintf(stderr, "[load] upload_all %.3f  embd wait %.3f\n", tj - tu, now() - tj);
    if (attach || serve) {   // token_embd in the arena (raw ggml blocks, as embed_q4k reads them)
        e->embd = e->arena + embd_off;
        if (serve) { CK(cuMemcpyHtoD(e->embd, e->embd_host, e->w.embd->nbytes)); munmap(e->embd_host, e->w.embd->nbytes); e->embd_host = NULL; }
    } else if (e->hfed) {   // rows are read per position from the file (embd_at); buffers sized with ctx (engine_ctx)
        e->efd = dup(e->g.fd); e->eoff = (size_t)(e->w.embd->data - e->g.base); e->erowb = e->w.embd->nbytes / c->vocab;
    } else {
        cu_thp_pin(e->embd_host, e->w.embd->nbytes, 1);
        CK(cuMemHostGetDevicePointer(&e->embd, e->embd_host, 0));
    }
    double tc = now();
    size_t B = bmax < PF_ROWS ? PF_ROWS : bmax;   // activation rows: prefill runs up to PF_ROWS positions at once
    e->x = cu_alloc(4 * B * D); e->q = cu_alloc(4 * B * QD); e->k = cu_alloc(4 * B * KVD); e->v = cu_alloc(4 * B * KVD);
    e->att = cu_alloc(4 * B * QD); e->gbuf = cu_alloc(4 * B * F); e->ubuf = cu_alloc(4 * B * F);
    int lb = spec_rmax(bmax);   // speculative steps run up to spec_rmax rows
    e->logits = cu_alloc(4 * (size_t)lb * c->vocab);
    e->hq = cu_q8_alloc((int)B * (F > QD ? F : QD)); e->hx = cu_q8_alloc((int)B * D);
    e->state = cu_alloc(16 * (size_t)lb); e->pstate = cu_alloc(16 * PF_ROWS);
    double td = now();
    if (ctx > 0 && engine_ctx(e, ctx)) return -1;
    // weights live on the GPU and the tokenizer copied its strings: drop the 5 GB file mapping
    if (!e->up) { gguf_close(&e->g); e->load_s = now() - t0; }
    if (getenv("QE_TIMING"))
        fprintf(stderr, "[load] open+tok %.3f  cu_init %.3f  alloc+kv %.3f  upload %.3f  bufs %.3f  graph+close %.3f\n",
                ta - t0, tb - ta, tu - tb, tc - tu, td - tc, now() - td);
    return 0;
}

// Draft model: D (single stream, token ids in state[0]) holds valid K/V for positions < D->dpos of h. One launch
// sequence of D's one-row graph catches up positions dpos..len-2 (argmax_step takes prompt tokens there) and drafts k
// tokens after h[len - 1]; they are read from D's hist. D's K/V is then valid up to len - 1 + k positions.
static int draft_run(Engine *e, const int *h, int len, int *d, int k) {
    Engine *D = e->draft; h += e->doff; len -= e->doff; int P = len - 1;
    if (P + k >= D->ctx) k = D->ctx - 1 - P;
    if (k <= 0) return 0;
    cu_use(&D->cu);
    CUgraphExec g = graph_for(D, 1);
    int dp = D->dpos < P ? D->dpos : P;
    if (dp < P && !getenv("QE_DCHAIN")) { prefill(D, 1, &h, &len, &dp, NULL); dp = P; }   // catch-up rows in one step
    cu_h2d(D->prompt + 4 * (size_t)dp, h + dp, sizeof(int) * (size_t)(len - dp));
    int st[4] = {h[dp], dp, 0, len};
    cu_h2d(D->state, st, 16);
    for (int i = dp; i < P + k; i++) CK(cuGraphLaunch(g, D->cu.st));
    cu_d2h(d, D->hist + 4 * (size_t)(P + 1), sizeof(int) * (size_t)k);
    D->dpos = P + k;
    cu_use(&e->cu);
    return k;
}

// Penalty windows of rows 0..R-1 at positions P..P+R-1 (penalize): row i's window is the pwin tokens at positions up to
// P + i, those up to P from h (h[pos]) and later ones from d (d[pos - P - 1], the row's preceding drafts), -1 before 0.
// Rows past nd (padding) get row nd's window, as they repeat its state.
static void pen_upload(Engine *e, const int *h, int P, const int *d, int nd, int R) {
    int w = e->pwin, buf[SPEC_LONG * 256];
    for (int r = 0; r < R; r++)
        for (int j = 0, i = r < nd ? r : nd; j < w; j++) {   // rows past nd repeat row nd
            int pos = P + i - w + 1 + j;
            buf[r * w + j] = pos < 0 ? -1 : pos <= P ? h[pos] : d[pos - P - 1];
        }
    CK(cuMemcpyHtoDAsync(e->penw, buf, sizeof(int) * (size_t)(R * w), e->cu.st));   // pageable: staged before return
}

int engine_generate(Engine *e, const int *prompt, int np0, int np, int n_gen, int stop_eos, int *out,
                    double *t_prefill, double *t_decode, void (*on_token)(Engine *, int)) {
    if (np < 1 || n_gen < 1 || np + n_gen > e->ctx) {
        fprintf(stderr, "prompt+gen exceeds ctx %d\n", e->ctx);
        engine_upload_join(e);   // pipelined load: the upload threads must not outlive the caller's exit
        return 0;
    }
    if (np0 > np - 1) np0 = np - 1;   // the last prompt token always runs as the first step
    if (np0 < 0) np0 = 0;
    Cu *cu = &e->cu;
    CUgraphExec g = graph_for(e, 1);
    int st[4] = {embd_at(e, prompt[np - 1], 0, np - 1), np - 1, 0, np};
    cu_h2d(e->prompt, prompt, sizeof(int) * np);
    cu_h2d(e->state, st, 16);
    if (e->pwin) pen_upload(e, prompt, np - 1, NULL, 0, 1);   // the first generated token's row: the last prompt token
    mask_upload(e);   // the first generated token's mask (the caller's)
    // pipelined load: the last prompt token rides in the first prefill chunk, so the first token waits for the last
    // layer and the head after the upload, not for a whole decode pass (prefill rows are bit-identical to steps)
    int fold = e->up && !np0 && np <= PF_PIPE * PF_ROWS && !getenv("QE_PROFILE") && !getenv("QE_NOFOLD");
    if (!fold) prefill_capture(e, np0, np - 1 - np0);
    if (getenv("QE_PROFILE")) engine_upload_join(e);
    if (getenv("QE_PROFILE")) { cu_h2d(e->state, st, 16); prof_step(e, 1); cu_h2d(e->state, st, 16); }
    CUevent ev0, ev1, ev2; CK(cuEventCreate(&ev0, 0)); CK(cuEventCreate(&ev1, 0)); CK(cuEventCreate(&ev2, 0));
    CK(cuEventRecord(ev0, cu->st));
    if (fold) {
        int np1 = np + 1; const Qwen3Cfg *c = &e->w.c;
        prefill(e, 1, &prompt, &np1, NULL, NULL);           // KV of positions 0..np-1; pf_last = the step's x
        k_rmsnorm_q8(cu, 1, e->pf_last, e->out_norm, c->dim, c->eps, e->hq);
        mm(e, 1, e->t_out, e->out, c->vocab, c->dim, e->logits, 0);
        if (e->pwin) k_penalize(cu, 1, e->logits, c->vocab, e->penw, e->pwin, e->prep, e->pfreq, e->ppres);
        if (e->masked) k_mask_logits(cu, 1, e->logits, c->vocab, e->maskd);
        k_argmax_step(cu, 1, e->ctx, e->logits, c->vocab, e->state, e->prompt, e->hist, e->invt, e->lminp, e->seed, e->topk, e->topp);
    } else {
        prefill(e, 1, &prompt, &np, &np0, NULL);            // KV of positions np0..np-2
        embd_at(e, prompt[np - 1], 0, np - 1);   // again: the prefill staged position np - 1 - ering into its ring row
        engine_upload_join(e);                  // np = 1: no prefill ran; the step below needs every weight
        CK(cuGraphLaunch(g, cu->st));           // last prompt token -> hist[np] = first generated token
    }
    if (e->draft && n_gen > 1) {   // the draft model's K/V of positions 0..np-2
        Engine *D = e->draft; cu_use(&D->cu);
        // RoPE scores depend on position differences: the shift is exact. It moves in steps of dwin / 4 (the draft sees
        // dwin..1.25 dwin tokens), so a later call on the same history (--chat, np0 > 0) keeps the draft's K/V of the
        // common prefix while the offset stays (QE_NODREUSE=1: prefill the whole window again)
        int st4 = e->dwin / 4 > 0 ? e->dwin / 4 : 1, doff = np > e->dwin ? (np - e->dwin) / st4 * st4 : 0;
        int keep = np0 > 0 && doff == e->doff && !getenv("QE_NODREUSE") ? np0 - doff : 0;
        if (keep > D->dpos) keep = D->dpos;
        if (keep < 0) keep = 0;
        e->doff = doff; e->dkept = keep;
        const int *dp = prompt + doff; int dn = np - doff;
        prefill(D, 1, &dp, &dn, &keep, NULL); D->dpos = dn - 1;
        cu_use(cu);
    }
    CK(cuEventRecord(ev1, cu->st));
    if (!getenv("QE_NOSPEC") && n_gen > 1 && !getenv("QE_LAZYG"))   // capture the speculative steps' graphs while the
        for (int r = 2; r <= SPEC_LONG; r *= 2) graph_for(e, r);   // device runs the prefill, not inside the decode
    CK(cuEventSynchronize(ev1));                // first token ready: wall-clock mark for startup measurements
    { struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts); e->first_token_unix = ts.tv_sec + ts.tv_nsec * 1e-9; }
    if (e->pbuf) { CK(cuMemFree(e->pbuf)); e->pbuf = 0; }   // pipelined prefill's extra chunks (idle: ev1 passed)
    int n = 1, spec = !getenv("QE_NOSPEC") && n_gen > 1 && !e->masked;
    ng_off = getenv("QE_NONGRAM") != NULL; ng_fb = 1; int ng_steps = 0, ng_acc = 0, fb_steps = 0, fb_acc = 0, l_steps = 0, l_acc = 0, t_rows = 0, t_hits = 0, t_steps = 0; double t_host = 0;
    if (spec) {
        int *h = malloc(sizeof(int) * (size_t)(np + n_gen + SPEC_LONG)), d[SPEC_LONG], st4[4 * SPEC_LONG], a[SPEC_LONG];
        int lmax = getenv("QE_NOLONG") ? SPEC_ROWS - 1 : SPEC_LONG - 1;   // 8-row steps: long in-text matches
        // tree speculation: one leaf row checks an alternative first draft token (f16 KV: scratch row bmax * ctx)
        int tree = e->cu.leaf, srow = e->bmax * e->ctx;
        int r2pos = r2_pos(e, R2_POS), d_steps = 0, d_drafts = 0, d_acc = 0, bm = -1, b_n = 0, b_k = 0, b_d1 = 0; double d_time = 0, b_rate[2] = {0, 0}, b_t = 0, b_tok[2] = {0, 0}, b_sec[2] = {0, 0};
        const double b_dec = getenv("QE_BDEC") ? atof(getenv("QE_BDEC")) : 0.9; const int b_exp = getenv("QE_BEXP") ? atoi(getenv("QE_BEXP")) : 32;
        // draft model: in-text matches of dtext+ drafts go to the n-gram path; past position dmax only that path
        int dtext = getenv("QE_DTEXT") ? atoi(getenv("QE_DTEXT")) : 4, dmax = getenv("QE_DMAX") ? atoi(getenv("QE_DMAX")) : 1 << 30;
        memcpy(h, prompt, sizeof(int) * np);
        CK(cuStreamSynchronize(cu->st));
        cu_d2h(&h[np], e->hist + 4 * np, 4); out[0] = h[np];
        if (on_token) on_token(e, out[0]);
        int stop = stop_eos && out[0] == tok_eos(e->tok);
        while (n < n_gen && !stop && !e->halt) {
            double tq0 = now();
            if (bm >= 0) {   // the previous choosable round's tokens and time (its sync ended it), decayed sums per mode
                if (!(bm == 1 && !b_d1++)) {   // (not the first draft round: it waits for the draft's prefill)
                    b_tok[bm] = b_dec * b_tok[bm] + (n - b_n); b_sec[bm] = b_dec * b_sec[bm] + (tq0 - b_t);
                    b_rate[bm] = b_tok[bm] / b_sec[bm];
                }
                bm = -1;
            }
            int P = np + n - 1, nd = spec_draft(h, np + n, d, lmax);   // h[np + n - 1] = out[n - 1] is at position P
            int dused = e->draft && P < dmax && !(sp_text && nd >= dtext);
            if (dused && !getenv("QE_DALWAYS")) {   // the mode (draft model 1, n-gram 0) with the better measured rate;
                // an untried mode first, and the other mode every b_exp-th round (the rates drift with the text and ctx)
                bm = b_rate[1] <= 0 ? 1 : b_rate[0] <= 0 ? 0 : b_rate[1] >= b_rate[0];
                if (b_rate[0] > 0 && b_rate[1] > 0 && ++b_k % b_exp == 0) bm ^= 1;
                b_n = n; b_t = tq0; dused = bm;
            }
            if (dused) { double t0 = now(); ng_last = sp_fb = 0, nd = draft_run(e, h, np + n, d, e->dk); d_time += now() - t0; }
            ng_steps += ng_last; fb_steps += sp_fb; int fb = sp_fb;
            if (P + 1 + nd >= e->ctx) nd = e->ctx - P - 2 > 0 ? e->ctx - P - 2 : 0;
            int lng = P >= r2pos;   // lstep graphs: no leaf
            int alt = tree && !(e->draft && P < dmax) && !lng && nd >= 1 && nd + 2 <= SPEC_LONG ? spec_alt(h, np + n, d[0]) : -1;
            // with a leaf, a 4-row step holds 2 drafts: 3 drafts drop their last (no 8-row step), and a table chain
            // of 2 keeps its second (build/sim16.py: held-out 1.402 -> 1.417 tokens per step-cost, every bench prompt up)
            if (alt >= 0 && nd == 3) nd = 2;
            if (alt >= 0 && nd == 1 && ng_last && sp_chain >= 2 && P + 3 < e->ctx) nd = 2;
            int lr = alt >= 0 ? nd + 1 : nd;
            int R = lr == 0 ? 1 : lr == 1 ? 2 : lr < SPEC_ROWS ? SPEC_ROWS : SPEC_LONG;
            for (int i = 0; i < R; i++) {   // rows past the last repeat it (same slot, position, values)
                if (i > lr) { memcpy(st4 + 4 * i, st4 + 4 * lr, 16); continue; }
                if (i > nd) {   // the leaf: alt at position P + 1, K/V in the scratch row (gen_leaf.py)
                    st4[4 * i] = embd_row(e, alt, srow); st4[4 * i + 1] = P + 1; st4[4 * i + 2] = (int)(0x80000000u | (unsigned)srow); st4[4 * i + 3] = np;
                    continue;
                }
                st4[4 * i] = embd_at(e, i ? d[i - 1] : h[np + n - 1], 0, P + i); st4[4 * i + 1] = P + i; st4[4 * i + 2] = 0; st4[4 * i + 3] = np;
            }
            t_rows += alt >= 0; int al = -1;
            t_host += now() - tq0; t_steps++;
            l_steps += R == SPEC_LONG;
            CK(cuMemcpyHtoDAsync(e->state, st4, 16 * (size_t)R, cu->st));
            if (e->pwin) pen_upload(e, h, P, d, nd, R);
            CK(cuGraphLaunch(lng ? lgraph_for(e, R, 1) : graph_for(e, R), cu->st));
            for (int i = 0; i <= nd; i++)   // argmax_step: row i's next token at hist[i * ctx + P + i + 1]
                CK(cuMemcpyDtoHAsync(&a[i], e->hist + 4 * ((size_t)i * e->ctx + P + i + 1), 4, cu->st));
            if (alt >= 0) CK(cuMemcpyDtoHAsync(&al, e->hist + 4 * ((size_t)lr * e->ctx + P + 2), 4, cu->st));
            CK(cuStreamSynchronize(cu->st));
            if (e->draft) {   // the draft's K/V is valid up to the first rejected draft's position
                int j = 0; while (j < nd && a[j] == d[j]) j++;
                if (dused) d_steps++, d_drafts += nd, d_acc += j;
                Engine *D = e->draft; if (D->dpos > P + j + 1 - e->doff) D->dpos = P + j + 1 - e->doff;
            }
            for (int i = 0; i <= nd && n < n_gen && !stop; i++) {   // a[i] follows row i; it is valid while rows match
                out[n] = h[np + n] = a[i]; n++;
                if (on_token) on_token(e, a[i]);
                stop = stop_eos && a[i] == tok_eos(e->tok);
                if (i < nd && a[i] != d[i]) break;
                ng_acc += ng_last && i < nd;
                fb_acc += fb && i < nd;
                l_acc += R == SPEC_LONG && i < nd;
            }
            if (alt >= 0 && a[0] != d[0] && a[0] == alt && n < n_gen && !stop) {
                // the leaf's token was the right one: its next token is exact too, and its K/V (scratch row) becomes
                // position P + 1's, which row 1 (the rejected draft) wrote
                out[n] = h[np + n] = al; n++; t_hits++;
                if (on_token) on_token(e, al);
                stop = stop_eos && al == tok_eos(e->tok);
                const int KVD = e->w.c.n_kv * e->w.c.head_dim; const size_t rb = 2 * (size_t)KVD;
                if (!getenv("QE_TREE_NOCOPY"))   // (mutation switch for tests/test_spec.py)
                    for (int l = 0; l < e->w.c.n_layer; l++) {
                        CK(cuMemcpyDtoDAsync(e->kc[l] + (size_t)(P + 1) * rb, e->kc[l] + (size_t)srow * rb, rb, cu->st));
                        CK(cuMemcpyDtoDAsync(e->vc[l] + (size_t)(P + 1) * rb, e->vc[l] + (size_t)srow * rb, rb, cu->st));
                    }
            }
        }
        free(h);
        if (getenv("QE_SPECSTAT")) fprintf(stderr, "[qe] n-gram table: %u + %u + %u contexts, %d drafted steps, %d tokens accepted; fallback %u contexts, %d drafts, %d accepted\n", ng_n1, ng_n2, ng_n3, ng_steps, ng_acc, ng_n0, fb_steps, fb_acc);
        if (getenv("QE_SPECSTAT") && e->draft) fprintf(stderr, "[qe] draft model: %d steps, %d drafts, %d accepted, %.1f ms drafting; rates %.1f (n-gram) %.1f (draft) tok/s\n", d_steps, d_drafts, d_acc, 1e3 * d_time, b_rate[0], b_rate[1]);
        if (getenv("QE_SPECSTAT")) fprintf(stderr, "[qe] 8-row steps: %d, %d drafts accepted\n", l_steps, l_acc);
        if (getenv("QE_SPECSTAT")) fprintf(stderr, "[qe] tree leaves: %d, %d taken; host drafting %.1f us per step\n", t_rows, t_hits, 1e6 * t_host / (t_steps ? t_steps : 1));
    } else if (on_token || stop_eos || e->hfed || e->pwin || e->masked) {   // host-fed embeddings: the host stages every token's row
        CK(cuStreamSynchronize(cu->st));
        int t; cu_d2h(&t, e->hist + 4 * np, 4); out[0] = t;
        if (on_token) on_token(e, t);
        int *hh = e->pwin ? malloc(sizeof(int) * (size_t)(np + n_gen)) : NULL;   // penalty windows: prompt + output
        if (hh) memcpy(hh, prompt, sizeof(int) * np), hh[np] = t;
        while (n < n_gen && !(stop_eos && t == tok_eos(e->tok)) && !e->halt) {
            if (e->hfed) { int s4[4] = {embd_at(e, t, 0, np + n - 1), np + n - 1, 0, np}; CK(cuMemcpyHtoDAsync(e->state, s4, 16, cu->st)); }
            if (hh) pen_upload(e, hh, np + n - 1, NULL, 0, 1);
            mask_upload(e);   // on_token set it for this step
            CK(cuGraphLaunch(g, cu->st));
            CK(cuMemcpyDtoHAsync(&t, e->hist + 4 * (np + n), 4, cu->st));
            CK(cuStreamSynchronize(cu->st));
            if (hh) hh[np + n] = t;
            out[n++] = t;
            if (on_token) on_token(e, t);
        }
        free(hh);
    } else {
        for (; n < n_gen; n++) CK(cuGraphLaunch(g, cu->st));
    }
    CK(cuEventRecord(ev2, cu->st));
    CK(cuEventSynchronize(ev2));
    if (!on_token && !stop_eos && !spec && !e->hfed && !e->pwin && !e->masked) cu_d2h(out, e->hist + 4 * np, sizeof(int) * n);
    float a, b; CK(cuEventElapsedTime(&a, ev0, ev1)); CK(cuEventElapsedTime(&b, ev1, ev2));
    if (e->pipe_waited) {   // prefill time without the device's waits for the upload (they belong to the load)
        for (int l = 0; l < e->w.c.n_layer; l++) { float w; CK(cuEventElapsedTime(&w, e->wev[2 * l], e->wev[2 * l + 1])); a -= w; }
        e->pipe_waited = 0;
    }
    *t_prefill = a * 1e-3; *t_decode = b * 1e-3;
    cuEventDestroy(ev0); cuEventDestroy(ev1); cuEventDestroy(ev2);
    return n;
}

// Batched speculative decoding (graph batches of <= 8, where a step is bound by reading the weights): every sequence
// drafts as in single-stream (spec_draft) and one step runs all sequences' rows (slot s, positions len-1 .. len-1+d),
// at most QE_BSPEC_ROWS rows (default 4 per sequence for B <= 2, else 2), padded to a graph size by repeating the
// last row. Drafts are cut largest first when over the budget. Measured (bench prompts, 256 tokens): B = 2 152 -> 165
// tok/s, B = 4 274 -> 282; B = 8 was slower then (16 rows: 505 -> 442, drafts accepted ~25%) and is faster since
// the n-gram table and the 16-row GEMM (gemm_gu, two row groups): 537 -> 569 (B = 6: 401 -> 426); B = 16 with 32
// rows is not (931 -> 749). Once every running sequence is past R2B_POS, the lstep graphs share K/V loads between
// rows of a sequence (ctx ~1,400: B = 2 decode 167 -> 195 tok/s, B = 4 263 -> 306). Rows are bit-identical to
// single-row steps, so the output is
// the plain greedy one. argmax_step writes row r's token to hist row r, not slot s, so the tokens are kept on the host.
static void bspec_run(Engine *e, int B, const int *const *prompts, const int *np, int n_gen, int *out) {
    Cu *cu = &e->cu; int ctx = e->ctx, rmax = spec_rmax(e->bmax);
    int cap = getenv("QE_BSPEC_ROWS") ? atoi(getenv("QE_BSPEC_ROWS")) : B <= 2 ? 4 * B : 2 * B;
    if (cap > rmax) cap = rmax;
    if (cap < B) cap = B;
    int **h = malloc(sizeof(int *) * B), *len = malloc(sizeof(int) * B), *ng = calloc(B, sizeof(int)), *nd = malloc(sizeof(int) * B);
    int *dd = malloc(sizeof(int) * B * SPEC_ROWS), *st = malloc(16 * (size_t)rmax), *a = malloc(sizeof(int) * rmax);
    ng_off = getenv("QE_NONGRAM") != NULL; ng_fb = 0; int r2pos = r2_pos(e, R2B_POS);
    for (int s = 0; s < B; s++) {
        h[s] = malloc(sizeof(int) * (size_t)(np[s] + n_gen + SPEC_ROWS)); memcpy(h[s], prompts[s], sizeof(int) * np[s]); len[s] = np[s];
    }
    long nsteps = 0, nrows = 0, ndraft = 0, nacc = 0;
    for (;;) {
        int tot = 0;
        for (int s = 0; s < B; s++) {
            if (ng[s] >= n_gen) { nd[s] = -1; continue; }
            int k = spec_draft(h[s], len[s], dd + s * SPEC_ROWS, SPEC_ROWS - 1), room = n_gen - ng[s] - 1;
            if (k > room) k = room;   // no draft past the last token asked for (keeps len + k < ctx)
            nd[s] = k; tot += 1 + k;
        }
        if (!tot) break;
        while (tot > cap) {   // over the row budget: cut the longest draft (3 -> 1 -> 0)
            int m = 0; for (int s = 1; s < B; s++) if (nd[s] > nd[m]) m = s;
            int k = nd[m] > 1 ? 1 : 0; tot -= nd[m] - k; nd[m] = k;
        }
        int R = graph_round(tot), r = 0, lng = 1;   // lstep graphs once every running sequence is past r2pos
        for (int s = 0; s < B; s++) if (nd[s] >= 0 && len[s] - 1 < r2pos) lng = 0;
        nsteps++; nrows += R;
        for (int s = 0; s < B; s++)
            for (int i = 0; i <= nd[s]; i++, r++) {
                st[4 * r] = embd_at(e, i ? dd[s * SPEC_ROWS + i - 1] : h[s][len[s] - 1], s, len[s] - 1 + i);
                st[4 * r + 1] = len[s] - 1 + i; st[4 * r + 2] = s; st[4 * r + 3] = np[s];
            }
        for (; r < R; r++) memcpy(st + 4 * r, st + 4 * (r - 1), 16);   // padding: same slot, position and values
        CK(cuMemcpyHtoDAsync(e->state, st, 16 * (size_t)R, cu->st));
        CK(cuGraphLaunch(lng ? lgraph_for(e, R, 1) : graph_for(e, R), cu->st));
        for (r = 0; r < tot; r++)
            CK(cuMemcpyDtoHAsync(&a[r], e->hist + 4 * ((size_t)r * ctx + st[4 * r + 1] + 1), 4, cu->st));
        CK(cuStreamSynchronize(cu->st));
        r = 0;
        for (int s = 0; s < B; s++) {
            if (nd[s] < 0) continue;
            for (int i = 0; i <= nd[s] && ng[s] < n_gen; i++) {   // a[r + i] follows row i; valid while rows match
                out[(size_t)s * n_gen + ng[s]++] = h[s][len[s]++] = a[r + i];
                if (i < nd[s] && a[r + i] != dd[s * SPEC_ROWS + i]) break;
                nacc += i < nd[s];
            }
            ndraft += nd[s] > 0 ? nd[s] : 0;
            r += 1 + nd[s];
        }
    }
    if (getenv("QE_SPECSTAT")) fprintf(stderr, "[qe] batch spec: %ld steps, %ld rows, %ld draft tokens, %ld accepted\n", nsteps, nrows, ndraft, nacc);
    for (int s = 0; s < B; s++) free(h[s]);
    free(h); free(len); free(ng); free(nd); free(dd); free(st); free(a);
}

void engine_generate_batch(Engine *e, int B, const int *const *prompts, const int *np, int n_gen, int *out, double *t_total) {
    engine_upload_join(e);
    int Bg = graph_round(B);   // graph batch; padding sequences repeat sequence 0
    if (Bg > e->bmax) { fprintf(stderr, "batch %d > bmax %d\n", B, e->bmax); exit(1); }
    int maxnp = 0;
    for (int s = 0; s < B; s++) if (np[s] > maxnp) maxnp = np[s];
    if (maxnp + n_gen > e->ctx) { fprintf(stderr, "prompt+gen exceeds ctx %d\n", e->ctx); exit(1); }
    int *st = calloc(4 * Bg, sizeof(int)), *pr = calloc((size_t)Bg * e->ctx, sizeof(int)), *pn = malloc(sizeof(int) * Bg);
    const int **pp = malloc(sizeof(int *) * Bg);
    // prompt positions 0..np-2 by prefill, then every row steps from its last prompt token. QE_STEPWISE (tests): no
    // prefill, every row starts at position 0 and takes its prompt one token per step (maxnp - 1 extra steps)
    int stepwise = getenv("QE_STEPWISE") != NULL, steps = stepwise ? maxnp + n_gen - 1 : n_gen;
    int bspec = !stepwise && !getenv("QE_NOSPEC") && Bg <= 8 && n_gen > 1;
    if (e->hfed && !bspec) hfed_off(e);
    for (int s = 0; s < Bg; s++) {
        int src = s < B ? s : 0, j = stepwise ? 0 : np[src] - 1;
        memcpy(pr + (size_t)s * e->ctx, prompts[src], sizeof(int) * np[src]);
        pp[s] = prompts[src]; pn[s] = np[src];
        st[4 * s] = embd_at(e, prompts[src][j], s, j); st[4 * s + 1] = j; st[4 * s + 2] = s; st[4 * s + 3] = np[src];
    }
    cu_h2d(e->prompt, pr, sizeof(int) * (size_t)Bg * e->ctx);
    cu_h2d(e->state, st, 16 * Bg);
    // prefix sharing: a sequence whose prompt starts like an earlier one copies that sequence's K/V for the common
    // positions instead of computing them (bit-identical: a prefill row does not depend on what it is packed with).
    // Level = 1 + the source's level; per level, the copies (sources are complete) then the sequences' own positions.
    // Ties go to the shallowest source: every level with rows costs a pass over the weights. QE_NOSHARE: off
    int *j0 = calloc(Bg, sizeof(int)), *src = malloc(sizeof(int) * Bg), *lev = calloc(Bg, sizeof(int)), nlev = 1;
    for (int s = 0; s < Bg; s++) {
        src[s] = -1;
        if (stepwise || getenv("QE_NOSHARE")) continue;
        for (int r = 0; r < s; r++) {
            int lim = (pn[r] < pn[s] ? pn[r] : pn[s]) - 1, l = 0;
            while (l < lim && pp[r][l] == pp[s][l]) l++;
            if (l > j0[s] || (l && l == j0[s] && lev[r] < lev[src[s]])) { j0[s] = l; src[s] = r; }
        }
        if (src[s] >= 0) { lev[s] = lev[src[s]] + 1; if (lev[s] + 1 > nlev) nlev = lev[s] + 1; }
    }
    const int **sp = malloc(sizeof(int *) * Bg);
    int *sn = malloc(sizeof(int) * Bg), *ss = malloc(sizeof(int) * Bg), *sj = malloc(sizeof(int) * Bg);
    CUgraphExec g = graph_for(e, Bg);
    for (int v = 0; v < nlev; v++) {   // capture every level's prefill graphs outside the timing
        int rows = 0;
        for (int s = 0; s < Bg; s++) if (lev[s] == v) rows += pn[s] - 1 - j0[s];
        prefill_capture(e, 0, rows);
    }

    if (getenv("QE_PROFILE")) {   // one step with every row at position QE_PROFILE_POS (default 128)
        int *ps = malloc(16 * Bg); memcpy(ps, st, 16 * Bg);
        int pos = getenv("QE_PROFILE_POS") ? atoi(getenv("QE_PROFILE_POS")) : 128;
        for (int s = 0; s < Bg; s++) ps[4 * s + 1] = pos < e->ctx - 1 ? pos : e->ctx - 2;
        cu_h2d(e->state, ps, 16 * Bg); prof_step(e, Bg); cu_h2d(e->state, st, 16 * Bg); free(ps);
    }
    // plain batched decode: the w2 graph from the step where every row is past W2_POS (row s is at st[4s+1] + i)
    int w2from = steps;
    if (!bspec && !stepwise && w2_pos(e) < 1 << 30) {
        int mn = 1 << 30; for (int s = 0; s < Bg; s++) if (st[4 * s + 1] < mn) mn = st[4 * s + 1];
        w2from = w2_pos(e) - mn > 0 ? w2_pos(e) - mn : 0;
        if (w2from < steps) lgraph_for(e, Bg, 2);   // captured outside the timing
    }
    CUevent ev0, ev1; CK(cuEventCreate(&ev0, 0)); CK(cuEventCreate(&ev1, 0));
    CK(cuEventRecord(ev0, e->cu.st));
    if (!stepwise) {
        const Qwen3Cfg *c = &e->w.c; const int KVD = c->n_kv * c->head_dim;
        size_t rowb = e->cu.kv8 ? KVD + KVD / 16 : 2 * (size_t)KVD;   // one position of one layer's K
        size_t rowv = e->cu.kv8 == 2 ? KVD / 2 + KVD / 16 : rowb;   // and V
        for (int v = 0; v < nlev; v++) {
            int n = 0;
            for (int s = 0; s < Bg; s++) {
                if (lev[s] != v) continue;
                sp[n] = pp[s]; sn[n] = pn[s]; ss[n] = s; sj[n++] = j0[s];
                if (src[s] < 0) continue;
                size_t d = (size_t)s * e->ctx * rowb, o = (size_t)src[s] * e->ctx * rowb, nb = (size_t)j0[s] * rowb;
                size_t dv = (size_t)s * e->ctx * rowv, ov = (size_t)src[s] * e->ctx * rowv, nv = (size_t)j0[s] * rowv;
                for (int l = 0; l < c->n_layer; l++) {
                    CK(cuMemcpyDtoDAsync(e->kc[l] + d, e->kc[l] + o, nb, e->cu.st));
                    CK(cuMemcpyDtoDAsync(e->vc[l] + dv, e->vc[l] + ov, nv, e->cu.st));
                }
            }
            prefill(e, n, sp, sn, sj, ss);
        }
    }
    if (e->hfed)   // again after the prefill, which staged position j - ering into each row's ring row (embd_row)
        for (int s = 0; s < Bg; s++) { int src = s < B ? s : 0; embd_at(e, prompts[src][np[src] - 1], s, np[src] - 1); }
    if (bspec) bspec_run(e, B, prompts, np, n_gen, out);
    else for (int i = 0; i < steps; i++) CK(cuGraphLaunch(i < w2from ? g : lgraph_for(e, Bg, 2), e->cu.st));
    CK(cuEventRecord(ev1, e->cu.st));
    CK(cuEventSynchronize(ev1));
    float ms; CK(cuEventElapsedTime(&ms, ev0, ev1)); *t_total = ms * 1e-3;
    int *hist = malloc(sizeof(int) * (size_t)Bg * e->ctx);
    if (!bspec) {
        cu_d2h(hist, e->hist, sizeof(int) * (size_t)Bg * e->ctx);
        for (int s = 0; s < B; s++) memcpy(out + (size_t)s * n_gen, hist + (size_t)s * e->ctx + np[s], sizeof(int) * n_gen);
    }
    free(st); free(pr); free(hist); free(pp); free(pn);
    free(j0); free(src); free(lev); free(sp); free(sn); free(ss); free(sj);
    cuEventDestroy(ev0); cuEventDestroy(ev1);
}
