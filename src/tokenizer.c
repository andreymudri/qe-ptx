#define _GNU_SOURCE
#include "tokenizer.h"
#include "unicode_tables.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct Tokenizer {
    int n;
    char **piece;      // raw bytes per token
    int *plen;
    int *type;         // 1 normal, 3 control, 4 user-defined ...
    int byte_tok[256];
    // string -> id hash
    int scap; int *sid;
    // pair (l,r) -> rank / merged id
    int mcap; uint64_t *mkey; int *mrank; int *mout;
    int *specials, nspec; // ids sorted by length desc
    int eos;
};

static uint64_t fnv(const char *s, int n) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; i++) { h ^= (uint8_t)s[i]; h *= 1099511628211ull; }
    return h;
}
static uint64_t mix(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; return x ^ (x >> 33); }

static int str_find(const Tokenizer *t, const char *s, int n) {
    for (uint64_t h = fnv(s, n) & (t->scap - 1);; h = (h + 1) & (t->scap - 1)) {
        int id = t->sid[h];
        if (id < 0) return -1;
        if (t->plen[id] == n && !memcmp(t->piece[id], s, n)) return id;
    }
}
static void str_put(Tokenizer *t, int id) {
    uint64_t h = fnv(t->piece[id], t->plen[id]) & (t->scap - 1);
    while (t->sid[h] >= 0) {
        int o = t->sid[h];
        if (t->plen[o] == t->plen[id] && !memcmp(t->piece[o], t->piece[id], t->plen[id])) return; // keep first
        h = (h + 1) & (t->scap - 1);
    }
    t->sid[h] = id;
}
static int merge_find(const Tokenizer *t, int l, int r, int *out) {
    uint64_t k = ((uint64_t)(uint32_t)l << 32) | (uint32_t)r;
    for (uint64_t h = mix(k) & (t->mcap - 1);; h = (h + 1) & (t->mcap - 1)) {
        if (t->mkey[h] == ~0ull) return -1;
        if (t->mkey[h] == k) { *out = t->mout[h]; return t->mrank[h]; }
    }
}

// GPT-2 bytes<->unicode: codepoint -> byte
static int cp_to_byte[512];
static void init_bytemap(void) {
    int n = 0;
    for (int i = 0; i < 512; i++) cp_to_byte[i] = -1;
    for (int b = 0; b < 256; b++) {
        int keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        int cp = keep ? b : 256 + n++;
        cp_to_byte[cp] = b;
    }
}

static int utf8_dec(const uint8_t *s, int n, int *len) {
    uint8_t c = s[0];
    if (c < 0x80 || n < 2) { *len = 1; return c; }
    if ((c >> 5) == 6 && n >= 2) { *len = 2; return ((c & 31) << 6) | (s[1] & 63); }
    if ((c >> 4) == 14 && n >= 3) { *len = 3; return ((c & 15) << 12) | ((s[1] & 63) << 6) | (s[2] & 63); }
    if ((c >> 3) == 30 && n >= 4) { *len = 4; return ((c & 7) << 18) | ((s[1] & 63) << 12) | ((s[2] & 63) << 6) | (s[3] & 63); }
    *len = 1; return c;
}

// decode a vocab string (gpt2 unicode form) to raw bytes; returns length
static int vocab_bytes(const char *s, int n, char *out) {
    int o = 0;
    for (int i = 0; i < n;) {
        int l, cp = utf8_dec((const uint8_t *)s + i, n - i, &l);
        if (cp < 512 && cp_to_byte[cp] >= 0) out[o++] = (char)cp_to_byte[cp];
        else { memcpy(out + o, s + i, l); o += l; } // special tokens are stored literally
        i += l;
    }
    return o;
}

static int cmp_len_desc(const void *a, const void *b, void *t_) {
    const Tokenizer *t = t_;
    return t->plen[*(int *)b] - t->plen[*(int *)a];
}

Tokenizer *tok_load(const GGUF *g) {
    init_bytemap();
    Tokenizer *t = calloc(1, sizeof *t);
    const GKV *toks = gguf_kv(g, "tokenizer.ggml.tokens"), *types = gguf_kv(g, "tokenizer.ggml.token_type"),
              *merges = gguf_kv(g, "tokenizer.ggml.merges");
    if (!toks || !merges) { fprintf(stderr, "tokenizer metadata missing\n"); return NULL; }
    t->n = (int)toks->arr_n;
    t->piece = malloc(sizeof(char *) * t->n); t->plen = malloc(sizeof(int) * t->n); t->type = malloc(sizeof(int) * t->n);
    const uint8_t **ix = gguf_str_index(toks);
    size_t tot = 0;   // all pieces in one blob (151k separate mallocs cost ~4 MB of chunk overhead)
    for (int i = 0; i < t->n; i++) { uint64_t l; memcpy(&l, ix[i], 8); tot += l + 1; }
    char *blob = malloc(tot);
    for (int i = 0; i < t->n; i++) {
        uint64_t l; memcpy(&l, ix[i], 8);
        t->type[i] = types ? ((const int32_t *)types->val)[i] : 1;
        char *buf = blob; blob += l + 1;
        if (t->type[i] == 1) t->plen[i] = vocab_bytes((const char *)ix[i] + 8, (int)l, buf);
        else { memcpy(buf, ix[i] + 8, l); t->plen[i] = (int)l; }
        t->piece[i] = buf;
    }
    free(ix);
    t->scap = 1; while (t->scap < t->n + t->n / 4) t->scap <<= 1;
    t->sid = malloc(sizeof(int) * t->scap); memset(t->sid, -1, sizeof(int) * t->scap);
    for (int i = 0; i < t->n; i++) str_put(t, i);
    for (int b = 0; b < 256; b++) { char c = (char)b; t->byte_tok[b] = str_find(t, &c, 1); }
    // merges: "A B" in gpt2-unicode form
    int nm = (int)merges->arr_n;
    t->mcap = 1; while (t->mcap < nm + nm / 4) t->mcap <<= 1;
    t->mkey = malloc(8 * t->mcap); memset(t->mkey, 0xff, 8 * t->mcap);
    t->mrank = malloc(4 * t->mcap); t->mout = malloc(4 * t->mcap);
    const uint8_t **mx = gguf_str_index(merges);
    char a[1024], b[1024], ab[2048];
    for (int r = 0; r < nm; r++) {
        uint64_t l; memcpy(&l, mx[r], 8); const char *s = (const char *)mx[r] + 8;
        const char *sp = memchr(s, ' ', l); if (!sp) continue;
        int la = vocab_bytes(s, (int)(sp - s), a), lb = vocab_bytes(sp + 1, (int)(l - (sp - s) - 1), b);
        memcpy(ab, a, la); memcpy(ab + la, b, lb);
        int ia = str_find(t, a, la), ib = str_find(t, b, lb), iab = str_find(t, ab, la + lb);
        if (ia < 0 || ib < 0 || iab < 0) continue;
        uint64_t k = ((uint64_t)(uint32_t)ia << 32) | (uint32_t)ib;
        uint64_t h = mix(k) & (t->mcap - 1);
        while (t->mkey[h] != ~0ull && t->mkey[h] != k) h = (h + 1) & (t->mcap - 1);
        if (t->mkey[h] == k) continue; // first (lowest) rank wins
        t->mkey[h] = k; t->mrank[h] = r; t->mout[h] = iab;
    }
    free(mx);
    t->specials = malloc(sizeof(int) * t->n);
    for (int i = 0; i < t->n; i++) if (t->type[i] == 3 || t->type[i] == 4) t->specials[t->nspec++] = i;
    qsort_r(t->specials, t->nspec, sizeof(int), cmp_len_desc, t);
    t->eos = (int)gguf_int(g, "tokenizer.ggml.eos_token_id", -1);
    return t;
}

static int in_ranges(const uint32_t (*r)[2], int n, uint32_t cp) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int m = (lo + hi) / 2;
        if (cp < r[m][0]) hi = m - 1; else if (cp > r[m][1]) lo = m + 1; else return 1;
    }
    return 0;
}
static int isL(uint32_t c) { return c < 128 ? ((c | 32) >= 'a' && (c | 32) <= 'z') : in_ranges(UNI_L, UNI_L_N, c); }
static int isN(uint32_t c) { return c < 128 ? (c >= '0' && c <= '9') : in_ranges(UNI_N, UNI_N_N, c); }
static int isS(uint32_t c) {
    return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
static int isNL(uint32_t c) { return c == '\r' || c == '\n'; }

// BPE one pre-token of raw bytes; appends ids
static int bpe(const Tokenizer *t, const uint8_t *s, int n, int *ids, int cap, int w) {
    int direct = str_find(t, (const char *)s, n);
    if (direct >= 0 && t->type[direct] == 1) { if (w < cap) ids[w] = direct; return w + 1; }
    int sym[n];
    int m = n;
    for (int i = 0; i < n; i++) sym[i] = t->byte_tok[s[i]];
    for (;;) {
        int best = -1, bi = -1, bo = -1;
        for (int i = 0; i + 1 < m; i++) {
            int o, r = merge_find(t, sym[i], sym[i + 1], &o);
            if (r >= 0 && (best < 0 || r < best)) { best = r; bi = i; bo = o; }
        }
        if (bi < 0) break;
        sym[bi] = bo;
        memmove(sym + bi + 1, sym + bi + 2, sizeof(int) * (m - bi - 2));
        m--;
    }
    for (int i = 0; i < m; i++) { if (w < cap) ids[w] = sym[i]; w++; }
    return w;
}

// qwen2 pre-tokenizer:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
static int pretok_encode(const Tokenizer *t, const uint8_t *s, int nb, int *ids, int cap, int w) {
    // decode to codepoints with byte offsets
    int *cp = malloc(sizeof(int) * (nb + 1)), *off = malloc(sizeof(int) * (nb + 1)), n = 0;
    for (int i = 0; i < nb;) { int l; cp[n] = utf8_dec(s + i, nb - i, &l); off[n++] = i; i += l; }
    off[n] = nb;
    int i = 0;
    while (i < n) {
        int c = cp[i], j = -1;
        // 1. contractions
        if (c == '\'' && i + 1 < n) {
            int c1 = cp[i + 1] | 32, c2 = i + 2 < n ? cp[i + 2] | 32 : 0;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') j = i + 2;
            else if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) j = i + 3;
            if (j >= 0 && cp[i + 1] >= 128) j = -1;
        }
        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if (j < 0) {
            int k = i;
            if (!isL(c) && !isNL(c) && !isN(c) && i + 1 < n && isL(cp[i + 1])) k = i + 1;
            if (isL(cp[k])) { while (k < n && isL(cp[k])) k++; j = k; }
        }
        // 3. \p{N}
        if (j < 0 && isN(c)) j = i + 1;
        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        if (j < 0) {
            int k = i;
            if (c == ' ') k++;
            int st = k;
            while (k < n && !isS(cp[k]) && !isL(cp[k]) && !isN(cp[k])) k++;
            if (k > st) { while (k < n && isNL(cp[k])) k++; j = k; }
        }
        if (j < 0 && isS(c)) {
            int e = i; while (e < n && isS(cp[e])) e++;
            // 5. \s*[\r\n]+
            int last = -1;
            for (int k = i; k < e; k++) if (isNL(cp[k])) last = k;
            if (last >= 0) j = last + 1;
            // 6. \s+(?!\S)
            else if (e == n) j = e;
            else if (e - i >= 2) j = e - 1;
            // 7. \s+
            else j = e;
        }
        if (j < 0) j = i + 1; // unreachable in practice
        w = bpe(t, s + off[i], off[j] - off[i], ids, cap, w);
        i = j;
    }
    free(cp); free(off);
    return w;
}

int tok_encode(const Tokenizer *t, const char *text, int parse_special, int *ids, int cap) {
    const uint8_t *s = (const uint8_t *)text; int nb = (int)strlen(text), w = 0, start = 0;
    for (int i = 0; i < nb;) {
        int hit = -1;
        if (parse_special && s[i] == '<')
            for (int k = 0; k < t->nspec; k++) {
                int id = t->specials[k], l = t->plen[id];
                if (l <= nb - i && !memcmp(s + i, t->piece[id], l)) { hit = id; break; }
            }
        if (hit >= 0) {
            w = pretok_encode(t, s + start, i - start, ids, cap, w);
            if (w < cap) ids[w] = hit;
            w++; i += t->plen[hit]; start = i;
        } else i++;
    }
    w = pretok_encode(t, s + start, nb - start, ids, cap, w);
    return w < cap ? w : cap;
}

const char *tok_piece(const Tokenizer *t, int id, int *len) { *len = t->plen[id]; return t->piece[id]; }
int tok_n_vocab(const Tokenizer *t) { return t->n; }
int tok_eos(const Tokenizer *t) { return t->eos; }
int tok_is_special(const Tokenizer *t, int id) { return t->type[id] != 1; }
