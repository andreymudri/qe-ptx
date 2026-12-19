// ASan/UBSan fuzz harness for qe --listen's request path (src/server.c), engine and tokenizer stubbed (no GPU).
// Tokenizer: one token per byte (0..255), EOS = 256 (special). engine_generate emits tokens through on_token: when
// the JSON mask is on, random tokens the mask allows; otherwise bytes of a canned reply (text, think, tool calls).
#include "../src/server.c"
#include <pthread.h>
#include <sys/socket.h>

#define NV 257
static char piece[NV][2];
int tok_n_vocab(const Tokenizer *t) { (void)t; return NV; }
const char *tok_piece(const Tokenizer *t, int id, int *len) { (void)t; *len = id < 256 ? 1 : 0; return id < 256 ? piece[id] : ""; }
int tok_is_special(const Tokenizer *t, int id) { (void)t; return id >= 256; }
int tok_eos(const Tokenizer *t) { (void)t; return 256; }
int tok_encode(const Tokenizer *t, const char *s, int add_bos, int *out, int max) {
    (void)t; (void)add_bos; int n = 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) { if (n < max) out[n] = *p; n++; }
    return n;
}
static unsigned rng = 1;
static unsigned rnd(void) { rng = rng * 1103515245u + 12345u; return rng >> 8; }
static const char *canned[] = {
    "Hello there, this is a reply.", "<think>\nreasoning here\n</think>\n\nThe answer is 4.",
    "Sure.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"n\": 5.0}}\n</tool_call>",
    "<tool_call>\n{\"name\": \"x\", \"arguments\": {broken</tool_call>", "{\"a\": [1, 2, {\"b\": null}]}", "STOP here and more text",
    "\xe6\x97\xa5\xe6\x9c\xac \xf0\x9f\x98\x80 \xc3", "",
};
int engine_generate(Engine *e, const int *prompt, int np0, int np, int n_gen, int stop_eos, int *out,
                    double *tp, double *td, void (*on_token)(Engine *, int)) {
    (void)prompt; (void)np0; (void)np; (void)stop_eos; *tp = *td = 0.001;
    const char *c = canned[rnd() % (sizeof canned / sizeof *canned)]; int n = 0, cl = (int)strlen(c);
    while (n < n_gen && n < 400 && !e->halt) {
        int t;
        if (e->masked) {   // a random allowed token (EOS when allowed, sometimes)
            int ok[NV], k = 0;
            for (int i = 0; i < NV; i++) if (e->mask[i >> 5] >> (i & 31) & 1) ok[k++] = i;
            if (!k) { fprintf(stderr, "FUZZ: the mask allows nothing\n"); abort(); }
            t = ok[rnd() % k];
            if (e->mask[256 >> 5] >> (256 & 31) & 1 && rnd() % 4 == 0) t = 256;
        } else t = n < cl ? (unsigned char)c[n] : 256;
        out[n++] = t;
        if (on_token) on_token(e, t);
        if (t == 256) break;
    }
    return n;
}
void engine_mask(Engine *e, int on) { if (on && !e->mask) e->mask = calloc(1, 4 * ((NV + 31) / 32)); e->masked = on; }
void engine_sampling(Engine *e, float invt, float lminp, unsigned seed, unsigned topk, float topp, int pwin, float rep,
                     float freq, float pres) { (void)e; (void)invt; (void)lminp; (void)seed; (void)topk; (void)topp; (void)pwin; (void)rep; (void)freq; (void)pres; }
void engine_upload_join(Engine *e) { (void)e; }
size_t engine_kv_bytes(const Engine *e, int n) { (void)e; return (size_t)n * 8; }
void engine_kv_save(Engine *e, int n, void *h) { (void)e; memset(h, 0xAB, (size_t)n * 8); }
void engine_kv_load(Engine *e, int n, int ns, const void *h) { (void)e; (void)n; (void)ns; (void)h; }

static int rd;
static void *drain(void *a) { (void)a; char b[65536]; while (read(rd, b, sizeof b) > 0) ; return NULL; }

// --http N SEED: read_req on N generated requests (Content-Length or chunked bodies, random header case and
// spacing, Expect: 100-continue) written in random fragments by a thread; valid ones must decode to their body, and
// mutated ones (bytes flipped, dropped, or the stream cut) must not crash
typedef struct { const char *p; size_t n; int fd; } Wr;
static void *writer(void *a) {
    Wr *w = a; size_t o = 0;
    while (o < w->n) { size_t k = 1 + rnd() % 4096; if (k > w->n - o) k = w->n - o; if (write(w->fd, w->p + o, k) < 0) break; o += k; }
    shutdown(w->fd, SHUT_WR); return NULL;
}
static int http_fuzz(long N) {
    long okc = 0, refused = 0, bad = 0;
    for (long it = 0; it < N; it++) {
        Buf raw = {0}, bodyx = {0}; int blen = rnd() % (rnd() % 8 == 0 ? 200000 : 600);
        for (int i = 0; i < blen; i++) { char c = (char)(32 + rnd() % 95); bput(&bodyx, &c, 1); }
        int chunked = rnd() % 3 == 0, expect = rnd() % 4 == 0;
        bfmt(&raw, "POST /api/chat?x=%u HTTP/1.1\r\nHost: x\r\n", rnd() % 100);
        if (expect) bstr(&raw, rnd() % 2 ? "Expect: 100-continue\r\n" : "expect:100-continue\r\n");
        if (chunked) {
            bstr(&raw, rnd() % 2 ? "Transfer-Encoding: chunked\r\n\r\n" : "transfer-encoding:   chunked\r\n\r\n");
            size_t o = 0;
            while (o < (size_t)blen) { size_t k = 1 + rnd() % 3000; if (k > blen - o) k = blen - o;
                bfmt(&raw, rnd() % 4 ? "%zx\r\n" : "%zX;ext=1\r\n", k); bput(&raw, bodyx.p + o, k); bstr(&raw, "\r\n"); o += k; }
            bstr(&raw, "0\r\n\r\n");
        } else {
            bfmt(&raw, rnd() % 2 ? "Content-Length: %d\r\n" : "content-length:%d \r\n", blen);
            if (rnd() % 8 == 0) bfmt(&raw, "Content-Length: %d\r\n", blen);   // a repeated, equal length
            bstr(&raw, "\r\n"); if (blen) bput(&raw, bodyx.p, blen);
        }
        int mutate = rnd() % 2;
        if (mutate) {
            int m = 1 + rnd() % 4;
            for (int j = 0; j < m && raw.n; j++) {
                size_t i = rnd() % raw.n; int op = rnd() % 3;
                if (op == 0) raw.p[i] = (char)rnd();
                else if (op == 1) { memmove(raw.p + i, raw.p + i + 1, raw.n - i - 1); raw.n--; }
                else raw.n = i;   // cut
            }
        }
        int sv[2]; socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
        struct timeval tv = {5, 0}; setsockopt(sv[0], SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        Wr w = {raw.p, raw.n, sv[1]}; pthread_t th; pthread_create(&th, NULL, writer, &w);
        Buf r = {0}; char method[16], path[512], *body = NULL;
        const char *err = read_req(sv[0], &r, method, path, &body);
        shutdown(sv[0], SHUT_RDWR);   // a refused request leaves bytes unread: the writer's next write fails instead of blocking
        pthread_join(th, NULL);
        if (err) refused++;
        else okc++;
        if (!mutate) {
            int good = !err && !strcmp(method, "POST") && !strcmp(path, "/api/chat") && strlen(body) == (size_t)blen && (!blen || !memcmp(body, bodyx.p, blen));
            if (!good) { bad++; if (bad < 5) fprintf(stderr, "HTTP FUZZ: valid request %ld (%s, %d bytes): %s\n", it, chunked ? "chunked" : "length", blen, err ? err : "wrong body"); }
        }
        free(r.p); free(raw.p); free(bodyx.p); close(sv[0]); close(sv[1]);
    }
    fprintf(stderr, "http fuzz: %ld requests, %ld parsed, %ld refused, %ld valid ones wrong\n", N, okc, refused, bad);
    return bad != 0;
}

int main(int argc, char **argv) {
    if (argc > 3 && !strcmp(argv[1], "--http")) { rng = (unsigned)atol(argv[3]); signal(SIGPIPE, SIG_IGN); return http_fuzz(atol(argv[2])); }
    for (int i = 0; i < 256; i++) piece[i][0] = (char)i;
    static Engine E; static char tokdummy[64]; E.tok = (Tokenizer *)tokdummy;
    S.e = &E; S.ctx = argc > 2 ? atoi(argv[2]) : 3000; S.p = malloc(4 * S.ctx); S.kv = malloc(4 * S.ctx); S.stk = malloc(4 * S.ctx);
    S.out = malloc(4 * (S.ctx + 1)); S.stash_max = 1 << 30;
    int sv[2]; socketpair(AF_UNIX, SOCK_STREAM, 0, sv); rd = sv[1]; pthread_t th; pthread_create(&th, NULL, drain, NULL);
    signal(SIGPIPE, SIG_IGN);
    FILE *f = fopen(argv[1], "rb"); static char line[1 << 20]; long k = 0;
    while (fgets(line, sizeof line, f)) {   // each line: "<path> <seed> <json body>"
        line[strcspn(line, "\n")] = 0;
        char *sp = strchr(line, ' '); if (!sp) continue; *sp = 0;
        char *sp2 = strchr(sp + 1, ' '); if (!sp2) continue; *sp2 = 0;
        rng = (unsigned)atol(sp + 1);
        char *body = strdup(sp2 + 1);
        handle(sv[0], "POST", line, body);
        free(body); k++;
    }
    fprintf(stderr, "fuzz: %ld requests handled\n", k);
    shutdown(sv[0], SHUT_RDWR); pthread_join(th, NULL);
    return 0;
}
