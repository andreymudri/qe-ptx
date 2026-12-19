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

int main(int argc, char **argv) {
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
