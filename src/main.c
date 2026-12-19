// qe: qwen3 inference with hand-written PTX kernels.
//   qe [-m model.gguf] [-p prompt]... [-n tokens] [--raw] [--ctx N] [--batch B] [--bench] [--ids] [--json] [--kv8 | --kv4] [--yarn F]
//      [--temp T [--top-k K] [--top-p Q] [--min-p P] [--seed S]] [--repeat-penalty R] [--repeat-last-n N] [--presence-penalty P] [--frequency-penalty F] [--exact] [--eco[=MHz]] [--serve | --attach] [--chat]
// Batched decode is token-identical to single-stream: every matmul sums in the same fp32 order at every B
// (--exact is accepted and ignored, for scripts written when it was not).
// --kv8: int8 KV cache (per-32 f16 scales, ~47% less KV memory; attention numerics differ slightly from f16)
// --kv4: K as --kv8, V in 4 bits (59% less than f16; the model's whole 40,960 fits). With neither, a context whose f16
// cache does not fit in free VRAM takes --kv8, then --kv4 (a note on stderr) instead of failing.
// --yarn F (1 < F <= 64): YaRN RoPE scaling (Qwen's recipe, original context 32,768) for contexts up to F x 32,768, past the trained
// 40,960; static, so short texts lose a little accuracy (use the smallest F that covers --ctx; 43,737 fits with --kv4).
// --temp T: sample instead of the greedy argmax, from the tokens that pass top-k K (default 40; 0 off), top-p Q (the
// smallest set of top tokens holding Q of the probability, default 0.95; 1 off) and min-p P (probability >= P x the top
// one's, default 0.05; 0 off), llama.cpp's defaults; --seed S, default from the clock and printed. The noise is a hash of (seed, sequence, position), so
// speculation, batching and the KV cache layout do not change which tokens come out; T <= 1e-4 is greedy.
// --repeat-penalty R --frequency-penalty F --presence-penalty P (default off) over the last --repeat-last-n N (64, <= 256)
// tokens of prompt + output, in llama.cpp's order; single stream and --chat only, exact under speculation.
// With --batch B, sequence s uses prompt s % (number of -p) and all B run in lock-step.
// --serve: load the weights, export them to other qe processes (CUDA IPC, handle in $XDG_RUNTIME_DIR/qe-resident) and
// wait for SIGINT/SIGTERM (keeps ~4.7 GB of VRAM). --attach: map a running server's weights instead of uploading them
// (same model file and qe build, else a normal load with a warning); the output is identical. Stop the server only
// when no attached client is running.
// --chat: a multi-turn conversation that keeps the KV cache between turns (chat_run below).
// --listen [HOST:]PORT: an Ollama-compatible HTTP API (/api/chat, /api/generate; src/server.c), the KV cache kept across
// requests; --ctx (default 8,192) and --draft apply; sampling comes from each request's options.
// --eco[=MHz]: lock the GPU core clock to <= MHz (default 1200) for this run with `sudo -n nvidia-smi -lgc 300,MHz`
// and reset it with `nvidia-smi -rgc` on exit or on a fatal signal. Decode is DRAM-bound, so the lower clock costs
// little speed and saves a lot of power (results/power.json: 1200 MHz single 91.2 tok/s at 0.798 tok/J vs 99.1 at
// 0.509 stock; B = 32 8.26 tok/J, the sweep's best). Without passwordless sudo it warns and runs at stock clocks. -rgc resets to the driver default, so a
// clock lock set before the run is not kept.
#include "engine.h"
#include <signal.h>
#include <stdio.h>
#include <sys/stat.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#include <math.h>
#include <time.h>

#define DEFAULT_MODEL "/var/lib/ollama/blobs/sha256-d3d1f4bba1791055f8906f95aa63fc80d03ddde9ae2ef8a78f46654892a8720b"

static void print_tok(Engine *e, int t) {
    if (tok_is_special(e->tok, t)) return;
    int l; const char *p = tok_piece(e->tok, t, &l); fwrite(p, 1, l, stdout); fflush(stdout);
}

// sudo -n nvidia-smi a b, output discarded; 0 on success. Only fork/exec/waitpid: usable from a signal handler.
static int smi(const char *a, const char *b) {
    pid_t pid = fork();
    if (pid == 0) {
        int fd = open("/dev/null", O_WRONLY); if (fd >= 0) { dup2(fd, 1); dup2(fd, 2); }
        execlp("sudo", "sudo", "-n", "nvidia-smi", a, b, (char *)NULL); _exit(127);
    }
    int st = 1; if (pid > 0) waitpid(pid, &st, 0);
    return pid > 0 && WIFEXITED(st) && WEXITSTATUS(st) == 0 ? 0 : -1;
}
static volatile sig_atomic_t eco_locked;
static void eco_off(void) { if (eco_locked) { eco_locked = 0; smi("-rgc", NULL); } }
static void eco_sig(int sig) { eco_off(); signal(sig, SIG_DFL); raise(sig); }
static void eco_on(int mhz) {
    char a[32]; snprintf(a, sizeof a, "300,%d", mhz);
    if (smi("-lgc", a)) { fprintf(stderr, "[qe] --eco: could not lock clocks (needs passwordless sudo for nvidia-smi); running at stock clocks\n"); return; }
    eco_locked = 1; atexit(eco_off);
    int sigs[] = {SIGINT, SIGTERM, SIGHUP, SIGQUIT, SIGSEGV, SIGABRT, SIGBUS, SIGFPE};
    for (unsigned i = 0; i < sizeof sigs / sizeof *sigs; i++) signal(sigs[i], eco_sig);
    fprintf(stderr, "[qe] --eco: GPU core clock locked to <= %d MHz for this run\n", mhz);
}

static long rss_kb(void) {
    FILE *f = fopen("/proc/self/status", "r"); char line[256]; long v = -1;
    while (f && fgets(line, sizeof line, f)) if (!strncmp(line, "VmRSS:", 6)) v = atol(line + 6);
    if (f) fclose(f);
    return v;
}

static char *chat(const char *p, int raw) {
    if (raw) return strdup(p);
    const char *pre = "<|im_start|>user\n", *post = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    char *t = malloc(strlen(pre) + strlen(p) + strlen(post) + 1);
    strcpy(t, pre); strcat(t, p); strcat(t, post);
    return t;
}

// --chat: a conversation, one user message per -p or, without -p, per stdin line. Each turn renders the whole
// conversation in Qwen3's template (earlier replies as their text, without the empty think block), keeps the longest
// token prefix the KV cache already holds and prefills only the rest: a turn's reply is the one a fresh run of the
// rendered conversation gives (--raw), token for token. The context (--ctx, default 4,096) holds the conversation.
int serve_http(Engine *e, const char *addr);
static void sappend(char **b, size_t *n, size_t *cap, const char *p, size_t l) {
    if (*n + l + 1 > *cap) { *cap = 2 * (*n + l + 1); *b = realloc(*b, *cap); }
    memcpy(*b + *n, p, l); *n += l; (*b)[*n] = 0;
}
// The draft model for the speculative steps (output unchanged: the target verifies), sized for prompts of up to np
// tokens (it sees the last dwin..1.25 dwin of them) and n generated; on failure the run continues without it.
static void draft_load(Engine *e, const char *draft, int np, int n) {
    static Engine dr;
    if (getenv("QE_NOSPEC")) return;
    e->dwin = getenv("QE_DWIN") && atoi(getenv("QE_DWIN")) > 0 ? atoi(getenv("QE_DWIN")) : 1024;
    int dctx = (np < e->dwin ? np : e->dwin + e->dwin / 4) + n + 16;   // the window: dwin..1.25 dwin tokens
    struct stat sb; size_t fr0, tot0;
    engine_upload_join(e);   // the loader's job list is shared
    CK(cuMemGetInfo(&fr0, &tot0));
    // weights (<= the file) + f16 K/V (2 x 28 layers x 2 KB per position for qwen3 0.6B; 64 layers bound it)
    // + context and activations
    size_t need = stat(draft, &sb) ? 0 : (size_t)sb.st_size + (size_t)dctx * 64 * 4096 + ((size_t)320 << 20);
    if (!need || fr0 < need) { fprintf(stderr, "[qe] --draft: %s; continuing without it\n", need ? "not enough free VRAM" : "cannot stat the model"); return; }
    // its token_embd (128 MB for qwen3 0.6B) goes to VRAM when that fits beside the rest (resident-arena load: host RSS
    // -122 MB, decode the same), else to mapped pinned host memory as before (QE_DRAFT_PIN forces that)
    GGUF hg; size_t eb = 0;
    if (!gguf_open(&hg, draft)) { const GTensor *t = gguf_tensor(&hg, "token_embd.weight"); eb = t ? t->nbytes : 0; gguf_close(&hg); }
    int vram = eb && fr0 >= need + eb && !getenv("QE_DRAFT_PIN");
    int res = qe_resident; qe_resident = vram; qe_pin_embd = 1; qe_share_cu = &e->cu;
    int bad = engine_load(&dr, draft, 0, 1);
    qe_resident = res; qe_pin_embd = 0; qe_share_cu = NULL;
    if (!bad && dr.w.c.vocab != e->w.c.vocab) bad = 1, fprintf(stderr, "[qe] --draft: vocabulary differs\n");
    if (!bad) bad = engine_ctx(&dr, dctx);
    if (!bad) engine_upload_join(&dr);
    cu_use(&e->cu);
    if (bad) fprintf(stderr, "[qe] --draft: not loaded; continuing without it\n");
    else e->draft = &dr;
    // 1..7 drafts: a speculative step verifies at most 8 rows (SPEC_LONG)
    e->dk = getenv("QE_DK") ? atoi(getenv("QE_DK")) : 4; e->dk = e->dk < 1 ? 1 : e->dk > 7 ? 7 : e->dk;
}

static int chat_run(Engine *e, const char *const *msgs, int nmsg, int n, int ctx, int ids, const char *draft) {
    if (engine_ctx(e, ctx)) return 1;
    ctx = e->ctx;
    if (draft) draft_load(e, draft, ctx, n);   // sized for the longest window; each turn prefills it again
    int *p = malloc(sizeof(int) * ctx), *kv = malloc(sizeof(int) * ctx), *out = malloc(sizeof(int) * (n + 1)), nkv = 0;
    char *conv = NULL, *line = NULL; size_t cl = 0, cc = 0, lcap = 0;
    sappend(&conv, &cl, &cc, "", 0);
    for (int t = 0;; t++) {
        const char *u;
        if (nmsg) { if (t == nmsg) break; u = msgs[t]; }
        else {
            fprintf(stderr, "> "); ssize_t r = getline(&line, &lcap, stdin);
            if (r <= 0) break;
            while (r && (line[r - 1] == '\n' || line[r - 1] == '\r')) line[--r] = 0;
            if (!r) { t--; continue; }
            u = line;
        }
        const char *pre = "<|im_start|>user\n", *post = "<|im_end|>\n<|im_start|>assistant\n";
        size_t base = cl;
        sappend(&conv, &cl, &cc, pre, strlen(pre)); sappend(&conv, &cl, &cc, u, strlen(u)); sappend(&conv, &cl, &cc, post, strlen(post));
        size_t hist = cl;   // the conversation without the empty think block, which only the open turn carries
        sappend(&conv, &cl, &cc, "<think>\n\n</think>\n\n", 19);
        int np = tok_encode(e->tok, conv, 1, p, ctx);
        int gen = n < ctx - np ? n : ctx - np;
        if (gen < 1) { fprintf(stderr, "[qe] --chat: the conversation fills the context (%d tokens; raise --ctx)\n", ctx); cl = base; conv[cl] = 0; break; }
        int np0 = 0; while (np0 < nkv && np0 < np && kv[np0] == p[np0]) np0++;
        double tp, td;
        int got = engine_generate(e, p, np0, np, gen, 1, out, &tp, &td, print_tok);
        if (!got) return 1;
        printf("\n");
        if (ids) { printf("ids:"); for (int i = 0; i < got; i++) printf(" %d", out[i]); printf("\n"); }
        fflush(stdout);
        // K/V now holds the prompt and every generated token but the last (it was never fed back)
        memcpy(kv, p, sizeof(int) * np); memcpy(kv + np, out, sizeof(int) * (got - 1)); nkv = np + got - 1;
        cl = hist; conv[cl] = 0; char dk[32];
        for (int i = 0; i < got; i++) {
            if (tok_is_special(e->tok, out[i])) continue;
            int l; const char *s = tok_piece(e->tok, out[i], &l); sappend(&conv, &cl, &cc, s, l);
        }
        sappend(&conv, &cl, &cc, "<|im_end|>\n", 11);
        fprintf(stderr, "[qe] turn %d: prompt %d tok (%d reused%s), prefill %.3f s | gen %d tok, %.2f tok/s\n",
                t + 1, np, np0, e->draft ? (snprintf(dk, sizeof dk, "; draft %d", e->dkept), dk) : "", tp, got, got > 1 ? (got - 1) / td : 0);
    }
    return 0;
}

int main(int argc, char **argv) {
    // one hardware work queue instead of the driver's default 8: the context's host RSS drops by about 93 MB and load by
    // about 45 ms; decode, batched decode and long prefill are unchanged (measured; a user-set value wins)
    setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1", 0);
    const char *model = DEFAULT_MODEL, *prompts[64]; int nprompts = 0;
    double yarn = 0, temp = 0, minp = 0.05, topp = 0.95, rpen = 1, fpen = 0, ppen = 0; int rlast = 64; int topk = 40; unsigned seed = 0; int seeded = 0; int n = 256, ctx = 0, raw = 0, chatm = 0; const char *listen_at = NULL; int bench = 0, ids = 0, json = 0, batch = 1, kv8 = 0, exact = 0, eco = 0, serve = 0;
    const char *draft = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "-p") && i + 1 < argc && nprompts < 64) prompts[nprompts++] = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--draft") && i + 1 < argc) draft = argv[++i];
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--raw")) raw = 1;
        else if (!strcmp(argv[i], "--chat")) chatm = 1;
        else if (!strcmp(argv[i], "--listen") && i + 1 < argc) listen_at = argv[++i];
        else if (!strcmp(argv[i], "--bench")) bench = 1;
        else if (!strcmp(argv[i], "--ids")) ids = 1;
        else if (!strcmp(argv[i], "--json")) json = 1;
        else if (!strcmp(argv[i], "--kv8")) kv8 = 1;
        else if (!strcmp(argv[i], "--kv4")) kv8 = 2;
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) temp = atof(argv[++i]);
        else if (!strcmp(argv[i], "--min-p") && i + 1 < argc) minp = atof(argv[++i]);
        else if (!strcmp(argv[i], "--top-k") && i + 1 < argc) topk = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--top-p") && i + 1 < argc) topp = atof(argv[++i]);
        else if (!strcmp(argv[i], "--repeat-penalty") && i + 1 < argc) rpen = atof(argv[++i]);
        else if (!strcmp(argv[i], "--repeat-last-n") && i + 1 < argc) rlast = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--frequency-penalty") && i + 1 < argc) fpen = atof(argv[++i]);
        else if (!strcmp(argv[i], "--presence-penalty") && i + 1 < argc) ppen = atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoul(argv[++i], NULL, 0), seeded = 1;
        else if (!strcmp(argv[i], "--yarn") && i + 1 < argc && atof(argv[i + 1]) > 1 && atof(argv[i + 1]) <= 64) yarn = atof(argv[++i]);
        else if (!strcmp(argv[i], "--exact")) exact = 1;
        else if (!strcmp(argv[i], "--eco")) eco = 1200;
        else if (!strcmp(argv[i], "--serve")) serve = 1;
        else if (!strcmp(argv[i], "--attach")) qe_resident = 2;
        else if (!strncmp(argv[i], "--eco=", 6) && atoi(argv[i] + 6) >= 300) eco = atoi(argv[i] + 6);
        else {
            fprintf(stderr, "usage: %s [-m model] [-p prompt]... [-n tokens] [--raw] [--ctx N] [--batch B] [--bench] [--ids] [--json] [--kv8 | --kv4] [--yarn F] [--temp T [--top-k K] [--top-p Q] [--min-p P] [--seed S]] [--repeat-penalty R] [--repeat-last-n N] [--presence-penalty P] [--frequency-penalty F] [--exact] [--eco[=MHz]] [--serve | --attach] [--draft model] [--chat | --listen [HOST:]PORT]\n", argv[0]);
            return 2;
        }
    }
    if (chatm && (batch > 1 || raw || bench)) { fprintf(stderr, "--chat excludes --batch, --raw and --bench\n"); return 2; }
    if (!nprompts && !chatm) prompts[nprompts++] = "Hello! Who are you?";
    if (minp < 0 || minp > 1) { fprintf(stderr, "--min-p must be in 0..1\n"); return 2; }
    if (topk < 0 || !(topp > 0 && topp <= 1)) { fprintf(stderr, "--top-k must be >= 0 and --top-p in (0, 1]\n"); return 2; }
    int pen = rpen != 1 || fpen != 0 || ppen != 0;
    if (!(rpen > 0) || rlast < 1 || rlast > 256) { fprintf(stderr, "--repeat-penalty must be > 0 and --repeat-last-n 1..256\n"); return 2; }
    if (pen && !chatm && (batch > 1 || nprompts > 1)) { fprintf(stderr, "the repetition penalties are single stream only\n"); return 2; }
    if (batch < 1 || batch > 64) { fprintf(stderr, "--batch must be 1..64\n"); return 2; }
    if (draft && !chatm && (batch > 1 || nprompts > 1)) fprintf(stderr, "[qe] --draft: single stream only; ignored\n");
    if (serve) {
        if (qe_resident) { fprintf(stderr, "--serve and --attach exclude each other\n"); return 2; }
        qe_resident = 1;
        Engine s;
        if (engine_load(&s, model, 0, 1)) return 1;
        return engine_serve(&s, model);
    }
    if (eco) eco_on(eco);   // before the load: the upload and the first token run at the locked clock too
    // KV slots per sequence: --ctx, else exactly what the request needs (longest prompt + n), set after tokenizing
    Engine e;
    if (engine_load(&e, model, 0, batch)) return 1;
    e.cu.kv8 = kv8; (void)exact;   // before engine_ctx allocates the KV cache and captures the graphs
    e.kv_auto = !kv8;
    e.yarn = yarn;
    if (temp > 1e-4) {   // sampling (a smaller T is greedy: 1 / T would overflow the scores): before engine_ctx, which decides on tree speculation
        if (!seeded) seed = (unsigned)time(NULL) ^ (unsigned)getpid() * 2654435761u, fprintf(stderr, "[qe] --seed %u\n", seed);
        e.invt = (float)(1 / temp); e.lminp = minp > 0 ? logf((float)minp) : -INFINITY; e.seed = seed;
        e.topk = (unsigned)topk; e.topp = (float)topp;
    }
    if (pen) e.pwin = rlast, e.prep = (float)rpen, e.pfreq = (float)fpen, e.ppres = (float)ppen;   // before engine_ctx (no tree)
    const int cap = yarn * QE_YARN_ORIG > QE_CTX_MAX ? (int)(yarn * QE_YARN_ORIG) : QE_CTX_MAX;
    size_t fr, tot;
    if (listen_at) {   // the Ollama-compatible HTTP API (src/server.c)
        if (engine_ctx(&e, ctx ? ctx : 8192)) return 1;
        if (draft) draft_load(&e, draft, e.ctx, 1024);
        return serve_http(&e, listen_at);
    }
    if (chatm) return chat_run(&e, prompts, nprompts, n, ctx ? ctx : 4096, ids, draft);
    if (batch == 1 && nprompts == 1) {
        int *p = malloc(sizeof(int) * cap), *out = malloc(sizeof(int) * (n + 1));
        char *text = chat(prompts[0], raw);
        int np = tok_encode(e.tok, text, 1, p, cap);
        if (engine_ctx(&e, ctx ? ctx : (np + n < cap ? np + n : cap))) return 1;
        if (draft) draft_load(&e, draft, np, n);
        double tp, td;
        if (getenv("QE_TOP2") || getenv("QE_LOGITS")) setenv("QE_NOSPEC", "1", 1);   // the logits buffer then holds the last token's row
        int got = engine_generate(&e, p, 0, np, n, !bench, out, &tp, &td, bench ? NULL : print_tok);
        if (!got) return 1;
        if (bench) for (int i = 0; i < got; i++) print_tok(&e, out[i]);
        printf("\n");
        if (ids) { printf("ids:"); for (int i = 0; i < got; i++) printf(" %d", out[i]); printf("\n"); }
        if (getenv("QE_TOP2")) {   // the last generated token's two best logits (tests/test_engine.py: near-tie check)
            int V = e.w.c.vocab, i1 = 0, i2 = 1; float *lg = malloc(4 * (size_t)V);
            CK(cuStreamSynchronize(e.cu.st)); cu_d2h(lg, e.logits, 4 * (size_t)V);
            if (lg[1] > lg[0]) i1 = 1, i2 = 0;
            for (int k = 2; k < V; k++) if (lg[k] > lg[i1]) i2 = i1, i1 = k; else if (lg[k] > lg[i2]) i2 = k;
            printf("top2: %d %.6f %d %.6f\n", i1, lg[i1], i2, lg[i2]); free(lg);
        }
        if (getenv("QE_LOGITS")) {   // the last generated token's logits, vocab f32 to that file (tools/kl_cache.py)
            int V = e.w.c.vocab; float *lg = malloc(4 * (size_t)V); FILE *f = fopen(getenv("QE_LOGITS"), "wb");
            CK(cuStreamSynchronize(e.cu.st)); cu_d2h(lg, e.logits, 4 * (size_t)V);
            if (!f || fwrite(lg, 4, V, f) != (size_t)V) { fprintf(stderr, "QE_LOGITS: cannot write %s\n", getenv("QE_LOGITS")); return 1; }
            fclose(f); free(lg);
        }
        cuMemGetInfo(&fr, &tot);
        double dec = got > 1 ? (got - 1) / td : 0;
        if (json)
            printf("{\"load_s\":%.3f,\"prompt_tokens\":%d,\"prefill_s\":%.4f,\"prefill_tok_s\":%.1f,\"gen_tokens\":%d,"
                   "\"decode_s\":%.4f,\"decode_tok_s\":%.2f,\"weight_bytes\":%zu,\"rss_kb\":%ld,\"vram_used_mib\":%.0f,\"ctx\":%d,"
                   "\"first_token_unix\":%.4f}\n",
                   e.load_s, np, tp, np / tp, got, td, dec, e.weight_bytes, rss_kb(), (tot - fr) / 1048576.0, e.ctx, e.first_token_unix);
        else
            fprintf(stderr, "[qe] load %.2f s | prompt %d tok in %.3f s (%.0f tok/s) | gen %d tok, %.2f tok/s | RSS %ld MiB\n",
                    e.load_s, np, tp, np / tp, got, dec, rss_kb() / 1024);
        return 0;
    }
    // batched: B sequences in lock-step, fixed n tokens each (no EOS stop)
    int *tp[64], np[64];
    for (int s = 0; s < batch; s++) {
        tp[s] = malloc(sizeof(int) * cap);
        np[s] = tok_encode(e.tok, chat(prompts[s % nprompts], raw), 1, tp[s], cap);
    }
    int maxnp = 0; for (int s = 0; s < batch; s++) if (np[s] > maxnp) maxnp = np[s];
    if (engine_ctx(&e, ctx ? ctx : (maxnp + n < cap ? maxnp + n : cap))) return 1;
    int *out = malloc(sizeof(int) * (size_t)batch * n);
    double tt;
    engine_generate_batch(&e, batch, (const int *const *)tp, np, n, out, &tt);
    cuMemGetInfo(&fr, &tot);
    if (!bench)
        for (int s = 0; s < batch; s++) {
            printf("--- [%d] ", s);
            for (int i = 0; i < n; i++) { if (out[(size_t)s * n + i] == tok_eos(e.tok)) break; print_tok(&e, out[(size_t)s * n + i]); }
            printf("\n");
        }
    if (ids) for (int s = 0; s < batch; s++) { printf("ids[%d]:", s); for (int i = 0; i < n; i++) printf(" %d", out[(size_t)s * n + i]); printf("\n"); }
    if (json)
        printf("{\"batch\":%d,\"gen_tokens_per_seq\":%d,\"total_s\":%.4f,\"aggregate_tok_s\":%.1f,\"load_s\":%.3f,\"ctx\":%d,"
               "\"rss_kb\":%ld,\"vram_used_mib\":%.0f}\n",
               batch, n, tt, (double)batch * n / tt, e.load_s, e.ctx, rss_kb(), (tot - fr) / 1048576.0);
    else
        fprintf(stderr, "[qe] batch %d x %d tok in %.3f s: %.1f tok/s aggregate | load %.2f s\n", batch, n, tt, (double)batch * n / tt, e.load_s);
    return 0;
}
