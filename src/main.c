// qe: qwen3 inference with hand-written PTX kernels.
//   qe [-m model.gguf] [-p prompt]... [-n tokens] [--raw] [--ctx N] [--batch B] [--bench] [--ids] [--json] [--kv8] [--exact]
// --exact: batched decode uses the multi-token matvec for every matrix, so each sequence's tokens equal its single-stream
//          tokens (the default int8 GEMM sums floats in another order and can flip near-tie argmaxes; ~2.6x slower at B=32)
// --kv8: int8 KV cache (per-32 f16 scales, ~47% less KV memory; attention numerics differ slightly from f16)
// With --batch B, sequence s uses prompt s % (number of -p) and all B run in lock-step.
#include "engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DEFAULT_MODEL "/var/lib/ollama/blobs/sha256-d3d1f4bba1791055f8906f95aa63fc80d03ddde9ae2ef8a78f46654892a8720b"

static void print_tok(Engine *e, int t) {
    if (tok_is_special(e->tok, t)) return;
    int l; const char *p = tok_piece(e->tok, t, &l); fwrite(p, 1, l, stdout); fflush(stdout);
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

int main(int argc, char **argv) {
    const char *model = DEFAULT_MODEL, *prompts[64]; int nprompts = 0;
    int n = 256, ctx = 0, raw = 0, bench = 0, ids = 0, json = 0, batch = 1, kv8 = 0, exact = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "-p") && i + 1 < argc && nprompts < 64) prompts[nprompts++] = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--raw")) raw = 1;
        else if (!strcmp(argv[i], "--bench")) bench = 1;
        else if (!strcmp(argv[i], "--ids")) ids = 1;
        else if (!strcmp(argv[i], "--json")) json = 1;
        else if (!strcmp(argv[i], "--kv8")) kv8 = 1;
        else if (!strcmp(argv[i], "--exact")) exact = 1;
        else {
            fprintf(stderr, "usage: %s [-m model] [-p prompt]... [-n tokens] [--raw] [--ctx N] [--batch B] [--bench] [--ids] [--json] [--kv8] [--exact]\n", argv[0]);
            return 2;
        }
    }
    if (!nprompts) prompts[nprompts++] = "Hello! Who are you?";
    if (batch < 1 || batch > 64) { fprintf(stderr, "--batch must be 1..64\n"); return 2; }
    // KV slots per sequence: --ctx, else exactly what the request needs (longest prompt + n), set after tokenizing
    Engine e;
    if (engine_load(&e, model, 0, batch)) return 1;
    e.cu.kv8 = kv8; e.strict = exact;   // before engine_ctx allocates the KV cache and captures the graphs
    const int cap = 4096;
    size_t fr, tot;
    if (batch == 1 && nprompts == 1) {
        int *p = malloc(sizeof(int) * cap), *out = malloc(sizeof(int) * (n + 1));
        char *text = chat(prompts[0], raw);
        int np = tok_encode(e.tok, text, 1, p, cap);
        if (engine_ctx(&e, ctx ? ctx : (np + n < cap ? np + n : cap))) return 1;
        double tp, td;
        int got = engine_generate(&e, p, np, n, !bench, out, &tp, &td, bench ? NULL : print_tok);
        if (bench) for (int i = 0; i < got; i++) print_tok(&e, out[i]);
        printf("\n");
        if (ids) { printf("ids:"); for (int i = 0; i < got; i++) printf(" %d", out[i]); printf("\n"); }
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
