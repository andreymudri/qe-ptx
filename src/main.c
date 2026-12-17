// qe: qwen3 inference with hand-written PTX kernels.
//   qe [-m model.gguf] [-p prompt] [-n tokens] [--raw] [--ctx N] [--bench] [--ids] [--json]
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

int main(int argc, char **argv) {
    const char *model = DEFAULT_MODEL, *prompt = "Hello! Who are you?";
    int n = 256, ctx = 4096, raw = 0, bench = 0, ids = 0, json = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--raw")) raw = 1;
        else if (!strcmp(argv[i], "--bench")) bench = 1;
        else if (!strcmp(argv[i], "--ids")) ids = 1;
        else if (!strcmp(argv[i], "--json")) json = 1;
        else { fprintf(stderr, "usage: %s [-m model] [-p prompt] [-n tokens] [--raw] [--ctx N] [--bench] [--ids] [--json]\n", argv[0]); return 2; }
    }
    Engine e;
    if (engine_load(&e, model, ctx)) return 1;
    char *text;
    if (raw) text = strdup(prompt);
    else {  // Qwen3 chat template, thinking disabled
        const char *pre = "<|im_start|>user\n", *post = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        text = malloc(strlen(pre) + strlen(prompt) + strlen(post) + 1);
        strcpy(text, pre); strcat(text, prompt); strcat(text, post);
    }
    int *p = malloc(sizeof(int) * ctx), *out = malloc(sizeof(int) * (n + 1));
    int np = tok_encode(e.tok, text, 1, p, ctx);
    double tp, td;
    int got = engine_generate(&e, p, np, n, !bench, out, &tp, &td, bench ? NULL : print_tok);
    if (bench) for (int i = 0; i < got; i++) print_tok(&e, out[i]);
    printf("\n");
    if (ids) { printf("ids:"); for (int i = 0; i < got; i++) printf(" %d", out[i]); printf("\n"); }
    size_t fr, tot; cuMemGetInfo(&fr, &tot);
    double dec = got > 1 ? (got - 1) / td : 0;
    if (json)
        printf("{\"load_s\":%.3f,\"prompt_tokens\":%d,\"prefill_s\":%.4f,\"prefill_tok_s\":%.1f,\"gen_tokens\":%d,"
               "\"decode_s\":%.4f,\"decode_tok_s\":%.2f,\"weight_bytes\":%zu,\"rss_kb\":%ld,\"vram_used_mib\":%.0f}\n",
               e.load_s, np, tp, np / tp, got, td, dec, e.weight_bytes, rss_kb(), (tot - fr) / 1048576.0);
    else
        fprintf(stderr, "[qe] load %.2f s | prompt %d tok in %.3f s (%.0f tok/s) | gen %d tok, %.2f tok/s | RSS %ld MiB\n",
                e.load_s, np, tp, np / tp, got, dec, rss_kb() / 1024);
    return 0;
}
