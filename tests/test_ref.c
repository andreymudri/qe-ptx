// Reference forward test: greedy decode must reproduce llama.cpp's first N greedy tokens.
// stdin: "<nprompt> ids... <ngreedy> ids..." (tests/ref_case.py). argv: model [N] [threads]
#include "../src/gguf.h"
#include "../src/ref.h"
#include "../src/tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int main(int argc, char **argv) {
    int N = argc > 2 ? atoi(argv[2]) : 32, nt = argc > 3 ? atoi(argv[3]) : 8;
    GGUF g; if (gguf_open(&g, argv[1])) return 2;
    Qwen3W w; qwen3_bind(&w, &g, 512);
    Tokenizer *tk = tok_load(&g);
    int np, ng, p[512], ref[512];
    if (scanf("%d", &np) != 1) return 2;
    for (int i = 0; i < np; i++) scanf("%d", &p[i]);
    if (scanf("%d", &ng) != 1) return 2;
    for (int i = 0; i < ng; i++) scanf("%d", &ref[i]);
    if (N > ng) N = ng;
    Ref *r = ref_new(&w, nt);
    float *logits = malloc(sizeof(float) * w.c.vocab);
    struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < np; i++) ref_forward(r, p[i], i, logits);
    int match = 0, tokn = p[np - 1];
    for (int s = 0; s < N; s++) {
        int best = 0; for (int v = 1; v < w.c.vocab; v++) if (logits[v] > logits[best]) best = v;
        int l; const char *pc = tok_piece(tk, best, &l);
        printf("%s%.*s", best == ref[s] ? "" : "[X]", l, pc); fflush(stdout);
        if (best != ref[s]) break;
        match++; tokn = best;
        ref_forward(r, tokn, np + s, logits);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("\n%d/%d greedy tokens match llama.cpp (%.1f s)\n", match, N, t1.tv_sec - t0.tv_sec + (t1.tv_nsec - t0.tv_nsec) * 1e-9);
    return match != N;
}
