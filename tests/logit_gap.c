// Teacher-forced fp32 reference along llama.cpp's greedy ids: prints, per generated step, the
// top-1 id, the gap logit[top1] - logit[top2], and whether top-1 equals llama.cpp's id.
// Used to check that a divergence of the quantized engine falls on a near-tie.
// stdin: tests/ref_case.py output. argv: model [N] [threads]
#include "../src/gguf.h"
#include "../src/ref.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    int N = argc > 2 ? atoi(argv[2]) : 64, nt = argc > 3 ? atoi(argv[3]) : 8;
    GGUF g; if (gguf_open(&g, argv[1])) return 2;
    Qwen3W w; qwen3_bind(&w, &g, 512);
    int np, ng, p[512], ref[512];
    if (scanf("%d", &np) != 1) return 2;
    for (int i = 0; i < np; i++) if (scanf("%d", &p[i]) != 1) return 2;
    if (scanf("%d", &ng) != 1) return 2;
    for (int i = 0; i < ng; i++) if (scanf("%d", &ref[i]) != 1) return 2;
    if (N > ng) N = ng;
    Ref *r = ref_new(&w, nt);
    float *lg = malloc(sizeof(float) * w.c.vocab);
    for (int i = 0; i < np; i++) ref_forward(r, p[i], i, lg);
    for (int s = 0; s < N; s++) {
        int a = 0, b = 1; if (lg[b] > lg[a]) { a = 1; b = 0; }
        for (int v = 2; v < w.c.vocab; v++)
            if (lg[v] > lg[a]) { b = a; a = v; } else if (lg[v] > lg[b]) b = v;
        printf("step %2d top1 %6d top2 %6d gap %.4f llama %6d %s\n", s, a, b, lg[a] - lg[b], ref[s], a == ref[s] ? "" : "DIFF");
        fflush(stdout);
        ref_forward(r, ref[s], np + s, lg);
    }
    return 0;
}
