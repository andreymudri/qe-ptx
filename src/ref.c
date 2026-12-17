#include "ref.h"
#include "quant.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const GTensor *need(const GGUF *g, const char *fmt, int i) {
    char n[128]; snprintf(n, sizeof n, fmt, i);
    const GTensor *t = gguf_tensor(g, n);
    if (!t) { fprintf(stderr, "missing tensor %s\n", n); exit(1); }
    return t;
}

int qwen3_bind(Qwen3W *w, const GGUF *g, int max_ctx) {
    Qwen3Cfg *c = &w->c;
    c->n_layer = (int)gguf_int(g, "qwen3.block_count", 0);
    c->dim = (int)gguf_int(g, "qwen3.embedding_length", 0);
    c->ffn = (int)gguf_int(g, "qwen3.feed_forward_length", 0);
    c->n_head = (int)gguf_int(g, "qwen3.attention.head_count", 0);
    c->n_kv = (int)gguf_int(g, "qwen3.attention.head_count_kv", 0);
    c->head_dim = (int)gguf_int(g, "qwen3.attention.key_length", 128);
    c->eps = (float)gguf_float(g, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);
    c->rope_base = (float)gguf_float(g, "qwen3.rope.freq_base", 1e6);
    c->max_ctx = max_ctx;
    w->g = g;
    w->embd = need(g, "token_embd.weight", 0);
    w->out_norm = need(g, "output_norm.weight", 0);
    w->out = gguf_tensor(g, "output.weight") ? need(g, "output.weight", 0) : w->embd;
    c->vocab = (int)w->out->dims[1];
    w->L = calloc(c->n_layer, sizeof(LayerW));
    for (int i = 0; i < c->n_layer; i++) {
        LayerW *l = &w->L[i];
        l->attn_norm = need(g, "blk.%d.attn_norm.weight", i);
        l->q = need(g, "blk.%d.attn_q.weight", i); l->k = need(g, "blk.%d.attn_k.weight", i);
        l->v = need(g, "blk.%d.attn_v.weight", i); l->o = need(g, "blk.%d.attn_output.weight", i);
        l->q_norm = need(g, "blk.%d.attn_q_norm.weight", i); l->k_norm = need(g, "blk.%d.attn_k_norm.weight", i);
        l->ffn_norm = need(g, "blk.%d.ffn_norm.weight", i);
        l->gate = need(g, "blk.%d.ffn_gate.weight", i); l->up = need(g, "blk.%d.ffn_up.weight", i);
        l->down = need(g, "blk.%d.ffn_down.weight", i);
    }
    return 0;
}

void ref_matvec(const GTensor *t, const float *x, float *y, int nthreads) {
    (void)nthreads;
    const int n = (int)t->dims[0], rows = (int)t->dims[1];
    const uint64_t rb = gguf_type_row_bytes(t->type, n);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
    for (int r = 0; r < rows; r++) {
        float buf[16384];
        dequant_row(t->type, t->data + (uint64_t)r * rb, buf, n);
        double s = 0;
        for (int i = 0; i < n; i++) s += (double)buf[i] * x[i];
        y[r] = (float)s;
    }
}

void ref_rmsnorm(const float *x, const float *w, float *y, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float k = 1.0f / sqrtf((float)(ss / n) + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * k * w[i];
}

void ref_rope_neox(float *v, int hd, int pos, float base) {
    int half = hd / 2;
    for (int i = 0; i < half; i++) {
        double th = pos * pow(base, -2.0 * i / hd);
        float c = (float)cos(th), s = (float)sin(th), a = v[i], b = v[i + half];
        v[i] = a * c - b * s; v[i + half] = a * s + b * c;
    }
}

void ref_embed(const GTensor *t, int token, float *y) {
    int n = (int)t->dims[0];
    dequant_row(t->type, t->data + (uint64_t)token * gguf_type_row_bytes(t->type, n), y, n);
}

struct Ref {
    const Qwen3W *w; int nt;
    float *x, *h, *q, *k, *v, *att, *o, *g, *u, *kc, *vc, *sc;
};

Ref *ref_new(const Qwen3W *w, int nt) {
    const Qwen3Cfg *c = &w->c; Ref *r = calloc(1, sizeof *r); r->w = w; r->nt = nt;
    int kvd = c->n_kv * c->head_dim, qd = c->n_head * c->head_dim;
    r->x = malloc(4 * c->dim); r->h = malloc(4 * c->dim); r->q = malloc(4 * qd); r->k = malloc(4 * kvd); r->v = malloc(4 * kvd);
    r->att = malloc(4 * qd); r->o = malloc(4 * c->dim); r->g = malloc(4 * c->ffn); r->u = malloc(4 * c->ffn);
    r->kc = malloc((size_t)4 * c->n_layer * c->max_ctx * kvd); r->vc = malloc((size_t)4 * c->n_layer * c->max_ctx * kvd);
    r->sc = malloc(4 * c->max_ctx);
    return r;
}

void ref_forward(Ref *r, int token, int pos, float *logits) {
    const Qwen3W *w = r->w; const Qwen3Cfg *c = &w->c;
    const int hd = c->head_dim, kvd = c->n_kv * hd, grp = c->n_head / c->n_kv;
    ref_embed(w->embd, token, r->x);
    for (int l = 0; l < c->n_layer; l++) {
        const LayerW *L = &w->L[l];
        ref_rmsnorm(r->x, (const float *)L->attn_norm->data, r->h, c->dim, c->eps);
        ref_matvec(L->q, r->h, r->q, r->nt); ref_matvec(L->k, r->h, r->k, r->nt); ref_matvec(L->v, r->h, r->v, r->nt);
        for (int hh = 0; hh < c->n_head; hh++) {
            float *qh = r->q + hh * hd;
            ref_rmsnorm(qh, (const float *)L->q_norm->data, qh, hd, c->eps);
            ref_rope_neox(qh, hd, pos, c->rope_base);
        }
        for (int hh = 0; hh < c->n_kv; hh++) {
            float *kh = r->k + hh * hd;
            ref_rmsnorm(kh, (const float *)L->k_norm->data, kh, hd, c->eps);
            ref_rope_neox(kh, hd, pos, c->rope_base);
        }
        float *kc = r->kc + (size_t)l * c->max_ctx * kvd, *vc = r->vc + (size_t)l * c->max_ctx * kvd;
        memcpy(kc + (size_t)pos * kvd, r->k, 4 * kvd); memcpy(vc + (size_t)pos * kvd, r->v, 4 * kvd);
        const float scale = 1.0f / sqrtf((float)hd);
        for (int hh = 0; hh < c->n_head; hh++) {
            const float *qh = r->q + hh * hd; int kh = hh / grp;
            float mx = -INFINITY;
            for (int t = 0; t <= pos; t++) {
                const float *kt = kc + (size_t)t * kvd + kh * hd; double s = 0;
                for (int i = 0; i < hd; i++) s += (double)qh[i] * kt[i];
                r->sc[t] = (float)s * scale; if (r->sc[t] > mx) mx = r->sc[t];
            }
            double den = 0;
            for (int t = 0; t <= pos; t++) { r->sc[t] = expf(r->sc[t] - mx); den += r->sc[t]; }
            float *oh = r->att + hh * hd;
            for (int i = 0; i < hd; i++) oh[i] = 0;
            for (int t = 0; t <= pos; t++) {
                const float *vt = vc + (size_t)t * kvd + kh * hd; float p = (float)(r->sc[t] / den);
                for (int i = 0; i < hd; i++) oh[i] += p * vt[i];
            }
        }
        ref_matvec(L->o, r->att, r->o, r->nt);
        for (int i = 0; i < c->dim; i++) r->x[i] += r->o[i];
        ref_rmsnorm(r->x, (const float *)L->ffn_norm->data, r->h, c->dim, c->eps);
        ref_matvec(L->gate, r->h, r->g, r->nt); ref_matvec(L->up, r->h, r->u, r->nt);
        for (int i = 0; i < c->ffn; i++) r->g[i] = r->g[i] / (1.0f + expf(-r->g[i])) * r->u[i];
        ref_matvec(L->down, r->g, r->o, r->nt);
        for (int i = 0; i < c->dim; i++) r->x[i] += r->o[i];
    }
    ref_rmsnorm(r->x, (const float *)w->out_norm->data, r->h, c->dim, c->eps);
    ref_matvec(w->out, r->h, logits, r->nt);
}
