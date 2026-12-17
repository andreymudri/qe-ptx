#include "quant.h"
#include "gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023, u;
    if (e == 0) {
        if (m == 0) u = s;
        else { // subnormal
            int k = -1; do { k++; m <<= 1; } while (!(m & 1024));
            u = s | ((uint32_t)(127 - 15 - k) << 23) | ((m & 1023) << 13);
        }
    } else if (e == 31) u = s | 0x7f800000 | (m << 13);
    else u = s | ((e + 127 - 15) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
}

uint16_t f32_to_fp16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000; int e = ((x >> 23) & 255) - 127 + 15; uint32_t m = x & 0x7fffff;
    if (e >= 31) return s | 0x7c00;
    if (e <= 0) {
        if (e < -10) return s;
        m |= 0x800000; int sh = 14 - e; uint32_t r = m >> sh; if ((m >> (sh - 1)) & 1) r++; return s | r;
    }
    uint32_t r = s | (e << 10) | (m >> 13);
    if ((m >> 12) & 1) r++; // round half up (fine for test data)
    return r;
}

static void scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

void dequant_q4k(const BlockQ4K *b, float *y) {
    const float d = fp16_to_f32(b->d), min = fp16_to_f32(b->dmin);
    const uint8_t *q = b->qs;
    int is = 0;
    for (int j = 0; j < QK_K; j += 64) {
        uint8_t sc, m;
        scale_min_k4(is + 0, b->scales, &sc, &m); const float d1 = d * sc, m1 = min * m;
        scale_min_k4(is + 1, b->scales, &sc, &m); const float d2 = d * sc, m2 = min * m;
        for (int l = 0; l < 32; l++) y[l] = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; l++) y[32 + l] = d2 * (q[l] >> 4) - m2;
        q += 32; is += 2; y += 64;
    }
}

void dequant_q6k(const BlockQ6K *b, float *y) {
    const float d = fp16_to_f32(b->d);
    const uint8_t *ql = b->ql, *qh = b->qh; const int8_t *sc = b->scales;
    for (int n = 0; n < QK_K; n += 128) {
        for (int l = 0; l < 32; l++) {
            int is = l / 16;
            const int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l + 0] = d * sc[is + 0] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
        }
        y += 128; ql += 64; qh += 32; sc += 8;
    }
}

void dequant_row(int type, const void *row, float *y, int n) {
    switch (type) {
    case GT_F32: memcpy(y, row, sizeof(float) * n); return;
    case GT_Q4_K: for (int i = 0; i < n / QK_K; i++) dequant_q4k((const BlockQ4K *)row + i, y + i * QK_K); return;
    case GT_Q6_K: for (int i = 0; i < n / QK_K; i++) dequant_q6k((const BlockQ6K *)row + i, y + i * QK_K); return;
    }
    fprintf(stderr, "dequant_row: type %d\n", type); exit(1);
}
