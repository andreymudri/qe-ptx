// ggml K-quant block formats used by the Q4_K_M model, and exact CPU dequantization.
#pragma once
#include <stdint.h>

#define QK_K 256

typedef struct {
    uint16_t d;          // fp16 super-block scale for the 6-bit scales
    uint16_t dmin;       // fp16 super-block scale for the 6-bit mins
    uint8_t scales[12];  // 8 (scale, min) pairs, 6 bits each
    uint8_t qs[128];     // 256 x 4-bit quants
} BlockQ4K;              // 144 bytes

typedef struct {
    uint8_t ql[128];     // low 4 bits
    uint8_t qh[64];      // high 2 bits
    int8_t scales[16];   // 8-bit sub-block scales
    uint16_t d;          // fp16 super-block scale
} BlockQ6K;              // 210 bytes

_Static_assert(sizeof(BlockQ4K) == 144, "q4k size");
_Static_assert(sizeof(BlockQ6K) == 210, "q6k size");

float fp16_to_f32(uint16_t h);
uint16_t f32_to_fp16(float f);
void dequant_q4k(const BlockQ4K *b, float *y);   // 256 floats
void dequant_q6k(const BlockQ6K *b, float *y);   // 256 floats
// dequantize one row of n elements of the given ggml type
void dequant_row(int type, const void *row, float *y, int n);
