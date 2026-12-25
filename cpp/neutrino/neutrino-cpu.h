#include "neutrino.h"
#include <wasm_simd128.h>

// Neutrino 2, adapted from the CPU kernels in llama.cpp-b13494-neutrino.
// All packed matrices start with the signs and the small rotation matrix.
static void neu_rotate(const float * x, const float * sign, int k, float * y) {
    const int m = k == 3072 ? 3 : 9, h = k / m;
    const float * q = sign + k;
    for (int i = 0; i < k; ++i) y[i] = sign[i] * x[i];
    for (int s = 1; s < h; s *= 2) {
        for (int i = 0; i < k; i += 2 * s) {
            for (int j = i; j < i + s; ++j) {
                float a = y[j], b = y[j + s];
                y[j] = a + b;
                y[j + s] = a - b;
            }
        }
    }
    const float norm = 1.0f / sqrtf(h);
    for (int j = 0; j < h; ++j) {
        float col[9];
        for (int i = 0; i < m; ++i) col[i] = norm * y[i * h + j];
        for (int i = 0; i < m; ++i) {
            float sum = 0;
            for (int l = 0; l < m; ++l) sum += q[i * m + l] * col[l];
            y[i * h + j] = sum;
        }
    }
}

// Rows are interleaved in strips of 32. The NF table holds pairs of signed bytes.
static inline int neu_dot4(const uint32_t * p, const int8_t * x, v128_t values) {
    v128_t sum = wasm_i32x4_splat(0);
    for (int j = 0; j < 128; j += 16, p += 64) {
        v128_t codes = wasm_v128_load32_zero(p);
        codes = wasm_v128_load32_lane(p + 32, codes, 1);
        const v128_t high = wasm_u8x16_shr(codes, 4);
        const v128_t idx = wasm_i8x16_shuffle(codes, high, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        const v128_t w = wasm_i8x16_swizzle(values, wasm_v128_and(idx, wasm_i8x16_splat(15)));
        const v128_t q = wasm_v128_load(x + j);
        const v128_t a = wasm_i16x8_extmul_low_i8x16(w, q);
        const v128_t b = wasm_i16x8_extmul_high_i8x16(w, q);
        sum = wasm_i32x4_add(sum, wasm_i32x4_extadd_pairwise_i16x8(wasm_i16x8_add(a, b)));
    }
    return wasm_i32x4_extract_lane(sum, 0) + wasm_i32x4_extract_lane(sum, 1) + wasm_i32x4_extract_lane(sum, 2) +
           wasm_i32x4_extract_lane(sum, 3);
}

static float neu_nf(const uint32_t * table, const uint32_t * data, int k, int row, int bits, const int8_t * x,
                    const float * scales, const int8_t * values) {
    const int group = bits == 5 ? 64 : 128, stride = 16 + bits * group;
    const float norm = ((const float *)table)[1344 + bits - 3];
    table += bits == 3 ? 0 : bits == 4 ? 64 : 320;
    data += (row / 32) * (k / group) * stride;
    float sum = 0;
    for (int i = 0; i < k; i += group, data += stride) {
        const float scale = GGML_FP16_TO_FP32(((const ggml_fp16_t *)data)[row % 32]);
        int dot = 0;
        if (bits == 4 && values) {
            dot = neu_dot4(data + 16 + row % 32, x + i, wasm_v128_load(values));
        } else {
            for (int j = 0; j < group; j += 2) {
                const int pos = j * bits, shift = pos % 32;
                const uint32_t * p = data + 16 + (pos / 32) * 32 + row % 32;
                uint32_t v = *p >> shift;
                if (shift + 2 * bits > 32) v |= p[32] << (32 - shift);
                const uint32_t pair = table[v & ((1u << (2 * bits)) - 1)];
                dot += (int8_t)pair * x[i + j] + (int8_t)(pair >> 8) * x[i + j + 1];
            }
        }
        sum += dot * scale * scales[i / 128] * norm;
    }
    return sum;
}

// A trellis step selects four weights by a cyclic 16-bit window. JS expands the codebook once.
static inline __attribute__((always_inline)) v128_t neu_steps(const uint32_t * lut, const uint32_t * data,
                                                              uint32_t prev, const float * y, v128_t acc, int rate,
                                                              int lead, int count) {
#pragma clang loop unroll(full)
    for (int i = 0; i < count; ++i) {
        const int end = lead + (i + 1) * rate;
        const int word = (end - 1) / 32;
        const int shift = 32 * (word + 1) - end;
        uint32_t code = data[word * 32] >> shift;
        if (shift > 16) code |= (word ? data[(word - 1) * 32] : prev) << (32 - shift);
        v128_t w = wasm_v128_load32_zero(lut + (code & 65535));
        w = wasm_i32x4_extend_low_i16x8(wasm_i16x8_extend_low_i8x16(w));
        acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(w), wasm_v128_load(y + 4 * i)));
    }
    return acc;
}

static inline __attribute__((always_inline)) float neu_tile_dot(const uint32_t * lut, const uint32_t * data, int k,
                                                                int row, int rate, const float * y) {
    const int words = (144 * rate + 31) / 32;
    data += (row / 32) * (k / 576) * words * 32 + row % 32;
    v128_t acc = wasm_f32x4_splat(0);
    for (int j = 0; j < k; j += 576, data += words * 32) {
        // After the first 16 steps every 32 steps start on a word boundary.
        acc = neu_steps(lut, data, data[(words - 1) * 32], y + j, acc, rate, (rate % 2) * 16, 16);
        const uint32_t * p = data + ((rate + 1) / 2) * 32;
        for (int i = 64; i < 576; i += 128, p += rate * 32)
            acc = neu_steps(lut, p, p[-32], y + j + i, acc, rate, 0, 32);
    }
    return wasm_f32x4_extract_lane(acc, 0) + wasm_f32x4_extract_lane(acc, 1) + wasm_f32x4_extract_lane(acc, 2) +
           wasm_f32x4_extract_lane(acc, 3);
}

static float neu_tb(const uint32_t * lut, const uint32_t * data, int k, int row, int rate, const float * y) {
    switch (rate) {
    case 4:
        return neu_tile_dot(lut, data, k, row, 4, y);
    case 5:
        return neu_tile_dot(lut, data, k, row, 5, y);
    case 6:
        return neu_tile_dot(lut, data, k, row, 6, y);
    case 7:
        return neu_tile_dot(lut, data, k, row, 7, y);
    case 8:
        return neu_tile_dot(lut, data, k, row, 8, y);
    default:
        GGML_ASSERT(false);
        return 0;
    }
}

static float neu_corr(const ggml_fp16_t * a, const float * x, int n) {
    float sum = 0;
    for (int i = 0; i < n; ++i) sum += GGML_FP16_TO_FP32(a[i]) * x[i];
    return sum;
}

static void neu_forward(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (ggml_is_empty(dst)) return;
    const struct ggml_tensor *w = dst->src[0], *x = dst->src[1];
    const struct ggml_tensor * ids = dst->op == GGML_OP_MUL_MAT_ID ? dst->src[2] : NULL;
    const int k = w->ne[0], n = w->ne[1], type = w->type;
    const bool output = type == NEU_OUTPUT;
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && x->nb[0] == 4 && dst->ne[3] == 1);
    GGML_ASSERT(ggml_is_contiguous(w) &&
                (ids      ? type >= NEU_TB_MIN && (k == 1152 || k == 2304) && n == 2304 && w->ne[2] == 128
                 : output ? k == 2304 && n == 200058
                          : type < NEU_OUTPUT && (k == 2304 || k == 3072) && n >= 384 && n <= 3072 && n % 32 == 0));
    const uint32_t * base = w->data;
    const uint32_t * table = base + k + (k == 3072 ? 9 : 81);
    const uint32_t * data = table + 1347;
    // The output has 32768 NF4, 65536 NF3, 101696 trellis and 58 float rows.
    const uint32_t * pos = output ? data + 18 * (1024 * 528 + 2048 * 400) : NULL;
    const float * rest = output ? (const float *)(pos + n) : NULL;
    const uint32_t * lut = output ? (const uint32_t *)(rest + k * 58) : table;
    // Use a single SIMD lookup only if the pair table factors into two identical nibble tables.
    int8_t values[16];
    bool simple = !ids && type != NEU_NF5;
    if (simple) {
        for (int i = 0; i < 16; ++i) values[i] = (int8_t)table[64 + i];
        for (int i = 0; i < 256; ++i) {
            uint32_t pair = table[64 + i];
            if (values[i % 16] != (int8_t)pair || values[i / 16] != (int8_t)(pair >> 8)) simple = false;
        }
    }
    const int count = dst->ne[1] * dst->ne[2];
    const int chunks = (params->nth + count - 1) / count;
    for (int task = params->ith; task < count * chunks; task += params->nth) {
        const int slot = task / chunks % dst->ne[1], tok = task / chunks / dst->ne[1], part = task % chunks;
        const float * in = (const float *)((const char *)x->data + (slot % x->ne[1]) * x->nb[1] + tok * x->nb[2]);
        float * out = (float *)((char *)dst->data + slot * dst->nb[1] + tok * dst->nb[2]);
        float y[3072], scales[24], corr[32];
        int8_t quant[3072];
        neu_rotate(in, (const float *)base, k, y);
        const int first = n * part / chunks, last = n * (part + 1) / chunks;
        if (!ids) {
            for (int i = 0; i < k; i += 128) {
                float peak = 0;
                for (int j = i; j < i + 128; ++j) peak = fmaxf(peak, fabsf(y[j]));
                const float inv = peak > 0 ? 127.0f / peak : 0;
                scales[i / 128] = peak / 127.0f;
                for (int j = i; j < i + 128; ++j) quant[j] = (int8_t)nearbyintf(y[j] * inv);
            }
            const ggml_fp16_t * a = NULL;
            if (type == NEU_NF4_CORR) {
                GGML_ASSERT(n >= 2304);
                a = (const ggml_fp16_t *)(data + (k / 128) * (n / 32) * 528);
                for (int j = 0; j < 32; ++j) corr[j] = neu_corr(a + 32 * n + j * k, in, k);
            }
            for (int r = first; r < last; ++r) {
                if (output && r >= 98304 && r < 200000) continue;
                uint32_t d = output ? pos[r] : (uint32_t)r;
                GGML_ASSERT(d < (uint32_t)n);
                if (output && r >= 200000) {
                    float sum = 0;
                    for (int j = 0; j < k; ++j) sum += rest[(r - 200000) * k + j] * in[j];
                    out[d] = sum;
                } else if (output && r >= 32768) {
                    out[d] = neu_nf(table, data + 18 * 1024 * 528, k, r - 32768, 3, quant, scales, NULL);
                } else {
                    out[d] = neu_nf(table, data, k, r, type == NEU_NF5 ? 5 : 4, quant, scales, simple ? values : NULL);
                    if (a) out[d] += neu_corr(a + 32 * r, corr, 32);
                }
            }
        }
        if (ids || output) {
            int e = ids ? *(const int32_t *)((const char *)ids->data + slot * ids->nb[0] + tok * ids->nb[1]) : 0;
            GGML_ASSERT(e >= 0 && e < (output ? 1 : 128));
            const int rows = output ? 101696 : n, experts = output ? 1 : 128;
            const uint32_t * index = lut + 65536;
            const float * scale = (const float *)(index + 2 * experts);
            const uint32_t * tiles = (const uint32_t *)(scale + rows * experts);
            int rate = index[2 * e + 1];
            GGML_ASSERT(rate >= 4 && rate <= 8);
            size_t end = (tiles - base) + (size_t)index[2 * e] + rows * (k / 576) * ((144 * rate + 31) / 32);
            GGML_ASSERT(end <= ggml_nbytes(w) / 4);
            for (int r = first; r < last; ++r) {
                int row = r - (output ? 98304 : 0);
                if (row < 0 || row >= rows) continue;
                uint32_t d = output ? pos[r] : (uint32_t)r;
                GGML_ASSERT(d < (uint32_t)n);
                out[d] = scale[e * rows + row] * neu_tb(lut, tiles + index[2 * e], k, row, rate, y);
            }
        }
    }
}
