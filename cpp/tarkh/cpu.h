#include "tvq.h"
#include <wasm_simd128.h>

// Transform each input once per thread and matrix. TVQ pairs use planar 16-byte lanes.
static float tvq_input(const float * x, const uint16_t * perm, const uint8_t * signs, int k, bool pairs, int8_t * q) {
    float a[8192];
    float peak = 1e-8f;
    for (int i = 0; i < k; ++i) {
        GGML_ASSERT(perm[i] < k);
        a[i] = (signs[i / 8] >> (i % 8)) & 1 ? -x[perm[i]] : x[perm[i]];
    }
    for (int h = 1; h < 256; h *= 2) {
        for (int b = 0; b < k; b += h * 2) {
            for (int i = b; i < b + h; ++i) {
                float u = a[i], v = a[i + h];
                a[i] = u + v;
                a[i + h] = u - v;
            }
        }
    }
    for (int i = 0; i < k; ++i)
        peak = fmaxf(peak, fabsf(a[i]) * 0.0625f);
    const float inv = 127.0f / peak;
    for (int i = 0; i < k; ++i) {
        int j = pairs ? (i & ~31) + (i % 32) / 2 + 16 * (i % 2) : i;
        q[j] = (int8_t)nearbyintf((a[i] * 0.0625f) * inv);
    }
    return peak / 127.0f;
}

static inline v128_t tvq_lookup(const uint8_t * table, int n, v128_t idx) {
    v128_t r = wasm_i8x16_swizzle(wasm_v128_load(table), idx);
    for (int i = 16; i < n; i += 16) {
        v128_t off = wasm_i8x16_sub(idx, wasm_i8x16_splat(i));
        r = wasm_v128_or(r, wasm_i8x16_swizzle(wasm_v128_load(table + i), off));
    }
    return r;
}

static inline v128_t tvq_dot16(v128_t acc, v128_t w, const int8_t * q) {
    v128_t x = wasm_v128_load(q);
    v128_t a = wasm_i16x8_extmul_low_i8x16(w, x);
    v128_t b = wasm_i16x8_extmul_high_i8x16(w, x);
    return wasm_i32x4_add(acc, wasm_i32x4_extadd_pairwise_i16x8(wasm_i16x8_add(a, b)));
}

static inline int tvq_row(const uint8_t * p, const uint8_t * table, const int8_t * q, int k, int type) {
    int width = type == WLLAMA_TVQ4 ? 32 : 64;
    int bytes = tvq_step(type);
    int n = tvq_codebook_bytes(type) / 2;
    v128_t sum = wasm_i32x4_splat(0);
    for (int j = 0; j < k; j += width, p += bytes * 4) {
        if (type == WLLAMA_TVQ15) {
            const v128_t lo = wasm_v128_load64_splat(p);
            const v128_t bits = wasm_i8x16_make(1,2,4,8,16,32,64,-128,1,2,4,8,16,32,64,-128);
            for (int h = 0; h < 2; ++h) {
                v128_t pair = wasm_u8x16_shr(lo, 4*h);
                pair = wasm_i64x2_shuffle(pair, wasm_u8x16_shr(pair, 2), 0, 3);
                v128_t hi = wasm_i64x2_make((uint64_t)p[8+2*h] * 0x0101010101010101ULL,
                                            (uint64_t)p[9+2*h] * 0x0101010101010101ULL);
                v128_t mask = wasm_i8x16_eq(wasm_v128_and(hi, bits), bits);
                v128_t idx = wasm_v128_or(wasm_v128_and(pair, wasm_i8x16_splat(3)), wasm_v128_and(mask, wasm_i8x16_splat(4)));
                sum = tvq_dot16(sum, tvq_lookup(table, 8, idx), q + j + 32*h);
                sum = tvq_dot16(sum, tvq_lookup(table+8, 8, idx), q + j + 32*h + 16);
            }
            continue;
        }
        const v128_t packed = wasm_v128_load(p);
        v128_t idx[2] = {wasm_v128_and(packed, wasm_i8x16_splat(15)), wasm_u8x16_shr(packed, 4)};
        if (type == WLLAMA_TVQ25) {
            const v128_t bits = wasm_i8x16_make(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
            for (int h = 0; h < 2; ++h) {
                v128_t high = wasm_i64x2_make((uint64_t)p[16 + 2 * h] * 0x0101010101010101ULL,
                                              (uint64_t)p[17 + 2 * h] * 0x0101010101010101ULL);
                v128_t mask = wasm_i8x16_eq(wasm_v128_and(high, bits), bits);
                idx[h] = wasm_v128_or(idx[h], wasm_v128_and(mask, wasm_i8x16_splat(16)));
            }
        } else if (type == WLLAMA_TVQ3) {
            v128_t high = wasm_v128_load64_splat(p + 16);
            high = wasm_i64x2_shuffle(high, wasm_u8x16_shr(high, 2), 0, 3);
            idx[0] = wasm_v128_or(idx[0], wasm_i8x16_shl(wasm_v128_and(high, wasm_i8x16_splat(3)), 4));
            idx[1] = wasm_v128_or(idx[1], wasm_v128_and(high, wasm_i8x16_splat(48)));
        }
        for (int h = 0; h < 2; ++h) {
            if (type == WLLAMA_TVQ4) {
                sum = tvq_dot16(sum, tvq_lookup(table, 16, idx[h]), q + j + 16 * h);
            } else {
                sum = tvq_dot16(sum, tvq_lookup(table, n, idx[h]), q + j + 32 * h);
                sum = tvq_dot16(sum, tvq_lookup(table + n, n, idx[h]), q + j + 32 * h + 16);
            }
        }
    }
    return wasm_i32x4_extract_lane(sum, 0) + wasm_i32x4_extract_lane(sum, 1) + wasm_i32x4_extract_lane(sum, 2) +
           wasm_i32x4_extract_lane(sum, 3);
}

static void tvq_forward(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor *w = dst->src[0], *x = dst->src[1];
    const struct ggml_tensor * ids = dst->op == GGML_OP_MUL_MAT_ID ? dst->src[2] : NULL;
    const int k = w->ne[0], n = w->ne[1];
    const bool mixed = tvq_mixed(w->type);
    GGML_ASSERT(!mixed || (ids && w->ne[2] == (w->type == WLLAMA_TVQ_MIX128 ? 256 : 160)));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && k <= 8192 && k % 256 == 0);
    GGML_ASSERT(n % 4 == 0 && ggml_is_contiguous(w) && dst->ne[3] == 1 && x->nb[0] == 4);
    int8_t q[8192];
    int count = dst->ne[1] * dst->ne[2];
    // Split long output projections across threads and small MoE projections across slots.
    int chunks = count >= params->nth ? 1 : (params->nth + count - 1) / count;
    for (int task = params->ith; task < count * chunks; task += params->nth) {
        int slot = task / chunks % dst->ne[1], tok = task / chunks / dst->ne[1];
        int e = ids ? *(const int32_t *)((const char *)ids->data + slot * ids->nb[0] + tok * ids->nb[1]) : 0;
        GGML_ASSERT(e >= 0 && e < w->ne[2]);
        int type = w->type;
        size_t offset = e * w->nb[2];
        if (mixed) {
            static const int codes[] = {WLLAMA_TVQ25, WLLAMA_TVQ4, WLLAMA_TVQ15, WLLAMA_TVQ2};
            const uint32_t entry = ((const uint32_t *)w->data)[e];
            type = codes[entry & 3u];
            offset = entry & ~3u;
            GGML_ASSERT(offset % 4 == 0 && offset >= w->ne[2] * sizeof(uint32_t));
        }
        const int cb = tvq_codebook_bytes(type);
        const int step = tvq_step(type);
        const size_t strip = k / (type == WLLAMA_TVQ4 ? 32 : 64) * step * 4;
        const size_t bytes = 4 + cb + 2 * k + k / 8 + 2 * n + strip * (n / 4);
        GGML_ASSERT(mixed ? (offset <= w->nb[3] && bytes <= w->nb[3] - offset) : bytes <= w->nb[2]);
        const uint8_t * base = (const uint8_t *)w->data + offset;
        const uint8_t * table = base + 4;
        const uint16_t * perm = (const uint16_t *)(table + cb);
        const uint8_t * signs = (const uint8_t *)(perm + k);
        const ggml_fp16_t * scales = (const ggml_fp16_t *)(signs + k / 8);
        const uint8_t * packed = (const uint8_t *)(scales + n);
        const float * in = (const float *)((const char *)x->data + (slot % x->ne[1]) * x->nb[1] + tok * x->nb[2]);
        float * out = (float *)((char *)dst->data + slot * dst->nb[1] + tok * dst->nb[2]);
        float scale = tvq_input(in, perm, signs, k, type != WLLAMA_TVQ4, q) * *(const float *)base;
        int part = task % chunks;
        for (int r = n * part / chunks; r < n * (part + 1) / chunks; ++r) {
            const uint8_t * p = packed + (r / 4) * strip + (r % 4) * step;
            int dot = tvq_row(p, table, q, k, type);
            out[r] = (float)dot * scale * GGML_FP16_TO_FP32(scales[r]);
        }
    }
}
