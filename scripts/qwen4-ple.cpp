// CPU encoder for convert-qwen4-ple.py. One output strip spans four rows.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

namespace {
constexpr int width = 128;
using Row = std::array<float, width>;

bool unpack(const uint16_t *src, Row &x) {
    for (int j = 0; j < width; ++j) {
        uint32_t bits = uint32_t(src[j]) << 16;
        std::memcpy(&x[j], &bits, sizeof(bits));
        if (!std::isfinite(x[j]))
            return false;
    }
    return true;
}

float rms(const Row &x) { return std::sqrt(std::inner_product(x.begin(), x.end(), x.begin(), 0.0) / width); }

// Learn an int8 codebook on RMS-normalized rows. The lookup grid only accelerates encoding.
template <int D, int K> struct Encoder {
    using Point = std::array<float, D>;
    std::array<Point, K> cb;
    static constexpr int grid = D == 1 ? 4096 : 512;
    static constexpr float step = 10.0f / grid;
    uint8_t lut[D == 1 ? grid : grid * grid];

    int nearest(const Point &x) const {
        float best = INFINITY;
        int idx = 0;
        for (int i = 0; i < K; i++) {
            float dist = 0;
            for (int j = 0; j < D; j++) {
                float d = x[j] - cb[i][j];
                dist += d * d;
            }
            if (dist < best) {
                best = dist;
                idx = i;
            }
        }
        return idx;
    }

    float train(const uint16_t *src, int rows, int8_t *codes) {
        std::vector<Point> samples;
        for (int r = 0; r < rows; r++) {
            Row x;
            if (!unpack(src + r * width, x))
                return 0;
            float s = rms(x);
            if (!s)
                continue;
            for (int i = 0; i < width; i += D) {
                Point p;
                for (int j = 0; j < D; j++)
                    p[j] = x[i + j] / s;
                samples.push_back(p);
            }
        }
        if (samples.size() < K)
            return 0;
        for (int k = 0; k < K; k++)
            cb[k] = samples[(k * 7919 + 149) % samples.size()];
        for (int it = 0; it < 32; it++) {
            std::array<Point, K> sum{};
            int count[K] = {};
            for (const auto &x : samples) {
                int k = nearest(x);
                count[k]++;
                for (int j = 0; j < D; j++)
                    sum[k][j] += x[j];
            }
            for (int k = 0; k < K; k++)
                if (count[k])
                    for (int j = 0; j < D; j++)
                        cb[k][j] = sum[k][j] / count[k];
        }
        float unit = 0;
        for (auto &p : cb)
            for (float z : p)
                unit = std::max(unit, std::abs(z) / 127.f);
        if (!unit)
            return 0;
        for (int k = 0; k < K; k++)
            for (int j = 0; j < D; j++) {
                codes[j * K + k] = std::round(cb[k][j] / unit);
                cb[k][j] = codes[j * K + k] * unit;
            }
        for (int i = 0; i < int(sizeof(lut)); i++) {
            Point p;
            p[0] = (i % grid + 0.5f) * step - 5;
            if constexpr (D == 2)
                p[1] = (i / grid + 0.5f) * step - 5;
            lut[i] = nearest(p);
        }
        return unit;
    }

    static int bin(float x) { return std::clamp(int(x + grid / 2), 0, grid - 1); }

    bool encode(const Row &x, float scale, _Float16 &out, uint8_t *strip, int lane) const {
        uint8_t ids[width / D] = {};
        // Alternate nearest codes with the least-squares row scale.
        for (int it = 0; it < 5 && scale > 0; it++) {
            float inv = 1 / (scale * step);
            if (!std::isfinite(inv))
                return false;
            float dot = 0, norm = 0;
            for (int i = 0; i < width; i += D) {
                int b = bin(x[i] * inv);
                if constexpr (D == 2)
                    b += grid * bin(x[i + 1] * inv);
                int k = ids[i / D] = lut[b];
                for (int j = 0; j < D; j++) {
                    float y = cb[k][j];
                    dot += x[i + j] * y;
                    norm += y * y;
                }
            }
            if (!norm)
                return false;
            float next = dot / norm;
            if (next == scale)
                break;
            scale = next;
        }
        out = static_cast<_Float16>(scale);
        if (!std::isfinite(float(out)))
            return false;
        if constexpr (D == 2) {
            for (int i = 0; i < 64; i += 32) {
                auto *p = strip + (i / 32) * 96 + lane * 24;
                for (int j = 0; j < 16; j++)
                    p[j] = (ids[i + j] & 15) | (ids[i + j + 16] << 4);
                for (int j = 0; j < 8; j++) {
                    auto *q = ids + i + j;
                    p[16 + j] = (q[0] >> 4) | ((q[8] >> 4) << 2) | ((q[16] >> 4) << 4) | ((q[24] >> 4) << 6);
                }
            }
        } else {
            for (int i = 0; i < 128; i += 32) {
                auto *p = strip + (i / 32) * 64 + lane * 16;
                for (int j = 0; j < 16; j++)
                    p[j] = ids[i + j] | (ids[i + j + 16] << 4);
            }
        }
        return true;
    }
};
Encoder<2, 64> q3;
Encoder<1, 16> q4;
} // namespace

extern "C" float train(int bits, const uint16_t *src, int rows, int8_t *codes) {
    return bits == 3 ? q3.train(src, rows, codes) : q4.train(src, rows, codes);
}

extern "C" int encode(const uint16_t *src, int rows, uint8_t *p3, _Float16 *s3, uint8_t *p4, _Float16 *s4) {
    int bad = 0;
#pragma omp parallel for reduction(+ : bad) schedule(static)
    for (int i = 0; i < rows; i++) {
        Row x;
        if (!unpack(src + size_t(i) * width, x)) {
            bad++;
            continue;
        }
        float s = rms(x);
        if (p3 && !q3.encode(x, s, s3[i], p3 + (i / 4) * 192, i % 4))
            bad++;
        if (p4 && !q4.encode(x, s, s4[i], p4 + (i / 4) * 256, i % 4))
            bad++;
    }
    return bad;
}
