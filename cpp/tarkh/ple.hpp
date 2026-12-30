#pragma once

// The worker mounts a Blob of 128 uniform TVQ shards or raw GGUF rows. Keep file offsets outside wasm32.
extern "C" double js_file_size_impl(const char *);
extern "C" double js_file_read_sync_impl(const char *, double, double, double);

extern "C" int js_ple_read_impl(const char *, double, int, double, int);
bool wllama_fs_use_async();

struct tarkh_ple {
    static constexpr int rows = 1250028;
    static constexpr const char * path = "qwen4.ple";

    // src/tarkh.ts assembles each shard as unit, codebook, row scales, packed strips.
    static int header_size(int bits) {
        return 4 + (bits == 3 ? 128 : bits == 4 ? 16 : 32);
    }

    static int stride(int bits) {
        return header_size(bits) + rows * (2 + 16 * bits);
    }

    static int precision(double bytes) {
        for (int bits : {2, 3, 4}) {
            if (bytes == 128.0 * stride(bits)) return bits;
        }
        return 0;
    }

    // The GGUF loader checks the type and shape before mounting the data without its header.
    static ggml_type row_type(double bytes) {
        for (auto type : {GGML_TYPE_Q1_0, GGML_TYPE_PTQ1_0, GGML_TYPE_Q2_0}) {
            if (bytes == 128.0 * rows * ggml_row_size(type, 128)) return type;
        }
        return GGML_TYPE_COUNT;
    }

    static bool mounted() {
        const double bytes = js_file_size_impl(path);
        return precision(bytes) || row_type(bytes) != GGML_TYPE_COUNT;
    }

    static void read(uint64_t offset, void * dst, size_t size) {
        if (js_file_read_sync_impl(path, offset, size, (uintptr_t)dst) != size) {
            throw std::runtime_error("Cannot read Qwen4 PLE");
        }
    }

    struct header {
        float unit;
        int8_t cb[128];
    } shards[128] = {};

    void gather(ggml_tensor * dst, const std::vector<int32_t> & ids) {
        std::vector<float> emb(ids.size()*128);
        GGML_ASSERT(ggml_nbytes(dst) == emb.size()*sizeof(float));
        const double bytes = js_file_size_impl(path);
        const int bits = precision(bytes);
        const auto type = bits ? GGML_TYPE_COUNT : row_type(bytes);
        if (!bits && type == GGML_TYPE_COUNT) throw std::runtime_error("Invalid Qwen4 PLE size");
        const int row_size = bits ? 2 + bits * 64 : ggml_row_size(type, 128);
        const int strip_size = row_size - 2;
        std::vector<uint8_t> data(ids.size() * row_size);
        std::vector<double> offsets(2*ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < 128*rows);
            if (!bits) {
                offsets[2*i] = (uint64_t)ids[i] * row_size;
                offsets[2*i+1] = offsets[2*i] + 2;
                continue;
            }
            const int shard = ids[i] / rows, r = ids[i] % rows;
            const uint64_t base = (uint64_t)shard * stride(bits);
            auto & h = shards[shard];
            if (!h.unit) read(base, &h, header_size(bits));
            offsets[2*i] = base + header_size(bits) + r*2;
            offsets[2*i+1] = base + header_size(bits) + rows*2 + (r/4)*strip_size;
        }
        if (wllama_fs_use_async()) {
            if (!js_ple_read_impl(path, (uintptr_t) offsets.data(), ids.size(), (uintptr_t) data.data(), strip_size)) {
                throw std::runtime_error("Cannot read Qwen4 PLE rows");
            }
        } else {
            for (size_t i = 0; i < ids.size(); ++i) {
                auto * row = data.data() + i * row_size;
                if (!bits) {
                    read(offsets[2*i], row, row_size);
                    continue;
                }
                read(offsets[2*i], row, 2);
                read(offsets[2*i+1], row + 2, strip_size);
            }
        }
        if (!bits) {
            ggml_get_type_traits(type)->to_float(data.data(), emb.data(), emb.size());
            return ggml_backend_tensor_set(dst, emb.data(), 0, emb.size()*sizeof(float));
        }
        for (size_t i = 0; i < ids.size(); ++i) {
            const auto & h = shards[ids[i] / rows];
            const int r = ids[i] % rows;
            const auto * row = data.data() + i * row_size;
            ggml_fp16_t scale;
            memcpy(&scale, row, sizeof(scale));
            const float s = h.unit * ggml_fp16_to_fp32(scale);
            const int step = bits == 3 ? 24 : 16;
            const auto * strip = row + 2 + (r%4)*step;
            auto * out = emb.data() + i*128;
            // TVQ4 uses scalar codes. TVQ2 and TVQ3 use pairs in two codebook planes.
            for (int j = 0; j < (bits == 4 ? 128 : 64); ++j) {
                const auto * p = strip + (j/32)*4*step;
                int idx = (p[j%16] >> (4*((j/16)%2))) & 15;
                if (bits == 4) {
                    out[j] = s * h.cb[idx];
                } else {
                    if (bits == 3) idx |= ((p[16+j%8] >> (2*((j/8)%4))) & 3) << 4;
                    out[2*j] = s * h.cb[idx];
                    out[2*j+1] = s * h.cb[idx + (bits == 3 ? 64 : 16)];
                }
            }
        }
        ggml_backend_tensor_set(dst, emb.data(), 0, emb.size()*sizeof(float));
    }
};
