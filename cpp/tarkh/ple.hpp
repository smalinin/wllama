#pragma once

// The worker mounts a Blob of 128 TVQ2 shards. Keep file offsets outside wasm32.
extern "C" double js_file_size_impl(const char *);
extern "C" double js_file_read_sync_impl(const char *, double, double, double);

extern "C" int js_ple_read_impl(const char *, double, int, double);
bool wllama_fs_use_async();

struct tarkh_ple {
    static constexpr int rows = 1250028;
    static constexpr int stride = 36 + rows * 34;
    static constexpr const char * path = "qwen4.ple";

    static bool mounted() {
        return js_file_size_impl(path) == 128.0 * stride;
    }

    static void read(uint64_t offset, void * dst, size_t size) {
        if (js_file_read_sync_impl(path, offset, size, (uintptr_t)dst) != size) {
            throw std::runtime_error("Cannot read Qwen4 PLE");
        }
    }

    struct header {
        float unit;
        int8_t cb[32];
    } shards[128] = {};

    void gather(ggml_tensor * dst, const std::vector<int32_t> & ids) {
        std::vector<float> emb(ids.size()*128);
        GGML_ASSERT(ggml_nbytes(dst) == emb.size()*sizeof(float));
        struct packed_row {
            ggml_fp16_t scale;
            uint8_t strip[128];
        };
        static_assert(sizeof(packed_row) == 130);
        std::vector<packed_row> data(ids.size());
        std::vector<double> offsets(2*ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < 128*rows);
            const int shard = ids[i] / rows, r = ids[i] % rows;
            const uint64_t base = (uint64_t)shard * stride;
            auto & h = shards[shard];
            if (!h.unit) read(base, &h, sizeof(h));
            offsets[2*i] = base + 36 + r*2;
            offsets[2*i+1] = base + 36 + rows*2 + (r/4)*128;
        }
        if (wllama_fs_use_async()) {
            if (!js_ple_read_impl(path, (uintptr_t) offsets.data(), ids.size(), (uintptr_t) data.data())) {
                throw std::runtime_error("Cannot read Qwen4 PLE rows");
            }
        } else {
            for (size_t i = 0; i < ids.size(); ++i) {
                read(offsets[2*i], &data[i].scale, sizeof(data[i].scale));
                read(offsets[2*i+1], data[i].strip, sizeof(data[i].strip));
            }
        }
        for (size_t i = 0; i < ids.size(); ++i) {
            const auto & h = shards[ids[i] / rows];
            const int r = ids[i] % rows;
            const auto * strip = data[i].strip;
            const float s = h.unit * ggml_fp16_to_fp32(data[i].scale);
            for (int j = 0; j < 64; ++j) {
                const int b = strip[(j/32)*64 + (r%4)*16 + j%16];
                const int idx = (b >> (4*((j/16)%2))) & 15;
                emb[i*128 + 2*j] = s * h.cb[idx];
                emb[i*128 + 2*j + 1] = s * h.cb[idx+16];
            }
        }
        ggml_backend_tensor_set(dst, emb.data(), 0, emb.size()*sizeof(float));
    }
};
