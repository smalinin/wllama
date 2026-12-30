#pragma once

// Keep the GGUF rows quantized in worker RAM. Only one chunk needs a wasm32 address.
extern "C" int js_gemma4_ple_store(double model, int chunk, double src, double size);
extern "C" int js_gemma4_ple_read(double model, int chunk, double offset, double dst, double size);

namespace gemma4_ple {
constexpr int64_t rows_per_chunk = 1024;

static bool load(const llama_model & model, llama_model_loader & loader, const char * name) {
    const auto * w = loader.get_weight(name);
    if (!w || w->tensor->type != GGML_TYPE_Q8_0 || loader.no_alloc || loader.use_mmap) {
        return false;
    }
    const int64_t width = int64_t(model.hparams.n_embd_per_layer) * model.hparams.n_layer();
    loader.check_tensor_dims(name, {width, model.vocab.n_tokens()}, true, false);
    const size_t stride = ggml_row_size(GGML_TYPE_Q8_0, width);
    const int64_t rows = w->tensor->ne[1];
    if (rows <= 0 || uint64_t(stride) * rows != ggml_nbytes(w->tensor)) {
        throw std::runtime_error("Invalid Gemma4 PLE size");
    }
    std::vector<uint8_t> buf(stride * std::min(rows, rows_per_chunk));
    for (int64_t i = 0; i < rows; i += rows_per_chunk) {
        const size_t bytes = stride * std::min(rows - i, rows_per_chunk);
        const auto * data = loader.load_data_range(*w, i * stride, bytes, buf.data());
        if (!js_gemma4_ple_store((uintptr_t)&model, i / rows_per_chunk, (uintptr_t)data, bytes)) {
            throw std::runtime_error("Cannot store Gemma4 PLE in worker RAM");
        }
    }
    LLAMA_LOG_INFO("%s: Gemma4 Q8_0 PLE in worker RAM = %.2f MiB\n", __func__, ggml_nbytes(w->tensor) / 1048576.0);
    return true;
}

static void gather(const llama_model & model, const llama_ubatch & batch, ggml_tensor * dst) {
    const size_t width = dst->ne[0];
    const size_t stride = ggml_row_size(GGML_TYPE_Q8_0, width);
    const auto dequantize = ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float;
    std::vector<uint8_t> packed(stride);
    std::vector<float> staging;
    float * out;
    if (ggml_backend_buffer_is_host(dst->buffer)) {
        out = static_cast<float *>(dst->data);
    } else {
        staging.resize(ggml_nelements(dst));
        out = staging.data();
    }
    for (int64_t i = 0; i < dst->ne[1]; ++i) {
        // Image embeddings use the same padding row as upstream Gemma4.
        const llama_token id = batch.token ? batch.token[i] : 0;
        if (uint32_t(id) >= model.vocab.n_tokens() ||
            !js_gemma4_ple_read((uintptr_t)&model, id / rows_per_chunk, (id % rows_per_chunk) * stride,
                                 (uintptr_t)packed.data(), stride)) {
            throw std::runtime_error("Invalid Gemma4 PLE row");
        }
        dequantize(packed.data(), out + i * width, width);
    }
    if (!staging.empty()) {
        ggml_backend_tensor_set(dst, out, 0, ggml_nbytes(dst));
    }
}
} // namespace gemma4_ple
