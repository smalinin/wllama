#pragma once

#include "llama-memory-hybrid-iswa.h"

// Inkling expands relative positions into one float per head, KV cell and query.
// Bound a single dense tensor before ggml computes its size in wasm32.
static uint32_t inkling_ubatch(const llama_model & model, const llama_cparams & params,
                               const llama_memory_i * memory = nullptr, uint32_t incoming = 0) {
    const uint32_t requested = params.n_ubatch;
    if ((model.arch != LLM_ARCH_INKLING2 && model.arch != LLM_ARCH_INKLING2_LOOP) ||
        !params.causal_attn || incoming == 1) return requested;

    uint32_t heads = 1;
    for (uint32_t i = 0; i < model.hparams.n_layer(); ++i) {
        heads = std::max(heads, model.hparams.n_head(i));
    }

    // The reserve graph uses the full cache. During decode, use the actual cell
    // range, including holes and the allocator's search head and padding.
    uint64_t cells = params.n_ctx_seq;
    if (const auto * hybrid = dynamic_cast<const llama_memory_hybrid_iswa *>(memory)) {
        const auto * attn = hybrid->get_mem_attn();
        cells = 0;
        for (const auto * kv : {attn->get_base(), attn->get_swa()}) {
            uint32_t used = 0;
            for (uint32_t s = 0; s < kv->get_n_stream(); ++s) {
                used = std::max(used, kv->get_cells(s).used_max_p1());
            }
            // find_slot resets a head more than two batches past the used cells.
            const uint64_t end = uint64_t(used) + incoming + 2ull*std::min(requested, incoming);
            cells = std::max(cells, std::min<uint64_t>(kv->get_size(), GGML_PAD(end, 256)));
        }
    }

    constexpr uint64_t budget = 384ull * 1024 * 1024;
    const uint64_t per_query = cells * heads * sizeof(float);
    const uint32_t minimum = std::max(params.n_seq_max, params.n_rs_seq + 1);
    uint32_t limit = requested;
    while (limit > minimum && per_query * limit > budget) {
        limit = std::max(minimum, limit / 2);
    }
    return limit;
}
