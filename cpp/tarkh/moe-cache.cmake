# The WASM glue passes the budget in MiB. Only individual bank offsets use size_t.
tvq_replace([=[#include "llama-moe-cache.h"]=] [=[#include "llama-moe-cache.h"
#include "moe-cache.hpp"]=])
tvq_replace("size_t host_bytes = 0;" "uint64_t host_bytes = 0;")
tvq_replace("size_t buf_size = 0;" "uint64_t buf_size = 0;")
tvq_replace("const size_t margin = 4ull*1024*1024*1024;" "const uint64_t margin = 4ull*1024*1024*1024;")
tvq_replace("size_t bytes  = 0;" "uint64_t bytes  = 0;")
# The MTP context shares the model but only reads the prediction layers.
tvq_replace([=[bool llama_moe_cache::required(const llama_model & model) {
    for (const auto & layer : model.layers) {]=] [=[bool llama_moe_cache::required(const llama_model & model) {
    return wllama_moe::required_from(model, 0);
}

bool wllama_moe::required_from(const llama_model & model, uint32_t first) {
    for (size_t il = first; il < model.layers.size(); ++il) {
        const auto & layer = model.layers[il];]=])
# For a large ubatch any expert can be selected. Reserve a layer per layout
# before sharing the remaining space among the other layers of each layout.
set(needle "        std::vector<size_t> n_tensors(devices.size(), 0);")
tvq_replace("${needle}" [=[        const uint64_t cache_bytes = uint64_t(size)*1024*1024;
        uint64_t minimum = 0;
        uint64_t extra = 0;
        bool wide = wllama_moe::in_ram && wllama_moe::max_batch > 32 && n_expert_used == 8 && n_zero == 0;
        for (const group & g : groups) {
            const int64_t n = g.ref[0]->ne[2];
            wide = wide && !g.host && n == 256 && g.id == groups.front().id;
            minimum += alloc_size(g, n);
            extra += g.host_bytes - g.host_bytes/g.layers.size();
        }
        wide = wide && minimum <= cache_bytes;
        if (!wide) {
            wllama_moe::max_batch = std::min(wllama_moe::max_batch, 32u);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);]=])
tvq_replace("const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);" [=[uint64_t budget = uint64_t(double(cache_bytes)*d.split/split_sum*g.host_bytes/d.host_bytes);
            if (wide) {
                budget = alloc_size(g, n_expert);
                if (extra) {
                    const uint64_t weight = g.host_bytes - g.host_bytes/g.layers.size();
                    budget += uint64_t(double(cache_bytes - minimum)*weight/extra);
                }
            }]=])
tvq_replace("n_tokens > max_batch || std::min(n_tokens*n_expert_used"
            "n_tokens > (host ? max_batch : wllama_moe::max_batch) || std::min(n_tokens*n_expert_used")
# A multi-buffer sum wraps on wasm32. Keep the aligned bank sizes accumulated above.
tvq_replace("            d.buf_size = ggml_backend_buffer_get_size(d.buf.get());" "")
tvq_replace("            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip)" "            uint64_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip)")
tvq_replace("GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment)"
    "GGML_PAD(uint64_t(g.ref[ip]->nb[2])*(n_slots + n_zero + 1), uint64_t(alignment))")
# Split large groups before any bank grows past the device buffer limit.
tvq_replace("g.id == id && llama_moe_cache_same_layout(g.ref, experts)" [=[g.id == id &&
                std::all_of(experts.begin(), experts.end(), [&](const ggml_tensor * t) {
                    const uint64_t slots = (g.layers.size() + 1)*t->ne[2] + 1;
                    return slots*t->nb[2] <= ggml_backend_buft_get_max_size(devices[id].buft);
                }) && llama_moe_cache_same_layout(g.ref, experts)]=])
set(needle "            g.lru.init(model.layers.size(), n_expert, g.n_slots);")
tvq_replace("${needle}" [=[            if (!g.host && g.n_slots < n_expert) {
                wllama_moe::max_batch = std::min(wllama_moe::max_batch, uint32_t(g.n_slots/n_expert_used));
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);]=])

# WebGPU get_tensor already waits for the readback on the same queue.
tvq_replace([=[        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);]=] [=[        if (!g.host && std::strcmp(ggml_backend_dev_name(ggml_backend_get_device(backend)), "WebGPU") == 0) {
            ggml_backend_tensor_get(sel, ids.data(), 0, ggml_nbytes(sel));
        } else {
            ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
            ggml_backend_synchronize(backend);
        }]=])
# Gather non-adjacent RAM experts into a single upload for consecutive GPU slots.
tvq_replace("        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together" [=[        const bool gather = !g.host && wllama_moe::in_ram;
        if (gather) {
            std::sort(fills.begin(), fills.end(), [](const auto & a, const auto & b) { return a.slot < b.slot; });
        }]=])
set(needle "            const bool use_reader    = reader && !pins.has(w);")
tvq_replace("${needle}" [=[            const bool use_reader    = reader && !pins.has(w);
            const size_t limit = 4*1024*1024;
            if (gather && expert_size <= limit && std::all_of(l.scales[ip].begin(), l.scales[ip].end(), [](const auto & s) { return s.empty(); })) {
                for (size_t i = 0; i < fills.size();) {
                    size_t n = 1;
                    while (i+n < fills.size() && n < limit/expert_size && fills[i+n].slot == fills[i].slot + int32_t(n)) ++n;
                    staging.resize(n*expert_size);
                    for (size_t j = 0; j < n; ++j) {
                        ggml_backend_tensor_get(w, staging.data() + j*expert_size, fills[i+j].expert*expert_size, expert_size);
                    }
                    ggml_backend_tensor_set(bank, staging.data(), fills[i].slot*expert_size, n*expert_size);
                    bytes += n*expert_size;
                    i += n;
                }
                continue;
            }]=])
tvq_replace("        st.hits   += n_hit;" [=[        if (!g.host) {
            wllama_moe::totals.hits += n_hit;
            wllama_moe::totals.misses += fills.size();
            wllama_moe::totals.bytes += bytes;
        }
        st.hits   += n_hit;]=])
