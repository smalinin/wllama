# Patch the build copies only. Keep the llama.cpp submodule clean.
function(tvq_replace needle replacement)
    string(FIND "${source}" "${needle}" pos)
    if(pos EQUAL -1)
        message(FATAL_ERROR "Packed model integration needs updating in ${file}: ${needle}")
    endif()
    string(REPLACE "${needle}" "${replacement}" source "${source}")
    set(source "${source}" PARENT_SCOPE)
endfunction()

# Individual buffers fit in wasm32. The total across shards or devices can exceed 4 GiB.
foreach(header llama-model-loader.h llama-model.h)
    set(file "${WLLAMA_LLAMA_DIR}/src/${header}")
    file(READ "${file}" source)
    if(header STREQUAL "llama-model-loader.h")
        tvq_replace("size_t   n_bytes" "uint64_t n_bytes")
        tvq_replace("size_t size_done" "uint64_t size_done")
        tvq_replace("size_t size_data" "uint64_t size_data")
    else()
        tvq_replace("size_t size() const; // file size" "uint64_t size() const; // file size")
    endif()
    file(CONFIGURE OUTPUT "${file}" CONTENT "${source}" @ONLY)
endforeach()

function(tvq_source target path)
    if(target STREQUAL "wllama")
        set(file "${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/${path}")
    else()
        set(file "${WLLAMA_LLAMA_DIR}/${path}")
    endif()
    get_filename_component(dir "${file}" DIRECTORY)
    get_filename_component(name "${file}" NAME)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${file}")
    file(READ "${file}" source)
    if(name STREQUAL "ggml-alloc.c")
        # Qwen4 fills the growing pool mask even when short attention skips its consumer.
        # Check standalone inputs too, or the mask can overwrite the next input (the DFlash replay count).
        set(needle [=[    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];

        if (!ggml_gallocr_node_needs_realloc]=])
        tvq_replace("${needle}" "    for (int i = 0; i < graph->n_leafs; i++) {
        if (!ggml_gallocr_node_needs_realloc(galloc, graph->leafs[i], &galloc->leaf_allocs[i].leaf)) {
            return true;
        }
    }

${needle}")
    elseif(name STREQUAL "ggml.c")
        set(needle "static const struct ggml_type_traits type_traits[GGML_TYPE_COUNT] = {")
        tvq_replace("${needle}" "#include \"tvq.h\"
#include \"neutrino.h\"
${needle}
    [NEU_NF4] = { .type_name = \"nf4\", .blck_size = 128, .type_size = 72, .is_quantized = true },
    [NEU_NF4_CORR] = { .type_name = \"nf4_corr\", .blck_size = 128, .type_size = 76, .is_quantized = true },
    [NEU_NF5] = { .type_name = \"nf5\", .blck_size = 128, .type_size = 88, .is_quantized = true },
    [NEU_OUTPUT] = { .type_name = \"nf_output\", .blck_size = 128, .type_size = 48, .is_quantized = true },
    [NEU_TB_MIN + 0] = { .type_name = \"tb18\", .blck_size = 128, .type_size = 18, .is_quantized = true },
    [NEU_TB_MIN + 1] = { .type_name = \"tb20\", .blck_size = 128, .type_size = 20, .is_quantized = true },
    [NEU_TB_MIN + 2] = { .type_name = \"tb22\", .blck_size = 128, .type_size = 22, .is_quantized = true },
    [NEU_TB_MIN + 3] = { .type_name = \"tb24\", .blck_size = 128, .type_size = 24, .is_quantized = true },
    [NEU_TB_MIN + 4] = { .type_name = \"tb26\", .blck_size = 128, .type_size = 26, .is_quantized = true },
    [NEU_TB_MIN + 5] = { .type_name = \"tb28\", .blck_size = 128, .type_size = 28, .is_quantized = true },
    [WLLAMA_TVQ2]  = { .type_name = \"tvq2\",   .blck_size = 256, .type_size = 68,  .is_quantized = true },
    [WLLAMA_TVQ25] = { .type_name = \"tvq2p5\", .blck_size = 256, .type_size = 84,  .is_quantized = true },
    [WLLAMA_TVQ3]  = { .type_name = \"tvq3\",   .blck_size = 256, .type_size = 100, .is_quantized = true },
    [WLLAMA_TVQ_MIX128] = { .type_name = \"tvq_mix128\", .blck_size = 256, .type_size = 60, .is_quantized = true },
    [WLLAMA_TVQ_MIX56] = { .type_name = \"tvq_mix56\", .blck_size = 256, .type_size = 100, .is_quantized = true },
    [WLLAMA_TVQ_MIX80] = { .type_name = \"tvq_mix80\", .blck_size = 256, .type_size = 108, .is_quantized = true },
    [WLLAMA_TVQ4]  = { .type_name = \"tvq4\",   .blck_size = 256, .type_size = 132, .is_quantized = true },")
    elseif(name MATCHES "^(llama-arch|dflash|llama-kv-cache-iswa)[.]cpp$")
        include("${CMAKE_CURRENT_LIST_DIR}/../neutrino/draft.cmake")
    elseif(name STREQUAL "llama-kv-cache.cpp")
        # A multi-buffer size can wrap to zero at 4 GiB in wasm32.
        tvq_replace([=[ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "kv cache");]=] [=[auto * tensors = ctx.get();
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "kv cache");
        uint64_t bytes = 0;
        std::vector<ggml_backend_buffer_t> parts;
        for (auto * t = ggml_get_first_tensor(tensors); t; t = ggml_get_next_tensor(tensors, t)) {
            if (t->buffer && std::find(parts.begin(), parts.end(), t->buffer) == parts.end()) {
                parts.push_back(t->buffer);
                bytes += ggml_backend_buffer_get_size(t->buffer);
            }
        }]=])
        tvq_replace([=[KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);]=]
                    [=[KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), (bytes ? bytes : ggml_backend_buffer_get_size(buf))/1024.0/1024.0);]=])
        tvq_replace("const size_t memory_size_k = size_k_bytes();" "const uint64_t memory_size_k = size_k_bytes();")
    elseif(name STREQUAL "ggml-backend.cpp")
        # A slot lookup maps the routing IDs first. This already waits for the previous split.
        set(needle "    // wait for the split backend to finish using the input before overwriting it")
        tvq_replace("${needle}" [=[    if (sched->callback_copy && !sched->events[split_backend_id][sched->cur_copy] &&
        ggml_backend_sched_is_host_weight(input) && strncmp(input->name, "moe_cache.slot_map-", 19) == 0 &&
        strcmp(ggml_backend_dev_name(ggml_backend_get_device(split_backend)), "WebGPU") == 0 &&
        sched->callback_copy(split_backend, input, input_cpy, &split->graph, sched->callback_copy_user_data)) {
        return false;
    }

    // wait for the split backend to finish using the input before overwriting it]=])
    elseif(name STREQUAL "llama-moe-cache.cpp")
        include("${CMAKE_CURRENT_LIST_DIR}/moe-cache.cmake")
    elseif(name STREQUAL "llama-context.cpp")
        tvq_replace([=[#include "llama-context.h"]=] [=[#include "llama-context.h"
#include "moe-cache.hpp"]=])
        tvq_replace("} else if (llama_moe_cache::required(model)) {"
                    "} else if (wllama_moe::required_from(model, cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && model.arch == LLM_ARCH_QWEN4EXP ? model.hparams.n_layer() : 0)) {")
        set(needle "            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share);")
        tvq_replace("${needle}" "            wllama_moe::max_batch = std::min(cparams.n_ubatch, 1024u);
${needle}
            if (llama_moe_cache::required(model) && cparams.n_ubatch > wllama_moe::max_batch) {
                cparams.n_ubatch = wllama_moe::max_batch;
                LLAMA_LOG_INFO(\"MoE cache limits n_ubatch to %u\\n\", cparams.n_ubatch);
            }")
        set(needle "void llama_context::sched_reserve() {")
        tvq_replace("${needle}" "#include \"inkling-batch.hpp\"\n${needle}")
        tvq_replace("const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);"
                    "const uint32_t n_tokens = std::min(cparams.n_ctx, inkling_ubatch(model, cparams));")
        tvq_replace("mctx = memory->init_batch(*balloc, cparams.n_ubatch, embd_all);"
                    "mctx = memory->init_batch(*balloc, inkling_ubatch(model, cparams, memory.get(), n_tokens_all), embd_all);")
    elseif(name STREQUAL "llama-graph.cpp")
        tvq_replace("const bool use_flash_attn = cparams.flash_attn && (!bias || bias_idxs);" [=[bool use_flash_attn = cparams.flash_attn && (!bias || bias_idxs);

    // Only expand the indexed bias if quantized V needs the regular attention fallback.
    if (use_flash_attn && bias && bias_idxs && !kv_rows && cparams.offload_kqv &&
        (model.arch == LLM_ARCH_INKLING2_LOOP || model.arch == LLM_ARCH_INKLING2) &&
        (v->type == GGML_TYPE_Q8_0 || v->type == GGML_TYPE_Q4_0) &&
        std::strcmp(ggml_backend_dev_name(model.dev_layer(il)), "WebGPU") == 0) {
        ggml_tensor * probe = ggml_flash_attn_ext(ctx0, q, k, v, kq_mask, kq_scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_bias(probe, bias, bias_idxs);
        if (!ggml_backend_dev_supports_op(model.dev_layer(il), probe)) {
            ggml_tensor * table = ggml_cont(ctx0, ggml_permute(ctx0, bias, 1, 0, 2, 3));
            ggml_tensor * dense = ggml_get_rows(ctx0, table, bias_idxs);
            dense = ggml_reshape_4d(ctx0, dense, q->ne[2], bias_idxs->ne[0], q->ne[1], n_stream);
            dense = ggml_permute(ctx0, dense, 2, 0, 1, 3);
            kq_mask = ggml_add(ctx0, ggml_cast(ctx0, dense, kq_mask->type), kq_mask);
            bias = nullptr;
            bias_idxs = nullptr;

            use_flash_attn = false;
            ggml_tensor * rows = ggml_arange(ctx0, 0.0f, float(v->ne[1]), 1.0f);
            rows = ggml_repeat_4d(ctx0, ggml_cast(ctx0, rows, GGML_TYPE_I32), v->ne[1], v->ne[2], n_stream, 1);
            v = ggml_get_rows(ctx0, v, rows);
        }
    }]=])
    elseif(name STREQUAL "llama-model.cpp")
        tvq_replace("size_t n_bytes = 0;" "uint64_t n_bytes = 0;")
        tvq_replace("size_t llama_model::size() const" "uint64_t llama_model::size() const")
        tvq_replace("for (auto & [_, bufs] : pimpl->ctxs_bufs) {" [=[for (auto & [ctx, bufs] : pimpl->ctxs_bufs) {
        uint64_t total = 0;
        if (bufs.size() == 1 && !ml.no_alloc) {
            std::vector<ggml_backend_buffer_t> parts;
            for (auto * t = ggml_get_first_tensor(ctx.get()); t; t = ggml_get_next_tensor(ctx.get(), t)) {
                if (t->buffer && std::find(parts.begin(), parts.end(), t->buffer) == parts.end()) {
                    parts.push_back(t->buffer);
                    total += ggml_backend_buffer_get_size(t->buffer);
                }
            }
        }]=])
        tvq_replace("ggml_backend_buffer_get_size(buf.get()) / 1024.0" "(total ? total : ggml_backend_buffer_get_size(buf.get())) / 1024.0")
    elseif(name STREQUAL "gemma4.cpp")
        tvq_replace("#include \"llama-impl.h\"" [=[#include "llama-impl.h"
#include "gemma4-ple.hpp"]=])
        tvq_replace("load_arch_tensors(llama_model_loader &)" "load_arch_tensors(llama_model_loader & loader)")
        tvq_replace([=[per_layer_tok_embd   = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),    {n_embd_per_layer * n_layer, n_vocab}, TENSOR_READ_LAZY);]=]
            [=[const auto ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight");
        const bool external = gemma4_ple::load(*this, loader, ple_name.str().c_str());
        per_layer_tok_embd = create_tensor(ple_name, {n_embd_per_layer * n_layer, n_vocab}, external ? TENSOR_SKIP : TENSOR_READ_LAZY);]=])
        tvq_replace("if (model.per_layer_tok_embd) {" "if (n_embd_per_layer > 0) {")
        tvq_replace("ggml_tensor * ple = model.per_layer_tok_embd;" [=[if (external) return gemma4_ple::gather(model, *ubatch, external);
        ggml_tensor * ple = model.per_layer_tok_embd;]=])
        tvq_replace("return params.ubatch.token ? tokens" [=[if (external) {
            return is_text == bool(params.ubatch.token) && external->ne[1] == (is_text ? params.ubatch.n_tokens : 1);
        }
        return params.ubatch.token ? tokens]=])
        tvq_replace("ggml_tensor * token0 = nullptr;" [=[ggml_tensor * token0 = nullptr;
    ggml_tensor * external = nullptr;
    bool is_text = false;]=])
        tvq_replace("auto inp = std::make_unique<llm_graph_input_gemma4_ple>(model);" [=[auto inp = std::make_unique<llm_graph_input_gemma4_ple>(model);
    if (!model.per_layer_tok_embd) {
        auto * rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_per_layer * n_layer, ubatch.token ? ubatch.n_tokens : 1);
        ggml_set_input(rows);
        inp->external = rows;
        inp->is_text = ubatch.token != nullptr;
        res->add_input(std::move(inp));
        return rows;
    }]=])
    elseif(name STREQUAL "qwen4exp.cpp")
        tvq_replace("#include <cstring>" [=[#include <cstring>
#include "ple.hpp"
#include "tvq.h"]=])
        tvq_replace("if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows" [=[if (hparams.ple_n_heads > 0 && !tarkh_ple::mounted()) {
        int64_t ple_rows]=])
        tvq_replace("return rows->ne[0] == (int64_t) model.hparams.ple_n_heads" [=[if (external) return external->ne[1] == params.ubatch.n_tokens;
        return rows->ne[0] == (int64_t) model.hparams.ple_n_heads]=])
        tvq_replace("ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]" [=[ggml_tensor * rows = nullptr;
    ggml_tensor * external = nullptr;
    tarkh_ple table;]=])
        tvq_replace("ggml_tensor * ple = model.per_layer_tok_embd;" [=[if (external) return table.gather(external, idx);
        ggml_tensor * ple = model.per_layer_tok_embd;]=])
        tvq_replace("ple_inp->rows = ggml_new_tensor_1d" [=[if (!model.per_layer_tok_embd) {
        auto * emb = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.ple_head_dim * n_heads, n_tokens);
        ggml_set_input(emb);
        ple_inp->external = emb;
        res->add_input(std::move(ple_inp));
        return emb;
    }
    ple_inp->rows = ggml_new_tensor_1d]=])
        # Keep the packed QK projection together. The two slices share one rotation.
        tvq_replace([=[layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);]=]
            [=[const bool fused = output && is_tvq(output->type);
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, (hparams.indexer_n_head + fused) * idx_dim }, flags);
            if (!fused) layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);]=])
        tvq_replace("ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);" [=[ggml_tensor * k_raw;
    if (model.layers[il].index_k_proj) {
        k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    } else {
        auto * qk = build_lora_mm(model.layers[il].index_q_proj, cur);
        const int64_t nq = hparams.indexer_n_head * idx_dim;
        k_raw = ggml_cont(ctx0, ggml_view_2d(ctx0, qk, idx_dim, n_tokens, qk->nb[1], nq*qk->nb[0]));
        cur = ggml_cont(ctx0, ggml_view_2d(ctx0, qk, nq, n_tokens, qk->nb[1], 0));
    }]=])
        tvq_replace("ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);"
            "ggml_tensor * q = model.layers[il].index_k_proj ? build_lora_mm(model.layers[il].index_q_proj, cur) : cur;")
        # Keep the pooled keys for longer prompts. Below top_k, the causal mask already selects every visible key.
        set(needle "ggml_build_forward_expand(gf, kpool_cache.scatter_pooled(pooled_new, inp_kpool->new_pool_rep));")
        tvq_replace("${needle}" "${needle}
    if (inp_kpool->n_kv <= hparams.indexer_top_k && cparams.causal_attn) {
        return nullptr;
    }")
    elseif(name STREQUAL "eagle3.cpp")
        # Tarkh fuses normalized hidden and token inputs before the attention projections.
        tvq_replace("const int64_t n_embd_attn_input = 2 * n_embd;" [=[
    const bool tarkh = ml->get_tensor_meta("blk.0.nextn.eh_proj.weight") != nullptr;
    const int64_t n_embd_attn_input = tarkh ? n_embd : 2 * n_embd;]=])
        tvq_replace("auto & layer = layers[i];" [=[auto & layer = layers[i];
        if (tarkh) {
            layer.nextn.eh_proj = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", i), {2 * n_embd, n_embd}, 0);
            layer.attn_sub_norm = create_tensor(tn(LLM_TENSOR_ATTN_SUB_NORM, "weight", i), {n_embd}, 0);
        }]=])
        set(needle "cur = ggml_concat(ctx0, embd_norm, g_norm, il);")
        tvq_replace("${needle}" "if (model.layers[il].nextn.eh_proj) {
            cur = ggml_concat(ctx0, g_norm, embd_norm, 0);
            inpSA = build_lora_mm(model.layers[il].nextn.eh_proj, cur);
            cur = build_norm(inpSA, model.layers[il].attn_sub_norm, nullptr, LLM_NORM_RMS, il);
        } else {
            ${needle}
        }")
    elseif(name STREQUAL "inkling.cpp")
        set(needle "data.preserved_tokens = { HEADER, THINK, TEXT, TOOL_JSON, END };")
        tvq_replace("${needle}" "if (inputs.add_generation_prompt && data.generation_prompt.empty() && string_ends_with(data.prompt.str(), HEADER + TEXT)) {
        data.generation_prompt = HEADER + TEXT;
    }
    ${needle}")
    elseif(name STREQUAL "llama-vocab.cpp")
        set(needle "|| t.first == \"<|flush|>\"")
        tvq_replace("${needle}" "|| (t.second == special_eos_id && t.first == \"<|content_model_end_sampling|>\")
                    ${needle}")
    elseif(name STREQUAL "llama-model-loader.cpp")
        # Only preload tensors used by this model. Skip the redundant read into the WASM heap.
        tvq_replace([=[#include "llama-model-loader.h"]=] [=[#include "llama-model-loader.h"
#include "moe-cache.hpp"]=])
        tvq_replace("        if (from_mapping) {" [=[        if (!from_mapping && cur->buffer && strcmp(ggml_backend_buffer_name(cur->buffer), "MoEDisk") == 0) {
            if (wllama_moe::in_ram) wllama_moe::preload(cur);
            if (!check_tensors) {
                size_done += n_size;
                continue;
            }
        }
        if (from_mapping) {]=])
        set(needle "const char * llama_ftype_name(llama_ftype ftype) {")
        tvq_replace("${needle}" "#include \"tvq.h\"
#include \"neutrino.h\"
${needle}
    if ((ftype & ~LLAMA_FTYPE_GUESSED) == NEU_OUTPUT) return \"Neutrino 2 packed\";
    if ((ftype & ~LLAMA_FTYPE_GUESSED) == WLLAMA_TVQ2) return \"Tarkh TVQ mixed\";")
        set(needle "switch (type_max) {")
        tvq_replace("${needle}" "if (n_type.count(static_cast<ggml_type>(NEU_OUTPUT))) {
            ftype = static_cast<llama_ftype>(NEU_OUTPUT);
        } else if (is_tvq(type_max)) {
            ftype = static_cast<llama_ftype>(WLLAMA_TVQ2);
        } else ${needle}")
    elseif(target STREQUAL "ggml-cpu")
        set(needle "static void ggml_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * tensor) {
    GGML_ASSERT(params);

    if (tensor->op == GGML_OP_NONE || ggml_is_empty(tensor)) {
        return;
    }")
        tvq_replace("${needle}" "#include \"cpu.h\"
#include \"neutrino-cpu.h\"
${needle}
    if ((tensor->op == GGML_OP_MUL_MAT || tensor->op == GGML_OP_MUL_MAT_ID) && is_neutrino(tensor->src[0]->type)) {
        neu_forward(params, tensor);
        return;
    }
    if ((tensor->op == GGML_OP_MUL_MAT || tensor->op == GGML_OP_MUL_MAT_ID) && is_tvq(tensor->src[0]->type)) {
        tvq_forward(params, tensor);
        return;
    }")
    elseif(target STREQUAL "ggml-webgpu")
        # Use the same packed words as the upstream WGSL decoder.
        set(tables "${dir}/wgsl-shaders/common_decls.tmpl")
        set(lib "${dir}/ggml-webgpu-shader-lib.hpp")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${tables}" "${lib}")
        file(READ "${tables}" wgsl)
        set(arrays "")
        foreach(grid iq1_grid iq2xxs_grid iq2xs_grid iq2s_grid iq3xxs_grid iq3s_grid)
            string(REGEX MATCH "const ${grid} = array<u32, ([0-9]+)>[(]([^)]*)[)];" decl "${wgsl}")
            if(NOT decl)
                message(FATAL_ERROR "Missing WebGPU table ${grid}")
            endif()
            string(APPEND arrays "static constexpr uint32_t ${grid}[] = {${CMAKE_MATCH_2}};\nstatic_assert(sizeof(${grid}) == 4 * ${CMAKE_MATCH_1});\n")
        endforeach()
        file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/iq-tables.hpp" CONTENT "${arrays}" @ONLY)

        set(backend "${source}")

        # Dispatch one vector dot per token and expert. Top-k IDs can have a padded row stride.
        set(vec "${dir}/wgsl-shaders/mul_mat_id_vec.wgsl")
        file(READ "${vec}" source)
        tvq_replace("    n_expert_used: u32," "    n_expert_used: u32,
    n_tokens: u32,
    stride_ids: u32,")
        tvq_replace("output_groups * params.n_expert_used)" "output_groups * params.n_expert_used * params.n_tokens)")
        tvq_replace("    let own_expert = ids[params.offset_ids + slot];" "    let token      = slot / params.n_expert_used;
    let expert     = slot % params.n_expert_used;
    let own_expert = ids[params.offset_ids + token * params.stride_ids + expert];")
        tvq_replace("params.offset_src1 + (slot % params.b_ne1)" "params.offset_src1 + token * params.stride_12 + (expert % params.b_ne1)")
        file(CONFIGURE OUTPUT "${vec}" CONTENT "${source}" @ONLY)

        file(READ "${lib}" source)
        tvq_replace("struct webgpu_pipeline {" "#include \"iq-grid.hpp\"\nstruct webgpu_pipeline {")
        # Verify four draft tokens and the current token in one vector batch.
        tvq_replace("#define GGML_WEBGPU_MUL_MAT_VEC_MAX_ROWS             4" [=[#include "wllama-patch.h"
#define GGML_WEBGPU_MUL_MAT_VEC_MAX_ROWS (wllama_webgpu_mtp ? 5 : 4)]=])
        # MMVQ uses the same lane counts per block as the floating-point dot kernels.
        tvq_replace("if (!key.use_mmvq) {" "{")
        tvq_replace("case GGML_TYPE_Q6_K:
                    threads_per_block = 16;" "case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_XS:
                    threads_per_block = 16;")

        # IQ experts use 16 lanes per 256 weights. Cache the down and gate variants separately.
        tvq_replace("uint32_t  n_experts;" "uint32_t  n_experts;
    uint32_t  wg_size;")
        tvq_replace("num_cols == other.num_cols && vectorized == other.vectorized;"
            "num_cols == other.num_cols && vectorized == other.vectorized && wg_size == other.wg_size;")
        set(needle "ggml_webgpu_hash_combine(seed, key.n_experts);
        ggml_webgpu_hash_combine(seed, key.num_cols);")
        tvq_replace("${needle}" "${needle}
        ggml_webgpu_hash_combine(seed, key.wg_size);")
        set(needle "auto it = mul_mat_id_vec_pipelines.find(key);")
        tvq_replace("${needle}" "key.wg_size = WEBGPU_MUL_MAT_VEC_WG_SIZE;
        switch (key.src0_type) {
            case GGML_TYPE_IQ1_S:
            case GGML_TYPE_IQ1_M:
            case GGML_TYPE_IQ2_XXS:
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_IQ3_XXS:
            case GGML_TYPE_IQ3_S:
                while (key.wg_size > 32 && context.src0->ne[0] <= (key.wg_size / 2) * 16) {
                    key.wg_size /= 2;
                }
                break;
            default: break;
        }
        // Inkling gate/up rows use 144 lanes. Down rows use 72 or 144.
        if (context.supports_subgroups && context.vendor == \"nvidia\" &&
            key.n_experts == 128 && context.src0->ne[1] == 2304) {
            if (context.src0->ne[0] == 1152 && key.src0_type == GGML_TYPE_Q2_0) {
                key.wg_size = 96;
            } else if ((context.src0->ne[0] == 1152 && key.src0_type == GGML_TYPE_IQ4_NL) ||
                       (context.src0->ne[0] == 2304 &&
                        (key.src0_type == GGML_TYPE_IQ1_S || key.src0_type == GGML_TYPE_IQ1_M ||
                         key.src0_type == GGML_TYPE_IQ2_XXS || key.src0_type == GGML_TYPE_IQ2_XS ||
                         key.src0_type == GGML_TYPE_IQ2_S))) {
                key.wg_size = 160;
            }
        }
        ${needle}")
        tvq_replace("uint32_t wg_size        = WEBGPU_MUL_MAT_VEC_WG_SIZE;"
                    "uint32_t wg_size        = key.wg_size;")

        foreach(kind mul_mat mul_mat_vec)
            set(needle "struct ggml_webgpu_${kind}_shader_decisions {")
            tvq_replace("${needle}" "${needle}\n    iq_grid grid;")
        endforeach()
        set(needle "auto processed = preprocessor.preprocess(wgsl_mul_mat_id, defines);

        auto decisions       = std::make_shared<ggml_webgpu_mul_mat_shader_decisions>();")
        tvq_replace("${needle}" "${needle}\n        decisions->grid.init(device, key.src0_type, processed, 5);")
        set(needle [=[defines.push_back(std::string("N_EXPERTS=") + std::to_string(key.n_experts));

        auto processed = preprocessor.preprocess(shader_src, defines);

        auto decisions            = std::make_shared<ggml_webgpu_mul_mat_vec_shader_decisions>();]=])
        tvq_replace("${needle}" "${needle}\n        decisions->grid.init(device, key.src0_type, processed, 4);")
        file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/tvq-shader-lib.hpp" CONTENT "${source}" @ONLY)
        set(source "${backend}")
        tvq_replace([=[#include "ggml-webgpu-shader-lib.hpp"]=] [=[#include "tvq-shader-lib.hpp"]=])
        set(needle "    uint32_t       output_groups  = CEIL_DIV(dst->ne[0], decisions->outputs_per_wg);")
        tvq_replace("${needle}" "    const auto & grid = decisions->grid;
    if (grid.buffer) entries.push_back(ggml_webgpu_make_bind_group_entry(4, grid.buffer, 0, grid.bytes));
${needle}")
        set(needle "    // must match `TILE_N_SLOTS` of mul_mat_id_gather.wgsl")
        tvq_replace("${needle}" "    const auto & grid = main_decisions->grid;
    if (grid.buffer) main_entries.push_back(ggml_webgpu_make_bind_group_entry(5, grid.buffer, 0, grid.bytes));
${needle}")
        set(needle "        param_n_expert_used,
        (uint32_t) src1->ne[1],")
        tvq_replace("${needle}" "        param_n_expert_used,
        (uint32_t) dst->ne[2],
        (uint32_t) (src2->nb[1] / ggml_type_size(src2->type)),
        (uint32_t) src1->ne[1],")
        tvq_replace("output_groups * param_n_expert_used;" "output_groups * param_n_expert_used * (uint32_t) dst->ne[2];")
        tvq_replace("if (dst->ne[2] == 1) {
        return ggml_webgpu_mul_mat_id_vec" "const bool cached = std::strncmp(src0->name, \"moe_cache.\", 10) == 0;
    const bool qwen4_batch = ((cached && dst->ne[2] <= 32) ||
        (wllama_webgpu_mtp && src0->ne[2] == 256 && dst->ne[2] <= GGML_WEBGPU_MUL_MAT_VEC_MAX_ROWS)) &&
        dst->ne[1] == 8 && src1->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
        ((src0->ne[0] == 2048 && src0->ne[1] == 512) || (src0->ne[0] == 512 && src0->ne[1] == 2048));
    if (dst->ne[2] == 1 || qwen4_batch) {
        return ggml_webgpu_mul_mat_id_vec")
        set(needle "webgpu_pipeline pipeline = ctx->shader_lib->get_mul_mat_id_vec_pipeline(shader_lib_ctx);")
        tvq_replace("${needle}" "shader_lib_ctx.vendor = ctx->global_ctx->vendor;
    ${needle}")
        # Both MUL_MAT_ID shaders already implement Q2_0. Enable them for F32 activations.
        tvq_replace([=[case GGML_TYPE_Q1_0:
                        case GGML_TYPE_Q4_0:]=] [=[case GGML_TYPE_Q1_0:
                        case GGML_TYPE_Q2_0:
                        case GGML_TYPE_Q4_0:]=])
        tvq_replace([=[struct webgpu_context_struct {]=] [=[#include "neutrino-groups.hpp"
struct webgpu_context_struct {
    bool neu_active = false;
    bool batch_params = false;
    size_t params_begin = 0;
    std::vector<uint8_t> staged_params;
    size_t neu_cursor = 0;
    std::vector<neutrino_group> neu_groups;]=])
        tvq_replace([=[    uint32_t num_batched_kernels  = 0;]=] [=[    // The MoE cache splits a single graph at each slot lookup. Keep one binding sequence across these splits.
    const auto * first = cgraph->n_nodes ? cgraph->nodes[0] : nullptr;
    if (!first || first->op != GGML_OP_GET_ROWS || !first->src[0] || !strstr(first->src[0]->name, "#moe_cache.slot_map-")) {
        if (ctx->neu_cursor < ctx->neu_groups.size()) ctx->neu_groups.resize(ctx->neu_cursor);
        ctx->neu_cursor = 0;
    }
    uint32_t num_batched_kernels  = 0;]=])
        tvq_replace([=[webgpu_ctx->global_ctx->command_submit_batch_size + WEBGPU_NUM_PARAM_SLOT_SAFETY_MARGIN]=] [=[std::max(neutrino_batch, webgpu_ctx->global_ctx->command_submit_batch_size) + WEBGPU_NUM_PARAM_SLOT_SAFETY_MARGIN]=])
        tvq_replace([=[if (num_batched_kernels >= ctx->global_ctx->command_submit_batch_size)]=] [=[if (num_batched_kernels >= ((ctx->neu_active || ctx->batch_params) ? neutrino_batch : ctx->global_ctx->command_submit_batch_size))]=])
        tvq_replace([=[        std::vector<wgpu::BindGroupEntry> entries            = dispatch.bind_group_entries;]=] [=[        param_offsets.push_back(param_offset);
        neutrino_group * slot = nullptr;
        if ((ctx->neu_active || ctx->batch_params) && ctx->neu_cursor < 8192) {
            if (ctx->neu_cursor == ctx->neu_groups.size()) ctx->neu_groups.emplace_back();
            slot = &ctx->neu_groups[ctx->neu_cursor++];
            if (slot->matches(dispatch, param_offset)) {
                bind_groups.push_back(slot->group);
                continue;
            }
        }
        std::vector<wgpu::BindGroupEntry> entries            = dispatch.bind_group_entries;]=])
        tvq_replace([=[        bind_groups.push_back(ctx->global_ctx->device.CreateBindGroup(&bind_group_desc));
        param_offsets.push_back(param_offset);]=] [=[        bind_groups.push_back(ctx->global_ctx->device.CreateBindGroup(&bind_group_desc));
        if (slot) {
            *slot = {dispatch.pipeline.pipeline, dispatch.bind_group_entries, bind_groups.back(), param_offset};
        }]=])
        # Collect uniform slots in WASM so only one upload crosses into JS for each submit.
        set(needle "ctx->global_ctx->queue.WriteBuffer(ctx->param_arena.buffer, param_offsets[i], dispatches[i].params.data(),")
        tvq_replace("${needle}" "if (ctx->batch_params) {
            const size_t size = dispatches[i].params.size() * sizeof(uint32_t);
            if (!size) continue;
            if (ctx->staged_params.empty()) ctx->params_begin = param_offsets[i];
            const size_t offset = param_offsets[i] - ctx->params_begin;
            ctx->staged_params.resize(offset + size);
            memcpy(ctx->staged_params.data() + offset, dispatches[i].params.data(), size);
            continue;
        }
        ${needle}")
        set(needle "ctx->global_ctx->queue.Submit(1, &commands);
    num_inflight_batches++;")
        tvq_replace("${needle}" "if (!ctx->staged_params.empty()) {
        ctx->global_ctx->queue.WriteBuffer(ctx->param_arena.buffer, ctx->params_begin, ctx->staged_params.data(), ctx->staged_params.size());
        ctx->staged_params.clear();
    }
    ${needle}")
        set(needle "webgpu_pipeline memset_pipeline;")
        tvq_replace("${needle}" "${needle}
    webgpu_pipeline tvq_rotate, tvq_matmul[4], tvq_mixed_matmul, qwen_indexer, inkling_bias;
    webgpu_pipeline tvq_pack, tvq_routed, tvq_dense;
    webgpu_pipeline neu_rotate, neu_matmul, neu_dense, neu_grouped, neu_moe, neu_pair;
    wgpu::Buffer packed_scratch;
    uint32_t neu_dispatches = 0;
    uint32_t tvq_dispatches = 0;")
        set(needle "static std::optional<webgpu_encoded_op> ggml_webgpu_encode(")
        tvq_replace("${needle}" "#include \"webgpu.hpp\"
#include \"neutrino-moe.hpp\"
${needle}")
        set(needle "switch (node->op) {
            // no-ops")
        tvq_replace("${needle}" "if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && (is_tvq(src0->type) || is_neutrino(src0->type))) {
        return packed_encode(ctx, node);
    }
    // Qwen4 GGUF uses standard quantized experts and bypasses packed_encode.
    if (node->op == GGML_OP_MUL_MAT_ID && ctx->batch_compute_passes &&
        src0->ne[0] == 2048 && src0->ne[1] == 512 && node->ne[1] == 8 &&
        (src0->ne[2] == 256 || std::strncmp(src0->name, \"moe_cache.\", 10) == 0)) {
        ctx->batch_params = true;
    }
    // Inkling 2 Mini uses the same SiTU and expert reduction graph as Neutrino.
    if (node->op == GGML_OP_MUL_MAT_ID && src0->type == GGML_TYPE_Q2_0 && ctx->batch_compute_passes &&
        src0->ne[0] == 1152 && src0->ne[1] == 2304 && src0->ne[2] == 128 && node->ne[1] == 8) {
        ctx->batch_params = true;
        ctx->neu_active = true;
    }
    if (node->op == GGML_OP_PAD) {
        if (auto cmd = inkling_bias(ctx, cgraph, node_idx, num_encoded_ops)) return cmd;
    }
    if (node->op == GGML_OP_LIGHTNING_INDEXER) return qwen_indexer(ctx, node);
    if (ctx->neu_active && (node->op == GGML_OP_ADD || node->op == GGML_OP_UNARY)) {
        if (auto cmd = neu_pair(ctx, cgraph, node_idx, num_encoded_ops)) return cmd;
    }
    if (ctx->neu_active && (node->op == GGML_OP_SCALE || node->op == GGML_OP_ADD)) {
        if (auto cmd = neu_fuse(ctx, cgraph, node_idx, num_encoded_ops)) return cmd;
    }
    ${needle}")
        set(needle "bool supports_op = false;
    switch (op->op)")
        tvq_replace("${needle}" "if ((op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID) && (is_tvq(src0->type) || is_neutrino(src0->type))) {
        return packed_supports(op);
    }
    if (op->op == GGML_OP_LIGHTNING_INDEXER) return qwen_indexer_supports(op);
    ${needle}")
        # emdawnwebgpu copies each mapped range into the wasm heap, and writes at address 0 when that allocation fails.
        # A saved prompt holds its whole state in the heap too, so read it back in small chunks instead of up to maxBufferSize.
        tvq_replace("if (sum_tensor_size + td.staging_size > global_ctx->capabilities.limits.maxBufferSize) {"
                    "if (sum_tensor_size + td.staging_size > (sum_tensor_size ? std::min<size_t>(global_ctx->capabilities.limits.maxBufferSize, 64u << 20) : global_ctx->capabilities.limits.maxBufferSize)) {")
    endif()
    set(out "${CMAKE_CURRENT_BINARY_DIR}/tvq-${name}")
    file(CONFIGURE OUTPUT "${out}" CONTENT "${source}" @ONLY)
    set_source_files_properties("${file}" TARGET_DIRECTORY ${target} PROPERTIES HEADER_FILE_ONLY ON)
    target_sources(${target} PRIVATE "${out}")
    set_source_files_properties("${out}" TARGET_DIRECTORY ${target}
        PROPERTIES INCLUDE_DIRECTORIES "${dir};${CMAKE_CURRENT_SOURCE_DIR}/cpp/tarkh;${CMAKE_CURRENT_SOURCE_DIR}/cpp/neutrino;${CMAKE_CURRENT_BINARY_DIR}")
endfunction()

tvq_source(llama src/llama-kv-cache.cpp)
tvq_source(llama src/llama-moe-cache.cpp)
tvq_source(llama src/llama-context.cpp)
tvq_source(llama src/llama-graph.cpp)
tvq_source(llama src/llama-model-loader.cpp)
tvq_source(llama src/llama-model.cpp)
tvq_source(llama src/llama-vocab.cpp)
tvq_source(llama src/models/gemma4.cpp)
tvq_source(llama src/models/qwen4exp.cpp)
tvq_source(llama src/models/eagle3.cpp)
tvq_source(llama src/llama-arch.cpp)
tvq_source(llama src/llama-kv-cache-iswa.cpp)
tvq_source(llama src/models/dflash.cpp)
tvq_source(ggml-base ggml/src/ggml.c)
tvq_source(ggml-base ggml/src/ggml-backend.cpp)
tvq_source(ggml-base ggml/src/ggml-alloc.c)
tvq_source(ggml-cpu ggml/src/ggml-cpu/ggml-cpu.c)
if(TARGET ggml-webgpu)
    foreach(shader params rotate matmul prefill indexer inkling_bias)
        set(path "${CMAKE_CURRENT_LIST_DIR}/${shader}.wgsl")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
        file(READ "${path}" ${shader})
    endforeach()
    foreach(shader rotate matmul moe pair trellis grouped dense)
        set(path "${CMAKE_CURRENT_LIST_DIR}/../neutrino/${shader}.wgsl")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
        file(READ "${path}" neu_${shader})
    endforeach()
    string(REPLACE "dot4I8Packed(" "neu_dot4(" neu_scalar "${neu_matmul}")
    file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/tvq-wgsl.hpp" CONTENT
        "static const char * neu_rotate_src = R\"wgsl(${params}${neu_rotate})wgsl\";
         static const char * neu_moe_src = R\"wgsl(${neu_moe})wgsl\";
         static const char * neu_pair_src = R\"wgsl(${neu_pair})wgsl\";
         static const char * neu_matmul_src = R\"wgsl(${params}${neu_trellis}${neu_matmul})wgsl\";
         static const char * neu_dense_src = R\"wgsl(${params}${neu_dense})wgsl\";
         static const char * neu_grouped_src = R\"wgsl(${params}${neu_trellis}${neu_grouped})wgsl\";
         static const char * neu_scalar_src = R\"wgsl(${params}
fn neu_dot4(a: u32, b: u32) -> i32 {
    var sum = 0i;
    for (var i=0u; i<32u; i+=8u) {
        sum += extractBits(i32(a),i,8u)*extractBits(i32(b),i,8u);
    }
    return sum;
}
${neu_trellis}${neu_scalar})wgsl\";
         static const char * inkling_bias_src = R\"wgsl(${inkling_bias})wgsl\";
         static const char * qwen_indexer_src = R\"wgsl(${indexer})wgsl\";
         static const char * tvq_rotate_src = R\"wgsl(${params}${rotate})wgsl\";
         static const char * tvq_prefill_src = R\"wgsl(${params}${prefill})wgsl\";
         static const char * tvq_matmul_src = R\"wgsl(${params}${matmul})wgsl\";" @ONLY)
    target_include_directories(ggml-webgpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/cpp")
    tvq_source(ggml-webgpu ggml/src/ggml-webgpu/ggml-webgpu.cpp)
endif()
