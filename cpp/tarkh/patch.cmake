# Patch the build copies only. Keep the llama.cpp submodule clean.
function(tvq_replace needle replacement)
    string(FIND "${source}" "${needle}" pos)
    if(pos EQUAL -1)
        message(FATAL_ERROR "Packed model integration needs updating in ${file}: ${needle}")
    endif()
    string(REPLACE "${needle}" "${replacement}" source "${source}")
    set(source "${source}" PARENT_SCOPE)
endfunction()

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
    if(target STREQUAL "ggml-base")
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
    [WLLAMA_TVQ_MIX56] = { .type_name = \"tvq_mix56\", .blck_size = 256, .type_size = 100, .is_quantized = true },
    [WLLAMA_TVQ_MIX80] = { .type_name = \"tvq_mix80\", .blck_size = 256, .type_size = 108, .is_quantized = true },
    [WLLAMA_TVQ4]  = { .type_name = \"tvq4\",   .blck_size = 256, .type_size = 132, .is_quantized = true },")
    elseif(name MATCHES "^(llama-arch|dflash|llama-kv-cache-iswa)[.]cpp$")
        include("${CMAKE_CURRENT_LIST_DIR}/../neutrino/draft.cmake")
    elseif(name STREQUAL "llama-graph.cpp")
        tvq_replace("const bool use_flash_attn = cparams.flash_attn && (!bias || bias_idxs);" [=[bool use_flash_attn = cparams.flash_attn && (!bias || bias_idxs);

    // WebGPU Flash Attention takes a per-head mask but not an indexed relative bias.
    if (use_flash_attn && bias && bias_idxs && !kv_rows && cparams.offload_kqv &&
        (model.arch == LLM_ARCH_INKLING2_LOOP || model.arch == LLM_ARCH_INKLING2) &&
        (v->type == GGML_TYPE_Q8_0 || v->type == GGML_TYPE_Q4_0) &&
        std::strcmp(ggml_backend_dev_name(model.dev_layer(il)), "WebGPU") == 0) {
        ggml_tensor * table = ggml_cont(ctx0, ggml_permute(ctx0, bias, 1, 0, 2, 3));
        ggml_tensor * dense = ggml_get_rows(ctx0, table, bias_idxs);
        dense = ggml_reshape_4d(ctx0, dense, q->ne[2], bias_idxs->ne[0], q->ne[1], n_stream);
        dense = ggml_permute(ctx0, dense, 2, 0, 1, 3);
        kq_mask = ggml_add(ctx0, ggml_cast(ctx0, dense, kq_mask->type), kq_mask);
        bias = nullptr;
        bias_idxs = nullptr;

        // Without a matching kernel, unpack V on the GPU before the regular attention transpose.
        ggml_tensor * probe = ggml_flash_attn_ext(ctx0, q, k, v, kq_mask, kq_scale, 0.0f, 0.0f);
        if (!ggml_backend_dev_supports_op(model.dev_layer(il), probe)) {
            use_flash_attn = false;
            ggml_tensor * rows = ggml_arange(ctx0, 0.0f, float(v->ne[1]), 1.0f);
            rows = ggml_repeat_4d(ctx0, ggml_cast(ctx0, rows, GGML_TYPE_I32), v->ne[1], v->ne[2], n_stream, 1);
            v = ggml_get_rows(ctx0, v, rows);
        }
    }]=])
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
    elseif(target STREQUAL "llama")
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
        tvq_replace([=[struct webgpu_context_struct {]=] [=[#include "neutrino-groups.hpp"
struct webgpu_context_struct {
    bool neu_active = false;
    size_t neu_cursor = 0;
    std::vector<neutrino_group> neu_groups;]=])
        tvq_replace([=[    uint32_t num_batched_kernels  = 0;]=] [=[    ctx->neu_cursor = 0;
    uint32_t num_batched_kernels  = 0;]=])
        tvq_replace([=[webgpu_ctx->global_ctx->command_submit_batch_size + WEBGPU_NUM_PARAM_SLOT_SAFETY_MARGIN]=] [=[std::max(neutrino_batch, webgpu_ctx->global_ctx->command_submit_batch_size) + WEBGPU_NUM_PARAM_SLOT_SAFETY_MARGIN]=])
        tvq_replace([=[if (num_batched_kernels >= ctx->global_ctx->command_submit_batch_size)]=] [=[if (num_batched_kernels >= (ctx->neu_active ? neutrino_batch : ctx->global_ctx->command_submit_batch_size))]=])
        tvq_replace([=[        std::vector<wgpu::BindGroupEntry> entries            = dispatch.bind_group_entries;]=] [=[        param_offsets.push_back(param_offset);
        neutrino_group * slot = nullptr;
        if (ctx->neu_active && ctx->neu_cursor < 8192) {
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
        tvq_replace([=[    if (contains_set_rows) {]=] [=[    if (ctx->neu_cursor < ctx->neu_groups.size()) ctx->neu_groups.resize(ctx->neu_cursor);
    if (contains_set_rows) {]=])
        set(needle "webgpu_pipeline memset_pipeline;")
        tvq_replace("${needle}" "${needle}
    webgpu_pipeline tvq_rotate, tvq_matmul[4], tvq_mixed_matmul;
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
    ${needle}")
    endif()
    set(out "${CMAKE_CURRENT_BINARY_DIR}/tvq-${name}")
    file(CONFIGURE OUTPUT "${out}" CONTENT "${source}" @ONLY)
    set_source_files_properties("${file}" TARGET_DIRECTORY ${target} PROPERTIES HEADER_FILE_ONLY ON)
    target_sources(${target} PRIVATE "${out}")
    set_source_files_properties("${out}" TARGET_DIRECTORY ${target}
        PROPERTIES INCLUDE_DIRECTORIES "${dir};${CMAKE_CURRENT_SOURCE_DIR}/cpp/tarkh;${CMAKE_CURRENT_SOURCE_DIR}/cpp/neutrino;${CMAKE_CURRENT_BINARY_DIR}")
endfunction()

tvq_source(llama src/llama-graph.cpp)
tvq_source(llama src/llama-model-loader.cpp)
tvq_source(llama src/llama-vocab.cpp)
tvq_source(llama src/models/eagle3.cpp)
tvq_source(llama src/llama-arch.cpp)
tvq_source(llama src/llama-kv-cache-iswa.cpp)
tvq_source(llama src/models/dflash.cpp)
tvq_source(ggml-base ggml/src/ggml.c)
tvq_source(ggml-cpu ggml/src/ggml-cpu/ggml-cpu.c)
if(TARGET ggml-webgpu)
    foreach(shader params rotate matmul)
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
         static const char * tvq_rotate_src = R\"wgsl(${params}${rotate})wgsl\";
         static const char * tvq_matmul_src = R\"wgsl(${params}${matmul})wgsl\";" @ONLY)
    tvq_source(ggml-webgpu ggml/src/ggml-webgpu/ggml-webgpu.cpp)
endif()
