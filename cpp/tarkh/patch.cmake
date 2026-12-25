# Patch the build copies only. Keep the llama.cpp submodule clean.
function(tvq_replace needle replacement)
    string(FIND "${source}" "${needle}" pos)
    if(pos EQUAL -1)
        message(FATAL_ERROR "Tarkh integration needs updating in ${file}: ${needle}")
    endif()
    string(REPLACE "${needle}" "${replacement}" source "${source}")
    set(source "${source}" PARENT_SCOPE)
endfunction()

function(tvq_source target path)
    set(file "${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/${path}")
    get_filename_component(dir "${file}" DIRECTORY)
    get_filename_component(name "${file}" NAME)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${file}")
    file(READ "${file}" source)
    if(target STREQUAL "ggml-base")
        set(needle "static const struct ggml_type_traits type_traits[GGML_TYPE_COUNT] = {")
        tvq_replace("${needle}" "#include \"tvq.h\"
${needle}
    [WLLAMA_TVQ2]  = { .type_name = \"tvq2\",   .blck_size = 256, .type_size = 68,  .is_quantized = true },
    [WLLAMA_TVQ25] = { .type_name = \"tvq2p5\", .blck_size = 256, .type_size = 84,  .is_quantized = true },
    [WLLAMA_TVQ3]  = { .type_name = \"tvq3\",   .blck_size = 256, .type_size = 100, .is_quantized = true },
    [WLLAMA_TVQ_MIX56] = { .type_name = \"tvq_mix56\", .blck_size = 256, .type_size = 100, .is_quantized = true },
    [WLLAMA_TVQ_MIX80] = { .type_name = \"tvq_mix80\", .blck_size = 256, .type_size = 108, .is_quantized = true },
    [WLLAMA_TVQ4]  = { .type_name = \"tvq4\",   .blck_size = 256, .type_size = 132, .is_quantized = true },")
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
    elseif(target STREQUAL "llama")
        set(needle "const char * llama_ftype_name(llama_ftype ftype) {")
        tvq_replace("${needle}" "#include \"tvq.h\"
${needle}
    if ((ftype & ~LLAMA_FTYPE_GUESSED) == WLLAMA_TVQ2) return \"Tarkh TVQ mixed\";")
        set(needle "switch (type_max) {")
        tvq_replace("${needle}" "if (is_tvq(type_max)) {
            ftype = static_cast<llama_ftype>(WLLAMA_TVQ2);
        } else ${needle}")
    elseif(target STREQUAL "ggml-cpu")
        set(needle "static void ggml_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * tensor) {")
        tvq_replace("${needle}" "#include \"cpu.h\"
${needle}
    if ((tensor->op == GGML_OP_MUL_MAT || tensor->op == GGML_OP_MUL_MAT_ID) && is_tvq(tensor->src[0]->type)) {
        tvq_forward(params, tensor);
        return;
    }")
    elseif(target STREQUAL "ggml-webgpu")
        set(needle "webgpu_pipeline memset_pipeline;")
        tvq_replace("${needle}" "${needle}
    webgpu_pipeline tvq_rotate, tvq_matmul[4], tvq_mixed_matmul;
    wgpu::Buffer tvq_scratch;
    uint32_t tvq_dispatches = 0;")
        set(needle "static std::optional<webgpu_encoded_op> ggml_webgpu_encode(")
        tvq_replace("${needle}" "#include \"webgpu.hpp\"
${needle}")
        set(needle "switch (node->op) {
            // no-ops")
        tvq_replace("${needle}" "if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && is_tvq(src0->type)) {
        return tvq_encode(ctx, node);
    }
    ${needle}")
        set(needle "bool supports_op = false;
    switch (op->op)")
        tvq_replace("${needle}" "if ((op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID) && is_tvq(src0->type)) {
        return tvq_supports(op);
    }
    ${needle}")
    endif()
    set(out "${CMAKE_CURRENT_BINARY_DIR}/tvq-${name}")
    file(CONFIGURE OUTPUT "${out}" CONTENT "${source}" @ONLY)
    set_source_files_properties("${file}" TARGET_DIRECTORY ${target} PROPERTIES HEADER_FILE_ONLY ON)
    target_sources(${target} PRIVATE "${out}")
    set_source_files_properties("${out}" TARGET_DIRECTORY ${target}
        PROPERTIES INCLUDE_DIRECTORIES "${dir};${CMAKE_CURRENT_SOURCE_DIR}/cpp/tarkh;${CMAKE_CURRENT_BINARY_DIR}")
endfunction()

tvq_source(llama src/llama-model-loader.cpp)
tvq_source(llama src/models/eagle3.cpp)
tvq_source(ggml-base ggml/src/ggml.c)
tvq_source(ggml-cpu ggml/src/ggml-cpu/ggml-cpu.c)
if(TARGET ggml-webgpu)
    foreach(shader params rotate matmul)
        set(path "${CMAKE_CURRENT_LIST_DIR}/${shader}.wgsl")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
        file(READ "${path}" ${shader})
    endforeach()
    file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/tvq-wgsl.hpp" CONTENT
        "static const char * tvq_rotate_src = R\"wgsl(${params}${rotate})wgsl\";
         static const char * tvq_matmul_src = R\"wgsl(${params}${matmul})wgsl\";" @ONLY)
    tvq_source(ggml-webgpu ggml/src/ggml-webgpu/ggml-webgpu.cpp)
endif()
