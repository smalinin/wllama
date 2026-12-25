# The recurrent head uses the DSpark driver with its own decoder graph.
if(name STREQUAL "llama-arch.cpp")
    set(needle "static const std::map<llm_tensor, const char *> LLM_TENSOR_NAMES = {")
    tvq_replace("${needle}" "#include \"draft-tensors.hpp\"
${needle}
    { NEU_REC_NORM, \"rec_norm\" },
    { NEU_DRAFT_EMBD, \"draft_embd\" },")
    set(needle "static const std::map<llm_tensor, llm_tensor_info> LLM_TENSOR_INFOS = {")
    tvq_replace("${needle}" "${needle}
    { NEU_REC_NORM, {LLM_TENSOR_LAYER_OUTPUT, GGML_OP_MUL} },
    { NEU_DRAFT_EMBD, {LLM_TENSOR_LAYER_OUTPUT, GGML_OP_GET_ROWS} },")
elseif(name STREQUAL "llama-kv-cache-iswa.cpp")
    tvq_replace("const uint32_t size_base = kv_size;" [=[uint32_t global_window = 0;
    if (model.arch == LLM_ARCH_DFLASH && model.tok_norm_b) {
        char buf[16] = {};
        if (llama_model_meta_val_str(&model, "dflash.attention.sliding_window_global", buf, sizeof(buf)) > 0) {
            global_window = std::stoul(buf);
        }
    }
    const uint32_t size_base = global_window == 0 || swa_full ? kv_size :
        std::min(kv_size, GGML_PAD(global_window*(unified ? n_seq_max : 1) + n_ubatch, 256));]=])
    tvq_replace("0, LLAMA_SWA_TYPE_NONE, mem_other_base" "global_window, global_window ? LLAMA_SWA_TYPE_STANDARD : LLAMA_SWA_TYPE_NONE, mem_other_base")
else()
    tvq_replace("#include \"models.h\"" "#include \"models.h\"
#include \"draft-tensors.hpp\"")
    tvq_replace("load_hparams_lilicorr(ml);" [=[load_hparams_lilicorr(ml);
    } else if (ml.get_tensor_meta("rec_norm.weight") && ml.get_tensor_meta("draft_embd.weight")) {
        variant = VARIANT_DSPARK;
        ml.get_key(LLM_KV_DFLASH_HAS_MARKOV_CONTEXT, hparams.dspark_f_rnn);
        bool sample_anchor = true;
        ml.get_key("dflash.sample_from_anchor", sample_anchor);
        if (!hparams.dspark_f_rnn || sample_anchor || hparams.dflash_block_size != 8) {
            throw std::runtime_error("Invalid Neutrino 2 draft metadata");
        }]=])
    tvq_replace("case VARIANT_DSPARK:   load_tensors_dspark(n_vocab_draft); break;" [=[case VARIANT_DSPARK:
            if (ml->get_tensor_meta("markov_w1.weight")) {
                load_tensors_dspark(n_vocab_draft);
                break;
            }
            if (!d2t || !ml->get_tensor_meta("output.weight") || !ml->get_tensor_meta("token_embd_norm.weight")) {
                throw std::runtime_error("Incomplete Neutrino 2 draft");
            }
            dspark_markov_ctx_mix = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_CTX_MIX, "weight"), {n_embd, (int64_t) target_layer_ids.size()}, 0);
            dspark_markov_ctx_norm = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_CTX_NORM, "weight"), {n_embd}, 0);
            tok_norm_b = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "bias", 0), {n_embd}, 0);
            create_tensor(tn(NEU_REC_NORM, "weight"), {n_embd}, 0);
            create_tensor(tn(NEU_DRAFT_EMBD, "weight"), {n_embd, n_vocab_draft}, 0);
            LLAMA_LOG_INFO("%s: Neutrino 2 recurrent draft\n", __func__);
            break;]=])
    set(needle "uint32_t llama_model_dflash::graph_nodes_per_tensor() const {")
    tvq_replace("${needle}" "${needle}
    if (tok_norm_b) return 8*hparams.dflash_block_size;")
    tvq_replace([=[layer.dflash_ctx_mix = create_tensor(tn(LLM_TENSOR_DFLASH_CTX_MIX, "weight", i), { (int64_t) target_layer_ids.size() }, TENSOR_NOT_REQUIRED);]=] [=[const int64_t n_target = target_layer_ids.size();
        layer.dflash_ctx_mix = tok_norm_b
            ? create_tensor(tn(LLM_TENSOR_DFLASH_CTX_MIX, "weight", i), {n_embd, n_target}, 0)
            : create_tensor(tn(LLM_TENSOR_DFLASH_CTX_MIX, "weight", i), {n_target}, TENSOR_NOT_REQUIRED);]=])
    set(needle "std::unique_ptr<llm_graph_context> llama_model_dflash::build_arch_graph")
    tvq_replace("${needle}" "#include \"draft.hpp\"
${needle}")
    tvq_replace("case VARIANT_DSPARK:   return std::make_unique<graph_dspark>(params);" [=[case VARIANT_DSPARK:
                    if (tok_norm_b) return std::make_unique<neutrino_draft_graph>(params);
                    return std::make_unique<graph_dspark>(params);]=])
endif()
