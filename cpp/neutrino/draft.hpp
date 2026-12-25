#pragma once

// Neutrino 2 recurrent draft, adapted from neutrino2-draft.cpp. See LICENSE-neutrino2.
// Included after the DFlash helpers in the build copy of dflash.cpp.
struct neutrino_draft_graph : llama_model_dflash::graph_base {
    explicit neutrino_draft_graph(const llm_graph_params & params);
    void inject_context();
};

void neutrino_draft_graph::inject_context() {
    const int64_t n_embd_inp = hparams.n_embd_inp_enc();
    const int64_t n_target   = n_embd_inp/n_embd;

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);
    ggml_tensor * feats = build_inp_target_features(*this, *inp, n_embd_inp);
    res->add_input(std::move(inp));

    // [n_embd, n_tokens, n_target]
    feats = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, feats, n_embd, n_target, n_tokens), hparams.f_norm_rms_eps);
    feats = ggml_cont(ctx0, ggml_permute(ctx0, feats, 0, 2, 1, 3));
    cb(feats, "inp_target_features", -1);

    const auto build_mix = [&](ggml_tensor * mix, ggml_tensor * norm, int il) {
        ggml_tensor * cur = nullptr;
        for (int64_t i = 0; i < n_target; ++i) {
            ggml_tensor * part = ggml_mul(ctx0,
                    ggml_view_2d(ctx0, feats, n_embd, n_tokens, feats->nb[1], i*feats->nb[2]),
                    ggml_view_1d(ctx0, mix, n_embd, i*mix->nb[1]));
            cur = cur ? ggml_add(ctx0, cur, part) : part;
        }
        return build_norm(cur, norm, nullptr, LLM_NORM_RMS, il);
    };

    res->t_h_nextn = build_mix(model.dspark_markov_ctx_mix, model.dspark_markov_ctx_norm, -1);
    cb(res->t_h_nextn, "first_state", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * cur  = build_mix(layer.dflash_ctx_mix, layer.dflash_ctx_norm, il);
        ggml_tensor * Kcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.dflash_wk_ctx, cur), n_embd_head, n_head_kv, n_tokens);
        ggml_tensor * Vcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.dflash_wv_ctx, cur), n_embd_head, n_head_kv, n_tokens);

        Kcur = build_norm(Kcur, layer.dflash_attn_k_ctx_norm, nullptr, LLM_NORM_RMS, il);
        Kcur = build_rope(Kcur, inp_pos, il);
        cb(Kcur, "Kcur_injected", il);
        cb(Vcur, "Vcur_injected", il);

        store_inject_kv(Kcur, Vcur, il);
    }
}

neutrino_draft_graph::neutrino_draft_graph(const llm_graph_params & params) : graph_base(params) {
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        inject_context();
        return;
    }
    if (!use_iswa) {
        throw std::runtime_error("Neutrino 2 draft requires interleaved sliding windows");
    }

    auto inp = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
    ggml_tensor * tokens = inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(tokens);
    res->t_inp_tokens = tokens;

    // Row zero holds the anchor and its state. Each later row holds one proposal.
    // Warmup has no state and uses one step for all rows.
    const int64_t n_blocks = ubatch.n_seqs_unq;
    const int64_t n_block  = n_blocks > 0 ? n_tokens/n_blocks : 0; // rows of a block
    const bool    is_draft = ubatch.embd_state && n_block > 1 && n_tokens % n_blocks == 0 && n_block <= hparams.dflash_block_size;
    const int64_t n_steps  = is_draft ? n_block - 1 : 1;
    const int64_t stride   = is_draft ? n_block : 1;
    const int64_t n_rows   = n_tokens/stride;

    ggml_tensor * inp_h = nullptr;
    if (ubatch.embd_state) {
        inp_h = inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(inp_h);
    }
    res->add_input(std::move(inp));

    // Take the same step from each block.
    const auto pick = [&](ggml_tensor * cur, int64_t row) {
        const int64_t n = cur->ne[1]/stride;
        cur = ggml_view_4d(ctx0, cur, cur->ne[0], n, cur->ne[2], cur->ne[3], cur->nb[1]*stride, cur->nb[2], cur->nb[3], row*cur->nb[1]);
        return ggml_is_contiguous(cur) ? cur : ggml_cont(ctx0, cur);
    };
    const auto pick_1d = [&](ggml_tensor * cur, int64_t step) {
        if (stride == 1) return cur;

        // A transposed V cache has one index per channel. Other inputs have one per token.
        GGML_ASSERT(cur->ne[0] % n_tokens == 0);
        const int64_t width = cur->ne[0]/n_tokens;
        const size_t row_bytes = width*cur->nb[0];
        cur = ggml_view_2d(ctx0, cur, width, n_rows, stride*row_bytes, step*row_bytes);
        return ggml_reshape_1d(ctx0, ggml_is_contiguous(cur) ? cur : ggml_cont(ctx0, cur), width*n_rows);
    };

    auto * draft_embd = const_cast<ggml_tensor *>(model.get_tensor("draft_embd.weight"));
    auto * rec_norm = const_cast<ggml_tensor *>(model.get_tensor("rec_norm.weight"));
    const float   kq_scale = 1.0f/sqrtf(float(n_embd_head));
    const float   cap      = hparams.f_final_logit_softcapping;
    ggml_tensor * embd     = ggml_get_rows(ctx0, llama_model_dflash::get_tok_embd(*this, model), pick_1d(tokens, 0));
    ggml_tensor * rec      = inp_h ? pick(inp_h, 0) : nullptr;
    ggml_tensor * all      = nullptr; // logits of all rows
    ggml_tensor * draws    = nullptr;

    const int64_t n_vocab_draft = model.output->ne[1];

    // wllama uses greedy draft proposals. The target still applies the request sampler.
    const bool output_logits = !is_draft || n_outputs > 0;
    auto * token_map = ggml_reshape_2d(ctx0, model.d2t, 1, n_vocab_draft);

    for (int64_t step = 0; step < n_steps; ++step) {
        ggml_tensor * inpL = build_norm(embd, model.tok_norm, model.tok_norm_b, LLM_NORM_RMS, -1);
        if (rec) {
            inpL = ggml_add(ctx0, inpL, rec);
        }
        cb(inpL, "inp_step", -1);

        // Each step writes its own cache slot and uses its own mask.
        llm_graph_input_attn_kv_iswa inp_attn = *inp_attn_iswa;
        inp_attn.self_k_idxs            = pick_1d(inp_attn.self_k_idxs,     step);
        inp_attn.self_v_idxs            = pick_1d(inp_attn.self_v_idxs,     step);
        inp_attn.self_k_idxs_swa        = pick_1d(inp_attn.self_k_idxs_swa, step);
        inp_attn.self_v_idxs_swa        = pick_1d(inp_attn.self_v_idxs_swa, step);
        inp_attn.self_attn_mask.raw     = pick(inp_attn.self_attn_mask.raw,     step);
        inp_attn.self_attn_mask_swa.raw = pick(inp_attn.self_attn_mask_swa.raw, step);
        ggml_tensor * pos = pick_1d(inp_pos, step);

        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.layers[il];

            ggml_tensor * cur = build_norm(inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);

            ggml_tensor * Qcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.wq, cur), n_embd_head, n_head,    n_rows);
            ggml_tensor * Kcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.wk, cur), n_embd_head, n_head_kv, n_rows);
            ggml_tensor * Vcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.wv, cur), n_embd_head, n_head_kv, n_rows);

            Qcur = build_rope(build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il), pos, il);
            Kcur = build_rope(build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il), pos, il);
            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(&inp_attn, layer.wo, nullptr, Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);

            ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpL);
            cb(ffn_inp, "ffn_inp", il);

            cur = build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
            cur = build_ffn(cur,
                    layer.ffn_up,   nullptr,
                    layer.ffn_gate, nullptr,
                    layer.ffn_down, nullptr,
                    nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);

            inpL = ggml_add(ctx0, cur, ffn_inp);
            cb(inpL, "l_out", il);
        }

        ggml_tensor * cur = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
        cb(cur, "result_norm", -1);
        res->t_embd = cur;

        cur = build_lora_mm(model.output, cur);
        if (cap > 0.0f) {
            cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/cap)), cap);
        }
        if (!is_draft) {
            all = cur;
            break;
        }
        // The driver skips row zero of each block.
        if (output_logits) {
            all = ggml_concat(ctx0, all ? all : cur, cur, 1);
        }

        auto * best = ggml_argmax(ctx0, cur);
        auto * ids = ggml_cast(ctx0, ggml_get_rows(ctx0, token_map, best), GGML_TYPE_F32);
        auto * packed = ggml_pad(ctx0, ids, n_embd - 1, 0, 0, 0);
        draws = ggml_concat(ctx0, draws ? draws : packed, packed, 1);

        if (step + 1 < n_steps) {
            embd = ggml_get_rows(ctx0, draft_embd, best);
            rec = build_norm(inpL, rec_norm, nullptr, LLM_NORM_RMS, -1);
        }
    }

    // Restore batch order for parallel sequences.
    const auto reorder = [&](ggml_tensor * cur) {
        if (!is_draft || n_blocks == 1) {
            return cur;
        }
        const int64_t n = cur->ne[0];
        cur = ggml_permute(ctx0, ggml_reshape_3d(ctx0, cur, n, n_rows, n_block), 0, 2, 1, 3);
        return ggml_reshape_2d(ctx0, ggml_cont(ctx0, cur), n, n_tokens);
    };

    if (draws) {
        res->t_h_nextn = reorder(draws);
        ggml_build_forward_expand(gf, res->t_h_nextn);
    }

    if (!output_logits) return;

    // Scatter reduced vocabulary logits for warmup and explicit output rows.
    const int64_t n_vocab = model.vocab.n_tokens();
    ggml_tensor * logits = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab, n_tokens), -INFINITY);
    logits = ggml_set_rows(ctx0, logits, ggml_reshape_3d(ctx0, reorder(all), 1, n_vocab_draft, n_tokens), model.d2t);
    logits = ggml_reshape_2d(ctx0, logits, n_vocab, n_tokens);
    cb(logits, "result_output", -1);

    res->t_logits = logits;
    ggml_build_forward_expand(gf, logits);
}
