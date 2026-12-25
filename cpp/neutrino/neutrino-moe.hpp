#pragma once

// The graph lists all eight views before the seven ordered adds.
static ggml_tensor * neu_expert_sum(ggml_cgraph * graph, int idx) {
    auto ** n = graph->nodes + idx;
    if (n[0]->src[0]->op != GGML_OP_VIEW ||
        !ggml_can_fuse(graph, idx, {GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD,
                                    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD})) return nullptr;
    auto * x = n[0]->src[0]->view_src;
    if (!x || x->op != GGML_OP_MUL || x->ne[1] != 8 || x->ne[3] != 1 || !ggml_is_matrix(n[6]) ||
        n[6]->ne[0] != x->ne[0] || n[6]->ne[1] != x->ne[2]) return nullptr;
    for (int j = 0; j < 8; ++j) {
        auto * v = j ? n[j-1]->src[1] : n[0]->src[0];
        if ((j > 1 && n[j-1]->src[0] != n[j-2]) || v->view_src != x || v->op != GGML_OP_VIEW ||
            v->view_offs != j*x->nb[1] || !ggml_are_same_shape(v, n[6]) ||
            v->nb[0] != sizeof(float) || v->nb[1] != x->nb[2] || v->type != GGML_TYPE_F32) return nullptr;
    }
    return x;
}

// SiTU applies two scaled tanh operations to adjacent halves of the gate-up tensor.
static ggml_tensor * neu_situ(ggml_cgraph * graph, int idx, int & span) {
    auto ** n = graph->nodes + idx;
    auto * gate = n[0]->src[0];
    if (idx+9 > graph->n_nodes || gate->op != GGML_OP_VIEW || !gate->view_src || gate->view_offs) return nullptr;
    auto * x = gate->view_src;
    if (x->op != GGML_OP_MUL_MAT_ID || x->ne[1] != 8) return nullptr;
    const int u = n[5]->op == GGML_OP_VIEW ? 6 : 5;
    if (idx+u+4 > graph->n_nodes || n[u]->op != GGML_OP_SCALE) return nullptr;
    auto * up = n[u]->src[0];
    if (up->op != GGML_OP_VIEW || up->view_src != x || up->view_offs != gate->ne[0]*sizeof(float) ||
        (u == 6 && up != n[5]) || !ggml_are_same_shape(gate, up) || gate->ne[0]*2 != x->ne[0] ||
        gate->ne[1] != x->ne[1] || gate->ne[2] != x->ne[2] || gate->ne[3] != 1 || x->ne[3] != 1) return nullptr;
    for (int j = 0; j < 3; ++j) {
        if (gate->nb[j] != x->nb[j] || up->nb[j] != x->nb[j]) return nullptr;
    }
    const ggml_op ops[] = {GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL,
                           GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL};
    for (int j = 0; j < 9; ++j) {
        const int k = j < 5 ? j : u+j-5;
        auto * t = n[k];
        if (t->op != ops[j] || t->type != GGML_TYPE_F32 || !ggml_are_same_shape(gate, t) ||
            !(t->flags & GGML_TENSOR_FLAG_COMPUTE) || (j != 8 && !ggml_node_has_n_uses(graph, idx+k, 1)) ||
            (t->op == GGML_OP_SCALE && ggml_get_op_params_f32(t, 1) != 0.0f)) return nullptr;
    }
    if (n[1]->src[0] != n[0] || n[2]->src[0] != n[1] || n[3]->src[0] != gate ||
        n[4]->src[0] != n[2] || n[4]->src[1] != n[3] || n[u+1]->src[0] != n[u] ||
        n[u+2]->src[0] != n[u+1] || n[u+3]->src[0] != n[4] || n[u+3]->src[1] != n[u+2] ||
        ggml_get_unary_op(n[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(n[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(n[u+1]) != GGML_UNARY_OP_TANH || ggml_get_op_params_f32(n[0], 0) == 0.0f) return nullptr;
    span = u+4;
    return x;
}

static std::optional<webgpu_encoded_op> neu_fuse(webgpu_context & ctx, ggml_cgraph * graph, int idx, int & num_ops) {
    auto ** n = graph->nodes + idx;
    const bool situ = n[0]->op == GGML_OP_SCALE;
    int span = 7;
    auto * x = situ ? neu_situ(graph, idx, span) : neu_expert_sum(graph, idx);
    if (!x) return std::nullopt;
    auto * dst = n[span-1];
    if (ggml_webgpu_tensor_binding_size(ctx, x) > ctx->global_ctx->capabilities.limits.maxStorageBufferBindingSize ||
        x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(dst) || ggml_webgpu_tensor_binding_overlap(ctx->global_ctx, x, dst)) return std::nullopt;
    auto & gpu = *ctx->global_ctx;
    if (!gpu.neu_moe.pipeline) gpu.neu_moe = ggml_webgpu_create_pipeline(gpu.device, neu_moe_src, "neu_moe");
    const uint32_t count = ggml_nelements(dst);
    std::vector<uint32_t> params = {uint32_t(ggml_webgpu_tensor_misalignment(ctx, x)/4),
                                    uint32_t(ggml_webgpu_tensor_misalignment(ctx, dst)/4),
                                    uint32_t(dst->ne[0]), count, 0, 0, 0, 0};
    if (situ) {
        params[4] = n[0]->op_params[0];
        params[5] = n[2]->op_params[0];
        params[6] = n[span-4]->op_params[0];
        params[7] = n[span-2]->op_params[0];
    }
    num_ops = span;
    uint32_t bx, by;
    compute_2d_workgroups(CEIL_DIV(count, 256u), gpu.capabilities.limits.maxComputeWorkgroupsPerDimension, bx, by);
    return ggml_backend_webgpu_build(ctx, gpu.neu_moe, params,
        {ggml_webgpu_make_tensor_bind_group_entry(ctx, 0, x), ggml_webgpu_make_tensor_bind_group_entry(ctx, 1, dst)}, bx, by);
}

static std::optional<webgpu_encoded_op> neu_pair(webgpu_context & ctx, ggml_cgraph * graph, int idx, int & num_ops) {
    auto ** n = graph->nodes + idx;
    const bool gate = n[0]->op == GGML_OP_UNARY;
    const bool tanh_gate = gate && ggml_get_unary_op(n[0]) == GGML_UNARY_OP_TANH;
    if (gate) {
        if ((!tanh_gate && ggml_get_unary_op(n[0]) != GGML_UNARY_OP_SIGMOID) ||
            !ggml_can_fuse(graph, idx, {GGML_OP_UNARY, GGML_OP_MUL}) || n[1]->src[tanh_gate ? 0 : 1] != n[0]) return std::nullopt;
    } else if (!ggml_can_fuse(graph, idx, {GGML_OP_ADD, GGML_OP_SCALE}) ||
               ggml_get_op_params_f32(n[1], 1) != 0.0f) return std::nullopt;
    auto * x = n[0]->src[0];
    auto * y = gate ? n[1]->src[tanh_gate ? 1 : 0] : n[0]->src[1];
    auto * dst = n[1];
    auto & gpu = *ctx->global_ctx;
    const bool write_x = dst->data == x->data && dst->buffer == x->buffer;
    if (!write_x && (dst->data != y->data || dst->buffer != y->buffer)) return std::nullopt;
    if (n[0]->type != GGML_TYPE_F32 || !ggml_are_same_shape(x, dst) || !ggml_are_same_shape(y, dst) ||
        ggml_webgpu_tensor_binding_overlap(ctx->global_ctx, x, y)) return std::nullopt;
    for (auto * t : {x, y, dst}) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
            ggml_webgpu_tensor_binding_size(ctx, t) > gpu.capabilities.limits.maxStorageBufferBindingSize) return std::nullopt;
    }
    if (!gpu.neu_pair.pipeline) gpu.neu_pair = ggml_webgpu_create_pipeline(gpu.device, neu_pair_src, "neu_pair");
    const uint32_t count = ggml_nelements(dst);
    auto off = [&](ggml_tensor * t) { return uint32_t(ggml_webgpu_tensor_misalignment(ctx, t)/4); };
    const std::vector<uint32_t> params = {off(x), off(y), write_x, count, gate ? 0u : uint32_t(dst->op_params[0]), tanh_gate ? 2u : uint32_t(gate), 0, 0};
    num_ops = 2;
    uint32_t bx, by;
    compute_2d_workgroups(CEIL_DIV(count, 256u), gpu.capabilities.limits.maxComputeWorkgroupsPerDimension, bx, by);
    return ggml_backend_webgpu_build(ctx, gpu.neu_pair, params,
        {ggml_webgpu_make_tensor_bind_group_entry(ctx, 0, x), ggml_webgpu_make_tensor_bind_group_entry(ctx, 1, y)}, bx, by);
}
