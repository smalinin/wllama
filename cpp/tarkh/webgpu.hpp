#include "tvq.h"
#include "neutrino.h"
#include "tvq-wgsl.hpp"

static bool packed_supports(const ggml_tensor * dst) {
    const auto * w = dst->src[0];
    const auto * x = dst->src[1];
    if (is_neutrino(w->type)) {
        const bool expert = w->type >= NEU_TB_MIN;
        if (expert != (dst->op == GGML_OP_MUL_MAT_ID) || (expert && w->ne[2] != 128) || w->ne[0] > 3072) return false;
    }
    return (!tvq_mixed(w->type) || (dst->op == GGML_OP_MUL_MAT_ID && w->ne[2] == (w->type == WLLAMA_TVQ_MIX128 ? 256 : 160))) &&
           x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && x->nb[0] == 4 &&
           dst->nb[0] == 4 && dst->ne[3] == 1 && w->ne[0] <= 8192 && (w->type == NEU_OUTPUT || w->ne[1] % 4 == 0) &&
           (dst->op != GGML_OP_MUL_MAT_ID || dst->src[2]->nb[0] == 4);
}

static webgpu_encoded_op packed_encode(webgpu_context & ctx, ggml_tensor * dst) {
    auto * w = dst->src[0];
    auto * x = dst->src[1];
    auto * ids = dst->op == GGML_OP_MUL_MAT_ID ? dst->src[2] : nullptr;
    auto & gpu = *ctx->global_ctx;
    const bool neu = is_neutrino(w->type);
    if (neu && ctx->batch_compute_passes) ctx->neu_active = true;
    const bool qwen_experts = ids && w->ne[2] == 256 && (w->type == WLLAMA_TVQ_MIX128 || w->type == WLLAMA_TVQ2);
    if (qwen_experts && ctx->batch_compute_passes) ctx->batch_params = true;
    const bool mixed = tvq_mixed(w->type);
    const uint32_t cb = neu ? uint32_t(w->type) : mixed ? 0 : tvq_codebook_bytes(w->type);
    const uint32_t count = dst->ne[1] * dst->ne[2];
    const bool grouped = neu && ids && count >= 256 && (w->ne[0] == 1152 || w->ne[0] == 2304);
    const bool dense = neu && cb >= NEU_NF4 && cb <= NEU_NF5 && count >= 32 && gpu.capabilities.supports_dot_product;
    const bool routed = qwen_experts && dst->ne[2] >= 4;
    const bool tile = w->type == WLLAMA_TVQ25 && !ids && count >= 4;
    const bool prefill = (routed || tile) && gpu.capabilities.supports_dot_product;
    auto & rotate = prefill ? gpu.tvq_pack : neu ? gpu.neu_rotate : gpu.tvq_rotate;
    auto & matmul = prefill ? (routed ? gpu.tvq_routed : gpu.tvq_dense)
                           : neu ? (dense ? gpu.neu_dense : grouped ? gpu.neu_grouped : gpu.neu_matmul)
                        : (mixed ? gpu.tvq_mixed_matmul : gpu.tvq_matmul[w->type - WLLAMA_TVQ2]);
    if (!rotate.pipeline) {
        std::vector<wgpu::ConstantEntry> constants;
        if (prefill) {
            constants.resize(1);
            constants[0].key = "packed_inputs";
            constants[0].value = 1;
        }
        rotate = ggml_webgpu_create_pipeline(gpu.device, neu ? neu_rotate_src : tvq_rotate_src,
                                             neu ? "neu_rotate" : "tvq_rotate", constants);
    }
    if (!matmul.pipeline) {
        if (prefill) {
            std::vector<wgpu::ConstantEntry> constants(1);
            constants[0].key = "routed";
            constants[0].value = routed;
            matmul = ggml_webgpu_create_pipeline(gpu.device, tvq_prefill_src, "tvq_prefill", constants);
        } else if (dense) {
            matmul = ggml_webgpu_create_pipeline(gpu.device, neu_dense_src, "neu_dense");
        } else if (grouped) {
            matmul = ggml_webgpu_create_pipeline(gpu.device, neu_grouped_src, "neu_grouped");
        } else if (neu) {
            const auto * shader = gpu.capabilities.supports_dot_product ? neu_matmul_src : neu_scalar_src;
            matmul = ggml_webgpu_create_pipeline(gpu.device, shader, "neu_matmul");
        } else {
            std::vector<wgpu::ConstantEntry> constants(1);
            constants[0].key = "codebook_bytes";
            constants[0].value = cb;
            matmul = ggml_webgpu_create_pipeline(gpu.device, tvq_matmul_src, "tvq_matmul", constants);
        }
    }
    const uint32_t k = w->ne[0], n = w->ne[1];
    const size_t extra = prefill ? size_t(count) * (k / 4) + (routed ? size_t(count) * 256 : 1024) : 0;
    const size_t bytes = (size_t(count) * (neu ? 3 * k + 64 : k + 2) + extra) * 4;
    if (!gpu.packed_scratch || gpu.packed_scratch.GetSize() < bytes) {
        ggml_webgpu_create_buffer(gpu.device, gpu.packed_scratch, bytes, wgpu::BufferUsage::Storage, "packed_input");
    }
    auto off = [&](ggml_tensor * t) { return uint32_t(ggml_webgpu_tensor_misalignment(ctx, t) / 4); };
    const std::vector<uint32_t> params = {off(w),
                                          off(x),
                                          ids ? off(ids) : 0,
                                          off(dst),
                                          k,
                                          n,
                                          uint32_t(dst->ne[1]),
                                          count,
                                          uint32_t(x->ne[1]),
                                          uint32_t(x->nb[1] / 4),
                                          uint32_t(x->nb[2] / 4),
                                          ids ? uint32_t(ids->nb[1] / 4) : 0,
                                          uint32_t(dst->nb[1] / 4),
                                          uint32_t(dst->nb[2] / 4),
                                          ids ? uint32_t(w->nb[2] / 4) : 0,
                                          cb};
    const auto weight = ggml_webgpu_make_tensor_bind_group_entry(ctx, 0, w);
    const auto limit = gpu.capabilities.limits.maxComputeWorkgroupsPerDimension;
    uint32_t ax, ay, bx, by;
    // One extra rotate workgroup packs each chunk. Each of the 128 experts can pad its last tile by seven slots.
    const uint32_t chunks = grouped ? CEIL_DIV(count, 1024u) : 0;
    const uint32_t tiles = grouped ? CEIL_DIV(count + chunks * 7u * 128u, 8u) : (dense || (tile && prefill)) ? CEIL_DIV(count, 4u) : count;
    const bool correction = neu && cb == NEU_NF4_CORR && count == 1;
    compute_2d_workgroups(count + chunks + correction, limit, ax, ay);
    compute_2d_workgroups(tiles * (neu ? (n + 31) / 32 : n / 4), limit, bx, by);
    auto result =
        ggml_backend_webgpu_build_multi(ctx, {{rotate,
                                               params,
                                               {weight, ggml_webgpu_make_tensor_bind_group_entry(ctx, 1, x),
                                                ggml_webgpu_make_tensor_bind_group_entry(ctx, 2, ids ? ids : x),
                                                ggml_webgpu_make_bind_group_entry(3, gpu.packed_scratch, 0, bytes)},
                                               {ax, ay}},
                                              {matmul,
                                               params,
                                               {weight, ggml_webgpu_make_bind_group_entry(1, gpu.packed_scratch, 0, bytes),
                                                ggml_webgpu_make_tensor_bind_group_entry(ctx, 2, dst)},
                                               {bx, by}}});
    auto & dispatches = neu ? gpu.neu_dispatches : gpu.tvq_dispatches;
    dispatches += result.num_kernels;
    if (dispatches == 2 || dispatches % 1024 == 0) {
        GGML_LOG_INFO("ggml_webgpu: %s dispatches = %u\n", neu ? "Neutrino" : "TVQ", dispatches);
    }
    return result;
}

static bool qwen_indexer_supports(const ggml_tensor * dst) {
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    // ggml_lightning_indexer fixes Q and weights to F32 and the mask to F16.
    return q->ne[0] == 128 && q->ne[1] == 4 && q->ne[3] == 1 && k->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(q) && ggml_is_contiguous(k) && ggml_is_contiguous(dst->src[2]) &&
           ggml_is_contiguous(dst->src[3]) && ggml_is_contiguous(dst);
}

static webgpu_encoded_op qwen_indexer(webgpu_context & ctx, ggml_tensor * dst) {
    auto & gpu = *ctx->global_ctx;
    auto & pipeline = gpu.qwen_indexer;
    if (!pipeline.pipeline) {
        pipeline = ggml_webgpu_create_pipeline(gpu.device, qwen_indexer_src, "qwen_indexer");
    }
    const uint32_t count = ggml_nelements(dst);
    uint32_t x, y;
    compute_2d_workgroups(CEIL_DIV(count, 4u), gpu.capabilities.limits.maxComputeWorkgroupsPerDimension, x, y);
    std::vector<uint32_t> params;
    std::vector<wgpu::BindGroupEntry> bindings;
    for (uint32_t i = 0; i < 5; ++i) {
        auto * t = i == 4 ? dst : dst->src[i];
        params.push_back(ggml_webgpu_tensor_misalignment(ctx, t) / ggml_type_size(t->type));
        bindings.push_back(ggml_webgpu_make_tensor_bind_group_entry(ctx, i, t));
    }
    params.push_back(dst->ne[0]);
    params.push_back(count);
    return ggml_backend_webgpu_build(ctx, pipeline, std::move(params), std::move(bindings), x, y);
}

// Inkling Mini decode: fuse right padding, relative projection and sink subtraction.
static std::optional<webgpu_encoded_op> inkling_bias(webgpu_context & ctx, ggml_cgraph * graph, int idx, int & num_ops) {
    auto ** n = graph->nodes + idx;
    // ggml_can_fuse requires equal shapes, but this projection changes the shape.
    if (idx + 3 > graph->n_nodes || n[1]->op != GGML_OP_MUL_MAT || n[2]->op != GGML_OP_SUB ||
        !(n[0]->flags & n[1]->flags & n[2]->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        !ggml_node_has_n_uses(graph, idx, 1) || !ggml_node_has_n_uses(graph, idx+1, 1) ||
        n[1]->src[0] != n[0] || n[2]->src[0] != n[1] ||
        n[0]->op_params[3] != 1 || n[0]->op_params[8] != 0 || !ggml_is_matrix(n[0])) return std::nullopt;
    auto * w = n[0]->src[0];
    auto * x = n[1]->src[1];
    auto * sink = n[2]->src[1];
    auto * dst = n[2];
    if (w->ne[0] != 16 || w->ne[1] != 1024 || n[0]->ne[0] != 16 || n[0]->ne[1] != 1025 ||
        x->ne[0] != 16 || x->ne[1] != 24 || sink->ne[0] != 1 || sink->ne[1] != 24 ||
        dst->ne[0] != 1025 || dst->ne[1] != 24) return std::nullopt;
    auto & gpu = *ctx->global_ctx;
    std::vector<uint32_t> params;
    std::vector<wgpu::BindGroupEntry> entries;
    for (auto * t : {w, x, sink, dst}) {
        if (!ggml_is_matrix(t) || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return std::nullopt;
        for (auto * prev : {w, x, sink, dst}) {
            if (prev == t) break;
            if (ggml_webgpu_tensor_binding_overlap(ctx->global_ctx, prev, t)) return std::nullopt;
        }
        const uint32_t size = (t == w || t == x) ? 16 : 4;
        const auto offset = ggml_webgpu_tensor_misalignment(ctx, t);
        if (offset % size) return std::nullopt;
        params.push_back(offset / size);
        entries.push_back(ggml_webgpu_make_tensor_bind_group_entry(ctx, entries.size(), t));
    }
    if (!gpu.inkling_bias.pipeline) gpu.inkling_bias = ggml_webgpu_create_pipeline(gpu.device, inkling_bias_src, "inkling_bias");
    num_ops = 3;
    return ggml_backend_webgpu_build(ctx, gpu.inkling_bias, params, entries, 8, 24);
}
