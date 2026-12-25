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
    return (!tvq_mixed(w->type) || (dst->op == GGML_OP_MUL_MAT_ID && w->ne[2] == 160)) &&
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
    const bool mixed = tvq_mixed(w->type);
    const uint32_t cb = neu ? uint32_t(w->type) : mixed ? 0 : tvq_codebook_bytes(w->type);
    const uint32_t count = dst->ne[1] * dst->ne[2];
    const bool grouped = neu && ids && count >= 256 && (w->ne[0] == 1152 || w->ne[0] == 2304);
    const bool dense = neu && cb >= NEU_NF4 && cb <= NEU_NF5 && count >= 32 && gpu.capabilities.supports_dot_product;
    auto & rotate = neu ? gpu.neu_rotate : gpu.tvq_rotate;
    auto & matmul = neu ? (dense ? gpu.neu_dense : grouped ? gpu.neu_grouped : gpu.neu_matmul)
                        : (mixed ? gpu.tvq_mixed_matmul : gpu.tvq_matmul[w->type - WLLAMA_TVQ2]);
    if (!rotate.pipeline) {
        rotate = ggml_webgpu_create_pipeline(gpu.device, neu ? neu_rotate_src : tvq_rotate_src,
                                             neu ? "neu_rotate" : "tvq_rotate");
    }
    if (!matmul.pipeline) {
        if (dense) {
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
    const size_t bytes = size_t(count) * (neu ? 3 * k + 64 : k + 2) * 4;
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
    const uint32_t tiles = grouped ? CEIL_DIV(count + chunks * 7u * 128u, 8u) : dense ? CEIL_DIV(count, 4u) : count;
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
