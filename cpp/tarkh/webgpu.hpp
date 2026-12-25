#include "tvq.h"
#include "tvq-wgsl.hpp"

static bool tvq_supports(const ggml_tensor * dst) {
    const auto * w = dst->src[0];
    const auto * x = dst->src[1];
    return (!tvq_mixed(w->type) || (dst->op == GGML_OP_MUL_MAT_ID && w->ne[2] == 160)) &&
           x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && x->nb[0] == 4 &&
           dst->nb[0] == 4 && dst->ne[3] == 1 && w->ne[0] <= 8192 && w->ne[1] % 4 == 0 &&
           (dst->op != GGML_OP_MUL_MAT_ID || dst->src[2]->nb[0] == 4);
}

static webgpu_encoded_op tvq_encode(webgpu_context & ctx, ggml_tensor * dst) {
    auto * w = dst->src[0];
    auto * x = dst->src[1];
    auto * ids = dst->op == GGML_OP_MUL_MAT_ID ? dst->src[2] : nullptr;
    auto & gpu = *ctx->global_ctx;
    if (!gpu.tvq_rotate.pipeline) {
        gpu.tvq_rotate = ggml_webgpu_create_pipeline(gpu.device, tvq_rotate_src, "tvq_rotate");
    }
    const bool mixed = tvq_mixed(w->type);
    const uint32_t cb = mixed ? 0 : tvq_codebook_bytes(w->type);
    auto & matmul = mixed ? gpu.tvq_mixed_matmul : gpu.tvq_matmul[w->type - WLLAMA_TVQ2];
    if (!matmul.pipeline) {
        std::vector<wgpu::ConstantEntry> constants(1);
        constants[0].key = "codebook_bytes";
        constants[0].value = cb;
        matmul = ggml_webgpu_create_pipeline(gpu.device, tvq_matmul_src, "tvq_matmul", constants);
    }
    const uint32_t count = dst->ne[1] * dst->ne[2];
    const uint32_t k = w->ne[0], n = w->ne[1];
    const size_t bytes = size_t(count) * (k + 2) * 4;
    if (!gpu.tvq_scratch || gpu.tvq_scratch.GetSize() < bytes) {
        ggml_webgpu_create_buffer(gpu.device, gpu.tvq_scratch, bytes, wgpu::BufferUsage::Storage, "tvq_input");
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
    compute_2d_workgroups(count, limit, ax, ay);
    compute_2d_workgroups(count * (n / 4), limit, bx, by);
    auto result =
        ggml_backend_webgpu_build_multi(ctx, {{gpu.tvq_rotate,
                                               params,
                                               {weight, ggml_webgpu_make_tensor_bind_group_entry(ctx, 1, x),
                                                ggml_webgpu_make_tensor_bind_group_entry(ctx, 2, ids ? ids : x),
                                                ggml_webgpu_make_bind_group_entry(3, gpu.tvq_scratch, 0, bytes)},
                                               {ax, ay}},
                                              {matmul,
                                               params,
                                               {weight, ggml_webgpu_make_bind_group_entry(1, gpu.tvq_scratch, 0, bytes),
                                                ggml_webgpu_make_tensor_bind_group_entry(ctx, 2, dst)},
                                               {bx, by}}});
    gpu.tvq_dispatches += result.num_kernels;
    if (gpu.tvq_dispatches == 2 || gpu.tvq_dispatches % 1024 == 0) {
        GGML_LOG_INFO("ggml_webgpu: TVQ dispatches = %u\n", gpu.tvq_dispatches);
    }
    return result;
}
