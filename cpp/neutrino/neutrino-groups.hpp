#pragma once

static constexpr uint32_t neutrino_batch = 256;

// The arena belongs to this context. Each graph starts at slot zero.
struct neutrino_group {
    wgpu::ComputePipeline pipeline;
    std::vector<wgpu::BindGroupEntry> entries;
    wgpu::BindGroup group;
    size_t offset = 0;

    bool matches(const webgpu_dispatch_desc & d, size_t param_offset) const {
        if (offset != param_offset || pipeline.Get() != d.pipeline.pipeline.Get() ||
            entries.size() != d.bind_group_entries.size()) return false;
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto & a = entries[i];
            const auto & b = d.bind_group_entries[i];
            if (!b.buffer || a.nextInChain || b.nextInChain || a.textureView || b.textureView ||
                a.sampler || b.sampler || a.binding != b.binding ||
                a.buffer.Get() != b.buffer.Get() || a.offset != b.offset || a.size != b.size) return false;
        }
        return true;
    }
};
