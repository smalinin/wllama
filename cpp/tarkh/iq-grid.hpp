#pragma once

#include <cstring>
#include "iq-tables.hpp"

// Large WGSL constant arrays are slow with a different index per lane.
// Store the same words in a read-only buffer for the lifetime of the pipeline.
struct iq_grid {
    wgpu::Buffer buffer;
    size_t bytes = 0;

    void init(wgpu::Device & device, ggml_type type, std::string & code, uint32_t binding) {
        const char * name;
        const uint32_t * data;
        switch (type) {
            case GGML_TYPE_IQ1_M:
            case GGML_TYPE_IQ1_S:   name = "iq1_grid";    data = iq1_grid;    bytes = sizeof(iq1_grid);    break;
            case GGML_TYPE_IQ2_XXS: name = "iq2xxs_grid"; data = iq2xxs_grid; bytes = sizeof(iq2xxs_grid); break;
            case GGML_TYPE_IQ2_XS:  name = "iq2xs_grid";  data = iq2xs_grid;  bytes = sizeof(iq2xs_grid);  break;
            case GGML_TYPE_IQ2_S:   name = "iq2s_grid";   data = iq2s_grid;   bytes = sizeof(iq2s_grid);   break;
            case GGML_TYPE_IQ3_XXS: name = "iq3xxs_grid"; data = iq3xxs_grid; bytes = sizeof(iq3xxs_grid); break;
            case GGML_TYPE_IQ3_S:   name = "iq3s_grid";   data = iq3s_grid;   bytes = sizeof(iq3s_grid);   break;
            default: return;
        }

        // The backend binds the uniform buffer after all storage buffers.
        const std::string slot = "@binding(" + std::to_string(binding) + ")";
        const auto params = code.find(slot + " var<uniform> params:");
        const auto start = code.find(std::string("const ") + name + " =");
        const auto end = code.find(';', start);
        if (params == std::string::npos || end == std::string::npos || end >= params) return;

        wgpu::BufferDescriptor desc = {};
        desc.label = name;
        desc.size = bytes;
        desc.usage = wgpu::BufferUsage::Storage;
        desc.mappedAtCreation = true;
        buffer = device.CreateBuffer(&desc);
        std::memcpy(buffer.GetMappedRange(), data, bytes);
        buffer.Unmap();
        code.replace(params, slot.size(), "@binding(" + std::to_string(binding + 1) + ")");
        code.replace(start, end - start + 1, "@group(0) " + slot + " var<storage, read> " + name + ": array<u32>;");
    }
};
