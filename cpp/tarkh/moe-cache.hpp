#pragma once

#include <cstdint>
#include <string>

// One model per worker. Count distinct (layer, expert) lookups in each ubatch.
struct ggml_tensor;
struct llama_model;
namespace wllama_moe {
bool required_from(const llama_model & model, uint32_t first);
void preload(const ggml_tensor * tensor);
inline uint64_t ram_bytes = 0;
inline bool in_ram = false;
inline std::string resident;
inline uint32_t resident_mib = 0;
inline uint32_t max_batch = 32;
struct counters {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t bytes = 0;
};
inline counters totals;
}
