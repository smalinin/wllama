#pragma once

// Private GGML ids, only for the in-memory shards in src/tarkh.ts.
#define WLLAMA_TVQ2 136
#define WLLAMA_TVQ25 137
#define WLLAMA_TVQ3 138
#define WLLAMA_TVQ4 139
#define WLLAMA_TVQ_MIX56 140
#define WLLAMA_TVQ_MIX80 141

static inline bool is_tvq(int type) { return type >= WLLAMA_TVQ2 && type <= WLLAMA_TVQ_MIX80; }

static inline bool tvq_mixed(int type) { return type == WLLAMA_TVQ_MIX56 || type == WLLAMA_TVQ_MIX80; }

static inline int tvq_codebook_bytes(int type) { return type == WLLAMA_TVQ4 ? 16 : 32 << (type - WLLAMA_TVQ2); }
