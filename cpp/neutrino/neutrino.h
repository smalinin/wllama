#pragma once

// Private types for the virtual GGUF shards in src/neutrino.ts.
#define NEU_NF4 124
#define NEU_NF4_CORR 125
#define NEU_NF5 126
#define NEU_OUTPUT 127
#define NEU_TB_MIN 128
#define NEU_TB_MAX 133

static inline bool is_neutrino(int type) { return type >= NEU_NF4 && type <= NEU_TB_MAX; }
