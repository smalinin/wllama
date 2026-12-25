#pragma once

// Private tensor IDs after the last tensor in the pinned llama-arch.h.
constexpr auto NEU_REC_NORM = static_cast<llm_tensor>(LLM_TENSOR_OUTPUT_LEXICAL + 1);
constexpr auto NEU_DRAFT_EMBD = static_cast<llm_tensor>(LLM_TENSOR_OUTPUT_LEXICAL + 2);
