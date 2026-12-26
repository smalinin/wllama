# Neutrino 2 packed GGUF

Select `neutrino-2-packed.gguf` (5,230,669,216 bytes) in the [local basic demo](http://localhost:8080/examples/basic/). Use this checkout's JS and WASM together. The standard npm WASM does not contain these kernels.

## Build and run

From the repository root with the pinned llama.cpp submodule, Docker and Node.js installed, run

```sh
npm ci
SKIP_COMPAT=1 npm run build:wasm
npm run build
npm run serve:mt
```

Choose WebGPU or WASM CPU before selecting the model. WebGPU requires an adapter with `shader-f16`. Check the log for `Neutrino dispatches`. On Linux, Firefox may need `dom.webgpu.enabled` set to true in `about:config`.

For CPU inference, use multiple threads and serve the page with COOP and COEP headers as in `serve:mt`. The loader uses RPC workers with separate wasm32 memories. Both modes require a browser with JSPI and SIMD.

## JavaScript

```js
import { Wllama } from '/esm/index.js';

const w = new Wllama({ default: '/esm/wasm/wllama.wasm' });
w.setCompat(null);
try {
  const file = document.querySelector('input[type=file]').files[0];
  await w.loadModel([file], {
    n_ctx: 512, n_batch: 256, n_ubatch: 256, n_threads: 6,
    n_gpu_layers: 999, // use 0 for WASM CPU
  });
  const reply = await w.createChatCompletion({
    messages: [{ role: 'user', content: 'What is the capital of France?' }],
    chat_template_kwargs: { enable_thinking: false },
    temperature: 0, max_tokens: 32,
  });
  console.log(reply.choices[0].message.content, reply.timings);
} finally {
  await w.exit();
}
```

For longer prompts on WebGPU, try `n_batch: 256` and `n_ubatch: 256` if memory allows. For batches of at least 32 tokens, the expert kernel groups up to eight inputs per set of decoded weights. On devices with packed integer dot products, the NF4 and NF5 kernels process four inputs at a time. Smaller batches and single-token generation use the original kernel.

## Quantized KV cache

In the basic demo, select **Q8_0** or **Q4_0** under **KV cache** before picking the local GGUF. The default for Neutrino is F16. In JavaScript, set both cache types when loading the model.

```js
await w.loadModel([file], {
  n_gpu_layers: 999, // use 0 for WASM CPU
  n_ctx: 2048, n_batch: 256, n_ubatch: 256,
  cache_type_k: 'q8_0',
  cache_type_v: 'q8_0',
});
```

Use `'q4_0'` for both fields to save more memory. Leave `flash_attn` on automatic. The runtime requires Flash Attention to allocate a quantized V cache. If the WebGPU adapter cannot run the Flash Attention kernel, Neutrino reads V into a temporary buffer on the GPU for regular attention. The cache stays quantized. If memory is tight during prefill, reduce `n_ubatch`.

With 2048 context tokens, the full and sliding-window KV buffers together use 384 MiB for F16, 204 MiB for Q8_0 or 108 MiB for Q4_0. These figures exclude weights and temporary buffers. Check both `llama_kv_cache` entries in the log to verify the K and V formats.

## Optional recurrent draft

In the basic demo select both `neutrino-2-packed.gguf` and `neutrino-2-draft.gguf` (244,742,592 bytes). File order does not matter. Select only the main file to turn speculative decoding off.

```js
await w.loadModel([model, draft], {
  n_gpu_layers: 999, n_threads: 6,
  n_ctx: 512, n_batch: 32, n_ubatch: 32,
  spec_draft_n_max: 3,
});
const reply = await w.createCompletion({
  prompt: 'def fibonacci(n):\n    if n <= 1:\n        return n\n    return',
  temperature: 0, max_tokens: 32,
});
console.log(reply.timings?.draft_n, reply.timings?.draft_n_accepted);
```

You can also pass the draft Blob as `spec_draft_model` or use `w.loadModelFromUrl({ url: targetUrl, draftUrl }, options)`. The loader detects the recurrent DFlash tensors and selects the DSpark driver. The draft reads target states at layer visits 18, 30, 42 and 48. It proposes tokens greedily and the target verifies them with the requested sampler.

Leave `spec_draft_p_min` at zero. This head has no confidence output. The default limit is three proposals per step. Use `spec_draft_n_max` from 1 to 7 to change it. With `n_gpu_layers: 0` the draft stays on the main CPU worker by default.

Compare `draft_n_accepted` with `draft_n` and check `predicted_per_second` on your own prompts. A draft can speed up repetitive text and code. Low acceptance or slow batch verification can make it slower than the target alone.

## Images

Load the main file and one of `mmproj-Q8_0.gguf` or `mmproj-BF16.gguf` together. Both projectors were tested in Chrome with WebGPU and a 640 by 640 PNG. The following example uses three local File objects for the main model, the projector and the image.

```js
await w.loadModel([model, projector], {
  n_gpu_layers: 999, n_ctx: 1024, n_batch: 512, n_ubatch: 512, n_threads: 6,
});
const reply = await w.createChatCompletion({
  messages: [{
    role: 'user',
    content: [
      { type: 'image', data: await image.arrayBuffer() },
      { type: 'text', text: 'What color is the image?' },
    ],
  }],
  chat_template_kwargs: { enable_thinking: false },
  temperature: 0, max_tokens: 32,
});
```

## Format

The loader detects `inkling2_loop` with `nf_table`. It maps the original single file to virtual GGUF shards and keeps the matrix data compressed. It expands two small trellis codebooks and inverts the output row permutation during loading. The private types are only for these in-memory shards.

The graph uses 24 sets of weights across 48 layer visits. The kernels implement the signed Hadamard rotation, NF attention projections with optional rank-32 corrections, variable-rate trellis experts and the mixed output projection. See [the port license](../cpp/neutrino/LICENSE-neutrino2).
