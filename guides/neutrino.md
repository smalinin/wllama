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
    n_ctx: 512, n_batch: 32, n_ubatch: 32, n_threads: 6,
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

Use the main file alone for text generation. The optional `neutrino-2-draft.gguf` recurrent draft is outside this implementation.
