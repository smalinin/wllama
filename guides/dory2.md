# NVIDIA Nemotron Labs Dory2.0 4B

Use one [Dory2 GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) at a time. Both Q4_K_M and Q8_0 contain a chat template and default to four passes. Each pass runs the same 24 recurrent layers. The model also has 14 input layers and 14 output layers. Two passes run 76 layers in total, four run 124. Both configurations load the same 52 physical layers.

## Browser demo

Build from this checkout with the pinned llama.cpp submodule, Docker and Node.js.

```sh
npm ci
SKIP_COMPAT=1 npm run build:wasm
npm run build
npm run serve:mt
```

Open the [basic demo](http://localhost:8080/examples/basic/). Select WebGPU or WASM CPU and choose **Dory2 passes** before picking a local GGUF. Leave **KV cache** at its default for F16. Reload the page to change the pass count. The basic demo uses raw text completion.

Use a browser with JSPI and SIMD. WebGPU requires an adapter with shader-f16. For the larger Q8_0 file on CPU, serve the page with the COOP and COEP headers as in `serve:mt` so wllama can use multiple WASM workers.

## Chat

```js
import { Wllama } from '/esm/index.js';

const w = new Wllama({ default: '/esm/wasm/wllama.wasm' });
w.setCompat(null);
try {
  const file = document.querySelector('input[type=file]').files[0];
  await w.loadModel([file], {
    n_gpu_layers: 999, // use 0 for WASM CPU
    n_threads: 6,
    n_ctx: 1024,
    n_batch: 128,
    n_ubatch: 128,
    n_parallel: 1,
    kv_overrides: { 'dory2.num_loops': 'int:2' },
  });
  const reply = await w.createChatCompletion({
    messages: [{ role: 'user', content: 'What is the capital of France?' }],
    chat_template_kwargs: { enable_thinking: false },
    temperature: 0,
    max_tokens: 32,
  });
  console.log(reply.choices[0].message.content, reply.timings);
} finally {
  await w.exit();
}
```

For four passes, use `'int:4'` or omit `kv_overrides` to read the GGUF default. Check `print_info: n_layer_all` in the logs for 76 or 124. The API reports 52 physical layers in either case. The pass count and the chat template's thinking mode are independent.

## Implementation

The Dory2 graph and rectangular Gated Delta Net changes come from the Dory2 llama.cpp fork at `c7a200958`. The WebGPU kernel uses 64 key components and 32 value components per head. The recurrent state is separate for each pass. CMake applies `cpp/dory2/runtime.patch` to a private build copy of llama.cpp. The submodule stays at the wllama revision.
