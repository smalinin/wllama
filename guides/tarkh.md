# MiniCPM5 Tarkh-v2 and v2-L in Chrome and Firefox

Choose one local model for WebGPU or WASM CPU.

| File | Bytes | Attention and dense layers | Routed experts |
| --- | ---: | --- | --- |
| `MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh` | 4,342,055,296 | TVQ3 | TVQ2 or TVQ2.5 per layer |
| `MiniCPM5-15B-A2.5B-Tarkh-v2-L.tarkh` | 6,068,018,048 | TVQ4 | TVQ2.5 and TVQ4 within each layer |

The loader reads tensor formats from the manifest. Both files work without conversion.
Use the JavaScript and WASM from the same local build. The published 4.1.0 WASM lacks the TVQ kernels.
Both checkpoints support tool calls. The optional draft examples below were tested with v2 only.

## Try it

Run the following commands at the repository root with the pinned llama.cpp submodule, Docker and Node.js installed.

```sh
npm ci
SKIP_COMPAT=1 npm run build:wasm
npm run build
npm run serve:mt
```

Open [the basic demo](http://localhost:8080/examples/basic/) in desktop Chrome or Firefox.
Choose WebGPU or WASM CPU before picking the file. Reload the page to switch devices.
The multithreaded server sets the COOP and COEP headers needed by SharedArrayBuffer.
CPU inference uses multiple RPC workers, each with its own wasm32 memory.
Use a browser with JSPI and SIMD. A WebGPU adapter must expose shader-f16.
When WebGPU is unavailable, the demo can fall back to CPU.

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
    max_tokens: 32, temperature: 0,
  });
  console.log(reply.choices[0].message.content);
} finally {
  await w.exit();
}
```

A direct URL ending in .tarkh can also be passed to loadModelFromUrl with the same options.
This path needs sufficient origin storage for the original checkpoint.

## Tool calls

Open the [tools demo](http://localhost:8080/examples/tools/), choose a device and pick either .tarkh file. Try the weather prompt. The demo uses simulated weather data.

Pass OpenAI function definitions to `createChatCompletion`. The MiniCPM5 template and llama.cpp handle the XML format internally.
The application validates and runs each function, then sends its result back with the matching call ID.
Use a context large enough for the definitions, history, results and answer. Try `n_ctx: 2048` for the demo.

```js
// After loadModel, before w.exit()
const messages = [{ role: 'user', content: 'Use get_weather for Paris.' }];
const request = {
  messages,
  tools: [{
    type: 'function',
    function: {
      name: 'get_weather',
      description: 'Look up the current weather for a city.',
      parameters: {
        type: 'object',
        properties: { city: { type: 'string' } },
        required: ['city'],
      },
    },
  }],
  chat_template_kwargs: { enable_thinking: false },
  temperature: 0,
  max_tokens: 96,
};
const { message } = (await w.createChatCompletion(request)).choices[0];
messages.push(message);
for (const call of message.tool_calls ?? []) {
  const { city } = JSON.parse(call.function.arguments);
  if (call.function.name !== 'get_weather' || typeof city !== 'string')
    throw new Error('Invalid weather call');
  messages.push({
    role: 'tool',
    tool_call_id: call.id,
    content: JSON.stringify({ city, temperature_c: 17, conditions: 'sunny' }),
  });
}
if (message.tool_calls?.length) {
  const answer = await w.createChatCompletion({ ...request, tool_choice: 'none' });
  console.log(answer.choices[0].message.content);
} else {
  console.log(message.content);
}
```

The default `tool_choice` is `'auto'`. Use `'required'` to request a call or `{ type: 'function', function: { name: 'get_weather' } }` to select one function.
For streaming, collect `delta.tool_calls` by index and concatenate argument fragments before parsing JSON. See `examples/tools/index.html`.

## Firefox on Linux

The WebGPU test used Firefox 162 with `dom.webgpu.enabled` set to true in a temporary profile.
Check that the log shows `WebGPU model buffer` and increasing `TVQ dispatches`. A CPU fallback uses RPC workers instead.
The worker uses a 1x1 RGBA canvas to poll pending GPU work and submits long runs of uploads in batches.
If you applied the earlier local workaround that disabled canvas polling, remove it before rebuilding.
Reload the demo after updating the JS bundle.

## Optional DSpark draft

Select the .tarkh and minicpm5-15b-dspark-tarkh-q4-hot16k.dspk files together in the basic demo. File order does not matter.
Choose the .tarkh file alone for ordinary generation. Use only one draft at a time.

```js
await w.loadModel([targetFile, dsparkFile], {
  n_gpu_layers: 999, // use 0 for WASM CPU
  n_threads: 6, n_ctx: 512, n_batch: 32, n_ubatch: 32,
  spec_draft_n_max: 2,
  spec_draft_p_min: 0.4,
});
```

You can also pass the .dspk Blob as spec_draft_model or use `w.loadModelFromUrl({ url: targetUrl, draftUrl: dsparkUrl }, options)`.
The adapter selects draft-dspark automatically. The default limit is two proposed tokens per step. Set spec_draft_n_max from 1 to 7 to change it.
The confidence threshold spec_draft_p_min defaults to 0.4. A step can yield no proposals and still cost a draft pass.
On WASM CPU the draft stays in the main worker by default.

This adapter accepts the DSPK0001 Hot-16K file (274,692,476 bytes). It reads target layers 2, 8, 14, 20 and 26 and uses the rank-256 Markov head.
The loader selects 16,384 rows of the target output matrix and keeps their original TVQ4 weights and scales.
The target verifies proposals through llama.cpp. This path does not use Tarkh's adaptive SpecGuard or ring KV cache.
Compare speed and output on your own prompts. Short code and number sequences can benefit on WebGPU while prose and CPU generation can slow down.
Even greedy output can differ from ordinary generation.

## Optional EAGLE-3 draft

Select the .tarkh and minicpm5-15b-eagle3-tarkh-v2.pack files together in the basic demo. File order does not matter.
Supply only the .tarkh file to disable speculative decoding. Benchmark both modes on your own prompts since verification can cost more than it saves.

For local files, pass both to loadModel or supply the pack as spec_draft_model.

```js
await w.loadModel([targetFile, eaglePack], {
  n_gpu_layers: 999, // use 0 for WASM CPU
  n_threads: 6, n_ctx: 512, n_batch: 32, n_ubatch: 32,
  spec_draft_n_max: 1,
});
const result = await w.createCompletion({
  prompt: 'Once upon a time in a distant kingdom,',
  temperature: 0, max_tokens: 32,
});
console.log(result.timings.draft_n, result.timings.draft_n_accepted);
```

For cached downloads use `w.loadModelFromUrl({ url: targetUrl, draftUrl: packUrl }, options)`.
The runtime detects draft-eagle3 and uses llama.cpp's linear speculative decoding. The target verifies each proposal.
The default for this pack is one proposal per step. Set spec_draft_n_max to try longer chains.
In CPU mode the small draft stays in the main worker by default. Override placement with spec_draft_ngl.
The timings report proposed and accepted tokens when at least one proposal was verified.

The adapter accepts the MiniCPM5 v2 QE3Q4001 layout with ordinary Q4_0 blocks or the Q4PACK4R footer.
It converts the 8192 shortlist IDs to the target vocabulary mapping, unpacks tiles and interleaves Q/K rows for RoPE.
The draft shares the target embeddings and reads layer inputs 1, 13 and 25.
A build-time change in eagle3.cpp recognizes the extra projection and RMSNorm before attention. Standard GGUF EAGLE-3 models keep their original graph.

## Verify the backend

```sh
node scripts/test-tarkh.mjs /path/to/MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh both
node scripts/test-tarkh.mjs /path/to/MiniCPM5-15B-A2.5B-Tarkh-v2-L.tarkh both
node scripts/test-tarkh.mjs /path/to/MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh both /path/to/minicpm5-15b-dspark-tarkh-q4-hot16k.dspk 2
node scripts/test-tarkh.mjs /path/to/MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh both /path/to/minicpm5-15b-eagle3-tarkh-v2.pack
```

Use cpu or gpu in place of both to test one backend. The optional final number sets the draft limit.
The test opens a temporary Chrome profile, uses a local file picker and checks both text completion and a Russian chat turn.
Without a draft it also checks a weather tool call, its JSON arguments and the response to a simulated result.
It then runs four 32-token greedy completions with the prompt cache disabled. Each RESULT line contains JSON with timings and text.
With a draft, the test also checks that the target accepted at least one proposal across the four runs.
It fails if WebGPU silently falls back to WASM. On Linux the test requests Vulkan and enables
the experimental Dawn toggle vulkan_enable_f16_on_nvidia for that Chrome instance.
The device log and TVQ dispatch counter show that the WebGPU backend ran.
The upstream model buffer log uses a 32-bit total which can wrap above 4 GiB.

## Layout

src/tarkh.ts reads TARKH001 metadata and constructs virtual GGUF shards for the existing async loader.
File offsets use JavaScript numbers checked against the source size.
The loader separates Q and gate per head, splits gate_up, and groups 160 experts by projection.
Embedding bytes are rebased to signed Q8_0 and the original scale is repeated across blocks.
The file contains no chat template, so the loader supplies a plain-text MiniCPM5 template.

Private type ids 136 through 141 are local to this build. Never persist these views as standard GGUF.
Each matrix stores an FP32 unit, signed codebook, U16 permutation, sign bits, FP16 row scales,
and packed strips of four rows. Uniform tensors reserve four extra bytes per 256 weights
for matrix headers and padding. Their experts have a fixed stride.

In v2-L, each routed projection starts with 160 little-endian U32 byte offsets relative to the tensor.
Bit zero marks a TVQ4 expert. Clear it to locate the matrix. The other experts use TVQ2.5.
Only the end of the tensor has padding. Type 140 reserves 100 bytes per 256 weights for layers
with 56 TVQ4 experts. Type 141 reserves 108 bytes for layers with 80 TVQ4 experts.
Both backends use the original expert IDs and evaluate only the selected experts.

The SIMD and WGSL kernels rotate the input in blocks of 256 and quantize activations to INT8.
Model weights stay in TVQ2, TVQ2.5, TVQ3 or TVQ4 throughout inference.
WebGPU uses four radix-4 Hadamard stages per block. Each of the 64 lanes processes four values.
WebGPU caches one matrix multiplication pipeline per uniform format with a fixed codebook size.
The mixed pipeline reads the format of the selected expert from the index.

cpp/tarkh/patch.cmake adapts five source files in the build directory.
Recheck the private ids, the insertion points and the two backend tests when updating llama.cpp.
