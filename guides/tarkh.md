# Tarkh in the browser

## Qwen4-35B-A3B GSQ-RCO IQ2_S GGUF

Select both GGUF shards from one variant in Basic, Tools or Multimodal. Either file order works.
The loader splits the first file into virtual GGUF shards and reads the PLE tensor from the second file in the worker.
It uses the GGUF headers to detect the format and the wllama Qwen4 template for chat and tools. Keep both original files.

| PLE variant | GGML type | Bytes per row | Preloaded RAM |
| --- | --- | ---: | ---: |
| `PLE_Q1` | Q1_0 | 18 | 2.68 GiB |
| `PLE_PTQ1_MSE` | PTQ1_0 | 28 | 4.17 GiB |
| `PLE_Q2_MSE` | Q2_0 | 36 | 5.36 GiB |

```js
await wllama.loadModel([firstGguf, secondGguf], {
  n_gpu_layers: 999,
  n_threads: 6,
  n_ctx: 4096,
  ple_in_ram: true,
});
```

With all layers and experts on WebGPU, the three split GGUF variants default to `n_batch: 1024` and `n_ubatch: 1024`.
Set both to 512 to reduce the compute buffer by about 160 MiB at a context size of 4096.
The WebGPU model buffer uses about 12.0 GiB for all three variants. Allow extra VRAM for the context and compute buffers.
The PLE stays outside the WASM heap and GPU weight buffers. Set `ple_in_ram: false` to read rows on demand.
The indexer defaults to the GGUF value of 2048. Set `indexer_top_k: 4096` to increase the budget.
For CPU use `n_gpu_layers: 0` with cross-origin isolation and multiple threads for RPC workers.

### Optional built-in MTP

All three IQ2_S variants include a prediction layer. Use both original shards.
The [Qwen4 example](../examples/qwen4-config.mjs) selects the batch size, KV precision and expert cache budget for one WebGPU sequence.

```js
// From examples/basic, examples/tools or examples/multimodal
import { qwen4Config } from '../qwen4-config.mjs';

const options = qwen4Config(12, 128, true);
await wllama.loadModel([firstGguf, secondGguf], options);
```

Pass the VRAM budget in GiB, the context length in units of 1024 tokens and an optional boolean for MTP (default `false`).
Use 64, 128 or 256 for cards with at least 8 GiB. The 24 GiB profile also supports 512 and 1024.
The helper uses the largest matching profile within the budget. It does not check free GPU memory. Leave room for other tabs and applications.
The profiles were tested with short prompts at each configured context length. Filling the window can use more memory.

With MTP enabled, the example sets `spec_type: 'draft-mtp'` and `spec_draft_n_max: 2` and reserves space for the prediction layer by reducing the expert cache or batch size where needed.
The Qwen4 draft uses the same KV format when K and V are both `q8_0` or both `q4_0`.
Its KV and indexer buffers add 85 MiB per 64K tokens for Q8_0 or 45 MiB for Q4_0, plus about 464 MiB of weights and additional working memory.
WebGPU can verify up to four proposals plus the current token in one vector batch. Try four proposals for repetitive output such as structured records.

Compare `timings.predicted_per_second` and total request time on your prompts. The ratio `timings.draft_n_accepted / timings.draft_n` shows how often the target accepts a proposal.
Speed depends on the prompt. Even at temperature zero, batch verification can change the text. Omit both options to disable MTP.

### Cache routed experts in WebGPU

To reduce VRAM use on the split IQ2_S GGUF models, keep the routed weights in worker RAM and upload missing experts to a WebGPU cache. The default still keeps all weights on the GPU with full offload.

```js
await wllama.loadModel([firstGguf, secondGguf], {
  n_gpu_layers: 999,
  n_ctx: 4096,
  n_batch: 512,
  n_ubatch: 512,
  cache_type_k: 'q8_0',
  cache_type_v: 'q8_0',
  ple_in_ram: true,
  moe_experts_in_ram: true,
  moe_cache_mib: 4096,
});
```

- The cache budget covers only routed experts. Allow another 2.62 GiB of VRAM for other model weights, plus KV, compute and browser buffers.
- The worker holds up to 9.39 GiB of routed weights outside the WASM heap. Subtract the size of any whole layers kept on the GPU. Add the PLE size above when preloading it. Set `moe_disk: true` instead of `moe_experts_in_ram` to read misses from the files.
- Use WebGPU with async file reads and a positive cache budget. Leave `moe_cpu` and RPC workers off.
- With RAM experts, the default microbatch cap is 32 to favor generation. The example requests 512 for faster prefill. This can slow down generation. Large microbatches work when the cache fits all 256 experts of one layer for each active combination of weight types. Try `n_ubatch: 1024` for longer prompts if you have room for a larger compute buffer. A smaller cache or `moe_disk` limits the microbatch to at most 32 tokens.
- Check `wllama.getLoadedContextInfo().n_ubatch` after loading. The runtime can reduce the requested value to fit the smallest group of experts. Changing the microbatch can change the generated text.
- The log shows the fixed layer weights and dynamic cache size separately. Hits, misses and uploaded MiB cover only dynamic layers. A lookup counts each distinct expert once per layer per microbatch. The cache stays warm across requests even with `cache_prompt: false`.
- GPU readbacks and uploads slow down both prefill and generation. Use full offload when it fits.

With all layers on WebGPU, RAM experts and no external draft, the loader can keep all routed experts of some layers on the GPU. It tries the smallest layers first and leaves room for large microbatches when possible. Each fixed layer avoids a GPU readback per microbatch. The built-in MTP layer stays on the GPU outside the target expert cache budget.
`moe_resident_mib` sets the maximum for whole layers **inside** `moe_cache_mib`. Unused space goes to the dynamic cache. Set it to 0 for dynamic caching only.

| Total expert budget | Default maximum for whole layers | Layers kept on GPU (IQ2_S PLE_Q1, microbatch 512) |
| ---: | ---: | ---: |
| 4096 MiB | 2048 MiB | 8 |
| 6144 MiB | 4096 MiB | 19 |
| 8192 MiB | 7168 MiB | 31 |

Without an explicit microbatch above 32, the loader keeps the previous placement policy. It starts keeping whole layers at 6144 MiB and favors the smallest layers. Set `n_ubatch: 32` to use this policy with the example above.

## Qwen4-35B-A3B Tarkh v2 and v2-M

In the [basic demo](../examples/basic/), select the device and KV cache format first.
Select one checkpoint and the PLE table together, in either order. The loader reads the quantization recipe from the header.

- Use `Qwen4-35B-A3B-Tarkh-v2.tarkh` or `Qwen4-35B-A3B-Tarkh-v2-M.tarkh` for the text model and tokenizer.
- Select exactly one PLE file for the n-gram embedding table. Its precision is independent of the text model.

Use the default build with JSPI. For WASM CPU, serve the page with cross-origin isolation
and enable multiple threads. The loader distributes weights across RPC workers.
WebGPU model buffers use about 9.31 GiB for v2 and 8.47 GiB for v2-M. Allow extra space for caches, scratch buffers and the browser.

```js
const files = Array.from(document.querySelector('input[type=file]').files);
await wllama.loadModel(files, {
  n_gpu_layers: 999, // use 0 for WASM CPU
  n_threads: 6, n_ctx: 4096, n_batch: 512, n_ubatch: 512,
  cache_type_k: 'q8_0', cache_type_v: 'q8_0',
});
```

For faster WebGPU prefill, set both batch sizes to 512. The larger microbatch uses more temporary GPU memory, especially for long prompts. To reduce memory use, try `n_batch: 128, n_ubatch: 64`. Changing microbatch size can change the generated text even at temperature zero.

Choose `f16`, `q8_0` or `q4_0` for both caches. Quantized V requires Flash Attention.
K also sets the indexer key format. The 30 recurrent layers keep FP32 state.
One sequence with 4096 cells uses the following cache storage, excluding recurrent state.

| Format | K and V in 10 attention layers | Indexer keys |
| --- | ---: | ---: |
| F16 | 80 MiB | 20 MiB |
| Q8_0 | 42.5 MiB | 10.625 MiB |
| Q4_0 | 22.5 MiB | 5.625 MiB |

The Qwen4 loader defaults to one sequence and one context checkpoint for both Tarkh and split GSQ-RCO GGUF.
The checkpoint lets the recurrent layers return to the last prompt when you regenerate a reply.
It uses about 63 MiB of additional memory for this model and takes time to save.
Set `n_ctx_checkpoints: 0` in `loadModel` to disable it if you only append messages.

Keep `cache_prompt` enabled (the default) and reuse the same Wllama instance.
Append the entire assistant message to the history, including `reasoning_content` and `tool_calls` when present.
When streaming, accumulate `delta.reasoning_content` separately from `delta.content`.
Changing the reasoning mode or tool definitions changes the beginning of the prompt and can require a full prefill.
Check `usage.prompt_tokens_details.cached_tokens` to see how much of the prompt was reused.

By default, the worker preloads all 128 PLE shards for faster prefill (`ple_in_ram: true`). See the extra system RAM per table below.
To reduce memory use, set `ple_in_ram: false` in `loadModel` or uncheck **Preload Qwen4 PLE in RAM** before selecting the files in Basic, Tools or Multimodal.
In this mode, the worker reads rows in parallel and caches up to 4 MiB of packed data plus JS overhead.
In both modes, the table stays outside the WASM heap and GPU weight buffers.
MFlashKV is disabled for both Qwen4 variants.

### Qwen4 PLE files

| Table | Format | Preloaded RAM |
| --- | --- | ---: |
| `qwen4_ple.tarkh` | TVQ2 | 5.07 GiB |
| `qwen4_ple_tvq3.tarkh` | TVQ3 | 7.45 GiB |
| `qwen4_ple_tvq4.tarkh` | TVQ4 | 9.84 GiB |

To build TVQ3 and TVQ4 from the split `Qwen4-35B-A3B-BF16-*.gguf` files, use Python 3.9+ and g++ with OpenMP and `_Float16` on little-endian Linux.
The converter reads `per_layer_token_embd.weight` and the PLE metadata from GGUF. It learns a codebook per format from 4096 rows, then fits an FP16 scale per row. It keeps existing files.

```sh
python3 scripts/convert-qwen4-ple.py /path/to/BF16-directory /path/to/output
```

Allow about 17.3 GiB of free disk space for both files. Use `--bits 3` or `--bits 4` to write only one table.
Load the selected table with the main model in either order. The worker detects the format from the table header.

### Qwen4 attention indexer

Choose **Qwen4 indexer top-k** in Basic, Tools or Multimodal before selecting the model.
The default reads `indexer_budget` from the checkpoint (2048 for both variants). Set `indexer_top_k` to 2048 or 4096 to override it for one load on WebGPU or WASM.
This sets `qwen4exp.attention.indexer.top_k` in the in-memory GGUF. Leave the same key out of `kv_overrides`.

```js
await wllama.loadModel([model, ple], {
  n_ctx: 8192, n_batch: 512, n_ubatch: 512,
  indexer_top_k: 4096,
});
```

The indexer selects blocks of four tokens. A budget of 4096 allows 1024 blocks plus the incomplete tail.
For causal attention up to 2048 tokens both settings cover all visible keys.
The budget does not set the context length or the sampler's `top_k`. A larger budget can increase compute cost and does not guarantee better answers.
To compare both settings on the same prompt of over 4096 tokens, run this test with each budget.

```sh
TARKH_INDEXER_TOP_K=4096 TARKH_LONG=1 node scripts/test-tarkh.mjs /path/to/Qwen4-35B-A3B-Tarkh-v2-M.tarkh gpu /path/to/qwen4_ple.tarkh q8_0
```

### Optional Qwen4 DFlash-2 draft

In Basic or Tools, add `dflash-Qwen4-35B-A3B-Q8_0.gguf` to the two Tarkh files in the same selection.
The loader checks the DFlash-2 projection and selector dimensions. The draft shares the target embedding and output projection.
Use one extra GGUF file per load, either the text draft or the vision projector. Native DF2P packs are unsupported.

```js
await wllama.loadModel([model, ple, draft], {
  n_gpu_layers: 999, n_ctx: 4096, n_batch: 512, n_ubatch: 512,
  cache_type_k: 'q8_0', cache_type_v: 'q8_0',
  spec_draft_n_max: 3,
});
```

You can also pass the draft File as `spec_draft_model` with `[model, ple]`.
The draft runs only when supplied. To compare speeds, leave out the draft and repeat the same requests.
Use `timings.draft_n_accepted / timings.draft_n` when `draft_n` is positive to check acceptance.

```sh
TARKH_DFLASH=/path/to/dflash-Qwen4-35B-A3B-Q8_0.gguf TARKH_K=3 TARKH_LONG=1 node scripts/test-tarkh.mjs /path/to/Qwen4-35B-A3B-Tarkh-v2-M.tarkh gpu /path/to/qwen4_ple.tarkh q8_0
```

### Qwen4 tools and images

In the [tools demo](../examples/tools/), select the same two files. See [Tool calls](#tool-calls)
for the request, processing `message.tool_calls` and returning a result with its `tool_call_id`.
Qwen4 supports `auto`, `none`, `required` and a named function. Thinking is off by default.
To enable it for a request, set `chat_template_kwargs: { enable_thinking: true }`.

In Chrome on WebGPU, a continuously animated loading indicator slowed inference
substantially in the tools demo. Both Qwen4 demos use a text status during generation.

In the [multimodal demo](../examples/multimodal/), select the two Tarkh files and a
Qwen4-35B-A3B vision projector GGUF together, in any order. We tested `mmproj-BF16.gguf`.
The projector adds about 861 MiB of weights and defaults to the same device as the model.
The default context with a projector is 4096 tokens. Images share that budget with text.

Pass all three files to `loadModel` as above. For an image selected as a browser File,
send the encoded bytes in the message. You can also supply `tools` in the same request.

```js
const answer = await wllama.createChatCompletion({
  messages: [{
    role: 'user',
    content: [
      { type: 'image', data: await image.arrayBuffer() },
      { type: 'text', text: 'What shape and color do you see?' },
    ],
  }],
  max_tokens: 96,
});
console.log(answer.choices[0].message);
```

Run the optional local Chrome test after building the package.
Set `TARKH_LONG=1` to also check recall across the 2048-token attention threshold.
For short contexts Qwen4 uses a causal mask and still updates the pooled keys.
When the KV cache span exceeds 2048 cells the indexer selects the relevant blocks.

```sh
node scripts/test-tarkh.mjs /path/to/Qwen4-35B-A3B-Tarkh-v2.tarkh both /path/to/qwen4_ple.tarkh q8_0
# Include the image-based tool call
node scripts/test-tarkh.mjs /path/to/Qwen4-35B-A3B-Tarkh-v2-M.tarkh gpu /path/to/qwen4_ple.tarkh q8_0 /path/to/mmproj-BF16.gguf
```

## MiniCPM5 Tarkh-v2 and v2-L in Chrome and Firefox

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

## MiniCPM5 reasoning history

Keep the complete assistant message in `messages`, including `reasoning_content` when present.
MiniCPM5 v2 and v2-L wrap this field in `<think>` tags before the answer or tool calls.
For streaming, concatenate `delta.reasoning_content` separately from `delta.content`.
Set `chat_template_kwargs.preserve_thinking` to `false` to omit previous reasoning.
The `enable_thinking` option controls the next response independently.

## Tool calls

Open the [tools demo](http://localhost:8080/examples/tools/), choose a device and pick one MiniCPM5 file or both Qwen4 Tarkh files. Try the weather prompt. The demo uses simulated weather data.

Pass OpenAI function definitions to `createChatCompletion`. The model template and llama.cpp handle the XML format internally.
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

Private type ids 136 through 142 are local to this build. Never persist these views as standard GGUF.
Each matrix stores an FP32 unit, signed codebook, U16 permutation, sign bits, FP16 row scales,
and packed strips of four rows. Uniform tensors reserve four extra bytes per 256 weights
for matrix headers and padding. Their experts have a fixed stride.

In v2-L, each routed projection starts with 160 little-endian U32 byte offsets relative to the tensor.
Bit zero marks a TVQ4 expert. Clear it to locate the matrix. The other experts use TVQ2.5.
Only the end of the tensor has padding. Type 140 reserves 100 bytes per 256 weights for layers
with 56 TVQ4 experts. Type 141 reserves 108 bytes for layers with 80 TVQ4 experts.
Both backends use the original expert IDs and evaluate only the selected experts.

Qwen4 v2 uses uniform TVQ2 routed experts in all 40 layers. Its PLE key and value projections share an input permutation.
For Qwen4 v2-M, type 142 reserves 60 bytes per 256 weights. Each mixed projection uses 256 offsets.
The two low bits hold tag 2 for TVQ1.5 or tag 3 for TVQ2. The first and last layers use uniform TVQ2 experts.

The SIMD and WGSL kernels rotate the input in blocks of 256 and quantize activations to INT8.
Packed model weights stay in TVQ1.5, TVQ2, TVQ2.5, TVQ3 or TVQ4 throughout inference.
WebGPU uses four radix-4 Hadamard stages per block. Each of the 64 lanes processes four values.
WebGPU caches one matrix multiplication pipeline per uniform format with a fixed codebook size.
The mixed pipeline reads the format of the selected expert from the index.
For batches of at least four tokens on devices with packed INT8 dot products, both Qwen4 variants pack the rotated input and look up four weights at a time.
Dense TVQ2.5 projections reuse the decoded weights across four inputs. Each mixed TVQ1.5 or TVQ2 projection uses the codebook of the selected expert.
Single-token decoding and devices without this feature use the standard TVQ kernels.

cpp/tarkh/patch.cmake adapts source files in the build directory.
Recheck the private ids, the insertion points and the two backend tests when updating llama.cpp.
