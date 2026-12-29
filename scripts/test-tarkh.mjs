// Run after npm run build. Supply the main Tarkh checkpoint as the first argument.
import { chromium } from 'playwright';
import { strict as assert } from 'node:assert';
import { resolve } from 'node:path';

const [, , path, mode = 'both', pack, size, projector] = process.argv;
const ple = /\.tarkh$/i.test(pack ?? '');
const kv = ple ? (size ?? 'f16') : undefined;
const dflash = process.env.TARKH_DFLASH;
const topK = process.env.TARKH_INDEXER_TOP_K;
if (topK !== undefined)
  assert(ple && ['2048', '4096'].includes(topK), 'TARKH_INDEXER_TOP_K requires Qwen4 and 2048 or 4096');
const draftLimit = dflash ? Number(process.env.TARKH_K ?? 3) : Number(size) || 0;
if (dflash) {
  assert(ple && !projector, 'DFlash-2 requires the Qwen4 model and PLE');
  assert(Number.isInteger(draftLimit) && draftLimit >= 1 && draftLimit <= 7, 'TARKH_K must be 1 to 7');
}
assert(
  path && ['cpu', 'gpu', 'both'].includes(mode),
  'Usage: node scripts/test-tarkh.mjs model.tarkh [cpu|gpu|both] [eagle3.pack|draft.dspk|qwen4_ple.tarkh] [k|f16|q8_0|q4_0] [mmproj.gguf]'
);
if (projector) assert(ple, 'Qwen4 vision requires PLE');
if (ple) assert(['f16', 'q8_0', 'q4_0'].includes(kv), 'invalid cache type');
else if (size)
  assert(pack && /^[1-7]$/.test(size), 'supply a draft and k between 1 and 7');
const args =
  process.platform === 'linux' && mode !== 'cpu'
    ? [
        '--enable-unsafe-webgpu',
        '--enable-features=Vulkan',
        '--use-angle=vulkan',
        '--enable-dawn-features=vulkan_enable_f16_on_nvidia,use_vulkan_memory_model',
        '--enable-webgpu-developer-features',
      ]
    : [];
const browser = await chromium.launch({
  channel: 'chrome',
  headless: false,
  chromiumSandbox: true,
  args,
});
const timeout = setTimeout(() => browser.close(), 600000);
try {
  console.log('Chrome', browser.version());
  for (const backend of mode === 'both' ? ['gpu', 'cpu'] : [mode]) {
    const page = await browser.newPage();
    const logs = [];
    page.on('console', (m) => {
      const text = m.text();
      logs.push(text);
      if (
        m.type() === 'error' ||
        /adapter_info|EAGLE3|DSpark|DFlash|draft-dspark|block_size=|n_max=|model buffer size|llama_kv_cache: size|file type |TVQ dispatches = 2$/.test(
          text
        )
      )
        console.log(text);
    });
    page.on('pageerror', console.error);
    // Serve only the built JS and WASM. The model stays a local File.
    await page.route('**/*', (route) => {
      const url = new URL(route.request().url());
      if (url.hostname !== 'localhost') return route.abort();
      switch (url.pathname) {
        case '/':
          return route.fulfill({
            headers: {
              'Cross-Origin-Opener-Policy': 'same-origin',
              'Cross-Origin-Embedder-Policy': 'require-corp',
            },
            contentType: 'text/html',
            body: '<input type=file multiple>',
          });
        case '/index.js':
          return route.fulfill({
            contentType: 'application/javascript',
            path: 'esm/index.js',
          });
        case '/wllama.wasm':
          return route.fulfill({
            contentType: 'application/wasm',
            path: 'esm/wasm/wllama.wasm',
          });
        default:
          return route.abort();
      }
    });
    await page.goto('http://localhost/');
    await page
      .locator('input')
      .setInputFiles(
        [projector, path, pack, dflash].filter(Boolean).map((file) => resolve(file))
      );
    const result = await page.evaluate(
      async ({ gpu, k, kv, longContext, topK }) => {
        const { Wllama } = await import('/index.js');
        const w = new Wllama({ default: '/wllama.wasm' });
        w.setCompat(null);
        const start = performance.now();
        try {
          const files = Array.from(document.querySelector('input').files);
          const draft = files.length === 2 && !kv;
          const sidecar = !gpu && draft ? files.pop() : undefined;
          await w.loadModel(files, {
            spec_draft_model: sidecar,
            ...(k ? { spec_draft_n_max: k } : {}),
            ...(kv ? { cache_type_k: kv, cache_type_v: kv } : {}),
            ...(topK && { tarkh_indexer_top_k: Number(topK) }),
            n_ctx: longContext && topK ? 8192 : kv ? 4096 : 512,
            n_batch: 32,
            n_ubatch: 32,
            n_threads: 6,
            n_gpu_layers: gpu ? 999 : 0,
          });
          const loadSeconds = (performance.now() - start) / 1000;
          const params = { temperature: 0, seed: 42, max_tokens: 8 };
          const answer = await w.createCompletion({
            ...params,
            prompt: 'The capital of France is',
          });
          const chat = await w.createChatCompletion({
            ...params,
            max_tokens: 24,
            messages: [
              {
                role: 'user',
                content:
                  'Назови столицу Франции одним словом на русском языке.',
              },
            ],
            chat_template_kwargs: { enable_thinking: false },
          });
          let toolCall, toolReply;
          if (!draft) {
            const messages = [
              {
                role: 'user',
                content:
                  'Use get_weather to check the current weather in Paris. Do not guess.',
              },
            ];
            const request = {
              ...params,
              max_tokens: 96,
              chat_template_kwargs: { enable_thinking: false },
              tools: [
                {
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
                },
              ],
              messages,
            };
            const first = await w.createChatCompletion(request);
            const { message, finish_reason } = first.choices[0];
            toolCall = message.tool_calls?.[0];
            if (finish_reason !== 'tool_calls' || !toolCall?.id)
              throw new Error(
                'Expected tool call, got ' + JSON.stringify(message)
              );
            messages.push(message, {
              role: 'tool',
              tool_call_id: toolCall.id,
              content: '{"temperature_c":17,"conditions":"sunny"}',
            });
            const follow = await w.createChatCompletion(request);
            toolReply = follow.choices[0].message.content;
          }
          let imageCall;
          if (kv && files.length === 3 && !k) {
            const canvas = document.createElement('canvas');
            canvas.width = canvas.height = 256;
            const ctx = canvas.getContext('2d');
            ctx.fillStyle = 'white';
            ctx.fillRect(0, 0, 256, 256);
            ctx.fillStyle = 'green';
            ctx.beginPath();
            ctx.arc(128, 128, 100, 0, 2 * Math.PI);
            ctx.fill();
            const image = await new Promise((resolve) =>
              canvas.toBlob(resolve)
            );
            const response = await w.createChatCompletion({
              ...params,
              max_tokens: 96,
              messages: [
                {
                  role: 'user',
                  content: [
                    { type: 'image', data: await image.arrayBuffer() },
                    {
                      type: 'text',
                      text: 'Call save_shape with the color and shape shown. Use lowercase English words.',
                    },
                  ],
                },
              ],
              tools: [
                {
                  type: 'function',
                  function: {
                    name: 'save_shape',
                    description: 'Save the shape and color seen in the image.',
                    parameters: {
                      type: 'object',
                      properties: {
                        color: { type: 'string' },
                        shape: { type: 'string' },
                      },
                      required: ['color', 'shape'],
                    },
                  },
                },
              ],
            });
            imageCall = response.choices[0].message.tool_calls?.[0];
          }
          const prompts = {
            en: 'Once upon a time in a distant kingdom,',
            ru: 'Зимой в маленькой деревне на берегу реки каждое утро',
            code: 'def fibonacci(n):\n    if n <= 1:\n        return n\n    return',
            math: 'The first ten square numbers are 1, 4, 9, 16, 25, 36,',
          };
          const runs = [];
          for (const [task, prompt] of Object.entries(prompts)) {
            const r = await w.createCompletion({
              ...params,
              prompt,
              max_tokens: 32,
              cache_prompt: false,
              ignore_eos: true,
            });
            runs.push({ task, timings: r.timings, text: r.choices[0].text });
          }
          let recall;
          if (longContext) {
            const response = await w.createChatCompletion({
              ...params,
              max_tokens: 12,
              cache_prompt: false,
              messages: [
                {
                  role: 'user',
                  content:
                    'The code word is ORCHID. Ignore the filler below.' +
                    ' blue red green yellow.'.repeat(topK ? 880 : 429) +
                    ' What was the code word at the start of this message? Reply only with the word.',
                },
              ],
            });
            recall = {
              tokens: response.usage.prompt_tokens,
              answer: response.choices[0].message.content,
              timings: response.timings,
            };
          }
          return {
            runs,
            indexerTopK: w.getModelMetadata().meta['qwen4exp.attention.indexer.top_k'],
            recall,
            imageCall,
            toolCall,
            toolReply,
            loadSeconds,
            text: answer.choices[0].text,
            tokensPerSecond: answer.timings.predicted_per_second,
            chat: chat.choices[0].message.content,
          };
        } finally {
          await w.exit();
        }
      },
      {
        gpu: backend === 'gpu',
        k: draftLimit,
        kv,
        topK,
        longContext: ple && process.env.TARKH_LONG === '1',
      }
    );
    console.log(
      'RESULT',
      JSON.stringify({
        backend,
        kv,
        k: draftLimit,
        ...result,
      })
    );
    console.table(
      result.runs.map(({ task, timings: t }) => ({
        task,
        tokensPerSecond: t.predicted_per_second.toFixed(2),
        proposed: t.draft_n ?? 0,
        accepted: t.draft_n_accepted ?? 0,
      }))
    );
    if (topK) assert.equal(Number(result.indexerTopK), Number(topK));
    assert.match(result.text, /Paris/);
    assert.match(result.chat, /Париж/);
    if (!pack || ple) {
      assert.equal(result.toolCall.function.name, 'get_weather');
      assert.deepEqual(JSON.parse(result.toolCall.function.arguments), {
        city: 'Paris',
      });
      assert.match(result.toolReply, /17/);
    }
    if (ple && process.env.TARKH_LONG === '1') {
      assert(result.recall.tokens > (topK ? 4096 : 2048));
      assert.match(result.recall.answer.trim(), /^orchid[.!]?$/i);
    }
    if (projector) {
      assert.equal(result.imageCall?.function.name, 'save_shape');
      assert.deepEqual(JSON.parse(result.imageCall.function.arguments), {
        color: 'green',
        shape: 'circle',
      });
    }
    let proposed = 0,
      accepted = 0;
    for (const { timings: t } of result.runs) {
      assert.equal(t.predicted_n, 32);
      assert.equal(t.cache_n, 0);
      assert((t.draft_n_accepted ?? 0) <= (t.draft_n ?? 0));
      proposed += t.draft_n ?? 0;
      accepted += t.draft_n_accepted ?? 0;
    }
    if (pack?.endsWith('.dspk')) {
      assert(
        logs.some((s) => s.includes('DSpark markov head (rank = 256)')),
        'DSpark head missing'
      );
    }
    if (kv) {
      assert(
        logs.some(
          (s) => s.includes('K (' + kv + ')') && s.includes('V (' + kv + ')')
        ),
        'unexpected KV cache'
      );
    }
    if (dflash)
      assert(logs.some((s) => s.includes('DFlash2 conv kernel')));
    if ((pack && !ple) || dflash) {
      assert(proposed > 0 && accepted > 0, 'no accepted draft tokens');
    } else {
      assert.equal(proposed, 0);
    }
    const dispatch = logs.some((s) => s.includes('TVQ dispatches = 1024'));
    assert.equal(dispatch, backend === 'gpu', 'unexpected TVQ backend');
    if (backend === 'cpu')
      assert(logs.some((s) => /RPC\d+\[.*\] model buffer size/.test(s)));
    await page.close();
  }
} finally {
  clearTimeout(timeout);
  await browser.close();
}
