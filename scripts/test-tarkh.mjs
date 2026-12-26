// Run after npm run build. Supply the v2 or v2-L checkpoint as the first argument.
import { chromium } from 'playwright';
import { strict as assert } from 'node:assert';
import { resolve } from 'node:path';

const [, , path, mode = 'both', pack, size] = process.argv;
assert(
  path && ['cpu', 'gpu', 'both'].includes(mode),
  'Usage: node scripts/test-tarkh.mjs model.tarkh [cpu|gpu|both] [eagle3.pack|draft.dspk] [k]'
);
if (size)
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
        /adapter_info|EAGLE3|DSpark|DFlash|draft-dspark|block_size=|n_max=|model buffer size|file type |TVQ dispatches = 2$/.test(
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
      .setInputFiles(pack ? [resolve(path), resolve(pack)] : resolve(path));
    const result = await page.evaluate(
      async ({ gpu, k }) => {
        const { Wllama } = await import('/index.js');
        const w = new Wllama({ default: '/wllama.wasm' });
        w.setCompat(null);
        const start = performance.now();
        try {
          const files = Array.from(document.querySelector('input').files);
          const draft = files.length === 2;
          const sidecar = !gpu && draft ? files.pop() : undefined;
          await w.loadModel(files, {
            spec_draft_model: sidecar,
            ...(k ? { spec_draft_n_max: k } : {}),
            n_ctx: 512,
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
          return {
            runs,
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
      { gpu: backend === 'gpu', k: Number(size) || 0 }
    );
    console.log(
      'RESULT',
      JSON.stringify({ backend, k: pack ? Number(size) || null : 0, ...result })
    );
    console.table(
      result.runs.map(({ task, timings: t }) => ({
        task,
        tokensPerSecond: t.predicted_per_second.toFixed(2),
        proposed: t.draft_n ?? 0,
        accepted: t.draft_n_accepted ?? 0,
      }))
    );
    assert.match(result.text, /Paris/);
    assert.match(result.chat, /Париж/);
    if (!pack) {
      assert.equal(result.toolCall.function.name, 'get_weather');
      assert.deepEqual(JSON.parse(result.toolCall.function.arguments), {
        city: 'Paris',
      });
      assert.match(result.toolReply, /17/);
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
    if (pack) {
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
