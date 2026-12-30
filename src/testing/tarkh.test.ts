import { LLAMA_CPP_WORKER_CODE } from '../workers-code/generated';
import type { ChatCompletionAssistantMessage } from '../types/oai-compat';
import { Wllama } from '../wllama';
import { makeFakeModel, makeGgufHeader } from './fake-gguf';
import { expect, test } from 'vitest';
import {
  unpackQ4,
  tarkhChatTemplate,
  dsparkWeights,
  gatherTvq4,
  mixedExperts,
  eagleWeights,
  prepareTarkhFiles,
  qwen4Template,
  qwen4IndexerTopK,
  qwen4Variant,
  qwen4LayerFormats,
  embedQ8,
  prepareTarkh,
  virtualShard,
} from '../tarkh';

test('leaves GGUF alone and rejects invalid Tarkh headers before reading weights', async () => {
  expect(await prepareTarkh(new Blob(['GGUF']))).toBeNull();
  await expect(prepareTarkh(new Blob(['TARKH002']))).rejects.toThrow('magic');
  await expect(
    prepareTarkh(new Blob(['TARKH001', new Uint8Array(8)]))
  ).rejects.toThrow('header length');
});

test('maps reordered ranges, repeated data and zero padding across a 4 GiB file offset', async () => {
  const offset = 2 ** 32 + 3;
  const source = {
    slice(start: number, end: number) {
      expect(start).toBeGreaterThanOrEqual(offset);
      return new Blob([
        Uint8Array.from({ length: end - start }, (_, i) => start - offset + i),
      ]);
    },
  } as Blob;
  const shard = virtualShard('example', [
    { source, offset: offset + 5, size: 4 },
    { size: 3, offset: 0 },
    { source, offset, size: 2 },
    { source, offset: offset + 6, size: 2 },
  ]);
  expect(shard.size).toBe(11);
  const bytes = new Uint8Array(await shard.slice(1, 10).arrayBuffer());
  expect([...bytes]).toEqual([6, 7, 8, 0, 0, 0, 0, 1, 6]);
});

test('embeddings keep their signed values and row scale across Q8_0 blocks', async () => {
  const values = Uint8Array.from({ length: 128 }, (_, i) => i * 2);
  const scales = new Uint16Array([0x3c00, 0x4000]);
  const result = await embedQ8(new Blob([values]), new Blob([scales]), 64);
  const bytes = new DataView(await result.arrayBuffer());
  for (let i = 0; i < 128; i++) {
    const pos = Math.floor(i / 32) * 34;
    expect(bytes.getUint16(pos, true)).toBe(scales[Math.floor(i / 64)]);
    expect(bytes.getInt8(pos + 2 + (i % 32))).toBe(values[i] - 128);
  }
});

test.each(['tvq3', 'tvq4', 'tvq2'])(
  'checks %s attention before reading embedding data',
  async (code) => {
    const config = JSON.stringify({
      model_type: 'minicpm5_moe',
      num_hidden_layers: 28,
      hidden_size: 2048,
      num_attention_heads: 32,
      num_key_value_heads: 2,
      head_dim: 128,
      rope_theta: 5000000,
      rms_norm_eps: 1e-6,
      max_position_embeddings: 524288,
      vocab_size: 130560,
      intermediate_size: 8192,
      moe_intermediate_size: 512,
      first_k_dense_replace: 1,
      n_shared_experts: 1,
      routed_scaling_factor: 3.66,
      n_routed_experts: 160,
      num_experts_per_tok: 16,
      use_gated_attention: true,
    });
    const header = JSON.stringify({
      format: 'tarkh',
      version: 1,
      model_type: 'minicpm5_moe',
      files: { 'config.json': { offset: 0, nbytes: config.length } },
      tensors: { 'model.layers.0.self_attn.q_proj.weight': { code } },
    }).padEnd(1008);
    const model = new Blob([
      'TARKH001',
      new BigUint64Array([1008n]),
      header,
      config,
    ]);
    await expect(prepareTarkh(model)).rejects.toThrow(
      code === 'tvq2' ? 'attention format' : 'model.embed_tokens.weight'
    );
  }
);

function expert(
  code: 'tvq1p5_2d' | 'tvq2' | 'tvq2p5' | 'tvq4' | 'tvq3',
  id: number
) {
  const size = code === 'tvq4' ? 12 : 8;
  const source = new Blob([new Uint8Array(size).fill(id)]);
  return { code, data: { size, parts: [{ source, offset: 0, size }] } };
}

test.each([
  [56, 140, 100],
  [80, 141, 108],
])('indexes %i interleaved TVQ4 experts in v2-L', async (hot, type, block) => {
  const experts = Array.from({ length: 160 }, (_, i) =>
    expert(i % 2 && i < hot * 2 ? 'tvq4' : 'tvq2p5', i)
  );
  const result = mixedExperts(experts);
  expect(result.type).toBe(type);
  const file = virtualShard('mixed', result.data.parts);
  expect(file.size).toBe(4096 * 160 * block);
  const index = new Uint32Array(await file.slice(0, 640).arrayBuffer());
  let offset = 640;
  for (let i = 0; i < 160; i++) {
    expect(index[i]).toBe(offset + Number(experts[i].code === 'tvq4'));
    offset += experts[i].data.size;
  }
  const bytes = new Uint8Array(await file.slice(640, offset + 4).arrayBuffer());
  expect(bytes).toEqual(
    new Uint8Array([
      ...experts.flatMap(({ data }, i) => Array(data.size).fill(i)),
      0,
      0,
      0,
      0,
    ])
  );
});

test('rejects unknown expert codes and unsupported v2-L mixtures', () => {
  const experts = Array.from({ length: 160 }, (_, i) => expert('tvq2p5', i));
  expect(() => mixedExperts(experts)).toThrow('expert mix');
  experts[33] = expert('tvq3', 33);
  expect(() => mixedExperts(experts)).toThrow('expert format');
});

test('indexes Qwen4 M experts with two format bits', async () => {
  const experts = Array.from({ length: 256 }, (_, i) =>
    expert(i % 2 ? 'tvq1p5_2d' : 'tvq2', i)
  );
  const result = mixedExperts(experts);
  const shard = virtualShard('mixed', result.data.parts);
  expect(result.type).toBe(142);
  expect(shard.size).toBe(4096 * 256 * 60);
  const entries = new Uint32Array(await shard.slice(0, 1024).arrayBuffer());
  for (let i = 0; i < 256; i++)
    expect(entries[i]).toBe(1024 + 8 * i + (i % 2 ? 2 : 3));
  experts[15] = expert('tvq2', 15);
  expect(() => mixedExperts(experts)).toThrow('expert mix');
  experts[15] = expert('tvq4', 15);
  expect(() => mixedExperts(experts)).toThrow('expert format');
});

test('selects Qwen4 v2 and v2-M by recipe and rejects unsupported variants', () => {
  const recipe = {
    role_codes: { attn: 'tvq2p5', default: 'tvq2' },
    head: 'tvq3',
  };
  expect(qwen4Variant(recipe)).toBe('v2');
  expect(qwen4Variant({ v21_recipe: 'M-NEON-128-L0hot-D4sh' })).toBe('v2-M');
  for (const invalid of [
    undefined,
    { ...recipe, head: 'tvq4' },
    { ...recipe, role_codes: { attn: 'tvq2p5', default: 'tvq4' } },
    { ...recipe, v21_recipe: 'unknown' },
  ])
    expect(() => qwen4Variant(invalid)).toThrow('expected Qwen4');
});

test('maps uniform v2 and mixed v2-M weights including the first and last layers', () => {
  for (const i of [0, 1, 38, 39]) {
    const edge = i === 0 || i === 39;
    expect(qwen4LayerFormats('v2', i)).toEqual({
      mixed: false,
      attn: 'tvq2p5',
      mlp: edge ? 'tvq2p5' : 'tvq2',
      shared: edge ? 'tvq2p5' : 'tvq2',
      ple: 'tvq2',
    });
    expect(qwen4LayerFormats('v2-M', i)).toEqual({
      mixed: !edge,
      attn: edge ? 'tvq4' : 'tvq2p5',
      mlp: edge ? 'tvq4' : 'tvq2p5',
      shared: 'tvq4',
      ple: 'tvq4',
    });
  }
});

test('uses the Qwen4 indexer budget unless overridden at load time', () => {
  expect(qwen4IndexerTopK(2048)).toBe(2048);
  expect(qwen4IndexerTopK(4096)).toBe(4096);
  expect(qwen4IndexerTopK(2048, 4096)).toBe(4096);
  expect(qwen4IndexerTopK(4096, 2048)).toBe(2048);
  expect(() => qwen4IndexerTopK(1024, 4096)).toThrow('indexer_budget');
  for (const k of [0, 2049, 8192, NaN])
    expect(() => qwen4IndexerTopK(2048, k)).toThrow('tarkh_indexer_top_k');
});

test.each([
  ['tvq2', 32, 32],
  ['tvq3', 48, 128],
  ['tvq4', 64, 16],
] as const)(
  'checks %s PLE spans and rejects mixed shards',
  async (code, bytes, cb) => {
    const prefix = 'model.language_model.layers.1.ple.ple_embedding.';
    const rows = 1250028;
    const span = (nbytes: number) => ({ offset: 0, nbytes });
    const constant = (n: number) => ({
      kind: 'exact',
      dtype: 'I64',
      shape: [n],
      data: span(n * 8),
    });
    const shard = {
      kind: 'tvq',
      code,
      shape: [rows, 128],
      rot_in: 1,
      rot_out: 1,
      unit: 1,
      packed: span(rows * bytes),
      codebook: span(cb),
      s_row: span(rows * 2),
    };
    const tensors: Record<string, unknown> = {
      [prefix + 'layer_multipliers']: constant(3),
      [prefix + 'ngram_heads_offsets']: constant(16),
      [prefix + 'ngram_heads_vocab_sizes']: constant(16),
    };
    const name = (i: number) =>
      prefix + 'ngram_embedding.shard_' + i + '.weight';
    for (let i = 0; i < 128; i++) tensors[name(i)] = shard;
    const load = () => {
      const json = JSON.stringify({
        format: 'tarkh',
        version: 1,
        model_type: 'qwen4_ple_table',
        recipe: { code, shards: 128 },
        tensors,
      });
      const header = new Blob([
        'TARKH001',
        new BigUint64Array([65520n]),
        json.padEnd(65520),
      ]);
      // Model a large file with small slices. Only the constants need real data.
      const file = {
        size: header.size + rows * bytes,
        slice(a: number, b: number) {
          if (a < header.size) return header.slice(a, b);
          return new Blob([
            new BigInt64Array(Math.min(16, (b - a) / 8)).fill(1n),
          ]);
        },
      } as Blob;
      return prepareTarkhFiles([
        file,
        new Blob(['TARKH001', new BigUint64Array([65536n])]),
      ]);
    };
    // A valid table lets the loader continue to the dummy main model.
    await expect(load()).rejects.toThrow('header length');
    tensors[name(127)] = { ...shard, code: code === 'tvq2' ? 'tvq3' : 'tvq2' };
    await expect(load()).rejects.toThrow('PLE shard 127');
    tensors[name(127)] = { ...shard, packed: span(rows * bytes - 1) };
    await expect(load()).rejects.toThrow('PLE span');
    tensors[name(127)] = { ...shard, codebook: span(cb + 1) };
    await expect(load()).rejects.toThrow('PLE span');
  }
);

test('requires a separate Qwen4 PLE and validates it in either file order', async () => {
  const model = (model_type: string) =>
    new Blob([
      'TARKH001',
      new BigUint64Array([496n]),
      JSON.stringify({
        format: 'tarkh',
        version: 1,
        model_type,
        recipe: {},
        tensors: {},
        files: { 'config.json': { offset: 0, nbytes: 2 } },
      }).padEnd(496),
      '{}',
    ]);
  const main = model('qwen4_moe'),
    ple = model('qwen4_ple_table');
  await expect(prepareTarkhFiles([main])).rejects.toThrow('qwen4_ple.tarkh');
  const projector = makeGgufHeader({
    arch: 'clip',
    tensors: ['v.patch_embd.weight'],
  });
  await expect(prepareTarkhFiles([projector, main])).rejects.toThrow(
    'qwen4_ple.tarkh'
  );
  await expect(prepareTarkhFiles([main, projector, projector])).rejects.toThrow(
    'one Qwen4 vision projector'
  );
  const draft = makeGgufHeader({ arch: 'dflash', tensors: ['fc.weight'] });
  await expect(prepareTarkhFiles([main, ple], draft)).rejects.toThrow(
    'DFlash-2 GGUF'
  );
  await expect(prepareTarkhFiles([draft, ple, main])).rejects.toThrow(
    'DFlash-2 GGUF'
  );
  await expect(prepareTarkhFiles([main, ple, draft], draft)).rejects.toThrow(
    'one Qwen4'
  );
  for (const files of [
    [projector, main, ple],
    [main, ple, projector],
  ])
    await expect(prepareTarkhFiles(files)).rejects.toThrow(
      'vision projector GGUF'
    );
  for (const files of [
    [main, ple],
    [ple, main],
  ])
    await expect(prepareTarkhFiles(files)).rejects.toThrow('layer_multipliers');
});

test('Qwen4 orders parallel tool results by call ID only when the IDs resolve', async () => {
  const model = makeFakeModel({
    nEmbd: 64,
    nLayer: 2,
    nHead: 4,
    nFf: 128,
    shardSize: 1048576,
  });
  const w = new Wllama(
    { default: '/src/wasm/wllama.wasm' },
    { suppressNativeLog: true }
  );
  try {
    await w.loadModel(model, {
      n_gpu_layers: 0,
      n_threads: 2,
      n_ctx: 1024,
      chat_template: qwen4Template,
    });
    const calls = (ids: string[]): ChatCompletionAssistantMessage => ({
      role: 'assistant',
      content: null,
      tool_calls: ids.map((id) => ({
        type: 'function',
        id,
        function: { name: 'weather', arguments: JSON.stringify({ city: id }) },
      })),
    });
    const replay = async (ids: string[], values = ['cold', 'hot', 'mild']) => {
      const result = await w.createChatCompletion({
        messages: [
          { role: 'user', content: 'Weather?' },
          calls(['x']),
          { role: 'tool', tool_call_id: 'x', content: 'sunny' },
          calls(['z', 'a', 'm']),
          ...ids.map((tool_call_id, i) => ({
            role: 'tool' as const,
            tool_call_id,
            content: values[i],
          })),
        ],
        chat_template_kwargs: { enable_thinking: false },
        temperature: 0,
        max_tokens: 1,
        cache_prompt: true,
      });
      return result.usage;
    };
    // Equal prompts reuse all but the last token. The IDs are not in the prompt.
    const original = await replay(['z', 'a', 'm']);
    const reversed = await replay(['m', 'a', 'z'], ['mild', 'hot', 'cold']);
    expect(reversed.prompt_tokens_details?.cached_tokens).toBe(
      original.prompt_tokens - 1
    );
    const changed = await replay(['m', 'z', 'a']);
    expect(changed.prompt_tokens_details?.cached_tokens).toBeLessThan(
      original.prompt_tokens - 1
    );
    await replay(['z', 'a', 'm']);
    for (const ids of [
      ['a', 'z', 'x'],
      ['a', 'z', ''],
      ['a', 'z', 'a'],
    ]) {
      const usage = await replay(ids);
      expect(usage.prompt_tokens_details?.cached_tokens).toBe(
        original.prompt_tokens - 1
      );
    }
  } finally {
    await w.exit();
  }
});

test('MiniCPM5 replays reasoning before text and tool calls independently of enable_thinking', async () => {
  const model = makeFakeModel({
    nEmbd: 64,
    nLayer: 2,
    nHead: 4,
    nFf: 128,
    shardSize: 1048576,
  });
  const w = new Wllama(
    { default: '/src/wasm/wllama.wasm' },
    { suppressNativeLog: true }
  );
  try {
    await w.loadModel(model, {
      n_gpu_layers: 0,
      n_threads: 2,
      n_ctx: 1024,
      chat_template: tarkhChatTemplate,
    });
    const replay = async (
      assistant: Omit<ChatCompletionAssistantMessage, 'role'>,
      preserve_thinking?: boolean,
      toolResult = !!assistant.tool_calls
    ) => {
      const result = await w.createChatCompletion({
        messages: [
          { role: 'user', content: 'Weather?' },
          { role: 'assistant', ...assistant },
          toolResult
            ? { role: 'tool', tool_call_id: 'a', content: '17' }
            : { role: 'user', content: 'And tomorrow?' },
        ],
        chat_template_kwargs: { enable_thinking: false, preserve_thinking },
        temperature: 0,
        max_tokens: 1,
        cache_prompt: true,
      });
      return result.usage;
    };
    const content = 'Sunny';
    const reasoning_content = 'Check Paris';
    const block = '<think>\nCheck Paris\n</think>\n\n';
    const plain = await replay({ content });
    expect(
      (await replay({ content, reasoning_content: '' })).prompt_tokens
    ).toBe(plain.prompt_tokens);
    expect(
      (await replay({ content, reasoning_content }, false)).prompt_tokens
    ).toBe(plain.prompt_tokens);
    const withReasoning = await replay({ content, reasoning_content });
    expect(withReasoning.prompt_tokens).toBeGreaterThan(plain.prompt_tokens);
    // An identical prompt reuses the full prefix except for the final token.
    const inline = await replay({ content: block + content });
    expect(inline.prompt_tokens_details?.cached_tokens).toBe(
      withReasoning.prompt_tokens - 1
    );
    const tool_calls: ChatCompletionAssistantMessage['tool_calls'] = [
      {
        id: 'a',
        type: 'function',
        function: { name: 'weather', arguments: '{}' },
      },
    ];
    const call = await replay({ content: null, reasoning_content, tool_calls });
    const xml = await replay(
      { content: block + '<function name="weather"></function>' },
      undefined,
      true
    );
    expect(xml.prompt_tokens_details?.cached_tokens).toBe(
      call.prompt_tokens - 1
    );
  } finally {
    await w.exit();
  }
});

test('ordinary GGUF still loads and generates after format detection', async () => {
  const model = makeFakeModel({
    nEmbd: 64,
    nLayer: 2,
    nHead: 4,
    nFf: 128,
    shardSize: 1048576,
  });
  const w = new Wllama(
    { default: '/src/wasm/wllama.wasm' },
    { suppressNativeLog: true }
  );
  try {
    await w.loadModel(model, { n_gpu_layers: 0, n_threads: 2, n_ctx: 128 });
    const result = await w.createCompletion({
      prompt: 'Hello',
      temperature: 0,
      max_tokens: 2,
    });
    expect(result.usage.completion_tokens).toBeGreaterThan(0);
  } finally {
    await w.exit();
  }
});

test('unpacks four Q4 rows with two blocks per row', () => {
  const tile = Uint8Array.from({ length: 144 }, (_, i) => i);
  const bytes = unpackQ4(tile, 64, true, false);
  for (let lane = 0; lane < 4; lane++) {
    for (let b = 0; b < 2; b++) {
      const start = 72 * b,
        pos = (2 * lane + b) * 18;
      expect([...bytes.slice(pos, pos + 18)]).toEqual([
        start + 2 * lane,
        start + 2 * lane + 1,
        ...tile.slice(start + 8 + lane * 16, start + 24 + lane * 16),
      ]);
    }
  }
});

test('maps NeoX pairs to adjacent Q4 rows within each head', () => {
  const rows = Uint8Array.from({ length: 256 * 18 }, (_, i) =>
    Math.floor(i / 18)
  );
  const bytes = unpackQ4(rows, 32, false, true);
  for (let i = 0; i < 256; i += 2) {
    const row = (i < 128 ? 0 : 128) + (i % 128) / 2;
    expect(bytes[i * 18]).toBe(row);
    expect(bytes[i * 18 + 18]).toBe(row + 64);
  }
});

test('rejects invalid EAGLE-3 combinations before worker startup', async () => {
  const pack = new Blob(['QE3Q4001']);
  const other = new Blob(['GGUF']);
  await expect(prepareTarkhFiles([pack])).rejects.toThrow('requires one');
  await expect(prepareTarkhFiles([other, pack])).rejects.toThrow(
    'requires MiniCPM5'
  );
  await expect(prepareTarkhFiles([other, pack], pack)).rejects.toThrow(
    'multiple draft'
  );
  await expect(eagleWeights(pack)).rejects.toThrow('magic');
  await expect(
    eagleWeights(new Blob([pack, new Uint8Array(56)]))
  ).rejects.toThrow('header');
});

test('checks the EAGLE-3 size, packing footer and shortlist before reading matrices', async () => {
  const header = new Blob([
    'QE3Q4001',
    new Uint32Array([1, 2048, 16, 2, 128, 1024, 8192, 3]),
    new Float32Array([5000000, 1e-6]),
    new Uint32Array([1, 13, 25, 1]),
  ]);
  const ids = Uint32Array.from({ length: 8192 }, (_, i) => i);
  const pack = (size: number) =>
    ({
      size,
      slice: (a: number, b?: number) => {
        if (a === 0) return header;
        if (a === 64) return new Blob([ids]);
        if (a === 30154816) return new Blob([new Uint8Array(32)]);
        throw new Error('unexpected matrix read ' + b);
      },
    }) as Blob;
  await expect(eagleWeights(header)).rejects.toThrow('file size');
  await expect(eagleWeights(pack(30154848))).rejects.toThrow('footer');
  ids[5] = 4;
  await expect(eagleWeights(pack(30154816))).rejects.toThrow('token map');
  ids[5] = 130560;
  await expect(eagleWeights(pack(30154816))).rejects.toThrow('token map');
});

test('DSpark selects TVQ4 rows across groups and retains both blocks', () => {
  const packed = new Uint8Array(8 * 32);
  for (let i = 0; i < 16; i++) packed.fill(i, i * 16, i * 16 + 16);
  const out = gatherTvq4(packed, Uint32Array.of(7, 0, 4, 2), 64);
  expect([...out]).toEqual(
    [11, 0, 8, 2, 15, 4, 12, 6].flatMap((i) => Array(16).fill(i))
  );
});

test('requires a single matching DSpark sidecar and target', async () => {
  const ds = new Blob(['DSPK0001']);
  const target = new Blob(['TARKH001']);
  await expect(prepareTarkhFiles([ds])).rejects.toThrow('requires one');
  await expect(prepareTarkhFiles([new Blob(['GGUF'])], ds)).rejects.toThrow(
    'requires MiniCPM5'
  );
  await expect(
    prepareTarkhFiles([target, ds, new Blob(['QE3Q4001'])])
  ).rejects.toThrow('multiple draft');
  await expect(
    prepareTarkhFiles([target, new File(['bad'], 'bad.dspk')])
  ).rejects.toThrow('DSpark magic');
});

test('checks DSPK0001 before unpacking weights', async () => {
  const header = new Blob([
    'DSPK0001',
    new Uint32Array([
      5, 2048, 8192, 32, 2, 128, 7, 5, 130560, 1, 256, 5, 16384,
    ]),
    new Float32Array([5000000, 1e-6]),
    new Uint32Array([2, 8, 14, 20, 26]),
  ]);
  await expect(dsparkWeights(header.slice(0, 86))).rejects.toThrow('magic');
  await expect(
    dsparkWeights(new Blob([header.slice(0, 84), new Uint32Array([28])]))
  ).rejects.toThrow('header');
  await expect(dsparkWeights(header)).rejects.toThrow('file size');
  const ids = Uint32Array.from({ length: 16384 }, (_, i) => i);
  const mock = () => {
    const data = new Blob([
      header,
      ids,
      new Uint8Array(2 * 2048 * 4),
      new Uint32Array([2048, 10239]),
    ]);
    return { size: 274692476, slice: data.slice.bind(data) } as Blob;
  };
  await expect(dsparkWeights(mock())).rejects.toThrow('DSpark fc');
  ids[10] = 130560;
  await expect(dsparkWeights(mock())).rejects.toThrow('token map');
  ids[10] = 9;
  await expect(dsparkWeights(mock())).rejects.toThrow('token map');
});

test.each([16, 26, 34, 128, 192, 256])(
  'Qwen4 PLE reads %i-byte strips in order and reuses duplicate offsets',
  async (stripSize) => {
    const heap = new Uint8Array(1024);
    const worker = new Function(
      'RUN_OPTIONS',
      'postMessage',
      'buffer',
      'let onmessage;\n' +
        LLAMA_CPP_WORKER_CODE +
        '\nModule = { wasmMemory: { buffer } }; return { onmessage, read: _wllama_js_ple_read };'
    );
    for (const pleInRam of [false, true]) {
      const { onmessage, read } = worker({ pleInRam }, () => {}, heap.buffer);
      const start = pleInRam ? 127 * 384 : 2 ** 32;
      const bytes = Uint8Array.from({ length: 384 }, (_, i) => i);
      let slices = 0;
      const blob = {
        slice(a: number, b: number) {
          slices++;
          if (a < start) return new Blob([new Uint8Array(b - a)]);
          return new Blob([bytes.slice(a - start, b - start)]);
        },
      };
      await onmessage({
        data: {
          verb: 'fs.add',
          callbackId: 1,
          args: ['qwen4.ple', start + 384, blob],
        },
      });
      const contiguous = stripSize < 128;
      const strip = (n: number) => (contiguous ? n + 2 : 64);
      const offsets = [4, 6, 4].flatMap((n) => [start + n, start + strip(n)]);
      new Float64Array(heap.buffer, 0, 6).set(offsets);
      const reads = slices;
      for (let i = 0; i < 2; i++) {
        heap.fill(0, 64);
        expect(await read('qwen4.ple', 0, 3, 64, stripSize)).toBe(1);
        expect([...heap.slice(64, 64 + 3 * (stripSize + 2))]).toEqual(
          [4, 6, 4].flatMap((n) => [
            n,
            n + 1,
            ...bytes.slice(strip(n), strip(n) + stripSize),
          ])
        );
      }
      expect(slices - reads).toBe(pleInRam ? 0 : contiguous ? 2 : 4);
      if (!pleInRam) {
        new Float64Array(heap.buffer, 0, 2).set([start + 10, start + 382]);
        expect(await read('qwen4.ple', 0, 1, 64, stripSize)).toBe(0);
      }
    }
  }
);
