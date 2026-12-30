import {
  GgufType as T,
  Writer,
  type Weight,
  type Piece,
  type Layout,
  layout,
  readHeader,
  splitGgufData,
  shards,
  virtualShard,
} from './gguf-split';
export { virtualShard } from './gguf-split';

// In-memory GGUF views only. The private types must match cpp/tarkh.
const formats = {
  tvq1p5_2d: [-1, 48, 16],
  tvq2: [136, 64, 32],
  tvq2p5: [137, 80, 64],
  tvq3: [138, 96, 128],
  tvq4: [139, 128, 16],
} as const;
type Span = { offset: number; nbytes: number };
type Tensor = {
  kind: string;
  shape: number[];
  dtype: string;
  code: keyof typeof formats;
  sign_in: string;
  perm_in: string;
  rot_in: number;
  rot_out: number;
  unit: number;
  packed: Span;
  codebook: Span;
  s_row: Span;
  data: Span;
  u8: Span;
  scale: Span;
};
type Manifest = {
  recipe?: {
    code?: string;
    shards?: number;
    v21_recipe?: string;
    role_codes?: { attn?: string; default?: string };
    head?: string;
  };
  format: string;
  version: number;
  model_type: string;
  tensors: Record<string, Tensor>;
  files: Record<string, Span>;
};
type Tokenizer = {
  model: {
    type: string;
    vocab: Record<string, number>;
    merges: [string, string][];
  };
  added_tokens: { id: number; content: string; special: boolean }[];
};
function check(condition: unknown, what: string): asserts condition {
  if (!condition) throw new Error('Unsupported or invalid Tarkh-v2: ' + what);
}

const eagleLayers = [1, 13, 25];
const dsparkLayers = [2, 8, 14, 20, 26];
type Draft = 'draft-eagle3' | 'draft-dspark';
type DraftPack = { file: Blob; spec: Draft };

// The checkpoints omit the chat template. Keep the MiniCPM5 markers for llama.cpp's parser.
export const tarkhChatTemplate: string = String.raw`{{- bos_token }}
{%- set use_tools = tools and tool_choice != 'none' %}
{%- if use_tools %}
  {{- '<|im_start|>system\n' }}
  {%- if messages[0].role == 'system' %}
    {{- messages[0].content + '\n\n' }}
  {%- endif %}
  {{- '# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>' }}
  {%- for tool in tools %}
    {%- if tool_choice is not mapping or tool.function.name == tool_choice.function.name %}
      {{- '\n' + (tool | tojson(ensure_ascii=False)) }}
    {%- endif %}
  {%- endfor %}
  {{- '\n</tools>\n\nTool usage guidelines:' }}
  {%- if tool_choice == 'required' or tool_choice is mapping %}
    {{- '\n- You must call a provided function. Respond with the function call only.' }}
  {%- else %}
    {{- '\n- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.' }}
  {%- endif %}
  {{- '\n- When calling a function, return an XML object within <function ... </function> using:\n<function name="function-name"><param name="param-name">param-value</param></function>\n- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name="param-name"><![CDATA[...multi-line value...]]></param>' }}
  {{- '<|im_end|>\n' }}
{%- endif %}
{%- for m in messages %}
  {%- if m.role == 'tool' %}
    {%- if loop.first or messages[loop.index0 - 1].role != 'tool' %}
      {{- '<|im_start|>user' }}
    {%- endif %}
    {{- '\n<tool_response>\n' + m.content + '\n</tool_response>' }}
    {%- if loop.last or messages[loop.index0 + 1].role != 'tool' %}
      {{- '<|im_end|>\n' }}
    {%- endif %}
  {%- elif not (use_tools and loop.first and m.role == 'system') %}
    {{- '<|im_start|>' + m.role + '\n' }}
    {%- if m.role == 'assistant' and m.reasoning_content and (preserve_thinking is not defined or preserve_thinking) %}
      {{- '<think>\n' + m.reasoning_content.strip('\n') + '\n</think>\n\n' }}
    {%- endif %}
    {{- m.content or '' }}
    {%- if m.tool_calls %}
      {%- for call in m.tool_calls %}
        {%- if not loop.first or m.content %}{{- '\n' }}{%- endif %}
        {{- '<function name="' + call.function.name + '">' }}
        {%- for name, value in call.function.arguments.items() %}
          {{- '<param name="' + name + '">' }}
          {%- if value is string and ('<' in value or '&' in value or '\n' in value) %}
            {{- '<![CDATA[' + value + ']]>' }}
          {%- elif value is string %}
            {{- value }}
          {%- else %}
            {{- value | tojson }}
          {%- endif %}
          {{- '</param>' }}
        {%- endfor %}
        {{- '</function>' }}
      {%- endfor %}
    {%- endif %}
    {{- '<|im_end|>\n' }}
  {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
  {{- '<|im_start|>assistant\n<think>\n' }}
  {%- if enable_thinking is defined and not enable_thinking %}
    {{- '\n</think>\n\n' }}
  {%- endif %}
{%- endif %}`;

function metadataWriter() {
  const w = new Writer();
  let count = 0;
  function key(k: string, type: T) {
    count++;
    w.str(k);
    w.u32(type);
  }
  function str(k: string, v: string) {
    key(k, T.STRING);
    w.str(v);
  }
  function uint(k: string, v: number) {
    key(k, T.UINT32);
    w.u32(v);
  }
  function flag(k: string, v: boolean) {
    key(k, T.BOOL);
    w.bytes(Uint8Array.of(+v));
  }
  function array(k: string, t: T, n: number) {
    key(k, T.ARRAY);
    w.u32(t);
    w.u64(n);
  }
  return {
    w,
    key,
    str,
    uint,
    flag,
    array,
    finish: () => ({ count, bytes: w.finish(1) }),
  };
}

function metadata(tok: Tokenizer, draft?: Draft, large = false) {
  const eagle = draft === 'draft-eagle3',
    dspark = draft === 'draft-dspark';
  const tokens = new Array<string>(130560).fill('');
  const types = new Int32Array(tokens.length).fill(1);
  check(tok.model.type === 'BPE' && tok.model.merges.length === 129794, 'BPE');
  for (const [s, id] of Object.entries(tok.model.vocab)) {
    check(Number.isInteger(id) && id >= 0 && id < tokens.length, 'token id');
    tokens[id] = s;
  }
  for (const t of tok.added_tokens) {
    check(
      Number.isInteger(t.id) && t.id >= 0 && t.id < tokens.length,
      'special token id'
    );
    tokens[t.id] = t.content;
    types[t.id] = t.special ? 3 : 4;
  }
  check(
    tokens.indexOf('') === -1 &&
      tokens[0] === '<s>' &&
      tokens[1] === '</s>' &&
      tokens[130072] === '<|im_start|>' &&
      tokens[130073] === '<|im_end|>',
    'vocabulary'
  );
  const { w, key, str, uint, flag, array, finish } = metadataWriter();
  const arch = dspark ? 'dflash' : eagle ? 'eagle3' : 'minicpm5_moe';
  str('general.architecture', arch);
  str(
    'general.name',
    dspark
      ? 'MiniCPM5-Tarkh-v2-DSpark'
      : eagle
        ? 'MiniCPM5-Tarkh-v2-EAGLE3'
        : 'MiniCPM5-15B-A2.5B-Tarkh-v2' + (large ? '-L' : '')
  );
  str('general.type', 'model');
  const prefix = arch + '.';
  for (const [k, v] of Object.entries({
    block_count: dspark ? 5 : eagle ? 1 : 28,
    context_length: 524288,
    embedding_length: 2048,
    feed_forward_length: eagle ? 1024 : 8192,
    'attention.head_count': eagle ? 16 : 32,
    'attention.head_count_kv': 2,
    'attention.key_length': 128,
    'attention.value_length': 128,
    'rope.dimension_count': 128,
    vocab_size: 130560,
  }))
    uint(prefix + k, v);
  function float(k: string, v: number) {
    key(prefix + k, T.FLOAT32);
    w.bytes(new Uint8Array(new Float32Array([v]).buffer));
  }
  float('rope.freq_base', 5000000);
  float('attention.layer_norm_rms_epsilon', 1e-6);
  if (draft) {
    const taps = dspark ? dsparkLayers : eagleLayers;
    if (dspark) {
      uint('dflash.block_size', 7);
      uint('tokenizer.ggml.mask_token_id', 5);
      flag('dflash.sample_from_anchor', true);
      flag('dflash.has_confidence_head', true);
    } else uint(prefix + 'target_hidden_size', 2048);
    array(prefix + 'target_layers', T.UINT32, taps.length);
    for (const id of taps) w.u32(id);
  } else {
    uint(prefix + 'expert_count', 160);
    uint(prefix + 'expert_used_count', 16);
    uint(prefix + 'expert_feed_forward_length', 512);
    uint(prefix + 'expert_shared_count', 1);
    uint(prefix + 'leading_dense_block_count', 1);
    float('expert_weights_scale', 3.66);
    flag(prefix + 'expert_weights_norm', true);
  }
  str('tokenizer.ggml.model', 'gpt2');
  str('tokenizer.ggml.pre', 'minicpm5');
  uint('tokenizer.ggml.bos_token_id', 0);
  uint('tokenizer.ggml.eos_token_id', 1);
  uint('tokenizer.ggml.padding_token_id', 1);
  uint('tokenizer.ggml.unknown_token_id', 130074);
  flag('tokenizer.ggml.add_bos_token', true);
  flag('tokenizer.ggml.add_eos_token', false);
  flag('tokenizer.ggml.clean_spaces', false);
  array('tokenizer.ggml.tokens', T.STRING, tokens.length);
  for (const token of tokens) w.str(token);
  array('tokenizer.ggml.token_type', T.INT32, types.length);
  w.bytes(new Uint8Array(types.buffer));
  array('tokenizer.ggml.merges', T.STRING, tok.model.merges.length);
  for (const pair of tok.model.merges) w.str(pair.join(' '));
  str('tokenizer.chat_template', tarkhChatTemplate);
  return finish();
}

// int8row stores unsigned bytes biased by 128 and one half scale per row.
// Q8_0 can represent these values exactly by repeating that scale every 32 columns.
export async function embedQ8(values: Blob, scales: Blob, width: number) {
  const s = new Uint16Array(await scales.arrayBuffer());
  const parts: Blob[] = [];
  for (let row = 0; row < s.length; row += 2048) {
    const x = new Uint8Array(
      await values.slice(row * width, (row + 2048) * width).arrayBuffer()
    );
    const out = new Uint8Array((x.length / 32) * 34);
    for (let i = 0, j = 0; i < x.length; i += 32) {
      const scale = s[row + Math.floor(i / width)];
      out[j++] = scale;
      out[j++] = scale >> 8;
      for (let k = 0; k < 32; k++) out[j++] = x[i + k] ^ 128;
    }
    parts.push(new Blob([out]));
  }
  return new Blob(parts);
}

// Q4PACK4R stores four half scales followed by four groups of 16 bytes.
export function unpackQ4(
  src: Uint8Array,
  cols: number,
  tiled: boolean,
  rope: boolean
) {
  const blocks = cols / 32;
  const rows = src.length / (blocks * 18);
  const out = new Uint8Array(src.length);
  for (let r = 0; r < rows; r++) {
    // Convert NeoX half pairs to the adjacent pairs used by llama.cpp EAGLE3.
    const row = rope ? r - (r % 128) + (r % 64) * 2 + ((r >> 6) & 1) : r;
    let dst = row * blocks * 18;
    if (!tiled) {
      out.set(src.subarray(r * blocks * 18, (r + 1) * blocks * 18), dst);
      continue;
    }
    const lane = r % 4;
    for (let b = 0; b < blocks; b++) {
      const tile = ((r >> 2) * blocks + b) * 72;
      out[dst++] = src[tile + 2 * lane];
      out[dst++] = src[tile + 2 * lane + 1];
      const q = tile + 8 + lane * 16;
      for (let i = 0; i < 16; i++) out[dst++] = src[q + i];
    }
  }
  return out;
}

export async function eagleWeights(pack: Blob): Promise<Weight[]> {
  const header = await pack.slice(0, 64).arrayBuffer();
  const magic = (b: ArrayBuffer) => new TextDecoder().decode(b.slice(0, 8));
  check(
    header.byteLength === 64 && magic(header) === 'QE3Q4001',
    'EAGLE-3 magic'
  );
  // Version, hidden width, Q and KV heads, head width, FFN, shortlist, taps.
  const words = new Uint32Array(header);
  const floats = new Float32Array(header);
  check(
    [1, 2048, 16, 2, 128, 1024, 8192, 3].every((v, i) => words[i + 2] === v) &&
      floats[10] === 5000000 &&
      floats[11] === Math.fround(1e-6) &&
      [...eagleLayers, 1].every((v, i) => words[i + 12] === v),
    'MiniCPM5 EAGLE-3 v2 header'
  );
  const matrices: [string, number, number][] = [
    ['fc', 6144, 2048],
    ['blk.0.nextn.eh_proj', 4096, 2048],
    ['blk.0.attn_q', 2048, 2048],
    ['blk.0.attn_k', 2048, 256],
    ['blk.0.attn_v', 2048, 256],
    ['blk.0.attn_output', 2048, 2048],
    ['blk.0.ffn_gate', 2048, 1024],
    ['blk.0.ffn_up', 2048, 1024],
    ['blk.0.ffn_down', 1024, 2048],
    ['output', 2048, 8192],
  ];
  const norms = [
    'blk.0.attn_norm_2',
    'blk.0.attn_norm',
    'blk.0.attn_sub_norm',
    'blk.0.ffn_norm',
    'output_norm',
  ];
  const end = matrices.reduce(
    (n, [, k, m]) => n + ((k * m) / 32) * 18,
    64 + 8192 * 4 + norms.length * 2048 * 4
  );
  const tiled = pack.size === end + 32;
  check(tiled || pack.size === end, 'EAGLE-3 file size');
  if (tiled) {
    const footer = await pack.slice(end).arrayBuffer();
    const f = new DataView(footer);
    check(
      magic(footer) === 'Q4PACK4R' &&
        f.getUint32(8, true) === 1 &&
        f.getUint32(12, true) === matrices.length &&
        f.getBigUint64(16, true) === BigInt(end) &&
        f.getBigUint64(24, true) === 0x51345041434b3452n,
      'EAGLE-3 footer'
    );
  }
  let offset = 64;
  function take(n: number) {
    const start = offset;
    offset += n;
    return pack.slice(start, offset);
  }
  const weights: Weight[] = [];
  function add(name: string, shape: number[], type: number, source: Blob) {
    weights.push({
      name,
      shape,
      type,
      data: layout([{ source, offset: 0, size: source.size }]),
    });
  }
  const ids = new Uint32Array(await take(8192 * 4).arrayBuffer());
  check(
    new Set(ids).size === 8192 && ids.every((id) => id < 130560),
    'EAGLE-3 token map'
  );
  add('d2t', [8192], 27, new Blob([BigInt64Array.from(ids, BigInt)]));
  for (const name of norms) add(name + '.weight', [2048], 0, take(2048 * 4));
  for (const [name, k, m] of matrices) {
    const data = take(((k * m) / 32) * 18);
    const rope = name === 'blk.0.attn_q' || name === 'blk.0.attn_k';
    const q4 =
      tiled || rope
        ? new Blob([
            unpackQ4(new Uint8Array(await data.arrayBuffer()), k, tiled, rope),
          ])
        : data;
    add(name + '.weight', [k, m], 2, q4);
  }
  return weights;
}

// Select rows from TVQ4 without changing the rotation or the quantized weights.
export function gatherTvq4(src: Uint8Array, ids: Uint32Array, cols: number) {
  const dst = new Uint8Array((ids.length * cols) / 2);
  const blocks = cols / 32;
  for (let r = 0; r < ids.length; r++) {
    const id = ids[r];
    for (let b = 0; b < blocks; b++) {
      const from = ((id >> 2) * blocks + b) * 64 + (id % 4) * 16;
      const to = ((r >> 2) * blocks + b) * 64 + (r % 4) * 16;
      for (let j = 0; j < 16; j++) dst[to + j] = src[from + j];
    }
  }
  return dst;
}

async function dsparkHead(head: Weight, ids: Uint32Array): Promise<Weight> {
  const [cols, rows] = head.shape;
  const bytes = virtualShard('', head.data.parts);
  const prefix = 4 + formats.tvq4[2] + 2 * cols + cols / 8;
  const scales = new Uint16Array(
    await bytes.slice(prefix, prefix + 2 * rows).arrayBuffer()
  );
  const start = prefix + 2 * rows;
  const packed = new Uint8Array(
    await bytes.slice(start, start + (rows * cols) / 2).arrayBuffer()
  );
  const data = new Blob([
    Uint16Array.from(ids, (id) => scales[id]),
    gatherTvq4(packed, ids, cols),
  ]);
  return {
    ...head,
    shape: [cols, ids.length],
    data: layout(
      [
        { source: bytes, offset: 0, size: prefix },
        { source: data, offset: 0, size: data.size },
      ],
      ((ids.length * cols) / 256) * 132
    ),
  };
}

export async function dsparkWeights(file: Blob) {
  const header = await file.slice(0, 88).arrayBuffer();
  const u = new Uint32Array(header, 0, Math.floor(header.byteLength / 4));
  const f = new Float32Array(header, 0, u.length);
  check(
    header.byteLength === 88 &&
      new TextDecoder().decode(header.slice(0, 8)) === 'DSPK0001',
    'DSpark magic'
  );
  check(
    [5, 2048, 8192, 32, 2, 128, 7, 5, 130560, 1, 256, 5, 16384].every(
      (v, i) => u[2 + i] === v
    ) &&
      f[15] === 5000000 &&
      f[16] === Math.fround(1e-6) &&
      dsparkLayers.every((v, i) => u[17 + i] === v),
    'MiniCPM5 DSpark Hot-16K header'
  );
  check(file.size === 274692476, 'DSpark file size');
  let offset = 88;
  function take(n: number) {
    const start = offset;
    offset += n;
    check(offset <= file.size, 'DSpark truncated tensor');
    return file.slice(start, offset);
  }
  const weights: Weight[] = [];
  function add(name: string, shape: number[], type: number, source: Blob) {
    const size = source.size;
    weights.push({
      name,
      shape,
      type,
      data: layout([{ source, offset: 0, size }], Math.ceil(size / 32) * 32),
    });
  }
  const ids = new Uint32Array(await take(16384 * 4).arrayBuffer());
  check(
    new Set(ids).size === 16384 && ids.every((id) => id < 130560),
    'DSpark token map'
  );
  add('d2t', [ids.length], 27, new Blob([BigInt64Array.from(ids, BigInt)]));
  function norm(name: string, width = 2048) {
    add(name + '.weight', [width], 0, take(width * 4));
  }
  async function q4(name: string, cols: number, rows: number) {
    const dims = new Uint32Array(await take(8).arrayBuffer());
    check(dims[0] === rows && dims[1] === cols, 'DSpark ' + name);
    const src = new Uint8Array(
      await take(((cols * rows) / 32) * 18).arrayBuffer()
    );
    add(
      name + '.weight',
      [cols, rows],
      2,
      new Blob([unpackQ4(src, cols, true, false)])
    );
  }
  norm('enc.output_norm');
  norm('output_norm');
  await q4('fc', 10240, 2048);
  for (let i = 0; i < 5; i++) {
    const p = 'blk.' + i + '.';
    norm(p + 'attn_norm');
    norm(p + 'attn_q_norm', 128);
    norm(p + 'attn_k_norm', 128);
    norm(p + 'ffn_norm');
    await q4(p + 'attn_q', 2048, 4096);
    await q4(p + 'attn_k', 2048, 256);
    await q4(p + 'attn_v', 2048, 256);
    await q4(p + 'attn_output', 4096, 2048);
    await q4(p + 'ffn_gate', 2048, 8192);
    await q4(p + 'ffn_up', 2048, 8192);
    await q4(p + 'ffn_down', 8192, 2048);
  }
  add('conf_proj.weight', [2304, 1], 0, take(2304 * 4));
  add('conf_proj.bias', [1], 0, take(4));
  // W1 reads any previous token. W2 predicts only the shortlisted tokens.
  const stride = (256 / 32) * 34;
  const w2 = new Uint8Array(await take(130560 * stride).arrayBuffer());
  const hot = new Uint8Array(ids.length * stride);
  ids.forEach((id, i) =>
    hot.set(w2.subarray(id * stride, (id + 1) * stride), i * stride)
  );
  add('markov_w2.weight', [256, ids.length], 8, new Blob([hot]));
  add('markov_w1.weight', [256, 130560], 8, take(130560 * stride));
  check(offset === file.size, 'DSpark trailing data');
  return { weights, ids };
}

type Qwen4Variant = 'v2' | 'v2-M';

export function qwen4Variant(recipe: Manifest['recipe']): Qwen4Variant {
  if (recipe?.v21_recipe === 'M-NEON-128-L0hot-D4sh') return 'v2-M';
  check(
    recipe?.v21_recipe === undefined &&
      recipe?.role_codes?.attn === 'tvq2p5' &&
      recipe.role_codes.default === 'tvq2' &&
      recipe.head === 'tvq3',
    'expected Qwen4 v2 or v2-M'
  );
  return 'v2';
}

export function qwen4LayerFormats(variant: Qwen4Variant, layer: number) {
  const edge = layer === 0 || layer === 39;
  const mobile = variant === 'v2-M';
  const attn = mobile && edge ? 'tvq4' : 'tvq2p5';
  const mlp = mobile ? attn : edge ? 'tvq2p5' : 'tvq2';
  return {
    mixed: mobile && !edge,
    attn,
    mlp,
    shared: mobile ? 'tvq4' : mlp,
    ple: mobile ? 'tvq4' : 'tvq2',
  } as const;
}

export function qwen4IndexerTopK(budget: unknown, override?: number) {
  check(budget === 2048 || budget === 4096, 'Qwen4 indexer_budget');
  const topK = override === undefined ? budget : override;
  check(
    topK === 2048 || topK === 4096,
    'tarkh_indexer_top_k must be 2048 or 4096'
  );
  return topK;
}

// Qwen4 GSQ-RCO stores the full PLE in the second GGUF. Only the main weights go through wasm32 files.
export async function qwen4Gguf(main: Blob, table: Blob, topK?: number) {
  const h = await readHeader(main);
  const p = await readHeader(table);
  const row = p.tensors[0];
  const bytes = new Map([
    [41, 18], // Q1_0
    [143, 28], // PTQ1_0
    [42, 36], // two Q2_0 blocks
  ]).get(row?.type);
  const rows = 160003584;
  if (
    h.arch !== 'qwen4exp' ||
    h.splitCount !== 2 ||
    h.splitNo !== 0 ||
    p.splitCount !== 2 ||
    p.splitNo !== 1 ||
    h.splitTensors !== h.tensors.length + 1 ||
    p.splitTensors !== h.splitTensors ||
    p.tensors.length !== 1 ||
    row.name !== 'per_layer_token_embd.weight' ||
    row.shape.join() !== '128,' + rows ||
    row.offset !== 0 ||
    !bytes ||
    table.size !== p.dataStart + rows * bytes ||
    h.tensors.some((t) => t.name === row.name)
  ) {
    throw new Error('Expected Qwen4 GGUF and its Q1, PTQ1 or Q2 PLE shard');
  }
  // Match the Qwen4 chat and indexer options used by the browser demos.
  for (const kv of h.kvs) {
    const w = new Writer();
    w.str(kv.key);
    if (kv.key === 'tokenizer.chat_template') {
      w.u32(T.STRING);
      w.str(qwen4Template);
    } else if (
      kv.key === 'qwen4exp.attention.indexer.top_k' &&
      topK !== undefined
    ) {
      w.u32(T.UINT32);
      w.u32(qwen4IndexerTopK(2048, topK));
    } else continue;
    kv.raw = w.finish(1);
  }
  return { files: splitGgufData(main, h), ple: table.slice(p.dataStart) };
}

export async function prepareTarkhFiles(
  blobs: Blob[],
  draft?: Blob | string,
  indexerTopK?: number
) {
  const files = [...blobs];
  const tarkh: Blob[] = [];
  let pack: DraftPack | undefined;
  for (const file of draft instanceof Blob ? [...blobs, draft] : blobs) {
    const magic = new TextDecoder().decode(
      await file.slice(0, 8).arrayBuffer()
    );
    if (magic === 'TARKH001' && file !== draft) tarkh.push(file);
    if (!magic.startsWith('QE3Q') && !magic.startsWith('DSPK')) {
      check(
        !(file instanceof File && /\.dspk$/i.test(file.name)),
        'DSpark magic'
      );
      check(
        !(file instanceof File && /\.pack$/i.test(file.name)),
        'EAGLE-3 magic'
      );
      continue;
    }
    check(!pack && (!draft || draft === file), 'multiple draft models');
    pack = {
      file,
      spec: magic.startsWith('DSPK') ? 'draft-dspark' : 'draft-eagle3',
    };
    if (file !== draft) files.splice(files.indexOf(file), 1);
  }
  const spec = pack?.spec;
  if (pack)
    check(files.length === 1, spec + ' requires one MiniCPM5 Tarkh-v2 model');
  let table: [Blob, number, Manifest] | undefined;
  let sidecar: Blob | undefined;
  if (tarkh.length && files.length > 1 && !pack) {
    for (const file of tarkh) {
      const prefix = await file.slice(0, 16).arrayBuffer();
      check(prefix.byteLength === 16, 'header length');
      const start = 16 + Number(new DataView(prefix).getBigUint64(8, true));
      if (start > 65536 || start > file.size || start % 64) continue;
      const h: Manifest = JSON.parse(await file.slice(16, start).text());
      if (h.model_type !== 'qwen4_ple_table') continue;
      check(!table, 'multiple PLE files');
      table = [file, start, h];
      files.splice(files.indexOf(file), 1);
    }
    const extra = files.filter((f) => !tarkh.includes(f));
    if (extra.length || draft) {
      check(
        extra.length <= 1 && !(draft && extra.length),
        'expected one Qwen4 vision projector or DFlash-2 draft'
      );
      check(table, 'Qwen4 requires qwen4_ple.tarkh or a TVQ3/TVQ4 PLE file');
      const file = draft ?? extra[0];
      check(file instanceof Blob, 'expected a local Qwen4 DFlash-2 GGUF');
      const { arch, tensors } = await readHeader(file);
      const shape = (name: string) =>
        tensors.find((t) => t.name === name)?.shape.join();
      if (draft || arch === 'dflash') {
        check(
          arch === 'dflash' &&
            shape('fc.weight') === '10240,2048' &&
            shape('selector_hidden.weight') === '2048,256' &&
            shape('selector_predecessor.weight') === '256,248320' &&
            shape('selector_successor.weight') === '256,248320',
          'expected a Qwen4-35B-A3B DFlash-2 GGUF'
        );
      } else {
        check(
          arch === 'clip' &&
            shape('v.patch_embd.weight') === '16,16,3,1152' &&
            shape('mm.2.weight') === '4608,2048',
          'expected a Qwen4-35B-A3B vision projector GGUF'
        );
      }
      if (!draft) {
        sidecar = file;
        files.splice(files.indexOf(file), 1);
      }
    }
    check(files.length === 1, 'expected one Tarkh model');
  }
  const ple = table && (await qwen4Ple(...table));
  const converted =
    files.length === 1
      ? await prepareTarkh(files[0], pack, ple, indexerTopK)
      : null;
  check(!ple || converted, 'PLE requires Qwen4 Tarkh');
  check(!pack || converted, spec + ' requires MiniCPM5 Tarkh-v2');
  const modelFiles: Blob[] = converted ?? files;
  if (sidecar) modelFiles.push(sidecar);
  return { files: modelFiles, spec, ple: ple?.blob };
}

// Both expert projections have 2048 x 512 weights. GGML needs a fixed
// tensor size, so pad once after all variable-sized matrices.
export function mixedExperts(
  experts: { code: Tensor['code']; data: Layout }[]
) {
  const qwen = experts.length === 256;
  check(qwen || experts.length === 160, 'expert count');
  const index = new Uint32Array(experts.length);
  const parts: Piece[] = [];
  let offset = index.byteLength;
  let hot = 0;
  for (const [i, { code, data }] of experts.entries()) {
    if (qwen)
      check(code === 'tvq1p5_2d' || code === 'tvq2', 'Qwen4 M expert format');
    else check(code === 'tvq2p5' || code === 'tvq4', 'v2-L expert format');
    check(data.size % 4 === 0, 'expert alignment');
    const tag = qwen ? 2 + Number(code === 'tvq2') : Number(code === 'tvq4');
    index[i] = offset + tag;
    hot += tag & 1;
    offset += data.size;
    parts.push(...data.parts);
  }
  check(
    qwen ? hot === 128 : hot === 56 || hot === 80,
    qwen ? 'Qwen4 M expert mix' : 'v2-L expert mix'
  );
  const [type, block] = qwen ? [142, 60] : hot === 56 ? [140, 100] : [141, 108];
  parts.unshift({
    source: new Blob([index]),
    offset: 0,
    size: index.byteLength,
  });
  return {
    type,
    data: layout(parts, ((2048 * 512) / 256) * experts.length * block),
  };
}

export async function prepareTarkh(
  blob: Blob,
  pack?: DraftPack,
  ple?: QwenPle,
  indexerTopK?: number
): Promise<File[] | null> {
  const prefix = await blob.slice(0, 16).arrayBuffer();
  const magic = new TextDecoder().decode(prefix.slice(0, 8));
  if (!magic.startsWith('TARKH')) return null;
  check(magic === 'TARKH001' && prefix.byteLength === 16, 'magic');
  const start = 16 + Number(new DataView(prefix).getBigUint64(8, true));
  check(
    start % 64 === 0 && start <= 16 * 1024 ** 2 && start < blob.size,
    'header length'
  );
  const h: Manifest = JSON.parse(await blob.slice(16, start).text());
  check(h.model_type !== 'qwen4_ple_table', 'PLE requires Qwen4 Tarkh');
  check(
    h.format === 'tarkh' &&
      h.version === 1 &&
      (h.model_type === 'minicpm5_moe' || h.model_type === 'qwen4_moe'),
    'model'
  );
  function piece(p: Span, bytes: number): Piece {
    check(
      p &&
        Number.isSafeInteger(p.offset) &&
        p.offset >= 0 &&
        p.nbytes === bytes &&
        start + p.offset + bytes <= blob.size,
      'payload span'
    );
    return { source: blob, offset: start + p.offset, size: bytes };
  }
  function span(p: Span, bytes: number) {
    const { offset } = piece(p, bytes);
    return blob.slice(offset, offset + bytes);
  }
  async function json(name: string, limit: number) {
    const p = h.files[name];
    check(
      p && Number.isSafeInteger(p.nbytes) && p.nbytes > 0 && p.nbytes < limit,
      name
    );
    return JSON.parse(await span(p, p.nbytes).text());
  }
  const cfg = await json('config.json', 65536);
  const weights: Weight[] = [];
  function tensor(name: string, kind: string, ...shape: number[]) {
    const t = h.tensors[name];
    check(
      t?.kind === kind &&
        t.shape.length === shape.length &&
        shape.every((d, i) => d === t.shape[i]),
      name
    );
    return t;
  }
  const units: number[] = [];
  const perms = new Map<Tensor, Piece>();
  const unitParts: Piece[] = [];
  const fromBlob = (source: Blob) =>
    layout([{ source, offset: 0, size: source.size }]);
  // Tarkh groups two value heads per key. GGML cycles through all keys first.
  function vHead(i: number) {
    return (i % 16) * 2 + Math.floor(i / 16);
  }
  const outputPerms = new Set<Tensor>();
  function matrix(
    t: Tensor,
    first: number,
    rows: number,
    step = rows,
    mixed = false,
    vStart = -1
  ) {
    const [n, k] = t.shape;
    check(
      Object.hasOwn(formats, t.code) &&
        t.rot_in === 256 &&
        t.rot_out === 1 &&
        Number.isFinite(t.unit) &&
        t.unit > 0,
      'TVQ'
    );
    const [, block, cb] = formats[t.code];
    const perm = tensor(t.perm_in, 'perm', k);
    check(perm.dtype === 'U16', 'permutation');
    const signs = tensor(t.sign_in, 'signs', k);
    const packed = piece(t.packed, ((n * k) / 256) * block);
    const scales = piece(t.s_row, n * 2);
    // Each matrix starts with unit, codebook, permutation, signs and row scales.
    const unit = { offset: unitParts.length * 4, size: 4 };
    units.push(t.unit);
    unitParts.push(unit);
    if (!perms.has(perm)) perms.set(perm, piece(perm.data, k * 2));
    const parts: Piece[] = [
      unit,
      piece(t.codebook, cb),
      perms.get(perm)!,
      piece(signs.data, k / 8),
    ];
    for (const [src, stride] of [
      [scales, 2],
      [packed, (k / 256) * block],
    ] as const) {
      if (vStart >= 0) {
        if (vStart) parts.push({ ...src, size: vStart * stride });
        for (let i = 0; i < 32; i++)
          parts.push({
            source: blob,
            offset: src.offset + (vStart + 128 * vHead(i)) * stride,
            size: 128 * stride,
          });
        continue;
      }
      for (let i = first; i < n; i += step)
        parts.push({
          source: blob,
          offset: src.offset + i * stride,
          size: rows * stride,
        });
    }

    // The four extra bytes per block reserve room for the matrix header.
    const size = (((n / step) * rows * k) / 256) * (block + 4);

    return layout(parts, mixed ? undefined : size);
  }
  function linear(
    dst: string,
    src: string,
    n: number,
    k: number,
    code: Tensor['code']
  ) {
    const t = tensor(src, 'tvq', n, k);
    check(t.code === code && formats[code]?.[0] > 0, src);
    const vStart = src.endsWith('linear_attn.in_proj_qkv.weight')
      ? 4096
      : src.endsWith('linear_attn.in_proj_z.weight')
        ? 0
        : -1;
    // Apply the inverse head order to the column permutation of the output projection.
    if (src.endsWith('linear_attn.out_proj.weight'))
      outputPerms.add(h.tensors[t.perm_in]);
    weights.push({
      name: dst + '.weight',
      shape: [k, n],
      type: formats[code][0],
      data: matrix(t, 0, n, n, false, vStart),
    });
  }
  async function exact(name: string, src: string, ...shape: number[]) {
    const t = tensor(src, 'exact', ...shape);
    const count = shape.reduce((a, b) => a * b);
    check(t.dtype === 'BF16' || t.dtype === 'F32', src);
    let data = span(t.data, count * (t.dtype === 'BF16' ? 2 : 4));
    if (t.dtype === 'BF16') {
      const u = new Uint16Array(await data.arrayBuffer());
      data = new Blob([Uint32Array.from(u, (x) => x << 16)]);
    }
    if (h.model_type === 'qwen4_moe') {
      const x = new Float32Array(await data.arrayBuffer());
      if (src.endsWith('A_log'))
        for (let i = 0; i < x.length; i++) x[i] = -Math.exp(x[i]);
      if (src.includes('norm') && !src.endsWith('linear_attn.norm.weight'))
        for (let i = 0; i < x.length; i++) x[i] += 1;
      if (src.includes('.linear_attn.') && !src.endsWith('norm.weight')) {
        const y = x.slice();
        // The convolution packs Q and K before V. Only the V channels move.
        const start = src.endsWith('conv1d.weight') ? 4096 * 4 : 0;
        const width = (x.length - start) / 32;
        for (let i = 0; i < 32; i++) {
          const from = start + vHead(i) * width;
          x.set(y.subarray(from, from + width), start + i * width);
        }
      }
      if (src.endsWith('linear_attn.conv1d.weight')) shape = [8192, 4];
      if (src.endsWith('shared_expert_gate.weight')) shape = [2048];
      data = new Blob([x]);
    }
    weights.push({
      name,
      shape: shape.reverse(),
      type: 0,
      data: fromBlob(data),
    });
  }
  async function qwen4Weights(
    c: Record<string, unknown>,
    variant: Qwen4Variant
  ) {
    check(
      c?.model_type === 'qwen4_moe_text' &&
        c.hidden_size === 2048 &&
        c.num_hidden_layers === 40 &&
        c.num_experts === 256 &&
        c.num_experts_per_tok === 8 &&
        c.moe_intermediate_size === 512 &&
        c.vocab_size === 248320 &&
        c.hc_count === 4 &&
        c.hc_lowrank === 256 &&
        c.full_attention_interval === 4 &&
        c.linear_num_key_heads === 16 &&
        c.linear_num_value_heads === 32 &&
        c.head_dim === 256 &&
        c.num_attention_heads === 16 &&
        c.num_key_value_heads === 2 &&
        c.indexer_compress_ratio === 4 &&
        c.ngram_size === 3 &&
        c.heads_per_ngram === 8 &&
        Array.isArray(c.ple_layer_ids) &&
        c.ple_layer_ids.join() === '2',
      'Qwen4 configuration'
    );
    const base = 'model.language_model.';
    const e = tensor(base + 'embed_tokens.weight', 'int8row', 248320, 2048);
    const emb = await embedQ8(
      span(e.u8, 248320 * 2048),
      span(e.scale, 248320 * 2),
      2048
    );
    weights.push({
      name: 'token_embd.weight',
      shape: [2048, 248320],
      type: 8,
      data: fromBlob(emb),
    });
    linear('output', 'lm_head.weight', 248320, 2048, 'tvq3');
    const head = base + 'hyper_connection_mixer.';
    await exact('output_hc_norm.weight', head + 'hc_norm.weight', 8192);
    await exact(
      'output_hc_down.weight',
      head + 'input_mix_weight_down.weight',
      256,
      8192
    );
    await exact(
      'output_hc_up.weight',
      head + 'input_mix_weight_up.weight',
      8192,
      256
    );
    for (let i = 0; i < 40; i++) {
      const src = base + 'layers.' + i + '.',
        dst = 'blk.' + i + '.';
      const {
        mixed,
        attn,
        mlp,
        shared,
        ple: pleCode,
      } = qwen4LayerFormats(variant, i);
      for (const role of ['attn', 'mlp']) {
        const code = role === 'attn' ? attn : mlp;
        const hc = src + role + '_hyper_connection.',
          out = dst + 'hc_' + (role === 'mlp' ? 'ffn' : 'attn') + '_';
        await exact(out + 'norm.weight', hc + 'hc_norm.weight', 8192);
        await exact(
          out + 'inject.weight',
          hc + 'block_inject_weight.weight',
          4,
          8192
        );
        linear(
          out + 'down',
          hc + 'input_mix_weight_down.weight',
          256,
          8192,
          code
        );
        linear(out + 'up', hc + 'input_mix_weight_up.weight', 8192, 256, code);
      }
      if (i === 1) {
        const p = src + 'ple.';
        linear(dst + 'ple_key', p + 'key_proj.weight', 8192, 2048, pleCode);
        linear(dst + 'ple_value', p + 'value_proj.weight', 2048, 2048, pleCode);
        for (const name of ['norm_conv', 'norm_key', 'norm_query'])
          await exact(
            dst + 'ple_' + name + '.weight',
            p + name + '.weight',
            8192
          );
        await exact(dst + 'ple_conv1d.weight', p + 'conv1d.weight', 8192, 1, 4);
      }
      if (i % 4 === 3) {
        const a = src + 'self_attn.';
        for (const name of ['q', 'k', 'v'])
          linear(
            dst + 'attn_' + name,
            a + name + '_proj.weight',
            name === 'q' ? 8192 : 512,
            2048,
            attn
          );
        linear(dst + 'attn_output', a + 'o_proj.weight', 2048, 4096, attn);
        linear(
          dst + 'indexer.q_proj',
          a + 'indexer.index_qk_proj.weight',
          640,
          2048,
          attn
        );
        for (const name of ['q', 'k']) {
          await exact(
            dst + 'attn_' + name + '_norm.weight',
            a + name + '_norm.weight',
            256
          );
          await exact(
            dst + 'indexer.' + name + '_norm.weight',
            a + 'indexer.' + name + '_layernorm.weight',
            128
          );
        }
      } else {
        const a = src + 'linear_attn.';
        linear(dst + 'attn_qkv', a + 'in_proj_qkv.weight', 8192, 2048, attn);
        linear(dst + 'attn_gate', a + 'in_proj_z.weight', 4096, 2048, attn);
        linear(dst + 'ssm_out', a + 'out_proj.weight', 2048, 4096, attn);
        await exact(dst + 'ssm_conv1d.weight', a + 'conv1d.weight', 8192, 1, 4);
        await exact(dst + 'ssm_a', a + 'A_log', 32);
        await exact(dst + 'ssm_dt.bias', a + 'dt_bias', 32);
        await exact(dst + 'ssm_beta.weight', a + 'in_proj_b.weight', 32, 2048);
        await exact(dst + 'ssm_alpha.weight', a + 'in_proj_a.weight', 32, 2048);
        await exact(dst + 'ssm_norm.weight', a + 'norm.weight', 128);
      }
      await exact(
        dst + 'ffn_gate_inp.weight',
        src + 'mlp.gate.weight',
        256,
        2048
      );
      await exact(
        dst + 'ffn_gate_inp_shexp.weight',
        src + 'mlp.shared_expert_gate.weight',
        1,
        2048
      );
      for (const p of ['gate', 'up', 'down']) {
        const down = p === 'down',
          k = down ? 512 : 2048,
          n = down ? 2048 : 512;
        linear(
          dst + 'ffn_' + p + '_shexp',
          src + 'mlp.shared_expert.' + p + '_proj.weight',
          n,
          k,
          shared
        );
        const name = dst + 'ffn_' + p + '_exps.weight',
          shape = [k, n, 256];
        const experts = Array.from({ length: 256 }, (_, j) => {
          const t = tensor(
            src + 'mlp.experts.' + j + (down ? '.down' : '.gate_up'),
            'tvq',
            down ? 2048 : 1024,
            k
          );
          check(mixed || t.code === 'tvq2', name);
          return {
            code: t.code,
            data: matrix(t, p === 'up' ? 512 : 0, n, t.shape[0], mixed),
          };
        });
        if (mixed) weights.push({ name, shape, ...mixedExperts(experts) });
        else
          weights.push({
            name,
            shape,
            type: formats.tvq2[0],
            data: layout(experts.flatMap((x) => x.data.parts)),
          });
      }
    }
  }
  if (h.model_type === 'qwen4_moe') {
    check(
      !pack && ple,
      'Qwen4 requires qwen4_ple.tarkh or a TVQ3/TVQ4 PLE file without a MiniCPM5 draft'
    );
    const variant = qwen4Variant(h.recipe);
    const topK = qwen4IndexerTopK(cfg.text_config?.indexer_budget, indexerTopK);
    await qwen4Weights(cfg.text_config, variant);
    // In v2 the two PLE projections share one input permutation.
    await finishUnits(variant === 'v2' ? 402 : 403);
    const ranks = h.files['tiktoken.model'];
    check(ranks?.nbytes > 0 && ranks.nbytes < 8 * 1024 ** 2, 'tiktoken.model');
    const tok = await json('tokenizer_config.json', 65536);
    return shards(
      weights,
      qwen4Metadata(
        await span(ranks, ranks.nbytes).text(),
        tok.added_tokens_decoder,
        ple,
        topK,
        variant
      )
    );
  }
  check(!ple, 'unexpected PLE');
  check(
    cfg.model_type === 'minicpm5_moe' &&
      cfg.num_hidden_layers === 28 &&
      cfg.hidden_size === 2048 &&
      cfg.num_attention_heads === 32 &&
      cfg.num_key_value_heads === 2 &&
      cfg.head_dim === 128 &&
      cfg.rope_theta === 5000000 &&
      cfg.rms_norm_eps === 1e-6 &&
      cfg.max_position_embeddings === 524288 &&
      cfg.vocab_size === 130560 &&
      cfg.intermediate_size === 8192 &&
      cfg.moe_intermediate_size === 512 &&
      cfg.first_k_dense_replace === 1 &&
      cfg.n_shared_experts === 1 &&
      cfg.routed_scaling_factor === 3.66 &&
      cfg.n_routed_experts === 160 &&
      cfg.num_experts_per_tok === 16 &&
      cfg.use_gated_attention,
    'expected MiniCPM5-15B-A2.5B'
  );
  const dense = h.tensors['model.layers.0.self_attn.q_proj.weight']?.code;
  check(dense === 'tvq3' || dense === 'tvq4', 'attention format');
  const large = dense === 'tvq4';
  const e = tensor('model.embed_tokens.weight', 'int8row', 130560, 2048);
  const embedding = await embedQ8(
    span(e.u8, 130560 * 2048),
    span(e.scale, 130560 * 2),
    2048
  );
  weights.push({
    name: 'token_embd.weight',
    shape: [2048, 130560],
    type: 8,
    data: fromBlob(embedding),
  });
  await exact('output_norm.weight', 'model.norm.weight', 2048);
  linear('output', 'lm_head.weight', 130560, 2048, 'tvq4');
  for (let i = 0; i < 28; i++) {
    const src = 'model.layers.' + i + '.',
      dst = 'blk.' + i + '.';
    await exact(dst + 'attn_norm.weight', src + 'input_layernorm.weight', 2048);
    await exact(
      dst + 'ffn_norm.weight',
      src + 'post_attention_layernorm.weight',
      2048
    );
    const q = tensor(src + 'self_attn.q_proj.weight', 'tvq', 8192, 2048);
    check(q.code === dense, 'Q projection');
    for (const [name, first] of [
      ['q', 0],
      ['gate', 128],
    ] as const) {
      weights.push({
        name: dst + 'attn_' + name + '.weight',
        shape: [2048, 4096],
        type: formats[dense][0],
        data: matrix(q, first, 128, 256),
      });
    }
    for (const p of ['k', 'v'])
      linear(
        dst + 'attn_' + p,
        src + 'self_attn.' + p + '_proj.weight',
        256,
        2048,
        dense
      );
    linear(
      dst + 'attn_output',
      src + 'self_attn.o_proj.weight',
      2048,
      4096,
      dense
    );
    for (const p of ['gate', 'up', 'down']) {
      const ff = i ? 512 : 8192;
      linear(
        dst + 'ffn_' + p + (i ? '_shexp' : ''),
        src + 'mlp.' + (i ? 'shared_experts.' : '') + p + '_proj.weight',
        p === 'down' ? 2048 : ff,
        p === 'down' ? ff : 2048,
        dense
      );
    }
    if (!i) continue;
    await exact(
      dst + 'ffn_gate_inp.weight',
      src + 'mlp.gate.weight',
      160,
      2048
    );
    await exact(
      dst + 'exp_probs_b.bias',
      src + 'mlp.gate.e_score_correction_bias',
      160
    );
    for (const p of ['gate', 'up', 'down']) {
      const down = p === 'down',
        k = down ? 512 : 2048,
        n = down ? 2048 : 512;
      const experts = [];
      for (let j = 0; j < 160; j++) {
        const name = src + 'mlp.experts.' + j + (down ? '.down' : '.gate_up');
        const t = tensor(name, 'tvq', down ? 2048 : 1024, k);
        experts.push({
          code: t.code,
          data: matrix(t, p === 'up' ? 512 : 0, n, t.shape[0], large),
        });
      }
      const name = dst + 'ffn_' + p + '_exps.weight';
      const shape = [k, n, 160];
      if (large) {
        weights.push({ name, shape, ...mixedExperts(experts) });
      } else {
        const code = experts[0].code;
        check(
          (code === 'tvq2' || code === 'tvq2p5') &&
            experts.every((e) => e.code === code),
          name
        );
        weights.push({
          name,
          shape,
          type: formats[code][0],
          data: layout(experts.flatMap((e) => e.data.parts)),
        });
      }
    }
  }
  async function finishUnits(expected: number) {
    // Validate shared permutations once, before a kernel can use them as indices.
    check(perms.size === expected, 'permutation count');
    for (const [perm, part] of perms) {
      const data = await span(perm.data, part.size).arrayBuffer();
      const seen = new Uint8Array(part.size / 2);
      for (const i of new Uint16Array(data)) {
        check(i < seen.length && !seen[i], 'permutation index');
        seen[i] = 1;
      }
      if (outputPerms.has(perm)) {
        const ids = new Uint16Array(data);
        for (let j = 0; j < ids.length; j++) {
          const head = ids[j] >> 7;
          ids[j] = ((head % 2) * 16 + (head >> 1)) * 128 + (ids[j] % 128);
        }
        part.source = new Blob([ids]);
        part.offset = 0;
      }
    }
    const unitBlob = new Blob([new Float32Array(units)]);
    for (const p of unitParts) p.source = unitBlob;
  }
  await finishUnits(167);
  const tok = await json('tokenizer.json', 32 * 1024 ** 2);
  const files = shards(weights, metadata(tok, undefined, large));
  if (pack) {
    let draft: Weight[];
    if (pack.spec === 'draft-dspark') {
      const { weights: layers, ids } = await dsparkWeights(pack.file);
      const head = weights.find((w) => w.name === 'output.weight')!;
      draft = [...layers, await dsparkHead(head, ids)];
    } else {
      draft = await eagleWeights(pack.file);
    }
    files.push(...shards(draft, metadata(tok, pack.spec)));
  }
  return files;
}

type QwenPle = {
  blob: Blob;
  multipliers: number[];
  offsets: number[];
  sizes: number[];
};

async function qwen4Ple(
  file: Blob,
  start: number,
  h: Manifest
): Promise<QwenPle> {
  const prefix = 'model.language_model.layers.1.ple.ple_embedding.';
  check(
    h.format === 'tarkh' && h.version === 1 && h.recipe && h.tensors,
    'PLE header'
  );
  const rows = 1250028;
  function read(s: Span, size: number) {
    check(
      s &&
        s.nbytes === size &&
        Number.isSafeInteger(s.offset) &&
        s.offset >= 0 &&
        start + s.offset + size <= file.size,
      'PLE span'
    );
    return file.slice(start + s.offset, start + s.offset + size);
  }
  async function constants(name: string, n: number) {
    const t = h.tensors[prefix + name];
    check(
      t?.dtype === 'I64' && t.kind === 'exact' && t.shape.join() === String(n),
      name
    );
    const values = Array.from(
      new BigInt64Array(await read(t.data, n * 8).arrayBuffer()),
      Number
    );
    check(
      values.every((v) => Number.isSafeInteger(v) && v >= 0),
      name
    );
    return values;
  }
  const multipliers = await constants('layer_multipliers', 3);
  const offsets = await constants('ngram_heads_offsets', 16);
  const sizes = await constants('ngram_heads_vocab_sizes', 16);
  check(
    multipliers.every((x) => x > 0) &&
      sizes.every((x, i) => x > 0 && offsets[i] + x <= rows * 128),
    'PLE head ranges'
  );
  const { code, shards } = h.recipe;
  check(
    shards === 128 && (code === 'tvq2' || code === 'tvq3' || code === 'tvq4'),
    'PLE format'
  );
  const [, block, cb] = formats[code];
  const parts: BlobPart[] = [];
  for (let i = 0; i < shards; i++) {
    const t = h.tensors[prefix + 'ngram_embedding.shard_' + i + '.weight'];
    check(
      t?.kind === 'tvq' &&
        t.code === code &&
        !t.sign_in &&
        !t.perm_in &&
        t.shape.join() === rows + ',128' &&
        t.rot_in === 1 &&
        t.rot_out === 1 &&
        Number.isFinite(t.unit) &&
        t.unit > 0,
      'PLE shard ' + i
    );
    parts.push(
      new Float32Array([t.unit]),
      read(t.codebook, cb),
      read(t.s_row, rows * 2),
      read(t.packed, rows * (block / 2))
    );
  }
  return { blob: new Blob(parts), multipliers, offsets, sizes };
}

// Qwen4 uses compact thinking tags and the Qwen XML tool parser. MTMD wraps the image markers.
export const qwen4Template = String.raw`{%- set effort = reasoning_effort or ('high' if enable_thinking else 'off') %}
{{- '<|im_start|>system\nReasoning effort is set to ' + effort + '.' }}
{%- if tools and tool_choice != 'none' %}
  {{- '\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n' }}
  {%- for tool in tools %}
    {%- if tool_choice is not mapping or tool.function.name == tool_choice.function.name %}
      {{- (tool | tojson(ensure_ascii=False)) + '\n' }}
    {%- endif %}
  {%- endfor %}
  {{- '</tools>\n\n' }}
  {%- if tool_choice == 'required' or tool_choice is mapping %}
    {{- 'You must call a function. ' }}
  {%- endif %}
  {{- 'If you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>' }}
{%- endif %}
{{- '<|im_end|>\n' }}
{#- Match text results to the preceding assistant calls. Keep ambiguous groups in input order. -#}
{%- set ordered = [] %}
{%- set group = namespace(calls=[], pending=[], seen=[], valid=true) %}
{%- for m in messages + [none] %}
  {%- if m is not none and m.role == 'tool' %}
    {%- set match = namespace(position=-1) %}
    {%- for call in group.calls %}
      {%- if m.tool_call_id and m.tool_call_id == call.id %}
        {%- if match.position != -1 %}{%- set group.valid = false %}{%- endif %}
        {%- set match.position = loop.index0 %}
      {%- endif %}
    {%- endfor %}
    {%- if match.position == -1 or match.position in group.seen or m.content is not string %}
      {%- set group.valid = false %}
    {%- endif %}
    {%- set _ = group.seen.append(match.position) %}
    {%- set _ = group.pending.append({'position': match.position, 'message': m}) %}
  {%- else %}
    {%- if group.valid and group.pending | length > 1 %}
      {%- set group.pending = group.pending | sort(attribute='position') %}
    {%- endif %}
    {%- for entry in group.pending %}{%- set _ = ordered.append(entry.message) %}{%- endfor %}
    {%- if m is not none %}
      {%- set _ = ordered.append(m) %}
      {%- set group.calls = (m.tool_calls or []) if m.role == 'assistant' else [] %}
      {%- set group.pending = [] %}
      {%- set group.seen = [] %}
      {%- set group.valid = true %}
    {%- endif %}
  {%- endif %}
{%- endfor %}
{%- for m in ordered %}
  {{- '<|im_start|>' + ('system' if m.role == 'developer' else m.role) + '\n' }}
  {%- if m.role == 'assistant' %}
    {{- '<think>' + (m.reasoning_content or '') + '</think>' }}
  {%- endif %}
  {%- if m.content is string %}
    {{- m.content }}
  {%- elif m.content %}
    {%- for part in m.content %}{{- part.text }}{%- endfor %}
  {%- endif %}
  {%- if m.role == 'assistant' and m.tool_calls %}
    {%- for call in m.tool_calls %}
      {{- '<tool_call>\n<function=' + call.function.name + '>\n' }}
      {%- for name, value in call.function.arguments.items() %}
        {{- '<parameter=' + name + '>\n' }}
        {{- value if value is string else value | tojson(ensure_ascii=False) }}
        {{- '\n</parameter>\n' }}
      {%- endfor %}
      {{- '</function>\n</tool_call>' }}
    {%- endfor %}
  {%- endif %}
  {%- if m.role == 'tool' %}{{- '\n' }}{%- endif %}
  {{- '<|im_end|>\n' }}
{%- endfor %}
{%- if add_generation_prompt %}
  {{- '<|im_start|>assistant\n<think>' }}
  {%- if effort == 'off' %}{{- '</think>' }}{%- endif %}
{%- endif %}`;

function qwen4Metadata(
  ranks: string,
  added: Record<string, { content: string; special: boolean }>,
  ple: QwenPle,
  topK: 2048 | 4096,
  variant: Qwen4Variant
) {
  const { w, key, str, uint, flag, array, finish } = metadataWriter();
  const pre = 'qwen4exp.';
  str('general.architecture', 'qwen4exp');
  str('general.name', 'Qwen4-35B-A3B-Tarkh-' + variant);
  uint('general.file_type', formats.tvq2[0]);
  str('general.type', 'model');
  for (const [k, v] of Object.entries({
    block_count: 40,
    context_length: 1048576,
    embedding_length: 2048,
    embedding_length_per_layer_input: 128,
    feed_forward_length: 512,
    'attention.head_count': 16,
    'attention.head_count_kv': 2,
    'attention.key_length': 256,
    'attention.value_length': 256,
    'attention.indexer.head_count': 4,
    'attention.indexer.key_length': 128,
    'attention.indexer.top_k': topK,
    'rope.dimension_count': 64,
    expert_count: 256,
    expert_used_count: 8,
    expert_feed_forward_length: 512,
    expert_shared_count: 1,
    expert_shared_feed_forward_length: 512,
    'ssm.conv_kernel': 4,
    'ssm.inner_size': 4096,
    'ssm.state_size': 128,
    'ssm.time_step_rank': 32,
    'ssm.group_count': 16,
    'hyper_connection.count': 4,
    'hyper_connection.low_rank': 256,
    'ple.ngram_size': 3,
    'ple.heads_per_ngram': 8,
    'ple.conv_kernel': 4,
    'ple.eos_token_id': 248044,
    'ple.image_token_id': 248056,
    vocab_size: 248320,
  }))
    uint(pre + k, v);
  for (const [k, v] of Object.entries({
    'attention.layer_norm_rms_epsilon': 1e-6,
    'rope.freq_base': 10000000,
  })) {
    key(pre + k, T.FLOAT32);
    w.bytes(new Uint8Array(new Float32Array([v]).buffer));
  }
  for (const [k, values] of Object.entries({
    'rope.dimension_sections': [11, 11, 10, 0],
    'ple.layers': [1],
    'attention.compress_ratios': Array.from({ length: 40 }, (_, i) =>
      i % 4 === 3 ? 4 : 0
    ),
  })) {
    array(pre + k, T.UINT32, values.length);
    for (const v of values) w.u32(v);
  }
  for (const [k, values] of Object.entries({
    layer_multipliers: ple.multipliers,
    head_offsets: ple.offsets,
    head_vocab_sizes: ple.sizes,
  })) {
    array(pre + 'ple.' + k, T.UINT64, values.length);
    for (const v of values) w.u64(v);
  }
  str('tokenizer.ggml.model', 'gpt2');
  str('tokenizer.ggml.pre', 'qwen4');
  uint('tokenizer.ggml.bos_token_id', 248044);
  uint('tokenizer.ggml.eos_token_id', 248046);
  uint('tokenizer.ggml.padding_token_id', 248044);
  flag('tokenizer.ggml.add_bos_token', false);
  flag('tokenizer.ggml.add_eos_token', false);
  const tokens = Array.from({ length: 248320 }, (_, i) => '[PAD' + i + ']');
  const types = new Int32Array(tokens.length).fill(5);
  // tiktoken stores byte strings by rank. GGUF BPE uses GPT-2 byte characters.
  let extra = 256;
  const bytes = Array.from({ length: 256 }, (_, i) =>
    String.fromCharCode(
      i < 33 || (i >= 127 && i < 161) || i === 173 ? extra++ : i
    )
  );
  const seen = new Set<string>();
  const merges: string[] = [];
  const lines = ranks.trimEnd().split(/\r?\n/);
  check(lines.length === 248044, 'Qwen4 ranks');
  for (let i = 0; i < lines.length; i++) {
    const [raw, rank] = lines[i].split(' ');
    check(Number(rank) === i && raw.length <= 1024, 'Qwen4 rank');
    const token = Array.from(atob(raw), (c) => bytes[c.charCodeAt(0)]).join('');
    check(token.length > 0 && !seen.has(token), 'Qwen4 token');
    tokens[i] = token;
    types[i] = 1;
    for (let j = 1; j < token.length; j++) {
      const left = token.slice(0, j),
        right = token.slice(j);
      if (seen.has(left) && seen.has(right)) merges.push(left + ' ' + right);
    }
    seen.add(token);
  }
  for (const [id, t] of Object.entries(added)) {
    const i = Number(id);
    check(
      Number.isInteger(i) &&
        i >= lines.length &&
        i < tokens.length &&
        typeof t.content === 'string',
      'Qwen4 special token'
    );
    tokens[i] = t.content;
    types[i] = t.special ? 3 : 4;
  }
  check(
    tokens[248044] === '<|endoftext|>' &&
      tokens[248045] === '<|im_start|>' &&
      tokens[248046] === '<|im_end|>' &&
      tokens[248056] === '<|image_pad|>',
    'Qwen4 vocabulary'
  );
  array('tokenizer.ggml.tokens', T.STRING, tokens.length);
  for (const token of tokens) w.str(token);
  array('tokenizer.ggml.token_type', T.INT32, types.length);
  w.bytes(new Uint8Array(types.buffer));
  array('tokenizer.ggml.merges', T.STRING, merges.length);
  for (const pair of merges) w.str(pair);
  str('tokenizer.chat_template', qwen4Template);
  return finish();
}
