import { GgufType as T, Writer } from './gguf-split';

// In-memory GGUF views only. The private types must match cpp/tarkh.
const formats = {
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
type Weight = { name: string; shape: number[]; type: number; data: Layout };
// The async worker only calls slice().arrayBuffer(). A real File with 100k
// small slices is costly in Chrome. Merge adjacent reads in source file order.
type Piece = { size: number; offset: number; source?: Blob };
type Layout = { size: number; parts: Piece[] };

function layout(parts: Piece[], size?: number): Layout {
  const used = parts.reduce((s, p) => s + p.size, 0);
  check(size === undefined || size >= used, 'matrix size');
  if (size && used < size) parts.push({ size: size - used, offset: 0 });
  return { size: size ?? used, parts };
}

export function virtualShard(name: string, parts: Piece[]): File {
  const ends: number[] = [];
  let size = 0;
  for (const p of parts) ends.push((size += p.size));
  async function read(a: number, b: number) {
    const out = new Uint8Array(b - a);
    let lo = 0,
      hi = ends.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (ends[mid] <= a) lo = mid + 1;
      else hi = mid;
    }
    const reads = new Map<
      Blob,
      { start: number; end: number; dst: number }[]
    >();
    for (let i = lo; i < parts.length; i++) {
      const { size, offset, source } = parts[i];
      const start = ends[i] - size;
      if (start >= b) break;
      if (!source) continue;
      const list = reads.get(source) ?? [];
      list.push({
        start: offset + Math.max(a - start, 0),
        end: offset + Math.min(b - start, size),
        dst: Math.max(start - a, 0),
      });
      reads.set(source, list);
    }
    for (const [src, ranges] of reads) {
      ranges.sort((x, y) => x.start - y.start);
      for (let i = 0; i < ranges.length; ) {
        const start = ranges[i].start;
        let end = ranges[i].end,
          j = i + 1;
        while (
          j < ranges.length &&
          ranges[j].start <= end + 1024 * 1024 &&
          ranges[j].end - start <= 32 * 1024 ** 2
        ) {
          end = Math.max(end, ranges[j++].end);
        }
        const data = new Uint8Array(await src.slice(start, end).arrayBuffer());
        check(data.length === end - start, 'short read');
        for (; i < j; i++) {
          const r = ranges[i];
          out.set(data.subarray(r.start - start, r.end - start), r.dst);
        }
      }
    }
    return out.buffer;
  }
  return {
    name,
    size,
    slice: (a = 0, b = size) => ({
      arrayBuffer: () => read(a, Math.min(size, b)),
    }),
  } as File;
}

function check(condition: unknown, what: string): asserts condition {
  if (!condition) throw new Error('Unsupported or invalid Tarkh-v2: ' + what);
}

const eagleLayers = [1, 13, 25];
const dsparkLayers = [2, 8, 14, 20, 26];
type Draft = 'draft-eagle3' | 'draft-dspark';
type DraftPack = { file: Blob; spec: Draft };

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
  // This checkpoint has no chat_template. Support plain text turns.
  str(
    'tokenizer.chat_template',
    String.raw`{{ bos_token }}{% for m in messages %}{{ '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n<think>\n' }}{% if enable_thinking is defined and not enable_thinking %}{{ '\n</think>\n\n' }}{% endif %}{% endif %}`
  );
  return { count, bytes: w.finish(1) };
}

function shards(weights: Weight[], meta: ReturnType<typeof metadata>) {
  const groups: Weight[][] = [];
  let size = 0;
  for (const wt of weights) {
    check(wt.data.size % 32 === 0, wt.name);
    if (!groups.length || size + wt.data.size > 1024 ** 3) {
      groups.push([]);
      size = 0;
    }
    groups[groups.length - 1].push(wt);
    size += wt.data.size;
  }
  const pad = (i: number) => String(i).padStart(5, '0');
  return groups.map((group, i) => {
    const w = new Writer();
    w.u32(0x46554747);
    w.u32(3);
    w.u64(group.length);
    w.u64(3 + (i === 0 ? meta.count : 0));
    if (i === 0) w.bytes(meta.bytes);
    w.str('split.no');
    w.u32(T.UINT16);
    w.u16(i);
    w.str('split.count');
    w.u32(T.UINT16);
    w.u16(groups.length);
    w.str('split.tensors.count');
    w.u32(T.INT32);
    w.i32(weights.length);
    let offset = 0;
    for (const wt of group) {
      w.str(wt.name);
      w.u32(wt.shape.length);
      for (const dim of wt.shape) w.u64(dim);
      w.u32(wt.type);
      w.u64(offset);
      offset += wt.data.size;
    }
    const header = new Blob([w.finish(32)]);
    return virtualShard(
      'model-' + pad(i + 1) + '-of-' + pad(groups.length) + '.gguf',
      [
        { source: header, offset: 0, size: header.size },
        ...group.flatMap((t) => t.data.parts),
      ]
    );
  });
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

export async function prepareTarkhFiles(blobs: Blob[], draft?: Blob | string) {
  const files = [...blobs];
  let pack: DraftPack | undefined;
  for (const file of draft instanceof Blob ? [...blobs, draft] : blobs) {
    const magic = new TextDecoder().decode(
      await file.slice(0, 8).arrayBuffer()
    );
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
  const converted =
    files.length === 1 ? await prepareTarkh(files[0], pack) : null;
  check(!pack || converted, spec + ' requires MiniCPM5 Tarkh-v2');
  return { files: converted ?? files, spec };
}

// Both expert projections have 2048 x 512 weights. GGML needs a fixed
// tensor size, so pad once after all 160 variable-sized matrices.
export function mixedExperts(
  experts: { code: Tensor['code']; data: Layout }[]
) {
  check(experts.length === 160, 'expert count');
  const index = new Uint32Array(experts.length);
  const parts: Piece[] = [];
  let offset = index.byteLength;
  let hot = 0;
  for (const [i, { code, data }] of experts.entries()) {
    check(code === 'tvq2p5' || code === 'tvq4', 'v2-L expert format');
    check(data.size % 4 === 0, 'expert alignment');
    // Bit zero of the relative byte offset selects TVQ4.
    index[i] = offset + Number(code === 'tvq4');
    if (code === 'tvq4') hot++;
    offset += data.size;
    parts.push(...data.parts);
  }
  check(hot === 56 || hot === 80, 'v2-L expert mix');
  const [type, block] = hot === 56 ? [140, 100] : [141, 108];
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
  pack?: DraftPack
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
  check(
    h.format === 'tarkh' && h.version === 1 && h.model_type === 'minicpm5_moe',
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
  function matrix(
    t: Tensor,
    first: number,
    rows: number,
    step = rows,
    mixed = false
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
    code: Tensor['code'] = dense
  ) {
    const t = tensor(src, 'tvq', n, k);
    check(t.code === code, src);
    weights.push({
      name: dst + '.weight',
      shape: [k, n],
      type: formats[code][0],
      data: matrix(t, 0, n),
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
    weights.push({
      name,
      shape: shape.reverse(),
      type: 0,
      data: fromBlob(data),
    });
  }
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
        2048
      );
    linear(dst + 'attn_output', src + 'self_attn.o_proj.weight', 2048, 4096);
    for (const p of ['gate', 'up', 'down']) {
      const ff = i ? 512 : 8192;
      linear(
        dst + 'ffn_' + p + (i ? '_shexp' : ''),
        src + 'mlp.' + (i ? 'shared_experts.' : '') + p + '_proj.weight',
        p === 'down' ? 2048 : ff,
        p === 'down' ? ff : 2048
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
  // Validate shared permutations once, before a kernel can use them as indices.
  check(perms.size === 167, 'permutation count');
  for (const [perm, part] of perms) {
    const data = await span(perm.data, part.size).arrayBuffer();
    const seen = new Uint8Array(part.size / 2);
    for (const i of new Uint16Array(data)) {
      check(i < seen.length && !seen[i], 'permutation index');
      seen[i] = 1;
    }
  }
  const unitBlob = new Blob([new Float32Array(units)]);
  for (const p of unitParts) p.source = unitBlob;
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
