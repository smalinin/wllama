// A fake llama GGUF, split into shards, made in memory: the header is built once, the tensor data is made when a range is read.
// Dense weights use Q8_0. The optional experts use IQ1_S, IQ2_S and Q2_0. Norms are 1.0.

const GGUF_MAGIC = 0x46554747; // "GGUF"
const ALIGNMENT = 32;
const T_U16 = 2;
const T_U32 = 4;
const T_I32 = 5;
const T_F32 = 6;
const T_BOOL = 7;
const T_STRING = 8;
const T_ARRAY = 9;
const GGML_F32 = 0;
const GGML_Q8_0 = 8;
const GGML_IQ1_S = 19;
const GGML_IQ2_S = 22;
const GGML_Q2_0 = 42;

export interface FakeModelParams {
  q2ExpertCount?: number;
  nEmbd: number;
  nFf: number;
  nLayer: number;
  nHead: number;
  shardSize: number; // target data size of one shard
}

interface FakeTensor {
  name: string;
  ne: number[];
  type: number;
  size: number;
}

class Writer {
  private parts: Uint8Array[] = [];
  length = 0;
  bytes(b: Uint8Array) {
    this.parts.push(b);
    this.length += b.byteLength;
  }
  private num(size: number, write: (d: DataView) => void) {
    const b = new Uint8Array(size);
    write(new DataView(b.buffer));
    this.bytes(b);
  }
  u16(v: number) {
    this.num(2, (d) => d.setUint16(0, v, true));
  }
  u32(v: number) {
    this.num(4, (d) => d.setUint32(0, v, true));
  }
  i32(v: number) {
    this.num(4, (d) => d.setInt32(0, v, true));
  }
  f32(v: number) {
    this.num(4, (d) => d.setFloat32(0, v, true));
  }
  u64(v: number) {
    this.num(8, (d) => d.setBigUint64(0, BigInt(v), true));
  }
  str(s: string) {
    const b = new TextEncoder().encode(s);
    this.u64(b.byteLength);
    this.bytes(b);
  }
  kv(key: string, type: number, write: () => void) {
    this.str(key);
    this.u32(type);
    write();
  }
  array(key: string, itemType: number, items: any[], write: (v: any) => void) {
    this.kv(key, T_ARRAY, () => {
      this.u32(itemType);
      this.u64(items.length);
      items.forEach(write);
    });
  }
  // padded with zeros to the alignment
  finish(): Uint8Array {
    const out = new Uint8Array(Math.ceil(this.length / ALIGNMENT) * ALIGNMENT);
    let pos = 0;
    for (const p of this.parts) {
      out.set(p, pos);
      pos += p.byteLength;
    }
    return out;
  }
}

const pad = (n: number) => Math.ceil(n / ALIGNMENT) * ALIGNMENT;

// repeated in the Q8_0 tensors: blocks of a fp16 scale (0x1C00 = 1/256) and 32 random int8
const Q8_BLOCK = 34;
const Q8_PATTERN = (() => {
  const p = new Uint8Array(Q8_BLOCK * 1024);
  for (let b = 0; b < 1024; b++) {
    p[b * Q8_BLOCK] = 0x00;
    p[b * Q8_BLOCK + 1] = 0x1c;
    for (let i = 2; i < Q8_BLOCK; i++) {
      p[b * Q8_BLOCK + i] = Math.floor(Math.random() * 255) - 127;
    }
  }
  return p;
})();
const patterns: Record<number, Uint8Array> = {
  [GGML_F32]: new Uint8Array([0, 0, 0x80, 0x3f]),
  [GGML_Q8_0]: Q8_PATTERN,
  [GGML_Q2_0]: new Uint8Array([0, 0x28, ...Q8_PATTERN.slice(2, 18)]),
  [GGML_IQ1_S]: Q8_PATTERN.slice(0, 50),
  [GGML_IQ2_S]: Q8_PATTERN.slice(0, 82),
};

// copy `pattern`, read from position `from` (wrapping), into `dest`
const fillPattern = (dest: Uint8Array, pattern: Uint8Array, from: number) => {
  let pos = 0;
  let p = from % pattern.byteLength;
  while (pos < dest.byteLength) {
    const n = Math.min(pattern.byteLength - p, dest.byteLength - pos);
    dest.set(pattern.subarray(p, p + n), pos);
    pos += n;
    p = 0;
  }
};

/**
 * Looks like a Blob for wllama: only `size`, `name`, `slice()` and `arrayBuffer()` are used
 */
class FakeShard {
  constructor(
    public name: string,
    public size: number,
    private header: Uint8Array,
    private tensors: { offset: number; t: FakeTensor }[], // offset in the file
    private start = 0
  ) {}
  slice(a = 0, b = this.size) {
    b = Math.min(b, this.size);
    const s = new FakeShard(
      this.name,
      Math.max(0, b - a),
      this.header,
      this.tensors,
      this.start + a
    );
    return s;
  }
  async arrayBuffer() {
    const out = new Uint8Array(this.size);
    const end = this.start + this.size;
    // header
    if (this.start < this.header.byteLength) {
      const n = Math.min(this.header.byteLength, end) - this.start;
      out.set(this.header.subarray(this.start, this.start + n), 0);
    }
    // tensor data, the padding stays zero
    for (const { offset, t } of this.tensors) {
      const a = Math.max(offset, this.start);
      const b = Math.min(offset + t.size, end);
      if (a >= b) continue;
      const pattern = patterns[t.type];
      fillPattern(
        out.subarray(a - this.start, b - this.start),
        pattern,
        a - offset
      );
    }
    return out.buffer;
  }
}

const tensorSize = (ne: number[], type: number) => {
  const n = ne.reduce((a, b) => a * b, 1);
  if (type === GGML_IQ1_S || type === GGML_IQ2_S)
    return (n / 256) * patterns[type].length;
  if (type === GGML_Q2_0) return (n / 64) * patterns[type].length;
  return type === GGML_Q8_0 ? (n / 32) * Q8_BLOCK : n * 4;
};

/**
 * A fake llama model split into shards of about `shardSize`, as Blob-like objects named model-0000k-of-0000n.gguf
 */
export const makeFakeModel = (p: FakeModelParams): Blob[] => {
  // vocab: unk, bos, eos, the SPM space and the printable ASCII chars, so any output is valid UTF-8 (byte tokens are not)
  const tokens = ['<unk>', '<s>', '</s>', '\u2581'];
  const types = [2, 3, 3, 1]; // unknown, control, control, normal
  for (let c = 33; c < 127; c++) {
    tokens.push(String.fromCharCode(c));
    types.push(1);
  }
  // Chat templates separate turns and reasoning blocks with newlines.
  tokens.push('\n');
  types.push(1);
  const nVocab = tokens.length;

  const t = (name: string, ne: number[], type = GGML_Q8_0): FakeTensor => ({
    name,
    ne,
    type,
    size: tensorSize(ne, type),
  });
  const { nEmbd, nFf, q2ExpertCount: nExp } = p;
  const tensors: FakeTensor[] = [
    t('token_embd.weight', [nEmbd, nVocab]),
    t('output_norm.weight', [nEmbd], GGML_F32),
    t('output.weight', [nEmbd, nVocab]),
  ];
  for (let i = 0; i < p.nLayer; i++) {
    tensors.push(
      t(`blk.${i}.attn_norm.weight`, [nEmbd], GGML_F32),
      t(`blk.${i}.attn_q.weight`, [nEmbd, nEmbd]),
      t(`blk.${i}.attn_k.weight`, [nEmbd, nEmbd]),
      t(`blk.${i}.attn_v.weight`, [nEmbd, nEmbd]),
      t(`blk.${i}.attn_output.weight`, [nEmbd, nEmbd]),
      t(`blk.${i}.ffn_norm.weight`, [nEmbd], GGML_F32)
    );
    if (nExp) {
      tensors.push(
        t(`blk.${i}.ffn_gate_inp.weight`, [nEmbd, nExp]),
        t(`blk.${i}.ffn_gate_exps.weight`, [nEmbd, nFf, nExp], GGML_IQ2_S),
        t(`blk.${i}.ffn_up_exps.weight`, [nEmbd, nFf, nExp], GGML_IQ1_S),
        t(`blk.${i}.ffn_down_exps.weight`, [nFf, nEmbd, nExp], GGML_Q2_0)
      );
      continue;
    }
    tensors.push(
      t(`blk.${i}.ffn_gate.weight`, [nEmbd, nFf]),
      t(`blk.${i}.ffn_down.weight`, [nFf, nEmbd]),
      t(`blk.${i}.ffn_up.weight`, [nEmbd, nFf])
    );
  }

  // group the tensors into shards
  const groups: FakeTensor[][] = [[]];
  let groupSize = 0;
  for (const tensor of tensors) {
    if (groupSize > 0 && groupSize + pad(tensor.size) > p.shardSize) {
      groups.push([]);
      groupSize = 0;
    }
    groups[groups.length - 1].push(tensor);
    groupSize += pad(tensor.size);
  }

  return groups.map((group, k) => {
    const w = new Writer();
    const splitKeys = () => {
      w.kv('split.no', T_U16, () => w.u16(k));
      w.kv('split.count', T_U16, () => w.u16(groups.length));
      w.kv('split.tensors.count', T_I32, () => w.i32(tensors.length));
    };
    const kvs: (() => void)[] = [splitKeys];
    if (k === 0) {
      const u32 = (key: string, v: number) => () =>
        w.kv(key, T_U32, () => w.u32(v));
      if (nExp)
        kvs.push(
          u32('llama.expert_count', nExp),
          u32('llama.expert_used_count', 2)
        );
      kvs.push(
        () => w.kv('general.architecture', T_STRING, () => w.str('llama')),
        () => w.kv('general.name', T_STRING, () => w.str('fake')),
        u32('llama.context_length', 2048),
        u32('llama.embedding_length', nEmbd),
        u32('llama.block_count', p.nLayer),
        u32('llama.feed_forward_length', nFf),
        u32('llama.attention.head_count', p.nHead),
        u32('llama.attention.head_count_kv', p.nHead),
        u32('llama.rope.dimension_count', nEmbd / p.nHead),
        () =>
          w.kv('llama.attention.layer_norm_rms_epsilon', T_F32, () =>
            w.f32(1e-5)
          ),
        () => w.kv('tokenizer.ggml.model', T_STRING, () => w.str('llama')),
        () => w.array('tokenizer.ggml.tokens', T_STRING, tokens, w.str.bind(w)),
        () =>
          w.array(
            'tokenizer.ggml.scores',
            T_F32,
            tokens.map(() => 0),
            (v) => w.f32(v)
          ),
        () =>
          w.array('tokenizer.ggml.token_type', T_I32, types, (v) => w.i32(v)),
        u32('tokenizer.ggml.unknown_token_id', 0),
        u32('tokenizer.ggml.bos_token_id', 1),
        u32('tokenizer.ggml.eos_token_id', 2)
      );
    }
    w.u32(GGUF_MAGIC);
    w.u32(3);
    w.u64(group.length);
    w.u64(kvs.length + 2); // the split keys are 3 KVs
    kvs.forEach((write) => write());
    const placed: { offset: number; t: FakeTensor }[] = [];
    let dataOffset = 0;
    for (const tensor of group) {
      w.str(tensor.name);
      w.u32(tensor.ne.length);
      tensor.ne.forEach((n) => w.u64(n));
      w.u32(tensor.type);
      w.u64(dataOffset);
      placed.push({ offset: dataOffset, t: tensor });
      dataOffset += pad(tensor.size);
    }
    const header = w.finish();
    const name = `fake-${String(k + 1).padStart(5, '0')}-of-${String(groups.length).padStart(5, '0')}.gguf`;
    const inFile = placed.map(({ offset, t }) => ({
      offset: header.byteLength + offset,
      t,
    }));
    return new FakeShard(
      name,
      header.byteLength + dataOffset,
      header,
      inFile
    ) as unknown as Blob;
  });
};

// header only, for classifyGguf()
export const makeGgufHeader = (p: {
  arch: string;
  type?: string;
  splitCount?: number;
  tensors: string[];
}): Blob => {
  const w = new Writer();
  const kvs: (() => void)[] = [
    () => w.kv('general.architecture', T_STRING, () => w.str(p.arch)),
  ];
  if (p.type)
    kvs.push(() => w.kv('general.type', T_STRING, () => w.str(p.type!)));
  if (p.splitCount)
    kvs.push(() => w.kv('split.count', T_U16, () => w.u16(p.splitCount!)));
  w.u32(GGUF_MAGIC);
  w.u32(3);
  w.u64(p.tensors.length);
  w.u64(kvs.length);
  kvs.forEach((kv) => kv());
  let offset = 0;
  for (const name of p.tensors) {
    w.str(name);
    w.u32(1); // n_dims
    w.u64(32);
    w.u32(GGML_F32);
    w.u64(offset);
    offset += pad(32 * 4);
  }
  return new Blob([w.finish() as BlobPart]);
};

// Zero weights exercise the Dory2 graph with 64-wide keys and 32-wide values.
export const makeFakeDory2 = () => {
  const w = new Writer();
  const tokens = ['<unk>', '<s>', '</s>', '\u2581', 'a', 'b', 'c', 'd'];
  const kv: Record<string, number | string> = {
    context_length: 256,
    embedding_length: 128,
    block_count: 4,
    feed_forward_length: 256,
    'attention.head_count': 2,
    'attention.head_count_kv': 1,
    input_layer_count: 1,
    recurrent_layer_count: 2,
    output_layer_count: 1,
    num_loops: 4,
    layer_pattern: 'MM*-',
    recurrent_kv_cache_mode: 'per_loop',
    'loop_conditioning.hidden_size': 16,
    'loop_conditioning.max_loops': 4,
    loop_adapter_rank: 0,
    'ssm.conv_kernel': 4,
    'ssm.inner_size': 128,
    'ssm.state_size': 64,
    'ssm.time_step_rank': 4,
    'ssm.group_count': 2,
    'ssm.householder_count': 3,
  };
  const tensors: Record<string, number[]> = {};
  const weight = (name: string, ...dims: number[]) => {
    tensors[name + '.weight'] = dims;
  };
  const linear = (name: string, n: number, m: number) => {
    weight(name, n, m);
    tensors[name + '.bias'] = [m];
  };
  weight('token_embd', 128, tokens.length);
  weight('output_norm', 128);
  weight('output', 128, tokens.length);
  linear('loop_cond_up', 32, 16);
  linear('loop_cond_down', 16, 16);
  for (const name of ['entry_gamma', 'entry_beta', 'exit_gate'])
    linear('loop_' + name, 16, 128);
  linear('state_update', 128, 128);
  weight('loop_entry_norm', 128);
  weight('state_alpha', 128);
  for (let i = 0; i < 4; i++) {
    const p = 'blk.' + i + '.';
    weight(p + 'attn_norm', 128);
    if (i > 0) {
      for (const name of ['gamma', 'beta', 'gate'])
        linear(p + 'loop_' + name, 16, 128);
    }
    if (i === 3) {
      weight(p + 'ffn_up', 128, 256);
      weight(p + 'ffn_down', 256, 128);
      continue;
    }
    weight(p + 'attn_q', 128, 128);
    for (const name of ['attn_k', 'attn_v'])
      weight(p + name, 128, i === 2 ? 64 : 384);
    if (i === 2) {
      weight(p + 'attn_output', 128, 128);
      continue;
    }
    weight(p + 'attn_gate', 128, 128);
    weight(p + 'ssm_alpha', 128, 4);
    weight(p + 'ssm_beta', 128, 12);
    tensors[p + 'ssm_a'] = [4];
    tensors[p + 'ssm_dt.bias'] = [4];
    weight(p + 'ssm_conv1d', 4, 896);
    weight(p + 'ssm_norm', 128);
    weight(p + 'ssm_out', 128, 128);
  }
  w.u32(GGUF_MAGIC);
  w.u32(3);
  w.u64(Object.keys(tensors).length);
  w.u64(Object.keys(kv).length + 7);
  w.kv('general.architecture', T_STRING, () => w.str('dory2'));
  for (const [k, v] of Object.entries(kv)) {
    if (typeof v === 'string') w.kv('dory2.' + k, T_STRING, () => w.str(v));
    else w.kv('dory2.' + k, T_U32, () => w.u32(v));
  }
  w.kv('dory2.attention.layer_norm_rms_epsilon', T_F32, () => w.f32(1e-5));
  w.kv('dory2.loop_input_mixing', T_BOOL, () => w.bytes(Uint8Array.of(0)));
  w.kv('tokenizer.ggml.model', T_STRING, () => w.str('llama'));
  w.array('tokenizer.ggml.tokens', T_STRING, tokens, w.str.bind(w));
  w.array('tokenizer.ggml.scores', T_F32, tokens, () => w.f32(0));
  w.array(
    'tokenizer.ggml.token_type',
    T_I32,
    [2, 3, 3, 1, 1, 1, 1, 1],
    w.i32.bind(w)
  );
  let offset = 0;
  for (const [name, dims] of Object.entries(tensors)) {
    w.str(name);
    w.u32(dims.length);
    dims.forEach((n) => w.u64(n));
    w.u32(GGML_F32);
    w.u64(offset);
    offset += pad(tensorSize(dims, GGML_F32));
  }
  return new Blob([w.finish() as BlobPart, new Uint8Array(offset)]);
};
