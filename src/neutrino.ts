import {
  layout,
  type Piece,
  readHeader,
  shards,
  type Weight,
  Writer,
} from './gguf-split';

// Private GGML types, see cpp/neutrino/neutrino.h. Sizes are bytes per 128 weights.
const NF4 = 124,
  NF4_CORR = 125,
  NF5 = 126,
  OUTPUT = 127,
  TB = 128;
const sizes = [72, 76, 88, 48, 18, 20, 22, 24, 26, 28];

function check(ok: unknown, what: string): asserts ok {
  if (!ok) throw new Error('Invalid Neutrino 2 GGUF: ' + what);
}

// Map each possible trellis window to four signed weights.
export function trellisLut(book: Int8Array) {
  check(book.length === 4096 && !book.includes(-128), 'codebook');
  const lut = new Int8Array(4 * 65536);
  for (let i = 0; i < 65536; i++) {
    let m = i ^ (i >> 8);
    m = (m * 0x88b5) & 65535;
    m ^= m >> 7;
    m = (m * 0xdb2d) & 65535;
    m ^= m >> 9;
    for (let j = 0; j < 4; j++) {
      const v = book[4 * (m & 1023) + ((j + (m >> 14)) & 3)];
      lut[4 * i + j] = m & (1 << (10 + j)) ? -v : v;
    }
  }
  return lut;
}

export function invertPositions(pos: Uint32Array) {
  const dst = new Uint32Array(pos.length).fill(0xffffffff);
  pos.forEach((v, i) => {
    check(dst[v] === 0xffffffff, 'output.nf_pos');
    dst[v] = i;
  });
  return dst;
}

export async function neutrinoShards(file: Blob) {
  const h = await readHeader(file);
  check(
    h.splitCount <= 1 && h.alignment === 32,
    'expected a single packed file'
  );
  const tensors = new Map(h.tensors.map((t) => [t.name, t]));
  check(tensors.size === h.tensors.length, 'duplicate tensor');
  const used = new Set<string>();
  const weights: Weight[] = [];
  function part(name: string, type: number, ...shape: number[]): Piece {
    const t = tensors.get(name);
    check(t && t.type === type && t.shape.join() === shape.join(), name);
    const size =
      shape.reduce((a, b) => a * b, 1) *
      (type === 1 ? 2 : type === 8 ? 34 / 32 : 4);
    const offset = h.dataStart + t.offset;
    check(
      Number.isSafeInteger(size) &&
        size > 0 &&
        offset % 32 === 0 &&
        offset + size <= file.size,
      name
    );
    used.add(name);
    return { source: file, offset, size };
  }
  function read({ offset, size }: Piece) {
    return file.slice(offset, offset + size).arrayBuffer();
  }
  function bytes(source: Blob): Piece {
    return { source, size: source.size, offset: 0 };
  }
  function packed(name: string, shape: number[], type: number, parts: Piece[]) {
    const blocks = shape.reduce((a, b) => a * b, 1) / 128;
    const size = parts.reduce((s, p) => s + p.size, 0);
    // Each expert can use a different bit rate. Pad only the end of the matrix.
    if (type === TB)
      while (type < TB + 5 && sizes[type - NF4] * blocks < size) type++;
    check(size <= sizes[type - NF4] * blocks, name);
    weights.push({
      name: name + '.weight',
      shape,
      type,
      data: layout(parts, sizes[type - NF4] * blocks),
    });
  }
  function rotation(prefix: string, k: number) {
    const m = k === 3072 ? 3 : 9;
    return [part(prefix + 'rot_sign', 0, k), part(prefix + 'rot_q', 0, m, m)];
  }
  async function codebook(name: string) {
    const book = new Int8Array(await read(part(name, 26, 1024)));
    return bytes(new Blob([trellisLut(book)]));
  }
  async function trellis(
    prefix: string,
    k: number,
    rows: number,
    book: Piece,
    tail = false
  ) {
    const dims = tail ? [] : [128];
    const index = part(prefix + '_index', 26, 2, ...dims);
    const scale = part(prefix + '_scale', 0, rows, ...dims);
    const ids = new Uint32Array(await read(index));
    let words = 0;
    for (let i = 0; i < ids.length; i += 2) {
      const rate = ids[i + 1];
      check(ids[i] === words && rate >= 4 && rate <= 8, prefix + '_index');
      words += rows * (k / 576) * Math.ceil((144 * rate) / 32);
    }
    return [
      book,
      index,
      scale,
      part(tail ? prefix : prefix + '_data', 26, words),
    ];
  }
  const table = part('nf_table', 26, 1347);
  const pos = new Uint32Array(await read(part('output.nf_pos', 26, 200058)));
  packed('output', [2304, 200058], OUTPUT, [
    ...rotation('output.nf_', 2304),
    table,
    part('output.nf_q4', 26, 528, 18, 1024),
    part('output.nf_q3', 26, 400, 18, 2048),
    bytes(new Blob([invertPositions(pos)])),
    part('output.rest', 0, 2304, 58),
    ...(await trellis(
      'output.nf_tail',
      2304,
      101696,
      await codebook('output.nf_tail_codebook'),
      true
    )),
  ]);
  const book = await codebook('trellis_codebook');
  for (let i = 0; i < 24; i++) {
    const layer = 'blk.' + i + '.';
    for (const [proj, n] of [
      ['q', 3072],
      ['k', 1024],
      ['v', 1024],
      ['output', 2304],
      ['gate', 3072],
      ['rel', 384],
    ] as const) {
      const name = layer + 'attn_' + proj;
      const k = proj === 'output' ? 3072 : 2304;
      const data = name + '.nf_data';
      const five = tensors.get(data)?.shape[0] === 336;
      const corr = tensors.has(name + '.corr_b');
      check(!corr || (!five && (proj === 'q' || proj === 'output')), name);
      packed(name, [k, n], five ? NF5 : corr ? NF4_CORR : NF4, [
        ...rotation(
          proj === 'output' ? name + '.nf_' : layer + 'attn_q.nf_',
          k
        ),
        table,
        part(data, 26, five ? 336 : 528, k / (five ? 64 : 128), n / 32),
        ...(corr
          ? [part(name + '.corr_a', 1, 32, n), part(name + '.corr_b', 1, k, 32)]
          : []),
      ]);
    }
    for (const k of [2304, 1152]) {
      const name = layer + (k === 2304 ? 'ffn_gate_up_exps' : 'ffn_down_exps');
      packed(name, [k, 2304, 128], TB, [
        ...rotation(name + '.tb_', k),
        ...(await trellis(name + '.tb', k, 2304, book)),
      ]);
    }
  }
  for (const { name, type, shape } of h.tensors) {
    if (used.has(name)) continue;
    check(type === 0 || type === 8, name);
    const p = part(name, type, ...shape);
    weights.push({
      name,
      type,
      shape,
      data: layout([p], Math.ceil(p.size / 32) * 32),
    });
  }
  const kvs = h.kvs.filter(({ key }) => !key.startsWith('split.'));
  const meta = new Writer();
  for (const kv of kvs) meta.bytes(kv.raw);
  return shards(weights, { count: kvs.length, bytes: meta.finish(1) });
}
