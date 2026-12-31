import { expect, test, vi } from 'vitest';
import { qwen4Config } from '../../examples/qwen4-config.mjs';
import { Wllama } from '../wllama';
import { ProxyToWorker } from '../worker';
import { GgufType as T, Writer, readHeader } from '../gguf-split';
import { prepareBlobs } from '../utils';
import { qwen4Template } from '../tarkh';

function shard(no: number, type: number, payload: number) {
  const w = new Writer();
  w.u32(0x46554747);
  w.u32(3);
  w.u64(1);
  w.u64(no ? 3 : 6);
  w.str('split.no');
  w.u32(T.UINT16);
  w.u16(no);
  w.str('split.count');
  w.u32(T.UINT16);
  w.u16(2);
  w.str('split.tensors.count');
  w.u32(T.INT32);
  w.i32(2);
  if (!no) {
    w.str('general.architecture');
    w.u32(T.STRING);
    w.str('qwen4exp');
    w.str('tokenizer.chat_template');
    w.u32(T.STRING);
    w.str('old');
    w.str('qwen4exp.attention.indexer.top_k');
    w.u32(T.UINT32);
    w.u32(2048);
  }
  w.str(no ? 'per_layer_token_embd.weight' : 'output.weight');
  w.u32(2);
  w.u64(128);
  w.u64(no ? 160003584 : 1);
  w.u32(type);
  w.u64(0);
  const header = new Blob([w.finish(32)]);
  if (!no) return new Blob([header, new Uint8Array(payload).fill(7)]);
  // Only header reads touch storage. Simulate the size of the PLE payload.
  return {
    size: header.size + payload,
    slice(a: number, b?: number) {
      if (a === header.size) return new Blob(['PLE']);
      return header.slice(a, b);
    },
  } as Blob;
}

test.each([
  [41, 18],
  [143, 28],
  [42, 36],
])('Qwen4 GGUF mounts PLE type %i separately', async (type, bytes) => {
  const main = shard(0, 0, 512);
  const table = shard(1, type, 160003584 * bytes);
  for (const files of [
    [main, table],
    [table, main],
  ]) {
    const prepared = await prepareBlobs(files, undefined, [], 4096);
    expect(await prepared.ple?.text()).toBe('PLE');
    expect(prepared.all.length).toBe(1);
    const blob = prepared.llm[0].blob;
    const h = await readHeader(blob);
    expect(h.splitCount).toBe(1);
    expect(h.splitTensors).toBe(1);
    expect(h.tensors.map((t) => t.name)).toEqual(['output.weight']);
    expect(blob.size - h.dataStart).toBe(512);
    const kv = (key: string) => h.kvs.find((k) => k.key === key)!.raw;
    expect(new TextDecoder().decode(kv('tokenizer.chat_template'))).toContain(
      qwen4Template
    );
    expect([...kv('qwen4exp.attention.indexer.top_k').slice(-4)]).toEqual([
      0, 16, 0, 0,
    ]);
  }
  await expect(
    prepareBlobs([main, shard(1, type, 160003584 * bytes - 1)])
  ).rejects.toThrow('PLE shard');
});

test('rejects missing, duplicate and unsupported Qwen4 PLE shards', async () => {
  const main = shard(0, 0, 512),
    table = shard(1, 41, 160003584 * 18);
  for (const file of [main, table])
    await expect(prepareBlobs([file])).rejects.toThrow('both GGUF');
  await expect(prepareBlobs([main, table, table])).rejects.toThrow('one Qwen4');
  await expect(
    prepareBlobs([main, shard(1, 99, 160003584 * 18)])
  ).rejects.toThrow('PLE shard');
});

test('Qwen4 profiles reserve memory for the optional built-in draft', () => {
  const standard = qwen4Config(12, 128);
  expect(standard).toEqual(qwen4Config(12, 128, false));
  expect(standard).not.toHaveProperty('spec_type');
  const mtp = qwen4Config(12, 128, true);
  expect(mtp).toMatchObject({
    n_ctx: 131072,
    moe_experts_in_ram: true,
    spec_type: 'draft-mtp',
    spec_draft_n_max: 2,
  });
  expect(mtp.moe_cache_mib).toBeLessThan(standard.moe_cache_mib);
  expect(qwen4Config(24, 512, true)).not.toHaveProperty('moe_cache_mib');
  expect(() => qwen4Config(12, 512, true)).toThrow(RangeError);
});

const nativeBatch = { n_batch: undefined, n_ubatch: undefined };
const gpuBatch = { n_batch: 1024, n_ubatch: 1024 };
const customBatch = { n_batch: 512, n_ubatch: 128 };

test.each([
  [{ n_gpu_layers: 0 }, { ...nativeBatch, n_ctx_checkpoints: 1 }],
  [{ n_gpu_layers: 0, n_ctx_checkpoints: 0 }, { n_ctx_checkpoints: 0 }],
  [{ n_gpu_layers: 0, n_ctx_checkpoints: 2 }, { n_ctx_checkpoints: 2 }],
  [{ n_gpu_layers: 999 }, gpuBatch],
  [{ n_gpu_layers: -1 }, gpuBatch],
  [{ n_gpu_layers: 2 }, nativeBatch],
  [{ moe_cpu: true }, nativeBatch],
  [{ moe_disk: true, moe_cache_mib: 4096 }, nativeBatch],
  [
    { moe_experts_in_ram: true, moe_cache_mib: 4096 },
    { ...nativeBatch, n_ubatch: 32 },
  ],
  [
    { moe_experts_in_ram: true, moe_cache_mib: 4096, n_ubatch: 1024 },
    { n_ubatch: 1024 },
  ],
  [customBatch, customBatch],
  [{ n_ubatch: 256 }, { n_batch: 1024, n_ubatch: 256 }],
] as const)('Qwen4 load defaults with %j', async (options, expected) => {
  const w = new Wllama(
    { default: '/src/wasm/wllama.wasm' },
    { suppressNativeLog: true }
  );
  w.setCompat(null);
  // Inspect the load request before native code reads the synthetic tensors.
  const stop = new Error('load intercepted');
  const action = vi
    .spyOn(ProxyToWorker.prototype, 'wllamaAction')
    .mockRejectedValueOnce(stop);
  try {
    await expect(
      w.loadModel([shard(0, 0, 512), shard(1, 41, 160003584 * 18)], {
        n_threads: 1,
        ple_in_ram: false,
        ...options,
      })
    ).rejects.toBe(stop);
    expect(action).toHaveBeenCalledWith(
      'load',
      expect.objectContaining(expected)
    );
  } finally {
    action.mockRestore();
    await w.exit();
  }
});

test('Qwen4 reserves whole expert layers inside the cache budget', async () => {
  const w = new Wllama({ default: '/src/wasm/wllama.wasm' });
  const model = [shard(0, 0, 512), shard(1, 41, 160003584 * 18)];
  const opts = {
    moe_experts_in_ram: true,
    moe_cache_mib: 8192,
    moe_resident_mib: 7168,
  };
  const stop = new Error('load intercepted');
  const init = vi
    .spyOn(ProxyToWorker.prototype, 'moduleInit')
    .mockRejectedValue(stop);
  try {
    for (const invalid of [
      { moe_resident_mib: 8192 },
      { moe_resident_mib: -1 },
      { moe_resident_mib: 1.5 },
      { moe_experts_in_ram: false },
      { n_gpu_layers: 2 },
      { spec_type: 'draft-simple' },
    ]) {
      await expect(w.loadModel(model, { ...opts, ...invalid })).rejects.toThrow(
        'moe_resident_mib'
      );
    }
    expect(init).not.toHaveBeenCalled();
    await expect(
      w.loadModel(model, { ...opts, spec_type: 'draft-mtp', n_ubatch: 512 })
    ).rejects.toBe(stop);
    expect(init.mock.calls.at(-1)?.slice(-3)).toEqual([true, 7168, true]);
    for (const [cache, requested, expected, n_ubatch, wide = false] of [
      [4096, undefined, 0],
      [4096, undefined, 2048, 512, true],
      [8192, undefined, 7168, 1024, true],
      [4096, 0, 0, 1024, true],
      [3072, undefined, 0],
      [4096, 0, 0],
      [6144, undefined, 4096],
      [8192, undefined, 7168],
      [8192, 0, 0],
      [4096, 2048, 2048],
    ] as const) {
      await expect(
        w.loadModel(model, {
          ...opts,
          moe_cache_mib: cache,
          n_ubatch,
          moe_resident_mib: requested,
        })
      ).rejects.toBe(stop);
      expect(init.mock.calls.at(-1)?.slice(-3)).toEqual([true, expected, wide]);
    }
  } finally {
    init.mockRestore();
    await w.exit();
  }
});
