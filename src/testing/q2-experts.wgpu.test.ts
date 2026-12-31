import { expect, test } from 'vitest';
import { Wllama } from '../wllama';
import { makeFakeModel } from './fake-gguf';

function setup(q2ExpertCount = 8) {
  const logs: string[] = [];
  const log = (...args: unknown[]) => logs.push(args.join(' '));
  const w = new Wllama(
    { default: '/src/wasm/wllama.wasm' },
    { logger: { debug: log, log, warn: log, error: log } }
  );
  w.setCompat(null);
  const model = makeFakeModel({
    q2ExpertCount,
    nEmbd: 256,
    nFf: 128,
    nHead: 4,
    nLayer: 1,
    shardSize: 1024 ** 2,
  });
  return { w, logs, model };
}

test.each([8, 256])(
  'WebGPU keeps %i IQ1_S, IQ2_S and Q2_0 experts on device for prefill and decode',
  async (count) => {
    const { w, logs, model } = setup(count);
    try {
      await w.loadModel(model, { n_gpu_layers: 999, n_ctx: 128, n_threads: 2 });
      expect(logs.some((s) => /WebGPU model buffer size/.test(s))).toBe(true);
      // The token embedding fits in 27 KiB. The smallest expert tensor takes 50 KiB.
      for (const line of logs) {
        const match = line.match(/CPU model buffer size =\s*([\d.]+) MiB/);
        if (match) expect(Number(match[1])).toBeLessThanOrEqual(0.03);
      }
      const result = await w.createCompletion({
        prompt: 'Hello'.repeat(13),
        max_tokens: 4,
        ignore_eos: true,
        temperature: 0,
      });
      expect(result.usage.prompt_tokens).toBeGreaterThan(64);
      expect(result.usage.completion_tokens).toBe(4);
    } finally {
      await w.exit();
    }
  }
);

test('RAM experts require a WebGPU cache and a single weight source', async () => {
  const { w, model } = setup();
  const ram = { moe_experts_in_ram: true, moe_cache_mib: 4096 };
  try {
    for (const extra of [{ moe_cache_mib: 0 }, { n_gpu_layers: 0 }]) {
      await expect(w.loadModel(model, { ...ram, ...extra })).rejects.toThrow(
        'requires WebGPU'
      );
    }
    for (const extra of [
      { moe_cpu: true },
      { moe_disk: true },
      { rpc_workers: 1 },
    ]) {
      await expect(w.loadModel(model, { ...ram, ...extra })).rejects.toThrow(
        'cannot be combined'
      );
    }
    expect(w.isModelLoaded()).toBe(false);
  } finally {
    await w.exit();
  }
});

test('WebGPU caches routed experts from worker RAM with an 8 GiB budget', async () => {
  const { w, logs, model } = setup();
  try {
    await w.loadModel(model, {
      n_gpu_layers: 999,
      n_ctx: 128,
      n_threads: 2,
      moe_experts_in_ram: true,
      moe_cache_mib: 8192,
    });
    expect(logs.some((s) => /MoE worker RAM = (?!0\.00)/.test(s))).toBe(true);
    expect(logs.some((s) => /WebGPU MoE cache size =/.test(s))).toBe(true);
    const result = await w.createCompletion({
      prompt: 'Hello',
      max_tokens: 4,
      ignore_eos: true,
      temperature: 0,
    });
    expect(result.usage.completion_tokens).toBe(4);
    expect(logs.some((s) => /MoE cache hits = [1-9]/.test(s))).toBe(true);
  } finally {
    await w.exit();
  }
});
