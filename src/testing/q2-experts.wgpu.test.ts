import { expect, test } from 'vitest';
import { Wllama } from '../wllama';
import { makeFakeModel } from './fake-gguf';

test('WebGPU keeps IQ1_S, IQ2_S and Q2_0 experts on device for prefill and decode', async () => {
  const logs: string[] = [];
  const log = (...args: unknown[]) => logs.push(args.join(' '));
  const w = new Wllama(
    { default: '/src/wasm/wllama.wasm' },
    { logger: { debug: log, log, warn: log, error: log } }
  );
  w.setCompat(null);
  try {
    const model = makeFakeModel({
      q2Experts: true,
      nEmbd: 256,
      nFf: 128,
      nHead: 4,
      nLayer: 1,
      shardSize: 1024 ** 2,
    });
    await w.loadModel(model, { n_gpu_layers: 999, n_ctx: 128, n_threads: 2 });
    expect(logs.some((s) => /WebGPU model buffer size/.test(s))).toBe(true);
    // The token embedding fits in 27 KiB. The smallest expert tensor takes 50 KiB.
    for (const line of logs) {
      const match = line.match(/CPU model buffer size =\s*([\d.]+) MiB/);
      if (match) expect(Number(match[1])).toBeLessThanOrEqual(0.03);
    }
    const result = await w.createCompletion({
      prompt: 'Hello',
      max_tokens: 4,
      ignore_eos: true,
      temperature: 0,
    });
    expect(result.usage.completion_tokens).toBe(4);
  } finally {
    await w.exit();
  }
});
