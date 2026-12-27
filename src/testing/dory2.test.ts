import { expect, test } from 'vitest';
import { Wllama } from '../wllama';
import { makeFakeDory2 } from './fake-gguf';

test.each([2, 4])(
  'Dory2 reuses physical weights for %i passes',
  async (passes) => {
    const logs: string[] = [];
    const log = (...args: unknown[]) => logs.push(args.join(' '));
    const w = new Wllama(
      { default: '/src/wasm/wllama.wasm' },
      { logger: { log, debug: log, warn: log, error: log } }
    );
    w.setCompat(null);
    try {
      await w.loadModel([makeFakeDory2()], {
        n_gpu_layers: 0,
        n_threads: 2,
        n_ctx: 128,
        n_parallel: 1,
        ...(passes === 2 && { kv_overrides: { 'dory2.num_loops': 'int:2' } }),
      });
      expect(w.getLoadedContextInfo().n_layer).toBe(4);
      const virtual = logs.join('\n').match(/n_layer_all\s*=\s*(\d+)/);
      expect(Number(virtual?.[1])).toBe(2 + 2 * passes);
      const cached = logs.filter((line) => line.includes('Dory2: cached'));
      expect(cached).toHaveLength(1);
      expect(cached[0]).toContain(`cached ${1 + 2 * passes} layer projections`);
      const r = await w.createCompletion({
        prompt: 'abc',
        max_tokens: 3,
        temperature: 0,
        ignore_eos: true,
      });
      expect(r.usage.completion_tokens).toBe(3);
    } finally {
      await w.exit();
    }
  }
);
