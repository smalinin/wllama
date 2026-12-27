import { expect, test, vi } from 'vitest';
import { Wllama } from '../wllama';
import { makeFakeDory2, makeFakeModel } from './fake-gguf';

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

test('Dory2 chat reserves tokens for the answer and respects overrides', async () => {
  const w = new Wllama({ default: '/src/wasm/wllama.wasm' });
  w.setCompat(null);
  try {
    await w.loadModel([makeFakeDory2()], { n_gpu_layers: 0, n_threads: 2 });
    expect(w.getLoadedContextInfo().n_ctx).toBe(5120);
    // Inspect the request before the zero-weight model starts generation.
    const send = vi
      .spyOn(w as any, 'createCompletionImpl')
      .mockResolvedValue({});
    const messages = [{ role: 'user' as const, content: 'abc' }];
    await w.createChatCompletion({ messages });
    expect(send.mock.calls[0][0]).toMatchObject({
      temperature: 1,
      top_p: 0.95,
      top_k: 0,
      min_p: 0,
      repeat_penalty: 1,
      reasoning_budget_tokens: 2048,
      max_tokens: 4096,
      chat_template_kwargs: { enable_thinking: true },
    });
    const overrides = {
      messages,
      temperature: 0,
      reasoning_budget_tokens: 0,
      max_tokens: 16,
      chat_template_kwargs: { enable_thinking: false },
      stream: true as const,
      onData: () => {},
    };
    await w.createChatCompletion(overrides);
    expect(send.mock.calls[1][0]).toMatchObject(overrides);
    await w.createCompletion({ prompt: 'abc' });
    expect(send.mock.calls[2][0]).toEqual({ prompt: 'abc', stream: false });

    await w.exit();
    const model = makeFakeModel({
      nEmbd: 64,
      nLayer: 2,
      nHead: 4,
      nFf: 128,
      shardSize: 1048576,
    });
    await w.loadModel(model, { n_gpu_layers: 0, n_threads: 2 });
    expect(w.getLoadedContextInfo().n_ctx).toBe(1024);
    await w.createChatCompletion({ messages });
    expect(send.mock.calls[3][0]).toEqual({ messages, stream: false });
  } finally {
    await w.exit();
  }
});
