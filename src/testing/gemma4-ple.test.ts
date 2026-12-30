import { expect, test } from 'vitest';
import { LLAMA_CPP_WORKER_CODE } from '../workers-code/generated';

test('Gemma4 PLE keeps packed rows across staging buffer reuse and heap growth', () => {
  const memory = { buffer: new ArrayBuffer(256) };
  const worker = new Function(
    'RUN_OPTIONS',
    'postMessage',
    'memory',
    'let onmessage;\n' +
      LLAMA_CPP_WORKER_CODE +
      '\nModule = { wasmMemory: memory }; return { store: _wllama_js_gemma4_ple_store, read: _wllama_js_gemma4_ple_read };'
  );
  const { store, read } = worker({}, () => {}, memory);
  const bytes = new Uint8Array(memory.buffer);
  bytes.fill(1, 0, 34);
  bytes.fill(2, 34, 68);
  expect(store(1, 0, 0, 68)).toBe(1);
  bytes.fill(3);
  expect(store(1, 1, 0, 34)).toBe(1);
  bytes.fill(4);
  expect(store(2, 0, 0, 34)).toBe(1);

  memory.buffer = new ArrayBuffer(512);
  for (const [model, chunk, offset, expected] of [
    [1, 1, 0, 3],
    [1, 0, 34, 2],
    [2, 0, 0, 4],
    [1, 0, 0, 1],
  ]) {
    expect(read(model, chunk, offset, 256, 34)).toBe(1);
    expect([...new Uint8Array(memory.buffer, 256, 34)]).toEqual(
      Array(34).fill(expected)
    );
  }
  expect(read(1, 1, 34, 256, 34)).toBe(0);
  expect(read(1, 2, 0, 256, 34)).toBe(0);
  expect(store(1, 2, 500, 34)).toBe(0);
});
