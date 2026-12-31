import { expect, test } from 'vitest';
import { LLAMA_CPP_WORKER_CODE } from '../workers-code/generated';

test('RAM experts span blocks and survive WASM heap growth', async () => {
  const memory = { buffer: new ArrayBuffer(16) };
  const make = new Function(
    'RUN_OPTIONS',
    'memory',
    'let onmessage; const postMessage = ({args:[name,off,n]}) => pendingReadResolve(Uint8Array.from({ length:n }, (_, i) => off + i).buffer);\n' +
      LLAMA_CPP_WORKER_CODE.replace(
        'const READ_CHUNK = 32 * 1024 * 1024;',
        'const READ_CHUNK = 8;'
      ) +
      '\nModule = { wasmMemory: memory }; fsFiles.a = {size:64}; return { store: _wllama_js_moe_store, read: _wllama_js_moe_read };'
  );
  const { store, read } = make({}, memory);
  expect(await store('blk.0.ffn_gate_shexp.weight', 'models/a', 0, 8)).toBe(0);
  const id = await store('blk.0.ffn_down_exps.weight', 'models/a', 3, 20);
  expect(id).toBe(1);
  memory.buffer = new ArrayBuffer(64);
  expect(read(id, 6, 24, 14)).toBe(1);
  expect([...new Uint8Array(memory.buffer, 24, 14)]).toEqual(
    Array.from({ length: 14 }, (_, i) => 9 + i)
  );
  expect(read(id, 6, 24, 15)).toBe(0);
  expect(read(id, 0, 63, 2)).toBe(0);
  expect(await store('blk.0.ffn_gate_up_exps.weight', 'models/a', 33, 32)).toBe(
    -1
  );
});
