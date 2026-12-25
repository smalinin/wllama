import { expect, test } from 'vitest';
import { invertPositions, trellisLut } from '../neutrino';
import { classifyGguf, prepareBlobs } from '../utils';
import { Wllama } from '../wllama';
import { makeGgufHeader } from './fake-gguf';

test('detects packed Inkling2 Loop by tensors and leaves ordinary GGUF alone', async () => {
  const ordinary = makeGgufHeader({
    arch: 'inkling2_loop',
    tensors: ['output.weight'],
  });
  expect((await prepareBlobs([ordinary])).llm[0].blob).toBe(ordinary);
  const packed = makeGgufHeader({
    arch: 'inkling2_loop',
    tensors: ['nf_table', 'output.nf_q4'],
  });
  expect(await classifyGguf(packed)).toEqual({ role: 'model', neutrino: true });
  await expect(prepareBlobs([packed])).rejects.toThrow(
    'Invalid Neutrino 2 GGUF: nf_table'
  );
});

test('maps packed output rows back to token IDs and rejects bad positions', () => {
  expect([...invertPositions(Uint32Array.of(3, 0, 2, 1))]).toEqual([
    1, 3, 2, 0,
  ]);
  expect(() => invertPositions(Uint32Array.of(0, 0))).toThrow('nf_pos');
  expect(() => invertPositions(Uint32Array.of(0, 2))).toThrow('nf_pos');
});

test('decodes trellis windows with byte rotation and sign changes', () => {
  const book = Int8Array.from({ length: 4096 }, (_, i) => (i % 255) - 127);
  const lut = trellisLut(book);
  expect([...lut.slice(0, 8)]).toEqual([
    -127, -126, -125, -124, -49, -50, -51, -48,
  ]);
  expect([...lut.slice(4 * 123, 4 * 124)]).toEqual([95, 94, -93, -96]);
  expect([...lut.slice(-4)]).toEqual([-37, 36, 39, -38]);
  expect(() => trellisLut(book.subarray(4))).toThrow('codebook');
});

test('selects the DSpark driver for the recurrent Neutrino 2 draft', async () => {
  const model = makeGgufHeader({
    arch: 'inkling2_loop',
    tensors: ['output.weight'],
  });
  const draft = makeGgufHeader({
    arch: 'dflash',
    tensors: ['d2t', 'draft_embd.weight', 'rec_norm.weight'],
  });
  for (const files of [
    await prepareBlobs([draft, model]),
    await prepareBlobs([model], draft),
  ]) {
    expect(files.llm[0].blob).toBe(model);
    expect(files.draft).toEqual({
      name: 'draft.gguf',
      blob: draft,
      spec_type: 'draft-dspark',
    });
  }
  const other = makeGgufHeader({ arch: 'llama', tensors: ['output.weight'] });
  await expect(prepareBlobs([other, draft])).rejects.toThrow(
    'Inkling2 Loop target'
  );
  const ordinary = makeGgufHeader({
    arch: 'dflash',
    tensors: ['rec_norm.weight'],
  });
  expect(await classifyGguf(ordinary)).toEqual({
    role: 'draft',
    spec_type: 'draft-dflash',
  });
});

test('rejects a Neutrino 2 draft confidence threshold before worker startup', async () => {
  const model = makeGgufHeader({
    arch: 'inkling2_loop',
    tensors: ['output.weight'],
  });
  const draft = makeGgufHeader({
    arch: 'dflash',
    tensors: ['d2t', 'draft_embd.weight', 'rec_norm.weight'],
  });
  const w = new Wllama({ default: '/src/wasm/wllama.wasm' });
  await expect(
    w.loadModel([model], { spec_draft_model: draft, spec_draft_p_min: 0.3 })
  ).rejects.toThrow('spec_draft_p_min');
});
