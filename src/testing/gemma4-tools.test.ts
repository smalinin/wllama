import { expect, test } from 'vitest';
import { Wllama } from '../wllama';
import type {
  ChatCompletionAssistantMessage,
  ChatCompletionMessage,
  ChatCompletionToolMessage,
} from '../types/oai-compat';

const calls = (...ids: string[]): ChatCompletionAssistantMessage => ({
  role: 'assistant',
  content: null,
  tool_calls: ids.map((id) => ({
    id,
    type: 'function',
    function: { name: 'weather', arguments: JSON.stringify({ city: id }) },
  })),
});

const result = (id: string, content: string): ChatCompletionToolMessage => ({
  role: 'tool',
  tool_call_id: id,
  content,
});

function prepare(messages: ChatCompletionMessage[], arch = 'gemma4') {
  const w = new Wllama({ default: '/src/wasm/wllama.wasm' });
  w['metadata'] = {
    hparams: { nVocab: 0, nCtxTrain: 0, nEmbd: 0, nLayer: 0 },
    meta: { 'general.architecture': arch },
  };
  return w['prepareMultimodalInput']({ messages }).params.messages;
}

test('Gemma4 matches tool results to the call order of each turn', () => {
  const first = calls('z', 'a');
  const second = calls('a', 'z', 'm');
  const user = { role: 'user' as const, content: 'Weather?' };
  const z = result('z', '12');
  const a = result('a', '19');
  const m = result('m', '24');
  const messages = [user, first, a, z, user, second, m, z, a];
  const original = structuredClone(messages);
  expect(prepare(messages)).toEqual([user, first, z, a, user, second, a, z, m]);
  expect(messages).toEqual(original);
  expect(prepare(messages, 'llama')).toEqual(original);
});

test('Gemma4 keeps ambiguous groups intact and respects message boundaries', () => {
  const a = result('a', '19');
  const z = result('z', '12');
  const next = calls('z', 'a');
  for (const group of [
    [calls('z', 'a'), a, z, result('other', '8')],
    [calls('z', 'a'), a, z, result('a', '8')],
    [calls('z', 'a'), a, z, result('', '8')],
    [calls('z', 'a', 'z'), a, z],
    [calls('z', 'a'), a, { role: 'user' as const, content: 'Next' }, z],
  ]) {
    expect(prepare([...group, next, a, z])).toEqual([...group, next, z, a]);
  }
});
