import { expect, test, vi } from 'vitest';
import { WEBGPU_BATCH_PATCH_CODE } from '../workers-code/generated';

const arena = () => ({ label: 'ggml_webgpu_param_arena', size: 1024 });

async function setup(widePrefill = false) {
  const write = vi.fn();
  const submit = vi.fn();
  const wait = vi.fn(async () => {});
  const getLayout = vi.fn(() => ({}));
  class Adapter {
    async requestDevice() {
      return {
        queue: { writeBuffer: write, submit, onSubmittedWorkDone: wait },
        createBindGroup: (_desc: unknown) => ({}),
      };
    }
  }
  class Pipeline {
    getBindGroupLayout(_i: number) {
      return getLayout();
    }
  }
  class Buffer {
    async mapAsync() {}
  }
  new Function(
    'GPUAdapter',
    'GPUComputePipeline',
    'GPUBuffer',
    'RUN_OPTIONS',
    'navigator',
    WEBGPU_BATCH_PATCH_CODE
  )(Adapter, Pipeline, Buffer, { widePrefill }, { userAgent: 'Chrome/159' });
  const device = await new Adapter().requestDevice();
  return {
    device,
    queue: device.queue,
    write,
    submit,
    wait,
    getLayout,
    Pipeline,
    readback: new Buffer(),
  };
}

test('batches uniform slots and snapshots reused WASM views before submit', async () => {
  const { queue, write, submit } = await setup();
  const buffer = arena();
  const data = new Uint32Array([10, 11, 12, 13]);
  queue.writeBuffer(buffer, 256, data.subarray(1), 1, 1);
  data.fill(0);
  queue.writeBuffer(buffer, 512, new Uint32Array([14]).buffer);
  expect(write).not.toHaveBeenCalled();
  queue.submit([]);
  expect(write).toHaveBeenCalledTimes(1);
  expect(write).toHaveBeenCalledWith(
    buffer,
    256,
    expect.any(Uint8Array),
    256,
    260
  );
  const bytes = write.mock.calls[0][2] as Uint8Array;
  expect(new Uint32Array(bytes.buffer)[64]).toBe(12);
  expect(new Uint32Array(bytes.buffer)[128]).toBe(14);
  expect(write.mock.invocationCallOrder[0]).toBeLessThan(
    submit.mock.invocationCallOrder[0]
  );
  queue.submit([]);
  expect(write).toHaveBeenCalledTimes(1);
});

test('flushes before a different buffer and queue wait, and keeps untouched slots', async () => {
  const { queue, write, wait } = await setup();
  const a = arena(),
    b = arena();
  const data = new Uint32Array([5]);
  queue.writeBuffer(a, 4, data);
  queue.writeBuffer(b, 4, new Uint32Array([7]));
  queue.writeBuffer(a, 0, data);
  queue.writeBuffer(a, 8, data);
  await queue.onSubmittedWorkDone();
  expect(write).toHaveBeenCalledTimes(3);
  expect(write.mock.calls[0][0]).toBe(a);
  expect(write.mock.calls[1][0]).toBe(b);
  expect(write.mock.calls[2][0]).toBe(a);
  expect(new Uint32Array(write.mock.calls[2][2].buffer)[1]).toBe(5);
  expect(write.mock.invocationCallOrder[2]).toBeLessThan(
    wait.mock.invocationCallOrder[0]
  );
  const weights = { label: 'weights' };
  queue.writeBuffer(weights, 0, data);
  expect(write).toHaveBeenLastCalledWith(weights, 0, data);
});

test('reuses layout zero per pipeline and buffer groups only on an exact match', async () => {
  const { device, Pipeline, readback, getLayout } = await setup();
  const pipeline = new Pipeline();
  const layout = pipeline.getBindGroupLayout(0);
  expect(pipeline.getBindGroupLayout(0)).toBe(layout);
  expect(getLayout).toHaveBeenCalledTimes(1);
  expect(pipeline.getBindGroupLayout(1)).not.toBe(layout);
  const entry = {
    binding: 0,
    resource: { buffer: arena(), offset: 0, size: 256 },
  };
  const desc = { layout, entries: [entry] };
  const next = async () => {
    await readback.mapAsync();
    return device.createBindGroup(desc);
  };
  let group = await next();
  expect(await next()).toBe(group);
  for (const change of [
    () => (entry.resource.offset = 256),
    () => (entry.resource.size = 128),
    () => (entry.resource.buffer = arena()),
    () => (entry.binding = 1),
    () => (desc.layout = new Pipeline().getBindGroupLayout(0)),
    () => desc.entries.push({ ...entry, binding: 2 }),
  ]) {
    change();
    const updated = await next();
    expect(updated).not.toBe(group);
    group = updated;
  }
  entry.resource.buffer.label = 'other';
  desc.entries.pop();
  expect(await next()).not.toBe(await next());
});

test('a nested Firefox upload submit does not flush the same parameters twice', async () => {
  const { queue, write, submit } = await setup();
  write.mockImplementationOnce(() => queue.submit([]));
  queue.writeBuffer(arena(), 0, new Uint32Array([1]));
  const commands = [{}];
  queue.submit(commands);
  expect(write).toHaveBeenCalledTimes(1);
  expect(submit.mock.calls).toEqual([[[]], [commands]]);
});

test('limits retained bind groups between readbacks', async () => {
  const { device, Pipeline, readback } = await setup();
  const desc = {
    layout: new Pipeline().getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: arena() } }],
  };
  const pass = () =>
    Array.from({ length: 4097 }, () => device.createBindGroup(desc));
  const first = pass();
  await readback.mapAsync();
  const second = pass();
  expect(second[4095]).toBe(first[4095]);
  expect(second[4096]).not.toBe(first[4096]);
});

test('Chrome splits RAM expert uploads after the first readback and keeps both offsets', async () => {
  const { queue, write, readback } = await setup(true);
  const buffer = { label: 'tensor_buf3', size: 200000 };
  const data = new Uint8Array(180000);
  queue.writeBuffer(buffer, 12, data, 8, 131072);
  expect(write).toHaveBeenCalledTimes(1);
  write.mockClear();
  await readback.mapAsync();
  queue.writeBuffer(buffer, 12, data, 8, 131072);
  expect(write.mock.calls).toEqual([
    [buffer, 12, data, 8, 49152],
    [buffer, 49164, data, 49160, 49152],
    [buffer, 98316, data, 98312, 32768],
  ]);
});
