import { expect, test, vi } from 'vitest';
import { WEBGPU_POLL_PATCH_CODE } from '../workers-code/generated';

async function setup(userAgent = 'Firefox/162.0', platform = 'Linux x86_64') {
  const writeBuffer = vi.fn();
  const submit = vi.fn();
  const configure = vi.fn();
  const drawImage = vi.fn();
  class Queue {
    submit = submit;
    writeBuffer = writeBuffer;
    onSubmittedWorkDone() {
      return Promise.resolve();
    }
  }
  class Buffer {
    mapAsync() {
      return Promise.resolve();
    }
  }
  class Adapter {
    async requestDevice() {
      return {
        queue: new Queue(),
        createCommandEncoder: () => ({
          beginRenderPass: () => ({ end() {} }),
          finish: () => ({}),
        }),
      };
    }
  }
  class Canvas {
    getContext() {
      return {
        configure,
        drawImage,
        getCurrentTexture: () => ({ createView() {} }),
      };
    }
  }
  // Run the worker code against local classes without changing browser globals.
  new Function(
    'navigator',
    'GPUAdapter',
    'GPUQueue',
    'GPUBuffer',
    'OffscreenCanvas',
    WEBGPU_POLL_PATCH_CODE
  )(
    {
      userAgent,
      platform,
      gpu: { getPreferredCanvasFormat: () => 'bgra8unorm' },
    },
    Adapter,
    Queue,
    Buffer,
    Canvas
  );
  const { queue } = await new Adapter().requestDevice();
  return {
    queue,
    buffer: new Buffer(),
    configure,
    drawImage,
    submit,
    writeBuffer,
  };
}

test('Firefox Linux polls queue and map waits with an RGBA canvas', async () => {
  const { queue, buffer, configure, drawImage } = await setup();
  await queue.onSubmittedWorkDone();
  await buffer.mapAsync();
  expect(configure).toHaveBeenCalledWith(
    expect.objectContaining({ format: 'rgba8unorm' })
  );
  expect(drawImage).toHaveBeenCalledTimes(2);
});

test('Firefox Linux counts upload bytes since the last submit', async () => {
  const { queue, writeBuffer, submit } = await setup();
  const data = new Uint32Array(1024 * 1024);
  queue.writeBuffer({}, 0, data);
  queue.submit([{}]);
  queue.writeBuffer({}, 0, data, 1);
  queue.writeBuffer({}, 0, data, 0, data.length);
  expect(submit).toHaveBeenCalledTimes(1);
  queue.writeBuffer({}, 0, data.buffer, 0, 4);
  expect(submit).toHaveBeenCalledTimes(2);
  expect(submit).toHaveBeenLastCalledWith([]);
  expect(writeBuffer).toHaveBeenCalledTimes(4);
});

test('keeps the native queue outside Firefox on Linux', async () => {
  const chrome = await setup('Chrome/159');
  expect(chrome.queue.writeBuffer).toBe(chrome.writeBuffer);
  await chrome.buffer.mapAsync();
  expect(chrome.drawImage).not.toHaveBeenCalled();
  const win = await setup('Firefox/162.0', 'Win32');
  expect(win.queue.writeBuffer).toBe(win.writeBuffer);
  await win.buffer.mapAsync();
  expect(win.configure).toHaveBeenCalledWith(
    expect.objectContaining({ format: 'bgra8unorm' })
  );
});
