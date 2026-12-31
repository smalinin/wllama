// ggml writes one uniform slot per dispatch, then submits the whole batch.
(() => {
  if (
    typeof GPUAdapter === 'undefined' ||
    typeof GPUBuffer === 'undefined' ||
    typeof GPUComputePipeline === 'undefined'
  ) {
    return;
  }

  const arenaLabel = 'ggml_webgpu_param_arena';

  function batchParameters(queue) {
    const { writeBuffer, submit, onSubmittedWorkDone } = queue;
    const chunkExperts =
      typeof RUN_OPTIONS !== 'undefined' &&
      RUN_OPTIONS.widePrefill &&
      /Chrome\//.test(navigator.userAgent);
    const shadows = new WeakMap();
    let arena,
      bytes,
      begin,
      end = 0;

    function flush() {
      if (!end) return;
      const length = end - begin;
      // The Firefox upload limit can trigger a nested submit.
      end = 0;
      writeBuffer.call(queue, arena, begin, bytes, begin, length);
    }

    queue.writeBuffer = function (buffer, offset, data, start = 0, size) {
      if (buffer !== arena) {
        flush();
        if (buffer.label !== arenaLabel) {
          // Chrome transfers large expert fills faster in small queue writes.
          if (
            chunkExperts &&
            readback &&
            buffer.label.startsWith('tensor_buf') &&
            data instanceof Uint8Array &&
            size >= 128 * 1024 &&
            size <= 4 * 1024 * 1024 &&
            size % 4 === 0 &&
            start >= 0 &&
            start + size <= data.length &&
            offset >= 0 &&
            offset + size <= buffer.size
          ) {
            const step = 48 * 1024;
            for (let i = 0; i < size; i += step) {
              writeBuffer.call(
                queue,
                buffer,
                offset + i,
                data,
                start + i,
                Math.min(step, size - i)
              );
            }
            return;
          }
          return writeBuffer.apply(this, arguments);
        }
        arena = buffer;
        bytes = shadows.get(buffer);
        if (!bytes) {
          bytes = new Uint8Array(buffer.size);
          shadows.set(buffer, bytes);
        }
      }
      // Snapshot the data now. The WASM caller reuses the source on the next call.
      const stride = data.BYTES_PER_ELEMENT || 1;
      const from = start * stride;
      const length = size == null ? data.byteLength - from : size * stride;
      if (
        length <= 0 ||
        from < 0 ||
        offset < 0 ||
        length % 4 ||
        offset % 4 ||
        offset + length > bytes.length ||
        from + length > data.byteLength
      ) {
        flush();
        return writeBuffer.apply(this, arguments);
      }
      const src = ArrayBuffer.isView(data)
        ? new Uint8Array(data.buffer, data.byteOffset + from, length)
        : new Uint8Array(data, from, length);
      bytes.set(src, offset);
      begin = end ? Math.min(begin, offset) : offset;
      end = Math.max(end, offset + length);
    };
    queue.submit = function (commands) {
      flush();
      return submit.call(this, commands);
    };
    queue.onSubmittedWorkDone = function () {
      flush();
      return onSubmittedWorkDone.call(this);
    };
  }

  // Decode usually repeats the same sequence of dispatches between readbacks.
  let readback = 0;
  const mapAsync = GPUBuffer.prototype.mapAsync;
  GPUBuffer.prototype.mapAsync = function (...args) {
    readback++;
    return mapAsync.apply(this, args);
  };

  const layouts = new WeakMap();
  const getLayout = GPUComputePipeline.prototype.getBindGroupLayout;
  GPUComputePipeline.prototype.getBindGroupLayout = function (index) {
    if (index !== 0) return getLayout.call(this, index);
    let layout = layouts.get(this);
    if (!layout) {
      layout = getLayout.call(this, index);
      layouts.set(this, layout);
    }
    return layout;
  };

  function matches(saved, entries) {
    if (saved.length !== entries.length) return false;
    for (let i = 0; i < entries.length; i++) {
      const { binding, resource } = entries[i];
      const prev = saved[i];
      if (
        binding !== prev.binding ||
        resource.buffer !== prev.buffer ||
        resource.offset !== prev.offset ||
        resource.size !== prev.size
      ) {
        return false;
      }
    }
    return true;
  }

  function cacheGroups(device) {
    const { createBindGroup } = device;
    const slots = [];
    let last = readback,
      cursor = 0;
    device.createBindGroup = function (desc) {
      if (last !== readback) {
        if (cursor < slots.length) slots.length = cursor;
        cursor = 0;
        last = readback;
      }
      const index = cursor++;
      const { layout, entries } = desc;
      if (index >= 4096 || !Array.isArray(entries))
        return createBindGroup.call(this, desc);
      const saved = slots[index];
      if (saved && layout === saved.layout && matches(saved.entries, entries))
        return saved.group;

      const group = createBindGroup.call(this, desc);
      // Only cache ggml buffer groups with a parameter slot as the last binding.
      if (
        entries.at(-1)?.resource.buffer?.label === arenaLabel &&
        entries.every((e) => e.resource.buffer)
      ) {
        slots[index] = {
          layout,
          group,
          entries: entries.map(
            ({ binding, resource: { buffer, offset, size } }) => ({
              binding,
              buffer,
              offset,
              size,
            })
          ),
        };
      } else {
        slots[index] = undefined;
      }
      return group;
    };
  }

  const requestDevice = GPUAdapter.prototype.requestDevice;
  GPUAdapter.prototype.requestDevice = async function (...args) {
    const device = await requestDevice.apply(this, args);
    batchParameters(device.queue);
    cacheGroups(device);
    return device;
  };
})();
