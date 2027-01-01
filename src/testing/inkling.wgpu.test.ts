import { expect, test } from 'vitest';

test('Inkling decode projects relative positions and subtracts each head sink', async (t) => {
  const adapter = await (navigator as any).gpu?.requestAdapter();
  if (!adapter) return t.skip();
  const device = await adapter.requestDevice();
  const { GPUBufferUsage: U, GPUMapMode } = globalThis as any;
  try {
    const code = await fetch('/cpp/tarkh/inkling_bias.wgsl').then((r) =>
      r.text()
    );
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code }),
        entryPoint: 'main',
      },
    });
    // Nonzero offsets exercise suballocated tensors. Use exact binary fractions.
    const data = (length: number, mod: number) =>
      Float32Array.from({ length }, (_, i) => ((i % mod) - 7) / 16);
    const w = data(16 * 1024 + 4, 17);
    const x = data(16 * 24 + 8, 23);
    const sinks = data(24 + 1, 29);
    const size = (24 * 1025 + 3) * 4;
    // ggml can place all four bindings in the same GPU buffer.
    const alignment = device.limits.minStorageBufferOffsetAlignment;
    let used = 0;
    const offsets = [w.byteLength, x.byteLength, sinks.byteLength, size].map(
      (length) => {
        const offset = used;
        used += Math.ceil(length / alignment) * alignment;
        return offset;
      }
    );
    const arena = device.createBuffer({
      size: used,
      usage: U.STORAGE | U.COPY_DST | U.COPY_SRC,
    });
    const params = device.createBuffer({
      size: 16,
      usage: U.UNIFORM | U.COPY_DST,
    });
    const readback = device.createBuffer({
      size,
      usage: U.MAP_READ | U.COPY_DST,
    });
    const entries = [w, x, sinks].map((values, binding) => {
      const offset = offsets[binding];
      device.queue.writeBuffer(arena, offset, values);
      return {
        binding,
        resource: { buffer: arena, offset, size: values.byteLength },
      };
    });
    device.queue.writeBuffer(params, 0, new Uint32Array([1, 2, 1, 3]));
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        ...entries,
        { binding: 3, resource: { buffer: arena, offset: offsets[3], size } },
        { binding: 4, resource: { buffer: params } },
      ],
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(8, 24);
    pass.end();
    encoder.copyBufferToBuffer(arena, offsets[3], readback, 0, size);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const actual = new Float32Array(readback.getMappedRange());
    let maxError = 0;
    for (let h = 0; h < 24; h++) {
      for (let bin = 0; bin <= 1024; bin++) {
        let expected = -sinks[1 + h];
        if (bin < 1024) {
          for (let j = 0; j < 16; j++) {
            expected += w[4 + bin * 16 + j] * x[8 + h * 16 + j];
          }
        }
        maxError = Math.max(
          maxError,
          Math.abs(actual[3 + h * 1025 + bin] - expected)
        );
      }
    }
    readback.unmap();
    expect(maxError).toBe(0);
  } finally {
    device.destroy();
  }
});
