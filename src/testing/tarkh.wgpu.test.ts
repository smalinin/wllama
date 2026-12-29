import { test, expect } from 'vitest';

test('packed TVQ prefill matches the standard WebGPU kernels', async (t) => {
  const gpu = (navigator as any).gpu;
  if (!gpu?.wgslLanguageFeatures.has('packed_4x8_integer_dot_product'))
    return t.skip();
  const adapter = await gpu.requestAdapter();
  const device = await adapter.requestDevice();
  const { GPUBufferUsage: U, GPUMapMode } = globalThis as any;
  const shader = (name: string) =>
    fetch('/cpp/tarkh/' + name + '.wgsl').then((r) => r.text());
  const params = await shader('params');
  const pipeline = async (name: string, constants: Record<string, number>) =>
    device.createComputePipelineAsync({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({
          code: params + (await shader(name)),
        }),
        entryPoint: 'main',
        constants,
      },
    });
  const buffer = (
    data: Uint32Array | Float32Array | number,
    usage = U.STORAGE | U.COPY_DST | U.COPY_SRC
  ) => {
    const b = device.createBuffer({
      size: typeof data === 'number' ? data : data.byteLength,
      usage,
    });
    if (typeof data !== 'number') device.queue.writeBuffer(b, 0, data);
    return b;
  };
  try {
    device.pushErrorScope('validation');
    // Seven tokens exercise a partial tile. Alternate TVQ1.5 and TVQ2 experts.
    for (const routed of [false, true]) {
      const k = 512,
        n = 12,
        slots = routed ? 2 : 7,
        count = routed ? 14 : 7,
        cb = routed ? 0 : 64;
      const words: number[] = routed ? [0, 0] : [];
      let seed = 73;
      const random = () =>
        (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0);
      for (let e = 0; e < (routed ? 2 : 1); e++) {
        if (routed) words[e] = words.length * 4 + 2 + e;
        words.push(0x3f800000);
        for (let i = 0; i < (routed ? 4 << e : 16); i++) words.push(random());
        for (let i = 0; i < k; i += 2) words.push(i | ((i + 1) << 16));
        for (let i = 0; i < k / 32; i++) words.push(random());
        for (let i = 0; i < n / 2; i++) words.push(0x38003c00);
        for (let i = 0; i < ((n * k) / 256) * (routed ? 12 + 4 * e : 20); i++)
          words.push(random());
      }
      const weights = buffer(Uint32Array.from(words));
      const x = buffer(
        Float32Array.from({ length: count * k }, (_, i) => Math.sin(i))
      );
      const ids = buffer(Uint32Array.from({ length: count }, (_, i) => i % 2));
      const p = buffer(
        new Uint32Array([
          0,
          0,
          0,
          0,
          k,
          n,
          slots,
          count,
          slots,
          k,
          k * slots,
          slots,
          n,
          n * slots,
          Number(routed),
          cb,
        ]),
        U.UNIFORM | U.COPY_DST
      );
      const run = async (packed: boolean) => {
        const extra = packed
          ? (count * k) / 4 + (routed ? count * 256 : 1024)
          : 0;
        const scratch = buffer((count * (k + 2) + extra) * 4);
        const dst = buffer(count * n * 4);
        const read = buffer(count * n * 4, U.COPY_DST | U.MAP_READ);
        const rot = await pipeline('rotate', { packed_inputs: Number(packed) });
        const mm = packed
          ? await pipeline('prefill', { routed: Number(routed) })
          : await pipeline('matmul', { codebook_bytes: cb });
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        function dispatch(pipe: any, buffers: unknown[], groups: number) {
          pass.setPipeline(pipe);
          pass.setBindGroup(
            0,
            device.createBindGroup({
              layout: pipe.getBindGroupLayout(0),
              entries: buffers.map((b, binding) => ({
                binding,
                resource: { buffer: b },
              })),
            })
          );
          pass.dispatchWorkgroups(groups);
        }
        dispatch(rot, [weights, x, ids, scratch, p], count);
        dispatch(
          mm,
          [weights, scratch, dst, p],
          ((packed && !routed ? Math.ceil(count / 4) : count) * n) / 4
        );
        pass.end();
        enc.copyBufferToBuffer(dst, 0, read, 0, count * n * 4);
        device.queue.submit([enc.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const result = new Uint32Array(read.getMappedRange()).slice();
        read.unmap();
        return result;
      };
      const ref = await run(false);
      expect(ref.some((v) => v !== 0)).toBe(true);
      expect(await run(true)).toEqual(ref);
    }
    expect(await device.popErrorScope()).toBeNull();
  } finally {
    device.destroy();
  }
});
