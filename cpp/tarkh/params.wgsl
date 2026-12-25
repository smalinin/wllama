struct Params {
    w: u32, x: u32, ids: u32, dst: u32,
    k: u32, n: u32, slots: u32, count: u32,
    xslots: u32, xs1: u32, xs2: u32, is1: u32,
    ds1: u32, ds2: u32, expertStride: u32, cb: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<u32>;

// Mixed tensors store relative byte offsets with the TVQ4 flag in bit zero.
fn expertCodebook(entry: u32) -> u32 {
    return select(64u,16u,(entry & 1u) != 0u);
}

fn byteAt(addr: u32) -> u32 {
    return (weights[addr >> 2u] >> ((addr & 3u) * 8u)) & 255u;
}
