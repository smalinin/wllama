// Qwen4 scores four pooled keys per workgroup, with 16 lanes per key.
struct IndexParams {
    q: u32, k: u32, w: u32, mask: u32, dst: u32, pools: u32, count: u32,
};
// These tensors share ggml storage with writable bindings in each dispatch.
@group(0) @binding(0) var<storage, read_write> queries: array<f32>;
@group(0) @binding(1) var<storage, read_write> keys: array<f32>;
@group(0) @binding(2) var<storage, read_write> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> mask: array<u32>;
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;
@group(0) @binding(5) var<uniform> p: IndexParams;

var<workgroup> partial: array<vec4f,64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) g: vec3u,
        @builtin(num_workgroups) grid: vec3u) {
    let i = (g.x + g.y*grid.x)*4u + lane/16u;
    let token = i/p.pools;
    let col = lane%16u;
    var acc = vec4f(0.0);
    if (i < p.count) {
        let q = p.q + token*512u;
        let k = p.k + (i%p.pools)*128u;
        for (var j=col; j<128u; j+=16u) {
            acc += keys[k+j]*vec4f(queries[q+j], queries[q+j+128u], queries[q+j+256u], queries[q+j+384u]);
        }
    }
    partial[lane] = acc;
    workgroupBarrier();
    // Match the reduction order of ggml_vec_dot_f32 on WASM SIMD.
    if (col < 4u) {
        partial[lane] = (acc + partial[lane+8u]) + (partial[lane+4u] + partial[lane+12u]);
    }
    workgroupBarrier();
    if (col == 0u && i < p.count) {
        let sums = partial[lane] + partial[lane+1u] + partial[lane+2u] + partial[lane+3u];
        let w = p.w + token*4u;
        let m = p.mask+i;
        let s = max(sums, vec4f(0.0))*vec4f(scales[w], scales[w+1u], scales[w+2u], scales[w+3u]);
        scores[p.dst+i] = s.x+s.y+s.z+s.w + unpack2x16float(mask[m/2u])[m%2u];
    }
}
