struct Params {
    x: u32, dst: u32, width: u32, count: u32,
    gate_in: f32, gate_out: f32, up_in: f32, up_out: f32,
}

@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) grid: vec3u) {
    let i = id.x + grid.x*256u*id.y;
    if (i >= p.count) { return; }
    let base = p.x + i%p.width;
    if (p.gate_in == 0.0) {
        let start = base + (i/p.width)*8u*p.width;
        var sum = x[start];
        for (var j=1u; j<8u; j++) { sum += x[start+j*p.width]; }
        dst[p.dst+i] = sum;
    } else {
        let start = base + (i/p.width)*2u*p.width;
        let gate = x[start];
        let up = x[start+p.width];
        let a = tanh(clamp(gate*p.gate_in, -9.010913, 9.010913))*p.gate_out;
        let b = tanh(clamp(up*p.up_in, -9.010913, 9.010913))*p.up_out;
        dst[p.dst+i] = (a*(1.0/(1.0+exp(-gate))))*b;
    }
}
