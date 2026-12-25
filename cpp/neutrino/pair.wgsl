struct Params {
    x: u32, y: u32, write_x: u32, count: u32,
    scale: f32, gate: u32,
}

@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) grid: vec3u) {
    let i = id.x + grid.x*256u*id.y;
    if (i >= p.count) { return; }
    let a = x[p.x+i];
    let b = y[p.y+i];
    var result: f32;
    if (p.gate == 2u) {
        result = tanh(clamp(a, -9.010913, 9.010913))*b;
    } else if (p.gate == 1u) {
        result = b*(1.0/(1.0+exp(-a)));
    } else {
        result = (a+b)*p.scale;
    }
    if (p.write_x != 0u) {
        x[p.x+i] = result;
    } else {
        y[p.y+i] = result;
    }
}
