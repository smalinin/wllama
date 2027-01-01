// One query: project 16 relative features per head and subtract the sink.
struct Params { w: u32, x: u32, sink: u32, dst: u32 }
@group(0) @binding(0) var<storage, read_write> weights: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> features: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> sinks: array<f32>;
@group(0) @binding(3) var<storage, read_write> bias: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let head = id.y;
    let bin = id.x;
    let w = p.w + 4u*bin;
    let x = p.x + 4u*head;
    let sink = sinks[p.sink + head];
    let row = p.dst + 1025u*head;
    var score = 0.0f;
    for (var i=0u; i<4u; i++) {
        score += dot(weights[w+i], features[x+i]);
    }
    bias[row+bin] = score - sink;
    if (bin==0u) { bias[row+1024u] = -sink; }
}
