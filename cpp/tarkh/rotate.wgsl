@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> scratch: array<u32>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> tile: array<f32,256>;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) g: vec3u,
        @builtin(num_workgroups) grid: vec3u) {
    let v = g.x + grid.x*g.y;
    if (v >= p.count) { return; }
    let slot = v % p.slots;
    let token = v / p.slots;
    var base = p.w;
    if (p.expertStride != 0u) {
        base += ids[p.ids + slot + token*p.is1] * p.expertStride;
    }
    let src = p.x + (slot % p.xslots)*p.xs1 + token*p.xs2;
    let perm = base + 1u + p.cb/4u;
    let signs = perm + p.k/2u;
    let offset = v*(p.k+2u);
    var peak = 1e-8;
    for (var b=0u; b<p.k; b+=256u) {
        let i = b+2u*lane;
        let cols = weights[perm+i/2u];
        let sign = weights[signs+i/32u] >> (i%32u);
        tile[2u*lane] = x[src+(cols & 65535u)] * select(1.0,-1.0,(sign&1u)!=0u);
        tile[2u*lane+1u] = x[src+(cols >> 16u)] * select(1.0,-1.0,(sign&2u)!=0u);
        workgroupBarrier();
        for (var h=1u; h<256u; h*=2u) {
            let a = lane + (lane/h)*h;
            let u = tile[a];
            let z = tile[a+h];
            tile[a] = u+z;
            tile[a+h] = u-z;
            workgroupBarrier();
        }
        let lo = tile[2u*lane] * 0.0625;
        let hi = tile[2u*lane+1u] * 0.0625;
        peak = max(peak,max(abs(lo),abs(hi)));
        scratch[offset+i] = bitcast<u32>(lo);
        scratch[offset+i+1u] = bitcast<u32>(hi);
        workgroupBarrier();
    }
    tile[lane] = peak;
    workgroupBarrier();
    for(var h=64u; h>0u; h/=2u) {
        if(lane<h) { tile[lane]=max(tile[lane],tile[lane+h]); }
        workgroupBarrier();
    }
    let inv = 127.0 / tile[0];
    for(var j=2u*lane; j<p.k; j+=256u) {
        for(var i=offset+j; i<offset+j+2u; i++) {
            scratch[i] = bitcast<u32>(i32(round(bitcast<f32>(scratch[i])*inv)));
        }
    }
    if (lane==0u) {
        scratch[offset+p.k] = base;
        scratch[offset+p.k+1u] = bitcast<u32>(tile[0]/127.0*bitcast<f32>(weights[base]));
    }
}
