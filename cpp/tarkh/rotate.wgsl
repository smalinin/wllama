@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> scratch: array<u32>;
@group(0) @binding(4) var<uniform> p: Params;

override packed_inputs: bool = false;
var<workgroup> tile: array<f32,256>;
var<workgroup> aux: array<f32,256>;

// Fuse two consecutive butterfly stages without changing the order of the sums.
fn hadamard4(x: vec4f) -> vec4f {
    let v = vec4f(x.x+x.y, x.x-x.y, x.z+x.w, x.z-x.w);
    return vec4f(v.xy+v.zw, v.xy-v.zw);
}

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) g: vec3u,
        @builtin(num_workgroups) grid: vec3u) {
    let v = g.x + grid.x*g.y;
    if (v >= p.count) { return; }
    let slot = v % p.slots;
    let token = v / p.slots;
    var base = p.w;
    var cb = p.cb;
    var entry = 0u;
    if (p.expertStride != 0u) {
        let expert = ids[p.ids + slot + token*p.is1];
        if (p.cb == 0u) {
            entry = weights[p.w+expert];
            base += entry >> 2u;
            cb = expertCodebook(entry);
        } else {
            base += expert * p.expertStride;
        }
    }
    let src = p.x + (slot % p.xslots)*p.xs1 + token*p.xs2;
    let perm = base + 1u + cb/4u;
    let signs = perm + p.k/2u;
    let offset = v*(p.k+2u);
    var peak = 1e-8;
    for (var b=0u; b<p.k; b+=256u) {
        let i = b+4u*lane;
        let lo = weights[perm+i/2u];
        let hi = weights[perm+i/2u+1u];
        let sign = weights[signs+i/32u] >> (i%32u);
        let neg = (vec4u(sign) & vec4u(1u,2u,4u,8u)) != vec4u(0u);
        let values = vec4f(x[src+(lo & 65535u)], x[src+(lo >> 16u)],
                          x[src+(hi & 65535u)], x[src+(hi >> 16u)]);
        let t1 = hadamard4(values * select(vec4f(1.0),vec4f(-1.0),neg));
        tile[4u*lane] = t1.x;
        tile[4u*lane+1u] = t1.y;
        tile[4u*lane+2u] = t1.z;
        tile[4u*lane+3u] = t1.w;
        workgroupBarrier();

        // Alternate tiles so each stage needs only one barrier.
        let a = (lane/4u)*16u + lane%4u;
        let t4 = hadamard4(vec4f(tile[a], tile[a+4u], tile[a+8u], tile[a+12u]));
        aux[a] = t4.x;
        aux[a+4u] = t4.y;
        aux[a+8u] = t4.z;
        aux[a+12u] = t4.w;
        workgroupBarrier();

        let c = (lane/16u)*64u + lane%16u;
        let t16 = hadamard4(vec4f(aux[c], aux[c+16u], aux[c+32u], aux[c+48u]));
        tile[c] = t16.x;
        tile[c+16u] = t16.y;
        tile[c+32u] = t16.z;
        tile[c+48u] = t16.w;
        workgroupBarrier();

        let t64 = hadamard4(vec4f(tile[lane], tile[lane+64u], tile[lane+128u], tile[lane+192u])) * 0.0625;
        let dst = offset+b+lane;
        scratch[dst] = bitcast<u32>(t64.x);
        scratch[dst+64u] = bitcast<u32>(t64.y);
        scratch[dst+128u] = bitcast<u32>(t64.z);
        scratch[dst+192u] = bitcast<u32>(t64.w);
        let m = abs(t64);
        peak = max(peak,max(max(m.x,m.y),max(m.z,m.w)));
        workgroupBarrier();
    }
    tile[lane] = peak;
    workgroupBarrier();
    for(var h=32u; h>0u; h/=2u) {
        if(lane<h) { tile[lane]=max(tile[lane],tile[lane+h]); }
        workgroupBarrier();
    }
    let inv = 127.0 / tile[0];
    if (packed_inputs) {
        // Pair each low index with its high index 32 columns later.
        storageBarrier();
        let data = p.count*(p.k+2u);
        for (var j=lane; j<p.k/4u; j+=64u) {
            let i = offset + (j/16u)*64u + 2u*(j%16u);
            let f = bitcast<vec4f>(vec4u(scratch[i],scratch[i+1u],scratch[i+32u],scratch[i+33u]));
            let q = vec4u(vec4i(round(f*inv))) & vec4u(255u);
            scratch[data+v*(p.k/4u)+j] = q.x | (q.y<<8u) | (q.z<<16u) | (q.w<<24u);
        }
        // One table per routed vector, or one shared table for a dense projection.
        if (p.expertStride!=0u || v==0u) {
            let table = data + p.count*(p.k/4u) + v*256u;
            let lut = (base+1u)*4u;
            let size = cb/2u;
            for (var j=lane; j<size*size; j+=64u) {
                let lo = lut+j%size;
                let hi = lut+j/size;
                scratch[table+j] = byteAt(lo) | (byteAt(lo+size)<<8u) |
                                    (byteAt(hi)<<16u) | (byteAt(hi+size)<<24u);
            }
        }
    } else {
        for(var j=lane; j<p.k; j+=64u) {
            let i = offset+j;
            scratch[i] = bitcast<u32>(i32(round(bitcast<f32>(scratch[i])*inv)));
        }
    }
    if (lane==0u) {
        scratch[offset+p.k] = select(base,entry,p.cb == 0u);
        scratch[offset+p.k+1u] = bitcast<u32>(tile[0]/127.0*bitcast<f32>(weights[base]));
    }
}
