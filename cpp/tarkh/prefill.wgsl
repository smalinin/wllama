@group(0) @binding(1) var<storage, read> scratch: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

override routed: bool;
var<workgroup> sums: array<vec4i,64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) g: vec3u,
        @builtin(num_workgroups) grid: vec3u) {
    let group = g.x+grid.x*g.y;
    let strip = group%(p.n/4u);
    let first = (group/(p.n/4u))*select(4u,1u,routed);
    if (first>=p.count) { return; }
    let entry = scratch[first*(p.k+2u)+p.k];
    // Mixed experts store a tagged byte offset. Uniform matrices store the base in words.
    let mixed = p.cb==0u;
    let base = select(entry,p.w+(entry>>2u),mixed);
    let tiny = mixed && (entry&3u)==2u;
    let cb = select(64u,select(32u,16u,tiny),routed);
    let scales = base+1u+cb/4u+p.k/2u+p.k/32u;
    let step = select(5u,select(4u,3u,tiny),routed);
    let data = scales+p.n/2u+strip*(p.k/64u)*4u*step;
    let stride = p.k/4u;
    let inputs = p.count*(p.k+2u);
    let table = inputs+p.count*stride+select(0u,first*256u,routed);
    var dots = vec4i(0);
    if (routed) {
        // One vector and four rows from the same TVQ1.5 or TVQ2 expert.
        for (var j=lane; j<stride; j+=64u) {
            let x = scratch[inputs+first*stride+j];
            let r = j%16u;
            for (var row=0u; row<4u; row++) {
                let a = data+((j/16u)*4u+row)*step;
                var idx = byteAt(a*4u+select(r,r%8u,tiny));
                if (tiny) {
                    let hi = weights[a+2u]>>r;
                    let lo = idx>>(2u*(r/8u));
                    idx = (lo&3u) | ((hi&1u)<<2u) | ((lo&48u)>>1u) | ((hi>>11u)&32u);
                }
                dots[row] += dot4I8Packed(x,scratch[table+idx]);
            }
        }
    } else {
        // Sixteen lanes share one row across four dense TVQ2.5 inputs.
        let r = lane%16u;
        let v = min(first+vec4u(0,1,2,3),vec4u(p.count-1u));
        for (var j=r; j<stride; j+=16u) {
            let a = data+((j/16u)*4u+lane/16u)*5u;
            let b = byteAt(a*4u+r);
            let hi = weights[a+4u]>>r;
            let idx = (b&15u) | ((hi&1u)<<4u) | ((b&240u)<<1u) | ((hi>>7u)&512u);
            let w = scratch[table+idx];
            let x = vec4u(inputs+j)+v*stride;
            dots += vec4i(dot4I8Packed(w,scratch[x.x]),dot4I8Packed(w,scratch[x.y]),
                          dot4I8Packed(w,scratch[x.z]),dot4I8Packed(w,scratch[x.w]));
        }
    }
    sums[lane]=dots;
    workgroupBarrier();
    for(var h=select(8u,32u,routed); h>0u; h/=2u) {
        if(lane%select(16u,64u,routed)<h) { sums[lane]+=sums[lane+h]; }
        workgroupBarrier();
    }
    if(lane<select(16u,4u,routed)) {
        let v = first+select(lane/4u,0u,routed);
        if (v>=p.count) { return; }
        let row = strip*4u+lane%4u;
        let acc = sums[select((lane%4u)*16u,0u,routed)][select(lane/4u,lane,routed)];
        let scale = unpack2x16float(weights[scales+row/2u])[row%2u];
        let outIdx = p.dst+(v%p.slots)*p.ds1+(v/p.slots)*p.ds2+row;
        dst[outIdx]=f32(acc)*bitcast<f32>(scratch[v*(p.k+2u)+p.k+1u])*scale;
    }
}
