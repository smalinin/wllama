@group(0) @binding(1) var<storage, read> scratch: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> sums: array<vec4f,128>;

fn load4(i: vec4u) -> vec4u {
    return vec4u(scratch[i.x],scratch[i.y],scratch[i.z],scratch[i.w]);
}

fn dot4(w: u32, x: vec4u) -> vec4i {
    return vec4i(dot4I8Packed(w,x.x),dot4I8Packed(w,x.y),dot4I8Packed(w,x.z),dot4I8Packed(w,x.w));
}

// Decode each NF4 or NF5 weight once for four consecutive inputs.
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) g: vec3u,
        @builtin(num_workgroups) grid: vec3u) {
    let group = g.x+grid.x*g.y;
    let strips = (p.n+31u)/32u;
    let first = (group/strips)*4u;
    if (first>=p.count) { return; }
    let v = first+vec4u(0u,1u,2u,3u);
    let r = (group%strips)*32u+lane%32u;
    let part = lane/32u;
    let k = p.k;
    let base = min(v,vec4u(p.count-1u))*(3u*k+64u);
    let table = p.w+k+select(81u,9u,k==3072u);
    let data = table+1347u;
    let five = p.cb==126u;
    let size = select(128u,64u,five);
    let stride = select(528u,336u,five);
    let norm = bitcast<f32>(weights[table+select(1345u,1346u,five)]);
    let pairs = table+select(64u,320u,five);
    var sum = vec4f(0.0);
    for (var i=part*size; i<k; i+=4u*size) {
        let start = data+((r/32u)*(k/size)+i/size)*stride;
        let scale = unpack2x16float(weights[start+r%32u/2u])[r%2u];
        var acc = vec4i(0);
        for (var j=0u; j<16u; j++) {
            if (five) {
                let shift = (j*20u)%32u;
                let addr = start+16u+(j*20u/32u)*32u+r%32u;
                var code = weights[addr]>>shift;
                if (shift>12u) { code |= weights[addr+32u]<<(32u-shift); }
                let w = (weights[pairs+(code&1023u)]&65535u)|(weights[pairs+((code>>10u)&1023u)]<<16u);
                acc += dot4(w,load4(base+(k+i/4u+j)));
            } else {
                let code = weights[start+16u+j*32u+r%32u];
                let idx = base+(k+i/4u+2u*j);
                let lo = (weights[pairs+(code&255u)]&65535u)|(weights[pairs+((code>>8u)&255u)]<<16u);
                let hi = (weights[pairs+((code>>16u)&255u)]&65535u)|(weights[pairs+(code>>24u)]<<16u);
                acc += dot4(lo,load4(idx))+dot4(hi,load4(idx+1u));
            }
        }
        sum += vec4f(acc)*scale*bitcast<vec4f>(load4(base+(3u*k+i/128u)))*norm;
    }
    if (p.cb==125u) {
        let a = data+(k/128u)*(p.n/32u)*528u+r*16u;
        for (var j=part; j<16u; j+=4u) {
            let w = unpack2x16float(weights[a+j]);
            for (var t=0u; t<4u; t++) {
                let i = base[t]+3u*k+32u+2u*j;
                sum[t] += dot(w,bitcast<vec2f>(vec2u(scratch[i],scratch[i+1u])));
            }
        }
    }
    sums[lane] = sum;
    workgroupBarrier();
    if (part==0u && r<p.n) {
        let result = sums[lane]+sums[lane+32u]+sums[lane+64u]+sums[lane+96u];
        for (var t=0u; t<4u; t++) {
            if (v[t]<p.count) {
                let offset = p.dst+(v[t]%p.slots)*p.ds1+(v[t]/p.slots)*p.ds2;
                dst[offset+r] = result[t];
            }
        }
    }
}
