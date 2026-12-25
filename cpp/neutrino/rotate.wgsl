@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> scratch: array<u32>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> reduce: array<f32,256>;
var<workgroup> y: array<f32,3072>;

fn had4(t: vec4f) -> vec4f {
    let a=vec4f(t.x+t.y,t.x-t.y,t.z+t.w,t.z-t.w);
    return vec4f(a.xy+a.zw,a.xy-a.zw);
}

var<workgroup> counts: array<atomic<u32>,128>;
var<workgroup> offsets: array<u32,128>;
var<workgroup> total: atomic<u32>;

// Pack up to 1024 expert assignments in groups of eight. The expert path leaves
// 2*k words free after each rotated vector. At most 1024 + 7*128 slots are needed.
fn route(first: u32, lane: u32) {
    var experts: vec4u;
    var ranks: vec4u;
    for (var i=0u; i<4u; i++) {
        let v = first+lane+i*256u;
        if (v<p.count) {
            let e = ids[p.ids+v%p.slots+(v/p.slots)*p.is1];
            experts[i] = e;
            ranks[i] = atomicAdd(&counts[e],1u);
        }
    }
    workgroupBarrier();
    if (lane<128u) {
        let n = atomicLoad(&counts[lane]);
        offsets[lane] = atomicAdd(&total,(n+7u)/8u);
    }
    workgroupBarrier();
    let header = first*(3u*p.k+64u)+p.k;
    if (lane==0u) { scratch[header] = atomicLoad(&total); }
    for (var i=0u; i<4u; i++) {
        let v = first+lane+i*256u;
        if (v<p.count) {
            let e = experts[i];
            let j = ranks[i];
            let start = header+4u+offsets[e]*8u;
            scratch[start+j] = v;
            if (j+1u==atomicLoad(&counts[e])) {
                for (var t=j+1u; t%8u!=0u; t++) { scratch[start+t] = p.count; }
            }
        }
    }
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) g: vec3u,
        @builtin(num_workgroups) grid: vec3u) {
    let v = g.x + grid.x*g.y;
    if (v >= p.count) {
        // During decode, compute the rank-32 correction alongside the rotation.
        if (p.cb==125u && p.count==1u && v==1u) { correction(lane,p.x,0u); }
        let first = (v-p.count)*1024u;
        if (p.cb>=128u && first<p.count && p.k>=1152u) { route(first,lane); }
        return;
    }
    let slot = v % p.slots;
    let token = v / p.slots;
    let src = p.x + (slot % p.xslots)*p.xs1 + token*p.xs2;
    let k = p.k;
    let m = select(9u,3u,k==3072u);
    let h = k/m;
    let base = v*(3u*k+64u);
    for (var i=lane; i<k; i+=256u) {
        y[i] = x[src+i]*bitcast<f32>(weights[p.w+i]);
        if (p.cb==127u) { scratch[base+2u*k+i] = bitcast<u32>(x[src+i]); }
    }
    workgroupBarrier();
    for (var s=1u; 2u*s<h; s*=4u) {
        for (var i=lane; i<k/4u; i+=256u) {
            let j = i + 3u*(i & ~(s-1u));
            let t = had4(vec4f(y[j],y[j+s],y[j+2u*s],y[j+3u*s]));
            y[j]=t.x;
            y[j+s]=t.y;
            y[j+2u*s]=t.z;
            y[j+3u*s]=t.w;
        }
        workgroupBarrier();
    }
    if (h==128u) {
        for(var i=lane; i<k/2u; i+=256u) {
            let j=i+(i & ~63u);
            let a=y[j];
            let b=y[j+64u];
            y[j]=a+b;
            y[j+64u]=a-b;
        }
        workgroupBarrier();
    }
    for (var j=lane; j<h; j+=256u) {
        var col: array<f32,9>;
        for (var i=0u; i<m; i++) { col[i] = inverseSqrt(f32(h))*y[i*h+j]; }
        for (var i=0u; i<m; i++) {
            var sum = 0.0;
            for (var l=0u; l<m; l++) {
                sum += bitcast<f32>(weights[p.w+k+i*m+l])*col[l];
            }
            y[i*h+j] = sum;
            scratch[base+i*h+j] = bitcast<u32>(sum);
        }
    }
    workgroupBarrier();
    let aux = base+3u*k;
    if (p.cb>=128u) {
        if (lane==0u) { scratch[aux] = ids[p.ids+slot+token*p.is1]; }
        return;
    }
    // Eight lanes find the peak and pack one 128-value group.
    let row = lane/8u;
    let col = lane%8u;
    let start = row*128u;
    var peak = 0.0;
    if (start<k) {
        for (var j=col; j<128u; j+=8u) { peak=max(peak,abs(y[start+j])); }
    }
    reduce[lane]=peak;
    workgroupBarrier();
    if (start<k) {
        for (var i=0u; i<8u; i++) { peak=max(peak,reduce[row*8u+i]); }
        let inv = select(0.0,127.0/peak,peak>0.0);
        if (col==0u) { scratch[aux+row]=bitcast<u32>(peak/127.0); }
        for (var j=col*4u; j<128u; j+=32u) {
            let at = start+j;
            let q = bitcast<vec4u>(vec4i(round(vec4f(y[at],y[at+1u],y[at+2u],y[at+3u])*inv)));
            scratch[base+k+at/4u] = (q.x&255u) | ((q.y&255u)<<8u) | ((q.z&255u)<<16u) | (q.w<<24u);
        }
    }
    if (p.cb==125u && p.count>1u) { correction(lane,src,base); }
}

fn correction(lane: u32, src: u32, base: u32) {
    if (lane>=32u) { return; }
    let k = p.k;
    let m = select(9u,3u,k==3072u);
    let b = p.w+k+m*m+1347u+(k/128u)*(p.n/32u)*528u+16u*p.n+lane*(k/2u);
    var acc = vec2f(0.0);
    // Unroll reads but keep the order of the rank-32 correction sums.
    for (var i=0u; i<k; i+=32u) {
        acc += unpack2x16float(weights[b+i/2u])*vec2f(x[src+i],x[src+i+1u]);
        acc += unpack2x16float(weights[b+i/2u+1u])*vec2f(x[src+i+2u],x[src+i+3u]);
        acc += unpack2x16float(weights[b+i/2u+2u])*vec2f(x[src+i+4u],x[src+i+5u]);
        acc += unpack2x16float(weights[b+i/2u+3u])*vec2f(x[src+i+6u],x[src+i+7u]);
        acc += unpack2x16float(weights[b+i/2u+4u])*vec2f(x[src+i+8u],x[src+i+9u]);
        acc += unpack2x16float(weights[b+i/2u+5u])*vec2f(x[src+i+10u],x[src+i+11u]);
        acc += unpack2x16float(weights[b+i/2u+6u])*vec2f(x[src+i+12u],x[src+i+13u]);
        acc += unpack2x16float(weights[b+i/2u+7u])*vec2f(x[src+i+14u],x[src+i+15u]);
        acc += unpack2x16float(weights[b+i/2u+8u])*vec2f(x[src+i+16u],x[src+i+17u]);
        acc += unpack2x16float(weights[b+i/2u+9u])*vec2f(x[src+i+18u],x[src+i+19u]);
        acc += unpack2x16float(weights[b+i/2u+10u])*vec2f(x[src+i+20u],x[src+i+21u]);
        acc += unpack2x16float(weights[b+i/2u+11u])*vec2f(x[src+i+22u],x[src+i+23u]);
        acc += unpack2x16float(weights[b+i/2u+12u])*vec2f(x[src+i+24u],x[src+i+25u]);
        acc += unpack2x16float(weights[b+i/2u+13u])*vec2f(x[src+i+26u],x[src+i+27u]);
        acc += unpack2x16float(weights[b+i/2u+14u])*vec2f(x[src+i+28u],x[src+i+29u]);
        acc += unpack2x16float(weights[b+i/2u+15u])*vec2f(x[src+i+30u],x[src+i+31u]);
    }
    scratch[base+3u*k+32u+lane] = bitcast<u32>(acc.x+acc.y);
}
