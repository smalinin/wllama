@group(0) @binding(1) var<storage, read> scratch: array<vec4u>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> sums: array<vec4f,128>;
var<workgroup> batches: u32;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) g: vec3u,
        @builtin(num_workgroups) grid: vec3u) {
    let group = g.x+grid.x*g.y;
    let strips = (p.n+31u)/32u;
    let batch = group/strips;
    // Each chunk has at most (1024 + 3*128)/4 tiles, including padding.
    let first = (batch/352u)*1024u;
    let tileId = batch%352u;
    let stride = (3u*p.k+64u)/4u;
    let header = first*stride+p.k/4u;
    if (first>=p.count) { return; }
    if (lane==0u) { batches = scratch[header].x; }
    if (tileId>=workgroupUniformLoad(&batches)) { return; }
    let v = scratch[header+1u+tileId];
    let base = min(v,vec4u(p.count-1u))*stride;
    let e = scratch[base.x+3u*p.k/4u].x;
    let lut = p.w+p.k+81u;
    let rows = p.n;
    let r = (group%strips)*32u+lane%32u;
    let part = lane/32u;
    let index = lut+65536u;
    let scales = index+2u*128u;
    let start = scales+rows*128u+weights[index+2u*e];
    let rate = weights[index+2u*e+1u];
    let words = (144u*rate+31u)/32u;
    var a = vec4f(0.0);
    var b = vec4f(0.0);
    var c = vec4f(0.0);
    var d = vec4f(0.0);
    for (var j=0u; j<p.k; j+=576u) {
        let tile = start+((r/32u)*(p.k/576u)+j/576u)*words*32u+r%32u;
        for (var i=part*36u; i<(part+1u)*36u; i+=3u) {
            let codes = tb_codes(tile,rate,words,i);
            for (var j4=0u; j4<3u; j4++) {
                let code = (codes>>((2u-j4)*rate))&65535u;
                let w = tb_weight(lut,code);
                let x = base+(j/4u+i+j4);
                a += w*bitcast<vec4f>(scratch[x.x]);
                b += w*bitcast<vec4f>(scratch[x.y]);
                c += w*bitcast<vec4f>(scratch[x.z]);
                d += w*bitcast<vec4f>(scratch[x.w]);
            }
        }
    }
    let one = vec4f(1.0);
    sums[lane] = vec4f(dot(a,one),dot(b,one),dot(c,one),dot(d,one))*bitcast<f32>(weights[scales+e*rows+r]);
    workgroupBarrier();
    if (part==0u && r<rows) {
        let sum = sums[lane]+sums[lane+32u]+sums[lane+64u]+sums[lane+96u];
        for (var i=0u; i<4u; i++) {
            if (v[i]<p.count) {
                let offset = p.dst+(v[i]%p.slots)*p.ds1+(v[i]/p.slots)*p.ds2;
                dst[offset+r] = sum[i];
            }
        }
    }
}
