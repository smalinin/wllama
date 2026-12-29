@group(0) @binding(1) var<storage, read> scratch: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

override codebook_bytes: u32;
var<workgroup> sums: array<vec4i,64>;

fn lookup(addr: u32) -> i32 {
    return i32(byteAt(addr)<<24u)>>24u;
}

// A strip holds four rows. Each lane unpacks two indices from one byte.
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) g: vec3u,
        @builtin(num_workgroups) grid: vec3u) {
    let group = g.x + grid.x*g.y;
    let v = group / (p.n/4u);
    if(v>=p.count) { return; }
    let strip = group % (p.n/4u);
    let offset = v*(p.k+2u);
    var base = scratch[offset+p.k];
    var cb = codebook_bytes;
    let tiny = codebook_bytes == 0u && (base & 3u) == 2u;
    if (codebook_bytes == 0u) {
        cb = expertCodebook(base);
        base = p.w + (base >> 2u);
    }
    let lut = (base+1u)*4u;
    let scales = (lut + cb + p.k*2u + p.k/8u)/4u;
    let scalar = cb==16u && !tiny;
    let width = select(64u,32u,scalar);
    let step = select(select(select(16u,20u,cb==64u),24u,cb==128u),12u,tiny);
    let data = scales*4u + p.n*2u + strip*(p.k/width)*4u*step;
    var dots = vec4i(0);
    for(var j=lane; j<p.k/width*16u; j+=64u) {
        let blk = j/16u;
        let r = j%16u;
        let col = offset + blk*width + select(r*2u,r,scalar);
        let x0 = bitcast<i32>(scratch[col]);
        let x1 = bitcast<i32>(scratch[col+width/2u]);
        for(var row=0u; row<4u; row++) {
            let addr = data + (blk*4u + row)*step;
            let b = byteAt(addr+select(r,r%8u,tiny));
            var i = b&15u;
            var l = b>>4u;
            if (tiny) {
                let hi = weights[addr/4u+2u] >> r;
                let lo = b >> (2u*(r/8u));
                i = (lo&3u) | ((hi&1u)<<2u);
                l = ((lo>>4u)&3u) | (((hi>>16u)&1u)<<2u);
            }
            if (cb==64u) {
                let hi = weights[addr/4u+4u]>>r;
                i |= (hi&1u)<<4u;
                l |= ((hi>>16u)&1u)<<4u;
            }
            if (cb==128u) {
                let hi = byteAt(addr+16u+r%8u) >> ((r/8u)*2u);
                i |= (hi&3u)<<4u;
                l |= hi&48u;
            }
            dots[row] += x0*lookup(lut+i) + x1*lookup(lut+l);
            if (!scalar) {
                dots[row] += bitcast<i32>(scratch[col+1u])*lookup(lut+cb/2u+i)
                          + bitcast<i32>(scratch[col+33u])*lookup(lut+cb/2u+l);
            }
        }
    }
    sums[lane]=dots;
    workgroupBarrier();
    for(var h=32u; h>0u; h/=2u) {
        if(lane<h) { sums[lane]+=sums[lane+h]; }
        workgroupBarrier();
    }
    if(lane<4u) {
        let row=strip*4u+lane;
        let scale=unpack2x16float(weights[scales+row/2u])[row%2u];
        let outIdx=p.dst + (v%p.slots)*p.ds1 + (v/p.slots)*p.ds2 + row;
        dst[outIdx]=f32(sums[0][lane])*bitcast<f32>(scratch[offset+p.k+1u])*scale;
    }
}
