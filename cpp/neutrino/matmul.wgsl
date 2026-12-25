@group(0) @binding(1) var<storage, read> scratch: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> sums: array<f32,128>;

fn nf5_pack(pairs: u32, code: u32) -> u32 {
    return (weights[pairs+(code&1023u)]&65535u)|(weights[pairs+((code>>10u)&1023u)]<<16u);
}

fn nf(table: u32, data: u32, base: u32, r: u32, bits: u32, part: u32) -> f32 {
    let groupSize = select(128u,64u,bits==5u);
    let stride = 16u+bits*groupSize;
    let norm = bitcast<f32>(weights[table+1344u+bits-3u]);
    let pairs = table+select(select(320u,64u,bits==4u),0u,bits==3u);
    var sum = 0.0;
    for (var i=part*groupSize; i<p.k; i+=4u*groupSize) {
        let start = data+((r/32u)*(p.k/groupSize)+i/groupSize)*stride;
        let scale = unpack2x16float(weights[start+r%32u/2u])[r%2u];
        var acc = 0i;
        if (bits==4u) {
            for (var j=0u; j<16u; j++) {
                let code = weights[start+16u+j*32u+r%32u];
                let idx = base+p.k+i/4u+2u*j;
                let lo = (weights[pairs+(code&255u)]&65535u)|(weights[pairs+((code>>8u)&255u)]<<16u);
                let hi = (weights[pairs+((code>>16u)&255u)]&65535u)|(weights[pairs+(code>>24u)]<<16u);
                acc += dot4I8Packed(lo,scratch[idx])+dot4I8Packed(hi,scratch[idx+1u]);
            }
        } else if (bits==5u) {
            // Five words hold eight groups of four 5-bit weights.
            for (var j=0u; j<2u; j++) {
                let a = start+16u+j*160u+r%32u;
                let idx = base+p.k+i/4u+j*8u;
                let w0 = weights[a];
                let w1 = weights[a+32u];
                let w2 = weights[a+64u];
                let w3 = weights[a+96u];
                let w4 = weights[a+128u];
                acc += dot4I8Packed(nf5_pack(pairs,w0),scratch[idx]);
                acc += dot4I8Packed(nf5_pack(pairs,(w0>>20u)|(w1<<12u)),scratch[idx+1u]);
                acc += dot4I8Packed(nf5_pack(pairs,w1>>8u),scratch[idx+2u]);
                acc += dot4I8Packed(nf5_pack(pairs,(w1>>28u)|(w2<<4u)),scratch[idx+3u]);
                acc += dot4I8Packed(nf5_pack(pairs,(w2>>16u)|(w3<<16u)),scratch[idx+4u]);
                acc += dot4I8Packed(nf5_pack(pairs,w3>>4u),scratch[idx+5u]);
                acc += dot4I8Packed(nf5_pack(pairs,(w3>>24u)|(w4<<8u)),scratch[idx+6u]);
                acc += dot4I8Packed(nf5_pack(pairs,w4>>12u),scratch[idx+7u]);
            }
        } else {
            for (var j=0u; j<groupSize; j+=4u) {
                let pos = j*bits;
                let shift = pos%32u;
                let addr = start+16u+(pos/32u)*32u+r%32u;
                var code = weights[addr]>>shift;
                if (shift+4u*bits>32u) { code |= weights[addr+32u]<<(32u-shift); }
                let mask = (1u<<(2u*bits))-1u;
                let lo = weights[pairs+(code&mask)];
                let hi = weights[pairs+((code>>(2u*bits))&mask)];
                acc += dot4I8Packed((lo&65535u)|(hi<<16u),scratch[base+p.k+(i+j)/4u]);
            }
        }
        sum += f32(acc)*scale*bitcast<f32>(scratch[base+3u*p.k+i/128u])*norm;
    }
    return sum;
}

fn tb(lut: u32, base: u32, r: u32, e: u32, rows: u32, experts: u32, part: u32) -> f32 {
    let index = lut+65536u;
    let scales = index+2u*experts;
    let start = scales+rows*experts+weights[index+2u*e];
    let rate = weights[index+2u*e+1u];
    let words = (144u*rate+31u)/32u;
    var sum = vec4f(0.0);
    for (var j=0u; j<p.k; j+=576u) {
        let tile = start+((r/32u)*(p.k/576u)+j/576u)*words*32u+r%32u;
        for (var i=part*36u; i<(part+1u)*36u; i+=3u) {
            let codes = tb_codes(tile,rate,words,i);
            for (var j4=0u; j4<3u; j4++) {
                let code = (codes>>((2u-j4)*rate))&65535u;
                let w = tb_weight(lut,code);
                let x = base+j+4u*(i+j4);
                sum += w*bitcast<vec4f>(vec4u(scratch[x],scratch[x+1u],scratch[x+2u],scratch[x+3u]));
            }
        }
    }
    return dot(sum,vec4f(1.0))*bitcast<f32>(weights[scales+e*rows+r]);
}

// Four lanes cooperate on each row of a 32-row strip.
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) g: vec3u,
        @builtin(num_workgroups) grid: vec3u) {
    let group = g.x+grid.x*g.y;
    let strips = (p.n+31u)/32u;
    let v = group/strips;
    if (v>=p.count) { return; }
    let row = (group%strips)*32u+lane%32u;
    let part = lane/32u;
    let k = p.k;
    let base = v*(3u*k+64u);
    let table = p.w+k+select(81u,9u,k==3072u);
    let data = table+1347u;
    let q3 = data+18u*1024u*528u;
    let pos = q3+18u*2048u*400u;
    let rest = pos+p.n;
    var sum = 0.0;
    if (p.cb>=128u) {
        sum = tb(table,base,row,scratch[base+3u*k],p.n,128u,part);
    } else if (p.cb==127u && row>=32768u) {
        if (row<98304u) {
            sum = nf(table,q3,base,row-32768u,3u,part);
        } else if (row<200000u) {
            sum = tb(rest+58u*k,base,row-98304u,0u,101696u,1u,part);
        } else if (row<p.n) {
            for (var j=part; j<k; j+=4u) {
                sum += bitcast<f32>(weights[rest+(row-200000u)*k+j])*bitcast<f32>(scratch[base+2u*k+j]);
            }
        }
    } else {
        sum = nf(table,data,base,row,select(4u,5u,p.cb==126u),part);
        if (p.cb==125u) {
            let a = data+(k/128u)*(p.n/32u)*528u+row*16u;
            for (var j=part; j<16u; j+=4u) {
                let i = base+3u*k+32u+2u*j;
                sum += dot(unpack2x16float(weights[a+j]),bitcast<vec2f>(vec2u(scratch[i],scratch[i+1u])));
            }
        }
    }
    sums[lane] = sum;
    workgroupBarrier();
    if (part==0u && row<p.n) {
        var d = row;
        if (p.cb==127u) { d = weights[pos+row]; }
        let offset = p.dst+(v%p.slots)*p.ds1+(v/p.slots)*p.ds2;
        dst[offset+d] = sums[lane]+sums[lane+32u]+sums[lane+64u]+sums[lane+96u];
    }
}
