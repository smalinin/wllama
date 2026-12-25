// A 32-bit window holds three consecutive 16-bit indices at rates up to 8.
fn tb_codes(tile: u32, rate: u32, words: u32, i: u32) -> u32 {
    let end = (rate%2u)*16u+(i+3u)*rate;
    let word = (end-1u)/32u;
    let shift = (word+1u)*32u-end;
    let prev = select(word-1u,words-1u,word==0u);
    let low = weights[tile+word*32u];
    let high = weights[tile+prev*32u];
    return (low>>shift) | select(high<<(32u-shift),0u,shift==0u);
}

fn tb_weight(lut: u32, code: u32) -> vec4f {
    let entry = i32(weights[lut+code]);
    return vec4f(vec4i(extractBits(entry,0u,8u),extractBits(entry,8u,8u),extractBits(entry,16u,8u),extractBits(entry,24u,8u)));
}
