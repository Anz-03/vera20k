// Copyright (c) 2026 Halvor Nikolai Rusten and VERA20K contributors.
// SPDX-License-Identifier: GPL-3.0-only
// Additional GPLv3 Section 7 terms apply where applicable; see LEGAL.md.

// Shadow halves after a depth-tested interval (terrain_depth.wgsl).
// Bodies already stored their colour and, outside read-only intervals, every
// admitted piece its Z; per pixel, the shadows admitted after its last admitted
// body remain counted.
// Shadow496250 halves the packed word once per shadow, in sequence, so the
// result is that many halvings of the word the interval left.
@group(0) @binding(0) var old_words: texture_2d<u32>;
@group(1) @binding(0) var shadow_counts: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32, @location(0) rect: vec4f) -> @builtin(position) vec4f {
    let corners = array<vec2f, 6>(
        vec2f(rect.x, rect.y), vec2f(rect.z, rect.y), vec2f(rect.x, rect.w),
        vec2f(rect.x, rect.w), vec2f(rect.z, rect.y), vec2f(rect.z, rect.w),
    );
    return vec4f(corners[vertex], 0.0, 1.0);
}

@fragment
fn fs_main(
    @builtin(position) position: vec4f,
) -> @location(0) vec4f {
    let p = vec2i(position.xy);
    let dims = vec2i(textureDimensions(shadow_counts));
    // For full-resolution desktop windows (>1000px wide), apply a tight 3x3
    // anti-aliasing kernel to `shadow_counts` while preserving interior shadow
    // density (`max(center * 0.9, avg_3x3)`). This keeps outer shadow edges
    // silky-smooth while completely eliminating the bright white seam between
    // a building's opaque base (where shadow_counts == 0) and its shadow.
    if dims.x > 1000 {
        let center = textureLoad(shadow_counts, p, 0).r * 255.0;
        let w = array<f32, 3>(1.0, 2.0, 1.0);
        var acc: f32 = 0.0;
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            let wy = w[dy + 1];
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let q = clamp(p + vec2i(dx, dy), vec2i(0), dims - vec2i(1));
                acc = acc + textureLoad(shadow_counts, q, 0).r * 255.0 * (wy * w[dx + 1]);
            }
        }
        let avg_s = acc / 16.0;
        let smooth_s = select(avg_s, max(center * 0.92, avg_s), center > 0.5);
        if smooth_s <= 0.02 { discard; }
        let word = textureLoad(old_words, p, 0).r;
        let lo = u32(floor(smooth_s));
        let frac = smooth_s - f32(lo);
        var w_lo = word;
        for (var i = 0u; i < min(lo, 8u); i += 1u) { w_lo = half_word(w_lo); }
        let w_hi = half_word(w_lo);
        let c_lo = word_linear(w_lo);
        let c_hi = word_linear(w_hi);
        return vec4f(mix(c_lo, c_hi, frac), 1.0);
    }
    let shadows = u32(round(textureLoad(shadow_counts, p, 0).r * 255.0));
    // Preserve untouched attachment bytes, including colors outside RGB565.
    if shadows == 0u { discard; }
    var word = textureLoad(old_words, p, 0).r;
    // Every native RGB565 word reaches zero after six original half operations,
    // and every smooth RGB888 word reaches zero after eight.
    for (var i = 0u; i < min(shadows, 8u); i += 1u) { word = half_word(word); }
    return vec4f(word_linear(word), 1.0);
}
