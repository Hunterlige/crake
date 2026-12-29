//! The vector loops for x86-64: what `kernels.rs` and the NEON loops of `ops.rs` do on ARM.
//! Lengths may be anything, unless a loop says otherwise.

use crate::blas::{In, Out};
use crate::vector::{Vector, dispatch};
use std::arch::x86_64::*;
use std::f32::consts::{FRAC_2_PI, LOG2_E};

/// Adding it to a small number leaves the nearest integer in the low bits.
const SHIFT: f32 = 12_582_912.0;

/// low + x * high
#[inline(always)]
unsafe fn pair<V: Vector>(x: V, low: f32, high: f32) -> V {
    V::splat(low).add_product(x, V::splat(high))
}

/// e^x for x <= 88, within 2e-7 of it; below -87 it is about 1e-38. The polynomial is that of
/// Cephes' `expf` by Stephen L. Moshier; see THIRD_PARTY_NOTICES.md.
#[inline(always)]
unsafe fn exp<V: Vector>(x: V) -> V {
    let x = x.max(V::splat(-87.0));
    let shifted = V::splat(SHIFT).add_product(x, V::splat(LOG2_E));
    let k = shifted.sub(V::splat(SHIFT));
    let r = x.sub_product(k, V::splat(0.693_359_4));
    let r = r.sub_product(k, V::splat(-2.121_944_4e-4));
    let r2 = r.mul(r);
    // Estrin's scheme: fewer dependent steps than Horner's.
    let a = pair(r, 1.398_199_9e-3, 1.987_569_1e-4);
    let b = pair(r, 4.166_579_6e-2, 8.333_452e-3);
    let c = pair(r, 0.5, 1.666_666_5e-1);
    let d = r.add(V::splat(1.0));
    let p = d
        .add_product(r2, c)
        .add_product(r2.mul(r2), b.add_product(r2, a));
    p.times_power(shifted)
}

/// PyTorch's exact GELU, within 7e-7 of it, by the polynomial of `gelu4` in `kernels.rs`.
#[inline(always)]
unsafe fn gelu_of<V: Vector>(x: V) -> V {
    const TOP: f32 = 5.25;
    let size = x.abs();
    let m = size.min(V::splat(TOP));
    let t = pair(m.mul(m), -1.0, 2.0 / (TOP * TOP));
    let t2 = t.mul(t);
    let t4 = t2.mul(t2);
    let a = pair(t, 1.346_593_5e-1, -6.712_677e-2);
    let b = pair(t, 4.964_567_7e-2, -3.976_487_7e-2);
    let c = pair(t, 3.203_397_6e-2, -2.502_758_8e-2);
    let d = pair(t, 1.851_775_5e-2, -1.283_442e-2);
    let e = pair(t, 8.496_071e-3, -5.331_781e-3);
    let f = pair(t, 2.747_245e-3, -1.148_600_6e-3);
    let g = pair(t, 7.947_730_5e-4, -6.178_418e-4);
    let low = a.add_product(t2, b).add_product(t4, c.add_product(t2, d));
    let high = e
        .add_product(t2, f)
        .add_product(t4, g.add_product(t2, V::splat(1.951_198_4e-4)));
    let p = low.add_product(t4.mul(t4), high);
    x.mul(V::splat(0.5)).add_product(size, m.mul(p))
}

/// 1 + tanh(x), as 2 / (1 + e^-2x).
#[inline(always)]
unsafe fn one_plus_tanh<V: Vector>(x: V) -> V {
    let e = exp(x.mul(V::splat(-2.0)).min(V::splat(88.0)));
    V::splat(2.0).div(V::splat(1.0).add(e))
}

/// 2^x for -126 <= x < 128, within 3e-7 of it. Its reduction is exact, unlike that of `exp`,
/// so softmax takes its scores multiplied by log2(e).
#[inline(always)]
unsafe fn exp2<V: Vector>(x: V) -> V {
    let shifted = x.add(V::splat(SHIFT));
    let r = x.sub(shifted.sub(V::splat(SHIFT)));
    let r2 = r.mul(r);
    let a = pair(r, 9.675_542e-3, 1.327_647_2e-3);
    let b = pair(r, 2.402_212e-1, 5.550_713e-2);
    let c = pair(r, 1.000_000_1, 6.931_469_4e-1);
    let p = c.add_product(r2, b.add_product(r2, a));
    p.times_power(shifted)
}

/// 2^(x - top), where anything below 2^-100 becomes that. Next to the 1 of the largest score
/// that is nothing, and its products with values stay clear of denormals, which x86 is slow at.
#[inline(always)]
unsafe fn power<V: Vector>(x: V, top: V) -> V {
    exp2(x.sub(top).max(V::splat(-100.0)))
}

#[inline(always)]
unsafe fn share<V: Vector, const SAFE: bool>(x: V, top: V) -> V {
    if SAFE { exp2(x) } else { power(x, top) }
}

dispatch! {
    /// Softmax of some of a row's base-2 scores, up to the division: each becomes
    /// 2^(score - top), `top` being the largest so far, which this raises to the largest here
    /// if that is larger. Returns their sum.
    pub fn softmax_part(s: *mut f32, n: usize, top: &mut f32) -> f32 = softmax_part_with;
}

/// Base-2 scores within this of 0 need no largest one: 2^score, a sum of any number of them
/// and its products with values are far from the ends of float32's range, 2^-126 and 2^128.
pub const SAFE_SCORE: f32 = 60.0;

dispatch! {
    /// `softmax_part` for scores within `SAFE_SCORE` of 0: each becomes 2^score. That reads
    /// them once and not twice, and the shares are the same after the division.
    pub fn softmax_safe_part(s: *mut f32, n: usize) -> f32 = softmax_safe_part_with;
}

#[inline(always)]
unsafe fn softmax_safe_part_with<V: Vector>(s: *mut f32, n: usize) -> f32 {
    powers::<V, true>(s, n, V::splat(0.0))
}

dispatch! {
    /// The length of a vector. Times the length of a key, it is the most that their product can
    /// be, by the Cauchy-Schwarz inequality. NaN if a number is.
    pub fn length(x: *const f32, n: usize) -> f32 = length_with;
}

#[inline(always)]
unsafe fn length_with<V: Vector>(x: *const f32, n: usize) -> f32 {
    let mut squares = V::splat(0.0);
    for i in (0..n).step_by(V::LANES) {
        let v = V::load_up_to(x.add(i), V::LANES.min(n - i));
        squares = squares.add_product(v, v);
    }
    squares.sum().sqrt()
}

/// `softmax_part` of a whole row.
pub unsafe fn softmax_row(s: *mut f32, n: usize) -> f32 {
    softmax_part(s, n, &mut { f32::NEG_INFINITY })
}

#[inline(always)]
unsafe fn softmax_part_with<V: Vector>(s: *mut f32, n: usize, largest: &mut f32) -> f32 {
    let blocks = n / (4 * V::LANES) * (4 * V::LANES);
    let full = n / V::LANES * V::LANES;
    let mut tops = [V::splat(*largest); 4];
    for i in (0..blocks).step_by(4 * V::LANES) {
        for j in 0..4 {
            tops[j] = tops[j].max(V::load(s.add(i + j * V::LANES)));
        }
    }
    for i in (blocks..full).step_by(V::LANES) {
        tops[0] = tops[0].max(V::load(s.add(i)));
    }
    if full < n {
        tops[1] = tops[1].max(V::load_part(s.add(full), n - full, tops[1]));
    }
    let top = tops[0].max(tops[1]).max(tops[2].max(tops[3]));
    *largest = top.largest();
    powers::<V, false>(s, n, V::splat(*largest))
}

/// Replaces the scores by their powers of 2, relative to `top` unless they are safe without.
/// Returns their sum.
#[inline(always)]
unsafe fn powers<V: Vector, const SAFE: bool>(s: *mut f32, n: usize, top: V) -> f32 {
    let blocks = n / (4 * V::LANES) * (4 * V::LANES);
    let full = n / V::LANES * V::LANES;
    let mut sums = [V::splat(0.0); 4];
    for i in (0..blocks).step_by(4 * V::LANES) {
        for j in 0..4 {
            let at = s.add(i + j * V::LANES);
            let e = share::<V, SAFE>(V::load(at), top);
            e.store(at);
            sums[j] = sums[j].add(e);
        }
    }
    for i in (blocks..full).step_by(V::LANES) {
        let e = share::<V, SAFE>(V::load(s.add(i)), top);
        e.store(s.add(i));
        sums[0] = sums[0].add(e);
    }
    if full < n {
        let e = share::<V, SAFE>(V::load_part(s.add(full), n - full, top), top);
        e.store_part(s.add(full), n - full);
        sums[1] = sums[1].add(e.first(n - full));
    }
    sums[0].add(sums[1]).add(sums[2].add(sums[3])).sum()
}

dispatch! {
    pub fn gelu(x: *mut f32, n: usize) = gelu_with;
}

#[inline(always)]
unsafe fn gelu_with<V: Vector>(x: *mut f32, n: usize) {
    let full = n / V::LANES * V::LANES;
    for i in (0..full).step_by(V::LANES) {
        gelu_of(V::load(x.add(i))).store(x.add(i));
    }
    if full < n {
        let v = V::load_part(x.add(full), n - full, V::splat(0.0));
        gelu_of(v).store_part(x.add(full), n - full);
    }
}

dispatch! {
    /// x *= 1 + tanh(gate)
    pub fn times_one_plus_tanh(x: *mut f32, gate: *const f32, n: usize) = times_one_plus_tanh_with;
}

#[inline(always)]
unsafe fn times_one_plus_tanh_with<V: Vector>(x: *mut f32, gate: *const f32, n: usize) {
    for i in (0..n).step_by(V::LANES) {
        let lanes = V::LANES.min(n - i);
        let factor = one_plus_tanh(V::load_up_to(gate.add(i), lanes));
        let v = V::load_up_to(x.add(i), lanes).mul(factor);
        v.store_up_to(x.add(i), lanes);
    }
}

dispatch! {
    /// out = silu(gate) * x, where silu(u) = u / (1 + e^-u).
    pub fn silu_times(gate: *const f32, x: *const f32, out: *mut f32, n: usize) = silu_times_with;
}

#[inline(always)]
unsafe fn silu_times_with<V: Vector>(gate: *const f32, x: *const f32, out: *mut f32, n: usize) {
    for i in (0..n).step_by(V::LANES) {
        let lanes = V::LANES.min(n - i);
        let u = V::load_up_to(gate.add(i), lanes);
        let x = V::load_up_to(x.add(i), lanes);
        let below = V::splat(1.0).add(exp(V::splat(0.0).sub(u).min(V::splat(88.0))));
        u.mul(x).div(below).store_up_to(out.add(i), lanes);
    }
}

/// The sum of (x - mean) for a power of 1, or its squares for 2. `n` is a multiple of 16.
#[inline(always)]
unsafe fn reduce<V: Vector, const POWER: usize>(x: *const f32, mean: V, n: usize) -> f32 {
    debug_assert!(n.is_multiple_of(16));
    let mut sums = [V::splat(0.0); 4];
    let mut i = 0;
    while i < n {
        for sum in &mut sums {
            if i < n {
                let v = V::load(x.add(i)).sub(mean);
                *sum = if POWER == 1 {
                    sum.add(v)
                } else {
                    sum.add_product(v, v)
                };
                i += V::LANES;
            }
        }
    }
    sums[0].add(sums[1]).add(sums[2].add(sums[3])).sum()
}

dispatch! {
    /// (x - mean) / sqrt(variance + eps) * gain + bias, per row of a multiple of 16.
    pub fn layer_norm(
        x: *const f32,
        gain: *const f32,
        bias: *const f32,
        eps: f32,
        out: *mut f32,
        n: usize,
        d: usize,
    ) = layer_norm_with;
}

#[inline(always)]
unsafe fn layer_norm_with<V: Vector>(
    x: *const f32,
    gain: *const f32,
    bias: *const f32,
    eps: f32,
    out: *mut f32,
    n: usize,
    d: usize,
) {
    for r in 0..n {
        let (x, out) = (x.add(r * d), out.add(r * d));
        let mean = V::splat(reduce::<V, 1>(x, V::splat(0.0), d) / d as f32);
        let var = reduce::<V, 2>(x, mean, d);
        let inv = V::splat(1.0 / (var / d as f32 + eps).sqrt());
        for i in (0..d).step_by(V::LANES) {
            let mut v = V::load(x.add(i)).sub(mean).mul(inv);
            v = v.mul(V::load(gain.add(i)));
            if !bias.is_null() {
                v = v.add(V::load(bias.add(i)));
            }
            v.store(out.add(i));
        }
    }
}

dispatch! {
    /// x / sqrt(mean of x^2 + eps) * scale * gain, per row of a multiple of 16. `out` may be `x`.
    pub fn rms_norm(
        x: *const f32,
        gain: *const f32,
        eps: f32,
        scale: f32,
        out: *mut f32,
        n: usize,
        d: usize,
    ) = rms_norm_with;
}

#[inline(always)]
unsafe fn rms_norm_with<V: Vector>(
    x: *const f32,
    gain: *const f32,
    eps: f32,
    scale: f32,
    out: *mut f32,
    n: usize,
    d: usize,
) {
    for r in 0..n {
        let (x, out) = (x.add(r * d), out.add(r * d));
        let power = reduce::<V, 2>(x, V::splat(0.0), d);
        let inv = V::splat(scale / (power / d as f32 + eps).sqrt());
        for i in (0..d).step_by(V::LANES) {
            let mut v = V::load(x.add(i)).mul(inv);
            if !gain.is_null() {
                v = v.mul(V::load(gain.add(i)));
            }
            v.store(out.add(i));
        }
    }
}

dispatch! {
    /// Rotary position embedding of x [n, heads, channels]: row r turns by the angles of token
    /// `r % tokens`, whose cosines and sines are [tokens, channels / 2]. Channel i pairs with
    /// i + channels / 2.
    pub fn rotate(
        x: *mut f32,
        cos: *const f32,
        sin: *const f32,
        tokens: usize,
        n: usize,
        heads: usize,
        channels: usize,
    ) = rotate_with;
}

#[inline(always)]
unsafe fn rotate_with<V: Vector>(
    x: *mut f32,
    cos: *const f32,
    sin: *const f32,
    tokens: usize,
    n: usize,
    heads: usize,
    channels: usize,
) {
    let half = channels / 2;
    for r in 0..n {
        let (cos, sin) = (cos.add(r % tokens * half), sin.add(r % tokens * half));
        for head in 0..heads {
            let a = x.add((r * heads + head) * channels);
            let b = a.add(half);
            for i in (0..half).step_by(V::LANES) {
                let lanes = V::LANES.min(half - i);
                let u = V::load_up_to(a.add(i), lanes);
                let v = V::load_up_to(b.add(i), lanes);
                let c = V::load_up_to(cos.add(i), lanes);
                let s = V::load_up_to(sin.add(i), lanes);
                u.mul(c).sub_product(v, s).store_up_to(a.add(i), lanes);
                v.mul(c).add_product(u, s).store_up_to(b.add(i), lanes);
            }
        }
    }
}

dispatch! {
    /// Sines and cosines of x [n], within 1e-7 of them.
    pub fn sincos(sines: *mut f32, cosines: *mut f32, x: *const f32, n: usize) = sincos_with;
}

/// Up to here, pi / 2 in three parts reduces an angle without loss.
const LARGEST_ANGLE: f32 = 1e5;

/// The polynomials are those of Cephes' `sinf` and `cosf`, like that of `exp`.
#[inline(always)]
unsafe fn sincos_with<V: Vector>(sines: *mut f32, cosines: *mut f32, x: *const f32, n: usize) {
    for i in (0..n).step_by(V::LANES) {
        let lanes = V::LANES.min(n - i);
        let v = V::load_up_to(x.add(i), lanes);
        // Also where one is NaN.
        let in_range = V::splat(LARGEST_ANGLE)
            .if_above(v.abs(), V::splat(1.0), V::splat(0.0))
            .sum();
        if in_range != V::LANES as f32 {
            for i in i..i + lanes {
                (*sines.add(i), *cosines.add(i)) = (*x.add(i)).sin_cos();
            }
            continue;
        }
        let shifted = V::splat(SHIFT).add_product(v, V::splat(FRAC_2_PI));
        let k = shifted.sub(V::splat(SHIFT));
        let r = v.sub_product(k, V::splat(1.570_796_4));
        let r = r.sub_product(k, V::splat(-4.371_139e-8));
        let r = r.sub_product(k, V::splat(-1.715_124_5e-15));
        let s = r.mul(r);
        let p = pair(s, 8.332_161e-3, -1.951_529_6e-4);
        let p = V::splat(-1.666_665_5e-1).add_product(s, p);
        let sin = r.add_product(r.mul(s), p);
        let p = pair(s, -1.388_731_6e-3, 2.443_315_7e-5);
        let p = V::splat(4.166_664_6e-2).add_product(s, p);
        let cos = pair(s, 1.0, -0.5).add_product(s.mul(s), p);
        let (sin, cos) = V::turn(shifted, sin, cos);
        sin.store_up_to(sines.add(i), lanes);
        cos.store_up_to(cosines.add(i), lanes);
    }
}

/// Columns of a packed weight's panel, as `ops::COLUMNS`.
const PANEL: usize = 64;
/// Inputs summed before their sum joins the output's: their part of a panel is 32 KiB, which
/// stays in the L1 cache while all rows read it.
const PANEL_INPUTS: usize = 128;

dispatch! {
    /// out [n, outputs] = x [n, inputs] * weight + bias, for a weight whose panels of 64
    /// columns lie one after another, `panel` floats apart. `outputs` is a multiple of 64.
    pub fn affine_panels(
        x: *const f32,
        weight: *const f32,
        panel: usize,
        bias: *const f32,
        out: Out,
        n: usize,
        inputs: usize,
        outputs: usize,
    ) = affine_panels_with;
}

#[inline(always)]
unsafe fn affine_panels_with<V: Vector>(
    x: *const f32,
    weight: *const f32,
    panel: usize,
    bias: *const f32,
    out: Out,
    n: usize,
    inputs: usize,
    outputs: usize,
) {
    debug_assert!(outputs.is_multiple_of(PANEL));
    // Six rows of a whole panel with AVX-512, or of a quarter with AVX2, fill the registers.
    // Next to 12 rows of half a panel, that loads fewer numbers per product.
    let (tiles, step) = (n.div_ceil(6), out.step);
    // One or two rows need more columns to fill the CPU's pipelines.
    let widest = match n {
        1 => 8,
        2 => 4,
        _ => V::LANES / 4,
    };
    let mut j = 0;
    while j < outputs {
        let across = widest.min((outputs - j) / V::LANES);
        let (bias, out) = (bias.add(j), out.at.add(j));
        // The parts of a panel follow each other in memory, which is where they come from for
        // a few rows.
        for start in (0..inputs).step_by(PANEL_INPUTS) {
            let some = PANEL_INPUTS.min(inputs - start);
            let b = weight.add(j / PANEL * panel + start * PANEL + j % PANEL);
            for t in 0..tiles {
                let (first, end) = (t * n / tiles, (t + 1) * n / tiles);
                let x = x.add(first * inputs + start);
                let out = Out {
                    at: out.add(first * step),
                    step,
                };
                let (at, step) = if start == 0 {
                    (bias, 0)
                } else {
                    (out.at.cast_const(), step)
                };
                let before = In { at, step };
                macro_rules! pick {
                    ($($r:literal $w:literal)*) => {
                        match (end - first, across) {
                            $(($r, $w) => {
                                panel_tile::<V, $r, $w>(x, inputs, b, panel, before, out, some)
                            })*
                            _ => unreachable!(),
                        }
                    };
                }
                pick!(1 8 1 4 2 4 3 2 4 2 5 2 6 2 3 4 4 4 5 4 6 4);
            }
        }
        j += across * V::LANES;
    }
}

/// R rows by W vectors, which may reach into the next panel.
#[inline(always)]
unsafe fn panel_tile<V: Vector, const R: usize, const W: usize>(
    x: *const f32,
    x_step: usize,
    b: *const f32,
    panel: usize,
    before: In,
    out: Out,
    inputs: usize,
) {
    let mut sums = [[V::splat(0.0); W]; R];
    for i in 0..inputs {
        let mut from = [V::splat(0.0); W];
        for w in 0..W {
            let at = w * V::LANES;
            from[w] = V::load(b.add(i * PANEL + at / PANEL * panel + at % PANEL));
        }
        for r in 0..R {
            let x = V::splat(*x.add(r * x_step + i));
            for w in 0..W {
                sums[r][w] = sums[r][w].add_product(x, from[w]);
            }
        }
    }
    // As in `blas.rs`, the copy lets the sums stay in registers above.
    let sums = std::hint::black_box(sums);
    for r in 0..R {
        for w in 0..W {
            let y = V::load(before.at.add(r * before.step + w * V::LANES));
            y.add(sums[r][w])
                .store(out.at.add(r * out.step + w * V::LANES));
        }
    }
}

/// `out`'s row j is x's column j, for x [n, m].
#[target_feature(enable = "avx2")]
pub unsafe fn transpose(x: In, out: Out, n: usize, m: usize) {
    let (n8, m8) = (n / 8 * 8, m / 8 * 8);
    // Along the rows of `out`, which are far apart and rarely in the cache.
    for j in (0..m8).step_by(8) {
        for i in (0..n8).step_by(8) {
            let mut v = [_mm256_setzero_ps(); 8];
            for r in 0..8 {
                v[r] = _mm256_loadu_ps(x.at.add((i + r) * x.step + j));
            }
            // Pairs of rows, then fours, then halves.
            let mut w = v;
            for r in (0..8).step_by(2) {
                w[r] = _mm256_unpacklo_ps(v[r], v[r + 1]);
                w[r + 1] = _mm256_unpackhi_ps(v[r], v[r + 1]);
            }
            for r in [0, 4] {
                v[r] = _mm256_shuffle_ps::<0x44>(w[r], w[r + 2]);
                v[r + 1] = _mm256_shuffle_ps::<0xEE>(w[r], w[r + 2]);
                v[r + 2] = _mm256_shuffle_ps::<0x44>(w[r + 1], w[r + 3]);
                v[r + 3] = _mm256_shuffle_ps::<0xEE>(w[r + 1], w[r + 3]);
            }
            for r in 0..4 {
                let (low, high) = (
                    _mm256_permute2f128_ps::<0x20>(v[r], v[r + 4]),
                    _mm256_permute2f128_ps::<0x31>(v[r], v[r + 4]),
                );
                _mm256_storeu_ps(out.at.add((j + r) * out.step + i), low);
                _mm256_storeu_ps(out.at.add((j + r + 4) * out.step + i), high);
            }
        }
    }
    transpose_slowly(x, out, 0..n8, m8..m);
    transpose_slowly(x, out, n8..n, 0..m);
}

#[inline(always)]
unsafe fn transpose_slowly(
    x: In,
    out: Out,
    rows: std::ops::Range<usize>,
    columns: std::ops::Range<usize>,
) {
    for i in rows {
        for j in columns.clone() {
            *out.at.add(j * out.step + i) = *x.at.add(i * x.step + j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::tests::{assert_close, noise};

    dispatch! { pub fn exp_all(x: *mut f32, n: usize) = exp_with; }
    dispatch! { pub fn exp2_all(x: *mut f32, n: usize) = exp2_with; }

    macro_rules! over_all {
        ($($name:ident $of:ident)*) => {$(
            #[inline(always)]
            unsafe fn $name<V: Vector>(x: *mut f32, n: usize) {
                for i in (0..n).step_by(V::LANES) {
                    $of(V::load(x.add(i))).store(x.add(i));
                }
            }
        )*};
    }
    over_all!(exp_with exp exp2_with exp2);

    fn grid(from: f32, to: f32) -> Vec<f32> {
        let n = 1 << 20;
        (0..n)
            .map(|i| from + (to - from) * (i as f32 / (n - 1) as f32))
            .collect()
    }

    fn worst(x: &[f32], got: &[f32], error: impl Fn(f64, f64) -> f64) -> f64 {
        let errors = x.iter().zip(got).map(|(&x, &y)| error(x as f64, y as f64));
        // Unlike `f64::max`, this keeps a NaN.
        errors.fold(0.0, |a, b| if b <= a { a } else { b })
    }

    #[test]
    fn exponentials_are_exact_to_float32() {
        let x = grid(-86.9, 88.0);
        let mut y = x.clone();
        unsafe { exp_all(y.as_mut_ptr(), y.len()) };
        assert!(worst(&x, &y, |x, y| (y / x.exp() - 1.0).abs()) < 2e-7);
        let x = grid(-126.0, 127.0);
        let mut y = x.clone();
        unsafe { exp2_all(y.as_mut_ptr(), y.len()) };
        assert!(worst(&x, &y, |x, y| (y / x.exp2() - 1.0).abs()) < 3e-7);
    }

    unsafe extern "C" {
        safe fn erfc(x: f64) -> f64;
    }

    #[test]
    fn gelu_is_exact_to_float32() {
        let x = grid(-10.0, 10.0);
        let mut y = x.clone();
        unsafe { gelu(y.as_mut_ptr(), y.len()) };
        let exact = |x: f64| x * erfc(-x * std::f64::consts::FRAC_1_SQRT_2) / 2.0;
        let error = worst(&x, &y, |x, y| (y - exact(x)).abs());
        assert!(error < 7e-7, "{error}");
        let mut y = [0.0, 1e4, 1e30, -1e4, -1e30, f32::NAN];
        unsafe { gelu(y.as_mut_ptr(), 6) };
        assert!(y[0] == 0.0 && y[5].is_nan());
        for (y, size) in y[1..5].iter().zip([1e4, 1e30, 1e4, 1e30]) {
            let share = y / size;
            assert!(share.abs() < 2e-7 || (share - 1.0).abs() < 2e-7, "{y}");
        }
    }

    #[test]
    fn sines_and_cosines_are_exact_to_float32() {
        for size in [1.0, 100.0, 9e4, 1e7] {
            let x = grid(-size, size);
            let (mut s, mut c) = (x.clone(), x.clone());
            unsafe { sincos(s.as_mut_ptr(), c.as_mut_ptr(), x.as_ptr(), x.len()) };
            let error = worst(&x, &s, |x, y| (y - x.sin()).abs());
            assert!(error < 1e-7, "{size}: {error}");
            let error = worst(&x, &c, |x, y| (y - x.cos()).abs());
            assert!(error < 1e-7, "{size}: {error}");
        }
        let x = [f32::NAN, 1.0, f32::INFINITY];
        let (mut s, mut c) = (x, x);
        unsafe { sincos(s.as_mut_ptr(), c.as_mut_ptr(), x.as_ptr(), 3) };
        assert!(s[0].is_nan() && s[1] == 1f32.sin() && s[2].is_nan() && c[2].is_nan());
    }

    /// `f` on the first n of a few more numbers, whose others must stay as they are.
    fn check(what: &str, n: usize, f: impl Fn(&mut [f32]), exact: impl Fn(usize) -> f64) {
        let mut out = noise(9, n + 20);
        f(&mut out);
        let mut expected = noise(9, n + 20);
        for (i, x) in expected[..n].iter_mut().enumerate() {
            *x = exact(i) as f32;
        }
        assert_close(&out, &expected, 1e-6, &format!("{what} of {n}"));
    }

    #[test]
    fn loops_of_any_length_stay_within_it() {
        for n in 1..70 {
            let (a, b) = (noise(1, n), noise(2, n));
            let (x, y) = (|i: usize| 9.0 * a[i] as f64, |i: usize| b[i] as f64);
            let wide: Vec<f32> = a.iter().map(|x| 9.0 * x).collect();
            let start = |out: &mut [f32]| {
                out[..n].copy_from_slice(&b);
                out.as_mut_ptr()
            };
            check(
                "silu",
                n,
                |out| unsafe { silu_times(wide.as_ptr(), b.as_ptr(), out.as_mut_ptr(), n) },
                |i| x(i) / (1.0 + (-x(i)).exp()) * y(i),
            );
            check(
                "tanh",
                n,
                |out| unsafe { times_one_plus_tanh(start(out), wide.as_ptr(), n) },
                |i| y(i) * (1.0 + x(i).tanh()),
            );
            check(
                "gelu",
                n,
                |out| unsafe { gelu(start(out), n) },
                |i| y(i) * erfc(-y(i) * std::f64::consts::FRAC_1_SQRT_2) / 2.0,
            );
            let top = b.iter().fold(f64::MIN, |a, &x| a.max(x as f64));
            let sum: f64 = (0..n).map(|i| (y(i) - top).exp2()).sum();
            check(
                "softmax",
                n,
                |out| unsafe {
                    let got = softmax_row(start(out), n) as f64;
                    assert!((got / sum - 1.0).abs() < 1e-6, "{got} and not {sum}");
                },
                |i| (y(i) - top).exp2(),
            );
        }
    }

    #[test]
    fn softmax_of_far_scores() {
        // Below 2^-100 of the largest, a weight is that small and not 0 or denormal.
        let mut s = [-1e9, 300.0, 299.0, 100.0, f32::NEG_INFINITY];
        let sum = unsafe { softmax_row(s.as_mut_ptr(), 5) };
        let least = 2f32.powi(-100);
        assert_close(&s, &[least, 1.0, 0.5, least, least], 1e-6, "weights");
        assert!((sum - 1.5).abs() < 1e-6 && s[0] >= f32::MIN_POSITIVE);
    }

    #[test]
    fn norms_and_rotation_are_exact() {
        for d in [16, 32, 48, 112, 128, 512] {
            let (x, gain, bias) = (noise(1, 3 * d), noise(2, d), noise(3, d));
            let at = |i: usize| x[i] as f64;
            let mean = |r: usize| (0..d).map(|i| at(r * d + i)).sum::<f64>() / d as f64;
            let squares = |r: usize, mean: f64| {
                (0..d).map(|i| (at(r * d + i) - mean).powi(2)).sum::<f64>() / d as f64
            };
            for null in [false, true] {
                let bias_at = if null {
                    std::ptr::null()
                } else {
                    bias.as_ptr()
                };
                check(
                    "LayerNorm",
                    3 * d,
                    |out| unsafe {
                        layer_norm(
                            x.as_ptr(),
                            gain.as_ptr(),
                            bias_at,
                            1e-5,
                            out.as_mut_ptr(),
                            3,
                            d,
                        )
                    },
                    |i| {
                        let mean = mean(i / d);
                        let v = (at(i) - mean) / (squares(i / d, mean) + 1e-5).sqrt();
                        let bias = if null { 0.0 } else { bias[i % d] as f64 };
                        v * gain[i % d] as f64 + bias
                    },
                );
                let gain_at = if null {
                    std::ptr::null()
                } else {
                    gain.as_ptr()
                };
                check(
                    "RMSNorm",
                    3 * d,
                    |out| unsafe {
                        rms_norm(x.as_ptr(), gain_at, 1e-6, 0.7, out.as_mut_ptr(), 3, d)
                    },
                    |i| {
                        let gain = if null { 1.0 } else { gain[i % d] as f64 };
                        at(i) / (squares(i / d, 0.0) + 1e-6).sqrt() * 0.7 * gain
                    },
                );
            }
        }
        // 5 rows of 2 heads with 3 tokens.
        for channels in [8, 16, 24, 32, 64] {
            let (half, d) = (channels / 2, 2 * channels);
            let (x, cos, sin) = (noise(1, 5 * d), noise(2, 3 * half), noise(3, 3 * half));
            check(
                "rotation",
                5 * d,
                |out| unsafe {
                    out[..5 * d].copy_from_slice(&x);
                    rotate(
                        out.as_mut_ptr(),
                        cos.as_ptr(),
                        sin.as_ptr(),
                        3,
                        5,
                        2,
                        channels,
                    )
                },
                |i| {
                    let angle = i / d % 3 * half + i % half;
                    let (c, s) = (cos[angle] as f64, sin[angle] as f64);
                    if i % channels < half {
                        x[i] as f64 * c - x[i + half] as f64 * s
                    } else {
                        x[i] as f64 * c + x[i - half] as f64 * s
                    }
                },
            );
        }
    }

    #[test]
    fn transposes_of_any_size() {
        for (n, m) in [(1, 1), (8, 8), (7, 16), (16, 9), (33, 32), (32, 71)] {
            let (step, to) = (m + 3, n + 2);
            let x = noise(1, n * step);
            let mut out = vec![5.0; m * to];
            let from = In {
                at: x.as_ptr(),
                step,
            };
            let into = Out {
                at: out.as_mut_ptr(),
                step: to,
            };
            unsafe { transpose(from, into, n, m) };
            for (i, &got) in out.iter().enumerate() {
                let (j, r) = (i / to, i % to);
                assert_eq!(got, if r < n { x[r * step + j] } else { 5.0 });
            }
        }
    }
}
