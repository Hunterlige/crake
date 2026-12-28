//! The vector loops that BLAS does not have, for any 64-bit ARM CPU.

use std::arch::aarch64::*;

/// The sum of f(0), f(4), ... up to `n`, a multiple of 16.
#[inline(always)]
pub unsafe fn reduce(n: usize, f: impl Fn(usize) -> float32x4_t) -> f32 {
    let mut sums = [vdupq_n_f32(0.0); 4];
    for i in (0..n).step_by(16) {
        for j in 0..4 {
            sums[j] = vaddq_f32(sums[j], f(i + 4 * j));
        }
    }
    vaddvq_f32(vaddq_f32(
        vaddq_f32(sums[0], sums[1]),
        vaddq_f32(sums[2], sums[3]),
    ))
}

/// e^x for x <= 88, within 2e-7 of it; below -87 it is about 1e-38. The
/// polynomial is that of Cephes' `expf` by Stephen L. Moshier; see THIRD_PARTY_NOTICES.md.
#[inline(always)]
pub unsafe fn exp4(x: float32x4_t) -> float32x4_t {
    let x = vmaxq_f32(x, vdupq_n_f32(-87.0));
    // Adding 1.5 * 2^23 leaves the nearest integer in the low bits.
    let shift = vdupq_n_f32(12582912.0);
    let shifted = vfmaq_n_f32(shift, x, std::f32::consts::LOG2_E);
    let k = vsubq_f32(shifted, shift);
    let r = vfmsq_n_f32(x, k, 0.693_359_4);
    let r = vfmsq_n_f32(r, k, -2.121_944_4e-4);
    let r2 = vmulq_f32(r, r);
    // Estrin's scheme: fewer dependent steps than Horner's.
    let a = vfmaq_n_f32(vdupq_n_f32(1.398_199_9e-3), r, 1.987_569_1e-4);
    let b = vfmaq_n_f32(vdupq_n_f32(4.166_579_6e-2), r, 8.333_452e-3);
    let c = vfmaq_n_f32(vdupq_n_f32(0.5), r, 1.666_666_5e-1);
    let d = vaddq_f32(r, vdupq_n_f32(1.0));
    let p = vfmaq_f32(vfmaq_f32(d, r2, c), vmulq_f32(r2, r2), vfmaq_f32(b, r2, a));
    let exponent = vshlq_n_s32::<23>(vreinterpretq_s32_f32(shifted));
    vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), exponent))
}

/// PyTorch's exact GELU, x (1 + erf(x / sqrt(2))) / 2, within 8e-7 of it: x / 2 + |x| m p(m^2),
/// where m is |x| up to 5.25. From there on erf is 1 to float32. The polynomial is a minimax
/// fit made for Crake, in t = 2 m^2 / 5.25^2 - 1, which keeps its terms small.
#[inline(always)]
pub unsafe fn gelu4(x: float32x4_t) -> float32x4_t {
    const TOP: f32 = 5.25;
    const P: [f32; 15] = [
        1.346_593_5e-1,
        -6.712_677e-2,
        4.964_567_7e-2,
        -3.976_487_7e-2,
        3.203_397_6e-2,
        -2.502_758_8e-2,
        1.851_775_5e-2,
        -1.283_442e-2,
        8.496_071e-3,
        -5.331_781e-3,
        2.747_245e-3,
        -1.148_600_6e-3,
        7.947_730_5e-4,
        -6.178_418e-4,
        1.951_198_4e-4,
    ];
    let size = vabsq_f32(x);
    let m = vminq_f32(size, vdupq_n_f32(TOP));
    let t = vfmaq_n_f32(vdupq_n_f32(-1.0), vmulq_f32(m, m), 2.0 / (TOP * TOP));
    let t2 = vmulq_f32(t, t);
    let t4 = vmulq_f32(t2, t2);
    // Estrin's scheme, as in `exp4`.
    let pair = |i: usize| vfmaq_n_f32(vdupq_n_f32(P[i]), t, P[i + 1]);
    let four = |i: usize| vfmaq_f32(pair(i), t2, pair(i + 2));
    let low = vfmaq_f32(four(0), t4, four(4));
    let high = vfmaq_f32(four(8), t4, vfmaq_n_f32(pair(12), t2, P[14]));
    let p = vfmaq_f32(low, vmulq_f32(t4, t4), high);
    vfmaq_f32(vmulq_n_f32(x, 0.5), size, vmulq_f32(m, p))
}

/// 1 + tanh(x), as 2 / (1 + e^-2x).
#[inline(always)]
pub unsafe fn one_plus_tanh4(x: float32x4_t) -> float32x4_t {
    let e = exp4(vminq_f32(vmulq_n_f32(x, -2.0), vdupq_n_f32(88.0)));
    vdivq_f32(vdupq_n_f32(2.0), vaddq_f32(vdupq_n_f32(1.0), e))
}

/// 2^x for -126 <= x < 128, within 3e-7 of it. Faster than `exp4`, and its reduction is
/// exact, so softmax takes its scores multiplied by log2(e).
#[inline(always)]
unsafe fn exp2_4(x: float32x4_t) -> float32x4_t {
    let shift = vdupq_n_f32(12582912.0);
    let shifted = vaddq_f32(x, shift);
    let r = vsubq_f32(x, vsubq_f32(shifted, shift));
    let r2 = vmulq_f32(r, r);
    let a = vfmaq_n_f32(vdupq_n_f32(9.675_542e-3), r, 1.327_647_2e-3);
    let b = vfmaq_n_f32(vdupq_n_f32(2.402_212e-1), r, 5.550_713e-2);
    let c = vfmaq_n_f32(vdupq_n_f32(1.000_000_1), r, 6.931_469_4e-1);
    let p = vfmaq_f32(c, r2, vfmaq_f32(b, r2, a));
    let exponent = vshlq_n_s32::<23>(vreinterpretq_s32_f32(shifted));
    vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), exponent))
}

/// 2^(x - top), where anything below 2^-126 becomes that.
#[inline(always)]
unsafe fn power(x: float32x4_t, top: float32x4_t) -> float32x4_t {
    exp2_4(vmaxq_f32(vsubq_f32(x, top), vdupq_n_f32(-126.0)))
}

/// Softmax of one row of base-2 scores, up to the division: each becomes 2^(score - the
/// largest). Returns their sum.
pub unsafe fn softmax_row(s: *mut f32, n: usize) -> f32 {
    let (blocks, fours) = (n / 16 * 16, n / 4 * 4);
    let mut tops = [vdupq_n_f32(f32::NEG_INFINITY); 4];
    for i in (0..blocks).step_by(16) {
        for j in 0..4 {
            tops[j] = vmaxq_f32(tops[j], vld1q_f32(s.add(i + 4 * j)));
        }
    }
    let mut top = tops
        .into_iter()
        .map(|t| vmaxvq_f32(t))
        .fold(f32::NEG_INFINITY, f32::max);
    for i in blocks..n {
        top = top.max(*s.add(i));
    }
    let top = vdupq_n_f32(top);
    let mut sums = [vdupq_n_f32(0.0); 4];
    for i in (0..blocks).step_by(16) {
        for j in 0..4 {
            let p = s.add(i + 4 * j);
            let e = power(vld1q_f32(p), top);
            vst1q_f32(p, e);
            sums[j] = vaddq_f32(sums[j], e);
        }
    }
    for i in (blocks..fours).step_by(4) {
        let e = power(vld1q_f32(s.add(i)), top);
        vst1q_f32(s.add(i), e);
        sums[0] = vaddq_f32(sums[0], e);
    }
    let mut sum = sums.into_iter().map(|t| vaddvq_f32(t)).sum();
    for i in fours..n {
        let e = vgetq_lane_f32::<0>(power(vdupq_n_f32(*s.add(i)), top));
        *s.add(i) = e;
        sum += e;
    }
    sum
}

/// Keys summed one after another before their sum joins the others', which keeps rounding
/// from growing with the context.
const SUMMED: usize = 256;

/// The same for the first `rows` of 16 rows at once, laid out as a panel [n, 16]. Returns
/// their sums, and 1 for each four that has none of them.
pub unsafe fn softmax_panel(p: *mut f32, n: usize, rows: usize) -> [f32; 16] {
    softmax_fours::<false>(p, n, rows)
}

/// Base-2 scores within this of 0 need no largest one: 2^score, a sum of any number of them
/// and its products with values are far from the ends of float32's range, 2^-126 and 2^128.
pub const SAFE_SCORE: f32 = 60.0;

/// `softmax_panel` for scores within `SAFE_SCORE` of 0: each becomes 2^score. That reads them
/// once and not twice, and the shares are the same after the division.
pub unsafe fn softmax_safe_panel(p: *mut f32, n: usize, rows: usize) -> [f32; 16] {
    softmax_fours::<true>(p, n, rows)
}

unsafe fn softmax_fours<const SAFE: bool>(p: *mut f32, n: usize, rows: usize) -> [f32; 16] {
    match rows.div_ceil(4) {
        1 => softmax_of::<1, SAFE>(p, n),
        2 => softmax_of::<2, SAFE>(p, n),
        3 => softmax_of::<3, SAFE>(p, n),
        _ => softmax_of::<4, SAFE>(p, n),
    }
}

#[inline(always)]
unsafe fn softmax_of<const F: usize, const SAFE: bool>(p: *mut f32, n: usize) -> [f32; 16] {
    let mut tops = [vdupq_n_f32(f32::NEG_INFINITY); F];
    if !SAFE {
        for i in 0..n {
            for j in 0..F {
                tops[j] = vmaxq_f32(tops[j], vld1q_f32(p.add(16 * i + 4 * j)));
            }
        }
    }
    let mut sums = [vdupq_n_f32(0.0); F];
    for start in (0..n).step_by(SUMMED) {
        let mut part = [vdupq_n_f32(0.0); F];
        for i in start..n.min(start + SUMMED) {
            for j in 0..F {
                let at = p.add(16 * i + 4 * j);
                let x = vld1q_f32(at);
                let e = if SAFE { exp2_4(x) } else { power(x, tops[j]) };
                vst1q_f32(at, e);
                part[j] = vaddq_f32(part[j], e);
            }
        }
        for j in 0..F {
            sums[j] = vaddq_f32(sums[j], part[j]);
        }
    }
    let mut out = [1.0; 16];
    for j in 0..F {
        vst1q_f32(out.as_mut_ptr().add(4 * j), sums[j]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn worst(
        from: f32,
        to: f32,
        ours: unsafe fn(float32x4_t) -> float32x4_t,
        exact: fn(f64) -> f64,
    ) -> f64 {
        (0..=1_000_000)
            .map(|i| from + (to - from) * (i as f32 / 1e6))
            .map(|x| {
                (
                    unsafe { vgetq_lane_f32::<0>(ours(vdupq_n_f32(x))) },
                    exact(x as f64),
                )
            })
            .map(|(got, want)| (got as f64 / want - 1.0).abs())
            .fold(0.0, f64::max)
    }

    #[test]
    fn exponentials_are_exact_to_float32() {
        assert!(worst(-86.9, 88.0, |x| unsafe { exp4(x) }, f64::exp) < 2e-7);
        assert!(worst(-126.0, 127.0, |x| unsafe { exp2_4(x) }, f64::exp2) < 3e-7);
    }

    #[test]
    fn gelu_is_exact_to_float32() {
        unsafe extern "C" {
            fn erfc(x: f64) -> f64;
        }
        let gelu = |x| unsafe { vgetq_lane_f32::<0>(gelu4(vdupq_n_f32(x))) };
        let mut worst = (0.0, 0.0);
        // The worst of all floats up to 10 is no multiple of 1e-5.
        let steps = (-1_000_000..=1_000_000).map(|i| i as f32 / 1e5);
        for x in steps.chain([5.133_77]) {
            let exact =
                x as f64 * unsafe { erfc(x as f64 * -std::f64::consts::FRAC_1_SQRT_2) } / 2.0;
            let error = (gelu(x) as f64 - exact).abs();
            if error > worst.0 {
                worst = (error, x);
            }
        }
        assert!(worst.0 < 8e-7, "off by {} at {}", worst.0, worst.1);
        for x in [10.0, 1e4, 1e30] {
            assert!((gelu(x) / x - 1.0).abs() < 2e-7, "gelu({x}) = {}", gelu(x));
            assert!((gelu(-x) / x).abs() < 2e-7, "gelu(-{x}) = {}", gelu(-x));
        }
        assert_eq!(gelu(0.0), 0.0);
        assert!(gelu(f32::NAN).is_nan());
    }

    #[test]
    fn one_plus_tanh_is_exact_to_float32() {
        for x in [-100.0f32, -3.0, -0.2, 0.0, 0.7, 5.0, 100.0] {
            let got = unsafe { vgetq_lane_f32::<0>(one_plus_tanh4(vdupq_n_f32(x))) };
            assert!(
                (got - (1.0 + x.tanh())).abs() < 4e-7,
                "1 + tanh({x}) = {got}"
            );
        }
    }
}
