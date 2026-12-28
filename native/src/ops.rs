//! The steps that networks are made of, on blocks of rows that lie one after another.
//!
//! Weights are [inputs, outputs], the transpose of PyTorch's shape: BLAS then reads them in
//! place for a few rows. A null bias or gain is one the network does not have. Widths are
//! multiples of 4, and those of normalised vectors of 16.

use crate::blas::{In, Matrix, Out, multiply};
#[cfg(target_arch = "aarch64")]
use crate::kernels::*;
#[cfg(target_arch = "x86_64")]
pub use crate::kernels::{
    gelu, layer_norm, rms_norm, rotate, silu_times, softmax_row, times_one_plus_tanh, transpose,
};
#[cfg(target_arch = "aarch64")]
use crate::sme;
use crate::team::{Scratch, Shared, share};
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
use std::f32::consts::LOG2_E;

/// Up to this many rows are faster through a linear layer one at a time.
const ROWS_BY_VECTOR: usize = 4;

#[cfg(target_arch = "aarch64")]
/// (x - mean) / sqrt(variance + eps) * gain + bias, per row.
pub unsafe fn layer_norm(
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
        let mean = vdupq_n_f32(reduce(d, |i| vld1q_f32(x.add(i))) / d as f32);
        let var = reduce(d, |i| {
            let c = vsubq_f32(vld1q_f32(x.add(i)), mean);
            vmulq_f32(c, c)
        });
        let inv = 1.0 / (var / d as f32 + eps).sqrt();
        for i in (0..d).step_by(4) {
            let c = vmulq_n_f32(vsubq_f32(vld1q_f32(x.add(i)), mean), inv);
            let c = vmulq_f32(c, vld1q_f32(gain.add(i)));
            let bias = if bias.is_null() {
                vdupq_n_f32(0.0)
            } else {
                vld1q_f32(bias.add(i))
            };
            vst1q_f32(out.add(i), vaddq_f32(c, bias));
        }
    }
}

#[cfg(target_arch = "aarch64")]
/// x / sqrt(mean of x^2 + eps) * scale * gain, per row. `out` may be `x`.
pub unsafe fn rms_norm(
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
        let power = reduce(d, |i| {
            let v = vld1q_f32(x.add(i));
            vmulq_f32(v, v)
        });
        let inv = scale / (power / d as f32 + eps).sqrt();
        for i in (0..d).step_by(4) {
            let mut v = vmulq_n_f32(vld1q_f32(x.add(i)), inv);
            if !gain.is_null() {
                v = vmulq_f32(v, vld1q_f32(gain.add(i)));
            }
            vst1q_f32(out.add(i), v);
        }
    }
}

/// out = beta * out + x * weight.
pub unsafe fn linear(
    x: *const f32,
    weight: *const f32,
    beta: f32,
    out: *mut f32,
    n: usize,
    inputs: usize,
    outputs: usize,
) {
    multiply(
        1.0,
        dense(x, inputs),
        dense(weight, outputs),
        beta,
        dense(out, outputs),
        (n, inputs, outputs),
        ROWS_BY_VECTOR,
    );
}

pub fn dense<P>(at: P, width: usize) -> Matrix<P> {
    Matrix { at, step: width }
}

pub unsafe fn add(x: *mut f32, y: *const f32, n: usize) {
    for i in 0..n {
        *x.add(i) += *y.add(i);
    }
}

pub unsafe fn sigmoid(x: *mut f32, n: usize) {
    for i in 0..n {
        *x.add(i) = 1.0 / (1.0 + (-*x.add(i)).exp());
    }
}

#[cfg(target_arch = "aarch64")]
/// out = silu(gate) * x, where silu(u) = u / (1 + e^-u).
pub unsafe fn silu_times(gate: *const f32, x: *const f32, out: *mut f32, n: usize) {
    let one = vdupq_n_f32(1.0);
    for i in (0..n).step_by(4) {
        let u = vld1q_f32(gate.add(i));
        let below = vaddq_f32(one, exp4(vminq_f32(vnegq_f32(u), vdupq_n_f32(88.0))));
        let above = vmulq_f32(u, vld1q_f32(x.add(i)));
        vst1q_f32(out.add(i), vdivq_f32(above, below));
    }
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn gelu(x: *mut f32, n: usize) {
    for i in (0..n).step_by(4) {
        vst1q_f32(x.add(i), gelu4(vld1q_f32(x.add(i))));
    }
}

/// x *= 1 + tanh(gate)
#[cfg(target_arch = "aarch64")]
pub unsafe fn times_one_plus_tanh(x: *mut f32, gate: *const f32, n: usize) {
    for i in (0..n).step_by(4) {
        let factor = one_plus_tanh4(vld1q_f32(gate.add(i)));
        vst1q_f32(x.add(i), vmulq_f32(vld1q_f32(x.add(i)), factor));
    }
}

#[cfg(target_arch = "aarch64")]
/// Rotary position embedding of x [n, heads, channels]: row r turns by the angles of token
/// `r % tokens`, whose cosines and sines are [tokens, channels / 2]. Channel i pairs with
/// i + channels / 2.
pub unsafe fn rotate(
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
            for i in (0..half).step_by(4) {
                let (u, v) = (vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
                let (c, s) = (vld1q_f32(cos.add(i)), vld1q_f32(sin.add(i)));
                vst1q_f32(a.add(i), vfmsq_f32(vmulq_f32(u, c), v, s));
                vst1q_f32(b.add(i), vfmaq_f32(vmulq_f32(v, c), u, s));
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
/// `out`'s row j is x's column j, for x [n, m].
pub unsafe fn transpose(x: In, out: Out, n: usize, m: usize) {
    let (from, to) = (
        |r: usize, c: usize| x.at.add(r * x.step + c),
        |r: usize, c: usize| out.at.add(r * out.step + c),
    );
    let (n4, m4) = (n / 4 * 4, m / 4 * 4);
    for i in (0..n4).step_by(4) {
        for j in (0..m4).step_by(4) {
            let row = |r: usize| vreinterpretq_f64_f32(vld1q_f32(from(i + r, j)));
            let (a, b, c, d) = (row(0), row(1), row(2), row(3));
            // Pairs of floats first, as one f64, and then the floats of each pair.
            let (ac, bd) = (vtrn1q_f64(a, c), vtrn1q_f64(b, d));
            let (ac2, bd2) = (vtrn2q_f64(a, c), vtrn2q_f64(b, d));
            let [ac, bd, ac2, bd2] = [ac, bd, ac2, bd2].map(|v| vreinterpretq_f32_f64(v));
            vst1q_f32(to(j, i), vtrn1q_f32(ac, bd));
            vst1q_f32(to(j + 1, i), vtrn2q_f32(ac, bd));
            vst1q_f32(to(j + 2, i), vtrn1q_f32(ac2, bd2));
            vst1q_f32(to(j + 3, i), vtrn2q_f32(ac2, bd2));
        }
        for j in m4..m {
            for r in i..i + 4 {
                *to(j, r) = *from(r, j);
            }
        }
    }
    for i in n4..n {
        for j in 0..m {
            *to(j, i) = *from(i, j);
        }
    }
}

/// Splits rows of `x`, [stored heads, channels] each and `step` floats apart, by head, into
/// the layout `Context` describes. The first is the context's row `first`.
pub unsafe fn store_keys(
    x: *const f32,
    step: usize,
    to: *mut f32,
    first: usize,
    n: usize,
    c: Sizes,
) {
    for head in 0..c.stored_heads {
        let x = Matrix {
            at: x.add(head * c.channels),
            step,
        };
        let to = Matrix {
            at: to.add(head * c.channels * c.rows + first),
            step: c.rows,
        };
        transpose(x, to, n, c.channels);
    }
}

pub unsafe fn store_values(
    x: *const f32,
    step: usize,
    to: *mut f32,
    first: usize,
    n: usize,
    c: Sizes,
) {
    for head in 0..c.stored_heads {
        for r in 0..n {
            std::ptr::copy_nonoverlapping(
                x.add(r * step + head * c.channels),
                to.add((head * c.rows + first + r) * c.channels),
                c.channels,
            );
        }
    }
}

#[derive(Clone, Copy)]
pub struct Sizes {
    pub heads: usize,
    /// Heads of the keys and values, each read by as many consecutive heads of the queries.
    pub stored_heads: usize,
    /// Per head.
    pub channels: usize,
    /// Rows to attend to.
    pub rows: usize,
    /// No key of a head is longer than this. Infinite where nothing says so.
    pub key_length: f32,
}

/// What a context keeps of one layer.
#[derive(Clone, Copy)]
pub struct Context {
    /// [stored heads, channels, rows], which both kinds of product below read without repacking.
    pub keys: *const f32,
    /// [stored heads, rows, channels]
    pub values: *const f32,
    pub sizes: Sizes,
}

#[cfg(target_arch = "aarch64")]
/// From this many query rows on, the SME kernels are faster than BLAS.
const SME_ROWS: usize = 2;
#[cfg(target_arch = "aarch64")]
/// Panels scored before their softmax. Each switch to the matrix unit and back costs time,
/// but the scores should stay within the L2 cache.
const PANELS: usize = 4;

/// Query rows that attention reads the keys for at once. Blocks of rows are a multiple of it.
#[cfg(target_arch = "aarch64")]
pub const TOGETHER: usize = sme::ROWS;
/// Fills one tile of a product with AVX-512, and two with AVX2.
#[cfg(target_arch = "x86_64")]
pub const TOGETHER: usize = 12;

/// The most query rows that `attend` takes at once.
pub const MAX_ROWS: usize = 128usize.next_multiple_of(TOGETHER);

/// Scores that stay within the L2 cache between their product, softmax and use: 1 MiB, the
/// least that server CPUs with AVX-512 have. Not measured yet.
#[cfg(target_arch = "x86_64")]
const SCORES: usize = 1 << 18;

/// How many of `n` query rows go together, to keep the scores of `rows` keys within that.
#[cfg(target_arch = "x86_64")]
fn rows_in_cache(n: usize, rows: usize) -> usize {
    let blocks = SCORES / (rows * TOGETHER).max(1);
    n.min(blocks.max(1) * TOGETHER)
}

/// Pairs of a query and a key, over all heads, from which `attend` takes more than one thread:
/// one row that reads 1,000 others through 8 heads. It was no slower in any case measured.
const PAIRS_TO_SHARE: usize = 1 << 13;

/// Floats that `attend` takes of its scratch.
#[cfg(target_arch = "x86_64")]
pub fn attend_scratch(n: usize, c: Sizes) -> usize {
    rows_in_cache(n, c.rows) * c.rows
}

/// Floats that `attend` takes of its scratch.
#[cfg(target_arch = "aarch64")]
pub fn attend_scratch(n: usize, c: Sizes) -> usize {
    let panels = PANELS * sme::ROWS * (c.rows.next_multiple_of(sme::KEYS) + 2 * c.channels);
    panels.max(n * c.rows)
}

/// softmax(q k * scale) v, times `gate` [n, heads] if it is not null, for up to `MAX_ROWS`
/// rows. Those of `q` and `out`, [heads, channels] each, start `step` floats apart.
///
/// Rows that have a thread of their own do better than heads that do, so `threads` is more
/// than 1 only where there are too few rows.
pub unsafe fn attend(
    q: *const f32,
    context: Context,
    scale: f32,
    gate: *const f32,
    out: *mut f32,
    step: usize,
    n: usize,
    threads: usize,
    scratch: Scratch,
) {
    assert!(n <= MAX_ROWS);
    let c = context.sizes;
    #[cfg(target_arch = "x86_64")]
    let run = attend_in_cache;
    #[cfg(target_arch = "aarch64")]
    let run = if n >= SME_ROWS && matches!(c.channels, 16 | 32 | 64) && sme::available() {
        attend_by_panel
    } else {
        attend_by_row
    };
    let shared = Shared::new((q, context, gate, out));
    let one_head = |head: usize, scratch: Scratch| {
        let (q, context, gate, out) = shared.get();
        let at = head * c.channels;
        let stored = head * c.stored_heads / c.heads * c.channels * c.rows;
        let one = Head {
            q: Matrix {
                at: q.add(at),
                step,
            },
            keys: context.keys.add(stored),
            values: context.values.add(stored),
            out: Matrix {
                at: out.add(at),
                step,
            },
            channels: c.channels,
            m: c.rows,
            key_length: c.key_length,
        };
        let factor = |r: usize| {
            if gate.is_null() {
                1.0
            } else {
                *gate.add(r * c.heads + head)
            }
        };
        run(&one, scale * LOG2_E, &factor, n, scratch);
    };
    if threads > 1 && n * c.rows * c.heads >= PAIRS_TO_SHARE {
        share(threads, c.heads, attend_scratch(n, c), one_head);
    } else {
        (0..c.heads).for_each(|head| one_head(head, scratch));
    }
}

struct Head {
    q: In,
    keys: *const f32,
    values: *const f32,
    out: Out,
    channels: usize,
    m: usize,
    #[cfg_attr(target_arch = "x86_64", expect(dead_code))] // Its softmax reads twice so far.
    key_length: f32,
}

#[cfg(target_arch = "aarch64")]
/// The length of the longest of 16 queries, laid out as [channels, 16]. Times the length of a
/// key, it is the most that their product can be, by the Cauchy-Schwarz inequality.
unsafe fn longest(queries: *const f32, channels: usize) -> f32 {
    let mut squares = [vdupq_n_f32(0.0); 4];
    for channel in 0..channels {
        for j in 0..4 {
            let x = vld1q_f32(queries.add(16 * channel + 4 * j));
            squares[j] = vfmaq_f32(squares[j], x, x);
        }
    }
    let [a, b, c, d] = squares;
    // Unlike `f32::max`, these keep a NaN.
    vmaxvq_f32(vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d))).sqrt()
}

unsafe fn attend_by_row(
    h: &Head,
    scale: f32,
    factor: &dyn Fn(usize) -> f32,
    n: usize,
    mut scratch: Scratch,
) {
    let (m, c) = (h.m, h.channels);
    let scores = scratch.take(n * m);
    let keys = dense(h.keys, m);
    multiply(scale, h.q, keys, 0.0, dense(scores, m), (n, c, m), 1);
    let mut factors = [0.0; MAX_ROWS];
    for r in 0..n {
        factors[r] = factor(r) / softmax_row(scores.add(r * m), m);
    }
    let (scores, values) = (dense(scores.cast_const(), m), dense(h.values, c));
    multiply(1.0, scores, values, 0.0, h.out, (n, m, c), 1);
    // The sums divide the few channels here, not every score.
    for r in 0..n {
        for i in 0..c {
            *h.out.at.add(r * h.out.step + i) *= factors[r];
        }
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn attend_in_cache(
    h: &Head,
    scale: f32,
    factor: &dyn Fn(usize) -> f32,
    n: usize,
    scratch: Scratch,
) {
    let few = rows_in_cache(n, h.m).max(1);
    for first in (0..n).step_by(few) {
        let part = Head {
            q: Matrix {
                at: h.q.at.add(first * h.q.step),
                ..h.q
            },
            out: Matrix {
                at: h.out.at.add(first * h.out.step),
                ..h.out
            },
            ..*h
        };
        let n = few.min(n - first);
        attend_by_row(&part, scale, &|r| factor(first + r), n, scratch);
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn attend_by_panel(
    h: &Head,
    scale: f32,
    factor: &dyn Fn(usize) -> f32,
    n: usize,
    mut scratch: Scratch,
) {
    use sme::ROWS;
    let (m, c) = (h.m, h.channels);
    let panel = ROWS * m.next_multiple_of(sme::KEYS);
    let scores = scratch.take(PANELS * panel);
    let packed = scratch.take(PANELS * ROWS * c);
    let read = scratch.take(PANELS * ROWS * c);
    for first in (0..n).step_by(PANELS * ROWS) {
        let rows = (n - first).min(PANELS * ROWS);
        let panels = rows.div_ceil(ROWS);
        if !rows.is_multiple_of(ROWS) {
            packed.write_bytes(0, panels * ROWS * c);
        }
        for p in 0..panels {
            let q = Matrix {
                at: h.q.at.add((first + p * ROWS) * h.q.step),
                step: h.q.step,
            };
            let to = dense(packed.add(p * ROWS * c), ROWS);
            transpose(q, to, (rows - p * ROWS).min(ROWS), c);
        }
        for i in (0..panels * ROWS * c).step_by(4) {
            let at = packed.add(i);
            vst1q_f32(at, vmulq_n_f32(vld1q_f32(at), scale));
        }
        let mut largest = [f32::INFINITY; PANELS];
        if h.key_length.is_finite() {
            for p in 0..panels {
                largest[p] = longest(packed.add(p * ROWS * c), c) * h.key_length;
            }
        }
        sme::sme_scores(packed, h.keys, m * 4, c, m, scores, panels);
        let mut sums = [[1.0; ROWS]; PANELS];
        for p in 0..panels {
            // Not where the queries are NaN either.
            let softmax = if largest[p] < SAFE_SCORE {
                softmax_safe_panel
            } else {
                softmax_panel
            };
            sums[p] = softmax(scores.add(p * panel), m, rows - p * ROWS);
        }
        // Each reads as many panels as fill the unit's four tiles.
        let read_values = match c {
            64 => sme::sme_values1,
            32 => sme::sme_values2,
            _ => sme::sme_values4,
        };
        for p in (0..panels).step_by(64 / c) {
            let (s, out) = (scores.add(p * panel), read.add(p * ROWS * c));
            read_values(s, panel, h.values, c * 4, m, out, c * 4);
        }
        for r in 0..rows {
            let g = factor(first + r) / sums[r / ROWS][r % ROWS];
            let out = h.out.at.add((first + r) * h.out.step);
            for i in (0..c).step_by(4) {
                vst1q_f32(out.add(i), vmulq_n_f32(vld1q_f32(read.add(r * c + i)), g));
            }
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::team::Shared;

    /// Numbers in -1..1.
    pub fn noise(seed: u64, n: usize) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (s >> 40) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect()
    }

    pub fn assert_close(ours: &[f32], expected: &[f32], within: f32, what: &str) {
        assert_eq!(ours.len(), expected.len());
        for (i, (a, b)) in ours.iter().zip(expected).enumerate() {
            assert!((a - b).abs() <= within, "{what}, {i}: {a} and not {b}");
        }
    }

    fn exact_attention(q: &[f32], k: &[f32], v: &[f32], scale: f32, c: Sizes) -> Vec<f32> {
        let (d, m) = (c.heads * c.channels, c.rows);
        let mut out = vec![0.0; q.len()];
        for (i, out) in out.iter_mut().enumerate() {
            let (r, head, channel) = (i / d, i % d / c.channels, i % c.channels);
            let stored = head * c.stored_heads / c.heads;
            let score = |j: usize| -> f64 {
                (0..c.channels)
                    .map(|x| {
                        let q = q[r * d + head * c.channels + x];
                        q as f64 * k[(stored * c.channels + x) * m + j] as f64
                    })
                    .sum()
            };
            let weights: Vec<f64> = (0..m).map(|j| (score(j) * scale as f64).exp()).collect();
            let value = |j: usize| v[(stored * m + j) * c.channels + channel] as f64;
            let sum: f64 = (0..m).map(|j| weights[j] * value(j)).sum();
            *out = (sum / weights.iter().sum::<f64>()) as f32;
        }
        out
    }

    fn assert_attention(q: &[f32], k: &[f32], sizes: Sizes, within: f32, what: &str) {
        let (d, scale) = (sizes.heads * sizes.channels, 0.7);
        let n = q.len() / d;
        let (v, gate) = (noise(3, k.len()), noise(4, n * sizes.heads));
        let mut out = vec![f32::NAN; n * d];
        let shared = Shared::new(out.as_mut_ptr());
        let context = Shared::new(Context {
            keys: k.as_ptr(),
            values: v.as_ptr(),
            sizes,
        });
        share(1, 1, attend_scratch(n, sizes), |_, scratch| unsafe {
            let (q, gate, out) = (q.as_ptr(), gate.as_ptr(), shared.get());
            attend(q, context.get(), scale, gate, out, d, n, 1 + n % 3, scratch);
        });
        let mut expected = exact_attention(q, k, &v, scale, sizes);
        for (i, x) in expected.iter_mut().enumerate() {
            *x *= gate[i / sizes.channels];
        }
        assert_close(&out, &expected, within, what);
    }

    #[test]
    fn attention_is_exact() {
        for channels in [8, 16, 32, 64] {
            for m in [1, 17, 64, 65, 300] {
                for n in [1, 2, 3, 8, 10, 15, 33, 100] {
                    let d = 2 * channels;
                    let (q, k) = (noise(1, n * d), noise(2, m * d));
                    // No number is above 1, so no key is longer than this.
                    for key_length in [f32::INFINITY, (channels as f32).sqrt()] {
                        let sizes = Sizes {
                            heads: 2,
                            stored_heads: 1 + m % 2,
                            channels,
                            rows: m,
                            key_length,
                        };
                        let what = format!("{channels} {m} {n} {key_length}");
                        assert_attention(&q, &k, sizes, 2e-6, &what);
                    }
                }
            }
        }
    }

    /// Queries that point along a key or against it reach the largest scores that their
    /// lengths allow, on both sides of `SAFE_SCORE` and far beyond float32's exponents.
    #[test]
    fn attention_is_exact_for_the_largest_scores() {
        for channels in [16, 32, 64] {
            for largest in [1.0, 59.9, 60.1, 125.0, 1000.0] {
                let (n, m) = (64, 300);
                let mut k = noise(2, m * channels);
                for j in 0..m {
                    let length = (0..channels).map(|x| k[x * m + j].powi(2)).sum::<f32>();
                    (0..channels).for_each(|x| k[x * m + j] /= length.sqrt());
                }
                // Lengths differ by panel, so some panels take each way.
                let q: Vec<f32> = (0..n * channels)
                    .map(|i| {
                        let (r, x) = (i / channels, i % channels);
                        let sign = if r % 2 == 0 { 1.0 } else { -1.0 };
                        let part = if r / 16 % 2 == 0 { 1.0 } else { 0.1 };
                        sign * part * largest / (0.7 * LOG2_E) * k[x * m + r]
                    })
                    .collect();
                let sizes = Sizes {
                    heads: 1,
                    stored_heads: 1,
                    channels,
                    rows: m,
                    key_length: 1.0,
                };
                // A score of float32 is off by its size times 2^-24 or so.
                let within = 2e-6 + 4e-7 * largest;
                let what = format!("{channels} {largest}");
                assert_attention(&q, &k, sizes, within, &what);
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn the_longest_query_keeps_a_nan() {
        for at in [0, 5, 15] {
            let mut queries = vec![0.0; 16 * 16];
            queries[3 * 16 + at] = 3.0;
            queries[7 * 16 + at] = 4.0;
            assert_eq!(unsafe { longest(queries.as_ptr(), 16) }, 5.0);
            queries[9 * 16 + at] = f32::NAN;
            assert!(unsafe { longest(queries.as_ptr(), 16) }.is_nan());
        }
    }

    #[test]
    fn keys_and_values_are_stored_by_head() {
        let sizes = Sizes {
            heads: 2,
            stored_heads: 2,
            channels: 8,
            rows: 11,
            key_length: f32::INFINITY,
        };
        // Rows 4..11, numbered by row and channel.
        let x: Vec<f32> = (0..7 * 16).map(|i| i as f32).collect();
        let (mut keys, mut values) = (vec![-1.0; 11 * 16], vec![-1.0; 11 * 16]);
        unsafe {
            store_keys(x.as_ptr(), 16, keys.as_mut_ptr(), 4, 7, sizes);
            store_values(x.as_ptr(), 16, values.as_mut_ptr(), 4, 7, sizes);
        }
        for row in 0..11 {
            for channel in 0..16 {
                let expected = if row < 4 {
                    -1.0
                } else {
                    x[(row - 4) * 16 + channel]
                };
                assert_eq!(keys[channel * 11 + row], expected);
                assert_eq!(values[(channel / 8 * 11 + row) * 8 + channel % 8], expected);
            }
        }
    }
}
