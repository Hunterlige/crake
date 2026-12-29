//! The steps that networks are made of, on blocks of rows that lie one after another.
//!
//! Weights are [inputs, outputs], the transpose of PyTorch's shape: BLAS then reads them in
//! place for a few rows. A null bias or gain is one the network does not have. Widths are
//! multiples of 4, and those of normalised vectors of 16.

use crate::blas::{In, Matrix, Out, multiply};
#[cfg(target_arch = "aarch64")]
use crate::kernels::*;
#[cfg(target_arch = "x86_64")]
use crate::kernels::{SAFE_SCORE, length, softmax_part, softmax_safe_part};
#[cfg(target_arch = "x86_64")]
pub use crate::kernels::{
    gelu, layer_norm, rms_norm, rotate, silu_times, times_one_plus_tanh, transpose,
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

/// Floats that `affine` takes of its scratch.
#[cfg(target_arch = "aarch64")]
pub fn affine_scratch(inputs: usize) -> usize {
    inputs.next_multiple_of(sme::COLUMNS) * sme::ROWS
}
#[cfg(target_arch = "x86_64")]
pub fn affine_scratch(_: usize) -> usize {
    0
}

/// A linear layer's weight [inputs, outputs], in panels of so many columns that lie `panel`
/// floats apart. Each panel's rows are `step` floats apart.
#[derive(Clone, Copy)]
pub struct Weight {
    pub at: *const f32,
    step: usize,
    panel: usize,
}

/// Columns of a panel.
pub const COLUMNS: usize = 64;

impl Weight {
    /// `packed` weights have one panel after another, unless `outputs` is no multiple of 64.
    /// Others lie row by row.
    pub fn new(at: *const f32, packed: bool, inputs: usize, outputs: usize) -> Self {
        let (step, panel) = if packed && outputs.is_multiple_of(COLUMNS) {
            (COLUMNS, inputs * COLUMNS)
        } else {
            (outputs, COLUMNS)
        };
        Self { at, step, panel }
    }

    /// From column `first` on, a multiple of 64 if this is packed.
    pub unsafe fn from(self, first: usize) -> Self {
        let within = first % COLUMNS;
        let at = self.at.add(first / COLUMNS * self.panel + within);
        Self { at, ..self }
    }
}

/// Up to this many rows are faster one weight of each panel at a time.
#[cfg(target_arch = "aarch64")]
const FEW_ROWS: usize = 4;

/// out = x * weight + bias
pub unsafe fn affine(
    x: *const f32,
    weight: Weight,
    bias: *const f32,
    out: *mut f32,
    n: usize,
    inputs: usize,
    outputs: usize,
    scratch: Scratch,
) {
    let out = dense(out, outputs);
    affine_part(x, weight, bias, out, n, inputs, outputs, scratch);
}

/// `affine` for some of a layer's outputs, whose rows are further apart.
pub unsafe fn affine_part(
    x: *const f32,
    weight: Weight,
    bias: *const f32,
    out: Out,
    n: usize,
    inputs: usize,
    outputs: usize,
    #[cfg_attr(target_arch = "x86_64", expect(unused))] mut scratch: Scratch,
) {
    #[cfg(target_arch = "aarch64")]
    if n > 0 && inputs.is_multiple_of(16) && sme::available() {
        let few = n <= FEW_ROWS;
        let mut product = sme::Affine {
            x,
            x_step: 4 * inputs,
            weight: weight.at,
            weight_step: 4 * weight.step,
            panel_step: 4 * weight.panel,
            bias,
            inputs,
            out: out.at,
            out_step: 4 * out.step,
            rows: n,
            outputs,
            turned: if few {
                std::ptr::null_mut()
            } else {
                scratch.take(affine_scratch(inputs))
            },
        };
        if few {
            sme::sme_affine_few(&product);
        } else {
            sme::sme_affine(&mut product);
        }
        return;
    }
    // Weights that are not packed have a panel of `COLUMNS`.
    #[cfg(target_arch = "x86_64")]
    if weight.panel != COLUMNS && outputs.is_multiple_of(COLUMNS) {
        let (at, panel) = (weight.at, weight.panel);
        crate::kernels::affine_panels(x, at, panel, bias, out, n, inputs, outputs);
        return;
    }
    for r in 0..n {
        std::ptr::copy_nonoverlapping(bias, out.at.add(r * out.step), outputs);
    }
    // In a layout without panels, all columns go at once.
    let together = if weight.panel == COLUMNS {
        outputs
    } else {
        COLUMNS
    };
    for first in (0..outputs).step_by(together) {
        let some = together.min(outputs - first);
        let part = Matrix {
            at: weight.from(first).at,
            step: weight.step,
        };
        let to = Matrix {
            at: out.at.add(first),
            step: out.step,
        };
        multiply(
            1.0,
            dense(x, inputs),
            part,
            1.0,
            to,
            (n, inputs, some),
            ROWS_BY_VECTOR,
        );
    }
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
/// Up to this many query rows, reading the context in the order it lies in is faster than
/// filling the matrix unit with 16 of them.
const FEW_QUERIES: usize = 4;
#[cfg(target_arch = "aarch64")]
/// Panels scored before their softmax. Each switch to the matrix unit and back costs time,
/// but the scores should stay within the L2 cache.
const PANELS: usize = 4;
#[cfg(target_arch = "aarch64")]
/// Keys scored before their softmax, for the same reason: 1 MiB of scores. 2048 or fewer were
/// slower. A multiple of the 256 that sums are made of, so that it does not change them.
const KEYS: usize = 4096;

/// Query rows that attention reads the keys for at once. Blocks of rows are a multiple of it.
#[cfg(target_arch = "aarch64")]
pub const TOGETHER: usize = sme::ROWS;
/// Fills one tile of a product with AVX-512, and two with AVX2.
#[cfg(target_arch = "x86_64")]
pub const TOGETHER: usize = 12;

/// The most query rows that `attend` takes at once.
pub const MAX_ROWS: usize = 128usize.next_multiple_of(TOGETHER);

/// Scores that stay within the L2 cache between their product, softmax and use: 1 MiB, the
/// least that server CPUs with AVX-512 have. Half of it was no faster on a Xeon with 2 MiB.
#[cfg(target_arch = "x86_64")]
const SCORES: usize = 1 << 18;

/// Keys that `n` query rows score before their softmax, to stay within that. A multiple of the
/// 256 that sums are made of, so that it does not change them.
#[cfg(target_arch = "x86_64")]
fn keys_in_cache(n: usize) -> usize {
    (SCORES / n.max(1) / 256).max(1) * 256
}

/// Pairs of a query and a key, over all heads, from which `attend` takes more than one thread:
/// one row that reads 1,000 others through 8 heads. It was no slower in any case measured.
const PAIRS_TO_SHARE: usize = 1 << 13;

/// Floats that `attend` takes of its scratch.
#[cfg(target_arch = "x86_64")]
pub fn attend_scratch(n: usize, c: Sizes) -> usize {
    // Enough for fewer rows too, which take more keys at once. Then a copy of the queries.
    (n * c.rows).min(SCORES.max(n * 256)) + n * c.channels
}

#[cfg(target_arch = "aarch64")]
/// Whether the SME kernels can run. They are faster than BLAS for any number of rows.
fn by_unit(c: Sizes) -> bool {
    matches!(c.channels, 16 | 32 | 64) && sme::available()
}

/// Floats that `PANELS` panels take, or as many heads as `attend_heads` takes together.
#[cfg(target_arch = "aarch64")]
fn panels_scratch(c: Sizes) -> usize {
    let keys = c.rows.min(KEYS).next_multiple_of(sme::KEYS);
    PANELS * sme::ROWS * (keys + 3 * c.channels)
}

/// Floats that `attend_few` takes for a head.
#[cfg(target_arch = "aarch64")]
fn few_scratch(n: usize, c: Sizes) -> usize {
    let width = n.next_power_of_two();
    width * c.channels + n * c.rows + width * c.rows.next_multiple_of(4)
}

/// Floats that `attend` takes of its scratch, for `n` rows or fewer.
#[cfg(target_arch = "aarch64")]
pub fn attend_scratch(n: usize, c: Sizes) -> usize {
    if by_unit(c) {
        // The queries and what they read of `attend_together`, for half of the heads at most.
        let together = GROUPED * c.heads * c.channels;
        panels_scratch(c).max(few_scratch(FEW_QUERIES, c)) + together
    } else {
        panels_scratch(c).max(n * c.rows)
    }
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
    let c = context.sizes;
    let shared = Shared::new((q, context, gate, out));
    if threads > 1 && n * c.rows * c.heads >= PAIRS_TO_SHARE {
        share(threads, c.heads, attend_scratch(n, c), |head, scratch| {
            let (q, context, gate, out) = shared.get();
            let at = head * c.channels;
            let (q, out) = (q.add(at), out.add(at));
            attend_head(head, q, step, context, scale, gate, out, step, n, scratch);
        });
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if gate.is_null() && queries_together(c) > 1 {
        return attend_together(
            q,
            step,
            context,
            0..c.stored_heads,
            scale,
            out,
            step,
            n,
            scratch,
        );
    }
    let head = |i: usize| {
        let at = i * c.channels;
        Head::new(i, dense(q.add(at), step), context, dense(out.add(at), step))
    };
    let factor = |r: usize, i: usize| gate_of(gate, c, r, i);
    attend_heads(c, &head, c.heads, scale * LOG2_E, &factor, n, scratch);
}

unsafe fn gate_of(gate: *const f32, c: Sizes, r: usize, head: usize) -> f32 {
    if gate.is_null() {
        1.0
    } else {
        *gate.add(r * c.heads + head)
    }
}

/// `attend` for one head, whose own channels `q` and `out` begin with.
pub unsafe fn attend_head(
    head: usize,
    q: *const f32,
    q_step: usize,
    context: Context,
    scale: f32,
    gate: *const f32,
    out: *mut f32,
    out_step: usize,
    n: usize,
    scratch: Scratch,
) {
    let c = context.sizes;
    let one = |_: usize| Head::new(head, dense(q, q_step), context, dense(out, out_step));
    let factor = |r: usize, _: usize| gate_of(gate, c, r, head);
    attend_heads(c, &one, 1, scale * LOG2_E, &factor, n, scratch);
}

/// `attend` on one thread for `columns` contexts of the same sizes that lie one after another.
/// Those of `q` and `out` too: a row has [columns, heads, channels].
pub unsafe fn attend_columns(
    q: *const f32,
    context: Context,
    scale: f32,
    out: *mut f32,
    columns: usize,
    n: usize,
    scratch: Scratch,
) {
    let c = context.sizes;
    let step = columns * c.heads * c.channels;
    let head = |i: usize| {
        let stored = i / c.heads * c.stored_heads * c.channels * c.rows;
        let own = Context {
            keys: context.keys.add(stored),
            values: context.values.add(stored),
            sizes: c,
        };
        let at = i * c.channels;
        let (q, out) = (dense(q.add(at), step), dense(out.add(at), step));
        Head::new(i % c.heads, q, own, out)
    };
    let heads = columns * c.heads;
    attend_heads(c, &head, heads, scale * LOG2_E, &|_, _| 1.0, n, scratch);
}

/// How many heads read the same keys, if they should go through `attend_together`, or 1.
#[cfg(target_arch = "aarch64")]
pub fn queries_together(c: Sizes) -> usize {
    let group = c.heads / c.stored_heads;
    if group <= sme::ROWS && by_unit(c) {
        group
    } else {
        1
    }
}
#[cfg(target_arch = "x86_64")]
pub fn queries_together(_: Sizes) -> usize {
    1
}

/// Queries that `attend_together` takes at once: as many as `attend_by_panel` does.
#[cfg(target_arch = "aarch64")]
const GROUPED: usize = PANELS * sme::ROWS;

/// `attend` on one thread for all heads that read some of the stored heads, whose channels `q`
/// and `out` begin with. Heads that read the same keys are more queries of one head.
#[cfg(target_arch = "aarch64")]
pub unsafe fn attend_together(
    q: *const f32,
    q_step: usize,
    context: Context,
    stored: std::ops::Range<usize>,
    scale: f32,
    out: *mut f32,
    out_step: usize,
    n: usize,
    mut scratch: Scratch,
) {
    let (c, group) = (context.sizes, queries_together(context.sizes));
    let (channels, first_stored, count) = (c.channels, stored.start, stored.len());
    let wide = group * channels;
    let some = GROUPED / group;
    let queries = scratch.take(count * GROUPED * channels);
    let read = scratch.take(count * GROUPED * channels);
    let sizes = Sizes {
        heads: c.stored_heads,
        ..c
    };
    let own = Context { sizes, ..context };
    for first in (0..n).step_by(some) {
        let rows = some.min(n - first);
        for i in 0..count {
            for r in 0..rows {
                let from = q.add((first + r) * q_step + i * wide);
                let to = queries.add(i * GROUPED * channels + r * wide);
                std::ptr::copy_nonoverlapping(from, to, wide);
            }
        }
        let head = |i: usize| {
            let at = i * GROUPED * channels;
            let (q, out) = (queries.cast_const().add(at), read.add(at));
            let (q, out) = (dense(q, channels), dense(out, channels));
            Head::new(first_stored + i, q, own, out)
        };
        let (scale, n) = (scale * LOG2_E, rows * group);
        attend_heads(sizes, &head, count, scale, &|_, _| 1.0, n, scratch);
        for i in 0..count {
            for r in 0..rows {
                let from = read.add(i * GROUPED * channels + r * wide);
                let to = out.add((first + r) * out_step + i * wide);
                std::ptr::copy_nonoverlapping(from, to, wide);
            }
        }
    }
}
#[cfg(target_arch = "x86_64")]
pub unsafe fn attend_together(
    _: *const f32,
    _: usize,
    _: Context,
    _: std::ops::Range<usize>,
    _: f32,
    _: *mut f32,
    _: usize,
    _: usize,
    _: Scratch,
) {
    unreachable!()
}

/// Attention of some heads of the same sizes. `factor` is by row and head.
unsafe fn attend_heads(
    #[cfg_attr(target_arch = "x86_64", expect(unused))] c: Sizes,
    head: &dyn Fn(usize) -> Head,
    heads: usize,
    scale: f32,
    factor: &dyn Fn(usize, usize) -> f32,
    n: usize,
    scratch: Scratch,
) {
    assert!(n <= MAX_ROWS);
    #[cfg(target_arch = "x86_64")]
    let run = attend_in_cache;
    #[cfg(target_arch = "aarch64")]
    let run = if !by_unit(c) {
        attend_by_row
    } else if n <= FEW_QUERIES || n <= sme::ROWS && c.rows <= KEYS {
        // The CPU and its matrix unit wait for each other's writes, some 200 ns each time. So
        // several heads take every step together, as many as the scratch has room for.
        let (together, run): (_, FewRows) = if n <= FEW_QUERIES {
            (panels_scratch(c) / few_scratch(n, c).max(1), attend_few)
        } else {
            (PANELS, attend_one_panel)
        };
        let together = together.clamp(1, heads.max(1));
        let mut some = Vec::with_capacity(together);
        for first in (0..heads).step_by(together) {
            some.clear();
            some.extend((first..heads.min(first + together)).map(head));
            run(&some, scale, &|r, i| factor(r, first + i), n, scratch);
        }
        return;
    } else {
        attend_by_panel
    };
    for i in 0..heads {
        run(&head(i), scale, &|r| factor(r, i), n, scratch);
    }
}

#[cfg(target_arch = "aarch64")]
type FewRows = unsafe fn(&[Head], f32, &dyn Fn(usize, usize) -> f32, usize, Scratch);

struct Head {
    q: In,
    keys: *const f32,
    values: *const f32,
    out: Out,
    channels: usize,
    m: usize,
    key_length: f32,
}

impl Head {
    /// Head `i` of the queries, with its own channels at `q` and `out`.
    unsafe fn new(i: usize, q: In, context: Context, out: Out) -> Self {
        let c = context.sizes;
        let stored = i * c.stored_heads / c.heads * c.channels * c.rows;
        Self {
            q,
            keys: context.keys.add(stored),
            values: context.values.add(stored),
            out,
            channels: c.channels,
            m: c.rows,
            key_length: c.key_length,
        }
    }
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

#[cfg(target_arch = "aarch64")]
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

/// Some keys at a time, so that all rows read them while they are in the cache. The scores
/// of each part are relative to the largest so far, and a larger one scales down what the
/// parts before it added up to.
#[cfg(target_arch = "x86_64")]
unsafe fn attend_in_cache(
    h: &Head,
    scale: f32,
    factor: &dyn Fn(usize) -> f32,
    n: usize,
    mut scratch: Scratch,
) {
    let (m, c) = (h.m, h.channels);
    if m == 0 {
        // As PyTorch has it. No product below would write anything.
        for r in 0..n {
            (0..c).for_each(|i| *h.out.at.add(r * h.out.step + i) = 0.0);
        }
        return;
    }
    let keys = keys_in_cache(n).min(m);
    let scores = scratch.take(n * keys);
    let mut q = h.q;
    if keys < m {
        // `out` may be `q`, as in `kumo_fit_rows`, and later parts still need the queries.
        let own = scratch.take(n * c);
        for r in 0..n {
            std::ptr::copy_nonoverlapping(q.at.add(r * q.step), own.add(r * c), c);
        }
        q = dense(own.cast_const(), c);
    }
    // Not minus infinity, so that a part with only such scores leaves no NaN in the sums.
    let mut tops = [f32::MIN; MAX_ROWS];
    let mut sums = [0.0; MAX_ROWS];
    // Without the pass for the largest score where none can be too large. Not where one is NaN.
    let mut safe = [false; MAX_ROWS];
    if h.key_length.is_finite() {
        for r in 0..n {
            let query = length(q.at.add(r * q.step), c);
            safe[r] = query * scale.abs() * h.key_length < SAFE_SCORE;
        }
    }
    for from in (0..m).step_by(keys) {
        let some = keys.min(m - from);
        let part = Matrix {
            at: h.keys.add(from),
            step: m,
        };
        multiply(scale, q, part, 0.0, dense(scores, some), (n, c, some), 1);
        for r in 0..n {
            if safe[r] {
                sums[r] += softmax_safe_part(scores.add(r * some), some);
                continue;
            }
            let before = tops[r];
            let sum = softmax_part(scores.add(r * some), some, &mut tops[r]);
            if from > 0 && tops[r] != before {
                let by = (before - tops[r]).max(-100.0).exp2();
                sums[r] *= by;
                for i in 0..c {
                    *h.out.at.add(r * h.out.step + i) *= by;
                }
            }
            sums[r] += sum;
        }
        let (scores, values) = (
            dense(scores.cast_const(), some),
            dense(h.values.add(from * c), c),
        );
        let beta = if from == 0 { 0.0 } else { 1.0 };
        multiply(1.0, scores, values, beta, h.out, (n, some, c), 1);
    }
    // The sums divide the few channels here, not every score.
    for r in 0..n {
        // Scores that are all minus infinity have no softmax.
        let none = !safe[r] && tops[r] == f32::MIN;
        let by = if none { f32::NAN } else { factor(r) / sums[r] };
        for i in 0..c {
            *h.out.at.add(r * h.out.step + i) *= by;
        }
    }
}

/// The layout of `sme::Few::x` for rows x [n, inputs], times `scale`.
#[cfg(target_arch = "aarch64")]
unsafe fn pack_few(x: In, scale: f32, to: *mut f32, n: usize, inputs: usize, width: usize) {
    for i in (0..inputs).step_by(4) {
        for r in 0..width {
            let v = if r < n {
                vmulq_n_f32(vld1q_f32(x.at.add(r * x.step + i)), scale)
            } else {
                vdupq_n_f32(0.0)
            };
            vst1q_f32(to.add(i * width + 4 * r), v);
        }
    }
}

/// For up to `FEW_QUERIES` rows. Both products read a head's context once for all of them.
#[cfg(target_arch = "aarch64")]
unsafe fn attend_few(
    heads: &[Head],
    scale: f32,
    factor: &dyn Fn(usize, usize) -> f32,
    n: usize,
    mut scratch: Scratch,
) {
    let (m, c) = (heads[0].m, heads[0].channels);
    let width = n.next_power_of_two();
    let (inputs, some, padded) = (width * c, n * m, width * m.next_multiple_of(4));
    let packed = scratch.take(heads.len() * inputs);
    let scores = scratch.take(heads.len() * some);
    let shares = scratch.take(heads.len() * padded);
    for (i, h) in heads.iter().enumerate() {
        pack_few(h.q, scale, packed.add(i * inputs), n, c, width);
    }
    for (i, h) in heads.iter().enumerate() {
        let score = sme::Few {
            x: packed.add(i * inputs),
            a: h.keys,
            lda: 4 * m,
            inputs: c,
            outputs: m,
            y: scores.add(i * some),
            ldy: 4 * m,
            rows: n,
            add: 0,
        };
        match width {
            1 => sme::sme_few1(&score),
            2 => sme::sme_few2(&score),
            _ => sme::sme_few4(&score),
        }
    }
    if width > n {
        shares.write_bytes(0, heads.len() * padded);
    }
    // Each row's factor over the sum of its shares.
    let mut factors = Vec::with_capacity(heads.len() * n);
    for (i, h) in heads.iter().enumerate() {
        for r in 0..n {
            let q = h.q.at.add(r * h.q.step);
            let power = reduce(c, |i| {
                let v = vld1q_f32(q.add(i));
                vmulq_f32(v, v)
            });
            // Not where the query is NaN either.
            let safe = power.sqrt() * scale.abs() * h.key_length < SAFE_SCORE;
            let softmax = if safe {
                softmax_fours_of::<true>
            } else {
                softmax_fours_of::<false>
            };
            let (from, to) = (scores.add(i * some + r * m), shares.add(i * padded + 4 * r));
            factors.push(factor(r, i) / softmax(from, m, to, 4 * width));
        }
    }
    let eights = m / 8 * 8;
    for (i, h) in heads.iter().enumerate() {
        if eights == 0 {
            (0..n).for_each(|r| h.out.at.add(r * h.out.step).write_bytes(0, c));
            continue;
        }
        let read = sme::Few {
            x: shares.add(i * padded),
            a: h.values,
            lda: 4 * c,
            inputs: eights,
            outputs: c,
            y: h.out.at,
            ldy: 4 * h.out.step,
            rows: n,
            add: 0,
        };
        match width {
            1 => sme::sme_few_values1(&read),
            2 => sme::sme_few_values2(&read),
            _ => sme::sme_few_values4(&read),
        }
    }
    for (i, h) in heads.iter().enumerate() {
        for r in 0..n {
            let (out, shares) = (h.out.at.add(r * h.out.step), shares.add(i * padded + 4 * r));
            for at in (0..c).step_by(4) {
                let mut sum = vld1q_f32(out.add(at));
                for j in eights..m {
                    let share = *shares.add(j / 4 * 4 * width + j % 4);
                    sum = vfmaq_n_f32(sum, vld1q_f32(h.values.add(j * c + at)), share);
                }
                vst1q_f32(out.add(at), vmulq_n_f32(sum, factors[i * n + r]));
            }
        }
    }
}

/// For up to 16 rows, and so a panel per head, of up to `PANELS` heads.
#[cfg(target_arch = "aarch64")]
unsafe fn attend_one_panel(
    heads: &[Head],
    scale: f32,
    factor: &dyn Fn(usize, usize) -> f32,
    n: usize,
    mut scratch: Scratch,
) {
    use sme::ROWS;
    let (m, c) = (heads[0].m, heads[0].channels);
    let panel = ROWS * m.next_multiple_of(sme::KEYS);
    let scores = scratch.take(PANELS * panel);
    let packed = scratch.take(PANELS * ROWS * c);
    // Three panels more, for what the kernels write behind the last.
    let read = scratch.take((2 * PANELS - 1) * ROWS * c);
    if n < ROWS {
        packed.write_bytes(0, heads.len() * ROWS * c);
    }
    for (i, h) in heads.iter().enumerate() {
        transpose(h.q, dense(packed.add(i * ROWS * c), ROWS), n, c);
    }
    for i in (0..heads.len() * ROWS * c).step_by(4) {
        let at = packed.add(i);
        vst1q_f32(at, vmulq_n_f32(vld1q_f32(at), scale));
    }
    let mut safe = [false; PANELS];
    for (i, h) in heads.iter().enumerate() {
        // Not where the queries are NaN either.
        safe[i] = longest(packed.add(i * ROWS * c), c) * h.key_length < SAFE_SCORE;
    }
    for (i, h) in heads.iter().enumerate() {
        let (q, to) = (packed.add(i * ROWS * c), scores.add(i * panel));
        sme::sme_scores(q, h.keys, m * 4, c, m, to, 1);
    }
    let mut sums = [[0.0; ROWS]; PANELS];
    for i in 0..heads.len() {
        let (scores, sums) = (scores.add(i * panel), &mut sums[i]);
        if safe[i] {
            softmax_safe_panel(scores, m, n, sums);
        } else {
            softmax_panel(scores, m, n, &mut [f32::NEG_INFINITY; ROWS], sums);
        }
    }
    for (i, h) in heads.iter().enumerate() {
        let (scores, out) = (scores.add(i * panel), read.add(i * ROWS * c));
        // A stride of 0 has the kernels for fewer channels read this panel again, into rows
        // of `out` that are then overwritten or left.
        match c {
            64 => sme::sme_values1(scores, 0, h.values, c * 4, m, out, c * 4, 0),
            32 => sme::sme_values2(scores, 0, h.values, c * 4, m, out, c * 4, 0),
            _ => sme::sme_values4(scores, 0, h.values, c * 4, m, out, c * 4, 0),
        }
    }
    for (i, h) in heads.iter().enumerate() {
        for r in 0..n {
            let g = factor(r, i) / sums[i][r];
            let (read, out) = (read.add((i * ROWS + r) * c), h.out.at.add(r * h.out.step));
            for at in (0..c).step_by(4) {
                vst1q_f32(out.add(at), vmulq_n_f32(vld1q_f32(read.add(at)), g));
            }
        }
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
    let keys = m.min(KEYS).next_multiple_of(sme::KEYS);
    let scores = scratch.take(PANELS * ROWS * keys);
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
        // Each reads as many panels as fill the unit's four tiles.
        let read_values = match c {
            64 => sme::sme_values1,
            32 => sme::sme_values2,
            _ => sme::sme_values4,
        };
        let mut tops = [[f32::NEG_INFINITY; ROWS]; PANELS];
        let mut sums = [[0.0; ROWS]; PANELS];
        for from in (0..m).step_by(KEYS) {
            let some = KEYS.min(m - from);
            let panel = ROWS * some.next_multiple_of(sme::KEYS);
            sme::sme_scores(packed, h.keys.add(from), m * 4, c, some, scores, panels);
            for p in 0..panels {
                let (s, few) = (scores.add(p * panel), rows - p * ROWS);
                // Not where the queries are NaN either.
                if largest[p] < SAFE_SCORE {
                    softmax_safe_panel(s, some, few, &mut sums[p]);
                } else if let Some(by) = softmax_panel(s, some, few, &mut tops[p], &mut sums[p])
                    && from > 0
                {
                    for (r, by) in by.into_iter().enumerate() {
                        let out = read.add((p * ROWS + r) * c);
                        (0..c).for_each(|i| *out.add(i) *= by);
                    }
                }
            }
            for p in (0..panels).step_by(64 / c) {
                let (s, out) = (scores.add(p * panel), read.add(p * ROWS * c));
                let (v, more) = (h.values.add(from * c), (from > 0) as usize);
                read_values(s, panel, v, c * 4, some, out, c * 4, more);
            }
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

/// Tokens of a row of a table that go through the matrix unit at once.
#[cfg(target_arch = "aarch64")]
const OWN: usize = 32;

#[cfg(target_arch = "aarch64")]
fn own_panel(tokens: usize) -> usize {
    tokens.next_multiple_of(OWN) * sme::ROWS
}

/// Whether `attend_own` can run.
#[cfg(target_arch = "aarch64")]
pub fn attends_own(channels: usize, tokens: usize) -> bool {
    matches!(channels, 32 | 64) && tokens <= 256 && sme::available()
}
#[cfg(target_arch = "x86_64")]
pub fn attends_own(_: usize, _: usize) -> bool {
    false
}

/// Floats that `attend_own` takes of its scratch.
#[cfg(target_arch = "aarch64")]
pub fn attend_own_scratch(n: usize, tokens: usize, width: usize) -> usize {
    n * (tokens * width + 2 * own_panel(tokens) + 64 * OWN)
}
#[cfg(target_arch = "x86_64")]
pub fn attend_own_scratch(_: usize, _: usize, _: usize) -> usize {
    0
}

/// Attention within each of `n` rows of a table: `tokens` keys and values each, which
/// `context` holds one row after another, and `asking` queries. q and out are
/// [n * asking, heads, channels]. No query of a head may be longer than `query_length`.
#[cfg(target_arch = "aarch64")]
pub unsafe fn attend_own(
    q: *const f32,
    query_length: f32,
    context: Context,
    out: *mut f32,
    n: usize,
    asking: usize,
    tokens: usize,
    mut scratch: Scratch,
) {
    use sme::ROWS;
    let c = context.sizes;
    let (channels, d, asked) = (c.channels, c.heads * c.channels, n * asking);
    let scale = LOG2_E / (channels as f32).sqrt();
    let turned = scratch.take(asked * d);
    store_keys(q, d, turned, 0, asked, Sizes { rows: asked, ..c });
    let most = asked * d;
    for i in (0..most / 4 * 4).step_by(4) {
        let at = turned.add(i);
        vst1q_f32(at, vmulq_n_f32(vld1q_f32(at), scale));
    }
    let safe = query_length * c.key_length * scale < SAFE_SCORE;
    let panel = own_panel(tokens);
    let scores = scratch.take(n * 2 * panel);
    let read = scratch.take(n * OWN * channels);
    for head in 0..c.heads {
        let keys = context.keys.add(head * channels * c.rows);
        let values = context.values.add(head * channels * c.rows);
        for first in (0..asking).step_by(OWN) {
            let some = OWN.min(asking - first);
            for key in (0..tokens).step_by(OWN) {
                sme::sme_own_scores(&sme::OwnScores {
                    q: turned.add(head * channels * asked + first),
                    k: keys.add(key),
                    q_step: 4 * asked,
                    k_step: 4 * c.rows,
                    channels,
                    asking: some,
                    keys: OWN.min(tokens - key),
                    panel: scores.add(key * ROWS),
                    panel_step: 4 * panel,
                    q_next: 4 * asking,
                    k_next: 4 * tokens,
                    panel_next: 8 * panel,
                    rows: n,
                });
            }
            let mut sums = [[[0.0f32; ROWS]; 2]; MAX_ROWS];
            for r in 0..n {
                for p in 0..some.div_ceil(ROWS) {
                    let at = scores.add((2 * r + p) * panel);
                    let (rows, sums) = ((some - p * ROWS).min(ROWS), &mut sums[r][p]);
                    if safe {
                        softmax_safe_panel(at, tokens, rows, sums);
                    } else {
                        softmax_panel(at, tokens, rows, &mut [f32::NEG_INFINITY; ROWS], sums);
                    }
                }
            }
            let mut reading = sme::OwnValues {
                panel: scores,
                panel_step: 4 * panel,
                v: values,
                keys: tokens,
                out: read,
                panel_next: 8 * panel,
                v_next: 4 * tokens * channels,
                rows: n,
            };
            if channels == 32 {
                sme::sme_own_values(&reading);
            } else {
                for p in 0..some.div_ceil(ROWS) {
                    reading.panel = scores.add(p * panel);
                    reading.out = read.add(p * ROWS * channels);
                    sme::sme_own_values_wide(&reading);
                }
            }
            for r in 0..n {
                for i in 0..some {
                    let share = 1.0 / sums[r][i / ROWS][i % ROWS];
                    let from = read.add((r * OWN + i) * channels);
                    let to = out.add((r * asking + first + i) * d + head * channels);
                    for x in (0..channels).step_by(4) {
                        vst1q_f32(to.add(x), vmulq_n_f32(vld1q_f32(from.add(x)), share));
                    }
                }
            }
        }
    }
}
#[cfg(target_arch = "x86_64")]
pub unsafe fn attend_own(
    _: *const f32,
    _: f32,
    _: Context,
    _: *mut f32,
    _: usize,
    _: usize,
    _: usize,
    _: Scratch,
) {
    unreachable!()
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::team::Shared;
    #[cfg(target_arch = "x86_64")]
    use std::ptr::null;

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
        for (i, out) in out.chunks_mut(c.channels).enumerate() {
            let (r, head) = (i / c.heads, i % c.heads);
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
            let all: f64 = weights.iter().sum();
            for (channel, out) in out.iter_mut().enumerate() {
                let value = |j: usize| v[(stored * m + j) * c.channels + channel] as f64;
                let sum: f64 = (0..m).map(|j| weights[j] * value(j)).sum();
                *out = (sum / all) as f32;
            }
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
            for m in [1, 7, 17, 64, 65, 300, 4500] {
                for n in [1, 2, 3, 4, 8, 10, 15, 33, 100] {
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

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn rows_that_read_their_own_tokens_are_exact() {
        for channels in [32, 64] {
            if !attends_own(channels, 1) {
                return;
            }
            for (n, asking, tokens) in [(1, 1, 1), (3, 4, 18), (5, 18, 18), (2, 33, 70), (28, 5, 5)]
            {
                let d = 2 * channels;
                let (q, k) = (noise(1, n * asking * d), noise(2, n * tokens * d));
                let v = noise(3, k.len());
                let sizes = Sizes {
                    heads: 2,
                    stored_heads: 2,
                    channels,
                    rows: n * tokens,
                    key_length: (channels as f32).sqrt(),
                };
                for length in [(channels as f32).sqrt(), f32::INFINITY] {
                    let mut out = vec![f32::NAN; q.len()];
                    let at = Shared::new(out.as_mut_ptr());
                    let context = Shared::new(Context {
                        keys: k.as_ptr(),
                        values: v.as_ptr(),
                        sizes,
                    });
                    let scratch = attend_own_scratch(n, tokens, d);
                    share(1, 1, scratch, |_, scratch| unsafe {
                        let context = context.get();
                        attend_own(
                            q.as_ptr(),
                            length,
                            context,
                            at.get(),
                            n,
                            asking,
                            tokens,
                            scratch,
                        );
                    });
                    // By the general test's reference, on each row's own tokens.
                    for r in 0..n {
                        let (mut own_k, mut own_v) = (vec![], vec![]);
                        for x in 0..d {
                            let from = x * n * tokens + r * tokens;
                            own_k.extend(&k[from..from + tokens]);
                        }
                        for head in 0..2 {
                            let from = (head * n + r) * tokens * channels;
                            own_v.extend(&v[from..from + tokens * channels]);
                        }
                        let some = r * asking * d..(r + 1) * asking * d;
                        let c = Sizes {
                            rows: tokens,
                            ..sizes
                        };
                        let scale = 1.0 / (channels as f32).sqrt();
                        let expected = exact_attention(&q[some.clone()], &own_k, &own_v, scale, c);
                        let what = format!("{channels} {n} {asking} {tokens} {r}");
                        assert_close(&out[some], &expected, 2e-6, &what);
                    }
                }
            }
        }
    }

    /// Queries that point along a key or against it reach the largest scores that their
    /// lengths allow, on both sides of `SAFE_SCORE` and far beyond float32's exponents.
    #[test]
    fn attention_is_exact_for_the_largest_scores() {
        for (channels, n) in [16, 32, 64]
            .into_iter()
            .flat_map(|c| [(c, 1), (c, 4), (c, 9), (c, 64)])
        {
            for largest in [1.0, 59.9, 60.1, 125.0, 1000.0] {
                let m = if n == 9 { 300 } else { 4500 };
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

    /// Enough rows and keys that x86 reads the context in parts.
    const LARGE: (usize, usize) = (100, 9000);

    fn large_sizes() -> Sizes {
        Sizes {
            heads: 1,
            stored_heads: 1,
            channels: 16,
            rows: LARGE.1,
            key_length: f32::INFINITY,
        }
    }

    #[test]
    fn attention_is_exact_where_a_late_score_is_the_largest() {
        let (n, m) = LARGE;
        for most in [3.0, 90.0, 900.0] {
            // One late key far above all others, then scores that rise from part to part.
            for rising in [false, true] {
                let (mut q, mut k) = (noise(1, n * 16), noise(2, m * 16));
                k.iter_mut().for_each(|x| *x *= 0.1);
                for j in 0..m {
                    k[j] = match rising {
                        true => j as f32 / m as f32,
                        false => (j == m - 100) as u8 as f32,
                    };
                }
                // Every third row scores the other way round, so its largest come first.
                for r in 0..n {
                    q[r * 16] = if r % 3 == 0 { -most } else { most };
                }
                let within = 2e-6 + 4e-7 * most;
                let what = format!("{most} {rising}");
                assert_attention(&q, &k, large_sizes(), within, &what);
            }
        }
    }

    /// As `kumo_fit_rows` does. On x86 all of these are read in parts.
    #[test]
    fn attention_may_replace_its_queries() {
        for (n, m) in [LARGE, (MAX_ROWS, 1793), (MAX_ROWS, 4500), (33, 7937)] {
            for key_length in [f32::INFINITY, 4.0] {
                let sizes = Sizes {
                    rows: m,
                    key_length,
                    ..large_sizes()
                };
                let (q, k, v) = (noise(1, n * 16), noise(2, m * 16), noise(3, m * 16));
                let mut out = q.clone();
                let at = Shared::new(out.as_mut_ptr());
                let context = Shared::new(Context {
                    keys: k.as_ptr(),
                    values: v.as_ptr(),
                    sizes,
                });
                share(1, 1, attend_scratch(n, sizes), |_, scratch| unsafe {
                    let (at, context) = (at.get(), context.get());
                    attend(at, context, 0.7, std::ptr::null(), at, 16, n, 1, scratch);
                });
                let expected = exact_attention(&q, &k, &v, 0.7, sizes);
                assert_close(&out, &expected, 2e-6, &format!("{n} {m} in place"));
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn odd_scores_stay_in_their_row() {
        let (n, m) = LARGE;
        for key_length in [f32::INFINITY, 4.0] {
            let sizes = Sizes {
                key_length,
                ..large_sizes()
            };
            let (mut q, mut k) = (noise(1, n * 16), noise(2, m * 16));
            k[..m].fill(1.0);
            k[..4096].fill(-1.0);
            q[3 * 16 + 2] = f32::NAN;
            q[5 * 16..6 * 16].fill(0.0);
            q[5 * 16] = f32::MAX;
            let v = noise(3, k.len());
            let run = |q: &[f32], k: &[f32], sizes: Sizes| {
                let mut out = vec![5.0; q.len()];
                let at = Shared::new(out.as_mut_ptr());
                let context = Shared::new(Context {
                    keys: k.as_ptr(),
                    values: v.as_ptr(),
                    sizes,
                });
                share(1, 1, attend_scratch(n, sizes), |_, scratch| unsafe {
                    let context = context.get();
                    attend(
                        q.as_ptr(),
                        context,
                        4.0,
                        null(),
                        at.get(),
                        16,
                        n,
                        1,
                        scratch,
                    );
                });
                out
            };
            let out = run(&q, &k, sizes);
            for (r, row) in out.chunks(16).enumerate() {
                let nan = row.iter().all(|x| x.is_nan());
                let finite = row.iter().all(|x| x.is_finite());
                // Row 5's largest scores are infinite, which has no softmax either.
                assert!(if r == 3 || r == 5 { nan } else { finite }, "{r}: {row:?}");
            }
            // Minus infinity in the first part, 0 in the others: the mean of their values.
            k[..m].fill(0.0);
            k[..4096].fill(-1.0);
            let out = run(&q, &k, sizes);
            for x in 0..16 {
                let rest = (4096..m).map(|j| v[j * 16 + x] as f64);
                let mean = rest.sum::<f64>() / (m - 4096) as f64;
                assert!((out[5 * 16 + x] as f64 - mean).abs() < 1e-6);
            }
            // Minus infinity everywhere.
            k[..m].fill(-1.0);
            let out = run(&q, &k, sizes);
            assert!(out[5 * 16..6 * 16].iter().all(|x| x.is_nan()));
            assert!(out[..16].iter().all(|x| x.is_finite()));
            // Nothing to attend to.
            let out = run(&q, &[], Sizes { rows: 0, ..sizes });
            assert!(out.iter().all(|&x| x == 0.0));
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

    #[test]
    fn affine_equals_plain_sums_in_every_layout() {
        let value = |i: usize| (i * 7919 % 1009) as f32 / 1009.0 - 0.5;
        let sizes = [
            (16, 10),
            (32, 64),
            (64, 32),
            (80, 128),
            (128, 199),
            (160, 192),
        ];
        for (inputs, outputs) in sizes {
            let weight: Vec<f32> = (0..inputs * outputs).map(value).collect();
            let bias: Vec<f32> = (0..outputs).map(|i| value(i + 5)).collect();
            let mut panels = weight.clone();
            if outputs % COLUMNS == 0 {
                for (at, &w) in weight.iter().enumerate() {
                    let (i, o) = (at / outputs, at % outputs);
                    panels[(o / COLUMNS * inputs + i) * COLUMNS + o % COLUMNS] = w;
                }
            }
            for n in (1..=20).chain([32, 45]) {
                let x: Vec<f32> = (0..n * inputs).map(|i| value(i + 3)).collect();
                for (weights, packed) in [(&weight, false), (&panels, true)] {
                    // One row more must stay as it is.
                    let shared = Shared::new((
                        x.as_ptr(),
                        Weight::new(weights.as_ptr(), packed, inputs, outputs),
                        bias.as_ptr(),
                    ));
                    let mut out = vec![7.0f32; (n + 1) * outputs];
                    let to = Shared::new(out.as_mut_ptr());
                    share(1, 1, affine_scratch(inputs), |_, scratch| {
                        let (x, weight, bias) = shared.get();
                        unsafe { affine(x, weight, bias, to.get(), n, inputs, outputs, scratch) };
                    });
                    for (at, got) in out.iter().enumerate() {
                        let (r, o) = (at / outputs, at % outputs);
                        let want = if r == n {
                            7.0
                        } else {
                            (0..inputs).fold(bias[o], |sum, i| {
                                sum + x[r * inputs + i] * weight[i * outputs + o]
                            })
                        };
                        assert!(
                            (got - want).abs() < 1e-5,
                            "{got} for {want}: {n} rows, {inputs} to {outputs}, {packed}"
                        );
                    }
                }
            }
        }
    }
}
