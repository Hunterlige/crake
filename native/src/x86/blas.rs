//! Matrix products for x86-64, in place of Accelerate's. Always on the calling thread.

pub use crate::kernels::sincos;
use crate::vector::{Vector, dispatch};
use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
use std::mem::MaybeUninit;

/// A matrix whose rows start `step` floats apart.
#[derive(Clone, Copy)]
pub struct Matrix<P> {
    pub at: P,
    pub step: usize,
}
pub type In = Matrix<*const f32>;
pub type Out = Matrix<*mut f32>;

/// Accelerate has threads to turn off. These products have none.
pub fn use_one_thread() -> u32 {
    1
}

pub fn restore_threading(_before: u32) {}

/// Inputs summed before their sum joins the output's. It keeps rounding from growing with
/// their number, and what a tile reads of `b` within the L1 cache.
const SUMMED: usize = 256;
/// Fewer rows than this read `b` along its rows where it is wide.
const ROWS_BY_TILE: usize = 4;
/// Vectors across the widest tile.
const WIDEST: usize = 8;
/// Rows of `b` this many floats apart are too far for the CPU to see which it needs next.
const FAR: usize = 256;
/// Outputs at a time of rows that read `b` along its rows, to keep them in the L1 cache.
const ACROSS: usize = 2048;

dispatch! {
    /// out [n, outputs] = beta * out + alpha * a [n, inputs] * b [inputs, outputs]. With a beta
    /// of 0, `out` is not read. `by_vector` is for Accelerate.
    pub fn multiply(
        alpha: f32,
        a: In,
        b: In,
        beta: f32,
        out: Out,
        sizes: (usize, usize, usize),
        by_vector: usize,
    ) = multiply_with;
}

#[inline(always)]
unsafe fn multiply_with<V: Vector>(
    alpha: f32,
    a: In,
    b: In,
    beta: f32,
    out: Out,
    (n, inputs, outputs): (usize, usize, usize),
    _by_vector: usize,
) {
    if n < ROWS_BY_TILE && outputs > WIDEST * V::LANES {
        for r in 0..n {
            let (x, y) = (a.at.add(r * a.step), out.at.add(r * out.step));
            multiply_row::<V>(alpha, x, b, beta, y, inputs, outputs);
        }
        return;
    }
    if inputs == 0 {
        for r in 0..n {
            for j in 0..outputs {
                let y = out.at.add(r * out.step + j);
                *y = if beta == 0.0 { 0.0 } else { beta * *y };
            }
        }
        return;
    }
    // Even shares leave no tile with a row or two, which would wait for its own sums.
    let tiles = n.div_ceil(V::ROWS);
    let mut packed = Packed([MaybeUninit::uninit(); PACKED]);
    for start in (0..inputs).step_by(SUMMED) {
        let some = SUMMED.min(inputs - start);
        let beta = if start == 0 { beta } else { 1.0 };
        let mut j = 0;
        while j < outputs {
            let left = outputs - j;
            // Up to three rows need more columns to fill the CPU's pipelines.
            let across = match n {
                1 if left >= 8 * V::LANES => 8,
                1 | 2 if left >= 4 * V::LANES => 4,
                3 if left >= 3 * V::LANES => 3,
                _ => 2,
            };
            let width = left.min(across * V::LANES);
            let mut b = Matrix {
                at: b.at.add(start * b.step + j),
                step: b.step,
            };
            let far = b.step >= FAR;
            let pack = !width.is_multiple_of(V::LANES)
                || b.step > width && (tiles > 2 || tiles == 2 && far);
            let to = packed.0.as_mut_ptr().cast::<f32>();
            for t in 0..tiles {
                let (first, end) = (t * n / tiles, (t + 1) * n / tiles);
                let a = Matrix {
                    at: a.at.add(first * a.step + start),
                    step: a.step,
                };
                let out = Matrix {
                    at: out.at.add(first * out.step + j),
                    step: out.step,
                };
                let sizes = (end - first, across, width, some);
                match (t == 0 && pack, t == 0 && far) {
                    (false, false) => tile_of::<V, false, false>(sizes, alpha, a, b, beta, out, to),
                    (false, true) => tile_of::<V, false, true>(sizes, alpha, a, b, beta, out, to),
                    (true, false) => tile_of::<V, true, false>(sizes, alpha, a, b, beta, out, to),
                    (true, true) => tile_of::<V, true, true>(sizes, alpha, a, b, beta, out, to),
                }
                if t == 0 && pack {
                    b = Matrix {
                        at: to.cast_const(),
                        step: width.next_multiple_of(V::LANES),
                    };
                }
            }
            j += width;
        }
    }
}

/// Room for the widest tile, whose last vector may be a part.
const PACKED: usize = SUMMED * WIDEST * 16;
#[repr(align(64))]
struct Packed([MaybeUninit<f32>; PACKED]);

/// Picks the tile for so many rows and outputs.
#[inline(always)]
unsafe fn tile_of<V: Vector, const PACK: bool, const FETCH: bool>(
    (rows, across, width, inputs): (usize, usize, usize, usize),
    alpha: f32,
    a: In,
    b: In,
    beta: f32,
    out: Out,
    to: *mut f32,
) {
    macro_rules! pick {
        ($($r:literal)*) => {
            match rows {
                1 if across == 8 => tile::<V, 1, 8, PACK, FETCH>(alpha, a, b, beta, out, inputs, width, to),
                1 if across == 4 => tile::<V, 1, 4, PACK, FETCH>(alpha, a, b, beta, out, inputs, width, to),
                2 if across == 4 => tile::<V, 2, 4, PACK, FETCH>(alpha, a, b, beta, out, inputs, width, to),
                3 if across == 3 => tile::<V, 3, 3, PACK, FETCH>(alpha, a, b, beta, out, inputs, width, to),
                $($r if $r <= V::ROWS => {
                    if width > V::LANES {
                        tile::<V, $r, 2, PACK, FETCH>(alpha, a, b, beta, out, inputs, width, to)
                    } else {
                        tile::<V, $r, 1, PACK, FETCH>(alpha, a, b, beta, out, inputs, width, to)
                    }
                })*
                _ => unreachable!(),
            }
        };
    }
    pick!(1 2 3 4 5 6 7 8 9 10 11 12)
}

/// R rows by W vectors. Of the last one, `out` may have only a part.
///
/// PACK also copies what it reads of `b` to `to`, with zeros after the last output, so that the
/// next tiles read whole vectors from as few pages as possible. It costs less than a copy
/// before the first tile, and 36 rows took 12% less time. FETCH asks for the vectors to the
/// right, which come next: with keys 10,000 floats apart, 16 rows took 22% less.
#[inline(always)]
unsafe fn tile<V: Vector, const R: usize, const W: usize, const PACK: bool, const FETCH: bool>(
    alpha: f32,
    a: In,
    b: In,
    beta: f32,
    out: Out,
    inputs: usize,
    width: usize,
    to: *mut f32,
) {
    let zero = V::splat(0.0);
    let last = width - (W - 1) * V::LANES;
    let mut sums = [[zero; W]; R];
    for i in 0..inputs {
        let mut from = [zero; W];
        for w in 0..W {
            let at = b.at.add(i * b.step + w * V::LANES);
            if PACK {
                from[w] = V::load_up_to(at, if w == W - 1 { last } else { V::LANES });
                from[w].store(to.add((i * W + w) * V::LANES));
            } else {
                from[w] = V::load(at);
            }
            if FETCH {
                _mm_prefetch::<_MM_HINT_T0>(at.wrapping_add(W * V::LANES).cast());
            }
        }
        for r in 0..R {
            let x = V::splat(*a.at.add(r * a.step + i));
            for w in 0..W {
                sums[r][w] = sums[r][w].add_product(x, from[w]);
            }
        }
    }
    let (alpha, scale) = (V::splat(alpha), V::splat(beta));
    // Written out, since a loop over the rows is not unrolled, and would keep the sums in
    // memory instead of the registers.
    macro_rules! finish {
        ($($r:literal)*) => {
            $(if $r < R {
                let at = out.at.add($r * out.step);
                finish_row(&sums[$r % R], alpha, beta, scale, at, last);
            })*
        };
    }
    finish!(0 1 2 3 4 5 6 7 8 9 10 11);
}

/// Writes alpha * sums + beta * out, up to `last` outputs of the last vector.
#[inline(always)]
unsafe fn finish_row<V: Vector, const W: usize>(
    sums: &[V; W],
    alpha: V,
    beta: f32,
    scale: V,
    out: *mut f32,
    last: usize,
) {
    for w in 0..W {
        let at = out.add(w * V::LANES);
        let lanes = if w == W - 1 { last } else { V::LANES };
        let mut y = sums[w].mul(alpha);
        if beta != 0.0 {
            y = y.add_product(V::load_up_to(at, lanes), scale);
        }
        y.store_up_to(at, lanes);
    }
}

/// y [outputs] = beta * y + alpha * x [inputs] * b, along 8 rows of `b` at a time.
#[inline(always)]
unsafe fn multiply_row<V: Vector>(
    alpha: f32,
    x: *const f32,
    b: In,
    beta: f32,
    y: *mut f32,
    inputs: usize,
    outputs: usize,
) {
    for from in (0..outputs).step_by(ACROSS) {
        let (y, first) = (y.add(from), b.at.add(from));
        let n = ACROSS.min(outputs - from);
        if beta == 0.0 {
            y.write_bytes(0, n);
        } else if beta != 1.0 {
            for j in 0..n {
                *y.add(j) *= beta;
            }
        }
        for i in (0..inputs).step_by(8) {
            let rows = 8.min(inputs - i);
            let mut factors = [V::splat(0.0); 8];
            for u in 0..rows {
                factors[u] = V::splat(alpha * *x.add(i + u));
            }
            for j in (0..n).step_by(V::LANES) {
                let lanes = V::LANES.min(n - j);
                let row = first.add(i * b.step + j);
                if rows == 8 && lanes == V::LANES {
                    let mut sum = V::load(y.add(j));
                    for u in 0..8 {
                        sum = sum.add_product(factors[u], V::load(row.add(u * b.step)));
                    }
                    sum.store(y.add(j));
                } else {
                    let mut sum = V::load_up_to(y.add(j), lanes);
                    for u in 0..rows {
                        sum =
                            sum.add_product(factors[u], V::load_up_to(row.add(u * b.step), lanes));
                    }
                    sum.store_up_to(y.add(j), lanes);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::tests::{assert_close, noise};

    #[test]
    fn products_of_any_size_are_exact() {
        for n in [1, 2, 3, 4, 6, 7, 12, 13, 25, 37] {
            for inputs in [1, 7, 16, 257, 600] {
                for outputs in [1, 5, 8, 16, 18, 31, 64, 65, 100, 135] {
                    for (alpha, beta) in [(1.0, 0.0), (0.7, 1.0), (-0.5, 0.3)] {
                        // Gaps after each row, which must stay as they are.
                        let (lda, ldb, ldc) = (inputs + 3, outputs + 2, outputs + 1);
                        let a = noise(1, n * lda);
                        let b = noise(2, inputs * ldb);
                        let before = noise(3, n * ldc);
                        let mut out = before.clone();
                        if beta == 0.0 {
                            for r in 0..n {
                                out[r * ldc..][..outputs].fill(f32::NAN);
                            }
                        }
                        let mut expected = before.clone();
                        for r in 0..n {
                            let mut sums = vec![0.0f64; outputs];
                            for i in 0..inputs {
                                for (sum, b) in sums.iter_mut().zip(&b[i * ldb..]) {
                                    *sum += a[r * lda + i] as f64 * *b as f64;
                                }
                            }
                            for j in 0..outputs {
                                let y = &mut expected[r * ldc + j];
                                *y = (sums[j] * alpha as f64 + *y as f64 * beta as f64) as f32;
                            }
                        }
                        let matrix = |x: &[f32], step| Matrix {
                            at: x.as_ptr(),
                            step,
                        };
                        let to = Matrix {
                            at: out.as_mut_ptr(),
                            step: ldc,
                        };
                        let sizes = (n, inputs, outputs);
                        unsafe {
                            multiply(alpha, matrix(&a, lda), matrix(&b, ldb), beta, to, sizes, 1);
                        }
                        let what = format!("{sizes:?}, {alpha}, {beta}");
                        // Rounding of sums that reach some 30, far less than any one term.
                        let within = 1e-6 + 1e-7 * inputs as f32;
                        assert_close(&out, &expected, within, &what);
                    }
                }
            }
        }
    }
}
