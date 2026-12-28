//! Matrix products for x86-64, in place of Accelerate's. Always on the calling thread.

pub use crate::kernels::sincos;
use crate::vector::{Vector, dispatch};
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
            if !width.is_multiple_of(V::LANES) || (tiles > 2 && b.step > width) {
                let to = packed.0.as_mut_ptr().cast::<f32>();
                pack::<V>(b, to, some, width);
                b = Matrix {
                    at: to.cast_const(),
                    step: width.next_multiple_of(V::LANES),
                };
            }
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
                tile_of::<V>(end - first, across, width, alpha, a, b, beta, out, some);
            }
            j += width;
        }
    }
}

const PACKED: usize = SUMMED * 2 * 16;
#[repr(align(64))]
struct Packed([MaybeUninit<f32>; PACKED]);

/// Copies up to two vectors of each row of `b`, with zeros after the last output. Tiles then
/// read whole vectors, from as few pages as possible.
#[inline(always)]
unsafe fn pack<V: Vector>(b: In, to: *mut f32, rows: usize, width: usize) {
    let step = width.next_multiple_of(V::LANES);
    debug_assert!(rows * step <= PACKED);
    for i in 0..rows {
        for at in (0..width).step_by(V::LANES) {
            let from = b.at.add(i * b.step + at);
            let part = V::LANES.min(width - at);
            V::load_up_to(from, part).store(to.add(i * step + at));
        }
    }
}

/// Picks the tile for so many rows and outputs.
#[inline(always)]
unsafe fn tile_of<V: Vector>(
    rows: usize,
    across: usize,
    width: usize,
    alpha: f32,
    a: In,
    b: In,
    beta: f32,
    out: Out,
    inputs: usize,
) {
    macro_rules! pick {
        ($($r:literal)*) => {
            match rows {
                1 if across == 8 => tile::<V, 1, 8>(alpha, a, b, beta, out, inputs, width),
                1 if across == 4 => tile::<V, 1, 4>(alpha, a, b, beta, out, inputs, width),
                2 if across == 4 => tile::<V, 2, 4>(alpha, a, b, beta, out, inputs, width),
                3 if across == 3 => tile::<V, 3, 3>(alpha, a, b, beta, out, inputs, width),
                $($r if $r <= V::ROWS => {
                    if width > V::LANES {
                        tile::<V, $r, 2>(alpha, a, b, beta, out, inputs, width)
                    } else {
                        tile::<V, $r, 1>(alpha, a, b, beta, out, inputs, width)
                    }
                })*
                _ => unreachable!(),
            }
        };
    }
    pick!(1 2 3 4 5 6 7 8 9 10 11 12)
}

/// R rows by W vectors. Of the last one, `out` may have only a part.
#[inline(always)]
unsafe fn tile<V: Vector, const R: usize, const W: usize>(
    alpha: f32,
    a: In,
    b: In,
    beta: f32,
    out: Out,
    inputs: usize,
    width: usize,
) {
    let zero = V::splat(0.0);
    let last = width - (W - 1) * V::LANES;
    let mut sums = [[zero; W]; R];
    for i in 0..inputs {
        let mut from = [zero; W];
        for w in 0..W {
            from[w] = V::load(b.at.add(i * b.step + w * V::LANES));
        }
        for r in 0..R {
            let x = V::splat(*a.at.add(r * a.step + i));
            for w in 0..W {
                sums[r][w] = sums[r][w].add_product(x, from[w]);
            }
        }
    }
    // The copy lets the sums stay in registers above: the loop below is not unrolled, and
    // needs them in memory.
    let sums = std::hint::black_box(sums);
    let (alpha, scale) = (V::splat(alpha), V::splat(beta));
    for r in 0..R {
        for w in 0..W {
            let at = out.at.add(r * out.step + w * V::LANES);
            let part = w == W - 1;
            let mut y = sums[r][w].mul(alpha);
            if beta != 0.0 {
                let before = if part {
                    V::load_up_to(at, last)
                } else {
                    V::load(at)
                };
                y = y.add_product(before, scale);
            }
            if part {
                y.store_up_to(at, last);
            } else {
                y.store(at);
            }
        }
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
