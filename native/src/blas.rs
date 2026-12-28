//! Matrix products from Accelerate, which picks the CPU's matrix instructions.

const ROW_MAJOR: i32 = 101;
const N: i32 = 111;
const T: i32 = 112;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
    fn cblas_sgemv(
        order: i32,
        ta: i32,
        m: i32,
        n: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        x: *const f32,
        incx: i32,
        beta: f32,
        y: *mut f32,
        incy: i32,
    );
    fn vvsincosf(sines: *mut f32, cosines: *mut f32, x: *const f32, n: *const i32);
    fn BLASSetThreading(threading: u32) -> i32;
    fn BLASGetThreading() -> u32;
}

/// Makes the products of this thread run on it alone, and returns the setting before.
pub fn use_one_thread() -> u32 {
    unsafe {
        let before = BLASGetThreading();
        BLASSetThreading(1);
        before
    }
}

pub fn restore_threading(before: u32) {
    unsafe { BLASSetThreading(before) };
}

/// Sines and cosines of x [n].
pub unsafe fn sincos(sines: *mut f32, cosines: *mut f32, x: *const f32, n: usize) {
    vvsincosf(sines, cosines, x, &(n as i32));
}

/// A matrix whose rows start `step` floats apart.
#[derive(Clone, Copy)]
pub struct Matrix<P> {
    pub at: P,
    pub step: usize,
}
pub type In = Matrix<*const f32>;
pub type Out = Matrix<*mut f32>;

/// out [n, outputs] = beta * out + alpha * a [n, inputs] * b [inputs, outputs].
///
/// Up to `by_vector` rows are multiplied one at a time, which reads `b` in place; a product
/// of matrices copies it first.
pub unsafe fn multiply(
    alpha: f32,
    a: In,
    b: In,
    beta: f32,
    out: Out,
    (n, inputs, outputs): (usize, usize, usize),
    by_vector: usize,
) {
    let (i, o) = (inputs as i32, outputs as i32);
    let (lda, ldb, ldc) = (a.step as i32, b.step as i32, out.step as i32);
    if n > by_vector {
        cblas_sgemm(
            ROW_MAJOR, N, N, n as i32, o, i, alpha, a.at, lda, b.at, ldb, beta, out.at, ldc,
        );
        return;
    }
    for r in 0..n {
        let (x, y) = (a.at.add(r * a.step), out.at.add(r * out.step));
        cblas_sgemv(ROW_MAJOR, T, i, o, alpha, b.at, ldb, x, 1, beta, y, 1);
    }
}
