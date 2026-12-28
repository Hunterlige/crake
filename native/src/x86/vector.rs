//! AVX2 and AVX-512 vectors behind one trait, so that every loop is written once.
//!
//! A loop is generic over the vector and always inlined. `dispatch!` compiles it for both,
//! and picks one at run time. Closures would not be inlined for sure, so there are none.

use std::arch::x86_64::*;
use std::sync::OnceLock;

/// Whether the CPU has what every loop needs.
pub fn supported() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

/// Whether to use AVX-512: where the CPU has it, unless `CRAKE_AVX512` is 0.
#[inline]
pub fn wide() -> bool {
    static WIDE: OnceLock<bool> = OnceLock::new();
    *WIDE.get_or_init(|| {
        is_x86_feature_detected!("avx512f") && std::env::var("CRAKE_AVX512").as_deref() != Ok("0")
    })
}

/// `pub fn name(..) = generic;` makes `name` run `generic::<V>` with the CPU's vectors.
macro_rules! dispatch {
    ($(#[$doc:meta])* pub fn $name:ident($($arg:ident: $t:ty),* $(,)?) $(-> $out:ty)? = $generic:ident;) => {
        $(#[$doc])*
        pub unsafe fn $name($($arg: $t),*) $(-> $out)? {
            use std::arch::x86_64::{__m256, __m512};
            #[target_feature(enable = "avx2,fma")]
            unsafe fn avx2($($arg: $t),*) $(-> $out)? {
                $generic::<__m256>($($arg),*)
            }
            #[target_feature(enable = "avx2,fma,avx512f")]
            unsafe fn avx512($($arg: $t),*) $(-> $out)? {
                $generic::<__m512>($($arg),*)
            }
            if crate::vector::wide() {
                avx512($($arg),*)
            } else {
                avx2($($arg),*)
            }
        }
    };
}
pub(crate) use dispatch;

pub trait Vector: Copy {
    const LANES: usize;
    /// The most rows of two vectors that a matrix product can add up in the registers.
    const ROWS: usize;

    unsafe fn splat(x: f32) -> Self;
    unsafe fn load(p: *const f32) -> Self;
    unsafe fn store(self, p: *mut f32);
    /// The first `n` lanes from memory, the others from `rest`.
    unsafe fn load_part(p: *const f32, n: usize, rest: Self) -> Self;
    /// Writes the first `n` lanes only.
    unsafe fn store_part(self, p: *mut f32, n: usize);
    /// Zeros in all but the first `n` lanes.
    unsafe fn first(self, n: usize) -> Self;
    /// For the end of a loop: the lanes that are left, or all, and zeros after them.
    #[inline(always)]
    unsafe fn load_up_to(p: *const f32, n: usize) -> Self {
        if n >= Self::LANES {
            Self::load(p)
        } else {
            Self::load_part(p, n, Self::splat(0.0))
        }
    }
    /// AVX2's masked stores are slow on AMD, so not for all lanes.
    #[inline(always)]
    unsafe fn store_up_to(self, p: *mut f32, n: usize) {
        if n >= Self::LANES {
            self.store(p);
        } else {
            self.store_part(p, n);
        }
    }

    unsafe fn add(self, x: Self) -> Self;
    unsafe fn sub(self, x: Self) -> Self;
    unsafe fn mul(self, x: Self) -> Self;
    unsafe fn div(self, x: Self) -> Self;
    /// self + a * b
    unsafe fn add_product(self, a: Self, b: Self) -> Self;
    /// self - a * b
    unsafe fn sub_product(self, a: Self, b: Self) -> Self;
    /// A NaN in `self` stays, here and in `max`.
    unsafe fn min(self, x: Self) -> Self;
    unsafe fn max(self, x: Self) -> Self;
    unsafe fn abs(self) -> Self;
    /// With the signs of `x`, for a `self` that has none.
    unsafe fn or_sign(self, x: Self) -> Self;
    /// `above` where self > limit, and `other` elsewhere.
    unsafe fn if_above(self, limit: Self, above: Self, other: Self) -> Self;
    unsafe fn sum(self) -> f32;
    unsafe fn largest(self) -> f32;

    /// self * 2^k, for `shifted` = k + 1.5 * 2^23, which has k in its low bits.
    unsafe fn times_power(self, shifted: Self) -> Self;
    /// sin and cos of r + k pi / 2, given those of r, and k as above.
    unsafe fn turn(shifted: Self, sin: Self, cos: Self) -> (Self, Self);
}

/// Ones in the first `n` of 8 lanes.
#[inline(always)]
unsafe fn mask8(n: usize) -> __m256i {
    static ONES: [i32; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0];
    debug_assert!(n <= 8);
    _mm256_loadu_si256(ONES.as_ptr().add(8 - n).cast())
}

impl Vector for __m256 {
    const LANES: usize = 8;
    const ROWS: usize = 6;

    #[inline(always)]
    unsafe fn splat(x: f32) -> Self {
        _mm256_set1_ps(x)
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        _mm256_loadu_ps(p)
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        _mm256_storeu_ps(p, self)
    }
    #[inline(always)]
    unsafe fn load_part(p: *const f32, n: usize, rest: Self) -> Self {
        let mask = mask8(n);
        _mm256_blendv_ps(rest, _mm256_maskload_ps(p, mask), _mm256_castsi256_ps(mask))
    }
    #[inline(always)]
    unsafe fn store_part(self, p: *mut f32, n: usize) {
        _mm256_maskstore_ps(p, mask8(n), self)
    }
    #[inline(always)]
    unsafe fn first(self, n: usize) -> Self {
        _mm256_and_ps(self, _mm256_castsi256_ps(mask8(n)))
    }

    #[inline(always)]
    unsafe fn add(self, x: Self) -> Self {
        _mm256_add_ps(self, x)
    }
    #[inline(always)]
    unsafe fn sub(self, x: Self) -> Self {
        _mm256_sub_ps(self, x)
    }
    #[inline(always)]
    unsafe fn mul(self, x: Self) -> Self {
        _mm256_mul_ps(self, x)
    }
    #[inline(always)]
    unsafe fn div(self, x: Self) -> Self {
        _mm256_div_ps(self, x)
    }
    #[inline(always)]
    unsafe fn add_product(self, a: Self, b: Self) -> Self {
        _mm256_fmadd_ps(a, b, self)
    }
    #[inline(always)]
    unsafe fn sub_product(self, a: Self, b: Self) -> Self {
        _mm256_fnmadd_ps(a, b, self)
    }
    #[inline(always)]
    unsafe fn min(self, x: Self) -> Self {
        _mm256_min_ps(x, self)
    }
    #[inline(always)]
    unsafe fn max(self, x: Self) -> Self {
        _mm256_max_ps(x, self)
    }
    #[inline(always)]
    unsafe fn abs(self) -> Self {
        _mm256_andnot_ps(_mm256_set1_ps(-0.0), self)
    }
    #[inline(always)]
    unsafe fn or_sign(self, x: Self) -> Self {
        _mm256_or_ps(self, _mm256_and_ps(_mm256_set1_ps(-0.0), x))
    }
    #[inline(always)]
    unsafe fn if_above(self, limit: Self, above: Self, other: Self) -> Self {
        _mm256_blendv_ps(other, above, _mm256_cmp_ps::<_CMP_GT_OQ>(self, limit))
    }
    #[inline(always)]
    unsafe fn sum(self) -> f32 {
        let x = _mm_add_ps(
            _mm256_castps256_ps128(self),
            _mm256_extractf128_ps::<1>(self),
        );
        let x = _mm_add_ps(x, _mm_movehl_ps(x, x));
        _mm_cvtss_f32(_mm_add_ss(x, _mm_movehdup_ps(x)))
    }
    #[inline(always)]
    unsafe fn largest(self) -> f32 {
        let x = _mm_max_ps(
            _mm256_castps256_ps128(self),
            _mm256_extractf128_ps::<1>(self),
        );
        let x = _mm_max_ps(x, _mm_movehl_ps(x, x));
        _mm_cvtss_f32(_mm_max_ss(x, _mm_movehdup_ps(x)))
    }

    #[inline(always)]
    unsafe fn times_power(self, shifted: Self) -> Self {
        let exponent = _mm256_slli_epi32::<23>(_mm256_castps_si256(shifted));
        _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(self), exponent))
    }
    #[inline(always)]
    unsafe fn turn(shifted: Self, sin: Self, cos: Self) -> (Self, Self) {
        let k = _mm256_castps_si256(shifted);
        let odd = _mm256_castsi256_ps(_mm256_slli_epi32::<31>(k));
        // The sign is bit 1 of k for the sine, and of k + 1 for the cosine.
        let next = _mm256_add_epi32(k, _mm256_set1_epi32(1));
        let sign = _mm256_set1_ps(-0.0);
        let of_sin = _mm256_and_ps(sign, _mm256_castsi256_ps(_mm256_slli_epi32::<30>(k)));
        let of_cos = _mm256_and_ps(sign, _mm256_castsi256_ps(_mm256_slli_epi32::<30>(next)));
        (
            _mm256_xor_ps(of_sin, _mm256_blendv_ps(sin, cos, odd)),
            _mm256_xor_ps(of_cos, _mm256_blendv_ps(cos, sin, odd)),
        )
    }
}

/// The first `n` of 16 lanes.
#[inline(always)]
fn mask16(n: usize) -> __mmask16 {
    debug_assert!(n <= 16);
    ((1u32 << n) - 1) as __mmask16
}

#[inline(always)]
unsafe fn signs16(x: __m512i) -> __m512i {
    _mm512_and_si512(_mm512_set1_epi32(i32::MIN), x)
}

impl Vector for __m512 {
    const LANES: usize = 16;
    const ROWS: usize = 12;

    #[inline(always)]
    unsafe fn splat(x: f32) -> Self {
        _mm512_set1_ps(x)
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        _mm512_loadu_ps(p)
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        _mm512_storeu_ps(p, self)
    }
    #[inline(always)]
    unsafe fn load_part(p: *const f32, n: usize, rest: Self) -> Self {
        _mm512_mask_loadu_ps(rest, mask16(n), p)
    }
    #[inline(always)]
    unsafe fn store_part(self, p: *mut f32, n: usize) {
        _mm512_mask_storeu_ps(p, mask16(n), self)
    }
    #[inline(always)]
    unsafe fn first(self, n: usize) -> Self {
        _mm512_maskz_mov_ps(mask16(n), self)
    }

    #[inline(always)]
    unsafe fn add(self, x: Self) -> Self {
        _mm512_add_ps(self, x)
    }
    #[inline(always)]
    unsafe fn sub(self, x: Self) -> Self {
        _mm512_sub_ps(self, x)
    }
    #[inline(always)]
    unsafe fn mul(self, x: Self) -> Self {
        _mm512_mul_ps(self, x)
    }
    #[inline(always)]
    unsafe fn div(self, x: Self) -> Self {
        _mm512_div_ps(self, x)
    }
    #[inline(always)]
    unsafe fn add_product(self, a: Self, b: Self) -> Self {
        _mm512_fmadd_ps(a, b, self)
    }
    #[inline(always)]
    unsafe fn sub_product(self, a: Self, b: Self) -> Self {
        _mm512_fnmadd_ps(a, b, self)
    }
    #[inline(always)]
    unsafe fn min(self, x: Self) -> Self {
        _mm512_min_ps(x, self)
    }
    #[inline(always)]
    unsafe fn max(self, x: Self) -> Self {
        _mm512_max_ps(x, self)
    }
    #[inline(always)]
    unsafe fn abs(self) -> Self {
        _mm512_abs_ps(self)
    }
    #[inline(always)]
    unsafe fn or_sign(self, x: Self) -> Self {
        // The float versions of these need AVX512DQ.
        let sign = signs16(_mm512_castps_si512(x));
        _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(self), sign))
    }
    #[inline(always)]
    unsafe fn if_above(self, limit: Self, above: Self, other: Self) -> Self {
        _mm512_mask_blend_ps(_mm512_cmp_ps_mask::<_CMP_GT_OQ>(self, limit), other, above)
    }
    #[inline(always)]
    unsafe fn sum(self) -> f32 {
        _mm512_reduce_add_ps(self)
    }
    #[inline(always)]
    unsafe fn largest(self) -> f32 {
        _mm512_reduce_max_ps(self)
    }

    #[inline(always)]
    unsafe fn times_power(self, shifted: Self) -> Self {
        let exponent = _mm512_slli_epi32::<23>(_mm512_castps_si512(shifted));
        _mm512_castsi512_ps(_mm512_add_epi32(_mm512_castps_si512(self), exponent))
    }
    #[inline(always)]
    unsafe fn turn(shifted: Self, sin: Self, cos: Self) -> (Self, Self) {
        let (k, one) = (_mm512_castps_si512(shifted), _mm512_set1_epi32(1));
        let odd = _mm512_test_epi32_mask(k, one);
        let next = _mm512_add_epi32(k, one);
        let of_sin = signs16(_mm512_slli_epi32::<30>(k));
        let of_cos = signs16(_mm512_slli_epi32::<30>(next));
        let s = _mm512_castps_si512(_mm512_mask_blend_ps(odd, sin, cos));
        let c = _mm512_castps_si512(_mm512_mask_blend_ps(odd, cos, sin));
        (
            _mm512_castsi512_ps(_mm512_xor_si512(of_sin, s)),
            _mm512_castsi512_ps(_mm512_xor_si512(of_cos, c)),
        )
    }
}
