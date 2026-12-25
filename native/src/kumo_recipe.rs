//! Kumo-Tabular's preparation of query rows, with the statistics that sdm's recipe fitted on
//! the context. In float64, as there.
//!
//! Adapted from structured-data-models (Apache-2.0) and rewritten in Rust; see
//! THIRD_PARTY_NOTICES.md.

/// How one of the network's columns comes from a feature.
#[repr(C)]
pub struct Column {
    feature: usize,
    /// Null, or by category the number to read in its place; missing ones have the last.
    counts: *const f64,
    categories: usize,
    /// What a missing value becomes: NaN stays missing.
    absent: f64,
    mean: f64,
    scale: f64,
    /// 0: as it is; 1: Yeo-Johnson's power; 2: robust scale; 3: normal quantile of its rank.
    warp: usize,
    power: f64,
    warp_mean: f64,
    warp_scale: f64,
    /// Values of the context, ascending, and their ranks in 0..1.
    knots: *const f64,
    ranks: *const f64,
    knot_count: usize,
    lower: f64,
    upper: f64,
    sign: f64,
}

/// Outside of them, standardised values are cut off.
const LIMIT: f64 = 100.0;
/// The bound that robustly scaled values approach.
const SATURATION: f64 = 3.0;

impl Column {
    /// The network's input for a row of features.
    pub unsafe fn prepare(&self, features: *const f64) -> f32 {
        let given = *features.add(self.feature);
        let x = if !self.counts.is_null() {
            let category = if given.is_nan() {
                self.categories
            } else {
                given as usize
            };
            assert!(category <= self.categories);
            *self.counts.add(category)
        } else if given.is_nan() {
            self.absent
        } else {
            // sdm's tables hold float32.
            given as f32 as f64
        };
        if x.is_nan() {
            return f32::NAN;
        }
        let x = ((x - self.mean) / self.scale).clamp(-LIMIT, LIMIT);
        let x = match self.warp {
            0 => x,
            1 => {
                let x = (yeo_johnson(x, self.power) - self.warp_mean) / self.warp_scale;
                x.clamp(-f64::MAX, f64::MAX)
            }
            2 => {
                let unit = (x - self.warp_mean) / self.warp_scale / SATURATION;
                unit / (1.0 + unit * unit).sqrt() * SATURATION
            }
            _ => normal_quantile(self.rank(x)),
        };
        let slack = x.abs().ln_1p();
        // Not `clamp`, which panics where the bounds cross.
        let x = x.max(self.lower - slack).min(self.upper + slack);
        (x * self.sign) as f32
    }

    /// Between the knots, a line.
    unsafe fn rank(&self, x: f64) -> f64 {
        let knots = std::slice::from_raw_parts(self.knots, self.knot_count);
        let ranks = std::slice::from_raw_parts(self.ranks, self.knot_count);
        let last = self.knot_count - 1;
        // The context's only row had no value here.
        if knots[0].is_nan() {
            return f64::NAN;
        }
        if x <= knots[0] {
            return ranks[0];
        }
        if x >= knots[last] {
            return ranks[last];
        }
        let above = knots.partition_point(|&k| k <= x);
        let (low, high) = (knots[above - 1], knots[above]);
        let share = (x - low) / (high - low);
        ranks[above - 1] + share * (ranks[above] - ranks[above - 1])
    }
}

fn yeo_johnson(x: f64, power: f64) -> f64 {
    let log = x.abs().ln_1p();
    let exponent = if x >= 0.0 { power } else { 2.0 - power };
    let size = if exponent.abs() < f64::EPSILON {
        log
    } else {
        (exponent * log).exp_m1() / exponent
    };
    size.copysign(x)
}

/// sqrt(2 pi)
const ROOT_TAU: f64 = 2.506_628_274_631_000_7;

/// The inverse of the normal distribution, after Cephes' `ndtri`, for e^-32 < p < 1 - e^-32:
/// ranks among n rows are at least 1 / 2n from 0 and 1.
fn normal_quantile(p: f64) -> f64 {
    const TAIL: f64 = 0.135_335_283_236_612_7;
    let (q, sign) = if p > 1.0 - TAIL {
        (1.0 - p, 1.0)
    } else {
        (p, -1.0)
    };
    if q > TAIL {
        let y = q - 0.5;
        let y2 = y * y;
        let ratio = polynomial(y2, &P0) / polynomial(y2, &Q0);
        return (y + y * y2 * ratio) * ROOT_TAU;
    }
    let x = (-2.0 * q.ln()).sqrt();
    let z = 1.0 / x;
    let ratio = z * polynomial(z, &P1) / polynomial(z, &Q1);
    sign * (x - x.ln() / x - ratio)
}

/// Coefficients from the highest power down.
fn polynomial(x: f64, coefficients: &[f64]) -> f64 {
    coefficients.iter().fold(0.0, |sum, c| sum * x + c)
}

const P0: [f64; 5] = [
    -59.963_350_101_410_79,
    98.001_075_418_599_97,
    -56.676_285_746_907_03,
    13.931_260_938_727_968,
    -1.239_165_838_673_812_5,
];
const Q0: [f64; 9] = [
    1.0,
    1.954_488_583_381_417_6,
    4.676_279_128_988_815,
    86.360_242_139_089_05,
    -225.462_687_854_119_37,
    200.260_212_380_060_67,
    -82.037_225_616_833_34,
    15.905_622_512_621_17,
    -1.183_316_211_213_3,
];
const P1: [f64; 9] = [
    4.055_448_923_059_624_5,
    31.525_109_459_989_388,
    57.162_819_224_642_13,
    44.080_507_389_320_08,
    14.684_956_192_885_803,
    2.186_633_068_507_902_6,
    -0.140_256_079_171_354_5,
    -3.504_246_268_278_482e-2,
    -8.574_567_851_546_854e-4,
];
const Q1: [f64; 9] = [
    1.0,
    15.779_988_325_646_675,
    45.390_763_512_887_92,
    41.317_203_825_467_2,
    15.042_538_569_290_75,
    2.504_649_462_083_094,
    -0.142_182_922_854_787_79,
    -3.808_064_076_915_783e-2,
    -9.332_594_808_954_574e-4,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_quantiles_are_exact() {
        // By scipy.special.ndtri.
        for (p, expected) in [
            (0.5, 0.0),
            (0.3, -0.524_400_512_708_040_7),
            (0.9, 1.281_551_565_544_600_4),
            (1e-5, -4.264_890_793_922_825),
            (1.0 - 1e-5, 4.264_890_793_923_841),
        ] {
            let got = normal_quantile(p);
            assert!((got - expected).abs() < 1e-14 * 5.0, "{p}: {got}");
        }
    }
}
