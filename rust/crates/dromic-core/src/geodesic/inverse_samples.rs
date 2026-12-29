//! Geodesic between two points of an Earth-like ellipsoid without iteration.
//!
//! On the auxiliary sphere the shortest geodesic is the great circle with the same azimuths. Let
//! `omega` be the difference of the longitudes there. All other quantities are elementary functions
//! of `omega`, in particular the difference of the longitudes on the ellipsoid and the length,
//!
//! ```text
//! lambda(omega) = omega - Gamma(omega),   Gamma = e^2 S int d sigma / (1 + w),   S = sin(alpha_0),
//! s(omega) = a int w d sigma,             w^2 = 1 - e^2 cos(beta)^2,
//! ```
//!
//! with the integrals along the arc between the points. Karney (2013) solves the equation
//! `lambda(omega) = lambda_12` by Newton's method until the steps are small. Here an explicit start
//! is so close to the solution that one geodesic is enough, or two next to the antipode. There is no
//! loop and no test of convergence, and the errors have a proven bound:
//!
//! - **Start.** `omega_0 = lambda_12 + v_0`, where `v_0` contains the first terms of the expansion of
//!   `omega - lambda` in powers of `e^2`. They have a closed form on the sphere.
//! - **Length.** For fixed latitudes `d s = a S d lambda`, the first variation of the arc length.
//!   With `delta = lambda_12 - lambda(omega_0) = Gamma(omega_0) - v_0` this gives
//!
//!   ```text
//!   s_12 = a (int (w + e^2 S^2 / (1 + w)) d sigma - S v_0 + S' delta^2 / 2),
//!   ```
//!
//!   evaluated at `omega_0`. The error is of third order in `delta`.
//! - **Azimuths.** The slope of `Gamma` at `omega_0` has a closed form as well, and so has the first
//!   term `2 kappa` of its curvature. The solution is `omega_0 + tau` with
//!   `tau = u delta + kappa u (u delta)^2` and `u = 1 / (1 - Gamma'(omega_0))`.
//! - **Pairs next to the antipode** (`16 (1 + cos(sigma)) < cos(beta_1) cos(beta_2)`, less than 21
//!   degrees from it). The expansion fails there. The start is the solution of the astroid's quartic
//!   equation for a slightly shorter scale. The geodesic at this place and the same step lead to
//!   `omega_0`.
//!
//! The integrals are functions of `z = sin(beta)^2` alone, `w^2 = 1 - e^2 + e^2 z`. Polynomials in
//! `z` of degree 5 replace the integrands, and the integrals of the powers follow from a recurrence.
//! The slope needs only degree 2.
//!
//! In exact arithmetic the geodesic meets the latitude of the second point at the given longitude to
//! within `1e-17` radians, or 0.07 nanometers on the Earth, and the relative error of the length is
//! below `1e-17`, for all pairs of points and `0 < f <= 1/290` (`paper/inverse_bound.py`). Rounding
//! errors are larger. The differences of the coordinates enter without cancellation, so that short
//! lines have small relative errors. On WGS84 the computed length differs from the exact one by less
//! than 8.5 nanometers and by less than `2.5e-15` of it, for every pair of points and with all
//! rounding errors (`paper/rounding_bound.py`). The proof compiles this file with intervals in the
//! place of numbers and has to be repeated after every change of an operation.
//!
//! All formulas are symmetric in the two points, bit for bit. If the second point is more than 90
//! degrees of longitude away, they use its antipode instead, with `t = -1` in place of `t = 1`.
//! The kernels are divided into stages. Each stage runs over a block of vectors before the next one
//! starts, which leaves fewer arithmetic units idle than one long chain of operations per vector.
//! Only unoptimized builds do not inline the steps, because a single function would then need too much
//! stack.

use core::f64::consts::{FRAC_PI_4, PI};

use crate::constants::{DEG2RAD, RAD2DEG};
use crate::simd::math::{
    AzimuthRatio, arc_octant, atan2_rad_simd, cbrt_pair, norm2_pair_simd, norm2_simd, sin_deg_lean,
    sin_deg_lean_sum, sincos_deg_lean, sincos_deg_lean_sum, sincos_rad_lean, sincos_rad_simd,
};
use crate::simd::{SimdF64, SimdKernel, dispatch, dispatch_single};

use super::scalar::{
    GeodesicEllipsoid, OUT_ALL, OUT_AZIMUTH, OUT_DISTANCE, ang_diff_geod, gen_inverse_ellipsoid,
    gen_inverse_karney,
};
use super::simd::{
    AreaSeries, MODE_ALL, MODE_AZI, MODE_BOTH, MODE_DIST, MODE_DIST_AREA, MODE_DIST_SLOPES,
    MODE_SLOPES, area_simd,
};

/// Largest flattening for which the numbers of samples and terms are sufficient.
pub(crate) const MAX_FLATTENING: f64 = 1.0 / 290.0;
/// Highest degree of the polynomials in `sin(beta)^2`.
pub(crate) const DEGREE: usize = 5;
/// Pairs with `NEAR (1 + cos(sigma)) < cos(beta_1) cos(beta_2)` are next to the antipode.
const NEAR: f64 = 16.0;
/// Next to the antipode the start is closer to the solution than this, in units of the distance from
/// the antipode on the auxiliary sphere. Rounding errors can lead further away.
const REACH: f64 = 1.0 / 512.0;
/// Takes the place of the latitude difference to the antipode if it is zero. The azimuths next to a
/// vertex need a number far below the smallest distance from the antipode that can occur.
const TINY: f64 = 1e-70;
/// Shorter arcs have no result here.
const SMALL: f64 = 1e-42;
/// Relative error of the polynomial in [`InverseSeries::excess`] in exact arithmetic.
const EXCESS_ERROR: f64 = 2e-17;
/// Vectors that go through each stage together.
const BLOCK: usize = 8;
/// Lists up to this length do without stages.
pub(crate) const FEW: usize = 8;
/// Stands for the points where nothing depends on them.
const NOWHERE: Point<f64> = Point {
    lat: 0.0,
    lon: 0.0,
    s: 0.0,
    c: 0.0,
    excess: 0.0,
};

/// Shifted Chebyshev polynomials `T_n(2 z - 1)`, by powers of `z`.
const CHEBYSHEV: [[f64; 9]; 9] = {
    let mut t = [[0.0; 9]; 9];
    t[0][0] = 1.0;
    t[1][0] = -1.0;
    t[1][1] = 2.0;
    let mut n = 2;
    while n < 9 {
        let mut i = 0;
        while i <= n {
            let shifted = if i > 0 { 4.0 * t[n - 1][i - 1] } else { 0.0 };
            t[n][i] = shifted - 2.0 * t[n - 1][i] - t[n - 2][i];
            i += 1;
        }
        n += 1;
    }
    t
};

/// The coefficients of the powers of `z` from those of the powers of `1 - z`.
pub(crate) const fn powers_of_z(powers: &[f64; 9]) -> [f64; 9] {
    let mut t = [0.0; 9];
    let mut j = 9;
    while j > 0 {
        j -= 1;
        // (1 - z)^j = sum_m (-1)^m binomial(j, m) z^m
        let (mut m, mut c) = (0, powers[j]);
        while m <= j {
            t[m] += c;
            c = -c * (j - m) as f64 / (m + 1) as f64;
            m += 1;
        }
    }
    t
}

/// A polynomial of a lower degree. The best approximations take the place of the highest powers.
pub(crate) const fn shortened(mut t: [f64; 9], degree: usize) -> [f64; 9] {
    let mut n = 8;
    while n > degree {
        let c = t[n] / CHEBYSHEV[n][n];
        let mut i = 0;
        while i < n {
            t[i] -= c * CHEBYSHEV[n][i];
            i += 1;
        }
        t[n] = 0.0;
        n -= 1;
    }
    t
}

/// The powers of `1 - z` in `1 / (1 + w)` and in `w`.
pub(crate) const fn powers_of_w(e2: f64) -> [[f64; 9]; 2] {
    // 1 - w = 2 sum_j C_(j-1) (y / 4)^j, 1 / (1 + w) = sum_j C_j (y / 4)^j / 2, with the
    // Catalan numbers C_j and y = e^2 (1 - z)
    let (mut longitude, mut length) = ([0.0; 9], [0.0; 9]);
    length[0] = 1.0;
    let (mut j, mut term) = (0, 0.5);
    while j < 9 {
        longitude[j] = term;
        if j + 1 < 9 {
            length[j + 1] = -e2 * term;
        }
        term *= e2 / 4.0 * (4 * j + 2) as f64 / (j + 2) as f64;
        j += 1;
    }
    [longitude, length]
}

/// The coefficients of the powers of `z` in a polynomial of degree 5 for `1 / (1 + w)`.
pub(crate) const fn slowness(e2: f64) -> [f64; 9] {
    slowness_of_degree(e2, DEGREE)
}

/// The same for a polynomial of another degree.
pub(crate) const fn slowness_of_degree(e2: f64, degree: usize) -> [f64; 9] {
    shortened(powers_of_z(&powers_of_w(e2)[0]), degree)
}

/// Integral of a polynomial `sum_m t_m z^m`, `z = sin(beta)^2`, over the arc of a geodesic:
/// `a(chi) sigma - 2 [sin(beta) cos(beta) cos(alpha) h(z, chi)]`, `chi = cos(alpha_0)^2`.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct ArcIntegral {
    /// Coefficients of `a`.
    pub(crate) a: [f64; DEGREE + 1],
    /// Coefficient of `chi^k z^i` in the row `k` and the column `i`.
    pub(crate) h: [[f64; DEGREE]; DEGREE],
}

impl ArcIntegral {
    /// From the coefficients of the powers of `1 - z`, with a polynomial of the given degree.
    pub(crate) const fn new(powers: &[f64; 9], degree: usize) -> Self {
        Self::from_powers(powers_of_z(powers), degree)
    }

    /// From the coefficients of the powers of `z`.
    pub(crate) const fn from_powers(t: [f64; 9], degree: usize) -> Self {
        let t = shortened(t, degree);
        // J_m = int z^m = (2m - 1) / (2m) chi J_(m-1) - sin(beta)^(2m - 1) g / (2m)
        let (mut a, mut h) = ([0.0; DEGREE + 1], [[0.0; DEGREE]; DEGREE]);
        let (mut mean, mut ends) = (1.0, [0.0; DEGREE]);
        a[0] = t[0];
        let mut m = 1;
        while m <= degree {
            let ratio = (2 * m - 1) as f64 / (2 * m) as f64;
            mean *= ratio;
            a[m] = t[m] * mean;
            let mut i = 0;
            while i + 1 < m {
                ends[i] *= ratio;
                i += 1;
            }
            ends[m - 1] = 1.0 / (2 * m) as f64;
            i = 0;
            while i < m {
                h[m - 1 - i][i] = 0.5 * t[m] * ends[i];
                i += 1;
            }
            m += 1;
        }
        Self { a, h }
    }

    /// `self + e2 (1 - chi) other`, where `other` belongs to a lower degree.
    const fn plus(mut self, other: &Self, e2: f64) -> Self {
        let mut k = 0;
        while k <= DEGREE {
            self.a[k] += e2 * other.a[k];
            if k > 0 {
                self.a[k] -= e2 * other.a[k - 1];
            }
            k += 1;
        }
        k = 0;
        while k < DEGREE {
            let mut i = 0;
            while i < DEGREE {
                self.h[k][i] += e2 * other.h[k][i];
                if k > 0 {
                    self.h[k][i] -= e2 * other.h[k - 1][i];
                }
                i += 1;
            }
            k += 1;
        }
        self
    }

    /// Sum of `h` at the two end points, and the quotient of its difference and that of `z`.
    #[inline(always)]
    fn ends<S: SimdF64>(&self, chi: S, chi2: S, z: &Squares<S>) -> (S, S) {
        let [c0, c1, c2, c3, c4] = self.powers_of_z(chi, chi2);
        // z1^3 + z2^3 = both (squares - product), z1^4 + z2^4 = both times this - product squares,
        // and (z2^4 - z1^4) / (z2 - z1) = both squares
        let odd = z.squares.sub(z.product).fma(c4.fma(z.both, c3), c1);
        let even = z.squares.fma(c4.fnmadd(z.product, c2), c0.add(c0));
        let slope = c3.fma(z.squares.add(z.product), c1);
        (
            z.both.fma(odd, even),
            z.both.fma(c4.fma(z.squares, c2), slope),
        )
    }

    /// The coefficients of the powers of `z` in `h`, which all points of a geodesic share.
    #[inline(always)]
    pub(crate) fn powers_of_z<S: SimdF64>(&self, chi: S, chi2: S) -> [S; DEGREE] {
        let h = &self.h;
        let c0 = chi2.fma(
            chi2.fma(
                S::splat(h[4][0]),
                chi.fma(S::splat(h[3][0]), S::splat(h[2][0])),
            ),
            chi.fma(S::splat(h[1][0]), S::splat(h[0][0])),
        );
        let c1 = chi2.fma(
            chi.fma(S::splat(h[3][1]), S::splat(h[2][1])),
            chi.fma(S::splat(h[1][1]), S::splat(h[0][1])),
        );
        let c2 = chi2.fma(
            S::splat(h[2][2]),
            chi.fma(S::splat(h[1][2]), S::splat(h[0][2])),
        );
        let c3 = chi.fma(S::splat(h[1][3]), S::splat(h[0][3]));
        [c0, c1, c2, c3, S::splat(h[0][4])]
    }

    /// `a(chi)`.
    #[inline(always)]
    pub(crate) fn mean<S: SimdF64>(&self, chi: S, chi2: S) -> S {
        let c = &self.a;
        let c01 = chi.fma(S::splat(c[1]), S::splat(c[0]));
        let c23 = chi.fma(S::splat(c[3]), S::splat(c[2]));
        let c45 = chi.fma(S::splat(c[5]), S::splat(c[4]));
        chi2.fma(chi2.fma(c45, c23), c01)
    }
}

/// `c[0] + c[1] x + ... + c[4] x^4`.
#[inline(always)]
pub(crate) fn quartic<S: SimdF64>(x: S, c: &[S; DEGREE]) -> S {
    let x2 = x.mul(x);
    x2.fma(x2.fma(c[4], x.fma(c[3], c[2])), x.fma(c[1], c[0]))
}

/// Constants of the inverse problem on one ellipsoid.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct InverseSeries {
    pub(crate) a: f64,
    f: f64,
    /// `1 - f`
    pub(crate) f1: f64,
    pub(crate) e2: f64,
    /// `((1 - e^2 z)^(-1/2) - 1) / z` for `z = sin(phi)^2`
    pub(crate) excess: [f64; DEGREE + 1],
    /// `a pi / 4` as the sum of two numbers.
    pub(crate) octant: [f64; 2],
    /// Integral of `1 / (1 + w)`.
    pub(crate) longitude: ArcIntegral,
    /// The same with an error of about `1e-9`, for the slope.
    pub(crate) slope: ArcIntegral,
    /// Integral of `w + e^2 S^2 / (1 + w)`. The constant term of `a` is 1.
    pub(crate) length: ArcIntegral,
    /// Integral of `e'^2 z / (1 + e'^2 z)^(1/2)` for the reduced length.
    pub(crate) reduced: ArcIntegral,
    /// `e'^2 = e^2 / (1 - f)^2`
    pub(crate) ep2: f64,
}

impl InverseSeries {
    /// WGS84.
    pub(crate) const WGS84: Self = Self::with_flattening(6_378_137.0, 1.0 / 298.257_223_563);

    /// The same as [`Self::new`] without the sphere, which has closed formulas.
    pub(crate) const fn of_spheroid(a: f64, f: f64) -> Option<Self> {
        if f > 0.0 { Self::new(a, f) } else { None }
    }

    /// `(1 - e^2 sin(phi)^2)^(-1/2) - 1` from the sine of the latitude.
    #[inline(always)]
    fn excess<S: SimdF64>(&self, sine: S) -> S {
        let c = &self.excess;
        let z = sine.mul(sine);
        let pair = |k: usize| z.fma(S::splat(c[k + 1]), S::splat(c[k]));
        let z2 = z.mul(z);
        z.mul(z2.fma(z2.fma(pair(4), pair(2)), pair(0)))
            .approximates(sine, 1.0, EXCESS_ERROR)
    }

    /// `(1 - f) (1 + excess) x` with little more than one rounding error.
    #[inline(always)]
    fn reduce<S: SimdF64>(&self, x: S, excess: S) -> S {
        x.fma(excess.fma(S::splat(self.f1), S::splat(-self.f)), x)
    }

    /// The formulas hold for the sphere and for oblate ellipsoids as flat as the Earth.
    pub(crate) const fn new(a: f64, f: f64) -> Option<Self> {
        if f >= 0.0 && f <= MAX_FLATTENING {
            Some(Self::with_flattening(a, f))
        } else {
            None
        }
    }

    pub(crate) const fn with_flattening(a: f64, f: f64) -> Self {
        let e2 = f * (2.0 - f);
        let [longitude, length] = powers_of_w(e2);
        // (1 + y)^(-1/2) = sum_j binomial(-1/2, j) y^j
        let ep2 = e2 / ((1.0 - f) * (1.0 - f));
        let mut reduced = [0.0; 9];
        let (mut j, mut term) = (1, ep2);
        while j < 9 {
            reduced[j] = term;
            term *= -ep2 * (2 * j - 1) as f64 / (2 * j) as f64;
            j += 1;
        }
        // (1 - x)^(-1/2) - 1 = sum_j binomial(2 j, j) (x / 4)^j, j > 0
        let mut excess = [0.0; 9];
        let (mut j, mut term) = (0, 0.5 * e2);
        while j < 9 {
            excess[j] = term;
            j += 1;
            term *= e2 * (2 * j + 1) as f64 / (2 * j + 2) as f64;
        }
        let excess = shortened(excess, DEGREE);
        // The exact product of a and pi / 4 (Dekker)
        const SPLIT: f64 = 134_217_729.0;
        const REST: f64 = 3.061_616_997_868_383e-17;
        let hi = a * FRAC_PI_4;
        let (a_hi, p_hi) = (
            SPLIT * a - (SPLIT * a - a),
            SPLIT * FRAC_PI_4 - (SPLIT * FRAC_PI_4 - FRAC_PI_4),
        );
        let (a_lo, p_lo) = (a - a_hi, FRAC_PI_4 - p_hi);
        let lo = ((a_hi * p_hi - hi) + a_hi * p_lo + a_lo * p_hi) + a_lo * p_lo + a * REST;
        Self {
            a,
            f,
            f1: 1.0 - f,
            e2,
            excess: [
                excess[0], excess[1], excess[2], excess[3], excess[4], excess[5],
            ],
            octant: [hi, lo],
            longitude: ArcIntegral::new(&longitude, 5),
            slope: ArcIntegral::new(&longitude, 2),
            length: ArcIntegral::new(&length, 5).plus(&ArcIntegral::new(&longitude, 4), e2),
            reduced: ArcIntegral::from_powers(reduced, 5),
            ep2,
        }
    }
}

/// `((1 - t)^(-1/2) - 1) / t` for `|t| <= 0.016`.
#[inline(always)]
fn root_series<S: SimdF64>(t: S) -> S {
    let t2 = t.mul(t);
    let c12 = t.fma(S::splat(3.0 / 8.0), S::splat(0.5));
    let c34 = t.fma(S::splat(35.0 / 128.0), S::splat(5.0 / 16.0));
    let c56 = t.fma(S::splat(231.0 / 1024.0), S::splat(63.0 / 256.0));
    let c78 = t.fma(S::splat(6435.0 / 32_768.0), S::splat(429.0 / 2048.0));
    let high = t2.fma(t2.fma(c78, c56), c34);
    t2.fma(high, c12)
}

/// `(1 - t)^(-1/2)` for `|t| <= 0.016`.
#[inline(always)]
fn inverse_root<S: SimdF64>(t: S) -> S {
    t.fma(root_series(t), S::splat(1.0))
        .approximates(t, 0.016, 1.4e-17)
}

/// `arcsin(d)` for `|d| <= 0.012`.
#[inline(always)]
fn arcsin_small<S: SimdF64>(d: S) -> S {
    let w = d.mul(d);
    let c = w.fma(S::splat(15.0 / 336.0), S::splat(3.0 / 40.0));
    d.mul(w)
        .fma(w.fma(c, S::splat(1.0 / 6.0)), d)
        .approximates(d, 0.012, 1.4e-17)
}

/// `(sin(v), 1 - cos(v))` for `|v| <= 0.012`.
#[inline(always)]
pub(crate) fn rotation<S: SimdF64>(v: S) -> (S, S) {
    let w = v.mul(v);
    let s = w.fma(
        w.fma(S::splat(-1.0 / 5040.0), S::splat(1.0 / 120.0)),
        S::splat(-1.0 / 6.0),
    );
    let c = w.fma(
        w.fma(S::splat(1.0 / 720.0), S::splat(-1.0 / 24.0)),
        S::splat(0.5),
    );
    (
        v.mul(w).fma(s, v).approximates(v, 0.012, 1.2e-21),
        w.mul(c).approximates(v, 0.012, 1.5e-16),
    )
}

/// `b - a` as the exact sum of two numbers.
#[inline(always)]
pub(crate) fn difference<S: SimdF64>(a: S, b: S) -> (S, S) {
    let d = b.sub(a);
    let v = d.sub(b);
    (d, b.sub(d.sub(v)).sub(a.add(v)))
}

/// One point, or a vector of points, with everything that depends on the point alone.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Point<S> {
    /// Coordinates in degrees
    pub(crate) lat: S,
    pub(crate) lon: S,
    /// Sine and cosine of the reduced latitude
    pub(crate) s: S,
    pub(crate) c: S,
    /// `(1 - e^2 sin(phi)^2)^(-1/2) - 1`
    pub(crate) excess: S,
}

impl<S: SimdF64> Point<S> {
    /// Latitudes beyond the poles make the results invalid.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) fn new(lat: S, lon: S, series: &InverseSeries) -> Self {
        let size = lat.abs();
        let high = size.cmp_gt(S::splat(45.0));
        let (s, c) = sincos_deg_lean(S::select(high, S::splat(90.0).sub(size), size));
        let y = S::select(high, c, s).copysign(lat);
        let x = S::select(high, s, c);
        let x = S::select(size.cmp_le(S::splat(90.0)), x, S::splat(f64::NAN));
        let excess = series.excess(y);
        // (1 - f) r y and r x, with little more than one rounding error each
        Self {
            lat,
            lon,
            s: series.reduce(y, excess),
            c: x.fma(excess, x),
            excess,
        }
    }

    /// `r = (1 - e^2 sin(phi)^2)^(-1/2)`.
    #[inline(always)]
    fn r(&self) -> S {
        S::splat(1.0).add(self.excess)
    }

    /// `sin(beta_2 -+ beta_1) = (1 - f) r1 r2 sin(phi_2 -+ phi_1)` from the last sine.
    #[inline(always)]
    pub(crate) fn sine_of_reduced(&self, other: &Self, sine: S, series: &InverseSeries) -> S {
        let (a, b) = (self.excess, other.excess);
        series.reduce(sine, a.fma(b, a.add(b)))
    }

    /// The same point in all lanes.
    #[inline(always)]
    pub(crate) fn splat(p: &Point<f64>) -> Self {
        Self {
            lat: S::splat(p.lat),
            lon: S::splat(p.lon),
            s: S::splat(p.s),
            c: S::splat(p.c),
            excess: S::splat(p.excess),
        }
    }
}

/// [`Point::new`] for a single point, with the same result bit for bit.
pub(crate) fn single_point(lat: f64, lon: f64, series: &InverseSeries) -> Point<f64> {
    struct Kernel<'a>(f64, f64, &'a InverseSeries);
    impl SimdKernel for Kernel<'_> {
        type Output = Point<f64>;

        #[inline(always)]
        fn run<S: SimdF64>(self) -> Point<f64> {
            let p = Point::new(S::splat(self.0), S::splat(self.1), self.2);
            Point {
                lat: self.0,
                lon: self.1,
                s: first(p.s),
                c: first(p.c),
                excess: first(p.excess),
            }
        }
    }
    dispatch_single(Kernel(lat, lon, series))
}

/// The first lane.
#[inline(always)]
pub(crate) fn first<S: SimdF64>(x: S) -> f64 {
    let mut out = [0.0; 8];
    x.store_unaligned(&mut out);
    out[0]
}

/// Symmetric functions of `z1 = sin(beta_1)^2` and `z2 = sin(beta_2)^2`.
#[derive(Copy, Clone)]
pub(crate) struct Squares<S> {
    /// `z1 + z2`, `z1^2 + z2^2`, and `z1 z2`
    pub(crate) both: S,
    pub(crate) squares: S,
    pub(crate) product: S,
}

impl<S: SimdF64> Squares<S> {
    #[inline(always)]
    fn new(pair: &Pair<S>) -> Self {
        let (z1, z2) = (pair.z1, pair.z2);
        // The symmetric form of the squares keeps the results the same for the two points in the
        // other order, bit for bit
        let (both, product) = (z1.add(z2), z1.mul(z2));
        Self {
            both,
            squares: both.fmsub(both, product.add(product)),
            product,
        }
    }
}

/// What all great circles through the latitudes of two points share. The quantities belong to the
/// first point and to the second one (`t = 1`) or its antipode (`t = -1`).
#[derive(Copy, Clone)]
pub(crate) struct Pair<S> {
    /// Difference of the longitudes in degrees, whose sign is that of the azimuths
    pub(crate) degrees: S,
    /// Degrees between `lambda` and 90, positive where `t cos(lambda)` is, as the sum of two numbers
    pub(crate) quarter: [S; 2],
    pub(crate) t: S,
    /// `c1 c2`, `t s1 s2`, `t s1 c2`, `c1 s2`
    pub(crate) b: S,
    pub(crate) ss: S,
    pub(crate) sc: S,
    pub(crate) cs: S,
    /// `cos(beta_2 - t beta_1)` and `sin(beta_2 - t beta_1)`
    pub(crate) sum: S,
    pub(crate) near: S,
    pub(crate) c1: S,
    pub(crate) c2: S,
    /// `s1^2`, `s2^2`
    pub(crate) z1: S,
    pub(crate) z2: S,
    /// `sin(lambda)` and `1 - t cos(lambda)`
    pub(crate) sin: S,
    pub(crate) versine: S,
}

/// The start `omega_0 = lambda + v0`, and the arc for `omega = lambda`.
#[derive(Copy, Clone)]
pub(crate) struct Start<S> {
    /// `sin(sigma)` and `t cos(sigma)`
    pub(crate) sin: S,
    pub(crate) cos: S,
    /// `sigma = k pi / 4 + r`, and their sum
    pub(crate) k: S,
    pub(crate) r: S,
    pub(crate) sigma: S,
    pub(crate) v0: S,
    /// Derivative of `omega` with respect to `lambda`
    pub(crate) stretch: S,
}

/// Great circle for one value of `omega`.
#[derive(Copy, Clone)]
pub(crate) struct Circle<S> {
    /// `sin(sigma)`, its reciprocal, and `t cos(sigma)`
    pub(crate) sin: S,
    pub(crate) inv: S,
    pub(crate) cos: S,
    /// `sin(alpha_0)`, and `cos(alpha_0)^2`
    pub(crate) sin0: S,
    pub(crate) chi: S,
    /// Derivative of `sin(alpha_0)` with respect to `omega`
    pub(crate) rate: S,
    /// `t (s2 g2 - s1 g1)`, and `t (s1 g1 + s2 g2) (s2^2 - s1^2)`, with `g = cos(beta) cos(alpha)`
    pub(crate) step: S,
    pub(crate) twist: S,
    /// Length of the arc beyond that of the neighboring circle
    pub(crate) more: S,
}

/// The geodesic at `omega_0`.
#[derive(Copy, Clone)]
pub(crate) struct Sample<S> {
    /// `sin(omega)`, `cos(omega)`, and `1 - t cos(omega)`
    pub(crate) sin: S,
    pub(crate) cos: S,
    pub(crate) versine: S,
    /// `t (cos(lambda) - cos(omega))`
    pub(crate) turn: S,
    pub(crate) circle: Circle<S>,
    pub(crate) sigma: S,
    /// The integral in `Gamma` with a few digits
    pub(crate) rough: S,
}

/// `sin(sigma)` times the sine and the cosine of the azimuths, and `1 - t cos(omega)`.
#[derive(Copy, Clone)]
struct Ends<S> {
    y1: S,
    x1: S,
    y2: S,
    x2: S,
    versine: S,
}

/// `Gamma` from its integral.
#[inline(always)]
fn gamma<S: SimdF64>(c: &Circle<S>, integral: S, series: &InverseSeries) -> S {
    S::splat(series.e2).mul(c.sin0).mul(integral)
}

impl<S: SimdF64> Pair<S> {
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) fn new(p: &Point<S>, q: &Point<S>, series: &InverseSeries) -> Self {
        let (one, half) = (S::splat(1.0), S::splat(0.5));
        let (d, lo) = difference(p.lon, q.lon);
        let turns = d.mul(S::splat(1.0 / 360.0)).round_ties_even();
        let degrees = turns.fnmadd(S::splat(360.0), d);
        // Half of it, or the rest to 90 degrees
        let h = degrees.abs().mul(half);
        let back = h.cmp_gt(S::splat(45.0));
        let t = S::select(back, S::splat(-1.0), one);
        let x = S::select(back, S::splat(90.0).sub(h), h);
        let x_lo = lo.mul(half.copysign(degrees)).mul(t);
        let (small, other) = sincos_deg_lean_sum(x, x_lo);
        // Fails only for longitudes of many revolutions, where lo is no longer tiny
        let size = lo.mul(S::splat(1e14)).fma(lo, h);
        let small = S::select(size.cmp_le(S::splat(91.0)), small, S::splat(f64::NAN));
        let twice = small.add(small);

        // Small differences of the latitudes enter without cancellation
        let sc = t.mul(p.s.mul(q.c));
        let cs = p.c.mul(q.s);
        let angle = t.fnmadd(p.lat, q.lat);
        let limit = S::splat(45.0);
        let sine = sin_deg_lean(angle.max(limit.neg()).min(limit));
        let near = S::select(
            angle.abs().cmp_le(limit),
            p.sine_of_reduced(q, sine, series),
            cs.sub(sc),
        );
        let b = p.c.mul(q.c);
        let ss = t.mul(p.s.mul(q.s));
        Self {
            degrees,
            quarter: [S::splat(90.0).sub(x.add(x)), x_lo.add(x_lo).neg()],
            t,
            b,
            ss,
            sc,
            cs,
            sum: b.add(ss),
            near,
            c1: p.c,
            c2: q.c,
            z1: p.s.mul(p.s),
            z2: q.s.mul(q.s),
            sin: twice.mul(other),
            versine: twice.mul(small),
        }
    }

    /// `sin(beta_2)^2 - sin(beta_1)^2 = sin(beta_2 - beta_1) sin(beta_2 + beta_1)`.
    #[inline(always)]
    fn rise(&self) -> S {
        self.near.mul(self.cs.add(self.sc))
    }

    /// `cos(omega)`.
    #[inline(always)]
    fn cosine(&self, versine: S) -> S {
        self.t.fnmadd(versine, self.t)
    }

    /// `sin(sigma)^2` and `t cos(sigma)`.
    #[inline(always)]
    fn arc(&self, versine: S) -> (S, S) {
        let w = self.b.mul(versine);
        let cos = self.sum.sub(w);
        (w.fma(self.sum.add(cos), self.near.mul(self.near)), cos)
    }

    /// `t (s2 g2 - s1 g1)`, and `t g1 g2 sin(sigma)`, for `inv = 1 / sin(sigma)`.
    #[inline(always)]
    fn step(&self, versine: S, sin: S, inv: S) -> (S, S) {
        let x1 = self.sc.fma(versine, self.near);
        let x2 = self.cs.fnmadd(versine, self.near);
        let product = self.b.mul(inv).mul(x1.mul(x2));
        (self.ss.fnmadd(sin, product), product)
    }

    /// Derivative of `S` with respect to `omega`, `g1 g2 / sin(sigma)`, from the product in
    /// [`Self::step`]. Next to the antipode it has a small relative error, too.
    #[inline(always)]
    fn rate(&self, product: S, inv: S) -> S {
        self.t.mul(product).mul(inv.mul(inv))
    }

    /// The start, and the pairs next to the antipode.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) fn start(&self, series: &InverseSeries) -> (Start<S>, S::Mask) {
        let (one, half, three) = (S::splat(1.0), S::splat(0.5), S::splat(3.0));
        let e = S::splat(0.5 * series.e2);
        let t = self.t;
        let back = t.cmp_lt(S::splat(0.0));
        let (square, cos_t) = self.arc(self.versine);
        let sin = square.sqrt();
        let inv = one.div(sin);
        let (k, r) = arc_octant(sin, cos_t);
        let k = S::select(back, S::splat(4.0).sub(k), k);
        let r = t.mul(r);
        let sigma = k.fma(S::splat(FRAC_PI_4), r);
        let cos = t.mul(cos_t);

        // S and its derivatives with respect to omega
        let (step, product) = self.step(self.versine, sin, inv);
        let s = self.b.mul(inv).mul(self.sin);
        let ss = s.mul(s);
        let s1 = self.rate(product, inv);
        let s2 = s.mul(three.mul(s1).fma(cos.mul(inv), one.sub(ss))).neg();
        // S sigma and its derivatives
        let q = s.mul(sigma);
        let q1 = s1.fma(sigma, ss);
        let q2 = s2.fma(sigma, three.mul(s.mul(s1)));
        // int sin(beta)^2 d sigma
        let sines = half.mul(one.sub(ss).fmsub(sigma, t.mul(step)));

        let first = e.mul(half.mul(e).fma(s.mul(sigma.sub(sines)), q));
        let slope = e.mul(q1);
        let stretch = one.add(slope);
        let curve = half.mul(e.mul(q)).mul(e.mul(q2));
        let v0 = first.mul(stretch.add(slope.fma(slope, curve)));
        // On the sphere omega and lambda are equal
        let factor = S::splat(if series.e2 > 0.0 { NEAR } else { f64::INFINITY });
        // 1 + cos(sigma) = sin(sigma)^2 / (1 - cos(sigma)), which keeps its digits near the poles
        let near = S::mask_and(back, factor.mul(square).cmp_lt(self.b.mul(one.add(cos_t))));
        let start = Start {
            sin,
            cos: cos_t,
            k,
            r,
            sigma,
            v0,
            stretch,
        };
        (start, near)
    }

    /// The great circle for `1 - t cos(omega) = versine`, next to an arc with the sine and the
    /// cosine `from`. Both have to come from the same data.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn circle(&self, versine: S, sine: S, [sin, inv, cos]: [S; 3], from: [S; 2]) -> Circle<S> {
        let sin0 = self.b.mul(inv).mul(sine);
        let (step, product) = self.step(versine, sin, inv);
        let rise = self.rise();
        Circle {
            sin,
            inv,
            cos,
            sin0,
            chi: sin0.fnmadd(sin0, S::splat(1.0)),
            rate: self.rate(product, inv),
            step,
            // s1 g1 + s2 g2 = (s2^2 - s1^2) cot(sigma)
            twist: rise.mul(rise.mul(cos.mul(inv))),
            more: self
                .t
                // The arcs differ by less than omega, whose difference is at most 0.0112
                .mul(arcsin_small(
                    sin.fmsub(from[1], cos.mul(from[0])).at_most(0.0112),
                )),
        }
    }

    /// The integral in `Gamma` with a few digits.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn rough(&self, c: &Circle<S>, sigma: S, series: &InverseSeries) -> S {
        let table = &series.slope;
        let (a, h) = (&table.a, &table.h);
        let chi = c.chi;
        let mean = chi.fma(chi.fma(S::splat(a[2]), S::splat(a[1])), S::splat(a[0]));
        let high = S::splat(h[0][1]);
        let low = chi.fma(S::splat(2.0 * h[1][0]), S::splat(2.0 * h[0][0]));
        let sum = high.fma(self.z1.add(self.z2), low);
        let ends = c.step.fma(sum, c.twist.mul(high));
        mean.fmsub(sigma, self.t.mul(ends))
    }

    /// The integral in `Gamma`.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn exact(&self, c: &Circle<S>, sigma: S, series: &InverseSeries) -> S {
        let chi2 = c.chi.mul(c.chi);
        let table = &series.longitude;
        let z = Squares::new(self);
        let (sum, slope) = table.ends(c.chi, chi2, &z);
        let ends = c.step.fma(sum, c.twist.mul(slope));
        table.mean(c.chi, chi2).fmsub(sigma, self.t.mul(ends))
    }

    /// The geodesic at `omega_0`.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) fn sample(&self, start: &Start<S>, series: &InverseSeries) -> Sample<S> {
        let cl = self.cosine(self.versine);
        let (sv, vv) = rotation(start.v0);
        let sin = self.sin.add(cl.fmsub(sv, self.sin.mul(vv)));
        let turn = self.sin.fma(sv, cl.mul(vv));
        let versine = self.t.fma(turn, self.versine);
        let (square, cos) = self.arc(versine);
        let root = square.sqrt();
        let inv = S::splat(1.0).div(root);
        let circle = self.circle(versine, sin, [root, inv, cos], [start.sin, start.cos]);
        let sigma = start.sigma.add(circle.more);
        Sample {
            sin,
            cos: cl.sub(turn),
            versine,
            turn: self.t.mul(turn),
            circle,
            sigma,
            rough: self.rough(&circle, sigma, series),
        }
    }

    /// Length of the geodesic between the points from the one at `omega_0`.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) fn length(&self, start: &Start<S>, o: &Sample<S>, series: &InverseSeries) -> S {
        let half = S::splat(0.5);
        let (t, c) = (self.t, &o.circle);
        let (chi, chi2) = (c.chi, c.chi.mul(c.chi));
        let table = &series.length;
        let z = Squares::new(self);
        let (sum, slope) = table.ends(chi, chi2, &z);
        let ends = c.step.fma(sum, c.twist.mul(slope));
        // The constant term of the mean, 1, is left out here
        let a = &table.a;
        let mean = chi.mul(chi2.fma(
            chi2.fma(S::splat(a[5]), chi.fma(S::splat(a[4]), S::splat(a[3]))),
            chi.fma(S::splat(a[2]), S::splat(a[1])),
        ));
        // Second variation, with the derivative of sin(alpha_0)
        let delta = gamma(c, o.rough, series).sub(start.v0);
        let second = half.mul(c.rate.mul(start.stretch)).mul(delta.mul(delta));
        // Everything beyond the arc k pi / 4 + r, in units of a
        let more = c.more.add(
            mean.fmsub(o.sigma, t.mul(ends))
                .add(c.sin0.fnmadd(start.v0, second)),
        );
        let a = S::splat(series.a);
        let [hi, lo] = series.octant;
        let part = a.fma(more, start.k.mul(S::splat(lo)));
        start.k.fma(S::splat(hi), a.fma(start.r, part))
    }

    /// `1 / (1 - d Gamma / d omega)`, and half of the first term of `d^2 Gamma / d omega^2` times it,
    /// for the great circle `c` and the integral `whole` in `Gamma`.
    #[inline(always)]
    fn slope(&self, c: &Circle<S>, sigma: S, whole: S, series: &InverseSeries) -> (S, S) {
        let (half, one, three) = (S::splat(0.5), S::splat(1.0), S::splat(3.0));
        let (s, chi, s1) = (c.sin0, c.chi, c.rate);
        let cot = self.t.mul(c.cos).mul(c.inv);
        // Derivative of chi = 1 - S^2
        let chi1 = S::splat(-2.0).mul(s.mul(s1));
        // Differences of sin(beta) g and sin(beta)^3 g between the ends, g = cos(beta) cos(alpha)
        let (z1, z2) = (self.z1, self.z2);
        let z = z1.add(z2);
        let first = self.t.mul(c.step);
        let third = half.mul(z.fma(first, self.t.mul(c.twist)));
        // 2 int sin(beta)^2 and its derivative, and the derivative of 8/3 int sin(beta)^4
        let two = chi.fmsub(sigma, first);
        let two1 = chi1.fma(sigma, s.mul(first.fma(cot, chi.add(z))));
        let squares = z1.fma(z1, z2.mul(z2));
        let four1 = chi1.fma(
            two,
            chi.fma(
                two1,
                S::splat(2.0 / 3.0).mul(s).mul(third.fma(cot, squares)),
            ),
        );
        let a = &series.slope.a;
        let rise = S::splat(a[0]).fma(s, S::splat(a[1]).fma(two1, S::splat(a[2]).mul(four1)));
        let slope = S::splat(series.e2).fnmadd(s1.fma(whole, s.mul(rise)), one);
        let u = one.div(slope);
        // Second derivative of S sigma
        let s2 = s.mul(three.mul(s1).fma(cot, chi)).neg();
        let q2 = s2.fma(sigma, three.mul(s.mul(s1)));
        (u, S::splat(0.25 * series.e2).mul(q2).mul(u))
    }

    /// `tau = omega - omega_0` of the solution, from the integral in `Gamma(omega_0)`.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn shift(&self, start: &Start<S>, o: &Sample<S>, whole: S, series: &InverseSeries) -> S {
        let (u, curve) = self.slope(&o.circle, o.sigma, whole, series);
        let tau = gamma(&o.circle, whole, series).sub(start.v0).mul(u);
        curve.fma(tau.mul(tau), tau)
    }

    /// Both ends of the geodesic for `omega = omega_0 + tau`, with small errors of the azimuths.
    ///
    /// The half angles in [`Self::new`] keep the digits of small differences. If the longitudes
    /// differ by about 90 degrees, the cosine from there has smaller errors.
    #[inline(always)]
    fn ends_beyond(&self, o: &Sample<S>, tau: S) -> Ends<S> {
        let mut ends = self.ends(o, tau);
        let far = ends.versine.cmp_gt(S::splat(0.5));
        // t cos(omega) = t cos(lambda) - turn
        let turn = o.sin.fma(tau, o.cos.mul(S::splat(0.5).mul(tau.mul(tau))));
        let turn = self.t.fma(turn, o.turn);
        let cos = sin_deg_lean_sum(self.quarter[0], self.quarter[1]).sub(turn);
        ends.x1 = S::select(far, self.sc.fnmadd(cos, self.cs), ends.x1);
        let x2 = self.t.mul(self.cs.fmsub(cos, self.sc));
        ends.x2 = S::select(far, x2, ends.x2);
        ends
    }

    /// Both ends of the geodesic for `omega = omega_0 + tau`.
    #[inline(always)]
    fn ends(&self, o: &Sample<S>, tau: S) -> Ends<S> {
        let half = S::splat(0.5);
        let t2 = half.mul(tau.mul(tau));
        // It is not negative, except for rounding errors
        let sin = o.sin.add(o.cos.fmsub(tau, o.sin.mul(t2))).abs();
        let versine = self.t.fma(o.sin.fma(tau, o.cos.mul(t2)), o.versine);
        Ends {
            y1: self.c2.mul(sin),
            x1: self.sc.fma(versine, self.near),
            y2: self.c1.mul(sin),
            x2: self.t.mul(self.cs.fnmadd(versine, self.near)),
            versine,
        }
    }

    /// Azimuths in degrees.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn azimuths<const MODE: u8>(&self, e: &Ends<S>) -> [S; 2] {
        let west = self.degrees.cmp_lt(S::splat(0.0));
        let first = AzimuthRatio::new(e.y1, e.x1, west);
        let second = AzimuthRatio::new(e.y2, e.x2, west);
        let inv = AzimuthRatio::reciprocals(&first, &second);
        let azi2 = if MODE == MODE_AZI {
            S::splat(0.0)
        } else {
            second.degrees(inv[1])
        };
        [first.degrees(inv[0]), azi2]
    }

    /// Arc length in degrees, reduced length, and the geodesic scales in both directions
    /// (Karney 2013, Eqs. (38) to (40)), without small differences of large terms.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn scales(&self, e: &Ends<S>, p: &Point<S>, q: &Point<S>, series: &InverseSeries) -> [S; 4] {
        let (zero, one) = (S::splat(0.0), S::splat(1.0));
        let t = self.t;
        let (square, cos_t) = self.arc(e.versine);
        let sin = square.sqrt();
        let inv = one.div(sin);
        let (k, r) = arc_octant(sin, cos_t);
        let k = S::select(t.cmp_lt(zero), S::splat(4.0).sub(k), k);
        let r = t.mul(r);
        let sigma = k.fma(S::splat(FRAC_PI_4), r);
        let cos = t.mul(cos_t);

        let sin0 = self.c1.mul(e.y1).mul(inv);
        let chi = sin0.fnmadd(sin0, one);
        let chi2 = chi.mul(chi);
        let table = &series.reduced;
        let z = Squares::new(self);
        let (sum, slope) = table.ends(chi, chi2, &z);
        let (step, _) = self.step(e.versine, sin, inv);
        let rise = self.rise();
        let twist = rise.mul(rise.mul(cos_t.mul(inv)));
        let ends = step.fma(sum, twist.mul(slope));
        let j = table.mean(chi, chi2).fmsub(sigma, t.mul(ends));

        // g = cos(beta) cos(alpha) at both ends. On the equator all products with it are zero.
        let g1 = self.c1.mul(e.x1).mul(inv);
        let g2 = self.c2.mul(e.x2).mul(inv);
        let chi = g1.fma(g1, self.z1).max(S::splat(1e-200));
        let (r1, r2) = (p.r(), q.r());
        let r12 = r1.mul(r2);
        let inv = one.div(chi.mul(r12));
        // r2 - r1
        let rise = S::splat(series.ep2)
            .mul(self.near)
            .mul(self.sc.add(self.cs))
            .div(r1.add(r2));
        let more = p.s.mul(g2).mul(rise).sub(g1.mul(g2).mul(j));
        let reduced = S::splat(series.a * series.f1).mul(r2.fma(sin, more.mul(inv.mul(r12))));
        let both = p.s.mul(q.s).mul(rise);
        let there = both.sub(p.s.mul(g2).mul(j)).mul(r2.mul(inv));
        let back = both.sub(q.s.mul(g1).mul(j)).mul(r1.mul(inv));
        [
            k.fma(S::splat(45.0), r.mul(S::splat(RAD2DEG))),
            reduced,
            cos.add(there),
            cos.sub(back),
        ]
    }

    /// Area between the geodesic and the equator. It is not known if the geodesic follows a meridian
    /// over a pole.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn area(&self, e: &Ends<S>, p: [S; 2], ell: &GeodesicEllipsoid) -> (S, S::Mask) {
        let (zero, one) = (S::splat(0.0), S::splat(1.0));
        let (square, cos) = self.arc(e.versine);
        let sin = square.sqrt();
        let inv = one.div(sin);
        let sin0 = self.c1.mul(e.y1).mul(inv);
        // cos(beta) cos(alpha) at both ends. On the equator they and the area are zero.
        let g1 = self.c1.mul(e.x1).mul(inv);
        let g2 = self.c2.mul(e.x2).mul(inv);
        let cos0 = p[0].fma(p[0], g1.mul(g1)).sqrt();
        let equator = cos0.cmp_lt(S::splat(1e-100));
        let (ssig1, csig1, ssig2, csig2) = norm2_pair_simd(
            S::select(equator, one, p[0]),
            g1,
            S::select(equator, one, p[1]),
            g2,
        );
        let total = area_simd(
            [sin0, cos0],
            [ssig1, csig1, ssig2, csig2],
            [sin, self.t.mul(cos)],
            &AreaSeries::new(ell),
        );
        let total = S::select(equator, zero, total);
        let west = self.degrees.cmp_lt(zero);
        let same = S::mask_and(self.sin.cmp_eq(zero), self.t.cmp_gt(zero));
        (
            S::select(west, total.neg(), total).add(zero),
            S::mask_or(sin0.cmp_ne(zero), same),
        )
    }
}

/// Largest root `mu` of `mu^4 + 2 mu^3 + (1 - x^2 - y^2) mu^2 - 2 y^2 mu - y^2 = 0` for `y > 0`, the
/// distance from the antipode that belongs to the point `(x, y)` in units of the astroid
/// (Karney 2013, Eq. (55)). It needs only a few correct digits.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn astroid<S: SimdF64>(x: S, y: S) -> S {
    let (zero, one, two) = (S::splat(0.0), S::splat(1.0), S::splat(2.0));
    let (p, q) = (x.mul(x), y.mul(y));
    let r = p.add(q).sub(one).mul(S::splat(1.0 / 6.0));
    let r2 = r.mul(r);
    let r3 = r2.mul(r);
    let s = p.mul(q).mul(S::splat(0.25));
    let discriminant = s.mul(two.fma(r3, s));
    let inside = discriminant.cmp_lt(zero);
    let root = discriminant.abs().sqrt();
    // Outside of the astroid: Cardano's formula, with the sign that avoids cancellation
    let sum = s.add(r3);
    let cube = sum.add(root.copysign(sum));
    let size = cube.abs().max(S::splat(1e-300));
    let (c, inv_c) = cbrt_pair(size);
    let real = c.add(r2.mul(inv_c)).copysign(cube);
    // Inside: the largest of three real roots, up to the sign
    let angle = atan2_rad_simd(root, sum.neg());
    let (_, cosine) = sincos_rad_simd(angle.mul(S::splat(1.0 / 3.0)));
    let u = r.add(S::select(inside, two.mul(r).mul(cosine), real));
    let v = u.fma(u, q).sqrt();
    let uv = S::select(u.cmp_lt(zero), q.div(v.sub(u)), u.add(v));
    let w = uv.sub(q).div(two.mul(v));
    uv.div(w.fma(w, uv).sqrt().add(w))
}

/// The start next to the antipode: `pi - lambda`, `xi = pi - omega` there, and the distance `eta` of the
/// latitudes in the Mercator plane.
#[derive(Copy, Clone)]
pub(crate) struct Place<S> {
    pub(crate) x: S,
    pub(crate) xi: S,
    pub(crate) eta: S,
}

/// Two points next to antipodes of each other, and `pi - lambda >= 0`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn antipodes<S: SimdF64>(
    p: &Point<S>,
    q: &Point<S>,
    series: &InverseSeries,
) -> (Pair<S>, S) {
    let (zero, one) = (S::splat(0.0), S::splat(1.0));
    let mut pair = Pair::new(p, q, series);
    // x = pi - lambda. The other way round is shorter if it is negative.
    let (_, lo) = difference(p.lon, q.lon);
    let x = S::splat(180.0)
        .sub(pair.degrees.abs())
        .sub(lo.mul(one.copysign(pair.degrees)));
    pair.degrees = S::select(x.cmp_lt(zero), pair.degrees.neg(), pair.degrees);
    let x = x.abs().mul(S::splat(DEG2RAD));
    // sin(beta_1 + beta_2). If it is zero, the geodesic takes the side of the first point.
    let side = S::select(pair.near.cmp_eq(zero), p.lat, pair.near);
    pair.near = pair.near.abs().max(S::splat(TINY)).copysign(side);
    (pair, x)
}

/// The explicit start for a pair next to the antipode, from [`antipodes`].
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn explicit_start<S: SimdF64>(pair: &Pair<S>, x: S, series: &InverseSeries) -> Place<S> {
    let one = S::splat(1.0);
    // Longitude that is missing after half a revolution, and the start xi = pi - omega
    let b = pair.b;
    let chi = one.sub(b);
    let missing = S::splat(series.e2 * PI)
        .mul(b.sqrt())
        .mul(series.longitude.mean(chi, chi.mul(chi)));
    let inv = one.div(missing);
    // |s1 + s2| / b, with |s1 + s2| / |sin(beta_1 + beta_2)| = cos((beta_1 - beta_2) / 2)
    // / cos((beta_1 + beta_2) / 2). Next to the poles the first cosine is small.
    let (c1, c2, plus) = (pair.c1, pair.c2, one.add(pair.ss));
    let num = c1.fma(c1, c2.fma(c2, b.mul(plus.sub(b))));
    let ratio = num.div(plus.mul(plus.add(b))).sqrt();
    let eta = pair.near.abs().mul(ratio).div(b);
    let short = S::splat(0.5 * series.e2).fnmadd(b, one);
    let mu = astroid(x.mul(inv), short.mul(eta).mul(inv));
    let xi = x.mul(mu.div(short.mul(one.add(mu))));
    Place { x, xi, eta }
}

/// The geodesic at `omega_0` for pairs next to the antipode, and the largest distance of the
/// solution from `omega_0`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn opposite<S: SimdF64>(
    pair: &Pair<S>,
    place: &Place<S>,
    series: &InverseSeries,
) -> (Start<S>, Sample<S>, S) {
    let (one, half) = (S::splat(1.0), S::splat(0.5));
    let Place { x, xi, eta } = *place;
    let reach = xi.fma(xi, eta.mul(eta)).sqrt().mul(S::splat(REACH));
    let limited = |step: S| step.max(reach.neg()).min(reach);

    // The geodesic there. The solution is at xi - tau.
    let (sh, ch) = sincos_rad_lean(half.mul(xi));
    let twice = sh.add(sh);
    let (sine, versine) = (twice.mul(ch), twice.mul(sh));
    let cosine = versine.sub(one);
    let (square, kappa) = pair.arc(versine);
    let root = square.sqrt();
    let inv = one.div(root);
    let (k, r) = arc_octant(root, kappa);
    let (k, r) = (S::splat(4.0).sub(k), r.neg());
    let sigma = k.fma(S::splat(FRAC_PI_4), r);
    let circle = pair.circle(versine, sine, [root, inv, kappa], [root, kappa]);
    let whole = pair.exact(&circle, sigma, series);
    let v0 = x.sub(xi);
    let (u, curve) = pair.slope(&circle, sigma, whole, series);
    let tau = gamma(&circle, whole, series).sub(v0).mul(u);
    let tau = limited(curve.fma(tau.mul(tau), tau));

    // The geodesic at xi - tau
    let start = Start {
        sin: root,
        cos: kappa,
        k,
        r,
        sigma,
        v0: v0.add(tau),
        stretch: u,
    };
    let (sv, vv) = rotation(tau);
    let turn = sine.fmsub(sv, cosine.mul(vv).neg());
    let versine = versine.sub(turn);
    let sine = sine.add(cosine.fmsub(sv, sine.mul(vv)));
    let (square, kappa) = pair.arc(versine);
    // The reciprocal of the root from the former one. A step of at most rho / 511, where rho is the
    // distance from the antipode, changes the square by less than 0.0045 of it.
    let change = square.fnmadd(inv.mul(inv), one).at_most(0.0045);
    let inv = inv.mul(inverse_root(change));
    let circle = pair.circle(
        versine,
        sine,
        [square.mul(inv), inv, kappa],
        [start.sin, start.cos],
    );
    let sigma = sigma.add(circle.more);
    let sample = Sample {
        sin: sine,
        cos: versine.sub(one),
        versine,
        // Only the ends of other pairs need it
        turn: S::splat(0.0),
        circle,
        sigma,
        rough: pair.rough(&circle, sigma, series),
    };
    (start, sample, reach)
}

/// Geodesics, and the lanes that have one.
#[derive(Copy, Clone)]
struct Solution<S: SimdF64> {
    pair: Pair<S>,
    ends: Ends<S>,
    length: S,
    good: S::Mask,
}

impl<S: SimdF64> Solution<S> {
    /// The shortest geodesics between two points in every lane.
    #[inline(always)]
    fn new<const MODE: u8>(p: &Point<S>, q: &Point<S>, series: &InverseSeries) -> Self {
        let pair = Pair::new(p, q, series);
        let (start, near) = pair.start(series);
        if S::LANES == 1 && S::any_true(near) {
            return Self::opposite::<MODE>(p, q, series);
        }
        let sample = pair.sample(&start, series);
        let tau = if MODE == MODE_DIST {
            S::splat(0.0)
        } else {
            let whole = pair.exact(&sample.circle, sample.sigma, series);
            pair.shift(&start, &sample, whole, series)
        };
        let mut all = Self {
            pair,
            ends: if MODE == MODE_DIST {
                pair.ends(&sample, tau)
            } else {
                pair.ends_beyond(&sample, tau)
            },
            length: pair.length(&start, &sample, series),
            good: sample.circle.sin.cmp_gt(S::splat(SMALL)),
        };
        if S::any_true(near) {
            let other = Self::opposite::<MODE>(p, q, series);
            all.pair.degrees = S::select(near, other.pair.degrees, all.pair.degrees);
            all.pair.near = S::select(near, other.pair.near, all.pair.near);
            let (a, b) = (&mut all.ends, &other.ends);
            a.y1 = S::select(near, b.y1, a.y1);
            a.x1 = S::select(near, b.x1, a.x1);
            a.y2 = S::select(near, b.y2, a.y2);
            a.x2 = S::select(near, b.x2, a.x2);
            a.versine = S::select(near, b.versine, a.versine);
            all.length = S::select(near, other.length, all.length);
            all.good = S::mask_or(
                S::mask_andnot(all.good, near),
                S::mask_and(other.good, near),
            );
        }
        all
    }

    /// The same if all pairs are next to the antipode.
    #[inline(always)]
    fn opposite<const MODE: u8>(p: &Point<S>, q: &Point<S>, series: &InverseSeries) -> Self {
        let (pair, x) = antipodes(p, q, series);
        let place = explicit_start(&pair, x, series);
        let (start, sample, reach) = opposite(&pair, &place, series);
        let tau = if MODE == MODE_DIST {
            S::splat(0.0)
        } else {
            let whole = pair.exact(&sample.circle, sample.sigma, series);
            let tau = pair.shift(&start, &sample, whole, series);
            tau.max(reach.neg()).min(reach)
        };
        Self {
            pair,
            ends: pair.ends(&sample, tau),
            length: pair.length(&start, &sample, series),
            good: sample.circle.sin.cmp_gt(S::splat(0.0)),
        }
    }

    /// The columns of [`Results`] that belong to the mode, and the lanes that have them.
    #[inline(always)]
    fn results<const MODE: u8>(
        &self,
        p: &Point<S>,
        q: &Point<S>,
        ell: &GeodesicEllipsoid,
        series: &InverseSeries,
    ) -> ([S; COLUMNS], S::Mask) {
        let mut x = [S::splat(0.0); COLUMNS];
        let mut good = self.good;
        x[2] = self.length;
        if has(MODE, 0) {
            [x[0], x[1]] = self.pair.azimuths::<MODE>(&self.ends);
        }
        if has(MODE, 3) {
            [x[3], x[4], x[5], x[6]] = self.pair.scales(&self.ends, p, q, series);
        }
        if has(MODE, 7) {
            let (area, known) = self.pair.area(&self.ends, [p.s, q.s], ell);
            x[7] = area;
            good = S::mask_and(good, known);
        }
        (x, good)
    }

    /// The slopes that belong to the mode, per degree.
    ///
    /// Those of the length are the first variation. A shift of one end by `d` across the geodesic
    /// turns the azimuths by `d / m12`, and by this times a geodesic scale. No term is a small
    /// difference of large ones. The slopes of the length do not need the points `p` and `q`.
    #[inline(always)]
    fn slopes<const MODE: u8>(
        &self,
        p: &Point<S>,
        q: &Point<S>,
        series: &InverseSeries,
    ) -> [S; SLOPES] {
        let mut d = [S::splat(0.0); SLOPES];
        if !has_slope(MODE, 0) {
            return d;
        }
        let (pair, e) = (&self.pair, &self.ends);
        let (sin1, cos1, sin2, cos2) = norm2_pair_simd(e.y1, e.x1, e.y2, e.x2);
        let west = pair.degrees.cmp_lt(S::splat(0.0));
        let sin1 = S::select(west, sin1.neg(), sin1);
        // Radii of the meridians, a (1 - e^2) r^3 for r^2 = 1 + e'^2 sin(beta)^2, without a
        let radius = |z: S| {
            let r2 = S::splat(series.ep2).fma(z, S::splat(1.0));
            S::splat(series.f1 * series.f1).mul(r2.mul(r2.sqrt()))
        };
        let (m1, m2) = (radius(pair.z1), radius(pair.z2));
        let size = S::splat(series.a * DEG2RAD);
        d[0] = size.mul(m1).mul(cos1.neg());
        d[1] = size.mul(m2).mul(cos2);
        d[2] = size.mul(pair.c1).mul(sin1);
        if has_slope(MODE, 3) {
            let sin2 = S::select(west, sin2.neg(), sin2);
            let [_, m12, big_m12, big_m21] = pair.scales(e, p, q, series);
            let size = S::splat(series.a).div(m12);
            let (across1, across2) = (size.mul(m1).mul(sin1), size.mul(m2).mul(sin2));
            d[3] = big_m12.mul(across1);
            d[4] = across2.neg();
            d[5] = size.mul(pair.c2).mul(cos2);
            d[6] = across1;
            d[7] = big_m21.mul(across2.neg());
            d[8] = size.mul(pair.c1).mul(cos1);
        }
        d
    }
}

/// Sine and cosine of the azimuth at the first point, and the length of the shortest geodesic.
///
/// The mask holds the lanes with a result. Coincident points, points at opposite poles, and invalid
/// coordinates have none.
#[inline(always)]
pub(crate) fn inverse_samples_simd<S: SimdF64>(
    lat1: S,
    lon1: S,
    lat2: S,
    lon2: S,
    series: &InverseSeries,
) -> (S, S, S, S::Mask) {
    let p = Point::new(lat1, lon1, series);
    let q = Point::new(lat2, lon2, series);
    direction_simd(&p, &q, series)
}

/// [`inverse_samples_simd`] for given points.
#[inline(always)]
pub(crate) fn direction_simd<S: SimdF64>(
    p: &Point<S>,
    q: &Point<S>,
    series: &InverseSeries,
) -> (S, S, S, S::Mask) {
    let all = Solution::new::<MODE_AZI>(p, q, series);
    let (sin, cos) = norm2_simd(all.ends.y1, all.ends.x1);
    let west = all.pair.degrees.cmp_lt(S::splat(0.0));
    (S::select(west, sin.neg(), sin), cos, all.length, all.good)
}

/// Length of the shortest geodesic between two points.
#[inline(always)]
pub(crate) fn distance_simd<S: SimdF64>(
    p: &Point<S>,
    q: &Point<S>,
    series: &InverseSeries,
) -> (S, S::Mask) {
    let all = Solution::new::<MODE_DIST>(p, q, series);
    (all.length, all.good)
}

/// [`inverse_samples_simd`] for a single pair of points.
struct Direction<'a> {
    points: [f64; 4],
    series: &'a InverseSeries,
}

impl SimdKernel for Direction<'_> {
    type Output = Option<(f64, f64, f64)>;

    #[inline(always)]
    fn run<S: SimdF64>(self) -> Self::Output {
        let [lat1, lon1, lat2, lon2] = self.points;
        let (sin, cos, length, solved) = inverse_samples_simd(
            S::splat(lat1),
            S::splat(lon1),
            S::splat(lat2),
            S::splat(lon2),
            self.series,
        );
        S::all_true(solved).then(|| (first(sin), first(cos), first(length)))
    }
}

/// [`inverse_samples_simd`] for one pair of points, with the same result bit for bit.
pub(crate) fn inverse_samples(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    series: &InverseSeries,
) -> Option<(f64, f64, f64)> {
    dispatch_single(Direction {
        points: [lat1, lon1, lat2, lon2],
        series,
    })
}

/// Columns of the results: the azimuths at both points, the length, the arc length in degrees, the
/// reduced length, the geodesic scales in both directions, and the area.
const COLUMNS: usize = 8;

/// Whether the results of a mode have a column.
const fn has(mode: u8, column: usize) -> bool {
    match mode {
        MODE_DIST | MODE_DIST_SLOPES => column == 2,
        MODE_AZI => column == 0,
        MODE_DIST_AREA => column == 2 || column == 7,
        MODE_ALL => true,
        _ => column < 3,
    }
}

/// Slopes of the length for `lat1`, `lat2`, and `lon2`, and the same of the azimuths at the first and
/// the second point. Those for `lon1` are the opposite of those for `lon2`.
pub(crate) const SLOPES: usize = 9;

/// Whether the results of a mode have a slope.
const fn has_slope(mode: u8, slope: usize) -> bool {
    match mode {
        MODE_DIST_SLOPES => slope < 3,
        MODE_SLOPES => slope < SLOPES,
        _ => false,
    }
}

/// Where the results go. A column that the mode does not have is empty.
pub(crate) struct Results<'a>([&'a mut [f64]; COLUMNS], [&'a mut [f64]; SLOPES]);

impl<'a> Results<'a> {
    /// The first columns, two azimuths and the length.
    pub(crate) fn new([azi1, azi2, s12]: [&'a mut [f64]; 3]) -> Self {
        Self::all([azi1, azi2, s12, &mut [], &mut [], &mut [], &mut [], &mut []])
    }

    /// Length and area.
    pub(crate) fn with_area(s12: &'a mut [f64], area: &'a mut [f64]) -> Self {
        Self::all([
            &mut [],
            &mut [],
            s12,
            &mut [],
            &mut [],
            &mut [],
            &mut [],
            area,
        ])
    }

    /// All columns.
    pub(crate) fn all(columns: [&'a mut [f64]; COLUMNS]) -> Self {
        Self(columns, [(); SLOPES].map(|()| &mut [][..]))
    }

    /// The first columns, and the slopes.
    pub(crate) fn with_slopes(first: [&'a mut [f64]; 3], slopes: [&'a mut [f64]; SLOPES]) -> Self {
        Self(Self::new(first).0, slopes)
    }

    #[inline(always)]
    fn set_slopes<const MODE: u8>(&mut self, at: usize, d: &[f64; SLOPES]) {
        let mut j = 0;
        while j < SLOPES {
            if has_slope(MODE, j) {
                self.1[j][at] = d[j];
            }
            j += 1;
        }
    }

    #[inline(always)]
    fn store_slopes<S: SimdF64, const MODE: u8>(&mut self, at: usize, d: &[S; SLOPES]) {
        let mut j = 0;
        while j < SLOPES {
            if has_slope(MODE, j) {
                d[j].store_unaligned(&mut self.1[j][at..]);
            }
            j += 1;
        }
    }

    #[inline(always)]
    fn set<const MODE: u8>(&mut self, at: usize, x: &[f64; COLUMNS]) {
        let mut j = 0;
        while j < COLUMNS {
            if has(MODE, j) {
                self.0[j][at] = x[j];
            }
            j += 1;
        }
    }

    #[inline(always)]
    fn store<S: SimdF64, const MODE: u8>(&mut self, at: usize, x: &[S; COLUMNS]) {
        let mut j = 0;
        while j < COLUMNS {
            if has(MODE, j) {
                x[j].store_unaligned(&mut self.0[j][at..]);
            }
            j += 1;
        }
    }
}

/// A single pair of points.
struct Single<'a, const MODE: u8> {
    points: [f64; 4],
    ell: &'a GeodesicEllipsoid,
    series: &'a InverseSeries,
}

impl<const MODE: u8> SimdKernel for Single<'_, MODE> {
    type Output = Option<[f64; COLUMNS]>;

    #[inline(always)]
    fn run<S: SimdF64>(self) -> Self::Output {
        let [lat1, lon1, lat2, lon2] = self.points;
        let p = Point::new(S::splat(lat1), S::splat(lon1), self.series);
        let q = Point::new(S::splat(lat2), S::splat(lon2), self.series);
        let all = Solution::new::<MODE>(&p, &q, self.series);
        let (x, good) = all.results::<MODE>(&p, &q, self.ell, self.series);
        if !S::all_true(good) {
            return None;
        }
        let mut out = [0.0; COLUMNS];
        let mut j = 0;
        while j < COLUMNS {
            if has(MODE, j) {
                out[j] = first(x[j]);
            }
            j += 1;
        }
        Some(out)
    }
}

/// The results of one pair of points, the same as those of [`solve`] bit for bit.
#[inline]
pub(crate) fn solve_single<const MODE: u8>(
    points: [f64; 4],
    ell: &GeodesicEllipsoid,
    series: &InverseSeries,
) -> [f64; COLUMNS] {
    let kernel = Single::<MODE> {
        points,
        ell,
        series,
    };
    match dispatch_single(kernel) {
        Some(x) => x,
        None => solve_rest::<MODE>(points, ell, series),
    }
}

/// The pairs that the kernels leave over.
#[cold]
#[inline(never)]
fn solve_rest<const MODE: u8>(
    points: [f64; 4],
    ell: &GeodesicEllipsoid,
    series: &InverseSeries,
) -> [f64; COLUMNS] {
    let [lat1, lon1, lat2, lon2] = points;
    if !(lat1.abs() <= 90.0 && lat2.abs() <= 90.0 && lon1.is_finite() && lon2.is_finite()) {
        return [f64::NAN; COLUMNS];
    }
    if has(MODE, 7) {
        // Also the area of a meridian over a pole
        return gen_inverse_ellipsoid(ell, lat1, lon1, lat2, lon2, OUT_ALL).columns();
    }
    if let Some(points) = reduced(points) {
        let kernel = Single::<MODE> {
            points,
            ell,
            series,
        };
        if let Some(x) = dispatch_single(kernel) {
            return x;
        }
    }
    // Coincident points and opposite poles. Karney's solution has a closed form for them.
    let mask = OUT_DISTANCE | OUT_AZIMUTH;
    gen_inverse_karney(ell, lat1, lon1, lat2, lon2, mask).columns()
}

/// Results and slopes of the pairs that the kernels leave over.
///
/// Slopes that do not exist are zero, and so are those for invalid coordinates.
#[cold]
#[inline(never)]
fn rest_with_slopes<const MODE: u8>(
    points: [f64; 4],
    ell: &GeodesicEllipsoid,
    series: &InverseSeries,
) -> ([f64; COLUMNS], [f64; SLOPES]) {
    let [lat1, lon1, lat2, lon2] = points;
    let mut d = [0.0; SLOPES];
    if !(lat1.abs() <= 90.0 && lat2.abs() <= 90.0 && lon1.is_finite() && lon2.is_finite()) {
        return ([f64::NAN; COLUMNS], d);
    }
    if let Some(points) = reduced(points) {
        let mut x = [[0.0; FEW]; COLUMNS];
        let mut lanes = [[0.0; FEW]; SLOPES];
        let solved = dispatch(Few::<MODE, false> {
            points: &points.map(|x| [x; FEW]),
            count: 1,
            ell,
            series,
            out: &mut x,
            slopes: &mut lanes,
        });
        if solved & 1 == 1 {
            return (x.map(|x| x[0]), lanes.map(|d| d[0]));
        }
    }
    // Coincident points and opposite poles
    let mask = OUT_DISTANCE | OUT_AZIMUTH;
    let r = gen_inverse_karney(ell, lat1, lon1, lat2, lon2, mask);
    let (p, q) = (
        single_point(lat1, lon1, series),
        single_point(lat2, lon2, series),
    );
    if p.c == 0.0 && q.c == 0.0 {
        if r.s12 > 0.0 {
            // From pole to pole, a point can only come closer to the other one, on its meridian
            let size = series.a * series.f1 * series.f1 * DEG2RAD;
            let cube = |p: &Point<f64>| (1.0 + p.excess) * (1.0 + p.excess) * (1.0 + p.excess);
            d[0] = (size * cube(&p)).copysign(lat1);
            d[1] = (size * cube(&q)).copysign(lat2);
        }
        // The azimuth of a meridian is its longitude, or that of the opposite one
        d[3 + 2] = -1f64.copysign(lat1);
    }
    (r.columns(), d)
}

/// The same problem with small longitudes, if they are longer than a revolution.
fn reduced([lat1, lon1, lat2, lon2]: [f64; 4]) -> Option<[f64; 4]> {
    (lon1.abs() > 360.0 || lon2.abs() > 360.0).then(|| {
        let (d, e) = ang_diff_geod(lon1, lon2);
        [lat1, -e, lat2, d]
    })
}

/// The geodesic between two points.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Geodesic {
    /// The columns of [`Results`]
    pub(crate) columns: [f64; COLUMNS],
    /// Sine and cosine of the azimuths at the first and the second point
    pub(crate) ends: [[f64; 2]; 2],
    /// Whether the area is known. It is not for meridians over a pole.
    pub(crate) area: bool,
}

/// The azimuths and the length alone, or everything.
struct Whole<'a, const ALL: bool> {
    points: [f64; 4],
    ell: &'a GeodesicEllipsoid,
    series: &'a InverseSeries,
}

impl<const ALL: bool> SimdKernel for Whole<'_, ALL> {
    type Output = Option<Geodesic>;

    #[inline(always)]
    fn run<S: SimdF64>(self) -> Self::Output {
        let [lat1, lon1, lat2, lon2] = self.points;
        let p = Point::new(S::splat(lat1), S::splat(lon1), self.series);
        let q = Point::new(S::splat(lat2), S::splat(lon2), self.series);
        let all = Solution::new::<MODE_BOTH>(&p, &q, self.series);
        if !S::all_true(all.good) {
            return None;
        }
        let (x, known) = if ALL {
            all.results::<MODE_ALL>(&p, &q, self.ell, self.series)
        } else {
            all.results::<MODE_BOTH>(&p, &q, self.ell, self.series)
        };
        let e = &all.ends;
        let (sin1, cos1, sin2, cos2) = norm2_pair_simd(e.y1, e.x1, e.y2, e.x2);
        let west = all.pair.degrees.cmp_lt(S::splat(0.0));
        let mut columns = [0.0; COLUMNS];
        let mut j = 0;
        while j < COLUMNS {
            columns[j] = first(x[j]);
            j += 1;
        }
        Some(Geodesic {
            columns,
            ends: [
                [first(S::select(west, sin1.neg(), sin1)), first(cos1)],
                [first(S::select(west, sin2.neg(), sin2)), first(cos2)],
            ],
            area: S::all_true(known),
        })
    }
}

/// The geodesic between two points, if they do not coincide or lie at opposite poles.
pub(crate) fn geodesic<const ALL: bool>(
    points: [f64; 4],
    ell: &GeodesicEllipsoid,
    series: &InverseSeries,
) -> Option<Geodesic> {
    let run = |points| {
        dispatch_single(Whole::<ALL> {
            points,
            ell,
            series,
        })
    };
    run(points).or_else(|| run(reduced(points)?))
}

/// A few pairs, all of them next to the antipode or not.
struct Few<'a, const MODE: u8, const OPPOSITE: bool> {
    points: &'a [[f64; FEW]; 4],
    count: usize,
    ell: &'a GeodesicEllipsoid,
    series: &'a InverseSeries,
    out: &'a mut [[f64; FEW]; COLUMNS],
    slopes: &'a mut [[f64; FEW]; SLOPES],
}

impl<const MODE: u8, const OPPOSITE: bool> SimdKernel for Few<'_, MODE, OPPOSITE> {
    /// The pairs that have a result.
    type Output = u32;

    #[inline(always)]
    fn run<S: SimdF64>(self) -> u32 {
        let mut solved = 0;
        let mut at = 0;
        while at < self.count {
            let [lat1, lon1, lat2, lon2] = self.points;
            let p = Point::new(
                S::load_unaligned(&lat1[at..]),
                S::load_unaligned(&lon1[at..]),
                self.series,
            );
            let q = Point::new(
                S::load_unaligned(&lat2[at..]),
                S::load_unaligned(&lon2[at..]),
                self.series,
            );
            let all = if OPPOSITE {
                Solution::opposite::<MODE>(&p, &q, self.series)
            } else {
                Solution::new::<MODE>(&p, &q, self.series)
            };
            let (x, good) = all.results::<MODE>(&p, &q, self.ell, self.series);
            let mut j = 0;
            while j < COLUMNS {
                if has(MODE, j) {
                    x[j].store_unaligned(&mut self.out[j][at..]);
                }
                j += 1;
            }
            let d = all.slopes::<MODE>(&p, &q, self.series);
            j = 0;
            while j < SLOPES {
                if has_slope(MODE, j) {
                    d[j].store_unaligned(&mut self.slopes[j][at..]);
                }
                j += 1;
            }
            solved |= S::bitmask(good) << at;
            at += S::LANES;
        }
        solved
    }
}

/// A short list of pairs with their places in the results.
struct Queue {
    at: [usize; FEW],
    points: [[f64; FEW]; 4],
    count: usize,
}

impl Queue {
    const fn new() -> Self {
        Self {
            at: [0; FEW],
            points: [[0.0; FEW]; 4],
            count: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, at: usize, points: [f64; 4]) {
        let k = self.count % FEW;
        self.at[k] = at;
        let mut i = 0;
        while i < 4 {
            self.points[i][k] = points[i];
            i += 1;
        }
        self.count = k + 1;
    }

    /// Solves all pairs of the list and empties it.
    #[inline(never)]
    fn solve<const MODE: u8, const OPPOSITE: bool>(
        &mut self,
        ell: &GeodesicEllipsoid,
        series: &InverseSeries,
        out: &mut Results<'_>,
    ) {
        let count = core::mem::take(&mut self.count).min(FEW);
        if count == 1 && !has_slope(MODE, 0) {
            let x = solve_single::<MODE>(self.points.map(|x| x[0]), ell, series);
            return out.set::<MODE>(self.at[0], &x);
        }
        // The lanes behind the last pair repeat it
        for x in &mut self.points {
            for i in count..FEW {
                x[i] = x[count - 1];
            }
        }
        let mut x = [[0.0; FEW]; COLUMNS];
        let mut slopes = [[0.0; FEW]; SLOPES];
        let solved = dispatch(Few::<MODE, OPPOSITE> {
            points: &self.points,
            count,
            ell,
            series,
            out: &mut x,
            slopes: &mut slopes,
        });
        for i in 0..count {
            if has_slope(MODE, 0) {
                let (x, d) = if solved >> i & 1 == 1 {
                    (x.map(|x| x[i]), slopes.map(|d| d[i]))
                } else {
                    rest_with_slopes::<MODE>(self.points.map(|x| x[i]), ell, series)
                };
                out.set::<MODE>(self.at[i], &x);
                out.set_slopes::<MODE>(self.at[i], &d);
                continue;
            }
            let x = if solved >> i & 1 == 1 {
                x.map(|x| x[i])
            } else {
                solve_rest::<MODE>(self.points.map(|x| x[i]), ell, series)
            };
            out.set::<MODE>(self.at[i], &x);
        }
    }
}

/// Pairs of points for [`solve`].
pub(crate) trait Pairs {
    /// `lat1`, `lon1`, `lat2`, `lon2` of one pair in degrees.
    fn get(&self, at: usize) -> [f64; 4];

    /// The first and the second points of the pairs from `at` on.
    fn load<S: SimdF64>(&self, at: usize, series: &InverseSeries) -> [Point<S>; 2];
}

/// The points of the pairs from `at` on. Behind the last pair, the lanes repeat it.
#[inline(always)]
fn load<S: SimdF64, P: Pairs>(
    pairs: &P,
    at: usize,
    n: usize,
    series: &InverseSeries,
) -> [Point<S>; 2] {
    if at + S::LANES <= n {
        return pairs.load(at, series);
    }
    let mut x = [[0.0; 8]; 4];
    let mut lane = 0;
    while lane < S::LANES {
        let point = pairs.get((at + lane).min(n - 1));
        let mut i = 0;
        while i < 4 {
            x[i][lane] = point[i];
            i += 1;
        }
        lane += 1;
    }
    [
        Point::new(S::load_unaligned(&x[0]), S::load_unaligned(&x[1]), series),
        Point::new(S::load_unaligned(&x[2]), S::load_unaligned(&x[3]), series),
    ]
}

/// Memory for the stages of [`solve`].
pub(crate) struct Buffers<S: SimdF64> {
    pair: [Pair<S>; BLOCK],
    start: [Start<S>; BLOCK],
    near: [S::Mask; BLOCK],
    sample: [Sample<S>; BLOCK],
    tau: [S; BLOCK],
    length: [S; BLOCK],
    /// Pairs next to the antipode that wait until there are eight of them
    queue: Queue,
}

impl<S: SimdF64> Buffers<S> {
    #[inline(always)]
    pub(crate) fn new() -> Self {
        let zero = S::splat(0.0);
        let pair = Pair {
            degrees: zero,
            quarter: [zero; 2],
            t: zero,
            b: zero,
            ss: zero,
            sc: zero,
            cs: zero,
            sum: zero,
            near: zero,
            c1: zero,
            c2: zero,
            z1: zero,
            z2: zero,
            sin: zero,
            versine: zero,
        };
        let start = Start {
            sin: zero,
            cos: zero,
            k: zero,
            r: zero,
            sigma: zero,
            v0: zero,
            stretch: zero,
        };
        let circle = Circle {
            sin: zero,
            inv: zero,
            cos: zero,
            sin0: zero,
            chi: zero,
            rate: zero,
            step: zero,
            twist: zero,
            more: zero,
        };
        let sample = Sample {
            sin: zero,
            cos: zero,
            versine: zero,
            turn: zero,
            circle,
            sigma: zero,
            rough: zero,
        };
        Self {
            pair: [pair; BLOCK],
            start: [start; BLOCK],
            near: [zero.cmp_lt(zero); BLOCK],
            sample: [sample; BLOCK],
            tau: [zero; BLOCK],
            length: [zero; BLOCK],
            queue: Queue::new(),
        }
    }
}

/// [`solve`] as a kernel of its own.
pub(crate) struct List<'a, P: Pairs, const MODE: u8> {
    pub(crate) pairs: P,
    pub(crate) n: usize,
    pub(crate) ell: &'a GeodesicEllipsoid,
    pub(crate) series: &'a InverseSeries,
    pub(crate) out: Results<'a>,
}

impl<P: Pairs, const MODE: u8> SimdKernel for List<'_, P, MODE> {
    type Output = ();

    #[inline(always)]
    fn run<S: SimdF64>(mut self) {
        solve::<S, P, MODE>(
            &self.pairs,
            self.n,
            self.ell,
            self.series,
            &mut self.out,
            &mut Buffers::new(),
        );
    }
}

/// Solves the first `n` problems of a list on the active instruction set.
pub(crate) fn solve_list<P: Pairs, const MODE: u8>(
    pairs: P,
    n: usize,
    ell: &GeodesicEllipsoid,
    series: &InverseSeries,
    mut out: Results<'_>,
) {
    if n <= FEW {
        return solve_few::<P, MODE>(&pairs, n, ell, series, &mut out);
    }
    dispatch(List::<P, MODE> {
        pairs,
        n,
        ell,
        series,
        out,
    });
}

/// [`solve_list`] for up to [`FEW`] problems, for which the buffers are not worth their cost.
pub(crate) fn solve_few<P: Pairs, const MODE: u8>(
    pairs: &P,
    n: usize,
    ell: &GeodesicEllipsoid,
    series: &InverseSeries,
    out: &mut Results<'_>,
) {
    let mut list = Queue::new();
    for i in 0..n.min(FEW) {
        list.push(i, pairs.get(i));
    }
    if n > 0 {
        list.solve::<MODE, false>(ell, series, out);
    }
}

/// Solves the first `n` problems of a list.
///
/// The result of a pair is the same at every place and in every list, bit for bit.
#[inline(always)]
pub(crate) fn solve<S: SimdF64, P: Pairs, const MODE: u8>(
    pairs: &P,
    n: usize,
    ell: &GeodesicEllipsoid,
    series: &InverseSeries,
    out: &mut Results<'_>,
    w: &mut Buffers<S>,
) {
    let lanes = S::LANES;
    let mut at = 0;
    while at < n {
        let m = (n - at).div_ceil(lanes).min(BLOCK);
        let mut i = 0;
        while i < m {
            let [p, q] = load::<S, P>(pairs, at + i * lanes, n, series);
            w.pair[i] = Pair::new(&p, &q, series);
            i += 1;
        }
        i = 0;
        while i < m {
            (w.start[i], w.near[i]) = w.pair[i].start(series);
            i += 1;
        }
        i = 0;
        while i < m {
            let (pair, start) = (&w.pair[i], &w.start[i]);
            let sample = pair.sample(start, series);
            if MODE != MODE_AZI {
                w.length[i] = pair.length(start, &sample, series);
            }
            w.sample[i] = sample;
            i += 1;
        }
        if MODE != MODE_DIST {
            i = 0;
            while i < m {
                let sample = &w.sample[i];
                w.tau[i] = w.pair[i].exact(&sample.circle, sample.sigma, series);
                i += 1;
            }
            i = 0;
            while i < m {
                w.tau[i] = w.pair[i].shift(&w.start[i], &w.sample[i], w.tau[i], series);
                i += 1;
            }
        }
        i = 0;
        while i < m {
            let from = at + i * lanes;
            let sample = &w.sample[i];
            let all = Solution {
                pair: w.pair[i],
                ends: if MODE == MODE_DIST {
                    w.pair[i].ends(sample, w.tau[i])
                } else {
                    w.pair[i].ends_beyond(sample, w.tau[i])
                },
                length: w.length[i],
                good: sample.circle.sin.cmp_gt(S::splat(SMALL)),
            };
            let [p, q] = if has(MODE, 7) || has_slope(MODE, 3) {
                load::<S, P>(pairs, from, n, series)
            } else {
                // The other modes do not look at the points again
                [Point::splat(&NOWHERE); 2]
            };
            let (x, good) = all.results::<MODE>(&p, &q, ell, series);
            let d = all.slopes::<MODE>(&p, &q, series);
            let count = (n - from).min(lanes);
            if count == lanes {
                out.store::<S, MODE>(from, &x);
                out.store_slopes::<S, MODE>(from, &d);
            } else {
                let mut last = [[0.0; 8]; COLUMNS];
                let mut j = 0;
                while j < COLUMNS {
                    x[j].store_unaligned(&mut last[j]);
                    j += 1;
                }
                let mut lane = 0;
                while lane < count {
                    let mut x = [0.0; COLUMNS];
                    j = 0;
                    while j < COLUMNS {
                        x[j] = last[j][lane];
                        j += 1;
                    }
                    out.set::<MODE>(from + lane, &x);
                    lane += 1;
                }
                if has_slope(MODE, 0) {
                    let mut last = [[0.0; 8]; SLOPES];
                    j = 0;
                    while j < SLOPES {
                        d[j].store_unaligned(&mut last[j]);
                        j += 1;
                    }
                    for lane in 0..count {
                        out.set_slopes::<MODE>(from + lane, &last.map(|d| d[lane]));
                    }
                }
            }
            let near = S::bitmask(w.near[i]);
            let mut left = (near | !S::bitmask(good)) & ((1 << count) - 1);
            while left != 0 {
                let lane = left.trailing_zeros() as usize;
                left &= left - 1;
                let points = pairs.get(from + lane);
                if near >> lane & 1 == 1 {
                    w.queue.push(from + lane, points);
                    if w.queue.count == 8 {
                        w.queue.solve::<MODE, true>(ell, series, out);
                    }
                } else if has_slope(MODE, 0) {
                    let (x, d) = rest_with_slopes::<MODE>(points, ell, series);
                    out.set::<MODE>(from + lane, &x);
                    out.set_slopes::<MODE>(from + lane, &d);
                } else {
                    let x = solve_rest::<MODE>(points, ell, series);
                    out.set::<MODE>(from + lane, &x);
                }
            }
            i += 1;
        }
        at += m * lanes;
    }
    if w.queue.count > 0 {
        w.queue.solve::<MODE, true>(ell, series, out);
    }
}

#[cfg(test)]
mod tests {
    #[cfg(not(feature = "std"))]
    use std::{vec, vec::Vec};

    use super::*;
    use crate::geodesic::scalar::{GenInverseResult, WGS84_GEOD};
    use crate::simd::{CpuIsa, dispatch_isa};

    const ISAS: [CpuIsa; 4] = [
        CpuIsa::Scalar,
        CpuIsa::Neon,
        CpuIsa::Avx2Fma,
        CpuIsa::Avx512,
    ];

    /// Karney's own solution.
    fn karney(ell: &GeodesicEllipsoid, [lat1, lon1, lat2, lon2]: [f64; 4]) -> GenInverseResult {
        if ell.is_sphere {
            return gen_inverse_ellipsoid(ell, lat1, lon1, lat2, lon2, OUT_ALL);
        }
        gen_inverse_karney(ell, lat1, lon1, lat2, lon2, OUT_ALL)
    }

    /// Results from quadruple precision on WGS84: `lat1`, `lon1`, `lat2`, `lon2`, and all columns.
    const EXACT: [[f64; 12]; 13] = [
        // New York to London
        [
            40.64,
            -73.78,
            51.47,
            -0.45,
            51.379_232_820_846_73,
            107.985_348_140_740_04,
            5_555_408.658_207_163,
            49.974_247_980_286_314,
            4_880_031.852_737_885,
            0.644_291_822_746_914_2,
            0.644_603_405_324_634_9,
            40_029_334_723_728.15,
        ],
        // 9 millimeters on a parallel
        [
            36.6,
            -121.9,
            36.6,
            -121.899_999_9,
            89.999_999_970_188_75,
            90.000_000_029_811_25,
            0.008_947_576_813_318_571,
            8.055182919363837e-08,
            0.008_947_576_813_318_571,
            1.0,
            1.0,
            42_116.086_793_316_44,
        ],
        // 1 meter
        [
            70.0,
            25.0,
            70.000_006_34,
            25.000_018_54,
            45.027_322_956_137_62,
            45.027_340_378_039_156,
            1.000_755_335_426_136,
            8.993481140396025e-06,
            1.000_755_335_426_132,
            0.999_999_999_999_987_8,
            0.999_999_999_999_987_8,
            12_335_613.464_992_553,
        ],
        // 11 kilometers over the date line
        [
            52.0,
            179.9999,
            51.9,
            -179.9999,
            179.929_112_071_904_03,
            179.929_269_566_601_62,
            11_126.648_798_374_183,
            0.100_080_256_059_118_08,
            11_126.643_163_840_432,
            0.999_998_480_806_244_3,
            0.999_998_480_794_709_5,
            111_382_930.433_654_2,
        ],
        // On the equator, and on a meridian
        [
            0.0,
            -20.0,
            0.0,
            70.0,
            90.0,
            90.0,
            10_018_754.171_394_622,
            90.302_768_083_887_88,
            6_356_663.562_029_597,
            -0.005_284_275_340_853_734,
            -0.005_284_275_340_853_734,
            0.0,
        ],
        [
            10.0,
            20.0,
            70.0,
            20.0,
            0.0,
            0.0,
            6_663_125.894_535_822,
            59.970_931_009_466_874,
            5_514_453.087_723_739,
            0.500_726_847_568_257_2,
            0.502_750_607_755_179,
            0.0,
        ],
        // Next to the antipode, inside of the astroid (the example of Karney 2013), and outside
        [
            -30.0,
            0.0,
            29.9,
            179.8,
            161.890_524_736_327_2,
            18.090_737_245_739_28,
            19_989_832.827_609_528,
            179.894_971_388_155_5,
            57_277.376_893_018_08,
            -0.995_657_672_504_256_9,
            -1.004_321_054_540_683_8,
            -101_790_744_713_220.83,
        ],
        [
            0.0,
            0.0,
            0.5,
            179.5,
            25.671_872_868_291_796,
            154.327_085_469_941_7,
            19_936_288.578_965_314,
            179.447_097_780_887_53,
            115_892.376_472_409_55,
            -0.999_953_439_457_124_7,
            -0.999_870_625_116_412_6,
            91_000_874_089_108.47,
        ],
        [
            0.0,
            0.0,
            0.5,
            179.7,
            15.556_882_793_490_54,
            164.442_513_890_854_94,
            19_944_127.420_750_46,
            179.482_725_302_520_04,
            119_695.005_973_805_38,
            -0.999_959_246_561_219_8,
            -0.999_870_754_273_180_3,
            105_380_512_494_532.66,
        ],
        // From one pole nearly to the other one
        [
            -89.95,
            10.0,
            89.93,
            -160.0,
            212.695_592_404_638_86,
            337.304_117_086_247_7,
            20_001_418.114_114_71,
            179.977_422_309_481_63,
            2_513.392_875_796_916_5,
            -0.999_988_020_728_901,
            -1.000_007_677_867_407_6,
            88_275_728_470_168.27,
        ],
        // Around the Antarctic
        [
            -33.9,
            151.2,
            -33.9,
            -71.3,
            145.164_520_687_282_7,
            34.835_479_312_717_304,
            11_292_215.569_973_102,
            101.575_311_210_167_19,
            6_261_325.494_763_812,
            -0.197_147_128_343_262_98,
            -0.197_147_128_343_262_98,
            -78_042_390_212_535.48,
        ],
        // On both sides of the border to the pairs next to the antipode
        [
            -45.0,
            -60.0,
            44.0,
            90.0,
            82.160_340_808_360_53,
            76.871_668_758_653_24,
            17_645_637.372_472_69,
            158.928_381_814_157_77,
            2_288_440.604_499_347,
            -0.932_137_415_691_272_7,
            -0.932_644_350_027_020_6,
            -3_738_093_144_161.909,
        ],
        [
            -45.0,
            -60.0,
            44.0,
            100.0,
            87.149_422_292_318_43,
            79.062_670_764_910_85,
            18_430_317.373_931_196,
            165.991_237_941_539_7,
            1_541_070.531_451_215_5,
            -0.969_339_559_903_450_1,
            -0.970_098_009_758_703_9,
            -5_715_832_120_959.959,
        ],
    ];

    #[test]
    fn agrees_with_quadruple_precision() {
        let series = &InverseSeries::WGS84;
        for row in EXACT {
            let [
                lat1,
                lon1,
                lat2,
                lon2,
                azi1,
                azi2,
                s12,
                a12,
                m12,
                big_m12,
                big_m21,
                area,
            ] = row;
            let points = [lat1, lon1, lat2, lon2];
            let x = solve_single::<MODE_ALL>(points, &WGS84_GEOD, series);
            // All lengths in meters. An error of the azimuths moves the other end point sideways.
            let errors = [
                (x[0] - azi1) * DEG2RAD * m12,
                (x[1] - azi2) * DEG2RAD * m12,
                x[2] - s12,
                (x[3] - a12) * DEG2RAD * series.a,
                x[4] - m12,
                (x[5] - big_m12) * 1e7,
                (x[6] - big_m21) * 1e7,
                (x[7] - area) * 1e-7,
            ];
            for (i, error) in errors.into_iter().enumerate() {
                let limit = 2e-12 + if i < 4 { 5e-16 * s12 } else { 5e-9 };
                assert!(
                    error.abs() <= limit,
                    "{points:?}: error of column {i}: {error:e} m"
                );
            }
            // The solution for the start of a line has no azimuths, but their sine and cosine
            let (sa, ca, length) = inverse_samples(lat1, lon1, lat2, lon2, series).unwrap();
            assert_eq!(length.to_bits(), x[2].to_bits());
            let (sin, cos) = (azi1 * DEG2RAD).sin_cos();
            let sideways = (sa * cos - ca * sin) * m12;
            assert!(sideways.abs() <= 1e-11 + 5e-16 * s12, "{points:?}");
        }
    }

    /// Uniform numbers from 0 to 1 (SplitMix64).
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
        }

        /// Points far apart, next to each other, and next to the antipode in turns.
        fn points(&mut self, i: usize) -> [f64; 4] {
            let (lat1, lon1) = (180.0 * self.next() - 90.0, 360.0 * self.next() - 180.0);
            let (u, v) = (2.0 * self.next() - 1.0, 2.0 * self.next() - 1.0);
            let near = [2.0, 0.01, 1e-6][i / 3 % 3];
            let [lat2, lon2] = match i % 3 {
                0 => [90.0 * u, 180.0 * v],
                1 => [lat1 + near * u, lon1 + near * v],
                _ => [-lat1 + near * u, lon1 + 180.0 + near * v],
            };
            [lat1, lon1, lat2.clamp(-90.0, 90.0), lon2]
        }
    }

    #[test]
    fn agrees_with_karney_on_all_earth_ellipsoids() {
        let mut random = Random(1);
        for f in [
            0.0,
            1e-9,
            1.0 / 400.0,
            1.0 / 298.257_223_563,
            MAX_FLATTENING,
        ] {
            let ell = GeodesicEllipsoid::new(6_378_137.0, f).unwrap();
            let series = InverseSeries::new(6_378_137.0, f).unwrap();
            for i in 0..9000 {
                let [lat1, lon1, lat2, lon2] = random.points(i);
                let exact = karney(&ell, [lat1, lon1, lat2, lon2]);
                let (sa, ca, s12) = inverse_samples(lat1, lon1, lat2, lon2, &series).unwrap();
                let sideways = (sa * exact.calp1 - ca * exact.salp1).abs() * exact.m12.abs();
                let error = (s12 - exact.s12).abs();
                assert!(
                    sideways <= 1e-8 && error <= 2e-8,
                    "f = {f}, ({lat1}, {lon1}, {lat2}, {lon2}): {sideways:e} m, {error:e} m"
                );
                if f == 0.0 {
                    continue;
                }
                let x = solve_single::<MODE_ALL>([lat1, lon1, lat2, lon2], &ell, &series);
                // Karney's azimuths and areas are less accurate for short lines
                let turn = (exact.m12.abs() / 1e6).min(1.0);
                for (value, reference, limit) in [
                    (x[3], exact.a12, 3e-13),
                    (x[4], exact.m12, 2e-8),
                    (x[5], exact.big_m12, 3e-15),
                    (x[6], exact.big_m21, 3e-15),
                    (x[7] * turn, exact.big_s12 * turn, 1.0),
                ] {
                    assert!(
                        (value - reference).abs() <= limit,
                        "f = {f}, ({lat1}, {lon1}, {lat2}, {lon2}): {value} and {reference}"
                    );
                }
            }
        }
    }

    #[test]
    fn agrees_with_karney_in_special_cases() {
        let latitudes = [
            -90.0,
            -89.999_999_9,
            -45.0,
            -1e-3,
            -1e-9,
            -0.0,
            0.0,
            1e-9,
            1e-3,
            30.0,
            45.0,
            89.999_999_9,
            90.0,
        ];
        let differences = [
            0.0,
            1e-9,
            1e-5,
            1.0,
            45.0,
            90.0,
            135.0,
            179.0,
            179.39,
            179.4,
            179.9,
            180.0 - 1e-9,
            180.0 - 3e-14,
            180.0,
            180.0 + 3e-14,
            180.0 + 1e-9,
            270.0,
            359.0,
            360.0,
            720.0,
            1e15,
        ];
        for lat1 in latitudes {
            for lat2 in latitudes {
                for d in differences {
                    for [lon1, lon2] in [[0.0, d], [10.0, 10.0 - d], [-179.0, d - 179.0]] {
                        let points = [lat1, lon1, lat2, lon2];
                        let exact = karney(&WGS84_GEOD, points);
                        let x =
                            solve_single::<MODE_ALL>(points, &WGS84_GEOD, &InverseSeries::WGS84);
                        let azi = [exact.azi1, exact.azi2].map(|azi| azi * DEG2RAD);
                        // Sideways at the other end point. Karney's azimuths of the shortest lines
                        // and his areas next to the antipode have large errors.
                        let close = |i: usize| {
                            let angle = x[i] * DEG2RAD - azi[i];
                            let sideways = angle.sin().abs() * exact.m12.abs().max(1.0);
                            exact.s12 < 1.0 || sideways + (1.0 - angle.cos()) * exact.s12 <= 2e-8
                        };
                        let weight = (exact.m12.abs() / 1e6).min(1.0);
                        assert!(
                            close(0)
                                && close(1)
                                && (x[2] - exact.s12).abs() <= 1.5e-8
                                && (x[4] - exact.m12).abs() <= 1.5e-8
                                && (x[7] - exact.big_s12).abs() * weight <= 1.0,
                            "{points:?}: {x:?} and {exact:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn follows_meridians_and_the_equator_exactly() {
        let inverse =
            |lat1, lon1, lat2, lon2| inverse_samples(lat1, lon1, lat2, lon2, &InverseSeries::WGS84);
        const QUARTER: f64 = 10_001_965.729_312_72;
        let near = |x: f64, y: f64| (x - y).abs() <= 1e-8;
        // North, south, over the poles, and between exactly antipodal points
        for (lat1, lat2, lon2, cos, length) in [
            (0.0, 90.0, 0.0, 1.0, QUARTER),
            (90.0, 0.0, 0.0, -1.0, QUARTER),
            (0.0, 0.0, 180.0, 1.0, 2.0 * QUARTER),
            (30.0, -30.0, 180.0, 1.0, 2.0 * QUARTER),
            (-30.0, 30.0, 180.0, -1.0, 2.0 * QUARTER),
        ] {
            let (sa, ca, s12) = inverse(lat1, 0.0, lat2, lon2).unwrap();
            assert_eq!((sa, (ca - cos).abs() < 1e-15), (0.0, true));
            assert!(near(s12, length), "{s12} instead of {length}");
        }
        // The azimuth at a pole belongs to the longitude that is given for it
        let (sa, ca, _) = inverse(90.0, 0.0, 20.0, 30.0).unwrap();
        assert!((sa - 0.5).abs() < 1e-15 && (ca + 0.75_f64.sqrt()).abs() < 1e-15);
        // The equator is the shortest line up to about 179.4 degrees
        for lon in [1e-9, 1.0, 90.0, 170.0, 179.3] {
            let (sa, ca, s12) = inverse(0.0, 0.0, 0.0, -lon).unwrap();
            assert!(
                (sa + 1.0).abs() < 1e-15 && ca.abs() < 1e-15,
                "{lon}: {sa}, {ca}"
            );
            assert!(near(s12, 6_378_137.0 * lon * DEG2RAD));
        }
        let (sa, ca, s12) = inverse(0.0, 0.0, 0.0, 179.5).unwrap();
        assert!((sa.atan2(ca).to_degrees() - 55.966_495_5).abs() < 1e-6);
        assert!((s12 - 19_980_861.908_9).abs() < 1e-3);
    }

    #[test]
    fn solves_points_next_to_the_second_vertex() {
        // A geodesic that starts due east also ends due east if it reaches the opposite latitude at
        // its next vertex. For the longitudes next to it, the slope is almost zero.
        let series = &InverseSeries::WGS84;
        // What a geodesic between two points at a distance of half a revolution on the auxiliary
        // sphere lacks to half a turn of longitude, in units of half a turn
        let missing = |sin0: f64| {
            let chi = 1.0 - sin0 * sin0;
            let mean = series
                .longitude
                .a
                .iter()
                .rev()
                .fold(0.0, |r, c| r * chi + c);
            series.e2 * sin0 * mean
        };
        for i in -89i32..90 {
            let lat = f64::from(i) + 0.37;
            let p = single_point(lat, 0.0, series);
            for step in -40i32..=40 {
                let lon = 180.0 - 180.0 * missing(p.c) + f64::from(step) * 128.0 * f64::EPSILON;
                let (sa, ca, s12) = inverse_samples(lat, 0.0, -lat, lon, series).unwrap();
                let exact = karney(&WGS84_GEOD, [lat, 0.0, -lat, lon]);
                assert!((s12 - exact.s12).abs() <= 1.5e-8, "{lat} {lon}: {s12}");
                assert!(sa > 0.999_999 && ca.abs() < 1e-4 && ca * lat >= -1e-11);
                // The geodesic passes the end point within rounding errors, or the point comes before
                // the vertices. Then the azimuth differs from 90 degrees by a tiny known angle.
                let beyond = (180.0 - lon) * DEG2RAD - PI * missing(p.c * sa);
                let turn = ca + 0.5 * p.s * beyond;
                assert!(
                    beyond > -3e-17 && (beyond * p.c < 3e-17 || turn.abs() < 2e-16),
                    "{lat} {lon}: {beyond} {ca}"
                );
            }
        }
    }

    #[test]
    fn reports_pairs_without_an_azimuth_and_other_ellipsoids() {
        let series = &InverseSeries::WGS84;
        for [lat1, lon1, lat2, lon2] in [
            [10.0, 20.0, 10.0, 20.0],
            [10.0, -180.0, 10.0, 180.0],
            [90.0, 0.0, 90.0, 50.0],
            [90.0, 0.0, -90.0, 50.0],
            [f64::NAN, 0.0, 0.0, 1.0],
            [0.0, f64::NAN, 0.0, 1.0],
            [0.0, 0.0, 90.1, 1.0],
            [0.0, 0.0, 1.0, f64::INFINITY],
        ] {
            let result = inverse_samples(lat1, lon1, lat2, lon2, series);
            assert_eq!(result, None, "({lat1}, {lon1}, {lat2}, {lon2})");
        }
        for f in [-1e-3, 1.0 / 289.0, 0.01, f64::NAN] {
            assert!(InverseSeries::new(6_378_137.0, f).is_none());
        }
        assert!(InverseSeries::of_spheroid(6_378_137.0, 0.0).is_none());
    }

    /// Eight pairs on the active instruction set.
    struct Eight<'a>(&'a [[f64; 8]; 4]);

    impl SimdKernel for Eight<'_> {
        type Output = ([[f64; 8]; 3], u32);

        #[inline(always)]
        fn run<S: SimdF64>(self) -> Self::Output {
            let mut out = [[0.0; 8]; 3];
            let mut solved = 0;
            let mut at = 0;
            while at < 8 {
                let [lat1, lon1, lat2, lon2] = self.0;
                let (sa, ca, s12, good) = inverse_samples_simd(
                    S::load_unaligned(&lat1[at..]),
                    S::load_unaligned(&lon1[at..]),
                    S::load_unaligned(&lat2[at..]),
                    S::load_unaligned(&lon2[at..]),
                    &InverseSeries::WGS84,
                );
                sa.store_unaligned(&mut out[0][at..]);
                ca.store_unaligned(&mut out[1][at..]);
                s12.store_unaligned(&mut out[2][at..]);
                solved |= S::bitmask(good) << at;
                at += S::LANES;
            }
            (out, solved)
        }
    }

    #[test]
    fn all_instruction_sets_have_the_same_results() {
        let mut random = Random(2);
        for i in 0..1000 {
            let mut points = [[0.0; 8]; 4];
            for lane in 0..8 {
                let point = random.points(3 * i + lane);
                for (column, value) in points.iter_mut().zip(point) {
                    column[lane] = value;
                }
            }
            for isa in ISAS {
                let (out, solved) = dispatch_isa(isa, Eight(&points));
                assert_eq!(solved, 0xff);
                for lane in 0..8 {
                    let [lat1, lon1, lat2, lon2] = points.map(|column| column[lane]);
                    let single =
                        inverse_samples(lat1, lon1, lat2, lon2, &InverseSeries::WGS84).unwrap();
                    let vector = (out[0][lane], out[1][lane], out[2][lane]);
                    assert_eq!(vector, single, "{isa:?}, ({lat1}, {lon1}, {lat2}, {lon2})");
                }
            }
        }
    }

    /// Pairs from an array.
    struct Given<'a>(&'a [[f64; 4]]);

    impl Pairs for Given<'_> {
        fn get(&self, at: usize) -> [f64; 4] {
            self.0[at]
        }

        #[inline(always)]
        fn load<S: SimdF64>(&self, at: usize, series: &InverseSeries) -> [Point<S>; 2] {
            let mut x = [[0.0; 8]; 4];
            for lane in 0..S::LANES {
                for (column, value) in x.iter_mut().zip(self.0[at + lane]) {
                    column[lane] = value;
                }
            }
            let [lat1, lon1, lat2, lon2] = x.map(|x| S::load_unaligned(&x));
            [
                Point::new(lat1, lon1, series),
                Point::new(lat2, lon2, series),
            ]
        }
    }

    /// Checks all results of a mode against `expected`.
    fn check_list<const MODE: u8>(pairs: &[[f64; 4]], expected: &[[f64; COLUMNS]]) {
        let (n, series) = (pairs.len(), &InverseSeries::WGS84);
        let check = |columns: &[Vec<f64>; COLUMNS], place: &str| {
            for (i, x) in expected.iter().enumerate() {
                for (j, column) in columns.iter().enumerate() {
                    let same = !has(MODE, j) || column[i].to_bits() == x[j].to_bits();
                    let nan = has(MODE, j) && column[i].is_nan() && x[j].is_nan();
                    assert!(
                        same || nan,
                        "{place}, mode {MODE}, {i} of {n}, column {j}: {:?}, {} and {}",
                        pairs[i],
                        column[i],
                        x[j]
                    );
                }
            }
        };
        let empty = || core::array::from_fn(|_| vec![1.0; n]);
        for isa in ISAS {
            let mut columns: [Vec<f64>; COLUMNS] = empty();
            let list = List::<_, MODE> {
                pairs: Given(pairs),
                n,
                ell: &WGS84_GEOD,
                series,
                out: Results::all(columns.each_mut().map(|x| &mut x[..])),
            };
            dispatch_isa(isa, list);
            check(&columns, isa.as_str());
        }
        let mut columns: [Vec<f64>; COLUMNS] = empty();
        let out = Results::all(columns.each_mut().map(|x| &mut x[..]));
        solve_list::<_, MODE>(Given(pairs), n, &WGS84_GEOD, series, out);
        check(&columns, "active");
        for (pair, x) in pairs.iter().zip(expected) {
            let single = solve_single::<MODE>(*pair, &WGS84_GEOD, series);
            for j in 0..COLUMNS {
                let same = single[j].to_bits() == x[j].to_bits();
                assert!(!has(MODE, j) || same || x[j].is_nan(), "{pair:?}, {j}");
            }
        }
    }

    /// Results of a mode with slopes, one row for each pair.
    fn with_slopes<const MODE: u8>(isa: CpuIsa, pairs: &[[f64; 4]]) -> Vec<[f64; 3 + SLOPES]> {
        let n = pairs.len();
        let mut first = [vec![1.0; n], vec![1.0; n], vec![1.0; n]];
        let mut slopes: [Vec<f64>; SLOPES] = core::array::from_fn(|_| vec![1.0; n]);
        let list = List::<_, MODE> {
            pairs: Given(pairs),
            n,
            ell: &WGS84_GEOD,
            series: &InverseSeries::WGS84,
            out: Results::with_slopes(
                first.each_mut().map(|x| &mut x[..]),
                slopes.each_mut().map(|x| &mut x[..]),
            ),
        };
        dispatch_isa(isa, list);
        (0..n)
            .map(|i| core::array::from_fn(|j| if j < 3 { first[j][i] } else { slopes[j - 3][i] }))
            .collect()
    }

    #[test]
    fn slopes_are_exact() {
        // From central differences with 45 digits
        let exact: [([f64; 4], [f64; SLOPES]); 7] = [
            (
                [40.64, -73.78, 51.47, -0.46],
                [
                    -69307.5673482283,
                    -34341.875290971904,
                    66093.0155872886,
                    0.6564632606614298,
                    -1.2425787398961399,
                    -0.25184391961198493,
                    1.018766060570098,
                    -0.8010687265021218,
                    0.6199227424909237,
                ],
            ),
            (
                [-33.9, 151.2, 34.05, -118.2],
                [
                    -53549.19582852987,
                    53239.61544871011,
                    81000.36812374866,
                    -0.2962179677950948,
                    -0.9257308257888893,
                    0.42157872494676624,
                    0.9240840497531353,
                    0.29672832910303387,
                    0.42478579045693066,
                ],
            ),
            (
                [10.0, 20.0, 10.001, 20.002],
                [
                    -49814.257252841955,
                    49813.661606939546,
                    97890.71165639393,
                    23038.968428988584,
                    -23039.040272915,
                    11519.415349728653,
                    23038.968446176666,
                    -23039.040255726864,
                    11519.58900650044,
                ],
            ),
            (
                [0.0, 10.0, 0.0, 30.0],
                [
                    1.4693679385278594e-25,
                    1.8367099231598242e-26,
                    111319.49079327357,
                    2.7282929123908732,
                    -2.904632134335109,
                    0.0,
                    2.904632134335109,
                    -2.7282929123908732,
                    0.0,
                ],
            ),
            (
                [30.0, 0.0, -29.6, 179.5],
                [
                    -97307.98148337138,
                    -97416.81775441155,
                    46216.8394331635,
                    -33.83274485622174,
                    -33.83366487916363,
                    -54.46672318843853,
                    33.97058303242121,
                    33.96647823202188,
                    54.186589319057504,
                ],
            ),
            (
                [12.0, 5.0, 60.0, 5.0],
                [
                    -110622.29012842222,
                    111412.28745777944,
                    0.0,
                    0.0,
                    0.0,
                    0.6762344262115346,
                    0.0,
                    0.0,
                    1.3197799228580616,
                ],
            ),
            (
                [-20.0, 170.0, -20.0, -175.0],
                [
                    4979.8756920752185,
                    4979.8756920752185,
                    104541.1548078481,
                    3.9558529656298376,
                    -4.0793172513492735,
                    0.1736377243171697,
                    4.0793172513492735,
                    -3.9558529656298376,
                    -0.1736377243171697,
                ],
            ),
        ];
        let pairs = exact.map(|(pair, _)| pair);
        let found = with_slopes::<MODE_SLOPES>(CpuIsa::Scalar, &pairs);
        for ((pair, expected), x) in exact.iter().zip(&found) {
            for part in 0..3 {
                let (expected, x) = (&expected[3 * part..][..3], &x[3 + 3 * part..][..3]);
                let size = expected.iter().fold(0.0, |s: f64, v| s.max(v.abs()));
                for j in 0..3 {
                    let error = (x[j] - expected[j]).abs() / size;
                    assert!(
                        error <= 2e-14,
                        "{pair:?}, {part}, {j}: {} and {}",
                        x[j],
                        expected[j]
                    );
                }
            }
        }
    }

    #[test]
    fn slopes_do_not_depend_on_the_list() {
        let mut random = Random(9);
        for n in [1, 2, 7, 8, 9, 63, 64, 65, 200] {
            let mut pairs: Vec<[f64; 4]> = (0..n).map(|i| random.points(i)).collect();
            for (i, pair) in pairs.iter_mut().enumerate() {
                match (i + n) % 17 {
                    1 => *pair = [pair[0], pair[1], pair[0], pair[1]],
                    3 => *pair = [90.0, 0.0, -90.0, pair[3]],
                    5 => *pair = [40.0, 10.0, 50.0, -170.0],
                    7 => pair[3] += 3.6e14,
                    9 => pair[2] = f64::NAN,
                    _ => {}
                }
            }
            let single: Vec<_> = pairs
                .iter()
                .map(|pair| with_slopes::<MODE_SLOPES>(CpuIsa::Scalar, &[*pair])[0])
                .collect();
            for isa in ISAS {
                let all = with_slopes::<MODE_SLOPES>(isa, &pairs);
                let length = with_slopes::<MODE_DIST_SLOPES>(isa, &pairs);
                for (i, pair) in pairs.iter().enumerate() {
                    for j in 0..3 + SLOPES {
                        let same = all[i][j].to_bits() == single[i][j].to_bits();
                        assert!(same || all[i][j].is_nan(), "{isa:?}, {pair:?}, {j}");
                        // Slopes are always numbers, and zero for invalid pairs
                        assert!(j < 3 || all[i][j].is_finite(), "{pair:?}, {j}");
                    }
                    for j in 2..6 {
                        let same = length[i][j].to_bits() == single[i][j].to_bits();
                        assert!(same || single[i][j].is_nan(), "{isa:?}, {pair:?}, {j}");
                    }
                }
            }
        }
    }

    #[test]
    fn lists_have_the_results_of_single_pairs() {
        let mut random = Random(3);
        for n in (0..=40).chain([63, 64, 65, 127, 128, 129, 1000]) {
            let mut pairs: Vec<[f64; 4]> = (0..n).map(|i| random.points(i)).collect();
            // Pairs without a direction, over a pole, with long longitudes, and invalid ones
            for (i, pair) in pairs.iter_mut().enumerate() {
                match (i + n) % 23 {
                    3 => *pair = [pair[0], pair[1], pair[0], pair[1]],
                    7 => *pair = [90.0, 0.0, -90.0, pair[3]],
                    11 => *pair = [40.0, 10.0, 50.0, -170.0],
                    13 => pair[3] += 3.6e14,
                    17 => pair[2] = f64::NAN,
                    19 => pair[0] = 90.5,
                    _ => {}
                }
            }
            let expected: Vec<[f64; COLUMNS]> = pairs
                .iter()
                .map(|pair| solve_single::<MODE_ALL>(*pair, &WGS84_GEOD, &InverseSeries::WGS84))
                .collect();
            check_list::<MODE_ALL>(&pairs, &expected);
            check_list::<MODE_BOTH>(&pairs, &expected);
            check_list::<MODE_DIST>(&pairs, &expected);
            check_list::<MODE_AZI>(&pairs, &expected);
            check_list::<MODE_DIST_AREA>(&pairs, &expected);
        }
    }

    #[test]
    fn exchanged_points_have_the_same_distance() {
        let mut random = Random(4);
        let series = &InverseSeries::WGS84;
        for i in 0..20_000 {
            let [lat1, lon1, lat2, lon2] = random.points(i);
            let there = solve_single::<MODE_DIST>([lat1, lon1, lat2, lon2], &WGS84_GEOD, series);
            let back = solve_single::<MODE_DIST>([lat2, lon2, lat1, lon1], &WGS84_GEOD, series);
            assert_eq!(there[2].to_bits(), back[2].to_bits());
        }
    }
}
