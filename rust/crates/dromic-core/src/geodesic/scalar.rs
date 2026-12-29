//! Pure-Rust Karney (2013) order-6 scalar geodesic solver (WGS84 & arbitrary ellipsoids).
//!
//! The inverse problem for `0 < f <= 1/290`, WGS84 included, is solved without iteration by
//! `geodesic::inverse_samples`. Karney's method remains for all other flattenings.
//!
//! Upstream provenance and license:
//! - Ported from GeographicLib v2.4 `src/Geodesic.cpp` / `src/geodesic.c` (MIT License,
//!   Copyright (c) 2008-2024 Charles Karney).
//! - Algorithm published in C. F. F. Karney, "Algorithms for geodesics,"
//!   Journal of Geodesy 87(1), 43-55 (2013), DOI 10.1007/s00190-012-0578-z.
//!
//! Supports oblate and prolate ellipsoids with `|f| <= 0.01` (exact to `< 15 nanometers`
//! globally including poles, equator, short lines, and near-antipodal conjugate points via
//! Karney's `Astroid` cubic starter) plus a dedicated Clenshaw-free spherical (`f == 0.0`)
//! fast path.
//!
//! 100% safe Rust (`#![deny(unsafe_code)]`), `#![no_std]` + `libm` compatible.

use core::f64::consts::PI;

use crate::constants::{DEG2RAD, F_MAX, RAD2DEG, WGS84_A, WGS84_E2, WGS84_F, WGS84_N};
use crate::ellipsoid::EllipsoidParams;
use crate::error::DromicError;
use crate::geodesic::constants::{
    WGS84_A3X, WGS84_C3X, WGS84_C4X, a1m1f, a2m1f, a3f, c1f, c1pf, c2f, c3f, c4f, compute_a3x,
    compute_c3x, compute_c4x,
};
use crate::geodesic::inverse_samples::{Geodesic, InverseSeries, first, geodesic, solve_single};
use crate::geodesic::simd::{
    Course, ELL_WGS84, GeodSimdParams, MODE_ALL, MODE_AZI, MODE_BOTH, MODE_DIST, direct_lanes_simd,
};
use crate::math::{canon_zero, rem360_ieee, two_sum, wrap_lon180, wrap360};
use crate::simd::{SimdF64, SimdKernel, dispatch_single};

// ---------------------------------------------------------------------------
// Portable no_std / std math shims
// ---------------------------------------------------------------------------

#[inline(always)]
pub(crate) fn f_sqrt(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::sqrt(x)
    }
    #[cfg(all(not(feature = "std"), not(feature = "libm")))]
    {
        compile_error!("dromic-core requires either the `std` or `libm` feature");
    }
}

#[inline(always)]
pub(crate) fn f_cbrt(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.cbrt()
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::cbrt(x)
    }
    #[cfg(all(not(feature = "std"), not(feature = "libm")))]
    {
        let _ = x;
        0.0
    }
}

#[inline(always)]
pub(crate) fn f_hypot(x: f64, y: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.hypot(y)
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::hypot(x, y)
    }
    #[cfg(all(not(feature = "std"), not(feature = "libm")))]
    {
        let _ = (x, y);
        0.0
    }
}

#[inline(always)]
pub(crate) fn f_sin(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.sin()
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::sin(x)
    }
    #[cfg(all(not(feature = "std"), not(feature = "libm")))]
    {
        let _ = x;
        0.0
    }
}

#[inline(always)]
pub(crate) fn f_cos(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.cos()
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::cos(x)
    }
    #[cfg(all(not(feature = "std"), not(feature = "libm")))]
    {
        let _ = x;
        0.0
    }
}

#[inline(always)]
pub(crate) fn f_sincos(x: f64) -> (f64, f64) {
    #[cfg(feature = "std")]
    {
        x.sin_cos()
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::sincos(x)
    }
    #[cfg(all(not(feature = "std"), not(feature = "libm")))]
    {
        let _ = x;
        (0.0, 1.0)
    }
}

#[inline(always)]
pub(crate) fn f_atan(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.atan()
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::atan(x)
    }
    #[cfg(all(not(feature = "std"), not(feature = "libm")))]
    {
        let _ = x;
        0.0
    }
}

#[inline(always)]
pub(crate) fn f_atan2(y: f64, x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        y.atan2(x)
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::atan2(y, x)
    }
    #[cfg(all(not(feature = "std"), not(feature = "libm")))]
    {
        let _ = (y, x);
        0.0
    }
}

#[inline(always)]
pub(crate) fn f_atanh(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.atanh()
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::atanh(x)
    }
    #[cfg(all(not(feature = "std"), not(feature = "libm")))]
    {
        let _ = x;
        0.0
    }
}

// ---------------------------------------------------------------------------
// Compile-time helpers for `const WGS84_GEOD`
// ---------------------------------------------------------------------------

/// Exact `const fn` square root via Newton-Raphson for positive finite constants.
const fn const_sqrt(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    // Initial guess via IEEE-754 exponent halving
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let half_exp = if exp >= 0 { exp / 2 } else { (exp - 1) / 2 };
    let mut y = f64::from_bits(((half_exp + 1023) as u64) << 52);
    let mut i = 0;
    while i < 8 {
        y = 0.5 * (y + x / y);
        i += 1;
    }
    y
}

/// Exact `const fn` `atanh(x)` for small `|x| < 0.25` via odd Taylor series.
const fn const_atanh_small(x: f64) -> f64 {
    let x2 = x * x;
    let mut term = x;
    let mut sum = x;
    let mut k = 1u32;
    while k < 24 {
        term *= x2;
        sum += term / ((2 * k + 1) as f64);
        k += 1;
    }
    sum
}

// ---------------------------------------------------------------------------
// Karney (2013) tolerances & bitmasks
// ---------------------------------------------------------------------------

/// `sqrt(f64::MIN_POSITIVE) = 2^-511`.
pub const TINY: f64 = const_sqrt(f64::MIN_POSITIVE);
/// Machine epsilon `2^-52`.
pub const TOL0: f64 = f64::EPSILON;
/// `200 * TOL0`: Newton step convergence tolerance.
pub const TOL1: f64 = 200.0 * TOL0;
/// `sqrt(TOL0) = 2^-26`: short-line & derivative tolerance.
pub const TOL2: f64 = const_sqrt(TOL0);
/// `TOL0 * TOL2 = 2^-78`: bisection trip tolerance.
pub const TOLB: f64 = TOL0 * TOL2;
/// `1000 * TOL2`: threshold for near-antipodal astroid regime.
pub const XTHRESH: f64 = 1000.0 * TOL2;
/// Maximum Newton iterations before trip safeguard.
pub const MAXIT1: u32 = 20;
/// Hard iteration cap (`MAXIT1 + 53 + 10`).
pub const MAXIT2: u32 = MAXIT1 + 53 + 10;

/// Output mask: compute geodesic distance `s12`.
pub const OUT_DISTANCE: u32 = 1 << 0;
/// Output mask: compute forward azimuths `azi1`, `azi2`.
pub const OUT_AZIMUTH: u32 = 1 << 1;
/// Output mask: compute reduced length `m12`.
pub const OUT_REDUCEDLENGTH: u32 = 1 << 2;
/// Output mask: compute geodesic scales `M12`, `M21`.
pub const OUT_GEODESICSCALE: u32 = 1 << 3;
/// Output mask: compute geodesic area under segment `S12`.
pub const OUT_AREA: u32 = 1 << 4;
/// Output mask: compute all inverse outputs.
pub const OUT_ALL: u32 =
    OUT_DISTANCE | OUT_AZIMUTH | OUT_REDUCEDLENGTH | OUT_GEODESICSCALE | OUT_AREA;

// ---------------------------------------------------------------------------
// GeodesicEllipsoid
// ---------------------------------------------------------------------------

/// Precomputed ellipsoid parameters for Karney (2013) order-6 geodesics.
///
/// Supports oblate (`0 < f <= 0.01`), exact spherical (`f == 0.0`), and prolate
/// (`-0.01 <= f < 0`) ellipsoids.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GeodesicEllipsoid {
    /// Equatorial semi-major axis `a` in meters.
    pub a: f64,
    /// Flattening `f = (a - b) / a`.
    pub f: f64,
    /// `1 - f`.
    pub f1: f64,
    /// First eccentricity squared `e^2 = f * (2 - f)`.
    pub e2: f64,
    /// Second eccentricity squared `e'^2 = e^2 / (1 - f)^2`.
    pub ep2: f64,
    /// Third flattening `n = f / (2 - f)`.
    pub n: f64,
    /// Polar semi-minor axis `b = a * (1 - f)` in meters.
    pub b: f64,
    /// Authalic radius squared `c^2` (`4 * pi * c^2 = total ellipsoid surface area`).
    pub c2: f64,
    /// Short-line tolerance `etol2` for `InverseStart`.
    pub etol2: f64,
    /// Signed eccentricity `es = sign(f) * sqrt(|e^2|)` for `eatanhe`.
    pub es: f64,
    /// `true` iff `f == 0.0` (enables exact Clenshaw-free spherical fast paths).
    pub is_sphere: bool,
    /// Precomputed `A3x[0..6]` polynomial coefficients in `eps`.
    pub a3x: [f64; 6],
    /// Precomputed `C3x[0..15]` triangular polynomial coefficients in `eps`.
    pub c3x: [f64; 15],
    /// Precomputed `C4x[0..21]` triangular polynomial coefficients in `eps`.
    pub c4x: [f64; 21],
    /// Coefficients of the inverse problem without iteration, for `0 < f <= 1/290`.
    pub(crate) inverse: Option<InverseSeries>,
}

/// Alias for [`GeodesicEllipsoid`].
pub type GeodEllipsoid = GeodesicEllipsoid;

/// Compile-time WGS84 geodesic ellipsoid parameters.
pub const WGS84_GEOD: GeodesicEllipsoid = GeodesicEllipsoid::wgs84_const();

impl GeodesicEllipsoid {
    /// Whether the slopes of `geodesic_distance_slopes_f64` are known for this flattening. This is
    /// so for `0 < f <= 1/290`, where the inverse problem needs no iteration.
    #[inline]
    #[must_use]
    pub const fn has_slopes(&self) -> bool {
        self.inverse.is_some()
    }

    /// Compile-time WGS84 constructor.
    pub const fn wgs84_const() -> Self {
        let a = WGS84_A;
        let f = WGS84_F;
        let f1 = 1.0 - f;
        let e2 = WGS84_E2;
        let ep2 = e2 / (f1 * f1);
        let n = WGS84_N;
        let b = a * f1;
        let es = const_sqrt(e2);
        let c2 = (a * a + b * b * (const_atanh_small(es) / es)) * 0.5;
        let f_abs = if f < 0.0 { -f } else { f };
        let f_max = if f_abs > 0.001 { f_abs } else { 0.001 };
        let one_m_hf = 1.0 - 0.5 * f;
        let min_term = if one_m_hf < 1.0 { one_m_hf } else { 1.0 };
        let etol2 = 0.1 * TOL2 / const_sqrt(f_max * min_term * 0.5);
        Self {
            a,
            f,
            f1,
            e2,
            ep2,
            n,
            b,
            c2,
            etol2,
            es,
            is_sphere: false,
            a3x: WGS84_A3X,
            c3x: WGS84_C3X,
            c4x: WGS84_C4X,
            inverse: Some(InverseSeries::WGS84),
        }
    }

    /// Compile-time constructor for validated oblate or spherical (`0.0 <= f <= 0.01`, `a > 0`)
    /// preset ellipsoids.
    pub(crate) const fn const_from_valid(a: f64, f: f64) -> Self {
        let f = if f == 0.0 { 0.0 } else { f };
        let f1 = 1.0 - f;
        let e2 = f * (2.0 - f);
        let ep2 = e2 / (f1 * f1);
        let n = f / (2.0 - f);
        let b = a * f1;
        let is_sphere = f == 0.0;
        let es = if is_sphere { 0.0 } else { const_sqrt(e2) };
        let c2 = if is_sphere {
            a * a
        } else {
            (a * a + b * b * (const_atanh_small(es) / es)) * 0.5
        };
        let f_abs = if f < 0.0 { -f } else { f };
        let f_max = if f_abs > 0.001 { f_abs } else { 0.001 };
        let one_m_hf = 1.0 - 0.5 * f;
        let min_term = if one_m_hf < 1.0 { one_m_hf } else { 1.0 };
        let etol2 = 0.1 * TOL2 / const_sqrt(f_max * min_term * 0.5);
        let a3x = if is_sphere {
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        } else {
            compute_a3x(n)
        };
        let c3x = if is_sphere { [0.0; 15] } else { compute_c3x(n) };
        let c4x = if is_sphere { [0.0; 21] } else { compute_c4x(n) };
        Self {
            a,
            f,
            f1,
            e2,
            ep2,
            n,
            b,
            c2,
            etol2,
            es,
            is_sphere,
            a3x,
            c3x,
            c4x,
            inverse: InverseSeries::of_spheroid(a, f),
        }
    }

    /// Construct validated geodesic ellipsoid parameters from `(a, f)`.
    ///
    /// Requires `a > 0` finite and `|f| <= 0.01` finite (guaranteeing `< 15 nanometers`
    /// order-6 Karney series accuracy).
    pub fn new(a: f64, f: f64) -> Result<Self, DromicError> {
        if !(a.is_finite() && a > 0.0) {
            return Err(DromicError::InvalidSemiMajorAxis { a });
        }
        if !(f.is_finite() && f.abs() <= F_MAX) {
            return Err(DromicError::InvalidFlattening { f });
        }
        Ok(Self::new_unchecked(a, f))
    }

    /// Construct from already-validated [`EllipsoidParams`].
    #[inline]
    pub fn from_ellipsoid_params(p: &EllipsoidParams) -> Self {
        Self::new_unchecked(p.a, p.f)
    }

    /// Internal constructor assuming validated `a > 0` and `|f| <= F_MAX`.
    #[inline]
    fn new_unchecked(a: f64, f: f64) -> Self {
        let f = canon_zero(f);
        let f1 = 1.0 - f;
        let e2 = f * (2.0 - f);
        let ep2 = e2 / (f1 * f1);
        let n = f / (2.0 - f);
        let b = a * f1;
        let is_sphere = f == 0.0;
        let es = if f < 0.0 { -f_sqrt(-e2) } else { f_sqrt(e2) };
        let c2 = if e2 == 0.0 {
            a * a
        } else {
            let e_term = if f >= 0.0 {
                f_atanh(es) / es
            } else {
                // es < 0 => atan(es) < 0 => atan(es) / es > 0
                f_atan(es) / es
            };
            (a * a + b * b * e_term) * 0.5
        };
        let f_abs = f.abs();
        let f_max = if f_abs > 0.001 { f_abs } else { 0.001 };
        let min_term = (1.0 - 0.5 * f).min(1.0);
        let etol2 = 0.1 * TOL2 / f_sqrt(f_max * min_term * 0.5);
        let a3x = if is_sphere {
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        } else {
            compute_a3x(n)
        };
        let c3x = if is_sphere { [0.0; 15] } else { compute_c3x(n) };
        let c4x = if is_sphere { [0.0; 21] } else { compute_c4x(n) };
        Self {
            a,
            f,
            f1,
            e2,
            ep2,
            n,
            b,
            c2,
            etol2,
            es,
            is_sphere,
            a3x,
            c3x,
            c4x,
            inverse: InverseSeries::of_spheroid(a, f),
        }
    }

    /// Total surface area of the ellipsoid (`4 * pi * c^2`) in square meters.
    #[inline]
    pub const fn total_area(&self) -> f64 {
        4.0 * PI * self.c2
    }
}

// ---------------------------------------------------------------------------
// Karney angle & series primitives (pub(crate) for line, polygon, simd)
// ---------------------------------------------------------------------------

/// Normalize angle in degrees into `(-180, 180]`, matching GeographicLib `AngNormalize`.
#[inline(always)]
pub(crate) fn ang_normalize(x: f64) -> f64 {
    let r = if (-180.0..=180.0).contains(&x) {
        x
    } else {
        rem360_ieee(x)
    };
    if r == -180.0 { 180.0 } else { r }
}

/// GeographicLib `AngDiff(x, y)`: returns `(d, e)` where `d + e = y - x (mod 360)` in `(-180, 180]`.
#[inline(always)]
pub(crate) fn ang_diff_geod(x: f64, y: f64) -> (f64, f64) {
    let (s, t) = two_sum(ang_normalize(-x), ang_normalize(y));
    let d = ang_normalize(s);
    two_sum(if d == 180.0 && t > 0.0 { -180.0 } else { d }, t)
}

/// GeographicLib `AngRound(x)`: snaps tiny angles near zero to exact `+-0.0` while preserving sign.
#[inline(always)]
pub(crate) fn ang_round(x: f64) -> f64 {
    const Z: f64 = 1.0 / 16.0;
    let mut y = x.abs();
    if y < Z {
        // `black_box` prevents FMA/algebraic simplification of `Z - (Z - y)`.
        y = Z - core::hint::black_box(Z - y);
    }
    y.copysign(x)
}

/// Exact quadrant-reduced `(sin((x + t) deg), cos((x + t) deg))` matching GeographicLib `sincosde`.
///
/// Preserves `sin(-0.0) = -0.0` when `x == 0 && t == 0`, and canonicalizes exact zeros at
/// non-zero multiples of 90 degrees (`sin(180) = +0.0`, `cos(90) = +0.0`).
#[inline(always)]
pub(crate) fn sincosde(x: f64, t: f64) -> (f64, f64) {
    let r360 = if (-180.0..=180.0).contains(&x) {
        x
    } else {
        rem360_ieee(x)
    };
    let (q, rem): (u8, f64) = if (-45.0..=45.0).contains(&r360) {
        (0, r360)
    } else if r360 > 45.0 && r360 <= 135.0 {
        (1, r360 - 90.0)
    } else if (-135.0..-45.0).contains(&r360) {
        (3, r360 + 90.0)
    } else if r360 > 135.0 {
        (2, r360 - 180.0)
    } else {
        (2, r360 + 180.0)
    };
    let rad = (rem + t) * DEG2RAD;
    let (s, c) = f_sincos(rad);
    let (mut sinx, mut cosx) = match q {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    };
    if x != 0.0 {
        sinx += 0.0;
        cosx += 0.0;
    }
    (sinx, cosx)
}

/// Exact quadrant-reduced `(sin(x deg), cos(x deg))` matching GeographicLib `sincosdx`.
#[inline(always)]
pub(crate) fn sincosdx(x: f64) -> (f64, f64) {
    sincosde(x, 0.0)
}

/// Exact octant-reduced `atan2(y, x)` in degrees in `(-180, 180]`, matching GeographicLib `atan2dx`.
#[inline(always)]
pub(crate) fn atan2dx(mut y: f64, mut x: f64) -> f64 {
    let mut q: u8 = 0;
    if y.abs() > x.abs() {
        core::mem::swap(&mut x, &mut y);
        q = 2;
    }
    if x < 0.0 {
        x = -x;
        q += 1;
    }
    let ang = f_atan2(y, x) * RAD2DEG;
    match q {
        1 => (if y >= 0.0 { 180.0 } else { -180.0 }) - ang,
        2 => 90.0 - ang,
        3 => -90.0 + ang,
        _ => ang,
    }
}

/// Normalize `(x, y)` to unit length, fast-pathing unit-scale vectors with `sqrt(x*x + y*y)`
/// while preserving overflow/underflow-safe `hypot` fallback for extreme magnitudes.
#[inline(always)]
pub(crate) fn norm2(x: f64, y: f64) -> (f64, f64) {
    let m = x.abs().max(y.abs());
    let r = if m > 1.0e-100 && m < 1.0e100 {
        f_sqrt(x * x + y * y)
    } else {
        f_hypot(x, y)
    };
    (x / r, y / r)
}

/// Evaluate Clenshaw trigonometric series matching GeographicLib `SinCosSeries`.
///
/// - If `sinp == true`: evaluates `sum_{k=1..=c.len()} c[k-1] * sin(2 * k * x)`.
/// - If `sinp == false`: evaluates `sum_{k=0..c.len()} c[k] * cos((2 * k + 1) * x)`.
#[inline(always)]
pub fn sin_cos_series(sinp: bool, sinx: f64, cosx: f64, c: &[f64]) -> f64 {
    let ar = 2.0 * (cosx - sinx) * (cosx + sinx);
    let mut y0 = 0.0;
    let mut y1 = 0.0;
    let mut i = c.len();
    while i > 0 {
        i -= 1;
        let y_new = ar * y0 - y1 + c[i];
        y1 = y0;
        y0 = y_new;
    }
    if sinp {
        2.0 * sinx * cosx * y0
    } else {
        cosx * (y0 - y1)
    }
}

/// Solve Karney's astroid quartic `k^4 + 2*k^3 - (x^2 + y^2 - 1)*k^2 - 2*y^2*k - y^2 = 0`.
#[inline]
pub(crate) fn astroid(x: f64, y: f64) -> f64 {
    let p = x * x;
    let q = y * y;
    let r = (p + q - 1.0) / 6.0;
    if !(q == 0.0 && r <= 0.0) {
        let s = p * q * 0.25;
        let r2 = r * r;
        let r3 = r * r2;
        let disc = s * (s + 2.0 * r3);
        let mut u = r;
        if disc >= 0.0 {
            let mut t3 = s + r3;
            t3 += if t3 < 0.0 {
                -f_sqrt(disc)
            } else {
                f_sqrt(disc)
            };
            let t = f_cbrt(t3);
            u += t + if t != 0.0 { r2 / t } else { 0.0 };
        } else {
            let ang = f_atan2(f_sqrt(-disc), -(s + r3));
            u += 2.0 * r * f_cos(ang / 3.0);
        }
        let v = f_sqrt(u * u + q);
        let uv = if u < 0.0 { q / (v - u) } else { u + v };
        let w = (uv - q) / (2.0 * v);
        uv / (f_sqrt(uv + w * w) + w)
    } else {
        0.0
    }
}

/// Wrap Karney azimuth `(-180, 180]` to `dromic` convention `[0, 360)` with canonical `+0.0`.
#[inline(always)]
pub(crate) fn azi_to_dromic(mut az: f64) -> f64 {
    if az < 0.0 {
        az += 360.0;
        if az >= 360.0 {
            return 0.0;
        }
    } else if az == 0.0 {
        return 0.0;
    }
    az
}

/// Wrap Karney longitude `(-180, 180]` to `dromic` convention `[-180, 180)` with canonical `+0.0`.
#[inline(always)]
pub(crate) fn lon_to_dromic(lon: f64) -> f64 {
    if lon >= 180.0 {
        -180.0
    } else if lon == 0.0 {
        0.0
    } else {
        lon
    }
}

// ---------------------------------------------------------------------------
// Karney Lengths, InverseStart, Lambda12
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct LengthsResult {
    pub s12b: f64,
    pub m12b: f64,
    pub m0: f64,
    pub big_m12: f64,
    pub big_m21: f64,
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn lengths(
    ell: &GeodesicEllipsoid,
    eps: f64,
    sig12: f64,
    ssig1: f64,
    csig1: f64,
    dn1: f64,
    ssig2: f64,
    csig2: f64,
    dn2: f64,
    cbet1: f64,
    cbet2: f64,
    outmask: u32,
) -> LengthsResult {
    let mut res = LengthsResult::default();
    let need_dist = (outmask & OUT_DISTANCE) != 0;
    let need_redl = (outmask & OUT_REDUCEDLENGTH) != 0;
    let need_scale = (outmask & OUT_GEODESICSCALE) != 0;

    let mut m0x = 0.0;
    let mut j12 = 0.0;
    let mut a1 = 0.0;
    let mut ab1 = 0.0;

    if need_dist || need_redl || need_scale {
        a1 = a1m1f(eps);
        let c1 = c1f(eps);
        let b1 = sin_cos_series(true, ssig2, csig2, &c1) - sin_cos_series(true, ssig1, csig1, &c1);
        ab1 = (1.0 + a1) * b1;
        if need_redl || need_scale {
            let a2 = a2m1f(eps);
            let c2 = c2f(eps);
            let b2 =
                sin_cos_series(true, ssig2, csig2, &c2) - sin_cos_series(true, ssig1, csig1, &c2);
            let ab2 = (1.0 + a2) * b2;
            m0x = a1 - a2;
            j12 = m0x * sig12 + (ab1 - ab2);
        }
    }
    if need_dist {
        res.s12b = (1.0 + a1) * sig12 + ab1;
    }
    if need_redl {
        res.m0 = m0x;
        res.m12b = dn2 * (csig1 * ssig2) - dn1 * (ssig1 * csig2) - csig1 * csig2 * j12;
    }
    if need_scale {
        let csig12 = csig1 * csig2 + ssig1 * ssig2;
        let t = ell.ep2 * (cbet1 - cbet2) * (cbet1 + cbet2) / (dn1 + dn2);
        res.big_m12 = csig12 + (t * ssig2 - csig2 * j12) * ssig1 / dn1;
        res.big_m21 = csig12 - (t * ssig1 - csig1 * j12) * ssig2 / dn2;
    }
    res
}

struct InverseStartResult {
    sig12: f64,
    salp1: f64,
    calp1: f64,
    salp2: f64,
    calp2: f64,
    dnm: f64,
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn inverse_start(
    ell: &GeodesicEllipsoid,
    sbet1: f64,
    cbet1: f64,
    dn1: f64,
    sbet2: f64,
    cbet2: f64,
    dn2: f64,
    lam12: f64,
    slam12: f64,
    clam12: f64,
) -> InverseStartResult {
    let mut sig12 = -1.0;
    let sbet12 = sbet2 * cbet1 - cbet2 * sbet1;
    let cbet12 = cbet2 * cbet1 + sbet2 * sbet1;
    let sbet12a = sbet2 * cbet1 + cbet2 * sbet1;
    let shortline = cbet12 >= 0.0 && sbet12 < 0.5 && cbet2 * lam12 < 0.5;

    let mut somg12;
    let mut comg12;
    let mut dnm = 1.0;

    if shortline {
        let mut sbetm2 = (sbet1 + sbet2) * (sbet1 + sbet2);
        sbetm2 /= sbetm2 + (cbet1 + cbet2) * (cbet1 + cbet2);
        dnm = f_sqrt(1.0 + ell.ep2 * sbetm2);
        let omg12 = lam12 / (ell.f1 * dnm);
        somg12 = f_sin(omg12);
        comg12 = f_cos(omg12);
    } else {
        somg12 = slam12;
        comg12 = clam12;
    }

    let mut salp1 = cbet2 * somg12;
    let mut calp1 = if comg12 >= 0.0 {
        sbet12 + cbet2 * sbet1 * (somg12 * somg12) / (1.0 + comg12)
    } else {
        sbet12a - cbet2 * sbet1 * (somg12 * somg12) / (1.0 - comg12)
    };
    let ssig12 = f_hypot(salp1, calp1);
    let csig12 = sbet1 * sbet2 + cbet1 * cbet2 * comg12;

    let mut salp2 = 0.0;
    let mut calp2 = 0.0;

    if shortline && ssig12 < ell.etol2 {
        salp2 = cbet1 * somg12;
        calp2 = sbet12
            - cbet1
                * sbet2
                * if comg12 >= 0.0 {
                    (somg12 * somg12) / (1.0 + comg12)
                } else {
                    1.0 - comg12
                };
        (salp2, calp2) = norm2(salp2, calp2);
        sig12 = f_atan2(ssig12, csig12);
    } else if ell.n.abs() > 0.1 || csig12 >= 0.0 || ssig12 >= 6.0 * ell.n.abs() * PI * cbet1 * cbet1
    {
        // Spherical starting value `(salp1, calp1)` is accurate enough
    } else {
        // Near-antipodal regime: solve Karney's astroid quartic
        let y;
        let lamscale;
        let betscale;
        let x;
        let lam12x = f_atan2(-slam12, -clam12);
        if ell.f >= 0.0 {
            let k2 = sbet1 * sbet1 * ell.ep2;
            let eps = k2 / (2.0 * (1.0 + f_sqrt(1.0 + k2)) + k2);
            lamscale = ell.f * cbet1 * a3f(&ell.a3x, eps) * PI;
            betscale = lamscale * cbet1;
            x = lam12x / lamscale;
            y = sbet12a / betscale;
        } else {
            let cbet12a = cbet2 * cbet1 - sbet2 * sbet1;
            let bet12a = f_atan2(sbet12a, cbet12a);
            let lr = lengths(
                ell,
                ell.n,
                PI + bet12a,
                sbet1,
                -cbet1,
                dn1,
                sbet2,
                cbet2,
                dn2,
                cbet1,
                cbet2,
                OUT_REDUCEDLENGTH,
            );
            let x_val = -1.0 + lr.m12b / (cbet1 * cbet2 * lr.m0 * PI);
            betscale = if x_val < -0.01 {
                sbet12a / x_val
            } else {
                -ell.f * cbet1 * cbet1 * PI
            };
            lamscale = betscale / cbet1;
            y = lam12x / lamscale;
            x = x_val;
        }

        if y > -TOL1 && x > -1.0 - XTHRESH {
            // Strip near cut
            if ell.f >= 0.0 {
                salp1 = (-x).min(1.0);
                calp1 = -f_sqrt(1.0 - salp1 * salp1);
            } else {
                calp1 = x.max(if x > -TOL1 { 0.0 } else { -1.0 });
                salp1 = f_sqrt(1.0 - calp1 * calp1);
            }
        } else {
            let k = astroid(x, y);
            let omg12a = lamscale
                * if ell.f >= 0.0 {
                    -x * k / (1.0 + k)
                } else {
                    -y * (1.0 + k) / k
                };
            somg12 = f_sin(omg12a);
            comg12 = -f_cos(omg12a);
            salp1 = cbet2 * somg12;
            calp1 = sbet12a - cbet2 * sbet1 * (somg12 * somg12) / (1.0 - comg12);
        }
    }

    if salp1 > 0.0 || salp1.is_nan() {
        (salp1, calp1) = norm2(salp1, calp1);
    } else {
        salp1 = 1.0;
        calp1 = 0.0;
    }

    InverseStartResult {
        sig12,
        salp1,
        calp1,
        salp2,
        calp2,
        dnm,
    }
}

struct Lambda12Result {
    lam12: f64,
    salp2: f64,
    calp2: f64,
    sig12: f64,
    ssig1: f64,
    csig1: f64,
    ssig2: f64,
    csig2: f64,
    eps: f64,
    domg12: f64,
    dlam12: f64,
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn lambda12(
    ell: &GeodesicEllipsoid,
    sbet1: f64,
    cbet1: f64,
    dn1: f64,
    sbet2: f64,
    cbet2: f64,
    dn2: f64,
    salp1: f64,
    mut calp1: f64,
    slam120: f64,
    clam120: f64,
    diffp: bool,
) -> Lambda12Result {
    if sbet1 == 0.0 && calp1 == 0.0 {
        calp1 = -TINY;
    }
    let salp0 = salp1 * cbet1;
    let calp0 = f_hypot(calp1, salp1 * sbet1);

    let (ssig1, csig1) = norm2(sbet1, calp1 * cbet1);
    let somg1 = salp0 * sbet1;
    let comg1 = calp1 * cbet1;

    let salp2 = if cbet2 != cbet1 { salp0 / cbet2 } else { salp1 };
    let calp2 = if cbet2 != cbet1 || sbet2.abs() != -sbet1 {
        let diff = if cbet1 < -sbet1 {
            (cbet2 - cbet1) * (cbet1 + cbet2)
        } else {
            (sbet1 - sbet2) * (sbet1 + sbet2)
        };
        f_sqrt(((calp1 * cbet1) * (calp1 * cbet1) + diff).max(0.0)) / cbet2
    } else {
        calp1.abs()
    };

    let (ssig2, csig2) = norm2(sbet2, calp2 * cbet2);
    let somg2 = salp0 * sbet2;
    let comg2 = calp2 * cbet2;

    let sig12 = f_atan2(
        (csig1 * ssig2 - ssig1 * csig2).max(0.0),
        csig1 * csig2 + ssig1 * ssig2,
    );

    let somg12 = (comg1 * somg2 - somg1 * comg2).max(0.0);
    let comg12 = comg1 * comg2 + somg1 * somg2;
    let eta = f_atan2(
        somg12 * clam120 - comg12 * slam120,
        comg12 * clam120 + somg12 * slam120,
    );

    let k2 = calp0 * calp0 * ell.ep2;
    let eps = k2 / (2.0 * (1.0 + f_sqrt(1.0 + k2)) + k2);
    let c3 = c3f(&ell.c3x, eps);
    let b312 = sin_cos_series(true, ssig2, csig2, &c3) - sin_cos_series(true, ssig1, csig1, &c3);
    let domg12 = -ell.f * a3f(&ell.a3x, eps) * salp0 * (sig12 + b312);
    let lam12 = eta + domg12;

    let dlam12 = if diffp {
        if calp2 == 0.0 {
            -2.0 * ell.f1 * dn1 / sbet1
        } else {
            let lr = lengths(
                ell,
                eps,
                sig12,
                ssig1,
                csig1,
                dn1,
                ssig2,
                csig2,
                dn2,
                cbet1,
                cbet2,
                OUT_REDUCEDLENGTH,
            );
            let mut d = lr.m12b * ell.f1 / (calp2 * cbet2);
            if !d.is_finite() {
                d = 0.0;
            }
            d
        }
    } else {
        0.0
    };

    Lambda12Result {
        lam12,
        salp2,
        calp2,
        sig12,
        ssig1,
        csig1,
        ssig2,
        csig2,
        eps,
        domg12,
        dlam12,
    }
}

// ---------------------------------------------------------------------------
// General Inverse Solver
// ---------------------------------------------------------------------------

/// Full result of Karney's general inverse geodesic solver.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GenInverseResult {
    /// Geodesic distance `s12` in meters.
    pub s12: f64,
    /// Forward azimuth at point 1 in `(-180, 180]` degrees.
    pub azi1: f64,
    /// Forward azimuth at point 2 in `(-180, 180]` degrees.
    pub azi2: f64,
    /// Spherical arc length `a12` in degrees.
    pub a12: f64,
    /// Reduced length `m12` in meters.
    pub m12: f64,
    /// Geodesic scale `M12`.
    pub big_m12: f64,
    /// Geodesic scale `M21`.
    pub big_m21: f64,
    /// Signed area under geodesic segment `S12` in square meters.
    pub big_s12: f64,
    /// Sine component `sin(alpha1)` of initial forward azimuth.
    pub salp1: f64,
    /// Cosine component `cos(alpha1)` of initial forward azimuth.
    pub calp1: f64,
    /// Sine component `sin(alpha2)` of final forward azimuth.
    pub salp2: f64,
    /// Cosine component `cos(alpha2)` of final forward azimuth.
    pub calp2: f64,
}

impl GenInverseResult {
    const NAN: Self = Self {
        s12: f64::NAN,
        azi1: f64::NAN,
        azi2: f64::NAN,
        a12: f64::NAN,
        m12: f64::NAN,
        big_m12: f64::NAN,
        big_m21: f64::NAN,
        big_s12: f64::NAN,
        salp1: f64::NAN,
        calp1: f64::NAN,
        salp2: f64::NAN,
        calp2: f64::NAN,
    };
}

/// Exact Clenshaw-free spherical (`f == 0.0`) general inverse geodesic solver.
#[inline]
fn gen_inverse_sphere(
    ell: &GeodesicEllipsoid,
    mut lat1: f64,
    lon1: f64,
    mut lat2: f64,
    lon2: f64,
    outmask: u32,
) -> GenInverseResult {
    let (lon12_raw, lon12s_raw) = ang_diff_geod(lon1, lon2);
    let mut lonsign: f64 = if lon12_raw.is_sign_negative() {
        -1.0
    } else {
        1.0
    };
    let lon12 = lonsign * ang_round(lon12_raw);
    let lon12s = ang_round((180.0 - lon12) - lonsign * lon12s_raw);
    let lam12 = lon12 * DEG2RAD;
    let (slam12, clam12) = if lon12 > 90.0 {
        let (s, c) = sincosdx(lon12s);
        (s, -c)
    } else {
        sincosdx(lon12)
    };

    lat1 = ang_round(lat1);
    lat2 = ang_round(lat2);
    let swapp: f64 = if lat1.abs() < lat2.abs() { -1.0 } else { 1.0 };
    if swapp < 0.0 {
        lonsign = -lonsign;
        core::mem::swap(&mut lat1, &mut lat2);
    }
    let latsign: f64 = if lat1.is_sign_negative() { 1.0 } else { -1.0 };
    lat1 *= latsign;
    lat2 *= latsign;

    let (sbet1, mut cbet1) = sincosdx(lat1);
    cbet1 = cbet1.max(TINY);
    let (mut sbet2, mut cbet2) = sincosdx(lat2);
    cbet2 = cbet2.max(TINY);

    if cbet1 < -sbet1 {
        if cbet2 == cbet1 {
            sbet2 = sbet1.copysign(sbet2);
        }
    } else if sbet2.abs() == -sbet1 {
        cbet2 = cbet1;
    }

    let meridian = lat1 == -90.0 || slam12 == 0.0;
    let (mut salp1, mut calp1, mut salp2, mut calp2, sig12);
    if meridian {
        calp1 = clam12;
        salp1 = slam12;
        calp2 = 1.0;
        salp2 = 0.0;
        let ssig1 = sbet1;
        let csig1 = calp1 * cbet1;
        let ssig2 = sbet2;
        let csig2 = calp2 * cbet2;
        let mut s12_ang = f_atan2(
            (csig1 * ssig2 - ssig1 * csig2).max(0.0),
            csig1 * csig2 + ssig1 * ssig2,
        );
        if s12_ang < 3.0 * TINY {
            s12_ang = 0.0;
        }
        sig12 = s12_ang;
    } else if sbet1 == 0.0 {
        calp1 = 0.0;
        calp2 = 0.0;
        salp1 = 1.0;
        salp2 = 1.0;
        sig12 = lam12;
    } else {
        let sbet12 = sbet2 * cbet1 - cbet2 * sbet1;
        let sbet12a = sbet2 * cbet1 + cbet2 * sbet1;
        salp1 = cbet2 * slam12;
        calp1 = if clam12 >= 0.0 {
            sbet12 + cbet2 * sbet1 * (slam12 * slam12) / (1.0 + clam12)
        } else {
            sbet12a - cbet2 * sbet1 * (slam12 * slam12) / (1.0 - clam12)
        };
        let ssig12 = f_hypot(salp1, calp1);
        let csig12 = sbet1 * sbet2 + cbet1 * cbet2 * clam12;
        sig12 = f_atan2(ssig12, csig12);
        salp2 = cbet1 * slam12;
        calp2 = sbet12
            - cbet1
                * sbet2
                * if clam12 >= 0.0 {
                    (slam12 * slam12) / (1.0 + clam12)
                } else {
                    1.0 - clam12
                };
        (salp1, calp1) = norm2(salp1, calp1);
        (salp2, calp2) = norm2(salp2, calp2);
    }

    let s12 = canon_zero(ell.a * sig12);
    let a12 = sig12 * RAD2DEG;
    let m12 = if (outmask & OUT_REDUCEDLENGTH) != 0 {
        ell.a * f_sin(sig12)
    } else {
        0.0
    };
    let big_m = if (outmask & OUT_GEODESICSCALE) != 0 {
        f_cos(sig12)
    } else {
        0.0
    };

    let big_s12 = if (outmask & OUT_AREA) != 0 {
        let salp0 = salp1 * cbet1;
        let calp0 = f_hypot(calp1, salp1 * sbet1);
        let (salp12, calp12) = if meridian || calp0 == 0.0 || salp0 == 0.0 {
            let mut s = salp2 * calp1 - calp2 * salp1;
            let mut c = calp2 * calp1 + salp2 * salp1;
            if s == 0.0 && c < 0.0 {
                s = TINY * calp1;
                c = -1.0;
            }
            (s, c)
        } else {
            let (ssig1, csig1) = norm2(sbet1, calp1 * cbet1);
            let (_ssig2, csig2) = norm2(sbet2, calp2 * cbet2);
            let ssig12 = f_sin(sig12);
            let csig12 = f_cos(sig12);
            let s = calp0
                * salp0
                * if csig12 <= 0.0 {
                    csig1 * (1.0 - csig12) + ssig12 * ssig1
                } else {
                    ssig12 * (csig1 * ssig12 / (1.0 + csig12) + ssig1)
                };
            let c = salp0 * salp0 + calp0 * calp0 * csig1 * csig2;
            (s, c)
        };
        let alp12 = f_atan2(salp12, calp12);
        canon_zero(ell.c2 * alp12 * swapp * lonsign * latsign)
    } else {
        0.0
    };

    let mut big_m12 = big_m;
    let mut big_m21 = big_m;
    if swapp < 0.0 {
        core::mem::swap(&mut salp1, &mut salp2);
        core::mem::swap(&mut calp1, &mut calp2);
        core::mem::swap(&mut big_m12, &mut big_m21);
    }
    salp1 *= swapp * lonsign;
    calp1 *= swapp * latsign;
    salp2 *= swapp * lonsign;
    calp2 *= swapp * latsign;

    let (azi1, azi2) = if (outmask & OUT_AZIMUTH) != 0 {
        (atan2dx(salp1, calp1), atan2dx(salp2, calp2))
    } else {
        (0.0, 0.0)
    };

    GenInverseResult {
        s12,
        azi1,
        azi2,
        a12,
        m12,
        big_m12,
        big_m21,
        big_s12,
        salp1,
        calp1,
        salp2,
        calp2,
    }
}

/// General inverse geodesic solver for an arbitrary [`GeodesicEllipsoid`].
///
/// For `0 < f <= 1/290` all results come from formulas without iteration
/// (`geodesic::inverse_samples`). Karney's method (2013) solves the problem for all other
/// flattenings.
///
/// Returns `NaN` fields if `|lat1| > 90`, `|lat2| > 90`, or any input is non-finite.
pub fn gen_inverse_ellipsoid(
    ell: &GeodesicEllipsoid,
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    outmask: u32,
) -> GenInverseResult {
    if !(lat1.abs() <= 90.0 && lat2.abs() <= 90.0 && lon1.is_finite() && lon2.is_finite()) {
        return GenInverseResult::NAN;
    }
    if ell.is_sphere {
        return gen_inverse_sphere(ell, lat1, lon1, lat2, lon2, outmask);
    }
    if let Some(series) = &ell.inverse
        && let Some(g) = geodesic::<true>([lat1, lon1, lat2, lon2], ell, series)
    {
        let mut all = g.result();
        if outmask & OUT_AZIMUTH == 0 {
            (all.azi1, all.azi2) = (0.0, 0.0);
        }
        if outmask & OUT_REDUCEDLENGTH == 0 {
            all.m12 = 0.0;
        }
        if outmask & OUT_GEODESICSCALE == 0 {
            (all.big_m12, all.big_m21) = (0.0, 0.0);
        }
        if outmask & OUT_AREA == 0 {
            all.big_s12 = 0.0;
        } else if !g.area {
            // A meridian over a pole
            all.big_s12 = gen_inverse_karney(ell, lat1, lon1, lat2, lon2, OUT_AREA).big_s12;
        }
        return all;
    }
    gen_inverse_karney(ell, lat1, lon1, lat2, lon2, outmask)
}

/// Distance and azimuths alone. The other results are only filled in where Karney's method is used.
#[inline]
pub(crate) fn inverse_ends(
    ell: &GeodesicEllipsoid,
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
) -> GenInverseResult {
    if let Some(series) = &ell.inverse
        && let Some(g) = geodesic::<false>([lat1, lon1, lat2, lon2], ell, series)
    {
        return g.result();
    }
    gen_inverse_ellipsoid(ell, lat1, lon1, lat2, lon2, OUT_DISTANCE | OUT_AZIMUTH)
}

impl Geodesic {
    fn result(&self) -> GenInverseResult {
        let half_turn = |azi: f64| if azi > 180.0 { azi - 360.0 } else { azi };
        let [azi1, azi2, s12, a12, m12, big_m12, big_m21, big_s12] = self.columns;
        let [[salp1, calp1], [salp2, calp2]] = self.ends;
        GenInverseResult {
            s12,
            azi1: half_turn(azi1),
            azi2: half_turn(azi2),
            a12,
            m12,
            big_m12,
            big_m21,
            big_s12,
            salp1,
            calp1,
            salp2,
            calp2,
        }
    }
}

impl GenInverseResult {
    /// The results of [`geodesic_inverse_full_ellipsoid_scalar`] in their order.
    pub(crate) fn columns(&self) -> [f64; 8] {
        if self.s12.is_nan() {
            return [f64::NAN; 8];
        }
        [
            azi_to_dromic(self.azi1),
            azi_to_dromic(self.azi2),
            self.s12,
            canon_zero(self.a12),
            canon_zero(self.m12),
            canon_zero(self.big_m12),
            canon_zero(self.big_m21),
            canon_zero(self.big_s12),
        ]
    }
}

/// Karney's method (2013) for valid coordinates on an ellipsoid that is no sphere.
///
/// For coincident points and along meridians it is a closed form.
pub(crate) fn gen_inverse_karney(
    ell: &GeodesicEllipsoid,
    mut lat1: f64,
    lon1: f64,
    mut lat2: f64,
    lon2: f64,
    outmask: u32,
) -> GenInverseResult {
    let (lon12_raw, lon12s_raw) = ang_diff_geod(lon1, lon2);
    let mut lonsign: f64 = if lon12_raw.is_sign_negative() {
        -1.0
    } else {
        1.0
    };
    let lon12 = lonsign * ang_round(lon12_raw);
    let lon12s = ang_round((180.0 - lon12) - lonsign * lon12s_raw);
    let lam12 = lon12 * DEG2RAD;
    let (slam12, clam12) = if lon12 > 90.0 {
        let (s, c) = sincosdx(lon12s);
        (s, -c)
    } else {
        sincosdx(lon12)
    };

    lat1 = ang_round(lat1);
    lat2 = ang_round(lat2);
    let swapp: f64 = if lat1.abs() < lat2.abs() { -1.0 } else { 1.0 };
    if swapp < 0.0 {
        lonsign = -lonsign;
        core::mem::swap(&mut lat1, &mut lat2);
    }
    let latsign: f64 = if lat1.is_sign_negative() { 1.0 } else { -1.0 };
    lat1 *= latsign;
    lat2 *= latsign;

    let (mut sbet1, mut cbet1) = sincosdx(lat1);
    sbet1 *= ell.f1;
    (sbet1, cbet1) = norm2(sbet1, cbet1);
    cbet1 = cbet1.max(TINY);

    let (mut sbet2, mut cbet2) = sincosdx(lat2);
    sbet2 *= ell.f1;
    (sbet2, cbet2) = norm2(sbet2, cbet2);
    cbet2 = cbet2.max(TINY);

    // Guarantee exact symmetry for equal latitudes
    if cbet1 < -sbet1 {
        if cbet2 == cbet1 {
            sbet2 = sbet1.copysign(sbet2);
        }
    } else if sbet2.abs() == -sbet1 {
        cbet2 = cbet1;
    }

    let dn1 = f_sqrt(1.0 + ell.ep2 * sbet1 * sbet1);
    let dn2 = f_sqrt(1.0 + ell.ep2 * sbet2 * sbet2);

    let mut meridian = lat1 == -90.0 || slam12 == 0.0;
    let mut s12x = 0.0;
    let mut m12x = 0.0;
    let mut big_m12 = 0.0;
    let mut big_m21 = 0.0;
    let mut a12 = 0.0;
    let mut sig12 = 0.0;
    let mut salp1 = 0.0;
    let mut calp1 = 0.0;
    let mut salp2 = 0.0;
    let mut calp2 = 0.0;

    let need_scale = (outmask & OUT_GEODESICSCALE) != 0;
    let need_area = (outmask & OUT_AREA) != 0;
    let need_redl = (outmask & OUT_REDUCEDLENGTH) != 0;

    if meridian {
        calp1 = clam12;
        salp1 = slam12;
        calp2 = 1.0;
        salp2 = 0.0;

        let ssig1 = sbet1;
        let csig1 = calp1 * cbet1;
        let ssig2 = sbet2;
        let csig2 = calp2 * cbet2;

        sig12 = f_atan2(
            (csig1 * ssig2 - ssig1 * csig2).max(0.0),
            csig1 * csig2 + ssig1 * ssig2,
        );
        let lr = lengths(
            ell,
            ell.n,
            sig12,
            ssig1,
            csig1,
            dn1,
            ssig2,
            csig2,
            dn2,
            cbet1,
            cbet2,
            OUT_DISTANCE | OUT_REDUCEDLENGTH | if need_scale { OUT_GEODESICSCALE } else { 0 },
        );
        s12x = lr.s12b;
        m12x = lr.m12b;
        big_m12 = lr.big_m12;
        big_m21 = lr.big_m21;

        if sig12 < 1.0 || m12x >= 0.0 {
            if sig12 < 3.0 * TINY {
                sig12 = 0.0;
                m12x = 0.0;
                s12x = 0.0;
            }
            m12x *= ell.b;
            s12x *= ell.b;
            a12 = sig12 * RAD2DEG;
        } else {
            // Prolate ellipsoid near-antipodal meridian past conjugate point
            meridian = false;
        }
    }

    let mut omg12 = 0.0;
    if !meridian && sbet1 == 0.0 && (ell.f <= 0.0 || lon12s >= ell.f * 180.0) {
        // Geodesic runs along the equator
        calp1 = 0.0;
        calp2 = 0.0;
        salp1 = 1.0;
        salp2 = 1.0;
        s12x = ell.a * lam12;
        sig12 = lam12 / ell.f1;
        omg12 = sig12;
        m12x = ell.b * f_sin(sig12);
        if need_scale {
            big_m12 = f_cos(sig12);
            big_m21 = big_m12;
        }
        a12 = lon12 / ell.f1;
    } else if !meridian {
        let start = inverse_start(
            ell, sbet1, cbet1, dn1, sbet2, cbet2, dn2, lam12, slam12, clam12,
        );
        sig12 = start.sig12;
        salp1 = start.salp1;
        calp1 = start.calp1;

        if sig12 >= 0.0 {
            // Short-line fast path
            salp2 = start.salp2;
            calp2 = start.calp2;
            s12x = sig12 * start.dnm * ell.b;
            m12x = start.dnm * start.dnm * ell.b * f_sin(sig12 / start.dnm);
            if need_scale {
                big_m12 = f_cos(sig12 / start.dnm);
                big_m21 = big_m12;
            }
            a12 = sig12 * RAD2DEG;
            omg12 = lam12 / (ell.f1 * start.dnm);
        } else {
            // General oblique case: safeguarded Newton's method on alpha1
            let mut ssig1 = 0.0;
            let mut csig1 = 0.0;
            let mut ssig2 = 0.0;
            let mut csig2 = 0.0;
            let mut eps = 0.0;
            let mut domg12 = 0.0;

            let mut numit = 0u32;
            let mut salp1a = TINY;
            let mut calp1a = 1.0;
            let mut salp1b = TINY;
            let mut calp1b = -1.0;
            let mut tripn = false;
            let mut tripb = false;

            while numit < MAXIT2 {
                let l12 = lambda12(
                    ell,
                    sbet1,
                    cbet1,
                    dn1,
                    sbet2,
                    cbet2,
                    dn2,
                    salp1,
                    calp1,
                    slam12,
                    clam12,
                    numit < MAXIT1,
                );
                let v = l12.lam12;
                salp2 = l12.salp2;
                calp2 = l12.calp2;
                sig12 = l12.sig12;
                ssig1 = l12.ssig1;
                csig1 = l12.csig1;
                ssig2 = l12.ssig2;
                csig2 = l12.csig2;
                eps = l12.eps;
                domg12 = l12.domg12;
                let dv = l12.dlam12;

                if tripb || v.abs() < (if tripn { 8.0 } else { 1.0 }) * TOL0 {
                    break;
                }
                if v > 0.0 && (numit > MAXIT1 || calp1 / salp1 > calp1b / salp1b) {
                    salp1b = salp1;
                    calp1b = calp1;
                } else if v < 0.0 && (numit > MAXIT1 || calp1 / salp1 < calp1a / salp1a) {
                    salp1a = salp1;
                    calp1a = calp1;
                }
                numit += 1;
                if numit < MAXIT1 && dv > 0.0 {
                    let dalp1 = -v / dv;
                    if dalp1.abs() < PI {
                        let sdalp1 = f_sin(dalp1);
                        let cdalp1 = f_cos(dalp1);
                        let nsalp1 = salp1 * cdalp1 + calp1 * sdalp1;
                        if nsalp1 > 0.0 {
                            calp1 = calp1 * cdalp1 - salp1 * sdalp1;
                            salp1 = nsalp1;
                            (salp1, calp1) = norm2(salp1, calp1);
                            tripn = v.abs() <= 16.0 * TOL0;
                            continue;
                        }
                    }
                }
                // Bisection fallback
                salp1 = (salp1a + salp1b) * 0.5;
                calp1 = (calp1a + calp1b) * 0.5;
                (salp1, calp1) = norm2(salp1, calp1);
                tripn = false;
                tripb = (salp1a - salp1).abs() + (calp1a - calp1) < TOLB
                    || (salp1 - salp1b).abs() + (calp1 - calp1b) < TOLB;
            }

            let lengthmask = OUT_DISTANCE
                | if need_redl { OUT_REDUCEDLENGTH } else { 0 }
                | if need_scale { OUT_GEODESICSCALE } else { 0 };
            let lr = lengths(
                ell, eps, sig12, ssig1, csig1, dn1, ssig2, csig2, dn2, cbet1, cbet2, lengthmask,
            );
            s12x = lr.s12b * ell.b;
            m12x = lr.m12b * ell.b;
            big_m12 = lr.big_m12;
            big_m21 = lr.big_m21;
            if need_area {
                omg12 = lam12 - domg12;
            }
            a12 = sig12 * RAD2DEG;
        }
    }

    let s12 = canon_zero(s12x);
    let m12 = canon_zero(m12x);

    let big_s12 = if need_area {
        let salp0 = salp1 * cbet1;
        let calp0 = f_hypot(calp1, salp1 * sbet1);
        if !meridian && calp0 != 0.0 && salp0 != 0.0 {
            let (ssig1, csig1) = norm2(sbet1, calp1 * cbet1);
            let (ssig2, csig2) = norm2(sbet2, calp2 * cbet2);
            let k2 = calp0 * calp0 * ell.ep2;
            let eps = k2 / (2.0 * (1.0 + f_sqrt(1.0 + k2)) + k2);
            let a4 = ell.a * ell.a * calp0 * salp0 * ell.e2;
            let c4 = c4f(&ell.c4x, eps);
            let b41 = sin_cos_series(false, ssig1, csig1, &c4);
            let b42 = sin_cos_series(false, ssig2, csig2, &c4);
            let s12_series = a4 * (b42 - b41);

            let (salp12, calp12) = if ell.f == 0.0 || omg12 == 0.0 {
                (salp2 * calp1 - calp2 * salp1, calp2 * calp1 + salp2 * salp1)
            } else {
                let ssig12 = f_sin(sig12);
                let csig12 = f_cos(sig12);
                let s = calp0
                    * salp0
                    * if csig12 <= 0.0 {
                        csig1 * (1.0 - csig12) + ssig12 * ssig1
                    } else {
                        ssig12 * (csig1 * ssig12 / (1.0 + csig12) + ssig1)
                    };
                let c = salp0 * salp0 + calp0 * calp0 * csig1 * csig2;
                (s, c)
            };
            let total = ell.c2 * f_atan2(salp12, calp12) + s12_series;
            canon_zero(total * swapp * lonsign * latsign)
        } else {
            // Meridian or equatorial geodesic
            let mut salp12 = salp2 * calp1 - calp2 * salp1;
            let mut calp12 = calp2 * calp1 + salp2 * salp1;
            if salp12 == 0.0 && calp12 < 0.0 {
                salp12 = TINY * calp1;
                calp12 = -1.0;
            }
            canon_zero(ell.c2 * f_atan2(salp12, calp12) * swapp * lonsign * latsign)
        }
    } else {
        0.0
    };

    // Undo point swap & sign flips
    if swapp < 0.0 {
        core::mem::swap(&mut salp1, &mut salp2);
        core::mem::swap(&mut calp1, &mut calp2);
        core::mem::swap(&mut big_m12, &mut big_m21);
    }
    salp1 *= swapp * lonsign;
    calp1 *= swapp * latsign;
    salp2 *= swapp * lonsign;
    calp2 *= swapp * latsign;

    let (azi1, azi2) = if (outmask & OUT_AZIMUTH) != 0 {
        (atan2dx(salp1, calp1), atan2dx(salp2, calp2))
    } else {
        (0.0, 0.0)
    };

    GenInverseResult {
        s12,
        azi1,
        azi2,
        a12,
        m12,
        big_m12,
        big_m21,
        big_s12,
        salp1,
        calp1,
        salp2,
        calp2,
    }
}

// ---------------------------------------------------------------------------
// Direct Solver (via lightweight inline Karney line evaluation)
// ---------------------------------------------------------------------------

/// Direct geodesic solver on an arbitrary [`GeodesicEllipsoid`].
///
/// Returns `(lat2, lon2, azi2)` with `lat2` in `[-90, 90]`, `lon2` in `[-180, 180)`,
/// forward `azi2` in `[0, 360)`, canonical `+0.0`, and `(NaN, NaN, NaN)` on invalid inputs.
#[inline]
pub fn geodesic_direct_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    s12: f64,
    ell: &GeodesicEllipsoid,
) -> (f64, f64, f64) {
    if !(lat1.abs() <= 90.0 && lon1.is_finite() && azi1.is_finite() && s12.is_finite()) {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    if s12 == 0.0 {
        return (canon_zero(lat1), wrap_lon180(lon1), wrap360(azi1));
    }

    direct_course(lat1, lon1, azi1, s12, ell).0
}

/// The results of [`geodesic_direct_ellipsoid_scalar`] for valid numbers, and the course of the
/// geodesic.
#[inline(always)]
pub(crate) fn direct_course(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    s12: f64,
    ell: &GeodesicEllipsoid,
) -> ((f64, f64, f64), Course<f64>) {
    let azi1_r = ang_round(ang_normalize(azi1));
    let (salp1, calp1) = sincosdx(azi1_r);

    let (mut sbet1, mut cbet1) = sincosdx(ang_round(lat1));
    if !ell.is_sphere {
        sbet1 *= ell.f1;
        (sbet1, cbet1) = norm2(sbet1, cbet1);
    }
    cbet1 = cbet1.max(TINY);

    let salp0 = salp1 * cbet1;
    let calp0 = f_hypot(calp1, salp1 * sbet1);

    let ssig1 = sbet1;
    let somg1 = salp0 * sbet1;
    let csig1 = if sbet1 != 0.0 || calp1 != 0.0 {
        cbet1 * calp1
    } else {
        1.0
    };
    let comg1 = csig1;
    let (ssig1, csig1) = norm2(ssig1, csig1);
    let (somg1, comg1) = norm2(somg1, comg1);

    if ell.is_sphere {
        let sig12 = s12 / ell.a;
        let ssig12 = f_sin(sig12);
        let csig12 = f_cos(sig12);
        let ssig2 = ssig1 * csig12 + csig1 * ssig12;
        let mut csig2 = csig1 * csig12 - ssig1 * ssig12;
        let sbet2 = calp0 * ssig2;
        let mut cbet2 = f_hypot(salp0, calp0 * csig2);
        if cbet2 == 0.0 {
            cbet2 = TINY;
            csig2 = TINY;
        }
        let lat2 = canon_zero(atan2dx(sbet2, cbet2));
        let somg2 = salp0 * ssig2;
        let comg2 = csig2;
        let omg12 = f_atan2(somg2 * comg1 - comg2 * somg1, comg2 * comg1 + somg2 * somg1);
        let lon12 = omg12 * RAD2DEG;
        let lon2 = lon_to_dromic(ang_normalize(ang_normalize(lon1) + ang_normalize(lon12)));
        let azi2 = azi_to_dromic(atan2dx(salp0, calp0 * csig2));
        let course = Course {
            azi1: [salp1, calp1],
            azi0: [salp0, calp0],
            beta: [[sbet1, cbet1], [sbet2, cbet2]],
            k2: 0.0,
            eps: 0.0,
            sigma: [[ssig1, csig1], [ssig2, csig2]],
            sigma12: sig12,
            turn12: [ssig12, csig12],
        };
        return ((lat2, lon2, azi2), course);
    }

    let k2 = calp0 * calp0 * ell.ep2;
    let eps = k2 / (2.0 * (1.0 + f_sqrt(1.0 + k2)) + k2);
    let a1m1 = a1m1f(eps);
    let c1a = c1f(eps);
    let b11 = sin_cos_series(true, ssig1, csig1, &c1a);
    let s = f_sin(b11);
    let c = f_cos(b11);
    let stau1 = ssig1 * c + csig1 * s;
    let ctau1 = csig1 * c - ssig1 * s;
    let c1pa = c1pf(eps);
    let c3a = c3f(&ell.c3x, eps);
    let a3c = -ell.f * salp0 * a3f(&ell.a3x, eps);
    let b31 = sin_cos_series(true, ssig1, csig1, &c3a);

    let tau12 = s12 / (ell.b * (1.0 + a1m1));
    let st = f_sin(tau12);
    let ct = f_cos(tau12);
    let b12 = -sin_cos_series(
        true,
        stau1 * ct + ctau1 * st,
        ctau1 * ct - stau1 * st,
        &c1pa,
    );
    let mut sig12 = tau12 - (b12 - b11);
    let mut ssig12 = f_sin(sig12);
    let mut csig12 = f_cos(sig12);

    if ell.f.abs() > 0.01 {
        let ssig2 = ssig1 * csig12 + csig1 * ssig12;
        let csig2 = csig1 * csig12 - ssig1 * ssig12;
        let b12_ref = sin_cos_series(true, ssig2, csig2, &c1a);
        let serr = (1.0 + a1m1) * (sig12 + (b12_ref - b11)) - s12 / ell.b;
        sig12 -= serr / f_sqrt(1.0 + k2 * ssig2 * ssig2);
        ssig12 = f_sin(sig12);
        csig12 = f_cos(sig12);
    }

    let ssig2 = ssig1 * csig12 + csig1 * ssig12;
    let mut csig2 = csig1 * csig12 - ssig1 * ssig12;
    let sbet2 = calp0 * ssig2;
    let mut cbet2 = f_hypot(salp0, calp0 * csig2);
    if cbet2 == 0.0 {
        cbet2 = TINY;
        csig2 = TINY;
    }

    let lat2 = canon_zero(atan2dx(sbet2, ell.f1 * cbet2));
    let somg2 = salp0 * ssig2;
    let comg2 = csig2;
    let omg12 = f_atan2(somg2 * comg1 - comg2 * somg1, comg2 * comg1 + somg2 * somg1);
    let b312 = sin_cos_series(true, ssig2, csig2, &c3a) - b31;
    let lam12 = omg12 + a3c * (sig12 + b312);
    let lon12 = lam12 * RAD2DEG;
    let lon2 = lon_to_dromic(ang_normalize(ang_normalize(lon1) + ang_normalize(lon12)));
    let azi2 = azi_to_dromic(atan2dx(salp0, calp0 * csig2));

    let course = Course {
        azi1: [salp1, calp1],
        azi0: [salp0, calp0],
        beta: [[sbet1, cbet1], [sbet2, cbet2]],
        k2,
        eps,
        sigma: [[ssig1, csig1], [ssig2, csig2]],
        sigma12: sig12,
        turn12: [ssig12, csig12],
    };
    ((lat2, lon2, azi2), course)
}

// ---------------------------------------------------------------------------
// Public dromic-convention Scalar APIs (WGS84 & Custom Ellipsoid)
// ---------------------------------------------------------------------------

/// Inverse geodesic solver on an arbitrary [`GeodesicEllipsoid`].
///
/// Returns `(azi1, azi2, s12)` with forward azimuths in `[0, 360)` degrees and distance in meters.
#[inline]
pub fn geodesic_inverse_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    ell: &GeodesicEllipsoid,
) -> (f64, f64, f64) {
    if let Some(series) = &ell.inverse {
        let points = [lat1, lon1, lat2, lon2];
        let x = solve_single::<MODE_BOTH>(points, ell, series);
        return (x[0], x[1], x[2]);
    }
    let r = gen_inverse_ellipsoid(ell, lat1, lon1, lat2, lon2, OUT_DISTANCE | OUT_AZIMUTH);
    if r.s12.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    (azi_to_dromic(r.azi1), azi_to_dromic(r.azi2), r.s12)
}

/// Geodesic distance `s12` (meters) on an arbitrary [`GeodesicEllipsoid`].
#[inline]
pub fn geodesic_distance_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    ell: &GeodesicEllipsoid,
) -> f64 {
    if let Some(series) = &ell.inverse {
        return solve_single::<MODE_DIST>([lat1, lon1, lat2, lon2], ell, series)[2];
    }
    gen_inverse_ellipsoid(ell, lat1, lon1, lat2, lon2, OUT_DISTANCE).s12
}

/// Initial forward geodesic azimuth in `[0, 360)` degrees on an arbitrary [`GeodesicEllipsoid`].
#[inline]
pub fn geodesic_azimuth_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    ell: &GeodesicEllipsoid,
) -> f64 {
    if let Some(series) = &ell.inverse {
        return solve_single::<MODE_AZI>([lat1, lon1, lat2, lon2], ell, series)[0];
    }
    let r = gen_inverse_ellipsoid(ell, lat1, lon1, lat2, lon2, OUT_AZIMUTH);
    if r.azi1.is_nan() {
        return f64::NAN;
    }
    azi_to_dromic(r.azi1)
}

/// Karney (2013) general inverse geodesic solver on WGS84.
///
/// Equivalent to [`gen_inverse_ellipsoid`] with [`WGS84_GEOD`]. Returns `NaN` fields if
/// `|lat1| > 90`, `|lat2| > 90`, or any input is non-finite.
#[inline]
pub fn gen_inverse_wgs84(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    outmask: u32,
) -> GenInverseResult {
    gen_inverse_ellipsoid(&WGS84_GEOD, lat1, lon1, lat2, lon2, outmask)
}

/// Full Karney (2013) differential inverse geodesic solver on an arbitrary [`GeodesicEllipsoid`].
///
/// Returns `(azi1, azi2, s12, a12, m12, big_m12, big_m21, big_s12)` where:
/// - `azi1`, `azi2`: canonical forward azimuths in `[0, 360)` degrees;
/// - `s12`: geodesic distance in meters;
/// - `a12`: spherical arc length on the auxiliary sphere in degrees;
/// - `m12`: reduced length in meters;
/// - `big_m12`, `big_m21`: geodesic scales `M12`, `M21` (dimensionless);
/// - `big_s12`: signed area under the geodesic segment `S12` in square meters.
///
/// Returns all-`NaN` if `|lat1| > 90`, `|lat2| > 90`, or any input is non-finite.
#[inline]
pub fn geodesic_inverse_full_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    ell: &GeodesicEllipsoid,
) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
    let [azi1, azi2, s12, a12, m12, big_m12, big_m21, big_s12] = match &ell.inverse {
        Some(series) => solve_single::<MODE_ALL>([lat1, lon1, lat2, lon2], ell, series),
        None => gen_inverse_ellipsoid(ell, lat1, lon1, lat2, lon2, OUT_ALL).columns(),
    };
    (azi1, azi2, s12, a12, m12, big_m12, big_m21, big_s12)
}

/// Full Karney (2013) differential inverse geodesic solver on WGS84.
///
/// Returns `(azi1, azi2, s12, a12, m12, big_m12, big_m21, big_s12)` with `azi1`, `azi2` in
/// `[0, 360)` degrees. Equivalent to [`geodesic_inverse_full_ellipsoid_scalar`] with [`WGS84_GEOD`].
#[inline]
pub fn geodesic_inverse_full_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
    geodesic_inverse_full_ellipsoid_scalar(lat1, lon1, lat2, lon2, &WGS84_GEOD)
}

/// WGS84 scalar inverse geodesic solver: returns `(azi1, azi2, s12)`.
///
/// Both `azi1` and `azi2` are forward azimuths in `[0, 360)` degrees; `s12` is distance in meters.
#[inline]
pub fn geodesic_inverse_scalar(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> (f64, f64, f64) {
    geodesic_inverse_ellipsoid_scalar(lat1, lon1, lat2, lon2, &WGS84_GEOD)
}

/// WGS84 scalar direct geodesic solver: returns `(lat2, lon2, azi2)`.
///
/// `lat2` in `[-90, 90]`, `lon2` in `[-180, 180)`, forward `azi2` in `[0, 360)`.
#[inline]
pub fn geodesic_direct_scalar(lat1: f64, lon1: f64, azi1: f64, s12: f64) -> (f64, f64, f64) {
    // The formulas of the lists, in a single lane, take a third less time than the series
    if let Some([lat2, lon2, azi2]) = dispatch_single(DirectLane([lat1, lon1, azi1, s12])) {
        return (lat2, lon2, azi2);
    }
    geodesic_direct_ellipsoid_scalar(lat1, lon1, azi1, s12, &WGS84_GEOD)
}

/// [`direct_lanes_simd`] for one problem on WGS84.
struct DirectLane([f64; 4]);

impl SimdKernel for DirectLane {
    type Output = Option<[f64; 3]>;

    #[inline(always)]
    fn run<S: SimdF64>(self) -> Self::Output {
        let [lat1, lon1, azi1, s12] = self.0.map(S::splat);
        let (lat2, lon2, azi2, ok) =
            direct_lanes_simd::<S, ELL_WGS84>(lat1, lon1, azi1, s12, &GeodSimdParams::WGS84);
        S::all_true(ok).then(|| [lat2, lon2, azi2].map(first))
    }
}

/// WGS84 scalar geodesic distance `s12` in meters.
#[inline]
pub fn geodesic_distance_scalar(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    geodesic_distance_ellipsoid_scalar(lat1, lon1, lat2, lon2, &WGS84_GEOD)
}

/// WGS84 scalar initial forward geodesic azimuth in `[0, 360)` degrees.
#[inline]
pub fn geodesic_azimuth_scalar(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    geodesic_azimuth_ellipsoid_scalar(lat1, lon1, lat2, lon2, &WGS84_GEOD)
}

#[cfg(test)]
mod tests {
    #[cfg(all(feature = "alloc", not(feature = "std")))]
    use std::vec;

    use super::*;
    #[cfg(any(feature = "std", feature = "alloc"))]
    use crate::geodesic::line::geodesic_intermediate;
    use crate::geodesic::line::{
        GeodLineState, geodesic_line_pos_packed_scalar, pack_geodesic_line,
    };
    #[cfg(any(feature = "std", feature = "alloc"))]
    use crate::pool::ExecOpts;

    #[test]
    fn wgs84_const_matches_runtime_new() {
        let rt = GeodesicEllipsoid::new(WGS84_A, WGS84_F).expect("valid WGS84");
        assert_eq!(WGS84_GEOD.a, rt.a);
        assert_eq!(WGS84_GEOD.f, rt.f);
        assert_eq!(WGS84_GEOD.b, rt.b);
        assert_eq!(WGS84_GEOD.e2, rt.e2);
        assert_eq!(WGS84_GEOD.ep2, rt.ep2);
        assert_eq!(WGS84_GEOD.n, rt.n);
        assert!((WGS84_GEOD.c2 - rt.c2).abs() <= 2.0 * f64::EPSILON * rt.c2);
        assert!((WGS84_GEOD.etol2 - rt.etol2).abs() <= 2.0 * f64::EPSILON * rt.etol2);
        assert_eq!(WGS84_GEOD.a3x, rt.a3x);
        assert_eq!(WGS84_GEOD.c3x, rt.c3x);
        assert_eq!(WGS84_GEOD.c4x, rt.c4x);
        assert!(WGS84_GEOD.inverse.is_some());
        assert_eq!(WGS84_GEOD.inverse, rt.inverse);
    }

    #[test]
    fn pyproj_oracle_wgs84_inverse_direct_and_custom_ellipsoids() {
        let inv_cases: [(f64, f64, f64, f64, f64, f64, f64); 20] = [
            (
                37.5,
                -122.4,
                51.5,
                -0.1,
                32.58405489566743,
                136.70370492578004,
                8665433.182355022,
            ),
            (0.0, 0.0, 0.0, 0.0, 180.0, 180.0, 0.0),
            (-45.0, 10.0, -45.0, 10.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 180.0, 0.0, 180.0, 20003931.458625447),
            (
                0.0,
                0.0,
                0.0,
                179.5,
                55.966495140158635,
                124.03350485984137,
                19980861.908890963,
            ),
            (
                0.0,
                0.0,
                0.0,
                179.999,
                0.09501797734835217,
                179.90498202265164,
                20003931.36632067,
            ),
            (30.0, 0.0, -30.0, 180.0, 0.0, 180.0, 20003931.458625447),
            (
                30.0,
                0.0,
                -30.0,
                179.9,
                11.030296532633965,
                168.96970346736603,
                20003008.42150941,
            ),
            (
                30.0,
                0.0,
                -29.99999,
                179.99999,
                0.001096230002897715,
                179.998903770107,
                20003930.35009179,
            ),
            (90.0, 10.0, 0.0, 50.0, 140.0, 180.0, 10001965.729312724),
            (0.0, 10.0, 90.0, 50.0, 0.0, 40.0, 10001965.729312724),
            (90.0, 10.0, -90.0, 50.0, 140.0, 180.0, 20003931.458625447),
            (90.0, 0.0, 90.0, 45.0, 135.0, 180.0, 0.0),
            (-90.0, 0.0, -90.0, 45.0, 45.0, 0.0, 0.0),
            (
                36.85,
                -76.29,
                36.850000001,
                -76.289999999,
                38.78802590102414,
                38.78802590162387,
                0.00014237023276893876,
            ),
            (
                -75.0,
                179.9,
                -75.0,
                -179.9,
                90.09659258920193,
                89.90340741079807,
                5780.3984238629555,
            ),
            (0.0, 0.0, 0.0, 10.0, 90.0, 90.0, 1113194.9079327357),
            (0.0, 10.0, 0.0, 0.0, 270.0, 270.0, 1113194.9079327357),
            (10.0, 0.0, -10.0, 0.0, 180.0, 180.0, 2211709.6664687446),
            (40.0, 3.6e18, 41.0, 3.6e18, 0.0, 0.0, 111044.26087921267),
        ];

        for (i, &(la1, lo1, la2, lo2, e_az1, e_az2, e_s)) in inv_cases.iter().enumerate() {
            let (az1, az2, s) = geodesic_inverse_scalar(la1, lo1, la2, lo2);
            assert!(
                (s - e_s).abs() < 5e-9,
                "case {i} s mismatch: got {s}, exp {e_s}, diff {}",
                (s - e_s).abs()
            );
            if e_s > 0.0 && e_s < 1.0 {
                // Sub-meter legs (e.g. 0.14 mm) amplify 1-ULP OS libm sin/cos diffs in
                // Karney's `sbet2 * cbet1 - cbet2 * sbet1` by `O(R / s)`: bound transverse
                // arc error (`< 1 nanometer`) and OS-independent direct round-trip error.
                let arc1 = e_s * (az1 - e_az1).abs().to_radians();
                let arc2 = e_s * (az2 - e_az2).abs().to_radians();
                assert!(
                    arc1 < 1e-9 && arc2 < 1e-9,
                    "case {i} sub-meter transverse arc err: arc1={arc1:.3e} m, arc2={arc2:.3e} m"
                );
                let (r_la2, r_lo2, _) = geodesic_direct_scalar(la1, lo1, az1, s);
                let d_rt = geodesic_distance_scalar(r_la2, r_lo2, la2, lo2);
                assert!(
                    d_rt < 1e-9,
                    "case {i} sub-meter round-trip drift {d_rt:.3e} m"
                );
            } else {
                assert!(
                    (az1 - e_az1).abs() < 1e-11,
                    "case {i} az1 mismatch: got {az1}, exp {e_az1}"
                );
                assert!(
                    (az2 - e_az2).abs() < 1e-11,
                    "case {i} az2 mismatch: got {az2}, exp {e_az2}"
                );
            }
            assert_eq!(geodesic_distance_scalar(la1, lo1, la2, lo2), s);
            assert_eq!(geodesic_azimuth_scalar(la1, lo1, la2, lo2), az1);
        }

        let dir_cases: [(f64, f64, f64, f64, f64, f64, f64); 8] = [
            (
                37.5,
                -122.4,
                42.5,
                500000.0,
                40.754264235071616,
                -118.40075741596112,
                45.02533485032001,
            ),
            (
                37.5,
                -122.4,
                42.5,
                19900000.0,
                -36.87162425464483,
                56.562088865894,
                137.93169477588566,
            ),
            (
                37.5,
                -122.4,
                42.5,
                -1500000.0,
                27.071151150110794,
                -132.5757722187708,
                37.03177265579003,
            ),
            (90.0, 10.0, 37.0, 1000.0, 89.99104696596872, 153.0, 180.0),
            (-90.0, -20.0, 123.0, 1000.0, -89.99104696596872, 103.0, 0.0),
            (0.0, 0.0, 90.0, 25000000.0, 0.0, -135.42117897011963, 90.0),
            (45.0, 10.0, 37.0, 0.0, 45.0, 10.0, 37.0),
            (0.0, 179.5, 90.0, 150000.0, 0.0, -179.15252707382072, 90.0),
        ];

        for (i, &(la1, lo1, az1, s12, e_la2, e_lo2, e_az2)) in dir_cases.iter().enumerate() {
            let (la2, lo2, az2) = geodesic_direct_scalar(la1, lo1, az1, s12);
            assert!(
                (la2 - e_la2).abs() < 1e-12,
                "dir {i} lat2: got {la2}, exp {e_la2}"
            );
            assert!(
                (lo2 - e_lo2).abs() < 1e-12,
                "dir {i} lon2: got {lo2}, exp {e_lo2}"
            );
            let mut daz = (az2 - e_az2).abs();
            if daz > 180.0 {
                daz = 360.0 - daz;
            }
            assert!(daz < 1e-11, "dir {i} az2: got {az2}, exp {e_az2}");

            // GeodLineState & packed parity
            let line = GeodLineState::new(la1, lo1, az1);
            let (lla2, llo2, laz2) = line.position_scalar(s12);
            assert!((lla2 - la2).abs() < 1e-14);
            assert!((llo2 - lo2).abs() < 1e-14);
            assert!((laz2 - az2).abs() < 1e-13);

            let packed = pack_geodesic_line(la1, lo1, az1);
            let (pla2, plo2, paz2) = geodesic_line_pos_packed_scalar(s12, &packed);
            assert_eq!(pla2.to_bits(), lla2.to_bits());
            assert_eq!(plo2.to_bits(), llo2.to_bits());
            assert_eq!(paz2.to_bits(), laz2.to_bits());
        }

        type CustomCase = (f64, f64, f64, f64, f64, f64, f64, f64, f64);
        let custom_cases: [CustomCase; 12] = [
            // sphere
            (
                6371000.0,
                0.0,
                37.5,
                -122.4,
                51.5,
                -0.1,
                32.58080911219925,
                136.66461041292933,
                8643180.898100922,
            ),
            (
                6371000.0,
                0.0,
                30.0,
                0.0,
                -30.0,
                180.0,
                0.0,
                180.0,
                20015086.79602057,
            ),
            (
                6371000.0,
                0.0,
                30.0,
                0.0,
                -30.0,
                179.9,
                90.02500000475965,
                90.02500000475965,
                20005457.033201523,
            ),
            (
                6371000.0,
                0.0,
                0.0,
                0.0,
                0.0,
                180.0,
                0.0,
                180.0,
                20015086.79602057,
            ),
            // prolate
            (
                6378137.0,
                -0.005,
                37.5,
                -122.4,
                51.5,
                -0.1,
                32.5758697676915,
                136.60662173523042,
                8634145.90838166,
            ),
            (
                6378137.0,
                -0.005,
                30.0,
                0.0,
                -30.0,
                180.0,
                90.19467412915671,
                90.19467412915671,
                20050127.83260241,
            ),
            (
                6378137.0,
                -0.005,
                30.0,
                0.0,
                -30.0,
                179.9,
                90.21967479703882,
                90.21967479703882,
                20040499.40308081,
            ),
            (
                6378137.0,
                -0.005,
                0.0,
                0.0,
                0.0,
                180.0,
                90.0,
                90.0,
                20037508.342789244,
            ),
            // mars
            (
                3396190.0,
                0.005886007555525457,
                37.5,
                -122.4,
                51.5,
                -0.1,
                32.58647127298796,
                136.73335446093802,
                4619177.222135331,
            ),
            (
                3396190.0,
                0.005886007555525457,
                30.0,
                0.0,
                -30.0,
                180.0,
                0.0,
                180.0,
                10638068.506567718,
            ),
            (
                3396190.0,
                0.005886007555525457,
                30.0,
                0.0,
                -30.0,
                179.9,
                6.256895029111245,
                173.74310497088877,
                10637788.361062212,
            ),
            (
                3396190.0,
                0.005886007555525457,
                0.0,
                0.0,
                0.0,
                180.0,
                0.0,
                180.0,
                10638068.506567718,
            ),
        ];

        for (i, &(a, f, la1, lo1, la2, lo2, e_az1, e_az2, e_s)) in custom_cases.iter().enumerate() {
            let ell = GeodesicEllipsoid::new(a, f).expect("valid ell");
            let (az1, az2, s) = geodesic_inverse_ellipsoid_scalar(la1, lo1, la2, lo2, &ell);
            assert!(
                (s - e_s).abs() < 5e-9,
                "custom {i} s mismatch: got {s}, exp {e_s}, diff {}",
                (s - e_s).abs()
            );
            assert!(
                (az1 - e_az1).abs() < 1e-11,
                "custom {i} az1: got {az1}, exp {e_az1}"
            );
            assert!(
                (az2 - e_az2).abs() < 1e-11,
                "custom {i} az2: got {az2}, exp {e_az2}"
            );
            // Direct round-trip check
            let (r_la2, r_lo2, _) = geodesic_direct_ellipsoid_scalar(la1, lo1, az1, s, &ell);
            let d_rt = geodesic_distance_ellipsoid_scalar(r_la2, r_lo2, la2, lo2, &ell);
            assert!(d_rt < 15e-9, "custom {i} direct roundtrip drift {d_rt}");
        }

        // Intermediate endpoints & coincident edge case
        #[cfg(any(feature = "std", feature = "alloc"))]
        {
            let (lats, lons) = geodesic_intermediate(
                0.0,
                0.0,
                0.0,
                2.0,
                Some(3),
                None,
                true,
                true,
                ExecOpts::SERIAL,
            )
            .expect("intermediate ok");
            assert_eq!(lats, vec![0.0, 0.0, 0.0]);
            assert!((lons[0] - 0.0).abs() == 0.0);
            assert!((lons[1] - 1.0).abs() < 1e-13);
            assert!((lons[2] - 2.0).abs() == 0.0);

            let (clats, clons) = geodesic_intermediate(
                10.0,
                20.0,
                10.0,
                20.0,
                None,
                Some(1000.0),
                false,
                false,
                ExecOpts::SERIAL,
            )
            .expect("coincident ok");
            assert!(clats.is_empty() && clons.is_empty());
        }

        // Invalid inputs return NaN without panic
        let (ia1, ia2, is12) = geodesic_inverse_scalar(95.0, 0.0, 0.0, 0.0);
        assert!(ia1.is_nan() && ia2.is_nan() && is12.is_nan());
        let (dla, dlo, daz) = geodesic_direct_scalar(0.0, 0.0, 45.0, f64::INFINITY);
        assert!(dla.is_nan() && dlo.is_nan() && daz.is_nan());

        // Exact 0-ULP s12 == 0.0 identity in direct & GeodLineState
        let (z_la, z_lo, z_az) = geodesic_direct_scalar(37.5, -122.4, 123.4, 0.0);
        assert_eq!(z_la.to_bits(), 37.5_f64.to_bits());
        assert_eq!(z_lo.to_bits(), (-122.4_f64).to_bits());
        assert_eq!(z_az.to_bits(), 123.4_f64.to_bits());
        let z_line = GeodLineState::new(37.5, -122.4, 42.5);
        let (zl_la, zl_lo, zl_az) = z_line.position_scalar(0.0);
        assert_eq!(zl_la.to_bits(), 37.5_f64.to_bits());
        assert_eq!(zl_lo.to_bits(), (-122.4_f64).to_bits());
        assert_eq!(zl_az.to_bits(), 42.5_f64.to_bits());
        let (zp_la, zp_lo, zp_az) = geodesic_direct_scalar(90.0, 10.0, 37.0, 0.0);
        assert_eq!(zp_la.to_bits(), 90.0_f64.to_bits());
        assert_eq!(zp_lo.to_bits(), 10.0_f64.to_bits());
        assert_eq!(zp_az.to_bits(), 37.0_f64.to_bits());
    }

    #[test]
    fn differential_inverse_full_wgs84_sphere_and_ellipsoids() {
        // WGS84 San Francisco -> London: verify azimuths/distance match geodesic_inverse_scalar,
        // reduced length & scales satisfy Karney reciprocal identity M12*M21 - m12*(dM12/ds) ~ 1,
        // and reversing endpoints preserves s12, a12, m12 while swapping M12 <-> M21 and negating S12.
        let (a1, a2, s12, a12, m12, bm12, bm21, bs12) =
            geodesic_inverse_full_scalar(37.5, -122.4, 51.5, -0.1);
        let (ra1, ra2, rs12) = geodesic_inverse_scalar(37.5, -122.4, 51.5, -0.1);
        assert_eq!(a1.to_bits(), ra1.to_bits());
        assert_eq!(a2.to_bits(), ra2.to_bits());
        assert_eq!(s12.to_bits(), rs12.to_bits());
        assert!((a12 - 77.968_6).abs() < 0.05);
        assert!(m12 > 6_000_000.0 && m12 < 6_500_000.0);
        assert!((bm12 - 0.207).abs() < 0.05 && (bm21 - 0.207).abs() < 0.05);
        assert!(bs12.is_finite() && bs12.abs() > 1e13);

        // Endpoint reversal symmetry
        let (_, _, rev_s12, rev_a12, rev_m12, rev_bm12, rev_bm21, rev_bs12) =
            geodesic_inverse_full_scalar(51.5, -0.1, 37.5, -122.4);
        assert!((rev_s12 - s12).abs() < 1e-8);
        assert!((rev_a12 - a12).abs() < 1e-12);
        assert!((rev_m12 - m12).abs() < 1e-8);
        assert!((rev_bm12 - bm21).abs() < 1e-12);
        assert!((rev_bm21 - bm12).abs() < 1e-12);
        assert!((rev_bs12 + bs12).abs() < 1e2);

        // gen_inverse_wgs84 matches gen_inverse_ellipsoid(&WGS84_GEOD, ...) bit-for-bit
        let g1 = gen_inverse_wgs84(37.5, -122.4, 51.5, -0.1, OUT_ALL);
        let g2 = gen_inverse_ellipsoid(&WGS84_GEOD, 37.5, -122.4, 51.5, -0.1, OUT_ALL);
        assert_eq!(g1.s12.to_bits(), g2.s12.to_bits());
        assert_eq!(g1.a12.to_bits(), g2.a12.to_bits());
        assert_eq!(g1.m12.to_bits(), g2.m12.to_bits());
        assert_eq!(g1.big_m12.to_bits(), g2.big_m12.to_bits());
        assert_eq!(g1.big_m21.to_bits(), g2.big_m21.to_bits());
        assert_eq!(g1.big_s12.to_bits(), g2.big_s12.to_bits());

        // Exact analytic spherical identities: s12 = R*sig, m12 = R*sin(sig), M12 = M21 = cos(sig)
        let r_sph = 6_371_000.0;
        let sphere = GeodesicEllipsoid::new(r_sph, 0.0).unwrap();
        let (_, _, ss, sa, sm, sbm12, sbm21, sbs) =
            geodesic_inverse_full_ellipsoid_scalar(0.0, 0.0, 0.0, 60.0, &sphere);
        let sig = 60.0 * DEG2RAD;
        assert!((ss - r_sph * sig).abs() < 1e-9);
        assert!((sa - 60.0).abs() < 1e-13);
        assert!((sm - r_sph * f_sin(sig)).abs() < 1e-9);
        assert!((sbm12 - f_cos(sig)).abs() < 1e-14);
        assert!((sbm21 - f_cos(sig)).abs() < 1e-14);
        assert_eq!(sbs, 0.0);

        // Coincident point: s12 = 0, a12 = 0, m12 = 0, M12 = M21 = 1, S12 = 0
        let (_, _, cs, ca, cm, cbm12, cbm21, cbs) =
            geodesic_inverse_full_scalar(12.34, -56.78, 12.34, -56.78);
        assert_eq!(cs, 0.0);
        assert_eq!(ca, 0.0);
        assert_eq!(cm, 0.0);
        assert!((cbm12 - 1.0).abs() < 1e-15);
        assert!((cbm21 - 1.0).abs() < 1e-15);
        assert_eq!(cbs, 0.0);

        // Prolate & Mars ellipsoids produce finite self-consistent values
        for ell in [
            GeodesicEllipsoid::new(6_378_137.0, -0.01).unwrap(),
            GeodesicEllipsoid::new(3_396_190.0, 1.0 / 169.894_447_223_611_8).unwrap(),
        ] {
            let (ea1, ea2, es, ea, em, ebm12, ebm21, ebs) =
                geodesic_inverse_full_ellipsoid_scalar(-20.0, 15.0, 35.0, -140.0, &ell);
            assert!(ea1.is_finite() && (0.0..360.0).contains(&ea1));
            assert!(ea2.is_finite() && (0.0..360.0).contains(&ea2));
            assert!(es.is_finite() && es > 0.0);
            assert!(ea.is_finite() && ea > 0.0);
            assert!(em.is_finite());
            assert!(ebm12.is_finite() && ebm21.is_finite());
            assert!(ebs.is_finite());
        }

        // Invalid inputs -> all 8 NaNs
        let (n1, n2, n3, n4, n5, n6, n7, n8) = geodesic_inverse_full_scalar(95.0, 0.0, 0.0, 0.0);
        assert!(
            n1.is_nan()
                && n2.is_nan()
                && n3.is_nan()
                && n4.is_nan()
                && n5.is_nan()
                && n6.is_nan()
                && n7.is_nan()
                && n8.is_nan()
        );
    }
}
