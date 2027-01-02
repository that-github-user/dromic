//! Degree-exact scalar math utilities, angle wrapping, and IEEE 754 helpers.
//!
//! Ported in part from GeographicLib v2.4 `include/GeographicLib/Math.hpp`
//! (MIT License, Copyright (c) 2008-2024 Charles Karney):
//! - `sincosd` / `sincosd_lat`: quadrant/co-latitude reduction exact at multiples of 90 deg.
//! - `atan2d` / `atan2d_wrap360` / `atan2d_lat`: octant reduction exact at multiples of 45 deg.
//! - `two_sum` / `rem360_ieee` / `ang_diff`: error-free angle subtraction preserving
//!   sub-ULP precision across the antimeridian up to `+-f64::MAX`.
//!
//! # Example
//!
//! ```
//! use dromic_core::math::{ang_diff, sincosd, wrap_lon180};
//!
//! assert_eq!(sincosd(90.0), (1.0, 0.0));
//! assert_eq!(wrap_lon180(180.0), -180.0);
//! assert!((ang_diff(179.5, -179.5) - 1.0).abs() < 1e-15);
//! ```

use crate::constants::{DEG2RAD, RAD2DEG};

// ---------------------------------------------------------------------------
// Portable std / libm elementary math shims (100% safe Rust)
// ---------------------------------------------------------------------------

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
compile_error!("Enable either the `std` or `libm` feature");

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn f_sin(x: f64) -> f64 {
    x.sin()
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
#[inline(always)]
pub(crate) fn f_sin(x: f64) -> f64 {
    libm::sin(x)
}

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
#[inline(always)]
pub(crate) fn f_sin(_x: f64) -> f64 {
    0.0
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn f_cos(x: f64) -> f64 {
    x.cos()
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
#[inline(always)]
pub(crate) fn f_cos(x: f64) -> f64 {
    libm::cos(x)
}

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
#[inline(always)]
pub(crate) fn f_cos(_x: f64) -> f64 {
    0.0
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn f_tan(x: f64) -> f64 {
    x.tan()
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
#[inline(always)]
pub(crate) fn f_tan(x: f64) -> f64 {
    libm::tan(x)
}

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
#[inline(always)]
pub(crate) fn f_tan(_x: f64) -> f64 {
    0.0
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn f_asin(x: f64) -> f64 {
    x.asin()
}

#[cfg(all(not(feature = "std"), feature = "libm", feature = "alloc"))]
#[inline(always)]
pub(crate) fn f_asin(x: f64) -> f64 {
    libm::asin(x)
}

#[cfg(all(not(feature = "std"), not(feature = "libm"), feature = "alloc"))]
#[inline(always)]
pub(crate) fn f_asin(_x: f64) -> f64 {
    0.0
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn f_asinh(x: f64) -> f64 {
    x.asinh()
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
#[inline(always)]
pub(crate) fn f_asinh(x: f64) -> f64 {
    libm::asinh(x)
}

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
#[inline(always)]
pub(crate) fn f_asinh(_x: f64) -> f64 {
    0.0
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn f_atan2(y: f64, x: f64) -> f64 {
    y.atan2(x)
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
#[inline(always)]
pub(crate) fn f_atan2(y: f64, x: f64) -> f64 {
    libm::atan2(y, x)
}

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
#[inline(always)]
pub(crate) fn f_atan2(_y: f64, _x: f64) -> f64 {
    0.0
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn f_sqrt(x: f64) -> f64 {
    x.sqrt()
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
#[inline(always)]
pub(crate) fn f_sqrt(x: f64) -> f64 {
    libm::sqrt(x)
}

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
#[inline(always)]
pub(crate) fn f_sqrt(_x: f64) -> f64 {
    0.0
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn f_cbrt(x: f64) -> f64 {
    x.cbrt()
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
#[inline(always)]
pub(crate) fn f_cbrt(x: f64) -> f64 {
    libm::cbrt(x)
}

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
#[inline(always)]
pub(crate) fn f_cbrt(_x: f64) -> f64 {
    0.0
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn f_hypot(x: f64, y: f64) -> f64 {
    x.hypot(y)
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
#[inline(always)]
pub(crate) fn f_hypot(x: f64, y: f64) -> f64 {
    libm::hypot(x, y)
}

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
#[inline(always)]
pub(crate) fn f_hypot(_x: f64, _y: f64) -> f64 {
    0.0
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn f_rint(x: f64) -> f64 {
    x.round_ties_even()
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
#[inline(always)]
pub(crate) fn f_rint(x: f64) -> f64 {
    libm::rint(x)
}

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
#[inline(always)]
pub(crate) fn f_rint(_x: f64) -> f64 {
    0.0
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn f_ceil(x: f64) -> f64 {
    x.ceil()
}

#[cfg(all(not(feature = "std"), feature = "libm", feature = "alloc"))]
#[inline(always)]
pub(crate) fn f_ceil(x: f64) -> f64 {
    libm::ceil(x)
}

#[cfg(all(not(feature = "std"), not(feature = "libm"), feature = "alloc"))]
#[inline(always)]
pub(crate) fn f_ceil(_x: f64) -> f64 {
    0.0
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn f_fmod(x: f64, y: f64) -> f64 {
    x % y
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
#[inline(always)]
pub(crate) fn f_fmod(x: f64, y: f64) -> f64 {
    libm::fmod(x, y)
}

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
#[inline(always)]
pub(crate) fn f_fmod(_x: f64, _y: f64) -> f64 {
    0.0
}

// ---------------------------------------------------------------------------
// Public scalar degree-exact math utilities
// ---------------------------------------------------------------------------

/// Canonicalize `-0.0` to `+0.0` while preserving `NaN` and all other values.
#[inline(always)]
pub fn canon_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

/// Knuth/Dekker error-free transformation: returns `(s, err)` with `a + b == s + err`.
#[inline(always)]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    let err = (a - (s - v)) + (b - v);
    (s, err)
}

/// Exact IEEE 754 round-half-to-even remainder of `deg` modulo `360.0` in `[-180, 180]`.
///
/// Exact up to `+-f64::MAX` (`+-1.797e308`); returns `NaN` for `NaN`/`+-Inf`.
#[inline(always)]
pub fn rem360_ieee(deg: f64) -> f64 {
    if deg.abs() <= 1e12 {
        return deg - 360.0 * f_rint(deg / 360.0);
    }
    let r = f_fmod(deg, 360.0);
    if r > 180.0 {
        return r - 360.0;
    }
    if r < -180.0 {
        return r + 360.0;
    }
    if r == 180.0 {
        if f_fmod(deg, 720.0) > 360.0 {
            return -180.0;
        }
    } else if r == -180.0 && f_fmod(deg, 720.0) < -360.0 {
        return 180.0;
    }
    r
}

/// Wrap longitude in degrees into `[-180, 180)`, canonicalizing `-0.0 -> +0.0` and
/// returning `NaN` on non-finite inputs.
#[inline(always)]
pub fn wrap_lon180(deg: f64) -> f64 {
    if (-180.0..180.0).contains(&deg) {
        return canon_zero(deg);
    }
    if !deg.is_finite() {
        return f64::NAN;
    }
    let r = rem360_ieee(deg);
    if r >= 180.0 {
        return -180.0;
    }
    canon_zero(r)
}

/// Wrap azimuth in degrees into `[0, 360)`, canonicalizing `-0.0 -> +0.0` and
/// returning `NaN` on non-finite inputs.
#[inline(always)]
pub fn wrap360(deg: f64) -> f64 {
    if !deg.is_finite() {
        return f64::NAN;
    }
    let mut r = f_fmod(deg, 360.0);
    if r < 0.0 {
        r += 360.0;
    }
    if r >= 360.0 || r == 0.0 { 0.0 } else { r }
}

/// Two-stage exact `wrap_lon180(lo1 + dlon_deg)` preserving small `lo1` even when
/// `|dlon_deg|` is huge (e.g. `s12 = 1e300` m along a parallel).
#[inline(always)]
pub fn add_lon_wrap180(lo1: f64, dlon_deg: f64) -> f64 {
    if !lo1.is_finite() || !dlon_deg.is_finite() {
        return f64::NAN;
    }
    let base = if (-180.0..180.0).contains(&lo1) {
        lo1
    } else {
        wrap_lon180(lo1)
    };
    let dl = if dlon_deg > -180.0 && dlon_deg < 180.0 {
        dlon_deg
    } else {
        rem360_ieee(dlon_deg)
    };
    let mut s = base + dl;
    if s >= 180.0 {
        s -= 360.0;
    } else if s < -180.0 {
        s += 360.0;
        if s >= 180.0 {
            s = -180.0;
        }
    }
    canon_zero(s)
}

/// Knuth/Dekker TwoSum shortest signed angle `(lon2 - lon1)` in `[-180, 180]` from
/// pre-reduced `a = rem360_ieee(-lon1)` and `b = rem360_ieee(lon2)`.
#[inline(always)]
pub fn ang_diff_prereduced(lon1: f64, lon2: f64, a: f64, b: f64) -> f64 {
    let d0 = a + b;
    if d0 > -180.0 && d0 < 180.0 {
        return canon_zero(d0);
    }
    let (mut d, mut t) = two_sum(a, b);
    if d.abs() > 180.0 {
        (d, t) = two_sum(rem360_ieee(d), t);
    }
    if d == 0.0 || d.abs() == 180.0 {
        let sign_src = if t != 0.0 { -t } else { lon2 - lon1 };
        d = d.copysign(sign_src);
    }
    d + t
}

/// Compute shortest signed angle `(lon2 - lon1)` in `[-180, 180]` degrees with TwoSum precision.
///
/// Ported from GeographicLib 2.0+ `Math::AngDiff`. Preserves sub-ULP accuracy across the
/// antimeridian and preserves sign at `+-180` deg (`0 -> +180` is `+180`, `0 -> -180` is `-180`).
#[inline(always)]
pub fn ang_diff(lon1: f64, lon2: f64) -> f64 {
    if !lon1.is_finite() || !lon2.is_finite() {
        return f64::NAN;
    }
    if lon1 == lon2 {
        return 0.0;
    }
    if lon1.abs() <= 180.0 && lon2.abs() <= 180.0 {
        let d = lon2 - lon1;
        if d > -180.0 && d < 180.0 {
            return canon_zero(d);
        }
        return ang_diff_prereduced(lon1, lon2, -lon1, lon2);
    }
    let a = rem360_ieee(-lon1);
    let b = rem360_ieee(lon2);
    ang_diff_prereduced(lon1, lon2, a, b)
}

/// Compute `(sin(lat_deg), cos(lat_deg))` for latitude in `[-90, 90]` via co-latitude reduction.
///
/// Guarantees exact `cos(+-90) == 0.0`, `sin(+-90) == +-1.0`, `sin(0) == 0.0`, `cos(0) == 1.0`,
/// and canonicalizes `-0.0 -> +0.0`.
#[inline(always)]
pub fn sincosd_lat(lat_deg: f64) -> (f64, f64) {
    let abs_lat = lat_deg.abs();
    let (s_abs, c_val) = if abs_lat > 45.0 {
        let ang = (90.0 - abs_lat) * DEG2RAD;
        (f_cos(ang), f_sin(ang))
    } else {
        let ang = abs_lat * DEG2RAD;
        (f_sin(ang), f_cos(ang))
    };
    let s_val = canon_zero(s_abs.copysign(lat_deg));
    let c_val = canon_zero(c_val);
    (s_val, c_val)
}

/// Exact quadrant-reduced `(sin(deg), cos(deg))` in degrees for any finite angle.
///
/// Exact at all multiples of 90 deg; returns `(NaN, NaN)` on non-finite input;
/// canonicalizes `-0.0 -> +0.0`.
#[inline(always)]
pub fn sincosd(deg: f64) -> (f64, f64) {
    if !deg.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let r = if (-180.0..=180.0).contains(&deg) {
        deg
    } else if deg > 180.0 && deg <= 360.0 {
        deg - 360.0
    } else if (-360.0..-180.0).contains(&deg) {
        deg + 360.0
    } else {
        rem360_ieee(deg)
    };

    let (sv, cv) = if (-45.0..=45.0).contains(&r) {
        let rad = r * DEG2RAD;
        (f_sin(rad), f_cos(rad))
    } else if r > 45.0 && r < 135.0 {
        let rad = (r - 90.0) * DEG2RAD;
        (f_cos(rad), -f_sin(rad))
    } else if r > -135.0 && r < -45.0 {
        let rad = (r + 90.0) * DEG2RAD;
        (-f_cos(rad), f_sin(rad))
    } else {
        let rad = (if r > 0.0 { r - 180.0 } else { r + 180.0 }) * DEG2RAD;
        (-f_sin(rad), -f_cos(rad))
    };
    (canon_zero(sv), canon_zero(cv))
}

/// Octant-reduced `atan2(y, x)` in degrees in `[-180, 180]`, exact at multiples of 45 deg.
#[inline(always)]
pub fn atan2d(y: f64, x: f64) -> f64 {
    if y.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    let ay = y.abs();
    let ax = x.abs();
    let pos = if ay > ax {
        let ang = f_atan2(ax, ay) * RAD2DEG;
        if x < 0.0 { 90.0 + ang } else { 90.0 - ang }
    } else {
        let ang = f_atan2(ay, ax) * RAD2DEG;
        if x < 0.0 { 180.0 - ang } else { ang }
    };
    if y < 0.0 { -pos } else { pos }
}

/// Fused octant-reduced `wrap360(atan2d(y, x))` in `[0, 360)`, canonicalizing `-0.0 -> +0.0`.
#[inline(always)]
pub fn atan2d_wrap360(y: f64, x: f64) -> f64 {
    if y.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    let ay = y.abs();
    let ax = x.abs();
    let pos = if ay > ax {
        let ang = f_atan2(ax, ay) * RAD2DEG;
        if x < 0.0 { 90.0 + ang } else { 90.0 - ang }
    } else {
        let ang = f_atan2(ay, ax) * RAD2DEG;
        if x < 0.0 { 180.0 - ang } else { ang }
    };
    if y < 0.0 {
        let out = 360.0 - pos;
        if out >= 360.0 { 0.0 } else { out }
    } else {
        canon_zero(pos)
    }
}

/// Octant-reduced latitude `atan2d(y, x)` in `[-90, 90]` for `x >= 0`, canonicalizing `-0.0 -> +0.0`.
#[inline(always)]
pub fn atan2d_lat(y: f64, x: f64) -> f64 {
    if y.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    let ay = y.abs();
    let pos = if ay > x {
        90.0 - f_atan2(x, ay) * RAD2DEG
    } else {
        f_atan2(ay, x) * RAD2DEG
    };
    canon_zero(if y < 0.0 { -pos } else { pos })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rem360_and_wrap_extreme() {
        assert_eq!(wrap_lon180(180.0), -180.0);
        assert_eq!(wrap_lon180(-180.0), -180.0);
        assert_eq!(wrap_lon180(270.0), -90.0);
        assert_eq!(wrap_lon180(1e308), -64.0);
        assert_eq!(wrap_lon180(-1e308), 64.0);
        assert_eq!(wrap_lon180(-0.0).to_bits(), 0.0_f64.to_bits());
        assert!(wrap_lon180(f64::NAN).is_nan());
        assert!(wrap_lon180(f64::INFINITY).is_nan());
        assert!(wrap_lon180(f64::NEG_INFINITY).is_nan());

        assert_eq!(wrap360(-90.0), 270.0);
        assert_eq!(wrap360(360.0), 0.0);
        assert_eq!(wrap360(-1e-17), 0.0);
        assert_eq!(wrap360(-0.0).to_bits(), 0.0_f64.to_bits());
        assert!(wrap360(f64::NAN).is_nan());
        assert!(wrap360(f64::INFINITY).is_nan());
    }

    #[test]
    fn ang_diff_precision_and_signs() {
        assert_eq!(ang_diff(0.0, 180.0), 180.0);
        assert_eq!(ang_diff(0.0, -180.0), -180.0);
        assert_eq!(ang_diff(-180.0, 180.0), 0.0);
        // Exact IEEE 754 value of 360.0 - 2 * 179.9_f64 (sub-ULP preserved by TwoSum)
        assert!((ang_diff(179.9, -179.9) - 0.19999999999998863).abs() < 1e-16);
        assert!((ang_diff(-179.9, 179.9) + 0.19999999999998863).abs() < 1e-16);
        assert_eq!(ang_diff(3.6e18, 3.6e18), 0.0);
        assert_eq!(ang_diff(360.0, 0.0), 0.0);
        assert!(ang_diff(f64::NAN, 0.0).is_nan());
        assert!(ang_diff(0.0, f64::INFINITY).is_nan());
    }

    #[test]
    fn sincosd_exact_quadrants() {
        assert_eq!(sincosd_lat(0.0), (0.0, 1.0));
        assert_eq!(sincosd_lat(90.0), (1.0, 0.0));
        assert_eq!(sincosd_lat(-90.0), (-1.0, 0.0));
        assert_eq!(sincosd_lat(-0.0).0.to_bits(), 0.0_f64.to_bits());

        assert_eq!(sincosd(0.0), (0.0, 1.0));
        assert_eq!(sincosd(90.0), (1.0, 0.0));
        assert_eq!(sincosd(180.0), (0.0, -1.0));
        assert_eq!(sincosd(270.0), (-1.0, 0.0));
        assert_eq!(sincosd(360.0), (0.0, 1.0));
        assert_eq!(sincosd(-90.0), (-1.0, 0.0));
        assert_eq!(sincosd(-180.0), (0.0, -1.0));
        assert_eq!(sincosd(3.6e18), (0.0, 1.0));
        assert!(sincosd(f64::NAN).0.is_nan());
    }

    #[test]
    fn atan2d_exact_octants() {
        assert_eq!(atan2d_wrap360(0.0, 1.0), 0.0);
        assert_eq!(atan2d_wrap360(1.0, 1.0), 45.0);
        assert_eq!(atan2d_wrap360(1.0, 0.0), 90.0);
        assert_eq!(atan2d_wrap360(1.0, -1.0), 135.0);
        assert_eq!(atan2d_wrap360(0.0, -1.0), 180.0);
        assert_eq!(atan2d_wrap360(-1.0, -1.0), 225.0);
        assert_eq!(atan2d_wrap360(-1.0, 0.0), 270.0);
        assert_eq!(atan2d_wrap360(-1.0, 1.0), 315.0);
        assert_eq!(atan2d_wrap360(-1e-300, 1.0), 0.0);
        assert_eq!(atan2d_lat(1.0, 0.0), 90.0);
        assert_eq!(atan2d_lat(-1.0, 0.0), -90.0);
        assert_eq!(atan2d_lat(1.0, 1.0), 45.0);
        assert_eq!(atan2d_lat(-0.0, 1.0).to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn add_lon_wrap_two_stage() {
        // Large dlon_deg must not absorb small lo1
        let dlon = 360.0 * 1e18 + 45.0;
        let out = add_lon_wrap180(10.0, dlon);
        assert!((out - 10.0).abs() < 1e-12 || (out - 55.0).abs() < 1e-12);
        assert_eq!(add_lon_wrap180(10.0, 360.0 * 1e12 + 45.0), 55.0);
        assert_eq!(add_lon_wrap180(170.0, 20.0), -170.0);
        assert_eq!(add_lon_wrap180(-170.0, -20.0), 170.0);
        assert_eq!(add_lon_wrap180(0.0, 180.0), -180.0);
        assert_eq!(add_lon_wrap180(0.0, -180.0), -180.0);
        assert!(add_lon_wrap180(10.0, f64::INFINITY).is_nan());
    }
}
