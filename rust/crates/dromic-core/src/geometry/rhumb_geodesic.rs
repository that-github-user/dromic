//! Native Rust ellipsoidal loxodrome–orthodrome (rhumb–geodesic) intersection solvers.
//!
//! Solves both unbounded geodesic–rhumb line intersection (minimizing `|s_geod| + |s_rhumb|`)
//! and finite geodesic–rhumb segment intersection (returning all `0..=N` hits in ascending
//! `s_geod` order, or the first hit for batch queries) on WGS84 and arbitrary oblate, spherical,
//! or prolate ellipsoids with `|f| <= 0.01`.
//!
//! # Algorithm
//!
//! Works directly in exact ellipsoidal Mercator `(lambda, psi)` coordinates parameterized by
//! Karney's auxiliary sphere arc `sigma_12` on [`GeodLineState`] with unwrapped longitude
//! `Lambda_g(sigma_12)` (eliminating all `+-180 deg` branch cuts):
//!
//! 1. **Exact Clairaut critical-point partitioning**: The signed Mercator residual
//!    `F_k(sigma_12) = cos(alpha_r) * (Lambda_g - lambda_r0 - 2*pi*k) - sin(alpha_r) * (psi - psi_r)`
//!    has exact derivative proportional to `sin(alpha_0) * cos(alpha_r) - cos(alpha_0) * sin(alpha_r) * cos(sigma_2)`.
//!    Partitioning at all critical points `cos(sigma_2) = (sin(alpha_0) * cos(alpha_r)) / (cos(alpha_0) * sin(alpha_r))`
//!    guarantees strict monotonicity of `F_k` on every subinterval, provably capturing all
//!    `0`, `1`, `2`, or `3` intersections (including trans-equatorial S-curve multi-roots and
//!    exact tangent grazings).
//! 2. **Exact closed-form special cases**: Equatorial geodesics (`cos(alpha_0) == 0`), meridian
//!    geodesics including polar starts (`sin(alpha_0) == 0`), exact parallels (`cos(alpha_r) == 0`),
//!    and tightly wound near-parallel spirals (e.g. `89.9999 deg`, `O(1)` sheet selection without
//!    iterating over thousands of revolutions).
//! 3. **Safeguarded Newton–bisection + direct 2-D surface polish**: Converges `F_k(sigma_12) = 0`
//!    to machine precision, evaluates cancellation-free signed `s_rhumb` via Karney's divided-
//!    difference Clenshaw series, and polishes transverse hits directly against
//!    [`GeodLineState::position_scalar`] and [`rhumb_direct_ellipsoid_scalar`] for sub-nanometer
//!    surface residuals (`<= 15 nanometers` globally).
//!
//! 100% safe Rust (`#![deny(unsafe_code)]`), `#![no_std]` + `libm` compatible, and `0-ULP`
//! `1T == MT` deterministic via [`crate::pool::ExecOpts`].

#[cfg(any(feature = "std", feature = "alloc"))]
use alloc::{vec, vec::Vec};
use core::f64::consts::{FRAC_PI_2, PI, TAU};

use crate::constants::{C_PHI_CHI, C_PHI_CHI_EXACT, DEG2RAD, F_MAX, WGS84_F, eval_horner_n};
use crate::ellipsoid::EllipsoidParams;
use crate::geodesic::line::GeodLineState;
use crate::geodesic::scalar::{
    GeodesicEllipsoid, WGS84_GEOD, f_atan, f_atanh, geodesic_inverse_ellipsoid_scalar, norm2,
    sin_cos_series,
};
use crate::math::{
    ang_diff, atan2d_lat, atan2d_wrap360, canon_zero, f_asinh, f_atan2, f_cos, f_hypot, f_rint,
    f_sin, f_sqrt, f_tan, sincosd, sincosd_lat, wrap_lon180,
};
use crate::pool::{ExecOpts, run_with_opts};
use crate::rhumb::scalar::{
    convert_aux_cs, dclenshaw_eval6, dsinc_from_cs, rhumb_direct_ellipsoid_scalar,
};

/// Maximum number of hits stored in [`SegmentIntersections`] (stack-allocated, `#![no_std]`).
pub const MAX_SEGMENT_HITS: usize = 6;

/// Residual acceptance ceiling (meters) for Earth-scale intersections.
const INTERSECT_RESIDUAL_MAX_M: f64 = 1e-6;
/// Tangency snap ceiling (meters) at Clairaut critical points with no sign change.
///
/// Sits `> 50x` above true float64 double-root tangency noise (`~0.15-1.5 nanometers`) while
/// cleanly rejecting genuine sub-micrometer misses (e.g. `111 nanometers` at `-1e-12 deg`).
const TANGENT_SNAP_TOL_M: f64 = 20e-9;
/// Scale-relative residual allowance for ultra-long spiral tracks (`|s_r| >> 1e7 m`).
const SCALE_RESIDUAL_FACTOR: f64 = 1e-13;
/// Finite segment / range endpoint acceptance tolerance (meters).
const SEG_TOL_M: f64 = 1e-6;
/// Lower-bound tolerance (meters) for forward `next` intersection (`s_geod >= s_geod_min`).
const NEXT_BOUND_TOL_M: f64 = 1e-9;
/// Deduplication distance tolerance between hits (meters).
const DEDUP_TOL_M: f64 = 1e-5;
/// Threshold for detecting meridian (`|salp0| <= 1e-15`) and equatorial (`calp0 <= 1e-15`) geodesics.
const SPECIAL_GEOD_TOL: f64 = 1e-15;
/// Maximum exact-precision integer sheet magnitude (`< 2^52`).
const MAX_SHEET_K: f64 = 4.5e15;
const MAX_SHEET_K_I64: i64 = 4_500_000_000_000_000;
/// High part of `2 * pi` (`f64::TAU`).
const TWO_PI_HI: f64 = TAU;
/// Exact binary64 remainder `2 * pi - f64::TAU`.
const TWO_PI_LO: f64 = 2.449_293_598_294_706_4e-16;
/// Maximum finite isometric latitude magnitude (`tanh(40) == 1.0` in float64).
const MAX_FINITE_PSI: f64 = 40.0;
/// Largest IEEE-754 binary64 latitude strictly below `90.0 deg` (`nextafter(90.0, 0.0)`).
const MAX_NONPOLE_LAT_DEG: f64 = f64::from_bits(90.0_f64.to_bits() - 1);

// ---------------------------------------------------------------------------
// Portable no_std / std transcendental & error-free arithmetic shims
// ---------------------------------------------------------------------------

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
compile_error!("Enable either the `std` or `libm` feature");

#[cfg(feature = "std")]
#[inline(always)]
fn f_fma(a: f64, b: f64, c: f64) -> f64 {
    a.mul_add(b, c)
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
#[inline(always)]
fn f_fma(a: f64, b: f64, c: f64) -> f64 {
    libm::fma(a, b, c)
}

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
#[inline(always)]
fn f_fma(_a: f64, _b: f64, _c: f64) -> f64 {
    0.0
}

/// Error-free IEEE-754 binary64 product `a * b = hi + lo` (exact to 106 bits).
#[inline(always)]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let hi = a * b;
    let lo = f_fma(a, b, -hi);
    (hi, lo)
}

/// Compensated 106-bit product `c_r * (2 * pi) * k = (hi, lo)`.
///
/// Applying `lo` *after* subtracting `hi` from `F_0` prevents absorption of `TWO_PI_LO * k`
/// when `|k| >> 1` and `F_0 ~ c_r * 2 * pi * k`.
#[inline(always)]
fn sheet_shift_hilo(c_r: f64, kf: f64) -> (f64, f64) {
    let (p_hi, p_err) = two_prod(c_r, TWO_PI_HI);
    let p_lo = p_err + c_r * TWO_PI_LO;
    let (s_hi, s_err) = two_prod(p_hi, kf);
    let s_lo = s_err + p_lo * kf;
    (s_hi, s_lo)
}

/// Cancellation-free Clairaut critical angle `theta_c = acos(q)` for
/// `q = (salp0 * c_r) / (calp0 * s_r)`.
///
/// Uses error-free `two_prod` differences for `1 - q` and `1 + q` so `theta_c` retains full
/// 53-bit precision near equatorial inflection triple roots (`q -> +-1`), returning `None`
/// when `|q| > 1` or `calp0 * s_r == 0`.
#[inline]
fn clairaut_critical_angle(salp0: f64, calp0: f64, s_r: f64, c_r: f64) -> Option<f64> {
    let denom = calp0 * s_r;
    if denom == 0.0 {
        return None;
    }
    let (d_hi, d_lo) = two_prod(calp0, s_r);
    let (n_hi, n_lo) = two_prod(salp0, c_r);
    let one_minus_q = ((d_hi - n_hi) + (d_lo - n_lo)) / denom;
    let one_plus_q = ((d_hi + n_hi) + (d_lo + n_lo)) / denom;
    if one_minus_q < 0.0 || one_plus_q < 0.0 {
        return None;
    }
    let q = (n_hi / denom).clamp(-1.0, 1.0);
    let sin_tc = f_sqrt((one_minus_q * one_plus_q).max(0.0));
    Some(f_atan2(sin_tc, q))
}

#[cfg(feature = "std")]
#[inline(always)]
fn f_asin(x: f64) -> f64 {
    x.asin()
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
#[inline(always)]
fn f_asin(x: f64) -> f64 {
    libm::asin(x)
}

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
#[inline(always)]
fn f_asin(_x: f64) -> f64 {
    0.0
}

#[cfg(feature = "std")]
#[inline(always)]
fn f_sinh(x: f64) -> f64 {
    x.sinh()
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
#[inline(always)]
fn f_sinh(x: f64) -> f64 {
    libm::sinh(x)
}

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
#[inline(always)]
fn f_sinh(_x: f64) -> f64 {
    0.0
}

#[cfg(feature = "std")]
#[inline(always)]
fn f_floor(x: f64) -> f64 {
    x.floor()
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
#[inline(always)]
fn f_floor(x: f64) -> f64 {
    libm::floor(x)
}

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
#[inline(always)]
fn f_floor(_x: f64) -> f64 {
    0.0
}

#[cfg(feature = "std")]
#[inline(always)]
fn f_ceil(x: f64) -> f64 {
    x.ceil()
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
#[inline(always)]
fn f_ceil(x: f64) -> f64 {
    libm::ceil(x)
}

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
#[inline(always)]
fn f_ceil(_x: f64) -> f64 {
    0.0
}

#[cfg(feature = "std")]
#[inline(always)]
fn f_ln(x: f64) -> f64 {
    x.ln()
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
#[inline(always)]
fn f_ln(x: f64) -> f64 {
    libm::log(x)
}

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
#[inline(always)]
fn f_ln(_x: f64) -> f64 {
    0.0
}

// ---------------------------------------------------------------------------
// Public Result Types
// ---------------------------------------------------------------------------

/// A single ellipsoidal geodesic–rhumb (orthodrome–loxodrome) intersection point.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GeodRhumbHit {
    /// Intersection geodetic latitude in degrees (`[-90, 90]`, canonical `+0.0`).
    pub lat: f64,
    /// Intersection geodetic longitude in degrees (`[-180, 180)`, canonical `+0.0`).
    pub lon: f64,
    /// Signed arc length along the geodesic from its start point, in meters.
    pub s_geod: f64,
    /// Signed arc length along the rhumb line from its start point, in meters.
    pub s_rhumb: f64,
}

impl GeodRhumbHit {
    /// Sentinel all-`NaN` hit.
    pub const NAN: Self = Self {
        lat: f64::NAN,
        lon: f64::NAN,
        s_geod: f64::NAN,
        s_rhumb: f64::NAN,
    };

    /// Convert to the standard `(lat, lon, s_geod, s_rhumb)` 4-tuple.
    #[inline]
    pub const fn to_tuple(self) -> (f64, f64, f64, f64) {
        (self.lat, self.lon, self.s_geod, self.s_rhumb)
    }
}

/// Fixed-capacity stack-allocated list of all intersections between a finite geodesic
/// segment and a finite rhumb segment, sorted by ascending `s_geod`.
///
/// A shortest ellipsoidal geodesic segment and a shortest ellipsoidal rhumb segment can
/// intersect `0`, `1`, `2`, or `3` times (e.g. a trans-equatorial S-curve geodesic crossed
/// by an oblique rhumb segment). Stored completely on the stack for `#![no_std]` support.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SegmentIntersections {
    hits: [GeodRhumbHit; MAX_SEGMENT_HITS],
    len: usize,
}

impl SegmentIntersections {
    /// Empty intersection list (`len == 0`).
    pub const EMPTY: Self = Self {
        hits: [GeodRhumbHit::NAN; MAX_SEGMENT_HITS],
        len: 0,
    };

    /// Number of intersections found (`0..=MAX_SEGMENT_HITS`).
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no intersection exists.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// View all hits in ascending `s_geod` order.
    #[inline]
    pub fn as_slice(&self) -> &[GeodRhumbHit] {
        &self.hits[..self.len]
    }

    /// Return the first intersection (smallest `s_geod`), or `None` if disjoint/collinear.
    #[inline]
    pub fn first(&self) -> Option<GeodRhumbHit> {
        if self.len > 0 {
            Some(self.hits[0])
        } else {
            None
        }
    }

    /// Return the `idx`-th hit in ascending `s_geod` order, or `None` if out of bounds.
    #[inline]
    pub fn get(&self, idx: usize) -> Option<GeodRhumbHit> {
        if idx < self.len {
            Some(self.hits[idx])
        } else {
            None
        }
    }

    /// Collect all hits into a `Vec<GeodRhumbHit>` (requires `alloc` or `std`).
    #[cfg(any(feature = "std", feature = "alloc"))]
    #[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
    #[inline]
    pub fn to_vec(&self) -> Vec<GeodRhumbHit> {
        self.as_slice().to_vec()
    }
}

impl Default for SegmentIntersections {
    #[inline]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl core::ops::Deref for SegmentIntersections {
    type Target = [GeodRhumbHit];

    #[inline]
    fn deref(&self) -> &[GeodRhumbHit] {
        self.as_slice()
    }
}

impl AsRef<[GeodRhumbHit]> for SegmentIntersections {
    #[inline]
    fn as_ref(&self) -> &[GeodRhumbHit] {
        self.as_slice()
    }
}

impl core::ops::Index<usize> for SegmentIntersections {
    type Output = GeodRhumbHit;

    #[inline]
    fn index(&self, idx: usize) -> &Self::Output {
        &self.as_slice()[idx]
    }
}

impl<'a> IntoIterator for &'a SegmentIntersections {
    type Item = &'a GeodRhumbHit;
    type IntoIter = core::slice::Iter<'a, GeodRhumbHit>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

/// Owning stack iterator over [`SegmentIntersections`].
#[derive(Clone, Debug)]
pub struct SegmentIntersectionsIter {
    hits: [GeodRhumbHit; MAX_SEGMENT_HITS],
    front: usize,
    back: usize,
}

impl Iterator for SegmentIntersectionsIter {
    type Item = GeodRhumbHit;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.front < self.back {
            let item = self.hits[self.front];
            self.front += 1;
            Some(item)
        } else {
            None
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.back - self.front;
        (rem, Some(rem))
    }
}

impl DoubleEndedIterator for SegmentIntersectionsIter {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front < self.back {
            self.back -= 1;
            Some(self.hits[self.back])
        } else {
            None
        }
    }
}

impl ExactSizeIterator for SegmentIntersectionsIter {}

impl core::iter::FusedIterator for SegmentIntersectionsIter {}

impl IntoIterator for SegmentIntersections {
    type Item = GeodRhumbHit;
    type IntoIter = SegmentIntersectionsIter;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        SegmentIntersectionsIter {
            hits: self.hits,
            front: 0,
            back: self.len,
        }
    }
}

#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
impl serde::Serialize for SegmentIntersections {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        self.as_slice().serialize(serializer)
    }
}

#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
impl<'de> serde::Deserialize<'de> for SegmentIntersections {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct HitsVisitor;

        impl<'de> serde::de::Visitor<'de> for HitsVisitor {
            type Value = SegmentIntersections;

            fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                write!(
                    f,
                    "a sequence of at most {MAX_SEGMENT_HITS} GeodRhumbHit items"
                )
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let mut out = SegmentIntersections::EMPTY;
                while let Some(hit) = seq.next_element::<GeodRhumbHit>()? {
                    if out.len >= MAX_SEGMENT_HITS {
                        return Err(serde::de::Error::invalid_length(out.len + 1, &self));
                    }
                    out.hits[out.len] = hit;
                    out.len += 1;
                }
                Ok(out)
            }
        }

        deserializer.deserialize_seq(HitsVisitor)
    }
}

// ---------------------------------------------------------------------------
// Internal Ellipsoid & Auxiliary-Latitude Helpers
// ---------------------------------------------------------------------------

#[inline]
fn ell_is_valid(ell: &EllipsoidParams) -> bool {
    ell.a.is_finite()
        && ell.a > 0.0
        && ell.f.is_finite()
        && ell.f.abs() <= F_MAX
        && ell.rq.is_finite()
        && ell.rq > 0.0
}

#[inline]
fn c_phi_chi_for(ell: &EllipsoidParams) -> [f64; 6] {
    if ell.is_sphere {
        [0.0; 6]
    } else if ell.f == WGS84_F {
        C_PHI_CHI
    } else {
        eval_horner_n(&C_PHI_CHI_EXACT, ell.f / (2.0 - ell.f))
    }
}

#[inline(always)]
fn parallel_radius_sc(y_phi: f64, x_phi: f64, ell: &EllipsoidParams) -> f64 {
    if ell.is_sphere {
        ell.a * x_phi
    } else {
        ell.a * x_phi / f_sqrt(1.0 - ell.e2 * y_phi * y_phi)
    }
}

/// Exact rectifying latitude `mu(phi)` in radians `[-pi/2, pi/2]`.
#[inline]
fn mu_rad_from_lat(lat_deg: f64, ell: &EllipsoidParams) -> f64 {
    if lat_deg == 90.0 {
        return FRAC_PI_2;
    }
    if lat_deg == -90.0 {
        return -FRAC_PI_2;
    }
    if ell.is_sphere {
        return lat_deg * DEG2RAD;
    }
    let (y, x) = sincosd_lat(lat_deg);
    let c2 = (x - y) * (x + y);
    let xy = x * y;
    let (ym, xm) = convert_aux_cs(&ell.c_mu_phi, y, x, c2, xy);
    f_atan2(ym, xm)
}

/// Exact closed-form, pole-safe isometric latitude `psi(phi)` from geodetic `(sin(phi), cos(phi))`.
///
/// Eliminates the `O(n^7)` (`~10 nanometers` at `|f| = 0.01`) truncation error of the order-6
/// `C_CHI_PHI` series across oblate (`f > 0`), spherical (`f == 0`), and prolate (`f < 0`)
/// ellipsoids while staying accurate down to sub-nanometer polar clearance.
#[inline(always)]
fn psi_exact_from_sc(y_phi: f64, x_phi: f64, ell: &EllipsoidParams) -> f64 {
    if x_phi == 0.0 {
        return if y_phi >= 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
    let psi_sph = f_asinh(y_phi / x_phi);
    if ell.is_sphere {
        psi_sph
    } else if ell.e2 > 0.0 {
        let e = f_sqrt(ell.e2);
        psi_sph - e * f_atanh(e * y_phi)
    } else {
        let ep = f_sqrt(-ell.e2);
        psi_sph + ep * f_atan(ep * y_phi)
    }
}

/// Exact closed-form, cancellation-free isometric latitude difference `psi(phi2) - psi(phi1)`.
///
/// Uses Karney's spherical isometric difference identity for `asinh(tan(phi2)) - asinh(tan(phi1))`
/// combined with exact hyperbolic/circular tangent difference identities for the eccentricity
/// term and the cancellation-free half-angle identity `y2 - y1 = 2*sin(phi12/2)*(x1*cos(phi12/2) - y1*sin(phi12/2))`.
#[inline]
fn psi_diff_exact_from_sc(
    y1: f64,
    x1: f64,
    y2: f64,
    x2: f64,
    phi12: f64,
    ell: &EllipsoidParams,
) -> f64 {
    if phi12 == 0.0 {
        return 0.0;
    }
    if x1 == 0.0 || x2 == 0.0 {
        return if phi12 > 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
    if (y2 - y1).abs() >= 0.5 || (x2 - x1).abs() >= 0.5 {
        return psi_exact_from_sc(y2, x2, ell) - psi_exact_from_sc(y1, x1, ell);
    }
    let half = 0.5 * phi12;
    let psi_sph = f_asinh((1.0 / x1 + 1.0 / x2) * f_tan(half));
    if ell.is_sphere {
        return psi_sph;
    }
    let sh = f_sin(half);
    let ch = f_cos(half);
    let dy = 2.0 * sh * (x1 * ch - y1 * sh);
    let denom = 1.0 - ell.e2 * y1 * y2;
    if ell.e2 > 0.0 {
        let e = f_sqrt(ell.e2);
        psi_sph - e * f_atanh((e * dy) / denom)
    } else {
        let ep = f_sqrt(-ell.e2);
        psi_sph + ep * f_atan((ep * dy) / denom)
    }
}

/// Invert finite isometric latitude `psi` to geodetic `(lat_deg, y_phi, x_phi)` with full
/// 53-bit precision across all `|f| <= 0.01` via order-6 `C_PHI_CHI` + 1 exact Newton step.
///
/// Returns `None` if `|psi| > MAX_FINITE_PSI` (indistinguishable from a pole in float64).
#[inline]
fn psi_to_geodetic(
    psi: f64,
    ell: &EllipsoidParams,
    c_phi_chi: &[f64; 6],
) -> Option<(f64, f64, f64)> {
    if !psi.is_finite() || psi.abs() > MAX_FINITE_PSI {
        return None;
    }
    let t = f_sinh(psi);
    let inv_h = 1.0 / f_hypot(1.0, t);
    let yc = t * inv_h;
    let xc = inv_h;
    if xc == 0.0 {
        return None;
    }
    let (mut yp, mut xp) = if ell.is_sphere {
        (yc, xc)
    } else {
        let c2 = (xc - yc) * (xc + yc);
        let xy = xc * yc;
        convert_aux_cs(c_phi_chi, yc, xc, c2, xy)
    };
    if !ell.is_sphere && xp > 0.0 {
        // 1 closed-form Newton refinement removes any O(n^7) truncation at |f| -> 0.01
        let psi_cur = psi_exact_from_sc(yp, xp, ell);
        let dpsi = psi - psi_cur;
        if dpsi != 0.0 && dpsi.is_finite() {
            let dphi = dpsi * (xp * (1.0 - ell.e2 * yp * yp)) / (1.0 - ell.e2);
            let sd = f_sin(dphi);
            let cd = f_cos(dphi);
            (yp, xp) = norm2(yp * cd + xp * sd, (xp * cd - yp * sd).max(0.0));
        }
    }
    let lat = atan2d_lat(yp, xp);
    if lat.abs() >= 90.0 {
        return None;
    }
    Some((lat, yp, xp))
}

/// Cancellation-free `(phi12, mu12, psi12)` from geodetic state 1 to geodetic state 2,
/// using exact closed-form `psi12` (zero `O(n^7)` truncation for `|f| <= 0.01`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn diff_mu_psi_from_sc(
    y1: f64,
    x1: f64,
    c2_1: f64,
    xy1: f64,
    y2: f64,
    x2: f64,
    ell: &EllipsoidParams,
) -> (f64, f64, f64) {
    let phi12 = f_atan2(y2 * x1 - x2 * y1, x2 * x1 + y2 * y1);
    if phi12 == 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let psi12 = psi_diff_exact_from_sc(y1, x1, y2, x2, phi12, ell);
    if ell.is_sphere {
        return (phi12, phi12, psi12);
    }
    let c2_2 = (x2 - y2) * (x2 + y2);
    let xy2 = x2 * y2;
    let d2 = phi12 * phi12;
    let dsinc = dsinc_from_cs(y1, x1, y2, x2, phi12);
    let x_bar = c2_1 + c2_2;
    let dx = -4.0 * (y1 * x2 + x1 * y2) * dsinc;
    let d2q_dx = (0.25 * d2) * dx;
    let z_bar = xy1 + xy2;
    let dz = 2.0 * (x1 * x2 - y1 * y2) * dsinc;

    let mu12 = phi12 * (1.0 + dclenshaw_eval6(&ell.c_mu_phi, x_bar, dx, d2q_dx, z_bar, dz));
    (phi12, mu12, psi12)
}

/// Exact closed-form inverse rhumb `(azi_deg, s12_m)` for a finite rhumb segment, eliminating
/// `C_CHI_PHI` `O(n^7)` azimuth and length drift at extreme `|f| = 0.01`.
#[inline]
fn rhumb_segment_inverse_exact(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    ell: &EllipsoidParams,
) -> (f64, f64) {
    if !(lat1.abs() <= 90.0 && lat2.abs() <= 90.0 && lon1.is_finite() && lon2.is_finite()) {
        return (f64::NAN, f64::NAN);
    }
    let lam12 = ang_diff(lon1, lon2) * DEG2RAD;
    let (y1, x1) = sincosd_lat(lat1);
    if lat1 == lat2 {
        if lam12 == 0.0 {
            return (0.0, 0.0);
        }
        if x1 == 0.0 {
            return (if lam12 > 0.0 { 90.0 } else { 270.0 }, 0.0);
        }
        let r_par = parallel_radius_sc(y1, x1, ell);
        let azi = if lam12 > 0.0 { 90.0 } else { 270.0 };
        return (azi, canon_zero(r_par * lam12.abs()));
    }
    let (y2, x2) = sincosd_lat(lat2);
    let c2_1 = (x1 - y1) * (x1 + y1);
    let xy1 = x1 * y1;
    let (phi12, mu12, psi12) = diff_mu_psi_from_sc(y1, x1, c2_1, xy1, y2, x2, ell);
    if lam12 == 0.0 || x1 == 0.0 || x2 == 0.0 {
        return (
            if phi12 > 0.0 { 0.0 } else { 180.0 },
            canon_zero(ell.rq * mu12.abs()),
        );
    }
    let azi = if psi12 == 0.0 && lam12 == 0.0 {
        0.0
    } else {
        atan2d_wrap360(canon_zero(lam12), canon_zero(psi12))
    };
    let s12 = if phi12.abs() < 1e-100 || psi12 == 0.0 {
        parallel_radius_sc(y1, x1, ell) * lam12.abs()
    } else if !psi12.is_finite() {
        ell.rq * mu12.abs()
    } else {
        ell.rq * f_hypot(lam12, psi12) * (mu12 / psi12).abs()
    };
    (azi, canon_zero(s12))
}

/// Well-conditioned exact signed rhumb arc length `s_rhumb` from start `(lat_r, ...)`
/// to `(y2, x2)` along unwrapped longitude span `dlam` (rad) and unit azimuth `(s_r, c_r)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_s_rhumb_well_conditioned(
    y_r: f64,
    x_r: f64,
    c2_r: f64,
    xy_r: f64,
    s_r: f64,
    c_r: f64,
    y2: f64,
    x2: f64,
    dlam: f64,
    ell: &EllipsoidParams,
) -> f64 {
    let (phi12, mu12, psi12) = diff_mu_psi_from_sc(y_r, x_r, c2_r, xy_r, y2, x2, ell);
    if c_r == 0.0 {
        let r_mid = 0.5 * (parallel_radius_sc(y_r, x_r, ell) + parallel_radius_sc(y2, x2, ell));
        return (r_mid * dlam) / s_r;
    }
    if s_r == 0.0 || !psi12.is_finite() {
        return (ell.rq * mu12) / c_r;
    }
    if phi12.abs() < 1e-12 || psi12 == 0.0 {
        if c_r.abs() >= s_r.abs() {
            return (ell.rq * mu12) / c_r;
        }
        let r_mid = 0.5 * (parallel_radius_sc(y_r, x_r, ell) + parallel_radius_sc(y2, x2, ell));
        return (r_mid * dlam) / s_r;
    }
    // Exact L2 surface-perturbation condition-number switch:
    //   Latitude branch:  ||grad s_r^(phi)||_2^2 = 1 / c_r^2
    //   Longitude branch: ||grad s_r^(lam)||_2^2 = ((R_bar/R_par - 1)/c_r)^2
    //                                             + (R_bar/(R_par*s_r))^2
    // Algebraically, ||grad s_r^(phi)||_2 <= ||grad s_r^(lam)||_2 iff
    //   R_bar >= 2 * R_par(phi2) * s_r^2.
    // This accounts for BOTH longitude noise and latitude noise through psi12,
    // reduces to |c_r| >= |s_r| when R_bar = R_par, and selects the latitude
    // branch whenever R_bar >= 2 * R_par near a pole even for near-parallel rhumbs.
    let r_bar = ell.rq * (mu12 / psi12).abs();
    let r_par2 = parallel_radius_sc(y2, x2, ell);
    if r_bar >= 2.0 * r_par2 * (s_r * s_r) {
        (ell.rq * mu12) / c_r
    } else {
        ell.rq * (mu12 / psi12) * (dlam / s_r)
    }
}

/// Exact 106-bit perpendicular Mercator residual (m) from `(gla, glo)` to the rhumb line.
///
/// Returns `None` if `s_r` disagrees with the meridian-arc relation
/// `s_r * cos(azi_r) = m(gla) - m(lat_r)` or if either latitude sits at a pole.
#[inline]
fn perp_rhumb_residual_m(
    gla: f64,
    glo: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    s_r: f64,
    ell: &EllipsoidParams,
) -> Option<f64> {
    if !(gla.abs() < 90.0 && lat_r.abs() < 90.0) {
        return None;
    }
    let (s_u, c_u) = sincosd(azi_r);
    if c_u == 0.0 {
        return None;
    }
    let mu_g = mu_rad_from_lat(gla, ell);
    let mu_r = mu_rad_from_lat(lat_r, ell);
    let merid_arc = ell.rq * (mu_g - mu_r);
    let merid_err = (s_r * c_u - merid_arc).abs();
    if merid_err > INTERSECT_RESIDUAL_MAX_M.max(SCALE_RESIDUAL_FACTOR * merid_arc.abs()) {
        return None;
    }
    let (yg, xg) = sincosd_lat(gla);
    let (yr, xr) = sincosd_lat(lat_r);
    let psi_g = psi_exact_from_sc(yg, xg, ell);
    let psi_r = psi_exact_from_sc(yr, xr, ell);
    if !(psi_g.is_finite() && psi_r.is_finite()) {
        return None;
    }
    let dlam_wrap = ang_diff(lon_r, glo) * DEG2RAD;
    let f0 = c_u * dlam_wrap - s_u * (psi_g - psi_r);
    let k_near = to_sheet_i64(f0 / (TAU * c_u))?;
    let (s_hi, s_lo) = sheet_shift_hilo(c_u, k_near as f64);
    let d_perp = ((f0 - s_hi) - s_lo).abs() * parallel_radius_sc(yg, xg, ell);
    if d_perp.is_finite() {
        Some(d_perp)
    } else {
        None
    }
}

/// Convert `f64` sheet coordinate safely to `i64` within exact float64 integer range.
#[inline]
fn to_sheet_i64(x: f64) -> Option<i64> {
    if x.is_finite() && x.abs() <= MAX_SHEET_K {
        Some(f_rint(x) as i64)
    } else {
        None
    }
}

/// Residual threshold allowing float64 1-ULP quantization on ultra-long spirals.
#[inline]
fn residual_limit(s_g: f64, s_r: f64) -> f64 {
    INTERSECT_RESIDUAL_MAX_M.max(SCALE_RESIDUAL_FACTOR * (s_g.abs() + s_r.abs()))
}

// ---------------------------------------------------------------------------
// Candidate Collector (Unbounded, Segment, Next, Within)
// ---------------------------------------------------------------------------

#[allow(clippy::large_enum_variant)]
enum CollectMode<'a> {
    /// Unbounded lines: keep single hit minimizing `|s_g| + |s_r|`.
    Unbounded {
        best_cost: f64,
        best: Option<GeodRhumbHit>,
    },
    /// Finite segments: keep all hits with `s_g in [0, len_g]`, `s_r in [0, len_r]`.
    Segment {
        len_g: f64,
        len_r: f64,
        hits: [GeodRhumbHit; MAX_SEGMENT_HITS],
        res: [f64; MAX_SEGMENT_HITS],
        len: usize,
    },
    /// Forward unbounded lines: keep first hit with smallest `s_g >= s_geod_min`.
    Next {
        s_geod_min: f64,
        best_sg: f64,
        best: Option<GeodRhumbHit>,
    },
    /// Range enumeration: keep deduplicated hits with `s_g in [s_geod_min, s_geod_max]`
    /// and optional `|s_r| <= s_rhumb_max` into a caller-provided `#![no_std]` slice.
    Within {
        s_geod_min: f64,
        s_geod_max: f64,
        s_rhumb_max: Option<f64>,
        out: &'a mut [GeodRhumbHit],
        len: usize,
    },
}

impl<'a> CollectMode<'a> {
    #[inline]
    fn unbounded() -> Self {
        Self::Unbounded {
            best_cost: f64::INFINITY,
            best: None,
        }
    }

    #[inline]
    fn segment(len_g: f64, len_r: f64) -> Self {
        Self::Segment {
            len_g,
            len_r,
            hits: [GeodRhumbHit::NAN; MAX_SEGMENT_HITS],
            res: [f64::INFINITY; MAX_SEGMENT_HITS],
            len: 0,
        }
    }

    #[inline]
    fn next(s_geod_min: f64) -> Self {
        Self::Next {
            s_geod_min,
            best_sg: f64::INFINITY,
            best: None,
        }
    }

    #[inline]
    fn within(
        s_geod_min: f64,
        s_geod_max: f64,
        s_rhumb_max: Option<f64>,
        out: &'a mut [GeodRhumbHit],
    ) -> Self {
        Self::Within {
            s_geod_min,
            s_geod_max,
            s_rhumb_max,
            out,
            len: 0,
        }
    }

    #[inline]
    fn is_segment(&self) -> bool {
        matches!(self, Self::Segment { .. })
    }

    #[inline]
    fn best_cost_finite(&self) -> Option<f64> {
        match *self {
            Self::Unbounded {
                best_cost,
                best: Some(_),
            } if best_cost.is_finite() => Some(best_cost),
            _ => None,
        }
    }

    #[inline]
    fn best_sg_finite(&self) -> Option<f64> {
        match *self {
            Self::Next {
                best_sg,
                best: Some(_),
                ..
            } if best_sg.is_finite() => Some(best_sg),
            _ => None,
        }
    }

    #[inline]
    fn is_within_full(&self) -> bool {
        match self {
            Self::Within { out, len, .. } => *len >= out.len(),
            _ => false,
        }
    }

    /// Polish (if transverse), verify surface residual against direct solvers, enforce
    /// range/segment bounds, and record candidate hit.
    #[allow(clippy::too_many_arguments)]
    fn try_record(
        &mut self,
        line_g: &GeodLineState,
        lat_r: f64,
        lon_r: f64,
        azi_r: f64,
        mut s_g: f64,
        mut s_r: f64,
        allow_polish: bool,
        ell: &EllipsoidParams,
        geod_ell: &GeodesicEllipsoid,
    ) {
        if !(s_g.is_finite() && s_r.is_finite()) {
            return;
        }

        // Quick range rejections before expensive direct evaluations
        match self {
            Self::Segment { len_g, len_r, .. } => {
                if s_g < -10.0 * SEG_TOL_M - 1.0
                    || s_g > *len_g + 10.0 * SEG_TOL_M + 1.0
                    || s_r < -10.0 * SEG_TOL_M - 1.0
                    || s_r > *len_r + 10.0 * SEG_TOL_M + 1.0
                {
                    return;
                }
            }
            Self::Next {
                s_geod_min,
                best_sg,
                ..
            } => {
                if s_g < *s_geod_min - 1.0 || s_g > *best_sg + 1.0 {
                    return;
                }
            }
            Self::Within {
                s_geod_min,
                s_geod_max,
                s_rhumb_max,
                out,
                len,
            } => {
                if *len >= out.len()
                    || s_g < *s_geod_min - 10.0 * SEG_TOL_M - 1.0
                    || s_g > *s_geod_max + 10.0 * SEG_TOL_M + 1.0
                {
                    return;
                }
                if let Some(sr_max) = *s_rhumb_max
                    && s_r.abs() > sr_max + 10.0 * SEG_TOL_M + 1.0
                {
                    return;
                }
            }
            Self::Unbounded { .. } => {}
        }

        let (mut gla, mut glo, mut gaz) = line_g.position_scalar(s_g);
        let (rla, rlo_raw) = rhumb_direct_ellipsoid_scalar(lat_r, lon_r, azi_r, s_r, ell);
        let rlo = if rla.abs() == 90.0 && !rlo_raw.is_finite() && gla.is_finite() && glo.is_finite()
        {
            // At an exact pole (+-90 deg), longitude is indeterminate and all meridians coincide.
            glo
        } else {
            rlo_raw
        };
        if !(gla.is_finite() && glo.is_finite() && rla.is_finite() && rlo.is_finite()) {
            return;
        }

        let (mut a12, mut a2f, mut d_res) =
            geodesic_inverse_ellipsoid_scalar(gla, glo, rla, rlo, geod_ell);
        if !d_res.is_finite() {
            return;
        }

        // Direct 2-D tangent-plane polish on single-wrap transverse crossings (`|s_r| <= 20,000 km`).
        // On multi-wrap spirals (`|s_r| > 20,000 km`), `rhumb_direct` amplifies `ulp(s_r)` by
        // `|tan(azi_r)|`, so keeping the exact closed-form 106-bit Mercator root avoids pulling
        // a sub-nanometer crossing toward `rhumb_direct`'s longitudinal quantization noise.
        // For extreme flattening (|f| > 0.005), skip polish when already within 50 nanometers
        // so the exact closed-form Mercator root is not pulled toward order-6 C_CHI_MU truncation.
        let polish_floor = if ell.f.abs() > 0.005 { 50e-9 } else { 1e-10 };
        if allow_polish
            && s_r.abs() <= 2e7
            && d_res > polish_floor
            && gla.abs() < 89.999_999
            && rla.abs() < 89.999_999
        {
            for _ in 0..4 {
                let (ugx, ugy) = sincosd(gaz);
                let (urx, ury) = sincosd(azi_r - (a2f - a12));
                let det = urx * ugy - ugx * ury;
                if det.abs() <= 1e-6 {
                    break;
                }
                let (sa12, ca12) = sincosd(a12);
                let px = d_res * sa12;
                let py = d_res * ca12;
                let ds_g = (-px * ury + urx * py) / det;
                let ds_r = (ugx * py - px * ugy) / det;
                if !(ds_g.is_finite() && ds_r.is_finite()) {
                    break;
                }
                let max_dg = 10.0 * d_res + 1.0;
                let max_dr = 10.0 * d_res / det.abs() + 1.0;
                if ds_g.abs() > max_dg || ds_r.abs() > max_dr {
                    break;
                }
                let sg_new = s_g + ds_g;
                let sr_new = s_r + ds_r;
                let (gla_n, glo_n, gaz_n) = line_g.position_scalar(sg_new);
                let (rla_n, rlo_n) =
                    rhumb_direct_ellipsoid_scalar(lat_r, lon_r, azi_r, sr_new, ell);
                if !(gla_n.is_finite()
                    && glo_n.is_finite()
                    && rla_n.is_finite()
                    && rlo_n.is_finite())
                {
                    break;
                }
                let (a12_n, a2f_n, d_new) =
                    geodesic_inverse_ellipsoid_scalar(gla_n, glo_n, rla_n, rlo_n, geod_ell);
                if !d_new.is_finite() || d_new >= d_res {
                    break;
                }
                s_g = sg_new;
                s_r = sr_new;
                gla = gla_n;
                glo = glo_n;
                gaz = gaz_n;
                a12 = a12_n;
                a2f = a2f_n;
                d_res = d_new;
                if d_res <= 1e-10 {
                    break;
                }
            }
        }

        let max_res = residual_limit(s_g, s_r);
        if d_res > max_res {
            let Some(d_perp) = perp_rhumb_residual_m(gla, glo, lat_r, lon_r, azi_r, s_r, ell)
            else {
                return;
            };
            if d_perp > INTERSECT_RESIDUAL_MAX_M {
                return;
            }
            d_res = d_perp;
        }
        let hit_lat = if rla.abs() == 90.0 {
            rla
        } else {
            canon_zero(gla)
        };

        match self {
            Self::Unbounded { best_cost, best } => {
                let cost = s_g.abs() + s_r.abs();
                if cost < *best_cost {
                    *best_cost = cost;
                    *best = Some(GeodRhumbHit {
                        lat: hit_lat,
                        lon: wrap_lon180(glo),
                        s_geod: canon_zero(s_g),
                        s_rhumb: canon_zero(s_r),
                    });
                }
            }
            Self::Segment {
                len_g,
                len_r,
                hits,
                res,
                len,
            } => {
                if !(-SEG_TOL_M..=*len_g + SEG_TOL_M).contains(&s_g)
                    || !(-SEG_TOL_M..=*len_r + SEG_TOL_M).contains(&s_r)
                {
                    return;
                }
                let sg_c = canon_zero(s_g.clamp(0.0, *len_g));
                let sr_c = canon_zero(s_r.clamp(0.0, *len_r));
                let hit = GeodRhumbHit {
                    lat: hit_lat,
                    lon: wrap_lon180(glo),
                    s_geod: sg_c,
                    s_rhumb: sr_c,
                };
                // Deduplicate against existing hits within DEDUP_TOL_M
                for idx in 0..*len {
                    if (hits[idx].s_geod - sg_c).abs() <= DEDUP_TOL_M
                        && (hits[idx].s_rhumb - sr_c).abs() <= DEDUP_TOL_M
                    {
                        if d_res < res[idx] {
                            hits[idx] = hit;
                            res[idx] = d_res;
                        }
                        return;
                    }
                }
                if *len < MAX_SEGMENT_HITS {
                    hits[*len] = hit;
                    res[*len] = d_res;
                    *len += 1;
                }
            }
            Self::Next {
                s_geod_min,
                best_sg,
                best,
            } => {
                if s_g < *s_geod_min - NEXT_BOUND_TOL_M {
                    return;
                }
                let sg_c = canon_zero(if s_g < *s_geod_min { *s_geod_min } else { s_g });
                let sr_c = canon_zero(s_r);
                let prefer = match *best {
                    None => true,
                    Some(prev) => {
                        if (sg_c - *best_sg).abs() <= NEXT_BOUND_TOL_M {
                            sr_c.abs() < prev.s_rhumb.abs()
                        } else {
                            sg_c < *best_sg
                        }
                    }
                };
                if prefer {
                    *best_sg = sg_c;
                    *best = Some(GeodRhumbHit {
                        lat: hit_lat,
                        lon: wrap_lon180(glo),
                        s_geod: sg_c,
                        s_rhumb: sr_c,
                    });
                }
            }
            Self::Within {
                s_geod_min,
                s_geod_max,
                s_rhumb_max,
                out,
                len,
            } => {
                if s_g < *s_geod_min - SEG_TOL_M || s_g > *s_geod_max + SEG_TOL_M {
                    return;
                }
                if let Some(sr_max) = *s_rhumb_max
                    && s_r.abs() > sr_max + SEG_TOL_M
                {
                    return;
                }
                let sg_c = canon_zero(s_g.clamp(*s_geod_min, *s_geod_max));
                let sr_c = canon_zero(s_r);
                let hit = GeodRhumbHit {
                    lat: hit_lat,
                    lon: wrap_lon180(glo),
                    s_geod: sg_c,
                    s_rhumb: sr_c,
                };
                // Deduplicate against existing hits within DEDUP_TOL_M
                for prev in &out[..*len] {
                    if (prev.s_geod - sg_c).abs() <= DEDUP_TOL_M
                        && (prev.s_rhumb - sr_c).abs() <= DEDUP_TOL_M
                    {
                        return;
                    }
                }
                if *len < out.len() {
                    out[*len] = hit;
                    *len += 1;
                }
            }
        }
    }

    #[inline]
    fn finish_unbounded(self) -> (f64, f64, f64, f64) {
        match self {
            Self::Unbounded { best: Some(h), .. } => h.to_tuple(),
            _ => (f64::NAN, f64::NAN, f64::NAN, f64::NAN),
        }
    }

    #[inline]
    fn finish_next(self) -> (f64, f64, f64, f64) {
        match self {
            Self::Next { best: Some(h), .. } => h.to_tuple(),
            _ => (f64::NAN, f64::NAN, f64::NAN, f64::NAN),
        }
    }

    #[inline]
    fn finish_segment(self) -> SegmentIntersections {
        match self {
            Self::Segment { mut hits, len, .. } => {
                // Insertion sort by ascending s_geod (len <= MAX_SEGMENT_HITS)
                for i in 1..len {
                    let key = hits[i];
                    let mut j = i;
                    while j > 0 && hits[j - 1].s_geod > key.s_geod {
                        hits[j] = hits[j - 1];
                        j -= 1;
                    }
                    hits[j] = key;
                }
                SegmentIntersections { hits, len }
            }
            _ => SegmentIntersections::EMPTY,
        }
    }

    #[inline]
    fn finish_within(self) -> usize {
        match self {
            Self::Within { out, len, .. } => {
                // Sort collected hits by ascending s_geod (tie-break by |s_rhumb|)
                out[..len].sort_unstable_by(|a, b| {
                    a.s_geod
                        .total_cmp(&b.s_geod)
                        .then_with(|| a.s_rhumb.abs().total_cmp(&b.s_rhumb.abs()))
                });
                len
            }
            _ => 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Unwrapped Geodesic Evaluation Along sigma_12
// ---------------------------------------------------------------------------

#[derive(Copy, Clone)]
struct GeodEval {
    ssig2: f64,
    csig2: f64,
    cbet2: f64,
    y_phi2: f64,
    x_phi2: f64,
    psi2: f64,
    lam_g: f64,
}

/// Evaluate exact unwrapped geodesic state at auxiliary arc increment `sig12` (rad)
/// for a non-meridian geodesic (`|line.salp0| > SPECIAL_GEOD_TOL`).
#[inline]
fn eval_geod_unwrapped(
    line: &GeodLineState,
    lam_g0: f64,
    sig12: f64,
    ell: &EllipsoidParams,
) -> GeodEval {
    let s12 = f_sin(sig12);
    let c12 = f_cos(sig12);
    let ssig2 = line.ssig1 * c12 + line.csig1 * s12;
    let csig2 = line.csig1 * c12 - line.ssig1 * s12;
    let sbet2 = line.calp0 * ssig2;
    let cbet2 = f_hypot(line.salp0, line.calp0 * csig2);

    let (y_phi2, x_phi2) = if line.is_sphere {
        (sbet2, cbet2)
    } else {
        norm2(sbet2, line.f1 * cbet2)
    };
    let psi2 = psi_exact_from_sc(y_phi2, x_phi2, ell);

    // Continuous unwrapped auxiliary longitude omega_12 (immune to +-pi wrap glitches)
    let m = f_rint(sig12 / PI);
    let dsig = sig12 - m * PI;
    let sign_m = if ((m as i64) & 1) == 0 { 1.0 } else { -1.0 };
    let somg_ref = sign_m * line.somg1;
    let comg_ref = sign_m * line.comg1;
    let somg2 = line.salp0 * ssig2;
    let comg2 = csig2;
    let s_diff = somg2 * comg_ref - comg2 * somg_ref;
    let c_diff = comg2 * comg_ref + somg2 * somg_ref;
    let mut domg = f_atan2(s_diff, c_diff);
    if c_diff < 0.0 {
        let expected = line.salp0 * dsig;
        if expected > 0.0 && domg < 0.0 {
            domg += TAU;
        } else if expected < 0.0 && domg > 0.0 {
            domg -= TAU;
        }
    }
    let m_signed = if line.salp0 > 0.0 { m } else { -m };
    let omg12 = m_signed * PI + domg;

    let lam12 = if line.is_sphere {
        omg12
    } else {
        let b312 = sin_cos_series(true, ssig2, csig2, &line.c3a) - line.b31;
        omg12 + line.a3c * (sig12 + b312)
    };
    let lam_g = lam_g0 + lam12;

    GeodEval {
        ssig2,
        csig2,
        cbet2,
        y_phi2,
        x_phi2,
        psi2,
        lam_g,
    }
}

/// Exact signed geodesic arc length `s_geod` (m) from auxiliary arc `sig12` (rad).
#[inline]
fn s_geod_from_sig12(line: &GeodLineState, sig12: f64, ssig2: f64, csig2: f64) -> f64 {
    if line.is_sphere {
        line.a * sig12
    } else {
        let b12 = sin_cos_series(true, ssig2, csig2, &line.c1a);
        line.b * (1.0 + line.a1m1) * (sig12 + (b12 - line.b11))
    }
}

/// Exact auxiliary arc `sig12` (rad) corresponding to geodesic distance `s12` (m).
#[inline]
fn sig12_from_s_geod(line: &GeodLineState, s12: f64) -> f64 {
    if line.is_sphere {
        return s12 * line.inv_b_a1;
    }
    let tau12 = s12 * line.inv_b_a1;
    let st = f_sin(tau12);
    let ct = f_cos(tau12);
    let b12 = -sin_cos_series(
        true,
        line.stau1 * ct + line.ctau1 * st,
        line.ctau1 * ct - line.stau1 * st,
        &line.c1pa,
    );
    let mut sig12 = tau12 - (b12 - line.b11);
    // 1-2 Newton refinements for exact 1e-16 round-trip consistency with s_geod_from_sig12
    for _ in 0..2 {
        let s12s = f_sin(sig12);
        let c12s = f_cos(sig12);
        let ssig2 = line.ssig1 * c12s + line.csig1 * s12s;
        let csig2 = line.csig1 * c12s - line.ssig1 * s12s;
        let b12_ref = sin_cos_series(true, ssig2, csig2, &line.c1a);
        let serr = (1.0 + line.a1m1) * (sig12 + (b12_ref - line.b11)) - s12 / line.b;
        let d_sig = serr / f_sqrt(1.0 + line.k2 * ssig2 * ssig2);
        sig12 -= d_sig;
        if d_sig.abs() <= 1e-15 * (1.0 + sig12.abs()) {
            break;
        }
    }
    sig12
}

// ---------------------------------------------------------------------------
// Special Case 1: Equatorial Geodesic (`calp0 <= SPECIAL_GEOD_TOL`)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn solve_equatorial_geodesic(
    line_g: &GeodLineState,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    s_r_unit: f64,
    c_r_unit: f64,
    ell: &EllipsoidParams,
    geod_ell: &GeodesicEllipsoid,
    collector: &mut CollectMode,
) {
    // Parallel rhumb: collinear on equator (lat_r == 0) or disjoint (lat_r != 0)
    if c_r_unit == 0.0 {
        return;
    }
    // Oblique rhumb anchored at a pole only exists at s_r == 0 (never reaches equator)
    if lat_r.abs() == 90.0 && s_r_unit != 0.0 {
        return;
    }

    let mu_r = mu_rad_from_lat(lat_r, ell);
    let mut s_r = -(ell.rq * mu_r) / c_r_unit;
    if !s_r.is_finite() {
        return;
    }
    if let CollectMode::Segment { len_r, .. } = *collector {
        if !(-SEG_TOL_M..=len_r + SEG_TOL_M).contains(&s_r) {
            return;
        }
        s_r = s_r.clamp(0.0, len_r);
    }

    let (lat_c, lon_c) = rhumb_direct_ellipsoid_scalar(lat_r, lon_r, azi_r, s_r, ell);
    if !(lat_c.is_finite() && lon_c.is_finite() && lat_c.abs() <= 1e-6) {
        return;
    }

    let dir_lon = if line_g.salp0 >= 0.0 { 1.0 } else { -1.0 };
    let dlon_rad = ang_diff(line_g.lon1, lon_c) * DEG2RAD;
    let s_g0 = dir_lon * ell.a * dlon_rad;
    let circ = TAU * ell.a;

    match *collector {
        CollectMode::Segment { len_g, .. } => {
            for shift in [0.0, circ, -circ] {
                let cand = s_g0 + shift;
                if (-SEG_TOL_M..=len_g + SEG_TOL_M).contains(&cand) {
                    collector
                        .try_record(line_g, lat_r, lon_r, azi_r, cand, s_r, false, ell, geod_ell);
                }
            }
        }
        CollectMode::Unbounded { .. } => {
            collector.try_record(line_g, lat_r, lon_r, azi_r, s_g0, s_r, false, ell, geod_ell);
        }
        CollectMode::Next { s_geod_min, .. } => {
            let m0 = f_ceil((s_geod_min - NEXT_BOUND_TOL_M - s_g0) / circ) as i64;
            for dm in -1..=1 {
                let cand = s_g0 + circ * ((m0 + dm) as f64);
                collector.try_record(line_g, lat_r, lon_r, azi_r, cand, s_r, false, ell, geod_ell);
            }
        }
        CollectMode::Within {
            s_geod_min,
            s_geod_max,
            s_rhumb_max,
            ..
        } => {
            if let Some(sr_max) = s_rhumb_max
                && s_r.abs() > sr_max + SEG_TOL_M
            {
                return;
            }
            let m_lo = f_floor((s_geod_min - SEG_TOL_M - s_g0) / circ) as i64;
            let m_hi = f_ceil((s_geod_max + SEG_TOL_M - s_g0) / circ) as i64;
            for m in m_lo..=m_hi {
                if collector.is_within_full() {
                    break;
                }
                let cand = s_g0 + circ * (m as f64);
                if (s_geod_min - SEG_TOL_M..=s_geod_max + SEG_TOL_M).contains(&cand) {
                    collector
                        .try_record(line_g, lat_r, lon_r, azi_r, cand, s_r, false, ell, geod_ell);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Special Case 2: Meridian Geodesic (`|salp0| <= SPECIAL_GEOD_TOL`)
// ---------------------------------------------------------------------------

/// Determine `(lon_fwd_deg, lon_anti_deg, u0_m, dir_sign)` for a meridian geodesic.
#[inline]
fn meridian_geodesic_params(line_g: &GeodLineState, ell: &EllipsoidParams) -> (f64, f64, f64, f64) {
    let quarter_m = FRAC_PI_2 * ell.rq;
    if line_g.lat1 == 90.0 || (line_g.lat1 >= 90.0 - 1e-12 && line_g.salp1.abs() > 1e-3) {
        let lon_fwd = wrap_lon180(line_g.lon1 + 180.0 - line_g.azi1);
        let lon_anti = wrap_lon180(lon_fwd + 180.0);
        return (lon_fwd, lon_anti, quarter_m, -1.0);
    }
    if line_g.lat1 == -90.0 || (line_g.lat1 <= -90.0 + 1e-12 && line_g.salp1.abs() > 1e-3) {
        let lon_fwd = wrap_lon180(line_g.lon1 + line_g.azi1);
        let lon_anti = wrap_lon180(lon_fwd + 180.0);
        return (lon_fwd, lon_anti, -quarter_m, 1.0);
    }
    let lon_fwd = wrap_lon180(line_g.lon1);
    let lon_anti = wrap_lon180(lon_fwd + 180.0);
    let u0 = ell.rq * mu_rad_from_lat(line_g.lat1, ell);
    let dir_sign = if line_g.calp1 >= 0.0 { 1.0 } else { -1.0 };
    (lon_fwd, lon_anti, u0, dir_sign)
}

/// Evaluate meridian geodesic `s_g` candidates reaching meridian coordinate `u_base + 4*M*j`.
#[allow(clippy::too_many_arguments)]
fn record_meridian_sg_candidates(
    line_g: &GeodLineState,
    u0: f64,
    dir_sign: f64,
    u_base: f64,
    quarter_m: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    s_r: f64,
    allow_polish: bool,
    ell: &EllipsoidParams,
    geod_ell: &GeodesicEllipsoid,
    collector: &mut CollectMode,
) {
    let full_m = 4.0 * quarter_m;
    match *collector {
        CollectMode::Segment { .. } => {
            for j in -1..=1 {
                let s_g = dir_sign * (u_base + full_m * (j as f64) - u0);
                collector.try_record(
                    line_g,
                    lat_r,
                    lon_r,
                    azi_r,
                    s_g,
                    s_r,
                    allow_polish,
                    ell,
                    geod_ell,
                );
            }
        }
        CollectMode::Unbounded { .. } => {
            let j0 = f_rint((u0 - u_base) / full_m) as i64;
            for dj in -1..=1 {
                let s_g = dir_sign * (u_base + full_m * ((j0 + dj) as f64) - u0);
                collector.try_record(
                    line_g,
                    lat_r,
                    lon_r,
                    azi_r,
                    s_g,
                    s_r,
                    allow_polish,
                    ell,
                    geod_ell,
                );
            }
        }
        CollectMode::Next { s_geod_min, .. } => {
            let s_g0 = dir_sign * (u_base - u0);
            let step = dir_sign * full_m;
            // s_g(j) = s_g0 + step * j >= s_geod_min - NEXT_BOUND_TOL_M
            let j0 = if step > 0.0 {
                f_ceil((s_geod_min - NEXT_BOUND_TOL_M - s_g0) / step) as i64
            } else {
                f_floor((s_geod_min - NEXT_BOUND_TOL_M - s_g0) / step) as i64
            };
            for dj in -1..=1 {
                let s_g = s_g0 + step * ((j0 + dj) as f64);
                collector.try_record(
                    line_g,
                    lat_r,
                    lon_r,
                    azi_r,
                    s_g,
                    s_r,
                    allow_polish,
                    ell,
                    geod_ell,
                );
            }
        }
        CollectMode::Within {
            s_geod_min,
            s_geod_max,
            s_rhumb_max,
            ..
        } => {
            if let Some(sr_max) = s_rhumb_max
                && s_r.abs() > sr_max + SEG_TOL_M
            {
                return;
            }
            let s_g0 = dir_sign * (u_base - u0);
            let step = dir_sign * full_m;
            let ja = (s_geod_min - SEG_TOL_M - s_g0) / step;
            let jb = (s_geod_max + SEG_TOL_M - s_g0) / step;
            let j_lo = f_floor(ja.min(jb)) as i64;
            let j_hi = f_ceil(ja.max(jb)) as i64;
            for j in j_lo..=j_hi {
                if collector.is_within_full() {
                    break;
                }
                let s_g = s_g0 + step * (j as f64);
                if (s_geod_min - SEG_TOL_M..=s_geod_max + SEG_TOL_M).contains(&s_g) {
                    collector.try_record(
                        line_g,
                        lat_r,
                        lon_r,
                        azi_r,
                        s_g,
                        s_r,
                        allow_polish,
                        ell,
                        geod_ell,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_meridian_geodesic(
    line_g: &GeodLineState,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    s_r_unit: f64,
    c_r_unit: f64,
    ell: &EllipsoidParams,
    geod_ell: &GeodesicEllipsoid,
    c_phi_chi: &[f64; 6],
    collector: &mut CollectMode,
) {
    let (lon_fwd, lon_anti, u0, dir_sign) = meridian_geodesic_params(line_g, ell);
    let quarter_m = FRAC_PI_2 * ell.rq;

    // D1: Meridional rhumb (`s_r_unit == 0.0`)
    if s_r_unit == 0.0 {
        // Collinear if rhumb lies on lon_fwd or lon_anti
        if ang_diff(lon_r, lon_fwd).abs() <= 1e-12 || ang_diff(lon_r, lon_anti).abs() <= 1e-12 {
            return;
        }
        // Distinct meridians meet ONLY at the North Pole (+90) and South Pole (-90)
        let u_r = ell.rq * mu_rad_from_lat(lat_r, ell);
        for u_p in [quarter_m, -quarter_m] {
            let s_r = c_r_unit * (u_p - u_r);
            record_meridian_sg_candidates(
                line_g, u0, dir_sign, u_p, quarter_m, lat_r, lon_r, azi_r, s_r, false, ell,
                geod_ell, collector,
            );
        }
        return;
    }

    // D2: Non-meridional rhumb anchored at a pole only exists at s_r == 0 (that pole)
    if lat_r.abs() == 90.0 {
        let u_p = if lat_r > 0.0 { quarter_m } else { -quarter_m };
        record_meridian_sg_candidates(
            line_g, u0, dir_sign, u_p, quarter_m, lat_r, lon_r, azi_r, 0.0, false, ell, geod_ell,
            collector,
        );
        return;
    }

    let (y_r, x_r) = sincosd_lat(lat_r);

    // D3: Parallel rhumb (`c_r_unit == 0.0`)
    if c_r_unit == 0.0 {
        let r_par = parallel_radius_sc(y_r, x_r, ell);
        let circ_par = TAU * r_par;
        let u_lat = ell.rq * mu_rad_from_lat(lat_r, ell);
        let branches = [(lon_fwd, u_lat), (lon_anti, 2.0 * quarter_m - u_lat)];
        for (lon_m, u_base) in branches {
            let dlon = ang_diff(lon_r, lon_m) * DEG2RAD;
            let s_r0 = s_r_unit * r_par * dlon;
            if collector.is_segment() {
                for shift in [0.0, circ_par, -circ_par] {
                    record_meridian_sg_candidates(
                        line_g,
                        u0,
                        dir_sign,
                        u_base,
                        quarter_m,
                        lat_r,
                        lon_r,
                        azi_r,
                        s_r0 + shift,
                        false,
                        ell,
                        geod_ell,
                        collector,
                    );
                }
            } else {
                record_meridian_sg_candidates(
                    line_g, u0, dir_sign, u_base, quarter_m, lat_r, lon_r, azi_r, s_r0, false, ell,
                    geod_ell, collector,
                );
            }
        }
        return;
    }

    // D4: Oblique rhumb (`s_r_unit != 0` and `c_r_unit != 0`)
    let c2_r = (x_r - y_r) * (x_r + y_r);
    let xy_r = x_r * y_r;
    let psi_r = psi_exact_from_sc(y_r, x_r, ell);
    let u_r = ell.rq * mu_rad_from_lat(lat_r, ell);
    let cot_r = c_r_unit / s_r_unit;
    let mut tried_n_pole = false;
    let mut tried_s_pole = false;

    // For `Next` starting right at a pole, an oblique loxodrome accumulates infinitely many
    // crossings in every neighborhood of the pole (no smallest isolated crossing > s_geod_min).
    if let CollectMode::Next { s_geod_min, .. } = *collector {
        let (lat_s, _) = line_g.position_latlon_scalar(s_geod_min);
        if lat_s.abs() >= 90.0 - 1e-13 {
            return;
        }
    }

    // Optional psi anchor for near-meridional / Next / Within sheet hints
    let psi_anchor_opt = match *collector {
        CollectMode::Next { s_geod_min, .. } => {
            let (lat_s, _) = line_g.position_latlon_scalar(s_geod_min);
            if lat_s.abs() < 90.0 {
                let (ys, xs) = sincosd_lat(lat_s);
                let ps = psi_exact_from_sc(ys, xs, ell);
                if ps.is_finite() { Some(ps) } else { None }
            } else {
                None
            }
        }
        _ => {
            if line_g.lat1.abs() < 90.0 {
                let (yg1, xg1) = sincosd_lat(line_g.lat1);
                let psig1 = psi_exact_from_sc(yg1, xg1, ell);
                if psig1.is_finite() { Some(psig1) } else { None }
            } else {
                None
            }
        }
    };

    if let CollectMode::Within {
        s_geod_min,
        s_geod_max,
        s_rhumb_max,
        ..
    } = *collector
    {
        if let Some(sr_max) = s_rhumb_max
            && sr_max < -SEG_TOL_M
        {
            return;
        }
        // Partition [s_geod_min, s_geod_max] chronologically at every pole crossing into
        // half-meridian sub-arcs m: u in [(2m - 1)*Q, (2m + 1)*Q], where
        //   even m -> lon_fwd (is_anti=false), u_lat = u - 2*m*Q in [-Q, +Q]
        //   odd  m -> lon_anti (is_anti=true), u_lat = 2*m*Q - u in [-Q, +Q]
        // On each sub-arc, s_g is strictly monotone in u_lat, psi, and wrap sheet k.
        let two_q = 2.0 * quarter_m;
        let s_win_lo = s_geod_min - SEG_TOL_M;
        let s_win_hi = s_geod_max + SEG_TOL_M;
        let u_a = u0 + dir_sign * s_win_lo;
        let u_b = u0 + dir_sign * s_win_hi;

        let (y_max_f64, x_max_f64) = sincosd_lat(MAX_NONPOLE_LAT_DEG);
        let psi_max_f64 = psi_exact_from_sc(y_max_f64, x_max_f64, ell);
        let psi_dedup = f_ln(10.0 * ell.a / (DEDUP_TOL_M * c_r_unit.abs()));
        let psi_pole_cap = psi_max_f64.min(psi_dedup);

        let (m_start, m_end, m_step) = if dir_sign > 0.0 {
            (
                f_floor((u_a + quarter_m) / two_q) as i64,
                f_floor((u_b + quarter_m) / two_q) as i64,
                1i64,
            )
        } else {
            (
                f_ceil((u_a - quarter_m) / two_q) as i64,
                f_ceil((u_b - quarter_m) / two_q) as i64,
                -1i64,
            )
        };

        let pole_eps = 1e-7;
        let mut empty_full_arcs = 0u32;
        let mut m = m_start;
        loop {
            if collector.is_within_full() {
                break;
            }
            let u_lo_arc = (2 * m - 1) as f64 * quarter_m;
            let u_hi_arc = (2 * m + 1) as f64 * quarter_m;
            let (u_sub_s, u_sub_e, valid_arc, is_full_arc) = if dir_sign > 0.0 {
                let s = u_a.max(u_lo_arc);
                let e = u_b.min(u_hi_arc);
                (s, e, s <= e + 1e-9, u_a <= u_lo_arc && u_b >= u_hi_arc)
            } else {
                let s = u_a.min(u_hi_arc);
                let e = u_b.max(u_lo_arc);
                (s, e, s >= e - 1e-9, u_a >= u_hi_arc && u_b <= u_lo_arc)
            };

            let hits_before = match *collector {
                CollectMode::Within { len, .. } => len,
                _ => 0,
            };

            if valid_arc {
                let is_anti = (m & 1) != 0;
                let lon_m = if is_anti { lon_anti } else { lon_fwd };
                let dlam0 = ang_diff(lon_r, lon_m) * DEG2RAD;
                let two_m_q = (2 * m) as f64 * quarter_m;
                let mut ulat_s = (if is_anti {
                    two_m_q - u_sub_s
                } else {
                    u_sub_s - two_m_q
                })
                .clamp(-quarter_m, quarter_m);
                let mut ulat_e = (if is_anti {
                    two_m_q - u_sub_e
                } else {
                    u_sub_e - two_m_q
                })
                .clamp(-quarter_m, quarter_m);

                let mut arc_ok = true;
                if let Some(sr_max) = s_rhumb_max {
                    let du_max = (sr_max + SEG_TOL_M) * c_r_unit.abs();
                    let ru_lo = u_r - du_max;
                    let ru_hi = u_r + du_max;
                    if ulat_s <= ulat_e {
                        ulat_s = ulat_s.max(ru_lo);
                        ulat_e = ulat_e.min(ru_hi);
                        arc_ok = ulat_s <= ulat_e + 1e-9;
                    } else {
                        ulat_s = ulat_s.min(ru_hi);
                        ulat_e = ulat_e.max(ru_lo);
                        arc_ok = ulat_s >= ulat_e - 1e-9;
                    }
                }

                if arc_ok {
                    let pole_at_start = ulat_s.abs() >= quarter_m - pole_eps;
                    let pole_at_end = ulat_e.abs() >= quarter_m - pole_eps;
                    let touches_n =
                        (pole_at_start && ulat_s > 0.0) || (pole_at_end && ulat_e > 0.0);
                    let touches_s =
                        (pole_at_start && ulat_s < 0.0) || (pole_at_end && ulat_e < 0.0);
                    let psi_hi_lim = if touches_n { psi_pole_cap } else { psi_max_f64 };
                    let psi_lo_lim = if touches_s {
                        -psi_pole_cap
                    } else {
                        -psi_max_f64
                    };

                    // 1. If sub-arc starts at a pole, record the pole hit first
                    if pole_at_start && !collector.is_within_full() {
                        let u_p = if ulat_s > 0.0 { quarter_m } else { -quarter_m };
                        let u_hit_p = if is_anti {
                            two_m_q - u_p
                        } else {
                            two_m_q + u_p
                        };
                        let s_g_p = dir_sign * (u_hit_p - u0);
                        if s_g_p >= s_win_lo && s_g_p <= s_win_hi {
                            let s_r_p = (u_p - u_r) / c_r_unit;
                            collector.try_record(
                                line_g, lat_r, lon_r, azi_r, s_g_p, s_r_p, false, ell, geod_ell,
                            );
                        }
                    }

                    // 2. Convert sub-arc endpoints to isometric latitude & step k in ascending s_g
                    let ulat_to_psi = |u_val: f64| -> f64 {
                        if u_val >= quarter_m - pole_eps {
                            return psi_hi_lim;
                        }
                        if u_val <= -quarter_m + pole_eps {
                            return psi_lo_lim;
                        }
                        let u_h = if is_anti {
                            two_m_q - u_val
                        } else {
                            two_m_q + u_val
                        };
                        let s_h = dir_sign * (u_h - u0);
                        let (la_h, _) = line_g.position_latlon_scalar(s_h);
                        if la_h.abs() >= MAX_NONPOLE_LAT_DEG {
                            return if la_h > 0.0 { psi_hi_lim } else { psi_lo_lim };
                        }
                        let (yh, xh) = sincosd_lat(la_h);
                        psi_exact_from_sc(yh, xh, ell).clamp(psi_lo_lim, psi_hi_lim)
                    };

                    let psi_s = ulat_to_psi(ulat_s);
                    let psi_e = ulat_to_psi(ulat_e);
                    let kf_s = ((psi_s - psi_r) / cot_r - dlam0) / TAU;
                    let kf_e = ((psi_e - psi_r) / cot_r - dlam0) / TAU;
                    if kf_s.is_finite()
                        && kf_e.is_finite()
                        && kf_s.abs() <= MAX_SHEET_K
                        && kf_e.abs() <= MAX_SHEET_K
                    {
                        let (mut k_cur, k_lim, k_step) = if kf_e >= kf_s {
                            (
                                (f_floor(kf_s) as i64).saturating_sub(1),
                                (f_ceil(kf_e) as i64).saturating_add(1),
                                1i64,
                            )
                        } else {
                            (
                                (f_ceil(kf_s) as i64).saturating_add(1),
                                (f_floor(kf_e) as i64).saturating_sub(1),
                                -1i64,
                            )
                        };

                        loop {
                            if collector.is_within_full() {
                                break;
                            }
                            let kf = k_cur as f64;
                            let dlam_k = (dlam0 + TWO_PI_LO * kf) + TWO_PI_HI * kf;
                            let psi_k = psi_r + cot_r * dlam_k;
                            if psi_k >= psi_lo_lim - 1e-12
                                && psi_k <= psi_hi_lim + 1e-12
                                && let Some((lat_k, yk, xk)) =
                                    psi_to_geodetic(psi_k, ell, c_phi_chi)
                            {
                                let u_lat = ell.rq * mu_rad_from_lat(lat_k, ell);
                                let u_hit = if is_anti {
                                    two_m_q - u_lat
                                } else {
                                    two_m_q + u_lat
                                };
                                let s_g = dir_sign * (u_hit - u0);
                                if s_g >= s_win_lo && s_g <= s_win_hi {
                                    let s_r = compute_s_rhumb_well_conditioned(
                                        y_r, x_r, c2_r, xy_r, s_r_unit, c_r_unit, yk, xk, dlam_k,
                                        ell,
                                    );
                                    collector.try_record(
                                        line_g, lat_r, lon_r, azi_r, s_g, s_r, true, ell, geod_ell,
                                    );
                                }
                            }
                            if k_cur == k_lim {
                                break;
                            }
                            k_cur = k_cur.saturating_add(k_step);
                        }
                    }

                    // 3. If sub-arc ends at a pole, record the pole hit last
                    if pole_at_end && !collector.is_within_full() {
                        let u_p = if ulat_e > 0.0 { quarter_m } else { -quarter_m };
                        let u_hit_p = if is_anti {
                            two_m_q - u_p
                        } else {
                            two_m_q + u_p
                        };
                        let s_g_p = dir_sign * (u_hit_p - u0);
                        if s_g_p >= s_win_lo && s_g_p <= s_win_hi {
                            let s_r_p = (u_p - u_r) / c_r_unit;
                            collector.try_record(
                                line_g, lat_r, lon_r, azi_r, s_g_p, s_r_p, false, ell, geod_ell,
                            );
                        }
                    }
                }
            }

            if is_full_arc {
                let hits_after = match *collector {
                    CollectMode::Within { len, .. } => len,
                    _ => 0,
                };
                if hits_after == hits_before {
                    empty_full_arcs += 1;
                    if empty_full_arcs >= 2 {
                        break;
                    }
                } else {
                    empty_full_arcs = 0;
                }
            }
            if m == m_end {
                break;
            }
            m = m.saturating_add(m_step);
        }
        return;
    }

    let branches = [(lon_fwd, false), (lon_anti, true)];
    for (lon_m, is_anti) in branches {
        let dlam0 = ang_diff(lon_r, lon_m) * DEG2RAD;

        let mut ks = [0i64; 24];
        let mut nk = 0usize;

        if collector.is_segment() {
            for k in -1..=1 {
                push_unique_i64(&mut ks, &mut nk, k);
            }
        } else {
            for k in -4..=4 {
                push_unique_i64(&mut ks, &mut nk, k);
            }
            if let Some(psi_a) = psi_anchor_opt {
                let kg_f = ((psi_a - psi_r) / cot_r - dlam0) / TAU;
                if let Some(kg) = to_sheet_i64(kg_f) {
                    for dk in -4..=4 {
                        push_unique_i64(&mut ks, &mut nk, kg.saturating_add(dk));
                    }
                }
            }
        }

        for &k in &ks[..nk] {
            let kf = k as f64;
            let dlam_k = (dlam0 + TWO_PI_LO * kf) + TWO_PI_HI * kf;
            let psi_k = psi_r + cot_r * dlam_k;
            let Some((lat_k, yk, xk)) = psi_to_geodetic(psi_k, ell, c_phi_chi) else {
                if psi_k.is_finite() {
                    let is_n = psi_k > 0.0;
                    if (is_n && !tried_n_pole) || (!is_n && !tried_s_pole) {
                        if is_n {
                            tried_n_pole = true;
                        } else {
                            tried_s_pole = true;
                        }
                        let u_p = if is_n { quarter_m } else { -quarter_m };
                        let s_r = (u_p - u_r) / c_r_unit;
                        record_meridian_sg_candidates(
                            line_g, u0, dir_sign, u_p, quarter_m, lat_r, lon_r, azi_r, s_r, false,
                            ell, geod_ell, collector,
                        );
                    }
                }
                continue;
            };
            let s_r = compute_s_rhumb_well_conditioned(
                y_r, x_r, c2_r, xy_r, s_r_unit, c_r_unit, yk, xk, dlam_k, ell,
            );
            let u_lat = ell.rq * mu_rad_from_lat(lat_k, ell);
            let u_base = if is_anti {
                2.0 * quarter_m - u_lat
            } else {
                u_lat
            };
            record_meridian_sg_candidates(
                line_g, u0, dir_sign, u_base, quarter_m, lat_r, lon_r, azi_r, s_r, true, ell,
                geod_ell, collector,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// General Case: Non-Equatorial, Non-Meridian Geodesic (`Clairaut + Mercator`)
// ---------------------------------------------------------------------------

#[inline]
fn push_unique_i64(buf: &mut [i64], len: &mut usize, val: i64) {
    for &x in &buf[..*len] {
        if x == val {
            return;
        }
    }
    if *len < buf.len() {
        buf[*len] = val;
        *len += 1;
    }
}

/// Precomputed rhumb + geodesic Mercator problem context for fast `F_k` / `F_0'` evaluation.
struct MercatorCtx<'a> {
    line_g: &'a GeodLineState,
    ell: &'a EllipsoidParams,
    geod_ell: &'a GeodesicEllipsoid,
    lam_g0: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    lam_r0: f64,
    s_r: f64,
    c_r: f64,
    y_r: f64,
    x_r: f64,
    c2_r: f64,
    xy_r: f64,
    psi_r: f64,
    /// Optional unwrapped rhumb longitude bounds `[lam_r_min, lam_r_max]`.
    /// Either endpoint may be `-inf` / `+inf` when only one side reaches a pole.
    seg_lam_bounds: Option<(f64, f64)>,
    /// Optional finite reachable reduced-latitude sine interval `[sbet_lo, sbet_hi]`
    /// for bounded `s_rhumb_max` queries.
    rhumb_sbet_bounds: Option<(f64, f64)>,
}

impl<'a> MercatorCtx<'a> {
    /// Evaluate exact closed-form, cancellation-free `psi(phi2) - psi_r` from `GeodEval`.
    #[inline]
    fn psi_diff(&self, ev: &GeodEval) -> f64 {
        if (ev.y_phi2 - self.y_r).abs() < 0.5 && (ev.x_phi2 - self.x_r).abs() < 0.5 {
            let phi12 = f_atan2(
                ev.y_phi2 * self.x_r - ev.x_phi2 * self.y_r,
                ev.x_phi2 * self.x_r + ev.y_phi2 * self.y_r,
            );
            psi_diff_exact_from_sc(self.y_r, self.x_r, ev.y_phi2, ev.x_phi2, phi12, self.ell)
        } else {
            ev.psi2 - self.psi_r
        }
    }

    /// Evaluate exact `F_k(sig12)` and exact derivative `F_0'(sig12)` along with `GeodEval`.
    ///
    /// Uses compensated 106-bit `sheet_shift_hilo` subtracted *after* forming `F_0` so the
    /// low-order word `s_lo` is never absorbed when `|k| >> 1`.
    #[inline]
    fn eval_fk(&self, sig12: f64, k: i64) -> (f64, f64, GeodEval) {
        let ev = eval_geod_unwrapped(self.line_g, self.lam_g0, sig12, self.ell);
        let kf = k as f64;
        let f_val = if self.c_r == 0.0 {
            -self.s_r * self.psi_diff(&ev)
        } else {
            let f0 = if self.s_r == 0.0 {
                self.c_r * (ev.lam_g - self.lam_r0)
            } else {
                self.c_r * (ev.lam_g - self.lam_r0) - self.s_r * self.psi_diff(&ev)
            };
            if k == 0 {
                f0
            } else {
                let (s_hi, s_lo) = sheet_shift_hilo(self.c_r, kf);
                (f0 - s_hi) - s_lo
            }
        };
        let ds_dsig_over_a = self.line_g.f1 * f_sqrt(1.0 + self.line_g.k2 * ev.ssig2 * ev.ssig2);
        let f_prime = (ds_dsig_over_a / (ev.cbet2 * ev.cbet2))
            * (self.line_g.salp0 * self.c_r - self.line_g.calp0 * self.s_r * ev.csig2);
        (f_val, f_prime, ev)
    }

    /// Convert solved root `(sig12, ev, k)` to `(s_geod, s_rhumb)` and record in `collector`.
    fn record_root(
        &self,
        sig12: f64,
        ev: &GeodEval,
        k: i64,
        allow_polish: bool,
        collector: &mut CollectMode,
    ) {
        let s_g = s_geod_from_sig12(self.line_g, sig12, ev.ssig2, ev.csig2);
        if self.c_r == 0.0 {
            // Exact parallel rhumb: compute shortest or segment-wrapped s_r along parallel
            let (_, lon_g) = self.line_g.position_latlon_scalar(s_g);
            if !lon_g.is_finite() {
                return;
            }
            let r_par = parallel_radius_sc(self.y_r, self.x_r, self.ell);
            let dlon = ang_diff(self.lon_r, lon_g) * DEG2RAD;
            let s_r0 = self.s_r * r_par * dlon;
            if collector.is_segment() {
                let circ = TAU * r_par;
                for shift in [0.0, circ, -circ] {
                    collector.try_record(
                        self.line_g,
                        self.lat_r,
                        self.lon_r,
                        self.azi_r,
                        s_g,
                        s_r0 + shift,
                        allow_polish,
                        self.ell,
                        self.geod_ell,
                    );
                }
            } else {
                collector.try_record(
                    self.line_g,
                    self.lat_r,
                    self.lon_r,
                    self.azi_r,
                    s_g,
                    s_r0,
                    allow_polish,
                    self.ell,
                    self.geod_ell,
                );
            }
            return;
        }

        let kf = k as f64;
        // Combine small O(1) longitude residual with TWO_PI_LO * kf BEFORE subtracting TWO_PI_HI * kf
        let dlam = ((ev.lam_g - self.lam_r0) - TWO_PI_LO * kf) - TWO_PI_HI * kf;
        let s_r = compute_s_rhumb_well_conditioned(
            self.y_r, self.x_r, self.c2_r, self.xy_r, self.s_r, self.c_r, ev.y_phi2, ev.x_phi2,
            dlam, self.ell,
        );
        collector.try_record(
            self.line_g,
            self.lat_r,
            self.lon_r,
            self.azi_r,
            s_g,
            s_r,
            allow_polish,
            self.ell,
            self.geod_ell,
        );
    }

    /// Safeguarded Newton–bisection solver for `F_k(sig12) = 0` on a monotone bracket `[lo, hi]`.
    fn solve_bracket(
        &self,
        mut lo: f64,
        mut hi: f64,
        mut f_lo: f64,
        f_hi: f64,
        k: i64,
    ) -> (f64, GeodEval) {
        if f_lo == 0.0 {
            let (_, _, ev) = self.eval_fk(lo, k);
            return (lo, ev);
        }
        if f_hi == 0.0 {
            let (_, _, ev) = self.eval_fk(hi, k);
            return (hi, ev);
        }

        // Secant warm-start clamped strictly inside bracket
        let span = hi - lo;
        let mut sig = if (f_hi - f_lo).abs() > 0.0 {
            let frac = (-f_lo / (f_hi - f_lo)).clamp(0.05, 0.95);
            lo + frac * span
        } else {
            0.5 * (lo + hi)
        };

        for iter in 0..64 {
            let (fv, fp, ev) = self.eval_fk(sig, k);
            if fv == 0.0 {
                return (sig, ev);
            }
            if (fv > 0.0) == (f_lo > 0.0) {
                lo = sig;
                f_lo = fv;
            } else {
                hi = sig;
            }
            let tol = 1e-15 * (1.0 + sig.abs());
            if hi - lo <= tol {
                let mid = 0.5 * (lo + hi);
                let (_, _, ev_mid) = self.eval_fk(mid, k);
                return (mid, ev_mid);
            }
            if fp != 0.0 && fp.is_finite() {
                let step = fv / fp;
                if step.abs() <= tol {
                    let s_fin = (sig - step).clamp(lo, hi);
                    let (_, _, ev_fin) = self.eval_fk(s_fin, k);
                    return (s_fin, ev_fin);
                }
                let cand = sig - step;
                if iter % 8 != 7 && cand > lo && cand < hi {
                    sig = cand;
                    continue;
                }
            }
            sig = 0.5 * (lo + hi);
        }
        let mid = 0.5 * (lo + hi);
        let (_, _, ev_mid) = self.eval_fk(mid, k);
        (mid, ev_mid)
    }

    /// Check if `F_k` has a root or tangent grazing on monotone subinterval `[lo, hi]` for sheet `k`.
    #[allow(clippy::too_many_arguments)]
    fn check_sheet_on_subinterval(
        &self,
        lo: f64,
        hi: f64,
        f0_lo: f64,
        f0_hi: f64,
        ev_lo: &GeodEval,
        ev_hi: &GeodEval,
        k: i64,
        collector: &mut CollectMode,
    ) {
        let (f_lo, f_hi) = if k == 0 || self.c_r == 0.0 {
            (f0_lo, f0_hi)
        } else {
            let (s_hi, s_lo) = sheet_shift_hilo(self.c_r, k as f64);
            ((f0_lo - s_hi) - s_lo, (f0_hi - s_hi) - s_lo)
        };

        if (f_lo <= 0.0 && f_hi >= 0.0) || (f_lo >= 0.0 && f_hi <= 0.0) {
            let (sig_star, ev_star) = self.solve_bracket(lo, hi, f_lo, f_hi, k);
            self.record_root(sig_star, &ev_star, k, true, collector);
            return;
        }

        // Tangent grazing safeguard at endpoints (which include all Clairaut critical points).
        // Backward-error tolerance `TANGENT_SNAP_TOL_M` (20 nanometers).
        let err_lo_m = f_lo.abs() * (self.ell.a * ev_lo.cbet2);
        if err_lo_m <= TANGENT_SNAP_TOL_M {
            self.record_root(lo, ev_lo, k, false, collector);
        }
        let err_hi_m = f_hi.abs() * (self.ell.a * ev_hi.cbet2);
        if err_hi_m <= TANGENT_SNAP_TOL_M {
            self.record_root(hi, ev_hi, k, false, collector);
        }
    }

    /// Collect optimal candidate sheet integers `k` for a tight unbounded spiral on `[lo, hi]`.
    fn collect_spiral_sheets(
        &self,
        lo: f64,
        hi: f64,
        f0_lo: f64,
        f0_hi: f64,
        step: f64,
        sig1: f64,
    ) -> ([i64; 64], usize) {
        let mut ks = [0i64; 64];
        let mut nk = 0usize;

        // 1. Roots of phi(sig) == lat_r (exact c_r cancellation -> O(1) sheet k even for c_r -> 0!)
        let (sbet_r, _) = if self.ell.is_sphere {
            (self.y_r, self.x_r)
        } else {
            norm2(self.line_g.f1 * self.y_r, self.x_r)
        };
        let ratio = sbet_r / self.line_g.calp0;
        if ratio.abs() <= 1.0 {
            let a_sig = f_asin(ratio);
            let m_lo = f_floor((sig1 + lo) / TAU) as i64 - 1;
            let m_hi = f_ceil((sig1 + hi) / TAU) as i64 + 1;
            for m in m_lo..=m_hi {
                let base = TAU * (m as f64);
                for sig2_lat in [base + a_sig, base + PI - a_sig] {
                    let s12 = sig2_lat - sig1;
                    if s12 >= lo - 1e-9 && s12 <= hi + 1e-9 {
                        let ev = eval_geod_unwrapped(
                            self.line_g,
                            self.lam_g0,
                            s12.clamp(lo, hi),
                            self.ell,
                        );
                        if let Some(kc) = to_sheet_i64((ev.lam_g - self.lam_r0) / TAU) {
                            for d in -4..=4 {
                                push_unique_i64(&mut ks, &mut nk, kc.saturating_add(d));
                            }
                        }
                    }
                }
            }
        }

        // 2. Geodesic vertices (sig2 = +-pi/2 + 2*pi*m) where spiral first reaches geodesic band
        let mv_lo = f_floor((sig1 + lo - FRAC_PI_2) / PI) as i64 - 1;
        let mv_hi = f_ceil((sig1 + hi - FRAC_PI_2) / PI) as i64 + 1;
        for m in mv_lo..=mv_hi {
            let s12 = FRAC_PI_2 + PI * (m as f64) - sig1;
            if s12 >= lo && s12 <= hi {
                let (fv, _, _) = self.eval_fk(s12, 0);
                if let Some(kv) = to_sheet_i64(fv / step) {
                    for d in -4..=4 {
                        push_unique_i64(&mut ks, &mut nk, kv.saturating_add(d));
                    }
                }
            }
        }

        // 3. Geodesic start (sig12 == 0) if inside [lo, hi]
        if lo <= 0.0 && 0.0 <= hi {
            let (f_zero, _, _) = self.eval_fk(0.0, 0);
            if let Some(k0) = to_sheet_i64(f_zero / step) {
                for d in -4..=4 {
                    push_unique_i64(&mut ks, &mut nk, k0.saturating_add(d));
                }
            }
        }

        // 4. Endpoints lo and hi (which also include interior Clairaut critical points!)
        for fv in [f0_lo, f0_hi] {
            if let Some(ke) = to_sheet_i64(fv / step) {
                for d in -2..=2 {
                    push_unique_i64(&mut ks, &mut nk, ke.saturating_add(d));
                }
            }
        }

        (ks, nk)
    }

    /// Build sorted, deduplicated Clairaut partition knots on `[sig_lo, sig_hi]`.
    fn build_clairaut_knots(&self, sig_lo: f64, sig_hi: f64, sig1: f64) -> ([f64; 20], usize) {
        let mut knots = [0.0f64; 20];
        let mut n_knots = 0usize;
        knots[n_knots] = sig_lo;
        n_knots += 1;

        if let Some(theta_c) =
            clairaut_critical_angle(self.line_g.salp0, self.line_g.calp0, self.s_r, self.c_r)
        {
            let m_lo = f_floor((sig1 + sig_lo) / TAU) as i64 - 1;
            let m_hi = f_ceil((sig1 + sig_hi) / TAU) as i64 + 1;
            for m in m_lo..=m_hi {
                let base = TAU * (m as f64);
                for sig2_c in [base + theta_c, base - theta_c] {
                    let s12 = sig2_c - sig1;
                    if s12 > sig_lo + 1e-13 && s12 < sig_hi - 1e-13 && n_knots < knots.len() - 1 {
                        knots[n_knots] = s12;
                        n_knots += 1;
                    }
                }
            }
        }
        knots[n_knots] = sig_hi;
        n_knots += 1;

        // Insertion sort knots and deduplicate nearly-identical critical points (theta_c ~ 0, pi)
        for i in 1..n_knots {
            let key = knots[i];
            let mut j = i;
            while j > 0 && knots[j - 1] > key {
                knots[j] = knots[j - 1];
                j -= 1;
            }
            knots[j] = key;
        }
        let mut unique_len = 1usize;
        for i in 1..n_knots {
            if knots[i] - knots[unique_len - 1] > 1e-13 {
                knots[unique_len] = knots[i];
                unique_len += 1;
            }
        }
        knots[unique_len - 1] = sig_hi;
        (knots, unique_len)
    }

    /// Solve all roots across `[sig_lo, sig_hi]` via exact Clairaut critical-point partitioning.
    fn solve_interval(&self, sig_lo: f64, sig_hi: f64, collector: &mut CollectMode) {
        let sig1 = f_atan2(self.line_g.ssig1, self.line_g.csig1);
        let (knots, unique_len) = self.build_clairaut_knots(sig_lo, sig_hi, sig1);

        // Evaluate F_0 once at each knot and process every strictly monotone subinterval
        let (mut f0_prev, _, mut ev_prev) = self.eval_fk(knots[0], 0);
        let step = TAU * self.c_r;

        for idx in 0..(unique_len - 1) {
            let lo = knots[idx];
            let hi = knots[idx + 1];
            let (f0_curr, _, ev_curr) = self.eval_fk(hi, 0);

            if self.c_r == 0.0 {
                // Parallel rhumb: F_k is independent of k
                self.check_sheet_on_subinterval(
                    lo, hi, f0_prev, f0_curr, &ev_prev, &ev_curr, 0, collector,
                );
            } else if let Some((lam_r_min, lam_r_max)) = self.seg_lam_bounds {
                // Finite rhumb segment: exact O(1) longitude-sheet window (no division by c_r!)
                let lam_g_min = ev_prev.lam_g.min(ev_curr.lam_g);
                let lam_g_max = ev_prev.lam_g.max(ev_curr.lam_g);
                let k_lo = (f_floor((lam_g_min - lam_r_max) / TAU) as i64) - 1;
                let k_hi = (f_ceil((lam_g_max - lam_r_min) / TAU) as i64) + 1;
                for k in k_lo..=k_hi {
                    self.check_sheet_on_subinterval(
                        lo, hi, f0_prev, f0_curr, &ev_prev, &ev_curr, k, collector,
                    );
                }
            } else {
                // Unbounded rhumb line
                let span = (f0_curr - f0_prev).abs() / step.abs();
                if span <= 24.0 {
                    let ka = f0_prev / step;
                    let kb = f0_curr / step;
                    let k_min_f = ka.min(kb);
                    let k_max_f = ka.max(kb);
                    if k_min_f.is_finite()
                        && k_max_f.is_finite()
                        && k_min_f.abs().max(k_max_f.abs()) <= MAX_SHEET_K
                    {
                        let k_lo = (f_floor(k_min_f) as i64) - 1;
                        let k_hi = (f_ceil(k_max_f) as i64) + 1;
                        for k in k_lo..=k_hi {
                            self.check_sheet_on_subinterval(
                                lo, hi, f0_prev, f0_curr, &ev_prev, &ev_curr, k, collector,
                            );
                        }
                    }
                } else {
                    // Tightly wound near-parallel spiral: O(1) provably optimal sheet set
                    let (ks, nk) = self.collect_spiral_sheets(lo, hi, f0_prev, f0_curr, step, sig1);
                    for &k in &ks[..nk] {
                        self.check_sheet_on_subinterval(
                            lo, hi, f0_prev, f0_curr, &ev_prev, &ev_curr, k, collector,
                        );
                    }
                }
            }

            f0_prev = f0_curr;
            ev_prev = ev_curr;
        }
    }

    #[inline]
    fn root_sg_for_sheet(&self, lo: f64, hi: f64, f0_lo: f64, f0_hi: f64, k: i64) -> Option<f64> {
        let (f_lo, f_hi) = if k == 0 || self.c_r == 0.0 {
            (f0_lo, f0_hi)
        } else {
            let (s_hi, s_lo) = sheet_shift_hilo(self.c_r, k as f64);
            ((f0_lo - s_hi) - s_lo, (f0_hi - s_hi) - s_lo)
        };
        if (f_lo <= 0.0 && f_hi >= 0.0) || (f_lo >= 0.0 && f_hi <= 0.0) {
            let (sig_star, ev_star) = self.solve_bracket(lo, hi, f_lo, f_hi, k);
            Some(s_geod_from_sig12(
                self.line_g,
                sig_star,
                ev_star.ssig2,
                ev_star.csig2,
            ))
        } else {
            None
        }
    }

    /// Find the first intersection (smallest `s_geod >= s_geod_min`) on `[sig_lo, sig_hi]` in
    /// strictly `O(1)` time per subinterval (even for ultra-tight spirals with millions of wraps).
    fn solve_interval_next(
        &self,
        sig_lo: f64,
        sig_hi: f64,
        sig_min_bound: f64,
        collector: &mut CollectMode,
    ) {
        let sig1 = f_atan2(self.line_g.ssig1, self.line_g.csig1);
        let (knots, unique_len) = self.build_clairaut_knots(sig_lo, sig_hi, sig1);
        let (mut f0_prev, _, mut ev_prev) = self.eval_fk(knots[0], 0);
        let step = TAU * self.c_r;
        let sg_min_tol = match *collector {
            CollectMode::Next { s_geod_min, .. } => s_geod_min - NEXT_BOUND_TOL_M,
            _ => -f64::INFINITY,
        };

        for idx in 0..(unique_len - 1) {
            let lo = knots[idx];
            let hi = knots[idx + 1];
            let (f0_curr, _, ev_curr) = self.eval_fk(hi, 0);

            // Early exit once we already have a hit strictly before `lo`
            if let Some(best_sg) = collector.best_sg_finite() {
                let sg_lo = s_geod_from_sig12(self.line_g, lo, ev_prev.ssig2, ev_prev.csig2);
                if best_sg + 1e-3 < sg_lo {
                    break;
                }
            }

            if hi < sig_min_bound - 1e-12 {
                f0_prev = f0_curr;
                ev_prev = ev_curr;
                continue;
            }

            if self.c_r == 0.0 {
                self.check_sheet_on_subinterval(
                    lo, hi, f0_prev, f0_curr, &ev_prev, &ev_curr, 0, collector,
                );
            } else {
                let ka_eff = if lo < sig_min_bound && sig_min_bound < hi {
                    let (f0_start, _, _) = self.eval_fk(sig_min_bound, 0);
                    f0_start / step
                } else {
                    f0_prev / step
                };
                let kb = f0_curr / step;
                let increasing = (f0_curr - f0_prev) * step >= 0.0;
                let sg_hi = s_geod_from_sig12(self.line_g, hi, ev_curr.ssig2, ev_curr.csig2);

                if ka_eff.is_finite() && kb.is_finite() && ka_eff.abs() <= MAX_SHEET_K {
                    let mut ks = [0i64; 10];
                    let mut nk = 0usize;
                    let k0 = if increasing {
                        let k0_i = f_ceil(ka_eff) as i64;
                        for dk in -1..=2 {
                            let kv = k0_i.saturating_add(dk);
                            if kv.abs() <= MAX_SHEET_K_I64 {
                                push_unique_i64(&mut ks, &mut nk, kv);
                            }
                        }
                        k0_i
                    } else {
                        let k0_i = f_floor(ka_eff) as i64;
                        for dk in [1, 0, -1, -2] {
                            let kv = k0_i.saturating_add(dk);
                            if kv.abs() <= MAX_SHEET_K_I64 {
                                push_unique_i64(&mut ks, &mut nk, kv);
                            }
                        }
                        k0_i
                    };
                    for &k in &ks[..nk] {
                        self.check_sheet_on_subinterval(
                            lo, hi, f0_prev, f0_curr, &ev_prev, &ev_curr, k, collector,
                        );
                    }

                    // Safety fallback if extreme s_geod_min / polar ULP drift pushed k0+-2 below
                    // s_geod_min: O(log |dk|) integer bisection guarantees the exact first sheet.
                    let no_hit_on_sub = collector
                        .best_sg_finite()
                        .is_none_or(|best_sg| best_sg > sg_hi - 1e-3);
                    if no_hit_on_sub && sg_hi >= sg_min_tol {
                        if increasing {
                            let mut k_a = k0
                                .saturating_add(2)
                                .clamp(-MAX_SHEET_K_I64, MAX_SHEET_K_I64);
                            let mut k_b = (f_floor(kb.min(MAX_SHEET_K)) as i64)
                                .clamp(-MAX_SHEET_K_I64, MAX_SHEET_K_I64);
                            if k_a < k_b
                                && let Some(sg_a) =
                                    self.root_sg_for_sheet(lo, hi, f0_prev, f0_curr, k_a)
                                && sg_a < sg_min_tol
                            {
                                while k_a + 1 < k_b {
                                    let km = k_a + (k_b - k_a) / 2;
                                    match self.root_sg_for_sheet(lo, hi, f0_prev, f0_curr, km) {
                                        Some(sg_m) if sg_m < sg_min_tol => k_a = km,
                                        _ => k_b = km,
                                    }
                                }
                                for dk in -1..=1 {
                                    let kv = k_b.saturating_add(dk);
                                    if kv.abs() <= MAX_SHEET_K_I64 {
                                        self.check_sheet_on_subinterval(
                                            lo, hi, f0_prev, f0_curr, &ev_prev, &ev_curr, kv,
                                            collector,
                                        );
                                    }
                                }
                            }
                        } else {
                            let mut k_b = k0
                                .saturating_sub(2)
                                .clamp(-MAX_SHEET_K_I64, MAX_SHEET_K_I64);
                            let mut k_a = (f_ceil(kb.max(-MAX_SHEET_K)) as i64)
                                .clamp(-MAX_SHEET_K_I64, MAX_SHEET_K_I64);
                            if k_a < k_b
                                && let Some(sg_b) =
                                    self.root_sg_for_sheet(lo, hi, f0_prev, f0_curr, k_b)
                                && sg_b < sg_min_tol
                            {
                                while k_a + 1 < k_b {
                                    let km = k_a + (k_b - k_a) / 2;
                                    match self.root_sg_for_sheet(lo, hi, f0_prev, f0_curr, km) {
                                        Some(sg_m) if sg_m < sg_min_tol => k_b = km,
                                        _ => k_a = km,
                                    }
                                }
                                for dk in [1, 0, -1] {
                                    let kv = k_a.saturating_add(dk);
                                    if kv.abs() <= MAX_SHEET_K_I64 {
                                        self.check_sheet_on_subinterval(
                                            lo, hi, f0_prev, f0_curr, &ev_prev, &ev_curr, kv,
                                            collector,
                                        );
                                    }
                                }
                            }
                        }
                    }

                    // Only inspect hi boundary sheet for exact critical-knot tangency when no
                    // strictly earlier interior crossing was found on [lo, hi].
                    let still_no_hit = collector
                        .best_sg_finite()
                        .is_none_or(|best_sg| best_sg > sg_hi - 1e-3);
                    if still_no_hit && kb.abs() <= MAX_SHEET_K {
                        let khi = f_rint(kb) as i64;
                        if !ks[..nk].contains(&khi) {
                            self.check_sheet_on_subinterval(
                                lo, hi, f0_prev, f0_curr, &ev_prev, &ev_curr, khi, collector,
                            );
                        }
                    }
                }
            }

            f0_prev = f0_curr;
            ev_prev = ev_curr;
        }
    }

    /// Enumerate all intersections on `[sig_lo, sig_hi]` in strict ascending `sigma_12` (`s_geod`)
    /// order, stopping early once the `Within` output buffer is full.
    fn solve_interval_within(
        &self,
        sig_lo: f64,
        sig_hi: f64,
        sig_min_exact: f64,
        sig_max_exact: f64,
        collector: &mut CollectMode,
    ) {
        let sig1 = f_atan2(self.line_g.ssig1, self.line_g.csig1);
        let (knots, unique_len) = self.build_clairaut_knots(sig_lo, sig_hi, sig1);
        let (mut f0_prev, _, mut ev_prev) = self.eval_fk(knots[0], 0);
        let step = TAU * self.c_r;

        for idx in 0..(unique_len - 1) {
            if collector.is_within_full() {
                break;
            }
            let lo = knots[idx];
            let hi = knots[idx + 1];
            let (f0_curr, _, ev_curr) = self.eval_fk(hi, 0);

            if hi < sig_min_exact - 1e-12 || lo > sig_max_exact + 1e-12 {
                f0_prev = f0_curr;
                ev_prev = ev_curr;
                continue;
            }

            if self.c_r == 0.0 {
                self.check_sheet_on_subinterval(
                    lo, hi, f0_prev, f0_curr, &ev_prev, &ev_curr, 0, collector,
                );
            } else {
                let (sig_a, f0_a, ev_a) = if lo < sig_min_exact && sig_min_exact < hi {
                    let (f0_s, _, ev_s) = self.eval_fk(sig_min_exact, 0);
                    (sig_min_exact, f0_s, ev_s)
                } else {
                    (lo, f0_prev, ev_prev)
                };
                let (sig_b, f0_b, ev_b) = if lo < sig_max_exact && sig_max_exact < hi {
                    let (f0_e, _, ev_e) = self.eval_fk(sig_max_exact, 0);
                    (sig_max_exact, f0_e, ev_e)
                } else {
                    (hi, f0_curr, ev_curr)
                };

                // O(1) latitude-band skip when the geodesic subinterval [sig_a, sig_b] never
                // enters the rhumb's finite reachable latitude interval [mu_r - dmu, mu_r + dmu].
                if let Some((sbet_r_lo, sbet_r_hi)) = self.rhumb_sbet_bounds {
                    let sbet_a = self.line_g.calp0 * ev_a.ssig2;
                    let sbet_b = self.line_g.calp0 * ev_b.ssig2;
                    let mut sbet_g_lo = sbet_a.min(sbet_b);
                    let mut sbet_g_hi = sbet_a.max(sbet_b);
                    let m_n = f_ceil((sig1 + sig_a - FRAC_PI_2) / TAU);
                    if FRAC_PI_2 + m_n * TAU < sig1 + sig_b {
                        sbet_g_hi = self.line_g.calp0;
                    }
                    let m_s = f_ceil((sig1 + sig_a + FRAC_PI_2) / TAU);
                    if -FRAC_PI_2 + m_s * TAU < sig1 + sig_b {
                        sbet_g_lo = -self.line_g.calp0;
                    }
                    if sbet_g_hi < sbet_r_lo || sbet_g_lo > sbet_r_hi {
                        f0_prev = f0_curr;
                        ev_prev = ev_curr;
                        continue;
                    }
                }

                let ka_eff = f0_a / step;
                let kb_eff = f0_b / step;
                let increasing = (f0_curr - f0_prev) * step >= 0.0;
                if ka_eff.is_finite() && kb_eff.is_finite() {
                    let k_min_f = ka_eff.min(kb_eff);
                    let k_max_f = ka_eff.max(kb_eff);
                    if k_min_f <= MAX_SHEET_K && k_max_f >= -MAX_SHEET_K {
                        let mut k_lo =
                            ((f_floor(k_min_f.max(-MAX_SHEET_K)) as i64) - 1).max(-MAX_SHEET_K_I64);
                        let mut k_hi =
                            ((f_ceil(k_max_f.min(MAX_SHEET_K)) as i64) + 1).min(MAX_SHEET_K_I64);
                        if let Some((lam_r_min, lam_r_max)) = self.seg_lam_bounds {
                            let lam_g_min = ev_a.lam_g.min(ev_b.lam_g);
                            let lam_g_max = ev_a.lam_g.max(ev_b.lam_g);
                            if lam_r_max.is_finite() {
                                let kf_lo = (lam_g_min - lam_r_max) / TAU;
                                if kf_lo > MAX_SHEET_K {
                                    k_lo = MAX_SHEET_K_I64 + 1;
                                } else if kf_lo >= -MAX_SHEET_K {
                                    let k_seg_lo = (f_floor(kf_lo) as i64).saturating_sub(1);
                                    k_lo = k_lo.max(k_seg_lo);
                                }
                            }
                            if lam_r_min.is_finite() {
                                let kf_hi = (lam_g_max - lam_r_min) / TAU;
                                if kf_hi < -MAX_SHEET_K {
                                    k_hi = -MAX_SHEET_K_I64 - 1;
                                } else if kf_hi <= MAX_SHEET_K {
                                    let k_seg_hi = (f_ceil(kf_hi) as i64).saturating_add(1);
                                    k_hi = k_hi.min(k_seg_hi);
                                }
                            }
                        }
                        if k_lo <= k_hi {
                            if increasing {
                                // Ascending K -> ascending sigma
                                for k in k_lo..=k_hi {
                                    if collector.is_within_full() {
                                        break;
                                    }
                                    self.check_sheet_on_subinterval(
                                        lo, hi, f0_prev, f0_curr, &ev_prev, &ev_curr, k, collector,
                                    );
                                }
                            } else {
                                // Descending K -> ascending sigma walks k downward
                                for k in (k_lo..=k_hi).rev() {
                                    if collector.is_within_full() {
                                        break;
                                    }
                                    self.check_sheet_on_subinterval(
                                        lo, hi, f0_prev, f0_curr, &ev_prev, &ev_curr, k, collector,
                                    );
                                }
                            }
                        }
                    }
                }
            }

            f0_prev = f0_curr;
            ev_prev = ev_curr;
        }
    }
}

/// Compute exact minimum rhumb arc length `s_r_min` from `(y_r, x_r)` to the geodesic's closed
/// latitude band `[-phi_max, +phi_max]`.
///
/// Returns `None` when the rhumb line is an exact parallel (`c_r == 0`) strictly outside the
/// geodesic's latitude band (`> 1e-6 m` clearance), proving the two curves are disjoint.
#[inline]
fn geod_band_s_r_min(
    line_g: &GeodLineState,
    y_r: f64,
    x_r: f64,
    c_r: f64,
    ell: &EllipsoidParams,
) -> Option<f64> {
    let (y_max, x_max) = if line_g.is_sphere {
        (line_g.calp0, line_g.salp0.abs())
    } else {
        norm2(line_g.calp0, line_g.f1 * line_g.salp0.abs())
    };
    let y_r_abs = y_r.abs();
    if y_r_abs <= y_max {
        return Some(0.0);
    }
    let c2_max = (x_max - y_max) * (x_max + y_max);
    let xy_max = x_max * y_max;
    let (_, mu_gap, _) = diff_mu_psi_from_sc(y_max, x_max, c2_max, xy_max, y_r_abs, x_r, ell);
    let m_gap = (ell.rq * mu_gap).abs();
    if c_r == 0.0 {
        if m_gap > 1e-6 {
            return None; // Strictly disjoint parallel outside geodesic band
        }
        return Some(0.0);
    }
    // Subtract a 1 m conservative cushion so binary64 rounding never under-searches S_cap
    Some((m_gap / c_r.abs() - 1.0).max(0.0))
}

/// Convert rectifying latitude `mu` in `[-pi/2, pi/2]` to reduced latitude sine `sin(beta)`.
#[inline]
fn mu_to_sbet(mu: f64, ell: &EllipsoidParams, geod_ell: &GeodesicEllipsoid) -> f64 {
    if mu >= FRAC_PI_2 - 1e-12 {
        return 1.0;
    }
    if mu <= -FRAC_PI_2 + 1e-12 {
        return -1.0;
    }
    let ym = f_sin(mu);
    let xm = f_cos(mu).max(0.0);
    if ell.is_sphere {
        return ym;
    }
    let c2 = (xm - ym) * (xm + ym);
    let xy = xm * ym;
    let (yp, xp) = convert_aux_cs(&ell.c_phi_mu, ym, xm, c2, xy);
    norm2(geod_ell.f1 * yp, xp).0
}

type RhumbRangeBounds = (Option<(f64, f64)>, Option<(f64, f64)>);

/// Compute optional unwrapped rhumb longitude bounds (preserving the finite opposite-side bound
/// when only one pole is reached) and finite reachable reduced-latitude sine bounds
/// `[sbet_lo, sbet_hi]` for `|s_rhumb| <= s_rhumb_max`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn rhumb_range_lam_bounds(
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    lam_r0: f64,
    s_r: f64,
    c_r: f64,
    psi_r: f64,
    s_rhumb_max: Option<f64>,
    ell: &EllipsoidParams,
    geod_ell: &GeodesicEllipsoid,
) -> RhumbRangeBounds {
    let Some(sr_max) = s_rhumb_max else {
        return (None, None);
    };
    if !sr_max.is_finite() || sr_max < 0.0 {
        return (None, None);
    }
    let sr_eff = sr_max + 2.0 * SEG_TOL_M;
    let mu_r = mu_rad_from_lat(lat_r, ell);
    let dmu = (sr_eff * c_r.abs()) / ell.rq;
    let mu_lo = (mu_r - dmu).max(-FRAC_PI_2);
    let mu_hi = (mu_r + dmu).min(FRAC_PI_2);
    let sbet_lo = (mu_to_sbet(mu_lo, ell, geod_ell) - 1e-9).max(-1.0);
    let sbet_hi = (mu_to_sbet(mu_hi, ell, geod_ell) + 1e-9).min(1.0);
    let sbet_bounds = Some((sbet_lo, sbet_hi));

    if s_r == 0.0 {
        return (Some((lam_r0 - 1e-6, lam_r0 + 1e-6)), sbet_bounds);
    }
    if c_r == 0.0 {
        return (None, sbet_bounds);
    }

    let tan_r = s_r / c_r;
    let end_lam = |s_signed: f64, inf_sign: f64| -> f64 {
        let mu_end = mu_r + (s_signed * c_r) / ell.rq;
        if mu_end >= FRAC_PI_2 - 1e-11 || mu_end <= -FRAC_PI_2 + 1e-11 {
            return inf_sign * f64::INFINITY;
        }
        let (lat_e, _) = rhumb_direct_ellipsoid_scalar(lat_r, lon_r, azi_r, s_signed, ell);
        if !(lat_e.is_finite() && lat_e.abs() < 90.0) {
            return inf_sign * f64::INFINITY;
        }
        let (ye, xe) = sincosd_lat(lat_e);
        let psi_e = psi_exact_from_sc(ye, xe, ell);
        if !psi_e.is_finite() {
            return inf_sign * f64::INFINITY;
        }
        let lam_e = lam_r0 + (psi_e - psi_r) * tan_r;
        if lam_e.is_finite() {
            lam_e
        } else {
            inf_sign * f64::INFINITY
        }
    };

    let s_dir = if s_r > 0.0 { 1.0 } else { -1.0 };
    let lam_p = end_lam(sr_eff, s_dir);
    let lam_m = end_lam(-sr_eff, -s_dir);
    let raw_lo = lam_p.min(lam_m);
    let raw_hi = lam_p.max(lam_m);
    let lam_lo = if raw_lo.is_finite() {
        raw_lo - 1e-6
    } else {
        f64::NEG_INFINITY
    };
    let lam_hi = if raw_hi.is_finite() {
        raw_hi + 1e-6
    } else {
        f64::INFINITY
    };
    let lam_bounds = if lam_lo.is_finite() || lam_hi.is_finite() {
        Some((lam_lo, lam_hi))
    } else {
        None
    };
    (lam_bounds, sbet_bounds)
}

// ---------------------------------------------------------------------------
// Core Dispatch Helpers (Unbounded, Next, Within, Finite Segment)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn solve_unbounded_core(
    lat_g: f64,
    lon_g: f64,
    azi_g: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    ell: &EllipsoidParams,
    geod_ell: &GeodesicEllipsoid,
    c_phi_chi: &[f64; 6],
) -> (f64, f64, f64, f64) {
    if !(ell_is_valid(ell)
        && lat_g.abs() <= 90.0
        && lon_g.is_finite()
        && azi_g.is_finite()
        && lat_r.abs() <= 90.0
        && lon_r.is_finite()
        && azi_r.is_finite())
    {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }

    let line_g = GeodLineState::new_ellipsoid(lat_g, lon_g, azi_g, geod_ell);
    if !line_g.valid {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }

    let (s_r, c_r) = sincosd(azi_r);
    let mut collector = CollectMode::unbounded();

    // Special case 1: equatorial geodesic
    if line_g.calp0 <= SPECIAL_GEOD_TOL {
        solve_equatorial_geodesic(
            &line_g,
            lat_r,
            lon_r,
            azi_r,
            s_r,
            c_r,
            ell,
            geod_ell,
            &mut collector,
        );
        return collector.finish_unbounded();
    }

    // Special case 2: meridian geodesic (including polar starts)
    if line_g.salp0.abs() <= SPECIAL_GEOD_TOL {
        solve_meridian_geodesic(
            &line_g,
            lat_r,
            lon_r,
            azi_r,
            s_r,
            c_r,
            ell,
            geod_ell,
            c_phi_chi,
            &mut collector,
        );
        return collector.finish_unbounded();
    }

    // Oblique/parallel rhumb starting at a pole cannot leave the pole, and a non-meridian
    // geodesic never passes through either pole.
    if lat_r.abs() == 90.0 && s_r != 0.0 {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }

    // Exact coincident start point fast path (general non-collinear geodesic)
    if lat_g == lat_r && ang_diff(lon_g, lon_r) == 0.0 {
        return (canon_zero(lat_g), wrap_lon180(lon_g), 0.0, 0.0);
    }

    let (y_r, x_r) = sincosd_lat(lat_r);
    let Some(s_r_min) = geod_band_s_r_min(&line_g, y_r, x_r, c_r, ell) else {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    };

    let c2_r = (x_r - y_r) * (x_r + y_r);
    let xy_r = x_r * y_r;
    let psi_r = psi_exact_from_sc(y_r, x_r, ell);
    let lam_g0 = wrap_lon180(lon_g) * DEG2RAD;
    let lam_r0 = wrap_lon180(lon_r) * DEG2RAD;

    let ctx = MercatorCtx {
        line_g: &line_g,
        ell,
        geod_ell,
        lam_g0,
        lat_r,
        lon_r: wrap_lon180(lon_r),
        azi_r,
        lam_r0,
        s_r,
        c_r,
        y_r,
        x_r,
        c2_r,
        xy_r,
        psi_r,
        seg_lam_bounds: None,
        rhumb_sbet_bounds: None,
    };

    // Certified expanding-shell global search:
    // Start on [-PI, PI]; expand symmetrically until |s_g(boundary)| >= J_best - s_r_min.
    let mut searched_lo = -PI;
    let mut searched_hi = PI;
    ctx.solve_interval(searched_lo, searched_hi, &mut collector);

    const MAX_EXPANSIONS: usize = 16;
    for _ in 0..MAX_EXPANSIONS {
        let (need_lo, need_hi) = if let Some(j_best) = collector.best_cost_finite() {
            let cushion = 1.0_f64.max(1e-12 * j_best);
            let s_cap = (j_best - s_r_min).max(0.0) + cushion;
            let sig_pos = sig12_from_s_geod(&line_g, s_cap) + 1e-6;
            let sig_neg = sig12_from_s_geod(&line_g, -s_cap) - 1e-6;
            if sig_neg >= searched_lo && sig_pos <= searched_hi {
                break; // Certified global minimum over all sigma in R, k in Z
            }
            let next_lo = if sig_neg < searched_lo {
                sig_neg.max(searched_lo - PI)
            } else {
                searched_lo
            };
            let next_hi = if sig_pos > searched_hi {
                sig_pos.min(searched_hi + PI)
            } else {
                searched_hi
            };
            (next_lo, next_hi)
        } else {
            if c_r == 0.0 {
                // Parallel rhumb already tested over full 2*pi period
                break;
            }
            (searched_lo - PI, searched_hi + PI)
        };

        if need_lo < searched_lo {
            ctx.solve_interval(need_lo, searched_lo, &mut collector);
            searched_lo = need_lo;
        }
        if need_hi > searched_hi {
            ctx.solve_interval(searched_hi, need_hi, &mut collector);
            searched_hi = need_hi;
        }
    }

    collector.finish_unbounded()
}

#[allow(clippy::too_many_arguments)]
fn solve_next_core(
    lat_g: f64,
    lon_g: f64,
    azi_g: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    s_geod_min: f64,
    ell: &EllipsoidParams,
    geod_ell: &GeodesicEllipsoid,
    c_phi_chi: &[f64; 6],
) -> (f64, f64, f64, f64) {
    if !(ell_is_valid(ell)
        && lat_g.abs() <= 90.0
        && lon_g.is_finite()
        && azi_g.is_finite()
        && lat_r.abs() <= 90.0
        && lon_r.is_finite()
        && azi_r.is_finite()
        && s_geod_min.is_finite())
    {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }

    let line_g = GeodLineState::new_ellipsoid(lat_g, lon_g, azi_g, geod_ell);
    if !line_g.valid {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }

    let (s_r, c_r) = sincosd(azi_r);
    let mut collector = CollectMode::next(s_geod_min);

    if line_g.calp0 <= SPECIAL_GEOD_TOL {
        solve_equatorial_geodesic(
            &line_g,
            lat_r,
            lon_r,
            azi_r,
            s_r,
            c_r,
            ell,
            geod_ell,
            &mut collector,
        );
        return collector.finish_next();
    }

    if line_g.salp0.abs() <= SPECIAL_GEOD_TOL {
        solve_meridian_geodesic(
            &line_g,
            lat_r,
            lon_r,
            azi_r,
            s_r,
            c_r,
            ell,
            geod_ell,
            c_phi_chi,
            &mut collector,
        );
        return collector.finish_next();
    }

    if lat_r.abs() == 90.0 && s_r != 0.0 {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }

    let (y_r, x_r) = sincosd_lat(lat_r);
    if geod_band_s_r_min(&line_g, y_r, x_r, c_r, ell).is_none() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }

    let c2_r = (x_r - y_r) * (x_r + y_r);
    let xy_r = x_r * y_r;
    let psi_r = psi_exact_from_sc(y_r, x_r, ell);
    let lam_g0 = wrap_lon180(lon_g) * DEG2RAD;
    let lam_r0 = wrap_lon180(lon_r) * DEG2RAD;

    let ctx = MercatorCtx {
        line_g: &line_g,
        ell,
        geod_ell,
        lam_g0,
        lat_r,
        lon_r: wrap_lon180(lon_r),
        azi_r,
        lam_r0,
        s_r,
        c_r,
        y_r,
        x_r,
        c2_r,
        xy_r,
        psi_r,
        seg_lam_bounds: None,
        rhumb_sbet_bounds: None,
    };

    let sig_start = sig12_from_s_geod(&line_g, s_geod_min);
    let sig_min_bound = sig12_from_s_geod(&line_g, s_geod_min - NEXT_BOUND_TOL_M);
    let sig_pad = (10.0 * NEXT_BOUND_TOL_M / line_g.b).max(1e-11);
    let mut cur = sig_start - sig_pad;
    // Guaranteed crossing within 4*PI (and within 2*PI for parallel rhumb); 8 shells is generous.
    let max_shells = if c_r == 0.0 { 3 } else { 8 };
    for _ in 0..max_shells {
        let next_end = cur + PI;
        ctx.solve_interval_next(cur, next_end, sig_min_bound, &mut collector);
        if let Some(best_sg) = collector.best_sg_finite() {
            let ev_end = eval_geod_unwrapped(&line_g, lam_g0, next_end, ell);
            let sg_end = s_geod_from_sig12(&line_g, next_end, ev_end.ssig2, ev_end.csig2);
            if best_sg + 1e-3 < sg_end {
                break;
            }
        }
        cur = next_end;
    }

    collector.finish_next()
}

#[allow(clippy::too_many_arguments)]
fn solve_within_core(
    lat_g: f64,
    lon_g: f64,
    azi_g: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    s_geod_min: f64,
    s_geod_max: f64,
    s_rhumb_max: Option<f64>,
    ell: &EllipsoidParams,
    geod_ell: &GeodesicEllipsoid,
    c_phi_chi: &[f64; 6],
    out: &mut [GeodRhumbHit],
) -> usize {
    if out.is_empty()
        || !(ell_is_valid(ell)
            && lat_g.abs() <= 90.0
            && lon_g.is_finite()
            && azi_g.is_finite()
            && lat_r.abs() <= 90.0
            && lon_r.is_finite()
            && azi_r.is_finite()
            && s_geod_min.is_finite()
            && s_geod_max.is_finite()
            && s_geod_max >= s_geod_min)
    {
        return 0;
    }
    if let Some(sr_max) = s_rhumb_max
        && (!sr_max.is_finite() || sr_max < 0.0)
    {
        return 0;
    }

    let line_g = GeodLineState::new_ellipsoid(lat_g, lon_g, azi_g, geod_ell);
    if !line_g.valid {
        return 0;
    }

    let (s_r, c_r) = sincosd(azi_r);
    let mut collector = CollectMode::within(s_geod_min, s_geod_max, s_rhumb_max, out);

    if line_g.calp0 <= SPECIAL_GEOD_TOL {
        solve_equatorial_geodesic(
            &line_g,
            lat_r,
            lon_r,
            azi_r,
            s_r,
            c_r,
            ell,
            geod_ell,
            &mut collector,
        );
        return collector.finish_within();
    }

    if line_g.salp0.abs() <= SPECIAL_GEOD_TOL {
        solve_meridian_geodesic(
            &line_g,
            lat_r,
            lon_r,
            azi_r,
            s_r,
            c_r,
            ell,
            geod_ell,
            c_phi_chi,
            &mut collector,
        );
        return collector.finish_within();
    }

    if lat_r.abs() == 90.0 && s_r != 0.0 {
        return 0;
    }

    let (y_r, x_r) = sincosd_lat(lat_r);
    let Some(s_r_min) = geod_band_s_r_min(&line_g, y_r, x_r, c_r, ell) else {
        return 0;
    };
    if let Some(sr_max) = s_rhumb_max
        && s_r_min > sr_max + 2.0
    {
        return 0;
    }

    let c2_r = (x_r - y_r) * (x_r + y_r);
    let xy_r = x_r * y_r;
    let psi_r = psi_exact_from_sc(y_r, x_r, ell);
    let lon_r_w = wrap_lon180(lon_r);
    let lam_g0 = wrap_lon180(lon_g) * DEG2RAD;
    let lam_r0 = lon_r_w * DEG2RAD;
    let (seg_lam_bounds, rhumb_sbet_bounds) = rhumb_range_lam_bounds(
        lat_r,
        lon_r_w,
        azi_r,
        lam_r0,
        s_r,
        c_r,
        psi_r,
        s_rhumb_max,
        ell,
        geod_ell,
    );
    if let Some((sbet_r_lo, sbet_r_hi)) = rhumb_sbet_bounds
        && (line_g.calp0 < sbet_r_lo || -line_g.calp0 > sbet_r_hi)
    {
        return 0;
    }

    let ctx = MercatorCtx {
        line_g: &line_g,
        ell,
        geod_ell,
        lam_g0,
        lat_r,
        lon_r: lon_r_w,
        azi_r,
        lam_r0,
        s_r,
        c_r,
        y_r,
        x_r,
        c2_r,
        xy_r,
        psi_r,
        seg_lam_bounds,
        rhumb_sbet_bounds,
    };

    let sig_min_exact = sig12_from_s_geod(&line_g, s_geod_min - SEG_TOL_M);
    let sig_max_exact = sig12_from_s_geod(&line_g, s_geod_max + SEG_TOL_M);
    let sig_pad = (10.0 * SEG_TOL_M / line_g.b).max(1e-11);
    let sig_lo = sig_min_exact - sig_pad;
    let sig_hi = sig_max_exact + sig_pad;

    // Walk [sig_lo, sig_hi] left-to-right in TAU-wide chunks (stack-safe for any span).
    // MAX_CHUNKS caps traversal at 16_384 full geodesic revolutions (~6.56e11 m on Earth)
    // to bound worst-case latency on astronomical [s_geod_min, s_geod_max] windows.
    let mut cur = sig_lo;
    let mut chunks = 0usize;
    const MAX_CHUNKS: usize = 16_384;
    while cur < sig_hi && !collector.is_within_full() && chunks < MAX_CHUNKS {
        let next_end = (cur + TAU).min(sig_hi);
        ctx.solve_interval_within(cur, next_end, sig_min_exact, sig_max_exact, &mut collector);
        cur = next_end;
        chunks += 1;
    }

    collector.finish_within()
}

#[allow(clippy::too_many_arguments)]
fn solve_segment_core(
    lat_g1: f64,
    lon_g1: f64,
    lat_g2: f64,
    lon_g2: f64,
    lat_r1: f64,
    lon_r1: f64,
    lat_r2: f64,
    lon_r2: f64,
    ell: &EllipsoidParams,
    geod_ell: &GeodesicEllipsoid,
    c_phi_chi: &[f64; 6],
) -> SegmentIntersections {
    if !(ell_is_valid(ell)
        && lat_g1.abs() <= 90.0
        && lon_g1.is_finite()
        && lat_g2.abs() <= 90.0
        && lon_g2.is_finite()
        && lat_r1.abs() <= 90.0
        && lon_r1.is_finite()
        && lat_r2.abs() <= 90.0
        && lon_r2.is_finite())
    {
        return SegmentIntersections::EMPTY;
    }

    let (line_g, len_g) =
        GeodLineState::from_inverse_ellipsoid(lat_g1, lon_g1, lat_g2, lon_g2, geod_ell);
    if !line_g.valid || !len_g.is_finite() || len_g <= 0.0 {
        return SegmentIntersections::EMPTY;
    }

    let (azi_r, len_r) = rhumb_segment_inverse_exact(lat_r1, lon_r1, lat_r2, lon_r2, ell);
    if !len_r.is_finite() || len_r <= 0.0 || !azi_r.is_finite() {
        return SegmentIntersections::EMPTY;
    }

    // When a rhumb segment leaves a pole toward a non-polar endpoint, its unique meridian
    // longitude is `lon_r2` (not the undefined pole longitude `lon_r1`).
    let lon_r_anchor = if lat_r1.abs() == 90.0 && lat_r2.abs() < 90.0 {
        wrap_lon180(lon_r2)
    } else {
        wrap_lon180(lon_r1)
    };
    let (s_r, c_r) = sincosd(azi_r);
    let mut collector = CollectMode::segment(len_g, len_r);

    // Special case 1: equatorial geodesic
    if line_g.calp0 <= SPECIAL_GEOD_TOL {
        solve_equatorial_geodesic(
            &line_g,
            lat_r1,
            lon_r_anchor,
            azi_r,
            s_r,
            c_r,
            ell,
            geod_ell,
            &mut collector,
        );
        return collector.finish_segment();
    }

    // Special case 2: meridian geodesic (including polar starts)
    if line_g.salp0.abs() <= SPECIAL_GEOD_TOL {
        solve_meridian_geodesic(
            &line_g,
            lat_r1,
            lon_r_anchor,
            azi_r,
            s_r,
            c_r,
            ell,
            geod_ell,
            c_phi_chi,
            &mut collector,
        );
        return collector.finish_segment();
    }

    let (y_r, x_r) = sincosd_lat(lat_r1);
    let c2_r = (x_r - y_r) * (x_r + y_r);
    let xy_r = x_r * y_r;
    let psi_r = psi_exact_from_sc(y_r, x_r, ell);
    let lam_g0 = wrap_lon180(lon_g1) * DEG2RAD;
    let lam_r0 = lon_r_anchor * DEG2RAD;

    // Exact unwrapped longitude bounds of the shortest rhumb segment
    let dlam_r_seg = if s_r == 0.0 {
        0.0
    } else {
        ang_diff(lon_r_anchor, lon_r2) * DEG2RAD
    };
    let lam_r_end = lam_r0 + dlam_r_seg;
    let seg_lam_bounds = Some((lam_r0.min(lam_r_end), lam_r0.max(lam_r_end)));

    let sig12_max = sig12_from_s_geod(&line_g, len_g);
    let sig_pad = (10.0 * SEG_TOL_M / line_g.b).max(1e-6);

    let ctx = MercatorCtx {
        line_g: &line_g,
        ell,
        geod_ell,
        lam_g0,
        lat_r: lat_r1,
        lon_r: lon_r_anchor,
        azi_r,
        lam_r0,
        s_r,
        c_r,
        y_r,
        x_r,
        c2_r,
        xy_r,
        psi_r,
        seg_lam_bounds,
        rhumb_sbet_bounds: None,
    };

    // Exact coincident start point recorded first so 0.0 m residual wins ties cleanly
    if lat_g1 == lat_r1 && ang_diff(lon_g1, lon_r_anchor) == 0.0 {
        collector.try_record(
            &line_g,
            lat_r1,
            lon_r_anchor,
            azi_r,
            0.0,
            0.0,
            false,
            ell,
            geod_ell,
        );
    }
    ctx.solve_interval(-sig_pad, sig12_max + sig_pad, &mut collector);
    collector.finish_segment()
}

// ---------------------------------------------------------------------------
// Public Scalar & Batch APIs (WGS84 & Arbitrary Ellipsoid)
// ---------------------------------------------------------------------------

/// Solve unbounded WGS84 geodesic–rhumb line intersection.
///
/// Finds the primary intersection minimizing `|s_geod| + |s_rhumb|` between the geodesic
/// starting at `(lat_g, lon_g)` with forward azimuth `azi_g` and the rhumb line starting at
/// `(lat_r, lon_r)` with constant azimuth `azi_r`.
///
/// Returns `(lat, lon, s_geod, s_rhumb)` with `lat` in `[-90, 90]`, `lon` in `[-180, 180)`,
/// signed arc lengths in meters, and canonical `+0.0`. Returns `(NaN, NaN, NaN, NaN)` when
/// disjoint, collinear (equatorial or same-meridian), or domain-invalid.
///
/// # Example
///
/// ```
/// use dromic_core::geometry::geodesic_rhumb_intersect_scalar;
///
/// let (lat, lon, s_g, s_r) =
///     geodesic_rhumb_intersect_scalar(35.0, -70.0, 45.0, 45.0, -60.0, 135.0);
/// assert!(lat.is_finite() && lon.is_finite() && s_g > 0.0 && s_r > 0.0);
/// ```
#[inline]
pub fn geodesic_rhumb_intersect_scalar(
    lat_g: f64,
    lon_g: f64,
    azi_g: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
) -> (f64, f64, f64, f64) {
    solve_unbounded_core(
        lat_g,
        lon_g,
        azi_g,
        lat_r,
        lon_r,
        azi_r,
        &EllipsoidParams::WGS84,
        &WGS84_GEOD,
        &C_PHI_CHI,
    )
}

/// Solve unbounded geodesic–rhumb line intersection on an arbitrary [`EllipsoidParams`].
///
/// Supports oblate (`f > 0`), spherical (`f == 0`), and prolate (`f < 0`) bodies with
/// `|f| <= 0.01`. Returns `(lat, lon, s_geod, s_rhumb)` or `(NaN, NaN, NaN, NaN)`.
#[inline]
pub fn geodesic_rhumb_intersect_ellipsoid_scalar(
    lat_g: f64,
    lon_g: f64,
    azi_g: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    ell: &EllipsoidParams,
) -> (f64, f64, f64, f64) {
    if !ell_is_valid(ell) {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let geod_ell = GeodesicEllipsoid::from_ellipsoid_params(ell);
    let c_phi_chi = c_phi_chi_for(ell);
    solve_unbounded_core(
        lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, ell, &geod_ell, &c_phi_chi,
    )
}

/// Batch unbounded WGS84 geodesic–rhumb line intersection (`0-ULP` `scalar == batch == 1T == MT`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_intersect_batch(
    lat_g: &[f64],
    lon_g: &[f64],
    azi_g: &[f64],
    lat_r: &[f64],
    lon_r: &[f64],
    azi_r: &[f64],
    out_lat: &mut [f64],
    out_lon: &mut [f64],
    out_s_geod: &mut [f64],
    out_s_rhumb: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat_g
        .len()
        .min(lon_g.len())
        .min(azi_g.len())
        .min(lat_r.len())
        .min(lon_r.len())
        .min(azi_r.len())
        .min(out_lat.len())
        .min(out_lon.len())
        .min(out_s_geod.len())
        .min(out_s_rhumb.len());
    if n == 0 {
        return;
    }

    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = (n / (4 * nt.max(1))).clamp(16, 512).div_ceil(8) * 8;
            out_lat[..n]
                .par_chunks_mut(tile)
                .zip(out_lon[..n].par_chunks_mut(tile))
                .zip(out_s_geod[..n].par_chunks_mut(tile))
                .zip(out_s_rhumb[..n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (((la_blk, lo_blk), sg_blk), sr_blk))| {
                    let base = c * tile;
                    for j in 0..la_blk.len() {
                        let i = base + j;
                        let (la, lo, sg, sr) = geodesic_rhumb_intersect_scalar(
                            lat_g[i], lon_g[i], azi_g[i], lat_r[i], lon_r[i], azi_r[i],
                        );
                        la_blk[j] = la;
                        lo_blk[j] = lo;
                        sg_blk[j] = sg;
                        sr_blk[j] = sr;
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..n {
            let (la, lo, sg, sr) = geodesic_rhumb_intersect_scalar(
                lat_g[i], lon_g[i], azi_g[i], lat_r[i], lon_r[i], azi_r[i],
            );
            out_lat[i] = la;
            out_lon[i] = lo;
            out_s_geod[i] = sg;
            out_s_rhumb[i] = sr;
        }
    });
}

/// Batch unbounded geodesic–rhumb line intersection on an arbitrary [`EllipsoidParams`]
/// (`0-ULP` `scalar == batch == 1T == MT`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_intersect_ellipsoid_batch(
    lat_g: &[f64],
    lon_g: &[f64],
    azi_g: &[f64],
    lat_r: &[f64],
    lon_r: &[f64],
    azi_r: &[f64],
    ell: &EllipsoidParams,
    out_lat: &mut [f64],
    out_lon: &mut [f64],
    out_s_geod: &mut [f64],
    out_s_rhumb: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat_g
        .len()
        .min(lon_g.len())
        .min(azi_g.len())
        .min(lat_r.len())
        .min(lon_r.len())
        .min(azi_r.len())
        .min(out_lat.len())
        .min(out_lon.len())
        .min(out_s_geod.len())
        .min(out_s_rhumb.len());
    if n == 0 {
        return;
    }
    if !ell_is_valid(ell) {
        out_lat[..n].fill(f64::NAN);
        out_lon[..n].fill(f64::NAN);
        out_s_geod[..n].fill(f64::NAN);
        out_s_rhumb[..n].fill(f64::NAN);
        return;
    }

    let geod_ell = GeodesicEllipsoid::from_ellipsoid_params(ell);
    let c_phi_chi = c_phi_chi_for(ell);

    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = (n / (4 * nt.max(1))).clamp(16, 512).div_ceil(8) * 8;
            out_lat[..n]
                .par_chunks_mut(tile)
                .zip(out_lon[..n].par_chunks_mut(tile))
                .zip(out_s_geod[..n].par_chunks_mut(tile))
                .zip(out_s_rhumb[..n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (((la_blk, lo_blk), sg_blk), sr_blk))| {
                    let base = c * tile;
                    for j in 0..la_blk.len() {
                        let i = base + j;
                        let (la, lo, sg, sr) = solve_unbounded_core(
                            lat_g[i], lon_g[i], azi_g[i], lat_r[i], lon_r[i], azi_r[i], ell,
                            &geod_ell, &c_phi_chi,
                        );
                        la_blk[j] = la;
                        lo_blk[j] = lo;
                        sg_blk[j] = sg;
                        sr_blk[j] = sr;
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..n {
            let (la, lo, sg, sr) = solve_unbounded_core(
                lat_g[i], lon_g[i], azi_g[i], lat_r[i], lon_r[i], azi_r[i], ell, &geod_ell,
                &c_phi_chi,
            );
            out_lat[i] = la;
            out_lon[i] = lo;
            out_s_geod[i] = sg;
            out_s_rhumb[i] = sr;
        }
    });
}

/// Find all intersections (`0`, `1`, `2`, or `3`+) between a finite WGS84 geodesic segment
/// `(lat_g1, lon_g1) -> (lat_g2, lon_g2)` and a finite WGS84 rhumb segment
/// `(lat_r1, lon_r1) -> (lat_r2, lon_r2)`.
///
/// Hits are returned sorted by ascending `s_geod` in a stack-allocated [`SegmentIntersections`].
///
/// # Example
///
/// ```
/// use dromic_core::geometry::geodesic_rhumb_segment_intersections_scalar;
///
/// // Arched northern geodesic crossing a constant-latitude parallel twice:
/// let hits = geodesic_rhumb_segment_intersections_scalar(
///     45.0, -60.0, 45.0, 60.0, 52.0, -60.0, 52.0, 60.0,
/// );
/// assert_eq!(hits.len(), 2);
/// assert!(hits.as_slice()[0].s_geod < hits.as_slice()[1].s_geod);
/// ```
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_segment_intersections_scalar(
    lat_g1: f64,
    lon_g1: f64,
    lat_g2: f64,
    lon_g2: f64,
    lat_r1: f64,
    lon_r1: f64,
    lat_r2: f64,
    lon_r2: f64,
) -> SegmentIntersections {
    solve_segment_core(
        lat_g1,
        lon_g1,
        lat_g2,
        lon_g2,
        lat_r1,
        lon_r1,
        lat_r2,
        lon_r2,
        &EllipsoidParams::WGS84,
        &WGS84_GEOD,
        &C_PHI_CHI,
    )
}

/// Find all intersections between a finite geodesic segment and a finite rhumb segment on
/// an arbitrary [`EllipsoidParams`], sorted by ascending `s_geod`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_segment_intersections_ellipsoid_scalar(
    lat_g1: f64,
    lon_g1: f64,
    lat_g2: f64,
    lon_g2: f64,
    lat_r1: f64,
    lon_r1: f64,
    lat_r2: f64,
    lon_r2: f64,
    ell: &EllipsoidParams,
) -> SegmentIntersections {
    if !ell_is_valid(ell) {
        return SegmentIntersections::EMPTY;
    }
    let geod_ell = GeodesicEllipsoid::from_ellipsoid_params(ell);
    let c_phi_chi = c_phi_chi_for(ell);
    solve_segment_core(
        lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2, ell, &geod_ell, &c_phi_chi,
    )
}

/// Find the first intersection (smallest `s_geod`) between a finite WGS84 geodesic segment
/// and a finite WGS84 rhumb segment.
///
/// Returns `(lat, lon, s_geod, s_rhumb)` or `(NaN, NaN, NaN, NaN)` when disjoint, collinear,
/// degenerate, or domain-invalid.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_segment_intersect_scalar(
    lat_g1: f64,
    lon_g1: f64,
    lat_g2: f64,
    lon_g2: f64,
    lat_r1: f64,
    lon_r1: f64,
    lat_r2: f64,
    lon_r2: f64,
) -> (f64, f64, f64, f64) {
    match geodesic_rhumb_segment_intersections_scalar(
        lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2,
    )
    .first()
    {
        Some(h) => h.to_tuple(),
        None => (f64::NAN, f64::NAN, f64::NAN, f64::NAN),
    }
}

/// Find the first intersection (smallest `s_geod`) between a finite geodesic segment and a
/// finite rhumb segment on an arbitrary [`EllipsoidParams`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_segment_intersect_ellipsoid_scalar(
    lat_g1: f64,
    lon_g1: f64,
    lat_g2: f64,
    lon_g2: f64,
    lat_r1: f64,
    lon_r1: f64,
    lat_r2: f64,
    lon_r2: f64,
    ell: &EllipsoidParams,
) -> (f64, f64, f64, f64) {
    match geodesic_rhumb_segment_intersections_ellipsoid_scalar(
        lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2, ell,
    )
    .first()
    {
        Some(h) => h.to_tuple(),
        None => (f64::NAN, f64::NAN, f64::NAN, f64::NAN),
    }
}

/// Batch finite WGS84 geodesic–rhumb segment intersection returning the first hit
/// (smallest `s_geod`) per pair (`0-ULP` `scalar == batch == 1T == MT`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_segment_intersect_batch(
    lat_g1: &[f64],
    lon_g1: &[f64],
    lat_g2: &[f64],
    lon_g2: &[f64],
    lat_r1: &[f64],
    lon_r1: &[f64],
    lat_r2: &[f64],
    lon_r2: &[f64],
    out_lat: &mut [f64],
    out_lon: &mut [f64],
    out_s_geod: &mut [f64],
    out_s_rhumb: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat_g1
        .len()
        .min(lon_g1.len())
        .min(lat_g2.len())
        .min(lon_g2.len())
        .min(lat_r1.len())
        .min(lon_r1.len())
        .min(lat_r2.len())
        .min(lon_r2.len())
        .min(out_lat.len())
        .min(out_lon.len())
        .min(out_s_geod.len())
        .min(out_s_rhumb.len());
    if n == 0 {
        return;
    }

    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = (n / (4 * nt.max(1))).clamp(16, 512).div_ceil(8) * 8;
            out_lat[..n]
                .par_chunks_mut(tile)
                .zip(out_lon[..n].par_chunks_mut(tile))
                .zip(out_s_geod[..n].par_chunks_mut(tile))
                .zip(out_s_rhumb[..n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (((la_blk, lo_blk), sg_blk), sr_blk))| {
                    let base = c * tile;
                    for j in 0..la_blk.len() {
                        let i = base + j;
                        let (la, lo, sg, sr) = geodesic_rhumb_segment_intersect_scalar(
                            lat_g1[i], lon_g1[i], lat_g2[i], lon_g2[i], lat_r1[i], lon_r1[i],
                            lat_r2[i], lon_r2[i],
                        );
                        la_blk[j] = la;
                        lo_blk[j] = lo;
                        sg_blk[j] = sg;
                        sr_blk[j] = sr;
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..n {
            let (la, lo, sg, sr) = geodesic_rhumb_segment_intersect_scalar(
                lat_g1[i], lon_g1[i], lat_g2[i], lon_g2[i], lat_r1[i], lon_r1[i], lat_r2[i],
                lon_r2[i],
            );
            out_lat[i] = la;
            out_lon[i] = lo;
            out_s_geod[i] = sg;
            out_s_rhumb[i] = sr;
        }
    });
}

/// Batch finite geodesic–rhumb segment intersection on an arbitrary [`EllipsoidParams`]
/// returning the first hit (smallest `s_geod`) per pair (`0-ULP` `scalar == batch == 1T == MT`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_segment_intersect_ellipsoid_batch(
    lat_g1: &[f64],
    lon_g1: &[f64],
    lat_g2: &[f64],
    lon_g2: &[f64],
    lat_r1: &[f64],
    lon_r1: &[f64],
    lat_r2: &[f64],
    lon_r2: &[f64],
    ell: &EllipsoidParams,
    out_lat: &mut [f64],
    out_lon: &mut [f64],
    out_s_geod: &mut [f64],
    out_s_rhumb: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat_g1
        .len()
        .min(lon_g1.len())
        .min(lat_g2.len())
        .min(lon_g2.len())
        .min(lat_r1.len())
        .min(lon_r1.len())
        .min(lat_r2.len())
        .min(lon_r2.len())
        .min(out_lat.len())
        .min(out_lon.len())
        .min(out_s_geod.len())
        .min(out_s_rhumb.len());
    if n == 0 {
        return;
    }
    if !ell_is_valid(ell) {
        out_lat[..n].fill(f64::NAN);
        out_lon[..n].fill(f64::NAN);
        out_s_geod[..n].fill(f64::NAN);
        out_s_rhumb[..n].fill(f64::NAN);
        return;
    }

    let geod_ell = GeodesicEllipsoid::from_ellipsoid_params(ell);
    let c_phi_chi = c_phi_chi_for(ell);

    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = (n / (4 * nt.max(1))).clamp(16, 512).div_ceil(8) * 8;
            out_lat[..n]
                .par_chunks_mut(tile)
                .zip(out_lon[..n].par_chunks_mut(tile))
                .zip(out_s_geod[..n].par_chunks_mut(tile))
                .zip(out_s_rhumb[..n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (((la_blk, lo_blk), sg_blk), sr_blk))| {
                    let base = c * tile;
                    for j in 0..la_blk.len() {
                        let i = base + j;
                        let (la, lo, sg, sr) = match solve_segment_core(
                            lat_g1[i], lon_g1[i], lat_g2[i], lon_g2[i], lat_r1[i], lon_r1[i],
                            lat_r2[i], lon_r2[i], ell, &geod_ell, &c_phi_chi,
                        )
                        .first()
                        {
                            Some(h) => h.to_tuple(),
                            None => (f64::NAN, f64::NAN, f64::NAN, f64::NAN),
                        };
                        la_blk[j] = la;
                        lo_blk[j] = lo;
                        sg_blk[j] = sg;
                        sr_blk[j] = sr;
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..n {
            let (la, lo, sg, sr) = match solve_segment_core(
                lat_g1[i], lon_g1[i], lat_g2[i], lon_g2[i], lat_r1[i], lon_r1[i], lat_r2[i],
                lon_r2[i], ell, &geod_ell, &c_phi_chi,
            )
            .first()
            {
                Some(h) => h.to_tuple(),
                None => (f64::NAN, f64::NAN, f64::NAN, f64::NAN),
            };
            out_lat[i] = la;
            out_lon[i] = lo;
            out_s_geod[i] = sg;
            out_s_rhumb[i] = sr;
        }
    });
}

/// Find the first WGS84 intersection forward along an unbounded geodesic (`s_geod >= s_geod_min`).
///
/// Steps strictly forward from `s_geod_min` (meters) along the geodesic starting at
/// `(lat_g, lon_g)` with forward azimuth `azi_g` to the first crossing with the unbounded
/// rhumb line through `(lat_r, lon_r)` with constant azimuth `azi_r`. Runs in `O(1)` time per
/// Clairaut subinterval even for tightly wound near-parallel spirals.
///
/// Returns `(lat, lon, s_geod, s_rhumb)` or `(NaN, NaN, NaN, NaN)` when disjoint (e.g. a
/// parallel rhumb outside the geodesic latitude band), collinear, starting at a pole
/// accumulation point, or domain-invalid.
///
/// # Example
///
/// ```
/// use dromic_core::geometry::geodesic_rhumb_intersect_next_scalar;
///
/// let (lat1, lon1, sg1, _sr1) =
///     geodesic_rhumb_intersect_next_scalar(0.0, 0.0, 45.0, 0.0, 2.0, 315.0, 0.0);
/// assert!(lat1 > 0.0 && sg1 > 0.0);
/// let (_lat2, _lon2, sg2, _sr2) =
///     geodesic_rhumb_intersect_next_scalar(0.0, 0.0, 45.0, 0.0, 2.0, 315.0, sg1 + 1.0);
/// assert!(sg2 > sg1 + 1.0);
/// ```
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_intersect_next_scalar(
    lat_g: f64,
    lon_g: f64,
    azi_g: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    s_geod_min: f64,
) -> (f64, f64, f64, f64) {
    solve_next_core(
        lat_g,
        lon_g,
        azi_g,
        lat_r,
        lon_r,
        azi_r,
        s_geod_min,
        &EllipsoidParams::WGS84,
        &WGS84_GEOD,
        &C_PHI_CHI,
    )
}

/// Find the first forward intersection (`s_geod >= s_geod_min`) on an arbitrary
/// [`EllipsoidParams`] (`|f| <= 0.01`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_intersect_next_ellipsoid_scalar(
    lat_g: f64,
    lon_g: f64,
    azi_g: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    s_geod_min: f64,
    ell: &EllipsoidParams,
) -> (f64, f64, f64, f64) {
    if !ell_is_valid(ell) {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let geod_ell = GeodesicEllipsoid::from_ellipsoid_params(ell);
    let c_phi_chi = c_phi_chi_for(ell);
    solve_next_core(
        lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_min, ell, &geod_ell, &c_phi_chi,
    )
}

/// Batch forward WGS84 geodesic–rhumb intersection (`s_geod >= s_geod_min`, `0-ULP` `1T == MT`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_intersect_next_batch(
    lat_g: &[f64],
    lon_g: &[f64],
    azi_g: &[f64],
    lat_r: &[f64],
    lon_r: &[f64],
    azi_r: &[f64],
    s_geod_min: &[f64],
    out_lat: &mut [f64],
    out_lon: &mut [f64],
    out_s_geod: &mut [f64],
    out_s_rhumb: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat_g
        .len()
        .min(lon_g.len())
        .min(azi_g.len())
        .min(lat_r.len())
        .min(lon_r.len())
        .min(azi_r.len())
        .min(s_geod_min.len())
        .min(out_lat.len())
        .min(out_lon.len())
        .min(out_s_geod.len())
        .min(out_s_rhumb.len());
    if n == 0 {
        return;
    }

    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = (n / (4 * nt.max(1))).clamp(16, 512).div_ceil(8) * 8;
            out_lat[..n]
                .par_chunks_mut(tile)
                .zip(out_lon[..n].par_chunks_mut(tile))
                .zip(out_s_geod[..n].par_chunks_mut(tile))
                .zip(out_s_rhumb[..n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (((la_blk, lo_blk), sg_blk), sr_blk))| {
                    let base = c * tile;
                    for j in 0..la_blk.len() {
                        let i = base + j;
                        let (la, lo, sg, sr) = geodesic_rhumb_intersect_next_scalar(
                            lat_g[i],
                            lon_g[i],
                            azi_g[i],
                            lat_r[i],
                            lon_r[i],
                            azi_r[i],
                            s_geod_min[i],
                        );
                        la_blk[j] = la;
                        lo_blk[j] = lo;
                        sg_blk[j] = sg;
                        sr_blk[j] = sr;
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..n {
            let (la, lo, sg, sr) = geodesic_rhumb_intersect_next_scalar(
                lat_g[i],
                lon_g[i],
                azi_g[i],
                lat_r[i],
                lon_r[i],
                azi_r[i],
                s_geod_min[i],
            );
            out_lat[i] = la;
            out_lon[i] = lo;
            out_s_geod[i] = sg;
            out_s_rhumb[i] = sr;
        }
    });
}

/// Batch forward geodesic–rhumb intersection on an arbitrary [`EllipsoidParams`] (`0-ULP` `1T == MT`).
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_intersect_next_ellipsoid_batch(
    lat_g: &[f64],
    lon_g: &[f64],
    azi_g: &[f64],
    lat_r: &[f64],
    lon_r: &[f64],
    azi_r: &[f64],
    s_geod_min: &[f64],
    ell: &EllipsoidParams,
    out_lat: &mut [f64],
    out_lon: &mut [f64],
    out_s_geod: &mut [f64],
    out_s_rhumb: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat_g
        .len()
        .min(lon_g.len())
        .min(azi_g.len())
        .min(lat_r.len())
        .min(lon_r.len())
        .min(azi_r.len())
        .min(s_geod_min.len())
        .min(out_lat.len())
        .min(out_lon.len())
        .min(out_s_geod.len())
        .min(out_s_rhumb.len());
    if n == 0 {
        return;
    }
    if !ell_is_valid(ell) {
        out_lat[..n].fill(f64::NAN);
        out_lon[..n].fill(f64::NAN);
        out_s_geod[..n].fill(f64::NAN);
        out_s_rhumb[..n].fill(f64::NAN);
        return;
    }

    let geod_ell = GeodesicEllipsoid::from_ellipsoid_params(ell);
    let c_phi_chi = c_phi_chi_for(ell);

    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = (n / (4 * nt.max(1))).clamp(16, 512).div_ceil(8) * 8;
            out_lat[..n]
                .par_chunks_mut(tile)
                .zip(out_lon[..n].par_chunks_mut(tile))
                .zip(out_s_geod[..n].par_chunks_mut(tile))
                .zip(out_s_rhumb[..n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (((la_blk, lo_blk), sg_blk), sr_blk))| {
                    let base = c * tile;
                    for j in 0..la_blk.len() {
                        let i = base + j;
                        let (la, lo, sg, sr) = solve_next_core(
                            lat_g[i],
                            lon_g[i],
                            azi_g[i],
                            lat_r[i],
                            lon_r[i],
                            azi_r[i],
                            s_geod_min[i],
                            ell,
                            &geod_ell,
                            &c_phi_chi,
                        );
                        la_blk[j] = la;
                        lo_blk[j] = lo;
                        sg_blk[j] = sg;
                        sr_blk[j] = sr;
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..n {
            let (la, lo, sg, sr) = solve_next_core(
                lat_g[i],
                lon_g[i],
                azi_g[i],
                lat_r[i],
                lon_r[i],
                azi_r[i],
                s_geod_min[i],
                ell,
                &geod_ell,
                &c_phi_chi,
            );
            out_lat[i] = la;
            out_lon[i] = lo;
            out_s_geod[i] = sg;
            out_s_rhumb[i] = sr;
        }
    });
}

/// Enumerate all WGS84 geodesic–rhumb intersections with `s_geod in [s_geod_min, s_geod_max]`
/// (and optional `|s_rhumb| <= s_rhumb_max`) into caller-provided `out` slice (`#![no_std]`).
///
/// Writes up to `out.len()` deduplicated hits in ascending `s_geod` order and returns the
/// number of hits written.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_intersections_within_into(
    lat_g: f64,
    lon_g: f64,
    azi_g: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    s_geod_min: f64,
    s_geod_max: f64,
    s_rhumb_max: Option<f64>,
    out: &mut [GeodRhumbHit],
) -> usize {
    solve_within_core(
        lat_g,
        lon_g,
        azi_g,
        lat_r,
        lon_r,
        azi_r,
        s_geod_min,
        s_geod_max,
        s_rhumb_max,
        &EllipsoidParams::WGS84,
        &WGS84_GEOD,
        &C_PHI_CHI,
        out,
    )
}

/// Enumerate all geodesic–rhumb intersections within `[s_geod_min, s_geod_max]` on an arbitrary
/// [`EllipsoidParams`] into caller-provided `out` slice (`#![no_std]`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_intersections_within_ellipsoid_into(
    lat_g: f64,
    lon_g: f64,
    azi_g: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    s_geod_min: f64,
    s_geod_max: f64,
    s_rhumb_max: Option<f64>,
    ell: &EllipsoidParams,
    out: &mut [GeodRhumbHit],
) -> usize {
    if !ell_is_valid(ell) {
        return 0;
    }
    let geod_ell = GeodesicEllipsoid::from_ellipsoid_params(ell);
    let c_phi_chi = c_phi_chi_for(ell);
    solve_within_core(
        lat_g,
        lon_g,
        azi_g,
        lat_r,
        lon_r,
        azi_r,
        s_geod_min,
        s_geod_max,
        s_rhumb_max,
        ell,
        &geod_ell,
        &c_phi_chi,
        out,
    )
}

/// Enumerate up to `max_hits` WGS84 geodesic–rhumb intersections with
/// `s_geod in [s_geod_min, s_geod_max]` (and optional `|s_rhumb| <= s_rhumb_max`), sorted by
/// ascending `s_geod`.
///
/// # Example
///
/// ```
/// use dromic_core::geometry::geodesic_rhumb_intersections_within_scalar;
///
/// let hits = geodesic_rhumb_intersections_within_scalar(
///     0.0, 0.0, 45.0, 20.0, 0.0, 90.0, 0.0, 20_000_000.0, None, 16,
/// );
/// assert_eq!(hits.len(), 2);
/// assert!(hits[0].s_geod < hits[1].s_geod);
/// ```
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_intersections_within_scalar(
    lat_g: f64,
    lon_g: f64,
    azi_g: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    s_geod_min: f64,
    s_geod_max: f64,
    s_rhumb_max: Option<f64>,
    max_hits: usize,
) -> Vec<GeodRhumbHit> {
    if max_hits == 0 {
        return Vec::new();
    }
    let mut buf = vec![GeodRhumbHit::NAN; max_hits];
    let n = geodesic_rhumb_intersections_within_into(
        lat_g,
        lon_g,
        azi_g,
        lat_r,
        lon_r,
        azi_r,
        s_geod_min,
        s_geod_max,
        s_rhumb_max,
        &mut buf,
    );
    buf.truncate(n);
    buf
}

/// Enumerate up to `max_hits` geodesic–rhumb intersections within `[s_geod_min, s_geod_max]` on
/// an arbitrary [`EllipsoidParams`], sorted by ascending `s_geod`.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_intersections_within_ellipsoid_scalar(
    lat_g: f64,
    lon_g: f64,
    azi_g: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    s_geod_min: f64,
    s_geod_max: f64,
    s_rhumb_max: Option<f64>,
    max_hits: usize,
    ell: &EllipsoidParams,
) -> Vec<GeodRhumbHit> {
    if max_hits == 0 || !ell_is_valid(ell) {
        return Vec::new();
    }
    let mut buf = vec![GeodRhumbHit::NAN; max_hits];
    let n = geodesic_rhumb_intersections_within_ellipsoid_into(
        lat_g,
        lon_g,
        azi_g,
        lat_r,
        lon_r,
        azi_r,
        s_geod_min,
        s_geod_max,
        s_rhumb_max,
        ell,
        &mut buf,
    );
    buf.truncate(n);
    buf
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    #[cfg(not(any(feature = "std", feature = "alloc")))]
    use std::{vec, vec::Vec};

    use super::*;
    use crate::geodesic::scalar::{
        geodesic_direct_ellipsoid_scalar, geodesic_distance_ellipsoid_scalar,
    };
    use crate::rhumb::scalar::rhumb_direct_ellipsoid_scalar;

    #[allow(clippy::too_many_arguments)]
    fn within_hits_vec(
        lat_g: f64,
        lon_g: f64,
        azi_g: f64,
        lat_r: f64,
        lon_r: f64,
        azi_r: f64,
        s_geod_min: f64,
        s_geod_max: f64,
        s_rhumb_max: Option<f64>,
        max_hits: usize,
    ) -> Vec<GeodRhumbHit> {
        #[cfg(any(feature = "std", feature = "alloc"))]
        {
            geodesic_rhumb_intersections_within_scalar(
                lat_g,
                lon_g,
                azi_g,
                lat_r,
                lon_r,
                azi_r,
                s_geod_min,
                s_geod_max,
                s_rhumb_max,
                max_hits,
            )
        }
        #[cfg(not(any(feature = "std", feature = "alloc")))]
        {
            let mut buf = vec![GeodRhumbHit::NAN; max_hits];
            let n = geodesic_rhumb_intersections_within_into(
                lat_g,
                lon_g,
                azi_g,
                lat_r,
                lon_r,
                azi_r,
                s_geod_min,
                s_geod_max,
                s_rhumb_max,
                &mut buf,
            );
            buf.truncate(n);
            buf
        }
    }

    /// Independent surface-residual verification helper (checks direct geodesic vs direct rhumb).
    #[allow(clippy::too_many_arguments)]
    fn surface_residual(
        lat_g: f64,
        lon_g: f64,
        azi_g: f64,
        lat_r: f64,
        lon_r: f64,
        azi_r: f64,
        lat: f64,
        lon: f64,
        s_g: f64,
        s_r: f64,
        ell: &EllipsoidParams,
    ) -> f64 {
        let geod_ell = GeodesicEllipsoid::from_ellipsoid_params(ell);
        let (gla, glo, _) = geodesic_direct_ellipsoid_scalar(lat_g, lon_g, azi_g, s_g, &geod_ell);
        let (rla, rlo) = rhumb_direct_ellipsoid_scalar(lat_r, lon_r, azi_r, s_r, ell);
        let d_gr = geodesic_distance_ellipsoid_scalar(gla, glo, rla, rlo, &geod_ell);
        let d_gp = geodesic_distance_ellipsoid_scalar(gla, glo, lat, lon, &geod_ell);
        let d_rp = geodesic_distance_ellipsoid_scalar(rla, rlo, lat, lon, &geod_ell);
        d_gr.max(d_gp).max(d_rp)
    }

    /// Independent segment surface-residual verifier.
    #[allow(clippy::too_many_arguments)]
    fn segment_surface_residual(
        lat_g1: f64,
        lon_g1: f64,
        lat_g2: f64,
        lon_g2: f64,
        lat_r1: f64,
        lon_r1: f64,
        lat_r2: f64,
        lon_r2: f64,
        hit: GeodRhumbHit,
        ell: &EllipsoidParams,
    ) -> (f64, f64, f64) {
        let geod_ell = GeodesicEllipsoid::from_ellipsoid_params(ell);
        let (azi_g, _, len_g) =
            geodesic_inverse_ellipsoid_scalar(lat_g1, lon_g1, lat_g2, lon_g2, &geod_ell);
        let (azi_r, len_r) = rhumb_segment_inverse_exact(lat_r1, lon_r1, lat_r2, lon_r2, ell);
        let lon_r_anchor = if lat_r1.abs() == 90.0 && lat_r2.abs() < 90.0 {
            lon_r2
        } else {
            lon_r1
        };
        let res = surface_residual(
            lat_g1,
            lon_g1,
            azi_g,
            lat_r1,
            lon_r_anchor,
            azi_r,
            hit.lat,
            hit.lon,
            hit.s_geod,
            hit.s_rhumb,
            ell,
        );
        (res, len_g, len_r)
    }

    #[test]
    fn unbounded_standard_crossings_sub_nanometer() {
        let cases = [
            // Mid-latitude oblique crossing
            (35.0, -70.0, 45.0, 45.0, -60.0, 135.0),
            // Southern hemisphere crossing
            (-40.0, 120.0, 60.0, -30.0, 140.0, 210.0),
            // Antimeridian crossing
            (30.0, 175.0, 55.0, 40.0, -175.0, 220.0),
            // Meridional rhumb crossing oblique geodesic
            (10.0, -20.0, 65.0, 0.0, 10.0, 0.0),
            // Parallel rhumb crossing oblique geodesic
            (0.0, 0.0, 45.0, 30.0, 15.0, 90.0),
            // Reverse direction (negative s_g, negative s_r)
            (40.0, 10.0, 225.0, 35.0, 15.0, 315.0),
            // Huge unwrapped longitude inputs (3.6e18 deg)
            (35.0, 3.6e18 - 70.0, 45.0, 45.0, -3.6e18 - 60.0, 135.0),
            // Coincident start points with distinct azimuths
            (48.8566, 2.3522, 30.0, 48.8566, 2.3522, 120.0),
            // Near-polar high-latitude crossing
            (80.0, -30.0, 35.0, 82.0, 10.0, 250.0),
        ];

        for (i, &(lg, lo_g, ag, lr, lo_r, ar)) in cases.iter().enumerate() {
            let (lat, lon, sg, sr) = geodesic_rhumb_intersect_scalar(lg, lo_g, ag, lr, lo_r, ar);
            assert!(
                lat.is_finite() && lon.is_finite() && sg.is_finite() && sr.is_finite(),
                "case {i} returned NaN: ({lat}, {lon}, {sg}, {sr})"
            );
            let res = surface_residual(
                lg,
                lo_g,
                ag,
                lr,
                lo_r,
                ar,
                lat,
                lon,
                sg,
                sr,
                &EllipsoidParams::WGS84,
            );
            assert!(
                res <= 15e-9,
                "case {i} residual {res:.3e} m exceeded 15 nanometers"
            );
            assert!((-90.0..=90.0).contains(&lat));
            assert!((-180.0..180.0).contains(&lon));
        }
    }

    #[test]
    fn segment_zero_one_two_and_three_roots() {
        // 0 roots: disjoint segments
        let h0 = geodesic_rhumb_segment_intersections_scalar(
            10.0, 0.0, 20.0, 10.0, -30.0, 40.0, -20.0, 50.0,
        );
        assert!(h0.is_empty());
        let (la0, lo0, sg0, sr0) = geodesic_rhumb_segment_intersect_scalar(
            10.0, 0.0, 20.0, 10.0, -30.0, 40.0, -20.0, 50.0,
        );
        assert!(la0.is_nan() && lo0.is_nan() && sg0.is_nan() && sr0.is_nan());

        // 1 root: simple transverse X crossing
        let h1 = geodesic_rhumb_segment_intersections_scalar(
            30.0, -10.0, 50.0, 10.0, 50.0, -10.0, 30.0, 10.0,
        );
        assert_eq!(h1.len(), 1);
        let (res1, lg1, lr1) = segment_surface_residual(
            30.0,
            -10.0,
            50.0,
            10.0,
            50.0,
            -10.0,
            30.0,
            10.0,
            h1.as_slice()[0],
            &EllipsoidParams::WGS84,
        );
        assert!(res1 <= 15e-9, "1-root residual {res1:.3e} m");
        assert!(h1.as_slice()[0].s_geod > 0.0 && h1.as_slice()[0].s_geod < lg1);
        assert!(h1.as_slice()[0].s_rhumb > 0.0 && h1.as_slice()[0].s_rhumb < lr1);

        // 2 roots: arched northern geodesic crossing a constant-latitude parallel twice
        let h2 = geodesic_rhumb_segment_intersections_scalar(
            45.0, -60.0, 45.0, 60.0, 52.0, -60.0, 52.0, 60.0,
        );
        assert_eq!(h2.len(), 2, "expected 2 hits, got {:?}", h2.as_slice());
        assert!(h2.as_slice()[0].s_geod < h2.as_slice()[1].s_geod);
        for (idx, &hit) in h2.as_slice().iter().enumerate() {
            let (res, _, _) = segment_surface_residual(
                45.0,
                -60.0,
                45.0,
                60.0,
                52.0,
                -60.0,
                52.0,
                60.0,
                hit,
                &EllipsoidParams::WGS84,
            );
            assert!(res <= 15e-9, "2-root hit {idx} residual {res:.3e} m");
            assert!((hit.lat - 52.0).abs() < 1e-12);
        }
        // segment_intersect returns exact first hit
        let first2 = geodesic_rhumb_segment_intersect_scalar(
            45.0, -60.0, 45.0, 60.0, 52.0, -60.0, 52.0, 60.0,
        );
        assert_eq!(first2, h2.as_slice()[0].to_tuple());

        // 3 roots: trans-equatorial S-curve geodesic crossed by a straight Mercator rhumb!
        // Geodesic (-30, -70) -> (+30, +70) arches south of the Mercator chord for lon < 0,
        // crosses the equator at (0, 0), and arches north of the Mercator chord for lon > 0.
        // A slightly steeper rhumb segment (-32, -70) -> (+32, +70) crosses the geodesic
        // THREE times: once in the southern hemisphere, once at (0, 0), and once in the north!
        let h3 = geodesic_rhumb_segment_intersections_scalar(
            -30.0, -70.0, 30.0, 70.0, -32.0, -70.0, 32.0, 70.0,
        );
        assert_eq!(h3.len(), 3, "expected 3 hits, got {:?}", h3.as_slice());
        let s = h3.as_slice();
        assert!(s[0].s_geod < s[1].s_geod && s[1].s_geod < s[2].s_geod);
        assert!(s[0].lat < -10.0 && s[1].lat.abs() < 1e-12 && s[2].lat > 10.0);
        for (idx, &hit) in s.iter().enumerate() {
            let (res, len_g, len_r) = segment_surface_residual(
                -30.0,
                -70.0,
                30.0,
                70.0,
                -32.0,
                -70.0,
                32.0,
                70.0,
                hit,
                &EllipsoidParams::WGS84,
            );
            assert!(res <= 15e-9, "3-root hit {idx} residual {res:.3e} m");
            assert!(hit.s_geod >= 0.0 && hit.s_geod <= len_g);
            assert!(hit.s_rhumb >= 0.0 && hit.s_rhumb <= len_r);
        }
        // Verify segment_intersect returns exact first hit of the 3
        let first3 = geodesic_rhumb_segment_intersect_scalar(
            -30.0, -70.0, 30.0, 70.0, -32.0, -70.0, 32.0, 70.0,
        );
        assert_eq!(first3, s[0].to_tuple());

        // Antimeridian-crossing 3-root segment (shifted by +180 deg across the dateline!)
        let h3_am = geodesic_rhumb_segment_intersections_scalar(
            -30.0, 110.0, 30.0, -110.0, -32.0, 110.0, 32.0, -110.0,
        );
        assert_eq!(
            h3_am.len(),
            3,
            "expected 3 antimeridian hits, got {:?}",
            h3_am.as_slice()
        );
        for (idx, &hit) in h3_am.as_slice().iter().enumerate() {
            assert!((hit.lat - s[idx].lat).abs() < 1e-12);
            assert!((hit.s_geod - s[idx].s_geod).abs() < 5e-8);
            assert!((hit.s_rhumb - s[idx].s_rhumb).abs() < 5e-8);
            let (res, _, _) = segment_surface_residual(
                -30.0,
                110.0,
                30.0,
                -110.0,
                -32.0,
                110.0,
                32.0,
                -110.0,
                hit,
                &EllipsoidParams::WGS84,
            );
            assert!(
                res <= 15e-9,
                "antimeridian 3-root hit {idx} residual {res:.3e} m"
            );
        }

        // Exact shared endpoint intersections (s_g == 0, s_r == 0 and s_g == len_g, s_r == len_r)
        let he0 = geodesic_rhumb_segment_intersections_scalar(
            20.0, 10.0, 40.0, 30.0, 20.0, 10.0, 10.0, 40.0,
        );
        assert_eq!(he0.len(), 1);
        assert_eq!(he0.as_slice()[0].s_geod, 0.0);
        assert_eq!(he0.as_slice()[0].s_rhumb, 0.0);

        let he1 = geodesic_rhumb_segment_intersections_scalar(
            20.0, 10.0, 40.0, 30.0, 10.0, 40.0, 40.0, 30.0,
        );
        assert_eq!(he1.len(), 1);
        let (res_e1, len_ge1, len_re1) = segment_surface_residual(
            20.0,
            10.0,
            40.0,
            30.0,
            10.0,
            40.0,
            40.0,
            30.0,
            he1.as_slice()[0],
            &EllipsoidParams::WGS84,
        );
        assert!(res_e1 <= 15e-9);
        assert!((he1.as_slice()[0].s_geod - len_ge1).abs() < 1e-9);
        assert!((he1.as_slice()[0].s_rhumb - len_re1).abs() < 1e-9);
    }

    #[test]
    fn exact_tangent_grazings() {
        // Case 1: Parallel tangent to geodesic at its northern vertex (45 N, 0 E)
        let (lat, lon, sg, sr) =
            geodesic_rhumb_intersect_scalar(45.0, 0.0, 90.0, 45.0, 10.0, 270.0);
        assert!(lat.is_finite() && (lat - 45.0).abs() < 1e-12);
        assert!(lon.abs() < 1e-12 && sg.abs() < 1e-9 && sr > 0.0);
        let res = surface_residual(
            45.0,
            0.0,
            90.0,
            45.0,
            10.0,
            270.0,
            lat,
            lon,
            sg,
            sr,
            &EllipsoidParams::WGS84,
        );
        assert!(res <= 15e-9, "vertex tangency residual {res:.3e} m");

        // Case 2: Coincident start tangent (non-equatorial eastbound geodesic vs parallel)
        let (lat2, lon2, sg2, sr2) =
            geodesic_rhumb_intersect_scalar(45.0, 0.0, 90.0, 45.0, 0.0, 90.0);
        assert!((lat2 - 45.0).abs() < 1e-12 && lon2.abs() < 1e-12);
        assert!(sg2.abs() < 1e-9 && sr2.abs() < 1e-9);

        // Case 3: Oblique Clairaut tangency — construct an exact point along a geodesic
        // and launch a rhumb line with the geodesic's exact instantaneous azimuth there!
        let line_g = GeodLineState::new(0.0, 0.0, 40.0);
        let (t_lat, t_lon, t_azi) = line_g.position_scalar(2_500_000.0);
        let (r_lat, r_lon) =
            rhumb_direct_ellipsoid_scalar(t_lat, t_lon, t_azi, -500_000.0, &EllipsoidParams::WGS84);
        let (lat3, lon3, sg3, sr3) =
            geodesic_rhumb_intersect_scalar(0.0, 0.0, 40.0, r_lat, r_lon, t_azi);
        assert!(lat3.is_finite() && lon3.is_finite());
        let res3 = surface_residual(
            0.0,
            0.0,
            40.0,
            r_lat,
            r_lon,
            t_azi,
            lat3,
            lon3,
            sg3,
            sr3,
            &EllipsoidParams::WGS84,
        );
        assert!(res3 <= 1e-6, "oblique tangency residual {res3:.3e} m");

        // Case 4: Parallel strictly above geodesic vertex -> disjoint (NaN)
        let (lat4, lon4, sg4, sr4) =
            geodesic_rhumb_intersect_scalar(45.0, 0.0, 90.0, 46.0, 0.0, 90.0);
        assert!(lat4.is_nan() && lon4.is_nan() && sg4.is_nan() && sr4.is_nan());

        // Case 5 (Step B2a regression): Exact parallel tangency (0.0 deg -> 1 hit) vs
        // genuine 111-nanometer miss (-1e-12 deg -> 0 hits) and +1e-12 deg overlap (-> 2 hits).
        let line_v = GeodLineState::new(55.0, 30.0, 90.0);
        let (gp_la1, gp_lo1, _) = line_v.position_scalar(-1_500_000.0);
        let (gp_la2, gp_lo2, _) = line_v.position_scalar(1_500_000.0);
        let h_par_exact = geodesic_rhumb_segment_intersections_scalar(
            gp_la1, gp_lo1, gp_la2, gp_lo2, 55.0, 10.0, 55.0, 50.0,
        );
        assert_eq!(
            h_par_exact.len(),
            1,
            "exact parallel tangency must return 1 hit"
        );
        let h_par_miss = geodesic_rhumb_segment_intersections_scalar(
            gp_la1,
            gp_lo1,
            gp_la2,
            gp_lo2,
            55.0 + 1e-12,
            10.0,
            55.0 + 1e-12,
            50.0,
        );
        assert!(
            h_par_miss.is_empty(),
            "111-nanometer parallel miss must return 0 hits, got {:?}",
            h_par_miss.as_slice()
        );
        let h_par_two = geodesic_rhumb_segment_intersections_scalar(
            gp_la1,
            gp_lo1,
            gp_la2,
            gp_lo2,
            55.0 - 1e-12,
            10.0,
            55.0 - 1e-12,
            50.0,
        );
        assert_eq!(
            h_par_two.len(),
            2,
            "111-nanometer parallel overlap must return 2 hits, got {:?}",
            h_par_two.as_slice()
        );

        // Case 6 (Step B2a regression): Oblique Clairaut tangency (0.0 deg -> 1 hit) vs
        // genuine 111-nanometer miss (+1e-12 deg shifted north of critical point -> 0 hits).
        let (go_la1, go_lo1, _) = line_g.position_scalar(1_000_000.0);
        let (go_la2, go_lo2, _) = line_g.position_scalar(4_000_000.0);
        let (r_la_a, r_lo_a) =
            rhumb_direct_ellipsoid_scalar(t_lat, t_lon, t_azi, -500_000.0, &EllipsoidParams::WGS84);
        let (r_la_b, r_lo_b) =
            rhumb_direct_ellipsoid_scalar(t_lat, t_lon, t_azi, 500_000.0, &EllipsoidParams::WGS84);
        let h_obl_exact = geodesic_rhumb_segment_intersections_scalar(
            go_la1, go_lo1, go_la2, go_lo2, r_la_a, r_lo_a, r_la_b, r_lo_b,
        );
        assert!(
            !h_obl_exact.is_empty(),
            "exact oblique Clairaut tangency must hit"
        );
        // Shifting the northern-hemisphere rhumb north by +1e-12 deg moves it strictly outside
        // the concave-southward geodesic arch by ~111 nanometers -> must return 0 hits.
        let (r_la_am, r_lo_am) = rhumb_direct_ellipsoid_scalar(
            t_lat + 1e-12,
            t_lon,
            t_azi,
            -500_000.0,
            &EllipsoidParams::WGS84,
        );
        let (r_la_bm, r_lo_bm) = rhumb_direct_ellipsoid_scalar(
            t_lat + 1e-12,
            t_lon,
            t_azi,
            500_000.0,
            &EllipsoidParams::WGS84,
        );
        let h_obl_miss = geodesic_rhumb_segment_intersections_scalar(
            go_la1, go_lo1, go_la2, go_lo2, r_la_am, r_lo_am, r_la_bm, r_lo_bm,
        );
        assert!(
            h_obl_miss.is_empty(),
            "111-nanometer oblique Clairaut miss must return 0 hits, got {:?}",
            h_obl_miss.as_slice()
        );
    }

    #[test]
    fn meridian_equatorial_and_polar_special_cases() {
        // Equatorial geodesic + oblique rhumb
        let (lat, lon, sg, sr) = geodesic_rhumb_intersect_scalar(0.0, 0.0, 90.0, 10.0, 5.0, 135.0);
        assert!(lat.abs() < 1e-12 && lon.is_finite() && sg > 0.0 && sr > 0.0);
        let res = surface_residual(
            0.0,
            0.0,
            90.0,
            10.0,
            5.0,
            135.0,
            lat,
            lon,
            sg,
            sr,
            &EllipsoidParams::WGS84,
        );
        assert!(res <= 15e-9, "equator oblique residual {res:.3e} m");

        // Equatorial geodesic + collinear equatorial rhumb -> NaN
        let (la_c, _, _, _) = geodesic_rhumb_intersect_scalar(0.0, 0.0, 90.0, 0.0, 20.0, 270.0);
        assert!(la_c.is_nan());

        // Equatorial geodesic + non-equatorial parallel rhumb -> NaN
        let (la_d, _, _, _) = geodesic_rhumb_intersect_scalar(0.0, 0.0, 90.0, 15.0, 0.0, 90.0);
        assert!(la_d.is_nan());

        // Meridian geodesic + collinear same-meridian rhumb -> NaN
        let (la_m1, _, _, _) = geodesic_rhumb_intersect_scalar(10.0, 25.0, 0.0, -30.0, 25.0, 180.0);
        assert!(la_m1.is_nan());

        // Meridian geodesic + collinear anti-meridian rhumb -> NaN
        let (la_m2, _, _, _) = geodesic_rhumb_intersect_scalar(10.0, 25.0, 0.0, -30.0, -155.0, 0.0);
        assert!(la_m2.is_nan());

        // Distinct meridians meet at the nearer pole (North Pole for lat > 0)
        let (la_p, _lo_p, sg_p, sr_p) =
            geodesic_rhumb_intersect_scalar(40.0, 10.0, 0.0, 50.0, 80.0, 0.0);
        assert_eq!(la_p, 90.0);
        assert!(sg_p > 0.0 && sr_p > 0.0);
        let res_p = surface_residual(
            40.0,
            10.0,
            0.0,
            50.0,
            80.0,
            0.0,
            la_p,
            _lo_p,
            sg_p,
            sr_p,
            &EllipsoidParams::WGS84,
        );
        assert!(res_p <= 15e-9, "pole residual {res_p:.3e} m");

        // Geodesic starting AT the North Pole (90, 10, azi=45 -> heads South along lon = 145)
        let (la_np, lo_np, sg_np, sr_np) =
            geodesic_rhumb_intersect_scalar(90.0, 10.0, 45.0, 60.0, 130.0, 90.0);
        assert!((la_np - 60.0).abs() < 1e-12);
        assert!((lo_np - 145.0).abs() < 1e-12);
        assert!(sg_np > 0.0 && sr_np > 0.0);
        let res_np = surface_residual(
            90.0,
            10.0,
            45.0,
            60.0,
            130.0,
            90.0,
            la_np,
            lo_np,
            sg_np,
            sr_np,
            &EllipsoidParams::WGS84,
        );
        assert!(res_np <= 15e-9, "north-pole start residual {res_np:.3e} m");

        // Geodesic starting AT the South Pole (-90, 10, azi=45 -> heads North along lon = 55)
        let (la_sp, lo_sp, sg_sp, sr_sp) =
            geodesic_rhumb_intersect_scalar(-90.0, 10.0, 45.0, -60.0, 40.0, 90.0);
        assert!((la_sp + 60.0).abs() < 1e-12);
        assert!((lo_sp - 55.0).abs() < 1e-12);
        let res_sp = surface_residual(
            -90.0,
            10.0,
            45.0,
            -60.0,
            40.0,
            90.0,
            la_sp,
            lo_sp,
            sg_sp,
            sr_sp,
            &EllipsoidParams::WGS84,
        );
        assert!(res_sp <= 15e-9, "south-pole start residual {res_sp:.3e} m");

        // Finite rhumb segment starting at North Pole (90, 0) -> (45, 30) (meridian lon = 30!)
        let hp = geodesic_rhumb_segment_intersections_scalar(
            60.0, 10.0, 60.0, 50.0, 90.0, 0.0, 45.0, 30.0,
        );
        assert_eq!(hp.len(), 1);
        assert!((hp.as_slice()[0].lon - 30.0).abs() < 1e-11);
        let (res_hp, _, _) = segment_surface_residual(
            60.0,
            10.0,
            60.0,
            50.0,
            90.0,
            0.0,
            45.0,
            30.0,
            hp.as_slice()[0],
            &EllipsoidParams::WGS84,
        );
        assert!(
            res_hp <= 15e-9,
            "pole-anchor rhumb seg residual {res_hp:.3e} m"
        );
    }

    #[test]
    fn near_parallel_89_9999_spirals() {
        // Case 1: Rhumb inside geodesic latitude band (O(1) cost, < 15 nanometers)
        let (la1, lo1, sg1, sr1) =
            geodesic_rhumb_intersect_scalar(10.0, 0.0, 45.0, 20.0, 5.0, 89.9999);
        assert!(la1.is_finite() && lo1.is_finite());
        let res1 = surface_residual(
            10.0,
            0.0,
            45.0,
            20.0,
            5.0,
            89.9999,
            la1,
            lo1,
            sg1,
            sr1,
            &EllipsoidParams::WGS84,
        );
        assert!(
            res1 <= 15e-9,
            "in-band 89.9999 spiral residual {res1:.3e} m"
        );

        // Case 2: Equatorial geodesic + 89.9999 deg spiral (~100,000 revolutions, < 15 nanometers)
        let (la2, lo2, sg2, sr2) =
            geodesic_rhumb_intersect_scalar(0.0, 0.0, 90.0, 10.0, 0.0, 89.9999);
        assert!(la2.abs() < 1e-9 && lo2.is_finite() && sr2 < -1e11);
        let res2 = surface_residual(
            0.0,
            0.0,
            90.0,
            10.0,
            0.0,
            89.9999,
            la2,
            lo2,
            sg2,
            sr2,
            &EllipsoidParams::WGS84,
        );
        assert!(
            res2 <= 15e-9,
            "equator 89.9999 spiral residual {res2:.3e} m"
        );

        // Case 3: Rhumb outside geodesic latitude band (geodesic max lat ~30 N, rhumb at 35 N)
        let (la3, lo3, sg3, sr3) =
            geodesic_rhumb_intersect_scalar(30.0, 0.0, 90.0, 35.0, 0.0, 89.9999);
        assert!(la3.is_finite() && lo3.is_finite() && sr3 < -1e10);
        let res3 = surface_residual(
            30.0,
            0.0,
            90.0,
            35.0,
            0.0,
            89.9999,
            la3,
            lo3,
            sg3,
            sr3,
            &EllipsoidParams::WGS84,
        );
        assert!(
            res3 <= residual_limit(sg3, sr3),
            "out-of-band 89.9999 spiral residual {res3:.3e} m"
        );

        // Case 4: Meridian geodesic + 89.9999 deg spiral
        let (la4, lo4, sg4, sr4) =
            geodesic_rhumb_intersect_scalar(0.0, 20.0, 0.0, 15.0, 10.0, 89.9999);
        assert!(la4.is_finite() && (lo4 - 20.0).abs() < 1e-12);
        let res4 = surface_residual(
            0.0,
            20.0,
            0.0,
            15.0,
            10.0,
            89.9999,
            la4,
            lo4,
            sg4,
            sr4,
            &EllipsoidParams::WGS84,
        );
        assert!(
            res4 <= 15e-9,
            "meridian 89.9999 spiral residual {res4:.3e} m"
        );
    }

    #[test]
    fn custom_ellipsoids_sphere_mars_oblate_prolate() {
        let ellipsoids = [
            EllipsoidParams::new(6_371_000.0, 0.0).unwrap(), // FAI sphere
            EllipsoidParams::new(3_396_190.0, 1.0 / 169.894_447_223_611_8).unwrap(), // Mars
            EllipsoidParams::new(6_378_137.0, 0.01).unwrap(), // Max oblate (+1/100)
            EllipsoidParams::new(6_378_137.0, -0.005).unwrap(), // Prolate (-1/200)
        ];

        for (ei, ell) in ellipsoids.iter().enumerate() {
            // Unbounded
            let (lat, lon, sg, sr) = geodesic_rhumb_intersect_ellipsoid_scalar(
                35.0, -70.0, 45.0, 45.0, -60.0, 135.0, ell,
            );
            let res =
                surface_residual(35.0, -70.0, 45.0, 45.0, -60.0, 135.0, lat, lon, sg, sr, ell);
            assert!(res <= 15e-9, "ell {ei} unbounded residual {res:.3e} m");

            // 3-root segment on every ellipsoid
            let hits = geodesic_rhumb_segment_intersections_ellipsoid_scalar(
                -30.0, -70.0, 30.0, 70.0, -32.0, -70.0, 32.0, 70.0, ell,
            );
            assert_eq!(
                hits.len(),
                3,
                "ell {ei} expected 3 hits, got {}",
                hits.len()
            );
            for (hi, &h) in hits.as_slice().iter().enumerate() {
                let (r_seg, _, _) = segment_surface_residual(
                    -30.0, -70.0, 30.0, 70.0, -32.0, -70.0, 32.0, 70.0, h, ell,
                );
                assert!(r_seg <= 15e-9, "ell {ei} hit {hi} residual {r_seg:.3e} m");
            }
        }
    }

    #[test]
    fn invalid_and_degenerate_inputs_return_nan() {
        let bad = [
            (91.0, 0.0, 45.0, 0.0, 0.0, 45.0),
            (0.0, f64::NAN, 45.0, 0.0, 0.0, 45.0),
            (0.0, 0.0, f64::INFINITY, 0.0, 0.0, 45.0),
            (0.0, 0.0, 45.0, -91.0, 0.0, 45.0),
        ];
        for (lg, log, ag, lr, lor, ar) in bad {
            let (la, lo, sg, sr) = geodesic_rhumb_intersect_scalar(lg, log, ag, lr, lor, ar);
            assert!(la.is_nan() && lo.is_nan() && sg.is_nan() && sr.is_nan());
        }

        // Degenerate zero-length geodesic or rhumb segments
        assert!(
            geodesic_rhumb_segment_intersections_scalar(
                10.0, 20.0, 10.0, 20.0, 0.0, 0.0, 20.0, 40.0
            )
            .is_empty()
        );
        assert!(
            geodesic_rhumb_segment_intersections_scalar(
                0.0, 0.0, 20.0, 40.0, 10.0, 20.0, 10.0, 380.0
            )
            .is_empty()
        );
    }

    #[test]
    fn batch_zero_ulp_1t_eq_mt_and_empty() {
        // n == 0 no-op
        let empty: [f64; 0] = [];
        let mut o1: [f64; 0] = [];
        let mut o2: [f64; 0] = [];
        let mut o3: [f64; 0] = [];
        let mut o4: [f64; 0] = [];
        geodesic_rhumb_intersect_batch(
            &empty,
            &empty,
            &empty,
            &empty,
            &empty,
            &empty,
            &mut o1,
            &mut o2,
            &mut o3,
            &mut o4,
            ExecOpts::SERIAL,
        );
        geodesic_rhumb_segment_intersect_batch(
            &empty,
            &empty,
            &empty,
            &empty,
            &empty,
            &empty,
            &empty,
            &empty,
            &mut o1,
            &mut o2,
            &mut o3,
            &mut o4,
            ExecOpts::SERIAL,
        );

        let n = 128;
        let mut lg = Vec::with_capacity(n);
        let mut log = Vec::with_capacity(n);
        let mut ag = Vec::with_capacity(n);
        let mut lr = Vec::with_capacity(n);
        let mut lor = Vec::with_capacity(n);
        let mut ar = Vec::with_capacity(n);
        let mut lg2 = Vec::with_capacity(n);
        let mut log2 = Vec::with_capacity(n);
        let mut lr2 = Vec::with_capacity(n);
        let mut lor2 = Vec::with_capacity(n);

        for i in 0..n {
            let t = i as f64;
            lg.push(-40.0 + 0.6 * t);
            log.push(-170.0 + 2.7 * t);
            ag.push((15.0 + 13.0 * t) % 360.0);
            lr.push(40.0 - 0.5 * t);
            lor.push(-160.0 + 2.5 * t);
            ar.push((85.0 + 17.0 * t) % 360.0);
            lg2.push((-40.0 + 0.6 * t + 20.0).min(80.0));
            log2.push(-170.0 + 2.7 * t + 30.0);
            lr2.push((40.0 - 0.5 * t - 25.0).max(-80.0));
            lor2.push(-160.0 + 2.5 * t + 35.0);
        }

        let opts_1t = ExecOpts {
            parallel: false,
            threads: Some(1),
            parallel_threshold: 1,
        };
        let opts_mt = ExecOpts {
            parallel: true,
            threads: Some(4),
            parallel_threshold: 1,
        };

        let mut la_1t = vec![0.0; n];
        let mut lo_1t = vec![0.0; n];
        let mut sg_1t = vec![0.0; n];
        let mut sr_1t = vec![0.0; n];
        let mut la_mt = vec![0.0; n];
        let mut lo_mt = vec![0.0; n];
        let mut sg_mt = vec![0.0; n];
        let mut sr_mt = vec![0.0; n];

        geodesic_rhumb_intersect_batch(
            &lg, &log, &ag, &lr, &lor, &ar, &mut la_1t, &mut lo_1t, &mut sg_1t, &mut sr_1t, opts_1t,
        );
        geodesic_rhumb_intersect_batch(
            &lg, &log, &ag, &lr, &lor, &ar, &mut la_mt, &mut lo_mt, &mut sg_mt, &mut sr_mt, opts_mt,
        );

        for i in 0..n {
            let (sl, slo, ssg, ssr) =
                geodesic_rhumb_intersect_scalar(lg[i], log[i], ag[i], lr[i], lor[i], ar[i]);
            assert_eq!(la_1t[i].to_bits(), sl.to_bits());
            assert_eq!(lo_1t[i].to_bits(), slo.to_bits());
            assert_eq!(sg_1t[i].to_bits(), ssg.to_bits());
            assert_eq!(sr_1t[i].to_bits(), ssr.to_bits());
            assert_eq!(la_mt[i].to_bits(), sl.to_bits());
            assert_eq!(lo_mt[i].to_bits(), slo.to_bits());
            assert_eq!(sg_mt[i].to_bits(), ssg.to_bits());
            assert_eq!(sr_mt[i].to_bits(), ssr.to_bits());
        }

        let mars = EllipsoidParams::new(3_396_190.0, 1.0 / 169.894_447_223_611_8).unwrap();
        geodesic_rhumb_segment_intersect_ellipsoid_batch(
            &lg, &log, &lg2, &log2, &lr, &lor, &lr2, &lor2, &mars, &mut la_1t, &mut lo_1t,
            &mut sg_1t, &mut sr_1t, opts_1t,
        );
        geodesic_rhumb_segment_intersect_ellipsoid_batch(
            &lg, &log, &lg2, &log2, &lr, &lor, &lr2, &lor2, &mars, &mut la_mt, &mut lo_mt,
            &mut sg_mt, &mut sr_mt, opts_mt,
        );
        for i in 0..n {
            let (sl, slo, ssg, ssr) = geodesic_rhumb_segment_intersect_ellipsoid_scalar(
                lg[i], log[i], lg2[i], log2[i], lr[i], lor[i], lr2[i], lor2[i], &mars,
            );
            assert_eq!(la_1t[i].to_bits(), sl.to_bits());
            assert_eq!(lo_1t[i].to_bits(), slo.to_bits());
            assert_eq!(sg_1t[i].to_bits(), ssg.to_bits());
            assert_eq!(sr_1t[i].to_bits(), ssr.to_bits());
            assert_eq!(la_mt[i].to_bits(), sl.to_bits());
            assert_eq!(lo_mt[i].to_bits(), slo.to_bits());
            assert_eq!(sg_mt[i].to_bits(), ssg.to_bits());
            assert_eq!(sr_mt[i].to_bits(), ssr.to_bits());
        }
    }

    #[test]
    fn unbounded_expanding_shell_global_optimality() {
        // Exact reviewer counterexamples where the global J = |s_g| + |s_r| minimizer
        // lies strictly beyond the old fixed [-pi - 0.15, pi + 0.15] window.
        let cases = [
            // Ex 1: crosses ~1 m from rhumb origin at s_g ~= 21,109.5 km (sigma12 ~= +3.316)
            (
                0.0,
                0.0,
                20.0,
                -9.422313,
                183.233453,
                160.2164,
                21_200_000.0,
            ),
            // Ex 2: optimum J ~= 21,090 km outside window (old best inside was 41,329 km)
            (
                30.0,
                0.0,
                80.0,
                -31.236559,
                190.983025,
                93.1289,
                21_200_000.0,
            ),
            // Ex 3: shallow 2-degree crossing outside window
            (
                40.0,
                0.0,
                60.0,
                -47.319939,
                205.412682,
                99.9836,
                25_000_000.0,
            ),
        ];
        for (i, &(lg, lo_g, ag, lr, lo_r, ar, max_j)) in cases.iter().enumerate() {
            let (lat, lon, sg, sr) = geodesic_rhumb_intersect_scalar(lg, lo_g, ag, lr, lo_r, ar);
            assert!(
                lat.is_finite() && lon.is_finite() && sg.is_finite() && sr.is_finite(),
                "window case {i} returned NaN"
            );
            let j = sg.abs() + sr.abs();
            assert!(
                j <= max_j,
                "window case {i} missed global optimum: J = {:.3} km > {:.3} km",
                j / 1e3,
                max_j / 1e3
            );
            let res = surface_residual(
                lg,
                lo_g,
                ag,
                lr,
                lo_r,
                ar,
                lat,
                lon,
                sg,
                sr,
                &EllipsoidParams::WGS84,
            );
            assert!(res <= 15e-9, "window case {i} residual {res:.3e} m");
        }
    }

    #[test]
    fn triple_root_near_equatorial_inflection() {
        // Near q = +1 equatorial inflection: gap = 5e-11 rad produces 3 roots ~155 m apart
        let gap_deg = (5e-11_f64).to_degrees();
        let (la1, lo1, _) = geodesic_direct_ellipsoid_scalar(0.0, 0.0, 225.0, 500.0, &WGS84_GEOD);
        let (la2, lo2, _) = geodesic_direct_ellipsoid_scalar(0.0, 0.0, 45.0, 500.0, &WGS84_GEOD);
        let (rla1, rlo1) = rhumb_direct_ellipsoid_scalar(
            0.0,
            0.0,
            225.0 + gap_deg,
            500.0,
            &EllipsoidParams::WGS84,
        );
        let (rla2, rlo2) =
            rhumb_direct_ellipsoid_scalar(0.0, 0.0, 45.0 + gap_deg, 500.0, &EllipsoidParams::WGS84);
        let hits =
            geodesic_rhumb_segment_intersections_scalar(la1, lo1, la2, lo2, rla1, rlo1, rla2, rlo2);
        assert_eq!(
            hits.len(),
            3,
            "expected 3 roots near q=1, got {:?}",
            hits.as_slice()
        );
        assert!(hits.as_slice()[0].s_geod < hits.as_slice()[1].s_geod);
        assert!(hits.as_slice()[1].s_geod < hits.as_slice()[2].s_geod);
    }

    #[test]
    fn next_and_within_enumeration_modes() {
        // 1. Stepping forward with `next` matches `within` hits 1-to-1
        let hits = within_hits_vec(0.0, 0.0, 45.0, 20.0, 0.0, 90.0, 0.0, 45_000_000.0, None, 16);
        assert!(
            hits.len() >= 2,
            "expected >= 2 hits in 45,000 km, got {}",
            hits.len()
        );
        let mut s_min = 0.0;
        for (idx, h) in hits.iter().enumerate() {
            let (la, lo, sg, sr) =
                geodesic_rhumb_intersect_next_scalar(0.0, 0.0, 45.0, 20.0, 0.0, 90.0, s_min);
            assert!(
                (sg - h.s_geod).abs() <= 1e-6,
                "next step {idx} mismatch: next={sg} vs within={}",
                h.s_geod
            );
            let res = surface_residual(
                0.0,
                0.0,
                45.0,
                20.0,
                0.0,
                90.0,
                la,
                lo,
                sg,
                sr,
                &EllipsoidParams::WGS84,
            );
            assert!(res <= 15e-9, "next hit {idx} residual {res:.3e} m");
            s_min = sg + 1.0;
        }

        // 2. O(1) `next` on tightly wound spiral (89.9999 deg)
        let (la_sp, lo_sp, sg_sp, sr_sp) =
            geodesic_rhumb_intersect_next_scalar(0.0, 0.0, 45.0, 20.0, 10.0, 89.9999, 0.0);
        assert!(la_sp.is_finite() && (0.0..5_000_000.0).contains(&sg_sp));
        let res_sp = surface_residual(
            0.0,
            0.0,
            45.0,
            20.0,
            10.0,
            89.9999,
            la_sp,
            lo_sp,
            sg_sp,
            sr_sp,
            &EllipsoidParams::WGS84,
        );
        assert!(res_sp <= 1e-4, "spiral next residual {res_sp:.3e} m");

        // 3. `within` with s_rhumb_max filter
        let filtered = within_hits_vec(
            0.0,
            0.0,
            45.0,
            0.0,
            2.0,
            315.0,
            -1_000_000.0,
            1_000_000.0,
            Some(500_000.0),
            16,
        );
        assert_eq!(filtered.len(), 1);
        assert!(filtered[0].s_rhumb.abs() <= 500_000.0);

        // 4. Disjoint parallel outside geodesic band returns NaN / empty immediately
        let (ld, _, _, _) =
            geodesic_rhumb_intersect_next_scalar(0.0, 0.0, 70.0, 40.0, 0.0, 90.0, 0.0);
        assert!(ld.is_nan());
        let empty = within_hits_vec(0.0, 0.0, 70.0, 40.0, 0.0, 90.0, 0.0, 40_000_000.0, None, 16);
        assert!(empty.is_empty());
    }

    #[test]
    fn test_peer_review_regressions_polar_prolate_meridian() {
        // A. Near-polar transversal crossing 572 m from South Pole with |s_r| ~= 39,451 km
        let s_root = 33_953_850.377442;
        let hits = within_hits_vec(
            -35.665062270584386,
            52.347872310859486,
            0.004217259558174646,
            53.40881723135854,
            -82.65767663963135,
            66.19797172870148,
            0.0,
            35_499_451.96288874,
            None,
            64,
        );
        assert_eq!(hits.len(), 15);
        assert!(
            hits.iter().any(|h| (h.s_geod - s_root).abs() < 1e-3),
            "missing near-polar hit around s_g={s_root}"
        );
        let nx = geodesic_rhumb_intersect_next_scalar(
            -35.665062270584386,
            52.347872310859486,
            0.004217259558174646,
            53.40881723135854,
            -82.65767663963135,
            66.19797172870148,
            s_root - 1000.0,
        );
        assert!((nx.2 - s_root).abs() < 1e-3);

        // B. Prolate f = -0.01 tight spiral + 1-ULP latitude pair inverse (clamped calp2 sqrt)
        let prolate = EllipsoidParams::new(6_378_137.0, -0.01).unwrap();
        let hit_b = geodesic_rhumb_intersect_ellipsoid_scalar(
            32.763725333424304,
            171.7170663669334,
            80.32482137881789,
            12.946649231318844,
            -128.90821994727997,
            89.9999997812671,
            &prolate,
        );
        assert!(
            hit_b.0.is_finite()
                && hit_b.1.is_finite()
                && hit_b.2.is_finite()
                && hit_b.3.is_finite()
        );

        // C. Exact meridian geodesic with global optimum 0.14 nm from North Pole
        let hit_c = geodesic_rhumb_intersect_scalar(
            42.723609748836736,
            30.501727827084977,
            180.0,
            4.476577518706449,
            -99.60575336190435,
            3.3325422232872484,
        );
        assert_eq!(hit_c.0, 90.0);
        let j_c = hit_c.2.abs() + hit_c.3.abs();
        assert!(
            (j_c - 14_793_015.235).abs() < 1.0,
            "suboptimal meridian J={j_c}"
        );

        // E. Nearly parallel rhumb near South Pole (L2 branch condition R_bar >= 2*R_par*sin^2(azi_r))
        let hits_e = within_hits_vec(
            22.990546722922463,
            -93.84801405014701,
            -179.99498091805947,
            -87.90730283928447,
            119.27354831217377,
            89.78888754017025,
            12_543_454.23619297,
            12_547_458.610618474,
            None,
            1024,
        );
        assert_eq!(hits_e.len(), 120);
        assert!(hits_e.windows(2).all(|w| w[0].s_geod < w[1].s_geod));

        // F. Exact meridian geodesic whose `within` window passes both poles
        let hits_f = within_hits_vec(
            -59.369529358296646,
            -69.06224295315475,
            0.0,
            -36.17878676485874,
            110.02768970425632,
            -93.71805629726383,
            0.0,
            37_719_812.411021955,
            None,
            1024,
        );
        let mid_band = hits_f.iter().filter(|h| h.lat.abs() <= 80.0).count();
        assert_eq!(mid_band, 22);
        assert!(hits_f.iter().any(|h| (55.0..=80.0).contains(&h.lat)));
        assert!(hits_f.windows(2).all(|w| w[0].s_geod < w[1].s_geod));

        // G & H. Extreme near-parallel rhumb azimuths (-90 - 10^-x deg, x up to 13)
        let s_min_gh = 1_594_840.882976666;
        for (x_exp, ds_ref) in [
            (9.0_f64, 6.303_000e-4_f64),
            (10.0, 6.638_281e-5),
            (10.5, 1.384_621e-5),
            (11.0, 3.703_637e-6),
            (11.75, 2.258_457e-8),
            (12.5, 2.176_967e-7),
            (13.0, 6.752_089e-8),
        ] {
            let azr_gh = -90.0 - 10.0_f64.powf(-x_exp);
            let nx = geodesic_rhumb_intersect_next_scalar(
                -19.124257622960087,
                73.15560724012218,
                29.860449191054556,
                25.882929273960553,
                -2.477167926174758,
                azr_gh,
                s_min_gh,
            );
            assert!(
                ((nx.2 - s_min_gh) - ds_ref).abs() < 1e-6,
                "x={x_exp}: next ds={:.3e}, ref={ds_ref:.3e}",
                nx.2 - s_min_gh
            );
            if x_exp <= 11.75 {
                let hw = within_hits_vec(
                    -19.124257622960087,
                    73.15560724012218,
                    29.860449191054556,
                    25.882929273960553,
                    -2.477167926174758,
                    azr_gh,
                    s_min_gh,
                    s_min_gh + 1e5,
                    None,
                    1,
                );
                assert_eq!(hw.len(), 1);
                assert!(
                    ((hw[0].s_geod - s_min_gh) - ds_ref).abs() < 1e-6,
                    "x={x_exp}: within ds={:.3e}, ref={ds_ref:.3e}",
                    hw[0].s_geod - s_min_gh
                );
            }
        }
    }

    #[test]
    fn test_within_tight_spiral_one_pole_reached_o1_no_hang() {
        // Bug #3 regression: finite s_rhumb_max reaches North Pole while staying far from
        // South Pole (reachable latitude band ~ [87.4 deg, 90 deg]).
        // Geodesic reaches 89.5 deg globally (so geod_band_s_r_min == 0), while the queried
        // window [0, 9_500_000 m] stays strictly below 87 deg -> MUST return empty in O(1) (< 1 ms)!
        let sr_max_1e6 = 1.0e13; // dmu ~ 1.57 deg -> reaches North Pole from lat_r = 89.0
        let t0 = std::time::Instant::now();
        let out_of_band = within_hits_vec(
            0.0,
            0.0,
            0.5,
            89.0,
            0.0,
            90.0 - 1e-6,
            0.0,
            9_500_000.0,
            Some(sr_max_1e6),
            1,
        );
        let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert!(out_of_band.is_empty(), "expected 0 out-of-band hits");
        assert!(
            dt_ms < 1.0 || cfg!(debug_assertions) && dt_ms < 20.0,
            "out-of-band tight spiral took {dt_ms:.3} ms (expected < 1 ms)"
        );

        // Even tighter spiral |cos(azi_r)| ~ 1e-10 (azi_r = 90 - 5.73e-9 deg) with one pole reached:
        // 1) Completely out-of-band window -> empty in O(1)
        // 2) Window entering the reachable [87.4, 90] band with max_hits = 1 -> 1 valid hit in O(1)!
        let azi_1e10 = 90.0 - 5.729_577_951_3e-9; // cos(azi_r) ~= 1e-10
        let sr_max_1e10 = 1.75e15; // dmu ~= 0.0275 rad ~= 1.57 deg -> North Pole reached, south bound ~87.43 deg
        let t1 = std::time::Instant::now();
        let empty_1e10 = within_hits_vec(
            0.0,
            0.0,
            0.5,
            89.0,
            0.0,
            azi_1e10,
            0.0,
            9_500_000.0,
            Some(sr_max_1e10),
            1,
        );
        let hit_1e10 = within_hits_vec(
            0.0,
            0.0,
            0.5,
            89.0,
            0.0,
            azi_1e10,
            0.0,
            10_000_000.0,
            Some(sr_max_1e10),
            1,
        );
        let dt2_ms = t1.elapsed().as_secs_f64() * 1e3;
        assert!(empty_1e10.is_empty());
        assert_eq!(hit_1e10.len(), 1);
        assert!(hit_1e10[0].s_rhumb.abs() <= sr_max_1e10 + SEG_TOL_M);
        assert!(hit_1e10[0].lat > 87.3 && hit_1e10[0].lat < 87.6);
        assert!(
            dt2_ms < 5.0 || cfg!(debug_assertions) && dt2_ms < 50.0,
            "1e-10 spiral took {dt2_ms:.3} ms"
        );

        // Also test all 4 azimuth quadrants (NE, NW, SE, SW) near N/S poles!
        for &(lat_g, azi_g, lat_r, azi_r) in &[
            (0.0, 0.5, 89.0, 90.0 - 1e-6),     // NE -> N pole
            (0.0, 0.5, 89.0, 270.0 + 1e-6),    // NW -> N pole
            (0.0, 179.5, -89.0, 90.0 + 1e-6),  // SE -> S pole
            (0.0, 179.5, -89.0, 270.0 - 1e-6), // SW -> S pole
        ] {
            let empty_q = within_hits_vec(
                lat_g,
                0.0,
                azi_g,
                lat_r,
                0.0,
                azi_r,
                0.0,
                9_500_000.0,
                Some(sr_max_1e6),
                1,
            );
            assert!(empty_q.is_empty(), "quadrant azi_r={azi_r} should be empty");
            let hit_q = within_hits_vec(
                lat_g,
                0.0,
                azi_g,
                lat_r,
                0.0,
                azi_r,
                0.0,
                10_000_000.0,
                Some(sr_max_1e6),
                1,
            );
            assert_eq!(hit_q.len(), 1, "quadrant azi_r={azi_r} should find 1 hit");
            assert!(hit_q[0].s_rhumb.abs() <= sr_max_1e6 + SEG_TOL_M);
        }
    }
}
