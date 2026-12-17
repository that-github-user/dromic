//! Native Rust ellipsoidal rhumb–rhumb (loxodrome–loxodrome) intersection solvers.
//!
//! Completes `dromic`'s curve-intersection triad alongside [`crate::geometry::intersect`]
//! (geodesic–geodesic) and [`crate::geometry::rhumb_geodesic`] (geodesic–rhumb), solving both:
//! - Unbounded rhumb–rhumb line intersection (`rhumb_intersect_*`), returning the primary
//!   crossing minimizing `|s1| + |s2|` over the infinite longitude-wrap sheet family `k * 2*pi`.
//! - Finite rhumb–rhumb segment intersection (`rhumb_segment_intersect_*` and
//!   `rhumb_segment_intersections_*`), returning either the first crossing (smallest `s1 >= 0`)
//!   or all crossings sorted by ascending `s1`.
//!
//! Supports WGS84 and arbitrary oblate (`f > 0`), spherical (`f == 0`), and prolate (`f < 0`)
//! ellipsoids with `|f| <= 0.01`.
//!
//! # Algorithm
//!
//! In unwrapped ellipsoidal Mercator coordinates `(Lambda, psi)`, every non-polar rhumb line
//! with constant azimuth `alpha` is an exact straight line with unit tangent `(sin(alpha), cos(alpha))`:
//!
//! - **Exact closed-form linear solve**: On sheet `k in Z`, the 2x2 system
//!   `s1 * t1 - s2 * t2 = dlam_0 + 2*pi*k`, `c1 * t1 - c2 * t2 = psi2 - psi1` has exact
//!   determinant `D = sin(alpha2 - alpha1)` (computed cancellation-free via `ang_diff`).
//! - **Provably optimal `O(1)` sheet selection**: For any oblique crossing at meridian arc
//!   coordinate `u(k) = R_q * mu(phi(psi_k))`, the objective
//!   `J(k) = |s1(k)| + |s2(k)| = |u(k) - u1| / |c1| + |u(k) - u2| / |c2|`
//!   is convex and piecewise linear in the strictly monotone sequence `u(k)`. Its global
//!   minimum over all `k in Z` therefore lies in the tiny `O(1)` neighborhood bracketing
//!   `psi = psi1`, `psi = psi2`, and (for equal-weight ties `|c1| == |c2|`) the symmetric
//!   midpoint `u = (u1 + u2) / 2`.
//! - **106-bit compensated sheet arithmetic + surface polish**: Eliminates cancellation on
//!   tightly wound multi-wrap spirals (`|k| >> 1`), evaluates cancellation-free arc lengths
//!   via Karney's divided-difference Clenshaw series, and applies bounded tangent-plane polish
//!   against [`rhumb_direct_ellipsoid_scalar`] for sub-nanometer surface agreement.
//!
//! # Semantics for Special & Degenerate Cases
//!
//! - **Parallel or coincident lines** (`|sin(azi2 - azi1)| <= 1e-12`):
//!   - Distinct non-opposite meridians (`sin(azi1) == sin(azi2) == 0`,
//!     `0 < |ang_diff(lon1, lon2)| < 180 deg`) intersect transversely at the poles (`+-90 deg`);
//!     unbounded queries return the closer pole minimizing `|s1| + |s2|` (North Pole on tie),
//!     and finite segment queries return each pole contained in both segments (`0..=2` hits).
//!   - Same meridian, opposite meridians (`|ang_diff| == 180 deg`), parallel or coincident
//!     parallels (`cos(azi1) == cos(azi2) == 0`), and parallel or coincident oblique loxodromes
//!     return `(NaN, NaN, NaN, NaN)` (or empty for segment queries).
//! - **Pole limits**: When a non-parallel oblique crossing falls within float64 polar rounding
//!   (`|psi| > 40`, i.e., `|lat|` indistinguishable from `+-90 deg`), the solver returns the
//!   exact finite-arc-length pole limit `(+-90.0, lon_pole, (+-Q - u1)/c1, (+-Q - u2)/c2)`
//!   (where `lon_pole` is the meridian longitude if one line is a meridian, else `0.0`).
//! - **Domain-invalid inputs** (`|lat| > 90`, non-finite inputs, `|f| > 0.01`, `a <= 0`, or
//!   zero-length finite segments) return `(NaN, NaN, NaN, NaN)` / empty.
//!
//! 100% safe Rust (`#![deny(unsafe_code)]`), `#![no_std]` + `libm` compatible, and `0-ULP`
//! `1T == MT` deterministic via [`crate::pool::ExecOpts`].

#[cfg(any(feature = "std", feature = "alloc"))]
use alloc::vec::Vec;
use core::f64::consts::{PI, TAU};
use core::ops::{Deref, Index};

use crate::constants::{
    C_PHI_CHI, C_PHI_CHI_EXACT, DEG2RAD, F_MAX, RAD2DEG, WGS84_F, eval_horner_n,
};
use crate::ellipsoid::EllipsoidParams;
use crate::math::{
    add_lon_wrap180, ang_diff, atan2d_lat, atan2d_wrap360, canon_zero, f_asinh, f_atan2, f_cos,
    f_hypot, f_rint, f_sin, f_sqrt, f_tan, sincosd, sincosd_lat, two_sum, wrap_lon180,
};
use crate::pool::{ExecOpts, run_with_opts};
use crate::rhumb::scalar::{
    convert_aux_cs, dclenshaw_eval6, dsinc_from_cs, rhumb_direct_ellipsoid_scalar,
    rhumb_inverse_ellipsoid_scalar,
};

/// Maximum number of hits stored in [`RhumbSegmentIntersections`] (stack-allocated, `#![no_std]`).
pub const MAX_RHUMB_SEGMENT_HITS: usize = 6;

/// Parallel / collinear sine threshold `|sin(azi2 - azi1)| <= 1e-12`.
const PARALLEL_TOL: f64 = 1e-12;
/// Meridian longitude collinearity tolerance (degrees).
const MERIDIAN_LON_TOL_DEG: f64 = 1e-12;
/// Residual acceptance ceiling (meters) for Earth-scale intersections.
const INTERSECT_RESIDUAL_MAX_M: f64 = 1e-6;
/// Scale-relative residual allowance for ultra-long multi-wrap spirals (`|s| >> 1e7 m`).
const SCALE_RESIDUAL_FACTOR: f64 = 1e-13;
/// Finite segment endpoint acceptance tolerance (meters).
const SEG_TOL_M: f64 = 1e-6;
/// Deduplication distance tolerance between hits (meters).
const DEDUP_TOL_M: f64 = 1e-5;
/// Relative cost tolerance for equal-weight tie-breaking (`|c1| == |c2|`).
const COST_TIE_REL_TOL: f64 = 1e-13;
/// Absolute cost tolerance (meters) for equal-weight tie-breaking.
const COST_TIE_ABS_TOL: f64 = 1e-7;
/// Maximum exact-precision integer sheet magnitude (`< 2^52`).
const MAX_SHEET_K: f64 = 4.5e15;
/// High part of `2 * pi` (`f64::TAU`).
const TWO_PI_HI: f64 = TAU;
/// Exact binary64 remainder `2 * pi - f64::TAU`.
const TWO_PI_LO: f64 = 2.449_293_598_294_706_4e-16;
/// Maximum finite isometric latitude magnitude (`tanh(40) == 1.0` in float64).
const MAX_FINITE_PSI: f64 = 40.0;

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

#[cfg(feature = "std")]
#[inline(always)]
fn f_atan(x: f64) -> f64 {
    x.atan()
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
#[inline(always)]
fn f_atan(x: f64) -> f64 {
    libm::atan(x)
}

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
#[inline(always)]
fn f_atan(_x: f64) -> f64 {
    0.0
}

#[cfg(feature = "std")]
#[inline(always)]
fn f_atanh(x: f64) -> f64 {
    x.atanh()
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
#[inline(always)]
fn f_atanh(x: f64) -> f64 {
    libm::atanh(x)
}

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
#[inline(always)]
fn f_atanh(_x: f64) -> f64 {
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

/// Error-free IEEE-754 binary64 product `a * b = hi + lo` (exact to 106 bits).
#[inline(always)]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let hi = a * b;
    let lo = f_fma(a, b, -hi);
    (hi, lo)
}

/// Compensated 106-bit product `coeff * (2 * pi) * k = (hi, lo)`.
#[inline(always)]
fn sheet_shift_hilo(coeff: f64, kf: f64) -> (f64, f64) {
    let (p_hi, p_err) = two_prod(coeff, TWO_PI_HI);
    let p_lo = p_err + coeff * TWO_PI_LO;
    let (s_hi, s_err) = two_prod(p_hi, kf);
    let s_lo = s_err + p_lo * kf;
    (s_hi, s_lo)
}

/// Compensated evaluation of `s * dpsi - c * (dlam0 + 2*pi*k)` retaining full 53-bit precision
/// even under catastrophic cancellation when `|k| >> 1`.
#[inline(always)]
fn eval_mercator_num(s: f64, dpsi: f64, c: f64, dlam0: f64, k: i64) -> f64 {
    let (p1_hi, p1_lo) = two_prod(s, dpsi);
    let (p2_hi, p2_lo) = two_prod(c, dlam0);
    let (a_hi, a_err) = two_sum(p1_hi, -p2_hi);
    let a_lo = a_err + (p1_lo - p2_lo);
    if k == 0 {
        return a_hi + a_lo;
    }
    let (sh_hi, sh_lo) = sheet_shift_hilo(c, k as f64);
    let (r_hi, r_err) = two_sum(a_hi, -sh_hi);
    r_hi + (r_err + a_lo - sh_lo)
}

/// Normalize `(y, x)` onto the unit circle.
#[inline(always)]
fn norm2(y: f64, x: f64) -> (f64, f64) {
    let r = f_hypot(y, x);
    if r == 0.0 { (0.0, 1.0) } else { (y / r, x / r) }
}

// ---------------------------------------------------------------------------
// Public Result Types
// ---------------------------------------------------------------------------

/// A single ellipsoidal rhumb–rhumb (loxodrome–loxodrome) intersection point.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RhumbHit {
    /// Intersection geodetic latitude in degrees (`[-90, 90]`, canonical `+0.0`).
    pub lat: f64,
    /// Intersection geodetic longitude in degrees (`[-180, 180)`, canonical `+0.0`).
    pub lon: f64,
    /// Signed arc length along the first rhumb line from its start point, in meters.
    pub s1: f64,
    /// Signed arc length along the second rhumb line from its start point, in meters.
    pub s2: f64,
}

impl RhumbHit {
    /// Sentinel all-`NaN` hit.
    pub const NAN: Self = Self {
        lat: f64::NAN,
        lon: f64::NAN,
        s1: f64::NAN,
        s2: f64::NAN,
    };

    /// Convert to the standard `(lat, lon, s1, s2)` 4-tuple.
    #[inline]
    pub const fn to_tuple(self) -> (f64, f64, f64, f64) {
        (self.lat, self.lon, self.s1, self.s2)
    }
}

/// Fixed-capacity stack-allocated list of all intersections between two finite rhumb
/// segments, sorted by ascending `s1`.
///
/// Two shortest finite rhumb segments (each spanning `|dlam| <= 180 deg`) can intersect `0`,
/// `1`, or `2` times (for example, opposing `180 deg` oblique segments touching at both
/// endpoints across the antimeridian, or two pole-to-pole meridians meeting at both poles).
/// Stored completely on the stack for `#![no_std]` support.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RhumbSegmentIntersections {
    hits: [RhumbHit; MAX_RHUMB_SEGMENT_HITS],
    len: usize,
}

impl RhumbSegmentIntersections {
    /// Empty intersection list (`len == 0`).
    pub const EMPTY: Self = Self {
        hits: [RhumbHit::NAN; MAX_RHUMB_SEGMENT_HITS],
        len: 0,
    };

    /// Number of intersections found (`0..=MAX_RHUMB_SEGMENT_HITS`).
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no intersection exists.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// View all hits in ascending `s1` order.
    #[inline]
    pub fn as_slice(&self) -> &[RhumbHit] {
        &self.hits[..self.len]
    }

    /// Return the first intersection (smallest `s1`), or `None` if disjoint/collinear.
    #[inline]
    pub fn first(&self) -> Option<RhumbHit> {
        if self.len > 0 {
            Some(self.hits[0])
        } else {
            None
        }
    }

    /// Return the `idx`-th hit in ascending `s1` order, or `None` if out of bounds.
    #[inline]
    pub fn get(&self, idx: usize) -> Option<RhumbHit> {
        if idx < self.len {
            Some(self.hits[idx])
        } else {
            None
        }
    }

    /// Collect all hits into a `Vec<RhumbHit>` (requires `alloc` or `std`).
    #[cfg(any(feature = "std", feature = "alloc"))]
    #[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
    #[inline]
    pub fn to_vec(&self) -> Vec<RhumbHit> {
        self.as_slice().to_vec()
    }
}

impl Default for RhumbSegmentIntersections {
    #[inline]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Deref for RhumbSegmentIntersections {
    type Target = [RhumbHit];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl AsRef<[RhumbHit]> for RhumbSegmentIntersections {
    #[inline]
    fn as_ref(&self) -> &[RhumbHit] {
        self.as_slice()
    }
}

impl Index<usize> for RhumbSegmentIntersections {
    type Output = RhumbHit;

    #[inline]
    fn index(&self, idx: usize) -> &Self::Output {
        &self.as_slice()[idx]
    }
}

/// Owned iterator over [`RhumbSegmentIntersections`].
#[derive(Clone, Debug)]
pub struct RhumbSegmentIntersectionsIter {
    inner: RhumbSegmentIntersections,
    idx: usize,
}

impl Iterator for RhumbSegmentIntersectionsIter {
    type Item = RhumbHit;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.idx < self.inner.len {
            let item = self.inner.hits[self.idx];
            self.idx += 1;
            Some(item)
        } else {
            None
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.inner.len - self.idx;
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for RhumbSegmentIntersectionsIter {}

impl IntoIterator for RhumbSegmentIntersections {
    type Item = RhumbHit;
    type IntoIter = RhumbSegmentIntersectionsIter;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        RhumbSegmentIntersectionsIter {
            inner: self,
            idx: 0,
        }
    }
}

impl<'a> IntoIterator for &'a RhumbSegmentIntersections {
    type Item = &'a RhumbHit;
    type IntoIter = core::slice::Iter<'a, RhumbHit>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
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

/// Exact rectifying latitude `mu(phi)` in radians `[-pi/2, pi/2]`, plus exact pole distances
/// `(dist_n, dist_s)` matching `rhumb_direct_ellipsoid_scalar`.
#[inline]
fn mu_and_pole_dists_from_sc(y_phi: f64, x_phi: f64, ell: &EllipsoidParams) -> (f64, f64, f64) {
    let (y_mu, x_mu) = if ell.is_sphere {
        (y_phi, x_phi)
    } else {
        let c2 = (x_phi - y_phi) * (x_phi + y_phi);
        let xy = x_phi * y_phi;
        convert_aux_cs(&ell.c_mu_phi, y_phi, x_phi, c2, xy)
    };
    let mu = f_atan2(y_mu, x_mu);
    let colat = f_atan2(x_mu, y_mu.abs());
    let (dist_n, dist_s) = if y_mu >= 0.0 {
        (colat, PI - colat)
    } else {
        (PI - colat, colat)
    };
    (mu, dist_n, dist_s)
}

/// Exact closed-form, pole-safe isometric latitude `psi(phi)` from geodetic `(sin(phi), cos(phi))`.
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

/// Compute `psi(phi(mu))` for a rectifying latitude `mu` in `(-pi/2, pi/2)`.
#[inline]
fn psi_from_mu_rad(mu: f64, ell: &EllipsoidParams) -> f64 {
    let ym = f_sin(mu);
    let xm = f_cos(mu).max(0.0);
    if ell.is_sphere {
        return psi_exact_from_sc(ym, xm, ell);
    }
    let c2 = (xm - ym) * (xm + ym);
    let xy = xm * ym;
    let (yp, xp) = convert_aux_cs(&ell.c_phi_mu, ym, xm, c2, xy);
    psi_exact_from_sc(yp, xp, ell)
}

/// Cancellation-free `(phi12, mu12, psi12)` from geodetic state 1 to geodetic state 2.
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

/// Exact closed-form inverse rhumb `(azi_deg, s12_m)` for a finite rhumb segment.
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

/// Well-conditioned exact signed rhumb arc length from `(y1, x1)` to `(y2, x2)` along
/// unwrapped longitude span `dlam` (rad) and unit azimuth `(s_u, c_u)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_s_rhumb_well_conditioned(
    y1: f64,
    x1: f64,
    c2_1: f64,
    xy1: f64,
    s_u: f64,
    c_u: f64,
    y2: f64,
    x2: f64,
    dlam: f64,
    ell: &EllipsoidParams,
) -> f64 {
    let (phi12, mu12, psi12) = diff_mu_psi_from_sc(y1, x1, c2_1, xy1, y2, x2, ell);
    if c_u == 0.0 {
        let r_mid = 0.5 * (parallel_radius_sc(y1, x1, ell) + parallel_radius_sc(y2, x2, ell));
        return (r_mid * dlam) / s_u;
    }
    if s_u == 0.0 || !psi12.is_finite() {
        return (ell.rq * mu12) / c_u;
    }
    if phi12.abs() < 1e-12 || psi12 == 0.0 {
        if c_u.abs() >= s_u.abs() {
            return (ell.rq * mu12) / c_u;
        }
        let r_mid = 0.5 * (parallel_radius_sc(y1, x1, ell) + parallel_radius_sc(y2, x2, ell));
        return (r_mid * dlam) / s_u;
    }
    let r_bar = ell.rq * (mu12 / psi12).abs();
    let r_par2 = parallel_radius_sc(y2, x2, ell);
    if r_bar >= 2.0 * r_par2 * (s_u * s_u) {
        (ell.rq * mu12) / c_u
    } else {
        ell.rq * (mu12 / psi12) * (dlam / s_u)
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

/// Residual threshold allowing float64 1-ULP quantization on ultra-long spirals.
#[inline]
fn residual_limit(s1: f64, s2: f64) -> f64 {
    INTERSECT_RESIDUAL_MAX_M.max(SCALE_RESIDUAL_FACTOR * (s1.abs() + s2.abs()))
}

// ---------------------------------------------------------------------------
// Candidate Collector (Unbounded & Finite Segment)
// ---------------------------------------------------------------------------

#[allow(clippy::large_enum_variant)]
enum CollectMode {
    Unbounded {
        best_cost: f64,
        best_max_s: f64,
        best_hit: Option<RhumbHit>,
    },
    Segment {
        len1: f64,
        len2: f64,
        hits: [RhumbHit; MAX_RHUMB_SEGMENT_HITS],
        res: [f64; MAX_RHUMB_SEGMENT_HITS],
        len: usize,
    },
}

impl CollectMode {
    #[inline]
    fn unbounded() -> Self {
        Self::Unbounded {
            best_cost: f64::INFINITY,
            best_max_s: f64::INFINITY,
            best_hit: None,
        }
    }

    #[inline]
    fn segment(len1: f64, len2: f64) -> Self {
        Self::Segment {
            len1,
            len2,
            hits: [RhumbHit::NAN; MAX_RHUMB_SEGMENT_HITS],
            res: [f64::INFINITY; MAX_RHUMB_SEGMENT_HITS],
            len: 0,
        }
    }

    #[inline]
    fn is_segment(&self) -> bool {
        matches!(self, Self::Segment { .. })
    }

    /// Record a pole intersection `(lat_pole, lon_pole, s1, s2)` directly (verified against
    /// exact pole arc lengths).
    #[inline]
    fn record_pole(&mut self, lat_pole: f64, lon_pole: f64, mut s1: f64, mut s2: f64) {
        if !(s1.is_finite() && s2.is_finite()) {
            return;
        }
        if let Self::Segment { len1, len2, .. } = *self {
            if s1 < -SEG_TOL_M || s1 > len1 + SEG_TOL_M || s2 < -SEG_TOL_M || s2 > len2 + SEG_TOL_M
            {
                return;
            }
            s1 = s1.clamp(0.0, len1);
            s2 = s2.clamp(0.0, len2);
        }
        let hit = RhumbHit {
            lat: lat_pole,
            lon: wrap_lon180(lon_pole),
            s1: canon_zero(s1),
            s2: canon_zero(s2),
        };
        self.insert_hit(hit, 0.0);
    }

    /// Polish (when well-conditioned and single-wrap), verify surface agreement against
    /// `rhumb_direct_ellipsoid_scalar`, enforce segment bounds, and insert candidate hit.
    #[allow(clippy::too_many_arguments)]
    fn try_record(
        &mut self,
        lat1: f64,
        lon1: f64,
        azi1: f64,
        s1_u: f64,
        c1_u: f64,
        lat2: f64,
        lon2: f64,
        azi2: f64,
        s2_u: f64,
        c2_u: f64,
        det: f64,
        mut s1: f64,
        mut s2: f64,
        fallback_lat: f64,
        fallback_lon: f64,
        allow_polish: bool,
        ell: &EllipsoidParams,
    ) {
        if !(s1.is_finite() && s2.is_finite()) {
            return;
        }

        if let Self::Segment { len1, len2, .. } = *self
            && (s1 < -10.0 * SEG_TOL_M - 1.0
                || s1 > len1 + 10.0 * SEG_TOL_M + 1.0
                || s2 < -10.0 * SEG_TOL_M - 1.0
                || s2 > len2 + 10.0 * SEG_TOL_M + 1.0)
        {
            return;
        }

        let (mut p1_lat, mut p1_lon) = rhumb_direct_ellipsoid_scalar(lat1, lon1, azi1, s1, ell);
        let (mut p2_lat, mut p2_lon) = rhumb_direct_ellipsoid_scalar(lat2, lon2, azi2, s2, ell);

        // Handle exact poles where an oblique rhumb has indeterminate longitude.
        if p1_lat.abs() == 90.0 && p2_lat == p1_lat {
            let lon_p = if p1_lon.is_finite() {
                p1_lon
            } else if p2_lon.is_finite() {
                p2_lon
            } else {
                0.0
            };
            self.record_pole(p1_lat, lon_p, s1, s2);
            return;
        }

        let mut d_res = if p1_lat.is_finite()
            && p1_lon.is_finite()
            && p2_lat.is_finite()
            && p2_lon.is_finite()
        {
            let (mut a12, mut d) =
                rhumb_inverse_ellipsoid_scalar(p1_lat, p1_lon, p2_lat, p2_lon, ell);
            if !d.is_finite() {
                return;
            }

            // Bounded 2-D tangent-plane Newton polish against `rhumb_direct_ellipsoid_scalar`
            // on single-wrap transverse crossings. Multi-wrap spirals (`|s| > 2e7 m`) keep
            // the exact 106-bit Mercator closed form to avoid longitudinal ULP amplification.
            if allow_polish
                && det.abs() > 1e-6
                && s1.abs() <= 2e7
                && s2.abs() <= 2e7
                && d > 1e-10
                && p1_lat.abs() < 89.999_999
                && p2_lat.abs() < 89.999_999
            {
                for _ in 0..4 {
                    let (sa12, ca12) = sincosd(a12);
                    let px = d * sa12;
                    let py = d * ca12;
                    let ds1 = (s2_u * py - c2_u * px) / det;
                    let ds2 = (s1_u * py - c1_u * px) / det;
                    if !(ds1.is_finite() && ds2.is_finite()) {
                        break;
                    }
                    let max_step = 10.0 * d / det.abs() + 1.0;
                    if ds1.abs() > max_step || ds2.abs() > max_step {
                        break;
                    }
                    let s1_n = s1 + ds1;
                    let s2_n = s2 + ds2;
                    let (la1_n, lo1_n) = rhumb_direct_ellipsoid_scalar(lat1, lon1, azi1, s1_n, ell);
                    let (la2_n, lo2_n) = rhumb_direct_ellipsoid_scalar(lat2, lon2, azi2, s2_n, ell);
                    if !(la1_n.is_finite()
                        && lo1_n.is_finite()
                        && la2_n.is_finite()
                        && lo2_n.is_finite())
                    {
                        break;
                    }
                    let (a12_n, d_n) =
                        rhumb_inverse_ellipsoid_scalar(la1_n, lo1_n, la2_n, lo2_n, ell);
                    if !d_n.is_finite() || d_n >= d {
                        break;
                    }
                    s1 = s1_n;
                    s2 = s2_n;
                    p1_lat = la1_n;
                    p1_lon = lo1_n;
                    p2_lat = la2_n;
                    p2_lon = lo2_n;
                    a12 = a12_n;
                    d = d_n;
                    if d <= 1e-10 {
                        break;
                    }
                }
            }
            d
        } else {
            // Ultra-long spiral where `rhumb_direct` overflowed or lost precision;
            // fall back to exact Mercator closed form when finite.
            if !(fallback_lat.is_finite() && fallback_lon.is_finite()) {
                return;
            }
            0.0
        };

        let max_res = residual_limit(s1, s2);
        if d_res > max_res {
            // On multi-wrap near-parallel spirals, `rhumb_direct` amplifies 1-ULP in `s`
            // by `|tan(azi)|`. Accept if the exact Mercator closed-form point is valid and
            // either `s1` or `s2` is multi-wrap (`> 2e7 m`).
            if !(fallback_lat.is_finite()
                && fallback_lon.is_finite()
                && (s1.abs() > 2e7 || s2.abs() > 2e7))
            {
                return;
            }
            d_res = 0.0;
        }

        if let Self::Segment { len1, len2, .. } = *self {
            if s1 < -SEG_TOL_M || s1 > len1 + SEG_TOL_M || s2 < -SEG_TOL_M || s2 > len2 + SEG_TOL_M
            {
                return;
            }
            s1 = s1.clamp(0.0, len1);
            s2 = s2.clamp(0.0, len2);
        }

        let (hit_lat, hit_lon) = if p1_lat.is_finite()
            && p1_lon.is_finite()
            && p2_lat.is_finite()
            && p2_lon.is_finite()
            && s1.abs() <= 2e7
            && s2.abs() <= 2e7
        {
            if s1.abs() <= s2.abs() {
                (canon_zero(p1_lat), wrap_lon180(p1_lon))
            } else {
                (canon_zero(p2_lat), wrap_lon180(p2_lon))
            }
        } else {
            (canon_zero(fallback_lat), wrap_lon180(fallback_lon))
        };

        let hit = RhumbHit {
            lat: hit_lat,
            lon: hit_lon,
            s1: canon_zero(s1),
            s2: canon_zero(s2),
        };
        self.insert_hit(hit, d_res);
    }

    #[inline]
    fn insert_hit(&mut self, hit: RhumbHit, d_res: f64) {
        match self {
            Self::Unbounded {
                best_cost,
                best_max_s,
                best_hit,
            } => {
                let cost = hit.s1.abs() + hit.s2.abs();
                let max_s = hit.s1.abs().max(hit.s2.abs());
                let tie_tol = COST_TIE_ABS_TOL.max(COST_TIE_REL_TOL * cost.max(*best_cost));
                let better = if best_hit.is_none() || cost + tie_tol < *best_cost {
                    true
                } else if *best_cost + tie_tol < cost {
                    false
                } else if max_s + tie_tol < *best_max_s {
                    // Equal-weight tie (`|c1| == |c2|`): prefer symmetric midpoint (smaller max(|s1|,|s2|))
                    true
                } else if *best_max_s + tie_tol < max_s {
                    false
                } else if let Some(prev) = *best_hit {
                    // Final deterministic tie-break: higher latitude (North over South), then smaller |lon|
                    if hit.lat != prev.lat {
                        hit.lat > prev.lat
                    } else {
                        hit.lon.abs() < prev.lon.abs()
                    }
                } else {
                    true
                };
                if better {
                    *best_cost = cost;
                    *best_max_s = max_s;
                    *best_hit = Some(hit);
                }
            }
            Self::Segment { hits, res, len, .. } => {
                for i in 0..*len {
                    if (hits[i].s1 - hit.s1).abs() <= DEDUP_TOL_M
                        && (hits[i].s2 - hit.s2).abs() <= DEDUP_TOL_M
                    {
                        if d_res < res[i] {
                            hits[i] = hit;
                            res[i] = d_res;
                        }
                        return;
                    }
                }
                if *len < MAX_RHUMB_SEGMENT_HITS {
                    hits[*len] = hit;
                    res[*len] = d_res;
                    *len += 1;
                }
            }
        }
    }

    #[inline]
    fn finish_unbounded(self) -> (f64, f64, f64, f64) {
        match self {
            Self::Unbounded {
                best_hit: Some(h), ..
            } => h.to_tuple(),
            _ => (f64::NAN, f64::NAN, f64::NAN, f64::NAN),
        }
    }

    #[inline]
    fn finish_segment(self) -> RhumbSegmentIntersections {
        match self {
            Self::Segment { mut hits, len, .. } => {
                // Insertion sort by ascending s1 (tie-break by ascending s2)
                for i in 1..len {
                    let key = hits[i];
                    let mut j = i;
                    while j > 0
                        && (hits[j - 1].s1 > key.s1
                            || (hits[j - 1].s1 == key.s1 && hits[j - 1].s2 > key.s2))
                    {
                        hits[j] = hits[j - 1];
                        j -= 1;
                    }
                    hits[j] = key;
                }
                RhumbSegmentIntersections { hits, len }
            }
            Self::Unbounded { .. } => RhumbSegmentIntersections::EMPTY,
        }
    }
}

// ---------------------------------------------------------------------------
// Core Solver (Shared by Unbounded & Finite Segment Paths)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn solve_pair_core(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    lat2: f64,
    lon2: f64,
    azi2: f64,
    ell: &EllipsoidParams,
    c_phi_chi: &[f64; 6],
    collector: &mut CollectMode,
) {
    let lon1_w = wrap_lon180(lon1);
    let lon2_w = wrap_lon180(lon2);
    let (s1_u, c1_u) = sincosd(azi1);
    let (s2_u, c2_u) = sincosd(azi2);
    let (y1, x1) = sincosd_lat(lat1);
    let (y2, x2) = sincosd_lat(lat2);
    let (mu1, dist1_n, dist1_s) = mu_and_pole_dists_from_sc(y1, x1, ell);
    let (mu2, dist2_n, dist2_s) = mu_and_pole_dists_from_sc(y2, x2, ell);

    // -----------------------------------------------------------------------
    // Case 1: Both meridians (`s1 == 0` and `s2 == 0`)
    // -----------------------------------------------------------------------
    if s1_u == 0.0 && s2_u == 0.0 {
        let dlon = ang_diff(lon1_w, lon2_w).abs();
        // Same meridian or opposite meridians (tangent/collinear at poles) -> disjoint/collinear
        if dlon <= MERIDIAN_LON_TOL_DEG || (180.0 - dlon).abs() <= MERIDIAN_LON_TOL_DEG {
            return;
        }
        // Distinct non-opposite meridians cross transversely at North Pole (+90) and South Pole (-90)
        let s1_n = c1_u * (ell.rq * dist1_n);
        let s2_n = c2_u * (ell.rq * dist2_n);
        collector.record_pole(90.0, lon1_w, s1_n, s2_n);

        let s1_s = -c1_u * (ell.rq * dist1_s);
        let s2_s = -c2_u * (ell.rq * dist2_s);
        collector.record_pole(-90.0, lon1_w, s1_s, s2_s);
        return;
    }

    // -----------------------------------------------------------------------
    // Case 2: Both parallels (`c1 == 0` and `c2 == 0`) -> always disjoint or coincident
    // -----------------------------------------------------------------------
    if c1_u == 0.0 && c2_u == 0.0 {
        return;
    }

    // -----------------------------------------------------------------------
    // Case 3: Pole-anchored non-meridional rhumb(s)
    // -----------------------------------------------------------------------
    if (lat1.abs() == 90.0 && s1_u != 0.0) || (lat2.abs() == 90.0 && s2_u != 0.0) {
        // Non-meridional rhumb anchored at a pole only exists at s == 0 (that pole).
        // It intersects a meridian at that pole; against another non-meridional rhumb
        // the azimuth at the pole is degenerate -> NaN.
        if lat1.abs() == 90.0 && s1_u != 0.0 && s2_u == 0.0 {
            let s2_p = if lat1 > 0.0 {
                c2_u * (ell.rq * dist2_n)
            } else {
                -c2_u * (ell.rq * dist2_s)
            };
            collector.record_pole(lat1, lon2_w, 0.0, s2_p);
        } else if lat2.abs() == 90.0 && s2_u != 0.0 && s1_u == 0.0 {
            let s1_p = if lat2 > 0.0 {
                c1_u * (ell.rq * dist1_n)
            } else {
                -c1_u * (ell.rq * dist1_s)
            };
            collector.record_pole(lat2, lon1_w, s1_p, 0.0);
        }
        return;
    }

    // Cancellation-free determinant D = sin(azi2 - azi1)
    let dazi = ang_diff(azi1, azi2);
    let (det, _) = sincosd(dazi);
    if det.abs() <= PARALLEL_TOL {
        return;
    }

    // -----------------------------------------------------------------------
    // Case 4: Exact parallel vs meridian (`c1 == 0, s2 == 0` or `s1 == 0, c2 == 0`)
    // -----------------------------------------------------------------------
    if c1_u == 0.0 && s2_u == 0.0 {
        let r_par = parallel_radius_sc(y1, x1, ell);
        let dlam = ang_diff(lon1_w, lon2_w) * DEG2RAD;
        let s1_base = s1_u * r_par * dlam;
        let c2_2 = (x2 - y2) * (x2 + y2);
        let xy2 = x2 * y2;
        let (_, mu21, _) = diff_mu_psi_from_sc(y2, x2, c2_2, xy2, y1, x1, ell);
        let s2 = (ell.rq * mu21) / c2_u;
        if collector.is_segment() {
            let circ = TAU * r_par;
            for shift in [0.0, circ, -circ] {
                collector.try_record(
                    lat1,
                    lon1_w,
                    azi1,
                    s1_u,
                    c1_u,
                    lat2,
                    lon2_w,
                    azi2,
                    s2_u,
                    c2_u,
                    det,
                    s1_base + shift,
                    s2,
                    lat1,
                    lon2_w,
                    false,
                    ell,
                );
            }
        } else {
            collector.try_record(
                lat1, lon1_w, azi1, s1_u, c1_u, lat2, lon2_w, azi2, s2_u, c2_u, det, s1_base, s2,
                lat1, lon2_w, false, ell,
            );
        }
        return;
    }

    if s1_u == 0.0 && c2_u == 0.0 {
        let r_par = parallel_radius_sc(y2, x2, ell);
        let dlam = ang_diff(lon2_w, lon1_w) * DEG2RAD;
        let s2_base = s2_u * r_par * dlam;
        let c2_1 = (x1 - y1) * (x1 + y1);
        let xy1 = x1 * y1;
        let (_, mu12, _) = diff_mu_psi_from_sc(y1, x1, c2_1, xy1, y2, x2, ell);
        let s1 = (ell.rq * mu12) / c1_u;
        if collector.is_segment() {
            let circ = TAU * r_par;
            for shift in [0.0, circ, -circ] {
                collector.try_record(
                    lat1,
                    lon1_w,
                    azi1,
                    s1_u,
                    c1_u,
                    lat2,
                    lon2_w,
                    azi2,
                    s2_u,
                    c2_u,
                    det,
                    s1,
                    s2_base + shift,
                    lat2,
                    lon1_w,
                    false,
                    ell,
                );
            }
        } else {
            collector.try_record(
                lat1, lon1_w, azi1, s1_u, c1_u, lat2, lon2_w, azi2, s2_u, c2_u, det, s1, s2_base,
                lat2, lon1_w, false, ell,
            );
        }
        return;
    }

    // -----------------------------------------------------------------------
    // Case 5: Exact parallel vs oblique (`c1 == 0` or `c2 == 0`)
    // Unique latitude crossing along the oblique line!
    // -----------------------------------------------------------------------
    if c1_u == 0.0 {
        let c2_2 = (x2 - y2) * (x2 + y2);
        let xy2 = x2 * y2;
        let (_, mu21, psi21) = diff_mu_psi_from_sc(y2, x2, c2_2, xy2, y1, x1, ell);
        let dlam2 = psi21 * (s2_u / c2_u);
        if !dlam2.is_finite() {
            return;
        }
        let lon_x = add_lon_wrap180(lon2_w, dlam2 * RAD2DEG);
        let s2 = (ell.rq * mu21) / c2_u;
        let r_par = parallel_radius_sc(y1, x1, ell);
        let dlam1 = ang_diff(lon1_w, lon_x) * DEG2RAD;
        let s1_base = s1_u * r_par * dlam1;
        if collector.is_segment() {
            let circ = TAU * r_par;
            for shift in [0.0, circ, -circ] {
                collector.try_record(
                    lat1,
                    lon1_w,
                    azi1,
                    s1_u,
                    c1_u,
                    lat2,
                    lon2_w,
                    azi2,
                    s2_u,
                    c2_u,
                    det,
                    s1_base + shift,
                    s2,
                    lat1,
                    lon_x,
                    true,
                    ell,
                );
            }
        } else {
            collector.try_record(
                lat1, lon1_w, azi1, s1_u, c1_u, lat2, lon2_w, azi2, s2_u, c2_u, det, s1_base, s2,
                lat1, lon_x, true, ell,
            );
        }
        return;
    }

    if c2_u == 0.0 {
        let c2_1 = (x1 - y1) * (x1 + y1);
        let xy1 = x1 * y1;
        let (_, mu12, psi12) = diff_mu_psi_from_sc(y1, x1, c2_1, xy1, y2, x2, ell);
        let dlam1 = psi12 * (s1_u / c1_u);
        if !dlam1.is_finite() {
            return;
        }
        let lon_x = add_lon_wrap180(lon1_w, dlam1 * RAD2DEG);
        let s1 = (ell.rq * mu12) / c1_u;
        let r_par = parallel_radius_sc(y2, x2, ell);
        let dlam2 = ang_diff(lon2_w, lon_x) * DEG2RAD;
        let s2_base = s2_u * r_par * dlam2;
        if collector.is_segment() {
            let circ = TAU * r_par;
            for shift in [0.0, circ, -circ] {
                collector.try_record(
                    lat1,
                    lon1_w,
                    azi1,
                    s1_u,
                    c1_u,
                    lat2,
                    lon2_w,
                    azi2,
                    s2_u,
                    c2_u,
                    det,
                    s1,
                    s2_base + shift,
                    lat2,
                    lon_x,
                    true,
                    ell,
                );
            }
        } else {
            collector.try_record(
                lat1, lon1_w, azi1, s1_u, c1_u, lat2, lon2_w, azi2, s2_u, c2_u, det, s1, s2_base,
                lat2, lon_x, true, ell,
            );
        }
        return;
    }

    // -----------------------------------------------------------------------
    // Case 6: Meridian vs Oblique (`s1 == 0` or `s2 == 0`)
    // Infinite family of crossings along the meridian; J(k) = |u-u_m| + |u-u_o|/|c_o|
    // has weight 1/|c_o| > 1, so global minimum strictly brackets u = u_o (k in {-1, 0, +1}).
    // -----------------------------------------------------------------------
    if s1_u == 0.0 || s2_u == 0.0 {
        let m_is_1 = s1_u == 0.0;
        let (lon_m, ym, xm, c_m, dist_m_n, dist_m_s) = if m_is_1 {
            (lon1_w, y1, x1, c1_u, dist1_n, dist1_s)
        } else {
            (lon2_w, y2, x2, c2_u, dist2_n, dist2_s)
        };
        let (lon_o, yo, xo, s_o, c_o, dist_o_n, dist_o_s) = if m_is_1 {
            (lon2_w, y2, x2, s2_u, c2_u, dist2_n, dist2_s)
        } else {
            (lon1_w, y1, x1, s1_u, c1_u, dist1_n, dist1_s)
        };

        let c2_m = (xm - ym) * (xm + ym);
        let xym = xm * ym;
        let c2_o = (xo - yo) * (xo + yo);
        let xyo = xo * yo;
        let psi_o = psi_exact_from_sc(yo, xo, ell);
        let dlam0 = ang_diff(lon_o, lon_m) * DEG2RAD;
        let cot_o = c_o / s_o;

        let mut ks = [0i64; 16];
        let mut nk = 0usize;
        if collector.is_segment() {
            for k in -2..=2 {
                push_unique_i64(&mut ks, &mut nk, k);
            }
        } else {
            for k in -2..=2 {
                push_unique_i64(&mut ks, &mut nk, k);
            }
            if xm > 0.0 {
                let psi_m = psi_exact_from_sc(ym, xm, ell);
                if psi_m.is_finite() {
                    let km_f = ((psi_m - psi_o) / cot_o - dlam0) / TAU;
                    if let Some(km) = to_sheet_i64(km_f) {
                        for dk in -2..=2 {
                            push_unique_i64(&mut ks, &mut nk, km.saturating_add(dk));
                        }
                    }
                }
            }
        }

        let mut tried_n_pole = false;
        let mut tried_s_pole = false;
        for &k in &ks[..nk] {
            let kf = k as f64;
            let (sh_hi, sh_lo) = sheet_shift_hilo(1.0, kf);
            let (dl_hi, dl_err) = two_sum(dlam0, sh_hi);
            let dlam_k = dl_hi + (dl_err + sh_lo);
            let psi_k = psi_o + cot_o * dlam_k;
            let Some((lat_k, yk, xk)) = psi_to_geodetic(psi_k, ell, c_phi_chi) else {
                if psi_k.is_finite() {
                    let is_n = psi_k > 0.0;
                    if (is_n && !tried_n_pole) || (!is_n && !tried_s_pole) {
                        if is_n {
                            tried_n_pole = true;
                        } else {
                            tried_s_pole = true;
                        }
                        let (s_m_p, s_o_p, lat_p) = if is_n {
                            (c_m * (ell.rq * dist_m_n), (ell.rq * dist_o_n) / c_o, 90.0)
                        } else {
                            (
                                -c_m * (ell.rq * dist_m_s),
                                -(ell.rq * dist_o_s) / c_o,
                                -90.0,
                            )
                        };
                        let (s1_p, s2_p) = if m_is_1 {
                            (s_m_p, s_o_p)
                        } else {
                            (s_o_p, s_m_p)
                        };
                        collector.record_pole(lat_p, lon_m, s1_p, s2_p);
                    }
                }
                continue;
            };
            let (_, mu_m, _) = diff_mu_psi_from_sc(ym, xm, c2_m, xym, yk, xk, ell);
            let s_m = (ell.rq * mu_m) / c_m;
            let s_o_len =
                compute_s_rhumb_well_conditioned(yo, xo, c2_o, xyo, s_o, c_o, yk, xk, dlam_k, ell);
            let (s1_val, s2_val) = if m_is_1 {
                (s_m, s_o_len)
            } else {
                (s_o_len, s_m)
            };
            collector.try_record(
                lat1, lon1_w, azi1, s1_u, c1_u, lat2, lon2_w, azi2, s2_u, c2_u, det, s1_val,
                s2_val, lat_k, lon_m, true, ell,
            );
        }
        return;
    }

    // -----------------------------------------------------------------------
    // Case 7: General Oblique vs Oblique (`s1 != 0, c1 != 0, s2 != 0, c2 != 0`)
    // -----------------------------------------------------------------------
    // Exact coincident origin fast path (already verified non-parallel: |det| > PARALLEL_TOL)
    if lat1 == lat2 && ang_diff(lon1_w, lon2_w) == 0.0 && !collector.is_segment() {
        collector.try_record(
            lat1, lon1_w, azi1, s1_u, c1_u, lat2, lon2_w, azi2, s2_u, c2_u, det, 0.0, 0.0, lat1,
            lon1_w, false, ell,
        );
        return;
    }

    let c2_1 = (x1 - y1) * (x1 + y1);
    let xy1 = x1 * y1;
    let c2_2 = (x2 - y2) * (x2 + y2);
    let xy2 = x2 * y2;

    let psi1 = psi_exact_from_sc(y1, x1, ell);
    let psi2 = psi_exact_from_sc(y2, x2, ell);
    let phi12 = f_atan2(y2 * x1 - x2 * y1, x2 * x1 + y2 * y1);
    let dpsi = psi_diff_exact_from_sc(y1, x1, y2, x2, phi12, ell);
    let dlam0 = ang_diff(lon1_w, lon2_w) * DEG2RAD;

    let mut ks = [0i64; 32];
    let mut nk = 0usize;

    if collector.is_segment() {
        // Shortest finite rhumb segments span |dlam| <= pi each, so overlapping sheets
        // are mathematically confined to k in {-2, -1, 0, +1, +2}.
        for k in -2..=2 {
            push_unique_i64(&mut ks, &mut nk, k);
        }
    } else {
        // Always check sheets near 0
        for k in -2..=2 {
            push_unique_i64(&mut ks, &mut nk, k);
        }
        // Sheet where psi(k) == psi1 (minimizer when |c1| < |c2|)
        let k1_f = ((s2_u / c2_u) * dpsi - dlam0) / TAU;
        if let Some(k1) = to_sheet_i64(k1_f) {
            for dk in -2..=2 {
                push_unique_i64(&mut ks, &mut nk, k1.saturating_add(dk));
            }
        }
        // Sheet where psi(k) == psi2 (minimizer when |c2| < |c1|)
        let k2_f = ((s1_u / c1_u) * dpsi - dlam0) / TAU;
        if let Some(k2) = to_sheet_i64(k2_f) {
            for dk in -2..=2 {
                push_unique_i64(&mut ks, &mut nk, k2.saturating_add(dk));
            }
        }
        // Sheet where u(k) == (u1 + u2) / 2 (symmetric tie-breaker when |c1| == |c2|)
        let mu_mid = 0.5 * (mu1 + mu2);
        let psi_mid = psi_from_mu_rad(mu_mid, ell);
        if psi_mid.is_finite() {
            let k_mid_f =
                ((s1_u / c1_u) * (psi_mid - psi1) - (s2_u / c2_u) * (psi_mid - psi2) - dlam0) / TAU;
            if let Some(km) = to_sheet_i64(k_mid_f) {
                for dk in -2..=2 {
                    push_unique_i64(&mut ks, &mut nk, km.saturating_add(dk));
                }
            }
        }
    }

    let mut tried_n_pole = false;
    let mut tried_s_pole = false;

    for &k in &ks[..nk] {
        let num1 = eval_mercator_num(s2_u, dpsi, c2_u, dlam0, k);
        let num2 = eval_mercator_num(s1_u, dpsi, c1_u, dlam0, k);
        let t1 = num1 / det;
        let t2 = num2 / det;
        if !(t1.is_finite() && t2.is_finite()) {
            continue;
        }
        let dpsi1 = c1_u * t1;
        let dpsi2 = c2_u * t2;
        // Pick the smaller delta to minimize floating-point drift from the nearer origin
        let psi_k = if dpsi1.abs() <= dpsi2.abs() {
            psi1 + dpsi1
        } else {
            psi2 + dpsi2
        };

        let Some((lat_k, yk, xk)) = psi_to_geodetic(psi_k, ell, c_phi_chi) else {
            if !collector.is_segment() && psi_k.is_finite() {
                let is_n = psi_k > 0.0;
                if (is_n && !tried_n_pole) || (!is_n && !tried_s_pole) {
                    if is_n {
                        tried_n_pole = true;
                    } else {
                        tried_s_pole = true;
                    }
                    let (s1_p, s2_p, lat_p) = if is_n {
                        ((ell.rq * dist1_n) / c1_u, (ell.rq * dist2_n) / c2_u, 90.0)
                    } else {
                        (
                            -(ell.rq * dist1_s) / c1_u,
                            -(ell.rq * dist2_s) / c2_u,
                            -90.0,
                        )
                    };
                    collector.record_pole(lat_p, 0.0, s1_p, s2_p);
                }
            }
            continue;
        };

        let dlam1 = s1_u * t1;
        let dlam2 = s2_u * t2;
        // Use the line with fewer longitude wraps to avoid wrap amplification in lon_k
        let lon_k = if dlam1.abs() <= dlam2.abs() {
            add_lon_wrap180(lon1_w, dlam1 * RAD2DEG)
        } else {
            add_lon_wrap180(lon2_w, dlam2 * RAD2DEG)
        };

        let s1_val =
            compute_s_rhumb_well_conditioned(y1, x1, c2_1, xy1, s1_u, c1_u, yk, xk, dlam1, ell);
        let s2_val =
            compute_s_rhumb_well_conditioned(y2, x2, c2_2, xy2, s2_u, c2_u, yk, xk, dlam2, ell);

        collector.try_record(
            lat1, lon1_w, azi1, s1_u, c1_u, lat2, lon2_w, azi2, s2_u, c2_u, det, s1_val, s2_val,
            lat_k, lon_k, true, ell,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_unbounded_core(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    lat2: f64,
    lon2: f64,
    azi2: f64,
    ell: &EllipsoidParams,
    c_phi_chi: &[f64; 6],
) -> (f64, f64, f64, f64) {
    if !(ell_is_valid(ell)
        && lat1.abs() <= 90.0
        && lon1.is_finite()
        && azi1.is_finite()
        && lat2.abs() <= 90.0
        && lon2.is_finite()
        && azi2.is_finite())
    {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }

    let mut collector = CollectMode::unbounded();
    solve_pair_core(
        lat1,
        lon1,
        azi1,
        lat2,
        lon2,
        azi2,
        ell,
        c_phi_chi,
        &mut collector,
    );
    collector.finish_unbounded()
}

#[allow(clippy::too_many_arguments)]
fn solve_segment_core(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    lat3: f64,
    lon3: f64,
    lat4: f64,
    lon4: f64,
    ell: &EllipsoidParams,
    c_phi_chi: &[f64; 6],
) -> RhumbSegmentIntersections {
    if !(ell_is_valid(ell)
        && lat1.abs() <= 90.0
        && lon1.is_finite()
        && lat2.abs() <= 90.0
        && lon2.is_finite()
        && lat3.abs() <= 90.0
        && lon3.is_finite()
        && lat4.abs() <= 90.0
        && lon4.is_finite())
    {
        return RhumbSegmentIntersections::EMPTY;
    }

    let (azi1, len1) = rhumb_segment_inverse_exact(lat1, lon1, lat2, lon2, ell);
    if !len1.is_finite() || len1 <= 0.0 || !azi1.is_finite() {
        return RhumbSegmentIntersections::EMPTY;
    }

    let (azi2, len2) = rhumb_segment_inverse_exact(lat3, lon3, lat4, lon4, ell);
    if !len2.is_finite() || len2 <= 0.0 || !azi2.is_finite() {
        return RhumbSegmentIntersections::EMPTY;
    }

    // When a segment leaves a pole toward a non-polar endpoint, its unique meridian
    // longitude is the non-polar endpoint's longitude.
    let lon1_anchor = if lat1.abs() == 90.0 && lat2.abs() < 90.0 {
        wrap_lon180(lon2)
    } else {
        wrap_lon180(lon1)
    };
    let lon3_anchor = if lat3.abs() == 90.0 && lat4.abs() < 90.0 {
        wrap_lon180(lon4)
    } else {
        wrap_lon180(lon3)
    };

    let mut collector = CollectMode::segment(len1, len2);
    solve_pair_core(
        lat1,
        lon1_anchor,
        azi1,
        lat3,
        lon3_anchor,
        azi2,
        ell,
        c_phi_chi,
        &mut collector,
    );
    collector.finish_segment()
}

// ---------------------------------------------------------------------------
// Public Scalar & Batch APIs (WGS84 & Arbitrary Ellipsoid)
// ---------------------------------------------------------------------------

/// Solve unbounded WGS84 rhumb–rhumb line intersection.
///
/// Finds the primary intersection minimizing `|s1| + |s2|` over all longitude-wrap sheets
/// `k * 2*pi` between the rhumb line through `(lat1, lon1)` with constant azimuth `azi1`
/// and the rhumb line through `(lat2, lon2)` with constant azimuth `azi2`.
///
/// Returns `(lat, lon, s1, s2)` with `lat` in `[-90, 90]`, `lon` in `[-180, 180)`, signed
/// arc lengths `s1, s2` in meters, and canonical `+0.0`. Returns `(NaN, NaN, NaN, NaN)`
/// for parallel/coincident lines (except distinct non-opposite meridians, which meet at
/// the closer pole) or domain-invalid inputs.
///
/// # Example
///
/// ```
/// use dromic_core::geometry::rhumb_intersect_scalar;
///
/// let (lat, lon, s1, s2) = rhumb_intersect_scalar(0.0, 0.0, 45.0, 0.0, 2.0, 315.0);
/// assert!(lat > 0.0 && (lon - 1.0).abs() < 1e-12 && s1 > 0.0 && s2 > 0.0);
/// ```
#[inline]
pub fn rhumb_intersect_scalar(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    lat2: f64,
    lon2: f64,
    azi2: f64,
) -> (f64, f64, f64, f64) {
    solve_unbounded_core(
        lat1,
        lon1,
        azi1,
        lat2,
        lon2,
        azi2,
        &EllipsoidParams::WGS84,
        &C_PHI_CHI,
    )
}

/// Solve unbounded rhumb–rhumb line intersection on an arbitrary [`EllipsoidParams`].
///
/// Supports oblate (`f > 0`), spherical (`f == 0`), and prolate (`f < 0`) bodies with
/// `|f| <= 0.01`. Returns `(lat, lon, s1, s2)` or `(NaN, NaN, NaN, NaN)`.
#[inline]
pub fn rhumb_intersect_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    lat2: f64,
    lon2: f64,
    azi2: f64,
    ell: &EllipsoidParams,
) -> (f64, f64, f64, f64) {
    if !ell_is_valid(ell) {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let c_phi_chi = c_phi_chi_for(ell);
    solve_unbounded_core(lat1, lon1, azi1, lat2, lon2, azi2, ell, &c_phi_chi)
}

/// Batch unbounded WGS84 rhumb–rhumb line intersection (`0-ULP` `scalar == batch == 1T == MT`).
#[allow(clippy::too_many_arguments)]
pub fn rhumb_intersect_batch(
    lat1: &[f64],
    lon1: &[f64],
    azi1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    azi2: &[f64],
    out_lat: &mut [f64],
    out_lon: &mut [f64],
    out_s1: &mut [f64],
    out_s2: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat1
        .len()
        .min(lon1.len())
        .min(azi1.len())
        .min(lat2.len())
        .min(lon2.len())
        .min(azi2.len())
        .min(out_lat.len())
        .min(out_lon.len())
        .min(out_s1.len())
        .min(out_s2.len());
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
                .zip(out_s1[..n].par_chunks_mut(tile))
                .zip(out_s2[..n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (((la_blk, lo_blk), s1_blk), s2_blk))| {
                    let base = c * tile;
                    for j in 0..la_blk.len() {
                        let i = base + j;
                        let (la, lo, s1, s2) = rhumb_intersect_scalar(
                            lat1[i], lon1[i], azi1[i], lat2[i], lon2[i], azi2[i],
                        );
                        la_blk[j] = la;
                        lo_blk[j] = lo;
                        s1_blk[j] = s1;
                        s2_blk[j] = s2;
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..n {
            let (la, lo, s1, s2) =
                rhumb_intersect_scalar(lat1[i], lon1[i], azi1[i], lat2[i], lon2[i], azi2[i]);
            out_lat[i] = la;
            out_lon[i] = lo;
            out_s1[i] = s1;
            out_s2[i] = s2;
        }
    });
}

/// Batch unbounded rhumb–rhumb line intersection on an arbitrary [`EllipsoidParams`]
/// (`0-ULP` `scalar == batch == 1T == MT`).
#[allow(clippy::too_many_arguments)]
pub fn rhumb_intersect_ellipsoid_batch(
    lat1: &[f64],
    lon1: &[f64],
    azi1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    azi2: &[f64],
    ell: &EllipsoidParams,
    out_lat: &mut [f64],
    out_lon: &mut [f64],
    out_s1: &mut [f64],
    out_s2: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat1
        .len()
        .min(lon1.len())
        .min(azi1.len())
        .min(lat2.len())
        .min(lon2.len())
        .min(azi2.len())
        .min(out_lat.len())
        .min(out_lon.len())
        .min(out_s1.len())
        .min(out_s2.len());
    if n == 0 {
        return;
    }
    if !ell_is_valid(ell) {
        out_lat[..n].fill(f64::NAN);
        out_lon[..n].fill(f64::NAN);
        out_s1[..n].fill(f64::NAN);
        out_s2[..n].fill(f64::NAN);
        return;
    }

    let c_phi_chi = c_phi_chi_for(ell);

    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = (n / (4 * nt.max(1))).clamp(16, 512).div_ceil(8) * 8;
            out_lat[..n]
                .par_chunks_mut(tile)
                .zip(out_lon[..n].par_chunks_mut(tile))
                .zip(out_s1[..n].par_chunks_mut(tile))
                .zip(out_s2[..n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (((la_blk, lo_blk), s1_blk), s2_blk))| {
                    let base = c * tile;
                    for j in 0..la_blk.len() {
                        let i = base + j;
                        let (la, lo, s1, s2) = solve_unbounded_core(
                            lat1[i], lon1[i], azi1[i], lat2[i], lon2[i], azi2[i], ell, &c_phi_chi,
                        );
                        la_blk[j] = la;
                        lo_blk[j] = lo;
                        s1_blk[j] = s1;
                        s2_blk[j] = s2;
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..n {
            let (la, lo, s1, s2) = solve_unbounded_core(
                lat1[i], lon1[i], azi1[i], lat2[i], lon2[i], azi2[i], ell, &c_phi_chi,
            );
            out_lat[i] = la;
            out_lon[i] = lo;
            out_s1[i] = s1;
            out_s2[i] = s2;
        }
    });
}

/// Find all intersections (`0`, `1`, or `2`) between two finite WGS84 rhumb segments
/// `(lat1, lon1) -> (lat2, lon2)` and `(lat3, lon3) -> (lat4, lon4)`.
///
/// Hits are returned sorted by ascending `s1` in a stack-allocated [`RhumbSegmentIntersections`].
///
/// # Example
///
/// ```
/// use dromic_core::geometry::rhumb_segment_intersections_scalar;
///
/// let hits = rhumb_segment_intersections_scalar(0.0, 0.0, 2.0, 2.0, 2.0, 0.0, 0.0, 2.0);
/// assert_eq!(hits.len(), 1);
/// assert!((hits[0].lon - 1.0).abs() < 1e-12);
/// ```
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_segment_intersections_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    lat3: f64,
    lon3: f64,
    lat4: f64,
    lon4: f64,
) -> RhumbSegmentIntersections {
    solve_segment_core(
        lat1,
        lon1,
        lat2,
        lon2,
        lat3,
        lon3,
        lat4,
        lon4,
        &EllipsoidParams::WGS84,
        &C_PHI_CHI,
    )
}

/// Find all intersections between two finite rhumb segments on an arbitrary
/// [`EllipsoidParams`], sorted by ascending `s1`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_segment_intersections_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    lat3: f64,
    lon3: f64,
    lat4: f64,
    lon4: f64,
    ell: &EllipsoidParams,
) -> RhumbSegmentIntersections {
    if !ell_is_valid(ell) {
        return RhumbSegmentIntersections::EMPTY;
    }
    let c_phi_chi = c_phi_chi_for(ell);
    solve_segment_core(
        lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4, ell, &c_phi_chi,
    )
}

/// Find the first intersection (smallest `s1 >= 0`) between two finite WGS84 rhumb segments.
///
/// Returns `(lat, lon, s1, s2)` or `(NaN, NaN, NaN, NaN)` when disjoint, parallel/collinear,
/// degenerate, or domain-invalid.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_segment_intersect_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    lat3: f64,
    lon3: f64,
    lat4: f64,
    lon4: f64,
) -> (f64, f64, f64, f64) {
    match rhumb_segment_intersections_scalar(lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4).first()
    {
        Some(h) => h.to_tuple(),
        None => (f64::NAN, f64::NAN, f64::NAN, f64::NAN),
    }
}

/// Find the first intersection (smallest `s1 >= 0`) between two finite rhumb segments on an
/// arbitrary [`EllipsoidParams`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_segment_intersect_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    lat3: f64,
    lon3: f64,
    lat4: f64,
    lon4: f64,
    ell: &EllipsoidParams,
) -> (f64, f64, f64, f64) {
    match rhumb_segment_intersections_ellipsoid_scalar(
        lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4, ell,
    )
    .first()
    {
        Some(h) => h.to_tuple(),
        None => (f64::NAN, f64::NAN, f64::NAN, f64::NAN),
    }
}

/// Batch finite WGS84 rhumb–rhumb segment intersection returning the first hit
/// (smallest `s1 >= 0`) per pair (`0-ULP` `scalar == batch == 1T == MT`).
#[allow(clippy::too_many_arguments)]
pub fn rhumb_segment_intersect_batch(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    lat3: &[f64],
    lon3: &[f64],
    lat4: &[f64],
    lon4: &[f64],
    out_lat: &mut [f64],
    out_lon: &mut [f64],
    out_s1: &mut [f64],
    out_s2: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat1
        .len()
        .min(lon1.len())
        .min(lat2.len())
        .min(lon2.len())
        .min(lat3.len())
        .min(lon3.len())
        .min(lat4.len())
        .min(lon4.len())
        .min(out_lat.len())
        .min(out_lon.len())
        .min(out_s1.len())
        .min(out_s2.len());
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
                .zip(out_s1[..n].par_chunks_mut(tile))
                .zip(out_s2[..n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (((la_blk, lo_blk), s1_blk), s2_blk))| {
                    let base = c * tile;
                    for j in 0..la_blk.len() {
                        let i = base + j;
                        let (la, lo, s1, s2) = rhumb_segment_intersect_scalar(
                            lat1[i], lon1[i], lat2[i], lon2[i], lat3[i], lon3[i], lat4[i], lon4[i],
                        );
                        la_blk[j] = la;
                        lo_blk[j] = lo;
                        s1_blk[j] = s1;
                        s2_blk[j] = s2;
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..n {
            let (la, lo, s1, s2) = rhumb_segment_intersect_scalar(
                lat1[i], lon1[i], lat2[i], lon2[i], lat3[i], lon3[i], lat4[i], lon4[i],
            );
            out_lat[i] = la;
            out_lon[i] = lo;
            out_s1[i] = s1;
            out_s2[i] = s2;
        }
    });
}

/// Batch finite rhumb–rhumb segment intersection on an arbitrary [`EllipsoidParams`]
/// returning the first hit per pair (`0-ULP` `scalar == batch == 1T == MT`).
#[allow(clippy::too_many_arguments)]
pub fn rhumb_segment_intersect_ellipsoid_batch(
    lat1: &[f64],
    lon1: &[f64],
    lat2: &[f64],
    lon2: &[f64],
    lat3: &[f64],
    lon3: &[f64],
    lat4: &[f64],
    lon4: &[f64],
    ell: &EllipsoidParams,
    out_lat: &mut [f64],
    out_lon: &mut [f64],
    out_s1: &mut [f64],
    out_s2: &mut [f64],
    opts: ExecOpts,
) {
    let n = lat1
        .len()
        .min(lon1.len())
        .min(lat2.len())
        .min(lon2.len())
        .min(lat3.len())
        .min(lon3.len())
        .min(lat4.len())
        .min(lon4.len())
        .min(out_lat.len())
        .min(out_lon.len())
        .min(out_s1.len())
        .min(out_s2.len());
    if n == 0 {
        return;
    }
    if !ell_is_valid(ell) {
        out_lat[..n].fill(f64::NAN);
        out_lon[..n].fill(f64::NAN);
        out_s1[..n].fill(f64::NAN);
        out_s2[..n].fill(f64::NAN);
        return;
    }

    let c_phi_chi = c_phi_chi_for(ell);

    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = (n / (4 * nt.max(1))).clamp(16, 512).div_ceil(8) * 8;
            out_lat[..n]
                .par_chunks_mut(tile)
                .zip(out_lon[..n].par_chunks_mut(tile))
                .zip(out_s1[..n].par_chunks_mut(tile))
                .zip(out_s2[..n].par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (((la_blk, lo_blk), s1_blk), s2_blk))| {
                    let base = c * tile;
                    for j in 0..la_blk.len() {
                        let i = base + j;
                        let (la, lo, s1, s2) = match solve_segment_core(
                            lat1[i], lon1[i], lat2[i], lon2[i], lat3[i], lon3[i], lat4[i], lon4[i],
                            ell, &c_phi_chi,
                        )
                        .first()
                        {
                            Some(h) => h.to_tuple(),
                            None => (f64::NAN, f64::NAN, f64::NAN, f64::NAN),
                        };
                        la_blk[j] = la;
                        lo_blk[j] = lo;
                        s1_blk[j] = s1;
                        s2_blk[j] = s2;
                    }
                });
            return;
        }
        let _ = (is_par, nt);
        for i in 0..n {
            let (la, lo, s1, s2) = match solve_segment_core(
                lat1[i], lon1[i], lat2[i], lon2[i], lat3[i], lon3[i], lat4[i], lon4[i], ell,
                &c_phi_chi,
            )
            .first()
            {
                Some(h) => h.to_tuple(),
                None => (f64::NAN, f64::NAN, f64::NAN, f64::NAN),
            };
            out_lat[i] = la;
            out_lon[i] = lo;
            out_s1[i] = s1;
            out_s2[i] = s2;
        }
    });
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rhumb::scalar::rhumb_distance_ellipsoid_scalar;

    fn lcg_f64(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_backsub(
        lat1: f64,
        lon1: f64,
        azi1: f64,
        lat2: f64,
        lon2: f64,
        azi2: f64,
        lat: f64,
        lon: f64,
        s1: f64,
        s2: f64,
        ell: &EllipsoidParams,
        tol_m: f64,
    ) {
        let (p1_lat, p1_lon) = rhumb_direct_ellipsoid_scalar(lat1, lon1, azi1, s1, ell);
        let (p2_lat, p2_lon) = rhumb_direct_ellipsoid_scalar(lat2, lon2, azi2, s2, ell);
        if lat.abs() == 90.0 {
            assert_eq!(p1_lat, lat);
            assert_eq!(p2_lat, lat);
            return;
        }
        let d12 = rhumb_distance_ellipsoid_scalar(p1_lat, p1_lon, p2_lat, p2_lon, ell);
        let d1 = rhumb_distance_ellipsoid_scalar(p1_lat, p1_lon, lat, lon, ell);
        let d2 = rhumb_distance_ellipsoid_scalar(p2_lat, p2_lon, lat, lon, ell);
        assert!(
            d12 <= tol_m && d1 <= tol_m && d2 <= tol_m,
            "residual too large: d12={d12:.3e} d1={d1:.3e} d2={d2:.3e} (tol={tol_m:.3e})"
        );
    }

    #[test]
    fn symmetric_equatorial_cross() {
        let (lat, lon, s1, s2) = rhumb_intersect_scalar(0.0, 0.0, 45.0, 0.0, 2.0, 315.0);
        assert!((lon - 1.0).abs() < 1e-13);
        assert!((s1 - s2).abs() < 1e-8);
        assert!(lat > 0.0 && s1 > 0.0);
        verify_backsub(
            0.0,
            0.0,
            45.0,
            0.0,
            2.0,
            315.0,
            lat,
            lon,
            s1,
            s2,
            &EllipsoidParams::WGS84,
            10e-9,
        );
    }

    #[test]
    fn parallel_and_coincident_return_nan() {
        // Same azimuth oblique
        assert!(
            rhumb_intersect_scalar(10.0, 0.0, 45.0, 20.0, 10.0, 45.0)
                .0
                .is_nan()
        );
        // Opposite azimuth oblique
        assert!(
            rhumb_intersect_scalar(10.0, 0.0, 45.0, 20.0, 10.0, 225.0)
                .0
                .is_nan()
        );
        // Coincident oblique
        assert!(
            rhumb_intersect_scalar(10.0, 0.0, 45.0, 10.0, 0.0, 45.0)
                .0
                .is_nan()
        );
        // Distinct parallels
        assert!(
            rhumb_intersect_scalar(10.0, 0.0, 90.0, 20.0, 0.0, 90.0)
                .0
                .is_nan()
        );
        // Coincident parallels
        assert!(
            rhumb_intersect_scalar(10.0, 0.0, 90.0, 10.0, 50.0, 270.0)
                .0
                .is_nan()
        );
        // Same meridian
        assert!(
            rhumb_intersect_scalar(10.0, 25.0, 0.0, -30.0, 25.0, 180.0)
                .0
                .is_nan()
        );
        // Opposite meridians
        assert!(
            rhumb_intersect_scalar(10.0, 0.0, 0.0, 20.0, 180.0, 0.0)
                .0
                .is_nan()
        );
    }

    #[test]
    fn meridians_and_parallels() {
        // Distinct meridians -> closer pole (North)
        let (lat, _lon, s1, s2) = rhumb_intersect_scalar(10.0, 0.0, 0.0, 20.0, 90.0, 0.0);
        assert_eq!(lat, 90.0);
        assert!(s1 > 0.0 && s2 > 0.0);
        verify_backsub(
            10.0,
            0.0,
            0.0,
            20.0,
            90.0,
            0.0,
            lat,
            0.0,
            s1,
            s2,
            &EllipsoidParams::WGS84,
            1e-9,
        );

        // Parallel vs meridian
        let (lat, lon, s1, s2) = rhumb_intersect_scalar(35.0, -10.0, 90.0, -20.0, 15.0, 0.0);
        assert!((lat - 35.0).abs() < 1e-13);
        assert!((lon - 15.0).abs() < 1e-13);
        assert!(s1 > 0.0 && s2 > 0.0);
        verify_backsub(
            35.0,
            -10.0,
            90.0,
            -20.0,
            15.0,
            0.0,
            lat,
            lon,
            s1,
            s2,
            &EllipsoidParams::WGS84,
            10e-9,
        );

        // Parallel vs oblique
        let (lat, lon, s1, s2) = rhumb_intersect_scalar(40.0, 0.0, 90.0, 10.0, 5.0, 30.0);
        assert!((lat - 40.0).abs() < 1e-13);
        verify_backsub(
            40.0,
            0.0,
            90.0,
            10.0,
            5.0,
            30.0,
            lat,
            lon,
            s1,
            s2,
            &EllipsoidParams::WGS84,
            10e-9,
        );
    }

    #[test]
    fn random_differential_multi_ellipsoid() {
        let ellipsoids = [
            EllipsoidParams::WGS84,
            EllipsoidParams::new(6_371_000.0, 0.0).unwrap(),
            EllipsoidParams::new(6_378_137.0, 0.01).unwrap(),
            EllipsoidParams::new(6_378_137.0, -0.01).unwrap(),
            EllipsoidParams::new(3_396_190.0, (3_396_190.0 - 3_376_200.0) / 3_396_190.0).unwrap(),
        ];
        let mut seed = 0x5EED_CAFE_1234_5678u64;
        for ell in &ellipsoids {
            for _ in 0..80 {
                let lat1 = (lcg_f64(&mut seed) - 0.5) * 140.0;
                let lon1 = (lcg_f64(&mut seed) - 0.5) * 360.0;
                let azi1 = lcg_f64(&mut seed) * 360.0;
                let lat2 = (lcg_f64(&mut seed) - 0.5) * 140.0;
                let lon2 = (lcg_f64(&mut seed) - 0.5) * 360.0;
                let azi2 = lcg_f64(&mut seed) * 360.0;
                let (lat, lon, s1, s2) =
                    rhumb_intersect_ellipsoid_scalar(lat1, lon1, azi1, lat2, lon2, azi2, ell);
                if lat.is_finite() {
                    let tol = 50e-9_f64.max(1e-12 * (s1.abs() + s2.abs()));
                    verify_backsub(
                        lat1, lon1, azi1, lat2, lon2, azi2, lat, lon, s1, s2, ell, tol,
                    );
                }
            }
        }
    }

    #[test]
    fn segment_multi_hit_and_iter() {
        // Two opposing 180-deg eastward oblique legs meeting at both (0, 0) and (20, -180)
        let hits =
            rhumb_segment_intersections_scalar(0.0, 0.0, 20.0, 180.0, 20.0, -180.0, 0.0, 0.0);
        assert_eq!(hits.len(), 2);
        assert!((hits[0].lat - 0.0).abs() < 1e-11 && hits[0].lon.abs() < 1e-11);
        assert!((hits[1].lat - 20.0).abs() < 1e-11 && ang_diff(hits[1].lon, -180.0).abs() < 1e-11);
        assert!(hits[0].s1 < hits[1].s1);
        assert_eq!(hits.into_iter().count(), 2);

        // Two pole-to-pole meridians meeting at both poles
        let m_hits =
            rhumb_segment_intersections_scalar(-90.0, 0.0, 90.0, 0.0, -90.0, 90.0, 90.0, 90.0);
        assert_eq!(m_hits.len(), 2);
        assert_eq!(m_hits[0].lat, -90.0);
        assert_eq!(m_hits[1].lat, 90.0);
    }

    #[test]
    fn batch_1t_equals_mt_bitwise() {
        #[cfg(any(feature = "std", feature = "alloc"))]
        {
            use alloc::vec;
            let n = 4096usize;
            let mut seed = 0x1234_5678_9ABC_DEF0u64;
            let mut lat1 = vec![0.0; n];
            let mut lon1 = vec![0.0; n];
            let mut azi1 = vec![0.0; n];
            let mut lat2 = vec![0.0; n];
            let mut lon2 = vec![0.0; n];
            let mut azi2 = vec![0.0; n];
            for i in 0..n {
                lat1[i] = (lcg_f64(&mut seed) - 0.5) * 150.0;
                lon1[i] = (lcg_f64(&mut seed) - 0.5) * 360.0;
                azi1[i] = lcg_f64(&mut seed) * 360.0;
                lat2[i] = (lcg_f64(&mut seed) - 0.5) * 150.0;
                lon2[i] = (lcg_f64(&mut seed) - 0.5) * 360.0;
                azi2[i] = lcg_f64(&mut seed) * 360.0;
            }
            let (mut la_1t, mut lo_1t, mut s1_1t, mut s2_1t) =
                (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            let (mut la_mt, mut lo_mt, mut s1_mt, mut s2_mt) =
                (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);

            rhumb_intersect_batch(
                &lat1,
                &lon1,
                &azi1,
                &lat2,
                &lon2,
                &azi2,
                &mut la_1t,
                &mut lo_1t,
                &mut s1_1t,
                &mut s2_1t,
                ExecOpts {
                    parallel: false,
                    parallel_threshold: usize::MAX,
                    threads: Some(1),
                },
            );
            rhumb_intersect_batch(
                &lat1,
                &lon1,
                &azi1,
                &lat2,
                &lon2,
                &azi2,
                &mut la_mt,
                &mut lo_mt,
                &mut s1_mt,
                &mut s2_mt,
                ExecOpts {
                    parallel: true,
                    parallel_threshold: 64,
                    threads: None,
                },
            );
            for i in 0..n {
                assert_eq!(la_1t[i].to_bits(), la_mt[i].to_bits());
                assert_eq!(lo_1t[i].to_bits(), lo_mt[i].to_bits());
                assert_eq!(s1_1t[i].to_bits(), s1_mt[i].to_bits());
                assert_eq!(s2_1t[i].to_bits(), s2_mt[i].to_bits());
            }
        }
    }
}
