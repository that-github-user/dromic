//! Native Rust ellipsoidal loxodrome–orthodrome (rhumb–geodesic) intersection solvers.
//!
//! Solves both unbounded geodesic–rhumb line intersection (minimizing `|s_geod| + |s_rhumb|`)
//! and finite geodesic–rhumb segment intersection (returning all `0..=N` hits in ascending
//! `s_geod` order, or the first hit for batch queries) on WGS84 and arbitrary oblate, spherical,
//! or prolate ellipsoids with `|f| <= 0.01`.
//!
//! # One evaluation per crossing
//!
//! On ellipsoids like the Earth, WGS84 included, closest crossings and crossings of segments come from
//! one evaluation of both curves in double precision (`one_evaluation`). Single precision finds the
//! place, and checks decide whether the result counts. The same holds for next crossings (`ahead`) and
//! for loxodromes close to a parallel (`parallels`). All other pairs, all other ellipsoids, and
//! enumerations take the following way.
//!
//! # Algorithm
//!
//! Works directly in exact ellipsoidal Mercator `(lambda, psi)` coordinates parameterized by
//! Karney's auxiliary sphere arc on [`GeodLineState`] with unwrapped longitude (eliminating all
//! `+-180 deg` branch cuts). There is no Newton step, no other root iteration, no starting value,
//! and no stopping test:
//!
//! 1. **Crossings as quotients of two sums** (`crossing_samples`): each quarter turn of the
//!    geodesic is sampled at fixed points, 16 per window, and every crossing with the loxodrome
//!    follows from these samples as one quotient of two sums. One error bound (`< 1e-16` rad) holds
//!    for all loxodromes, triple contacts and points of tangency included.
//! 2. **Sheets without a search** (First-Integer Rule): the start of the geodesic, its nodes and
//!    vertices, the Clairaut critical arcs `cos(sigma_c) = tan(alpha_0) / |tan(alpha_r)|`, and the
//!    arcs at the start latitude of the loxodrome divide the geodesic into pieces on which both the
//!    sheet coordinate and the cost `|s_geod| + |s_rhumb|` are monotone. The nearest crossing of a
//!    piece lies on the first integer sheet from its cheaper end. Ordered queries visit the
//!    integers of each piece one after the other, in `O(1)` per crossing even for tightly wound
//!    spirals.
//! 3. **Closed forms** for equatorial geodesics (`cos(alpha_0) == 0`), meridian geodesics including
//!    polar starts (`sin(alpha_0) == 0`), and parallels (`cos(alpha_r) == 0`).
//! 4. **Verification**: every reported crossing satisfies the closed-form equations of both curves
//!    within `1e-6 m` (typically a few nanometers), and signed `s_rhumb` follows from Karney's
//!    divided-difference Clenshaw series without cancellation.
//!
//! A finite geodesic segment is given by its end points, so its azimuth and its length come first.
//! They follow without iteration, too, for every pair of points and all flattenings from 0 to
//! 1/290 (`crate::geodesic::inverse_samples`): from two geodesics next to the wanted one, or from a
//! quotient of two sums over 8 samples next to the antipode. For other flattenings, Karney's
//! algorithm (`GeodLineState::from_inverse_ellipsoid`) solves this inverse problem. It uses Newton
//! steps.
//!
//! 100% safe Rust (`#![deny(unsafe_code)]`), `#![no_std]` + `libm` compatible, and `0-ULP`
//! `1T == MT` deterministic via [`crate::pool::ExecOpts`].

#[cfg(any(feature = "std", feature = "alloc"))]
use alloc::{vec, vec::Vec};
use core::f64::consts::{FRAC_PI_2, PI, TAU};

use crate::constants::{DEG2RAD, F_MAX, RAD2DEG, WGS84_E2, WGS84_F};
use crate::ellipsoid::EllipsoidParams;
use crate::geodesic::inverse_samples::{InverseSeries, inverse_samples};
use crate::geodesic::line::GeodLineState;
use crate::geodesic::scalar::{
    GeodesicEllipsoid, WGS84_GEOD, f_atan, f_atanh, norm2, sin_cos_series,
};
use crate::geodesic::simd::GeodSimdParams;
use crate::math::{
    ang_diff, atan2d_lat, atan2d_wrap360, canon_zero, f_asinh, f_atan2, f_cos, f_hypot, f_rint,
    f_sin, f_sqrt, f_tan, sincosd, sincosd_lat, wrap_lon180,
};
use crate::pool::{ExecOpts, run_with_opts};
use crate::rhumb::scalar::{
    convert_aux_cs, dclenshaw_eval6, dsinc_from_cs, rhumb_direct_ellipsoid_scalar,
};

use super::ahead::next_crossings;
use super::crossing_samples::{
    Arc, CRITICAL, Crossing, CrossingPair, CrossingSamples, LEVEL, NODE, Side, VERTEX,
    isometric_series, parity,
};
use super::evaluation::Earth;
use super::lockstep::{BLOCK, Block, Inverse, Shape};
use super::mixed_segments::segment_crossings;
use super::one_evaluation::{Output, closest_crossings};

/// Maximum number of hits stored in [`SegmentIntersections`] (stack-allocated, `#![no_std]`).
pub const MAX_SEGMENT_HITS: usize = 6;

/// Residual acceptance ceiling (meters) for Earth-scale intersections.
pub(super) const INTERSECT_RESIDUAL_MAX_M: f64 = 1e-6;
/// Tangency snap ceiling (meters) at Clairaut critical points with no sign change.
///
/// Sits `> 50x` above true float64 double-root tangency noise (`~0.15-1.5 nanometers`) while
/// cleanly rejecting genuine sub-micrometer misses (e.g. `111 nanometers` at `-1e-12 deg`).
pub(super) const TANGENT_SNAP_TOL_M: f64 = 20e-9;
/// Scale-relative residual allowance for ultra-long spiral tracks (`|s_r| >> 1e7 m`).
pub(super) const SCALE_RESIDUAL_FACTOR: f64 = 1e-13;
/// Finite segment / range endpoint acceptance tolerance (meters).
pub(super) const SEG_TOL_M: f64 = 1e-6;
/// Lower-bound tolerance (meters) for forward `next` intersection (`s_geod >= s_geod_min`). It is larger
/// than the rounding errors of the lengths, so that a query that starts at a crossing finds it.
pub(super) const NEXT_BOUND_TOL_M: f64 = 3e-8;
/// Two crossings of a forward query closer than this along the geodesic (meters) count as one place, at
/// which the shorter loxodrome wins.
const NEXT_TIE_TOL_M: f64 = 1e-9;
/// Deduplication distance tolerance between hits (meters).
const DEDUP_TOL_M: f64 = 1e-5;
/// Threshold for detecting meridian (`|salp0| <= 1e-15`) and equatorial (`calp0 <= 1e-15`) geodesics.
pub(super) const SPECIAL_GEOD_TOL: f64 = 1e-15;
/// Maximum exact-precision integer sheet magnitude (`< 2^52`).
pub(super) const MAX_SHEET_K: f64 = 4.5e15;
/// High part of `2 * pi` (`f64::TAU`).
const TWO_PI_HI: f64 = TAU;
/// Exact binary64 remainder `2 * pi - f64::TAU`.
const TWO_PI_LO: f64 = 2.449_293_598_294_706_4e-16;
/// Pieces of the geodesic that a nearest-crossing query may visit.
const MAX_PIECES: usize = 4096;
/// Quarter turns that an ordered query may visit: 16_384 revolutions (`~6.56e11 m` on Earth).
const MAX_QUARTERS: i64 = 65_536;
/// Distance (rad) beyond the ends of an ordered query within which a contact still counts.
const ARC_MARGIN: f64 = 1e-11;
/// Bound of the rounding error of an arc from the start of the geodesic, relative to `1 + |arc|`.
const ARC_ROUNDING: f64 = 1e-15;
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
pub(super) fn two_prod(a: f64, b: f64) -> (f64, f64) {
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
pub(super) fn f_ceil(x: f64) -> f64 {
    x.ceil()
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
#[inline(always)]
pub(super) fn f_ceil(x: f64) -> f64 {
    libm::ceil(x)
}

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
#[inline(always)]
pub(super) fn f_ceil(_x: f64) -> f64 {
    0.0
}

#[cfg(feature = "std")]
#[inline(always)]
pub(super) fn f_ln(x: f64) -> f64 {
    x.ln()
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
#[inline(always)]
pub(super) fn f_ln(x: f64) -> f64 {
    libm::log(x)
}

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
#[inline(always)]
pub(super) fn f_ln(_x: f64) -> f64 {
    0.0
}

#[cfg(feature = "std")]
#[inline(always)]
pub(super) fn f_exp(x: f64) -> f64 {
    x.exp()
}

#[cfg(all(not(feature = "std"), feature = "libm"))]
#[inline(always)]
pub(super) fn f_exp(x: f64) -> f64 {
    libm::exp(x)
}

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
#[inline(always)]
pub(super) fn f_exp(_x: f64) -> f64 {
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

    /// Adds a hit at its place in ascending `s_geod` order, unless it repeats another one.
    pub(super) fn insert(&mut self, hit: GeodRhumbHit) {
        if self.len == MAX_SEGMENT_HITS || repeats(self.as_slice(), &hit) {
            return;
        }
        let mut i = self.len;
        while i > 0 && self.hits[i - 1].s_geod > hit.s_geod {
            self.hits[i] = self.hits[i - 1];
            i -= 1;
        }
        self.hits[i] = hit;
        self.len += 1;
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

/// Conformal to geodetic latitude, `phi - chi = sum_k C_k(n) sin(2 k chi)`, to order `n^8`. The
/// first six orders are those of [`crate::constants::C_PHI_CHI_EXACT`]; the last two reduce the
/// error at `|f| = 0.01` from `1.7e-14` to `4e-18` rad.
pub(super) const C_PHI_CHI_8: [&[(i64, i64)]; 8] = [
    &[
        (2, 1),
        (-2, 3),
        (-2, 1),
        (116, 45),
        (26, 45),
        (-2_854, 675),
        (16_822, 4_725),
        (189_416, 99_225),
    ],
    &[
        (7, 3),
        (-8, 5),
        (-227, 45),
        (2_704, 315),
        (2_323, 945),
        (-31_256, 1_575),
        (141_514, 8_505),
    ],
    &[
        (56, 15),
        (-136, 35),
        (-1_262, 105),
        (73_814, 2_835),
        (98_738, 14_175),
        (-2_363_828, 31_185),
    ],
    &[
        (4_279, 630),
        (-332, 35),
        (-399_572, 14_175),
        (11_763_988, 155_925),
        (14_416_399, 935_550),
    ],
    &[
        (4_174, 315),
        (-144_838, 6_237),
        (-2_046_082, 31_185),
        (258_316_372, 1_216_215),
    ],
    &[
        (601_676, 22_275),
        (-115_444_544, 2_027_025),
        (-2_155_215_124, 14_189_175),
    ],
    &[(38_341_552, 675_675), (-170_079_376, 1_216_215)],
    &[(1_383_243_703, 11_351_340)],
];

/// Series of one ellipsoid that the crossing solvers need besides [`EllipsoidParams`].
struct CrossingSeries {
    /// Conformal to geodetic latitude.
    phi_chi: [f64; 8],
    /// Isometric latitude as a function of the sine of the reduced latitude.
    iso: [f64; 8],
}

impl CrossingSeries {
    const WGS84: Self = Self::new(WGS84_F, WGS84_E2);

    const fn new(f: f64, e2: f64) -> Self {
        let n = f / (2.0 - f);
        let mut phi_chi = [0.0; 8];
        let mut power = n;
        let mut k = 0;
        while k < 8 {
            let row = C_PHI_CHI_8[k];
            let mut sum = 0.0;
            let mut j = row.len();
            while j > 0 {
                j -= 1;
                sum = sum * n + (row[j].0 as f64) / (row[j].1 as f64);
            }
            phi_chi[k] = sum * power;
            power *= n;
            k += 1;
        }
        Self {
            phi_chi,
            iso: isometric_series(e2),
        }
    }

    #[inline]
    fn of(ell: &EllipsoidParams) -> Self {
        if ell.f == WGS84_F {
            Self::WGS84
        } else {
            Self::new(ell.f, ell.e2)
        }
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
pub(super) fn psi_diff_exact_from_sc(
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

/// Invert finite isometric latitude `psi` to geodetic `(lat_deg, y_phi, x_phi)` by the explicit
/// series of order `n^8` in the conformal latitude (truncation error below `4e-18` rad for `|f| <=
/// 0.01`).
///
/// Returns `None` if `|psi| > MAX_FINITE_PSI` (indistinguishable from a pole in float64).
#[inline]
fn psi_to_geodetic(psi: f64, ell: &EllipsoidParams, phi_chi: &[f64; 8]) -> Option<(f64, f64, f64)> {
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
    let (yp, xp) = if ell.is_sphere {
        (yc, xc)
    } else {
        let u = 2.0 * (xc - yc) * (xc + yc);
        let (mut b1, mut b2) = (0.0, 0.0);
        for c in phi_chi.iter().rev() {
            (b1, b2) = (u * b1 - b2 + c, b1);
        }
        let d = 2.0 * xc * yc * b1;
        let (sd, cd) = (f_sin(d), f_cos(d));
        (yc * cd + xc * sd, (xc * cd - yc * sd).max(0.0))
    };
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
    s_rhumb_from_diffs(y_r, x_r, s_r, c_r, y2, x2, dlam, phi12, mu12, psi12, ell)
}

/// The same length from known differences of geodetic, rectifying, and isometric latitude.
#[inline]
#[allow(clippy::too_many_arguments)]
fn s_rhumb_from_diffs(
    y_r: f64,
    x_r: f64,
    s_r: f64,
    c_r: f64,
    y2: f64,
    x2: f64,
    dlam: f64,
    phi12: f64,
    mu12: f64,
    psi12: f64,
    ell: &EllipsoidParams,
) -> f64 {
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

/// Distance (m) between two points that nearly coincide, from the principal radii of curvature.
#[inline]
fn surface_gap(lat1: f64, lon1: f64, lat2: f64, lon2: f64, ell: &EllipsoidParams) -> f64 {
    let (y, x) = sincosd_lat(lat1);
    let w2 = 1.0 - ell.e2 * y * y;
    let normal = ell.a / f_sqrt(w2);
    let north = normal * (1.0 - ell.e2) / w2 * ((lat2 - lat1) * DEG2RAD);
    let east = normal * x * (ang_diff(lon1, lon2) * DEG2RAD);
    f_hypot(north, east)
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
pub(super) fn residual_limit(s_g: f64, s_r: f64) -> f64 {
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
        len: usize,
        /// Exactly shared end points, the first `shared` hits: their auxiliary arcs from the start
        /// of the geodesic.
        shared_arcs: [f64; 2],
        shared: usize,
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
        /// A common start of both curves, which `out` does not contain before the end.
        start: Option<GeodRhumbHit>,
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
            len: 0,
            shared_arcs: [0.0; 2],
            shared: 0,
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
            start: None,
        }
    }

    #[inline]
    fn is_segment(&self) -> bool {
        matches!(self, Self::Segment { .. })
    }

    #[inline]
    fn is_within_full(&self) -> bool {
        match self {
            Self::Within { out, len, .. } => *len >= out.len(),
            _ => false,
        }
    }

    /// Returns `true` once no crossing further along the geodesic can matter, for crossings that
    /// arrive in ascending order.
    #[inline]
    fn is_complete(&self) -> bool {
        match self {
            Self::Next { best, .. } => best.is_some(),
            _ => self.is_within_full(),
        }
    }

    /// Range test on `s_geod` alone, before the other coordinates of a crossing are computed.
    #[inline]
    fn accepts_s_geod(&self, s_g: f64) -> bool {
        match self {
            Self::Unbounded { .. } => true,
            Self::Segment { len_g, .. } => (-SEG_TOL_M..=*len_g + SEG_TOL_M).contains(&s_g),
            Self::Next { s_geod_min, .. } => s_g >= *s_geod_min - NEXT_BOUND_TOL_M,
            Self::Within {
                s_geod_min,
                s_geod_max,
                ..
            } => (*s_geod_min - SEG_TOL_M..=*s_geod_max + SEG_TOL_M).contains(&s_g),
        }
    }

    /// Returns `true` if a crossing at these lengths cannot take the place of the one found so far.
    #[inline]
    fn is_behind(&self, s_g: f64, s_r: f64) -> bool {
        match self {
            Self::Unbounded { best_cost, .. } => s_g.abs() + s_r.abs() >= *best_cost,
            Self::Next { best_sg, .. } => s_g > *best_sg + NEXT_TIE_TOL_M,
            _ => false,
        }
    }

    /// Returns `true` if a query for a single crossing has found one.
    #[inline]
    fn has_one(&self) -> bool {
        match self {
            Self::Unbounded { best, .. } | Self::Next { best, .. } => best.is_some(),
            _ => false,
        }
    }

    /// Exactly shared end points of two segments, or a common start of two lines, and their
    /// auxiliary arcs from the start of the geodesic.
    #[inline]
    fn shared_ends(&self) -> (&[GeodRhumbHit], &[f64]) {
        match self {
            Self::Segment {
                hits,
                shared_arcs,
                shared,
                ..
            } => (&hits[..*shared], &shared_arcs[..*shared]),
            Self::Within {
                start: Some(start), ..
            } => (core::slice::from_ref(start), &[0.0]),
            _ => (&[], &[]),
        }
    }

    /// Records a common start `(latitude, longitude)` of two lines if it lies in the range of an
    /// enumeration. It is a crossing with the lengths 0 and takes the place of the computed crossing
    /// on the same branch. At a small angle between the curves rounding errors could place that one
    /// far outside of the range.
    fn record_start(&mut self, geod: (f64, f64), rhumb: (f64, f64)) {
        let common = geod.0 == rhumb.0 && ang_diff(geod.1, rhumb.1) == 0.0;
        if !common || !self.accepts_s_geod(0.0) {
            return;
        }
        if let Self::Within {
            s_geod_min,
            s_geod_max,
            start,
            ..
        } = self
        {
            *start = Some(GeodRhumbHit {
                lat: canon_zero(geod.0),
                lon: wrap_lon180(geod.1),
                s_geod: canon_zero(0.0_f64.clamp(*s_geod_min, *s_geod_max)),
                s_rhumb: 0.0,
            });
        }
    }

    /// Records the end points `(latitude, longitude)` that two segments share exactly. `arc` is the
    /// auxiliary arc between the ends of the geodesic.
    fn record_shared_ends(&mut self, geod: [(f64, f64); 2], rhumb: [(f64, f64); 2], arc: f64) {
        let Self::Segment {
            len_g,
            len_r,
            hits,
            len,
            shared_arcs,
            shared,
        } = self
        else {
            return;
        };
        for (g, s_g, sig12) in [(geod[0], 0.0, 0.0), (geod[1], *len_g, arc)] {
            for (r, s_r) in [(rhumb[0], 0.0), (rhumb[1], *len_r)] {
                if g.0 == r.0 && ang_diff(g.1, r.1) == 0.0 && *shared < 2 {
                    hits[*len] = GeodRhumbHit {
                        lat: canon_zero(g.0),
                        lon: wrap_lon180(g.1),
                        s_geod: s_g,
                        s_rhumb: s_r,
                    };
                    shared_arcs[*shared] = sig12;
                    *shared += 1;
                    *len += 1;
                }
            }
        }
    }

    /// Evaluates both curves at the given lengths with the direct solvers and records the point if
    /// they agree (closed forms of meridian and equatorial geodesics).
    #[allow(clippy::too_many_arguments)]
    fn record_direct(
        &mut self,
        line_g: &GeodLineState,
        lat_r: f64,
        lon_r: f64,
        azi_r: f64,
        s_g: f64,
        s_r: f64,
        ell: &EllipsoidParams,
    ) {
        if !(s_g.is_finite() && s_r.is_finite() && self.accepts_s_geod(s_g))
            || self.is_behind(s_g, s_r)
        {
            return;
        }
        let (gla, glo, _) = line_g.position_scalar(s_g);
        let (rla, rlo_raw) = rhumb_direct_ellipsoid_scalar(lat_r, lon_r, azi_r, s_r, ell);
        let rlo = if rla.abs() == 90.0 && !rlo_raw.is_finite() {
            // At an exact pole (+-90 deg), longitude is indeterminate and all meridians coincide.
            glo
        } else {
            rlo_raw
        };
        if !(gla.is_finite() && glo.is_finite() && rla.is_finite() && rlo.is_finite()) {
            return;
        }
        if surface_gap(gla, glo, rla, rlo, ell) > residual_limit(s_g, s_r) {
            // On very long loxodromes one rounding of `s_rhumb` moves the end point; the
            // perpendicular residual does not depend on it.
            match perp_rhumb_residual_m(gla, glo, lat_r, lon_r, azi_r, s_r, ell) {
                Some(d_perp) if d_perp <= INTERSECT_RESIDUAL_MAX_M => {}
                _ => return,
            }
        }
        self.push(GeodRhumbHit {
            lat: if rla.abs() == 90.0 {
                rla
            } else {
                canon_zero(gla)
            },
            lon: wrap_lon180(glo),
            s_geod: canon_zero(s_g),
            s_rhumb: canon_zero(s_r),
        });
    }

    /// Enforces the bounds of the query on a verified crossing and records it.
    fn push(&mut self, hit: GeodRhumbHit) {
        let (s_g, s_r) = (hit.s_geod, hit.s_rhumb);
        if !self.accepts_s_geod(s_g) {
            return;
        }
        match self {
            Self::Unbounded { best_cost, best } => {
                let cost = s_g.abs() + s_r.abs();
                if cost < *best_cost {
                    *best_cost = cost;
                    *best = Some(hit);
                }
            }
            Self::Segment {
                len_g,
                len_r,
                hits,
                len,
                ..
            } => {
                if !(-SEG_TOL_M..=*len_r + SEG_TOL_M).contains(&s_r) {
                    return;
                }
                let hit = GeodRhumbHit {
                    s_geod: canon_zero(s_g.clamp(0.0, *len_g)),
                    s_rhumb: canon_zero(s_r.clamp(0.0, *len_r)),
                    ..hit
                };
                if *len < MAX_SEGMENT_HITS && !repeats(&hits[..*len], &hit) {
                    hits[*len] = hit;
                    *len += 1;
                }
            }
            Self::Next {
                s_geod_min,
                best_sg,
                best,
            } => {
                let sg_c = canon_zero(s_g.max(*s_geod_min));
                let prefer = match *best {
                    None => true,
                    Some(prev) if (sg_c - *best_sg).abs() <= NEXT_TIE_TOL_M => {
                        s_r.abs() < prev.s_rhumb.abs()
                    }
                    Some(_) => sg_c < *best_sg,
                };
                if prefer {
                    *best_sg = sg_c;
                    *best = Some(GeodRhumbHit {
                        s_geod: sg_c,
                        ..hit
                    });
                }
            }
            Self::Within {
                s_geod_min,
                s_geod_max,
                s_rhumb_max,
                out,
                len,
                start,
            } => {
                if s_rhumb_max.is_some_and(|sr_max| s_r.abs() > sr_max + SEG_TOL_M) {
                    return;
                }
                let hit = GeodRhumbHit {
                    s_geod: canon_zero(s_g.clamp(*s_geod_min, *s_geod_max)),
                    ..hit
                };
                let known = repeats(start.as_slice(), &hit) || repeats_ordered(&out[..*len], &hit);
                if *len < out.len() && !known {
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
            Self::Segment { hits, len, .. } => {
                let mut sorted = SegmentIntersections::EMPTY;
                for hit in &hits[..len] {
                    sorted.insert(*hit);
                }
                sorted
            }
            _ => SegmentIntersections::EMPTY,
        }
    }

    #[inline]
    fn finish_within(self) -> usize {
        match self {
            Self::Within {
                out,
                mut len,
                start,
                ..
            } => {
                // Sort collected hits by ascending s_geod (tie-break by |s_rhumb|)
                out[..len].sort_unstable_by(|a, b| {
                    a.s_geod
                        .total_cmp(&b.s_geod)
                        .then_with(|| a.s_rhumb.abs().total_cmp(&b.s_rhumb.abs()))
                });
                if let Some(start) = start {
                    // Without space for all hits the last one is left out
                    let place = out[..len].partition_point(|hit| hit.s_geod < start.s_geod);
                    if place < out.len() {
                        len = (len + 1).min(out.len());
                        out[place..len].rotate_right(1);
                        out[place] = start;
                    }
                }
                len
            }
            _ => 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Unwrapped Geodesic Evaluation Along sigma_12
// ---------------------------------------------------------------------------

/// Longitude difference (deg, modulo 360) from the start of a geodesic to the arc `sig12`, given
/// sine and cosine of the arc from the equator there.
#[inline]
fn longitude_from_start(line: &GeodLineState, sig12: f64, ssig2: f64, csig2: f64) -> f64 {
    let omg12 = f_atan2(line.salp0 * ssig2, csig2) - f_atan2(line.somg1, line.comg1);
    if line.is_sphere {
        return omg12 * RAD2DEG;
    }
    let b312 = sin_cos_series(true, ssig2, csig2, &line.c3a) - line.b31;
    (omg12 + line.a3c * (sig12 + b312)) * RAD2DEG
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

/// Auxiliary arc `sig12` (rad) corresponding to geodesic distance `s12` (m), by Karney's reverted
/// series (truncation error below `1e-16` rad for `|f| <= 0.01`).
#[inline]
fn sig12_from_s_geod(line: &GeodLineState, s12: f64) -> f64 {
    let tau12 = s12 * line.inv_b_a1;
    if line.is_sphere {
        return tau12;
    }
    let st = f_sin(tau12);
    let ct = f_cos(tau12);
    let b12 = -sin_cos_series(
        true,
        line.stau1 * ct + line.ctau1 * st,
        line.ctau1 * ct - line.stau1 * st,
        &line.c1pa,
    );
    tau12 - (b12 - line.b11)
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

    // The loxodrome crosses the equator only once
    if !collector.shared_ends().0.is_empty() {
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
                    collector.record_direct(line_g, lat_r, lon_r, azi_r, cand, s_r, ell);
                }
            }
        }
        CollectMode::Unbounded { .. } => {
            collector.record_direct(line_g, lat_r, lon_r, azi_r, s_g0, s_r, ell);
        }
        CollectMode::Next { s_geod_min, .. } => {
            let m0 = f_ceil((s_geod_min - NEXT_BOUND_TOL_M - s_g0) / circ) as i64;
            for dm in -1..=1 {
                let cand = s_g0 + circ * ((m0 + dm) as f64);
                collector.record_direct(line_g, lat_r, lon_r, azi_r, cand, s_r, ell);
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
                    collector.record_direct(line_g, lat_r, lon_r, azi_r, cand, s_r, ell);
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

/// Records the crossings of a meridian geodesic at `places`. A place is given by its distance from the
/// equator along the meridian and by the length of the loxodrome up to there. The geodesic passes it
/// once in every revolution.
#[allow(clippy::too_many_arguments)]
fn record_meridian_places(
    line_g: &GeodLineState,
    u0: f64,
    dir_sign: f64,
    places: &[(f64, f64)],
    quarter_m: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    ell: &EllipsoidParams,
    collector: &mut CollectMode,
) {
    let full_m = 4.0 * quarter_m;
    let step = dir_sign * full_m;
    let record = |collector: &mut CollectMode, s_g: f64, s_r: f64| {
        collector.record_direct(line_g, lat_r, lon_r, azi_r, s_g, s_r, ell);
    };
    if let CollectMode::Within {
        s_geod_min,
        s_geod_max,
        s_rhumb_max,
        ..
    } = *collector
    {
        // Lengths at the last pass before the range, in the order of the geodesic, so that the first
        // crossings remain if there is no space for all of them
        let mut passes = [(0.0, 0.0, 0.0, 0.0); 2];
        let mut len = 0;
        for &(u, s_r) in places {
            if s_rhumb_max.is_none_or(|most| s_r.abs() <= most + SEG_TOL_M) {
                let s_g0 = dir_sign * (u - u0);
                let turns = (s_geod_min - SEG_TOL_M - s_g0) / step;
                let turns = if step > 0.0 {
                    f_floor(turns)
                } else {
                    f_ceil(turns)
                };
                passes[len] = (s_g0 + step * turns, s_g0, turns, s_r);
                len += 1;
            }
        }
        if len == 0 {
            return;
        }
        passes[..len].sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
        let mut later = 0.0;
        loop {
            for &(_, s_g0, turns, s_r) in &passes[..len] {
                let s_g = s_g0 + step * (turns + later);
                let ahead = s_g <= s_geod_max + SEG_TOL_M && s_g + full_m > s_g;
                if !ahead || collector.is_within_full() {
                    return;
                }
                record(collector, s_g, s_r);
            }
            later += dir_sign;
        }
    }
    for &(u, s_r) in places {
        match *collector {
            CollectMode::Segment { .. } => {
                for j in -1..=1 {
                    record(collector, dir_sign * (u + full_m * (j as f64) - u0), s_r);
                }
            }
            CollectMode::Next { s_geod_min, .. } => {
                let s_g0 = dir_sign * (u - u0);
                // s_g(j) = s_g0 + step * j >= s_geod_min - NEXT_BOUND_TOL_M
                let j0 = if step > 0.0 {
                    f_ceil((s_geod_min - NEXT_BOUND_TOL_M - s_g0) / step) as i64
                } else {
                    f_floor((s_geod_min - NEXT_BOUND_TOL_M - s_g0) / step) as i64
                };
                for dj in -1..=1 {
                    record(collector, s_g0 + step * ((j0 + dj) as f64), s_r);
                }
            }
            _ => {
                let j0 = f_rint((u0 - u) / full_m) as i64;
                for dj in -1..=1 {
                    let s_g = dir_sign * (u + full_m * ((j0 + dj) as f64) - u0);
                    record(collector, s_g, s_r);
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
    phi_chi: &[f64; 8],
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
        let poles = [quarter_m, -quarter_m].map(|u_p| (u_p, c_r_unit * (u_p - u_r)));
        record_meridian_places(
            line_g, u0, dir_sign, &poles, quarter_m, lat_r, lon_r, azi_r, ell, collector,
        );
        return;
    }

    // D2: Non-meridional rhumb anchored at a pole only exists at s_r == 0 (that pole)
    if lat_r.abs() == 90.0 {
        let pole = [(quarter_m.copysign(lat_r), 0.0)];
        record_meridian_places(
            line_g, u0, dir_sign, &pole, quarter_m, lat_r, lon_r, azi_r, ell, collector,
        );
        return;
    }

    let (y_r, x_r) = sincosd_lat(lat_r);

    // D3: Parallel rhumb (`c_r_unit == 0.0`)
    if c_r_unit == 0.0 {
        let is_segment = collector.is_segment();
        let r_par = parallel_radius_sc(y_r, x_r, ell);
        let circ_par = TAU * r_par;
        let u_lat = ell.rq * mu_rad_from_lat(lat_r, ell);
        let places = [(lon_fwd, u_lat), (lon_anti, 2.0 * quarter_m - u_lat)]
            .map(|(lon_m, u)| (u, s_r_unit * r_par * (ang_diff(lon_r, lon_m) * DEG2RAD)));
        let mut record = |places: &[(f64, f64)]| {
            record_meridian_places(
                line_g, u0, dir_sign, places, quarter_m, lat_r, lon_r, azi_r, ell, collector,
            );
        };
        if is_segment {
            for (u, s_r) in places {
                record(&[0.0, circ_par, -circ_par].map(|shift| (u, s_r + shift)));
            }
        } else {
            record(&places);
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
                            collector.record_direct(line_g, lat_r, lon_r, azi_r, s_g_p, s_r_p, ell);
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
                                && let Some((lat_k, yk, xk)) = psi_to_geodetic(psi_k, ell, phi_chi)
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
                                    collector
                                        .record_direct(line_g, lat_r, lon_r, azi_r, s_g, s_r, ell);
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
                            collector.record_direct(line_g, lat_r, lon_r, azi_r, s_g_p, s_r_p, ell);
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
        // The loxodrome of a segment crosses a half meridian only once
        let (ends, _) = collector.shared_ends();
        if ends.iter().any(|h| ang_diff(h.lon, lon_m).abs() < 90.0) {
            continue;
        }
        let dlam0 = ang_diff(lon_r, lon_m) * DEG2RAD;

        let mut ks = [0i64; 24];
        let mut nk = 0usize;
        // The sheets that are sufficient come first
        let mut sufficient = 24;

        if collector.is_segment() {
            for k in -1..=1 {
                push_unique_i64(&mut ks, &mut nk, k);
            }
        } else {
            let sheet = |psi: f64| to_sheet_i64(((psi - psi_r) / cot_r - dlam0) / TAU);
            let anchor = psi_anchor_opt.and_then(sheet);
            if matches!(*collector, CollectMode::Unbounded { .. }) {
                // The sum of both lengths increases with the distance from the parallel on which the
                // loxodrome starts, so the first sheet on each side of it contains the best crossing
                push_unique_i64(&mut ks, &mut nk, 0);
                push_unique_i64(&mut ks, &mut nk, if dlam0 > 0.0 { -1 } else { 1 });
                sufficient = nk;
            } else if let Some(kg) = anchor {
                // The next crossing lies on the first sheet from the start of the query
                for dk in [0, 1, -1, 2, -2] {
                    push_unique_i64(&mut ks, &mut nk, kg.saturating_add(dk));
                }
                sufficient = nk;
            }
            for k in -4..=4 {
                push_unique_i64(&mut ks, &mut nk, k);
            }
            if let Some(kg) = anchor {
                for dk in -4..=4 {
                    push_unique_i64(&mut ks, &mut nk, kg.saturating_add(dk));
                }
            }
        }

        for (i, &k) in ks[..nk].iter().enumerate() {
            if i == sufficient && collector.has_one() {
                break;
            }
            let kf = k as f64;
            let dlam_k = (dlam0 + TWO_PI_LO * kf) + TWO_PI_HI * kf;
            let psi_k = psi_r + cot_r * dlam_k;
            let Some((lat_k, yk, xk)) = psi_to_geodetic(psi_k, ell, phi_chi) else {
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
                        let pole = [(u_p, s_r)];
                        record_meridian_places(
                            line_g, u0, dir_sign, &pole, quarter_m, lat_r, lon_r, azi_r, ell,
                            collector,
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
            let place = [(u_base, s_r)];
            record_meridian_places(
                line_g, u0, dir_sign, &place, quarter_m, lat_r, lon_r, azi_r, ell, collector,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// General Case: Oblique Geodesic (`Clairaut + Mercator`)
// ---------------------------------------------------------------------------

/// Limits of the sheets for a loxodrome of finite length: its longitudes relative to its start,
/// eastward positive in the reflected picture of [`CrossingPair`].
type LongitudeLimits = Option<(f64, f64)>;

/// An oblique geodesic and a loxodrome that is not a parallel.
struct GeneralPair<'a> {
    pair: CrossingPair,
    samples: &'a mut CrossingSamples,
    /// Equatorial radius (m), `|cos(alpha_r)|`.
    a: f64,
    c_r_abs: f64,
}

/// End point of a piece of the geodesic on which the sheet coordinate and the cost are monotone.
#[derive(Copy, Clone)]
struct Knot {
    /// Half revolution and offset from its node.
    m: i64,
    offset: f64,
    /// Sheet coordinate.
    k: f64,
    /// Signed length of the geodesic from its start (m).
    s_g: f64,
    /// `|s_geod| + |s_rhumb|` (m).
    cost: f64,
}

/// Break points of one half revolution by ascending offset from its node: special arc and its sign.
#[derive(Copy, Clone)]
struct Breaks {
    list: [(usize, f64); 6],
    len: usize,
}

impl Breaks {
    fn insert(&mut self, arcs: &[Arc; 8], arc: usize, sign: f64) {
        let mut j = self.len;
        while j > 0 && self.list[j - 1].1 * arcs[self.list[j - 1].0].x > sign * arcs[arc].x {
            self.list[j] = self.list[j - 1];
            j -= 1;
        }
        self.list[j] = (arc, sign);
        self.len += 1;
    }
}

impl<'a> GeneralPair<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        line_g: &GeodLineState,
        lat_g: f64,
        lat_r: f64,
        lon_r: f64,
        s_r: f64,
        c_r: f64,
        ell: &EllipsoidParams,
        iso: &[f64; 8],
        samples: &'a mut CrossingSamples,
    ) -> Self {
        let pair = CrossingPair::new(line_g, lat_g, lat_r, lon_r, s_r, c_r, ell, iso);
        samples.start(&pair);
        Self {
            pair,
            samples,
            a: ell.a,
            c_r_abs: c_r.abs(),
        }
    }

    /// Longitudes that the loxodrome can reach, relative to its start, in the reflected picture.
    fn reflect_limits(&self, limits: Option<(f64, f64)>) -> LongitudeLimits {
        limits.map(|(lo, hi)| {
            if self.pair.east > 0.0 {
                (lo, hi)
            } else {
                (-hi, -lo)
            }
        })
    }

    /// Position and lengths of a crossing. Returns `None` if the point misses the loxodrome by more
    /// than the residual ceiling according to the closed-form equations of both curves.
    fn hit(&self, c: &Crossing) -> Option<GeodRhumbHit> {
        let (hits, gaps) = self.pair.hits(core::slice::from_ref(c));
        accepted(&hits[0], gaps[0]).then_some(hits[0])
    }

    /// The point at which the geodesic touches the sheet next to `k` within the snap ceiling, at
    /// the critical arc of the half revolution `m` on the given side of its node. `k` is an
    /// extremum of the sheet coordinate; there is no contact if it reaches the sheet, because then
    /// the curves cross.
    fn contact(&self, m: i64, ahead: bool, k: f64, maximum: bool) -> Option<Crossing> {
        let n = f_rint(k);
        let short = if maximum { k < n } else { k > n };
        if !short || n.abs() > MAX_SHEET_K {
            return None;
        }
        let arc = &self.pair.arcs[CRITICAL];
        let dir = if ahead { 1.0 } else { -1.0 };
        let f = self
            .pair
            .residual(m, dir * arc.lam, dir * parity(m) * arc.psi, n);
        ((f * self.c_r_abs).abs() * (self.a * arc.cbet) <= TANGENT_SNAP_TOL_M)
            .then(|| self.pair.contact(m, ahead, n))
    }

    // -----------------------------------------------------------------------
    // Nearest crossing: First-Integer Rule
    // -----------------------------------------------------------------------

    /// Break points between which the sheet coordinate `K` and the cost `|s_geod| + |s_rhumb|` are
    /// monotone: node, vertex, critical arcs with their mirror images, and the arc at the start
    /// latitude of the loxodrome. The start of the geodesic is the remaining break point.
    fn breaks(&self, m: i64) -> Breaks {
        let p = &self.pair;
        let mut b = Breaks {
            list: [(NODE, 1.0); 6],
            len: 0,
        };
        b.insert(&p.arcs, NODE, 1.0);
        b.insert(&p.arcs, VERTEX, 1.0);
        if p.has_critical {
            b.insert(&p.arcs, CRITICAL, -1.0);
            b.insert(&p.arcs, CRITICAL, 1.0);
        }
        if p.has_level {
            let northern = p.north * parity(m) > 0.0;
            b.insert(
                &p.arcs,
                LEVEL,
                if (p.y_r > 0.0) == northern { 1.0 } else { -1.0 },
            );
        }
        b
    }

    fn knot(&self, m: i64, (arc, sign): (usize, f64)) -> Knot {
        let p = &self.pair;
        let at = &p.arcs[arc];
        let lat_sign = sign * parity(m);
        let s_g = (m as f64 * p.s_half - p.start().s) + sign * at.s;
        Knot {
            m,
            offset: sign * at.x,
            k: p.sheet(m, sign * at.lam, lat_sign * at.psi),
            s_g,
            cost: s_g.abs() + p.m_per_mu * (lat_sign * at.mu - p.mu0).abs(),
        }
    }

    /// Keeps a crossing if it is cheaper than the best one so far.
    fn improve(&self, c: &Crossing, best_cost: &mut f64, best: &mut Option<GeodRhumbHit>) {
        if let Some(hit) = self.hit(c) {
            let cost = hit.s_geod.abs() + hit.s_rhumb.abs();
            if cost < *best_cost {
                *best_cost = cost;
                *best = Some(hit);
            }
        }
    }

    /// Crossing with the smallest `|s_geod| + |s_rhumb|`.
    ///
    /// On each piece between two break points, `K` and the cost are monotone. The sheets that cross
    /// a piece are the integers between its end values of `K`, so the first integer from the
    /// cheaper end is the only candidate of the piece. The search goes outward from the start of
    /// the geodesic in both directions and ends as soon as `|s_geod|` plus the smallest possible
    /// `|s_rhumb|` exceeds the best cost.
    fn nearest(&mut self, s_r_min: f64) -> Option<GeodRhumbHit> {
        let breaks = [self.breaks(0), self.breaks(1)];
        let of = |m: i64| &breaks[(m & 1) as usize];
        let p = &self.pair;
        // Rounding error of the costs of the break points
        let slack = 1e-15 * (self.a + p.m_per_mu);
        let start = Knot {
            m: 0,
            offset: p.start().x,
            k: p.k_start,
            s_g: 0.0,
            cost: p.m_per_mu * (p.start().mu - p.mu0).abs(),
        };

        // First break point ahead of and behind the start
        let first = of(0);
        let offset = |i: usize| first.list[i].1 * p.arcs[first.list[i].0].x;
        let ahead = (0..first.len).find(|&i| offset(i) > start.offset);
        let behind = (0..first.len).rev().find(|&i| offset(i) < start.offset);
        let mut next = [
            ahead.map_or((1, 0), |i| (0, i)),
            behind.map_or((-1, of(-1).len - 1), |i| (0, i)),
        ];
        let mut near = [start, start];
        let mut done = [false, false];
        let mut best_cost = f64::INFINITY;
        let mut best: Option<GeodRhumbHit> = None;

        for _ in 0..MAX_PIECES {
            if done[0] && done[1] {
                break;
            }
            for d in 0..2 {
                if done[d] {
                    continue;
                }
                let a = near[d];
                if a.s_g.abs() + s_r_min - slack >= best_cost {
                    done[d] = true;
                    continue;
                }
                let (m, i) = next[d];
                let (arc, sign) = of(m).list[i];
                let b = self.knot(m, (arc, sign));
                near[d] = b;
                next[d] = if d == 0 {
                    if i + 1 == of(m).len {
                        (m + 1, 0)
                    } else {
                        (m, i + 1)
                    }
                } else if i == 0 {
                    (m - 1, of(m - 1).len - 1)
                } else {
                    (m, i - 1)
                };

                // First integer from the cheaper end
                let (lo, hi) = if a.cost <= b.cost { (&a, &b) } else { (&b, &a) };
                if lo.cost - slack >= best_cost {
                    continue;
                }
                let rising = hi.k > lo.k;
                let n = if rising { f_ceil(lo.k) } else { f_floor(lo.k) };
                let crossed = if rising { n <= hi.k } else { n >= hi.k };
                if crossed && n.abs() <= MAX_SHEET_K {
                    // Quarter turn of the piece: its node and the direction from it
                    let (m, forward) = if d == 0 {
                        (b.m, b.offset > 0.0)
                    } else if arc == VERTEX {
                        (b.m + 1, false)
                    } else {
                        (b.m, b.offset >= 0.0)
                    };
                    let from_node = |k: &Knot| (k.m - m) as f64 * PI + k.offset;
                    let middle = 0.5 * (from_node(&a) + from_node(&b));
                    let inner = self.pair.has_critical && middle.abs() < self.pair.arcs[CRITICAL].x;
                    let c = self.samples.crossing(&self.pair, m, forward, inner, n);
                    self.improve(&c, &mut best_cost, &mut best);
                }
                if arc == CRITICAL
                    && self.pair.side(b.m) == Side::Folded
                    && let Some(c) = self.contact(b.m, sign > 0.0, b.k, a.k < b.k)
                {
                    self.improve(&c, &mut best_cost, &mut best);
                }
            }
        }
        best
    }

    // -----------------------------------------------------------------------
    // Crossings in the order of the geodesic
    // -----------------------------------------------------------------------

    /// Index of the part of the geodesic between two consecutive critical arcs that contains a
    /// piece of a quarter turn. The sheet coordinate is monotone there, so a crossing is determined
    /// by its branch and its sheet.
    fn branch(&self, m: i64, ahead: bool, inner: bool) -> i64 {
        if !self.pair.has_critical {
            0
        } else if inner || self.pair.side(m) == Side::Plain {
            m
        } else if ahead {
            m + 1
        } else {
            m - 1
        }
    }

    /// Visits all crossings and contacts with `sig_lo <= sigma_12 <= sig_hi` in ascending order,
    /// until `visit` returns `false`. Crossings slightly outside the interval can appear as well.
    /// Outputs are computed for up to `block <= 8` crossings at once.
    ///
    /// Every quarter turn is divided at its critical arc into pieces on which the sheet coordinate
    /// `K` is monotone, so the sheets of a piece are the integers between its end values. Crossings
    /// in `known`, given by branch and sheet, are left out.
    #[allow(clippy::too_many_arguments)]
    fn walk(
        &mut self,
        sig_lo: f64,
        sig_hi: f64,
        margin: f64,
        limits: LongitudeLimits,
        latitudes: Option<(f64, f64)>,
        known: &[(i64, f64)],
        block: usize,
        visit: &mut dyn FnMut(&GeodRhumbHit) -> bool,
    ) {
        /// Sheet coordinate, longitude from the start, and sine of the reduced latitude.
        #[derive(Copy, Clone)]
        struct End {
            k: f64,
            lam: f64,
            sbet: f64,
        }
        let end = |p: &CrossingPair, m: i64, sign: f64, arc: &Arc| End {
            k: p.sheet(m, sign * arc.lam, sign * parity(m) * arc.psi),
            lam: p.longitude(m, sign * arc.lam),
            sbet: sign * parity(m) * p.north * arc.sbet,
        };
        // Contacts are accepted up to `margin` beyond the ends of the interval. Its sheets begin and
        // end at the ends themselves, moved by the rounding error of an arc, so that a tightly wound
        // loxodrome has no superfluous crossings.
        let x_lo = self.pair.start().x + (sig_lo - margin);
        let x_hi = self.pair.start().x + (sig_hi + margin);
        let sig_from = sig_lo - ARC_ROUNDING * (1.0 + sig_lo.abs());
        let sig_to = sig_hi + ARC_ROUNDING * (1.0 + sig_hi.abs());
        let x_from = self.pair.start().x + sig_from;
        let x_to = self.pair.start().x + sig_to;
        let points = self.pair.points([sig_from, sig_to]);
        let from = end(&self.pair, points[0].0, 1.0, &points[0].1);
        let to = end(&self.pair, points[1].0, 1.0, &points[1].1);
        // Rounding error of K at the ends of the interval
        let tangent = self.pair.tan.abs();
        let guard_lo = (1e-12 + 4e-16 * tangent) * (1.0 + sig_lo.abs());
        let guard_hi = (1e-12 + 4e-16 * tangent) * (1.0 + sig_hi.abs());
        let lam_pad = (2.0 * SEG_TOL_M / (self.a * self.pair.s0)).min(TAU);

        let first = f_floor(x_lo / FRAC_PI_2) as i64;
        for q in first..first.saturating_add(MAX_QUARTERS) {
            if q as f64 * FRAC_PI_2 >= x_hi {
                return;
            }
            let ahead = q & 1 == 0;
            let m = if ahead { q >> 1 } else { (q + 1) >> 1 };
            let dir = if ahead { 1.0 } else { -1.0 };
            let folded = self.pair.has_critical && self.pair.side(m) == Side::Folded;
            // End points of the pieces in the direction of travel
            let ends = match (ahead, folded) {
                (true, true) => [NODE, CRITICAL, VERTEX],
                (false, true) => [VERTEX, CRITICAL, NODE],
                (true, false) => [NODE, VERTEX, VERTEX],
                (false, false) => [VERTEX, NODE, NODE],
            };
            let x_of = |p: &CrossingPair, arc: usize| m as f64 * PI + dir * p.arcs[arc].x;
            for i in 0..if folded { 2 } else { 1 } {
                let (xa, xb) = (x_of(&self.pair, ends[i]), x_of(&self.pair, ends[i + 1]));
                if xb < x_lo {
                    continue;
                }
                if xa > x_hi {
                    return;
                }
                let a = end(&self.pair, m, dir, &self.pair.arcs[ends[i]]);
                let b = end(&self.pair, m, dir, &self.pair.arcs[ends[i + 1]]);
                let (starts_here, ends_here) = (xa <= x_from, xb >= x_to);
                let cut_a = if starts_here { from } else { a };
                let cut_b = if ends_here { to } else { b };

                let visible = xb >= x_from
                    && xa <= x_to
                    && latitudes.is_none_or(|(lo, hi)| {
                        cut_a.sbet.max(cut_b.sbet) >= lo && cut_a.sbet.min(cut_b.sbet) <= hi
                    });
                if visible {
                    let up = b.k > a.k;
                    let step = if up { 1.0 } else { -1.0 };
                    // Integers of the piece; one that lies exactly at its start belongs to the
                    // piece before
                    let mut n = if up { f_ceil(a.k) } else { f_floor(a.k) };
                    if n == a.k && !starts_here {
                        n += step;
                    }
                    let mut last = if up { f_floor(b.k) } else { f_ceil(b.k) };
                    if starts_here {
                        n = if up {
                            n.max(f_ceil(from.k - guard_lo))
                        } else {
                            n.min(f_floor(from.k + guard_lo))
                        };
                    }
                    if ends_here {
                        last = if up {
                            last.min(f_floor(to.k + guard_hi))
                        } else {
                            last.max(f_ceil(to.k - guard_hi))
                        };
                    }
                    if let Some((lo, hi)) = limits {
                        // The crossing has the longitude Lambda - lambda_0 - 2 pi n on the
                        // loxodrome
                        let lam0 = self.pair.lam0;
                        let n_min = f_ceil((cut_a.lam - lam0 - hi - lam_pad) / TAU);
                        let n_max = f_floor((cut_b.lam - lam0 - lo + lam_pad) / TAU);
                        (n, last) = if up {
                            (n.max(n_min), last.min(n_max))
                        } else {
                            (n.min(n_max), last.max(n_min))
                        };
                    }
                    n = n.clamp(-MAX_SHEET_K, MAX_SHEET_K);
                    last = last.clamp(-MAX_SHEET_K, MAX_SHEET_K);

                    let inner = folded && (i == 0) == ahead;
                    let branch = self.branch(m, ahead, inner);
                    let mut remaining = (last - n) * step + 1.0;
                    while remaining >= 1.0 {
                        let mut found = [Crossing::default(); 8];
                        let mut len = 0;
                        while remaining >= 1.0 && len < block {
                            if !known.contains(&(branch, n)) {
                                found[len] = self.samples.crossing(&self.pair, m, ahead, inner, n);
                                len += 1;
                            }
                            n += step;
                            remaining -= 1.0;
                        }
                        let (hits, gaps) = self.pair.hits(&found[..len]);
                        for (hit, gap) in hits[..len].iter().zip(gaps) {
                            if accepted(hit, gap) && !visit(hit) {
                                return;
                            }
                        }
                    }
                }
                if folded
                    && i == 0
                    && xb >= x_lo
                    && xb <= x_hi
                    && let Some(c) = self.contact(m, ahead, b.k, b.k > a.k)
                    && !known
                        .iter()
                        .any(|&(j, n)| n == c.n && (j == m || j == self.branch(m, ahead, false)))
                    && let Some(hit) = self.hit(&c)
                    && !visit(&hit)
                {
                    return;
                }
            }
        }
    }

    /// Records crossings in the order of the geodesic.
    #[allow(clippy::too_many_arguments)]
    fn collect(
        &mut self,
        sig_lo: f64,
        sig_hi: f64,
        margin: f64,
        limits: LongitudeLimits,
        latitudes: Option<(f64, f64)>,
        block: usize,
        collector: &mut CollectMode,
    ) {
        // Branch and sheet of the end points that are recorded already
        let mut known = [(0, f64::NAN); 2];
        for (known, &arc) in known.iter_mut().zip(collector.shared_ends().1) {
            let (m, at) = self.pair.points([arc; 2])[0];
            let inner = at.x.abs() < self.pair.arcs[CRITICAL].x;
            let k = self.pair.sheet(m, at.lam, parity(m) * at.psi);
            *known = (self.branch(m, at.x >= 0.0, inner), f_rint(k));
        }
        let mut visit = |hit: &GeodRhumbHit| {
            collector.push(*hit);
            !collector.is_complete()
        };
        self.walk(
            sig_lo, sig_hi, margin, limits, latitudes, &known, block, &mut visit,
        );
    }
}

/// Acceptance test for a computed crossing at the distance `gap` (m) from the loxodrome.
#[inline]
fn accepted(hit: &GeodRhumbHit, gap: f64) -> bool {
    gap <= residual_limit(hit.s_geod, hit.s_rhumb) && hit.lat.is_finite() && hit.lon.is_finite()
}

/// Crossings of an oblique geodesic with a parallel: `sin(sigma) = sin(beta_r) / cos(alpha_0)`.
#[allow(clippy::too_many_arguments)]
fn solve_parallel(
    line_g: &GeodLineState,
    lat_r: f64,
    lon_r: f64,
    s_r_unit: f64,
    sig_lo: f64,
    sig_hi: f64,
    ell: &EllipsoidParams,
    collector: &mut CollectMode,
) {
    let (y_r, x_r) = sincosd_lat(lat_r);
    let (sbet_r, cbet_r) = norm2(line_g.f1 * y_r, x_r);
    let (s0, c0) = (line_g.salp0.abs(), line_g.calp0);
    if ell.a * (sbet_r.abs() * s0 - cbet_r * c0) > TANGENT_SNAP_TOL_M {
        return; // the parallel lies outside the latitude band of the geodesic
    }
    let r_par = parallel_radius_sc(y_r, x_r, ell);
    let ssig = (sbet_r / c0).clamp(-1.0, 1.0);
    // cos(alpha_0)^2 - sin(beta_r)^2 = cos(beta_r)^2 - sin(alpha_0)^2 from the smaller terms, which
    // have the smaller rounding errors
    let rest = if c0 < s0 {
        (c0 - sbet_r.abs()) * (c0 + sbet_r.abs())
    } else {
        (cbet_r - s0) * (cbet_r + s0)
    };
    let csig = f_sqrt(rest.max(0.0)) / c0;
    let sig = f_atan2(ssig, csig);
    let sig1 = f_atan2(line_g.ssig1, line_g.csig1);

    let mut visit = |turn: f64, second: bool| -> bool {
        // sigma_2 = sig + 2 pi turn on the way toward the vertex, pi - sig + 2 pi turn behind it
        let (base, csig2) = if second {
            (PI - sig, -csig)
        } else {
            (sig, csig)
        };
        let sig12 = (base - sig1) + (TWO_PI_HI * turn + TWO_PI_LO * turn);
        // An exactly shared end point on the same side of the vertex is recorded already
        let recorded = |&end: &f64| {
            (end - sig12).abs() < FRAC_PI_2 && (csig == 0.0 || (f_cos(sig1 + end) < 0.0) == second)
        };
        if sig12 < sig_lo || sig12 > sig_hi || collector.shared_ends().1.iter().any(recorded) {
            return true;
        }
        let lon = wrap_lon180(line_g.lon1_norm + longitude_from_start(line_g, sig12, ssig, csig2));
        let s_r0 = s_r_unit * r_par * (ang_diff(lon_r, lon) * DEG2RAD);
        let hit = |s_r: f64| GeodRhumbHit {
            lat: canon_zero(lat_r),
            lon,
            s_geod: canon_zero(s_geod_from_sig12(line_g, sig12, ssig, csig2)),
            s_rhumb: canon_zero(s_r),
        };
        collector.push(hit(s_r0));
        if collector.is_segment() {
            let circ = TAU * r_par;
            collector.push(hit(s_r0 + circ));
            collector.push(hit(s_r0 - circ));
        }
        !collector.is_complete()
    };

    let first = f_floor((sig_lo + sig1) / TAU) - 1.0;
    let last = if sig_hi.is_finite() {
        f_ceil((sig_hi + sig1) / TAU) + 1.0
    } else {
        first + 4.0
    }
    .min(first + MAX_QUARTERS as f64 / 4.0);
    let mut turn = first;
    while turn <= last {
        // A single point where the parallel touches the vertex
        if !visit(turn, false) || (csig > 0.0 && !visit(turn, true)) {
            return;
        }
        turn += 1.0;
    }
}

/// Returns `true` if the hit coincides with one of the recorded hits within the deduplication
/// distance.
#[inline]
fn repeats(hits: &[GeodRhumbHit], hit: &GeodRhumbHit) -> bool {
    hits.iter().any(|h| {
        (h.s_geod - hit.s_geod).abs() <= DEDUP_TOL_M
            && (h.s_rhumb - hit.s_rhumb).abs() <= DEDUP_TOL_M
    })
}

/// Same test for hits in ascending order along the geodesic, which only looks at those within the
/// deduplication distance.
#[inline]
fn repeats_ordered(hits: &[GeodRhumbHit], hit: &GeodRhumbHit) -> bool {
    hits.iter()
        .rev()
        .take_while(|h| (h.s_geod - hit.s_geod).abs() <= DEDUP_TOL_M)
        .any(|h| (h.s_rhumb - hit.s_rhumb).abs() <= DEDUP_TOL_M)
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

/// Compute exact minimum rhumb arc length `s_r_min` from `(y_r, x_r)` to the geodesic's closed
/// latitude band `[-phi_max, +phi_max]`, for a rhumb line that is not a parallel.
#[inline]
fn geod_band_s_r_min(
    line_g: &GeodLineState,
    y_r: f64,
    x_r: f64,
    c_r: f64,
    ell: &EllipsoidParams,
) -> f64 {
    let (y_max, x_max) = if line_g.is_sphere {
        (line_g.calp0, line_g.salp0.abs())
    } else {
        norm2(line_g.calp0, line_g.f1 * line_g.salp0.abs())
    };
    let y_r_abs = y_r.abs();
    if y_r_abs <= y_max {
        return 0.0;
    }
    let c2_max = (x_max - y_max) * (x_max + y_max);
    let xy_max = x_max * y_max;
    let (_, mu_gap, _) = diff_mu_psi_from_sc(y_max, x_max, c2_max, xy_max, y_r_abs, x_r, ell);
    let m_gap = (ell.rq * mu_gap).abs();
    // Subtract a 1 m conservative cushion so binary64 rounding never under-searches
    (m_gap / c_r.abs() - 1.0).max(0.0)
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

/// Compute optional unwrapped rhumb longitude bounds relative to the start of the rhumb line
/// (preserving the finite opposite-side bound when only one pole is reached) and finite reachable
/// reduced-latitude sine bounds `[sbet_lo, sbet_hi]` for `|s_rhumb| <= s_rhumb_max`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn rhumb_range_lam_bounds(
    lat_r: f64,
    azi_r: f64,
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
        return (Some((-1e-6, 1e-6)), sbet_bounds);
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
        let (lat_e, _) = rhumb_direct_ellipsoid_scalar(lat_r, 0.0, azi_r, s_signed, ell);
        if !(lat_e.is_finite() && lat_e.abs() < 90.0) {
            return inf_sign * f64::INFINITY;
        }
        let (ye, xe) = sincosd_lat(lat_e);
        let psi_e = psi_exact_from_sc(ye, xe, ell);
        if !psi_e.is_finite() {
            return inf_sign * f64::INFINITY;
        }
        let lam_e = (psi_e - psi_r) * tan_r;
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

/// Closed forms of equatorial and meridian geodesics. Returns `false` for all other geodesics.
#[allow(clippy::too_many_arguments)]
fn solve_special_lines(
    line_g: &GeodLineState,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    s_r: f64,
    c_r: f64,
    ell: &EllipsoidParams,
    series: &CrossingSeries,
    collector: &mut CollectMode,
) -> bool {
    if line_g.calp0 <= SPECIAL_GEOD_TOL {
        solve_equatorial_geodesic(line_g, lat_r, lon_r, azi_r, s_r, c_r, ell, collector);
        return true;
    }
    if line_g.salp0.abs() <= SPECIAL_GEOD_TOL {
        solve_meridian_geodesic(
            line_g,
            lat_r,
            lon_r,
            azi_r,
            s_r,
            c_r,
            ell,
            &series.phi_chi,
            collector,
        );
        return true;
    }
    false
}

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
    series: &CrossingSeries,
    samples: &mut CrossingSamples,
) -> (f64, f64, f64, f64) {
    const NONE: (f64, f64, f64, f64) = (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    if !(ell_is_valid(ell)
        && lat_g.abs() <= 90.0
        && lon_g.is_finite()
        && azi_g.is_finite()
        && lat_r.abs() <= 90.0
        && lon_r.is_finite()
        && azi_r.is_finite())
    {
        return NONE;
    }

    let line_g = GeodLineState::new_ellipsoid(lat_g, lon_g, azi_g, geod_ell);
    if !line_g.valid {
        return NONE;
    }

    let (s_r, c_r) = sincosd(azi_r);
    let mut collector = CollectMode::unbounded();
    if solve_special_lines(
        &line_g,
        lat_r,
        lon_r,
        azi_r,
        s_r,
        c_r,
        ell,
        series,
        &mut collector,
    ) {
        return collector.finish_unbounded();
    }

    // Oblique/parallel rhumb starting at a pole cannot leave the pole, and a non-meridian
    // geodesic never passes through either pole.
    if lat_r.abs() == 90.0 && s_r != 0.0 {
        return NONE;
    }

    // Exact coincident start point fast path (general non-collinear geodesic)
    if lat_g == lat_r && ang_diff(lon_g, lon_r) == 0.0 {
        return (canon_zero(lat_g), wrap_lon180(lon_g), 0.0, 0.0);
    }

    if c_r == 0.0 {
        // Both lengths of the first crossing are at most half a circumference
        let reach = TAU + 0.1;
        solve_parallel(
            &line_g,
            lat_r,
            lon_r,
            s_r,
            -reach,
            reach,
            ell,
            &mut collector,
        );
        return collector.finish_unbounded();
    }

    let mut general = GeneralPair::new(
        &line_g,
        lat_g,
        lat_r,
        lon_r,
        s_r,
        c_r,
        ell,
        &series.iso,
        samples,
    );
    let s_r_min = geod_band_s_r_min(&line_g, general.pair.y_r, general.pair.x_r, c_r, ell);
    general
        .nearest(s_r_min)
        .map_or(NONE, GeodRhumbHit::to_tuple)
}

/// Results of a query with one crossing: `lat`, `lon`, `s_geod`, `s_rhumb`.
type Hit = (f64, f64, f64, f64);

/// An ellipsoid with the constants of the solvers.
#[derive(Copy, Clone)]
struct Body<'a> {
    ell: &'a EllipsoidParams,
    geod: &'a GeodesicEllipsoid,
    series: &'a CrossingSeries,
    inverse: Inverse<'a>,
    /// Present if the ellipsoid resembles the Earth.
    earth: Option<&'a Earth>,
}

impl<'a> Body<'a> {
    /// The constants that the vector kernels need.
    #[inline]
    fn shape(&self) -> Shape<'a> {
        Shape {
            ell: self.ell,
            geod: self.geod,
            iso: &self.series.iso,
            inverse: self.inverse,
        }
    }
}

impl Body<'static> {
    const WGS84: Self = Self {
        ell: &EllipsoidParams::WGS84,
        geod: &WGS84_GEOD,
        series: &CrossingSeries::WGS84,
        inverse: Inverse::Samples(&InverseSeries::WGS84),
        earth: Some(&Earth::WGS84),
    };
}

/// Runs `solve` with the constants of any ellipsoid.
#[inline]
fn on_ellipsoid<T>(ell: &EllipsoidParams, solve: impl FnOnce(Body) -> T) -> T {
    let geod = GeodesicEllipsoid::from_ellipsoid_params(ell);
    let earth = Earth::new(ell.a, ell.f);
    let (samples, newton);
    let inverse = if let Some(earth) = &earth {
        Inverse::Samples(&earth.inverse)
    } else if let Some(series) = InverseSeries::new(ell.a, ell.f) {
        samples = series;
        Inverse::Samples(&samples)
    } else {
        newton = GeodSimdParams::from_geod(&geod);
        Inverse::Newton(&newton)
    };
    solve(Body {
        ell,
        geod: &geod,
        series: &CrossingSeries::of(ell),
        inverse,
        earth: earth.as_ref(),
    })
}

/// A query with `W` inputs and one crossing per pair of lines.
trait Query<const W: usize>: Copy + Send + Sync {
    /// Solves the pairs for which one evaluation is sufficient, and sets the bits of all others in
    /// `left`. The result is `false` if the query has no such way.
    #[inline]
    fn at_once(self, columns: [&[f64]; W], out: Output, left: &mut [u64], earth: &Earth) -> bool {
        let _ = (columns, out, left, earth);
        false
    }

    /// Solves up to `N` pairs in lockstep. Set bits of the result mark the pairs that are left over.
    fn in_lockstep<const N: usize>(
        self,
        block: &mut Block<N>,
        columns: [&[f64]; W],
        shape: Shape,
    ) -> u64;

    /// Solves one pair.
    fn alone(self, input: [f64; W], body: Body, samples: &mut CrossingSamples) -> Hit;

    /// Corrects results that are known without rounding errors.
    #[inline]
    fn finish(self, columns: [&[f64]; W], out: &mut Output) {
        let _ = (columns, out);
    }
}

/// Closest crossing of `lat_g, lon_g, azi_g, lat_r, lon_r, azi_r`.
#[derive(Copy, Clone)]
struct Closest;

impl Query<6> for Closest {
    #[inline]
    fn at_once(self, columns: [&[f64]; 6], out: Output, left: &mut [u64], earth: &Earth) -> bool {
        closest_crossings(columns, out, left, earth);
        true
    }

    #[inline]
    fn in_lockstep<const N: usize>(
        self,
        block: &mut Block<N>,
        columns: [&[f64]; 6],
        shape: Shape,
    ) -> u64 {
        block.nearest(columns, shape)
    }

    #[inline]
    fn alone(self, input: [f64; 6], body: Body, samples: &mut CrossingSamples) -> Hit {
        let [lat_g, lon_g, azi_g, lat_r, lon_r, azi_r] = input;
        solve_unbounded_core(
            lat_g,
            lon_g,
            azi_g,
            lat_r,
            lon_r,
            azi_r,
            body.ell,
            body.geod,
            body.series,
            samples,
        )
    }
}

/// First crossing at or beyond `s_geod_min` of `lat_g, lon_g, azi_g, lat_r, lon_r, azi_r,
/// s_geod_min`.
#[derive(Copy, Clone)]
struct Forward;

impl Query<7> for Forward {
    #[inline]
    fn at_once(self, columns: [&[f64]; 7], out: Output, left: &mut [u64], earth: &Earth) -> bool {
        next_crossings(columns, out, left, earth);
        true
    }

    #[inline]
    fn in_lockstep<const N: usize>(
        self,
        block: &mut Block<N>,
        columns: [&[f64]; 7],
        shape: Shape,
    ) -> u64 {
        block.forward(columns, shape)
    }

    #[inline]
    fn alone(self, input: [f64; 7], body: Body, samples: &mut CrossingSamples) -> Hit {
        let [lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_min] = input;
        let next = solve_next_core(
            lat_g,
            lon_g,
            azi_g,
            lat_r,
            lon_r,
            azi_r,
            s_geod_min,
            body.ell,
            body.geod,
            body.series,
            samples,
        );
        if let Some(earth) = body.earth {
            // A query may start at a closest crossing from one evaluation, whose rounding errors are
            // different
            let lines = [lat_g, lon_g, azi_g, lat_r, lon_r, azi_r];
            let (mut lat, mut lon, mut s_geod, mut s_rhumb) = ([0.0], [0.0], [0.0], [0.0]);
            let mut left = [0];
            closest_crossings(
                lines.each_ref().map(core::slice::from_ref),
                [&mut lat, &mut lon, &mut s_geod, &mut s_rhumb],
                &mut left,
                earth,
            );
            let ahead = left == [0] && s_geod[0] >= s_geod_min - NEXT_BOUND_TOL_M;
            let sooner = next.2.is_nan() || next.2 > s_geod[0];
            if ahead && sooner {
                return (lat[0], lon[0], s_geod[0].max(s_geod_min), s_rhumb[0]);
            }
        }
        next
    }

    /// A common start of both curves is a crossing with the lengths 0. The solvers compute it like any
    /// other one. At a small angle between the curves the rounding errors can place it far before the
    /// start.
    #[inline]
    fn finish(self, columns: [&[f64]; 7], out: &mut Output) {
        let [lat_g, lon_g, _, lat_r, lon_r, _, s_geod_min] = columns;
        let [lat, lon, s_geod, s_rhumb] = out;
        for i in 0..lat_g.len() {
            // A result behind the start is another crossing, and `NaN` belongs to coinciding curves
            if lat_g[i] == lat_r[i]
                && s_geod_min[i] <= 0.0
                && s_geod[i] >= 0.0
                && lat_g[i].abs() < 90.0
                && ang_diff(lon_g[i], lon_r[i]) == 0.0
            {
                (lat[i], lon[i]) = (canon_zero(lat_g[i]), wrap_lon180(lon_g[i]));
                (s_geod[i], s_rhumb[i]) = (0.0, 0.0);
            }
        }
    }
}

/// All common points of two segments by the scalar solver.
fn solve_segments(
    input: [f64; 8],
    body: Body,
    samples: &mut CrossingSamples,
) -> SegmentIntersections {
    let [
        lat_g1,
        lon_g1,
        lat_g2,
        lon_g2,
        lat_r1,
        lon_r1,
        lat_r2,
        lon_r2,
    ] = input;
    solve_segment_core(
        lat_g1,
        lon_g1,
        lat_g2,
        lon_g2,
        lat_r1,
        lon_r1,
        lat_r2,
        lon_r2,
        body.ell,
        body.geod,
        body.series,
        body.inverse,
        samples,
    )
}

/// First common point of the segments `lat_g1, lon_g1, lat_g2, lon_g2` and `lat_r1, lon_r1, lat_r2,
/// lon_r2`.
#[derive(Copy, Clone)]
struct FirstOnSegments;

impl Query<8> for FirstOnSegments {
    #[inline]
    fn at_once(self, columns: [&[f64]; 8], out: Output, left: &mut [u64], earth: &Earth) -> bool {
        segment_crossings(columns, out, left, earth);
        true
    }

    #[inline]
    fn in_lockstep<const N: usize>(
        self,
        block: &mut Block<N>,
        columns: [&[f64]; 8],
        shape: Shape,
    ) -> u64 {
        if shape.geod.is_sphere {
            return u64::MAX;
        }
        block.segments(columns, shape)
    }

    #[inline]
    fn alone(self, input: [f64; 8], body: Body, samples: &mut CrossingSamples) -> Hit {
        solve_segments(input, body, samples)
            .first()
            .unwrap_or(GeodRhumbHit::NAN)
            .to_tuple()
    }
}

/// All common points of the segments `lat_g1, lon_g1, lat_g2, lon_g2` and `lat_r1, lon_r1, lat_r2,
/// lon_r2`. The first one is the result of [`FirstOnSegments`], bit for bit.
fn all_on_segments(input: [f64; 8], body: Body) -> SegmentIntersections {
    let columns = input.each_ref().map(core::slice::from_ref);
    if let Some(earth) = body.earth {
        let (mut lat, mut lon, mut s_geod, mut s_rhumb) = ([0.0], [0.0], [0.0], [0.0]);
        let mut left = [0];
        let out = [
            &mut lat[..],
            &mut lon[..],
            &mut s_geod[..],
            &mut s_rhumb[..],
        ];
        segment_crossings(columns, out, &mut left, earth);
        if left == [0] {
            // These segments have at most one common point
            let mut all = SegmentIntersections::EMPTY;
            if !lat[0].is_nan() {
                all.insert(GeodRhumbHit {
                    lat: lat[0],
                    lon: lon[0],
                    s_geod: s_geod[0],
                    s_rhumb: s_rhumb[0],
                });
            }
            return all;
        }
    }
    let mut block = Block::<1>::new();
    if FirstOnSegments.in_lockstep(&mut block, columns, body.shape()) == 0 {
        return block.all_on_segments();
    }
    solve_segments(input, body, &mut CrossingSamples::new())
}

/// The solvers for all pairs, with their memory. It is large, and few pairs need it.
struct Solvers<'a, Q, const N: usize> {
    query: Q,
    body: Body<'a>,
    block: Option<Block<N>>,
    samples: Option<CrossingSamples>,
}

impl<Q, const N: usize> Solvers<'_, Q, N> {
    /// Solves up to `N` pairs in lockstep, and then those that the vector kernel leaves over, one by
    /// one. The pair `i` is written to the place `places[i]`.
    fn solve<const W: usize>(
        &mut self,
        columns: [&[f64]; W],
        out: &mut Output,
        places: impl Iterator<Item = usize>,
    ) where
        Q: Query<W>,
    {
        let block = self.block.get_or_insert_with(Block::new);
        let rest = self.query.in_lockstep(block, columns, self.body.shape());
        for (i, place) in (0..columns[0].len()).zip(places) {
            let hit = if rest >> i & 1 == 1 {
                let samples = self.samples.get_or_insert_with(CrossingSamples::new);
                let input = columns.map(|column| column[i]);
                self.query.alone(input, self.body, samples)
            } else {
                block.get(i)
            };
            let [lat, lon, s_geod, s_rhumb] = out;
            (lat[place], lon[place], s_geod[place], s_rhumb[place]) = hit;
        }
    }
}

/// Pairs that one evaluation is tried for before those that it leaves over are solved.
const RUN: usize = 64 * BLOCK;

/// Solves a run of pairs. One evaluation is sufficient for most of them if the ellipsoid resembles the
/// Earth. Blocks of `N` pairs solve all others in lockstep. The results do not depend on the division
/// into runs and blocks.
fn solve_run<const W: usize, const N: usize>(
    query: impl Query<W>,
    columns: [&[f64]; W],
    mut out: Output,
    body: Body,
) {
    let mut solvers = Solvers::<_, N> {
        query,
        body,
        block: None,
        samples: None,
    };
    let n = columns[0].len();
    let mut base = 0;
    while base < n {
        let end = (base + if N == 1 { 1 } else { RUN }).min(n);
        let part = columns.map(|column| &column[base..end]);
        let (mut one, mut many) = ([0], [0; RUN / 64]);
        let left = if N == 1 { &mut one[..] } else { &mut many[..] };
        let to = out.each_mut().map(|column| &mut column[base..end]);
        if !body
            .earth
            .is_some_and(|earth| query.at_once(part, to, left, earth))
        {
            break;
        }
        // The pairs that are left over move together
        let mut places = [0; N];
        let mut input = [[0.0; N]; W];
        let mut count = 0;
        let mut rest = left.iter().enumerate().flat_map(|(word, bits)| {
            (0..64)
                .filter(move |bit| bits >> bit & 1 == 1)
                .map(move |bit| 64 * word + bit)
        });
        loop {
            let next = rest.next();
            if let Some(i) = next {
                places[count] = base + i;
                for (to, column) in input.iter_mut().zip(part) {
                    to[count] = column[i];
                }
                count += 1;
            }
            if count == N || next.is_none() && count > 0 {
                let columns = input.each_ref().map(|column| &column[..count]);
                solvers.solve(columns, &mut out, places.into_iter());
                count = 0;
            }
            if next.is_none() {
                break;
            }
        }
        base = end;
    }
    while base < n {
        let end = (base + N).min(n);
        let part = columns.map(|column| &column[base..end]);
        solvers.solve(part, &mut out, base..end);
        base = end;
    }
    query.finish(columns, &mut out);
}

/// Solves one pair with the same operations as in a batch.
#[inline]
fn solve_one<const W: usize>(query: impl Query<W>, input: [f64; W], body: Body) -> Hit {
    let (mut lat, mut lon, mut s_g, mut s_r) = ([0.0], [0.0], [0.0], [0.0]);
    solve_run::<W, 1>(
        query,
        input.each_ref().map(core::slice::from_ref),
        [&mut lat, &mut lon, &mut s_g, &mut s_r],
        body,
    );
    (lat[0], lon[0], s_g[0], s_r[0])
}

/// [`solve_one`] on any ellipsoid.
#[inline]
fn solve_one_on<const W: usize>(
    query: impl Query<W>,
    input: [f64; W],
    ell: &EllipsoidParams,
) -> Hit {
    if !ell_is_valid(ell) {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    on_ellipsoid(ell, |body| solve_one(query, input, body))
}

/// Length of the shortest column.
fn common_length(columns: &[&[f64]], out: &[&mut [f64]; 4]) -> usize {
    let inputs = columns.iter().map(|column| column.len());
    let outputs = out.iter().map(|column| column.len());
    inputs.chain(outputs).min().unwrap_or(0)
}

/// Solves a batch of pairs, distributed over the threads of `opts` in multiples of whole blocks.
fn solve_batch<const W: usize>(
    query: impl Query<W>,
    columns: [&[f64]; W],
    out: [&mut [f64]; 4],
    body: Body,
    opts: ExecOpts,
) {
    let n = common_length(&columns, &out);
    if n == 0 {
        return;
    }
    let columns = columns.map(|column| &column[..n]);
    let mut out = out.map(|column| &mut column[..n]);
    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = (n / (4 * nt.max(1))).clamp(BLOCK, RUN).div_ceil(BLOCK) * BLOCK;
            let [lat, lon, s_geod, s_rhumb] = out.each_mut().map(|column| &mut **column);
            lat.par_chunks_mut(tile)
                .zip(lon.par_chunks_mut(tile))
                .zip(s_geod.par_chunks_mut(tile))
                .zip(s_rhumb.par_chunks_mut(tile))
                .enumerate()
                .for_each(|(c, (((lat, lon), s_geod), s_rhumb))| {
                    let range = c * tile..c * tile + lat.len();
                    solve_run::<W, BLOCK>(
                        query,
                        columns.map(|column| &column[range.clone()]),
                        [lat, lon, s_geod, s_rhumb],
                        body,
                    );
                });
            return;
        }
        let _ = (is_par, nt);
        solve_run::<W, BLOCK>(
            query,
            columns,
            out.each_mut().map(|column| &mut **column),
            body,
        );
    });
}

/// [`solve_batch`] on any ellipsoid.
fn solve_batch_on<const W: usize>(
    query: impl Query<W>,
    columns: [&[f64]; W],
    out: [&mut [f64]; 4],
    ell: &EllipsoidParams,
    opts: ExecOpts,
) {
    if ell_is_valid(ell) {
        on_ellipsoid(ell, |body| solve_batch(query, columns, out, body, opts));
    } else {
        let n = common_length(&columns, &out);
        for column in out {
            column[..n].fill(f64::NAN);
        }
    }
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
    series: &CrossingSeries,
    samples: &mut CrossingSamples,
) -> (f64, f64, f64, f64) {
    const NONE: (f64, f64, f64, f64) = (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    if !(ell_is_valid(ell)
        && lat_g.abs() <= 90.0
        && lon_g.is_finite()
        && azi_g.is_finite()
        && lat_r.abs() <= 90.0
        && lon_r.is_finite()
        && azi_r.is_finite()
        && s_geod_min.is_finite())
    {
        return NONE;
    }

    let line_g = GeodLineState::new_ellipsoid(lat_g, lon_g, azi_g, geod_ell);
    if !line_g.valid {
        return NONE;
    }

    let (s_r, c_r) = sincosd(azi_r);
    let mut collector = CollectMode::next(s_geod_min);
    if solve_special_lines(
        &line_g,
        lat_r,
        lon_r,
        azi_r,
        s_r,
        c_r,
        ell,
        series,
        &mut collector,
    ) {
        return collector.finish_next();
    }

    if lat_r.abs() == 90.0 && s_r != 0.0 {
        return NONE;
    }

    let sig_lo = sig12_from_s_geod(&line_g, s_geod_min - NEXT_BOUND_TOL_M);
    if c_r == 0.0 {
        solve_parallel(
            &line_g,
            lat_r,
            lon_r,
            s_r,
            sig_lo - ARC_MARGIN,
            f64::INFINITY,
            ell,
            &mut collector,
        );
        return collector.finish_next();
    }

    GeneralPair::new(
        &line_g,
        lat_g,
        lat_r,
        lon_r,
        s_r,
        c_r,
        ell,
        &series.iso,
        samples,
    )
    .collect(
        sig_lo,
        f64::INFINITY,
        ARC_MARGIN,
        None,
        None,
        1,
        &mut collector,
    );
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
    series: &CrossingSeries,
    samples: &mut CrossingSamples,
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
    if solve_special_lines(
        &line_g,
        lat_r,
        lon_r,
        azi_r,
        s_r,
        c_r,
        ell,
        series,
        &mut collector,
    ) {
        return collector.finish_within();
    }

    if lat_r.abs() == 90.0 && s_r != 0.0 {
        return 0;
    }

    collector.record_start((lat_g, lon_g), (lat_r, lon_r));
    let sig_lo = sig12_from_s_geod(&line_g, s_geod_min - SEG_TOL_M);
    let sig_hi = sig12_from_s_geod(&line_g, s_geod_max + SEG_TOL_M);
    if c_r == 0.0 {
        solve_parallel(
            &line_g,
            lat_r,
            lon_r,
            s_r,
            sig_lo - ARC_MARGIN,
            sig_hi + ARC_MARGIN,
            ell,
            &mut collector,
        );
        return collector.finish_within();
    }

    let mut general = GeneralPair::new(
        &line_g,
        lat_g,
        lat_r,
        lon_r,
        s_r,
        c_r,
        ell,
        &series.iso,
        samples,
    );
    if let Some(sr_max) = s_rhumb_max
        && geod_band_s_r_min(&line_g, general.pair.y_r, general.pair.x_r, c_r, ell) > sr_max + 2.0
    {
        return 0;
    }

    // Longitudes and latitudes that a loxodrome of the admitted length can reach
    let psi_r = psi_exact_from_sc(general.pair.y_r, general.pair.x_r, ell);
    let (longitudes, latitudes) =
        rhumb_range_lam_bounds(lat_r, azi_r, s_r, c_r, psi_r, s_rhumb_max, ell, geod_ell);
    let limits = general.reflect_limits(longitudes);
    general.collect(
        sig_lo,
        sig_hi,
        ARC_MARGIN,
        limits,
        latitudes,
        8,
        &mut collector,
    );
    collector.finish_within()
}

/// Whether two segments cannot meet because their longitudes are too far apart.
///
/// Both curves have monotone longitudes. The conditions on the geodesic keep it at least 97 m away
/// from the poles, where the margin of 0.06 degrees still measures 10 cm and exceeds all tolerances.
#[inline]
fn longitudes_apart(lat_g: [f64; 2], lon_g: [f64; 2], lat_r: [f64; 2], lon_r: [f64; 2]) -> bool {
    let (d_g, d_r) = (ang_diff(lon_g[0], lon_g[1]), ang_diff(lon_r[0], lon_r[1]));
    // Distance of the middles of both ranges on the circle
    let middles = (ang_diff(lon_g[0], lon_r[0]) + 0.5 * (d_r - d_g)).abs();
    middles.min(360.0 - middles) > 0.5 * (d_g.abs() + d_r.abs()) + 0.06
        && lat_g[0].abs().max(lat_g[1].abs()) <= 89.9
        && d_g.abs() <= 179.0
        && lat_r[0].abs().max(lat_r[1].abs()) < 90.0
        && d_r.abs() < 180.0
}

/// The shortest geodesic between two points, and its length.
fn geodesic_between(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    geod_ell: &GeodesicEllipsoid,
    inverse: Inverse,
) -> (GeodLineState, f64) {
    if let Inverse::Samples(series) = inverse
        && let Some((salp1, calp1, s12)) = inverse_samples(lat1, lon1, lat2, lon2, series)
    {
        let line = GeodLineState::from_sincos_azi(lat1, lon1, salp1, calp1, geod_ell);
        return (line, s12);
    }
    // Coincident points and opposite poles have closed forms here, and Karney's method solves the
    // inverse problem for all other flattenings
    GeodLineState::from_inverse_ellipsoid(lat1, lon1, lat2, lon2, geod_ell)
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
    series: &CrossingSeries,
    inverse: Inverse,
    samples: &mut CrossingSamples,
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
        || longitudes_apart(
            [lat_g1, lat_g2],
            [lon_g1, lon_g2],
            [lat_r1, lat_r2],
            [lon_r1, lon_r2],
        )
    {
        return SegmentIntersections::EMPTY;
    }

    let (line_g, len_g) = geodesic_between(lat_g1, lon_g1, lat_g2, lon_g2, geod_ell, inverse);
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
    let arc = sig12_from_s_geod(&line_g, len_g);
    // Exactly shared end points are crossings, unless both curves lie on one meridian or on the
    // equator. Recorded first, they take the place of the computed crossings on the same branch.
    let equatorial = line_g.calp0 <= SPECIAL_GEOD_TOL;
    let meridian = line_g.salp0.abs() <= SPECIAL_GEOD_TOL;
    if !(equatorial && c_r == 0.0 || meridian && s_r == 0.0) {
        collector.record_shared_ends(
            [(lat_g1, lon_g1), (lat_g2, lon_g2)],
            [(lat_r1, lon_r1), (lat_r2, lon_r2)],
            arc,
        );
    }
    if solve_special_lines(
        &line_g,
        lat_r1,
        lon_r_anchor,
        azi_r,
        s_r,
        c_r,
        ell,
        series,
        &mut collector,
    ) {
        return collector.finish_segment();
    }

    let sig_pad = (10.0 * SEG_TOL_M / line_g.b).max(1e-6);
    let sig_lo = -sig_pad;
    let sig_hi = arc + sig_pad;
    if c_r == 0.0 {
        solve_parallel(
            &line_g,
            lat_r1,
            lon_r_anchor,
            s_r,
            sig_lo,
            sig_hi,
            ell,
            &mut collector,
        );
        return collector.finish_segment();
    }

    // Both curves have monotone latitudes if the geodesic passes no vertex on the way
    let csig2 = line_g.csig1 * f_cos(arc) - line_g.ssig1 * f_sin(arc);
    if line_g.csig1 * csig2 > 0.0
        && (lat_g1.min(lat_g2) > lat_r1.max(lat_r2) + 1e-9
            || lat_g1.max(lat_g2) < lat_r1.min(lat_r2) - 1e-9)
    {
        return collector.finish_segment();
    }

    // Exact unwrapped longitude span of the shortest rhumb segment
    let span = if s_r == 0.0 {
        0.0
    } else {
        ang_diff(lon_r1, lon_r2) * DEG2RAD
    };
    let mut general = GeneralPair::new(
        &line_g,
        lat_g1,
        lat_r1,
        lon_r_anchor,
        s_r,
        c_r,
        ell,
        &series.iso,
        samples,
    );
    let limits = general.reflect_limits(Some((span.min(0.0), span.max(0.0))));
    general.collect(sig_lo, sig_hi, 0.0, limits, None, 8, &mut collector);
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
    solve_one(
        Closest,
        [lat_g, lon_g, azi_g, lat_r, lon_r, azi_r],
        Body::WGS84,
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
    solve_one_on(Closest, [lat_g, lon_g, azi_g, lat_r, lon_r, azi_r], ell)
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
    solve_batch(
        Closest,
        [lat_g, lon_g, azi_g, lat_r, lon_r, azi_r],
        [out_lat, out_lon, out_s_geod, out_s_rhumb],
        Body::WGS84,
        opts,
    );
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
    solve_batch_on(
        Closest,
        [lat_g, lon_g, azi_g, lat_r, lon_r, azi_r],
        [out_lat, out_lon, out_s_geod, out_s_rhumb],
        ell,
        opts,
    );
}

/// Find all intersections (`0`, `1`, `2`, or `3`+) between a finite WGS84 geodesic segment
/// `(lat_g1, lon_g1) -> (lat_g2, lon_g2)` and a finite WGS84 rhumb segment
/// `(lat_r1, lon_r1) -> (lat_r2, lon_r2)`.
///
/// Hits are returned sorted by ascending `s_geod` in a stack-allocated [`SegmentIntersections`].
/// An end point that both segments share exactly is reported once, at any crossing angle.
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
    all_on_segments(
        [
            lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2,
        ],
        Body::WGS84,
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
    on_ellipsoid(ell, |body| {
        all_on_segments(
            [
                lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2,
            ],
            body,
        )
    })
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
    solve_one(
        FirstOnSegments,
        [
            lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2,
        ],
        Body::WGS84,
    )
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
    solve_one_on(
        FirstOnSegments,
        [
            lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2,
        ],
        ell,
    )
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
    solve_batch(
        FirstOnSegments,
        [
            lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2,
        ],
        [out_lat, out_lon, out_s_geod, out_s_rhumb],
        Body::WGS84,
        opts,
    );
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
    solve_batch_on(
        FirstOnSegments,
        [
            lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2,
        ],
        [out_lat, out_lon, out_s_geod, out_s_rhumb],
        ell,
        opts,
    );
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
    solve_one(
        Forward,
        [lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_min],
        Body::WGS84,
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
    solve_one_on(
        Forward,
        [lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_min],
        ell,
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
    solve_batch(
        Forward,
        [lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_min],
        [out_lat, out_lon, out_s_geod, out_s_rhumb],
        Body::WGS84,
        opts,
    );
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
    solve_batch_on(
        Forward,
        [lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_min],
        [out_lat, out_lon, out_s_geod, out_s_rhumb],
        ell,
        opts,
    );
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
        &CrossingSeries::WGS84,
        &mut CrossingSamples::new(),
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
    let series = CrossingSeries::of(ell);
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
        &series,
        &mut CrossingSamples::new(),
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
        geodesic_inverse_ellipsoid_scalar,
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
    fn unbounded_global_optimality_beyond_one_revolution() {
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

    /// Every crossing of one revolution, on every branch, for geodesics from grazing the pole to
    /// grazing the equator and loxodromes from nearly a meridian to nearly a parallel, on both
    /// sides of the two slopes at which the solver changes its variable.
    #[test]
    fn fixed_samples_reach_every_crossing_for_all_inclinations_and_courses() {
        let ellipsoids = [
            EllipsoidParams::WGS84,
            EllipsoidParams::new(6_371_000.0, 0.0).unwrap(),
            EllipsoidParams::new(6_378_137.0, 0.01).unwrap(),
            EllipsoidParams::new(6_378_137.0, -0.01).unwrap(),
        ];
        let mut crossings = 0;
        for ell in &ellipsoids {
            for alpha0 in [1e-6, 1e-3, 0.1, 5.0, 30.0, 45.0, 60.0, 85.0, 89.9, 89.999] {
                let (s0, c0) = sincosd(alpha0);
                let flat = core::f64::consts::FRAC_2_PI * (s0 / c0).asinh();
                let slopes = [
                    0.0,
                    1e-3 * flat,
                    0.999 * flat,
                    1.001 * flat,
                    1.07 * flat,
                    1.2 * flat,
                ];
                let steep = s0 / c0;
                let slopes = slopes
                    .into_iter()
                    .chain([0.999, 0.999_999_9, 1.000_000_1, 1.001, 2.0, 50.0].map(|k| k * steep));
                for (i, slope) in slopes.enumerate() {
                    for (j, (sign_c, sign_s)) in
                        [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]
                            .into_iter()
                            .enumerate()
                    {
                        let azi_r = (sign_s * slope).atan2(sign_c).to_degrees();
                        let lon_r = 17.0 * i as f64 - 95.0 * j as f64;
                        let lat_r = 13.0 * i as f64 - 71.0;
                        let mut hits = [GeodRhumbHit::NAN; 64];
                        let len = geodesic_rhumb_intersections_within_ellipsoid_into(
                            0.0,
                            0.0,
                            alpha0,
                            lat_r,
                            lon_r,
                            azi_r,
                            -2.0e7,
                            2.0e7,
                            Some(2.0e7),
                            ell,
                            &mut hits,
                        );
                        crossings += len;
                        for h in &hits[..len] {
                            let gap = surface_residual(
                                0.0, 0.0, alpha0, lat_r, lon_r, azi_r, h.lat, h.lon, h.s_geod,
                                h.s_rhumb, ell,
                            );
                            assert!(
                                gap <= 20e-9,
                                "alpha0={alpha0} slope={slope} f={}: {gap:.3e} m at {h:?}",
                                ell.f
                            );
                        }
                    }
                }
            }
        }
        assert!(crossings > 1500, "only {crossings} crossings");
    }

    /// End points that two segments share exactly are crossings, however shallow, and are reported
    /// once.
    #[test]
    fn exactly_shared_end_points_are_reported_once() {
        let ell = &EllipsoidParams::WGS84;
        let p = (12.5, 170.0);
        for scale in [40.0, 1.0, 1e-2, 1e-4] {
            for q in [
                (0.7, 0.3),
                (0.05, 1.0),
                (-0.4, -0.9),
                (0.0, 1.0),
                (1.0, 0.0),
                (1e-3, -1.0),
            ] {
                let q = (p.0 + scale * q.0, p.1 + scale * q.1);
                // Both curves between the same two points
                for (a, b) in [(p, q), (q, p)] {
                    let hits = geodesic_rhumb_segment_intersections_ellipsoid_scalar(
                        a.0, a.1, b.0, b.1, a.0, a.1, b.0, b.1, ell,
                    );
                    let expected = if q.1 == p.1 { 0 } else { 2 }; // one meridian: the same curve
                    assert_eq!(hits.len(), expected, "scale {scale}, {a:?} {b:?}");
                    if expected == 2 {
                        assert_eq!(
                            (hits[0].lat, hits[0].s_geod, hits[0].s_rhumb),
                            (a.0, 0.0, 0.0)
                        );
                        assert_eq!(hits[1].lat, b.0);
                        assert!(hits[1].s_rhumb >= hits[1].s_geod - 1e-8);
                    }
                }
                // A loxodrome that ends where the geodesic ends, almost in the same direction
                let r = (p.0 + 0.5 * scale * 0.7, p.1 + 0.5 * scale * 0.7001);
                let hits = geodesic_rhumb_segment_intersections_ellipsoid_scalar(
                    q.0, q.1, p.0, p.1, r.0, r.1, p.0, p.1, ell,
                );
                let at_end = hits
                    .iter()
                    .filter(|h| h.lat == p.0 && h.lon == wrap_lon180(p.1));
                assert_eq!(at_end.count(), 1, "scale {scale}, {q:?}");
            }
        }
        // On the equator and on a meridian
        let equator = geodesic_rhumb_segment_intersections_ellipsoid_scalar(
            0.0, -20.0, 0.0, 35.0, -1e-6, -20.0, 0.0, 35.0, ell,
        );
        assert_eq!(
            (equator.len(), equator[0].lat, equator[0].lon),
            (1, 0.0, 35.0)
        );
        let meridian = geodesic_rhumb_segment_intersections_ellipsoid_scalar(
            -30.0, 5.0, 60.0, 5.0, -29.0, 5.000_001, 60.0, 5.0, ell,
        );
        assert_eq!(
            (meridian.len(), meridian[0].lat, meridian[0].lon),
            (1, 60.0, 5.0)
        );
    }

    /// On loxodromes with up to `1e7` crossings per metre, a forward query evaluates only the
    /// crossings next to its lower bound, and finds the first one behind it.
    #[test]
    fn forward_queries_on_the_tightest_spirals_start_at_their_boundary() {
        let ell = &EllipsoidParams::WGS84;
        let geod_ell = GeodesicEllipsoid::from_ellipsoid_params(ell);
        let series = CrossingSeries::of(ell);
        for exponent in [3, 6, 9, 11, 12, 13] {
            let azi_r = -90.0 - 10f64.powi(-exponent);
            let (s_r, c_r) = sincosd(azi_r);
            for s_min in [0.0, 1.0, 1_234_567.0, 9_000_000.0] {
                let line_g = GeodLineState::new_ellipsoid(10.0, 20.0, 40.0, &geod_ell);
                let mut samples = CrossingSamples::new();
                let mut general = GeneralPair::new(
                    &line_g,
                    10.0,
                    12.0,
                    25.0,
                    s_r,
                    c_r,
                    ell,
                    &series.iso,
                    &mut samples,
                );
                let sig_lo = sig12_from_s_geod(&line_g, s_min - NEXT_BOUND_TOL_M);
                let (mut before, mut first) = (0, f64::NAN);
                let mut visit = |hit: &GeodRhumbHit| {
                    if hit.s_geod < s_min - NEXT_BOUND_TOL_M {
                        before += 1;
                        return true;
                    }
                    first = hit.s_geod;
                    false
                };
                let none = [(0, f64::NAN); 2];
                let (end, margin) = (f64::INFINITY, ARC_MARGIN);
                general.walk(sig_lo, end, margin, None, None, &none, 1, &mut visit);
                assert!(
                    before <= 4,
                    "10^-{exponent} deg, {s_min} m: {before} before the bound"
                );
                let next = geodesic_rhumb_intersect_next_scalar(
                    10.0, 20.0, 40.0, 12.0, 25.0, azi_r, s_min,
                );
                // Rounding moves the crossing along the curves by more if their angle is small
                let (_, _, azi_g) = line_g.position_scalar(next.2);
                let sine = (azi_g - azi_r).to_radians().sin().abs();
                assert!((next.2 - first.max(s_min)).abs() * sine <= 5e-9);
                // The distance to the next crossing is at most the pitch of the spiral
                if exponent >= 6 {
                    assert!(
                        first - s_min <= 10f64.powi(7 - exponent),
                        "{} m",
                        first - s_min
                    );
                }
            }
        }
    }

    /// The explicit series of order `n^8` returns the geodetic latitude of an isometric latitude.
    #[test]
    fn geodetic_latitude_from_isometric_latitude_without_iteration() {
        for f in [WGS84_F, 0.01, -0.01, 0.0, 0.005] {
            let ell = EllipsoidParams::new(6_378_137.0, f).unwrap();
            let series = CrossingSeries::of(&ell);
            for i in -8999..=8999 {
                let lat = 0.01 * i as f64;
                let (y, x) = sincosd_lat(lat);
                let psi = psi_exact_from_sc(y, x, &ell);
                let (back, yb, xb) = psi_to_geodetic(psi, &ell, &series.phi_chi).unwrap();
                assert!((back - lat).abs() <= 6e-14, "f={f}: {lat} -> {back}");
                assert!((yb - y).abs() <= 6e-16 && (xb - x).abs() <= 6e-16);
            }
        }
    }

    /// Pairs per random test: whole blocks, and a rest.
    const PAIRS: usize = 5 * BLOCK + 13;

    /// Uniform pseudorandom numbers in `[-1, 1)` (SplitMix64).
    fn uniform(state: &mut u64) -> f64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) as i64 >> 11) as f64 * (1.0 / (1_u64 << 52) as f64)
    }

    /// Random inputs, one column each, within the given ranges.
    fn random_columns<const W: usize>(ranges: [f64; W], seed: u64) -> [Vec<f64>; W] {
        let mut state = seed;
        let mut columns = ranges.map(|_| vec![0.0; PAIRS]);
        for i in 0..PAIRS {
            for (column, range) in columns.iter_mut().zip(ranges) {
                column[i] = range * uniform(&mut state);
            }
        }
        columns
    }

    fn batch_of<const W: usize>(
        query: impl Query<W>,
        columns: &[Vec<f64>; W],
        ell: &EllipsoidParams,
    ) -> Vec<Hit> {
        let mut out = [(); 4].map(|()| vec![0.0; PAIRS]);
        solve_batch_on(
            query,
            columns.each_ref().map(|column| &column[..]),
            out.each_mut().map(|column| &mut column[..]),
            ell,
            ExecOpts::SERIAL,
        );
        (0..PAIRS)
            .map(|i| (out[0][i], out[1][i], out[2][i], out[3][i]))
            .collect()
    }

    fn check_kernel<const W: usize>(query: impl Query<W>, ranges: [f64; W], seed: u64) {
        for f in [WGS84_F, 0.01, -0.01] {
            let ell = &EllipsoidParams::new(6_378_137.0, f).unwrap();
            let columns = random_columns(ranges, seed);
            let batch = batch_of(query, &columns, ell);
            let mut samples = CrossingSamples::new();
            let mut left = 0;
            for (i, hit) in batch.iter().enumerate() {
                let input = columns.each_ref().map(|column| column[i]);
                // One lane and all lanes: the same bits
                let single = solve_one_on(query, input, ell);
                let bits = |h: &Hit| [h.0, h.1, h.2, h.3].map(f64::to_bits);
                assert_eq!(bits(hit), bits(&single), "f = {f}, {input:?}");
                // The scalar solver: the same crossing
                let (reference, rest) = on_ellipsoid(ell, |body| {
                    let mut block = Block::<1>::new();
                    let input = input.each_ref().map(core::slice::from_ref);
                    let rest = query.in_lockstep(&mut block, input, body.shape());
                    let input = input.map(|column| column[0]);
                    (query.alone(input, body, &mut samples), rest)
                });
                left += rest;
                assert_eq!(hit.2.is_nan(), reference.2.is_nan(), "f = {f}, {input:?}");
                if !reference.2.is_nan() {
                    let tol = 1e-7 * (1.0 + 1e-8 * reference.3.abs());
                    assert!(
                        (hit.2 - reference.2).abs() <= tol
                            && (hit.3 - reference.3).abs() <= 1e3 * tol,
                        "f = {f}, {input:?}: {hit:?}, {reference:?}"
                    );
                }
            }
            // The kernel decides nearly all pairs
            assert!(left <= PAIRS as u64 / 20, "f = {f}: {left} pairs left over");
        }
    }

    #[test]
    fn lockstep_kernel_agrees_with_the_scalar_solver() {
        let lines = [89.0, 180.0, 180.0, 89.0, 180.0, 180.0];
        check_kernel(Closest, lines, 1);
        // Loxodromes close to a parallel, and geodesics close to a pole
        for i in 0..2_u64 {
            let [a, b, _, c, d, _] = lines;
            let mut columns = random_columns([a, b, 1.0, c, d, 1.0], 2 + i);
            for (j, k) in [(2, 0.0), (5, 90.0)] {
                for x in &mut columns[j] {
                    *x = if (j == 5) == (i == 0) {
                        k + *x
                    } else {
                        180.0 * *x
                    };
                }
            }
            let ell = &EllipsoidParams::WGS84;
            let batch = batch_of(Closest, &columns, ell);
            let mut samples = CrossingSamples::new();
            for (i, hit) in batch.iter().enumerate() {
                let input = columns.each_ref().map(|column| column[i]);
                let reference = Closest.alone(input, Body::WGS84, &mut samples);
                let cost = |h: &Hit| h.2.abs() + h.3.abs();
                assert!((cost(hit) - cost(&reference)).abs() <= 1e-13 * cost(&reference) + 1e-6);
            }
        }
        let [a, b, c, d, e, f] = lines;
        check_kernel(Forward, [a, b, c, d, e, f, 1e8], 4);
        check_kernel(Forward, [a, b, c, d, e, f, 0.0], 5);
        check_kernel(
            FirstOnSegments,
            [89.0, 180.0, 89.0, 180.0, 89.0, 180.0, 89.0, 180.0],
            6,
        );
        check_kernel(FirstOnSegments, [2.0; 8], 7);
        check_kernel(FirstOnSegments, [0.05; 8], 8);
    }

    /// Results of the solvers for all ellipsoids, which do not use single precision.
    fn full_solution<const W: usize>(
        query: impl Query<W>,
        columns: &[Vec<f64>; W],
        ell: &EllipsoidParams,
    ) -> Vec<Hit> {
        let mut out = [(); 4].map(|()| vec![0.0; PAIRS]);
        on_ellipsoid(ell, |body| {
            assert!(body.earth.is_some());
            solve_run::<W, BLOCK>(
                query,
                columns.each_ref().map(|column| &column[..]),
                out.each_mut().map(|column| &mut column[..]),
                Body {
                    earth: None,
                    ..body
                },
            );
        });
        (0..PAIRS)
            .map(|i| (out[0][i], out[1][i], out[2][i], out[3][i]))
            .collect()
    }

    /// One evaluation finds the same crossings as the solver in double precision on all ellipsoids that
    /// resemble the Earth.
    #[test]
    fn one_evaluation_agrees_with_the_lockstep_solver() {
        fn check<const W: usize>(query: impl Query<W>, columns: &[Vec<f64>; W]) {
            for (a, f) in [
                (6_378_137.0, WGS84_F),
                (6_378_137.0, 1.0 / 298.257_222_101),
                (6_378_249.145, 1.0 / 293.465),
                (6_377_276.345, 1.0 / 300.8017),
                (6_300_000.0, 1.0 / 290.0),
                (6_500_000.0, 1e-4),
            ] {
                let ell = &EllipsoidParams::new(a, f).unwrap();
                let hits = batch_of(query, columns, ell);
                for (i, other) in full_solution(query, columns, ell).iter().enumerate() {
                    let (hit, input) = (hits[i], columns.each_ref().map(|column| column[i]));
                    let message =
                        || std::format!("a = {a}, f = {f}, {input:?}: {hit:?}, {other:?}");
                    assert_eq!(hit.2.is_nan(), other.2.is_nan(), "{}", message());
                    if !hit.2.is_nan() {
                        let tol = 1e-7 * (1.0 + 1e-8 * other.3.abs());
                        assert!((hit.2 - other.2).abs() <= tol, "{}", message());
                        assert!((hit.3 - other.3).abs() <= 1e3 * tol, "{}", message());
                    }
                }
            }
        }
        check(
            Closest,
            &random_columns([89.0, 180.0, 180.0, 89.0, 180.0, 180.0], 21),
        );
        check(FirstOnSegments, &random_columns([2.0; 8], 22));
        let any = [89.0, 180.0, 89.0, 180.0, 89.0, 180.0, 89.0, 180.0];
        check(FirstOnSegments, &random_columns(any, 23));
        let mut columns = random_columns([89.0, 180.0, 180.0, 89.0, 180.0, 180.0, 1e8], 24);
        check(Forward, &columns);
        // Parallels, also with geodesics along meridians
        for (i, bearing) in columns[5].iter_mut().enumerate() {
            *bearing = [90.0, -90.0, 270.0][i % 3];
        }
        for azi in columns[2].iter_mut().step_by(8) {
            *azi = if *azi > 0.0 { 0.0 } else { 180.0 };
        }
        check(Forward, &columns);
        let [a, b, c, d, e, f, _] = columns;
        check(Closest, &[a, b, c, d, e, f]);
    }

    /// Compares the sums of both lengths with those of the solvers for all ellipsoids. The result contains
    /// the crossings.
    fn check_closest(columns: &[Vec<f64>; 6], ell: &EllipsoidParams) -> Vec<Hit> {
        let hits = batch_of(Closest, columns, ell);
        for (i, other) in full_solution(Closest, columns, ell).iter().enumerate() {
            let input = columns.each_ref().map(|column| column[i]);
            let cost = |hit: &Hit| hit.2.abs() + hit.3.abs();
            let change = (cost(&hits[i]) - cost(other)).abs();
            assert!(
                change <= 1e-6 + 1e-13 * cost(other),
                "{input:?}: {:?}, {other:?}",
                hits[i]
            );
        }
        hits
    }

    /// Lines with loxodromes between `1e-7.5` and `1e-0.5` degrees away from a parallel.
    fn flat_columns(seed: u64) -> [Vec<f64>; 6] {
        let mut columns = random_columns([85.0, 180.0, 180.0, 85.0, 180.0, 1.0], seed);
        for (i, bearing) in columns[5].iter_mut().enumerate() {
            let angle = 10_f64.powf(-7.0 * bearing.abs() - 0.5).copysign(*bearing);
            *bearing = [90.0, -90.0][i % 2] + angle;
        }
        columns
    }

    /// Lines close to the equator, all of which almost have the same direction.
    fn equatorial_columns(seed: u64) -> [Vec<f64>; 6] {
        let mut columns = random_columns([0.3, 180.0, 0.3, 0.3, 180.0, 0.4], seed);
        for i in 0..PAIRS {
            columns[2][i] += [90.0, -90.0][i % 2];
            columns[5][i] += [90.0, -90.0][i / 2 % 2];
        }
        columns
    }

    /// Loxodromes close to a parallel, whose crossings are found without counting turns in single
    /// precision. The first four pairs have another crossing at almost the same distance, a revolution
    /// farther along the geodesic. In the fifth one two crossings on both sides of a vertex are only 1.3 m
    /// apart.
    #[test]
    fn loxodromes_close_to_a_parallel_find_the_closest_crossing() {
        let mut columns = flat_columns(25);
        let ties = [
            [
                0.42607269083642013,
                18.589342538213344,
                90.43698850599623,
                0.8601346860593869,
                34.931653087651654,
                89.96660922437381,
            ],
            [
                0.8306733884287054,
                92.15281845664447,
                -90.44483934068448,
                1.279710754028216,
                -152.36636250593094,
                90.01928090101883,
            ],
            [
                25.143594633373805,
                135.24661194447708,
                90.06472977329715,
                -25.143555403348067,
                -45.26537986438291,
                -90.00504056101977,
            ],
            [
                -0.4529091679598854,
                164.3445945693357,
                -89.9519199403391,
                0.45259365217768505,
                -15.425072013927718,
                89.98719190685534,
            ],
            [
                -89.7330654363772,
                -85.23001117359526,
                60.208471786115915,
                89.80036235013489,
                -54.66496179379972,
                90.00000864614469,
            ],
        ];
        for (i, pair) in ties.iter().enumerate() {
            for (column, &value) in columns.iter_mut().zip(pair) {
                column[i] = value;
            }
        }
        check_closest(&columns, &EllipsoidParams::WGS84);
    }

    /// Moves the start of each loxodrome step by step to a longitude at which another crossing becomes the
    /// closest one. Next to it the two crossings have almost the same distance.
    #[test]
    fn closest_crossings_agree_where_another_one_becomes_the_closest() {
        let ell = &EllipsoidParams::WGS84;
        let ranges = [85.0, 180.0, 180.0, 85.0, 180.0, 180.0];
        let bases = [
            random_columns(ranges, 26),
            flat_columns(27),
            equatorial_columns(28),
        ];
        for base in bases {
            let moved = |shift: &[f64]| {
                let mut columns = base.clone();
                for (lon, shift) in columns[4].iter_mut().zip(shift) {
                    *lon += shift;
                }
                check_closest(&columns, ell)
            };
            let jump = |a: Hit, b: Hit| (a.2 - b.2).abs() + (a.3 - b.3).abs();
            let mut ends = [vec![0.0; PAIRS], vec![60.0; PAIRS]];
            let mut hits = ends.each_ref().map(|end| moved(end));
            for _ in 0..24 {
                let middle: Vec<f64> = (0..PAIRS)
                    .map(|i| 0.5 * (ends[0][i] + ends[1][i]))
                    .collect();
                for (i, hit) in moved(&middle).into_iter().enumerate() {
                    // The larger jump remains between the ends
                    let end = usize::from(jump(hits[0][i], hit) > jump(hit, hits[1][i]));
                    ends[end][i] = middle[i];
                    hits[end][i] = hit;
                }
            }
            let jumps = (0..PAIRS).filter(|&i| jump(hits[0][i], hits[1][i]) > 1e4);
            assert!(jumps.count() > PAIRS / 20);
        }
    }

    /// Lines close to the equator with a crossing next to a place where both have the same direction.
    /// There the number of turns hardly changes on a long way, and the cosines of the latitudes are equal
    /// in single precision.
    #[test]
    fn crossings_of_almost_parallel_lines_next_to_the_equator() {
        let mut columns = equatorial_columns(29);
        let pairs = [
            [
                -0.24737440608078035,
                19.569579293084416,
                89.80029733572395,
                0.05081672846183432,
                66.05204782430866,
                89.7971854675044,
            ],
            [
                -0.09998325001776817,
                64.87035405656715,
                90.11128945891977,
                0.03150934162192312,
                12.295231652039519,
                90.12992089979376,
            ],
            [
                0.12585123340576282,
                -39.1898158330298,
                89.95966626135072,
                -0.032247600567899104,
                -125.19498687500422,
                89.87383569053449,
            ],
        ];
        for (i, pair) in pairs.iter().enumerate() {
            for (column, &value) in columns.iter_mut().zip(pair) {
                column[i] = value;
            }
        }
        check_closest(&columns, &EllipsoidParams::WGS84);
    }

    /// Segments with ends at a pole or next to it, from pole to pole, over half a turn, and shorter than a
    /// meter. In the first three pairs the loxodrome runs almost from pole to pole, so that the hyperbolic
    /// tangent of half the difference of its isometric latitudes is close to 1.
    #[test]
    fn segments_between_unusual_ends_agree_with_the_lockstep_solver() {
        let ell = &EllipsoidParams::WGS84;
        let mut columns = random_columns([85.0, 60.0, 85.0, 60.0, 85.0, 60.0, 85.0, 60.0], 30);
        let small = random_columns([1.0], 31);
        for i in 0..PAIRS {
            let distance = 10_f64.powf(-6.0 + 5.0 * small[0][i]);
            let side = [1.0, -1.0][i % 2];
            let end = i / 16 % 4 * 2;
            match i / 2 % 6 {
                0 => columns[end][i] = side * 90.0,
                1 => columns[end][i] = side * (90.0 - distance),
                2 => {
                    // Both segments may contain the pole
                    columns[end][i] = side * 90.0;
                    columns[(end + 4) % 8][i] = side * 90.0;
                }
                3 => {
                    columns[end / 4 * 4][i] = side * (90.0 - distance);
                    columns[end / 4 * 4 + 2][i] = -side * (89.0 + small[0][i]);
                }
                4 => {
                    let turn = 180.0 + distance * 1e-6 * [0.0, 1.0, -1.0][i % 3];
                    columns[end + 1][i] = columns[(end + 2) % 4 + end / 4 * 4 + 1][i] + side * turn;
                }
                _ => {
                    // Short segments through almost the same point
                    let (lat, lon) = (columns[0][i], columns[1][i]);
                    let size = distance * 1e-4;
                    for k in (0..8).step_by(2) {
                        columns[k][i] = lat + size * columns[k][i] / 85.0;
                        columns[k + 1][i] = lon + size * columns[k + 1][i] / 60.0;
                    }
                }
            }
        }
        let from_pole_to_pole = [
            [
                64.89171453263276,
                52.59649392683053,
                64.78257179794264,
                53.2064047839109,
                89.88405192218285,
                108.57841837957096,
                -88.5981826950917,
                -8.202348514963262,
            ],
            [
                -49.6560998960314,
                95.39899880669174,
                -50.44839367115749,
                92.26533848933315,
                89.768695218055,
                51.8891412820183,
                -89.83698093627366,
                126.35495980134999,
            ],
            [
                26.207905602126736,
                72.50775091567525,
                25.77849961141081,
                72.54791601554302,
                89.87888273303962,
                67.29046373393211,
                -89.86065204054543,
                78.41763905477399,
            ],
        ];
        for (i, pair) in from_pole_to_pole.iter().enumerate() {
            for (column, value) in columns.iter_mut().zip(pair) {
                column[i] = *value;
            }
        }
        let hits = batch_of(FirstOnSegments, &columns, ell);
        let others = full_solution(FirstOnSegments, &columns, ell);
        for (i, (hit, other)) in hits.iter().zip(&others).enumerate() {
            let input = columns.each_ref().map(|column| column[i]);
            assert_eq!(
                hit.2.is_nan(),
                other.2.is_nan(),
                "{input:?}: {hit:?}, {other:?}"
            );
            if !hit.2.is_nan() {
                let change = (hit.2 - other.2).abs().max((hit.3 - other.3).abs());
                assert!(change <= 1e-5, "{input:?}: {hit:?}, {other:?}");
            }
        }
        let found = hits.iter().filter(|hit| !hit.2.is_nan()).count();
        assert!(found > PAIRS / 10, "{found}");
        assert!(hits[..3].iter().all(|hit| !hit.2.is_nan()));
    }

    /// Closest crossings that are easily missed. First, steep loxodromes start next to one pole and meet
    /// the geodesic next to the other one or a revolution later, where the difference of the isometric
    /// latitudes loses digits easily. The last pair is close to a triple crossing.
    #[test]
    fn rare_closest_crossings_are_not_missed() {
        for (input, cost) in [
            (
                [
                    89.99973770403449,
                    -7.75925576069622,
                    -18.23871656495487,
                    -89.99975440478258,
                    -127.16396206007474,
                    4.005867740917381,
                ],
                20_052_890.163,
            ),
            (
                [
                    89.9980668768318,
                    102.04388656432718,
                    -111.96552774953321,
                    89.999752604552,
                    46.52685298010039,
                    -174.97434169545969,
                ],
                40_084_810.336,
            ),
            (
                [
                    -89.99678294451563,
                    69.08872625096942,
                    -64.4165911777684,
                    89.99989596575551,
                    179.26444420063922,
                    5.451955369035915,
                ],
                20_094_540.017,
            ),
            (
                [
                    89.99917843343931,
                    -16.708888584502432,
                    -100.67634922147022,
                    89.99974514272114,
                    -146.5991299542381,
                    -176.04066839440165,
                ],
                40_055_405.976,
            ),
            (
                [
                    64.34846965610527,
                    -101.26628917770825,
                    113.19111596565835,
                    22.169316915074127,
                    153.40580533902516,
                    23.515924974049767,
                ],
                9_739_716.513,
            ),
        ] {
            let [lat_g, lon_g, azi_g, lat_r, lon_r, azi_r] = input;
            let hit = geodesic_rhumb_intersect_scalar(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r);
            assert!(
                (hit.2.abs() + hit.3.abs() - cost).abs() < 2e-3,
                "{input:?}: {hit:?}"
            );
        }
    }

    /// A forward query that begins at a crossing finds this crossing.
    #[test]
    fn forward_query_from_a_crossing_returns_it() {
        let ranges = [
            [89.0, 180.0, 180.0, 89.0, 180.0, 180.0],
            [89.0, 180.0, 1e-4, 89.0, 180.0, 180.0],
        ];
        for (seed, range) in ranges.into_iter().enumerate() {
            let [a, b, c, d, e, f] = random_columns(range, 11 + seed as u64);
            let columns = [a, b, c, d, e, f];
            let closest = batch_of(Closest, &columns, &EllipsoidParams::WGS84);
            let [a, b, c, d, e, f] = columns;
            let bounds = closest.iter().map(|hit| hit.2).collect();
            let columns = [a, b, c, d, e, f, bounds];
            let again = batch_of(Forward, &columns, &EllipsoidParams::WGS84);
            for (hit, next) in closest.iter().zip(&again) {
                // Up to rounding errors, which small angles between the lines enlarge
                assert!((hit.2 - next.2).abs() <= 1e-6 && (hit.3 - next.3).abs() <= 1e-4);
            }
        }
    }

    /// A forward query that begins right behind a crossing finds the following one, also on geodesics
    /// that pass a pole at 1e-9 to 1 degree, where the samples of a crossing lie close together.
    #[test]
    fn forward_query_from_behind_a_crossing_returns_the_next_one() {
        let ell = &EllipsoidParams::WGS84;
        let mut samples = CrossingSamples::new();
        for seed in 0..4_u64 {
            let ranges = [60.0, 180.0, 9.0, 89.0, 180.0, 180.0, 4e7];
            let mut columns = random_columns(ranges, 21 + seed);
            for azi in &mut columns[2] {
                *azi = 10_f64.powf(-azi.abs()).copysign(*azi);
            }
            let first = batch_of(Forward, &columns, ell);
            for behind in [1e-7, 1e-6, 1e-5] {
                for (bound, hit) in columns[6].iter_mut().zip(&first) {
                    *bound = hit.2 + behind;
                }
                for (i, hit) in batch_of(Forward, &columns, ell).iter().enumerate() {
                    let input = columns.each_ref().map(|column| column[i]);
                    // The scalar solver computes each crossing on its own piece only
                    let reference = Forward.alone(input, Body::WGS84, &mut samples);
                    assert!(
                        (hit.2 - reference.2).abs() <= 1e-6,
                        "{input:?}: {hit:?}, {reference:?}"
                    );
                }
            }
        }
    }

    /// A common start of both curves is the next crossing, however small the angle between them is.
    #[test]
    fn a_common_start_is_the_next_crossing() {
        for (seed, angle) in [180.0, 1.0, 0.1, 1e-3, 1e-6, 1e-9].into_iter().enumerate() {
            let ranges = [89.0, 180.0, 180.0, 0.0, 0.0, angle, 0.0];
            let mut columns = random_columns(ranges, 31 + seed as u64);
            columns[3] = columns[0].clone();
            columns[4] = columns[1].clone();
            let azimuths = columns[2].clone();
            for (bearing, azi) in columns[5].iter_mut().zip(&azimuths) {
                *bearing += azi;
            }
            for ell in [
                EllipsoidParams::WGS84,
                EllipsoidParams::new(1.0, 0.0).unwrap(),
            ] {
                for (i, hit) in batch_of(Forward, &columns, &ell).iter().enumerate() {
                    let start = (columns[0][i], wrap_lon180(columns[1][i]), 0.0, 0.0);
                    assert_eq!(*hit, start, "{:?}", columns.each_ref().map(|x| x[i]));
                }
                // From behind the start on, the next crossing is another one
                columns[6].fill(1e-3 * ell.a);
                for hit in batch_of(Forward, &columns, &ell) {
                    assert!(hit.2.is_nan() || hit.2 >= 1e-3 * ell.a, "{hit:?}");
                }
                columns[6].fill(0.0);
            }
        }
    }

    /// Every enumeration that includes a common start of both curves contains it exactly once, and its
    /// other crossings do not depend on the ends of the range.
    #[test]
    fn a_common_start_belongs_to_every_enumeration() {
        let mut most = 0;
        for (seed, angle) in [180.0, 1.0, 0.1, 1e-3, 1e-6, 1e-9].into_iter().enumerate() {
            let columns =
                random_columns([89.0, 180.0, 180.0, 0.0, 0.0, angle, 0.0], 61 + seed as u64);
            for (i, &angle) in columns[5].iter().take(300).enumerate() {
                let [lat, lon, azi] = [0, 1, 2].map(|c| columns[c][i]);
                // Every third loxodrome is a parallel, and the geodesic leaves it at the same angle
                let (azi_g, azi_r) = match i % 3 {
                    0 => (90.0 + angle, 90.0),
                    _ => (azi, azi + angle),
                };
                let hits = |from: f64, to: f64, most: usize| {
                    within_hits_vec(lat, lon, azi_g, lat, lon, azi_r, from, to, None, most)
                };
                let start = |hit: &GeodRhumbHit| (hit.lat, hit.lon, hit.s_geod, hit.s_rhumb);
                let expected = (lat, wrap_lon180(lon), 0.0, 0.0);
                let [before, after, all] =
                    [(-5e7, 0.0), (0.0, 5e7), (-5e7, 5e7)].map(|(a, b)| hits(a, b, 4096));
                assert_eq!(
                    start(before.last().unwrap()),
                    expected,
                    "{lat} {lon} {azi_g} {azi_r}"
                );
                assert_eq!(start(&after[0]), expected, "{lat} {lon} {azi_g} {azi_r}");
                let place = before.len() - 1;
                assert_eq!(all[..place], before[..place], "{lat} {lon} {azi_g} {azi_r}");
                assert_eq!(all[place..], after, "{lat} {lon} {azi_g} {azi_r}");
                assert!(
                    all.windows(2).all(|x| x[0].s_geod <= x[1].s_geod),
                    "{lat} {lon} {azi_g} {azi_r}"
                );
                // Short lists contain the first crossings
                for few in 1..=4_usize.min(all.len()) {
                    assert_eq!(
                        hits(-5e7, 5e7, few),
                        all[..few],
                        "{lat} {lon} {azi_g} {azi_r}"
                    );
                }
                // The start lies outside of these ranges
                for (from, to) in [(1.0, 5e7), (-5e7, -1.0)] {
                    let others = hits(from, to, 4096);
                    assert!(
                        others.iter().all(|x| x.s_geod.abs() >= 1.0),
                        "{lat} {lon} {azi_g} {azi_r}"
                    );
                }
                most = most.max(all.len());
            }
        }
        assert!(most > 100);
    }

    /// An enumeration that cannot return all crossings returns the first ones, also along a meridian.
    #[test]
    fn short_enumerations_contain_the_first_crossings() {
        for azi_g in [0.0, 180.0, 90.0, -90.0, 35.0, -145.0] {
            for (lat_r, azi_r) in [(10.0, 90.0), (10.0, 0.0), (-40.0, 60.0), (90.0, 30.0)] {
                for from in [-1e8, 0.0, 3e7] {
                    let hits = |cap: Option<f64>, most: usize| {
                        within_hits_vec(5.0, 0.0, azi_g, lat_r, 20.0, azi_r, from, 1.5e8, cap, most)
                    };
                    for cap in [None, Some(1.5e7)] {
                        let all = hits(cap, 4096);
                        assert!(all.windows(2).all(|x| x[0].s_geod <= x[1].s_geod));
                        for few in 1..=9_usize.min(all.len()) {
                            assert_eq!(
                                hits(cap, few),
                                all[..few],
                                "{azi_g} {lat_r} {azi_r} {from} {cap:?} {few}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// A parallel next to the vertex of a geodesic that stays close to the equator. The curves overlap
    /// by 471 nm and by 1 um, and the expected lengths come from 45-digit arithmetic.
    #[test]
    fn parallel_at_the_vertex_of_a_nearly_equatorial_geodesic() {
        for (lat_g, azi_g, lat_r, expected, tolerance) in [
            (
                -0.527_774_689_075_255_4,
                263.957_932_553_307_1,
                -6.085_085_705_571_413,
                [9_432_299.590_674_333, 9_432_314.612_281_235],
                0.02,
            ),
            (
                0.01,
                89.97,
                0.031_718_536_157_796_71,
                [7_946_118.743_117_038, 7_946_422.339_934_39],
                0.002,
            ),
        ] {
            let mut hits = [GeodRhumbHit::NAN; 8];
            let n = geodesic_rhumb_intersections_within_into(
                lat_g, 10.0, azi_g, lat_r, 0.0, 90.0, 0.0, 1.2e7, None, &mut hits,
            );
            assert_eq!(n, 2, "{hits:?}");
            for (hit, s_geod) in hits.iter().zip(expected) {
                assert!((hit.s_geod - s_geod).abs() < tolerance, "{hit:?}, {s_geod}");
            }
        }
    }

    /// Pairs at which versions of the vector kernel once failed. The expected lengths of the geodesic
    /// come from 240-bit arithmetic.
    #[test]
    fn crossings_next_to_nodes_and_triple_contact() {
        for (pair, s_geod) in [
            // Next to triple contact, 335 m short of the sheet at the critical arc
            (
                [
                    -60.410_709_332_371_24,
                    67.426_058_880_844_78,
                    66.204_299_796_882_99,
                    -0.577_472_212_956_387_4,
                    130.112_762_315_857_94,
                    26.933_191_219_028_263,
                ],
                9_143_950.727_738_704,
            ),
            // At the node, in a window that reaches beyond it
            (
                [
                    -5.690_417_981_656_792,
                    97.482_740_563_464_53,
                    13.395_994_279_953_26,
                    -4.126_720_199_898_295,
                    97.783_740_526_314_87,
                    14.260_552_372_502_175,
                ],
                646_713.870_189_978_4,
            ),
        ] {
            let [lat_g, lon_g, azi_g, lat_r, lon_r, azi_r] = pair;
            let hit = geodesic_rhumb_intersect_scalar(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r);
            assert!((hit.2 - s_geod).abs() <= 1e-5, "{hit:?}");
        }
    }

    /// A loxodrome that begins at the longitude 180 and ends at 0 has one direction, however its
    /// longitudes are written.
    #[test]
    fn loxodrome_segment_over_half_a_turn() {
        // The difference of the given longitudes decides whether the segment runs east or west
        for (lon_r1, lon_r2, crossings) in [
            (180.0, 0.0, 1),
            (180.0, -0.0, 1),
            (180.0, 360.0, 0),
            (-180.0, 0.0, 0),
            (-180.0, -360.0, 1),
        ] {
            let input = [-15.0, 75.0, -45.0, -120.0, -45.0, lon_r1, -30.0, lon_r2];
            let hits = all_on_segments(input, Body::WGS84);
            let scalar = solve_segments(input, Body::WGS84, &mut CrossingSamples::new());
            assert_eq!((hits.len(), scalar.len()), (crossings, crossings));
            for hit in hits.as_slice().iter().chain(scalar.as_slice()) {
                assert!((hit.lat + 37.106_487_652_971).abs() <= 1e-11, "{hit:?}");
            }
        }
    }
}
