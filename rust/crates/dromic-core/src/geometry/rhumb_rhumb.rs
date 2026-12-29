//! Crossings of two rhumb lines and of two rhumb segments.
//!
//! Together with [`crate::geometry::intersect`] (two geodesics) and [`crate::geometry::rhumb_geodesic`]
//! (a geodesic and a rhumb line) this module covers all pairs of curves:
//! - `rhumb_intersect_*` returns the crossing of two rhumb lines without ends that has the smallest
//!   `|s1| + |s2|`. The lines may turn about the axis any number of times.
//! - `rhumb_segment_intersect_*` returns the first crossing of two segments (smallest `s1 >= 0`), and
//!   `rhumb_segment_intersections_*` returns all of them, sorted by `s1`.
//!
//! WGS84 and all oblate (`f > 0`), spherical (`f == 0`), and prolate (`f < 0`) ellipsoids with
//! `|f| <= 0.01` are supported.
//!
//! In the Mercator plane rhumb lines are straight, so that the crossing has a closed form there. Two finite
//! sums lead back to the ellipsoid, see the notes in `rhumb_lines.rs`. There is no iteration and no
//! convergence criterion. In lists of segments a test in single precision excludes most of the pairs that
//! do not cross, see `segment_filter.rs`.
//!
//! Conventions:
//! - Among crossings with the same `|s1| + |s2|` (up to `1e-7` meters) the one with the smallest
//!   `max(|s1|, |s2|)` is returned, then the one with the higher latitude. The sums are equal if both
//!   azimuths have the same `|cos(azi)|` and several crossings lie between the parallels of the given points.
//! - Rhumb lines with `|sin(azi2 - azi1)| <= 1e-12` do not cross, apart from two meridians that are neither
//!   the same nor opposite ones. These meet at both poles, and the nearer pole is returned (the North Pole
//!   if both are equally far). Two segments of such meridians meet at each pole that belongs to both.
//! - A crossing that is not distinguishable from a pole has the latitude `+-90`. Its longitude is that of
//!   the meridian if one of the lines is a meridian, and `0` otherwise.
//! - Segments include their ends with a tolerance of `1e-6` meters. Lengths are clamped to the segments. A
//!   common end of two segments is a crossing for every angle above the limit.
//! - Without a crossing, for coordinates or ellipsoids that are not valid, and for segments without length,
//!   all results are `NaN`, or the list is empty.

#[cfg(any(feature = "std", feature = "alloc"))]
use alloc::vec::Vec;
use core::ops::{Deref, Index};

use crate::constants::{F_MAX, WGS84_A, WGS84_F};
use crate::ellipsoid::EllipsoidParams;
use crate::geometry::lanes::{map, single};
use crate::geometry::rhumb_lines::{FEW, Hits, Nearest, ORDER, Segments, Spheroid, all_crossings};
use crate::geometry::segment_filter::{Loxodromes, segment_crossings};
use crate::pool::ExecOpts;

/// Maximum number of hits stored in [`RhumbSegmentIntersections`] (stack-allocated, `#![no_std]`).
pub const MAX_RHUMB_SEGMENT_HITS: usize = 6;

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

impl From<Hits> for RhumbSegmentIntersections {
    #[inline]
    fn from(found: Hits) -> Self {
        let mut out = Self::EMPTY;
        for (hit, [lat, lon, s1, s2]) in out.hits.iter_mut().zip(found.list).take(found.count) {
            *hit = RhumbHit { lat, lon, s1, s2 };
        }
        out.len = found.count;
        out
    }
}

// ---------------------------------------------------------------------------
// Public Functions
// ---------------------------------------------------------------------------

/// Whether the shorter series of WGS84 apply.
#[inline]
fn is_wgs84(ell: &EllipsoidParams) -> bool {
    ell.a == WGS84_A && ell.f == WGS84_F
}

/// The series of an ellipsoid for which the functions have results.
fn spheroid(ell: &EllipsoidParams) -> Option<Spheroid> {
    let valid = ell.a.is_finite() && ell.a > 0.0 && ell.f.abs() <= F_MAX;
    valid.then(|| Spheroid::new(ell.a, ell.f))
}

/// Finds the nearest crossing `(lat, lon, s1, s2)` of two WGS84 rhumb lines, each given by a point and
/// an azimuth in degrees.
///
/// `s1` and `s2` are the signed lengths in meters from the two points, and `|s1| + |s2|` is as small as
/// possible for all numbers of revolutions. The longitude lies in `[-180, 180)`. All results are `NaN`
/// for parallel rhumb lines and for coordinates that are not valid. Two meridians that are neither the
/// same nor opposite ones meet at the nearer pole.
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
    let x = [lat1, lon1, azi1, lat2, lon2, azi2];
    single(Nearest::<FEW>(&Spheroid::WGS84), x).into()
}

/// [`rhumb_intersect_scalar`] on an arbitrary ellipsoid with `|f| <= 0.01`. All results are `NaN` for
/// other values of `f`.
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
    if is_wgs84(ell) {
        return rhumb_intersect_scalar(lat1, lon1, azi1, lat2, lon2, azi2);
    }
    let x = [lat1, lon1, azi1, lat2, lon2, azi2];
    spheroid(ell)
        .map_or([f64::NAN; 4], |body| single(Nearest::<ORDER>(&body), x))
        .into()
}

/// [`rhumb_intersect_scalar`] for lists, with the same results bit for bit, for any number of threads.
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
    map(
        Nearest::<FEW>(&Spheroid::WGS84),
        [lat1, lon1, azi1, lat2, lon2, azi2],
        [out_lat, out_lon, out_s1, out_s2],
        opts,
    );
}

/// [`rhumb_intersect_ellipsoid_scalar`] for lists, with the same results bit for bit, for any number of
/// threads.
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
    let x = [lat1, lon1, azi1, lat2, lon2, azi2];
    let y = [out_lat, out_lon, out_s1, out_s2];
    if is_wgs84(ell) {
        map(Nearest::<FEW>(&Spheroid::WGS84), x, y, opts);
    } else if let Some(body) = spheroid(ell) {
        map(Nearest::<ORDER>(&body), x, y, opts);
    } else {
        without_results(&x, y);
    }
}

/// `NaN` for all elements that all lists have.
fn without_results<const N: usize>(x: &[&[f64]; N], y: [&mut [f64]; 4]) {
    let n = x.iter().map(|x| x.len());
    let n = n.chain(y.iter().map(|y| y.len())).min().unwrap_or(0);
    for y in y {
        y[..n].fill(f64::NAN);
    }
}

/// Finds all crossings of the WGS84 rhumb segments `(lat1, lon1) -> (lat2, lon2)` and
/// `(lat3, lon3) -> (lat4, lon4)`, sorted by the distance `s1` from the first point.
///
/// A segment is the shorter one of the rhumb lines between its ends. Two segments have `0`, `1`, or `2`
/// crossings.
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
    let x = [lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4];
    all_crossings::<FEW>(&Spheroid::WGS84, x).into()
}

/// [`rhumb_segment_intersections_scalar`] on an arbitrary ellipsoid with `|f| <= 0.01`. The list is empty
/// for other values of `f`.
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
    let x = [lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4];
    if is_wgs84(ell) {
        return all_crossings::<FEW>(&Spheroid::WGS84, x).into();
    }
    spheroid(ell).map_or(RhumbSegmentIntersections::EMPTY, |body| {
        all_crossings::<ORDER>(&body, x).into()
    })
}

/// Finds the first crossing `(lat, lon, s1, s2)` of two WGS84 rhumb segments, the one with the smallest
/// `s1 >= 0`.
///
/// All results are `NaN` if the segments do not cross, if they are parallel, for segments without length,
/// and for coordinates that are not valid.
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
    let x = [lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4];
    single(Segments::<FEW>(&Spheroid::WGS84), x).into()
}

/// [`rhumb_segment_intersect_scalar`] on an arbitrary ellipsoid with `|f| <= 0.01`. All results are `NaN`
/// for other values of `f`.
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
    let x = [lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4];
    if is_wgs84(ell) {
        return single(Segments::<FEW>(&Spheroid::WGS84), x).into();
    }
    spheroid(ell)
        .map_or([f64::NAN; 4], |body| single(Segments::<ORDER>(&body), x))
        .into()
}

/// [`rhumb_segment_intersect_scalar`] for lists, with the same results bit for bit, for any number of
/// threads.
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
    segment_crossings(
        Loxodromes,
        [lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4],
        [out_lat, out_lon, out_s1, out_s2],
        opts,
    );
}

/// [`rhumb_segment_intersect_ellipsoid_scalar`] for lists, with the same results bit for bit, for any
/// number of threads.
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
    let x = [lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4];
    let y = [out_lat, out_lon, out_s1, out_s2];
    if is_wgs84(ell) {
        segment_crossings(Loxodromes, x, y, opts);
    } else if let Some(body) = spheroid(ell) {
        map(Segments::<ORDER>(&body), x, y, opts);
    } else {
        without_results(&x, y);
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::ang_diff;
    use crate::rhumb::scalar::{rhumb_direct_ellipsoid_scalar, rhumb_distance_ellipsoid_scalar};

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
