//! Fused native Rust WGS84 and arbitrary-ellipsoid geometry solvers (`intersect`,
//! `rhumb_geodesic`, `rhumb_rhumb`, `cross_track`, `nearest_path`).
//!
//! All solvers are 100% safe Rust (`#![deny(unsafe_code)]`), preserve strict `0-ULP`
//! single-thread / multi-thread determinism (`1T == MT`) via `crate::pool`, and avoid
//! initializing Rayon when `threads == Some(1)` or `!parallel`.
//!
//! # Example
//!
//! ```
//! use dromic_core::geometry::{
//!     geodesic_cross_track_scalar, geodesic_intersect_scalar, geodesic_rhumb_intersect_scalar,
//! };
//!
//! let (lat, lon, s1, s2) = geodesic_intersect_scalar(0.0, 0.0, 45.0, 0.0, 2.0, 315.0);
//! assert!(lat > 0.0 && (lon - 1.0).abs() < 1e-6 && s1 > 0.0 && s2 > 0.0);
//!
//! let (rlat, rlon, sg, sr) = geodesic_rhumb_intersect_scalar(0.0, 0.0, 45.0, 0.0, 2.0, 315.0);
//! assert!(rlat > 0.0 && (rlon - 1.0).abs() < 1e-3 && sg > 0.0 && sr > 0.0);
//!
//! let (xtd, atd) = geodesic_cross_track_scalar(0.0, 0.0, 0.0, 10.0, 1.0, 5.0, false);
//! assert!(xtd < 0.0 && atd > 500_000.0);
//! ```

pub mod cross_track;
pub mod intersect;
pub mod nearest_path;
pub mod rhumb_geodesic;
pub mod rhumb_rhumb;

use crate::geodesic::line::GeodLineState;

/// WGS84 mean radius `R_1 = (2*a + b) / 3` in meters for spherical Newton seeding.
pub const R_MEAN_WGS84: f64 = 6_371_008.771_415_06;

/// Internal WGS84 geodesic line adapter hoisting line initialization out of Newton loops.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Wgs84GeodLine {
    inner: GeodLineState,
}

impl Wgs84GeodLine {
    #[inline]
    pub(crate) fn new(lat1: f64, lon1: f64, azi1: f64) -> Self {
        Self {
            inner: GeodLineState::new(lat1, lon1, azi1),
        }
    }

    #[inline(always)]
    pub(crate) fn position_scalar(&self, s12: f64) -> (f64, f64, f64) {
        self.inner.position_scalar(s12)
    }
}

pub use cross_track::{
    geodesic_cross_track_batch, geodesic_cross_track_hoisted, geodesic_cross_track_scalar,
    rhumb_cross_track_batch, rhumb_cross_track_hoisted, rhumb_cross_track_scalar,
};
pub use intersect::{
    geodesic_intersect_batch, geodesic_intersect_scalar, geodesic_segment_intersect_batch,
    geodesic_segment_intersect_scalar,
};
#[cfg(any(feature = "std", feature = "alloc"))]
pub use nearest_path::{
    geodesic_nearest_on_path_batch, geodesic_nearest_on_path_scalar, rhumb_nearest_on_path_batch,
    rhumb_nearest_on_path_scalar,
};
pub use rhumb_geodesic::{
    GeodRhumbHit, MAX_SEGMENT_HITS, SegmentIntersections, geodesic_rhumb_intersect_batch,
    geodesic_rhumb_intersect_ellipsoid_batch, geodesic_rhumb_intersect_ellipsoid_scalar,
    geodesic_rhumb_intersect_next_batch, geodesic_rhumb_intersect_next_ellipsoid_batch,
    geodesic_rhumb_intersect_next_ellipsoid_scalar, geodesic_rhumb_intersect_next_scalar,
    geodesic_rhumb_intersect_scalar, geodesic_rhumb_intersections_within_ellipsoid_into,
    geodesic_rhumb_intersections_within_into, geodesic_rhumb_segment_intersect_batch,
    geodesic_rhumb_segment_intersect_ellipsoid_batch,
    geodesic_rhumb_segment_intersect_ellipsoid_scalar, geodesic_rhumb_segment_intersect_scalar,
    geodesic_rhumb_segment_intersections_ellipsoid_scalar,
    geodesic_rhumb_segment_intersections_scalar,
};
#[cfg(any(feature = "std", feature = "alloc"))]
pub use rhumb_geodesic::{
    geodesic_rhumb_intersections_within_ellipsoid_scalar,
    geodesic_rhumb_intersections_within_scalar,
};
pub use rhumb_rhumb::{
    MAX_RHUMB_SEGMENT_HITS, RhumbHit, RhumbSegmentIntersections, RhumbSegmentIntersectionsIter,
    rhumb_intersect_batch, rhumb_intersect_ellipsoid_batch, rhumb_intersect_ellipsoid_scalar,
    rhumb_intersect_scalar, rhumb_segment_intersect_batch, rhumb_segment_intersect_ellipsoid_batch,
    rhumb_segment_intersect_ellipsoid_scalar, rhumb_segment_intersect_scalar,
    rhumb_segment_intersections_ellipsoid_scalar, rhumb_segment_intersections_scalar,
};
