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

mod ahead;
pub mod cross_track;
mod crossing_samples;
pub mod crossing_slopes;
mod evaluation;
mod geodesic_crossings;
mod geodesic_foot;
mod geodesic_lines;
mod guess;
pub mod intersect;
mod lanes;
mod lockstep;
mod mixed_segments;
pub mod nearest_path;
mod one_evaluation;
mod parallel_guess;
mod parallels;
mod rhumb_foot;
pub mod rhumb_geodesic;
mod rhumb_lines;
pub mod rhumb_rhumb;
mod segment_filter;
mod segment_guess;
mod segment_lines;
mod segment_pairs;

/// WGS84 mean radius `R_1 = (2*a + b) / 3` in meters.
pub const R_MEAN_WGS84: f64 = 6_371_008.771_415_06;

pub use cross_track::{
    geodesic_cross_track_batch, geodesic_cross_track_hoisted, geodesic_cross_track_scalar,
    rhumb_cross_track_batch, rhumb_cross_track_hoisted, rhumb_cross_track_scalar,
};
pub use crossing_slopes::{CROSSING_SLOPES, geodesic_rhumb_slopes_f64};
#[cfg(any(feature = "std", feature = "alloc"))]
pub use geodesic_crossings::geodesic_intersections_within_scalar;
pub use geodesic_crossings::{GeodesicHit, geodesic_intersections_within_into};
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
