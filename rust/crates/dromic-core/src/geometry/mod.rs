//! Fused native Rust WGS84 geometry solvers (`intersect`, `cross_track`, `nearest_path`).
//!
//! All solvers are 100% safe Rust (`#![deny(unsafe_code)]`), preserve strict `0-ULP`
//! single-thread / multi-thread determinism (`1T == MT`) via `crate::pool`, and avoid
//! initializing Rayon when `threads == Some(1)` or `!parallel`.

pub mod cross_track;
pub mod intersect;
pub mod nearest_path;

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
#[cfg(feature = "std")]
pub use nearest_path::{
    geodesic_nearest_on_path_batch, geodesic_nearest_on_path_scalar, rhumb_nearest_on_path_batch,
    rhumb_nearest_on_path_scalar,
};
