//! Pure-Rust geodesic engine (WGS84 & arbitrary ellipsoids).
//!
//! On WGS84 and all other ellipsoids with `0 < f <= 1/290` the inverse problem is solved without
//! iteration (`inverse_samples`). The direct problem, the geodesic lines, and the inverse problem
//! for all other flattenings follow Karney (2013) with his series of order 6.
//!
//! 100% safe Rust (`#![deny(unsafe_code)]`), `#![no_std]` + `libm` compatible.
//!
//! # Example
//!
//! ```
//! use dromic_core::geodesic::scalar::{GeodesicEllipsoid, geodesic_inverse_ellipsoid_scalar};
//!
//! let mars = GeodesicEllipsoid::new(3_396_190.0, 1.0 / 169.894_447_223_611_8).unwrap();
//! let (azi1, azi2, s12) = geodesic_inverse_ellipsoid_scalar(0.0, 0.0, 10.0, 10.0, &mars);
//! assert!(s12 > 800_000.0 && (0.0..360.0).contains(&azi1) && (0.0..360.0).contains(&azi2));
//! ```

pub mod batch;
pub mod constants;
pub(crate) mod direct_sample;
pub mod direct_slopes;
pub(crate) mod inverse_samples;
pub mod line;
pub mod matrix;
pub mod polygon;
pub mod scalar;
pub mod simd;
