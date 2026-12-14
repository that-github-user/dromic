//! Pure-Rust Karney (2013) order-6 geodesic engine (WGS84 & arbitrary ellipsoids).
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
pub mod line;
pub mod matrix;
pub mod polygon;
pub mod scalar;
pub mod simd;
