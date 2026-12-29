//! WGS84 & arbitrary-ellipsoid rhumb line (loxodrome) solvers (scalar, SIMD batch, matrix, and polygon kernels).
//!
//! 100% safe Rust (`#![deny(unsafe_code)]`), `#![no_std]` + `libm` compatible.
//!
//! # Example
//!
//! ```
//! use dromic_core::rhumb::polygon::rhumb_polygon_area_perimeter;
//! use dromic_core::rhumb::scalar::{rhumb_direct_scalar, rhumb_inverse_scalar};
//!
//! let (azi, s12) = rhumb_inverse_scalar(36.85, -76.29, 50.80, -1.09);
//! let (lat2, lon2) = rhumb_direct_scalar(36.85, -76.29, azi, s12);
//! assert!((lat2 - 50.80).abs() < 1e-11 && (lon2 - (-1.09)).abs() < 1e-11);
//!
//! let (area_m2, perim_m) =
//!     rhumb_polygon_area_perimeter(&[0.0, 0.0, 1.0, 1.0], &[0.0, 1.0, 1.0, 0.0], false);
//! assert!(area_m2 > 1.2e10 && perim_m > 440_000.0);
//! ```

pub mod batch;
pub mod matrix;
pub mod polygon;
pub mod scalar;
pub mod slopes;
