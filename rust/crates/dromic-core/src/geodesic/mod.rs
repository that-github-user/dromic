//! Pure-Rust Karney (2013) order-6 geodesic engine (WGS84 & arbitrary ellipsoids).
//!
//! 100% safe Rust (`#![deny(unsafe_code)]`), `#![no_std]` + `libm` compatible.

pub mod batch;
pub mod constants;
pub mod line;
pub mod matrix;
pub mod polygon;
pub mod scalar;
pub mod simd;
