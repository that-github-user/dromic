//! Pure-Rust multi-ISA SIMD WGS84 & arbitrary-ellipsoid rhumb line, Karney geodesic,
//! and geospatial geometry core.
//!
//! All math, rhumb, geodesic, geometry, ellipsoid, table, and nearest-path logic is 100%
//! safe Rust (`#![deny(unsafe_code)]`). Unsafe code is strictly confined to minimal
//! `std::arch` intrinsic wrappers in `simd::arch` and target-feature dispatch in `simd`.

#![cfg_attr(not(feature = "std"), no_std)]
#![deny(unsafe_code)]

/// Binary ABI version shared between `dromic` (Python) and `dromic-rs` (PyO3).
pub const ABI_VERSION: u32 = 2;

pub mod constants;
pub mod ellipsoid;
pub mod geodesic;
pub mod geometry;
pub mod math;
pub mod nearest_rhumb;
pub mod pool;
pub mod rhumb;
pub mod simd;
pub mod table;
