//! Pure-Rust multi-ISA SIMD WGS84 & arbitrary-ellipsoid rhumb line, Karney geodesic,
//! and geospatial geometry core.
//!
//! All math, rhumb, geodesic, geometry, ellipsoid, table, and nearest-path logic is 100%
//! safe Rust (`#![deny(unsafe_code)]`). Unsafe code is strictly confined to minimal
//! `std::arch` intrinsic wrappers in `simd::arch` and target-feature dispatch in [`simd`].
//!
//! # Accuracy & Determinism
//!
//! - **Karney (2013) order-6 geodesics** ([`geodesic`]): `<= 15 nanometers` max error globally
//!   across oblate, spherical (`f == 0`), and prolate ellipsoids with `|f| <= 0.01`, including
//!   poles, equator, short legs, and near-antipodal `Astroid` conjugate points. For `0 < f <= 1/290`,
//!   WGS84 included, the geodesic between two points needs no iteration. Neither do crossings of
//!   two WGS84 geodesics and distances from geodesics and rhumb lines ([`geometry`]).
//! - **Karney (2024) order-6 rhumb lines** ([`rhumb`]): `<= 25 nanometers` max error across
//!   WGS84 and arbitrary ellipsoids (`|f| <= 0.01`).
//! - **Multi-ISA SIMD** ([`simd`]): runtime-dispatched `AVX-512` (8-lane), `AVX2+FMA` (4-lane),
//!   `AArch64 NEON` (2-lane), and `Scalar` (1-lane) kernels with `0-ULP` cross-ISA and `0-ULP`
//!   single-thread / multi-thread determinism (`1T == MT`).
//!
//! # Conventions
//!
//! - Coordinates are `(lat, lon)` in degrees; distances are in meters; areas are in square meters.
//! - Azimuths (`azi1`, forward `azi2`) are wrapped to `[0, 360)` and longitudes to `[-180, 180)`,
//!   with `-0.0` canonicalized to `+0.0`.
//! - Domain-invalid inputs (`|lat| > 90`, `NaN`, or `±Inf`) return `NaN` without panicking.
//!
//! # Feature Flags
//!
//! - `alloc`: heap-allocated helpers (`Vec`/`BinaryHeap` spatial queries, `geodesic_intermediate`,
//!   `geodesic_intersections_within_scalar`, `geodesic_rhumb_intersections_within_scalar`,
//!   `nearest_path`, and matrix/table queries) for `#![no_std]` + `alloc` targets.
//! - `std` *(default)*: standard library math, `alloc`, runtime ISA detection (`DROMIC_SIMD`),
//!   and spatial/table query helpers.
//! - `rayon` *(default)*: fork-safe multi-core parallelism via [`pool::ExecOpts`] (never
//!   initializes Rayon when `threads == Some(1)` or `!parallel`).
//! - `libm`: pure-Rust `libm` math backend for `#![no_std]` targets
//!   (`default-features = false, features = ["libm"]`).
//! - `serde`: `Serialize`/`Deserialize` derives on error, ellipsoid, execution-option, line, table,
//!   and intersection result types (`#![no_std]` compatible).
//! - `geo-types`: bidirectional `From`/`Into` conversions for `geo_types::Point`, `Coord`,
//!   `LineString`, and hole-aware `Polygon` geodesic/rhumb area helpers (implies `alloc`).
//!
//! # Examples
//!
//! ## Scalar WGS84 Geodesic & Rhumb
//!
//! ```
//! use dromic_core::geodesic::scalar::{geodesic_direct_scalar, geodesic_inverse_scalar};
//! use dromic_core::rhumb::scalar::rhumb_inverse_scalar;
//!
//! let (azi1, azi2, s12) = geodesic_inverse_scalar(36.85, -76.29, 50.80, -1.09);
//! assert!((s12 - 5_970_583.542).abs() < 1e-3);
//! assert!((0.0..360.0).contains(&azi1) && (0.0..360.0).contains(&azi2));
//!
//! let (lat2, lon2, _) = geodesic_direct_scalar(36.85, -76.29, azi1, s12);
//! assert!((lat2 - 50.80).abs() < 1e-11 && (lon2 - (-1.09)).abs() < 1e-11);
//!
//! let (r_azi, r_s12) = rhumb_inverse_scalar(36.85, -76.29, 50.80, -1.09);
//! assert!(r_s12 >= s12 && (0.0..360.0).contains(&r_azi));
//! ```
//!
//! ## SIMD Batch Geodesic & Geodesic Polygon Area
//!
//! ```
//! use dromic_core::geodesic::batch::geodesic_distance_batch_f64;
//! use dromic_core::geodesic::polygon::geodesic_polygon_area_perimeter;
//! use dromic_core::pool::ExecOpts;
//!
//! let lat1 = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0];
//! let lon1 = [0.0; 8];
//! let lat2 = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0];
//! let lon2 = [1.0; 8];
//! let mut out = [0.0; 8];
//!
//! geodesic_distance_batch_f64(&lat1, &lon1, &lat2, &lon2, &mut out, ExecOpts::SERIAL);
//! assert!(out[0] > out[7] && out[7] > 0.0);
//!
//! let (area_m2, perim_m) =
//!     geodesic_polygon_area_perimeter(&[0.0, 0.0, 1.0, 1.0], &[0.0, 1.0, 1.0, 0.0], false);
//! assert!((area_m2 - 12_308_778_361.47).abs() < 1.0 && perim_m > 440_000.0);
//! ```
//!
//! ## Ellipsoidal Geometry (`intersect` & `cross_track`)
//!
//! ```
//! use dromic_core::geometry::{geodesic_cross_track_scalar, geodesic_intersect_scalar};
//!
//! let (lat, lon, s1, s2) = geodesic_intersect_scalar(0.0, 0.0, 45.0, 0.0, 2.0, 315.0);
//! assert!(lat > 0.0 && (lon - 1.0).abs() < 1e-6 && s1 > 0.0 && s2 > 0.0);
//!
//! let (xtd, atd) = geodesic_cross_track_scalar(0.0, 0.0, 0.0, 10.0, 1.0, 5.0, false);
//! assert!(xtd < 0.0 && atd > 500_000.0);
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![deny(unsafe_code)]
#![warn(missing_docs)]

#[cfg(any(feature = "std", feature = "alloc"))]
extern crate alloc;
#[cfg(all(test, not(feature = "std")))]
extern crate std;

/// Binary ABI version shared between `dromic` (Python) and `dromic-rs` (PyO3).
pub const ABI_VERSION: u32 = 8;

pub mod cartesian;
pub mod constants;
pub mod ellipsoid;
pub mod error;
#[cfg(feature = "geo-types")]
#[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
pub mod geo_interop;
pub mod geodesic;
pub mod geometry;
pub mod math;
pub mod nearest_rhumb;
pub mod pool;
pub mod rhumb;
pub mod rhumb_types;
pub mod riemannian;
pub mod simd;
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
pub mod spatial;
pub mod table;
mod with_slopes;

pub use crate::ellipsoid::{
    CLARKE1866, Ellipsoid, EllipsoidParams, FAI_SPHERE, GRS80, MARS, MOON, NAD83, WGS84,
};
pub use crate::error::{DromicError, Result};
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
pub use crate::rhumb_types::RhumbPointTable;
pub use crate::rhumb_types::{RhumbLine, RhumbPoint};

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
enum _ReadmeDoctests {}
