# `dromic-core`

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/that-github-user/dromic/blob/main/LICENSE)

Pure-Rust, multi-ISA SIMD (`AVX-512`, `AVX2+FMA`, `AArch64 NEON`, `Scalar`) and optional fork-safe Rayon geodesy core for WGS84 and arbitrary ellipsoids (`|f| <= 0.01`, oblate, spherical, and prolate).

- **Nanometer accuracy**: Karney (2013) order-6 geodesics (`<= 15 nanometers` max error globally, including poles, equator, short legs, and near-antipodal `Astroid` conjugate points) and Karney (2024) order-6 rhumb lines (`<= 25 nanometers`).
- **Multi-ISA SIMD + `0-ULP` determinism**: Runtime-dispatched `SimdF64` engine (`AVX-512` 8-lane, `AVX2+FMA` 4-lane, `NEON` 2-lane, `Scalar` 1-lane) with bounded-domain Remez transcendental math (`<= 0.59 ULP`), `0-ULP` cross-ISA bit-identity (`scalar == neon == avx2 == avx512`), and `0-ULP` `1T == MT` determinism via lane-aligned tiling.
- **Safe Rust & `#![no_std]` compatible**: Crate-wide `#![deny(unsafe_code)]` with `unsafe` quarantined strictly to minimal `std::arch` intrinsic wrappers in `simd::arch` and target-feature dispatch in `simd`. Works in embedded `#![no_std]` targets via `default-features = false, features = ["libm"]`.
- **Zero C/C++ dependencies**: No `PROJ`, `GEOS`, or `GeographicLib` native libraries required.

## Feature Flags

| Feature | Default | Description |
| --- | :---: | --- |
| `alloc` | No | Enables heap-allocated helpers (`Vec`/`BinaryHeap` spatial queries, `geodesic_intermediate`, `geodesic_rhumb_intersections_within_scalar`, `nearest_path`, and matrix/table queries) in `#![no_std]` environments. |
| `std` | Yes | Standard library math, `alloc`, runtime CPU feature detection (`DROMIC_SIMD`), and spatial/table helpers. |
| `rayon` | Yes | Fork-safe multi-core Rayon parallelism via [`ExecOpts`](https://docs.rs/dromic-core/latest/dromic_core/pool/struct.ExecOpts) (never initializes Rayon when `threads == Some(1)` or `!parallel`). Implies `std`. |
| `libm` | No | Pure-Rust `libm` elementary math backend for `#![no_std]` targets. |

### `Cargo.toml` (`std` + `rayon`)

```toml
[dependencies]
dromic-core = "0.8"
```

### `Cargo.toml` (`#![no_std]` + `libm`)

```toml
[dependencies]
dromic-core = { version = "0.8", default-features = false, features = ["libm"] }
```

## Quick Start

### WGS84 Geodesic Inverse & Direct

```rust
use dromic_core::geodesic::scalar::{geodesic_direct_scalar, geodesic_inverse_scalar};

// Norfolk, VA -> Portsmouth, UK (latitude first, degrees, meters)
let (azi1, azi2, s12) = geodesic_inverse_scalar(36.85, -76.29, 50.80, -1.09);
assert!((s12 - 5_970_583.542).abs() < 1e-3);
assert!((0.0..360.0).contains(&azi1) && (0.0..360.0).contains(&azi2));

// Exact round-trip back to Portsmouth
let (lat2, lon2, _) = geodesic_direct_scalar(36.85, -76.29, azi1, s12);
assert!((lat2 - 50.80).abs() < 1e-11);
assert!((lon2 - (-1.09)).abs() < 1e-11);
```

### Multi-ISA SIMD Batch with Fork-Safe `ExecOpts`

```rust
use dromic_core::geodesic::batch::geodesic_inverse_batch_f64;
use dromic_core::pool::ExecOpts;
use dromic_core::simd::active_isa;

let lat1 = [36.85, 37.7749, -33.8688, 51.5074, 35.6762, 40.7128, -22.9068, 1.3521];
let lon1 = [-76.29, -122.4194, 151.2093, -0.1278, 139.6503, -74.0060, -43.1729, 103.8198];
let lat2 = [50.80, 40.7128, 35.6762, 48.8566, 37.5665, 51.5074, 38.7223, -33.8688];
let lon2 = [-1.09, -74.0060, 139.6503, 2.3522, 126.9780, -0.1278, -9.1393, 151.2093];

let mut azi1 = [0.0; 8];
let mut azi2 = [0.0; 8];
let mut s12 = [0.0; 8];

// Use ExecOpts::SERIAL for guaranteed single-threaded execution, or ExecOpts::default() for Rayon
geodesic_inverse_batch_f64(
    &lat1,
    &lon1,
    &lat2,
    &lon2,
    &mut azi1,
    &mut azi2,
    &mut s12,
    ExecOpts::SERIAL,
);
println!("Active ISA: {}, first leg: {:.3} m", active_isa().as_str(), s12[0]);
```

### Custom Ellipsoids, Rhumb Lines, Polygons & Geometry

```rust
use dromic_core::ellipsoid::EllipsoidParams;
use dromic_core::geodesic::polygon::geodesic_polygon_area_perimeter;
use dromic_core::geodesic::scalar::{GeodesicEllipsoid, geodesic_distance_ellipsoid_scalar};
use dromic_core::geometry::{
    geodesic_cross_track_scalar, geodesic_intersect_scalar, geodesic_rhumb_intersect_scalar,
};
use dromic_core::rhumb::polygon::rhumb_polygon_area_perimeter;
use dromic_core::rhumb::scalar::rhumb_inverse_ellipsoid_scalar;

// Custom planetary ellipsoid (Mars IAU 2000)
let mars_geod = GeodesicEllipsoid::new(3_396_190.0, 1.0 / 169.894_447_223_611_8).unwrap();
let mars_dist = geodesic_distance_ellipsoid_scalar(0.0, 0.0, 10.0, 10.0, &mars_geod);
assert!(mars_dist > 800_000.0);

let sphere = EllipsoidParams::new(6_371_000.0, 0.0).unwrap();
let (r_azi, r_s12) = rhumb_inverse_ellipsoid_scalar(10.0, 20.0, 30.0, 40.0, &sphere);
assert!(r_azi > 0.0 && r_s12 > 0.0);

// WGS84 geodesic & rhumb polygon area + perimeter (counter-clockwise positive)
let (g_area, g_perim) =
    geodesic_polygon_area_perimeter(&[0.0, 0.0, 1.0, 1.0], &[0.0, 1.0, 1.0, 0.0], false);
let (r_area, r_perim) =
    rhumb_polygon_area_perimeter(&[0.0, 0.0, 1.0, 1.0], &[0.0, 1.0, 1.0, 0.0], false);
assert!((g_area - 12_308_778_361.47).abs() < 1.0 && g_perim > 440_000.0);
assert!((r_area - g_area).abs() < 1e6 && r_perim > 440_000.0);

// Geodesic-geodesic & loxodrome-orthodrome intersections + cross-track distance
let (ix_lat, ix_lon, _, _) = geodesic_intersect_scalar(0.0, 0.0, 45.0, 0.0, 2.0, 315.0);
let (gr_lat, gr_lon, _, _) = geodesic_rhumb_intersect_scalar(0.0, 0.0, 45.0, 0.0, 2.0, 315.0);
let (xtd_m, atd_m) = geodesic_cross_track_scalar(0.0, 0.0, 0.0, 10.0, 1.0, 5.0, false);
assert!(ix_lat > 0.0 && (ix_lon - 1.0).abs() < 1e-6);
assert!(gr_lat > 0.0 && (gr_lon - 1.0).abs() < 1e-3);
assert!(xtd_m < 0.0 && atd_m > 500_000.0);
```

## Module Overview

- `geodesic`: Karney (2013) order-6 scalar & SIMD batch solvers (`scalar`, `simd`, `batch`), precomputed `GeodLineState` (`line`), pairwise `cdist`/`pdist` (`matrix`), compensated polygon area (`polygon`), and rational series tables (`constants`).
- `rhumb`: Karney (2024a/b) order-6 loxodrome scalar & SIMD batch solvers (`scalar`, `batch`), pairwise matrices (`matrix`), and exact compensated rhumb polygon area & perimeter (`polygon`).
- `geometry`: Ellipsoidal geodesic–geodesic line/segment intersections (`intersect`), ellipsoidal loxodrome–orthodrome (rhumb–geodesic) intersections (`rhumb_geodesic`), geodesic & rhumb cross-track / along-track distance (`cross_track`), and Schur-Bow ECEF-prefiltered nearest-point-on-path (`nearest_path`).
- `ellipsoid`, `constants`, `math`: Validated ellipsoid parameter structs (`EllipsoidParams`), WGS84 & auxiliary latitude constants, and degree-exact quadrant/octant trigonometry (`sincosd`, `atan2d`, `ang_diff`, `wrap_lon180`).
- `simd`: Runtime-dispatched multi-ISA `SimdF64` engine (`active_isa`, `dispatch`) and bounded-domain Remez transcendental math (`simd::math`).
- `pool`: Fork-safe `ExecOpts` and lane-aligned Rayon tile scheduling.
- `table` & `nearest_rhumb`: Packed zero-copy vertex/line tables and spatial radius / k-NN queries.

## Conventions

- **Coordinate order**: Latitude first `(lat, lon)` in degrees; distances in meters; areas in square meters.
- **Angles**: Forward azimuths in `[0, 360)`, longitudes in `[-180, 180)`, canonical `+0.0` (never `-0.0`).
- **Invalid inputs**: `|lat| > 90`, `NaN`, or `±Inf` propagate `NaN` cleanly without panicking.

## Attribution & License

Licensed under the [MIT License](https://github.com/that-github-user/dromic/blob/main/LICENSE).

Contains order-6 auxiliary latitude, rhumb line, Karney (2013) geodesic, and geodesic polygon algorithms and rational series tables ported from [GeographicLib](https://github.com/geographiclib/geographiclib) v2.4 (MIT/X11 License, Copyright (c) 2008-2024 Charles F. F. Karney). See [`NOTICE`](https://github.com/that-github-user/dromic/blob/main/rust/crates/dromic-core/NOTICE) for full third-party attribution and academic citations.
