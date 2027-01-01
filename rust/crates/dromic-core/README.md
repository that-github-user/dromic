# `dromic-core`

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/that-github-user/dromic/blob/main/LICENSE)

Pure-Rust, multi-ISA SIMD (`AVX-512`, `AVX2+FMA`, `AArch64 NEON`, `Scalar`) and optional fork-safe Rayon geodesy core for WGS84 and arbitrary ellipsoids (`|f| <= 0.01`, oblate, spherical, and prolate).

- **Nanometer accuracy**: Karney (2013) order-6 geodesics (`<= 15 nanometers` max error globally, including poles, equator, short legs, and near-antipodal `Astroid` conjugate points) and Karney (2024) order-6 rhumb lines (`<= 25 nanometers`). For `0 < f <= 1/290`, WGS84 included, the geodesic between two points comes from one or two geodesics at explicit places, without iteration. Crossings of two WGS84 geodesics and distances from WGS84 geodesics and rhumb lines need no iteration, either, and all crossings of two geodesics within given lengths need no search. Crossings of two rhumb lines come from a closed form in the Mercator plane and two short sums. Most crossings of a geodesic and a rhumb line on ellipsoids like the Earth come from one evaluation in double precision, at a place that single precision finds.
- **Unified `Ellipsoid` facade & typed errors**: High-level [`Ellipsoid`](https://docs.rs/dromic-core/latest/dromic_core/struct.Ellipsoid.html) with all 7 standard presets (`WGS84`, `GRS80`, `NAD83`, `CLARKE1866`, `FAI_SPHERE`, `MARS`, `MOON`), typed [`DromicError`](https://docs.rs/dromic-core/latest/dromic_core/enum.DromicError.html) (`#[non_exhaustive]`, `core::error::Error`), and typed [`RhumbLine`](https://docs.rs/dromic-core/latest/dromic_core/struct.RhumbLine.html) / [`RhumbPointTable`](https://docs.rs/dromic-core/latest/dromic_core/struct.RhumbPointTable.html) wrappers.
- **Multi-ISA SIMD + `0-ULP` determinism**: Runtime-dispatched `SimdF64` engine (`AVX-512` 8-lane, `AVX2+FMA` 4-lane, `NEON` 2-lane, `Scalar` 1-lane) with bounded-domain Remez transcendental math (`<= 0.59 ULP`, or `<= 2.5 ULP` for the shorter versions behind the geodesic between two points), `0-ULP` cross-ISA bit-identity (`scalar == neon == avx2 == avx512`), and `0-ULP` `1T == MT` determinism via lane-aligned tiling.
- **Safe Rust & `#![no_std]` compatible**: Crate-wide `#![deny(unsafe_code)]` with `unsafe` quarantined strictly to minimal `std::arch` intrinsic wrappers in `simd::arch` and target-feature dispatch in `simd`. Works in embedded `#![no_std]` targets via `default-features = false, features = ["libm"]`.
- **Zero C/C++ dependencies**: No `PROJ`, `GEOS`, or `GeographicLib` native libraries required.

## Feature Flags

| Feature | Default | Description |
| --- | :---: | --- |
| `alloc` | No | Enables heap-allocated helpers (`Vec`/`BinaryHeap` spatial queries, `RhumbPointTable`, `geodesic_intermediate`, `geodesic_intersections_within`, `geodesic_rhumb_intersections_within`, `nearest_path`, and matrix/table queries) in `#![no_std]` environments. |
| `std` | Yes | Standard library math, `alloc`, runtime CPU feature detection (`DROMIC_SIMD`), and spatial/table helpers. |
| `rayon` | Yes | Fork-safe multi-core Rayon parallelism via [`ExecOpts`](https://docs.rs/dromic-core/latest/dromic_core/pool/struct.ExecOpts.html) (never initializes Rayon when `threads == Some(1)` or `!parallel`). Implies `std`. |
| `libm` | No | Pure-Rust `libm` elementary math backend for `#![no_std]` targets. |
| `serde` | No | `Serialize`/`Deserialize` support for `DromicError`, `Ellipsoid`, `EllipsoidParams`, `GeodesicEllipsoid`, `GenInverseResult`, `GeodLineState`, `ExecOpts`, `GeodesicHit`, `GeodRhumbHit`, `SegmentIntersections`, `RhumbPoint`, `RhumbLine`, and `RhumbPointTable`. Works in `#![no_std]`. |
| `geo-types` | No | Bidirectional `From`/`Into` conversions for `geo_types::Point`, `Coord`, `LineString`, and hole-aware `Polygon` geodesic/rhumb area helpers (`geo_interop`). Implies `alloc`. |

### `Cargo.toml` (`std` + `rayon`)

```toml
[dependencies]
dromic-core = "1.2"
```

### `Cargo.toml` (`#![no_std]` + `libm` + `serde`)

```toml
[dependencies]
dromic-core = { version = "1.2", default-features = false, features = ["libm", "serde"] }
```

## Quick Start

### Unified `Ellipsoid` Facade (WGS84 & Planetary Presets)

```rust
use dromic_core::{DromicError, Ellipsoid};

// Norfolk, VA -> Portsmouth, UK (latitude first, degrees, meters)
let (azi1, azi2, s12) = Ellipsoid::WGS84.geodesic_inverse(36.85, -76.29, 50.80, -1.09);
assert!((s12 - 5_970_583.542).abs() < 1e-3);
assert!((0.0..360.0).contains(&azi1) && (0.0..360.0).contains(&azi2));

// Exact round-trip back to Portsmouth
let (lat2, lon2, _) = Ellipsoid::WGS84.geodesic_direct(36.85, -76.29, azi1, s12);
assert!((lat2 - 50.80).abs() < 1e-11);
assert!((lon2 - (-1.09)).abs() < 1e-11);

// Built-in planetary & geodetic presets (WGS84, GRS80, NAD83, CLARKE1866, FAI_SPHERE, MARS, MOON)
let mars_dist = Ellipsoid::MARS.geodesic_distance(0.0, 0.0, 10.0, 10.0);
assert!(mars_dist > 800_000.0);

// Typed error handling for invalid parameters
assert!(matches!(
    Ellipsoid::new(6_378_137.0, 0.05),
    Err(DromicError::InvalidFlattening { .. })
));
```

### Multi-ISA SIMD Batch with Fork-Safe `ExecOpts`

```rust
use dromic_core::Ellipsoid;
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
Ellipsoid::WGS84.geodesic_inverse_batch(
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

### Polygons, Rhumb Lines & Intersections

```rust
use dromic_core::geometry::{geodesic_cross_track_scalar, geodesic_intersect_scalar};
use dromic_core::{Ellipsoid, RhumbLine};

// WGS84 geodesic & rhumb polygon area + perimeter (counter-clockwise positive)
let (g_area, g_perim) =
    Ellipsoid::WGS84.geodesic_polygon_area_perimeter(&[0.0, 0.0, 1.0, 1.0], &[0.0, 1.0, 1.0, 0.0], false);
let (r_area, r_perim) =
    Ellipsoid::WGS84.rhumb_polygon_area_perimeter(&[0.0, 0.0, 1.0, 1.0], &[0.0, 1.0, 1.0, 0.0], false);
assert!((g_area - 12_308_778_361.47).abs() < 1.0 && g_perim > 440_000.0);
assert!((r_area - g_area).abs() < 1e6 && r_perim > 440_000.0);

// Typed RhumbLine wrapper
let (line, dist) = RhumbLine::from_inverse(36.85, -76.29, 50.80, -1.09);
let (end_lat, end_lon) = line.position(dist);
assert!((end_lat - 50.80).abs() < 1e-11 && (end_lon - (-1.09)).abs() < 1e-11);

// Geodesic-geodesic & loxodrome-orthodrome intersections + cross-track distance
let (ix_lat, ix_lon, _, _) = geodesic_intersect_scalar(0.0, 0.0, 45.0, 0.0, 2.0, 315.0);
let hits = Ellipsoid::WGS84.geodesic_rhumb_segment_intersections(
    0.0, 0.0, 20.0, 20.0, 20.0, 0.0, 0.0, 20.0,
);
let (xtd_m, atd_m) = geodesic_cross_track_scalar(0.0, 0.0, 0.0, 10.0, 1.0, 5.0, false);
assert!(ix_lat > 0.0 && (ix_lon - 1.0).abs() < 1e-6);
assert_eq!(hits.len(), 1);
assert!(hits[0].lat > 0.0);
assert!(xtd_m < 0.0 && atd_m > 500_000.0);
```

## Runnable Examples

```sh
cargo run -p dromic-core --example scalar_geodesy
cargo run -p dromic-core --example batch_simd
cargo run -p dromic-core --example loxodrome_orthodrome
cargo run -p dromic-core --example custom_ellipsoid
```

## Module Overview

- `ellipsoid`: Unified [`Ellipsoid`](https://docs.rs/dromic-core/latest/dromic_core/struct.Ellipsoid.html) facade, 7 standard presets (`WGS84`, `GRS80`, `NAD83`, `CLARKE1866`, `FAI_SPHERE`, `MARS`, `MOON`), and packed 29-`f64` `EllipsoidParams`.
- `error`: Typed `#![no_std]` [`DromicError`](https://docs.rs/dromic-core/latest/dromic_core/enum.DromicError.html) enum and `Result<T>` alias.
- `geodesic`: Karney (2013) order-6 scalar & SIMD batch solvers (`scalar`, `simd`, `batch`), the geodesic between two points without iteration on Earth-like ellipsoids, with the slopes of its length and azimuths for gradients, the slopes of the direct problem (`direct_slopes`), precomputed `GeodLineState` (`line`), pairwise `cdist`/`pdist` (`matrix`), compensated polygon area (`polygon`), and rational series tables (`constants`).
- `rhumb`: Karney (2024a/b) order-6 loxodrome scalar & SIMD batch solvers (`scalar`, `batch`), slopes of azimuths, lengths, and end points for gradients (`slopes`), pairwise matrices (`matrix`), and exact compensated rhumb polygon area & perimeter (`polygon`).
- `rhumb_types` & `table` & `nearest_rhumb`: Typed `RhumbPoint`, `RhumbLine`, and `RhumbPointTable` wrappers, packed zero-copy vertex/line tables, and spatial radius / k-NN queries.
- `geometry`: Geodesic–geodesic line/segment intersections from two samples (`intersect`) and search-free enumeration of all crossings within length bounds (`geodesic_crossings` / `geodesic_intersections_within_*`), ellipsoidal loxodrome–orthodrome (rhumb–geodesic) intersections (`rhumb_geodesic`, `SegmentIntersections`) and the slopes of these crossings for gradients (`crossing_slopes`), geodesic & rhumb cross-track / along-track distance from fixed samples (`cross_track`), and Schur-Bow ECEF-prefiltered nearest-point-on-path (`nearest_path`).
- `geo_interop` *(feature `geo-types`)*: `LatLon`, `From`/`Into` conversions for `geo_types::{Point, Coord, LineString, MultiPoint}`, and hole-aware `Polygon` area/perimeter helpers.
- `constants`, `math`, `simd`, `pool`: WGS84 & auxiliary latitude constants, degree-exact quadrant/octant trigonometry, runtime-dispatched multi-ISA `SimdF64` engine, and fork-safe `ExecOpts`.

## Conventions

- **Coordinate order**: Latitude first `(lat, lon)` in degrees; distances in meters; areas in square meters. (When using `feature = "geo-types"`, `geo_types` `(x = lon, y = lat)` coordinates are converted automatically.)
- **Angles**: Forward azimuths in `[0, 360)`, longitudes in `[-180, 180)`, canonical `+0.0` (never `-0.0`).
- **Invalid inputs**: `|lat| > 90`, `NaN`, or `±Inf` propagate `NaN` cleanly without panicking.

## Attribution & License

Licensed under the [MIT License](https://github.com/that-github-user/dromic/blob/main/LICENSE).

Contains order-6 auxiliary latitude, rhumb line, Karney (2013) geodesic, and geodesic polygon algorithms and rational series tables ported from [GeographicLib](https://github.com/geographiclib/geographiclib) v2.4 (MIT/X11 License, Copyright (c) 2008-2024 Charles F. F. Karney). See [`NOTICE`](https://github.com/that-github-user/dromic/blob/main/rust/crates/dromic-core/NOTICE) for full third-party attribution and academic citations.
