<h1 align="center">dromic</h1>

<p align="center">
  <strong>Nanometer-accurate, vectorized WGS84 &amp; custom-ellipsoid rhumb line (loxodrome) and geodesic (orthodrome) calculations for Python</strong>
</p>

<p align="center">
  <a href="https://github.com/that-github-user/dromic/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/that-github-user/dromic/ci.yml?branch=main&style=for-the-badge&label=CI" alt="CI"></a>
  <a href="https://github.com/that-github-user/dromic/actions/workflows/rust-ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/that-github-user/dromic/rust-ci.yml?branch=main&style=for-the-badge&label=Rust%20CI" alt="Rust CI"></a>
  <a href="https://pypi.org/project/dromic/"><img src="https://img.shields.io/pypi/v/dromic?style=for-the-badge&label=PyPI" alt="PyPI"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%2B-3776ab?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="https://github.com/that-github-user/dromic/blob/main/LICENSE"><img src="https://img.shields.io/github/license/that-github-user/dromic?style=for-the-badge&label=License" alt="License"></a>
  <a href="https://github.com/that-github-user/dromic/releases"><img src="https://img.shields.io/github/v/release/that-github-user/dromic?style=for-the-badge&include_prereleases&label=version" alt="Version"></a>
</p>

`dromic` solves exact ellipsoidal **rhumb line** (loxodrome) and **geodesic** (orthodrome) inverse, direct, distance, azimuth, interpolation, polyline, polygon, pairwise matrix (`cdist`/`pdist`), indexed graph, line/segment intersection, and signed cross-track problems in Python — from `101 ns` single-point (`N = 1`) inner loops up to **`937 million pairs/second`** (`N = 10^7`), plus GPU/autodiff execution via the Python Array API.

Spherical approximations like Haversine err by **`12.1 km` median / `37.9 km` max** globally (and up to **`555 m`** even on `0.1–100 km` legs). `dromic` cuts that error by **`> 10^12x`** (down to `<= 25 nanometers` on WGS84) while running **faster than vectorized NumPy Haversine** — even in pure NumPy (`threads=8`), **`3.6x` faster on a single core** with optional Rust SIMD, and up to **`46x` faster** multi-core.

## Why `dromic`?

| Feature | `dromic` | `pyproj.Geod` (C) | `PyGeodesy` | `geopy` / `geographiclib` | Haversine (NumPy) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Max global WGS84 error** | **`<= 25 nanometers`** | **`<= 15 nanometers`** | `<= 0.16 mm` (near pole) | `<= 15 nanometers` | **`37,869 m` (37.9 km)** |
| **Latitude-first `(lat, lon)` API** | Yes | No (`lon, lat`) | Yes | Yes | Custom |
| **Ellipsoidal geodesics (`WGS84` + `Ellipsoid`)** | Yes (`1T` / `threads=` C) | Yes (`1T` C) | Yes (scalar Py) | Yes (scalar Py) | No (sphere) |
| **Ellipsoidal rhumb lines (loxodromes)** | Yes (NumPy / Rust / Numba / Array API) | No | Yes (scalar Py) | No | No |
| **Matrices (`*_cdist`/`*_pdist`) & `RhumbPointTable`** | Yes (`within_radius` / `nearest_k`) | No | No | No | Custom |
| **Cross-track (`clamp=True`), nearest-on-path & intersections** | Yes (geodesic & rhumb, vectorized) | No | Partial (scalar) | No | No |
| **Throughput (`10^7` pairs)** | **`21–937 M/s`** (`167 M/s` 4-vCPU Linux) | `1.0–5.4 M/s` (`1T`) | `~0.001 M/s` | `~0.04 M/s` | `16–20 M/s` (`1T`) |
| **GPU/Autodiff Array API & `@njit` device kernels** | Yes (`0` extra deps for Array API) | No | No | No | Custom |

## Choose Your Engine Tier

Core `dromic` is a **100% pure-Python `py3-none-any` wheel** (`~50 KB`, zero compiled extensions of its own, two runtime dependencies `numpy` and lazily-loaded `pyproj`, 3-package CycloneDX 1.5 SBOM). Opt into compiled acceleration only when you want it:

| Install | Package Type | Cold Start | Peak Rhumb Throughput (AMD64 / 4c Linux `x86_64`) | Best For |
| :--- | :--- | ---: | ---: | :--- |
| **`pip install dromic`** | Pure Python `py3-none-any` | `~50 ms` | `21.3 M/s` (`8T` NumPy) / `10.1 M/s` (`1T`) | Air-gapped / strict IA/RMF, minimal deps, GPU/autodiff (JAX/PyTorch/CuPy) |
| **`pip install "dromic[rust]"`** | Companion `dromic-rs` wheel (`AVX-512` / `AVX2+FMA` / `NEON`) | **`1.7 ms`** | **`937 M/s`** (`74 M/s` 1T) / **`167 M/s`** (`68 M/s` 1T) | Maximum CPU speed across `N = 1..10^7`, zero JIT warm-up, free-threaded `3.13t`/`3.14t` |
| **`pip install "dromic[numba]"`** | Pure Python + `numba` (`fastmath=False`) | `~350 ms` warm | `234 M/s` / `33.7 M/s` | Inlining `dromic.numba` directly inside user `@numba.njit` loops (`0 ns` FFI) |

```bash
pip install dromic
pip install "dromic[rust]"    # Optional multi-ISA SIMD + Rayon accelerator (dromic-rs)
pip install "dromic[numba]"   # Optional Numba JIT & @njit device kernels (fastmath=False)
pip install "dromic[verify]"  # Optional oracle validation suite (pytest, hypothesis, pygeodesy)
pip install "dromic[bench]"   # Optional benchmark suite (pytest, pytest-benchmark, pygeodesy)
```

For air-gapped or internal mirror installs using SHA-256 hash-pinned runtime lockfiles:

```bash
# Python 3.12+ (pyproj 3.8+)
pip install --require-hashes -r requirements/lock-runtime.txt
# Python 3.11 (pyproj 3.7.x, numpy 2.4.x)
pip install --require-hashes -r requirements/lock-py311-runtime.txt
pip install --no-deps dromic
```

## Quickstart

### Scalar & Vectorized Rhumb + Geodesic

```python
import numpy as np
import dromic

# Scalar inputs return native Python floats (latitude first, degrees, meters, azimuth in [0, 360))
azi, s12 = dromic.rhumb_inverse(36.85, -76.29, 50.80, -1.09)
lat2, lon2 = dromic.rhumb_direct(36.85, -76.29, azi, s12)

azi1, azi2, g_s12 = dromic.geodesic_inverse(36.85, -76.29, 50.80, -1.09)
g_lat2, g_lon2, g_azi2 = dromic.geodesic_direct(36.85, -76.29, azi1, g_s12)

# Vectorized NumPy broadcasting (threads= scales pure-Python & C without Numba/Rust)
lats1 = np.linspace(-60.0, 60.0, 100_000)
r_dists = dromic.rhumb_distance(lats1, -75.0, lats1 + 1.0, -70.0)
g_dists = dromic.geodesic_distance(lats1, -75.0, lats1 + 1.0, -70.0, threads=4)

# Zero-allocation out= buffers & scoped backend switching ("numpy", "rust", or "numba")
out_azi, out_dist = np.empty_like(lats1), np.empty_like(lats1)
with dromic.backend("numpy"):  # or "rust" (dromic[rust]) / "numba" (dromic[numba])
    dromic.rhumb_inverse(lats1, -75.0, lats1 + 1.0, -70.0, out=(out_azi, out_dist))
```

*(Backends always default to `"numpy"` unless opted in via `dromic.set_backend("rust")`, `with dromic.backend("rust"):`, or `DROMIC_BACKEND=rust`. For minimum `N = 1` scalar latency, call `dromic.rust.rhumb_distance_scalar(...)` directly at `~101 ns`.)*

### Polylines, Interpolation, Polygons, Cross-Track & Intersections

```python
import dromic

# Waypoint interpolation & cumulative path length
r_lats, r_lons = dromic.rhumb_intermediate(36.85, -76.29, 50.80, -1.09, n_points=50)
g_lats, g_lons = dromic.geodesic_intermediate(36.85, -76.29, 50.80, -1.09, n_points=50)
r_total = dromic.rhumb_path_length(r_lats, r_lons)
g_legs = dromic.geodesic_leg_lengths(g_lats, g_lons)

# Signed cross-track / along-track distance (+right / -left of track, meters; clamp=True for segments)
xtd, atd = dromic.geodesic_cross_track(36.85, -76.29, 50.80, -1.09, 45.20, -42.10, clamp=True)
rxtd, ratd = dromic.rhumb_cross_track(0.0, 0.0, 0.0, 10.0, -1.0, 5.0, clamp=True)

# Chord-prefiltered nearest leg on a polyline, line & finite-segment intersections, polygon area
g_leg, g_xtd, g_atd = dromic.geodesic_nearest_on_path([0.0, 0.0, 1.0], [0.0, 2.0, 2.0], 0.5, 1.0)
r_leg, r_xtd, r_atd = dromic.rhumb_nearest_on_path([0.0, 0.0, 1.0], [0.0, 2.0, 2.0], 0.5, 1.0)
ix_lat, ix_lon, s1, s2 = dromic.geodesic_intersect(0.0, 0.0, 45.0, 0.0, 2.0, 315.0)
sx_lat, sx_lon, ss1, ss2 = dromic.geodesic_segment_intersect(
    -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0
)
area_m2, perim_m = dromic.geodesic_polygon_area_perimeter(
    [0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0]
)
```

### Matrices, Indexed Graphs, Spatial Queries & Custom Ellipsoids

```python
import numpy as np
import dromic

# Symmetric pairwise distance matrices (condensed=True halves RAM)
pts = np.array([[36.85, -76.29], [50.80, -1.09], [35.68, 139.69], [-33.86, 151.21]])
r_mat = dromic.rhumb_pdist(pts)  # (4, 4) symmetric matrix
g_cond = dromic.geodesic_pdist(pts, condensed=True)  # upper triangle

# Precomputed primitives & indexed graph table (ECEF chord-prefiltered spatial queries)
line, _ = dromic.RhumbLine.from_inverse(36.85, -76.29, 50.80, -1.09)
wp_lat, wp_lon = line.position(250_000.0)
tbl = dromic.RhumbPointTable(pts[:, 0], pts[:, 1])
edge_dists = tbl.distance_edges([0, 1, 2], [1, 2, 3])
idx_near, d_near = tbl.nearest_k(40.71, -74.01, k=2, metric="rhumb")
idx_rad, d_rad = tbl.within_radius(40.71, -74.01, 500_000.0, metric="geodesic")

# Custom reference ellipsoids & 7 presets (WGS84, GRS80, NAD83, CLARKE1866, FAI_SPHERE, MARS, MOON)
_, s_grs80 = dromic.GRS80.rhumb_inverse(0.0, 0.0, 0.0, 1.0)
_, s_mars = dromic.MARS.rhumb_inverse(0.0, 0.0, 0.0, 1.0)
```

* **Python Array API (`__array_namespace__`, 2023.12):** Pass JAX, PyTorch (CPU/CUDA/MPS), CuPy, Dask, or `array-api-strict` tensors directly to `rhumb_inverse`, `rhumb_direct`, `rhumb_distance`, `rhumb_azimuth`, `rhumb_cdist`, `rhumb_pdist`, `rhumb_leg_lengths`, `rhumb_path_length`, `rhumb_intermediate(n_points=...)`, or `Ellipsoid.rhumb_*` for GPU/TPU/XLA execution and `NaN`-free reverse-mode autodiff with zero extra dependencies.
* **Composable `@njit` & direct Rust callables:** Import `dromic.numba` (`15` exports) to inline WGS84 and custom-ellipsoid kernels directly inside `@numba.njit` loops (`0 ns` FFI), or `dromic.rust` (`16` exports, incl. `cpu_isa()`) for `~101–117 ns` direct `METH_FASTCALL` Python scalar calls.
* **GIS `(lon, lat)` interop note:** `dromic` is strictly **latitude-first `(lat, lon)`**, whereas GeoPandas/Shapely and GeoJSON use `(x=lon, y=lat)`. Swap columns (`coords[:, 1], coords[:, 0]`) when passing GIS arrays; `np.ma.MaskedArray` masks automatically propagate as `NaN`. See [API & Conventions](https://github.com/that-github-user/dromic/blob/main/docs/conventions.md) for GeoPandas, Pandas, Polars, and Xarray recipes.

## Performance vs. External Baselines

![Speedup of dromic rhumb and geodesic engines vs raw compiled C across batch sizes](https://raw.githubusercontent.com/that-github-user/dromic/main/docs/assets/batch_speedup_vs_c.svg?v=0.5.0)

![Linux x86_64 AVX-512 CI throughput and same-formula Karney rhumb speedup vs PyGeodesy](https://raw.githubusercontent.com/that-github-user/dromic/main/docs/assets/rhumb_throughput_comparison.svg?v=0.5.0)

![dromic speedup vs pyproj.Geod C across regimes and exact WGS84 accuracy versus spherical Haversine](https://raw.githubusercontent.com/that-github-user/dromic/main/docs/assets/exact_vs_haversine.svg?v=0.5.0)

**Fair comparison notes** (all ratios measured directly against raw 1T `pyproj.Geod` C GeographicLib, scalar `PyGeodesy.RhumbAux`, and vectorized 1T NumPy Haversine on identical inputs; see [Accuracy & Benchmark Report](https://github.com/that-github-user/dromic/blob/main/docs/accuracy.md) for full tables across AMD64 32-core Windows, Linux `x86_64` 4-vCPU AVX-512, and Linux `aarch64` 4-vCPU NEON):

* **Faster than Haversine with `> 10^12x` less WGS84 error:** Against textbook 1T NumPy spherical Haversine (`49.0 ns/pair` AMD64 / `54.6 ns` Linux `x86_64` / `61.4 ns` Linux `aarch64`, `37.9 km` max WGS84 error):
  * **Zero-Numba pure NumPy (`threads=8`):** **`46.9 ns/pair`** (`21.3 M/s`) — beats Haversine outright with zero compiled extensions.
  * **Optional `dromic[rust]` single-thread (`1T`):** **`13.5 ns/pair`** (`74.0 M/s`, **`3.6x` faster than Haversine on 1 core** on AMD64; **`14.7 ns/pair` = `3.7x`** on Linux AVX-512; **`57.2 ns/pair`** beats Haversine on 1 ARM64 NEON core!).
  * **Optional `dromic[rust]` multi-core (Rayon):** **`1.07 ns/pair` (`937 M/s`, `46x` faster than Haversine, `465x` vs raw C)** on AMD64 `out=`, **`6.0 ns/pair` (`166.9 M/s`, `9.1x` vs Haversine, `161.5x` vs C)** on 4-vCPU Linux `x86_64` AVX-512, and **`15.1 ns/pair` (`66.3 M/s`, `4.1x` vs Haversine, `59.8x` vs C)** on 4-vCPU Linux `aarch64` NEON.
* **Single-point (`N = 1`) & small batches (`N = 10` to `100`):**
  * **Pure Python / C:** `geodesic_inverse_scalar` **`0.87 µs`**, `geodesic_direct_scalar` **`0.54 µs`**, `geodesic_intersect` **`7.30 µs`**, `geodesic_segment_intersect` **`5.85 µs`**, `rhumb_distance_scalar` (`math`) **`1.62 µs`**.
  * **Optional `dromic[rust]` (`1.7 ms` import, zero JIT):** Direct `dromic.rust.rhumb_distance_scalar` **`101 ns`** / `rhumb_inverse_scalar` **`117 ns`** (`6.6x` faster than `pyproj.Geod.inv`, `10,570x` faster than `PyGeodesy`); `N = 10` **`64.3 ns/pair`** (`11.8x` vs C); `N = 100` **`22.4 ns/pair`** (`21.7x` vs C).
* **Matrices, spatial tables, custom ellipsoids & multi-threaded C geodesics:**
  * `rhumb_pdist` (`1k`, condensed, Rust): **`0.89 ns/cell` (`1.13 Gcells/s`)** on AMD64 / **`2.11 ns/cell` (`474 Mcells/s`)** on 4-vCPU Linux AVX-512.
  * `RhumbPointTable(V = 100k)`: `within_radius(100 km)` **`35 µs`** (`28.7k q/s`), `nearest_k(16)` **`67 µs`** (`14.9k q/s`) via SIMD ECEF chord prefiltering.
  * Custom `Ellipsoid` (`1M`, Rust): `GRS80`/`MARS` **`2.34–2.41 ns/pair` (`415–427 M/s`)**, spherical `FAI_SPHERE` **`2.09 ns/pair` (`478 M/s`)**; `geodesic_inverse(threads=8)` **`72.7 ns/pair` (`6.76x` vs 1T C)**, `geodesic_direct(threads=8)` **`31.0 ns/pair` (`5.80x` vs 1T C)**.
* **Same-formula Python baseline (`PyGeodesy.RhumbAux`, `808 pairs/s`):** `dromic` delivers **`689x`** (`N = 1` pure-Python `math`), **`10,570x`** (`N = 1` `dromic.rust`), **`24,110x`** (pure-NumPy `8T`), **`59,260x`** (`1T` Rust AVX2), **`241,600x`** (Numba `32c`), and **`611,700x`** (Rust `32c` allocating / **`~990,000x`** with `out=`).

## Accuracy & Supply-Chain Assurance

* **1,200,000 stratified WGS84 pairs** (global uniform, near-zonal down to `1e-15°`, near-polar up to `90° - 1e-10°`, short-range, antimeridian, trans-oceanic, plus 100 ultra-near-polar 60-digit `Decimal` fixtures and 5,000 Hypothesis property tests):
  * `rhumb_inverse`: p99 `7.45 nanometers` (`10⁻⁹ m`, not nautical miles; reserve `nmi` for nautical miles), max `<= 25 nanometers` across NumPy, Numba, and Rust SIMD (`<= 0.583 ULP` across 1M transcendental sweeps, `0 ULP` bit-identical `scalar == avx2 == avx512 == neon` and `1T == MT`); max azimuth error `2.27e-13 deg`.
  * `rhumb_direct`: p99 `12.38 nanometers`, max `<= 30 nanometers`, near-polar max `1.30 nanometers`; exact `[-180, 180)` longitude wrapping up to `±DBL_MAX`; invalid inputs and pole overshoots return `NaN` without raising.
  * `Ellipsoid(a, f)`: nanometer-exact across oblate, spherical (`f == 0`), and prolate bodies with `|f| <= 0.01`; `geodesic_*` matches `pyproj.Geod(ellps="WGS84")` (`0 ULP` on Linux/Windows, with coincident-point clamping on macOS ARM64); `geodesic_intersect` `<= 8.7 nanometers` residual; provable `0` false pruning on ECEF chord-sagitta prefilters; `0` `NaN` reverse-mode autodiff gradients in Array API.
* **Supply-chain & IA posture:**
  * Core `dromic`: `~50 KB` pure-Python `py3-none-any` wheel, 3-package CycloneDX 1.5 runtime SBOM (`numpy`, `pyproj`, `certifi`), SHA-256 hash-pinned lockfiles, exact symbolic coefficient checks (`scripts/derive_coeffs.py --check`), and PEP 740 / SLSA build provenance.
  * Optional `dromic-rs` (`dromic[rust]`): zero C/C++ dependencies, `#![deny(unsafe_code)]` outside `simd/arch/`, free-threaded Python `3.13t`/`3.14t` safe (`gil_used = false`), `cargo-deny` license/advisory gates, `cargo auditable` binaries, reproducible CycloneDX 1.5 Rust SBOM (`sbom-rust.cdx.json`), 80-digit Remez check (`scripts/derive_simd_coeffs.py --check`), and PEP 740 / SLSA provenance.

## Documentation

* [API & Conventions](https://github.com/that-github-user/dromic/blob/main/docs/conventions.md)
* [Mathematical Derivation & GeographicLib Provenance](https://github.com/that-github-user/dromic/blob/main/docs/derivation.md)
* [Accuracy & Benchmark Report](https://github.com/that-github-user/dromic/blob/main/docs/accuracy.md)
* [Changelog](https://github.com/that-github-user/dromic/blob/main/CHANGELOG.md)

## Licensing & Attribution

Licensed under the [MIT License](https://github.com/that-github-user/dromic/blob/main/LICENSE). Auxiliary latitude series tables and rhumb line formulations are ported from **GeographicLib v2.4** (MIT/X11 License, Copyright Charles F. F. Karney); see [NOTICE](https://github.com/that-github-user/dromic/blob/main/NOTICE) for full attribution and [CITATION.cff](https://github.com/that-github-user/dromic/blob/main/CITATION.cff) for citation metadata.
