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

`dromic` solves exact ellipsoidal **rhumb line** (loxodrome) and **geodesic** (orthodrome) inverse, direct, distance, azimuth, interpolation, polyline, polygon, pairwise matrix (`cdist`/`pdist`), indexed graph, line/segment intersection, and signed cross-track problems in Python — from `92 ns` single-point (`N = 1`) inner loops up to **`152–306 M/s` native Rust SIMD Karney geodesics (`77x` faster than raw C)** and **`952 M/s` rhumb lines**, plus GPU/autodiff execution via the Python Array API.

```python
import numpy as np
import dromic

azi, s12 = dromic.rhumb_inverse(36.85, -76.29, 50.80, -1.09)              # exact WGS84 rhumb (deg, m)
azi1, azi2, g_s12 = dromic.geodesic_inverse(36.85, -76.29, 50.80, -1.09)  # exact WGS84 geodesic (deg, deg, m)
dists = dromic.rhumb_distance(np.linspace(-60.0, 60.0, 100_000), -75.0, 0.0, 0.0)
dromic.get_backend()  # "rust" automatically when dromic[rust] is installed; else "numpy"
```

Spherical approximations like Haversine err by **`12.1 km` median / `37.9 km` max** globally (and up to **`555 m`** even on `0.1–100 km` legs). `dromic` cuts that error by **`> 10^12x`** (down to **`<= 15 nanometers`** — Karney's IEEE 754 `float64` precision floor — for both geodesics and rhumb lines on WGS84) while running **faster than vectorized NumPy Haversine** — **`7.1x` faster** even with exact Karney (2013) WGS84 geodesics (`151 M/s`) and up to **`45x` faster** with rhumb lines (`952 M/s`).

## Why `dromic`?

| Feature | `dromic` | `pyproj.Geod` (C) | `PyGeodesy` | `geopy` / `geographiclib` | Haversine (NumPy) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Max global WGS84 error** | **`<= 15 nanometers`** | **`<= 15 nanometers`** | `<= 0.16 mm` (near pole) | `<= 15 nanometers` | **`37,869 m` (37.9 km)** |
| **Latitude-first `(lat, lon)` API** | Yes | No (`lon, lat`) | Yes | Yes | Custom |
| **Ellipsoidal geodesics (`WGS84` + `Ellipsoid`)** | Yes (Rust SIMD **`77x`** vs C + `pyproj` C) | Yes (`1T` C) | Yes (scalar Py) | Yes (scalar Py) | No (sphere) |
| **Ellipsoidal rhumb lines (loxodromes)** | Yes (NumPy / Rust / Numba / Array API) | No | Yes (scalar Py) | No | No |
| **Matrices (`*_cdist`/`*_pdist`) & `RhumbPointTable`** | Yes (`within_radius` / `nearest_k`) | No | No | No | Custom |
| **Cross-track (`clamp=True`), nearest-on-path & intersections** | Yes (geodesic & rhumb, vectorized) | No | Partial (scalar) | No | No |
| **Throughput (`10^7` pairs)** | **`22–952 M/s`** (`186 M/s` 4-vCPU Linux) | `1.0–5.3 M/s` (`1T`) | `~0.001 M/s` | `~0.04 M/s` | `16–21 M/s` (`1T`) |
| **GPU/Autodiff Array API & `@njit` device kernels** | Yes (`0` extra deps for Array API) | No | No | No | Custom |

## Engine Tiers & What Runs Where

Core `dromic` is a **100% pure-Python `py3-none-any` wheel** (`~210 KB`, zero compiled extensions of its own, two runtime dependencies `numpy` and lazily-loaded `pyproj`, 3-package CycloneDX 1.5 SBOM). Opt into compiled acceleration only when you want it:

| Install | Package Type | Cold Start | Peak Rhumb Throughput (AMD64 / 4c Linux `x86_64`) | Best For |
| :--- | :--- | ---: | ---: | :--- |
| **`pip install dromic`** | Pure Python `py3-none-any` | `~50 ms` | `22.3 M/s` (`8T` NumPy) / `9.9 M/s` (`1T`) | Air-gapped / strict IA/RMF, minimal deps, GPU/autodiff (JAX/PyTorch/CuPy) |
| **`pip install "dromic[rust]"`** | Companion `dromic-rs` wheel (`AVX-512` / `AVX2+FMA` / `NEON`) | **`1.7 ms`** | **`952 M/s`** (`70 M/s` 1T) / **`186 M/s`** (`67 M/s` 1T) | Maximum CPU speed across `N = 1..10^7`, zero JIT warm-up, free-threaded `3.14t` |
| **`pip install "dromic[numba]"`** | Pure Python + `numba` (`fastmath=False`) | `~350 ms` warm | `176 M/s` / `27.5 M/s` | Inlining `dromic.numba` directly inside user `@numba.njit` loops (`0 ns` FFI) |

### Native Kernels vs. `pyproj` C Delegation

In pure-Python mode (`pip install dromic` -> `"numpy"` / `"pyproj"`), `dromic` executes rhumb, Array API, and ECEF spatial prefiltering natively while delegating geodesics to lazily-loaded `pyproj.Geod` (C GeographicLib) with GIL-free `threads=` parallelization. When optional `dromic[rust]` is installed, `dromic` **automatically activates `"rust"` on import** (override anytime via `DROMIC_BACKEND=numpy` or `set_backend("numpy")`), running **every rhumb, Karney (2013) geodesic, polygon, and geometry solver natively in pure Rust SIMD + Rayon with zero `pyproj` import**:

| API Family | Pure Python (`pip install dromic`) | With `dromic[rust]` *(auto-active on import)* | With `dromic[numba]` *(opt-in)* |
| :--- | :--- | :--- | :--- |
| **Rhumb (`rhumb_*`, `Ellipsoid.rhumb_*`, `cdist`/`pdist`, `RhumbLine`, `RhumbPoint`)** | Native NumPy / `math` (`threads=`) + Array API | **Native Rust SIMD + Rayon** (`AVX-512`/`AVX2+FMA`/`NEON`) | Native `@njit` (`prange`) |
| **Geodesics (`geodesic_*`, `Ellipsoid.geodesic_*`, `GeodesicLine`, `cdist`/`pdist`, `polygon_*`)** | Lazily-loaded `pyproj.Geod` C + GIL-free `threads=` | **Native Rust SIMD Karney (2013) + Rayon** *(zero `pyproj` import, `6.3x` 1T / `77x` MT vs C)* | Uses `pyproj.Geod` C |
| **Fused Geometry (`geodesic_[segment_]intersect`, `*_cross_track`, `*_nearest_on_path`)** | Vectorized NumPy + `pyproj` + Schur-Bow prefilter | **Native Rust Rayon solvers** *(`18x`–`57x` vs 8T C/NumPy, zero `pyproj` import)* | NumPy + `pyproj` |
| **`RhumbPointTable` (`*_edges`, `pdist`/`cdist`, `within_radius`, `nearest_k`)** | Native NumPy + ECEF prefilter | **Native Rust SIMD ECEF scan + heap k-NN** *(both `rhumb` & `geodesic` metrics, zero `pyproj`)* | Native `@njit` ECEF prefilter |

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

*(Backend selection: installing `pip install "dromic[rust]"` automatically activates `"rust"` on import for both rhumb and geodesic operations with zero `pyproj` import (`1.7 ms` cold load). Bare `pip install dromic` stays on pure-Python `"numpy"` / `"pyproj"` and never silently loads `numba` or eagerly imports `pyproj`. Override or switch anytime via `dromic.set_backend("numpy" | "numba" | "rust" | "auto")`, `with dromic.backend(...):`, `dromic.set_geodesic_backend(...)`, or `DROMIC_BACKEND=numpy|numba|rust|auto`, and inspect the active backend and SIMD ISA via `dromic.get_backend()` and `dromic.rust.cpu_isa()`.)*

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

*(For minimum `N = 1` scalar latency without backend dispatch overhead, call `dromic.rust.rhumb_distance_scalar(...)` directly at `91.7 ns`.)*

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
* **Composable `@njit` & direct Rust callables:** Import `dromic.numba` (`15` exports) to inline WGS84 and custom-ellipsoid kernels directly inside `@numba.njit` loops (`0 ns` FFI), or `dromic.rust` (`30` exports, incl. `cpu_isa()`, Karney geodesic, and fused geometry scalars) for `~92–408 ns` direct `METH_FASTCALL` Python scalar calls.
* **Zero-dependency GIS `(lon, lat)` interop (`from_lonlat`, `to_lonlat`, `order="lonlat"`):** `dromic` is strictly **latitude-first `(lat, lon)`**, whereas GeoPandas/Shapely and GeoJSON use `(x=lon, y=lat)`. Use `dromic.from_lonlat(geom_or_coords)` / `dromic.to_lonlat(coords)` (supporting `(..., 2)` arrays, `MaskedArray`, Array API tensors, and any `__geo_interface__` `Point`/`MultiPoint`/`LineString`/`Polygon` with zero dependency on `shapely`) or pass `order="lonlat"` directly to `rhumb_cdist`, `rhumb_pdist`, `geodesic_cdist`, and `geodesic_pdist`. See [API & Conventions](https://that-github-user.github.io/dromic/conventions/) for GeoPandas, Pandas, Polars, and Xarray recipes.

## Performance vs. External Baselines

![Speedup of dromic rhumb and geodesic engines vs raw compiled C across batch sizes](https://raw.githubusercontent.com/that-github-user/dromic/main/docs/assets/batch_speedup_vs_c.svg?v=0.6.0)

![Linux x86_64 AVX-512 CI throughput and same-formula Karney rhumb speedup vs PyGeodesy](https://raw.githubusercontent.com/that-github-user/dromic/main/docs/assets/rhumb_throughput_comparison.svg?v=0.6.0)

![dromic speedup vs pyproj.Geod C across regimes and exact WGS84 accuracy versus spherical Haversine](https://raw.githubusercontent.com/that-github-user/dromic/main/docs/assets/exact_vs_haversine.svg?v=0.6.0)

**Fair comparison notes** (measured directly against raw 1T `pyproj.Geod` C GeographicLib, scalar `PyGeodesy.RhumbAux`, and 1T NumPy Haversine on identical inputs; full tables in [Accuracy & Benchmark Report](https://that-github-user.github.io/dromic/accuracy/)):

| Workload | AMD64 32c (`AVX2+FMA`) | Linux `x86_64` 4c (`AVX-512`) | Linux `aarch64` 4c (`NEON`) | Speedup vs. External Baseline |
| :--- | ---: | ---: | ---: | :--- |
| **`rhumb_distance` (`10M` / `1M`, Rust MT)** | **`1.05 ns`** (`952 M/s`, `out=`) | **`5.4 ns`** (`185.9 M/s`) | **`15.2 ns`** (`65.9 M/s`) | **`482x` / `173x` / `59.5x`** vs C · **`45x` / `9.6x` / `4.1x`** vs Haversine |
| **`rhumb_distance` (`10M` / `1M`, Rust 1T)** | **`14.3 ns`** (`69.8 M/s`, `out=`) | **`15.0 ns`** (`66.7 M/s`) | **`57.6 ns`** (`17.4 M/s`) | **`3.3x` / `3.45x` / `1.09x`** faster than 1T Haversine (`47–63 ns`) |
| **`rhumb_distance` (pure NumPy `8T` / `1T`)** | **`44.9 ns`** (`22.3 M/s`, `8T`) | `100.9 ns` (`1T`) | `162.9 ns` (`1T`) | **`1.05x`** vs 1T Haversine at `10M` AMD64 with **zero compiled extensions** |
| **`rhumb_inverse` (`10M`, Rust MT)** | **`2.26 ns`** (`442 M/s`; `1.35 ns` `out=`) | **`7.0 ns`** (`143.5 M/s`) | **`18.9 ns`** (`53.0 M/s`) | **`224x` / `135x` / `47.8x`** vs C · **`546,900x`** (`917,000x` `out=`) vs `PyGeodesy` |
| **`rhumb_direct` (`10M`, Rust MT)** | **`2.53 ns`** (`395 M/s`; `1.63 ns` `out=`) | **`8.4 ns`** (`119.3 M/s`) | **`19.1 ns`** (`52.3 M/s`) | **`74.6x` / `42.1x` / `18.4x`** vs `pyproj.Geod.fwd` C |
| **`rhumb_pdist` (`M = 1k`, condensed, Rust)** | **`0.88 ns/cell`** (`1.14 G/s`) | **`2.14 ns/cell`** (`466 M/s`) | **`5.50 ns/cell`** (`182 M/s`) | Guaranteed `0-ULP` symmetric matrix |
| **`N = 1` scalar (`dromic.rust.rhumb_distance_scalar`)** | **`91.7 ns`** (`10.9 M/s`) | **`166.8 ns`** (`6.0 M/s`) | **`220.8 ns`** (`4.5 M/s`) | **`6.0x`–`7.7x`** vs C `Geod.inv` · **`10,690x`** inv (`115.8 ns`) vs `PyGeodesy` |
| **`N = 10` / `N = 100` (`rhumb_inverse`, Rust)** | **`66.4` / `22.8 ns`** | **`93.5` / `27.0 ns`** | **`134.2` / `79.3 ns`** | **`11.3x` / `21.0x`** (AMD64) · **`12.8x` / `30.4x`** (AVX-512) vs C |
| **`geodesic_inverse` (`10M`, Rust 1T / MT)** | **`80.3` / `6.6 ns`** (`12.5` / `152 M/s`) | **`87.5` / `32.9 ns`** (`11.4` / `30.4 M/s`) | **`288.6` / `73.0 ns`** (`3.5` / `13.7 M/s`) | **`76.8x`** (32c) / **`28.7x`** (4c AVX-512) / **`12.4x`** (4c NEON) vs 1T C |
| **`geodesic_direct` (`10M`, Rust 1T / MT)** | **`33.4` / `3.27 ns`** (`29.9` / `306 M/s`) | **`30.2` / `10.7 ns`** (`33.1` / `93.8 M/s`) | **`109.7` / `27.8 ns`** (`9.1` / `36.0 M/s`) | **`57.7x`** (32c) / **`33.0x`** (4c AVX-512) / **`12.7x`** (4c NEON) vs 1T C |
| **`geodesic_distance` (`1M`, Rust 1T / MT)** | **`72.6` / `6.6 ns`** (`13.8` / `151 M/s`) | **`77.8` / `29.5 ns`** (`12.9` / `33.9 M/s`) | **`259.3` / `68.1 ns`** (`3.9` / `14.7 M/s`) | **`77.3x`** (32c) / **`31.8x`** (4c AVX-512) vs C · **`7.1x`** / **`1.75x`** vs Haversine |
| **`geodesic_pdist` (`1k`, cond) / `cdist` (Rust)** | **`2.97` / `5.37 ns/cell`** (`337` / `186 M/s`) | **`14.79` / `27.45 ns/cell`** (`67.6` / `36.4 M/s`) | **`32.43` / `64.06 ns/cell`** (`30.8` / `15.6 M/s`) | **`13.9x` / `14.5x`** (AMD64) · **`11.6x` / `12.1x`** (AVX-512) vs 8T C |
| **`geodesic_cross_track` / `intersect` (`10k`, Rust)** | **`0.28` / `0.08 µs`** (`3.59` / `12.4 M/s`) | **`2.95` / `0.91 µs`** | **`2.27` / `0.65 µs`** | **`56.8x` / `18.0x`** (AMD64) · **`7.9x`–`11.2x`** (4c Linux) vs 8T C |
| **`geodesic` / `rhumb_nearest_on_path` (`1k x 1k`)** | **`2.59` / `3.51 ms`** (`387` / `285 kq/s`) | **`18.27` / `28.83 ms`** | **`15.46` / `23.54 ms`** | **`39.8x` / `45.6x`** (AMD64) · **`7.1x`–`10.4x`** (4c Linux) vs C/NumPy |
| **`RhumbPointTable(100k)` (`within_radius` / `nearest_k`)** | **`21` / `50 µs`** (`24` / `51 µs` geod) | **`92` / `174 µs`** (`89` / `194 µs` geod) | **`141` / `261 µs`** (`101` / `206 µs` geod) | SIMD ECEF chord prefilter + heap k-NN (zero `pyproj`) |
| **`geodesic_inverse` / `direct` (`1M`, `threads=8` C)** | **`95.1` / `41.0 ns`** | `338.7` / `135.6 ns` | `247.3` / `97.8 ns` | Pure-Python `pyproj` mode (`5.4x` / `4.6x` AMD64 vs 1T C) |

* **Faster than Haversine with `> 10^12x` less WGS84 error:** Beats 1T NumPy spherical Haversine (`47–63 ns/pair`, `37.9 km` max error) on a **single core** across `x86_64` AVX2, `x86_64` AVX-512, and `aarch64` NEON with `dromic[rust]` — even for exact Karney (2013) geodesics multi-core (`7.1x` AMD64, `1.75x` 4-vCPU Linux AVX-512) — and reaches `1.05x` at `10M` even in zero-extension pure NumPy (`threads=8`).
* **Low-latency `N = 1`, zero JIT warm-up & custom ellipsoids:** `dromic_rs` loads in **`1.7 ms`**, delivers `91.7 ns` direct `METH_FASTCALL` scalar rhumb distance (`115.8 ns` inverse, `408.3 ns` / `166.1 ns` native Karney geodesic inverse/direct, `1.53 µs` / `1.07 µs` geodesic line/segment intersections), and runs custom `Ellipsoid` batches (`GRS80`, `MARS`, `FAI_SPHERE`) at **`377–382 Mpairs/s`** rhumb and **`113–311 Mpairs/s`** geodesic.
* **Same-formula Python baseline (`PyGeodesy.RhumbAux`, `808 pairs/s`):** `dromic` delivers **`711x`** (`N = 1` pure-Python `math`), **`10,690x`** (`N = 1` `dromic.rust`), **`23,720x`** (pure-NumPy `8T`), **`56,380x`** (`1T` Rust AVX2), **`218,000x`** (Numba `32c`), and **`546,900x`** (Rust `32c` allocating / **`917,000x`** with `out=`).

## Accuracy & Supply-Chain Assurance

* **1,200,000 stratified WGS84 pairs** (global uniform, near-zonal down to `1e-15°`, near-polar up to `90° - 1e-10°`, short-range, antimeridian, trans-oceanic, plus 100 ultra-near-polar 60-digit `Decimal` fixtures and 5,000 Hypothesis property tests):
  * `rhumb_inverse`: **`<= 14.90 nanometers`** max error verified against 60-digit exact WGS84 `Decimal` math (p99 `7.45 nanometers`; `<= 25 nanometers` 1.2M-pair CI gate including up to `18.63 nanometers` of roundoff in the `float64` Gauss-Legendre quadrature test oracle; `10^-9 m`, not nautical miles — reserve `nmi` for nautical miles). Verified across NumPy, Numba, and Rust SIMD (`<= 0.583 ULP` across 1M transcendental sweeps, `0 ULP` bit-identical `scalar == avx2 == avx512 == neon` and `1T == MT`); max azimuth error `2.27e-13 deg`.
  * `rhumb_direct`: **`<= 12.48 nanometers`** (Rust SIMD) / **`<= 16.78 nanometers`** (NumPy) max true surface error against 60-digit exact WGS84 (p99 `12.38 nanometers`; `<= 30 nanometers` 1.2M-pair CI gate including `float64` quadrature oracle input roundoff), near-polar max `0.00–1.30 nanometers`; exact `[-180, 180)` longitude wrapping up to `±DBL_MAX`; invalid inputs and pole overshoots return `NaN` without raising.
  * `Ellipsoid(a, f)`: nanometer-exact across oblate, spherical (`f == 0`), and prolate bodies with `|f| <= 0.01`; `geodesic_*` matches `pyproj.Geod(ellps="WGS84")` (`0 ULP` in `pyproj` mode; `<= 15 nanometers` max across 1.2M stratified pairs in native Rust SIMD Karney mode with `0 ULP` `1T == MT` and cross-ISA determinism); `geodesic_intersect` `<= 8.7 nanometers` residual; provable `0` false pruning on ECEF chord-sagitta prefilters; `0` `NaN` reverse-mode autodiff gradients in Array API.
* **Supply-chain & IA posture:**
  * Core `dromic`: `~210 KB` (`209.7 kB`) pure-Python `py3-none-any` wheel, 3-package CycloneDX 1.5 runtime SBOM (`numpy`, `pyproj`, `certifi`), SHA-256 hash-pinned lockfiles, exact symbolic coefficient checks (`scripts/derive_coeffs.py --check`), and PEP 740 / SLSA build provenance.
  * Optional `dromic-rs` (`dromic[rust]`): zero C/C++ dependencies, `#![deny(unsafe_code)]` outside `simd/arch/`, free-threaded Python `3.14t` safe (`gil_used = false`), `cargo-deny` license/advisory gates, `cargo auditable` binaries, reproducible CycloneDX 1.5 Rust SBOM (`sbom-rust.cdx.json`), 80-digit Remez check (`scripts/derive_simd_coeffs.py --check`), and PEP 740 / SLSA provenance.

## Documentation

* [Hosted Documentation Site](https://that-github-user.github.io/dromic/) · [Searchable API Reference](https://that-github-user.github.io/dromic/api/)
* [API & Conventions](https://that-github-user.github.io/dromic/conventions/)
* [Mathematical Derivation & GeographicLib Provenance](https://that-github-user.github.io/dromic/derivation/)
* [Accuracy & Benchmark Report](https://that-github-user.github.io/dromic/accuracy/)
* [Changelog](https://that-github-user.github.io/dromic/changelog/)

## Licensing & Attribution

Licensed under the [MIT License](https://github.com/that-github-user/dromic/blob/main/LICENSE). Auxiliary-latitude series tables, rhumb-line formulations, and native Rust Karney (2013) geodesic and polygon-area algorithms are ported from **GeographicLib v2.4** (MIT/X11 License, Copyright Charles F. F. Karney); see [NOTICE](https://github.com/that-github-user/dromic/blob/main/NOTICE) for full attribution and [CITATION.cff](https://github.com/that-github-user/dromic/blob/main/CITATION.cff) for citation metadata.
