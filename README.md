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

`dromic` solves exact ellipsoidal **rhumb line** (loxodrome) and **geodesic** (orthodrome) inverse, direct, distance, azimuth, interpolation, polyline, polygon, pairwise matrix (`cdist`/`pdist`), indexed graph, line/segment intersection, and signed cross-track problems in Python — from `92 ns` single-point (`N = 1`) inner loops up to **`152–306 M/s` native Rust SIMD Karney geodesics (`77x` faster than raw C)** and **`937 M/s` rhumb lines**, plus GPU/autodiff execution via the Python Array API.

```python
import numpy as np
import dromic

azi, s12 = dromic.rhumb_inverse(36.85, -76.29, 50.80, -1.09)              # exact WGS84 rhumb (deg, m)
azi1, azi2, g_s12 = dromic.geodesic_inverse(36.85, -76.29, 50.80, -1.09)  # exact WGS84 geodesic (deg, deg, m)
dists = dromic.rhumb_distance(np.linspace(-60.0, 60.0, 100_000), -75.0, 0.0, 0.0)
dromic.get_backend()  # "numpy" by default; opt into "rust", "numba", or "auto" via dromic.set_backend(...)
```

Spherical approximations like Haversine err by **`12.1 km` median / `37.9 km` max** globally (and up to **`555 m`** even on `0.1–100 km` legs). `dromic` cuts that error by **`> 10^12x`** (down to `<= 15 nanometers` geodesics and `<= 25 nanometers` rhumb on WGS84) while running **faster than vectorized NumPy Haversine** — **`7.1x` faster** even with exact Karney (2013) WGS84 geodesics (`151 M/s`) and up to **`44x` faster** with rhumb lines (`937 M/s`).

## Why `dromic`?

| Feature | `dromic` | `pyproj.Geod` (C) | `PyGeodesy` | `geopy` / `geographiclib` | Haversine (NumPy) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Max global WGS84 error** | **`<= 25 nanometers`** | **`<= 15 nanometers`** | `<= 0.16 mm` (near pole) | `<= 15 nanometers` | **`37,869 m` (37.9 km)** |
| **Latitude-first `(lat, lon)` API** | Yes | No (`lon, lat`) | Yes | Yes | Custom |
| **Ellipsoidal geodesics (`WGS84` + `Ellipsoid`)** | Yes (Rust SIMD **`77x`** vs C + `pyproj` C) | Yes (`1T` C) | Yes (scalar Py) | Yes (scalar Py) | No (sphere) |
| **Ellipsoidal rhumb lines (loxodromes)** | Yes (NumPy / Rust / Numba / Array API) | No | Yes (scalar Py) | No | No |
| **Matrices (`*_cdist`/`*_pdist`) & `RhumbPointTable`** | Yes (`within_radius` / `nearest_k`) | No | No | No | Custom |
| **Cross-track (`clamp=True`), nearest-on-path & intersections** | Yes (geodesic & rhumb, vectorized) | No | Partial (scalar) | No | No |
| **Throughput (`10^7` pairs)** | **`21–937 M/s`** (`167 M/s` 4-vCPU Linux) | `1.0–5.4 M/s` (`1T`) | `~0.001 M/s` | `~0.04 M/s` | `16–20 M/s` (`1T`) |
| **GPU/Autodiff Array API & `@njit` device kernels** | Yes (`0` extra deps for Array API) | No | No | No | Custom |

## Engine Tiers & What Runs Where

Core `dromic` is a **100% pure-Python `py3-none-any` wheel** (`~210 KB`, zero compiled extensions of its own, two runtime dependencies `numpy` and lazily-loaded `pyproj`, 3-package CycloneDX 1.5 SBOM). Opt into compiled acceleration only when you want it:

| Install | Package Type | Cold Start | Peak Rhumb Throughput (AMD64 / 4c Linux `x86_64`) | Best For |
| :--- | :--- | ---: | ---: | :--- |
| **`pip install dromic`** | Pure Python `py3-none-any` | `~50 ms` | `21.3 M/s` (`8T` NumPy) / `10.1 M/s` (`1T`) | Air-gapped / strict IA/RMF, minimal deps, GPU/autodiff (JAX/PyTorch/CuPy) |
| **`pip install "dromic[rust]"`** | Companion `dromic-rs` wheel (`AVX-512` / `AVX2+FMA` / `NEON`) | **`1.7 ms`** | **`937 M/s`** (`74 M/s` 1T) / **`167 M/s`** (`68 M/s` 1T) | Maximum CPU speed across `N = 1..10^7`, zero JIT warm-up, free-threaded `3.14t` |
| **`pip install "dromic[numba]"`** | Pure Python + `numba` (`fastmath=False`) | `~350 ms` warm | `234 M/s` / `33.7 M/s` | Inlining `dromic.numba` directly inside user `@numba.njit` loops (`0 ns` FFI) |

### Native Kernels vs. `pyproj` C Delegation

In default pure-Python mode (`"numpy"` / `"pyproj"`), `dromic` executes rhumb, Array API, and ECEF spatial prefiltering natively while delegating geodesics to lazily-loaded `pyproj.Geod` (C GeographicLib) with GIL-free `threads=` parallelization. When optional `dromic[rust]` is active (`set_backend("rust")` / `DROMIC_BACKEND=rust`), **every rhumb, Karney (2013) geodesic, polygon, and geometry solver runs natively in pure Rust SIMD + Rayon with zero `pyproj` import**:

| API Family | Default (`"numpy"` / `"pyproj"`) | With `dromic[rust]` (`set_backend("rust")`) | With `dromic[numba]` |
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

*(Note: installing `dromic[rust]` or `dromic[numba]` never alters the default backend silently — `dromic.get_backend()` always starts on `"numpy"` and `dromic.get_geodesic_backend()` starts on `"pyproj"`. Activate explicitly via `dromic.set_backend("rust")` / `dromic.set_backend("auto")` (resolves Rust -> Numba -> NumPy), `with dromic.backend(...):`, `dromic.set_geodesic_backend("rust")`, or `DROMIC_BACKEND=rust|auto`, and inspect the active SIMD ISA via `dromic.rust.cpu_isa()`.)*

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

*(For minimum `N = 1` scalar latency without backend dispatch overhead, call `dromic.rust.rhumb_distance_scalar(...)` directly at `~101 ns`.)*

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
* **Zero-dependency GIS `(lon, lat)` interop (`from_lonlat`, `to_lonlat`, `order="lonlat"`):** `dromic` is strictly **latitude-first `(lat, lon)`**, whereas GeoPandas/Shapely and GeoJSON use `(x=lon, y=lat)`. Use `dromic.from_lonlat(geom_or_coords)` / `dromic.to_lonlat(coords)` (supporting `(..., 2)` arrays, `MaskedArray`, Array API tensors, and any `__geo_interface__` `Point`/`MultiPoint`/`LineString`/`Polygon` with zero dependency on `shapely`) or pass `order="lonlat"` directly to `rhumb_cdist`, `rhumb_pdist`, `geodesic_cdist`, and `geodesic_pdist`. See [API & Conventions](https://github.com/that-github-user/dromic/blob/main/docs/conventions.md) for GeoPandas, Pandas, Polars, and Xarray recipes.

## Performance vs. External Baselines

![Speedup of dromic rhumb and geodesic engines vs raw compiled C across batch sizes](https://raw.githubusercontent.com/that-github-user/dromic/main/docs/assets/batch_speedup_vs_c.svg?v=0.6.0)

![Linux x86_64 AVX-512 CI throughput and same-formula Karney rhumb speedup vs PyGeodesy](https://raw.githubusercontent.com/that-github-user/dromic/main/docs/assets/rhumb_throughput_comparison.svg?v=0.6.0)

![dromic speedup vs pyproj.Geod C across regimes and exact WGS84 accuracy versus spherical Haversine](https://raw.githubusercontent.com/that-github-user/dromic/main/docs/assets/exact_vs_haversine.svg?v=0.6.0)

**Fair comparison notes** (measured directly against raw 1T `pyproj.Geod` C GeographicLib, scalar `PyGeodesy.RhumbAux`, and 1T NumPy Haversine on identical inputs; full tables in [Accuracy & Benchmark Report](https://github.com/that-github-user/dromic/blob/main/docs/accuracy.md)):

| Workload | AMD64 32c (`AVX2+FMA`) | Linux `x86_64` 4c (`AVX-512`) | Linux `aarch64` 4c (`NEON`) | Speedup vs. External Baseline |
| :--- | ---: | ---: | ---: | :--- |
| **`rhumb_distance` (`10M` / `1M`, Rust MT)** | **`1.07 ns`** (`937 M/s`, `out=`) | **`6.0 ns`** (`167 M/s`) | **`15.1 ns`** (`66.3 M/s`) | **`465x` / `161.5x` / `59.8x`** vs C · **`46x` / `9.1x` / `4.1x`** vs Haversine |
| **`rhumb_distance` (`1M`, Rust 1T)** | **`13.5 ns`** (`74.0 M/s`, `out=`) | **`14.7 ns`** (`68.0 M/s`) | **`57.2 ns`** (`17.5 M/s`) | **`3.6x` / `3.7x` / `1.07x`** faster than 1T Haversine (`49–61 ns`) |
| **`rhumb_distance` (pure NumPy `8T` / `1T`)** | **`46.9 ns`** (`21.3 M/s`, `8T`) | `104.9 ns` (`1T`) | `155.8 ns` (`1T`) | Beats 1T Haversine on AMD64 with **zero compiled extensions** |
| **`rhumb_inverse` (`10M`, Rust MT)** | **`2.0 ns`** (`494 M/s`; `1.25 ns` `out=`) | **`7.3 ns`** (`137 M/s`) | **`19.0 ns`** (`52.7 M/s`) | **`246x` / `132x` / `47.5x`** vs C · **`611,700x`** vs `PyGeodesy` |
| **`rhumb_direct` (`10M`, Rust MT)** | **`2.1 ns`** (`469 M/s`; `1.53 ns` `out=`) | **`8.8 ns`** (`114 M/s`) | **`19.2 ns`** (`52.0 M/s`) | **`87.2x` / `40.3x` / `18.3x`** vs `pyproj.Geod.fwd` C |
| **`rhumb_pdist` (`M = 1k`, condensed, Rust)** | **`0.89 ns/cell`** (`1.13 G/s`) | **`2.11 ns/cell`** (`474 M/s`) | **`5.48 ns/cell`** (`182 M/s`) | Guaranteed `0-ULP` symmetric matrix |
| **`N = 1` scalar (`dromic.rust.rhumb_distance_scalar`)** | **`101 ns`** (`9.9 M/s`) | **`170 ns`** (`5.9 M/s`) | **`219 ns`** (`4.6 M/s`) | **`6.6x`–`7.9x`** vs C `Geod.inv` · **`10,570x`** vs `PyGeodesy` |
| **`N = 10` / `N = 100` (`rhumb_inverse`, Rust)** | **`64.3` / `22.4 ns`** | **`107.0` / `29.1 ns`** | **`127.7` / `78.8 ns`** | **`11.8x` / `21.7x`** (AMD64) · **`12.0x` / `29.8x`** (AVX-512) vs C |
| **`geodesic_inverse` (`10M`, Rust 1T / 32c)** | **`80.3` / `6.6 ns`** (`12.5` / `152 M/s`) | *(CI on push)* | *(CI on push)* | **`6.31x` (1T) / `76.8x` (32c)** vs raw 1T `pyproj.Geod` C |
| **`geodesic_direct` (`10M`, Rust 1T / 32c)** | **`33.4` / `3.3 ns`** (`29.9` / `306 M/s`) | *(CI on push)* | *(CI on push)* | **`5.65x` (1T) / `57.7x` (32c)** vs raw 1T `pyproj.Geod` C |
| **`geodesic_distance` (`1M`, Rust 1T / 32c)** | **`72.6` / `6.6 ns`** (`13.8` / `151 M/s`) | *(CI on push)* | *(CI on push)* | **`77.3x`** vs C · **`7.1x`** faster than 1T Haversine |
| **`geodesic_pdist` (`1k`, cond) / `cdist` (Rust)** | **`2.97` / `5.37 ns/cell`** (`337` / `186 M/s`) | — | — | **`13.9x` / `14.5x`** vs 8T C pool (`0-ULP` symmetry) |
| **`geodesic_cross_track` / `intersect` (`10k`, Rust)** | **`0.28` / `0.08 µs`** (`3.59` / `12.4 M/s`) | — | — | **`56.6x` / `18.3x`** vs 8T C pool (`23.2x` segment intersect) |
| **`geodesic` / `rhumb_nearest_on_path` (`1k x 1k`)** | **`2.59` / `3.51 ms`** (`387` / `285 kq/s`) | — | — | **`39.8x` / `45.6x`** vs chord-prefiltered C/NumPy |
| **`RhumbPointTable(100k)` (`within_radius` / `nearest_k`)** | **`21` / `50 µs`** (`24` / `51 µs` geod) | **`94` / `188 µs`** | **`93` / `184 µs`** | SIMD ECEF chord prefilter + heap k-NN (zero `pyproj`) |
| **`geodesic_inverse` / `direct` (`1M`, `threads=8` C)** | **`95.1` / `41.0 ns`** | `333.8` / `125.6 ns` | `237.3` / `95.7 ns` | Pure-Python default (`5.4x` / `4.6x` AMD64 vs 1T C) |

* **Faster than Haversine with `> 10^12x` less WGS84 error:** Beats 1T NumPy spherical Haversine (`49–61 ns/pair`, `37.9 km` max error) on a **single core** across `x86_64` AVX2, `x86_64` AVX-512, and `aarch64` NEON with `dromic[rust]` — and even in zero-extension pure NumPy (`threads=8`).
* **Low-latency `N = 1`, zero JIT warm-up & custom ellipsoids:** `dromic_rs` loads in **`1.7 ms`**, delivers `101 ns` direct `METH_FASTCALL` scalar rhumb calls (`~0.54–0.87 µs` pure-Python/C geodesics, `5.85–7.30 µs` geodesic intersections), and runs custom `Ellipsoid` batches (`GRS80`, `MARS`, `FAI_SPHERE`) at **`415–478 Mpairs/s`**.
* **Same-formula Python baseline (`PyGeodesy.RhumbAux`, `808 pairs/s`):** `dromic` delivers **`689x`** (`N = 1` pure-Python `math`), **`10,570x`** (`N = 1` `dromic.rust`), **`24,110x`** (pure-NumPy `8T`), **`59,260x`** (`1T` Rust AVX2), **`241,600x`** (Numba `32c`), and **`611,700x`** (Rust `32c` allocating / **`~990,000x`** with `out=`).

## Accuracy & Supply-Chain Assurance

* **1,200,000 stratified WGS84 pairs** (global uniform, near-zonal down to `1e-15°`, near-polar up to `90° - 1e-10°`, short-range, antimeridian, trans-oceanic, plus 100 ultra-near-polar 60-digit `Decimal` fixtures and 5,000 Hypothesis property tests):
  * `rhumb_inverse`: p99 `7.45 nanometers` (`10⁻⁹ m`, not nautical miles; reserve `nmi` for nautical miles), max `<= 25 nanometers` across NumPy, Numba, and Rust SIMD (`<= 0.583 ULP` across 1M transcendental sweeps, `0 ULP` bit-identical `scalar == avx2 == avx512 == neon` and `1T == MT`); max azimuth error `2.27e-13 deg`.
  * `rhumb_direct`: p99 `12.38 nanometers`, max `<= 30 nanometers`, near-polar max `1.30 nanometers`; exact `[-180, 180)` longitude wrapping up to `±DBL_MAX`; invalid inputs and pole overshoots return `NaN` without raising.
  * `Ellipsoid(a, f)`: nanometer-exact across oblate, spherical (`f == 0`), and prolate bodies with `|f| <= 0.01`; `geodesic_*` matches `pyproj.Geod(ellps="WGS84")` (`0 ULP` in default `pyproj` mode; `<= 15 nanometers` max across 1.2M stratified pairs in native Rust SIMD Karney mode with `0 ULP` `1T == MT` and cross-ISA determinism); `geodesic_intersect` `<= 8.7 nanometers` residual; provable `0` false pruning on ECEF chord-sagitta prefilters; `0` `NaN` reverse-mode autodiff gradients in Array API.
* **Supply-chain & IA posture:**
  * Core `dromic`: `~210 KB` (`209.7 kB`) pure-Python `py3-none-any` wheel, 3-package CycloneDX 1.5 runtime SBOM (`numpy`, `pyproj`, `certifi`), SHA-256 hash-pinned lockfiles, exact symbolic coefficient checks (`scripts/derive_coeffs.py --check`), and PEP 740 / SLSA build provenance.
  * Optional `dromic-rs` (`dromic[rust]`): zero C/C++ dependencies, `#![deny(unsafe_code)]` outside `simd/arch/`, free-threaded Python `3.14t` safe (`gil_used = false`), `cargo-deny` license/advisory gates, `cargo auditable` binaries, reproducible CycloneDX 1.5 Rust SBOM (`sbom-rust.cdx.json`), 80-digit Remez check (`scripts/derive_simd_coeffs.py --check`), and PEP 740 / SLSA provenance.

## Documentation

* [API & Conventions](https://github.com/that-github-user/dromic/blob/main/docs/conventions.md)
* [Mathematical Derivation & GeographicLib Provenance](https://github.com/that-github-user/dromic/blob/main/docs/derivation.md)
* [Accuracy & Benchmark Report](https://github.com/that-github-user/dromic/blob/main/docs/accuracy.md)
* [Changelog](https://github.com/that-github-user/dromic/blob/main/CHANGELOG.md)

## Licensing & Attribution

Licensed under the [MIT License](https://github.com/that-github-user/dromic/blob/main/LICENSE). Auxiliary latitude series tables and rhumb line formulations are ported from **GeographicLib v2.4** (MIT/X11 License, Copyright Charles F. F. Karney); see [NOTICE](https://github.com/that-github-user/dromic/blob/main/NOTICE) for full attribution and [CITATION.cff](https://github.com/that-github-user/dromic/blob/main/CITATION.cff) for citation metadata.
