<h1 align="center">dromic</h1>

<p align="center">
  <strong>Zero-C-dependency, nanometer-accurate WGS84 &amp; custom-ellipsoid rhumb line (loxodrome), Karney geodesic (orthodrome), and spatial geometry engine for Python &amp; Rust</strong>
</p>

<p align="center">
  <a href="https://github.com/that-github-user/dromic/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/that-github-user/dromic/ci.yml?branch=main&style=for-the-badge&label=CI" alt="CI"></a>
  <a href="https://github.com/that-github-user/dromic/actions/workflows/rust-ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/that-github-user/dromic/rust-ci.yml?branch=main&style=for-the-badge&label=Rust%20CI" alt="Rust CI"></a>
  <a href="https://pypi.org/project/dromic/"><img src="https://img.shields.io/pypi/v/dromic?style=for-the-badge&label=PyPI" alt="PyPI"></a>
  <a href="https://crates.io/crates/dromic-core"><img src="https://img.shields.io/crates/v/dromic-core?style=for-the-badge&label=dromic-core" alt="crates.io"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%2B-3776ab?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="https://github.com/that-github-user/dromic/blob/main/LICENSE"><img src="https://img.shields.io/github/license/that-github-user/dromic?style=for-the-badge&label=License" alt="License"></a>
  <a href="https://github.com/that-github-user/dromic/releases"><img src="https://img.shields.io/github/v/release/that-github-user/dromic?style=for-the-badge&include_prereleases&label=version" alt="Version"></a>
  <a href="https://doi.org/10.5281/zenodo.25254503"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25254503-blue?style=for-the-badge" alt="DOI"></a>
</p>

<p align="center">
  <a href="https://that-github-user.github.io/dromic/explorer/"><strong>Try the Live 3D Crossing Explorer (Rust &rarr; WebAssembly)</strong></a> &middot;
  <a href="https://that-github-user.github.io/dromic/playground/">Browser Python Playground (Pyodide)</a> &middot;
  <a href="https://that-github-user.github.io/dromic/">Docs</a>
</p>

`dromic` (v1.2.0) solves exact ellipsoidal **rhumb line** (loxodrome) and **Karney geodesic** (orthodrome) inverse, direct, distance, azimuth, interpolation, polyline, **rhumb & geodesic polygon area**, pairwise matrix (`cdist`/`pdist`), indexed graph, **geodesic, rhumb–rhumb & loxodrome–orthodrome intersection** (backed by our [algorithm manuscript](https://that-github-user.github.io/dromic/paper/loxodrome_orthodrome_intersection.pdf), [companion theory paper](https://that-github-user.github.io/dromic/paper/loxodrome_geodesic_crossings.pdf), [one-evaluation manuscript](https://that-github-user.github.io/dromic/paper/one_evaluation.pdf), and [two-geodesic / Karney conjecture proof](https://doi.org/10.5281/zenodo.25857906)), signed cross-track, **3-D Earth frames & visibility** (`LLA <-> ECEF <-> ENU/NED/AER`, `geodetic_line_of_sight`, `ray_ellipsoid_intersect`, `geodetic_horizon`), and **WGS84 Riemannian statistics & closest point of approach** (`geodesic_mean`, `geodesic_median`, `geodesic_enclosing_circle`, `geodesic_cpa`, `rhumb_cpa`) with **only `numpy>=2.0` required** (zero `pyproj`, zero `PROJ`, zero `shapely`, zero `pyarrow`) — scaling from `92 ns` single-point (`N = 1`) inner loops up to **`152–306 M/s` native Rust SIMD Karney geodesics (`77x` faster than raw C)**, **`70–142 M/s` 3-D Earth transforms (`5.6x–7.8x` vs `pyproj`)**, and **`952 M/s` rhumb lines**, plus **GPU/autodiff execution across geodesics, rhumb lines, 3-D frames, cross-track, and intersections** for PyTorch and JAX via the Python Array API and zero-dependency **GeoArrow / WKB / Polars** interop.

```python
import numpy as np
import dromic

azi, s12 = dromic.rhumb_inverse(36.85, -76.29, 50.80, -1.09)              # exact WGS84 rhumb (deg, m)
azi1, azi2, g_s12 = dromic.geodesic_inverse(36.85, -76.29, 50.80, -1.09)  # exact WGS84 geodesic (zero pyproj)
dists = dromic.rhumb_distance(np.linspace(-60.0, 60.0, 100_000), -75.0, 0.0, 0.0)
dromic.get_backend()  # "rust" automatically when dromic[rust] is installed; else "numpy"
```

Spherical approximations like Haversine err by **`12.1 km` median / `37.9 km` max** globally (and up to **`555 m`** even on `0.1–100 km` legs). `dromic` cuts that error by **`> 10^12x`** (down to **`<= 15 nanometers`** — Karney's IEEE 754 `float64` precision floor — for both geodesics and rhumb lines on WGS84) while running **faster than vectorized NumPy Haversine** — **`7.1x` faster** even with exact Karney (2013) WGS84 geodesics (`151 M/s`) and up to **`45x` faster** with rhumb lines (`952 M/s`).

## Why `dromic`?

| Feature | `dromic` | `pyproj.Geod` (PROJ C) | `PyGeodesy` | `geopy` / `geographiclib` | Haversine (NumPy) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Required runtime dependencies** | **`numpy` only (1 pkg)** | `PROJ` C + `certifi` | Pure Python | Pure Python | `numpy` |
| **Max global WGS84 error** | **`<= 15 nanometers`** | **`<= 15 nanometers`** | `<= 0.16 mm` (near pole) | `<= 15 nanometers` | **`37,869 m` (37.9 km)** |
| **Latitude-first `(lat, lon)` API** | Yes | No (`lon, lat`) | Yes | Yes | Custom |
| **Ellipsoidal geodesics (`WGS84` + `Ellipsoid`)** | Yes (NumPy + Rust SIMD **`77x`** vs C + Array API + optional `pyproj`) | Yes (`1T` C) | Yes (scalar Py) | Yes (scalar Py) | No (sphere) |
| **Ellipsoidal rhumb lines & Karney (2024b) rhumb polygons** | Yes (NumPy / Rust / Numba / Array API) | No | Yes (scalar Py) | No | No |
| **Matrices (`*_cdist`/`*_pdist`) & `RhumbPointTable`** | Yes (`within_radius` / `nearest_k`) | No | No | No | Custom |
| **Cross-track (`clamp=True`), nearest-on-path & intersections** | Yes (geodesic–geodesic, **rhumb–rhumb** & **loxodrome–orthodrome: 0–3 roots, `next`/`within`, `O(1)` spirals**) | No | Partial (scalar) | No | No |
| **3-D Earth frames (`ECEF`/`ENU`/`NED`/`AER`), LOS/horizon & WGS84 stats/CPA** | Yes (`70–142 M/s` Vermeille SIMD, **`5.6x–7.8x`** vs `pyproj`; Riemannian mean/median/circle & CPA) | ECEF only (`1T` C) | Partial (scalar) | No | No |
| **GPU/Autodiff Array API & zero-dep GeoArrow/WKB/Polars** | Yes (PyTorch & JAX autodiff: rhumb, geodesic, 3-D frames, cross-track & intersections; `from_geoarrow`/`from_wkb`/`to_geoarrow`) | No | No | No | Custom |
| **Throughput (`10^7` pairs)** | **`22–952 M/s`** (`186 M/s` 4-vCPU Linux) | `1.0–5.3 M/s` (`1T`) | `~0.001 M/s` | `~0.04 M/s` | `16–21 M/s` (`1T`) |

## Engine Tiers & What Runs Where

Core `dromic` (`v1.2.0`) is a **100% pure-Python `py3-none-any` wheel** (**1 runtime dependency: `numpy>=2.0` only**, 1-package CycloneDX 1.5 SBOM, zero compiled extensions of its own). Both rhumb lines and exact geodesics ship natively out of the box with zero `pyproj` required; opt into compiled Rust acceleration (`dromic-rs` / `#![no_std]` `dromic-core` on crates.io), Numba, or optional `pyproj` reference delegation only when you want it:

| Install | Package Type | Cold Start | Peak Throughput (AMD64 / 4c Linux `x86_64`) | Best For |
| :--- | :--- | ---: | ---: | :--- |
| **`pip install dromic`** | Pure Python `py3-none-any` (`numpy` only) | `~50 ms` | `22.3 M/s` rhumb / `7.3 M/s` geod dir (`8T` NumPy) | Air-gapped / strict IA/RMF, 1-dep core, GPU/autodiff (JAX/PyTorch), GeoArrow/Polars |
| **`pip install "dromic[rust]"`** | Companion `dromic-rs` wheel (`AVX-512` / `AVX2+FMA` / `NEON`) | **`1.7 ms`** | **`952 M/s`** rhumb / **`306 M/s`** geod dir (**`186 M/s`** 4c Linux) | Auto-activated CPU speed across `N = 1..10^7`, zero JIT warm-up, free-threaded `3.14t`/`3.15t` |
| **`pip install "dromic[numba]"`** | Pure Python + `numba` (`fastmath=False`) | `~350 ms` warm | `176 M/s` / `27.5 M/s` rhumb | Inlining `dromic.numba` directly inside user `@numba.njit` loops (`0 ns` FFI) |
| **`pip install "dromic[pyproj]"`** | Pure Python + optional `pyproj.Geod` (PROJ C) | `~50 ms` (lazy) | `10.5` / `24.4 M/s` (`8T` C geod inv/dir) | Optional backend/reference only (PROJ's C port of GeographicLib + prolate `f < 0` fallback) |

### Native Engines Across All API Families

| API Family | Core Pure Python (`pip install dromic`, `numpy` only) | With `dromic[rust]` *(auto-active on import)* | With `dromic[numba]` / `dromic[pyproj]` *(opt-in)* |
| :--- | :--- | :--- | :--- |
| **Rhumb (`rhumb_*`, `Ellipsoid.rhumb_*`, `cdist`/`pdist`, `RhumbLine`, `RhumbPoint`, `rhumb_polygon_area_perimeter`)** | Native NumPy / `math` (`threads=`) + Array API (`0` `NaN` VJP) | **Native Rust SIMD + Rayon** (`AVX-512`/`AVX2+FMA`/`NEON`, **`35.7x`** rhumb polygons) | Native `@njit` (`prange`) |
| **Geodesics (`geodesic_*`, `Ellipsoid.geodesic_*`, `GeodesicLine`, `cdist`/`pdist`, `geodesic_polygon_area_perimeter`)** | **Native pure-NumPy**: Karney (2013), and one or two geodesics without iteration between two points on WGS84 (`threads=`, `<= 15 nanometers`) + **Array API** (`0` `NaN` VJP) | **Native Rust SIMD + Rayon** with the same methods, and end points on WGS84 from a single place instead of a series *(zero `pyproj`, `6.3x` 1T / `77x` MT vs C)* | Optional lazy `pyproj.Geod` (PROJ C + prolate `f < 0` fallback) |
| **Fused Geometry (`geodesic_[segment_]intersect`, `geodesic_intersections_within`, 5 `geodesic_rhumb_*` APIs, `*_cross_track`, `*_nearest_on_path`)** | Native NumPy + Schur-Bow prefilter + Clairaut critical-point partitioning + PyTorch/JAX autodiff (zero `pyproj`) | **Native Rust Rayon solvers** *(`11.0–15.7 M/s` rhumb–geod segments, `18x`–`660x` batch speedup, zero `pyproj`)* | Uses active geodesic backend |
| **3-D Earth Frames & Visibility (`geodetic_to_ecef`, `ecef_to_geodetic`, `ENU`/`NED`/`AER`, `geodetic_line_of_sight`, `ray_ellipsoid_intersect`, `geodetic_horizon`)** | Native NumPy Vermeille (2011) closed-form + PyTorch/JAX autodiff (`WGS84` + `Ellipsoid`) | **Native Rust SIMD + Rayon** *(`70–142 M/s`, `5.6x–7.8x` vs `pyproj`, `5.46 nm` max error, `0-ULP` cross-ISA)* | Custom `Ellipsoid` (`|f| <= 0.01`) |
| **WGS84 Riemannian Statistics & CPA (`geodesic_mean`, `geodesic_median`, `geodesic_enclosing_circle`, `geodesic_cpa`, `rhumb_cpa`)** | Native NumPy Riemannian Newton / modified Weiszfeld / active-set minimax & closing-speed root finder | **Native Rust** *(`1.05 / 1.21 / 0.43 ms` at `M = 1k`; `22.8 µs/pair` CPA, `1T == MT`)* | Native WGS84 exact |
| **`RhumbPointTable` (`*_edges`, `pdist`/`cdist`, `within_radius`, `nearest_k`)** | Native NumPy + ECEF chord prefilter (both `rhumb` & `geodesic` metrics) | **Native Rust SIMD ECEF scan + heap k-NN** *(both metrics, zero `pyproj`)* | Native `@njit` ECEF prefilter |

```bash
pip install dromic             # 100% pure Python, ONLY numpy>=2.0 required (zero pyproj)
pip install "dromic[rust]"     # Optional multi-ISA SIMD + Rayon accelerator (dromic-rs)
pip install "dromic[pyproj]"   # Optional pyproj.Geod C geodesic backend
pip install "dromic[numba]"    # Optional Numba JIT & @njit device kernels (fastmath=False)
pip install "dromic[verify]"   # Optional oracle validation suite (pytest, hypothesis, pyproj, pygeodesy)
pip install "dromic[bench]"    # Optional benchmark suite (pytest, pytest-benchmark, pyproj, pygeodesy)
```

For air-gapped or internal mirror installs using 1-package SHA-256 hash-pinned runtime lockfiles (`numpy` only):

```bash
# Python 3.12+ (numpy 2.5.x)
pip install --require-hashes -r requirements/lock-runtime.txt
# Python 3.11 (numpy 2.4.x)
pip install --require-hashes -r requirements/lock-py311-runtime.txt
pip install --no-deps dromic
```

*(Backend selection: installing `pip install "dromic[rust]"` automatically activates `("rust", "rust")` on import (`1.7 ms` cold load, zero `pyproj` import). Bare `pip install dromic` runs 100% pure Python `("numpy", "numpy")` with zero `pyproj` required — or lazily uses optional `("numpy", "pyproj")` if `pyproj` is already installed, where a native clamped fallback automatically rescues upstream PROJ `NaN` edge cases on prolate `f < 0` ellipsoids — and never silently loads `numba`. Switch anytime via `dromic.set_backend("numpy" | "numba" | "rust" | "auto")`, `with dromic.backend(...):`, `dromic.set_geodesic_backend("numpy" | "pyproj" | "rust")`, or `DROMIC_BACKEND=numpy|numba|rust|auto`, and inspect via `dromic.get_backend()`, `dromic.get_geodesic_backend()`, and `dromic.rust.cpu_isa()`. Rust users can depend directly on the standalone `#![no_std]` + `libm`-compatible [`dromic-core`](https://crates.io/crates/dromic-core) crate on crates.io ([docs.rs](https://docs.rs/dromic-core) · [source](https://github.com/that-github-user/dromic/tree/main/rust/crates/dromic-core)).)*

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

# Vectorized NumPy broadcasting (threads= scales pure-NumPy rhumb & Karney geodesics)
lats1 = np.linspace(-60.0, 60.0, 100_000)
r_dists = dromic.rhumb_distance(lats1, -75.0, lats1 + 1.0, -70.0)
g_dists = dromic.geodesic_distance(lats1, -75.0, lats1 + 1.0, -70.0, threads=4)

# Zero-allocation out= buffers & scoped backend switching ("numpy", "rust", or "numba")
out_azi, out_dist = np.empty_like(lats1), np.empty_like(lats1)
with dromic.backend("numpy"):  # pure Python/NumPy (zero pyproj / Rust / Numba)
    dromic.rhumb_inverse(lats1, -75.0, lats1 + 1.0, -70.0, out=(out_azi, out_dist))
```

*(For minimum `N = 1` scalar latency without backend dispatch overhead, call `dromic.rust.rhumb_distance_scalar(...)` directly at `91.7 ns`.)*

### Polylines, Rhumb & Geodesic Polygons, Cross-Track & Loxodrome–Orthodrome Intersections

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

# Chord-prefiltered nearest leg on a polyline, geodesic & loxodrome-orthodrome intersections
g_leg, g_xtd, g_atd = dromic.geodesic_nearest_on_path([0.0, 0.0, 1.0], [0.0, 2.0, 2.0], 0.5, 1.0)
r_leg, r_xtd, r_atd = dromic.rhumb_nearest_on_path([0.0, 0.0, 1.0], [0.0, 2.0, 2.0], 0.5, 1.0)
ix_lat, ix_lon, s1, s2 = dromic.geodesic_intersect(0.0, 0.0, 45.0, 0.0, 2.0, 315.0)
sx_lat, sx_lon, ss1, ss2 = dromic.geodesic_segment_intersect(
    -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0
)
# All crossings of two geodesics within 100,000 km ahead of both points (`s1_min` and `s2_min` include
# the ways back, and `sum_max` limits |s1| + |s2|)
w_lats, w_lons, ws1, ws2 = dromic.geodesic_intersections_within(
    0.0, 0.0, 45.0, 0.0, 2.0, 315.0, 1e8, 1e8
)
# Exact ellipsoidal loxodrome-orthodrome intersections (all 0-3 segment crossings, plus unbounded/next/within)
gr_lats, gr_lons, gr_sg, gr_sr = dromic.geodesic_rhumb_segment_intersections(
    -45.0, -70.0, 45.0, 70.0, -50.0, -70.0, 50.0, 70.0
)
nx_lat, nx_lon, nx_sg, nx_sr = dromic.geodesic_rhumb_intersect_next(0.0, 0.0, 45.0, 10.0, 0.0, 90.0)

# Exact geodesic (Karney 2013) & rhumb (Karney 2024b) polygon area + perimeter (CCW positive)
g_area, g_perim = dromic.geodesic_polygon_area_perimeter([0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0])
r_area, r_perim = dromic.rhumb_polygon_area_perimeter([0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0])
```

### Matrices, Indexed Graphs, Spatial Queries, Custom Ellipsoids & GeoArrow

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
mars_area, _ = dromic.MARS.rhumb_polygon_area_perimeter([0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0])

# Zero-dependency GeoArrow export & round-trip (Arrow C Data Interface, zero pyarrow required)
ga = dromic.to_geoarrow(pts)
pts_roundtrip = dromic.from_lonlat(ga)
```

### 3-D Earth Frames, Line-of-Sight, Riemannian Stats & CPA

```python
import dromic

# 3-D WGS84 Cartesian & local tangent frames (70-142 M/s SIMD, < 6 nm round-trip)
x, y, z = dromic.geodetic_to_ecef(36.85, -76.29, 1_200.0)
lat, lon, h = dromic.ecef_to_geodetic(x, y, z)
az, el, slant = dromic.geodetic_to_aer(37.50, -75.50, 10_000.0, 36.85, -76.29, 50.0)

# Exact WGS84 line-of-sight, geometric horizon & ray-ellipsoid intersection
vis, clearance_m, rng_m = dromic.geodetic_line_of_sight(51.50, -0.12, 1_500.0, 48.86, 2.35, 300.0)
h_slant, h_ground, dip_deg = dromic.geodetic_horizon(51.50, -0.12, 10_000.0, 150.0)
p_lat, p_lon, p_rng = dromic.ray_ellipsoid_intersect(51.50, -0.12, 400_000.0, 150.0, -35.0)

# WGS84 Riemannian mean, geometric median, smallest enclosing circle & Closest Point of Approach
m_lat, m_lon, m_rms = dromic.geodesic_mean([36.85, 50.80, 40.71], [-76.29, -1.09, -74.01])
c_lat, c_lon, c_rad = dromic.geodesic_enclosing_circle([36.85, 50.80, 40.71], [-76.29, -1.09, -74.01])
t_cpa, d_cpa, la1, lo1, la2, lo2 = dromic.geodesic_cpa(
    36.85, -76.29, 45.0, 250.0, 50.80, -1.09, 250.0, 240.0, t_max=10_800.0
)
```

* **PyTorch, JAX, and the Python Array API, with derivatives:** pass PyTorch tensors, or arrays with `__array_namespace__` (2023.12) such as those of JAX and `array-api-strict`, directly to `{rhumb,geodesic}_{inverse,direct,distance,azimuth,cdist,pdist,leg_lengths,path_length,intermediate}`, the 3-D Earth transforms (`geodetic_to_ecef`, `ecef_to_geodetic`, `ENU`/`NED`/`AER`, `geodetic_line_of_sight`, `ray_ellipsoid_intersect`, `geodetic_horizon`), `{geodesic,rhumb}_cross_track` (`clamp=False`/`True`), `{geodesic,rhumb}_[segment_]intersect`, and the `geodesic_rhumb_*` intersection functions (plus matching `Ellipsoid` methods). Results stay in the same array library and device (CPU or GPU). Automatic differentiation gives exact gradients on WGS84, including along parallels, meridians, and the equator, and never returns `NaN` at poles or coincident points. No extra dependencies are needed.
* **Composable `@njit` & direct Rust callables:** Import `dromic.numba` (**15** exports) to inline WGS84 and custom-ellipsoid kernels directly inside `@numba.njit` loops (`0 ns` FFI), or `dromic.rust` (**58** exports, incl. `cpu_isa()`, Karney geodesic, 3-D Earth frames/LOS/horizon, WGS84 Riemannian stats/CPA, nearest-on-path, and loxodrome–orthodrome scalars) for `~92–408 ns` direct `METH_FASTCALL` Python scalar calls (`124` top-level exports in `dromic`).
* **Zero-dependency GIS & GeoArrow / Polars interop (`from_lonlat`, `to_lonlat`, `to_geoarrow`, `order="lonlat"`):** `dromic` is strictly **latitude-first `(lat, lon)`**, whereas GeoJSON, GeoArrow, GeoPandas, and Shapely use `(x=lon, y=lat)`. `from_lonlat` / `to_lonlat` decode `(..., 2)` arrays, `MaskedArray`, Array API tensors, `__geo_interface__` geometries, and GeoArrow / Polars `__arrow_c_array__` / `__arrow_c_stream__` (`FixedSizeList<2, f64|f32>` and `Struct<x, y>`) with zero `shapely` or `pyarrow` dependency; `to_geoarrow` exports `geoarrow.point` Arrow arrays; 1-D nullable Arrow/Polars columns promote directly into `rhumb_*` / `geodesic_*` (zero-copy when null-free `float64`, null-to-`NaN` otherwise); and `order="lonlat"` works directly on `*_cdist` / `*_pdist`. See [API & Conventions](https://that-github-user.github.io/dromic/conventions/) for full recipes.

## Flagship Research: Iteration-Free Crossings & Karney's Conjecture

`dromic` pairs production-grade speed with original, machine-checked ellipsoidal geometry across four companion manuscripts (verified in **Lean 4** and **AnTT**):

| Manuscript | Core Result | Verification | Links |
| :--- | :--- | :--- | :--- |
| **Two Geodesics & Karney's Conjecture** (`v1.2.0`) | Proves Karney's (2024) segment conjecture for `-1 <= f < 1` (sharp counterexamples for `f < -1`, triaxial `<= sqrt(2)`), `2*pi*b` oblate spacing, and search-free `geodesic_intersections_within` (`1.5 µs` vs `50 µs` GeographicLib) | **Lean 4** ([`paper/lean/`](https://github.com/that-github-user/dromic/tree/main/paper/lean), `Crossings.karney_iff`, `0` `sorry`s) | [Companion](https://that-github-user.github.io/dromic/two-geodesics/) · [PDF](https://that-github-user.github.io/dromic/paper/two_geodesics.pdf) · [DOI](https://doi.org/10.5281/zenodo.25857906) · [3D Demo](https://that-github-user.github.io/dromic/explorer/) |
| **One-Evaluation Crossings** (`v1.1.0`) | Interval-proved `binary32` selection + single `binary64` evaluation: **`73 ns`** closest / **`53 ns`** next crossing (`0.48 nanometers` median error, `0` missed in `601M` decisions) | **AnTT** ([`paper/formal/`](https://github.com/that-github-user/dromic/tree/main/paper/formal), `7,791` items) + interval proofs | [Companion](https://that-github-user.github.io/dromic/loxodrome-orthodrome/) · [PDF](https://that-github-user.github.io/dromic/paper/one_evaluation.pdf) · [DOI](https://doi.org/10.5281/zenodo.25778655) |
| **Loxodrome–Orthodrome without Iteration** (`v1.0.0`) | Provably complete 4-mode ellipsoidal solver (`16`-sample quotient, `<= 1e-16 rad`, `O(1)` tight spirals, exact autodiff slopes) | **AnTT** + `1.2M` enumeration + `84`-digit ODE oracle | [Companion](https://that-github-user.github.io/dromic/loxodrome-orthodrome/) · [PDF](https://that-github-user.github.io/dromic/paper/loxodrome_orthodrome_intersection.pdf) · [DOI](https://doi.org/10.5281/zenodo.25741545) |
| **Companion Theory** (`v1.0.0`) | Exact crossing counts, uniform approximation bounds, absence of closed-form roots (Baker / Wüstholz), and crossing permutations | **AnTT** (main theorems; `Thm 12(c)` by hand) | [PDF](https://that-github-user.github.io/dromic/paper/loxodrome_geodesic_crossings.pdf) · [DOI](https://doi.org/10.5281/zenodo.25741087) |

`dromic` ships the first provably complete ellipsoidal loxodrome–orthodrome intersection suite across all five query regimes (`geodesic_rhumb_intersect`, `geodesic_rhumb_intersect_next`, `geodesic_rhumb_intersections_within`, `geodesic_rhumb_segment_intersect`, and `geodesic_rhumb_segment_intersections`, plus `_scalar`, `dromic.rust`, and `#![no_std]` `dromic-core` Rust equivalents). Crossings are computed without iteration, as quotients of two finite sums over 16 points of the geodesic. In the compiled solver these points merge into one, two checks prove the accuracy of its single step before it takes it, and eight pairs are solved at once. On the ellipsoids of the Earth the geodesic between the end points of a segment needs no iteration, either. The suite is accompanied by our **algorithm manuscript** ([DOI `10.5281/zenodo.25741545`](https://doi.org/10.5281/zenodo.25741545) · [All Versions `10.5281/zenodo.25254503`](https://doi.org/10.5281/zenodo.25254503) · [Web Companion](https://that-github-user.github.io/dromic/loxodrome-orthodrome/) · [Download PDF](https://that-github-user.github.io/dromic/paper/loxodrome_orthodrome_intersection.pdf) · [LaTeX Source](https://github.com/that-github-user/dromic/blob/main/paper/loxodrome_orthodrome_intersection.tex)), **companion theory paper** ([DOI `10.5281/zenodo.25741087`](https://doi.org/10.5281/zenodo.25741087) · [Download PDF](https://that-github-user.github.io/dromic/paper/loxodrome_geodesic_crossings.pdf) · [LaTeX Source](https://github.com/that-github-user/dromic/blob/main/paper/theory/loxodrome_geodesic_crossings.tex)), and **one-evaluation manuscript** ([DOI `10.5281/zenodo.25778655`](https://doi.org/10.5281/zenodo.25778655) · [Download PDF](https://that-github-user.github.io/dromic/paper/one_evaluation.pdf) · [LaTeX Source](https://github.com/that-github-user/dromic/blob/main/paper/one_evaluation.tex)):

* **Eight analytical results** across oblate, spherical, and prolate ellipsoids (`f < 1` geometrically; `|f| <= 0.01` solver): (1) flattening- and sheet-independent Clairaut critical-point partitioning, (2) sharp `<= 3`-crossing bound for shortest segments (`<= 2` within one hemisphere), (3) quadratic tangency-splitting and cubic equatorial-inflection conditioning laws with a `20-nanometer` backward-error snap band, (4) polar dichotomy separating exact-meridian accumulation (`20-micrometer` verified polar cutoff) from uniform near-polar finiteness, (5) a stopping bound that certifies the global minimizer of `|s_g| + |s_r|` (for non-meridian, non-equatorial geodesics paired with non-parallel loxodromes), (6) a first-integer rule that leaves one candidate sheet on each of at most `44` pieces of the geodesic, for every loxodrome, (7) crossings from fixed samples with a proved error below `1e-16 rad` for all geodesics and all loxodromes, tangencies included, and (8) a single step from one point of the geodesic that certifies itself, with an error below `9e-18 rad` whenever two inequalities hold there. A proof assistant has verified the bounds in (7) and (8).
* **Completeness:** in `1,216,218` random pairs, an enumeration that uses none of the theorems and shares no code with `dromic` found no missed and no false crossing (`paper/enumeration_test.py`).
* **Independent multi-oracle validation (`264,760` further tests, `0` failures):** differential, unconditional 512-bin partition-free, optimality, near-polar, exact-meridian, and tight-spiral tests across **6 ellipsoids** (WGS84, GRS80, Mars, Sphere, Oblate `+0.01`, Prolate `-0.01`) against **PROJ's C port of GeographicLib** and an **84-digit composite Gauss–Legendre ODE oracle** (`98/98` held-out ODE root counts, `0` failures).
* **Eight pairs at once:** the compiled solver treats one pair per vector lane and finds a closest crossing on WGS84 in **`0.33 µs`** on one core, 1.4–1.7 times as fast as the same solver with Newton's method. It takes `0.3–0.5 µs` on tightly wound spirals for bearings from `1°` down to `1e-7°` from due East (`k* = -8,463,548`, `<= 1.04 nanometers` perpendicular gap). Overlapping segments (`50.25%` hits) take `0.207 µs/pair`. Global random segments (`0.545%` hits) run at `35.00 million` pairs per second on one core.
* **One evaluation in double precision (`v1.1.0`, [DOI `10.5281/zenodo.25778655`](https://doi.org/10.5281/zenodo.25778655)):** on Earth-like ellipsoids (`0 < f <= 1/290`), the Rust engine selects the crossing in `binary32` with computer-assisted interval-proved rounding bounds (`paper/margin_bound.py`, `8.6 million` boxes) and recovers full precision from a single `binary64` evaluation via a fourth-order Taylor quotient, delegating only `0.7%` of random closest crossings (`0.032%` for `next`) to the complete double-precision solver. On one Xeon core with AVX-512, batches reach **`73 ns`** per closest crossing (`4.5x` faster than the complete double-precision solver, `145x` vs iterative `v0.9.0`; `116 ns` AVX2), **`53 ns`** per next crossing (`4.2x`), **`30 ns` / `8.1 ns`** for local/distant geodesic–rhumb segments (`5.3–6.4x`), and **`5.9 ns`** for distant geodesic–geodesic segments (`14x`), with median position error improving from `0.60` to **`0.48 nanometers`** and **`0` lost crossings across `601 million` search decisions**. All theorems of the one-evaluation paper (Theorem 13 for geodesics only) and its Lemma 2 on shortest paths are machine-checked in AnTT, within a unified **`7,791`-item** formal proof suite across all manuscripts (`paper/formal/`).
* **All crossings of two geodesics, and Karney's conjecture (`v1.2.0`, [DOI `10.5281/zenodo.25857906`](https://doi.org/10.5281/zenodo.25857906)):** `geodesic_intersections_within` lists the crossings of two geodesics without a search. On WGS84 the complete list within `60,000 km` takes `1.5 µs`, and `50 µs` in GeographicLib. The [accompanying paper](https://that-github-user.github.io/dromic/paper/two_geodesics.pdf) proves a conjecture of Karney (2024): if two segments cross that are the only shortest paths between their ends, this crossing is the one closest to their midpoints. This is true for all ellipsoids whose polar axis is at most twice as long as the equatorial one, and false for all longer ones. Both statements and all other theorems of the paper on ellipsoids of revolution are machine-checked in Lean 4, starting from the definitions (`paper/lean/`).

```python
import dromic

# 1. All 3 interior crossings between a trans-equatorial great-circle and rhumb segment
lats, lons, s_geod, s_rhumb = dromic.geodesic_rhumb_segment_intersections(
    -45.0, -70.0, 45.0, 70.0,   # geodesic segment endpoints (lat, lon)
    -50.0, -70.0, 50.0, 70.0,   # rhumb segment endpoints (lat, lon)
)
# -> 3 crossings: (-40.7447°, -53.9922°), (0.0000°, 0.0000°), (+40.7447°, +53.9922°)
#    both curves agree on WGS84 within 3.58 nanometers

# 2. Globally closest crossing on an 847-wrap tight spiral in O(1) time (microseconds)
lat, lon, sg, sr = dromic.geodesic_rhumb_intersect(0.0, 0.0, 70.0, 25.0, 0.0, 90.001)
# -> (20.0566°, 88.3492°), s_geod = 9,844.1 km, s_rhumb = 31,364,746 km

# 3. Forward next crossing (s_geod >= s_min) and bounded arc-length enumeration
nx = dromic.geodesic_rhumb_intersect_next(0.0, 0.0, 45.0, 10.0, 0.0, 90.0, s_geod_min=0.0)
w_lats, w_lons, w_sg, w_sr = dromic.geodesic_rhumb_intersections_within(
    0.0, 0.0, 45.0, 10.0, 0.0, 90.0, s_geod_max=45_000_000.0
)  # -> all 3 crossings inside 45,000 km, sorted by ascending s_geod
```

## Performance vs. External Baselines

![Speedup of dromic rhumb and geodesic engines vs raw compiled C across batch sizes](https://raw.githubusercontent.com/that-github-user/dromic/main/docs/assets/batch_speedup_vs_c.svg?v=0.8.0)

![Linux x86_64 AVX-512 CI throughput and same-formula Karney rhumb speedup vs PyGeodesy](https://raw.githubusercontent.com/that-github-user/dromic/main/docs/assets/rhumb_throughput_comparison.svg?v=0.8.0)

![dromic speedup vs pyproj.Geod C across regimes and exact WGS84 accuracy versus spherical Haversine](https://raw.githubusercontent.com/that-github-user/dromic/main/docs/assets/exact_vs_haversine.svg?v=0.8.0)

**Fair comparison notes** (measured directly against raw 1T `pyproj.Geod` — PROJ's C port of GeographicLib — scalar `PyGeodesy.RhumbAux`, and 1T NumPy Haversine on identical inputs; full tables in [Accuracy & Benchmark Report](https://that-github-user.github.io/dromic/accuracy/)):

| Workload | AMD64 32c (`AVX2+FMA`) | Linux `x86_64` 4c (`AVX-512`) | Linux `aarch64` 4c (`NEON`) | Speedup vs. External Baseline |
| :--- | ---: | ---: | ---: | :--- |
| **`rhumb_distance` (`10M` / `1M`, Rust MT)** | **`1.05 ns`** (`952 M/s`, `out=`) | **`5.4 ns`** (`185.9 M/s`) | **`15.2 ns`** (`65.9 M/s`) | **`482x` / `173x` / `59.5x`** vs C · **`45x` / `9.6x` / `4.1x`** vs Haversine |
| **`rhumb_distance` (`10M` / `1M`, Rust 1T)** | **`14.3 ns`** (`69.8 M/s`, `out=`) | **`15.0 ns`** (`66.7 M/s`) | **`57.6 ns`** (`17.4 M/s`) | **`3.3x` / `3.45x` / `1.09x`** faster than 1T Haversine (`47–63 ns`) |
| **`rhumb_distance` (pure NumPy `8T` / `1T`)** | **`44.9 ns`** (`22.3 M/s`, `8T`) | `100.9 ns` (`1T`) | `162.9 ns` (`1T`) | **`1.05x`** vs 1T Haversine at `10M` AMD64 with **zero compiled extensions** |
| **`rhumb_inverse` (`10M`, Rust MT)** | **`2.26 ns`** (`442 M/s`; `1.35 ns` `out=`) | **`7.0 ns`** (`143.5 M/s`) | **`18.9 ns`** (`53.0 M/s`) | **`224x` / `135x` / `47.8x`** vs C · **`546,900x`** (`917,000x` `out=`) vs `PyGeodesy` |
| **`rhumb_direct` (`10M`, Rust MT)** | **`2.53 ns`** (`395 M/s`; `1.63 ns` `out=`) | **`8.4 ns`** (`119.3 M/s`) | **`19.1 ns`** (`52.3 M/s`) | **`74.6x` / `42.1x` / `18.4x`** vs `pyproj.Geod.fwd` C |
| **`rhumb_pdist` (`M = 1k`, condensed, Rust)** | **`0.88 ns/cell`** (`1.14 G/s`) | **`2.14 ns/cell`** (`466 M/s`) | **`5.50 ns/cell`** (`182 M/s`) | Guaranteed `0-ULP` symmetric matrix |
| **`N = 1` scalar (`dromic.rust.rhumb_distance_scalar`)** | **`91.7 ns`** (`10.9 M/s`) | **`166.8 ns`** (`6.0 M/s`) | **`220.8 ns`** (`4.5 M/s`) | **`6.0x`–`7.7x`** vs C `Geod.inv` · **`10,690x`** inv (`115.8 ns`) vs `PyGeodesy` |
| **`geodesic_inverse` (`10M`, Rust 1T / MT)** | **`80.3` / `6.6 ns`** (`12.5` / `152 M/s`) | **`87.5` / `32.9 ns`** (`11.4` / `30.4 M/s`) | **`288.6` / `73.0 ns`** (`3.5` / `13.7 M/s`) | **`76.8x`** (32c) / **`28.7x`** (4c AVX-512) / **`12.4x`** (4c NEON) vs 1T C |
| **`geodesic_direct` (`10M`, Rust 1T / MT)** | **`33.4` / `3.27 ns`** (`29.9` / `306 M/s`) | **`30.2` / `10.7 ns`** (`33.1` / `93.8 M/s`) | **`109.7` / `27.8 ns`** (`9.1` / `36.0 M/s`) | **`57.7x`** (32c) / **`33.0x`** (4c AVX-512) / **`12.7x`** (4c NEON) vs 1T C |
| **`geodesic_distance` (`1M`, Rust 1T / MT)** | **`72.6` / `6.6 ns`** (`13.8` / `151 M/s`) | **`77.8` / `29.5 ns`** (`12.9` / `33.9 M/s`) | **`259.3` / `68.1 ns`** (`3.9` / `14.7 M/s`) | **`77.3x`** (32c) / **`31.8x`** (4c AVX-512) vs C · **`7.1x`** / **`1.75x`** vs Haversine |
| **`geodesic_direct` (`100k`, pure NumPy `8T`, zero `pyproj`)** | **`136.8 ns`** (`7.31 M/s`) | — | — | **`1.32x`** faster than 1T `pyproj.Geod.fwd` C (`180.7 ns`) with **zero C extensions** |
| **`geodesic_pdist` (`1k`, cond) / `cdist` (Rust)** | **`2.97` / `5.37 ns/cell`** (`337` / `186 M/s`) | **`14.79` / `27.45 ns/cell`** (`67.6` / `36.4 M/s`) | **`32.43` / `64.06 ns/cell`** (`30.8` / `15.6 M/s`) | **`13.9x` / `14.5x`** (AMD64) · **`11.6x` / `12.1x`** (AVX-512) vs 8T C |
| **`geodesic_cross_track` / `intersect` (`10k`, Rust)** | **`0.28` / `0.08 µs`** (`3.59` / `12.4 M/s`) | **`2.95` / `0.91 µs`** | **`2.27` / `0.65 µs`** | **`56.8x` / `18.0x`** (AMD64) · **`7.9x`–`11.2x`** (4c Linux) vs 8T C |
| **`geodesic_rhumb_[segment_]intersect` (`100k`, Rust MT)** | **`0.32` / `0.064–0.091 µs`** (`3.09` / `11.0–15.7 M/s`) | — | — | **`121x`** 1T Rust / **`2.1x`** pure Py vs PROJ+64-bin Brent · **`1.95` / `1.64 µs`** scalar |
| **`rhumb_polygon_area_perimeter` (`M = 1k`, Rust / NP)** | **`100.4 µs`** / `3.59 ms` | — | — | **`35.7x`** Rust vs pure NumPy (`< 1e-2 m²`, Karney 2024b) |
| **`geodesic` / `rhumb_nearest_on_path` (`1k x 1k`)** | **`2.59` / `3.51 ms`** (`387` / `285 kq/s`) | **`18.27` / `28.83 ms`** | **`15.46` / `23.54 ms`** | **`39.8x` / `45.6x`** (AMD64) · **`7.1x`–`10.4x`** (4c Linux) vs C/NumPy |
| **`RhumbPointTable(100k)` (`within_radius` / `nearest_k`)** | **`21` / `50 µs`** (`24` / `51 µs` geod) | **`92` / `174 µs`** (`89` / `194 µs` geod) | **`141` / `261 µs`** (`101` / `206 µs` geod) | SIMD ECEF chord prefilter + heap k-NN (zero `pyproj`) |
| **`geodetic_to_ecef` / `ecef_to_geodetic` / `ENU` (`1M`, Rust MT)** | **`7.02` / `14.22` / `7.09 ns`** (`142` / `70` / `141 M/s`) | — | — | **`7.8x` / `5.6x`** vs `pyproj` · **`5.46 nm`** max error · `0-ULP` cross-ISA |
| **`geodesic_mean` / `median` / `enclosing_circle` (`M = 1k`) & `cpa`** | **`1.05` / `1.21` / `0.43 ms`** · **`22.8 µs/pair`** | — | — | Exact WGS84 Riemannian Newton / Weiszfeld / active-set minimax |

* **Faster than Haversine with `> 10^12x` less WGS84 error:** Beats 1T NumPy spherical Haversine (`47–63 ns/pair`, `37.9 km` max error) on a **single core** across `x86_64` AVX2, `x86_64` AVX-512, and `aarch64` NEON with `dromic[rust]` — even for exact Karney (2013) geodesics multi-core (`7.1x` AMD64, `1.75x` 4-vCPU Linux AVX-512) — and reaches `1.05x` at `10M` even in zero-extension pure NumPy (`threads=8`).
* **Geodesic between two points without Newton steps:** on WGS84 one geodesic at an explicit place gives the length and both azimuths, and two serve pairs of points next to the antipode ([derivation, Section 5.4](https://that-github-user.github.io/dromic/derivation/)). On one core with AVX-512, `geodesic_inverse` takes `22 ns` per pair instead of `105 ns` in `v0.9.0` for points anywhere on the Earth, and `21 ns` instead of `379 ns` for points 100 m apart. `geodesic_distance` takes `14 ns` instead of `95 ns`, and `geodesic_cdist` `12 ns` per distance instead of `88 ns`. The end point of a geodesic also follows from one place: `geodesic_direct` takes `24 ns` per problem instead of `38 ns`, and its median error is `0.61 nanometers` instead of `0.92`. The rows above for these functions were measured with `v0.9.0` and earlier versions.
* **Crossings and cross-track distances without Newton steps:** on WGS84 two fixed samples give the crossing of two geodesics, a closed form in the Mercator plane and two sums of six terms give the crossing of two rhumb lines, and in most cases two geodesics give the distance of a point from a geodesic or a rhumb line ([derivation, Sections 6.1 and 6.2](https://that-github-user.github.io/dromic/derivation/)). On one core with AVX-512 and for points within 1,000 km, `geodesic_intersect` takes `43 ns` instead of `2,647 ns` in `v0.9.0`, `geodesic_segment_intersect` `79 ns` instead of `4,179 ns`, `rhumb_intersect` `41 ns` instead of `6,990 ns`, `rhumb_segment_intersect` `46 ns` instead of `2,820 ns`, `geodesic_cross_track` `104 ns` instead of `8,984 ns`, and `rhumb_cross_track` `60 ns` instead of `4,487 ns`. The rows above for these functions were measured with earlier versions, too.
* **All crossings of two geodesics without a search:** `geodesic_intersections_within` lists every crossing within given lengths. Four theorems show which crossings exist, that two samples lead to each of them, and how far apart two crossings are ([derivation, Section 6.2.1](https://that-github-user.github.io/dromic/derivation/)). The last one also proves Karney's conjecture for `-1 <= f < 1`: if two segments cross that are the only shortest paths between their ends, this crossing is the one closest to their midpoints. The complete list within 60,000 km takes `1.5 µs`, and `50 µs` in GeographicLib ([accuracy and times](https://that-github-user.github.io/dromic/accuracy/)).
* **Geodesics for JAX arrays without Newton steps:** on WGS84 one formula with two geodesics serves all pairs of points ([derivation, Section 5.5](https://that-github-user.github.io/dromic/derivation/)). Compiled with `jax.jit` for one core, `geodesic_distance` takes `75 ns` per pair instead of `2,484 ns` in `v0.9.0`, and its gradient `287 ns` instead of `23,644 ns`. The first call takes `0.4 s` instead of `5.9 s`, and `1.6 s` instead of `33 s` for the gradient.
* **PyTorch tensors with exact gradients:** results are tensors on the same device, and `backward()`, `torch.func`, and `torch.compile` work. In main memory the Rust engine takes `14 to 25 ns` per element on one core, and `31 to 75 ns` together with the gradients, for rhumb lines, geodesics, and both direct problems. In high-precision tests on WGS84 the largest relative error of the gradients was `5.5e-16` for lengths of geodesics and `1.5e-15` for rhumb lines and the direct problems ([API & Conventions](https://that-github-user.github.io/dromic/conventions/)). Crossings of geodesics and rhumb lines have exact gradients, too. They are closed formulas of the crossing ([derivation, Section 6.3.10](https://that-github-user.github.io/dromic/derivation/)) with a median relative error of at most `3.9e-16` for lines, and they add `110–161 ns` to a crossing. `v0.9.0` returned NumPy arrays and refused tensors that need gradients.
* **Low-latency `N = 1`, zero JIT warm-up & custom ellipsoids:** `dromic_rs` loads in **`1.7 ms`**, delivers `91.7 ns` direct `METH_FASTCALL` scalar rhumb distance (`115.8 ns` inverse, `408.3 ns` / `166.1 ns` native Karney geodesic inverse/direct, `1.53 µs` / `1.07 µs` geodesic line/segment intersections, `1.95 µs` / `1.64 µs` loxodrome–orthodrome intersections), and runs custom `Ellipsoid` batches (`GRS80`, `MARS`, `FAI_SPHERE`) at **`377–382 Mpairs/s`** rhumb and **`113–311 Mpairs/s`** geodesic.
* **Same-formula Python baseline (`PyGeodesy.RhumbAux`, `808 pairs/s`):** `dromic` delivers **`711x`** (`N = 1` pure-Python `math`), **`10,690x`** (`N = 1` `dromic.rust`), **`23,720x`** (pure-NumPy `8T`), **`56,380x`** (`1T` Rust AVX2), **`218,000x`** (Numba `32c`), and **`546,900x`** (Rust `32c` allocating / **`917,000x`** with `out=`).

## Accuracy & Supply-Chain Assurance

* **1,200,000 stratified WGS84 pairs** (global uniform, near-zonal down to `1e-15°`, near-polar up to `90° - 1e-10°`, short-range, antimeridian, trans-oceanic, plus 100 ultra-near-polar 60-digit `Decimal` fixtures and 5,000 Hypothesis property tests):
  * `rhumb_inverse`: **`<= 14.90 nanometers`** max error verified against 60-digit exact WGS84 `Decimal` math (p99 `7.45 nanometers`; `<= 25 nanometers` 1.2M-pair CI gate including up to `18.63 nanometers` of roundoff in the `float64` Gauss-Legendre quadrature test oracle; `10^-9 m`, not nautical miles — reserve `nmi` for nautical miles). Verified across NumPy, Numba, and Rust SIMD (`<= 0.583 ULP` across 1M transcendental sweeps, `0 ULP` bit-identical `scalar == avx2 == avx512 == neon` and `1T == MT`); max azimuth error `2.27e-13 deg`.
  * `rhumb_direct`: **`<= 12.48 nanometers`** (Rust SIMD) / **`<= 16.78 nanometers`** (NumPy) max true surface error against 60-digit exact WGS84 (p99 `12.38 nanometers`; `<= 30 nanometers` 1.2M-pair CI gate including `float64` quadrature oracle input roundoff), near-polar max `0.00–1.30 nanometers`; exact `[-180, 180)` longitude wrapping up to `±DBL_MAX`; invalid inputs and pole overshoots return `NaN` without raising.
  * `geodesic_*`, `rhumb_polygon_area_perimeter`, `geodesic_rhumb_*`, `Ellipsoid(a, f)` & Array API: `<= 15 nanometers` max WGS84 & custom-ellipsoid (`|f| <= 0.01`, oblate/spherical/prolate) error across pure NumPy (`3.73–6.33 nanometers` on 100k pairs), Array API (true errors up to `2.7 nanometers` in `float64` between two points on WGS84, **`0` `NaN`/`Inf` reverse-mode VJP gradients** across all singular regimes), and Rust SIMD (`0 ULP` `1T == MT` and cross-ISA determinism); automatic native clamped fallback rescues upstream PROJ `NaN` edge cases on prolate (`f < 0`) pairs when the optional `pyproj` backend is selected; `< 1e-2 m²` Karney (2024b) rhumb polygon area vs. 65-digit Gauss-Legendre; `> 264,000` loxodrome–orthodrome validation tests (`0` failures across 6 ellipsoids, `<= 2.94 nanometers` segment residual / `<= 12.84 nanometers` unbounded, `<= 15 nanometers` contract); provable `0` false pruning on ECEF chord-sagitta prefilters.
  * `geodesic_inverse` on WGS84: true errors against 45-digit arithmetic for `1,000` random pairs of points are `0.44 nanometers` (median) and `2.6 nanometers` (largest) for the length and at most `3.7e-14 deg` for the azimuths.
  * `geodesic_distance` on WGS84 with `dromic[rust]`: for every pair of points the error is proved to be below `8.5 nanometers` and below `2.5e-15` of the distance, with all rounding errors included ([derivation](https://that-github-user.github.io/dromic/derivation/), Section 5.4).
  * Against Karney's GeographicLib 2.8, with 30 kinds of problems on WGS84, `10,000` random problems of each kind, and exact results in 45-digit arithmetic: `dromic[rust]` has the smaller median, 99 % quantile, and largest error for all lengths and all places. On one core, lists are 4.9–98 times as fast and single calls from compiled programs 1.4–20 times as fast ([Accuracy & Benchmark Report](https://that-github-user.github.io/dromic/accuracy/), Section 4).
* **Supply-chain & IA posture:**
  * Core `dromic` (`v1.2.0`): pure-Python `py3-none-any` wheel, **1-package CycloneDX 1.5 runtime SBOM (`numpy` only)**, SHA-256 hash-pinned lockfiles, exact symbolic coefficient checks (`scripts/derive_coeffs.py --check` covering all auxiliary-latitude, Karney 2013 geodesic, and Karney 2024b rhumb-area tables), and PEP 740 / SLSA build provenance.
  * Optional `dromic-rs` (`dromic[rust]`) & standalone `dromic-core` crate on [crates.io](https://crates.io/crates/dromic-core): zero C/C++ dependencies, `#![no_std]` + `libm`-compatible core, `#![deny(unsafe_code)]` outside `simd/arch/`, free-threaded Python `3.14t`/`3.15t` safe (`gil_used = false`, `cp314t` + `cp315-abi3t` wheels), `cargo-deny` license/advisory gates, `cargo auditable` binaries (`.dep-v0` verified), reproducible CycloneDX 1.5 Rust SBOM (`sbom-rust.cdx.json`), 80-digit Remez check (`scripts/derive_simd_coeffs.py --check`), and PEP 740 / SLSA provenance.

## Documentation

* [Hosted Documentation Site](https://that-github-user.github.io/dromic/) · [Searchable API Reference](https://that-github-user.github.io/dromic/api/)
* [Interactive 3D Crossing Explorer (Rust/WASM)](https://that-github-user.github.io/dromic/explorer/) · [Pyodide Browser Playground](https://that-github-user.github.io/dromic/playground/)
* [API & Conventions](https://that-github-user.github.io/dromic/conventions/)
* [Mathematical Derivation & GeographicLib Provenance](https://that-github-user.github.io/dromic/derivation/)
* [Two Geodesics & Karney's Conjecture Companion](https://that-github-user.github.io/dromic/two-geodesics/) · [DOI `10.5281/zenodo.25857906`](https://doi.org/10.5281/zenodo.25857906) ([PDF](https://that-github-user.github.io/dromic/paper/two_geodesics.pdf) · [LaTeX](https://github.com/that-github-user/dromic/blob/main/paper/two_geodesics.tex) · [Lean 4](https://github.com/that-github-user/dromic/tree/main/paper/lean))
* [Loxodrome–Orthodrome Intersection Companion & 84-Digit Validation](https://that-github-user.github.io/dromic/loxodrome-orthodrome/) · [Algorithm DOI `10.5281/zenodo.25741545`](https://doi.org/10.5281/zenodo.25741545) ([PDF](https://that-github-user.github.io/dromic/paper/loxodrome_orthodrome_intersection.pdf) · [LaTeX](https://github.com/that-github-user/dromic/blob/main/paper/loxodrome_orthodrome_intersection.tex)) · [Theory DOI `10.5281/zenodo.25741087`](https://doi.org/10.5281/zenodo.25741087) ([PDF](https://that-github-user.github.io/dromic/paper/loxodrome_geodesic_crossings.pdf) · [LaTeX](https://github.com/that-github-user/dromic/blob/main/paper/theory/loxodrome_geodesic_crossings.tex)) · [One-Evaluation DOI `10.5281/zenodo.25778655`](https://doi.org/10.5281/zenodo.25778655) ([PDF](https://that-github-user.github.io/dromic/paper/one_evaluation.pdf) · [LaTeX](https://github.com/that-github-user/dromic/blob/main/paper/one_evaluation.tex))
* [Accuracy & Benchmark Report](https://that-github-user.github.io/dromic/accuracy/)
* [Changelog](https://that-github-user.github.io/dromic/changelog/)

## Licensing & Attribution

Licensed under the [MIT License](https://github.com/that-github-user/dromic/blob/main/LICENSE). Auxiliary-latitude series tables, rhumb-line and Karney (2024b) rhumb-polygon formulations, and Karney (2013) geodesic and polygon-area algorithms are ported from **GeographicLib v2.4** (MIT/X11 License, Copyright Charles F. F. Karney); see [NOTICE](https://github.com/that-github-user/dromic/blob/main/NOTICE) for full attribution and [CITATION.cff](https://github.com/that-github-user/dromic/blob/main/CITATION.cff) for citation metadata.
