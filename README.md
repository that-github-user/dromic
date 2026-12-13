<h1 align="center">dromic</h1>

<p align="center">
  <strong>Fast, accurate, vectorized ellipsoidal rhumb line (loxodrome) and geodesic (orthodrome) calculations for Python</strong>
</p>

<p align="center">
  <a href="https://github.com/that-github-user/dromic/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/that-github-user/dromic/ci.yml?branch=main&style=for-the-badge&label=CI" alt="CI"></a>
  <a href="https://pypi.org/project/dromic/"><img src="https://img.shields.io/pypi/v/dromic?style=for-the-badge&label=PyPI" alt="PyPI"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%2B-3776ab?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="https://github.com/that-github-user/dromic/blob/main/LICENSE"><img src="https://img.shields.io/github/license/that-github-user/dromic?style=for-the-badge&label=License" alt="License"></a>
  <a href="https://github.com/that-github-user/dromic/releases"><img src="https://img.shields.io/github/v/release/that-github-user/dromic?style=for-the-badge&include_prereleases&label=version" alt="Version"></a>
  <a href="https://github.com/that-github-user/dromic/pulls"><img src="https://img.shields.io/badge/PRs-welcome-brightgreen?style=for-the-badge&label=PRs" alt="PRs Welcome"></a>
</p>

`dromic` provides exact WGS84 and custom-ellipsoid **rhumb line** (loxodrome) and **ellipsoidal geodesic** (orthodrome) course, distance, interpolation, polyline, polygon, pairwise matrix (`cdist`/`pdist`), indexed graph, line intersection, and signed cross-track calculations in Python — engineered for low-latency single-point (`N = 1`) inner loops, multi-core CPU batches (`N = 10^3` to `10^7`), `@numba.njit` device composition, and zero-dependency GPU/autodiff execution via the Python Array API.

Unlike spherical great-circle approximations (such as Haversine, which err by `12.1 km` median / `37.9 km` max globally and up to `555 m` on `0.1–100 km` legs), `dromic` achieves nanometer-level ellipsoidal accuracy with strict supply-chain auditability: pure-Python `py3-none-any` wheel, zero compiled extensions of its own, two runtime dependencies (`numpy`, `pyproj` imported lazily so rhumb-only startup takes `~50 ms`), permissive MIT/BSD licenses, and readable source.

## Why `dromic`?

| Feature | `dromic` | `pyproj.Geod` | `geopy` / `geographiclib` | `PyGeodesy` |
| :--- | :---: | :---: | :---: | :---: |
| **Latitude-first `(lat, lon)` API** | Yes | No (`lon, lat`) | Yes | Yes |
| **Exact ellipsoidal geodesics (`WGS84` + custom `Ellipsoid`)** | Yes (C-backed + `threads=`) | Yes (`1T` C) | Yes (pure Python) | Yes (pure Python) |
| **Exact ellipsoidal rhumb lines (loxodromes)** | Yes (NumPy `threads=` + Numba + Array API) | No | No | Yes (scalar) |
| **Pairwise matrices (`*_cdist`, symmetric `*_pdist`) & `RhumbPointTable`** | Yes (incl. `within_radius` / `nearest_k`, up to `667 M/s` Numba) | No | No | No |
| **Cross-track (`clamp=True`), `*_nearest_on_path` & `geodesic_[segment_]intersect`** | Yes (geodesic + rhumb, vectorized + ECEF prefilter) | No | No | Partial |
| **Composable `@njit` device kernels (`dromic.numba`, WGS84 + custom `Ellipsoid`) & GPU/Autodiff Array API** | Yes (`0` extra deps) | No | No | No |
| **Vectorized `10^7`-pair throughput** | `10–249 M/s` | `1–5.6 M/s` (`1T`) | `~0.04 M/s` (loop) | `~0.001–0.05 M/s` |
| **Batch `NaN` isolation (incl. `MaskedArray`) & `out=` / `float32` zero-copy** | Yes | Partial | No | No |

## Installation

```bash
pip install dromic
# Optional Rust multi-ISA SIMD + Rayon accelerator (zero JIT warm-up):
pip install "dromic[rust]"
# Optional Numba acceleration & @njit device kernels (strictly fastmath=False):
pip install "dromic[numba]"
# Optional oracle verification suite (pytest, hypothesis, pygeodesy):
pip install "dromic[verify]"
# Optional benchmark suite (pytest, pytest-benchmark, pygeodesy):
pip install "dromic[bench]"
```

For air-gapped or internal mirror installs using SHA-256 hash-pinned runtime lockfiles:

```bash
# Python 3.12+ (pyproj 3.8+)
pip install --require-hashes -r requirements/lock-runtime.txt
# Python 3.11 (pyproj 3.7.x, numpy 2.4.x)
pip install --require-hashes -r requirements/lock-py311-runtime.txt
pip install --no-deps dromic
```

### Optional Rust SIMD / Rayon Accelerator (`dromic[rust]`)

Core `dromic` remains a **100% pure-Python `py3-none-any` wheel** (`~50 KB`, 3-package CycloneDX 1.5 runtime SBOM, zero compiled extensions of its own). For maximum CPU throughput and zero-JIT startup, install the optional companion package **`dromic-rs`** via `pip install "dromic[rust]"`:

* **Pure-Rust multi-ISA SIMD & Rayon:** Runtime CPUID dispatch selects `AVX-512` (8-lane), `AVX2+FMA` (4-lane), `ARM NEON` (2-lane), or `Scalar` (1-lane) Remez/Estrin FMA transcendentals (`<= 0.7 ULP`, `<= 25 nanometers` max WGS84 rhumb error) with masked exact scalar IEEE 754 fallback, zero external C/C++ libraries, `#![deny(unsafe_code)]` enforced outside `simd/arch/`, free-threaded Python `3.13t`/`3.14t` support (`gil_used = false`), and `0 ULP` `1T == MT` determinism.
* **Supply-chain & IA posture:** Independently released via `dromic-rs-v*` tags and PyPI Trusted Publishing (OIDC) with `cargo-deny` license/advisory gates, `cargo auditable` embedded dependency metadata, reproducible CycloneDX 1.5 Rust SBOM (`sbom-rust.cdx.json`), and PEP 740 / SLSA build provenance.
* **Opt-in activation:** Defaults stay `"numpy"` with lazy imports (`dromic_rs` is never loaded unless requested). Activate via `dromic.set_backend("rust")`, thread/asyncio-scoped `with dromic.backend("rust"):`, `DROMIC_BACKEND=rust`, or direct `METH_FASTCALL` scalar calls in `dromic.rust` (including `dromic.rust.cpu_isa()`). See [API & Conventions](https://github.com/that-github-user/dromic/blob/main/docs/conventions.md) for the exact precision and threading contract.

## Quickstart

### 30-Second Quickstart

```python
import numpy as np
import dromic

# Scalar inputs return native Python floats (latitude first, degrees, meters, azimuth in [0, 360))
azi, s12 = dromic.rhumb_inverse(36.85, -76.29, 50.80, -1.09)
lat2, lon2 = dromic.rhumb_direct(36.85, -76.29, azi, s12)

azi1, azi2, g_s12 = dromic.geodesic_inverse(36.85, -76.29, 50.80, -1.09)
g_lat2, g_lon2, g_azi2 = dromic.geodesic_direct(36.85, -76.29, azi1, g_s12)

# Vectorized NumPy broadcasting (returns float64 ndarrays; threads= scales without Numba)
lats1 = np.linspace(-60.0, 60.0, 100_000)
r_dists = dromic.rhumb_distance(lats1, -75.0, lats1 + 1.0, -70.0)
g_dists = dromic.geodesic_distance(lats1, -75.0, lats1 + 1.0, -70.0, threads=4)
```

### Polylines, Waypoint Interpolation, Polygons & Cross-Track

```python
import dromic

# Equidistant waypoint interpolation & cumulative path length
r_lats, r_lons = dromic.rhumb_intermediate(36.85, -76.29, 50.80, -1.09, n_points=50)
g_lats, g_lons = dromic.geodesic_intermediate(36.85, -76.29, 50.80, -1.09, n_points=50)
r_total = dromic.rhumb_path_length(r_lats, r_lons)
g_legs = dromic.geodesic_leg_lengths(g_lats, g_lons)

# Signed geodesic cross-track / along-track distance (+right / -left of track, meters)
xtd, atd = dromic.geodesic_cross_track(36.85, -76.29, 50.80, -1.09, 45.20, -42.10)

# Geodesic polygon signed area (m^2, CCW positive) and perimeter (m)
area_m2, perim_m = dromic.geodesic_polygon_area_perimeter(
    [0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0]
)
```

### Stateful Primitives, `out=` Buffers, `threads=` & Scoped `numba`

```python
import numpy as np
import dromic

# Precomputed immutable primitives for repeated queries & graph search (A* / Dijkstra)
line, leg_m = dromic.RhumbLine.from_inverse(36.85, -76.29, 50.80, -1.09)
wp_lat, wp_lon = line.position(250_000.0)
track_lats, track_lons = line.sample_uniform(100, 10_000.0)

gline, _ = dromic.GeodesicLine.from_inverse(36.85, -76.29, 50.80, -1.09)
g_track_lats, g_track_lons = gline.sample_uniform(100, 10_000.0)

p1, p2 = dromic.RhumbPoint(36.85, -76.29), dromic.RhumbPoint(50.80, -1.09)
edge_dist = p1.distance_to(p2)

# Zero-allocation out= buffers, bearing-only reductions, and scoped backends
lats1 = np.linspace(-60.0, 60.0, 100_000)
out_azi, out_dist = np.empty_like(lats1), np.empty_like(lats1)
dromic.rhumb_inverse(lats1, -75.0, lats1 + 1.0, -70.0, out=(out_azi, out_dist))
g_bearings = dromic.geodesic_azimuth(lats1, -75.0, lats1 + 1.0, -70.0, threads=4)

with dromic.rhumb_backend("numpy"):  # or "numba" (strictly fastmath=False)
    r_bearings = dromic.rhumb_azimuth(lats1, -75.0, lats1 + 1.0, -70.0)
```

### Pairwise Matrices, Indexed Graphs, Spatial Queries, Custom Ellipsoids & Geometry

```python
import numpy as np
import dromic

# Symmetric pairwise distance matrices (condensed=True halves RAM; streaming M >= 256)
pts = np.array([[36.85, -76.29], [50.80, -1.09], [35.68, 139.69], [-33.86, 151.21]])
r_mat = dromic.rhumb_pdist(pts)  # (4, 4) symmetric matrix
g_cond = dromic.geodesic_pdist(pts, condensed=True)  # length 6 upper triangle

# Indexed graph vertex table (packed (V, 11) state + ECEF chord-prefiltered spatial queries)
tbl = dromic.RhumbPointTable(pts[:, 0], pts[:, 1])
edge_dists = tbl.distance_edges([0, 1, 2], [1, 2, 3])
nbr_dists = tbl.distance_from(0, [1, 2, 3])
nbr_azis = tbl.azimuth_from(0, [1, 2, 3])
idx_near, d_near = tbl.nearest_k(40.71, -74.01, k=2, metric="rhumb")
idx_rad, d_rad = tbl.within_radius(40.71, -74.01, 500_000.0, metric="geodesic")

# Custom ellipsoids & presets (16K-tiled / Clenshaw-free spherical NumPy, Numba, Array API)
_, s_grs80 = dromic.GRS80.rhumb_inverse(0.0, 0.0, 0.0, 1.0)
_, s_mars = dromic.MARS.rhumb_inverse(0.0, 0.0, 0.0, 1.0)

# Clamped cross-track, chord-prefiltered nearest leg (geodesic & rhumb), line & segment intersections
xtd_seg, atd_seg = dromic.geodesic_cross_track(0.0, 0.0, 0.0, 10.0, 1.0, -2.0, clamp=True)
g_leg, g_xtd, g_atd = dromic.geodesic_nearest_on_path([0.0, 0.0, 1.0], [0.0, 2.0, 2.0], 0.5, 1.0)
r_leg, r_xtd, r_atd = dromic.rhumb_nearest_on_path([0.0, 0.0, 1.0], [0.0, 2.0, 2.0], 0.5, 1.0)
rxtd, ratd = dromic.rhumb_cross_track(0.0, 0.0, 0.0, 10.0, -1.0, 5.0, clamp=True)
ix_lat, ix_lon, s1, s2 = dromic.geodesic_intersect(0.0, 0.0, 45.0, 0.0, 2.0, 315.0)
sx_lat, sx_lon, ss1, ss2 = dromic.geodesic_segment_intersect(
    -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0
)
```

* **Composable `@numba.njit` device kernels (`dromic.numba`, 15 exports):** Import `dromic.numba` to call `rhumb_inverse_scalar`, `rhumb_direct_scalar`, `rhumb_distance_scalar`, `rhumb_azimuth_scalar`, custom-ellipsoid `pack_ellipsoid` + `rhumb_*_ellipsoid_scalar`, and packed `RhumbLine`/`RhumbPoint`/`RhumbPointTable.state` kernels directly inside your own `@numba.njit` loops with zero Python-to-JIT FFI overhead (or call `dromic.numba.rhumb_*_scalar` directly from Python for `164–217 ns` `N = 1` latency).
* **Zero-dependency Python Array API (`__array_namespace__`):** Pass JAX, PyTorch (CPU/CUDA/MPS), CuPy, Dask, or `array-api-strict` tensors directly to `rhumb_inverse`, `rhumb_direct`, `rhumb_distance`, `rhumb_azimuth`, `rhumb_cdist`, `rhumb_pdist`, `rhumb_leg_lengths`, `rhumb_path_length`, `rhumb_intermediate(n_points=...)`, or `Ellipsoid.rhumb_*` for hoisted GPU/TPU/XLA execution and `NaN`-free autodiff through Clenshaw series with zero extra runtime dependencies.
* **GIS `(lon, lat)` vs `dromic` `(lat, lon)` interop note:** `dromic` is strictly **latitude-first `(lat, lon)`**, whereas GeoPandas/Shapely (`shapely.get_coordinates(geom)`) and GeoJSON return **`(x=lon, y=lat)`**. Swap columns (`coords[:, 1], coords[:, 0]`) when passing GIS arrays — strided AoS views stage with zero upfront copies and run within `~3%` of contiguous arrays. Passing `np.ma.MaskedArray` automatically converts masked lanes to `NaN`. See [API & Conventions](https://github.com/that-github-user/dromic/blob/main/docs/conventions.md) for GeoPandas, Pandas, Polars, and Xarray recipes.

## Capabilities

* **61 top-level exports (`dromic.__all__`) + 15-function `dromic.numba` + 16-function `dromic.rust`:** Inverse/direct rhumb & geodesic solvers, distance-only and bearing-only reductions (`rhumb_distance[_scalar]`, `rhumb_azimuth[_scalar]`, `geodesic_distance[_scalar]`, `geodesic_azimuth[_scalar]`), pairwise matrices (`rhumb_cdist`, `rhumb_pdist`, `geodesic_cdist`, `geodesic_pdist`), waypoint interpolation (`rhumb_intermediate`, `geodesic_intermediate`), polylines (`rhumb_leg_lengths`, `rhumb_path_length`, `geodesic_leg_lengths`, `geodesic_path_length`), `geodesic_polygon_area_perimeter`, infinite/segment-clamped cross-track (`geodesic_cross_track[_scalar]`, `rhumb_cross_track[_scalar]`), chord-prefiltered polyline nearest queries (`geodesic_nearest_on_path`, `rhumb_nearest_on_path`), vectorized line/segment intersections (`geodesic_intersect`, `geodesic_segment_intersect`), and unified backend controls (`set_backend`, `get_backend`, `backend`, `DROMIC_BACKEND`).
* **Custom ellipsoids & presets:** Immutable `Ellipsoid(a, f)` / `Ellipsoid.from_inv_f(a, inv_f)` supporting all oblate, spherical (`f == 0` exact Clenshaw-free fast path), and prolate ellipsoids with `|f| <= 0.01`, plus 7 presets (`WGS84`, `GRS80`, `NAD83`, `CLARKE1866`, `FAI_SPHERE`, `MARS`, `MOON`), accelerated across 16K-tiled NumPy (`out=`, `threads=`), packed 29-`float64` Numba (plus `dromic.numba.pack_ellipsoid`), and Array API with `0 ns` overhead on top-level WGS84 functions.
* **Immutable value-type geometry & indexed graph primitives:** `RhumbLine`, `GeodesicLine`, `RhumbPoint`, and `RhumbPointTable` (read-only `(V, 11)` `.state` + lazy thread-safe `(V, 3)` ECEF cache for `*_edges`, hoisted `distance_from`/`inverse_from`/`azimuth_from`, `pdist`, `cdist`, `within_radius`, and `nearest_k`, all with pooled `threads=`) with `.from_inverse(...)`, `.sample_uniform(...)`, value equality/pickling, atomic `_LinesBundle` / `_EllipsoidBundle` dispatch (free-threading safe for Python 3.13t/3.14t), and automatic Numba hooks across all methods.
* **Zero-copy `out=` buffers, `float32`/AoS staging, persistent thread pool & Array API:** `out=` fills preallocated `float64` arrays with aliasing safety; `np.ma.MaskedArray` masks propagate cleanly as `NaN`; a shared lazy bounded persistent thread pool (`dromic._pool`, fork-safe, deadlock-proof, shutdown- and exception-safe) backs `set_rhumb_threads` (`16,384`-element tile-aligned chunks, default threshold `32,768`) and `set_geodesic_threads` (default threshold `16,384`); `with rhumb_backend(...):` isolates Numba scopes per thread or `asyncio` task; `pyproj` is imported lazily (`~50 ms` rhumb-only startup); and `__array_namespace__` dispatches non-NumPy Array API 2023.12 tensors cleanly to GPU/XLA/autodiff.

## Performance

![Speedup of dromic rhumb and geodesic kernels vs raw compiled C across batch sizes](https://raw.githubusercontent.com/that-github-user/dromic/main/docs/assets/batch_speedup_vs_c.svg?v=0.4.0-ci)

![Linux x86_64 CI rhumb and geodesic throughput and same-formula rhumb series speedup](https://raw.githubusercontent.com/that-github-user/dromic/main/docs/assets/rhumb_throughput_comparison.svg?v=0.4.0-ci)

![dromic v0.4.0 speedups over v0.3.0 and exact WGS84 accuracy versus spherical Haversine](https://raw.githubusercontent.com/that-github-user/dromic/main/docs/assets/v04_capabilities_and_haversine.svg?v=0.4.0-ci)

**Engines shown in the charts:** Every curve and bar prefixed with **`dromic`** is `dromic`'s own implementation across coordinated execution engines, compared against external **`Baseline:`** libraries (`pyproj.Geod C` and `PyGeodesy`):
* **`dromic math`** — pure-Python stdlib `math` kernels (`_rhumb_scalar.py`) for scalar (`N = 1`) and tiny 1-D (`N <= 50` inv/dist/azi, `N <= 60` dir) rhumb calls.
* **`dromic rhumb NumPy (1T / 8T pool)`** — L2-cache-tiled (`16,384`-element tile-aligned chunks for both `1T` and persistent-pool multi-threading at `N >= 32,768`), zero-allocation scratch-reusing pure-NumPy vectorized rhumb engine (`_rhumb_numpy.py`), reaching **`49.5 ns/pair` (`20.2 Mpairs/s`, `9.89x` vs raw C)** inverse, **`43.86 ns/pair` (`22.8 Mpairs/s`, faster than textbook 1T NumPy Haversine)** distance, and **`20.7 ns/pair` (`48.3 Mpairs/s`)** on `FAI_SPHERE` at `threads=8` with zero Numba dependency.
* **`dromic rhumb numba (1T AVX2 / 32c)`** — `dromic`'s optional `@numba.njit(fastmath=False, cache=True)` rhumb engine (`_rhumb_numba.py`, plus 15-export `dromic.numba` device submodule) with `TILE=128` AVX2 micro-tiled pure-math kernels (`0 ULP` exact), activating multi-core `numba.prange` by default at `N >= 512` whenever `numba.get_num_threads() > 1`.
* **`dromic geod (1T / 8T C pool)`** — `dromic`'s lazy-loaded latitude-first geodesic engine (`_geodesic.py`) wrapping public `pyproj.Geod` C kernels with persistent-pool GIL-free `threads=` concurrency (default threshold `16,384`), ~67% output-memory reduction for distance/azimuth, streaming `geodesic_pdist`, row-tiled `geodesic_cdist`, vectorized `geodesic_cross_track` / `geodesic_[segment_]intersect`, and Schur-Bow ECEF-prefiltered `geodesic_nearest_on_path`.
* **`dromic Array API`** — zero-dependency hoisted functional Array API 2023.12 backend (`_rhumb_array_api.py`) for JAX (`17.6 ns/pair` XLA CPU), PyTorch CUDA/MPS, CuPy, and Dask.

**Fair comparison notes (AMD64 32-core Windows 11 `v0.4.0` + Linux `x86_64` 4-vCPU & `aarch64` 4-vCPU `v0.4.0` CI; Python 3.12.16, NumPy 2.5.5, pyproj 3.8.0, Numba 0.68.1 `fastmath=False`):**
* **Faster than textbook NumPy Haversine — even in pure NumPy — with `> 10^12x` less WGS84 error:** At `N = 1M–10M` on AMD64, `dromic.rhumb_distance` with `dromic[numba]` `prange` (**`4.01–4.27 ns/pair`**, **`234–249 Mpairs/s`**) is **`10.85x–11.62x` faster** than textbook vectorized NumPy spherical Haversine (`46.35–46.63 ns/pair`), **zero-Numba pure-NumPy `rhumb_distance(threads=8)` (`43.86–44.95 ns/pair`) beats Haversine outright (`1.03x–1.06x`)**, and `geodesic_distance(threads=8)` (`67.09–68.64 ns/pair`) stays within **`1.44x–1.48x`** — eliminating Haversine's **`12.1 km` median / `37.9 km` max** global WGS84 error (and **`555 m` max** even on `0.1–100 km` legs) down to single-digit nanometers. *(On Linux 4-vCPU CI, `rhumb_distance` Numba `prange` beats Haversine `1.72x` on `x86_64` and `1.98x` on `aarch64`; on identical backends, same-formula Numba `prange` Haversine runs at `1.9 ns/pair` vs `4.01 ns/pair` for exact WGS84 rhumb.)*
* **Single-point (`N = 1`) & small batches (`N = 10` to `100`):** Pure-Python stdlib `math` fast paths eliminate NumPy array/ufunc dispatch (`rhumb_distance_scalar` `1.63 µs`, `rhumb_azimuth_scalar` `1.40 µs`, `rhumb_direct_scalar` `2.08 µs`; `geodesic_inverse_scalar` **`0.87 µs`**, `geodesic_direct_scalar` **`0.54 µs`**, `geodesic_cross_track_scalar` **`10.5 µs`**, `geodesic_intersect` **`16.8 µs`** AMD64 / **`8.44 µs`** Linux `x86_64`, `geodesic_segment_intersect` **`6.11 µs`**). Optional `dromic[numba]` reaches **`294 ns`** inv / **`309 ns`** dir / **`261 ns`** dist via top-level `*_scalar`, **`195 ns`** inv / **`217 ns`** dir / **`164 ns`** dist calling `dromic.numba.*_scalar` directly, and **`62.5 ns`** (1T) / **`8.8 ns`** (`prange`) composed inside user `@njit` loops.
* **Single-threaded & zero-Numba multi-threaded batches (`N = 1,000` to `10,000,000`):** Thread-local (`threading.local`) cache-tiled (`16,384` elements) pure NumPy sustains **`78.5–80.8 ns/pair`** (`6.06x–6.44x` vs raw C) on AMD64, **`98.8 ns/pair`** (`10.12 Mpairs/s`, **`7.72x`**) on Linux `x86_64` CI, and **`182.3 ns/pair`** (`5.49 Mpairs/s`, **`4.96x`**) on Linux `aarch64` CI inverse; adding `threads=8` (`16,384`-element tile-aligned chunks on the persistent pool) reaches **`49.5 ns/pair` (`20.2 Mpairs/s`, `9.89x` vs raw C)** inverse, **`43.86 ns/pair`** distance, and **`20.7 ns/pair` (`48.3 Mpairs/s`)** on `FAI_SPHERE` with zero Numba dependency.
* **AVX2 Numba, multi-core `prange` (`N >= 512`), custom ellipsoids, matrices, spatial queries & geodesics:** Strictly `fastmath=False` `TILE=128` AVX2 Numba reaches **`54.1–54.5 ns/pair`** (`1T`) / **`4.01 ns/pair` (`249 Mpairs/s`)** (`32c`) on `rhumb_distance` and **`69.6–69.8 ns/pair`** (`1T`, `7.01x`) / **`5.23 ns/pair` (`191 Mpairs/s`, `93.60x`)** (`32c`) on `rhumb_inverse` (Linux 4-vCPU CI: **`27.5 Mpairs/s` / `21.0x`** `x86_64`, **`26.6 Mpairs/s` / `24.0x`** `aarch64`), with custom `GRS80`/`MARS` at **`5.66–5.70 ns/pair` (`175–177 Mpairs/s`)** and `FAI_SPHERE` at **`4.33 ns/pair` (`231 Mpairs/s`)**. `RhumbPointTable` (`V = 100,000`) answers `within_radius` in **`50 µs`** and `nearest_k(16)` in **`0.287 ms`** (Numba); chord-prefiltered `geodesic_nearest_on_path` / `rhumb_nearest_on_path` scan `5,000` legs in **`0.354 ms`** / **`0.640 ms`**. For geodesics, persistent-pool GIL-free `threads=8` reaches **`72.5–73.1 ns/pair`** (`6.70x–6.74x`) `geodesic_inverse`, **`30.5 ns/pair`** (`5.85x`) `geodesic_direct`, **`67.1 ns/pair`** (`7.30x`) `geodesic_distance`, **`34.8 ms`** streaming `geodesic_pdist(1,000, condensed=True)`, **`13.3 ms`** batch `geodesic_intersect(N=10k)`, and **`26.0 ms`** `geodesic_segment_intersect(N=10k)`.
* **Same-formula Python baselines:** Against `PyGeodesy.RhumbAux(exact=False)` (`808 pairs/s`), `dromic` delivers **`4,205x`** (`dromic.rhumb_inverse_scalar` Numba), **`6,335x`** (`dromic.numba.rhumb_inverse_scalar`), **`15,320x`** (1T NumPy), **`25,008x`** (8T NumPy), and **`236,700x`** (32c Numba `prange`). Against pure-Python Karney WGS84 geodesic solvers (`PyGeodesy.ellipsoidalKarney`, `~22 µs/pair`), `dromic` geodesics are **`~25x`** faster at `N = 1`, **`~44x`** in `1T` batch, and **`~300x–450x`** with `threads=8..32`.

## Accuracy

* **1,200,000 stratified global pairs** (uniform, near-zonal down to `1e-15°`, near-polar up to `90° - 1e-10°`, short-range, antimeridian, trans-oceanic):
  * `rhumb_inverse`: p99 `7.45 nanometers` (`10⁻⁹ m`, not nautical miles; reserve `nmi` for nautical miles), max azimuth error `2.27e-13 deg` (vs `1e-9 deg` target); cross-path parity across scalar, tiny-1D, 16K tile-aligned 1T/MT NumPy, hoisted `1->K`/`K->1`/`(M,1)x(1,K)`, `RhumbPointTable`, `dromic.numba`, `TILE=128` AVX2 Numba serial, and Numba parallel paths is `0 ULP` within the same math library and `<= 25 nanometers` across Linux glibc `libm` vs AVX-512 SIMD.
  * `rhumb_direct`: p99 `12.38 nanometers`, near-polar max `1.30 nanometers`; exact `[-180, 180)` `wrap_lon180` up to `±DBL_MAX` (preserving all 53 mantissa bits); invalid inputs and pole overshoots return `NaN` without raising.
  * `Ellipsoid(a, f)`: nanometer-exact across all oblate, spherical (`f == 0`), and prolate bodies with `|f| <= 0.01` (`WGS84` `<= 27.9`, `GRS80` `<= 22.4`, `CLARKE1866` `<= 18.6`, `MARS` `<= 18.6`, `f = 1/100` `<= 68.9 nanometers` max `s12`), with `0 ULP` parity between 16K-tiled NumPy and packed 29-`float64` Numba.
  * `geodesic_inverse` / `geodesic_direct` / `geodesic_distance` / `geodesic_azimuth`: bit-exact (`0 ULP`) match with `pyproj.Geod(ellps="WGS84")` (forward `azi2`, latitude-first).
  * `geodesic_cross_track` / `rhumb_cross_track` / `geodesic_[segment_]intersect` / `*_nearest_on_path`: `<= 4.5e-9 deg` max geodesic cross-track orthogonality, `<= 3.7e-12 deg` max rhumb cross-track orthogonality (including polar spiral endpoints), `<= 8.7 nanometers` max intersection residual vs `PyGeodesy Intersector`, `0 ULP` `1T == 8T` parity, and provable `0` false pruning on ECEF chord-sagitta prefilters.
  * **Python Array API (`_rhumb_array_api`):** `0 ULP` on `float64` `array-api-strict` (`2023.12`), `~15 nanometers` max diff under XLA `jax.jit`, and `0` `NaN` reverse-mode autodiff gradients across all singular polar, zonal, and coincident edge cases.

## Documentation

* [API & Conventions](https://github.com/that-github-user/dromic/blob/main/docs/conventions.md)
* [Mathematical Derivation & GeographicLib Provenance](https://github.com/that-github-user/dromic/blob/main/docs/derivation.md)
* [Accuracy & Benchmark Report](https://github.com/that-github-user/dromic/blob/main/docs/accuracy.md)
* [Changelog](https://github.com/that-github-user/dromic/blob/main/CHANGELOG.md)

## Licensing & Attribution

Licensed under the [MIT License](https://github.com/that-github-user/dromic/blob/main/LICENSE). Auxiliary latitude series tables and rhumb line formulations are ported from **GeographicLib v2.4** (MIT/X11 License, Copyright Charles F. F. Karney); see [NOTICE](https://github.com/that-github-user/dromic/blob/main/NOTICE) for full attribution and [CITATION.cff](https://github.com/that-github-user/dromic/blob/main/CITATION.cff) for citation metadata.
