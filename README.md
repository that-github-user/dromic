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
| **Pairwise matrices (`*_cdist`, symmetric `*_pdist`) & `RhumbPointTable`** | Yes (`200–667 M/s` Numba) | No | No | No |
| **Cross-track (`clamp=True`), `geodesic_nearest_on_path` & `geodesic_intersect`** | Yes (geodesic + rhumb) | No | No | Partial |
| **Composable `@njit` device kernels (`dromic.numba`) & GPU/Autodiff Array API** | Yes (`0` extra deps) | No | No | No |
| **Vectorized `10^6`-pair throughput** | `7–210 M/s` | `1–3 M/s` (`1T`) | `~0.04 M/s` (loop) | `~0.001–0.05 M/s` |
| **Batch `NaN` isolation (incl. `MaskedArray`) & `out=` / `float32` zero-copy** | Yes | Partial | No | No |

## Installation

```bash
pip install dromic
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

### `v0.3.0`: Pairwise Matrices, Indexed Graphs, Custom Ellipsoids & Geometry

```python
import numpy as np
import dromic

# Symmetric pairwise distance matrices (condensed=True halves RAM)
pts = np.array([[36.85, -76.29], [50.80, -1.09], [35.68, 139.69], [-33.86, 151.21]])
r_mat = dromic.rhumb_pdist(pts)  # (4, 4) symmetric matrix
g_cond = dromic.geodesic_pdist(pts, condensed=True)  # length 6 upper triangle

# Indexed graph vertex table (packed (V, 11) read-only state for edges & 1->K relaxation)
tbl = dromic.RhumbPointTable(pts[:, 0], pts[:, 1])
edge_dists = tbl.distance_edges([0, 1, 2], [1, 2, 3])
nbr_dists = tbl.distance_from(0, [1, 2, 3])

# Custom ellipsoids & presets (|f| <= 0.01 nanometer-exact; f == 0 exact spherical fast path)
_, s_grs80 = dromic.GRS80.rhumb_inverse(0.0, 0.0, 0.0, 1.0)
_, s_mars = dromic.MARS.rhumb_inverse(0.0, 0.0, 0.0, 1.0)

# Clamped cross-track, nearest leg on polyline, rhumb cross-track & geodesic intersection
xtd_seg, atd_seg = dromic.geodesic_cross_track(0.0, 0.0, 0.0, 10.0, 1.0, -2.0, clamp=True)
leg_idx, path_xtd, path_atd = dromic.geodesic_nearest_on_path(
    [0.0, 0.0, 1.0], [0.0, 2.0, 2.0], 0.5, 1.0
)
rxtd, ratd = dromic.rhumb_cross_track(0.0, 0.0, 0.0, 10.0, -1.0, 5.0, clamp=True)
ix_lat, ix_lon, s1, s2 = dromic.geodesic_intersect(0.0, 0.0, 45.0, 0.0, 2.0, 315.0)
```

* **Composable `@numba.njit` device kernels (`dromic.numba`):** Import `dromic.numba` to call `rhumb_inverse_scalar`, `rhumb_direct_scalar`, `rhumb_distance_scalar`, `rhumb_azimuth_scalar`, and packed `RhumbLine`/`RhumbPoint`/`RhumbPointTable.state` kernels directly inside your own `@numba.njit` loops with zero Python-to-JIT FFI overhead.
* **Zero-dependency Python Array API (`__array_namespace__`):** Pass JAX, PyTorch (CPU/CUDA/MPS), CuPy, Dask, or `array-api-strict` tensors directly to `rhumb_inverse`, `rhumb_direct`, `rhumb_distance`, or `rhumb_azimuth` for native GPU/TPU/XLA execution and `NaN`-free autodiff through Clenshaw series with zero extra runtime dependencies.
* **GIS `(lon, lat)` vs `dromic` `(lat, lon)` interop note:** `dromic` is strictly **latitude-first `(lat, lon)`**, whereas GeoPandas/Shapely (`shapely.get_coordinates(geom)`) and GeoJSON return **`(x=lon, y=lat)`**. Swap columns (`coords[:, 1], coords[:, 0]`) when passing GIS arrays — strided AoS views stage with zero upfront copies and run within `~3%` of contiguous arrays. Passing `np.ma.MaskedArray` automatically converts masked lanes to `NaN`. See [API & Conventions](https://github.com/that-github-user/dromic/blob/main/docs/conventions.md) for GeoPandas, Pandas, Polars, and Xarray recipes.

## Capabilities

* **56 top-level exports (`dromic.__all__`) + 10-function `dromic.numba` device submodule:** Inverse/direct rhumb & geodesic solvers, distance-only and bearing-only reductions (`rhumb_distance[_scalar]`, `rhumb_azimuth[_scalar]`, `geodesic_distance[_scalar]`, `geodesic_azimuth[_scalar]`), pairwise matrices (`rhumb_cdist`, `rhumb_pdist`, `geodesic_cdist`, `geodesic_pdist`), waypoint interpolation (`rhumb_intermediate`, `geodesic_intermediate`), polylines (`rhumb_leg_lengths`, `rhumb_path_length`, `geodesic_leg_lengths`, `geodesic_path_length`), `geodesic_polygon_area_perimeter`, infinite/segment-clamped cross-track (`geodesic_cross_track[_scalar]`, `rhumb_cross_track[_scalar]`), `geodesic_nearest_on_path`, and `geodesic_intersect`.
* **Custom ellipsoids & presets:** Immutable `Ellipsoid(a, f)` / `Ellipsoid.from_inv_f(a, inv_f)` supporting all oblate, spherical (`f == 0` exact fast path), and prolate ellipsoids with `|f| <= 0.01`, plus 7 presets (`WGS84`, `GRS80`, `NAD83`, `CLARKE1866`, `FAI_SPHERE`, `MARS`, `MOON`) with `0 ns` overhead on top-level WGS84 functions.
* **Immutable value-type geometry & indexed graph primitives:** `RhumbLine`, `GeodesicLine`, `RhumbPoint`, and `RhumbPointTable` (read-only `(V, 11)` `.state` for indexed edges & `1 -> K` neighbor relaxation) with `.from_inverse(...)`, `.sample_uniform(...)`, value equality/pickling, atomic `_LinesBundle` dispatch (free-threading safe for Python 3.13t/3.14t), and automatic Numba hooks across all methods including `RhumbPoint.azimuth_to`.
* **Zero-copy `out=` buffers, `float32`/AoS staging, multi-threading & Array API:** `out=` fills preallocated `float64` arrays with aliasing safety; `np.ma.MaskedArray` masks propagate cleanly as `NaN`; `set_rhumb_threads` / `threads=` unlocks GIL-free multi-threaded pure-NumPy rhumb batches (`65,536`-element chunks); `set_geodesic_threads` / `threads=` enables GIL-free `pyproj.Geod` threading; `with rhumb_backend(...):` isolates Numba scopes per thread or `asyncio` task; `pyproj` is imported lazily (`~50 ms` rhumb-only startup); and `__array_namespace__` dispatches non-NumPy Array API 2023.12 tensors cleanly to GPU/XLA/autodiff.

## Performance

![Speedup of dromic rhumb and geodesic kernels vs raw compiled C across batch sizes](https://raw.githubusercontent.com/that-github-user/dromic/main/docs/assets/batch_speedup_vs_c.svg)

![Linux x86_64 CI rhumb and geodesic throughput and same-formula rhumb series speedup](https://raw.githubusercontent.com/that-github-user/dromic/main/docs/assets/rhumb_throughput_comparison.svg)

**Engines shown in the charts:** Every curve and bar prefixed with **`dromic`** is `dromic`'s own implementation across coordinated execution engines, compared against external **`Baseline:`** libraries (`pyproj.Geod C` and `PyGeodesy`):
* **`dromic math`** — pure-Python stdlib `math` kernels (`_rhumb_scalar.py`) for scalar (`N = 1`) and tiny 1-D (`N <= 40`) rhumb calls.
* **`dromic rhumb NumPy (1T / threads=)`** — L2-cache-tiled (`16,384`-element 1T / `65,536`-element multi-threaded), zero-allocation scratch-reusing pure-NumPy vectorized rhumb engine (`_rhumb_numpy.py`), reaching **`24.2 ns/pair` (`41.3 Mpairs/s`, `3.19x`)** at `threads=8` with zero Numba dependency.
* **`dromic rhumb numba (1T / multi-core)`** — `dromic`'s optional `@numba.njit(fastmath=False, cache=True)` rhumb engine (`_rhumb_numba.py`, plus public `dromic.numba` device kernels), activating multi-core `numba.prange` by default at `N >= 512` whenever `numba.get_num_threads() > 1`.
* **`dromic geod (1T / 8T C)`** — `dromic`'s lazy-loaded latitude-first geodesic engine (`_geodesic.py`) wrapping public `pyproj.Geod` C kernels with GIL-free `threads=` concurrency, ~67% output-memory reduction for distance/azimuth, vectorized batch `geodesic_cross_track`, and symmetric `geodesic_pdist`.
* **`dromic Array API`** — zero-dependency functional Array API 2023.12 backend (`_rhumb_array_api.py`) for JAX (`17.6 ns/pair` XLA CPU), PyTorch CUDA/MPS, CuPy, and Dask.

**Fair comparison notes (AMD64 32-core Windows 11 + Linux `x86_64` 2-vCPU & `aarch64` 4-vCPU CI; Python 3.12.16, NumPy 2.5.5, pyproj 3.8.0):**
* **Faster than textbook NumPy Haversine with `> 10^12x` less WGS84 error:** At `N = 1M–10M` on AMD64, `dromic.rhumb_distance` with `dromic[numba]` `prange` (`4.4–4.6 ns/pair`) is **`10.4x–10.9x` faster** than textbook vectorized NumPy spherical Haversine (`47.8–48.1 ns/pair`), while pure single-threaded NumPy (`64–65 ns/pair`) and `geodesic_distance(threads=8)` (`69.2 ns/pair`) stay within **`1.35x–1.45x`** — eliminating Haversine's **`12.1 km` median / `37.9 km` max** global WGS84 error (and **`555 m` max** even on `0.1–100 km` legs) down to single-digit nanometers. *(On identical backends, same-formula Numba `prange` Haversine runs at `1.9 ns/pair` vs `4.4 ns/pair` for exact WGS84 rhumb.)*
* **Single-point (`N = 1`) & small batches (`N = 10` to `100`):** Pure-Python stdlib `math` fast paths eliminate NumPy array/ufunc dispatch (`rhumb_inverse_scalar` **`1.67 µs`** AMD64 / **`2.68–2.90 µs`** Linux CI, `rhumb_direct_scalar` **`1.96 µs`** AMD64 / **`3.32–3.92 µs`** Linux CI, `rhumb_distance_scalar` **`1.55 µs`** AMD64 / **`2.48–2.51 µs`** Linux CI; `geodesic_inverse_scalar` **`0.84 µs`**, `geodesic_direct_scalar` **`0.52 µs`**, `geodesic_cross_track_scalar` **`10.5 µs`**, `rhumb_cross_track_scalar` **`~19 µs`**, `geodesic_intersect` **`~154 µs`** = `1,132x` faster than `PyGeodesy Intersector`). Optional `dromic[numba]` reaches **`274 ns`** inv / **`295 ns`** dir / **`242 ns`** dist at `N = 1`, and composing directly via `dromic.numba` inside user `@njit` loops drops latency further to **`62.5 ns`** (1T) / **`8.8 ns`** (`prange`) — **`5.1x–36x`** faster than Python-to-JIT FFI.
* **Single-threaded & zero-Numba multi-threaded batches (`N = 1,000` to `10,000,000`):** Thread-local (`threading.local`) cache-tiled (`16,384` elements) pure NumPy sustains **`75.4 ns/pair`** (`13.3 Mpairs/s`, **`6.41x`** vs raw C) on AMD64, **`130.8 ns/pair`** (`7.64 Mpairs/s`, **`7.38x`**) on Linux `x86_64` CI, and **`184.3 ns/pair`** (`5.43 Mpairs/s`, **`4.90x`**) on Linux `aarch64` CI inverse; adding `threads=8` (`65,536`-element chunks) reaches **`24.2 ns/pair` (`41.3 Mpairs/s`, `3.19x`, `0 ULP`)** with zero Numba dependency.
* **Multi-core Numba `prange` (`N >= 512`), matrices, indexed graphs & multi-threaded geodesics:** Strictly `fastmath=False` `numba.prange` scales at `N = 10M` to **`5.6 ns/pair`** (`179 Mpairs/s`, **`86.5x`**) inv / **`5.9 ns/pair`** (`170 Mpairs/s`, **`30.2x`**) dir on 32-core AMD64 (`rhumb_distance` **`4.8 ns/pair`**, **`210 Mpairs/s`**; symmetric `rhumb_pdist` **`1.50 ns/cell`**, **`667 M effective cells/s`**; `RhumbPointTable.distance_edges` **`4.96 ns/edge`**, **`202 M edges/s`**). For geodesics, GIL-free `threads=8` reaches **`72.7 ns/pair`** (`6.65x`) `geodesic_inverse`, **`30.9 ns/pair`** (`5.75x`) `geodesic_direct`, **`67.9 ns/pair`** (`7.12x`) `geodesic_distance`, and **`2.0x–2.25x`** faster symmetric `geodesic_pdist`.
* **Same-formula Python baselines:** Against `PyGeodesy.RhumbAux(exact=False)` (`808 pairs/s`), `dromic` delivers **`739x`** (pure-Python `math` scalar), **`4,511x`** (Numba scalar), **`16,330x`** (1T NumPy), and **`219,400x`** (32c Numba `prange`). Against pure-Python Karney WGS84 geodesic solvers (`PyGeodesy.ellipsoidalKarney`, `~22 µs/pair`), `dromic` geodesics are **`~26x`** faster at `N = 1`, **`~44x`** in `1T` batch, and **`~300x–450x`** with `threads=8..32`.

## Accuracy

* **1,200,000 stratified global pairs** (uniform, near-zonal down to `1e-15°`, near-polar up to `90° - 1e-10°`, short-range, antimeridian, trans-oceanic):
  * `rhumb_inverse`: p99 `7.45 nanometers` (`10⁻⁹ m`, not nautical miles; reserve `nmi` for nautical miles), max azimuth error `2.27e-13 deg` (vs `1e-9 deg` target); cross-path parity across scalar, tiny-1D, 16K/64K NumPy, hoisted `1->K`/`K->1`/`(M,1)x(1,K)`, `RhumbPointTable`, `dromic.numba`, Numba serial, and Numba parallel paths is `0 ULP` within the same math library and `<= 25 nanometers` across Linux glibc `libm` vs AVX-512 SIMD.
  * `rhumb_direct`: p99 `12.38 nanometers`, near-polar max `1.30 nanometers`; exact `[-180, 180)` `wrap_lon180` up to `±DBL_MAX` (preserving all 53 mantissa bits); invalid inputs and pole overshoots return `NaN` without raising.
  * `Ellipsoid(a, f)`: nanometer-exact across all oblate, spherical (`f == 0`), and prolate bodies with `|f| <= 0.01` (`WGS84` `<= 27.9`, `GRS80` `<= 22.4`, `CLARKE1866` `<= 18.6`, `MARS` `<= 18.6`, `f = 1/100` `<= 68.9 nanometers` max `s12`).
  * `geodesic_inverse` / `geodesic_direct` / `geodesic_distance` / `geodesic_azimuth`: bit-exact (`0 ULP`) match with `pyproj.Geod(ellps="WGS84")` (forward `azi2`, latitude-first).
  * `geodesic_cross_track` / `rhumb_cross_track` / `geodesic_intersect`: `<= 4.5e-9 deg` max geodesic cross-track orthogonality, `<= 3.7e-12 deg` max rhumb cross-track orthogonality, and `<= 8.7 nanometers` max intersection residual vs `PyGeodesy Intersector`.
  * **Python Array API (`_rhumb_array_api`):** `0 ULP` on `float64` `array-api-strict` (`2023.12`), `~15 nanometers` max diff under XLA `jax.jit`, and `0` `NaN` autodiff gradients across all singular edge cases.

## Documentation

* [API & Conventions](https://github.com/that-github-user/dromic/blob/main/docs/conventions.md)
* [Mathematical Derivation & GeographicLib Provenance](https://github.com/that-github-user/dromic/blob/main/docs/derivation.md)
* [Accuracy & Benchmark Report](https://github.com/that-github-user/dromic/blob/main/docs/accuracy.md)
* [Changelog](https://github.com/that-github-user/dromic/blob/main/CHANGELOG.md)

## Licensing & Attribution

Licensed under the [MIT License](https://github.com/that-github-user/dromic/blob/main/LICENSE). Auxiliary latitude series tables and rhumb line formulations are ported from **GeographicLib v2.4** (MIT/X11 License, Copyright Charles F. F. Karney); see [NOTICE](https://github.com/that-github-user/dromic/blob/main/NOTICE) for full attribution and [CITATION.cff](https://github.com/that-github-user/dromic/blob/main/CITATION.cff) for citation metadata.
