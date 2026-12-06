<h1 align="center">dromic</h1>

<p align="center">
  <strong>Fast, accurate, vectorized WGS84 rhumb line (loxodrome) and ellipsoidal geodesic (orthodrome) calculations for Python</strong>
</p>

<p align="center">
  <a href="https://github.com/that-github-user/dromic/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/that-github-user/dromic/ci.yml?branch=main&style=for-the-badge&label=CI" alt="CI"></a>
  <a href="https://pypi.org/project/dromic/"><img src="https://img.shields.io/pypi/v/dromic?style=for-the-badge&label=PyPI" alt="PyPI"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%2B-3776ab?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="https://github.com/that-github-user/dromic/blob/main/LICENSE"><img src="https://img.shields.io/github/license/that-github-user/dromic?style=for-the-badge" alt="License"></a>
  <a href="https://github.com/that-github-user/dromic/releases"><img src="https://img.shields.io/github/v/release/that-github-user/dromic?style=for-the-badge&include_prereleases&label=version" alt="Version"></a>
  <a href="https://github.com/that-github-user/dromic/pulls"><img src="https://img.shields.io/badge/PRs-welcome-brightgreen?style=for-the-badge" alt="PRs Welcome"></a>
</p>

`dromic` provides exact WGS84 **rhumb line** (loxodrome) and **ellipsoidal geodesic** (orthodrome) course, distance, interpolation, polyline, polygon, and signed cross-track calculations in Python — engineered for both low-latency single-point (`N = 1`) inner loops and high-throughput vectorized (`N = 10^3` to `10^7`) workloads.

Unlike spherical great-circle approximations (such as Haversine, which err by up to `0.56%` on WGS84), `dromic` achieves nanometer-level ellipsoidal accuracy with strict supply-chain auditability: pure-Python `py3-none-any` wheel, zero compiled extensions of its own, two runtime dependencies (`numpy`, `pyproj`), permissive MIT/BSD licenses, and readable source.

## Why `dromic`?

| Feature | `dromic` | `pyproj.Geod` | `geopy` / `geographiclib` | `PyGeodesy` |
| :--- | :---: | :---: | :---: | :---: |
| **Latitude-first `(lat, lon)` API** | Yes | No (`lon, lat`) | Yes | Yes |
| **Exact WGS84 ellipsoidal geodesics** | Yes (C-backed + `threads=`) | Yes (`1T` C) | Yes (pure Python) | Yes (pure Python) |
| **Exact WGS84 rhumb lines (loxodromes)** | Yes (vectorized + Numba) | No | No | Yes (scalar) |
| **Signed geodesic cross-track (`xtd, atd`)** | Yes (scalar + batch) | No | No | Partial |
| **Vectorized `10^6`-pair throughput** | `7–212 M/s` | `1–3 M/s` (`1T`) | `~0.04 M/s` (loop) | `~0.001–0.05 M/s` |
| **Batch `NaN` isolation (never raises mid-batch)** | Yes | Partial | No | No |
| **Preallocated `out=` & `float32`/AoS zero-copy** | Yes | No | No | No |

## Installation

```bash
pip install dromic
# Optional Numba acceleration (strictly fastmath=False):
pip install "dromic[numba]"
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

# Vectorized NumPy broadcasting (returns float64 ndarrays)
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

## Capabilities

* **37 public exports (`dromic.__all__`)** covering inverse/direct rhumb & geodesic solvers, distance-only and bearing-only reductions (`rhumb_distance[_scalar]`, `rhumb_azimuth[_scalar]`, `geodesic_distance[_scalar]`, `geodesic_azimuth[_scalar]`), waypoint interpolation (`rhumb_intermediate`, `geodesic_intermediate`), polylines (`rhumb_leg_lengths`, `rhumb_path_length`, `geodesic_leg_lengths`, `geodesic_path_length`), `geodesic_polygon_area_perimeter`, and signed `geodesic_cross_track[_scalar]`.
* **Immutable value-type geometry primitives:** `RhumbLine`, `GeodesicLine`, and `RhumbPoint` support `.from_inverse(...)`, `.sample_uniform(...)`, value `__eq__`/`__hash__`/`__repr__`, compact `__reduce__` pickling, and automatic Numba dispatch on `RhumbLine`/`RhumbPoint`.
* **Zero-copy `out=` buffers, `float32`/AoS staging, and thread/task-scoped backends:** `out=` fills preallocated `float64` arrays with aliasing safety; `float32` and strided AoS inputs avoid full upfront `float64` copies; `with rhumb_backend(...):` isolates backend settings per thread or `asyncio` task via `contextvars`; and `set_geodesic_threads` / `threads=` enables GIL-free multi-threaded `pyproj.Geod` batches.

## Performance

![Speedup of dromic rhumb and geodesic kernels vs raw compiled C across batch sizes](https://raw.githubusercontent.com/that-github-user/dromic/main/docs/assets/batch_speedup_vs_c.svg)

![Linux x86_64 CI rhumb and geodesic throughput and same-formula rhumb series speedup](https://raw.githubusercontent.com/that-github-user/dromic/main/docs/assets/rhumb_throughput_comparison.svg)

**Fair comparison notes (AMD64 32-core Windows 11 + Linux `x86_64` CI `ubuntu-24.04` 2-vCPU; Python 3.12.16, NumPy 2.5.5, pyproj 3.8.0):**
* **Single-point (`N = 1`) & small batches (`N <= 40`):** Pure-Python stdlib `math` fast paths eliminate NumPy array/ufunc dispatch (`rhumb_inverse` **`1.85 µs`** AMD64 / **`2.90 µs`** Linux CI, `rhumb_direct` **`2.22 µs`** AMD64 / **`3.92 µs`** Linux CI, `rhumb_distance_scalar` **`1.80 µs`** AMD64 / **`2.51 µs`** Linux CI; `geodesic_inverse` **`0.89 µs`** AMD64 / **`1.63 µs`** Linux CI, `geodesic_direct` **`0.56 µs`** AMD64 / **`0.89 µs`** Linux CI, `geodesic_cross_track_scalar` **`11.1 µs`** AMD64 / **`9.07 µs`** Linux CI). Optional lazy `dromic[numba]` (`fastmath=False, cache=True`) reaches **`292 ns`** AMD64 / **`485–497 ns`** Linux CI inverse (`2.3x` AMD64 / `2.69x` Linux CI vs raw scalar C `pyproj.Geod.inv`), **`328 ns`** AMD64 / **`541–553 ns`** Linux CI direct (`1.11x–1.13x`), and **`258 ns`** AMD64 / **`399 ns`** Linux CI `rhumb_distance_scalar`. Precomputed `RhumbPoint.distance_to` (**`1.10 µs`** oblique / **`611 ns`** meridional math; **`612 ns`** / **`587 ns`** Numba AMD64; **`887 ns`** meridional math Linux CI), `RhumbLine.position_scalar` (**`1.50 µs`** math / **`649 ns`** Numba), and `GeodesicLine.position_scalar` (**`495 ns`**) accelerate inner loops further.
* **Single-threaded batch evaluation (`N = 1,000` to `10,000,000`, 1T):** Thread-local (`threading.local`) cache-tiled (`16,384` elements) scratch-reusing pure NumPy sustains **`77.0 ns/pair`** (`13.0 Mpairs/s`, **`6.70x`** vs raw C) on AMD64 and **`130.8 ns/pair`** (`7.64 Mpairs/s`, **`7.38x`** vs raw C) on Linux `x86_64` CI inverse, **`116.1 ns/pair`** (`8.61 Mpairs/s`, **`1.60x`**) AMD64 / **`177.5 ns/pair`** (`5.63 Mpairs/s`, **`2.00x`**) Linux CI direct, and **`66.4 ns/pair`** (`15.1 Mpairs/s`, **`7.53x`**) AMD64 / **`110.1 ns/pair`** (`9.08 Mpairs/s`, **`8.82x`**) Linux CI `rhumb_distance` — matching or beating single-threaded Numba (`79.0 ns` AMD64 / `170.1 ns` Linux CI inv; `119.8 ns` AMD64 / `189.6 ns` Linux CI dir; `60.7 ns` AMD64 / `125.9 ns` Linux CI `rhumb_distance`). Single-threaded `dromic.geodesic_*` matches raw `pyproj.Geod` C at **`0.98x–1.01x`** (`~0–2%` wrapper overhead) while cutting output memory by ~67% on `geodesic_distance` and `geodesic_azimuth`.
* **Multi-core batch evaluation (Numba `prange` at `N >= 2,048` & GIL-free geodesic `threads=`):** Strictly `fastmath=False` multi-core `numba.prange` activates by default at `N >= 2,048` (`N = 10,000` reaches **`12.0 ns/pair` / `40.7x`** inv and **`15.5 ns/pair` / `12.1x`** dir on 32-core AMD64), scaling at `N = 10M` to **`6.1 ns/pair`** (`165 Mpairs/s`, **`85.0x`** vs raw C) inv / **`7.4 ns/pair`** (`135 Mpairs/s`, **`25.2x`**) dir on 32-core AMD64 (`rhumb_distance` hits **`4.7 ns/pair`**, **`212 Mpairs/s`**, **`106x`** at 1M) and **`107.5 ns/pair`** (`9.31 Mpairs/s`, **`8.99x`**) inv / **`141.0 ns/pair`** (`7.09 Mpairs/s`, **`2.52x`**) dir on 2-vCPU Linux CI (`rhumb_distance` hits **`87.7 ns/pair`**, **`11.4 Mpairs/s`**, **`11.07x`** at 1M). For geodesics, GIL-free `threads=8` at `N = 1M–10M` reaches **`74.0–75.4 ns/pair`** (`13.3–13.5 Mpairs/s`, **`6.52x–6.65x`**) `geodesic_inverse`, **`31.1–31.3 ns/pair`** (`32.0–32.2 Mpairs/s`, **`5.78x–5.85x`**) `geodesic_direct`, and **`68.1 ns/pair`** (`14.7 Mpairs/s`, **`7.20x`**) `geodesic_distance` on 32-core AMD64 (`threads=32` reaches **`11.6x`** inv / **`8.2x`** dir / **`12.9x`** dist; `1.47x–1.51x` on 2-vCPU Linux CI).
* **Same-formula Python baselines:** Against `PyGeodesy.RhumbAux(exact=False)` (Karney's identical $O(n^6)$ auxiliary-latitude rhumb series for scalar pure-Python ergonomics, `808 pairs/s`), `dromic` delivers **`670x`** (pure-Python `math` scalar, `N = 1`), **`4,237x`** (Numba scalar, `N = 1`), **`15,710x`** (single-threaded NumPy, `N = 1M`), **`15,321x`** (single-threaded Numba, `N = 1M`), and **`196,500x`** (32-core Numba `prange`, `N = 1M`). Against pure-Python Karney WGS84 geodesic solvers (`PyGeodesy.ellipsoidalKarney`, `~22 µs/pair`), `dromic` geodesics are **`~24x`** faster at `N = 1`, **`~44x`** faster in `1T` batch, and **`~300x–518x`** faster with `threads=8..32`.

## Accuracy

* **1,200,000 stratified global pairs** (uniform, near-zonal down to `1e-15°`, near-polar up to `90° - 1e-10°`, short-range, antimeridian, trans-oceanic):
  * `rhumb_inverse`: p99 `7.45 nanometers` (`10⁻⁹ m`, not nautical miles; reserve `nmi` for nautical miles), max azimuth error `2.27e-13 deg` (vs `1e-9 deg` target); cross-path parity across scalar, tiny-1D, 16K-chunk NumPy, hoisted `1->K`/`K->1`/`(M,1)x(1,K)`, Numba serial, and Numba parallel paths is `0 ULP` within the same math library and `<= 25 nanometers` across Linux glibc `libm` vs AVX-512 SIMD.
  * `rhumb_direct`: p99 `12.38 nanometers`, near-polar max `1.30 nanometers`; exact `[-180, 180)` `wrap_lon180` up to `±DBL_MAX` (preserving all 53 mantissa bits); invalid inputs and pole overshoots return `NaN` without raising.
  * `geodesic_inverse` / `geodesic_direct` / `geodesic_distance` / `geodesic_azimuth`: bit-exact (`0 ULP`) match with `pyproj.Geod(ellps="WGS84")` (forward `azi2`, latitude-first).
  * `geodesic_cross_track`: `<= 4.5e-9 deg` max intercept orthogonality error across 10,000 global random legs (including near-antipodal and polar overflight).

## Documentation

* [API & Conventions](https://github.com/that-github-user/dromic/blob/main/docs/conventions.md)
* [Mathematical Derivation & GeographicLib Provenance](https://github.com/that-github-user/dromic/blob/main/docs/derivation.md)
* [Accuracy & Benchmark Report](https://github.com/that-github-user/dromic/blob/main/docs/accuracy.md)
* [Changelog](https://github.com/that-github-user/dromic/blob/main/CHANGELOG.md)

## Licensing & Attribution

Licensed under the [MIT License](https://github.com/that-github-user/dromic/blob/main/LICENSE). Auxiliary latitude series tables and rhumb line formulations are ported from **GeographicLib v2.4** (MIT/X11 License, Copyright Charles F. F. Karney); see [NOTICE](https://github.com/that-github-user/dromic/blob/main/NOTICE) for full attribution and [CITATION.cff](https://github.com/that-github-user/dromic/blob/main/CITATION.cff) for citation metadata.
