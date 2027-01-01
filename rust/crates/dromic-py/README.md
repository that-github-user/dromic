# `dromic-rs`

Optional pure-Rust multi-ISA SIMD (AVX-512, AVX2+FMA, ARM NEON, Scalar) and Rayon accelerator backend for [`dromic`](https://pypi.org/project/dromic/), providing native WGS84 and custom-ellipsoid **rhumb line**, **geodesic** (Karney 2013, and one or two geodesics without iteration between two points on the ellipsoids of the Earth), **Karney (2024b) rhumb & geodesic polygon area**, **spatial query**, and **fused geometry** (`geodesic_intersect`, `geodesic_segment_intersect`, `geodesic_intersections_within`, `geodesic_rhumb_[segment_]intersect[ions]`, `cross_track`, `nearest_on_path`) kernels with zero external C/C++ dependencies and zero `pyproj` import when active.

Install via:

```bash
pip install "dromic[rust]"
```

Once installed, `import dromic` **automatically activates the `"rust"` backend** for both rhumb and geodesic operations (`1.7 ms` cold load, zero `pyproj` import):

```python
import dromic

dromic.get_backend()          # "rust"
dromic.get_geodesic_backend() # "rust"
# Override anytime: dromic.set_backend("numpy"), with dromic.backend("numpy"): ...,
# or process-wide via DROMIC_BACKEND=numpy|numba|rust|auto
```

See the [dromic documentation](https://that-github-user.github.io/dromic/) and [repository](https://github.com/that-github-user/dromic) for full API contracts, accuracy reports, and CycloneDX SBOM provenance.
