# `dromic-rs`

Optional pure-Rust multi-ISA SIMD (AVX-512, AVX2+FMA, ARM NEON, Scalar) and Rayon accelerator backend for [`dromic`](https://pypi.org/project/dromic/), providing native WGS84 and custom-ellipsoid **rhumb line**, **Karney (2013) geodesic**, **polygon area**, **spatial query**, and **fused geometry** (`intersect`, `cross_track`, `nearest_on_path`) kernels with zero external C/C++ dependencies and zero `pyproj` import when active.

Install via:

```bash
pip install "dromic[rust]"
```

Enable explicitly in Python:

```python
import dromic

dromic.set_backend("rust")
# or auto-select best installed backend: dromic.set_backend("auto")
# or scoped: with dromic.backend("rust"): ...
# or process-wide via DROMIC_BACKEND=rust
```

See the [dromic documentation](https://that-github-user.github.io/dromic/) and [repository](https://github.com/that-github-user/dromic) for full API contracts, accuracy reports, and CycloneDX SBOM provenance.
