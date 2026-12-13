# `dromic-rs`

Optional multi-ISA SIMD (AVX-512, AVX2+FMA, ARM NEON, Scalar) and Rayon accelerator backend for [`dromic`](https://pypi.org/project/dromic/).

Install via:

```bash
pip install "dromic[rust]"
```

Enable explicitly in Python:

```python
import dromic

dromic.set_backend("rust")
# or scoped: with dromic.backend("rust"): ...
# or process-wide via DROMIC_BACKEND=rust
```

See the [dromic repository](https://github.com/that-github-user/dromic) for full documentation, accuracy reports, and CycloneDX SBOM provenance.
