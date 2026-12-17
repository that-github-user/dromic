# Contributing to `dromic`

Contributions, bug reports, and pull requests are welcome. Please review our
[Code of Conduct](CODE_OF_CONDUCT.md) and [Security Policy](SECURITY.md) before
participating.

- **Bug reports & feature requests:** open an issue using the templates in
  [`.github/ISSUE_TEMPLATE/`](.github/ISSUE_TEMPLATE/).
- **Pull requests:** follow the checklist in
  [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md).
- **Runnable examples:** see [`examples/`](examples/) for end-to-end scripts.

## Development Setup

```bash
git clone https://github.com/that-github-user/dromic.git
cd dromic
python -m pip install --upgrade pip hatchling
python -m pip install -e ".[dev,numba]"  # add ",rust" to test/benchmark optional dromic[rust]
```

## Required Quality & Verification Gates

Before opening a pull request, run the full local verification suite:

```bash
ruff check src tests scripts benchmarks examples
ruff format --check src tests scripts benchmarks examples
mypy --strict src/dromic
python -O scripts/derive_coeffs.py --check
pytest --doctest-modules src/dromic --ignore=src/dromic/rust.py -v  # drop --ignore with dromic[rust]
pytest -v
```

If you update benchmark data or SVG chart styling in `scripts/generate_charts.py`, regenerate and overlap-check the charts:

```bash
python scripts/generate_charts.py
```

## Design Invariants

Please preserve these core invariants in all contributions:

1. **Conventions:** Latitude first `(lat, lon)` in every public signature; degrees in/out; distances in meters; forward azimuths clockwise from true North in `[0, 360)`; output longitudes wrapped cleanly to `[-180, 180)`; canonical `+0.0`; `NaN` batch isolation (never raise mid-batch on domain-invalid coordinates).
2. **Geodesic Architecture:** Core pure-Python/NumPy geodesics (`"numpy"`, zero `pyproj` required) and pure-functional Array API geodesics implement Karney (2013) natively in `src/dromic/_geodesic_numpy.py` and `src/dromic/_geodesic_array_api.py`. Optional `"pyproj"` parity mode (`dromic[pyproj]`) delegates strictly to public `pyproj.Geod` APIs (zero private `pyproj._geod` calls). Optional native Rust mode (`set_backend("rust")` / `dromic[rust]`) executes geodesics and fused geometry natively in pure-Rust `dromic-core::geodesic` and `dromic-core::geometry` (MIT-licensed GeographicLib v2.4 Karney 2013 port) with zero `pyproj` import.
3. **Numba IEEE 754 Discipline:** Every `@numba.njit` function in `src/dromic/_rhumb_numba.py` must keep `fastmath=False, cache=True` and avoid `inline="always"` (to prevent cold JIT compile-time bloat).
4. **Pure-Python Supply Chain:** Keep the core `dromic` wheel strictly `py3-none-any` with zero compiled extensions of its own (optional compiled acceleration lives in the separate `dromic-rs` companion package), zero production `assert` statements in `src/dromic/`, and no new runtime dependencies without prior discussion in an issue.
5. **Clear Accuracy Units:** Always spell out `nanometers` (`10⁻⁹ m`) in documentation and charts rather than using the two-letter abbreviation, reserving `nmi` for nautical miles.
