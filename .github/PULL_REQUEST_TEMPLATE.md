## Summary

<!-- Briefly describe what this PR changes and why. -->

Fixes #

## Checklist

- [ ] Preserves core conventions: `(lat, lon)` order, degrees in/out, meters, `[0, 360)` azimuths, `[-180, 180)` wrapped longitudes, `NaN` batch isolation.
- [ ] Core `dromic` remains pure Python (`py3-none-any`) with a single runtime dependency (`numpy>=2.0`) and zero production `assert` statements in `src/dromic/`.
- [ ] Documentation and comments spell out `nanometers` rather than using the two-letter abbreviation (`nmi` is reserved for nautical miles).
- [ ] Added or updated tests covering the change (including edge cases / NaN / custom ellipsoids where applicable).
- [ ] Local verification passes:
  - [ ] `ruff check src tests scripts benchmarks examples`
  - [ ] `ruff format --check src tests scripts benchmarks examples`
  - [ ] `mypy --strict src/dromic`
  - [ ] `pytest -q` (and `DROMIC_BACKEND=numpy pytest -q` if backend-sensitive)
  - [ ] Rust checks (`cargo test -p dromic-core`, `cargo clippy --workspace --all-targets -- -D warnings`) if Rust code was touched.
