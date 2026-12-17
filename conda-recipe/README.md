# conda-forge Recipe for `dromic`

This directory contains ready-to-submit conda-forge recipes for the pure-Python `dromic`
package (`noarch: python`, single runtime dependency `numpy >=2.0`, `python >=3.11`):

- `meta.yaml` — classic `conda-build` format for `conda-forge/staged-recipes`
- `recipe.yaml` — `rattler-build` recipe v1 format for `conda-forge/staged-recipes`

## Submitting to `conda-forge/staged-recipes`

1. Publish the target release (e.g. `v0.9.0`) to PyPI so the source distribution
   `dromic-<version>.tar.gz` is live.
2. Fetch the SHA-256 digest of the PyPI sdist:

   ```bash
   curl -sL https://pypi.org/packages/source/d/dromic/dromic-0.9.0.tar.gz | sha256sum
   ```

   Or on Windows PowerShell:

   ```powershell
   Invoke-WebRequest -Uri https://pypi.org/packages/source/d/dromic/dromic-0.9.0.tar.gz -OutFile dromic-0.9.0.tar.gz
   (Get-FileHash dromic-0.9.0.tar.gz -Algorithm SHA256).Hash.ToLowerInvariant()
   ```

3. Replace `REPLACE_WITH_PYPI_SDIST_SHA256` (and `version`, if needed) in `meta.yaml` or
   `recipe.yaml`.
4. Copy the chosen recipe file into `recipes/dromic/` in a fork of
   `conda-forge/staged-recipes` and open a pull request.
