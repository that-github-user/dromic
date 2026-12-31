# conda-forge Recipe for `dromic`

This directory contains conda-forge recipes for the pure-Python `dromic`
package (`noarch: python`, single runtime dependency `numpy >=2.0`, `python >=3.11`):

- `recipe.yaml` — `rattler-build` recipe v1 format (**required** for new submissions to `conda-forge/staged-recipes`)
- `meta.yaml` — legacy `conda-build` v0 format (kept for reference only)

## Submitting to `conda-forge/staged-recipes`

1. Verify the target release (e.g. `1.1.0`) is live on PyPI and that `sha256` matches the
   published sdist:

   ```bash
   curl -sL https://pypi.org/packages/source/d/dromic/dromic-1.1.0.tar.gz | sha256sum
   ```

   Or on Windows PowerShell:

   ```powershell
   Invoke-WebRequest -Uri https://pypi.org/packages/source/d/dromic/dromic-1.1.0.tar.gz -OutFile dromic-1.1.0.tar.gz
   (Get-FileHash dromic-1.1.0.tar.gz -Algorithm SHA256).Hash.ToLowerInvariant()
   ```

2. Fork `conda-forge/staged-recipes`, create a branch (e.g. `add-dromic`), and copy
   `conda-recipe/recipe.yaml` to `recipes/dromic/recipe.yaml`.
3. Open a pull request against `conda-forge/staged-recipes` titled `Add dromic`, complete the
   checklist, and once CI is green request review with `@conda-forge/help-python, ready for review!`
   (or `@conda-forge-admin, please ping team` for first-time contributors).
