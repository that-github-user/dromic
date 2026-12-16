# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.8.x` | Yes |
| `0.7.x` | Security fixes only |
| `< 0.7` | No |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, use GitHub's **Private Vulnerability Reporting** feature:

* [Report a vulnerability privately](https://github.com/that-github-user/dromic/security/advisories/new)

Please include a clear description of the issue, affected version(s), minimal reproduction steps, and any suggested mitigation. We aim to acknowledge reports within 72 hours and coordinate a fix and disclosure timeline promptly.

## Supply-Chain & Verification Practices

`dromic` is engineered for high-assurance, auditable Python deployments:

* **Pure-Python distribution:** Published as a `py3-none-any` wheel with readable source and a single runtime dependency (`numpy>=2.0`; `pyproj` is optional via `dromic[pyproj]`).
* **Hash-pinned runtime lockfiles:** Reproducible SHA-256 lockfiles (`requirements/lock-runtime.txt` for Python 3.12+ and `requirements/lock-py311-runtime.txt` for Python 3.11) verified via `pip install --require-hashes --dry-run` in CI.
* **CycloneDX 1.5 SBOMs & PEP 740 Provenance:** Every tagged release attaches deterministic CycloneDX 1.5 SBOMs (`sbom.cdx.json`, `sbom-py311.cdx.json`) to the GitHub Release and publishes to PyPI via OIDC Trusted Publishing with cryptographic build provenance attestations.
* **Optional `dromic-rs` (`dromic[rust]`) companion wheel:** Built from pure Rust with zero C/C++ dependencies, `#![deny(unsafe_code)]` outside `simd/arch/`, `cargo-deny` license/advisory gates, `cargo auditable` dependency metadata embedded into every release binary, deterministic CycloneDX 1.5 Rust SBOM (`sbom-rust.cdx.json`), and PEP 740 / SLSA build provenance.
