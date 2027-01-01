"""Supply-chain, wheel purity, sdist, lockfile, and SBOM verification tests."""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

import pytest
from hatchling.build import build_sdist

import dromic

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "1.2.0"
FORBIDDEN_WHEEL_SUFFIXES = (".so", ".pyd", ".dll", ".dylib", ".c", ".cpp", ".cxx", ".pyx")


def test_version_matches_installed_metadata() -> None:
    assert dromic.__version__ == importlib.metadata.version("dromic")


def test_v120_release_versions_consistent_across_manifests() -> None:
    """1.2.0 is stamped consistently on every manifest, and numpy>=2.0 is the only core dep."""
    assert dromic.__version__ == RELEASE

    root = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    proj = root["project"]
    assert proj["version"] == RELEASE
    assert proj["requires-python"] == ">=3.11"
    assert proj["dependencies"] == ["numpy>=2.0"]
    assert proj["optional-dependencies"]["rust"] == ["dromic-rs>=1.2.0,<1.3.0"]
    assert "docs" in proj["optional-dependencies"]
    classifiers = set(proj["classifiers"])
    for minor in (11, 12, 13, 14, 15):
        assert f"Programming Language :: Python :: 3.{minor}" in classifiers
    assert "Programming Language :: Python :: Free Threading" in classifiers
    assert "Typing :: Typed" in classifiers

    rs = tomllib.loads(
        (ROOT / "rust" / "crates" / "dromic-py" / "pyproject.toml").read_text(encoding="utf-8")
    )
    assert rs["project"]["version"] == RELEASE
    assert rs["project"]["dependencies"] == ["numpy>=2.0"]
    assert rs["project"]["requires-python"] == ">=3.11"
    assert rs["build-system"]["requires"] == ["maturin>=1.14,<2.0"]
    assert rs["tool"]["maturin"]["sbom"]["rust"] is False
    assert set(rs["project"]["classifiers"]) >= {
        "Programming Language :: Python :: 3.15",
        "Typing :: Typed",
    }
    # Typed stubs ship with the extension package
    py_src = ROOT / "rust" / "crates" / "dromic-py" / rs["tool"]["maturin"]["python-source"]
    assert (py_src / "dromic_rs" / "py.typed").is_file()
    assert (py_src / "dromic_rs" / "__init__.pyi").is_file() or (
        py_src / "dromic_rs" / "dromic_rs.pyi"
    ).is_file()

    ws = tomllib.loads((ROOT / "rust" / "Cargo.toml").read_text(encoding="utf-8"))
    assert ws["workspace"]["package"]["version"] == RELEASE
    py_cargo = tomllib.loads(
        (ROOT / "rust" / "crates" / "dromic-py" / "Cargo.toml").read_text(encoding="utf-8")
    )
    core_dep = py_cargo["dependencies"]["dromic-core"]
    assert core_dep["version"].lstrip("=") == RELEASE
    feats = py_cargo["features"]
    assert "abi3" in feats and "abi3t" in feats

    lib_rs = (ROOT / "rust" / "crates" / "dromic-core" / "src" / "lib.rs").read_text(
        encoding="utf-8"
    )
    assert re.search(r"pub const ABI_VERSION: u32 = 7;", lib_rs)
    assert "doc_auto_cfg" not in lib_rs

    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert re.search(r'(?m)^version: "1\.2\.0"$', cff)
    assert "10.5281/zenodo.25741545" in cff
    assert "10.5281/zenodo.25741087" in cff
    assert "10.5281/zenodo.25778655" in cff
    assert "10.5281/zenodo.25857906" in cff
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [1.2.0]" in changelog
    security = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert "1.2.x" in security


def test_lockfiles_pinned_and_isolated() -> None:
    lock_main = (ROOT / "requirements" / "lock-runtime.txt").read_text(encoding="utf-8")
    lock_py311 = (ROOT / "requirements" / "lock-py311-runtime.txt").read_text(encoding="utf-8")

    for name, content in (("lock-runtime.txt", lock_main), ("lock-py311-runtime.txt", lock_py311)):
        assert "--hash=sha256:" in content, f"{name} missing SHA-256 hashes"
        req_lines = [
            line.strip().lower()
            for line in content.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        pinned_pkgs = [
            line.split("==", 1)[0]
            for line in req_lines
            if "==" in line and not line.startswith("--hash=")
        ]
        assert pinned_pkgs == ["numpy"], f"{name} must pin only numpy, got {pinned_pkgs}"
        joined = "\n".join(req_lines)
        for forbidden in ("pyproj", "certifi", "pygeodesy", "numba", "pytest", "hypothesis"):
            assert forbidden not in joined, f"{name} must not contain {forbidden}"

    py311_numpy_match = re.search(r"(?m)^numpy==(\d+)\.(\d+)\.", lock_py311)
    assert py311_numpy_match is not None, "lock-py311-runtime.txt missing numpy==X.Y pin"
    numpy_major_minor = (int(py311_numpy_match.group(1)), int(py311_numpy_match.group(2)))
    assert numpy_major_minor == (2, 4), (
        f"lock-py311-runtime.txt must pin numpy==2.4.* (Requires-Python >=3.11), "
        f"got {numpy_major_minor[0]}.{numpy_major_minor[1]}"
    )


def test_pure_python_wheel_and_bundled_licenses(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "-w",
            str(tmp_path),
            str(ROOT),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Wheel build failed:\n{proc.stdout}\n{proc.stderr}"

    wheels = list(tmp_path.glob("dromic-*-py3-none-any.whl"))
    assert len(wheels) == 1, f"Expected one py3-none-any wheel, found: {list(tmp_path.iterdir())}"
    whl = wheels[0]

    with zipfile.ZipFile(whl) as zf:
        names = zf.namelist()
        assert "dromic/py.typed" in names
        assert "dromic/__init__.py" in names

        for entry in names:
            assert not entry.lower().endswith(FORBIDDEN_WHEEL_SUFFIXES), (
                f"Pure-Python wheel contains native/C file: {entry}"
            )

        license_entries = [n for n in names if n.endswith(".dist-info/licenses/LICENSE")]
        notice_entries = [n for n in names if n.endswith(".dist-info/licenses/NOTICE")]
        wheel_meta_entries = [n for n in names if n.endswith(".dist-info/WHEEL")]
        pkg_meta_entries = [n for n in names if n.endswith(".dist-info/METADATA")]
        assert len(license_entries) == 1
        assert len(notice_entries) == 1
        assert len(wheel_meta_entries) == 1
        assert len(pkg_meta_entries) == 1

        notice_text = zf.read(notice_entries[0]).decode("utf-8")
        assert "GeographicLib" in notice_text
        assert "Charles Karney" in notice_text

        wheel_meta = zf.read(wheel_meta_entries[0]).decode("utf-8")
        assert "Root-Is-Purelib: true" in wheel_meta
        assert "Tag: py3-none-any" in wheel_meta

        pkg_meta = zf.read(pkg_meta_entries[0]).decode("utf-8")
        assert "License-Expression: MIT" in pkg_meta
        assert "Classifier: License ::" not in pkg_meta
        req_lines = [line for line in pkg_meta.splitlines() if line.startswith("Requires-Dist:")]
        core_reqs = [line for line in req_lines if "extra ==" not in line]
        assert core_reqs == ["Requires-Dist: numpy>=2.0"], (
            f"Core wheel must depend only on numpy>=2.0, got: {core_reqs}"
        )
        assert "Version: 1.2.0" in pkg_meta.splitlines()
        assert "Requires-Python: >=3.11" in pkg_meta.splitlines()
        rust_reqs = [line for line in req_lines if "extra == 'rust'" in line]
        assert rust_reqs, f"Missing [rust] extra requirement, got: {req_lines}"
        assert all(
            "dromic-rs<1.3.0,>=1.2.0" in r or "dromic-rs>=1.2.0,<1.3.0" in r for r in rust_reqs
        )
        assert "Classifier: Programming Language :: Python :: 3.15" in pkg_meta
        assert "Classifier: Typing :: Typed" in pkg_meta
        assert "Classifier: Programming Language :: Python :: Free Threading" in pkg_meta


def test_sdist_includes_sources_and_notices(tmp_path: Path) -> None:
    filename = build_sdist(str(tmp_path))
    sdist_path = tmp_path / filename
    assert sdist_path.exists()
    assert sdist_path.name.endswith(".tar.gz")

    with tarfile.open(sdist_path, "r:gz") as tf:
        members = tf.getnames()
        rel_paths = {"/".join(m.split("/")[1:]) for m in members if "/" in m}

    expected = {
        "CHANGELOG.md",
        "CITATION.cff",
        "LICENSE",
        "NOTICE",
        "README.md",
        "pyproject.toml",
        "src/dromic/__init__.py",
        "requirements/lock-runtime.txt",
        "requirements/lock-py311-runtime.txt",
    }
    missing = expected - rel_paths
    assert not missing, f"sdist missing expected files: {sorted(missing)}"

    forbidden_top_level = {".git", "dist", "build", ".venv"}
    for path in rel_paths:
        parts = path.split("/")
        assert parts[0] not in forbidden_top_level, (
            f"sdist must exclude VCS/build/env directory: {path}"
        )
        assert "__pycache__" not in parts, f"sdist must exclude __pycache__ artifact: {path}"


def test_generate_sbom_reproducible_cyclonedx(tmp_path: Path) -> None:
    sbom_path = tmp_path / "sbom.cdx.json"
    sbom_path_2 = tmp_path / "sbom-second.cdx.json"
    for out_path in (sbom_path, sbom_path_2):
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "generate_sbom.py"),
                "--output",
                str(out_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"SBOM generation failed:\n{proc.stdout}\n{proc.stderr}"
        assert out_path.exists()

    raw_first = sbom_path.read_bytes()
    raw_second = sbom_path_2.read_bytes()
    assert raw_first == raw_second, "SBOM output must be byte-identical across runs"
    assert raw_first.endswith(b"\n"), "SBOM output must end with a trailing newline"

    sbom = json.loads(raw_first.decode("utf-8"))
    assert sbom["bomFormat"] == "CycloneDX"
    assert sbom["specVersion"] == "1.5"

    root_comp = sbom["metadata"]["component"]
    assert root_comp["name"] == "dromic"
    assert root_comp["bom-ref"] == "dromic"
    assert root_comp["purl"] == f"pkg:pypi/dromic@{dromic.__version__}"
    assert root_comp["licenses"][0]["license"]["id"] == "MIT"

    components = sbom["components"]
    comp_names = {c["name"] for c in components}
    assert comp_names == {"numpy"}

    expected_licenses = {
        "numpy": "BSD-3-Clause",
    }
    ref_by_name: dict[str, str] = {}
    for comp in components:
        ref_by_name[comp["name"]] = comp["bom-ref"]
        licenses = comp.get("licenses", [])
        assert licenses, f"Component {comp['name']} missing SPDX license in SBOM"
        assert licenses[0]["license"]["id"] == expected_licenses[comp["name"]]

        ext_refs = comp.get("externalReferences", [])
        sha256_hashes = [
            h["content"]
            for ref in ext_refs
            for h in ref.get("hashes", [])
            if h.get("alg") == "SHA-256"
        ]
        assert sha256_hashes, f"Component {comp['name']} missing SHA-256 hashes in SBOM"

    dependencies = sbom.get("dependencies", [])
    deps_by_ref = {entry["ref"]: entry.get("dependsOn", []) for entry in dependencies}
    assert "root-component" not in deps_by_ref
    assert deps_by_ref["dromic"] == [ref_by_name["numpy"]]

    py311_sbom_path = tmp_path / "sbom-py311.cdx.json"
    proc_311 = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "generate_sbom.py"),
            "--requirements",
            str(ROOT / "requirements" / "lock-py311-runtime.txt"),
            "--output",
            str(py311_sbom_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_311.returncode == 0, (
        f"Py3.11 SBOM generation failed:\n{proc_311.stdout}\n{proc_311.stderr}"
    )
    sbom_311 = json.loads(py311_sbom_path.read_text(encoding="utf-8"))
    versions_311 = {c["name"]: c["version"] for c in sbom_311["components"]}
    assert set(versions_311) == {"numpy"}
    assert versions_311["numpy"].startswith("2.4.")


def test_measured_numbers_in_the_docs_match_the_archived_results() -> None:
    """The README and the web pages contain the numbers of ``paper/*.json``."""
    script = ROOT / "paper" / "generate_docs.py"
    if not script.exists():
        pytest.skip("the source distribution does not contain the paper")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONSAFEPATH"} | {"PYTHONUTF8": "1"}
    run = subprocess.run(
        [sys.executable, str(script), "--check"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert run.returncode == 0, run.stderr
