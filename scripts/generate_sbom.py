"""Generate a reproducible CycloneDX 1.5 JSON SBOM for `dromic`.

By default, generates a runtime-only SBOM from `pyproject.toml` and the
SHA-256 hash-pinned lockfile `requirements/lock-runtime.txt` so test-only and
optional dependencies (`pygeodesy`, `numba`, `pytest`, etc.) are excluded from
release SBOMs. Pass `--from-environment` to inventory the full Python
environment instead.

Usage:
    python scripts/generate_sbom.py --output build/sbom.cdx.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

_RUNTIME_SPDX_LICENSES: dict[str, str] = {
    "numpy": "BSD-3-Clause",
    "pyproj": "MIT",
    "certifi": "MPL-2.0",
}


def _read_project_version() -> str:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return str(pyproject["project"]["version"])


def _postprocess_lockfile_sbom(sbom_path: Path) -> None:
    version = _read_project_version()
    sbom: dict[str, Any] = json.loads(sbom_path.read_text(encoding="utf-8"))

    metadata: dict[str, Any] = sbom.setdefault("metadata", {})
    root_comp: dict[str, Any] = metadata.setdefault("component", {})
    root_comp["bom-ref"] = "dromic"
    root_comp["purl"] = f"pkg:pypi/dromic@{version}"

    components: list[dict[str, Any]] = sbom.get("components", [])
    bom_ref_by_name: dict[str, str] = {}
    for comp in components:
        name = str(comp.get("name", "")).lower()
        bom_ref = comp.get("bom-ref")
        if name and isinstance(bom_ref, str):
            bom_ref_by_name[name] = bom_ref
        spdx_id = _RUNTIME_SPDX_LICENSES.get(name)
        if spdx_id is not None and not comp.get("licenses"):
            comp["licenses"] = [{"license": {"id": spdx_id}}]

    deps_by_ref: dict[str, list[str]] = {
        "dromic": [bom_ref_by_name[dep] for dep in ("numpy", "pyproj") if dep in bom_ref_by_name]
    }
    for comp in components:
        bom_ref = comp.get("bom-ref")
        if not isinstance(bom_ref, str):
            continue
        name = str(comp.get("name", "")).lower()
        if name == "pyproj" and "certifi" in bom_ref_by_name:
            deps_by_ref[bom_ref] = [bom_ref_by_name["certifi"]]
        else:
            deps_by_ref.setdefault(bom_ref, [])

    dependencies: list[dict[str, Any]] = []
    for ref in sorted(deps_by_ref):
        entry: dict[str, Any] = {"ref": ref}
        depends_on = deps_by_ref[ref]
        if depends_on:
            entry["dependsOn"] = depends_on
        dependencies.append(entry)
    sbom["dependencies"] = dependencies

    serialized = json.dumps(sbom, indent=2, sort_keys=True) + "\n"
    sbom_path.write_text(serialized, encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CycloneDX 1.5 JSON SBOM for dromic.")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "build" / "sbom.cdx.json",
        help="Output path for CycloneDX JSON SBOM.",
    )
    parser.add_argument(
        "--requirements",
        type=Path,
        default=ROOT / "requirements" / "lock-runtime.txt",
        help="Pinned runtime requirements file (used unless --from-environment is set).",
    )
    parser.add_argument(
        "--from-environment",
        action="store_true",
        help="Inventory the active Python environment instead of the runtime lockfile.",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.from_environment:
        cmd = [
            sys.executable,
            "-m",
            "cyclonedx_py",
            "environment",
            "--of",
            "JSON",
            "--sv",
            "1.5",
            "--output-reproducible",
            "-o",
            str(args.output),
        ]
    else:
        cmd = [
            sys.executable,
            "-m",
            "cyclonedx_py",
            "requirements",
            "--pyproject",
            str(ROOT / "pyproject.toml"),
            "--mc-type",
            "library",
            "--of",
            "JSON",
            "--sv",
            "1.5",
            "--output-reproducible",
            "-o",
            str(args.output),
            str(args.requirements),
        ]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit(proc.returncode)
    if not args.from_environment:
        _postprocess_lockfile_sbom(args.output)
    print(f"Wrote CycloneDX 1.5 JSON SBOM to {args.output}")


if __name__ == "__main__":
    main()
