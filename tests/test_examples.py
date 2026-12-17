"""Smoke tests verifying that runnable examples and playground snippets execute cleanly."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"
PLAYGROUND_MD = REPO_ROOT / "docs" / "playground.md"

EXAMPLE_SCRIPTS = sorted(p for p in EXAMPLES_DIR.glob("*.py") if p.name != "__init__.py")


@pytest.mark.parametrize("script", EXAMPLE_SCRIPTS, ids=lambda p: p.name)
def test_example_script_runs(script: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, (
        f"{script.name} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert proc.stdout.strip(), f"{script.name} produced no output"


def test_playground_presets_run_in_local_python() -> None:
    text = PLAYGROUND_MD.read_text(encoding="utf-8")
    presets = re.findall(r"^\s+(\w+):\s*`(.*?)`,$", text, flags=re.MULTILINE | re.DOTALL)
    assert len(presets) >= 4, f"Expected >=4 playground presets, found {len(presets)}"
    for name, code in presets:
        ns: dict[str, object] = {}
        exec(compile(code, f"<playground:{name}>", "exec"), ns)
