"""Measures all times of the paper and of the web pages again, on another computer for example.

The command runs these steps one after the other:

- ``experiments``: ``run_experiments.py --rounds 4``, all experiments with the times of lists and of
  single calls,
- ``newton``: ``newton_steps.py --times``, the solver against the same solver with Newton's method,
- ``derivatives``: ``gradient_times.py``, crossings together with their derivatives,
- ``geographiclib``: ``geographiclib_comparison.py --times``, only with ``--geographiclib``.

Then it writes the numbers and tables of the paper, its figures, and the numbers of the web pages
(``generate_tables.py``, ``generate_figures.py``, ``generate_docs.py``), so that no number has to be
copied by hand. Only the PDF remains to be typeset.

Run it on an idle computer from the folder of the repository::

    python -m pip install -e . ./rust/crates/dromic-py pyproj geographiclib mpmath torch
    python paper/measure_times.py
    python paper/measure_times.py --geographiclib="-march=native -lGeographicLib"

It takes about 45 minutes and needs a Rust compiler, and LaTeX with ``pdftocairo`` for the figures.
The value of ``--geographiclib`` are the options with which a C++ compiler finds GeographicLib and
builds for the processor. Without them the times of this library remain those of the archived
computer, and the paper says so. ``--steps`` repeats only some of the steps. ``git checkout paper
docs README.md CHANGELOG.md`` brings the archived numbers back.
"""

from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
import time
from pathlib import Path

import this_machine

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
STEPS = {
    "experiments": ["run_experiments.py", "--rounds", "4"],
    "newton": ["newton_steps.py", "--times"],
    "derivatives": ["gradient_times.py"],
    "geographiclib": ["geographiclib_comparison.py", "--times"],
}
MODULES = ("numpy", "mpmath", "pyproj", "geographiclib", "torch", "dromic", "dromic_rs")
FIGURE_PROGRAMS = ("pdflatex", "pdftocairo")
STEADY = 1.25
"""Up to this quotient of equal computations the computer counts as idle."""


def works(module: str) -> bool:
    try:
        importlib.import_module(module)
    except ImportError:
        return False
    return True


def missing(steps: list[str], figures: bool) -> list[str]:
    """Everything that the steps need and that this computer lacks."""
    found = [f"the Python package {m}" for m in MODULES if not works(m)]
    if {"newton", "geographiclib"} & set(steps) and not this_machine.program("cargo"):
        found.append("the Rust compiler (https://rustup.rs)")
    if "geographiclib" in steps and not this_machine.program("c++"):
        found.append("a C++ compiler with the name c++")
    if figures:
        found += [p for p in FIGURE_PROGRAMS if not this_machine.program(p)]
    return found


def check_extension() -> None:
    """Stops if the compiled extension is an older or a slow one."""
    import dromic_rs
    import numpy as np

    import dromic

    install = "Install it with: python -m pip install ./rust/crates/dromic-py"
    if not hasattr(dromic_rs, "geodesic_rhumb_slopes_batch"):
        raise SystemExit(f"The compiled extension does not belong to this version. {install}")
    rng = np.random.default_rng(1)
    limits = (75.0, 180.0, 180.0) * 2
    lines = [rng.uniform(-limit, limit, 20_000) for limit in limits]
    dromic.set_geodesic_backend("rust", parallel=False)
    spent = []
    for _ in range(5):
        start = time.perf_counter()
        dromic.geodesic_rhumb_intersect(*lines)
        spent.append(time.perf_counter() - start)
    each = 1e6 * min(spent) / 20_000
    if each > 10:
        raise SystemExit(
            f"One crossing takes {each:.0f} microseconds, so the extension was built without "
            f"optimization. {install}"
        )


def run(script: str, *options: str) -> None:
    """Runs one script of this folder and stops if it fails."""
    # The scripts import their neighbors, and their output contains Greek letters
    settings = {k: v for k, v in os.environ.items() if k != "PYTHONSAFEPATH"}
    command = [sys.executable, str(PAPER / script), *options]
    done = subprocess.run(command, cwd=ROOT, env=settings | {"PYTHONUTF8": "1"}, check=False)
    if done.returncode:
        raise SystemExit(f"{script} failed. The steps before it have written their results.")


def summary() -> str:
    """The most important times as the paper states them."""
    import generate_docs

    found = generate_docs.numbers(generate_docs.tables.archived())
    return (
        f"Closest crossing: {found['UsUnb']} microseconds in a list, {found['UsUnbSingle']} alone\n"
        f"Against Newton's method: {found['NewtonFaster']} times as fast\n"
        f"Against sixteen samples: {found['SamplesFaster']} times as fast\n"
        "Explicit steps against Karney's method in the same code: "
        f"{found['SameCodeFactors']} times as fast"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--geographiclib", metavar="OPTIONS", help="for the C++ compiler")
    parser.add_argument("--steps", nargs="+", choices=STEPS, help="only these steps")
    parser.add_argument("--no-figures", action="store_true", help="leave the figures as they are")
    args = parser.parse_args()
    steps = args.steps or [s for s in STEPS if s != "geographiclib" or args.geographiclib]
    if "geographiclib" in steps and not args.geographiclib:
        raise SystemExit("The step geographiclib needs the option --geographiclib")
    lacking = missing(steps, not args.no_figures)
    if lacking:
        hint = " The option --no-figures leaves the figures as they are."
        needed = "This computer lacks " + ", ".join(lacking) + "."
        raise SystemExit(needed + hint * any(p in lacking for p in FIGURE_PROGRAMS))
    check_extension()
    start = time.perf_counter()
    print(this_machine.description())
    busy = []
    for step in steps:
        busy.append(this_machine.unsteadiness())
        minutes = (time.perf_counter() - start) / 60
        print(f"\n=== {step}, after {minutes:.0f} minutes ===", flush=True)
        if busy[-1] > STEADY:
            print(f"This computer is busy, equal computations differ by {busy[-1]:.2f} times")
        options = STEPS[step][1:]
        if step == "geographiclib":
            options += [f"--flags={args.geographiclib}", f"--tuned={args.geographiclib}"]
        run(STEPS[step][0], *options)
    print("\n=== tables, figures, and pages ===", flush=True)
    run("generate_tables.py")
    if not args.no_figures:
        run("generate_figures.py")
    run("generate_docs.py")
    print(f"\nDone after {(time.perf_counter() - start) / 60:.0f} minutes\n{summary()}")
    if max(busy) > STEADY:
        print(
            "Other programs or changes of the clock speed disturbed the measurement: equal "
            f"computations differed by up to {max(busy):.2f} times. Repeat it on an idle computer."
        )
    print(
        "To typeset the paper, run pdflatex, bibtex, and pdflatex twice for "
        "loxodrome_orthodrome_intersection in the folder paper."
    )


if __name__ == "__main__":
    main()
