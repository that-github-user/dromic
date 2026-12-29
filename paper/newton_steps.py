"""Speed and accuracy of merged samples against Newton's method (Table 6 of the paper).

The compiled solver computes a crossing from samples that merge at one place of the geodesic
(Section 4.4 of the paper). This script compares it with two other ways to compute the same
crossing: the sixteen fixed samples of Section 4.3, and a fixed number of steps of Newton's method
for the same equation ``Y = Y*`` in the same window. Four steps start from the chord between the
ends of the window, or three steps from the inverse parabola through its ends and its middle. One
step less leaves errors of up to a micrometer (``paper/sample_error.py``).

The patch ``paper/newton_steps.patch`` puts the alternatives into a copy of the solver. Everything
else stays the same, above all the choice of the piece and of the sheet. The package itself contains
no Newton step for a crossing. All copies leave out the later method with a single evaluation per
crossing (``dromic-core/src/geometry/one_evaluation.rs``), which the paper does not describe.

For five lists of pairs, and for single pairs, the script

* measures the time per pair on one core, as the shortest one of several interleaved runs,
* computes the true errors of the position and of both lengths in 45-digit arithmetic, from the same
  binary inputs (``paper/wgs84_accuracy.py``),
* counts the results that the checks of Theorem 9 refuse, with a copy of the solver that contains
  two counters.

The largest errors belong to curves that almost touch, because the error along the curves is the
error across them divided by the sine of their angle. The script therefore also computes the errors
across the curves for a list of lines that meet at angles down to ``1e-5`` rad. With
``--small-angles`` it repeats only this test.

Run it with ``python paper/newton_steps.py`` on an idle machine (about 25 minutes, needs ``mpmath``
and a Rust compiler). It writes ``paper/newton_steps.json``. With ``--times`` it only measures the
times again, on another computer for example.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

PAPER = Path(__file__).resolve().parent
sys.path.insert(0, str(PAPER))

import this_machine  # noqa: E402
import wgs84_accuracy as reference  # noqa: E402

import dromic  # noqa: E402

OUT_PATH = PAPER / "newton_steps.json"
SEED = 20261226

# Queries and lengths of the lists. The single pairs are the first ones of the random list
LISTS = {
    "random": ("nearest", 100_000),
    "polar": ("nearest", 20_000),
    "spiral": ("nearest", 20_000),
    "next": ("next", 20_000),
    "segments": ("segment", 50_000),
    "alone": ("single", 4_000),
}
# Limits of the angles, in radians, between which the errors across the curves are compared
ANGLES = (0.0, 1e-4, 1e-3, 1e-2, 1e-1)
# Environment of the builds with the patch
VARIANTS = {
    "samples": {"NEWTON_STEPS": "0"},
    "newton, chord": {"NEWTON_STEPS": "4", "NEWTON_START": "1"},
    "newton, parabola": {"NEWTON_STEPS": "3", "NEWTON_START": "2"},
}

MANIFEST = """[package]
name = "bench"
version = "0.0.0"
edition = "2024"

[dependencies]
dromic-core = { path = "../rust/crates/dromic-core" }

[profile.release]
opt-level = 3
lto = "fat"
codegen-units = 1
panic = "abort"

[workspace]
"""

# bench QUERY FILE COLUMNS REPEATS [OUTPUT]: prints the shortest time per pair in microseconds
PROGRAM = """use dromic_core::geometry::*;
use dromic_core::pool::ExecOpts;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let width: usize = a[3].parse().unwrap();
    let data: Vec<f64> = std::fs::read(&a[2])
        .unwrap()
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let n = data.len() / width;
    let c: Vec<&[f64]> = data.chunks_exact(n).collect();
    let (mut la, mut lo) = (vec![0.0; n], vec![0.0; n]);
    let (mut sg, mut sr) = (vec![0.0; n], vec![0.0; n]);
    let mut best = f64::INFINITY;
    for _ in 0..a[4].parse::<usize>().unwrap() {
        let opts = ExecOpts { threads: Some(1), ..Default::default() };
        let t = Instant::now();
        match a[1].as_str() {
            "nearest" => geodesic_rhumb_intersect_batch(
                c[0], c[1], c[2], c[3], c[4], c[5], &mut la, &mut lo, &mut sg, &mut sr, opts,
            ),
            "next" => geodesic_rhumb_intersect_next_batch(
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], &mut la, &mut lo, &mut sg, &mut sr, opts,
            ),
            "segment" => geodesic_rhumb_segment_intersect_batch(
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], &mut la, &mut lo, &mut sg, &mut sr,
                opts,
            ),
            _ => {
                for i in 0..n {
                    (la[i], lo[i], sg[i], sr[i]) = geodesic_rhumb_intersect_scalar(
                        c[0][i], c[1][i], c[2][i], c[3][i], c[4][i], c[5][i],
                    );
                }
            }
        }
        best = best.min(t.elapsed().as_secs_f64());
    }
    if let Some(path) = a.get(5) {
        let all: Vec<u8> = [&la, &lo, &sg, &sr]
            .into_iter()
            .flat_map(|x| x.iter().flat_map(|v| v.to_le_bytes()))
            .collect();
        std::fs::write(path, all).unwrap();
    }
    println!("{}", best / n as f64 * 1e6);
    //COUNTERS
}
"""

COUNTERS = """println!(
        "{} {}",
        lockstep::COMPUTED.load(std::sync::atomic::Ordering::Relaxed),
        lockstep::REFUSED.load(std::sync::atomic::Ordering::Relaxed)
    );"""


def replace(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise RuntimeError(f"{path.name} has changed: adapt this script")
    path.write_text(text.replace(old, new), encoding="utf-8")


def apply_patch(folder: Path) -> None:
    """Applies the patch to the copy of the solver, without a program that may be missing."""
    files: dict[str, list[tuple[int, list[str], list[str]]]] = {}
    hunks: list[tuple[int, list[str], list[str]]] = []
    for line in (PAPER / "newton_steps.patch").read_text(encoding="utf-8").splitlines():
        if line.startswith("+++ "):
            hunks = files.setdefault(line[4:].removeprefix("b/"), [])
        elif line.startswith("@@"):
            hunks.append((int(line.split()[1][1:].split(",")[0]) - 1, [], []))
        elif not line.startswith(("--- ", "\\")):
            if not line.startswith("+"):
                hunks[-1][1].append(line[1:])
            if not line.startswith("-"):
                hunks[-1][2].append(line[1:])
    for name, changes in files.items():
        path = folder / name
        text = path.read_text(encoding="utf-8").splitlines()
        for place, old, new in reversed(changes):
            fits = [i for i in range(len(text)) if text[i : i + len(old)] == old]
            if not fits:
                raise RuntimeError(f"{path.name} has changed: adapt the patch")
            first = min(fits, key=lambda i: abs(i - place))
            text[first : first + len(old)] = new
        path.write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")


def build(folder: Path, variant: str) -> Path:
    """Builds the program with the solver itself, with a variant of the patch, or with counters."""
    shutil.copytree(PAPER.parent / "rust", folder / "rust", ignore=shutil.ignore_patterns("target"))
    (folder / "bench/src").mkdir(parents=True)
    (folder / "bench/Cargo.toml").write_text(MANIFEST, encoding="utf-8")
    program = PROGRAM
    # One evaluation per crossing would solve nearly all pairs before the solver of the paper does
    queries = folder / "rust/crates/dromic-core/src/geometry/rhumb_geodesic.rs"
    replace(queries, "        earth: Some(&Earth::WGS84),\n", "        earth: None,\n")
    if variant in VARIANTS:
        apply_patch(folder)
    if variant == "counters":
        geometry = folder / "rust/crates/dromic-core/src/geometry"
        solver = geometry / "lockstep.rs"
        replace(geometry / "mod.rs", "mod lockstep;", "pub mod lockstep;")
        atomic = "core::sync::atomic"
        for name in ("COMPUTED", "REFUSED"):
            line = f"pub static {name}: {atomic}::AtomicU64 = {atomic}::AtomicU64::new(0);\n"
            replace(solver, "/// Pairs per block.\n", line + "/// Pairs per block.\n")
        check = "            if sure >> lane & 1 == 0 {\n"
        count = "COMPUTED.fetch_add(1, core::sync::atomic::Ordering::Relaxed);\n"
        replace(solver, check, count + check + count.replace("COMPUTED", "REFUSED"))
        program = program.replace("//COUNTERS", COUNTERS)
    (folder / "bench/src/main.rs").write_text(program, encoding="utf-8")
    env = {**os.environ, **VARIANTS.get(variant, {}), "CARGO_TARGET_DIR": str(folder / "target")}
    cargo = this_machine.program("cargo") or "cargo"
    subprocess.run(
        [cargo, "build", "--release", "--quiet"], cwd=folder / "bench", env=env, check=True
    )
    return folder / "target" / "release" / ("bench.exe" if os.name == "nt" else "bench")


def pairs(name: str) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(SEED)
    query, n = LISTS[name]
    if name == "segments":
        return reference.segments(rng, n, 4.5)
    if name == "alone":
        return tuple(c[:n] for c in pairs("random"))
    lines = reference.lines(rng, n, "random" if name == "next" else name)
    return (*lines, rng.uniform(-1e7, 3e7, n)) if query == "next" else lines


def small_angles(n: int) -> tuple[np.ndarray, ...]:
    """Lines that meet at angles between 1e-5 and 0.1 rad, up to 8,000 km from both starts."""
    rng = np.random.default_rng(SEED + 1)
    lat, lon = rng.uniform(-75.0, 75.0, n), rng.uniform(-180.0, 180.0, n)
    azi, (s_geod, s_rhumb) = rng.uniform(0.0, 360.0, n), rng.uniform(-8e6, 8e6, (2, n))
    lat_c, lon_c, azi_c = dromic.geodesic_direct(lat, lon, azi, s_geod)[:3]
    angle = 10.0 ** rng.uniform(-5.0, -1.0, n) * rng.choice([-1.0, 1.0], n)
    bearing = (azi_c + np.degrees(angle)) % 360.0
    lat_r, lon_r = dromic.rhumb_direct(lat_c, lon_c, bearing, -s_rhumb)[:2]
    found = np.isfinite(lat_r) & np.isfinite(lon_r)
    return tuple(c[found] for c in (lat, lon, azi, lat_r, lon_r, bearing))


def exact_crossing(name: str, row: list[float], s_geod: float) -> Any:
    if name == "segments":
        geodesic = reference.Geodesic.between(*row[:4])
        loxodrome = reference.Loxodrome.between(*row[4:])
    else:
        geodesic = reference.Geodesic(row[0], row[1], row[2] * reference.DEG)
        loxodrome = reference.Loxodrome(row[3], row[4], row[5] * reference.DEG)
    try:
        return reference.crossing_near(geodesic, loxodrome, s_geod)
    except ZeroDivisionError:  # the computed place is exact to 45 digits
        return reference.crossing_near(geodesic, loxodrome, s_geod + 1e-7)


def errors_across(columns: Any, results: dict[str, Any]) -> list[dict[str, Any]]:
    """Median, 99 percent quantile, and maximum of the errors across the curves, by their angle."""
    found = np.stack(list(results.values()))
    same = np.isfinite(found).all(axis=(0, 1)) & (np.ptp(found[:, 2], axis=0) < 1.0)
    rows = []
    for i in np.flatnonzero(same):
        row = [float(c[i]) for c in columns]
        exact = exact_crossing("lines", row, found[0, 2, i])
        if exact is not None:
            azi = dromic.geodesic_direct(*row[:3], float(exact[2]))[2]
            sine = abs(np.sin(np.radians(azi - row[5])))
            rows.append([sine, *(sine * reference.errors(r[:, i], exact)[0] for r in found)])
    table = np.array(rows)
    out = []
    for low, high in itertools.pairwise(ANGLES):
        part = table[(table[:, 0] >= low) & (table[:, 0] < high)]
        summary = {k: reference.summary(part[:, j + 1]) for j, k in enumerate(results)}
        out.append({"from": low, "to": high, "crossings": len(part), "across": summary})
    return out


def true_errors(name: str, columns: Any, results: dict[str, Any], n: int) -> dict[str, Any]:
    """Median, 99 percent quantile, and maximum of the errors in nanometers, for each solver."""
    finite = np.all([np.isfinite(r[2]) for r in results.values()], axis=0)
    rows: dict[str, list[Any]] = {k: [] for k in results}
    for i in np.flatnonzero(finite)[:n]:
        row = [float(c[i]) for c in columns]
        known: list[Any] = []
        found = {}
        for k, r in results.items():
            hit = r[:, i]
            if not known or abs(hit[2] - known[0]) > 1e-3:
                known = [hit[2], exact_crossing(name, row, hit[2])]
            if known[1] is None:
                break
            found[k] = reference.errors(hit, known[1])
        if len(found) == len(results):
            for k, e in found.items():
                rows[k].append(e)
    out: dict[str, Any] = {}
    for k, errors in rows.items():
        table = np.array(errors)
        out[k] = {
            label: reference.summary(table[:, j])
            for j, label in enumerate(("position", "s_geod", "s_rhumb"))
        }
        out[k]["crossings"] = len(table)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--crossings", type=int, default=5000, help="per list, for the errors")
    parser.add_argument("--turns", type=int, default=20, help="interleaved runs for the times")
    parser.add_argument("--times", action="store_true", help="only measure the times again")
    parser.add_argument("--small-angles", action="store_true", help="only the test of small angles")
    args = parser.parse_args()
    start = time.perf_counter()
    everything = not (args.times or args.small_angles)
    names = ["solver", *VARIANTS]
    data: dict[str, Any] = {"pairs": {k: n for k, (_, n) in LISTS.items()}}
    if not everything:
        data = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        work = Path(temporary)
        programs = {}
        for i, name in enumerate([*names, "counters"] if everything else names):
            folder = work / str(i)
            folder.mkdir()
            programs[name] = build(folder, name)
            print(f"built {name}   ({time.perf_counter() - start:.0f} s)", flush=True)
        columns = {k: pairs(k) for k in LISTS} | {"small angles": small_angles(6_000)}
        for k, c in columns.items():
            np.concatenate(c).astype("<f8").tofile(work / f"{k}.bin")

        def run(program: str, k: str, repeats: int, *output: str) -> str:
            query = LISTS.get(k, ("nearest",))[0]
            command = [str(programs[program]), query, str(work / f"{k}.bin")]
            command += [str(len(columns[k])), str(repeats), *output]
            return subprocess.run(command, check=True, capture_output=True, text=True).stdout

        def positions(k: str) -> dict[str, Any]:
            results = {}
            for name in names:
                run(name, k, 1, str(work / "out.bin"))
                results[name] = np.fromfile(work / "out.bin", "<f8").reshape(4, -1)
            return results

        if everything or args.times:
            times: dict[str, dict[str, float]] = {k: dict.fromkeys(names, np.inf) for k in LISTS}
            for turn in range(args.turns):
                for k in LISTS:
                    for name in names if turn % 2 == 0 else names[::-1]:
                        times[k][name] = min(times[k][name], float(run(name, k, 3)))
            data["microseconds"] = times
            data["machine"] = this_machine.description()
            for k, row in times.items():
                print(k, {name: round(t, 3) for name, t in row.items()}, flush=True)

        if everything:
            data["refused"] = {}
            for k in LISTS:
                if k != "alone":
                    computed, refused = run("counters", k, 1).split("\n")[1].split()
                    data["refused"][k] = {"computed": int(computed), "refused": int(refused)}
            print(data["refused"], flush=True)

            data["errors"] = {}
            for k in LISTS:
                if k == "alone":
                    continue
                data["errors"][k] = true_errors(k, columns[k], positions(k), args.crossings)
                for name, row in data["errors"][k].items():
                    print(
                        f"{k:9s} {name:17s} {row['crossings']} crossings, median and 99 % (nm): "
                        + ", ".join(
                            f"{j} {row[j][0]:.3f} {row[j][1]:.2f}"
                            for j in ("position", "s_geod", "s_rhumb")
                        )
                        + f"   ({time.perf_counter() - start:.0f} s)",
                        flush=True,
                    )

        if everything or args.small_angles:
            data["small angles"] = errors_across(columns["small angles"], positions("small angles"))
            for row in data["small angles"]:
                print(row, flush=True)
    OUT_PATH.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
