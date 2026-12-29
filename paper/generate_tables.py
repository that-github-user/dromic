"""Writes the tables and all measured numbers of the manuscript from the archived results.

Reads ``paper/results.json`` (``run_experiments.py``), ``paper/sample_error.json``
(``sample_error.py``), ``paper/cost_bound.json`` (``cost_bound.py``),
``paper/wgs84_accuracy.json`` (``wgs84_accuracy.py``), ``paper/crossing_slopes_accuracy.json``
(``crossing_slopes_accuracy.py``), ``paper/geographiclib_comparison.json``
(``geographiclib_comparison.py``), ``paper/enumeration_test.json`` (``enumeration_test.py``),
``paper/contact_gap.json`` (``contact_gap.py``), ``paper/merged_error.json`` (``merged_error.py``),
``paper/newton_steps.json`` (``newton_steps.py``), ``paper/gradient_times.json``
(``gradient_times.py``), and ``paper/rounding_bound.json`` (``rounding_bound.py``), and writes to
``paper/generated/``:

- ``numbers.tex``: one LaTeX macro ``\\res...`` for every measured number in the text,
- ``table_*.tex``: the tables of the experiments with their captions.

The manuscript contains no measured number of its own. After a new run of the experiments, this
script and a LaTeX run bring it up to date. A result that contradicts a statement of the text (a
failed test, a missed optimum) stops the script. ``measure_times.py`` measures all times again, on
another computer for example, and then runs this script.

Usage:
    python paper/generate_tables.py
"""

# ruff: noqa: E501 (lines of LaTeX)

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from this_machine import plain_name, threads

PAPER_DIR = Path(__file__).resolve().parent
OUT_DIR = PAPER_DIR / "generated"

Record = dict[str, Any]

EQUATORIAL_RADIUS = 6378137.0
RELEASE = "1.0.0"
"""The version that the manuscript describes, as in its macro ``\\dromicversion``."""

# ---------------------------------------------------------------------------
# Number formats
# ---------------------------------------------------------------------------


def integer(n: float) -> str:
    """``12345`` as ``12{,}345``, which is correct in text and in formulas."""
    return f"{round(n):,}".replace(",", "{,}")


def fixed(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}"


def significant(x: float, digits: int = 3) -> str:
    """Fixed notation with the given number of significant digits."""
    if x == 0:
        return "0"
    places = max(0, digits - 1 - math.floor(math.log10(abs(x))))
    return f"{x:.{places}f}" if abs(x) < 1000 else integer(x)


def scientific(x: float, digits: int = 1) -> str:
    """Mantissa and power of ten, for formulas."""
    if x == 0:
        return "0"
    mantissa, exponent = f"{x:.{digits}e}".split("e")
    return rf"{mantissa}\times 10^{{{int(exponent)}}}"


def span(values: Iterable[float], digits: int = 2) -> str:
    """Range from the smallest to the largest value."""
    items = list(values)
    low, high = fixed(min(items), digits), fixed(max(items), digits)
    return low if low == high else rf"\ensuremath{{{low}\text{{--}}{high}}}"


def integer_span(values: Iterable[float]) -> str:
    """The same for numbers without decimals, which can exceed 1000."""
    items = list(values)
    return rf"\ensuremath{{{integer(min(items))}\text{{--}}{integer(max(items))}}}"


def rate(pairs_per_second: float) -> str:
    if pairs_per_second >= 1e6:
        return f"{pairs_per_second / 1e6:.2f}~million"
    digits = 2 - math.floor(math.log10(pairs_per_second))
    return integer(round(pairs_per_second, digits))


WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def require(condition: bool, statement: str) -> None:
    """Stops if the results contradict a statement of the text."""
    if not condition:
        raise SystemExit(f"The results contradict the manuscript: {statement}")


# ---------------------------------------------------------------------------
# Numbers in the text
# ---------------------------------------------------------------------------


def unit_name(unit: str) -> str:
    """Name of the vector unit, as ``AVX-512`` for ``avx512``."""
    names = {"avx512": "AVX-512", "avx2+fma": "AVX2", "neon": "NEON", "scalar": "no vector unit"}
    return names.get(unit, unit)


def compiler(line: str) -> str:
    """Name and version from the first line that a compiler prints about itself."""
    versions = re.findall(r"\d+\.\d+(?:\.\d+)?", line)
    if line.startswith("rustc"):
        return f"Rust {versions[0]}"
    return f"Clang {versions[0]}" if "clang" in line.lower() else f"GCC {versions[-1]}"


def with_article(name: str) -> str:
    return ("an " if name[:1].lower() in "aeiou" else "a ") + name


def machine(meta: Record, others: list[Record], library: Record) -> dict[str, str]:
    """The computer, and a sentence that says where all times come from."""
    system = meta["platform"]
    if system.startswith("Windows"):
        system = "Windows~" + system.split("-")[1]
    else:
        system = {"macOS": "macOS", "Linux": "Linux"}.get(system.split("-")[0], system)
    cores, version = meta["cpu_count"], meta["dromic_version"]
    note = (
        "The archived results come from the last build before the release, which still carried the "
        f"version number~{version}."
    )
    require(
        all(other["processor"] == meta["processor"] for other in others),
        "all times come from one computer. Run paper/measure_times.py",
    )
    name, unit = with_article(plain_name(meta["processor"])), unit_name(meta["vector_unit"])
    theirs, ours = (compiler(line) for line in library["compilers"])
    if library["processor"] == meta["processor"]:
        origin = f"All times come from {name} with {unit} and the compilers {ours} and {theirs}."
    else:
        other = re.sub(
            r"Processor @ ([\d.]+)GHz",
            r"processor at \1~GHz",
            with_article(plain_name(library["processor"])),
        )
        origin = (
            f"Timing measurements were obtained on {name} with {unit} and {compiler(meta['rust'])}. "
            f"The direct C++ comparison against GeographicLib was measured separately on {other} with "
            f"{unit_name(library['vector_unit'])}, {ours}, and {theirs}."
        )
    return {
        "VersionNote": "" if version == RELEASE else note,
        "Threads": threads(cores, meta["physical_cores"]).replace(" ", "~"),
        "Machine": f"{meta['physical_cores'] or cores}-core computer ({plain_name(meta['processor'])})",
        "Processor": name,
        "Unit": unit,
        "TimesFrom": origin,
        "System": system,
        "Python": meta["python_version"],
        "Minutes": str(round(meta["total_elapsed_s"] / 60)),
    }


def experiment_1(exp: Record) -> dict[str, str]:
    diff, adv = exp["differential_suite"], exp["adversarial_suite"]
    unb, seg = diff["wgs84_100k_unbounded"], diff["wgs84_100k_segment"]
    nxt, within = diff["wgs84_random_next"], diff["wgs84_random_within"]
    others = diff["non_wgs84_ellipsoids"].values()
    counts = (
        diff["wgs84_deep_segment_enumerator"]["count_mismatches"],
        diff["wgs84_multiroot_segment_enumerator"]["count_mismatches"],
        diff["wgs84_deep_unbounded_enumerator"]["empty_mismatches"],
        diff["wgs84_deep_unbounded_enumerator"]["suboptimal_j_mismatches"],
        within["count_mismatches"],
    )
    edge = adv["window_edge_unbounded"].values()
    polar, shallow = adv["near_polar_within_and_next"], adv["near_polar_shallow_rhumbs"]
    over_pole, spiral = adv["exact_meridian_within_over_pole"], adv["tight_spiral_next_within"]
    meridian, prolate = adv["exact_meridian_unbounded"], adv["prolate_tight_spirals"]
    ladder = spiral["ladder_rows"]

    require(sum(d["failures"] for d in (unb, seg, nxt, *others)) == 0, "no residual failures (1A)")
    require(sum(counts) == 0, "no missed crossing or optimum (1A)")
    require(
        sum(e["missed_optimum"] + e["empty_returns"] for e in edge) == 0,
        "no missed optimum on window-edge pairs",
    )
    parity = [s["rust_numpy_parity_mismatches"] for s in (nxt, within, polar, shallow, over_pole)]
    parity += [spiral["ladder_parity_mismatches"], spiral["random_parity_mismatches"]]
    require(sum(parity) == 0, f"no difference between the implementations ({parity})")
    dropped = [v for s in (polar, shallow) for k, v in s.items() if k.startswith("dropped")]
    dropped += [over_pole[k] for k in ("missing_rust", "missing_numpy", "spurious_rust")]
    dropped += [over_pole[k] for k in ("order_violations", "max_hits_truncation_errors")]
    dropped += [spiral[k] for k in ("ladder_skips", "ladder_within_failures")]
    dropped += [spiral[k] for k in ("random_next_failures", "random_within_failures")]
    dropped += [meridian["fail_rust"], meridian["fail_numpy"], *list(prolate.values())[1:]]
    require(sum(dropped) == 0, f"no failure in the adversarial suites ({dropped})")

    # Equatorial triple roots: near the origin, and at a distance of half the Earth's radius
    near = {r["gap_rad"]: r for r in adv["triple_root_inflection"]}
    require(
        all(r[be]["n_roots"] == 3 for g, r in near.items() if g > 0 for be in ("rust", "numpy")),
        "three roots near the origin down to 1e-13 rad",
    )
    far = [r for r in adv["triple_root_scale_comparison"] if r["regime"].startswith("earth")]

    def shifts(row: Record) -> list[float]:
        """Distances of the returned roots from the nearest root on the sphere (m)."""
        radius = 2e3 * row["half_len_km"]
        root = radius * math.sqrt(12.0 * max(row["eta_rad"], 0.0))
        return [min(abs(s - t) for t in (-root, 0.0, root)) for s in row["s_rel_m"]]

    resolved = next(r for r in far if r["eta_rad"] == 1e-10)
    require(resolved["n_roots"] == 3, "three roots at 3,185 km for 1e-10 rad")
    hidden = [r for r in far if r["eta_rad"] < 9e-11]

    held = exp["held_out_records"]
    require(all(r["count_match"] for r in held), "all held-out root counts agree")
    unbounded = [r for r in held if r["kind"] == "unbounded"]
    edges = [r for r in unbounded if "window_edge" in r["case"]]
    normal = [r for r in unbounded if "window_edge" not in r["case"]]
    position = "max_pos_err_nanometers"
    groups = sorted(
        {(r["ellipsoid"], r["backend"]) for r in unbounded if r["ellipsoid"] != "Sphere"}
    )
    largest_edge = [
        max(r[position] for r in edges if (r["ellipsoid"], r["backend"]) == g) for g in groups
    ]
    largest_normal = [
        max(r[position] for r in normal if (r["ellipsoid"], r["backend"]) == g) for g in groups
    ]
    sphere_max = max(r[position] for r in unbounded if r["ellipsoid"] == "Sphere")
    require(
        all(e > n for e, n in zip(largest_edge, largest_normal, strict=True)),
        "the largest errors on non-spherical ellipsoids belong to window-edge crossings",
    )
    require(
        sphere_max <= max(r[position] for r in normal),
        "spherical held-out errors stay within the normal-angle bound",
    )
    segments = [r for r in held if r["kind"] == "segment"]
    flat = [
        max(r[position] for r in segments if r["ellipsoid"] == name)
        for name in ("Oblate+0.01", "Prolate-0.01")
    ]
    timed = [r for r in ladder if r["rust_within1_us"] is not None]
    return {
        "ResidualPairs": integer(sum(d["n_pairs"] for d in (unb, seg, *others))),
        "UnbGeod": fixed(unb["max_geod_gap_nanometers"]),
        "UnbRhumb": fixed(unb["max_rhumb_perp_nanometers"]),
        "SegHitRate": significant(100 * seg["hit_fraction"]),
        "SegHits": integer(seg["hit_fraction"] * seg["n_pairs"]),
        "SegGeod": fixed(seg["max_geod_gap_nanometers"]),
        "OtherGeodMax": fixed(max(d["max_geod_gap_nanometers"] for d in others)),
        "OtherRhumbMax": fixed(max(d["max_rhumb_perp_nanometers"] for d in others)),
        "EdgeTotal": integer(sum(e["tried"] for e in edge)),
        "EdgeBeyond": integer(sum(e["beyond_one_revolution"] for e in edge)),
        "EdgeExcess": fixed(1e6 * max(e["max_j_excess_m"] for e in edge)),
        "PolarHits": integer(polar["polar_hits_found"]),
        "PolarMinDist": fixed(polar["min_polar_dist_cm"]),
        "PolarRef": integer(polar["independent_polar_roots_checked"]),
        "PolarRefCases": integer(polar["n_deep_independent_cases"]),
        "ShallowHits": rf"\ensuremath{{{scientific(shallow['total_hits_found'], 2)}}}",
        "ShallowLines": integer(shallow["n_independent_checked_lines"]),
        "ShallowSaturated": integer(shallow["n_saturated_4096_lines"]),
        "ShallowRef": integer(shallow["independent_roots_checked"]),
        "ShallowRefSci": scientific(shallow["independent_roots_checked"], 2),
        "OverPoleHits": integer(over_pole["crossings_checked_down_to_cutoff"]),
        "LadderError": fixed(
            max(max(r["next_err_rust_nm"], r["next_err_numpy_nm"]) for r in ladder)
        ),
        "LadderNext": span((r["rust_next_us"] for r in ladder), 1),
        "LadderNextPy": span((r["numpy_next_us"] for r in ladder), 0),
        "LadderWithin": span((r["rust_within1_us"] for r in timed), 1),
        "LadderWithinPy": span((r["numpy_within1_us"] for r in timed), 0),
        "SpiralBrent": integer(spiral["random_brentq_checked"]),
        "SpiralRandomError": fixed(spiral["random_max_s_err_nanometers"], 1),
        "MeridianExcess": fixed(1e6 * meridian["max_j_excess_m"]),
        "NearMeridian": fixed(adv["near_meridional_and_equatorial"]["max_geod_gap_nanometers"]),
        "TripleSpan": fixed(near[1e-13]["rust"]["span_m"]),
        "TripleExact": span(near[0.0][be]["center_err_m"] for be in ("rust", "numpy")),
        "TripleEarthError": span(shifts(resolved), 1),
        "TripleEarthShift": fixed(max(max(shifts(r)) for r in hidden), 0),
        "HeldSegGap": fixed(max(r["max_curve_cross_gap_nanometers"] for r in segments)),
        "HeldNormal": span((r[position] for r in normal), 1),
        "HeldEdge": span(largest_edge, 1),
        "HeldSegPosFlat": span(flat, 1),
    }


def experiment_2(exp: Record) -> dict[str, str]:
    rows = [r for mode in ("parallel", "oblique_clairaut") for r in exp[mode]]
    positive = [r for r in rows if r["dphi_deg"] > 0]
    ours = [r[be] for r in positive for be in ("dromic_rust", "dromic_numpy")]
    require(all(r["n_solver"] == 2 for r in ours), "two roots at every positive offset")
    require(all(r["fair_grid_brent_64"]["n_solver"] == 2 for r in positive), "the grid finds two")
    misses = [r for r in rows if r["dphi_deg"] < 0]
    require(all(r["dromic_rust"]["n_solver"] == 0 for r in misses), "no root for a miss")
    newton = [r["fair_newton_5start"] for r in positive]
    stalled = [r for r in newton if r["n_solver"] != 2]

    def at(mode: str, offset: float) -> Record:
        row: Record = next(r for r in exp[mode] if r["dphi_deg"] == offset)
        return row

    snap = {r["offset_nm"]: r for r in exp["snap_band_transition"]}
    for offset, row in snap.items():
        expected = 2 if offset > 0 else 1 if offset >= -15 else 0
        require(row["n_rust"] == row["n_numpy"] == expected, f"{expected} roots at {offset} nm")
    exact_par, exact_obl = at("parallel", 0.0), at("oblique_clairaut", 0.0)
    gap, words = "max_curve_cross_gap_nanometers", {1: "one contact", 2: "two roots"}
    compiled, interpreted = exact_obl["dromic_rust"], exact_obl["dromic_numpy"]
    if compiled["n_solver"] == interpreted["n_solver"]:
        outcome = (
            f"both versions return {words[compiled['n_solver']]} "
            f"(gaps of {fixed(compiled[gap])} and {fixed(interpreted[gap])}~nanometers)"
        )
    else:
        outcome = (
            f"the compiled version returns {words[compiled['n_solver']]} "
            f"(gap {fixed(compiled[gap])}~nanometers) and the interpreted version "
            f"{words[interpreted['n_solver']]} (gap {fixed(interpreted[gap])}~nanometers)"
        )
    return {
        "TangGap": span(r[gap] for r in ours),
        "TangGapMax": fixed(max(r[gap] for r in ours), 1),
        "TangPar": fixed(1e-6 * at("parallel", 1e-12)["dromic_rust"]["max_pos_err_nanometers"]),
        "TangObl": fixed(
            1e-6 * at("oblique_clairaut", 1e-12)["dromic_rust"]["max_pos_err_nanometers"]
        ),
        "NewtonCount": span((r["n_solver"] for r in stalled), 0),
        "NewtonWorst": fixed(1e-6 * max(r["max_pos_err_nanometers"] for r in stalled), 1),
        "ExactParGap": span(exact_par[be][gap] for be in ("dromic_rust", "dromic_numpy")),
        "ExactObl": outcome,
        "SnapGap": fixed(max(r["rust_max_curve_gap_nm"] for o, r in snap.items() if o > 0)),
        "SnapGaps": ", ".join(fixed(snap[o]["rust_max_curve_gap_nm"]) for o in (0.0, -5.0, -15.0)),
    }


def experiment_3(exp: Record) -> dict[str, str]:
    records = exp["records"]
    require(not exp["anomalies"] and all(r["count_match"] for r in records), "no polar anomaly")
    polar = [r for r in records if r["kind"] == "near_polar_earth_scale"]
    exact = [r for r in records if r["kind"] == "exact_meridian_segment"]
    gap, position = "curve_cross_gap_nanometers", "pos_err_nanometers"
    out = {
        "PolarGap": fixed(max(r[gap] for r in polar)),
        "PolarPos": fixed(max(r[position] for r in polar)),
        "PolarMeridianPos": fixed(max(r[position] for r in exact)),
    }
    cases = ("oblique_35_from_45N", "oblique_70_from_45N", "parallel_at_cap_90E_away")
    for letter, case in zip("ABCD", (*cases, "meridian_from_45N"), strict=True):
        rows = [r for r in polar if r["rhumb_case"] == case]
        out[f"PolarGap{letter}"] = fixed(max(r[gap] for r in rows))
        out[f"PolarPos{letter}"] = fixed(max(r[position] for r in rows))
    for name, ellipsoid in (
        ("Wgs", "WGS84"),
        ("Oblate", "Oblate+0.01"),
        ("Prolate", "Prolate-0.01"),
    ):
        largest = max(r[position] for r in exact if r["ellipsoid"] == ellipsoid)
        out[f"MeridianPos{name}"] = fixed(largest)
    return out


def spiral_rows(exp: Record) -> tuple[list[Record], list[Record]]:
    """Bearings with a complete enumeration, and the two tightest spirals."""
    records = exp["records"]
    regular = [r for r in records if r["regime"] == "out_of_band_wgs84"]
    tight = [r for r in records if r["regime"] == "ultra_tight_106bit_check"]
    return regular, tight


def experiment_4(exp: Record, cost: Record) -> dict[str, str]:
    require(not exp["anomalies"], "no anomaly on tightly wound spirals")
    regular, tight = spiral_rows(exp)
    require(all(r["agrees_with_rule"] for r in regular), "the enumerations agree with the rule")
    perpendicular = [
        r[be]["perp_rhumb_err_nanometers"] for r in regular for be in ("rust", "numpy")
    ]
    perpendicular += [r["rust_perp_rhumb_err_nanometers"] for r in tight]
    perpendicular += [r["perp_rhumb_err_nanometers"] for r in exp["records"] if "backend" in r]
    ulps = [r["rust"]["s_rhumb_err_ulps"] for r in regular] + [r["s_rhumb_err_ulps"] for r in tight]
    times = [r["rust"]["us_per_pair"] for r in regular] + [r["rust_us_per_pair"] for r in tight]
    pieces = [e["pieces"] for e in cost["ellipsoids"]]
    searches = [s for e in cost["ellipsoids"] for s in e["searches"]]
    largest = max(s["searched_max"] for s in searches)
    require(largest <= 3.0 and max(p["max"] for p in pieces) <= 72, "the bounds of Theorem 6 hold")
    pairs = sum(p["pairs"] for p in pieces)
    return {
        "SpiralUs": span(times, 1),
        "SpiralPerp": fixed(max(perpendicular)),
        "UlpMax": fixed(max(ulps)),
        "UlpRange": span(ulps),
        "PlainLonA": fixed(tight[0]["plain_f64_lon_err_mm"]),
        "PlainLonB": fixed(tight[1]["plain_f64_lon_err_mm"]),
        "PlainPerp": fixed(max(r["plain_f64_perp_err_nanometers"] for r in tight), 3),
        "EnumCount": integer(regular[-1]["n_crossings_window"]),
        "EnumMs": integer(1e-3 * regular[-1]["enumeration_us"]),
        "PiecesPairs": integer(round(pairs, -3)),
        "PiecesMean": fixed(sum(p["mean"] * p["pairs"] for p in pieces) / pairs, 1),
        "PiecesMax": str(max(p["max"] for p in pieces)),
        "CostPairs": f"{len(searches) * cost['pairs'] / 1e6:g}~million",
        "CostMax": "3.0",
    }


def experiment_5(exp: Record) -> dict[str, str]:
    last = {
        "Unb": exp["unbounded"][-1],
        "SegH": exp["segment_high_hit_50pct"][-1],
        "SegG": exp["segment_global_random"][-1],
    }
    out = {"HighHitRate": fixed(100 * last["SegH"]["hit_fraction"])}
    for name, row in last.items():
        out[f"Rate{name}"] = fixed(row["rust_mt_m_per_s"])
        out[f"One{name}"] = rate(1e6 * row["rust_1t_m_per_s"])
        out[f"OverPy{name}"] = significant(row["rust_1t_vs_python_1t"])
        out[f"Scale{name}"] = fixed(row["mt_scaling"], 1)
    seg, brent = last["SegH"], exp["pyproj_brent64_us_per_pair"]
    compiled = 1e3 * seg["rust_1t_ms"] / seg["n"]
    closest = 1e3 * last["Unb"]["rust_1t_ms"] / last["Unb"]["n"]
    interpreted = 1e3 * seg["python_scalar_1t_ms"] / seg["n"]
    by_length = [r for r in exp["segment_by_length"] if r["kind"] == "overlapping"]
    antipodal = next(r for r in exp["segment_by_length"] if r["kind"] == "nearly antipodal")
    require(
        all(r["samples_us_per_pair"] < r["karney_us_per_pair"] for r in exp["segment_by_length"]),
        "segment queries with explicit steps are faster than those with Karney's inverse",
    )
    inverse = exp["inverse_times"]
    factors = {True: [], False: []}
    for r in inverse:
        ns = r["ns_per_pair"]
        factors[r["karney_in_vector_code"]].append(ns["inverse_karney"] / ns["inverse_samples"])
    require(
        all(
            r["ns_per_pair"]["distance_samples"] < r["ns_per_pair"]["distance_karney"]
            for r in inverse
        )
        and min(factors[True]) > 1,
        "the explicit steps are faster than Karney's method in the same code",
    )
    require(
        min(factors[False]) > max(factors[True]),
        "the factors are larger where Karney's method runs in scalar code",
    )
    return out | {
        "SameCodeFactors": f"{down(min(factors[True]))}\\text{{--}}{down(max(factors[True]))}",
        "SameCodeShort": down(factors[False][0]),
        "SameCodeAntipodal": down(factors[False][1]),
        "UsLengths": span(r["rust_1t_us_per_pair"] for r in by_length),
        "UsAntipodal": fixed(antipodal["rust_1t_us_per_pair"]),
        "RatePy": rate(1e6 / interpreted),
        "RateBrent": rate(1e6 / brent),
        "UsUnb": significant(closest, 2),
        "UsUnbSingle": fixed(1e3 * exp["unbounded"][0]["rust_1t_ms"], 1),
        "PySegH": significant(interpreted),
        "UsSegH": significant(compiled),
        "UsBrent": significant(brent),
    }


def down(x: float) -> str:
    """One decimal below ten and none above, never rounded up."""
    return str(math.floor(x)) if x >= 10 else f"{math.floor(10 * x) / 10:.1f}"


def contact_numbers(data: Record) -> dict[str, str]:
    """Gaps next to random contacts."""
    rows = {
        solver: [r for r in data["rows"] if r["solver"] == solver] for solver in ("rust", "numpy")
    }
    require(
        all(r["other_numbers_of_crossings"] == 0 for r in data["rows"]),
        "the number of crossings next to a contact is wrong at the limits only",
    )

    def gap(solver: str, i: int) -> float:
        parts = ("from_geodesic_nm", "from_loxodrome_nm", "beyond_the_gap_nm")
        return max(r[part][i] for r in rows[solver] for part in parts)

    def up(x: float) -> str:
        """One decimal, never rounded down."""
        return fixed(math.ceil(10 * x) / 10, 1)

    everything = data["rows"]
    return {
        "ContactPairs": integer(sum(r["pairs"] for r in rows["rust"])),
        "ContactEach": integer(rows["rust"][0]["pairs"]),
        "ContactGap": up(gap("rust", 2)),
        "ContactGapPy": up(gap("numpy", 2)),
        "ContactGapWorst": up(max(gap("rust", 2), gap("numpy", 2))),
        "ContactGapMedian": up(max(gap("rust", 0), gap("numpy", 0))),
        "ContactGapTail": up(max(gap("rust", 1), gap("numpy", 1))),
        "ContactConfused": up(
            max(r["contact_confused_with_two_crossings_up_to_nm"] for r in everything)
        ),
        "ContactOffLimit": up(
            max(r["contact_confused_with_a_miss_up_to_nm_from_the_limit"] for r in everything)
        ),
    }


def enumeration_numbers(data: Record) -> dict[str, str]:
    """The comparison with the enumeration."""
    require(data["wrong"] == 0, "no difference from the enumeration")
    rows, mistakes = data["rows"], data["deliberate_mistakes"]
    require(
        all(r["noticed"] == r["pairs"] > 0 for r in mistakes),
        "the comparison notices all deliberate mistakes",
    )
    return {
        "EnumRepeated": integer(data["repeated"]),
        "EnumNotOblique": integer(sum(r["not_oblique"] for r in rows)),
        "EnumMistakes": integer(sum(r["pairs"] for r in mistakes)),
        "EnumPairs": integer(data["pairs"]),
        "EnumMillion": fixed(data["pairs"] / 1e6, 1),
        "EnumLeftOut": integer(sum(r["left_out"] for r in rows)),
        "EnumTriple": integer(sum(r["with_0_1_2_3"][3] for r in rows if "segments" in r["family"])),
        "EnumDeviation": fixed(1e6 * max(r["largest"] for r in rows), 0),
    }


# Theorem 9 of the companion paper: error of the arc of a crossing in exact arithmetic for
# |f| <= 0.01 and for |f| <= 1/290. Its proof gives 5.85e-17 and 2.49e-17 rad, which is 0.16 nm.
PROVED_BOUNDS = (5.9e-17, 2.5e-17)


def sample_numbers(errors: Record) -> dict[str, str]:
    """Proved bounds of the error of the arc, and the largest measured error."""
    rows = [r for rows in errors["ellipsoids"].values() for r in rows]
    worst = max(r["error"] for r in rows)
    general, earth = PROVED_BOUNDS
    require(worst < earth < general < 1e-16, "the measured errors are below the proved bounds")
    counts = [r["newton"]["chord"]["steps"] for r in rows]
    steps = [sum(count) for count in zip(*counts, strict=True)]
    most = max(i for i, n in enumerate(steps) if n)
    require(most < len(steps) - 1, "Newton's method converges in the separated windows")

    def after(start: str, number: int) -> str:
        """Largest errors after ``1, ..., number`` steps, for a formula."""
        found = [max(r["newton"][start]["errors"][k] for r in rows) for k in range(1, number + 1)]
        require(found[-1] < 1e-20 < found[-2], f"{number} steps from the {start} are necessary")
        items = [scientific(x) for x in found]
        return "$, $".join(items[:-1]) + "$, and $" + items[-1]

    return {
        "BoundAll": scientific(general),
        "BoundEarth": scientific(earth),
        "BoundNano": fixed(earth * EQUATORIAL_RADIUS * 1e9),
        "SampleWorst": scientific(worst),
        "SampleTests": integer(sum(r["tests"] for r in rows)),
        "NewtonMost": WORDS[most],
        "NewtonTests": integer(sum(steps)),
        "NewtonChord": after("chord", 4),
        "NewtonParabola": after("parabola", 3),
    }


def merged_numbers(errors: Record) -> dict[str, str]:
    """Error of the step with merged samples, exact and as the solver computes it."""
    rows = errors["flattenings"]
    worst = max(r["largest"] for r in rows.values())
    require(worst < errors["bound"], "the errors of the step are below the proved bound")
    require(max(r["largest"] for r in errors["general"].values()) <= 1, "Theorem 9(b)")
    return {
        "MergedTests": integer(sum(r["tests"] for r in rows.values())),
        "MergedWorst": scientific(worst),
        "MergedDropEarth": scientific(rows["WGS84"]["largest_solver"]),
        "MergedDrop": scientific(max(r["largest_solver"] or 0.0 for r in rows.values())),
    }


NEWTON = ("newton, parabola", "newton, chord")
"""Newton's method with three steps from the inverse parabola, and with four from the chord."""


def newton_variant(data: Record, name: str) -> str:
    """The variant of Newton's method that is faster on this list."""
    times = data["microseconds"][name]
    return min(NEWTON, key=lambda variant: float(times[variant]))


def newton_numbers(data: Record) -> dict[str, str]:
    """Merged samples against Newton's method and sixteen samples in the same solver."""
    times, errors = data["microseconds"], data["errors"]
    for name in ("samples", *NEWTON):
        faster = [row[name] / row["solver"] for row in times.values()]
        require(min(faster) > 1, f"merged samples are faster than {name} on all lists")
        for row in errors.values():
            better = [row["solver"]["position"][i] < row[name]["position"][i] for i in (0, 1)]
            require(all(better), f"merged samples are more accurate than {name} on all lists")

    def factors(*names: str) -> str:
        found = [min(row[name] for name in names) / row["solver"] for row in times.values()]
        low, high = (math.floor(10 * x) / 10 for x in (min(found), max(found)))
        return rf"\ensuremath{{{low:.1f}\text{{--}}{high:.1f}}}"

    # Errors across the curves, for lines that meet at small angles
    classes = [row["across"] for row in data["small angles"]]
    for row in classes:
        better = [row["solver"][i] < row[k][i] for k in row if k != "solver" for i in range(3)]
        require(all(better), "merged samples are more accurate at all angles")
    counts = data["refused"].values()
    return {
        "AcrossCrossings": integer(sum(row["crossings"] for row in data["small angles"])),
        "AcrossMedian": span(row["solver"][0] for row in classes),
        "AcrossMedianNewton": span(row[name][0] for row in classes for name in NEWTON),
        "AcrossLargest": fixed(max(row["solver"][2] for row in classes), 1),
        "AcrossLargestNewton": fixed(max(row[name][2] for row in classes for name in NEWTON), 1),
        "NewtonFaster": factors(*NEWTON),
        "SamplesFaster": factors("samples"),
        "Refused": integer(sum(r["refused"] for r in counts)),
        "Computed": integer(sum(r["computed"] for r in counts)),
    }


def slope_times(data: Record) -> dict[str, str]:
    """Times that all derivatives of a crossing add to it, in microseconds."""
    added = [
        1e-3 * (row["gradients"] - row["arrays"]) for row in data["ns_per_pair"]["rust"].values()
    ]
    return {"SlopeTimes": span(added), "SlopePairs": integer(data["pairs"]["rust"])}


def slope_numbers(rows: list[Record]) -> dict[str, str]:
    """Errors of the derivatives of crossings."""
    median = {r["query"]: r["rust"]["all"][0] for r in rows}
    require(max(r["confirmed_to"] for r in rows) < 1e-15, "exact derivatives without an error")
    return {
        "SlopeCrossings": integer(sum(r["crossings"] for r in rows)),
        "SlopeMedian": scientific(max(v for k, v in median.items() if "segments" not in k)),
        "SlopeLongSegments": scientific(median["segments up to 1000 km"]),
        "SlopeShortSegments": scientific(median["segments up to 10 km"]),
        "SlopeShortestSegments": scientific(median["segments up to 100 m"]),
        "SlopeDifferences": scientific(min(r["double_differences"]["median"] for r in rows)),
    }


def earth_numbers(rows: list[Record]) -> dict[str, str]:
    """True errors on WGS84."""
    return {
        "EarthCrossings": integer(sum(r["crossings"] for r in rows)),
        "EarthMedian": span([r["position"][0] for r in rows]),
        "EarthRounded": fixed(max(r["position_rounded"][0] for r in rows)),
        "EarthClosest": fixed(rows[0]["position"][0]),
        "EarthClosestTail": fixed(rows[0]["position"][1], 1),
    }


def rounded_down(factors: list[float]) -> str:
    """Smallest and largest factor, neither of them rounded up."""
    low, high = min(factors), max(factors)
    return rf"{math.floor(10 * low) / 10:.1f}\text{{--}}{math.floor(high)}"


LIBRARY = "tuned"
"""The build of GeographicLib with which the paper compares, for this processor."""


def comparison_numbers(data: Record) -> dict[str, str]:
    """Accuracy and speed against GeographicLib."""
    rows = data["rows"]
    pairs = [
        (r["dromic"][name][i], r[LIBRARY][name][i], r["numpy"][name][i])
        for r in rows
        for name in r["dromic"]
        if name != "azimuth"
        for i in range(3)
    ]
    require(
        all(ours < theirs for ours, theirs, _ in pairs),
        "the compiled solver has the smaller errors for all lengths and places",
    )
    interpreted = [own / theirs for _, theirs, own in pairs]
    lists = [r["ns"][LIBRARY] / r["ns"]["dromic"] for r in rows]
    alone = [r["ns"][LIBRARY] / r["ns"]["compiled call"] for r in rows]
    anywhere = rows[0]
    require(anywhere["points"] == "anywhere", "the first row contains points anywhere")
    azimuths = [
        (r["problem"], i, r["dromic"]["azimuth"][i] / r[LIBRARY]["azimuth"][i])
        for r in rows
        if "azimuth" in r["dromic"]
        for i in range(3)
    ]
    behind = [(problem, i, q) for problem, i, q in azimuths if q > 1]
    require(
        all(q < 1.01 or (problem == "geodesic_direct" and i == 2) for problem, i, q in behind),
        "larger errors of azimuths are ties or largest errors of the direct problem",
    )
    testset = data["testset"]

    def repeated(measure: str) -> tuple[list[float], list[float]]:
        """Quotients of the medians and the 99% quantiles, and those of the largest errors."""
        rows = [r["quotients_median_99_largest"] for r in data["other_random_numbers"]]
        sets = [q for row in rows for q in row.get(measure, [])]
        return [x for q in sets for x in q[:2]], [q[2] for q in sets]

    (typical, largest), (turned, most_turned) = repeated("place"), repeated("azimuth")
    require(
        max(typical + turned) < 1,
        "medians and 99% quantiles are smaller for all sets of random numbers",
    )
    kinds = {(r["problem"], r["points"]): r for r in rows}
    antipodal = kinds["geodesic_inverse", "nearly antipodal"]
    vertices = kinds["geodesic_inverse", "ending close to vertices"]
    between = kinds["geodesic_inverse", "between vertices"]
    east, west = (data["azimuth_ranges"][half] for half in ("0 to 180", "180 to 360"))
    return {
        "AzimuthEast": scientific(east["dromic"]),
        "AzimuthEastLib": scientific(east["geographiclib"]),
        "AzimuthWest": scientific(west["dromic"]),
        "AzimuthWestLib": scientific(west["geographiclib"]),
        "AzimuthWestMirrored": scientific(west["mirrored"]),
        "AzimuthWestRounded": scientific(west["rounded"]),
        "KarneyAntipodal": small(antipodal["dromic"]["course"][1]),
        "KarneyAntipodalLib": small(antipodal[LIBRARY]["course"][1]),
        "KarneyVertices": small(vertices["dromic"]["course"][0]),
        "KarneyVerticesLib": small(vertices[LIBRARY]["course"][0]),
        "KarneyBetween": integer(between["dromic"]["course"][2] / 1e7),
        "KarneyBetweenLib": integer(between[LIBRARY]["course"][2] / 1e7),
        "RepeatedMost": fixed(math.ceil(100 * max(typical)) / 100),
        "RepeatedLargest": f"{fixed(min(largest))}\\text{{--}}{fixed(max(largest))}",
        "RepeatedAhead": integer(sum(x < 1 for x in largest)),
        "RepeatedCases": integer(len(largest)),
        "RepeatedAzimuthMost": fixed(math.ceil(100 * max(turned)) / 100),
        "RepeatedAzimuthAhead": integer(sum(x < 1 for x in most_turned)),
        "RepeatedAzimuthCases": integer(len(most_turned)),
        "KarneyVersion": data["version"],
        "KarneyMachine": plain_name(data["processor"]),
        "KarneyUnit": unit_name(data["vector_unit"]),
        "KarneyCompiler": compiler(data["compilers"][0]),
        "KarneyRust": compiler(data["compilers"][1]),
        "KarneyList": integer(data["list"]),
        "KarneyProblems": integer(sum(r["count"] for r in rows)),
        "KarneyEach": integer(anywhere["count"]),
        "KarneyKinds": integer(len(rows)),
        "KarneySpeed": rounded_down(lists),
        "KarneySingle": integer_span(r["ns"]["single call"] for r in rows),
        "KarneyAlone": rounded_down(alone),
        "KarneyNsInverse": integer(anywhere["ns"]["dromic"]),
        "KarneyNsInverseLib": integer(anywhere["ns"][LIBRARY]),
        "KarneyNsInverseSingle": integer(anywhere["ns"]["compiled call"]),
        "KarneyMedianInverse": small(anywhere["dromic"]["length"][0]),
        "KarneyMedianInverseLib": small(anywhere[LIBRARY]["length"][0]),
        "KarneyAzimuthOurs": integer(len(azimuths) - len(behind)),
        "KarneyAzimuthValues": integer(len(azimuths)),
        "KarneyValues": integer(len(pairs)),
        "DistancePairs": integer(data["by_distance"][0]["count"]),
        "KarneyInterpreted": integer(math.ceil(100 * (max(interpreted) - 1))),
        "KarneyInterpretedAhead": integer(sum(x > 1 for x in interpreted)),
        "KarneyReference": fixed(data["reference"]["length"]),
        "KarneyReferenceCount": integer(data["reference"]["geodesics"]),
        "KarneyTestset": integer(data["reference"]["testset_geodesics"]),
        "KarneyTestsetReference": scientific(data["reference"]["testset_length"]),
        "KarneyTestsetOurs": fixed(max(part["dromic"][2] for part in testset), 1),
        "KarneyTestsetTheirs": fixed(max(part[LIBRARY][2] for part in testset), 1),
    }


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def rounded_numbers(data: Record) -> dict[str, str]:
    """The proof of the bound for the distance in double precision, and its tests."""
    cover, audit, start = data["cover"], data["audit"], data["start"]
    parts = [cover[name] for name in ("regular", "antipodal", "cusps")]
    lengths = audit["lengths"]
    require(cover["limits"] == [8.29e-9, 2.48e-15], "the limits of the boxes")
    require(
        data["bound"] < 8.5e-9 and data["relative_bound"] < 2.5e-15, "the bound of the distance"
    )
    require(not any(part["open"] for part in parts), "the bound holds in all boxes")
    require(audit["outside"] == 0, "every number is in its interval")
    require(start["largest_error"] < 1, "the start is as good as its data")
    return {
        "RoundedBoxes": integer(sum(part["boxes"] for part in parts) / 1e6),
        "RoundedMinutes": integer(cover["seconds"] / 60),
        "RoundedThreads": integer(cover["threads"]),
        "RoundedConstants": integer(data["constants"]["count"]),
        "RoundedPairs": integer(audit["pairs"]),
        "RoundedAntipodal": integer(audit["antipodal"] + audit["cusps"]),
        "RoundedLengths": integer(lengths["pairs"]),
        "RoundedLargest": fixed(1e9 * lengths["largest_error"], 1),
        "RoundedShare": integer(math.ceil(100 * lengths["largest_share_of_bound"])),
        "RoundedStarts": integer(start["problems"]),
    }


def table(caption: str, label: str, font: str, setup: str, body: list[str], note: str = "") -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        font,
        setup,
        *body,
        r"\end{tabular}",
    ]
    if note:
        lines += [r"\vspace{3pt}", rf"\parbox{{0.98\linewidth}}{{\footnotesize {note}}}"]
    return "\n".join([line for line in lines if line] + [r"\end{table}"]) + "\n"


def table_exp1b(exp: Record) -> str:
    adv = exp["adversarial_suite"]
    edge = adv["window_edge_unbounded"].values()
    polar, shallow = adv["near_polar_within_and_next"], adv["near_polar_shallow_rhumbs"]
    over_pole, spiral = adv["exact_meridian_within_over_pole"], adv["tight_spiral_next_within"]
    meridian, prolate = adv["exact_meridian_unbounded"], adv["prolate_tight_spirals"]
    ends, near = adv["endpoints_and_collinear"], adv["near_meridional_and_equatorial"]
    triple = len(adv["triple_root_inflection"]) + len(adv["triple_root_scale_comparison"])
    require(ends["passed"] == ends["total"], "all cases with common end points")
    require(near["passed"] == near["total"], "all curves close to a meridian or to the equator")
    rows = [
        (
            "Closest crossing near the ends of one revolution",
            sum(e["tried"] for e in edge),
            sum(e["tried"] for e in edge),
            r"scan of a wider range",
        ),
        (
            r"Geodesics within $1^\circ$ of a meridian",
            polar["n_cases"],
            polar["n_deep_independent_cases"],
            "scan of the polar caps",
        ),
        (
            "Nearly parallel loxodromes near a pole",
            shallow["n_cases"],
            shallow["n_independent_checked_lines"],
            "scan of all sheets",
        ),
        (
            "Exact meridians, all crossings over the poles",
            over_pole["n_cases"],
            over_pole["n_cases"],
            r"inversion of $\psi$",
        ),
        (
            "Exact meridians, closest crossing",
            meridian["n_cases"],
            meridian["n_cases"],
            r"inversion of $\psi$",
        ),
        (
            r"Spirals down to $10^{-13}$ degrees from a parallel",
            spiral["random_n_cases"] + len(spiral["ladder_rows"]),
            spiral["random_brentq_checked"] + len(spiral["ladder_rows"]),
            "Brent's method",
        ),
        (r"\quad for $f = -0.01$", prolate["n_cases"], 0, "gap to both curves only"),
        ("Triple contacts", triple, triple, "Proposition~\\ref{prop:conditioning}(b)"),
        (
            "Common endpoints, curves close to a meridian or to the equator",
            ends["total"] + near["total"],
            ends["total"] + near["total"],
            "exact cases",
        ),
    ]
    body = [
        r"\begin{tabular}{@{}lrrl@{}}",
        r"\toprule",
        r"Family & Cases & Compared & Reference \\",
        r"\midrule",
        *(rf"{a} & ${integer(n)}$ & ${integer(m)}$ & {r} \\" for a, n, m, r in rows),
        r"\bottomrule",
    ]
    caption = (
        "Difficult cases. The third column counts the cases in which the reference finds the crossings "
        "itself. The solver missed none of them, except in three triple contacts whose curves separate "
        r"by less than $0.3$~nanometers."
    )
    return table(caption, "tab:exp1b", r"\footnotesize", r"\setlength{\tabcolsep}{4.5pt}", body)


def table_exp1c(exp: Record) -> str:
    held = exp["held_out_records"]
    names = {
        "WGS84": "WGS84 ($1/298.26$)",
        "GRS80": "GRS80 ($1/298.26$)",
        "Mars": "Mars ($1/169.89$)",
        "Sphere": "Sphere ($f = 0$)",
        "Oblate+0.01": "Oblate ($+0.01$)",
        "Prolate-0.01": "Prolate ($-0.01$)",
    }
    lines = []
    for ellipsoid, name in names.items():
        for backend, label in (("rust", "compiled"), ("numpy", "interpreted")):
            rows = [r for r in held if (r["ellipsoid"], r["backend"]) == (ellipsoid, backend)]
            if not rows:
                continue
            seg = [r for r in rows if r["kind"] == "segment"]
            unb = [r for r in rows if r["kind"] == "unbounded"]
            cells = [
                str(len(rows)),
                fixed(max(r["max_curve_cross_gap_nanometers"] for r in seg)),
                fixed(max(r["max_pos_err_nanometers"] for r in seg)),
                fixed(max(r["max_curve_cross_gap_nanometers"] for r in unb)),
                fixed(max(r["max_pos_err_nanometers"] for r in unb)),
            ]
            lines.append(f"{name} & {label} & " + " & ".join(cells) + r" \\")
    body = [
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r" & & & \multicolumn{2}{c}{Segments} & \multicolumn{2}{c}{Lines} \\",
        r"\cmidrule(lr){4-5}\cmidrule(l){6-7}",
        r"Ellipsoid & Version & Cases & gap & position & gap & position$^\dagger$ \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
    ]
    normal = [
        r["max_pos_err_nanometers"]
        for r in held
        if r["kind"] == "unbounded" and "window_edge" not in r["case"]
    ]
    note = (
        r"$^\dagger$On non-spherical ellipsoids, the largest position errors belong to two pairs of "
        r"lines that cross about half a revolution from the origin of the geodesic, at angles between "
        r"$0.5^\circ$ and $2.5^\circ$, which amplify transverse errors by up to "
        r"$1/\sin 0.5^\circ \approx 115$. Across all other lines, position errors remain within "
        rf"{span(normal, 1)}~nanometers."
    )
    caption = (
        "Further cases on six ellipsoids, verified against 84-digit numerical integration of the "
        r"differential equations. Columns report the maximum gap (Appendix~\ref{app:oracles}) and the "
        "maximum surface position error in nanometers. Segment geometries intersect at angles of "
        r"$6^\circ$ and above."
    )
    setup = r"\setlength{\tabcolsep}{6pt}"
    return table(caption, "tab:exp1c", r"\footnotesize", setup, body, note)


def meters(nanometers: float) -> str:
    return f"${scientific(1e-9 * nanometers)}$"


def table_exp2(exp: Record) -> str:
    offsets = (1.0, 1e-4, 1e-9, 1e-10, 1e-11, 1e-12, 0.0, -1e-12)

    def distance(m: float) -> str:
        if m == 0:
            return "---"
        if m >= 1e3:
            return f"{integer(m / 1e3) if m >= 1e5 else significant(m / 1e3)}~km"
        return f"{significant(m)}~m" if m >= 1 else f"{fixed(100 * m, 1)}~cm"

    def error(row: Record) -> str:
        nm = row["max_pos_err_nanometers"]
        return "---" if not math.isfinite(nm) or row["n_solver"] == 0 else meters(nm)

    def lines(mode: str) -> list[str]:
        out = []
        for offset in offsets:
            row = next(r for r in exp[mode] if r["dphi_deg"] == offset)
            ours = row["dromic_rust"]
            sign = "" if offset >= 0 else "-"
            name = "$0$" if offset == 0 else f"${sign}10^{{{round(math.log10(abs(offset)))}}}$"
            found = ours["n_solver"] > 0
            cells = [name, str(row["n_oracle"]), distance(row["oracle_root_separation_m"] or 0.0)]
            cells += [str(ours["n_solver"])]
            cells += [
                fixed(ours["max_curve_cross_gap_nanometers"]) if found else "---",
                error(ours),
            ]
            for method in ("dromic_numpy", "fair_newton_5start", "fair_grid_brent_64"):
                cells += [str(row[method]["n_solver"]), error(row[method])]
            out.append(" & ".join(cells) + r" \\")
        return out

    body = [
        r"\begin{tabular}{@{}rrrrrrrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Exact} & \multicolumn{3}{c}{Compiled solver} & "
        r"\multicolumn{2}{c}{Interpreted} & \multicolumn{2}{c}{Newton} & \multicolumn{2}{c}{Scan} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(l){11-12}",
        r"Offset & $n$ & distance & $n$ & gap & error & $n$ & error & $n$ & error & $n$ & error \\",
        r"\midrule",
        r"\multicolumn{12}{@{}l}{\emph{(a) A parallel at the vertex of a geodesic, $55^\circ\mathrm{N}$}} \\",
        *lines("parallel"),
        r"\midrule",
        r"\multicolumn{12}{@{}l}{\emph{(b) An oblique loxodrome with the bearing $45^\circ$}} \\",
        *lines("oblique_clairaut"),
        r"\bottomrule",
    ]
    caption = (
        "Crossings near a contact on WGS84. The offset is in degrees of latitude. Columns report the "
        r"crossing count $n$, the inter-root separation, the maximum gap (Appendix~\ref{app:oracles}) in "
        "nanometers, and the maximum surface position error in meters. At zero offset, IEEE~754 input "
        "rounding leaves a $0.33$-nanometer miss in~(a) and two distinct crossings in~(b)."
    )
    setup = r"\setlength{\tabcolsep}{3.2pt}"
    return table(caption, "tab:exp2", r"\scriptsize", setup, body)


def table_exp4(exp: Record) -> str:
    regular, tight = spiral_rows(exp)

    def duration(us: float) -> str:
        return rf"{significant(us)}~$\mu$s" if us < 1e3 else f"{significant(1e-3 * us)}~ms"

    def first_cells(row: Record, ulps: float, gap: float) -> list[str]:
        return [
            f"$10^{{{round(math.log10(row['eps_deg']))}}}$",
            f"$-{integer(abs(row['oracle_sheet_k']))}$",
            f"${scientific(row['oracle_s_rhumb_km'], 3)}$",
            fixed(ulps),
            fixed(gap),
        ]

    lines = []
    for r in regular:
        rust = r["rust"]
        cells = first_cells(r, rust["s_rhumb_err_ulps"], rust["perp_rhumb_err_nanometers"])
        cells += [
            fixed(rust["us_per_pair"]),
            integer(r["numpy"]["us_per_pair"]),
            integer(r["n_crossings_window"]),
            duration(r["enumeration_us"]),
        ]
        lines.append(" & ".join(cells) + r" \\")
    for r in tight:
        cells = first_cells(r, r["s_rhumb_err_ulps"], r["rust_perp_rhumb_err_nanometers"])
        cells += [fixed(r["rust_us_per_pair"]), "", "", ""]
        lines.append(" & ".join(cells) + r" \\")
    body = [
        r"\begin{tabular}{@{}rrcrrrrrr@{}}",
        r"\toprule",
        r" & & & & & \multicolumn{2}{c}{First-integer rule} & "
        r"\multicolumn{2}{c}{All crossings in the range} \\",
        r"\cmidrule(lr){6-7}\cmidrule(l){8-9}",
        r"$\epsilon$ (deg) & Sheet $k$ & $s_r$ (km) & Error & Gap & compiled & interpreted & number & time \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
    ]
    caption = (
        r"Closest crossing for tightly wound loxodromes on WGS84. Their bearing is $90^\circ + \epsilon$, "
        "and they start outside the band of the geodesic. The columns contain the error of $s_r$ in "
        "units in the last place, the gap to the loxodrome in nanometers, the time per pair in "
        "microseconds on one core with the first-integer rule, and the number of all crossings with "
        r"$|s_g| \le J_{\mathrm{best}} - s_{r,\min}$ with the time that the compiled code takes for "
        "them. Blank entries were not measured."
    )
    setup = r"\setlength{\tabcolsep}{4.5pt}"
    return table(caption, "tab:exp4", r"\footnotesize", setup, body)


def table_exp5(exp: Record, cores: str) -> str:
    groups = ("unbounded", "segment_high_hit_50pct", "segment_global_random")
    lines = []
    for rows in zip(*(exp[g] for g in groups), strict=True):
        n = rows[0]["n"]
        cells = [f"${integer(n)}$"]
        for row in rows:
            for key in ("rust_1t_ms", "rust_mt_ms", "python_scalar_1t_ms"):
                cells.append(significant(1e3 * row[key] / n, 2 if key.startswith("rust") else 3))
        lines.append(" & ".join(cells) + r" \\")
    body = [
        r"\begin{tabular}{@{}rrrrrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Lines} & \multicolumn{3}{c}{Overlapping segments} & "
        r"\multicolumn{3}{c}{Segments anywhere} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
        rf"Pairs & 1 core & {cores} & interp." + rf" & 1 core & {cores} & interp." * 2 + r" \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
    ]
    brent = exp["pyproj_brent64_us_per_pair"]
    caption = (
        "Time per pair in microseconds, the shortest of repeated runs, for the compiled solver and for the "
        "interpreted version on one core. For comparison, the scan with PROJ and Brent's method at $64$ "
        rf"intervals takes ${significant(brent)}$~microseconds per pair of overlapping segments."
    )
    setup = r"\setlength{\tabcolsep}{4pt}"
    return table(caption, "tab:exp5", r"\footnotesize", setup, body)


def length(meters: float) -> str:
    """A length with two significant digits."""
    unit, value = ("km", meters / 1e3) if meters >= 1e3 else ("m", meters)
    digits = 1 - math.floor(math.log10(value))
    return f"{fixed(value, 1) if digits > 0 else integer(round(value, digits))}~{unit}"


def table_same_code(exp: Record) -> str:
    """Times for the geodesic between two points by both methods in the same code."""
    lines = []
    for r in sorted(exp["inverse_times"], key=lambda r: r.get("length_m", 1e9)):
        ns = r["ns_per_pair"]
        name = r["points"]
        if "length_m" in r:
            meters = r["length_m"]
            distance = f"{integer(meters / 1e3)}~km" if meters >= 1e3 else f"{integer(meters)}~m"
            name = f"{distance} apart"
        cells = [name, *(fixed(ns[f"inverse_{k}"], 1) for k in ("samples", "karney"))]
        cells += [down(ns["inverse_karney"] / ns["inverse_samples"])]
        cells += ["vector units" if r["karney_in_vector_code"] else "scalar code"]
        lines.append(" & ".join(cells) + r" \\")
    body = [
        r"\begin{tabular}{@{}lrrrl@{}}",
        r"\toprule",
        r"Points & Explicit steps & Karney's method & Factor & Karney's method in \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
    ]
    caption = (
        "Time in nanoseconds for the distance and both azimuths between two points, in batches of "
        "$100{,}000$ pairs on one processor core. Both methods execute in our compiled solver, with "
        "Karney's method invoked at flattening $1/289$. Speedup factors are rounded down. Timings are "
        r"measured independently of Table~\ref{tab:comparison}."
    )
    return table(caption, "tab:same-code", r"\small", r"\setlength{\tabcolsep}{8pt}", body)


def table_lengths(exp: Record) -> str:
    """Time of segment queries by the length of the geodesic."""
    lines = []
    for r in exp["segment_by_length"]:
        name = "nearly antipodal" if r["kind"] != "overlapping" else length(r["median_length_m"])
        times = [r[k] for k in ("rust_1t_us_per_pair", "samples_us_per_pair", "karney_us_per_pair")]
        cells = [name, rf"${100 * r['hit_fraction']:.0f}\%$", *(fixed(t) for t in times)]
        lines.append(" & ".join(cells) + r" \\")
    body = [
        r"\begin{tabular}{@{}rrrrr@{}}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Explicit steps} & Karney's method \\",
        r"\cmidrule(lr){3-4}\cmidrule(l){5-5}",
        r"Geodesic & Crossing & WGS84 & $f = 1/291$ & $f = 1/289$ \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
    ]
    caption = (
        "Time per pair of segments in microseconds for geodesics of different lengths, "
        "with $100{,}000$ pairs on one processor core. The first column contains the median length of "
        "the geodesics. For flattenings above $1/290$ the solver computes the geodesic between two "
        "points by Karney's method, so the last two columns compare both methods."
    )
    return table(caption, "tab:lengths", r"\small", r"\setlength{\tabcolsep}{8pt}", body)


EARTH_QUERIES = {
    "closest, random": "Closest crossing",
    "closest, polar": r"\quad geodesic near a pole",
    "closest, spiral": r"\quad tightly wound loxodrome",
    "next": "Next crossing",
    "all in a window": "All crossings in a range",
    "segments up to 1000 km": r"Segments up to $1{,}000$~km",
    "segments up to 10 km": r"\quad up to $10$~km",
    "segments up to 100 m": r"\quad up to $100$~m",
    "segments, nearly antipodal": r"\quad geodesic nearly antipodal",
}


def nanometers(x: float) -> str:
    """Two decimals for small numbers and powers of ten for large ones."""
    return fixed(x) if x < 10 else fixed(x, 1) if x < 1000 else f"${scientific(x)}$"


def table_exp6(rows: list[Record]) -> str:
    lines = []
    for r in rows:
        cells = [EARTH_QUERIES[r["query"]], f"${integer(r['crossings'])}$"]
        for key in ("position", "s_geod", "s_rhumb"):
            cells += [nanometers(v) for v in r[key][:2]]
        lines.append(" & ".join(cells) + r" \\")
    body = [
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Position} & \multicolumn{2}{c}{$s_g$} & \multicolumn{2}{c}{$s_r$} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
        r"Query & Crossings & median & $99\%$ & median & $99\%$ & median & $99\%$ \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
    ]
    caption = (
        "True errors of the compiled solver on WGS84 in nanometers, against crossings that were "
        "computed again from the same inputs in 45-digit arithmetic. The columns contain the median "
        r"and the $99\%$ quantile."
    )
    return table(caption, "tab:exp6", r"\small", r"\setlength{\tabcolsep}{5pt}", body)


NEWTON_LISTS = {
    "random": "Closest crossing",
    "polar": r"\quad geodesic near a pole",
    "spiral": r"\quad tightly wound loxodrome",
    "alone": r"\quad one pair at a time",
    "next": "Next crossing",
    "segments": r"Segments up to $1{,}000$~km",
}


def table_newton(data: Record) -> str:
    """Times and errors of merged samples, of Newton's method, and of sixteen samples."""
    lines = []
    for key, label in NEWTON_LISTS.items():
        methods = ("solver", newton_variant(data, key), "samples")
        cells = [label, *(fixed(data["microseconds"][key][m]) for m in methods)]
        errors = data["errors"].get(key)
        for place in (0, 1):
            cells += [nanometers(errors[m]["position"][place]) if errors else "" for m in methods]
        lines.append(" & ".join(cells) + r" \\")
    count = {row["solver"]["crossings"] for row in data["errors"].values()}
    require(len(count) == 1, "the errors belong to the same number of crossings on every list")
    body = [
        r"\begin{tabular}{@{}lrrrrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Time ($\mu$s)} & \multicolumn{3}{c}{Median error} "
        r"& \multicolumn{3}{c}{$99\%$ quantile} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
        r"Query & confluent & Newton & sixteen & confluent & Newton & sixteen & confluent & Newton & sixteen \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
    ]
    caption = (
        "The confluent step, the faster Newton variant, and the sixteen-point formula within the same "
        "compiled solver on WGS84. Timings report the fastest of repeated single-core runs per pair in "
        r"batches of $20{,}000$ to $100{,}000$ pairs, and in the fourth row for single-pair invocation. "
        "Errors, in nanometers, measure surface position displacement over the first "
        rf"${integer(count.pop())}$ crossings of each workload against 45-digit arithmetic. The factors "
        "in the text belong to unrounded times and are rounded down. Single pairs run in a compiled "
        r"loop, whereas the times of Table~\ref{tab:exp5} include the call from Python."
    )
    return table(caption, "tab:newton", r"\footnotesize", r"\setlength{\tabcolsep}{2.2pt}", body)


INVERSE_POINTS = {
    "anywhere": "anywhere",
    "1000 km": r"$1{,}000$~km apart",
    "100 km": r"$100$~km apart",
    "10 km": r"$10$~km apart",
    "100 m": r"$100$~m apart",
    "1 m": r"$1$~m apart",
}


ENUMERATED = (
    ("Closest crossing of two random lines", "lines", "WGS84", "rust"),
    ("Closest crossing of lines in whole degrees", "lines in whole degrees", "WGS84", "rust"),
    ("Closest crossing, loxodrome along a meridian", "lines along a meridian", "WGS84", "rust"),
    ("All crossings of segments of all sizes", "segments of all sizes", "WGS84", "rust"),
    (
        "All crossings of segments across the equator",
        "segments across the equator",
        "WGS84",
        "rust",
    ),
    ("All crossings in a range, and the next one", "ranges", "WGS84", "rust"),
)


def table_completeness(data: Record) -> str:
    """The comparison with the enumeration, for the main text."""
    rows = {(r["family"], r["ellipsoid"], r["solver"]): r for r in data["rows"]}
    lines, used = [], set()

    def line(text: str, *parts: Record) -> str:
        numbers = (sum(r[key] for r in parts) for key in ("pairs", "crossings", "wrong"))
        return text + "".join(f" & ${integer(n)}$" for n in numbers) + r" \\"

    for text, *key in ENUMERATED:
        used.add(tuple(key))
        lines.append(line(text, rows[tuple(key)]))
    others = [r for key, r in rows.items() if key not in used and key[2] == "rust"]
    lines.append(line(r"Lines and segments on the sphere and for $f = \pm 0.01$", *others))
    lines.append(
        line(
            "Lines and segments, interpreted version",
            *(r for k, r in rows.items() if k[2] == "numpy"),
        )
    )
    body = [
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"Query & Pairs & Crossings & Missed or false \\",
        r"\midrule",
        *lines,
        r"\midrule",
        line("All", *data["rows"]),
        r"\bottomrule",
    ]
    caption = (
        "Comparison against a partition-free enumeration that invokes none of our theorems. For "
        "unbounded lines, the enumeration collects all crossings within three half-revolutions on both "
        "sides, confirming that the reported closest crossing attains the minimum. For all other "
        "queries, crossing counts are compared directly. Every position and arc length must agree to "
        r"within $1~\mu$m transversely."
    )
    return table(caption, "tab:completeness", r"\small", r"\setlength{\tabcolsep}{8pt}", body)


COMPARED = (
    ("Explicit steps", None, None, None),
    ("Distance, points anywhere", "geodesic_inverse", "anywhere", "length"),
    (r"\quad $1{,}000$~km apart", "geodesic_inverse", "1000 km", "length"),
    (r"\quad $10$~km apart", "geodesic_inverse", "10 km", "length"),
    ("Path between nearly antipodal points", "geodesic_inverse", "nearly antipodal", "course"),
    ("Endpoint of a geodesic", "geodesic_direct", "anywhere", "place"),
    ("Crossing of two geodesics, anywhere", "geodesic_intersect", "anywhere", "place"),
    (r"\quad within $1{,}000$~km", "geodesic_intersect", "1000 km", "place"),
    (r"\quad within $10$~km", "geodesic_intersect", "10 km", "place"),
    ("Karney's series in both libraries", None, None, None),
    ("Length of a loxodrome", "rhumb_inverse", "anywhere", "length"),
    ("Endpoint of a loxodrome", "rhumb_direct", "anywhere", "place"),
)


def small(x: float) -> str:
    """Two significant digits, with a power of ten below 0.001 and above 1000."""
    if x < 0.001 or x >= 1000:
        return f"${scientific(x)}$"
    return significant(x, 2)


def table_comparison(data: Record) -> str:
    rows = {(r["problem"], r["points"]): r for r in data["rows"]}
    lines = []
    for text, problem, points, measure in COMPARED:
        if problem is None:
            lines += [r"\midrule", rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{text}}}}} \\"]
            continue
        r = rows[problem, points]
        cells = [text]
        for method in ("dromic", LIBRARY):
            cells += [small(r[method][measure][i]) for i in (0, 2)]
        cells += [integer(r["ns"][k]) for k in ("dromic", "compiled call", LIBRARY)]
        lines.append(" & ".join(cells) + r" \\")
    body = [
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Our errors} & \multicolumn{2}{c}{GeographicLib} & \multicolumn{3}{c}{Time (ns)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-8}",
        r"Problem & median & largest & median & largest & batch & single & library \\",
        *lines,
        r"\bottomrule",
    ]
    caption = (
        r"Errors in nanometers and per-problem runtime on WGS84 for our solver and GeographicLib~\resKarneyVersion{} "
        r"compiled for the same processor. Each row evaluates $\resKarneyEach$ random problems against "
        r"45-digit reference arithmetic. The error of the \emph{path} is the distance between the "
        r"computed and the exact geodesic at the endpoint. For geodesics longer than $10{,}000$~km, it "
        r"is the larger of this distance and the one at $10{,}000$~km. Single-core times are reported "
        r"for a batch of $\resKarneyList$ problems and for single-call invocation in compiled loops, on "
        r"the Intel Xeon of Section~\ref{sec:experiments}. "
        r"Appendix~\ref{app:comparison} tabulates all \resKarneyKinds{} problem categories."
    )
    return table(caption, "tab:comparison", r"\footnotesize", r"\setlength{\tabcolsep}{5pt}", body)


PROBLEM_NAMES = {
    "geodesic_inverse": "Geodesic between two points",
    "geodesic_direct": "Direct problem of geodesics",
    "geodesic_intersect": "Closest crossing of two geodesics",
    "rhumb_inverse": "Loxodrome between two points",
    "rhumb_direct": "Direct problem of loxodromes",
}


def points_of(problem: str, points: str) -> str:
    if problem == "geodesic_intersect" and points != "anywhere":
        return INVERSE_POINTS[points].replace(" apart", "").replace("$1", "within $1", 1)
    if problem.endswith("direct") and points != "anywhere":
        return INVERSE_POINTS[points].replace(" apart", "")
    if points == "anywhere":
        return "anywhere"
    return INVERSE_POINTS.get(points, points)


def table_comparison_full(data: Record) -> str:
    """Errors of all lengths and places, and all times."""
    lines = []
    last = ""
    for r in data["rows"]:
        if r["problem"] != last:
            last = r["problem"]
            lines += [
                r"\midrule",
                rf"\multicolumn{{11}}{{@{{}}l}}{{\emph{{{PROBLEM_NAMES[last]}}}}} \\",
            ]
        for measure in (m for m in r["dromic"] if m != "azimuth"):
            first = measure == next(iter(r["dromic"]))
            metric_label = {"place": "position", "course": "path"}.get(measure, measure)
            cells = [points_of(last, r["points"]) if first else "", metric_label]
            for method in ("dromic", LIBRARY):
                cells += [small(x) for x in r[method][measure]]
            spent = (r["ns"][k] for k in ("dromic", "compiled call", LIBRARY))
            cells += [integer(x) if first else "" for x in spent]
            lines.append(" & ".join(cells) + r" \\")
    body = [
        r"\begin{tabular}{@{}llrrrrrrrrr@{}}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{Our solver} & \multicolumn{3}{c}{GeographicLib} & \multicolumn{3}{c}{Time (ns)} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}",
        r"Points & Metric & median & $99\%$ & largest & median & $99\%$ & largest & batch & single & library \\",
        *lines,
        r"\bottomrule",
    ]
    caption = (
        r"Complete summary of arc-length, path, and position errors in nanometers over $\resKarneyEach$ "
        r"random problems per category, together with per-problem timings as in Table~\ref{tab:comparison}."
    )
    return table(
        caption, "tab:comparison-full", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}", body
    )


def table_comparison_azimuths(data: Record) -> str:
    lines, last = [], ""
    for r in data["rows"]:
        if "azimuth" not in r["dromic"]:
            continue
        if r["problem"] != last:
            last = r["problem"]
            rule = [r"\addlinespace"] if lines else []
            lines += [*rule, rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{PROBLEM_NAMES[last]}}}}} \\"]
        cells = [points_of(last, r["points"])]
        for method in ("dromic", LIBRARY):
            cells += [f"${scientific(x)}$" for x in r[method]["azimuth"]]
        lines.append(" & ".join(cells) + r" \\")
    body = [
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Our solver} & \multicolumn{3}{c}{GeographicLib} \\",
        r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
        r"Points & median & $99\%$ & largest & median & $99\%$ & largest \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
    ]
    caption = (
        r"Errors of the azimuths in degrees, for the problems of Table~\ref{tab:comparison-full}. For "
        "a geodesic between two points, the larger error of its two azimuths counts. The azimuths of "
        r"both libraries lie between $-180^\circ$ and $180^\circ$. For western ones our solver treated "
        "the mirrored problem."
    )
    return table(
        caption, "tab:comparison-azimuths", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}", body
    )


ARCHIVED = (
    "results",
    "sample_error",
    "cost_bound",
    "wgs84_accuracy",
    "geographiclib_comparison",
    "crossing_slopes_accuracy",
    "enumeration_test",
    "contact_gap",
    "merged_error",
    "newton_steps",
    "gradient_times",
    "rounding_bound",
)


def archived() -> dict[str, Any]:
    """The archived results of all scripts, by the name of their file."""
    return {
        name: json.loads((PAPER_DIR / f"{name}.json").read_text(encoding="utf-8"))
        for name in ARCHIVED
    }


def all_numbers(data: dict[str, Any]) -> dict[str, str]:
    """All measured numbers of the text, by the name of their macro without ``\\res``."""
    results, newton, gradients = (data[k] for k in ("results", "newton_steps", "gradient_times"))
    comparison = data["geographiclib_comparison"]
    require(not results["exp1_completeness"]["anomalies"], "no anomaly in the held-out evaluations")
    return {
        **machine(results["metadata"], [newton["machine"], gradients["machine"]], comparison),
        "OracleProj": fixed(results["oracle_self_consistency"]["geod_vs_pyproj_max_nanometers"]),
        **experiment_1(results["exp1_completeness"]),
        **experiment_2(results["exp2_tangency"]),
        **experiment_3(results["exp3_near_polar"]),
        **experiment_4(results["exp4_spirals"], data["cost_bound"]),
        **experiment_5(results["exp5_throughput"]),
        **sample_numbers(data["sample_error"]),
        **merged_numbers(data["merged_error"]),
        **newton_numbers(newton),
        **enumeration_numbers(data["enumeration_test"]),
        **contact_numbers(data["contact_gap"]),
        **earth_numbers(data["wgs84_accuracy"]),
        **comparison_numbers(comparison),
        **slope_numbers(data["crossing_slopes_accuracy"]),
        **slope_times(gradients),
        **rounded_numbers(data["rounding_bound"]),
    }


def main() -> None:
    data = archived()
    numbers = all_numbers(data)
    results, comparison = data["results"], data["geographiclib_comparison"]
    exp1, exp5 = results["exp1_completeness"], results["exp5_throughput"]
    OUT_DIR.mkdir(exist_ok=True)
    head = "% Written by paper/generate_tables.py from the archived results. Do not edit.\n"
    macros = "".join(rf"\newcommand{{\res{k}}}{{{v}}}" + "\n" for k, v in numbers.items())
    (OUT_DIR / "numbers.tex").write_text(head + macros, encoding="utf-8", newline="\n")
    tables = {
        "table_exp1b": table_exp1b(exp1),
        "table_exp1c": table_exp1c(exp1),
        "table_exp2": table_exp2(results["exp2_tangency"]),
        "table_exp4": table_exp4(results["exp4_spirals"]),
        "table_exp5": table_exp5(exp5, numbers["Threads"].replace("~", " ")),
        "table_lengths": table_lengths(exp5),
        "table_same_code": table_same_code(exp5),
        "table_exp6": table_exp6(data["wgs84_accuracy"]),
        "table_newton": table_newton(data["newton_steps"]),
        "table_completeness": table_completeness(data["enumeration_test"]),
        "table_comparison": table_comparison(comparison),
        "table_comparison_full": table_comparison_full(comparison),
        "table_comparison_azimuths": table_comparison_azimuths(comparison),
    }
    for name, text in tables.items():
        (OUT_DIR / f"{name}.tex").write_text(head + text, encoding="utf-8", newline="\n")
    print(f"Wrote {len(numbers)} numbers and {len(tables)} tables to {OUT_DIR}")


if __name__ == "__main__":
    main()
