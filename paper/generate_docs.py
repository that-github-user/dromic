"""Writes the measured numbers of the README and of the web pages from the archived results.

The manuscript takes its numbers from ``paper/generated/``. The web pages are plain Markdown, so this
script finds the place of a number by the words around it:

- ``TEXTS`` contains pieces of sentences. A name in angle brackets stands for a number, in most cases
  for one that ``generate_tables.py`` also writes into the manuscript.
- ``TABLES`` contains the beginning of the header of a table and the function that writes it.

Each piece and each header must occur exactly once in its page. Otherwise the script stops, so that a
changed sentence is noticed. The parts of ``docs/accuracy.md`` that compare with ``v0.9.0`` or treat
other functions come from separate measurements, and this script does not change them.

Usage:
    python paper/generate_docs.py           # writes the numbers
    python paper/generate_docs.py --check   # only compares, and fails if a number is out of date
"""

# ruff: noqa: E501, RUF001 (lines of Markdown, and the dashes of ranges)

from __future__ import annotations

import argparse
import math
import re
from collections.abc import Callable, Iterable
from typing import Any

import generate_tables as tables
from generate_tables import Record, fixed, newton_variant, significant
from this_machine import threads

ROOT = tables.PAPER_DIR.parent
ALIGN = {"l": ":---", "c": ":---:", "r": "---:"}


def plain(text: str) -> str:
    """A number of the manuscript without LaTeX, as ``2.5e-17``."""
    text = re.sub(r"^\\ensuremath\{(.*)\}$", r"\1", text)
    text = re.sub(r"\\times 10\^\{?(-?\d+)\}?", r"e\1", text)
    for old, new in ((r"\text{--}", "–"), ("{,}", ","), ("~", " "), ("$", "")):
        text = text.replace(old, new)
    return text


def span(values: Iterable[float], digits: int = 2) -> str:
    return plain(tables.span(values, digits))


def small(x: float) -> str:
    """Two significant digits, with a power of ten below 0.001 and above 1000."""
    return plain(tables.small(x))


def nanometers(x: float) -> str:
    return plain(tables.nanometers(x))


def scientific(x: float) -> str:
    return plain(tables.scientific(x))


def count(n: float) -> str:
    return f"{round(n):,}"


def duration(us: float) -> str:
    """A time in microseconds or milliseconds with three digits."""
    return f"{significant(us)} µs" if us < 1e3 else f"{significant(1e-3 * us)} ms"


def table(head: str, align: str, rows: Iterable[list[str]]) -> list[str]:
    """A table in Markdown. ``head`` contains the cells of its first line."""
    lines = [head, "| " + " | ".join(ALIGN[a] for a in align) + " |"]
    return lines + [
        "|" + "|".join(f" {cell} " if cell else " " for cell in row) + "|" for row in rows
    ]


# ---------------------------------------------------------------------------
# Numbers in the text
# ---------------------------------------------------------------------------


def held_out(exp: Record) -> dict[tuple[str, str], Record]:
    """Largest errors of the held-out cases by ellipsoid and version of the solver."""
    out: dict[tuple[str, str], Record] = {}
    for record in exp["held_out_records"]:
        out.setdefault((record["ellipsoid"], record["backend"]), []).append(record)
    gap, place = "max_curve_cross_gap_nanometers", "max_pos_err_nanometers"
    for key, rows in out.items():
        segments = [r for r in rows if r["kind"] == "segment"]
        lines = [r for r in rows if r["kind"] == "unbounded"]
        out[key] = {
            "cases": len(rows),
            "found": sum(r["count_match"] for r in rows),
            "segment gap": max(r[gap] for r in segments),
            "segment place": max(r[place] for r in segments),
            "line gap": max(r[gap] for r in lines),
            "line place": max(r[place] for r in lines),
            "angle": min(r["min_crossing_angle_deg"] for r in segments if r["n_solver"]),
        }
    return out


def numbers(data: dict[str, Any]) -> dict[str, str]:
    """The numbers of the manuscript in plain text, and a few that only the web pages contain."""
    exp1, exp2 = data["results"]["exp1_completeness"], data["results"]["exp2_tangency"]
    suite = exp1["differential_suite"]
    others = suite["non_wgs84_ellipsoids"].values()
    held = held_out(exp1).values()
    regular, _ = tables.spiral_rows(data["results"]["exp4_spirals"])
    contact = next(r for r in exp2["oblique_clairaut"] if r["dphi_deg"] == 0.0)
    gap = "max_curve_cross_gap_nanometers"
    gradients = data["gradient_times"]["ns_per_pair"]
    added = [r["gradients"] - r["arrays"] for r in gradients["rust"].values()]
    return {name: plain(text) for name, text in tables.all_numbers(data).items()} | {
        "OtherGeod": span(r["max_geod_gap_nanometers"] for r in others),
        "OtherRhumb": span(r["max_rhumb_perp_nanometers"] for r in others),
        "FewPlace": fixed(suite["wgs84_deep_segment_enumerator"]["max_pos_diff_nanometers"]),
        "ManyPlace": fixed(
            suite["wgs84_multiroot_segment_enumerator"]["max_pos_diff_nanometers"], 1
        ),
        "DeepExcess": fixed(1e6 * suite["wgs84_deep_unbounded_enumerator"]["max_j_excess_m"]),
        "NextGeod": fixed(suite["wgs84_random_next"]["max_geod_gap_nanometers"]),
        "NextRhumb": fixed(suite["wgs84_random_next"]["max_rhumb_perp_nanometers"]),
        "HeldSegGaps": span(r["segment gap"] for r in held),
        "HeldSegPlaces": span(r["segment place"] for r in held),
        "HeldUnbGaps": span(r["line gap"] for r in held),
        "HeldUnbGap": fixed(max(r["line gap"] for r in held)),
        "HeldUnbPlaces": span(r["line place"] for r in held),
        "ContactGapRust": fixed(contact["dromic_rust"][gap]),
        "ContactGapNumpy": fixed(contact["dromic_numpy"][gap]),
        "SpiralPy": span((r["numpy"]["us_per_pair"] for r in regular), 0),
        "GradientsAdd": span(added, 0),
        "GradientsPy": span((1e-3 * r["arrays"] for r in gradients["numpy"].values()), 0),
        "TorchVersion": data["gradient_times"]["torch"].split("+")[0],
    }


NUMBER = r"[\d.,–]*\d(?:e-?\d+)?(?: (?:ns|µs|ms|s|million)\b)?"
"""What a number looks like: ``1,024``, ``0.3–0.5``, ``1.8e-19``, or ``3.07 million``."""

OTHER_SHAPES = {
    "Machine": r"\d+-core computer \([^)]*\)",
    "KarneyMachine": r"[^,()]+",
    "KarneyUnit": r"[^,()]+",
    "KarneyRust": r"Rust [\d.]+",
    "KarneyCompiler": r"(?:GCC|Clang) [\d.]+",
    "System": r"(?:Linux|macOS|Windows)(?: \d+)?",
    "Threads": r"\d+ (?:cores|threads)",
    "SnapGaps": r"[\d.]+(?:, [\d.]+)*",
}

LADDER = "`<LadderNext> µs`"
STEP = "`<NewtonFaster>` times as fast"

TEXTS: dict[str, tuple[str, ...]] = {
    "README.md": (
        "in `<EnumPairs>` random pairs, an enumeration",
        "finds a closest crossing on WGS84 in **`<UsUnb> µs`** on one core, <NewtonFaster> times as fast",
        "It takes `<SpiralUs> µs` on tightly wound spirals",
        "`<= <SpiralPerp> nanometers` perpendicular gap). Overlapping segments (`<HighHitRate>%` hits) "
        "take `<UsSegH> µs/pair`. Global random segments (`<SegHitRate>%` hits) run at `<OneSegG>` pairs",
        "On one core, lists are <KarneySpeed> times as fast and single calls from compiled programs "
        "<KarneyAlone> times as fast",
        "and they add `<GradientsAdd> ns` to a crossing",
    ),
    "CHANGELOG.md": (
        "which happened for <Refused> of <Computed> crossings, the 16 samples take over. "
        "This is <NewtonFaster> times as fast",
        "add <GradientsAdd> ns to the crossing for tensors in main memory",
        "median relative error at most <SlopeMedian> for lines and <SlopeLongSegments> for segments",
    ),
    "docs/loxodrome-orthodrome.md": (
        "**`<EnumPairs>` random pairs against an enumeration",
        r"unbounded pairs ($\le <UnbGeod>\ \mathrm{nanometers}$ geodesic / $\le <UnbRhumb>\ "
        r"\mathrm{nanometers}$ rhumb), `100,000` WGS84 segments (`<SegHitRate>%` hit rate, "
        r"$\le <SegGeod>\ \mathrm{nanometers}$)",
        r"Prolate $-0.01$ pairs ($\le <OtherRhumbMax>\ \mathrm{nanometers}$)",
        "with at most `<DeepExcess> µm` excess in $J$, `<EdgeTotal>` window-edge pairs with "
        "`<EdgeExcess> µm`, `500` exact-meridian pairs with `<MeridianExcess> µm`)",
        "(" + LADDER + " Rust / `<LadderNextPy> µs` Python per `next` query)",
        "the bound is `<BoundEarth> rad` (`<BoundNano> nanometers`), and the largest error in "
        "`<SampleTests>` tests in 40-digit arithmetic was `<SampleWorst> rad`",
        "**True errors on WGS84:** `<EarthCrossings>` crossings",
        "have a median position error of `<EarthMedian> nanometers`. Rounding the exact crossings to "
        "`binary64` already causes `<EarthRounded> nanometers`",
        r"(`<TripleSpan> m` span, single root within `<TripleExact> m` at $\eta = 0$)",
        r"($\le <HeldSegGap>\ \mathrm{nanometers}$ segment gap, $\le <HeldUnbGap>\ "
        r"\mathrm{nanometers}$ unbounded gap)",
        "with orthogonal gap `<TangGap> nanometers` and tangential position error `<TangPar> mm` "
        "(parallel) / `<TangObl> mm` (oblique) tracking",
        "Next to `<ContactPairs>` random contacts all crossings lie within `<ContactGap> nanometers` "
        "(Rust) or `<ContactGapPy> nanometers` (Python)",
        "stay within **`<PolarGap> nanometers`** orthogonal curve gap and **`<PolarPos> nanometers`** "
        "surface position error, and exact-meridian segments within `<PolarMeridianPos> nanometers`",
        "the closest crossing takes **`<SpiralUs> µs`** (Rust, one core)",
        r"globally optimal with $\le <SpiralPerp>\ \mathrm{nanometers}$ perpendicular error, and "
        "complete enumerations of up to `<EnumCount>` crossings",
        "**`<OneSegG>`** global segments per second (`<SegHitRate>%` hits), **`<OneSegH>`** overlapping "
        "segments per second (`<HighHitRate>%` hits), and **`<OneUnb>`** unbounded lines per second",
        "(Rust: `<SpiralUs> µs` for all bearings from",
        "(`<EnumCount>` crossings and `<EnumMs> ms` at",
        "on <Threads> for global random segments (`<SegHitRate>%` hits, **`<RateSegG> M/s`**), "
        "overlapping segments (`<HighHitRate>%` hits, **`<RateSegH> M/s`**), unbounded lines (`100%` "
        "hits, **`<RateUnb> M/s`**), the interpreted Python loop (`<RatePy>/s`), and PROJ + 64-bin "
        "Brent (`<RateBrent>/s`)",
        "which happened for `<Refused>` of `<Computed>` crossings in our lists",
        "this step is " + STEP + " as Newton's method and `<SamplesFaster>` times",
        "For `<AcrossCrossings>` further crossings at angles between `1e-5` and `0.1` rad, the medians of "
        "its errors across the curves are `<AcrossMedian> nanometers`, against "
        "`<AcrossMedianNewton> nanometers` with Newton's method",
        r"$<OracleProj>\ \mathrm{nanometers}$ vs. `pyproj.Geod`) on Python `<Python>`, "
        "`dromic 1.0.0`, <System>, <Machine>",
        "the number and the places of all crossings in **`<EnumPairs>` random pairs**",
        "| Residual | WGS84 | `100,000` | `<UnbGeod>` (geod) / `<UnbRhumb>` (rhumb) nanometers |",
        "| Residual + bounds | WGS84 | `100,000` | `<SegHitRate>%` hits; `<SegGeod> nanometers` (geod) |",
        r"| Residual | Sphere / $\pm 0.01$ | `30,000` | `<OtherGeod>` / `<OtherRhumb> nanometers` |",
        "| `5,000` | `{0: 4,133, 1: 861, 2: 6, 3: 0}`; `<FewPlace> nanometers` |",
        "| `2,000` | `{0: 534, 1: 680, 2: 640, 3: 146}`; `<ManyPlace> nanometers` |",
        "| Global $J$ | WGS84 | `4,843` | `<DeepExcess> µm` max $J$ excess |",
        "| Enum + parity | WGS84 | `5,000` | `2,000` enum; `<NextGeod> / <NextRhumb> nanometers` |",
        r"| Global $J$ | WGS84 / $\pm 0.01$ | `<EdgeTotal>` | `<EdgeExcess> µm` max $J$ excess |",
        "| Polar roots | WGS84 | `2,700` | `<PolarHits>` polar hits",
        "`995` Brent; " + LADDER + " | **0 skip",
        "Incl. `0.14-nanometer` polar opt; `<MeridianExcess> µm` exc |",
        r"`5/5` ep/collinear; `14/14` $\le <NearMeridian>\ \mathrm{nanometers}$ |",
        "84-digit ODE oracle within `<HeldNormal> nanometers`. The largest unbounded tangential "
        "errors, `<HeldEdge> nanometers`, occur",
        "recover `2 / 2` roots with orthogonal gap `<TangGap> nanometers` and tangential position "
        "error `<TangPar> mm` (parallel) / `<TangObl> mm` (oblique) at",
        "returning `<NewtonCount>` unconverged roots (up to `<NewtonWorst> mm` error)",
        "return `2` roots (`<= <SnapGap> nanometers` gap), `[-15, 0] nanometers` snap `1` hit "
        "(`<SnapGaps> nanometers` gap)",
        "return one tangent hit (gaps of <ContactGapRust> and <ContactGapNumpy> nanometers), which",
        "all crossings lie within `<ContactGap> nanometers` (Rust) or `<ContactGapPy> nanometers` "
        "(Python) of both curves. One contact takes",
        "only for overlaps or misses of up to `<ContactConfused> nanometers`, and the limit of "
        "`20 nanometers` is exact to `<ContactOffLimit> nanometers`",
        r"max orthogonal curve gap **`<PolarGap> nanometers`** (`<PolarGapA>` oblique $35^\circ$, "
        r"`<PolarGapB>` oblique $70^\circ$, `<PolarGapC>` parallel, `<PolarGapD>` meridian). The surface "
        r"position error is at most **`<PolarPos> nanometers`** (`<PolarPosA>` oblique $35^\circ$, "
        r"`<PolarPosB>` oblique $70^\circ$, `<PolarPosC>` parallel, `<PolarPosD>` meridian)",
        "max surface position error **`<MeridianPosWgs> nanometers`** (WGS84), "
        "**`<MeridianPosOblate> nanometers`** (Oblate $+0.01$), **`<MeridianPosProlate> nanometers`**",
        "Rust needs `<SpiralUs> µs` per pair for all bearings and NumPy `<SpiralPy> µs`",
        r"the perpendicular error stays $\le <SpiralPerp>\ \mathrm{nanometers}$. For `<PiecesPairs>` "
        "pairs on four ellipsoids the solver examined `<PiecesMean>` pieces on average and at most "
        "`<PiecesMax>`",
        "### Experiment 5: Verified Batch Throughput Scaling (<Machine>)",
        "takes `<UsBrent> µs/pair` = `<RateBrent> pairs/s` on `<HighHitRate>%`-hit segments",
        "### Experiment 6: True Errors on WGS84 (`<EarthCrossings>` Crossings)",
        "the exact position has a median error of `<EarthRounded> nanometers`",
        "have a median relative error of at most `<SlopeMedian>` for lines and `<SlopeLongSegments>` "
        "for segments",
    ),
    "docs/accuracy.md": (
        "across four ellipsoids within `<OracleProj> nanometers`",
        "**`<SegGeod>`** (100k seg) / **`<UnbRhumb> nanometers`** (100k unb WGS84) | "
        "`<= <OtherRhumbMax> nanometers` at",
        "`dromic 1.0.0`, Python <Python>, <Machine>, <System>). The solver",
        "In **`<EnumPairs>` random pairs** of lines",
        "| WGS84 | `100,000` | `<UnbGeod>` (geod) / `<UnbRhumb>` (rhumb) nanometers |",
        "| WGS84 | `100,000` | `<SegHitRate>%` hits; `<SegGeod> nanometers` (geod) |",
        r"| Sphere / $\pm 0.01$ | `30,000` | `<OtherGeod>` / `<OtherRhumb> nanometers` |",
        "| `5,000` | `{0: 4,133, 1: 861, 2: 6, 3: 0}`; `<FewPlace> nanometers` |",
        "| `2,000` | `{0: 534, 1: 680, 2: 640, 3: 146}`; `<ManyPlace> nanometers` |",
        "| WGS84 | `4,843` | `<DeepExcess> µm` max $J$ excess |",
        "| WGS84 | `5,000` | `2,000` enum; `<NextGeod> / <NextRhumb> nanometers` |",
        r"| WGS84 / $\pm 0.01$ | `<EdgeTotal>` | `<EdgeExcess> µm` max $J$ excess |",
        "| WGS84 | `2,700` | `<PolarHits>` polar hits",
        "`995` Brent; " + LADDER + " | **0 skip",
        "Incl. `0.14-nanometer` polar opt; `<MeridianExcess> µm` exc |",
        r"`5/5` ep/collinear; `14/14` $\le <NearMeridian>\ \mathrm{nanometers}$ |",
        "seg gap `<HeldSegGaps>`, seg pos `<HeldSegPlaces>`, unb gap `<HeldUnbGaps>`, unb pos "
        r"`<HeldUnbPlaces> nanometers` ($0.5^\circ$ grazing; normal `<HeldNormal> nanometers`)",
        r"(`<TripleSpan> m` span; `<TripleExact> m` center shift at exact $\eta = 0$)",
        "(`441.4 m` true span, errors of `<TripleEarthError> m`)",
        "displaced by up to `<TripleEarthShift> m`",
        "while holding orthogonal curve gap flat at **`<TangGap> nanometers`**",
        "conditioning law (`<TangPar> mm` parallel and `<TangObl> mm` oblique at",
        "stalls into `<NewtonCount>` unconverged roots (up to `<NewtonWorst> mm` error)",
        r"resolves `2` distinct roots ($\le <SnapGap>\ \mathrm{nanometers}$ gap)",
        "snap `1` tangent hit (`<SnapGaps> nanometers` gap)",
        "return one tangent hit (gaps of <ContactGapRust> and <ContactGapNumpy> nanometers), within",
        r"the surface position error is at most **`<PolarPos> nanometers`** (`<PolarPosA>` oblique "
        r"$35^\circ$, `<PolarPosB>` oblique $70^\circ$, `<PolarPosC>` parallel, `<PolarPosD>` meridian)",
        r"The worst-case orthogonal curve gap is `<PolarGap> nanometers` (`<PolarGapA>` oblique "
        r"$35^\circ$, `<PolarGapB>` oblique $70^\circ$, `<PolarGapC>` parallel, `<PolarGapD>` meridian)",
        "maximum position error `<PolarMeridianPos> nanometers` (`<MeridianPosWgs>` WGS84, "
        "`<MeridianPosOblate>` Oblate $+0.01$, `<MeridianPosProlate>` Prolate $-0.01$)",
        "with perpendicular curve error **`<= <SpiralPerp> nanometers`**",
        "takes **`<SpiralUs> µs`** per pair in Rust and `<SpiralPy> µs` in NumPy",
        "the window contains `<EnumCount>` crossings, and their enumeration takes `<EnumMs> ms`",
        "$s_r$ stays within `<UlpRange> ULP` through",
        "would shift the longitude by `<PlainLonA> mm` ($k^* = -846{,}355$) and `<PlainLonB> mm`",
        "### Experiment 5: Loxodrome–Orthodrome Throughput (<Machine>, `N = 100,000`)",
        "requires **`<UsBrent> µs/pair`** (`<RateBrent> pairs/s`). Interpreted pure-Python `dromic` "
        "takes `<PySegH> µs/pair` (zero C extensions) and single-threaded compiled Rust "
        "`<UsSegH> µs/pair`",
        "One step is " + STEP + " as Newton's method",
        "They refused `<Refused>` of `<Computed>` crossings",
        "For `<AcrossCrossings>` further crossings at angles between `1e-5` and `0.1` rad, the medians of "
        "the errors across the curves are `<AcrossMedian> nanometers` with one step and "
        "`<AcrossMedianNewton> nanometers` with Newton's method, and the largest errors are "
        "`<AcrossLargest>` and `<AcrossLargestNewton> nanometers`",
        "The exact position has a median error of `<EarthRounded> nanometers`",
        "all times are in nanoseconds per problem on one core (<KarneyMachine>, <KarneyUnit>, "
        "<KarneyRust>, <KarneyCompiler>)",
        "The table contains `<KarneyValues>` pairs of medians, 99 % quantiles, and largest errors",
        "the largest errors were smaller in `<RepeatedAhead>` of them",
        "The errors of `dromic` are then smaller in `<KarneyAzimuthOurs>` of `<KarneyAzimuthValues>` "
        "pairs of numbers",
        "99 % quantiles of these azimuths were smaller in all `<RepeatedAzimuthCases>` cases",
        "In the range from 180 to 360 degrees the median error for random points is `<AzimuthWest>` "
        "degrees instead of `<AzimuthWestMirrored>`, and rounding the exact azimuth to this range "
        "already costs `<AzimuthWestRounded>`",
        "For lists `dromic` is <KarneySpeed> times as fast on one core",
        "Single calls are <KarneyAlone> times as fast if compiled programs call both libraries",
        "A single call from Python takes `<KarneySingle> ns`",
        "the explicit steps are <SameCodeFactors> times as fast as Karney's method",
        "All gradients together add `<GradientsAdd> ns` to a crossing",
        "Without the Rust extension a crossing takes `<GradientsPy> µs`",
    ),
    "docs/derivation.md": (
        "retaining `<UlpRange> ULP` signed arc-length accuracy and "
        r"$\le <SpiralPerp>\ \mathrm{nanometers}$ perpendicular error",
        "The largest error in `<SampleTests>` tests in 40-digit arithmetic was `<SampleWorst> rad`",
        "the query takes the same time for all bearings ("
        + LADDER
        + " compiled, `<LadderNextPy> µs` "
        "Python)",
        "confirms all crossings in **`<EnumPairs>` further random pairs**",
        "unbounded pairs within `<UnbGeod> nanometers` geodesic / `<UnbRhumb> nanometers` rhumb gap",
        r"with $\le <PolarGap>\ \mathrm{nanometers}$ gap and $\le <PolarPos>\ \mathrm{nanometers}$ "
        "position error",
        r"with $\le <SpiralPerp>\ \mathrm{nanometers}$ perpendicular error in `<SpiralUs> µs` per pair",
    ),
}


# ---------------------------------------------------------------------------
# Tables. Every function receives the archived results and the present lines of the table
# ---------------------------------------------------------------------------

Lines = list[str]
WORKLOADS = {
    "unbounded": ("Unbounded lines", "geodesic_rhumb_intersect"),
    "segment_high_hit_50pct": ("Overlapping segments", "geodesic_rhumb_segment_intersect"),
    "segment_global_random": ("Global random segments", "geodesic_rhumb_segment_intersect"),
}


def workloads(data: dict[str, Any]) -> list[tuple[str, str, Record]]:
    exp = data["results"]["exp5_throughput"]
    return [(name, function, exp[key][-1]) for key, (name, function) in WORKLOADS.items()]


def all_threads(data: dict[str, Any]) -> str:
    meta = data["results"]["metadata"]
    return threads(meta["cpu_count"], meta["physical_cores"])


def hits(row: Record) -> str:
    """Fraction of the pairs that cross, in percent."""
    x = 100 * row["hit_fraction"]
    return "`100.0%`" if x == 100 else f"`{x:.2f}%`" if x > 1 else f"`{significant(x)}%`"


def throughput(data: dict[str, Any], _: Lines) -> Lines:
    cores = all_threads(data)
    rows = []
    for name, function, r in workloads(data):
        python = r["n"] / r["python_scalar_1t_ms"]
        rows.append(
            [
                f"**{name}** (`{function}`)",
                hits(r),
                f"`{r['rust_1t_ms']:.2f} ms` (`{1e3 * r['rust_1t_m_per_s']:,.0f}k/s`)",
                f"**`{r['rust_mt_ms']:.2f} ms`**",
                f"**`{r['rust_mt_m_per_s']:.2f} M pairs/s`**",
                f"`{r['mt_scaling']:.1f}x`",
                f"`{count(r['python_scalar_1t_ms'])} ms` (`{python:.1f}k/s`)",
            ]
        )
    head = (
        "| Workload (`N = 100,000`) | Hit Rate | Compiled 1T | "
        f"Compiled {cores} (Rayon) | Throughput ({cores}) | Parallel MT / 1T | Pure Python 1T |"
    )
    return table(head, "lcrrrcr", rows)


def throughput_short(data: dict[str, Any], _: Lines) -> Lines:
    cores = all_threads(data)
    rows = [
        [
            f"**{name}**",
            hits(r),
            f"`{r['rust_1t_ms']:.2f} ms` (`{r['rust_1t_m_per_s']:.2f} M/s`)",
            f"**`{r['rust_mt_ms']:.2f} ms` (`{r['rust_mt_m_per_s']:.2f} M/s`)**",
            f"`{r['mt_scaling']:.1f}x`",
            f"`{count(r['python_scalar_1t_ms'])} ms`",
            f"`{significant(r['rust_1t_vs_python_1t'])}x`",
        ]
        for name, _, r in workloads(data)
    ]
    head = (
        f"| Workload (`N = 100,000`) | Hit Fraction | Rust 1T | Rust MT ({cores}) | MT / 1T | "
        "Python 1T Loop | Rust 1T vs. Py 1T |"
    )
    return table(head, "lcrrcrc", rows)


def lengths(data: dict[str, Any], _: Lines) -> Lines:
    rows = []
    for r in data["results"]["exp5_throughput"]["segment_by_length"]:
        near = r["kind"] == "overlapping"
        name = plain(tables.length(r["median_length_m"])) if near else "nearly antipodal"
        rows.append(
            [
                name,
                f"`{100 * r['hit_fraction']:.0f}%`",
                f"**`{r['rust_1t_us_per_pair']:.2f} µs`**",
                f"`{r['samples_us_per_pair']:.2f} µs`",
                f"`{r['karney_us_per_pair']:.2f} µs`",
            ]
        )
    head = (
        "| Median length of the geodesic | Hits | WGS84 | $f = 1/291$, explicit steps | "
        "$f = 1/289$, Karney's method |"
    )
    return table(head, "lcrrr", rows)


NEWTON_NAMES = {
    "random": "Closest crossing",
    "polar": "… geodesic near a pole",
    "spiral": "… loxodrome within 1° of a parallel",
    "alone": "… one pair at a time",
    "next": "Next crossing",
    "segments": "Segments up to 1,000 km",
}


def newton(data: dict[str, Any], _: Lines) -> Lines:
    times, errors = (data["newton_steps"][k] for k in ("microseconds", "errors"))
    rows = []
    for key, name in NEWTON_NAMES.items():
        methods = ("solver", newton_variant(data["newton_steps"], key), "samples")
        spent = [f"`{times[key][m]:.2f}`" for m in methods]
        row = [name, f"**{spent[0]}**", *spent[1:]]
        for i, method in enumerate(methods):
            if key not in errors:
                row.append("")
                continue
            median, tail = (nanometers(x) for x in errors[key][method]["position"][:2])
            row.append(f"**`{median}`** / `{tail}`" if i == 0 else f"`{median}` / `{tail}`")
        rows.append(row)
    head = (
        "| Query | One step | Newton | 16 samples | Error, one step | Error, Newton | "
        "Error, 16 samples |"
    )
    return table(head, "lrrrrrr", rows)


def spirals(data: dict[str, Any], _: Lines) -> Lines:
    regular, tight = tables.spiral_rows(data["results"]["exp4_spirals"])
    rows = []
    for r in regular + tight:
        rust = r.get("rust", {})
        rows.append(
            [
                f"`1e{round(math.log10(r['eps_deg']))}`",
                f"`-{abs(r['oracle_sheet_k']):,}`",
                f"`{abs(r['oracle_s_rhumb_km']):.3e}`",
                f"`{rust.get('s_rhumb_err_ulps', r.get('s_rhumb_err_ulps')):.2f}`",
                f"`{rust.get('perp_rhumb_err_nanometers', r.get('rust_perp_rhumb_err_nanometers')):.2f} nanometers`",
                f"`{rust.get('us_per_pair', r.get('rust_us_per_pair')):.2f} µs`",
                f"`{r['n_crossings_window']:,}`" if rust else "",
                f"`{duration(r['enumeration_us'])}`" if rust else "",
            ]
        )
    head = (
        r"| $\epsilon_{\mathrm{deg}}$ | Optimal $k^*$ | Signed $s_r$ (km) | $s_r$ Error (ULP) | "
        "Perp Gap | Rust (First Integer) | Crossings in the Window | Their Enumeration |"
    )
    return table(head, "ccrccrrr", rows)


ELLIPSOIDS = {
    "WGS84": "**WGS84** ($1/298.26$)",
    "GRS80": "**GRS80** ($1/298.26$)",
    "Mars": "**Mars** ($1/169.89$)",
    "Sphere": "**Sphere** ($f = 0$)",
    "Oblate+0.01": "**Oblate** ($+0.01$)",
    "Prolate-0.01": "**Prolate** ($-0.01$)",
}


def six_ellipsoids(data: dict[str, Any], lines: Lines) -> Lines:
    held = held_out(data["results"]["exp1_completeness"])
    rows = []
    for ellipsoid, name in ELLIPSOIDS.items():
        for backend, label in (("rust", "Rust"), ("numpy", "NumPy")):
            r = held.get((ellipsoid, backend))
            if r:
                places = ("segment gap", "segment place", "line gap", "line place")
                cells = [f"`{r[key]:.2f} nanometers`" for key in places]
                found = f"**{r['found']} / {r['cases']}**"
                rows.append([name, label, found, *cells, f"`{r['angle']:.2f}°`"])
    return table(lines[0], "llcccccc", rows)


EARTH_NAMES = {
    "closest, random": "Closest crossing (`geodesic_rhumb_intersect`)",
    "closest, polar": "… geodesic near a pole",
    "closest, spiral": "… loxodrome within 1° of a parallel",
    "next": "Next crossing (`geodesic_rhumb_intersect_next`)",
    "all in a window": "All crossings in a window (`geodesic_rhumb_intersections_within`)",
    "segments up to 1000 km": "Segments up to 1,000 km (`geodesic_rhumb_segment_intersect`)",
    "segments up to 10 km": "Segments up to 10 km",
    "segments up to 100 m": "Segments up to 100 m",
    "segments, nearly antipodal": "Segments, geodesic nearly antipodal",
}


def earth(data: dict[str, Any], lines: Lines) -> Lines:
    rows = []
    for r in data["wgs84_accuracy"]:
        cells = [EARTH_NAMES[r["query"]], f"`{r['crossings']:,}`"]
        for key in ("position", "s_geod", "s_rhumb"):
            cells.append(" / ".join(f"`{nanometers(x)}`" for x in r[key][:2]))
        rows.append(cells)
    return table(lines[0], "lrrrr", rows)


def earth_before_and_now(data: dict[str, Any], lines: Lines) -> Lines:
    """Keeps the columns of ``v0.9.0`` and writes the others."""
    now = {EARTH_NAMES[r["query"]]: r for r in data["wgs84_accuracy"]}
    rows = []
    for line in lines[2:]:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        for column, key in ((2, "position"), (4, "s_geod"), (6, "s_rhumb")):
            median, tail = (nanometers(x) for x in now[cells[0]][key][:2])
            cells[column] = f"**`{median}`** / `{tail}`"
        rows.append(cells)
    return table(lines[0], "lrrrrrr", rows)


COMPARED_POINTS = {
    "1000 km": "1,000 km",
    "one end near a pole": "one end near a pole",
}


def geographiclib(data: dict[str, Any], lines: Lines) -> Lines:
    rows = []
    for r in data["geographiclib_comparison"]["rows"]:
        for measure in (m for m in r["dromic"] if m != "azimuth"):
            first = measure == next(iter(r["dromic"]))
            points = COMPARED_POINTS.get(r["points"], r["points"])
            cells = [f"`{r['problem']}`", points] if first else ["", ""]
            cells.append(measure)
            for method in ("dromic", tables.LIBRARY):
                cells.append(" / ".join(f"`{small(x)}`" for x in r[method][measure]))
            keys = ("dromic", "compiled call", "single call", tables.LIBRARY)
            spent = [f"`{count(r['ns'][k])}`" for k in keys]
            cells += [f"**{spent[0]}**", f"**{spent[1]}**", *spent[2:]] if first else [""] * 4
            rows.append(cells)
    return table(lines[0], "lllrrrrrr", rows)


GRADIENT_NAMES = {
    "closest": "Closest crossing (`geodesic_rhumb_intersect`)",
    "next": "Next crossing (`geodesic_rhumb_intersect_next`)",
    "segments up to 1000 km": "Segments up to 1,000 km (`geodesic_rhumb_segment_intersect`)",
    "segments up to 10 km": "Segments up to 10 km",
}


def gradients(data: dict[str, Any], lines: Lines) -> Lines:
    rows = []
    for key, r in data["gradient_times"]["ns_per_pair"]["rust"].items():
        cells = [f"`{r[k]:.0f}`" for k in ("arrays", "tensors", "gradients")]
        rows.append([GRADIENT_NAMES[key], *cells[:2], f"**{cells[2]}**"])
    return table(lines[0], "lrrr", rows)


def gradient_errors(data: dict[str, Any], lines: Lines) -> Lines:
    rows = []
    for r in data["crossing_slopes_accuracy"]:
        rust, numpy = (
            "`" + " / ".join(scientific(x) for x in r[engine]["all"]) + "`"
            for engine in ("rust", "numpy")
        )
        median = scientific(r["double_differences"]["median"])
        rows.append([EARTH_NAMES[r["query"]], f"**{rust}**", numpy, f"`{median}`"])
    return table(lines[0], "lrrr", rows)


TABLES: dict[str, tuple[tuple[str, Callable[[dict[str, Any], Lines], Lines]], ...]] = {
    "docs/loxodrome-orthodrome.md": (
        ("| Ellipsoid | Backend | Root Counts |", six_ellipsoids),
        (r"| $\epsilon_{\mathrm{deg}}$ | Optimal $k^*$ |", spirals),
        ("| Workload (`N = 100,000`) | Hit Fraction |", throughput_short),
        ("| Median length of the geodesic | Hits |", lengths),
        ("| Query | Crossings | Position (median / 99 %) |", earth),
    ),
    "docs/accuracy.md": (
        ("| Workload (`N = 100,000`) | Hit Rate |", throughput),
        ("| Median length of the geodesic | Hits |", lengths),
        ("| Query | One step | Newton | 16 samples |", newton),
        ("| Query | Position, `v0.9.0` | Position, now |", earth_before_and_now),
        ("| Function | Points | Error of |", geographiclib),
        ("| Query | NumPy arrays | Tensors | Tensors with all gradients |", gradients),
        ("| Query | Rust engine | NumPy engine | Differences, median |", gradient_errors),
    ),
}


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------


def write_text(page: str, text: str, piece: str, found: dict[str, str]) -> str:
    """Replaces the numbers in one piece of a sentence."""
    parts = re.split(r"<([A-Z]\w+)>", piece)
    search = "".join(
        f"(?:{OTHER_SHAPES.get(part, NUMBER)})" if i % 2 else re.escape(part)
        for i, part in enumerate(parts)
    )
    places = list(re.finditer(search, text))
    if len(places) != 1:
        raise SystemExit(f"{page} contains this text {len(places)} times instead of once: {piece}")
    new = "".join(found[part] if i % 2 else part for i, part in enumerate(parts))
    return text[: places[0].start()] + new + text[places[0].end() :]


def write_table(
    page: str,
    text: str,
    head: str,
    make: Callable[[dict[str, Any], Lines], Lines],
    data: dict[str, Any],
) -> str:
    """Replaces a table, which begins with ``head`` and ends before the next empty line."""
    lines = text.split("\n")
    starts = [i for i, line in enumerate(lines) if line.startswith(head)]
    if len(starts) != 1:
        raise SystemExit(f"{page} contains this table {len(starts)} times instead of once: {head}")
    end = next(i for i in range(starts[0], len(lines)) if not lines[i].startswith("|"))
    lines[starts[0] : end] = make(data, lines[starts[0] : end])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="only compare the pages")
    args = parser.parse_args()
    data = tables.archived()
    found = numbers(data)
    outdated = []
    for page in {**TEXTS, **TABLES}:
        path = ROOT / page
        text = before = path.read_text(encoding="utf-8")
        for piece in TEXTS.get(page, ()):
            text = write_text(page, text, piece, found)
        for head, make in TABLES.get(page, ()):
            text = write_table(page, text, head, make, data)
        if text == before:
            continue
        outdated.append(page)
        if not args.check:
            path.write_text(text, encoding="utf-8", newline="\n")
    if args.check and outdated:
        raise SystemExit(
            "Run paper/generate_docs.py: numbers are out of date in " + ", ".join(outdated)
        )
    print(
        "Changed " + ", ".join(outdated)
        if outdated
        else "All pages agree with the archived results"
    )


if __name__ == "__main__":
    main()
