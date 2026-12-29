"""One example, step by step as in the paper: the three crossings of the geodesic and the loxodrome
from Cape Town to Tokyo.

The script follows the formulas of the text with the functions of the standard library, so that
every intermediate value can be compared with another implementation. Only the azimuths of the
geodesic come from ``dromic``, which also provides the final comparison. The script writes
``generated/table_example.tex``.

Run: ``python paper/worked_example.py``
"""

from __future__ import annotations

import sys
from math import (
    acos,
    acosh,
    asin,
    asinh,
    atan,
    atan2,
    atanh,
    ceil,
    cos,
    cosh,
    degrees,
    log,
    pi,
    radians,
    sin,
    sinh,
    sqrt,
    tan,
    tanh,
)
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import dromic  # noqa: E402

A, F = 6378137.0, 1 / 298.257223563  # WGS84
E2 = F * (2 - F)
CAPE_TOWN, TOKYO = (-33.9, 18.4), (35.7, 139.7)
SAMPLES = 16

# Nodes and weights of the Gauss-Legendre rule with eight points on [-1, 1]
GAUSS = (
    (0.1834346424956498, 0.3626837833783620),
    (0.5255324099163290, 0.3137066458778873),
    (0.7966664774136267, 0.2223810344533745),
    (0.9602898564975363, 0.1012285362903763),
)


def integral(function, end: float) -> float:
    """The integral of an analytic function from 0 to ``end``."""
    pieces = max(1, ceil(abs(end) / 0.4))
    half = end / pieces / 2
    return half * sum(
        weight * (function((2 * i + 1) * half - half * x) + function((2 * i + 1) * half + half * x))
        for i in range(pieces)
        for x, weight in GAUSS
    )


def reduced(phi: float) -> float:
    """The reduced latitude."""
    return atan((1 - F) * tan(phi))


def isometric(phi: float) -> float:
    """The isometric latitude, equation (3)."""
    return asinh(tan(phi)) - sqrt(E2) * atanh(sqrt(E2) * sin(phi))


def meridian(phi: float) -> float:
    """The length of the meridian from the equator."""
    return A * integral(lambda beta: sqrt(1 - E2 * cos(beta) ** 2), reduced(phi))


class Geodesic:
    """A geodesic with the azimuth ``alpha0`` at its node, as a function of the arc sigma."""

    def __init__(self, alpha0: float) -> None:
        self.sin0, self.cos0 = sin(alpha0), cos(alpha0)

    def w(self, sigma: float) -> float:
        return sqrt(1 - E2 * (self.sin0**2 + (self.cos0 * cos(sigma)) ** 2))

    def latitude(self, sigma: float) -> float:
        return atan(tan(asin(self.cos0 * sin(sigma))) / (1 - F))

    def longitude(self, sigma: float) -> float:
        """The longitude from the node, not reduced."""
        turns = round(sigma / pi)
        omega = pi * turns + atan(self.sin0 * tan(sigma - pi * turns))
        return omega - E2 * self.sin0 * integral(lambda s: 1 / (1 + self.w(s)), sigma)

    def length(self, sigma: float) -> float:
        """The length from the node."""
        return A * integral(self.w, sigma)


def root(g: float, critical: float, outside: bool) -> float:
    """The root tau >= 0 of the cubic equation for g = G(sigma), for q < 1.

    The point sigma lies on the quarter turn after the node, ``critical`` is G_c, and ``outside``
    tells whether sigma lies behind the critical point.
    """
    size, ratio = 2 * sqrt((1.5 * critical) ** (2 / 3)), g / critical
    if not outside:
        return size * sin(asin(max(-1.0, min(1.0, -ratio))) / 3)
    if ratio > 1:
        return size * cosh(acosh(ratio) / 3)
    return size * cos(acos(max(-1.0, ratio)) / 3)


def main() -> dict:
    phi1, lam1, phi2, lam2 = map(radians, (*CAPE_TOWN, *TOKYO))
    beta1, beta2 = reduced(phi1), reduced(phi2)

    # Step 1: both curves
    azimuth1, azimuth2, distance = (float(x) for x in dromic.geodesic_inverse(*CAPE_TOWN, *TOKYO))
    az1, az2 = radians(azimuth1), radians(azimuth2)
    alpha0 = atan2(sin(az1) * cos(beta1), sqrt(cos(az1) ** 2 + (sin(az1) * sin(beta1)) ** 2))
    sigma1 = atan2(sin(beta1), cos(az1) * cos(beta1))
    sigma2 = atan2(sin(beta2), cos(az2) * cos(beta2))
    geodesic = Geodesic(alpha0)
    slope = (lam2 - lam1) / (isometric(phi2) - isometric(phi1))  # T = tan(alpha_r)
    alpha_r = atan(slope)
    node = lam1 - geodesic.longitude(sigma1)

    # Step 2: the sheet coordinate, the division points, and the integers
    def sheet(sigma: float) -> float:
        gained = node + geodesic.longitude(sigma) - lam1
        return (gained - slope * (isometric(geodesic.latitude(sigma)) - isometric(phi1))) / (2 * pi)

    q = tan(alpha0) / slope
    sigma_c = acos(q)
    at_node = sheet(0.0)

    # Step 3: the separating function and the windows of a quarter turn
    def g_of(sigma: float) -> float:
        return geodesic.longitude(sigma) - slope * isometric(geodesic.latitude(sigma))

    critical = abs(g_of(sigma_c))
    threshold = 2 / pi * atanh(sin(alpha0))
    assert slope > threshold and q < 1  # so that Y is the root of the cubic equation
    quarter = log(1 / tan(alpha0 / 4))
    windows = ceil(quarter / 0.45)
    width = quarter / windows
    k_half = tan(alpha0 / 2)

    crossings = []
    for low, high in ((sigma1, -sigma_c), (-sigma_c, 0.0), (0.0, sigma_c), (sigma_c, sigma2)):
        ends = sheet(low), sheet(high)
        inside = [k for k in (-1, 0, 1) if min(ends) - 1e-12 <= k <= max(ends) + 1e-12]
        if not inside:
            continue
        (k,) = inside
        sign = 1.0 if high > 0 else -1.0  # quarter turns are mirror images of each other
        g_star = sign * 2 * pi * (k - at_node)
        outside = max(abs(low), abs(high)) > sigma_c * (1 + 1e-9)
        tau_star = root(g_star, critical, outside)

        def y_at(v: float) -> float:
            sigma = pi / 2 - v
            return root(g_of(sigma), critical, sigma > sigma_c)

        def arc(u: float) -> float:
            return 2 * atan(k_half * sinh(u))

        index = next(i for i in range(windows) if y_at(arc((i + 1) * width)) <= tau_star)
        center, h = (index + 0.5) * width, tanh(width / 4)
        numerator = denominator = 0.0
        for j in range(1, SAMPLES + 1):
            chi = (2 * j - 1) * pi / (2 * SAMPLES)
            v = arc(center + 2 * atanh(h * cos(chi)))
            term = (-1) ** j * sin(chi) / (y_at(v) - tau_star)
            numerator += term * v
            denominator += term
        v_star = numerator / denominator
        sigma = sign * (pi / 2 - v_star)
        phi = geodesic.latitude(sigma)
        crossings.append(
            {
                "piece": (degrees(low), degrees(high)),
                "sheet": ends,
                "k": k,
                "g": degrees(g_star),
                "tau": tau_star,
                "window": (index * width, (index + 1) * width),
                "v": degrees(v_star),
                "sigma": degrees(sigma),
                "lat": degrees(phi),
                "lon": degrees(node + geodesic.longitude(sigma)),
                "s_g": geodesic.length(sigma) - geodesic.length(sigma1),
                "s_r": (meridian(phi) - meridian(phi1)) / cos(alpha_r),
            }
        )

    common = {
        "alpha0": degrees(alpha0),
        "alpha_r": degrees(alpha_r),
        "q": q,
        "sigma_c": degrees(sigma_c),
        "K0": at_node,
        "G_c": degrees(critical),
        "zeta": (1.5 * critical) ** (2 / 3),
        "T": slope,
        "T0": threshold,
        "quarter": quarter,
        "width": width,
        "distance": distance,
        "node": degrees(node),
    }
    for name, value in common.items():
        print(f"{name:10s} {value:.10f}")
    for c in crossings:
        print(c)
    return {"common": common, "crossings": crossings}


def number(x: float, digits: int) -> str:
    text = f"{x:,.{digits}f}"
    return (text if float(text.replace(",", "")) else text.lstrip("-")).replace(",", "{,}")


def table(result: dict) -> str:
    c, rows = result["common"], result["crossings"]
    assert len(rows) == 3

    def line(name: str, values) -> str:
        return f"{name} & " + " & ".join(f"${v}$" for v in values) + " \\\\"

    lines = [
        line("Piece, from $\\sigma$", (number(r["piece"][0], 4) + "^\\circ" for r in rows)),
        line("\\quad to $\\sigma$", (number(r["piece"][1], 4) + "^\\circ" for r in rows)),
        line("$K$ at its start", (number(r["sheet"][0], 5) for r in rows)),
        line("\\quad at its end", (number(r["sheet"][1], 5) for r in rows)),
        line("Integer $k$", (str(r["k"]) for r in rows)),
        line("$G_*$ on the quarter-revolution", (number(r["g"], 4) + "^\\circ" for r in rows)),
        line("$Y_* = \\tau_*$", (number(r["tau"], 6) for r in rows)),
        line("Window in $u$", (f"[{r['window'][0]:.3f}, {r['window'][1]:.3f}]" for r in rows)),
        line("Arc $v_*$ from the vertex", (number(r["v"], 4) + "^\\circ" for r in rows)),
        line("Latitude", (number(r["lat"], 4) + "^\\circ" for r in rows)),
        line("Longitude", (number(r["lon"], 4) + "^\\circ" for r in rows)),
        line("$s_g$ (km)", (number(r["s_g"] / 1000, 3) for r in rows)),
        line("$s_r$ (km)", (number(r["s_r"] / 1000, 3) for r in rows)),
    ]
    caption = (
        "The three crossings of the geodesic and the loxodrome from Cape Town "
        "($33.9^\\circ\\mathrm{S}$, $18.4^\\circ\\mathrm{E}$) to Tokyo "
        "($35.7^\\circ\\mathrm{N}$, $139.7^\\circ\\mathrm{E}$) on WGS84, "
        "step by step. Both curves together give "
        f"$\\alpha_0 = {c['alpha0']:.4f}^\\circ$, $\\alpha_r = {c['alpha_r']:.4f}^\\circ$, "
        f"$q = {c['q']:.5f}$, $K(0) = {number(c['K0'], 5)}$, $G_c = {c['G_c']:.4f}^\\circ$, "
        f"$\\zeta = {c['zeta']:.5f}$, $T = {c['T']:.4f} > T_0 = {c['T0']:.4f}$, "
        f"and windows of length ${c['width']:.3f}$."
    )
    return "\n".join(
        [
            "% Written by paper/worked_example.py. Do not edit.",
            "\\begin{table}[htbp]",
            "\\centering",
            f"\\caption{{{caption}}}",
            "\\label{tab:example}",
            "\\small",
            "\\begin{tabular}{@{}lrrr@{}}",
            "\\toprule",
            " & Cape Town & Indian Ocean & Tokyo \\\\",
            "\\midrule",
            *lines[:5],
            "\\midrule",
            *lines[5:9],
            "\\midrule",
            *lines[9:],
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )


if __name__ == "__main__":
    outcome = main()
    path = ROOT / "paper" / "generated" / "table_example.tex"
    path.write_text(table(outcome), encoding="utf-8")
    hits = dromic.geodesic_rhumb_segment_intersections(*CAPE_TOWN, *TOKYO, *CAPE_TOWN, *TOKYO)
    print("dromic:", hits)
    for hit, crossing in zip(zip(*hits, strict=True), outcome["crossings"], strict=True):
        difference = max(abs(hit[2] - crossing["s_g"]), abs(hit[3] - crossing["s_r"]))
        print(f"largest difference {1e9 * difference:.1f} nanometers")
        assert difference < 5e-8, "the example agrees with the solver"
