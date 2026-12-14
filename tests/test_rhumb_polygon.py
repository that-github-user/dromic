"""Adversarial verification for Karney (2024b) ellipsoidal rhumb polygon area & perimeter.

Independently verifies `dromic.rhumb_polygon_area_perimeter` and
`Ellipsoid.rhumb_polygon_area_perimeter` across both pure-NumPy and Rust backends against an
independent 60-digit `Decimal` Gauss-Legendre numerical quadrature oracle of the exact
ellipsoidal loxodrome area integral (zero reliance on `dromic`'s `R_l(n)` series).
"""

from __future__ import annotations

import decimal
import functools
import importlib.util
import math
import warnings
from decimal import Decimal
from typing import Any

import numpy as np
import pytest

import dromic

# ---------------------------------------------------------------------------
# Independent 60-digit Decimal Gauss-Legendre Rhumb-Polygon Area Oracle
# ---------------------------------------------------------------------------


def _dec_pi(ctx: decimal.Context) -> Decimal:
    """Machin-like pi accurate to full `ctx.prec` digits."""
    with decimal.localcontext(ctx) as lctx:
        lctx.prec += 10

        def _atan(inv_x: int) -> Decimal:
            x2 = Decimal(inv_x * inv_x)
            term = Decimal(1) / Decimal(inv_x)
            total = term
            k = 1
            while True:
                term /= -x2
                add = term / Decimal(2 * k + 1)
                nxt = total + add
                if nxt == total:
                    break
                total = nxt
                k += 1
            return total

        pi = Decimal(4) * (Decimal(4) * _atan(5) - _atan(239))
    return ctx.plus(pi)


def _dec_sin_cos(x: Decimal, ctx: decimal.Context) -> tuple[Decimal, Decimal]:
    """Taylor sin/cos of `x` (|x| <= pi/2) to full `ctx.prec`."""
    with decimal.localcontext(ctx) as lctx:
        lctx.prec += 8
        x2 = x * x
        s_term = x
        c_term = Decimal(1)
        s = s_term
        c = c_term
        k = 1
        while True:
            c_term = -c_term * x2 / Decimal((2 * k - 1) * (2 * k))
            s_term = -s_term * x2 / Decimal((2 * k) * (2 * k + 1))
            nc = c + c_term
            ns = s + s_term
            if nc == c and ns == s:
                break
            c, s = nc, ns
            k += 1
    return ctx.plus(s), ctx.plus(c)


def _dec_atan(x: Decimal, ctx: decimal.Context) -> Decimal:
    """High-precision atan(x) via argument halving + Taylor series."""
    with decimal.localcontext(ctx) as lctx:
        lctx.prec += 10
        if x == 0:
            return Decimal(0)
        sign = Decimal(-1) if x < 0 else Decimal(1)
        y = abs(x)
        halves = 0
        while y > Decimal("0.1"):
            y = y / (Decimal(1) + (Decimal(1) + y * y).sqrt())
            halves += 1
        y2 = y * y
        term = y
        total = y
        k = 1
        while True:
            term *= -y2
            add = term / Decimal(2 * k + 1)
            nxt = total + add
            if nxt == total:
                break
            total = nxt
            k += 1
        res = sign * total * (Decimal(2) ** halves)
    return ctx.plus(res)


def _dec_asinh(x: Decimal, ctx: decimal.Context) -> Decimal:
    with decimal.localcontext(ctx) as lctx:
        lctx.prec += 10
        if x == 0:
            return Decimal(0)
        sign = Decimal(-1) if x < 0 else Decimal(1)
        ax = abs(x)
        res = sign * (ax + (ax * ax + Decimal(1)).sqrt()).ln()
    return ctx.plus(res)


def _dec_atanh(x: Decimal, ctx: decimal.Context) -> Decimal:
    with decimal.localcontext(ctx) as lctx:
        lctx.prec += 10
        if x == 0:
            return Decimal(0)
        res = Decimal("0.5") * ((Decimal(1) + x) / (Decimal(1) - x)).ln()
    return ctx.plus(res)


def _dec_sin_cos_from_tan(t: Decimal) -> tuple[Decimal, Decimal]:
    """Exact `(sin, cos)` from `t = tan(phi)` using native C `libmpdec` `sqrt`."""
    inv_c = (Decimal(1) + t * t).sqrt()
    return t / inv_c, Decimal(1) / inv_c


def _dec_tan_to_psi(t: Decimal, e2: Decimal, ctx: decimal.Context) -> Decimal:
    """Isometric latitude `psi(tan phi)` using fast native `libmpdec` `sqrt`/`ln`."""
    iso = _dec_asinh(t, ctx)
    if e2 == 0:
        return iso
    s = t / (Decimal(1) + t * t).sqrt()
    if e2 > 0:
        e = e2.sqrt()
        return iso - e * _dec_atanh(e * s, ctx)
    ep = (-e2).sqrt()
    return iso + ep * _dec_atan(ep * s, ctx)


def _dec_psi_to_tan(psi: Decimal, e2: Decimal, ctx: decimal.Context) -> Decimal:
    """Invert isometric latitude `psi -> tan(phi)` to 60 digits via Newton in `t = tan(phi)`."""
    with decimal.localcontext(ctx) as lctx:
        lctx.prec += 8
        ex = psi.exp()
        t = Decimal("0.5") * (ex - Decimal(1) / ex)
        if e2 == 0:
            return ctx.plus(t)
        for _ in range(10):
            f_val = _dec_tan_to_psi(t, e2, lctx) - psi
            one_t2 = Decimal(1) + t * t
            # d(psi)/dt = (1 - e^2) * sqrt(1 + t^2) / (1 + (1 - e^2) * t^2)
            df = (Decimal(1) - e2) * one_t2.sqrt() / (Decimal(1) + (Decimal(1) - e2) * t * t)
            step = f_val / df
            t -= step
            if abs(step) <= Decimal("1e-56") * (Decimal(1) + abs(t)):
                break
    return ctx.plus(t)


def _dec_c2_sin_xi_from_s(s: Decimal, a: Decimal, e2: Decimal, ctx: decimal.Context) -> Decimal:
    """Exact `c^2 * sin(xi)` from `s = sin(phi)` for oblate, sphere, and prolate."""
    if e2 == 0:
        return a * a * s
    denom = Decimal(1) - e2 * s * s
    if e2 > 0:
        e = e2.sqrt()
        q = s / denom + _dec_atanh(e * s, ctx) / e
    else:
        ep = (-e2).sqrt()
        q = s / denom + _dec_atan(ep * s, ctx) / ep
    return Decimal("0.5") * a * a * (Decimal(1) - e2) * q


@functools.lru_cache(maxsize=1)
def _gl16_decimal() -> tuple[tuple[Decimal, ...], tuple[Decimal, ...]]:
    """Compute exact 64-digit Decimal 16-point Gauss-Legendre nodes and weights."""
    n = 16
    ctx = decimal.Context(prec=72)
    nodes: list[Decimal] = []
    weights: list[Decimal] = []
    with decimal.localcontext(ctx):
        for i in range(1, n // 2 + 1):
            x = Decimal(repr(math.cos(math.pi * (i - 0.25) / (n + 0.5))))
            for _ in range(12):
                p0 = Decimal(1)
                p1 = x
                for k in range(2, n + 1):
                    p2 = (Decimal(2 * k - 1) * x * p1 - Decimal(k - 1) * p0) / Decimal(k)
                    p0, p1 = p1, p2
                dp = Decimal(n) * (x * p1 - p0) / (x * x - Decimal(1))
                dx = p1 / dp
                x -= dx
                if abs(dx) < Decimal("1e-66"):
                    break
            p0 = Decimal(1)
            p1 = x
            for k in range(2, n + 1):
                p2 = (Decimal(2 * k - 1) * x * p1 - Decimal(k - 1) * p0) / Decimal(k)
                p0, p1 = p1, p2
            dp = Decimal(n) * (x * p1 - p0) / (x * x - Decimal(1))
            w = Decimal(2) / ((Decimal(1) - x * x) * dp * dp)
            nodes.append(-x)
            weights.append(w)
            nodes.append(x)
            weights.append(w)
    return tuple(nodes), tuple(weights)


def _oracle_rhumb_polygon_area_m2(
    lats: list[float], lons: list[float], a_f: float, f_f: float
) -> float:
    """60-digit Decimal 16-point Gauss-Legendre exact ellipsoidal rhumb polygon area (CCW +)."""
    ctx = decimal.Context(prec=64)
    with decimal.localcontext(ctx):
        pi = _dec_pi(ctx)
        deg2rad = pi / Decimal(180)
        a = Decimal(str(a_f))
        f = Decimal(str(f_f))
        e2 = f * (Decimal(2) - f)
        c2 = _dec_c2_sin_xi_from_s(Decimal(1), a, e2, ctx)
        area0 = Decimal(4) * pi * c2

        nodes, weights = _gl16_decimal()

        n = len(lats)
        total = Decimal(0)
        crossings = 0

        for i in range(n):
            la1 = lats[i]
            lo1 = lons[i]
            la2 = lats[(i + 1) % n]
            lo2 = lons[(i + 1) % n]

            # Exact shortest longitude difference in (-180, 180] in 64-digit Decimal
            l1_d = Decimal.from_float(lo1)
            l2_d = Decimal.from_float(lo2)
            l1_w_d = l1_d - Decimal(360) * (l1_d / Decimal(360)).to_integral_value(
                rounding=decimal.ROUND_HALF_EVEN
            )
            l2_w_d = l2_d - Decimal(360) * (l2_d / Decimal(360)).to_integral_value(
                rounding=decimal.ROUND_HALF_EVEN
            )
            diff_d = l2_w_d - l1_w_d
            dlon_deg_d = diff_d - Decimal(360) * (diff_d / Decimal(360)).to_integral_value(
                rounding=decimal.ROUND_HALF_EVEN
            )
            if dlon_deg_d == Decimal(-180):
                dlon_deg_d = Decimal(180)

            # Prime-meridian transit count (Karney convention)
            if l1_w_d <= 0 < l2_w_d and dlon_deg_d > 0:
                crossings += 1
            elif l2_w_d <= 0 < l1_w_d and dlon_deg_d < 0:
                crossings -= 1

            dlon = dlon_deg_d * deg2rad
            if dlon == 0:
                continue

            if abs(la1) == 90.0 or abs(la2) == 90.0:
                sgn = Decimal(1) if (la1 == 90.0 or la2 == 90.0) else Decimal(-1)
                total -= dlon * sgn * c2
                continue

            if la1 == la2:
                phi = Decimal.from_float(la1) * deg2rad
                s_eq, _ = _dec_sin_cos(phi, ctx)
                total -= dlon * _dec_c2_sin_xi_from_s(s_eq, a, e2, ctx)
                continue

            phi1 = Decimal.from_float(la1) * deg2rad
            phi2 = Decimal.from_float(la2) * deg2rad
            s1, c1 = _dec_sin_cos(phi1, ctx)
            s2, c2_cos = _dec_sin_cos(phi2, ctx)
            psi1 = _dec_tan_to_psi(s1 / c1, e2, ctx)
            psi2 = _dec_tan_to_psi(s2 / c2_cos, e2, ctx)
            mid = Decimal("0.5") * (psi1 + psi2)
            half = Decimal("0.5") * (psi2 - psi1)

            acc = Decimal(0)
            for node, w in zip(nodes, weights, strict=True):
                psi = mid + half * node
                t_val = _dec_psi_to_tan(psi, e2, ctx)
                s_val, _ = _dec_sin_cos_from_tan(t_val)
                acc += w * _dec_c2_sin_xi_from_s(s_val, a, e2, ctx)
            total -= dlon * Decimal("0.5") * acc

        # Apply winding parity & reduce to (-area0/2, area0/2]
        if crossings % 2 != 0:
            total += area0 / Decimal(2) if total < 0 else -area0 / Decimal(2)
        half_a0 = area0 / Decimal(2)
        while total > half_a0:
            total -= area0
        while total <= -half_a0:
            total += area0
        return float(total)


def _available_rhumb_backends() -> list[str]:
    out = ["numpy"]
    if importlib.util.find_spec("dromic_rs") is not None:
        out.append("rust")
    return out


# ---------------------------------------------------------------------------
# 1. 60-Digit Gauss-Legendre Oracle Verification Across Regimes & Ellipsoids
# ---------------------------------------------------------------------------


def test_rhumb_polygon_60digit_decimal_oracle_across_ellipsoids() -> None:
    """`rhumb_polygon_area_perimeter` matches 60-digit Decimal Gauss-Legendre on all regimes."""
    polygons: list[tuple[str, list[float], list[float]]] = [
        # Tiny ~0.5 m^2 triangle near mid-latitude
        ("tiny_half_m2", [37.5, 37.5, 37.50001], [-122.4, -122.39999, -122.4]),
        # Small 1x1 deg equatorial box
        ("eq_1x1_box", [0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0]),
        # Continental oblique pentagon
        (
            "continental_pentagon",
            [10.0, 12.5, 35.0, 48.0, 22.0],
            [-40.0, 15.0, 32.0, -10.0, -55.0],
        ),
        # Antimeridian-straddling quad
        ("antimeridian_quad", [-20.0, -25.0, 15.0, 20.0], [170.0, -165.0, -172.0, 168.0]),
        # North polar cap (89 deg N)
        ("north_polar_cap", [89.0, 89.0, 89.0, 89.0], [0.0, 90.0, 180.0, -90.0]),
        # South polar cap (-89 deg S, CCW looking from above South Pole = decreasing lon!)
        ("south_polar_cap", [-89.0, -89.0, -89.0, -89.0], [0.0, -90.0, 180.0, 90.0]),
        # Ultra-high-latitude triangle (89.999 deg N)
        ("ultra_high_lat", [89.999, 89.999, 89.9995], [0.0, 120.0, 60.0]),
        # Ultra-tight polar cap (89.9999 deg N, ~392 m^2; tests polar-shift cancellation)
        ("polar_cap_89_9999", [89.9999, 89.9999, 89.9999, 89.9999], [0.0, 90.0, 180.0, -90.0]),
        # Large trans-equatorial > quarter-sphere polygon
        ("trans_equatorial", [-45.0, -40.0, 40.0, 50.0], [-70.0, 50.0, 60.0, -60.0]),
    ]
    ellipsoids = [
        dromic.WGS84,
        dromic.GRS80,
        dromic.MARS,
        dromic.FAI_SPHERE,
        dromic.Ellipsoid(6_378_137.0, 0.01, name="Oblate01"),
        dromic.Ellipsoid(6_378_137.0, -0.01, name="Prolate01"),
    ]
    backends = _available_rhumb_backends()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for ell in ellipsoids:
            for name, lats, lons in polygons:
                ref_area = _oracle_rhumb_polygon_area_m2(lats, lons, ell.a, ell.f)
                # Reference perimeter via exact closed leg sum
                la_c = np.array([*lats, lats[0]], dtype=np.float64)
                lo_c = np.array([*lons, lons[0]], dtype=np.float64)
                ref_perim = float(
                    np.sum(ell.rhumb_distance(la_c[:-1], lo_c[:-1], la_c[1:], lo_c[1:]))
                )

                results: list[tuple[float, float]] = []
                for be in backends:
                    with dromic.rhumb_backend(be):  # type: ignore[arg-type]
                        area, perim = (
                            dromic.rhumb_polygon_area_perimeter(lats, lons)
                            if ell is dromic.WGS84
                            else ell.rhumb_polygon_area_perimeter(lats, lons)
                        )
                    assert type(area) is float and type(perim) is float
                    # Accuracy: < 1e-2 m^2 for moderate polygons, <= 1e-13 rel for huge ones
                    area_tol = max(1e-2, 1e-13 * abs(ref_area))
                    assert abs(area - ref_area) <= area_tol, (
                        f"{ell.name}/{be}/{name}: area {area} vs oracle {ref_area} "
                        f"(err={abs(area - ref_area):.3e} m^2)"
                    )
                    perim_tol = max(1e-6, 1e-13 * ref_perim)
                    assert abs(perim - ref_perim) <= perim_tol, (
                        f"{ell.name}/{be}/{name}: perim {perim} vs {ref_perim}"
                    )
                    results.append((area, perim))

                # NumPy vs Rust parity
                if len(results) == 2:
                    (np_a, np_p), (rs_a, rs_p) = results
                    assert abs(np_a - rs_a) <= max(1e-4, 1e-14 * abs(ref_area)), (
                        f"NumPy vs Rust area mismatch on {ell.name}/{name}: {np_a} vs {rs_a}"
                    )
                    assert abs(np_p - rs_p) <= max(1e-7, 1e-14 * ref_perim), (
                        f"NumPy vs Rust perim mismatch on {ell.name}/{name}: {np_p} vs {rs_p}"
                    )


# ---------------------------------------------------------------------------
# 2. Pole Lunes, Orientation, Closure, Degenerates, Wrapping, Masked & Errors
# ---------------------------------------------------------------------------


def test_rhumb_polygon_edge_cases_poles_orientation_wrapping_and_validation() -> None:
    """Pole-touching lunes, CCW/CW, open/closed, <3 vertices, wrapped lons, invalid & Masked."""
    backends = _available_rhumb_backends()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for be in backends:
            with dromic.rhumb_backend(be):  # type: ignore[arg-type]
                # 1. Exact pole-touching octant lune: (0,0) -> (0,90) -> (90,90) -> (90,0)
                #    Area must equal exactly 1/8 of the ellipsoid's surface area!
                for ell in (dromic.WGS84, dromic.FAI_SPHERE, dromic.MARS):
                    a_lune, p_lune = ell.rhumb_polygon_area_perimeter(
                        [0.0, 0.0, 90.0], [0.0, 90.0, 90.0]
                    )
                    # Total ellipsoid area = 2 * area of Northern Hemisphere
                    a_hemi, _ = ell.rhumb_polygon_area_perimeter(
                        [0.0, 0.0, 0.0, 0.0], [0.0, 90.0, 180.0, -90.0]
                    )
                    assert abs(a_lune - 0.25 * abs(a_hemi)) <= max(1e-2, 1e-13 * abs(a_hemi))
                    assert p_lune > 0.0

                # 2. CCW positive vs CW negative exact negation & identical perimeter
                la_ccw = [10.0, 10.0, 25.0, 20.0]
                lo_ccw = [-20.0, 15.0, 10.0, -15.0]
                a_ccw, p_ccw = dromic.rhumb_polygon_area_perimeter(la_ccw, lo_ccw)
                a_cw, p_cw = dromic.rhumb_polygon_area_perimeter(la_ccw[::-1], lo_ccw[::-1])
                assert a_ccw > 0.0
                assert abs(a_cw + a_ccw) <= max(1e-5, 1e-14 * a_ccw)
                assert abs(p_cw - p_ccw) <= 1e-7

                # 3. Explicitly closed ring == open ring
                a_cl, p_cl = dromic.rhumb_polygon_area_perimeter(
                    [*la_ccw, la_ccw[0]], [*lo_ccw, lo_ccw[0]]
                )
                assert abs(a_cl - a_ccw) <= max(1e-5, 1e-14 * a_ccw)
                assert abs(p_cl - p_ccw) <= 1e-7

                # 4. Huge wrapped longitudes (3.6e12) match canonical longitudes
                a_w, p_w = dromic.rhumb_polygon_area_perimeter(
                    la_ccw, [lon + 3.6e12 for lon in lo_ccw]
                )
                assert abs(a_w - a_ccw) <= max(1e-2, 1e-12 * a_ccw)
                assert abs(p_w - p_ccw) <= 1e-5

                # 5. Degenerate vertex counts: 0, 1 -> (0, 0); 2 -> (0, 2 * s12) (incl. dlon=180!)
                assert dromic.rhumb_polygon_area_perimeter([], []) == (0.0, 0.0)
                assert dromic.rhumb_polygon_area_perimeter([37.5], [-122.4]) == (0.0, 0.0)
                for la2, lo2 in (
                    ([0.0, 10.0], [0.0, 10.0]),
                    ([0.0, 0.0], [0.0, 180.0]),
                    ([45.0, 45.0], [0.0, 180.0]),
                ):
                    a2, p2 = dromic.rhumb_polygon_area_perimeter(la2, lo2)
                    s_leg = dromic.rhumb_distance_scalar(la2[0], lo2[0], la2[1], lo2[1])
                    assert a2 == 0.0 and abs(p2 - 2.0 * s_leg) <= 1e-6

                # 6. Invalid vertices -> (NaN, NaN) without raising
                for bad_la, bad_lo in (
                    ([0.0, 95.0, 1.0], [0.0, 1.0, 1.0]),
                    ([0.0, math.nan, 1.0], [0.0, 1.0, 1.0]),
                    ([0.0, 1.0, 1.0], [0.0, math.inf, 1.0]),
                ):
                    ba, bp = dromic.rhumb_polygon_area_perimeter(bad_la, bad_lo)
                    assert math.isnan(ba) and math.isnan(bp)

                # 7. MaskedArray propagates mask as invalid -> (NaN, NaN)
                ma_la: Any = np.ma.masked_array([0.0, 0.0, 1.0], mask=[False, True, False])
                ma_a, ma_p = dromic.rhumb_polygon_area_perimeter(ma_la, [0.0, 1.0, 1.0])
                assert math.isnan(ma_a) and math.isnan(ma_p)

                # 8. Validation errors: mismatched length or non-1D
                with pytest.raises(ValueError, match="1-D"):
                    dromic.rhumb_polygon_area_perimeter([0.0, 1.0, 2.0], [0.0, 1.0])
                with pytest.raises(ValueError, match="1-D"):
                    dromic.rhumb_polygon_area_perimeter(np.zeros((2, 2)), np.zeros((2, 2)))
