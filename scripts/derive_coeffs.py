"""Exact symbolic derivation and verification of O(n^6) rhumb and geodesic series.

Pure Python standard library (`fractions.Fraction`) implementation following:
- C. F. F. Karney, "On auxiliary latitudes," Survey Review 56(395), 165-180 (2024),
  Appendix A (arXiv:2212.05818).
- C. F. F. Karney, "The area of rhumb polygons," Studia Geophysica et Geodaetica 68,
  99-120 (2024) (arXiv:2303.03219).
- C. F. F. Karney, "Algorithms for geodesics," J. Geodesy 87(1), 43-55 (2013),
  Eqs. (15)-(25), (41)-(43), (59)-(65).
- GeographicLib v2.4 `src/AuxLatitude.cpp`, `src/Rhumb.cpp`, and `geodesic.c` (MIT License,
  Copyright (c) 2008-2024 Charles Karney).

Usage:
    python scripts/derive_coeffs.py          # print exact rational tables
    python scripts/derive_coeffs.py --check  # verify Python & Rust constants match exactly
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from types import ModuleType

ORDER = 6
MAX_HARMONIC = 14


class TrigPoly:
    """Truncated Fourier series in 2*k*x with exact rational polynomials in n up to n^6."""

    def __init__(self) -> None:
        self.c: list[list[Fraction]] = [
            [Fraction(0) for _ in range(MAX_HARMONIC)] for _ in range(ORDER + 1)
        ]
        self.s: list[list[Fraction]] = [
            [Fraction(0) for _ in range(MAX_HARMONIC)] for _ in range(ORDER + 1)
        ]

    @classmethod
    def const(cls, val: Fraction) -> TrigPoly:
        out = cls()
        out.c[0][0] = val
        return out

    def __add__(self, other: TrigPoly) -> TrigPoly:
        out = TrigPoly()
        for p in range(ORDER + 1):
            for k in range(MAX_HARMONIC):
                out.c[p][k] = self.c[p][k] + other.c[p][k]
                out.s[p][k] = self.s[p][k] + other.s[p][k]
        return out

    def __sub__(self, other: TrigPoly) -> TrigPoly:
        out = TrigPoly()
        for p in range(ORDER + 1):
            for k in range(MAX_HARMONIC):
                out.c[p][k] = self.c[p][k] - other.c[p][k]
                out.s[p][k] = self.s[p][k] - other.s[p][k]
        return out

    def scale(self, factor: Fraction) -> TrigPoly:
        out = TrigPoly()
        for p in range(ORDER + 1):
            for k in range(MAX_HARMONIC):
                out.c[p][k] = self.c[p][k] * factor
                out.s[p][k] = self.s[p][k] * factor
        return out

    def __mul__(self, other: TrigPoly) -> TrigPoly:
        out = TrigPoly()
        half = Fraction(1, 2)
        for p1 in range(ORDER + 1):
            for p2 in range(ORDER + 1 - p1):
                p = p1 + p2
                for k1 in range(MAX_HARMONIC):
                    ac = self.c[p1][k1]
                    as_ = self.s[p1][k1]
                    if ac == 0 and as_ == 0:
                        continue
                    for k2 in range(MAX_HARMONIC):
                        bc = other.c[p2][k2]
                        bs = other.s[p2][k2]
                        if ac != 0 and bc != 0:
                            v = ac * bc * half
                            if k1 + k2 < MAX_HARMONIC:
                                out.c[p][k1 + k2] += v
                            out.c[p][abs(k1 - k2)] += v
                        if as_ != 0 and bs != 0:
                            v = as_ * bs * half
                            out.c[p][abs(k1 - k2)] += v
                            if k1 + k2 < MAX_HARMONIC:
                                out.c[p][k1 + k2] -= v
                        if as_ != 0 and bc != 0:
                            v = as_ * bc * half
                            if k1 + k2 < MAX_HARMONIC:
                                out.s[p][k1 + k2] += v
                            if k1 > k2:
                                out.s[p][k1 - k2] += v
                            elif k1 < k2:
                                out.s[p][k2 - k1] -= v
                        if ac != 0 and bs != 0:
                            v = ac * bs * half
                            if k1 + k2 < MAX_HARMONIC:
                                out.s[p][k1 + k2] += v
                            if k2 > k1:
                                out.s[p][k2 - k1] += v
                            elif k2 < k1:
                                out.s[p][k1 - k2] -= v
        return out

    def deriv(self) -> TrigPoly:
        out = TrigPoly()
        for p in range(ORDER + 1):
            for k in range(1, MAX_HARMONIC):
                out.s[p][k] = self.c[p][k] * (-2 * k)
                out.c[p][k] = self.s[p][k] * (2 * k)
        return out

    def mul_tan_from_sin(self) -> TrigPoly:
        """Multiply pure odd sine series by tan(x):

        tan(x) * sin(2kx) = (-1)^(k-1) + 2*sum_{j=1..k-1} (-1)^(k-1-j) cos(2jx) - cos(2kx).
        """
        out = TrigPoly()
        for p in range(ORDER + 1):
            for k in range(1, MAX_HARMONIC):
                sv = self.s[p][k]
                if sv == 0:
                    continue
                out.c[p][0] += sv if (k - 1) % 2 == 0 else -sv
                for j in range(1, k):
                    out.c[p][j] += (2 * sv) if (k - 1 - j) % 2 == 0 else (-2 * sv)
                out.c[p][k] -= sv
        return out

    def sin_table(self) -> tuple[tuple[Fraction, ...], ...]:
        """Extract triangle of coefficients for k=1..6, p=k..6."""
        return tuple(tuple(self.s[p][k] for p in range(k, ORDER + 1)) for k in range(1, ORDER + 1))


def _compose_delta(f: TrigPoly, g: TrigPoly) -> TrigPoly:
    """Evaluate f(x + g(x)) truncated to O(n^6) where g = O(n)."""
    res = TrigPoly()
    gm = TrigPoly.const(Fraction(1))
    df = f
    fact = 1
    for m in range(ORDER + 1):
        if m > 0:
            fact *= m
            gm = gm * g
            df = df.deriv()
        res = res + (df * gm).scale(Fraction(1, fact))
    return res


def _invert_delta(f: TrigPoly) -> TrigPoly:
    """Series reversion: y = x + f(x) -> x = y + g(y) exact to O(n^6)."""
    g = TrigPoly()
    for _ in range(ORDER):
        g = _compose_delta(f, g).scale(Fraction(-1))
    return g


def _chain(f1: TrigPoly, f2: TrigPoly) -> TrigPoly:
    """Compose y1 = x + f1(x), y2 = y1 + f2(y1) -> y2 - x."""
    return f1 + _compose_delta(f2, f1)


def derive_all_tables() -> tuple[tuple[Fraction, ...], dict[str, tuple[tuple[Fraction, ...], ...]]]:
    """Derive exact rational tables for R_q/(a/(1+n)) and the 6 rhumb auxiliary series."""
    # 1. Parametric latitude: beta - phi = sum_{k=1..6} (-n)^k / k * sin(2 k phi)
    beta_phi = TrigPoly()
    for k in range(1, ORDER + 1):
        beta_phi.s[k][k] = Fraction((-1) ** k, k)

    # 2. Rectifying latitude from parametric: dm = (a/(1+n)) * sqrt(1 - 2n cos(2beta) + n^2) dbeta
    u = TrigPoly()
    u.c[1][1] = Fraction(-2)
    u.c[2][0] = Fraction(1)
    sqrt_term = TrigPoly.const(Fraction(1))
    um = TrigPoly.const(Fraction(1))
    binom = Fraction(1)
    for m in range(1, ORDER + 1):
        um = um * u
        binom = binom * (Fraction(1, 2) - (m - 1)) / m
        sqrt_term = sqrt_term + um.scale(binom)

    c0 = TrigPoly()
    for p in range(ORDER + 1):
        c0.c[p][0] = sqrt_term.c[p][0]
    rq_poly = tuple(c0.c[p][0] for p in range(ORDER + 1))

    w = c0 - TrigPoly.const(Fraction(1))
    inv_c0 = TrigPoly.const(Fraction(1))
    wm = TrigPoly.const(Fraction(1))
    for m in range(1, ORDER + 1):
        wm = wm * w
        inv_c0 = inv_c0 + wm.scale(Fraction((-1) ** m))

    dmu_dbeta = sqrt_term * inv_c0
    mu_beta = TrigPoly()
    for p in range(1, ORDER + 1):
        for k in range(1, ORDER + 1):
            mu_beta.s[p][k] = dmu_dbeta.c[p][k] / (2 * k)

    mu_phi = _chain(beta_phi, mu_beta)
    phi_mu = _invert_delta(mu_phi)

    # 3. Conformal latitude ODE:
    #    1 + Delta'(phi) = (cos(Delta) - tan(phi)*sin(Delta)) * (1 - e^2)/(1 - e^2 sin^2(phi))
    e2 = TrigPoly()
    for j in range(ORDER):
        e2.c[j + 1][0] = Fraction(((-1) ** j) * 4 * (j + 1))
    sin2 = TrigPoly()
    sin2.c[0][0] = Fraction(1, 2)
    sin2.c[0][1] = Fraction(-1, 2)
    e2_sin2 = e2 * sin2
    inv_denom = TrigPoly.const(Fraction(1))
    em = TrigPoly.const(Fraction(1))
    for _ in range(1, ORDER + 1):
        em = em * e2_sin2
        inv_denom = inv_denom + em
    factor = (TrigPoly.const(Fraction(1)) - e2) * inv_denom

    chi_phi = TrigPoly()
    for p in range(1, ORDER + 1):
        d2 = chi_phi * chi_phi
        d3 = d2 * chi_phi
        d4 = d2 * d2
        d5 = d4 * chi_phi
        d6 = d4 * d2
        cos_d = (
            TrigPoly.const(Fraction(1))
            - d2.scale(Fraction(1, 2))
            + d4.scale(Fraction(1, 24))
            - d6.scale(Fraction(1, 720))
        )
        sin_d_known = chi_phi - d3.scale(Fraction(1, 6)) + d5.scale(Fraction(1, 120))
        rhs = (cos_d - sin_d_known.mul_tan_from_sin()) * factor - TrigPoly.const(Fraction(1))
        for k in range(p, 0, -1):
            val = rhs.c[p][k]
            for m in range(k + 1, p + 1):
                sign2 = Fraction(2) if (m - 1 - k) % 2 == 0 else Fraction(-2)
                val -= sign2 * chi_phi.s[p][m]
            chi_phi.s[p][k] = val / (2 * k - 1)

    phi_chi = _invert_delta(chi_phi)
    mu_chi = _chain(phi_chi, mu_phi)
    chi_mu = _invert_delta(mu_chi)

    tables = {
        "C_CHI_PHI": chi_phi.sin_table(),
        "C_PHI_CHI": phi_chi.sin_table(),
        "C_MU_PHI": mu_phi.sin_table(),
        "C_PHI_MU": phi_mu.sin_table(),
        "C_MU_CHI": mu_chi.sin_table(),
        "C_CHI_MU": chi_mu.sin_table(),
    }
    return rq_poly, tables


def derive_rhumb_area_table(
    phi_chi_table: tuple[tuple[Fraction, ...], ...] | None = None,
) -> tuple[tuple[Fraction, ...], ...]:
    """Derive exact Karney (2024b) O(n^6) rhumb-area Fourier coefficients R_l(n) (l=1..6).

    For the rhumb-line area antiderivative in conformal latitude `chi`:
        p(chi) = ln(sec(chi)) + sum_{l=1..6} R_l(n) * cos(2 * l * chi)
    satisfying `dp/dpsi = cos(chi) * dp/dchi = sin(xi)`, where `xi` is the authalic
    latitude (`sin(xi) = q(phi) / q(pi/2)`).

    Returns a 6-row triangle where row `l - 1` holds the exact rational coefficients of
    `n^l, n^(l+1), ..., n^6` in `R_l(n)`.
    """
    if phi_chi_table is None:
        _, tables = derive_all_tables()
        phi_chi_table = tables["C_PHI_CHI"]

    # e^2 = 4n / (1 + n)^2 = sum_{j=0..5} (-1)^j * 4*(j+1) * n^(j+1)
    e2 = TrigPoly()
    for j in range(ORDER):
        e2.c[j + 1][0] = Fraction(((-1) ** j) * 4 * (j + 1))

    sin2 = TrigPoly()
    sin2.c[0][0] = Fraction(1, 2)
    sin2.c[0][1] = Fraction(-1, 2)

    # q(phi) / sin(phi) = sum_{m=0..6} (2m+2)/(2m+1) * e^(2m) * sin^(2m)(phi) + O(n^7)
    q_over_sin = TrigPoly.const(Fraction(2))
    q_pole = [Fraction(0)] * (ORDER + 1)
    q_pole[0] = Fraction(2)
    e2_pow = TrigPoly.const(Fraction(1))
    sin2_pow = TrigPoly.const(Fraction(1))
    for m in range(1, ORDER + 1):
        e2_pow = e2_pow * e2
        sin2_pow = sin2_pow * sin2
        coeff = Fraction(2 * m + 2, 2 * m + 1)
        q_over_sin = q_over_sin + (e2_pow * sin2_pow).scale(coeff)
        for p in range(ORDER + 1):
            q_pole[p] += e2_pow.c[p][0] * coeff

    inv_q_pole = _poly_inv_1d(q_pole, ORDER)
    inv_q_poly = TrigPoly()
    for p, v in enumerate(inv_q_pole):
        inv_q_poly.c[p][0] = v

    # Q(phi) = sin(xi(phi)) / sin(phi)
    q_ratio_phi = q_over_sin * inv_q_poly

    # Delta(chi) = phi(chi) - chi = sum_{k=1..6} C_PHI_CHI[k-1] * sin(2*k*chi)
    phi_chi = TrigPoly()
    for k_idx, row in enumerate(phi_chi_table, start=1):
        for j, frac in enumerate(row):
            phi_chi.s[k_idx + j][k_idx] = frac

    q_ratio_chi = _compose_delta(q_ratio_phi, phi_chi)

    d = phi_chi
    d2 = d * d
    d3 = d2 * d
    d4 = d2 * d2
    d5 = d4 * d
    d6 = d4 * d2
    cos_d = (
        TrigPoly.const(Fraction(1))
        - d2.scale(Fraction(1, 2))
        + d4.scale(Fraction(1, 24))
        - d6.scale(Fraction(1, 720))
    )
    sin_d = d - d3.scale(Fraction(1, 6)) + d5.scale(Fraction(1, 120))

    # (sin(xi) - sin(chi)) / cos(chi) = tan(chi) * A(chi) + sin(Delta) * Q(chi + Delta)
    # where A(chi) = cos(Delta) * Q(chi + Delta) - 1 vanishes identically at chi = pi/2.
    a_poly = cos_d * q_ratio_chi - TrigPoly.const(Fraction(1))
    for p in range(ORDER + 1):
        at_pole = sum(((-1) ** k) * a_poly.c[p][k] for k in range(MAX_HARMONIC))
        if at_pole != 0:
            raise AssertionError(f"A(pi/2) failed to vanish at n^{p}: {at_pole}")

    # tan(chi) * (cos(2*k*chi) - (-1)^k) = sin(2*k*chi) + 2*sum_{j=1..k-1} (-1)^(k-j) sin(2*j*chi)
    tan_a = TrigPoly()
    for p in range(ORDER + 1):
        for k in range(1, MAX_HARMONIC):
            ck = a_poly.c[p][k]
            if ck == 0:
                continue
            tan_a.s[p][k] += ck
            for j in range(1, k):
                tan_a.s[p][j] += (2 * ck) if (k - j) % 2 == 0 else (-2 * ck)

    g_poly = tan_a + sin_d * q_ratio_chi
    for p in range(ORDER + 1):
        for k in range(MAX_HARMONIC):
            if g_poly.c[p][k] != 0:
                raise AssertionError(f"Non-zero cosine harmonic at n^{p}, k={k}: {g_poly.c[p][k]}")

    # Integrate g(chi) = sum a_l sin(2*l*chi) -> sum (-a_l / (2*l)) cos(2*l*chi)
    return tuple(
        tuple(-g_poly.s[p][ell] / (2 * ell) for p in range(ell, ORDER + 1))
        for ell in range(1, ORDER + 1)
    )


def _poly_mul_1d(a: list[Fraction], b: list[Fraction], max_deg: int) -> list[Fraction]:
    out = [Fraction(0)] * (max_deg + 1)
    for i, av in enumerate(a):
        if av == 0:
            continue
        for j, bv in enumerate(b):
            if i + j <= max_deg and bv != 0:
                out[i + j] += av * bv
    return out


def _poly_inv_1d(a: list[Fraction], max_deg: int) -> list[Fraction]:
    inv0 = Fraction(1) / a[0]
    out = [Fraction(0)] * (max_deg + 1)
    out[0] = inv0
    for k in range(1, max_deg + 1):
        acc = Fraction(0)
        for j in range(1, min(k, len(a) - 1) + 1):
            acc += a[j] * out[k - j]
        out[k] = -acc * inv0
    return out


class _CosPoly1D:
    """Truncated cosine series sum_{p<=max_p} sum_{k<=max_h} c[p][k] eps^p cos(2*k*sigma)."""

    def __init__(self, max_p: int, max_h: int) -> None:
        self.max_p = max_p
        self.max_h = max_h
        self.c: list[list[Fraction]] = [
            [Fraction(0) for _ in range(max_h + 1)] for _ in range(max_p + 1)
        ]

    @classmethod
    def const(cls, val: Fraction, max_p: int, max_h: int) -> _CosPoly1D:
        out = cls(max_p, max_h)
        out.c[0][0] = val
        return out

    def __add__(self, other: _CosPoly1D) -> _CosPoly1D:
        out = _CosPoly1D(self.max_p, self.max_h)
        for p in range(self.max_p + 1):
            for k in range(self.max_h + 1):
                out.c[p][k] = self.c[p][k] + other.c[p][k]
        return out

    def scale(self, factor: Fraction) -> _CosPoly1D:
        out = _CosPoly1D(self.max_p, self.max_h)
        for p in range(self.max_p + 1):
            for k in range(self.max_h + 1):
                out.c[p][k] = self.c[p][k] * factor
        return out

    def __mul__(self, other: _CosPoly1D) -> _CosPoly1D:
        out = _CosPoly1D(self.max_p, self.max_h)
        half = Fraction(1, 2)
        for p1 in range(self.max_p + 1):
            for p2 in range(self.max_p + 1 - p1):
                p = p1 + p2
                for k1 in range(self.max_h + 1):
                    a = self.c[p1][k1]
                    if a == 0:
                        continue
                    for k2 in range(self.max_h + 1):
                        b = other.c[p2][k2]
                        if b == 0:
                            continue
                        v = a * b * half
                        if k1 + k2 <= self.max_h:
                            out.c[p][k1 + k2] += v
                        out.c[p][abs(k1 - k2)] += v
        return out


class _BiCosPoly:
    """Bivariate cosine series in (n, eps) of total degree <= max_deg."""

    def __init__(self, max_deg: int, max_h: int) -> None:
        self.max_deg = max_deg
        self.max_h = max_h
        self.c: list[list[list[Fraction]]] = [
            [[Fraction(0) for _ in range(max_h + 1)] for _ in range(max_deg + 1 - p)]
            for p in range(max_deg + 1)
        ]

    @classmethod
    def const(cls, val: Fraction, max_deg: int, max_h: int) -> _BiCosPoly:
        out = cls(max_deg, max_h)
        out.c[0][0][0] = val
        return out

    def __add__(self, other: _BiCosPoly) -> _BiCosPoly:
        out = _BiCosPoly(self.max_deg, self.max_h)
        for p in range(self.max_deg + 1):
            for q in range(self.max_deg + 1 - p):
                for k in range(self.max_h + 1):
                    out.c[p][q][k] = self.c[p][q][k] + other.c[p][q][k]
        return out

    def __sub__(self, other: _BiCosPoly) -> _BiCosPoly:
        out = _BiCosPoly(self.max_deg, self.max_h)
        for p in range(self.max_deg + 1):
            for q in range(self.max_deg + 1 - p):
                for k in range(self.max_h + 1):
                    out.c[p][q][k] = self.c[p][q][k] - other.c[p][q][k]
        return out

    def scale(self, factor: Fraction) -> _BiCosPoly:
        out = _BiCosPoly(self.max_deg, self.max_h)
        for p in range(self.max_deg + 1):
            for q in range(self.max_deg + 1 - p):
                for k in range(self.max_h + 1):
                    out.c[p][q][k] = self.c[p][q][k] * factor
        return out

    def __mul__(self, other: _BiCosPoly) -> _BiCosPoly:
        out = _BiCosPoly(self.max_deg, self.max_h)
        half = Fraction(1, 2)
        for p1 in range(self.max_deg + 1):
            for q1 in range(self.max_deg + 1 - p1):
                for k1 in range(self.max_h + 1):
                    a = self.c[p1][q1][k1]
                    if a == 0:
                        continue
                    rem = self.max_deg - p1 - q1
                    for p2 in range(rem + 1):
                        for q2 in range(rem + 1 - p2):
                            p = p1 + p2
                            q = q1 + q2
                            for k2 in range(self.max_h + 1):
                                b = other.c[p2][q2][k2]
                                if b == 0:
                                    continue
                                v = a * b * half
                                if k1 + k2 <= self.max_h:
                                    out.c[p][q][k1 + k2] += v
                                out.c[p][q][abs(k1 - k2)] += v
        return out


@dataclass(frozen=True)
class GeodesicTables:
    """Exact Karney (2013) order-6 geodesic rational polynomial tables."""

    a1m1: tuple[Fraction, ...]
    a2m1: tuple[Fraction, ...]
    c1: tuple[tuple[Fraction, ...], ...]
    c1p: tuple[tuple[Fraction, ...], ...]
    c2: tuple[tuple[Fraction, ...], ...]
    a3: tuple[tuple[Fraction, ...], ...]
    c3: tuple[tuple[tuple[Fraction, ...], ...], ...]
    c4: tuple[tuple[tuple[Fraction, ...], ...], ...]


def derive_geodesic_tables() -> GeodesicTables:
    """Derive exact Karney (2013) order-6 geodesic rational polynomial tables."""
    max_h = 10
    u = _CosPoly1D(ORDER, max_h)
    u.c[1][1] = Fraction(-2)
    u.c[2][0] = Fraction(1)

    f1 = _CosPoly1D.const(Fraction(1), ORDER, max_h)
    f2 = _CosPoly1D.const(Fraction(1), ORDER, max_h)
    um = _CosPoly1D.const(Fraction(1), ORDER, max_h)
    b1 = Fraction(1)
    b2 = Fraction(1)
    for m in range(1, ORDER + 1):
        um = um * u
        b1 = b1 * (Fraction(1, 2) - (m - 1)) / m
        b2 = b2 * (Fraction(-1, 2) - (m - 1)) / m
        f1 = f1 + um.scale(b1)
        f2 = f2 + um.scale(b2)

    # 1. I1(sigma): A1m1f, C1f, and series reversion C1pf
    a0 = [f1.c[p][0] for p in range(ORDER + 1)]
    a1m1 = tuple(a0[p] for p in range(2, ORDER + 1, 2))
    inv_a0 = _poly_inv_1d(a0, ORDER)
    inv_a0_cos = _CosPoly1D(ORDER, max_h)
    for p, v in enumerate(inv_a0):
        inv_a0_cos.c[p][0] = v
    f1_norm = f1 * inv_a0_cos
    c1 = tuple(
        tuple(f1_norm.c[p][k] / (2 * k) for p in range(k, ORDER + 1, 2))
        for k in range(1, ORDER + 1)
    )

    c1_trig = TrigPoly()
    for k in range(1, ORDER + 1):
        for p in range(k, ORDER + 1):
            c1_trig.s[p][k] = f1_norm.c[p][k] / (2 * k)
    c1p_trig = _invert_delta(c1_trig)
    c1p = tuple(
        tuple(c1p_trig.s[p][k] for p in range(k, ORDER + 1, 2)) for k in range(1, ORDER + 1)
    )

    # 2. I2(sigma): A2m1f and C2f
    b0 = [f2.c[p][0] for p in range(ORDER + 1)]
    a2_num_full = _poly_mul_1d([Fraction(1), Fraction(0), Fraction(-1)], b0, ORDER)
    a2m1 = tuple(a2_num_full[p] for p in range(2, ORDER + 1, 2))
    inv_b0 = _poly_inv_1d(b0, ORDER)
    inv_b0_cos = _CosPoly1D(ORDER, max_h)
    for p, v in enumerate(inv_b0):
        inv_b0_cos.c[p][0] = v
    f2_norm = f2 * inv_b0_cos
    c2 = tuple(
        tuple(f2_norm.c[p][k] / (2 * k) for p in range(k, ORDER + 1, 2))
        for k in range(1, ORDER + 1)
    )

    # 3. I3(sigma): A3f(n, eps) and A3-factored C3f(n, eps) up to total degree 5
    deg3 = ORDER - 1
    denom = _BiCosPoly(deg3, max_h)
    denom.c[0][0][0] += Fraction(1)
    denom.c[1][0][0] += Fraction(1)
    denom.c[0][1][0] += Fraction(-1)
    denom.c[1][1][0] += Fraction(-1)
    for q in range(deg3 + 1):
        for k in range(max_h + 1):
            v = f1.c[q][k]
            if v != 0:
                denom.c[0][q][k] += v
                if 1 + q <= deg3:
                    denom.c[1][q][k] -= v
    delta = denom.scale(Fraction(1, 2)) - _BiCosPoly.const(Fraction(1), deg3, max_h)
    inv_d = _BiCosPoly.const(Fraction(1), deg3, max_h)
    dm = _BiCosPoly.const(Fraction(1), deg3, max_h)
    for m in range(1, deg3 + 1):
        dm = dm * delta
        inv_d = inv_d + dm.scale(Fraction((-1) ** m))
    one_m_eps = _BiCosPoly.const(Fraction(1), deg3, max_h)
    one_m_eps.c[0][1][0] = Fraction(-1)
    g3 = one_m_eps * inv_d

    a3 = tuple(tuple(g3.c[p][q][0] for p in range(deg3 + 1 - q)) for q in range(deg3 + 1))

    # Factor A3 out of C3 matching GeographicLib geodesic.c:
    # I3(sigma) = A3 * (sigma + sum_{k=1..5} C3[k] * sin(2*k*sigma))
    a3_poly = _BiCosPoly(deg3, 0)
    for p in range(deg3 + 1):
        for q in range(deg3 + 1 - p):
            a3_poly.c[p][q][0] = g3.c[p][q][0]
    a3_delta = a3_poly - _BiCosPoly.const(Fraction(1), deg3, 0)
    inv_a3 = _BiCosPoly.const(Fraction(1), deg3, 0)
    am = _BiCosPoly.const(Fraction(1), deg3, 0)
    for m in range(1, deg3 + 1):
        am = am * a3_delta
        inv_a3 = inv_a3 + am.scale(Fraction((-1) ** m))
    inv_a3_full = _BiCosPoly(deg3, max_h)
    for p in range(deg3 + 1):
        for q in range(deg3 + 1 - p):
            inv_a3_full.c[p][q][0] = inv_a3.c[p][q][0]
    g3_norm = g3 * inv_a3_full
    c3 = tuple(
        tuple(
            tuple(g3_norm.c[p][q][k] / (2 * k) for p in range(deg3 + 1 - q))
            for q in range(k, deg3 + 1)
        )
        for k in range(1, deg3 + 1)
    )

    # 4. I4(sigma): area integral C4f(n, eps) up to total degree 5
    # U(x) = 1/2 * (1 + x + sqrt(1 + x) * asinh(sqrt(x)) / sqrt(x))
    c_seq = [Fraction(1), Fraction(1, 3)]
    for m in range(2, ORDER + 2):
        c_seq.append(-Fraction(2 * (m - 1), 2 * m + 1) * c_seq[-1])
    u_coeff = [Fraction(1), Fraction(2, 3), *(c_seq[m] / 2 for m in range(2, ORDER + 2))]

    ep2 = _BiCosPoly(deg3, max_h)
    for p in range(1, deg3 + 1):
        ep2.c[p][0][0] = Fraction(4 * p)

    k2_sin2 = _BiCosPoly(deg3, max_h)
    for q in range(1, deg3 + 1):
        k2_sin2.c[0][q][0] = Fraction(2 * q)
        k2_sin2.c[0][q][1] = Fraction(-2 * q)

    ep2_pows = [_BiCosPoly.const(Fraction(1), deg3, max_h)]
    k2s_pows = [_BiCosPoly.const(Fraction(1), deg3, max_h)]
    for _ in range(1, deg3 + 1):
        ep2_pows.append(ep2_pows[-1] * ep2)
        k2s_pows.append(k2s_pows[-1] * k2_sin2)

    h4 = _BiCosPoly(deg3, max_h)
    for m in range(1, deg3 + 2):
        s_term = _BiCosPoly(deg3, max_h)
        for j in range(m):
            s_term = s_term + ep2_pows[m - 1 - j] * k2s_pows[j]
        h4 = h4 + s_term.scale(u_coeff[m])

    c4_rows: list[tuple[tuple[Fraction, ...], ...]] = []
    for k in range(deg3 + 1):
        rows_q: list[tuple[Fraction, ...]] = []
        for q in range(k, deg3 + 1):
            row_n: list[Fraction] = []
            for p in range(deg3 + 1 - q):
                if k == 0:
                    val = h4.c[p][q][0] - h4.c[p][q][1] / 2
                else:
                    val = (h4.c[p][q][k] - h4.c[p][q][k + 1]) / 2
                row_n.append(val / (2 * k + 1))
            rows_q.append(tuple(row_n))
        c4_rows.append(tuple(rows_q))

    return GeodesicTables(
        a1m1=a1m1,
        a2m1=a2m1,
        c1=c1,
        c1p=c1p,
        c2=c2,
        a3=a3,
        c3=c3,
        c4=tuple(c4_rows),
    )


def eval_table_float64(table: tuple[tuple[Fraction, ...], ...], n: float) -> tuple[float, ...]:
    """Evaluate exact rational coefficient triangle at float64 third flattening n."""
    out: list[float] = []
    for k_idx, row in enumerate(table, start=1):
        # Horner from highest power p=6 down to p=k_idx
        acc = 0.0
        for frac in reversed(row):
            acc = acc * n + float(frac)
        acc *= n**k_idx
        out.append(acc)
    return tuple(out)


def _parse_rust_rational_pairs(body: str) -> tuple[Fraction, ...]:
    pairs = re.findall(r"\(\s*(-?\d+)\s*,\s*(\d+)\s*\)", body)
    return tuple(Fraction(int(num), int(den)) for num, den in pairs)


def _extract_rust_const_body(src: str, name: str) -> str:
    """Extract the top-level `[...]` initializer body for `pub const <name>: ... = [...];`."""
    m = re.search(rf"pub const {re.escape(name)}\s*:[^=]+=\s*\[", src)
    if m is None:
        raise SystemExit(f"Could not locate {name} in Rust constants file")
    start = m.end()
    depth = 1
    i = start
    n = len(src)
    while i < n and depth > 0:
        ch = src[i]
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return src[start:i]
        i += 1
    raise SystemExit(f"Unterminated array initializer for {name} in Rust constants file")


def _split_top_level_slices(body: str) -> list[str]:
    """Split a Rust slice array body into its top-level `&[ ... ]` elements."""
    slices: list[str] = []
    i = 0
    n = len(body)
    while i < n:
        if body[i] == "[":
            start = i + 1
            depth = 1
            i += 1
            while i < n and depth > 0:
                if body[i] == "[":
                    depth += 1
                elif body[i] == "]":
                    depth -= 1
                    if depth == 0:
                        slices.append(body[start:i])
                        break
                i += 1
        i += 1
    return slices


def _check_rust_geodesic_constants(geod: GeodesicTables, *, require_file: bool = True) -> bool:
    """Verify `rust/crates/dromic-core/src/geodesic/constants.rs` Karney (2013) tables."""
    geod_path = (
        Path(__file__).resolve().parent.parent
        / "rust"
        / "crates"
        / "dromic-core"
        / "src"
        / "geodesic"
        / "constants.rs"
    )
    if not geod_path.is_file():
        if require_file:
            raise SystemExit(f"Missing Rust geodesic constants file: {geod_path}")
        return False

    src = geod_path.read_text(encoding="utf-8")

    for name, exact_1d in (("A1M1_EXACT", geod.a1m1), ("A2M1_EXACT", geod.a2m1)):
        got_1d = _parse_rust_rational_pairs(_extract_rust_const_body(src, name))
        if got_1d != exact_1d:
            raise SystemExit(f"Rust geodesic {name} mismatch: {got_1d} != {exact_1d}")

    for name, exact_2d in (
        ("C1_EXACT", geod.c1),
        ("C1P_EXACT", geod.c1p),
        ("C2_EXACT", geod.c2),
        ("A3_EXACT", geod.a3),
    ):
        rows_raw = _split_top_level_slices(_extract_rust_const_body(src, name))
        if len(rows_raw) != len(exact_2d):
            raise SystemExit(
                f"Rust geodesic {name} row count mismatch: {len(rows_raw)} != {len(exact_2d)}"
            )
        got_2d = tuple(_parse_rust_rational_pairs(r) for r in rows_raw)
        if got_2d != exact_2d:
            raise SystemExit(f"Rust geodesic {name} mismatch: {got_2d} != {exact_2d}")

    for name, exact_3d in (("C3_EXACT", geod.c3), ("C4_EXACT", geod.c4)):
        outer_raw = _split_top_level_slices(_extract_rust_const_body(src, name))
        if len(outer_raw) != len(exact_3d):
            raise SystemExit(
                f"Rust geodesic {name} outer count mismatch: {len(outer_raw)} != {len(exact_3d)}"
            )
        got_3d = tuple(
            tuple(_parse_rust_rational_pairs(inner) for inner in _split_top_level_slices(outer))
            for outer in outer_raw
        )
        if got_3d != exact_3d:
            raise SystemExit(f"Rust geodesic {name} mismatch: {got_3d} != {exact_3d}")

    return True


def _check_rust_constants(
    rq_poly: tuple[Fraction, ...],
    tables: dict[str, tuple[tuple[Fraction, ...], ...]],
) -> None:
    """Verify `rust/crates/dromic-core/src/constants.rs` rational tables match symbolically."""
    rust_path = (
        Path(__file__).resolve().parent.parent
        / "rust"
        / "crates"
        / "dromic-core"
        / "src"
        / "constants.rs"
    )
    if not rust_path.is_file():
        raise SystemExit(f"Missing Rust constants file: {rust_path}")
    src = rust_path.read_text(encoding="utf-8")

    rq_m = re.search(
        r"pub const RQ_POLY_EXACT:\s*\[\(i64,\s*i64\);\s*7\]\s*=\s*\[(.*?)\];",
        src,
        re.DOTALL,
    )
    if rq_m is None:
        raise SystemExit("Could not locate RQ_POLY_EXACT in Rust constants.rs")
    rust_rq = _parse_rust_rational_pairs(rq_m.group(1))
    if rust_rq != rq_poly:
        raise SystemExit(f"Rust RQ_POLY_EXACT mismatch: {rust_rq} != {rq_poly}")

    for name, exact_tbl in tables.items():
        tbl_m = re.search(
            rf"pub const {name}_EXACT:\s*\[&\[\(i64,\s*i64\)\];\s*6\]\s*=\s*\[(.*?)\];",
            src,
            re.DOTALL,
        )
        if tbl_m is None:
            raise SystemExit(f"Could not locate {name}_EXACT in Rust constants.rs")
        rows_raw = re.findall(r"&\[(.*?)\]", tbl_m.group(1), re.DOTALL)
        if len(rows_raw) != len(exact_tbl):
            raise SystemExit(
                f"Rust {name}_EXACT row count mismatch: {len(rows_raw)} != {len(exact_tbl)}"
            )
        rust_tbl = tuple(_parse_rust_rational_pairs(r) for r in rows_raw)
        if rust_tbl != exact_tbl:
            raise SystemExit(f"Rust {name}_EXACT mismatch: {rust_tbl} != {exact_tbl}")


def _parse_python_fraction_table(src: str, name: str) -> tuple[tuple[Fraction, ...], ...]:
    """Parse a `tuple[tuple[Fraction, ...], ...]` constant from Python source via stdlib `ast`."""
    tree = ast.parse(src)
    value_node: ast.expr | None = None
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == name and node.value is not None:
                value_node = node.value
                break
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == name:
                    value_node = node.value
                    break
            if value_node is not None:
                break
    if not isinstance(value_node, ast.Tuple):
        raise SystemExit(f"Could not locate tuple constant {name} in Python source")

    def _eval_int(expr: ast.expr) -> int:
        if isinstance(expr, ast.Constant) and isinstance(expr.value, int):
            return expr.value
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
            return -_eval_int(expr.operand)
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.UAdd):
            return _eval_int(expr.operand)
        raise SystemExit(f"Unsupported integer AST in {name}: {ast.dump(expr)}")

    rows: list[tuple[Fraction, ...]] = []
    for row_node in value_node.elts:
        if not isinstance(row_node, ast.Tuple):
            raise SystemExit(f"Expected tuple row in {name}")
        row: list[Fraction] = []
        for elem in row_node.elts:
            if (
                isinstance(elem, ast.Call)
                and isinstance(elem.func, ast.Name)
                and elem.func.id == "Fraction"
                and 1 <= len(elem.args) <= 2
            ):
                num = _eval_int(elem.args[0])
                den = _eval_int(elem.args[1]) if len(elem.args) == 2 else 1
                row.append(Fraction(num, den))
            else:
                raise SystemExit(f"Expected Fraction(...) in {name}, got {ast.dump(elem)}")
        rows.append(tuple(row))
    return tuple(rows)


def _check_py_rhumb_area_constants(
    r_area: tuple[tuple[Fraction, ...], ...], *, require_file: bool = False
) -> bool:
    """Verify `src/dromic/_rhumb_area.py` Karney (2024b) `RHUMB_AREA_R_EXACT` table."""
    py_path = Path(__file__).resolve().parent.parent / "src" / "dromic" / "_rhumb_area.py"
    if not py_path.is_file():
        if require_file:
            raise SystemExit(f"Missing Python rhumb area file: {py_path}")
        return False
    src = py_path.read_text(encoding="utf-8")
    got = _parse_python_fraction_table(src, "RHUMB_AREA_R_EXACT")
    if got != r_area:
        raise SystemExit(f"Python RHUMB_AREA_R_EXACT mismatch: {got} != {r_area}")
    return True


def _check_rust_rhumb_area_constants(
    r_area: tuple[tuple[Fraction, ...], ...], *, require_file: bool = False
) -> bool:
    """Verify `rust/crates/dromic-core/src/rhumb/polygon.rs` Karney (2024b) `RHUMB_AREA_R_EXACT`."""
    rust_path = (
        Path(__file__).resolve().parent.parent
        / "rust"
        / "crates"
        / "dromic-core"
        / "src"
        / "rhumb"
        / "polygon.rs"
    )
    if not rust_path.is_file():
        if require_file:
            raise SystemExit(f"Missing Rust rhumb area file: {rust_path}")
        return False
    src = rust_path.read_text(encoding="utf-8")
    rows_raw = _split_top_level_slices(_extract_rust_const_body(src, "RHUMB_AREA_R_EXACT"))
    if len(rows_raw) != len(r_area):
        raise SystemExit(
            f"Rust RHUMB_AREA_R_EXACT row count mismatch: {len(rows_raw)} != {len(r_area)}"
        )
    got = tuple(_parse_rust_rational_pairs(r) for r in rows_raw)
    if got != r_area:
        raise SystemExit(f"Rust RHUMB_AREA_R_EXACT mismatch: {got} != {r_area}")
    return True


def _load_constants_module() -> ModuleType:
    """Load `src/dromic/_constants.py` directly using stdlib only (no `numpy` required)."""
    const_path = Path(__file__).resolve().parents[1] / "src" / "dromic" / "_constants.py"
    spec = importlib.util.spec_from_file_location("_dromic_constants", const_path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Unable to load constants module from {const_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Derive/verify WGS84 O(n^6) rhumb and Karney (2013) geodesic tables."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Verify dromic._constants, rust/crates/dromic-core/src/constants.rs, and "
            "rust/crates/dromic-core/src/geodesic/constants.rs rational tables match exactly."
        ),
    )
    args = parser.parse_args()

    rq_poly, tables = derive_all_tables()
    r_area = derive_rhumb_area_table(tables["C_PHI_CHI"])
    geod_tables = derive_geodesic_tables()

    if args.check:
        _constants = _load_constants_module()

        if rq_poly != _constants.RQ_POLY_EXACT:
            raise SystemExit(f"RQ_POLY_EXACT mismatch: {rq_poly} != {_constants.RQ_POLY_EXACT}")
        for name, exact_tbl in tables.items():
            const_exact = getattr(_constants, f"{name}_EXACT")
            if exact_tbl != const_exact:
                raise SystemExit(f"{name}_EXACT mismatch")
            const_f64 = getattr(_constants, name)
            expected_f64 = eval_table_float64(exact_tbl, _constants.WGS84_N)
            for k, (got, exp) in enumerate(zip(const_f64, expected_f64, strict=True), start=1):
                if not (abs(got - exp) <= 1e-30 + 4e-16 * abs(exp)):
                    raise SystemExit(f"{name}[{k}] float64 mismatch: {got!r} != {exp!r}")
        _check_rust_constants(rq_poly, tables)
        _check_rust_geodesic_constants(geod_tables, require_file=True)
        py_ra_ok = _check_py_rhumb_area_constants(r_area, require_file=True)
        rs_ra_ok = _check_rust_rhumb_area_constants(r_area, require_file=True)
        ra_targets = [lbl for lbl, ok in (("Python", py_ra_ok), ("Rust", rs_ra_ok)) if ok]
        ra_note = (
            f"Karney (2024b) RHUMB_AREA_R_EXACT verified ({' + '.join(ra_targets)})"
            if ra_targets
            else "Karney (2024b) RHUMB_AREA_R_EXACT derived"
        )
        print(
            "OK: All 6 auxiliary latitude O(n^6) tables, R_q, all 8 Karney (2013) "
            f"geodesic tables (Python + Rust), and {ra_note}."
        )
        return

    print("R_q / (a/(1+n)) =", " + ".join(f"({c})*n^{p}" for p, c in enumerate(rq_poly) if c != 0))
    for name, tbl in tables.items():
        print(f"\n=== {name} ===")
        for k, row in enumerate(tbl, start=1):
            terms = "  ".join(f"({c})*n^{k + idx}" for idx, c in enumerate(row))
            print(f"  k={k}: {terms}")

    print("\n=== Karney (2024b) Rhumb Area R_l(n) (p = ln(sec chi) + sum R_l cos(2l chi)) ===")
    for ell, row in enumerate(r_area, start=1):
        terms = "  ".join(f"({c})*n^{ell + idx}" for idx, c in enumerate(row))
        print(f"  l={ell}: {terms}")
    wgs84_n = (1.0 / 298.257223563) / (2.0 - 1.0 / 298.257223563)
    wgs84_r_f64 = eval_table_float64(r_area, wgs84_n)
    print("  WGS84 float64:", repr(wgs84_r_f64))

    print("\n=== Karney (2013) Geodesic Order-6 Tables ===")
    print("A1m1_num (eps^2, eps^4, eps^6):", geod_tables.a1m1)
    print("A2m1_num (eps^2, eps^4, eps^6):", geod_tables.a2m1)
    for gname, gtbl in (("C1", geod_tables.c1), ("C1p", geod_tables.c1p), ("C2", geod_tables.c2)):
        print(f"\n--- {gname} ---")
        for k, row in enumerate(gtbl, start=1):
            terms = "  ".join(f"({c})*eps^{k + 2 * idx}" for idx, c in enumerate(row))
            print(f"  l={k}: {terms}")
    print("\n--- A3 ---")
    for q, row in enumerate(geod_tables.a3):
        terms = "  ".join(f"({c})*n^{p}" for p, c in enumerate(row) if c != 0)
        print(f"  eps^{q}: {terms}")
    for gname, g3tbl, start_l in (("C3", geod_tables.c3, 1), ("C4", geod_tables.c4, 0)):
        print(f"\n--- {gname} ---")
        for idx_l, rows_q in enumerate(g3tbl):
            k = start_l + idx_l
            for idx_q, row_n in enumerate(rows_q):
                q = k + idx_q
                terms = "  ".join(f"({c})*n^{p}" for p, c in enumerate(row_n) if c != 0)
                print(f"  l={k}, eps^{q}: {terms}")


if __name__ == "__main__":
    main()
