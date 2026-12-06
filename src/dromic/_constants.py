"""WGS84 ellipsoid constants and 6th-order auxiliary latitude series tables.

Upstream provenance and license:
- Ported from GeographicLib v2.4 `src/AuxLatitude.cpp` (MIT License,
  Copyright (c) 2008-2024 Charles Karney).
- Formulas and rational tables published in C. F. F. Karney, "On auxiliary
  latitudes," Survey Review 56(395), 165-180 (2024), Appendix A (arXiv:2212.05818).
- Independently verified symbolically by `scripts/derive_coeffs.py`.

Each table `C_<OUT>_<IN>` holds the 6 float64 Fourier coefficients for:
    eta_out - eta_in = sum_{k=1..6} C[k-1] * sin(2 * k * eta_in)
evaluated once at import time from the exact rational polynomials in the
WGS84 third flattening n = f / (2 - f).
"""

from __future__ import annotations

import math
from fractions import Fraction

# WGS84 defining parameters
WGS84_A: float = 6378137.0
WGS84_INV_F: float = 298.257223563
WGS84_F: float = 1.0 / WGS84_INV_F
WGS84_B: float = WGS84_A * (1.0 - WGS84_F)
WGS84_E2: float = WGS84_F * (2.0 - WGS84_F)
WGS84_E: float = math.sqrt(WGS84_E2)
WGS84_N: float = WGS84_F / (2.0 - WGS84_F)

# Exact rational coefficients of R_q / (a / (1 + n)) up to O(n^6)
# Karney (2024a) Eq. (24) / Bessel (1825)
RQ_POLY_EXACT: tuple[Fraction, ...] = (
    Fraction(1),
    Fraction(0),
    Fraction(1, 4),
    Fraction(0),
    Fraction(1, 64),
    Fraction(0),
    Fraction(1, 256),
)

# Rectifying radius R_q = QuarterMeridian / (pi / 2) in meters (exact to float64; n^8 term ~ 1e-25)
WGS84_RQ: float = (WGS84_A / (1.0 + WGS84_N)) * (
    1.0
    + WGS84_N**2 * (1.0 / 4.0)
    + WGS84_N**4 * (1.0 / 64.0)
    + WGS84_N**6 * (1.0 / 256.0)
    + WGS84_N**8 * (25.0 / 16384.0)
)

# Geodetic -> Conformal: chi - phi = sum_{k=1..6} C_CHI_PHI[k-1] * sin(2*k*phi)
# GeographicLib v2.4 src/AuxLatitude.cpp; Karney (2024a) Appendix A
C_CHI_PHI_EXACT: tuple[tuple[Fraction, ...], ...] = (
    (
        Fraction(-2),
        Fraction(2, 3),
        Fraction(4, 3),
        Fraction(-82, 45),
        Fraction(32, 45),
        Fraction(4642, 4725),
    ),
    (
        Fraction(5, 3),
        Fraction(-16, 15),
        Fraction(-13, 9),
        Fraction(904, 315),
        Fraction(-1522, 945),
    ),
    (
        Fraction(-26, 15),
        Fraction(34, 21),
        Fraction(8, 5),
        Fraction(-12686, 2835),
    ),
    (
        Fraction(1237, 630),
        Fraction(-12, 5),
        Fraction(-24832, 14175),
    ),
    (
        Fraction(-734, 315),
        Fraction(109598, 31185),
    ),
    (Fraction(444337, 155925),),
)

# Conformal -> Geodetic: phi - chi = sum_{k=1..6} C_PHI_CHI[k-1] * sin(2*k*chi)
C_PHI_CHI_EXACT: tuple[tuple[Fraction, ...], ...] = (
    (
        Fraction(2),
        Fraction(-2, 3),
        Fraction(-2),
        Fraction(116, 45),
        Fraction(26, 45),
        Fraction(-2854, 675),
    ),
    (
        Fraction(7, 3),
        Fraction(-8, 5),
        Fraction(-227, 45),
        Fraction(2704, 315),
        Fraction(2323, 945),
    ),
    (
        Fraction(56, 15),
        Fraction(-136, 35),
        Fraction(-1262, 105),
        Fraction(73814, 2835),
    ),
    (
        Fraction(4279, 630),
        Fraction(-332, 35),
        Fraction(-399572, 14175),
    ),
    (
        Fraction(4174, 315),
        Fraction(-144838, 6237),
    ),
    (Fraction(601676, 22275),),
)

# Geodetic -> Rectifying: mu - phi = sum_{k=1..6} C_MU_PHI[k-1] * sin(2*k*phi)
C_MU_PHI_EXACT: tuple[tuple[Fraction, ...], ...] = (
    (Fraction(-3, 2), Fraction(0), Fraction(9, 16), Fraction(0), Fraction(-3, 32), Fraction(0)),
    (Fraction(15, 16), Fraction(0), Fraction(-15, 32), Fraction(0), Fraction(135, 2048)),
    (Fraction(-35, 48), Fraction(0), Fraction(105, 256), Fraction(0)),
    (Fraction(315, 512), Fraction(0), Fraction(-189, 512)),
    (Fraction(-693, 1280), Fraction(0)),
    (Fraction(1001, 2048),),
)

# Rectifying -> Geodetic: phi - mu = sum_{k=1..6} C_PHI_MU[k-1] * sin(2*k*mu)
C_PHI_MU_EXACT: tuple[tuple[Fraction, ...], ...] = (
    (Fraction(3, 2), Fraction(0), Fraction(-27, 32), Fraction(0), Fraction(269, 512), Fraction(0)),
    (Fraction(21, 16), Fraction(0), Fraction(-55, 32), Fraction(0), Fraction(6759, 4096)),
    (Fraction(151, 96), Fraction(0), Fraction(-417, 128), Fraction(0)),
    (Fraction(1097, 512), Fraction(0), Fraction(-15543, 2560)),
    (Fraction(8011, 2560), Fraction(0)),
    (Fraction(293393, 61440),),
)

# Conformal -> Rectifying (Krueger alpha): mu - chi = sum_{k=1..6} C_MU_CHI[k-1] * sin(2*k*chi)
C_MU_CHI_EXACT: tuple[tuple[Fraction, ...], ...] = (
    (
        Fraction(1, 2),
        Fraction(-2, 3),
        Fraction(5, 16),
        Fraction(41, 180),
        Fraction(-127, 288),
        Fraction(7891, 37800),
    ),
    (
        Fraction(13, 48),
        Fraction(-3, 5),
        Fraction(557, 1440),
        Fraction(281, 630),
        Fraction(-1983433, 1935360),
    ),
    (
        Fraction(61, 240),
        Fraction(-103, 140),
        Fraction(15061, 26880),
        Fraction(167603, 181440),
    ),
    (
        Fraction(49561, 161280),
        Fraction(-179, 168),
        Fraction(6601661, 7257600),
    ),
    (
        Fraction(34729, 80640),
        Fraction(-3418889, 1995840),
    ),
    (Fraction(212378941, 319334400),),
)

# Rectifying -> Conformal (Krueger -beta): chi - mu = sum_{k=1..6} C_CHI_MU[k-1] * sin(2*k*mu)
C_CHI_MU_EXACT: tuple[tuple[Fraction, ...], ...] = (
    (
        Fraction(-1, 2),
        Fraction(2, 3),
        Fraction(-37, 96),
        Fraction(1, 360),
        Fraction(81, 512),
        Fraction(-96199, 604800),
    ),
    (
        Fraction(-1, 48),
        Fraction(-1, 15),
        Fraction(437, 1440),
        Fraction(-46, 105),
        Fraction(1118711, 3870720),
    ),
    (
        Fraction(-17, 480),
        Fraction(37, 840),
        Fraction(209, 4480),
        Fraction(-5569, 90720),
    ),
    (
        Fraction(-4397, 161280),
        Fraction(11, 504),
        Fraction(830251, 7257600),
    ),
    (
        Fraction(-4583, 161280),
        Fraction(108847, 3991680),
    ),
    (Fraction(-20648693, 638668800),),
)


def _eval_horner_n(table: tuple[tuple[Fraction, ...], ...], n: float) -> tuple[float, ...]:
    """Evaluate exact rational triangle at WGS84 third flattening n via Horner's rule."""
    result: list[float] = []
    for k_idx, row in enumerate(table, start=1):
        acc = 0.0
        for frac in reversed(row):
            acc = acc * n + float(frac)
        acc *= n**k_idx
        result.append(acc)
    return tuple(result)


C_CHI_PHI: tuple[float, ...] = _eval_horner_n(C_CHI_PHI_EXACT, WGS84_N)
C_PHI_CHI: tuple[float, ...] = _eval_horner_n(C_PHI_CHI_EXACT, WGS84_N)
C_MU_PHI: tuple[float, ...] = _eval_horner_n(C_MU_PHI_EXACT, WGS84_N)
C_PHI_MU: tuple[float, ...] = _eval_horner_n(C_PHI_MU_EXACT, WGS84_N)
C_MU_CHI: tuple[float, ...] = _eval_horner_n(C_MU_CHI_EXACT, WGS84_N)
C_CHI_MU: tuple[float, ...] = _eval_horner_n(C_CHI_MU_EXACT, WGS84_N)
