"""Reproducible high-precision Remez minimax derivation for `dromic-core::simd::math`.

Pure Python standard library (`decimal.Decimal` at 80-digit working precision)
implementation that derives:
- Compensated 2-word mathematical constants (`DEG2RAD_HI/LO`, `RAD2DEG_HI/LO`,
  `PI_2_HI/LO`, `PI_2_CW0..3`, `PI_4_HI/LO`, `FRAC_2_PI`, `LN2_HI/LO`, `FRAC_PI_4`, `TAN_PI_8`).
- Exact Remez minimax polynomial coefficients for the bounded-domain SIMD kernels:
  - `SIN_COEFFS` (`r + r^3 * P(r^2)` on `[0, pi/4]`, degree 15 odd)
  - `COS_COEFFS` (`1 - r^2/2 + r^4 * P(r^2)` on `[0, pi/4]`, degree 14 even)
  - `LN_COEFFS` (`2*z + z^3 * P(z^2)` on `|z| <= 3 - 2*sqrt(2)`, degree 17 odd)
  - `ASINH_SMALL_COEFFS` (`u + u^3 * P(u^2)` on `|u| <= 0.125`, degree 13 odd)
  - `ATAN_DEG_COEFFS` (`(180/pi)*u + u^3 * P(u^2)` on `|u| <= sqrt(2) - 1`, degree 25 odd)
  - `ATAN_RAD_COEFFS` (`u + u^3 * P(u^2)` on `|u| <= sqrt(2) - 1`, degree 25 odd)
  - `ASIN_COEFFS` (`x + x^3 * P(x^2)` on `|x| <= sin(pi/8)`, degree 21 odd)
  - `CBRT_EVEN_COEFFS` and `CBRT_ODD_COEFFS` (`((1 + s) / (1 - s))^(1/3) = P(s^2) + s * Q(s^2)` on
    `|s| <= 3 - 2*sqrt(2)`)
- The 16 Chebyshev points `cos((2j - 1) pi / 32)` and the weights `(-1)^j sin((2j - 1) pi / 32)`
  of the geodesic-loxodrome crossing sums (`CHEB16_NODES`, `CHEB16_WEIGHTS`).

With `--check` it also confirms the error bound of the short tables `CBRT_ROUGH_EVEN_COEFFS` and
`CBRT_ROUGH_ODD_COEFFS`, which give starting places and have no other purpose.

Usage:
    python scripts/derive_simd_coeffs.py          # print derived Rust constants
    python scripts/derive_simd_coeffs.py --check  # verify simd/math.rs bit-for-bit
"""

from __future__ import annotations

import argparse
import decimal
import math
import re
import struct
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

WORK_PREC = 80
RUST_MATH_PATH = (
    Path(__file__).resolve().parent.parent
    / "rust"
    / "crates"
    / "dromic-core"
    / "src"
    / "simd"
    / "math.rs"
)


def _dec_atan_small(x: Decimal) -> Decimal:
    """Compute atan(x) for |x| <= 0.5 using Taylor series to full Decimal precision."""
    x2 = x * x
    term = x
    total = x
    k = 1
    eps = Decimal(10) ** (-(WORK_PREC - 4))
    while True:
        term = -term * x2
        delta = term / (2 * k + 1)
        total += delta
        if abs(delta) < eps:
            break
        k += 1
    return total


def _dec_pi() -> Decimal:
    """Compute pi via Machin's formula: pi = 16*atan(1/5) - 4*atan(1/239)."""
    return Decimal(16) * _dec_atan_small(Decimal(1) / Decimal(5)) - Decimal(4) * _dec_atan_small(
        Decimal(1) / Decimal(239)
    )


def _dec_ln2() -> Decimal:
    """Compute ln(2) = 2 * atanh(1/3) via Taylor series."""
    z = Decimal(1) / Decimal(3)
    z2 = z * z
    term = z
    total = z
    k = 1
    eps = Decimal(10) ** (-(WORK_PREC - 4))
    while True:
        term *= z2
        delta = term / (2 * k + 1)
        total += delta
        if abs(delta) < eps:
            break
        k += 1
    return Decimal(2) * total


def _dec_cos(x: Decimal) -> Decimal:
    """Compute cos(x) for |x| <= pi via Taylor series."""
    x2 = x * x
    term = Decimal(1)
    total = Decimal(1)
    k = 1
    eps = Decimal(10) ** (-(WORK_PREC - 4))
    while True:
        term = -term * x2 / Decimal((2 * k - 1) * (2 * k))
        total += term
        if abs(term) < eps:
            break
        k += 1
    return total


def _dec_g_sin(w: Decimal) -> Decimal:
    """Compute (sin(sqrt(w)) - sqrt(w)) / w^(3/2) = sum_{k>=1} (-1)^k w^(k-1) / (2k+1)!."""
    term = Decimal(-1) / Decimal(6)
    total = term
    k = 2
    eps = Decimal(10) ** (-(WORK_PREC - 4))
    while True:
        term = -term * w / Decimal((2 * k) * (2 * k + 1))
        total += term
        if abs(term) < eps:
            break
        k += 1
    return total


def _dec_g_cos(w: Decimal) -> Decimal:
    """Compute (cos(sqrt(w)) - 1 + w/2) / w^2 = sum_{k>=2} (-1)^k w^(k-2) / (2k)!."""
    term = Decimal(1) / Decimal(24)
    total = term
    k = 3
    eps = Decimal(10) ** (-(WORK_PREC - 4))
    while True:
        term = -term * w / Decimal((2 * k - 1) * (2 * k))
        total += term
        if abs(term) < eps:
            break
        k += 1
    return total


def _dec_g_ln(w: Decimal) -> Decimal:
    """Compute (ln((1+z)/(1-z)) - 2z) / z^3 where w = z^2: 2 * sum_{k>=1} w^(k-1)/(2k+1)."""
    w_pow = Decimal(1)
    total = Decimal(2) / Decimal(3)
    k = 2
    eps = Decimal(10) ** (-(WORK_PREC - 4))
    while True:
        w_pow *= w
        delta = (Decimal(2) * w_pow) / Decimal(2 * k + 1)
        total += delta
        if abs(delta) < eps:
            break
        k += 1
    return total


def _dec_g_asinh(w: Decimal) -> Decimal:
    """Compute (asinh(sqrt(w)) - sqrt(w)) / w^(3/2) for w in [0, 1/64]."""
    # c_k = (-1)^k * (2k-1)!! / ((2k)!! * (2k+1))
    # For k=1: -1/6; recurrence for ratio a_k / a_{k-1} = -(2k-1)/(2k), term = a_k * w^(k-1)/(2k+1)
    a = Decimal(-1) / Decimal(2)
    w_pow = Decimal(1)
    total = a / Decimal(3)
    k = 2
    eps = Decimal(10) ** (-(WORK_PREC - 4))
    while True:
        a = -a * Decimal(2 * k - 1) / Decimal(2 * k)
        w_pow *= w
        delta = (a * w_pow) / Decimal(2 * k + 1)
        total += delta
        if abs(delta) < eps:
            break
        k += 1
    return total


def _dec_g_atan_deg(w: Decimal, rad2deg: Decimal) -> Decimal:
    """Compute (180/pi) * (atan(sqrt(w)) - sqrt(w)) / w^(3/2) via alternating series."""
    sign_w = Decimal(-1)
    total = sign_w / Decimal(3)
    k = 2
    eps = Decimal(10) ** (-(WORK_PREC - 4))
    while True:
        sign_w = -sign_w * w
        delta = sign_w / Decimal(2 * k + 1)
        total += delta
        if abs(delta) < eps:
            break
        k += 1
    return rad2deg * total


def _dec_g_asin(w: Decimal) -> Decimal:
    """Compute (asin(sqrt(w)) - sqrt(w)) / w^(3/2) for w in [0, 0.15]."""
    # c_k = (2k-1)!! / ((2k)!! * (2k+1))
    a = Decimal(1) / Decimal(2)
    total = a / Decimal(3)
    k = 2
    eps = Decimal(10) ** (-(WORK_PREC - 4))
    while True:
        a = a * w * Decimal(2 * k - 1) / Decimal(2 * k)
        delta = a / Decimal(2 * k + 1)
        total += delta
        if abs(delta) < eps:
            break
        k += 1
    return total


def _dec_cbrt_part(q: Decimal, odd: bool) -> Decimal:
    """Even part `(E - 1) / q` or odd part `O` of `((1+s)/(1-s))^(1/3) = E(q) + s * O(q)`.

    Here `q = s^2`. The differential equation
    `f' (1 - s^2) = (2/3) f` gives the coefficients
    `(k+1) c[k+1] = (2/3) c[k] + (k-1) c[k-1]`.
    """
    c_prev, c_cur = Decimal(1), Decimal(2) / Decimal(3)
    total = c_cur if odd else Decimal(0)
    q_pow = Decimal(1)
    k = 1
    eps = Decimal(10) ** (-(WORK_PREC - 4))
    while True:
        c_next = (Decimal(2) / Decimal(3) * c_cur + Decimal(k - 1) * c_prev) / Decimal(k + 1)
        c_prev, c_cur = c_cur, c_next
        k += 1
        if (k % 2 == 1) != odd:
            continue
        if odd:
            q_pow *= q
        delta = c_cur * q_pow
        total += delta
        if abs(delta) < eps:
            break
        if not odd:
            q_pow *= q
    return total


def _dec_chebyshev16(pi: Decimal) -> tuple[list[Decimal], list[Decimal]]:
    """Chebyshev points `cos((2j-1) pi/32)`, ascending, and weights `(-1)^j sin((2j-1) pi/32)`."""
    nodes: list[Decimal] = []
    weights: list[Decimal] = []
    for j in range(16, 0, -1):
        theta = Decimal(2 * j - 1) * pi / Decimal(32)
        nodes.append(_dec_cos(theta))
        weights.append(Decimal(-1) ** j * _dec_cos(theta - pi / Decimal(2)))
    return nodes, weights


def _eval_poly(coeffs: list[Decimal], x: Decimal) -> Decimal:
    acc = Decimal(0)
    for c in reversed(coeffs):
        acc = acc * x + c
    return acc


def _solve_linear(mat: list[list[Decimal]], rhs: list[Decimal]) -> list[Decimal]:
    """Solve dense linear system via Gaussian elimination with partial pivoting."""
    n = len(rhs)
    a = [[*row, rhs[i]] for i, row in enumerate(mat)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        a[col], a[pivot] = a[pivot], a[col]
        piv_val = a[col][col]
        for j in range(col, n + 1):
            a[col][j] /= piv_val
        for row in range(n):
            if row == col:
                continue
            factor = a[row][col]
            if factor != 0:
                for j in range(col, n + 1):
                    a[row][j] -= factor * a[col][j]
    return [a[i][n] for i in range(n)]


def _remez_exchange(
    fn: Callable[[Decimal], Decimal],
    lo: Decimal,
    hi: Decimal,
    degree: int,
    pi: Decimal,
    iterations: int = 8,
    relative: bool = False,
) -> tuple[list[Decimal], Decimal]:
    """Compute degree-`degree` minimax polynomial on `[lo, hi]` via Remez exchange.

    The largest absolute error is minimal, or the largest relative error if `relative`.
    """
    n_nodes = degree + 2
    half = (hi - lo) / Decimal(2)
    mid = (hi + lo) / Decimal(2)

    # Initial Chebyshev extrema nodes on [lo, hi] (ascending)
    nodes = [mid - half * _dec_cos(pi * Decimal(k) / Decimal(n_nodes - 1)) for k in range(n_nodes)]
    nodes[0] = lo
    nodes[-1] = hi

    coeffs: list[Decimal] = [Decimal(0)] * (degree + 1)
    max_err = Decimal(0)

    for _ in range(iterations):
        # Solve P(x_i) + (-1)^i * E = fn(x_i) for i = 0..degree+1
        mat: list[list[Decimal]] = []
        rhs: list[Decimal] = []
        for i, x in enumerate(nodes):
            row: list[Decimal] = []
            xp = Decimal(1)
            for _ in range(degree + 1):
                row.append(xp)
                xp *= x
            value = fn(x)
            scale = value if relative else Decimal(1)
            row.append(scale if i % 2 == 0 else -scale)
            mat.append(row)
            rhs.append(value)
        sol = _solve_linear(mat, rhs)
        coeffs = sol[: degree + 1]
        ref_e = abs(sol[degree + 1])

        # Locate roots of residual r(x) = P(x) - fn(x) between adjacent nodes, then refine extrema
        # Use golden-section search in each sub-interval bounded by sign-change brackets
        def err_fn(x: Decimal, poly: list[Decimal] = coeffs) -> Decimal:
            value = fn(x)
            error = _eval_poly(poly, x) - value
            return error / value if relative else error

        # Find bracket midpoints (approximate zeros of err_fn) via bisection
        zeros: list[Decimal] = [lo]
        for i in range(n_nodes - 1):
            a_pt = nodes[i]
            b_pt = nodes[i + 1]
            fa = err_fn(a_pt)
            for _ in range(60):
                m_pt = (a_pt + b_pt) / Decimal(2)
                fm = err_fn(m_pt)
                if (fa > 0 and fm > 0) or (fa < 0 and fm < 0):
                    a_pt = m_pt
                    fa = fm
                else:
                    b_pt = m_pt
            zeros.append((a_pt + b_pt) / Decimal(2))
        zeros.append(hi)

        # Maximize |err_fn(x)| inside each [zeros[i], zeros[i+1]] using golden-section search
        phi_inv = (Decimal(5).sqrt() - Decimal(1)) / Decimal(2)
        new_nodes: list[Decimal] = []
        max_err = Decimal(0)
        for i in range(n_nodes):
            if i == 0:
                x_best = lo
                e_best = abs(err_fn(lo))
            elif i == n_nodes - 1:
                x_best = hi
                e_best = abs(err_fn(hi))
            else:
                left = zeros[i]
                right = zeros[i + 1]
                # Coarse scan to avoid missing steep interior extrema, then golden-section
                best_x = nodes[i]
                best_v = abs(err_fn(best_x))
                steps = 16
                step = (right - left) / Decimal(steps)
                for s in range(steps + 1):
                    cand = left + step * Decimal(s)
                    val = abs(err_fn(cand))
                    if val > best_v:
                        best_v = val
                        best_x = cand
                left = max(left, best_x - step)
                right = min(right, best_x + step)
                c_pt = right - phi_inv * (right - left)
                d_pt = left + phi_inv * (right - left)
                fc = abs(err_fn(c_pt))
                fd = abs(err_fn(d_pt))
                for _ in range(90):
                    if fc < fd:
                        left = c_pt
                        c_pt = d_pt
                        fc = fd
                        d_pt = left + phi_inv * (right - left)
                        fd = abs(err_fn(d_pt))
                    else:
                        right = d_pt
                        d_pt = c_pt
                        fd = fc
                        c_pt = right - phi_inv * (right - left)
                        fc = abs(err_fn(c_pt))
                x_best = (left + right) / Decimal(2)
                e_best = abs(err_fn(x_best))
            new_nodes.append(x_best)
            if e_best > max_err:
                max_err = e_best

        nodes = new_nodes
        if ref_e > 0 and (max_err - ref_e) / ref_e < Decimal("1e-25"):
            break

    return coeffs, max_err


def _f64_bits(x: float) -> int:
    return int(struct.unpack(">Q", struct.pack(">d", x))[0])


def _f64_from_bits(bits: int) -> float:
    return float(struct.unpack(">d", struct.pack(">Q", bits))[0])


def _dec_to_f64(x: Decimal) -> float:
    """Round an exact Decimal to nearest IEEE 754 float64."""
    return float(x)


def _split_hi_lo(exact: Decimal, mask_low_bits: int = 0) -> tuple[float, float]:
    """Split high-precision Decimal into exact hi + lo float64 pair."""
    hi = _dec_to_f64(exact)
    if mask_low_bits > 0:
        mask = (~((1 << mask_low_bits) - 1)) & ((1 << 64) - 1)
        hi = _f64_from_bits(_f64_bits(hi) & mask)
    lo = _dec_to_f64(exact - Decimal.from_float(hi))
    return hi, lo


def derive_all_simd_constants() -> tuple[
    dict[str, float], dict[str, tuple[float, ...]], dict[str, Decimal]
]:
    """Derive all scalar constants and Remez polynomial tables for `simd/math.rs`."""
    with decimal.localcontext() as ctx:
        ctx.prec = WORK_PREC
        pi = _dec_pi()
        ln2 = _dec_ln2()
        deg2rad = pi / Decimal(180)
        rad2deg = Decimal(180) / pi
        pi_2 = pi / Decimal(2)
        pi_4 = pi / Decimal(4)
        sqrt2 = Decimal(2).sqrt()
        tan_pi_8 = sqrt2 - Decimal(1)

        deg2rad_hi, deg2rad_lo = _split_hi_lo(deg2rad)
        rad2deg_hi, rad2deg_lo = _split_hi_lo(rad2deg)
        pi_2_hi, pi_2_lo = _split_hi_lo(pi_2)
        # 4-word Cody-Waite pi/2: top 3 words have 20 low mantissa bits zeroed so
        # `q * PI_2_CW{0,1,2}` is bit-exact for all integer |q| <= 2^20 (152-bit total).
        pi_2_cw0, rem1 = _split_hi_lo(pi_2, mask_low_bits=20)
        rem1_dec = pi_2 - Decimal.from_float(pi_2_cw0)
        pi_2_cw1, _ = _split_hi_lo(rem1_dec, mask_low_bits=20)
        rem2_dec = rem1_dec - Decimal.from_float(pi_2_cw1)
        pi_2_cw2, pi_2_cw3 = _split_hi_lo(rem2_dec, mask_low_bits=20)
        _ = rem1
        # Zero bottom 4 mantissa bits of PI_4_HI so k * PI_4_HI is exact for |k| <= 4.
        pi_4_hi, pi_4_lo = _split_hi_lo(pi_4, mask_low_bits=4)
        # Zero bottom 11 mantissa bits of LN2_HI so k * LN2_HI is exact for all |k| <= 1024
        ln2_hi, ln2_lo = _split_hi_lo(ln2, mask_low_bits=11)

        scalars: dict[str, float] = {
            "DEG2RAD_HI": deg2rad_hi,
            "DEG2RAD_LO": deg2rad_lo,
            "RAD2DEG_HI": rad2deg_hi,
            "RAD2DEG_LO": rad2deg_lo,
            "PI_2_HI": pi_2_hi,
            "PI_2_LO": pi_2_lo,
            "PI_2_CW0": pi_2_cw0,
            "PI_2_CW1": pi_2_cw1,
            "PI_2_CW2": pi_2_cw2,
            "PI_2_CW3": pi_2_cw3,
            "PI_4_HI": pi_4_hi,
            "PI_4_LO": pi_4_lo,
            "FRAC_2_PI": _dec_to_f64(Decimal(2) / pi),
            "FRAC_PI_4": _dec_to_f64(pi_4),
            "TAN_PI_8": _dec_to_f64(tan_pi_8),
            "LN2_HI": ln2_hi,
            "LN2_LO": ln2_lo,
        }

        sin_c, sin_err = _remez_exchange(_dec_g_sin, Decimal(0), pi_4 * pi_4, degree=6, pi=pi)
        cos_c, cos_err = _remez_exchange(_dec_g_cos, Decimal(0), pi_4 * pi_4, degree=5, pi=pi)
        z_max = Decimal(3) - Decimal(2) * sqrt2
        ln_c, ln_err = _remez_exchange(_dec_g_ln, Decimal(0), z_max * z_max, degree=7, pi=pi)
        asinh_c, asinh_err = _remez_exchange(
            _dec_g_asinh, Decimal(0), Decimal(1) / Decimal(64), degree=5, pi=pi
        )
        atan_c, atan_err = _remez_exchange(
            lambda w: _dec_g_atan_deg(w, rad2deg),
            Decimal(0),
            tan_pi_8 * tan_pi_8,
            degree=11,
            pi=pi,
        )
        atan_rad_c, atan_rad_err = _remez_exchange(
            lambda w: _dec_g_atan_deg(w, Decimal(1)),
            Decimal(0),
            tan_pi_8 * tan_pi_8,
            degree=11,
            pi=pi,
        )

        # sin(pi/8)^2, a little enlarged for rounding errors
        asin_max = (Decimal(2) - sqrt2) / Decimal(4) * (Decimal(1) + Decimal(10) ** -6)
        asin_c, asin_err = _remez_exchange(_dec_g_asin, Decimal(0), asin_max, degree=9, pi=pi)

        cbrt_e, cbrt_e_err = _remez_exchange(
            lambda q: _dec_cbrt_part(q, odd=False), Decimal(0), z_max * z_max, degree=7, pi=pi
        )
        cbrt_o, cbrt_o_err = _remez_exchange(
            lambda q: _dec_cbrt_part(q, odd=True), Decimal(0), z_max * z_max, degree=7, pi=pi
        )
        nodes16, weights16 = _dec_chebyshev16(pi)

        # Low compensation words for the leading cubic Remez coefficients (gives <= 0.51 ULP)
        _, sin_c0_lo = _split_hi_lo(sin_c[0])
        _, atan_c0_lo = _split_hi_lo(atan_c[0])
        _, atan_rad_c0_lo = _split_hi_lo(atan_rad_c[0])
        scalars["SIN_C0_LO"] = sin_c0_lo
        scalars["ATAN_C0_LO"] = atan_c0_lo
        scalars["ATAN_RAD_C0_LO"] = atan_rad_c0_lo

        tables: dict[str, tuple[float, ...]] = {
            "SIN_COEFFS": tuple(_dec_to_f64(c) for c in sin_c),
            "COS_COEFFS": tuple(_dec_to_f64(c) for c in cos_c),
            "LN_COEFFS": tuple(_dec_to_f64(c) for c in ln_c),
            "ASINH_SMALL_COEFFS": tuple(_dec_to_f64(c) for c in asinh_c),
            "ATAN_DEG_COEFFS": tuple(_dec_to_f64(c) for c in atan_c),
            "ATAN_RAD_COEFFS": tuple(_dec_to_f64(c) for c in atan_rad_c),
            "ASIN_COEFFS": tuple(_dec_to_f64(c) for c in asin_c),
            "CBRT_EVEN_COEFFS": tuple(_dec_to_f64(c) for c in cbrt_e),
            "CBRT_ODD_COEFFS": tuple(_dec_to_f64(c) for c in cbrt_o),
            "CHEB16_NODES": tuple(_dec_to_f64(c) for c in nodes16),
            "CHEB16_WEIGHTS": tuple(_dec_to_f64(c) for c in weights16),
        }

        errors: dict[str, Decimal] = {
            "SIN_COEFFS": sin_err * (pi_4**3),
            "COS_COEFFS": cos_err * (pi_4**4),
            "LN_COEFFS": ln_err * (z_max**3),
            "ASINH_SMALL_COEFFS": asinh_err * (Decimal("0.125") ** 2),
            "ATAN_DEG_COEFFS": atan_err * (tan_pi_8**3),
            "ATAN_RAD_COEFFS": atan_rad_err * (tan_pi_8**3),
            "ASIN_COEFFS": asin_err * asin_max,
            "CBRT_EVEN_COEFFS": cbrt_e_err * (z_max**2),
            "CBRT_ODD_COEFFS": cbrt_o_err * z_max,
            "CHEB16_NODES": Decimal(0),
            "CHEB16_WEIGHTS": Decimal(0),
        }

    return scalars, tables, errors


def _rust_f64(expr: str) -> float:
    """The value of a Rust literal, of a quotient of two literals, or of `f64::from_bits(...)`."""
    expr = expr.strip()
    if expr.startswith("f64::from_bits(") and expr.endswith(")"):
        return _f64_from_bits(int(expr[len("f64::from_bits(") : -1], 0))
    above, _, below = expr.replace("_", "").partition("/")
    return float(above) / float(below) if below else float(above)


def _parse_rust_simd_math(
    src: str,
) -> tuple[dict[str, float], dict[str, tuple[float, ...]]]:
    """Parse scalar `const NAME: f64` and array `const NAME: [f64; N]` from `simd/math.rs`."""
    scalars: dict[str, float] = {}
    for m in re.finditer(r"const\s+([A-Z0-9_]+)\s*:\s*f64\s*=\s*([^;]+);", src):
        try:
            scalars[m.group(1)] = _rust_f64(m.group(2))
        except ValueError:
            continue

    tables: dict[str, tuple[float, ...]] = {}
    for m in re.finditer(
        r"const\s+([A-Z0-9_]+)\s*:\s*\[f64;\s*(\d+)\]\s*=\s*\[([^\]]+)\];",
        src,
        flags=re.DOTALL,
    ):
        name = m.group(1)
        expected_len = int(m.group(2))
        body = re.sub(r"//[^\n]*", "", m.group(3))
        try:
            vals = [_rust_f64(tok) for tok in body.split(",") if tok.strip()]
        except ValueError:
            continue
        if len(vals) != expected_len:
            raise SystemExit(f"{name}: declared length {expected_len}, parsed {len(vals)} entries")
        tables[name] = tuple(vals)

    return scalars, tables


def _format_f64_rust(val: float) -> str:
    """Format a Python float64 as an exact Rust float64 literal."""
    s = repr(val)
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


ROUGH_ERROR = Decimal("2e-9")
"""Bound of the relative error of a cube root from the short tables."""


def check_rough_tables(tables: dict[str, tuple[float, ...]]) -> None:
    """Confirm the error bound of `CBRT_ROUGH_{EVEN,ODD}_COEFFS` at 401 places of their domain."""
    names = ("CBRT_ROUGH_EVEN_COEFFS", "CBRT_ROUGH_ODD_COEFFS")
    if missing := [name for name in names if name not in tables]:
        raise SystemExit(f"Missing coefficient table {missing[0]}")
    with decimal.localcontext() as ctx:
        ctx.prec = WORK_PREC
        even, odd = ([Decimal(c) for c in tables[name]] for name in names)
        lo, hi = -((Decimal(2).sqrt() - 1) ** 2), Decimal("0.0295")
        for i in range(401):
            q = lo + (hi - lo) * i / 400
            size = abs(q).sqrt()
            part = _dec_cbrt_part(q, odd=False), _dec_cbrt_part(q, odd=True)
            error = abs(q * (_eval_poly(even, q) - part[0]))
            error += size * abs(_eval_poly(odd, q) - part[1])
            # The smaller root for a real argument. For an imaginary one its absolute value is 1
            root = 1 + q * part[0] - size * part[1] if q > 0 else Decimal(1)
            if error > ROUGH_ERROR * root:
                raise SystemExit(f"{names[0]} and {names[1]}: error {error / root:.2e} at {q:.4f}")


def check_rust_file(path: Path) -> None:
    """Verify every derived scalar constant and Remez table in `simd/math.rs` bit-for-bit."""
    if not path.is_file():
        raise SystemExit(f"Missing target file: {path}")
    # The tests at the end of the file have constants of their own
    src = path.read_text(encoding="utf-8").partition("#[cfg(test)]\nmod tests")[0]
    parsed_scalars, parsed_tables = _parse_rust_simd_math(src)
    expected_scalars, expected_tables, _ = derive_all_simd_constants()

    for name, exp in expected_scalars.items():
        if name not in parsed_scalars:
            raise SystemExit(f"Missing scalar constant {name} in {path}")
        got = parsed_scalars[name]
        if _f64_bits(got) != _f64_bits(exp):
            raise SystemExit(
                f"{name} bit mismatch: got {got!r} (0x{_f64_bits(got):016x}) "
                f"!= expected {exp!r} (0x{_f64_bits(exp):016x})"
            )

    for name, exp_tbl in expected_tables.items():
        if name not in parsed_tables:
            raise SystemExit(f"Missing coefficient table {name} in {path}")
        got_tbl = parsed_tables[name]
        if len(got_tbl) != len(exp_tbl):
            raise SystemExit(
                f"{name} length mismatch: got {len(got_tbl)} != expected {len(exp_tbl)}"
            )
        for idx, (got, exp) in enumerate(zip(got_tbl, exp_tbl, strict=True)):
            if _f64_bits(got) != _f64_bits(exp):
                raise SystemExit(
                    f"{name}[{idx}] bit mismatch: got {got!r} (0x{_f64_bits(got):016x}) "
                    f"!= expected {exp!r} (0x{_f64_bits(exp):016x})"
                )

    check_rough_tables(parsed_tables)
    total_coeffs = len(expected_scalars) + sum(len(t) for t in expected_tables.values())
    print(
        f"OK: All {len(expected_scalars)} compensated constants and {len(expected_tables)} "
        f"Remez minimax tables ({total_coeffs} IEEE 754 float64 values) verified bit-for-bit."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Derive/verify Remez minimax coefficients for dromic-core::simd::math."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify simd/math.rs matches derived constants bit-for-bit.",
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=RUST_MATH_PATH,
        help="Path to Rust simd/math.rs file for --check.",
    )
    args = parser.parse_args()

    if args.check:
        check_rust_file(args.path)
        return

    scalars, tables, errors = derive_all_simd_constants()
    print("// Compensated mathematical constants (generated by scripts/derive_simd_coeffs.py)")
    for name, val in scalars.items():
        print(f"const {name}: f64 = {_format_f64_rust(val)}; // 0x{_f64_bits(val):016x}")

    print("\n// Remez minimax polynomial tables (generated by scripts/derive_simd_coeffs.py)")
    for name, tbl in tables.items():
        err_f = float(errors[name])
        ulp_scale = math.ldexp(err_f, 53)
        print(f"// Max approximation error on domain: {err_f:.3e} ({ulp_scale:.4f} * 2^-53)")
        print(f"const {name}: [f64; {len(tbl)}] = [")
        for val in tbl:
            print(f"    {_format_f64_rust(val)}, // 0x{_f64_bits(val):016x}")
        print("];")


if __name__ == "__main__":
    main()
