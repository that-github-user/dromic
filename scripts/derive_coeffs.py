"""Exact symbolic derivation and verification of O(n^6) auxiliary latitude series.

Pure Python standard library (`fractions.Fraction`) implementation following:
- C. F. F. Karney, "On auxiliary latitudes," Survey Review 56(395), 165-180 (2024),
  Appendix A (arXiv:2212.05818).
- GeographicLib v2.4 `src/AuxLatitude.cpp` (MIT License, Copyright (c) 2008-2024
  Charles Karney).

Usage:
    python scripts/derive_coeffs.py          # print exact rational tables
    python scripts/derive_coeffs.py --check  # verify dromic._constants matches exactly
"""

from __future__ import annotations

import argparse
import importlib.util
import re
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
    parser = argparse.ArgumentParser(description="Derive/verify WGS84 O(n^6) auxlat tables.")
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Verify dromic._constants and rust/crates/dromic-core/src/constants.rs "
            "rational tables and float64 values match exactly."
        ),
    )
    args = parser.parse_args()

    rq_poly, tables = derive_all_tables()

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
        print(
            "OK: All 6 auxiliary latitude O(n^6) rational tables and R_q verified (Python + Rust)."
        )
        return

    print("R_q / (a/(1+n)) =", " + ".join(f"({c})*n^{p}" for p, c in enumerate(rq_poly) if c != 0))
    for name, tbl in tables.items():
        print(f"\n=== {name} ===")
        for k, row in enumerate(tbl, start=1):
            terms = "  ".join(f"({c})*n^{k + idx}" for idx, c in enumerate(row))
            print(f"  k={k}: {terms}")


if __name__ == "__main__":
    main()
