"""Numerical test of the statements of Theorem 9, independent of the proof.

The script follows src/Formula.antt and src/Curves.antt line by line, with 40 digits. For random
geodesics, loxodromes, windows, and crossings it evaluates the quotient of the two sums and
compares the result with the arc of the crossing. The checked statements say that with at least 16
samples the difference is below
  4.6e-17 for all f < 1 and windows of length at most R/2,
  2.5e-17 for f <= 1/290 and windows of length at most 9/20,
  5.9e-17 for f <= 1/100 and windows of length at most 9/20,
the last two also for Y = G and small slopes if |f| <= 1/290 or |f| <= 1/100.
Needs mpmath. Takes about eight minutes.
"""

import random

import mpmath as mp

mp.mp.dps = 40
WGS84 = 1 / mp.mpf("298.257223563")
CASES = 150


def curves(e2, a0, sig):
    """lon and iso of Curves.antt at the arc sig."""
    s, c = mp.sin(a0), mp.cos(a0)

    def both(t):
        cos_sq = 1 - (c * mp.sin(t)) ** 2
        speed = mp.sqrt(1 - e2 * cos_sq)
        return mp.mpc(speed * s / cos_sq, speed * c * mp.cos(t) / cos_sq)

    if sig == 0:
        return mp.mpf(0), mp.mpf(0)
    # The integrand changes fast near the northernmost point, so the path is cut there.
    turn, cuts = mp.pi / 2, [mp.mpf(0)]
    for d in (-1, -a0, 0, a0, 1):
        for x in (turn + d, turn - d - mp.pi):
            if min(0, sig) < x < max(0, sig):
                cuts.append(x)
    z = mp.quad(both, [*sorted(set(cuts), reverse=sig < 0), sig])
    return z.real, z.imag


def crossing(e2, a0, T, sig):
    lon, iso = curves(e2, a0, sig)
    return lon - T * iso


def zeta(e2, a0, T):
    """IsZeta of Theory.antt, and the critical arc for T >= tan(a0)."""
    s, c, tn = mp.sin(a0), mp.cos(a0), mp.tan(a0)
    if T >= tn:
        sc = mp.acos(s / (T * c))
        return mp.cbrt(-mp.mpf(3) / 2 * crossing(e2, a0, T, sc)) ** 2, sc

    def integrand(y):
        d = s**2 + (c * mp.cosh(y)) ** 2
        return mp.sqrt(abs(1 - e2 * d)) * s * (1 - T / tn * mp.cosh(y)) / d

    yc = mp.acosh(tn / T)
    if e2 > 0:
        yc = min(yc, mp.acosh(mp.sqrt((1 - e2 * s**2) / (e2 * c**2))))
    return -(mp.cbrt(mp.mpf(3) / 2 * mp.quad(integrand, [0, yc / 2, yc])) ** 2), None


def tau(z, sc, sig, g):
    """The solution of tau^3/3 - z tau = g that increases with the arc."""
    roots = [r for r in mp.polyroots([mp.mpf(1) / 3, 0, -z, -g], maxsteps=500, extraprec=200)]
    real = sorted(r.real for r in roots if abs(r.imag) < mp.mpf(10) ** -15 * (1 + abs(r)))
    if sc is None:
        return min(real, key=lambda r: abs(r))
    return real[-1] if sig > sc else real[0] if sig < -sc else real[len(real) // 2]


def real_arc(a0, u):
    return mp.pi / 2 - 2 * mp.atan(mp.tan(a0 / 2) * mp.sinh(u))


def from_samples(a0, u0, length, J, Y, y_star):
    """The quotient of the two sums for Z = sigma."""
    h, top, bottom = mp.tanh(length / 4), mp.mpf(0), mp.mpf(0)
    for j in range(J):
        chi = (2 * j + 1) * mp.pi / (2 * J)
        sig = real_arc(a0, u0 + 2 * mp.atanh(h * mp.cos(chi)))
        weight = (-1) ** j * mp.sin(chi) / (Y(sig) - y_star)
        top += weight * sig
        bottom += weight
    return top / bottom


def separating(kind, e2, a0, T):
    """The function Y of the arc, tau or G itself."""

    def G(sig):
        return crossing(e2, a0, T, sig)

    if kind == "G":
        return G
    z, sc = zeta(e2, a0, T)
    return lambda sig: tau(z, sc, sig, G(sig))


def flattenings(part, i, rng):
    """The flattenings of one part of the theorem, special ones and random ones in turns."""
    if part == "(a)":
        f = (
            0,
            -rng.uniform(0, 1),
            -(10 ** rng.uniform(0, 1)),
            rng.uniform(0, 1 / 2),
            1 - 10 ** rng.uniform(-2, -1),
        )
    elif part == "(b)":
        f = (0, WGS84, mp.mpf(1) / 290, rng.uniform(0, 1 / 290), -rng.uniform(0, 1 / 290))
    else:
        f = (
            mp.mpf(1) / 100,
            rng.uniform(1 / 290, 1 / 100),
            -mp.mpf(1) / 100,
            -rng.uniform(0, 1 / 100),
        )
    return mp.mpf(f[i % len(f)])


def main():
    parts = (("(a)", "tau", "4.6e-17"), ("(b)", "tau", "2.5e-17"), ("(c)", "tau", "5.9e-17"))
    parts += (("(b)", "G", "2.5e-17"), ("(c)", "G", "5.9e-17"))
    for k, (part, kind, limit) in enumerate(parts):
        rng, worst, steep = random.Random(90 + k), mp.mpf(0), 0
        for i in range(CASES):
            f = flattenings(part, i, rng)
            e2, a0 = f * (2 - f), mp.mpf(rng.uniform(0.01, 1.56))
            quarter = mp.log(mp.cot(a0 / 4))
            u0 = quarter * mp.mpf(rng.uniform(-1.5, 1.5))
            longest = mp.mpf(9) / 20
            if part == "(a)":
                e = mp.sqrt(max(e2, 0))
                longest = mp.sqrt((1 - e) / (1 + e)) / 2
            length = longest * (1 if i % 3 == 0 else mp.mpf(rng.uniform(0.02, 1)))
            u = u0 + length / 2 * mp.mpf(rng.uniform(-1, 1))
            if kind == "tau":
                T = mp.tan(a0) * mp.exp(mp.mpf(rng.uniform(-4, 4)))
            else:  # every second slope is the largest one allowed
                T = 2 / mp.pi * mp.atanh(mp.sin(a0))
                T *= 1 if i % 2 else mp.mpf(rng.uniform(0.001, 1))
            J, star, Y = 16 + (i % 5) * 2, real_arc(a0, u), separating(kind, e2, a0, T)
            error = abs(from_samples(a0, u0, length, J, Y, Y(star)) - star)
            assert error < mp.mpf(limit), (part, kind, f, a0, T, u0, length, J, error)
            worst, steep = max(worst, error), steep + (T >= mp.tan(a0))
        print(f"part {part}, Y = {kind}: {CASES} crossings, {steep} of them with T >= tan(a0)")
        print(f"  largest error {mp.nstr(worst, 3)}, proved bound {limit}", flush=True)


if __name__ == "__main__":
    main()
