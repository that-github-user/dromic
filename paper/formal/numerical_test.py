"""Numerical test of the statement of Theorem 7, independent of the proof.

For random geodesics and loxodromes the script follows the solution tau of the cubic equation
tau^3/3 - zeta tau = H through the strip |Im u| < arccos e, or |Im u| < pi/2 for f < 0, and
checks that Im tau has the sign of Im sigma. Here u is the coordinate of the paper,
tan((pi/2 - sigma)/2) = tan(alpha_0/2) sinh u.
H = L - T P is integrated along the path, and zeta is computed from its definition in the paper.
Needs numpy.
"""

import collections
import math

import numpy as np
from numpy.polynomial.legendre import leggauss

XG, WG = leggauss(24)


def rates(sig, a0, e2):
    """Rates of the longitude and of the isometric latitude along the geodesic."""
    s, c = math.sin(a0), math.cos(a0)
    cos2 = 1 - (c * np.sin(sig)) ** 2
    w = np.sqrt((1 - e2 * cos2).astype(complex))
    return w * s / cos2, w * c * np.cos(sig) / cos2


def panels(nodes, point, speed, a0, e2):
    """Both coordinates along the path point(t), at the given nodes of the parameter t."""
    mid, half = (nodes[:-1] + nodes[1:]) / 2, (nodes[1:] - nodes[:-1]) / 2
    t = mid[:, None] + half[:, None] * XG[None, :]
    out = []
    for d in rates(point(t), a0, e2):
        out.append(np.concatenate([[0], np.cumsum((d * speed(t) * WG[None, :]).sum(1) * half)]))
    return out


def crossing(x, a0, e2, T):
    """The crossing function at the real arc x."""
    nodes = np.linspace(0, 1, max(8, int(40 * abs(x))) + 1)
    lon, iso = panels(nodes, lambda t: t * x + 0j, lambda t: x + 0 * t, a0, e2)
    return (lon[-1] - T * iso[-1]).real


def zeta(a0, e2, T):
    """zeta, the critical arc or y_c, and which of the three cases applies."""
    s, c, tn = math.sin(a0), math.cos(a0), math.tan(a0)
    if T >= tn:
        sc = math.acos(min(1.0, tn / T))
        xi = -crossing(sc, a0, e2, T) if sc > 0 else 0.0
        return (1.5 * max(xi, 0.0)) ** (2 / 3), sc, "rho >= 1"
    yc, case = math.acosh(tn / T), "rho < 1, zero of 1 - rho cosh y"
    if e2 > 0:
        yw = math.acosh(math.sqrt((1 - e2 * s * s) / (e2 * c * c)))
        if yw <= yc:
            yc, case = yw, "rho < 1, zero of w"
    v = np.linspace(0, 1, 401)
    mid, half = (v[:-1] + v[1:]) / 2, (v[1:] - v[:-1]) / 2
    vv = mid[:, None] + half[:, None] * XG[None, :]
    y = yc * (1 - vv**2)  # removes the square root at the end of the interval
    d = s * s + (c * np.cosh(y)) ** 2
    f = np.sqrt(np.maximum(0, 1 - e2 * d)) * s * (1 - T / tn * np.cosh(y)) / d * 2 * yc * vv
    eta = float((f * WG[None, :] * half[:, None]).sum())
    return -((1.5 * eta) ** (2 / 3)), yc, case


def roots(z, g):
    return np.roots([1 / 3, 0, -z, -g])


def increasing_root(x, z, sc, case, g):
    """The value at the real arc x of the solution that increases with x."""
    r = roots(z, g)
    re = np.sort(r[np.abs(r.imag) < 1e-7 * (1 + abs(r))].real)
    if case != "rho >= 1":
        return re[np.argmin(abs(re))]
    if x > sc:
        return re[-1]
    if x < -sc:
        return re[0]
    return re[len(re) // 2]


def follow(a0, e2, T, x, depth, n=700):
    """Follows tau from the real arc x along Re u = const to |Im u| = depth, where Im sigma > 0."""
    kap = math.tan(a0 / 2)
    a = math.asinh(math.tan((math.pi / 2 - x) / 2) / kap)

    def point(t):
        return math.pi / 2 - 2 * np.arctan(kap * np.sinh(a - 1j * depth * t))

    def speed(t):
        u = a - 1j * depth * t
        return 2j * depth * kap * np.cosh(u) / (1 + (kap * np.sinh(u)) ** 2)

    nodes = 1 - (1 - np.linspace(0, 1, n + 1)) ** 2  # finer steps at the edge of the strip
    lon, iso = panels(nodes, point, speed, a0, e2)
    H = crossing(x, a0, e2, T) + lon - T * iso
    z, sc, case = zeta(a0, e2, T)
    tau = increasing_root(x, z, sc, case, H[0].real) + 0j
    smallest = np.inf
    for j in range(1, n + 1):
        r = roots(z, H[j])
        tau = r[int(np.argmin(abs(r - tau)))]
        smallest = min(smallest, tau.imag)
    assert np.all(point(nodes[1:]).imag > 0)
    return smallest, n, case


def main():
    sets = {
        "sphere": lambda r: 0.0,
        "WGS84": lambda r: 0.0066943799901413165,
        "oblate, random e2": lambda r: r.uniform(0.01, 0.95),
        "prolate, random e2": lambda r: -(10 ** r.uniform(-2, 1.5)),
    }
    for i, (name, e2_of) in enumerate(sets.items()):
        rng, paths = np.random.default_rng(100 + i), []
        while len(paths) < 300:
            a0 = rng.uniform(0.003, math.pi / 2 - 0.003)
            e2 = e2_of(rng)
            T = math.tan(a0) * math.exp(rng.uniform(-5, 2.5))
            x = rng.uniform(-math.pi / 2, 1.5 * math.pi)
            depth = math.acos(math.sqrt(max(e2, 0))) * (1 - 10 ** rng.uniform(-3, 0))
            if min(abs(x), depth) < 0.01:
                continue
            paths.append(follow(a0, e2, T, x, depth))
        wrong = sum(not p[0] > 0 for p in paths)
        cases = dict(collections.Counter(p[2] for p in paths))
        points = sum(p[1] for p in paths)
        print(f"{name}: {len(paths)} paths, {points} points, wrong sign on {wrong} paths, {cases}")


if __name__ == "__main__":
    main()
