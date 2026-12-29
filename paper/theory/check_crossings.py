"""Numerical checks of the paper "Crossings of a Loxodrome and a Geodesic: Exact Count, Uniform Approximation, and the Absence of a Closed Form".

    pip install numpy mpmath geographiclib        (dromic is optional, for check 16, and python-flint for check 20)
    python check_crossings.py            run all checks (about half an hour on one core)
    python check_crossings.py 2 12       run only checks 2 and 12

The script inverse_bound.py belongs to the same paper. It proves the inequalities on which part (b) of Theorem 34
and part (c) of Proposition 38 rest, and it evaluates the numbers in the proof of Theorem 35.

Notation follows the paper.  Lengths are in units of the equatorial radius and angles in radians.
    a0, ar   equatorial azimuth of the geodesic and bearing of the loxodrome, both in (0, pi/2)
    T        tan(ar),   rho = cot(a0) tan(ar)
    G        crossing function  Lambda(sigma) - T psi(sigma), measured from the northward node
    D        advance of G per revolution,   sc = arccos(1/rho) critical arc,   xc = -G(sc) critical offset

The script itself finds no crossing with Newton's method.  Where a check needs a crossing in high precision, bisection shortens the bracket, one quotient
of two sums over points of the bracket gives the crossing (Lemma 6), and a change of sign of G - xi on both sides of the result confirms it.
"""
import cmath
import copy
import functools
import itertools
import math
import random
import sys
import time

import mpmath as mp
import numpy as np

WGS84 = 1/298.257223563
FIGURES = (0.0, WGS84, 0.1, 0.3, 0.7, -0.1, -0.5, -1.0)
DEG = math.pi/180


class Curve:
    """Geodesic and loxodrome pair in double precision, for any flattening f < 1."""

    def __init__(s, f, a0, ar):
        s.f, s.e2 = f, f*(2-f)
        s.sa, s.ca, s.T = math.sin(a0), math.cos(a0), math.tan(ar)
        s.rho = s.T*s.ca/s.sa
        u = np.arange(1024)*np.pi/1024
        s.g, s.h = s._fourier(1/(1+s.w(u))), s._fourier(s.w(u))
        s.D, s.S = 2*np.pi*(1-s.e2*s.sa*s.g[0]), 2*np.pi*s.h[0]
        s.sc = math.acos(1/s.rho) if s.rho > 1 else 0.0
        s.xc = -float(s.G(np.array([s.sc]))[0]) if s.rho > 1 else 0.0

    @staticmethod
    def _fourier(v):
        c = np.fft.rfft(v).real/len(v); c[1:] *= 2
        return c[:np.nonzero(np.abs(c) > 2e-17)[0].max()+1]

    @staticmethod
    def _antiderivative(c, x):
        """integral from 0 of c0 + c1 cos 2x + c2 cos 4x + ..., by Clenshaw's recurrence"""
        x = np.asarray(x, float); t = 2*np.cos(2*x); b1 = b2 = np.zeros_like(x)
        for j in range(len(c)-1, 0, -1): b1, b2 = c[j]/(2*j)+t*b1-b2, b1
        return c[0]*x+b1*np.sin(2*x)

    def w(s, x): return np.sqrt(1-s.e2+s.e2*(s.ca*np.sin(x))**2)

    def cos2beta(s, x): return s.sa**2+(s.ca*np.cos(x))**2

    def omega(s, x):
        """auxiliary longitude, written as sigma plus a bounded correction so that no branch cut is ever met"""
        sn, cs = np.sin(x), np.cos(x)
        return x+np.arctan2((s.sa-1)*sn*cs, cs*cs+s.sa*sn*sn)

    def Lam(s, x): return s.omega(x)-s.e2*s.sa*s._antiderivative(s.g, x)

    def arc(s, x): return s._antiderivative(s.h, x)

    def psi(s, x):
        tp = s.ca*np.sin(x)/np.sqrt(s.cos2beta(x))/(1-s.f); sp = tp/np.sqrt(1+tp*tp); e = math.sqrt(abs(s.e2))
        return np.arcsinh(tp)-(e*np.arctanh(e*sp) if s.f > 0 else -e*np.arctan(e*sp))

    def G(s, x): return s.Lam(x)-s.T*s.psi(x)

    def solve_arc(s, length):
        """auxiliary arcs with the given signed distances from the node"""
        d = np.abs(length); lo, hi = np.zeros_like(d), d/min(1, 1-s.f)+1
        for _ in range(60): m = .5*(lo+hi); b = s.arc(m) > d; hi = np.where(b, m, hi); lo = np.where(b, lo, m)
        return np.sign(length)*.5*(lo+hi)

    def solve(s, xi, lo, hi, it=55):
        """bisection on brackets where G is monotone"""
        xi = np.asarray(xi, float); lo = np.broadcast_to(np.asarray(lo, float), xi.shape).copy(); hi = np.broadcast_to(np.asarray(hi, float), xi.shape).copy()
        up = s.G(hi) > s.G(lo)
        for _ in range(it):
            m = .5*(lo+hi); b = (s.G(m) > xi) == up; hi = np.where(b, m, hi); lo = np.where(b, lo, m)
        return .5*(lo+hi)


class Exact:
    """The same pair in mpmath arithmetic, used where the statement is about convergence."""

    def __init__(s, f, a0, ar, nodes=None):
        s.f = mp.mpf(f); s.e2 = s.f*(2-s.f); s.sa, s.ca, s.T = mp.sin(a0), mp.cos(a0), mp.tan(ar); s.rho = s.T*s.ca/s.sa
        n = nodes or (1 if f == 0 else 24 if abs(f) < .01 else 160); n = max(n, 2)
        u = [mp.pi*m/n for m in range(n)]; w = [s.w(x) for x in u]
        s.g, s.h = s._fourier([1/(1+x) for x in w], u), s._fourier(w, u)
        s.D, s.S = 2*mp.pi*(1-s.e2*s.sa*s.g[0]), 2*mp.pi*s.h[0]
        if s.rho > 1: s.sc = mp.acos(1/s.rho); s.xc = -s.G(s.sc)

    @staticmethod
    def _fourier(v, u):
        n = len(v); out = [mp.fsum(v)/n]
        for j in range(1, n//2):
            c = 2*mp.fsum(a*mp.cos(2*j*x) for a, x in zip(v, u))/n; out.append(c)
            if abs(c) < mp.mpf(10)**(2-mp.mp.dps): break
        return out

    def w(s, x): return mp.sqrt(1-s.e2+s.e2*(s.ca*mp.sin(x))**2)

    def cos2beta(s, x): return s.sa**2+(s.ca*mp.cos(x))**2

    def _anti(s, c, x): return c[0]*x+mp.fsum(cj*mp.sin(2*j*x)/(2*j) for j, cj in enumerate(c[1:], 1))

    def omega(s, x):
        sn, cs = mp.sin(x), mp.cos(x)
        return x+mp.atan2((s.sa-1)*sn*cs, cs*cs+s.sa*sn*sn)

    def Lam(s, x): return s.omega(x)-s.e2*s.sa*s._anti(s.g, x)

    def arc(s, x): return s._anti(s.h, x)

    def psi(s, x):
        tp = s.ca*mp.sin(x)/mp.sqrt(s.cos2beta(x))/(1-s.f); sp = tp/mp.sqrt(1+tp*tp); e = mp.sqrt(abs(s.e2))
        return mp.asinh(tp)-(e*mp.atanh(e*sp) if s.f > 0 else -e*mp.atan(e*sp))

    def G(s, x): return s.Lam(x)-s.T*s.psi(x)

    def coordinate(s, name): return {"sigma": lambda x: x, "s_g": s.arc, "longitude": s.Lam, "psi": s.psi}[name]

    def rate(s, name, x):
        return {"sigma": mp.mpf(1), "s_g": s.w(x), "longitude": s.w(x)*s.sa/s.cos2beta(x), "psi": s.w(x)*s.ca*mp.cos(x)/s.cos2beta(x)}[name]

    def solve(s, xi, lo, hi):
        """root of G = xi on a monotone bracket, with 15 more digits: eight halvings and one quotient of two sums, repeated until G - xi changes sign next to the quotient"""
        with mp.extradps(15):
            F = lambda x: s.G(x)-xi; first = F(lo); d = mp.mpf(10)**(5-mp.mp.dps)
            if first == 0: return lo
            while hi-lo > d:
                for _ in range(8):
                    m = (lo+hi)/2
                    if F(m)*first > 0: lo = m
                    else: hi = m
                y = quotient(F, (lo+hi)/2, (hi-lo)/2, 16)
                if lo <= y <= hi and F(y-d)*F(y+d) < 0: return y
            return (lo+hi)/2


def quotient(F, x, h, J):
    """root of F near x from Lemma 6 with Z(t) = t: one quotient of two sums over the J Chebyshev points of the segment with center x and half-length h"""
    chi = [(2*j-1)*mp.pi/(2*J) for j in range(1, J+1)]; t = [h*mp.cos(q) for q in chi]; v = [F(x+a) for a in t]
    if 0 in v: return x+t[v.index(0)]
    q = [(-1)**j*mp.sin(a)/b for j, (a, b) in enumerate(zip(chi, v))]; return x+mp.fsum(a*b for a, b in zip(q, t))/mp.fsum(q)


def polish(F, x):
    """root of F from its double precision value x: one quotient of two sums over points within 1e-9 of x, confirmed by a change of sign"""
    y = quotient(F, x, mp.mpf(10)**-9, 2*(mp.mp.dps//12)+4); d = mp.mpf(10)**(8-mp.mp.dps)
    if not F(y-d)*F(y+d) < 0: raise ArithmeticError("no change of sign next to the root")
    return y


# ---------------------------------------------------------------- the explicit series
def gauss(n, _cache={}):
    """Gauss-Legendre nodes and weights on (0, 1) at the working precision, from the eigenvalues of the Jacobi matrix"""
    key = (n, mp.mp.dps)
    if key not in _cache: _cache[key] = list(zip(*mp.gauss_quadrature(n, "legendre01")))
    return _cache[key]


def nodes_on(a, b, panels, n=24):
    h = (b-a)/panels
    return [(a+h*(i+x), h*w) for i in range(panels) for x, w in gauss(n)]


NAMES = ("sigma", "s_g", "longitude", "psi")


def eta_c(c):
    """the number eta_c for rho < 1, by its integral up to the first zero of the integrand (the substitution y = Y (1 - u^2) removes the root of w there)"""
    Y = mp.acosh(1/mp.mpf(c.rho))
    if c.e2 > 0: Y = min(Y, mp.acosh(mp.sqrt((1-c.e2*c.sa**2)/(c.e2*c.ca**2))))
    f = lambda y: mp.sqrt(max(0, 1-c.e2*(c.sa**2+(c.ca*mp.cosh(y))**2)))*c.sa*(1-c.rho*mp.cosh(y))/(c.sa**2+(c.ca*mp.cosh(y))**2)
    return mp.fsum(2*Y*u*w*f(Y*(1-u*u)) for u, w in nodes_on(mp.mpf(0), mp.mpf(1), 6))


def normal_form(c):
    """kappa = |zeta|^(3/2)/3 and tau_pi/sqrt|zeta| of Theorem 18 (for rho = 1: D/2 and 1), for a Curve or an Exact; the cubic polynomial is kappa P with P = t^3 - 3 t, t^3 or t^3 + 3 t"""
    kap = c.xc/2 if c.rho > 1 else c.D/2 if c.rho == 1 else eta_c(c)/2
    if isinstance(c, Curve): kap = float(kap)
    return kap, tau(c, kap, c.D/2, True)


def tau(c, kap, g, outer):
    """the variable tau(sigma) of Appendix B.1 in units of sqrt|zeta|: the root of kappa P(tau) = g; outer selects the piece beyond the critical arc if rho > 1"""
    if c.rho == 1: return mp.cbrt(g/kap)
    y = g/(2*kap)
    if c.rho < 1: return 2*mp.sinh(mp.asinh(y)/3)
    if not outer: return -2*mp.sin(mp.asin(max(-1, y))/3)
    return 2*(mp.cos(mp.acos(max(-1, y))/3) if y <= 1 else mp.cosh(mp.acosh(y)/3))


def series_all(c, orders, panels):
    """Theorem 18: coefficients x_n of all four coordinates from their integrals over [0, pi], with no equation solved"""
    kap, tm = normal_form(c); cut = c.sc if c.rho > 1 else mp.mpf(0); rows = []
    if c.rho > 1: rows += [(x, w, mp.acos(tau(c, kap, c.G(x), False)/tm)) for x, w in nodes_on(mp.mpf(0), cut, panels)]
    for u, w in nodes_on(mp.mpf(0), mp.mpf(1), 2*panels): x = mp.pi-(mp.pi-cut)*u*u; rows.append((x, 2*u*w*(mp.pi-cut), mp.acos(min(1, tau(c, kap, c.G(x), True)/tm))))
    sines = [[mp.sin(n*t) for _, _, t in rows] for n in orders]
    return {name: [4/(mp.pi*n)*mp.fsum(a*b for a, b in zip(v, row)) for n, row in zip(orders, sines)] for name in NAMES for v in ([w*c.rate(name, x) for x, w, _ in rows],)}, kap, tm


def roots_of_cubic(c, kap, xi):
    """all real roots of kappa P(tau) = xi"""
    y = xi/(2*kap)
    if c.rho == 1: return [mp.sign(xi)*mp.cbrt(abs(xi)/kap)]
    if c.rho < 1: return [2*mp.sinh(mp.asinh(y)/3)]
    if abs(y) <= 1: return [2*mp.cos((mp.acos(y)+2*mp.pi*j)/3) for j in range(3)]
    return [2*mp.sign(y)*mp.cosh(mp.acosh(abs(y))/3)]


def series_fourier(c, xi, nmax, panels):
    """Proposition 19(a), rho < 1"""
    pts = nodes_on(mp.mpf(0), mp.pi, panels); E = [2*mp.pi*c.G(x)/c.D for x, _ in pts]; out = {}
    cosn = [[mp.cos(n*t) for t in E] for n in range(1, nmax+1)]; last = mp.mpf(0)
    for name in NAMES:
        v = [w*c.rate(name, x) for x, w in pts]; Zn = [mp.fsum(a*b for a, b in zip(v, row))/mp.pi for row in cosn]
        per = 0 if name == "psi" else c.coordinate(name)(2*mp.pi); last = max(last, 2*abs(Zn[-1])/nmax)
        out[name] = per*xi/c.D+mp.fsum(2*z/n*mp.sin(2*mp.pi*n*xi/c.D) for n, z in enumerate(Zn, 1))
    return out, last


def series_scurve(c, orders, panels):
    """Proposition 19(b), rho > 1: coefficients z_n of the three crossings of an S-curve.  The integrand vanishes beyond s1, where G returns to xc, so the quadrature stops there."""
    s1 = c.solve(c.xc, c.sc, 2*mp.pi-c.sc); rows = [(x, w, (2*mp.pi-mp.acos(max(-1, c.G(x)/c.xc)))/3) for x, w in nodes_on(mp.mpf(0), c.sc, panels)]
    for t, w in nodes_on(mp.mpf(0), mp.mpf(1), panels): x = s1-(s1-c.sc)*t*t; rows.append((x, 2*t*w*(s1-c.sc), mp.acos(min(1, c.G(x)/c.xc))/3))
    sines = [[mp.sin(n*t) for _, _, t in rows] for n in orders]
    return {name: [4/(mp.pi*n)*mp.fsum(a*b for a, b in zip(v, row)) for n, row in zip(orders, sines)] for name in NAMES for v in ([w*c.rate(name, x) for x, w, _ in rows],)}, s1


def three_crossings(z, orders, xi, xc):
    th = mp.acos(xi/xc)
    return [mp.fsum(a*mp.cos(n*(th+2*mp.pi*j)/3) for a, n in zip(z, orders)) for j in range(3)]


def tau_array(c, kap, g, x):
    """double precision version of tau for 0 <= x <= pi"""
    if c.rho == 1: return np.cbrt(g/kap)
    y = g/(2*kap)
    if c.rho < 1: return 2*np.sinh(np.arcsinh(y)/3)
    u = np.clip(y, -1, 1); return np.where(x <= c.sc, -2*np.sin(np.arcsin(u)/3), np.where(y > 1, 2*np.cosh(np.arccosh(np.maximum(y, 1))/3), 2*np.cos(np.arccos(u)/3)))


def series_all_double(c, orders, panels):
    """Theorem 18 in double precision: coefficients x_n of sigma from their integrals"""
    kap, tm = normal_form(c); kap, tm = float(kap), float(tm); y, v = np.polynomial.legendre.leggauss(16); cut = c.sc if c.rho > 1 else 0.0; ed = np.linspace(0, 1, panels+1); u = ((ed[1:]+ed[:-1])[:, None]/2+y*(ed[1]-ed[0])/2).ravel(); w = np.tile(v*(ed[1]-ed[0])/2, panels)
    x = np.pi-(np.pi-cut)*u*u; W = 2*u*w*(np.pi-cut)
    if cut: x = np.r_[x, cut*(1-u*u)]; W = np.r_[W, 2*u*w*cut]                # nodes gather at the fold on both sides
    t = np.arccos(np.clip(tau_array(c, kap, c.G(x), x)/tm, -1, 1)); return 4/(np.pi*orders)*(np.sin(np.outer(orders, t))@W), kap, tm


# ================================================================ checks
def draw(rng, lo=.12, hi=1.45): return rng.uniform(lo, hi)


def check_kepler(cases=2000):
    print("1. Proposition 1: the crossing function and its Kepler form")
    from geographiclib.geodesic import Geodesic
    rng = np.random.default_rng(1); G = Geodesic(1.0, WGS84); bad = 0.0
    for _ in range(400):
        a0 = rng.uniform(.02, 1.55); c = Curve(WGS84, a0, 1.0); p = G.Line(0, 0, a0/DEG).Position(rng.uniform(-9, 9), Geodesic.STANDARD | Geodesic.LONG_UNROLL)
        bad = max(bad, abs(float(c.Lam(p["a12"]*DEG))-p["lon2"]*DEG))
    print("   longitudes on WGS84 against GeographicLib, 400 geodesics: worst difference %.0e rad" % bad)
    x = np.linspace(-7, 7, 401); w1 = w2 = 0.0; share = 0.0
    for _ in range(cases):
        f = rng.choice(FIGURES); a0, ar = draw(rng), draw(rng); c, c0 = Curve(f, a0, ar), Curve(0.0, a0, ar); A = 1/math.tan(a0)
        w1 = max(w1, np.max(np.abs(c0.G(x)-(c0.omega(x)-c.T*np.arcsinh(A*np.sin(c0.omega(x)))))/(1+c.T)))
        R = c.G(x)-c0.G(x)+c.e2/2*c.sa*(x-c.rho*np.sin(x)); B = c.e2**2/2*c.sa*(1+c.rho)*np.abs(x)
        if f: share = max(share, float(np.max(np.abs(R[B > 0])/B[B > 0])))
    print("   spherical closed form: worst relative difference %.0e;  remainder beyond Kepler's function, as a share of its bound: at most %.3f" % (w1, share))
    for f in (0.0, WGS84, 0.3, -0.5):
        d = []
        for h in (1e-1, 1e-2, 1e-3):
            a0 = math.pi/2-h; rho = 1.7; c = Curve(f, a0, math.atan(rho*math.tan(a0))); d.append(float(np.max(np.abs(c.G(x)-(1-f)*(x-rho*np.sin(x))))))
        print("   f = %8.5f: distance to (1 - f)(sigma - rho sin sigma) at 0.1, 0.01, 0.001 rad from the equator: %.1e %.1e %.1e" % ((f,)+tuple(d)))


def count_formula(c, xi):
    if c.rho <= 1: return 1
    lo, hi = math.ceil((xi-c.xc)/c.D), math.floor((xi+c.xc)/c.D); return 1+2*max(0, hi-lo+1)


def isometric(f, tp):
    """isometric latitude from the tangent of the geodetic latitude"""
    e = math.sqrt(abs(f*(2-f))); sp = tp/np.sqrt(1+tp*tp); return np.arcsinh(tp)-(e*np.arctanh(e*sp) if f > 0 else -e*np.arctan(e*sp))


def traced_geodesics(f, beta, alpha, length, steps):
    """geodesics integrated in space by Runge-Kutta steps from points of reduced latitude beta on the meridian 0, with azimuth alpha: unit speed, acceleration normal to the ellipsoid"""
    beta, alpha, length = np.broadcast_arrays(np.atleast_1d(beta).astype(float), np.atleast_1d(alpha).astype(float), np.atleast_1d(length).astype(float)); b = 1-f; q = np.array([1.0, 1.0, 1/b**2]); h = (length/steps)[:, None]; n = len(beta); m = np.hypot(np.sin(beta), b*np.cos(beta))
    y = np.stack([np.cos(beta), 0*beta, b*np.sin(beta), -np.cos(alpha)*np.sin(beta)/m, np.sin(alpha), np.cos(alpha)*b*np.cos(beta)/m], 1); out = np.empty((steps+1, n, 6)); out[0] = y

    def F(y): x, v = y[:, :3], y[:, 3:]; g = q*x; return np.concatenate([v, -(np.sum(q*v*v, 1)/np.sum(g*g, 1))[:, None]*g], 1)
    for k in range(steps): k1 = F(y); k2 = F(y+h/2*k1); k3 = F(y+h/2*k2); k4 = F(y+h*k3); y = y+h/6*(k1+2*k2+2*k3+k4); out[k+1] = y
    return h[:, 0], out


def with_extrema(H, dH):
    """samples H with their derivatives per step dH: positions in steps and values, with the local extrema of the cubic Hermite interpolant inserted"""
    k = np.nonzero(np.sign(dH[1:]) != np.sign(dH[:-1]))[0]; d0, d1, v0, v1 = dH[k], dH[k+1], H[k], H[k+1]; A, B = 2*v0+d0-2*v1+d1, -3*v0-2*d0+3*v1-d1; u = -d0/(B-np.sign(d0)*np.sqrt(B*B-3*A*d0))
    t = np.concatenate([np.arange(len(H)), k+u]); o = np.argsort(t, kind="stable"); return t[o], np.concatenate([H, ((A*u+B)*u+d0)*u+v0])[o]


def crossing_at(H, lo, hi, level):
    """position in steps, between lo and hi, where the cubic through the four nearest samples H takes the value level, by bisection; and the function that interpolates other samples there"""
    i = min(max(int((lo+hi)/2)-1, 0), len(H)-4); poly = lambda v, u: sum(v[i+a]*math.prod((u-b)/(a-b) for b in range(4) if b != a) for a in range(4)); up = poly(H, hi-i) > level
    for _ in range(45): m = (lo+hi)/2; lo, hi = (lo, m) if (poly(H, m-i) > level) == up else (m, hi)
    return (lo+hi)/2, lambda v: poly(v, (lo+hi)/2-i)


def along(f, Y, h, T):
    """longitude minus T times isometric latitude along a traced geodesic, with its local extrema inserted: positions in steps, values, and the reduced latitude and the longitude at all steps"""
    x, y, z, vx, vy, vz = Y.T; e2 = f*(2-f); r = np.hypot(x, y); lam = np.unwrap(np.arctan2(y, x)); tp = z/((1-e2)*r); co = 1/np.sqrt(1+tp*tp); sp = tp*co; vr = (x*vx+y*vy)/r
    return with_extrema(lam-T*isometric(f, tp), ((x*vy-y*vx)/r**2-T*co*(vz*r-z*vr)/((1-e2*sp*sp)*r*r))*h)+(np.arctan((1-f)*tp), lam)


def reduce_pair(f, b1, l1, az, length, br, lr, bearing, band):
    """Appendix A.2: a geodesic arc from the reduced latitude b1 and longitude l1 with azimuth az, and a loxodrome through (br, lr) between two reduced latitudes, brought to 0 < a0, ar < pi/2.  Returns the pair, the offset, the arcs sigma of the first and the last point, and the band."""
    forward, T = 1, math.tan(bearing)
    if math.sin(az) < 0: az += math.pi; forward = -1                           # run eastward
    if T < 0: T, b1, br, az, band = -T, -b1, -br, math.pi-az, (-band[1], -band[0])                                                         # reflect in the equatorial plane
    a0 = math.asin(math.cos(b1)*math.sin(az)); s1 = math.atan2(math.sin(b1), math.cos(b1)*math.cos(az)); c = Curve(f, a0, math.atan(T)); xi = lr-T*float(isometric(f, math.tan(br)/(1-f)))-l1+float(c.Lam(s1)); s2 = float(c.solve_arc(np.array([float(c.arc(s1))+forward*length]))[0]); return c, xi, s1, s2, band


def arcs_formula(c, xi, s1, s2, band, known=(False, False)):
    """Corollary 3: number of values of sigma between s1 and s2 at which the arc meets the loxodrome between two reduced latitudes, on all sheets.  known says whether s1 and s2 are end points of both arcs.  Such a point, and on the sphere also each return to it, is counted once from the data, and the pieces that it bounds are tested for the other offsets only.  Also returns how close any other division point comes to a crossing, in units of 2 pi."""
    s_a, s_b = min(s1, s2), max(s1, s2); k = np.arange(math.floor(s_a/(2*math.pi))-1, math.ceil(s_b/(2*math.pi))+2)*2*math.pi; cuts = [np.array([s_a, s_b])]
    if c.rho > 1: cuts += [k-c.sc, k+c.sc]
    for b in band:
        q = math.sin(b)/c.ca
        if abs(q) < 1: cuts += [k+math.asin(q), k+math.pi-math.asin(q)]
    x = np.concatenate(cuts); x = x[(x >= s_a) & (x <= s_b)]; ends = [e for e, yes in zip((s1, s2), known) if yes]
    if c.f == 0: ends = [u for e in ends for u in e+2*math.pi*np.arange(-3, 4) if s_a-1e-9 <= u <= s_b+1e-9]                                    # a great circle returns to its shared end points
    for e in ends: x = x[np.abs(x-e) > 1e-6]                                  # a limiting parallel through a shared end point repeats this point
    x = np.unique(np.concatenate([x, ends])); v = (c.G(x)-xi)/(2*math.pi); shared = np.isin(x, ends); v[shared] = np.rint(v[shared]); lo, hi = math.sin(band[0]), math.sin(band[1]); at = c.ca*np.sin(x); mid = c.ca*np.sin((x[1:]+x[:-1])/2)
    inside = (mid > lo) & (mid < hi); a, b = np.minimum(v[1:], v[:-1])[inside], np.maximum(v[1:], v[:-1])[inside]; other = ~shared & (at >= lo-1e-9) & (at <= hi+1e-9)
    return int(shared.sum())+int(np.sum(np.maximum(0, np.ceil(b)-np.floor(a)-1))), float(np.min(np.abs(v-np.rint(v))[other], initial=1.0))


def check_count(pairs=60, revolutions=6, steps=24000):
    print("2. Theorem 2(a) and Corollary 3: geodesics integrated in space on eight ellipsoids, crossings counted from longitude and latitude along them"); rng = np.random.default_rng(2); close = far = 0; kept = [0, 0, 0]
    for f in FIGURES:
        A, R, X = [], [], []; turn = 2*math.pi*max(1, 1-f)
        while len(A) < pairs:                                                  # all crossings of the chosen sheet must lie within the traced revolutions
            a0 = 10**rng.uniform(-1.3, .17); ar = math.atan(10**rng.uniform(-.5, 1.4)*math.tan(a0)); c = Curve(f, a0, ar); xi = rng.uniform(-2, 2)*c.D
            if (abs(xi)+c.xc)/c.D < revolutions-1.6: A.append(a0); R.append(ar); X.append(xi)
        h, Y = traced_geodesics(f, 0.0, np.array(A), revolutions*turn, steps); drift = np.max(np.abs(np.sum(Y[-1][:, 3:]**2, 1)-1)); wrong = top = 0
        for i, (a0, ar, xi) in enumerate(zip(A, R, X)):
            _, H, _, _ = along(f, Y[:, i], h[i], math.tan(ar)); g = np.concatenate([-H[:0:-1], H]); N = int(np.count_nonzero((g[1:] > xi) != (g[:-1] > xi))); wrong += N != count_formula(Curve(f, a0, ar), xi); top = max(top, N)      # the arc south of the node is the mirror image
        res = []
        for shared in (0, 1, 2):                                              # finite arcs in any position and direction; arcs that start at a common place; arcs between the same two places
            b1, az, length = rng.uniform(-1.4, 1.4, pairs), rng.uniform(-math.pi, math.pi, pairs), rng.uniform(.05, 2, pairs)*turn; br = b1 if shared else rng.uniform(-1.4, 1.4, pairs); lr = np.zeros(pairs) if shared else rng.uniform(-math.pi, math.pi, pairs); be = rng.uniform(.05, 1.52, pairs)*rng.choice([-1, 1], pairs); b2 = rng.uniform(-1.5, 1.5, pairs); bad = most = 0; h2, Y2 = traced_geodesics(f, b1, az, length, steps//2)
            for i in range(pairs):
                psi1 = float(isometric(f, math.tan(br[i])/(1-f)))
                if shared == 2:                                               # the loxodrome that reaches the last point of the traced geodesic after some number of turns
                    *_, beta, lam = along(f, Y2[:, i], h2[i], 0.0); b2[i] = beta[-1]; dpsi = float(isometric(f, math.tan(b2[i])/(1-f)))-psi1; turns = [(lam[-1]+2*math.pi*j)/dpsi for j in rng.permutation(np.arange(-2, 3))]; T = next((v for v in turns if .05 < abs(v) < 60), None)
                    if T is None: far += 1; continue
                    be[i] = math.atan(T)
                band = tuple(sorted((br[i], b2[i]))); T = math.tan(be[i]); want, gap = arcs_formula(*reduce_pair(f, b1[i], 0.0, az[i], length[i], br[i], lr[i], be[i], band), known=(shared > 0, shared == 2))
                if gap < 1e-6: close += 1; continue
                kept[shared] += 1; t, H, beta, lam = along(f, Y2[:, i], h2[i], T); H = H-(lr[i]-T*psi1); plain = lam-T*isometric(f, np.tan(beta)/(1-f))-(lr[i]-T*psi1); cell = np.floor(H/(2*np.pi)); hits = shared; n = len(cell)-2
                for q in np.nonzero(np.diff(cell) != 0)[0]:
                    if shared and q == 0 or shared == 2 and q == n: continue  # the shared end points are crossings by construction and have been counted
                    for lev in range(int(min(cell[q], cell[q+1]))+1, int(max(cell[q], cell[q+1]))+1): _, there = crossing_at(plain, t[q], t[q+1], 2*np.pi*lev); hits += band[0]-1e-8 <= there(beta) <= band[1]+1e-8
                bad += hits != want; most = max(most, hits)
            res += [most, bad]
        print("   f = %8.5f: %d pairs, up to %d crossings on one sheet, formula wrong %d;  finite arcs, %d pairs each: any position, up to %d crossings, wrong %d;  common starting point, up to %d, wrong %d;  same two end points, up to %d, wrong %d   (speed kept to %.0e)" % ((f, pairs, top, wrong, pairs)+tuple(res)+(drift,)), flush=True)
    print("   pairs of finite arcs tested: %d in any position, %d with a common starting point, %d with the same two end points;  left out: %d because a division point that is not a shared end point lies within 1e-6 turns of a crossing, %d because no loxodrome with .05 < |tan(ar)| < 60 joins the places in at most two turns" % (tuple(kept)+(close, far)))


def check_sphere_count(n=4000):
    print("3. Theorem 2(c): complete loxodrome against complete great circle, scanned in space along the loxodrome"); rng = np.random.default_rng(3); bad = top = done = 0; diff = 0.0
    while done < n:
        nrm = rng.normal(size=3); nrm /= np.linalg.norm(nrm); nrm *= np.sign(nrm[2]); a0 = math.asin(nrm[2]); ar = rng.uniform(1, 89.7)*DEG; T = math.tan(ar); lon = rng.uniform(-math.pi, math.pi)
        vmax = math.asinh(1/math.tan(a0))+1e-9
        if vmax*T > 900: continue
        y = np.linspace(-vmax, vmax, 20001+int(400*vmax*T)); l = lon+T*y; g = (nrm[0]*np.cos(l)+nrm[1]*np.sin(l))/np.cosh(y)+nrm[2]*np.tanh(y); got = int(np.sum(np.sign(g[1:]) != np.sign(g[:-1])))
        node = math.atan2(nrm[0], -nrm[1]); xc = critical_sphere(a0, ar) if ar > a0 else 0.0; xi = lon-node; N = 1+2*(math.floor((xi+xc)/(2*math.pi))-math.ceil((xi-xc)/(2*math.pi))+1) if xc else 1
        if ar > a0: diff = max(diff, abs(xc-Curve(0.0, a0, ar).xc)/(1+T))
        bad += got != N; top = max(top, got); done += 1
    print("   %d pairs, counts up to %d, formula wrong %d; closed form of xc against -G(sc): %.0e" % (n, top, bad, diff))


def critical_sphere(a0, ar): return math.tan(ar)*math.acosh(math.sin(ar)/math.sin(a0))-math.acos(math.cos(ar)/math.cos(a0))


def meridian_quadrant(f):
    e2 = f*(2-f); x, w = np.polynomial.legendre.leggauss(200); p = (x+1)*math.pi/4; return float(np.sum(w*(1-e2)/(1-e2*np.sin(p)**2)**1.5)*math.pi/4)


def check_secant():
    print("4. Theorem 4: the mean number of crossings per revolution, averaged over all geodesics"); t, wt = np.polynomial.legendre.leggauss(400)
    for f in (0.0, WGS84, 0.3, -0.5):
        worst = 0.0
        for ar in np.arange(5, 90, 10)*DEG:
            tot = 0.0
            for lo, hi in ((0, ar), (ar, math.pi/2)):                         # a0 = lo + (hi - lo) u^2 resolves the logarithm at the meridian and the cusp at a0 = ar
                u = (t+1)/2; h = u*u if lo == 0 else u; a = lo+(hi-lo)*h; jac = (hi-lo)*(u if lo == 0 else .5*np.ones_like(u))
                tot += sum(w*j*(c.D+4*c.xc)/(2*math.pi)*math.cos(v) for v, w, j in zip(a, wt, jac) for c in (Curve(f, v, ar),))
            worst = max(worst, abs(tot*math.cos(ar)/(2*meridian_quadrant(f)/math.pi)-1))
        print("   f = %8.5f: relative difference from 2 mu(pi/2)/(pi a cos ar), bearings 5 to 85 degrees: at most %.0e" % (f, worst))
    rng = np.random.default_rng(4)
    for deg in (30, 60, 80):
        n = 40000; z = rng.uniform(0, 1, n); a0 = np.arcsin(z); ar = deg*DEG; xi = rng.uniform(-math.pi, math.pi, n); xc = np.array([critical_sphere(a, ar) if a < ar else 0.0 for a in a0])
        N = np.where(xc > 0, 1+2*(np.floor((xi+xc)/(2*np.pi))-np.ceil((xi-xc)/(2*np.pi))+1), 1); print("   sphere, bearing %d: %d random great circles, mean count %.3f +- %.3f, secant %.3f" % (deg, n, N.mean(), N.std()/math.sqrt(n), 1/math.cos(ar)))
    c = Curve(WGS84, 20*DEG, 75*DEG); rev = 2000000; xi = 0.4; g = c.G(np.array([c.sc-2*np.pi, -c.sc, c.sc])); v = [np.floor((u+np.arange(rev)*c.D-xi)/(2*np.pi)) for u in g]; tot = float(np.abs(v[1]-v[0]).sum()+np.abs(v[2]-v[1]).sum())
    print("   WGS84, a0 = 20, bearing 75, one geodesic followed for %d revolutions: %.5f crossings per revolution, formula %.5f" % (rev, tot/rev, (c.D+4*c.xc)/(2*math.pi)))


def traced_on_surface(p, q, a0, T, length, steps):
    """geodesics from the node on the surface with parallels of radius cos t at the height p sin t + q sin^3 t: the geodesic equations for (t, longitude) in unit speed, by Runge-Kutta steps; returns longitude minus T times isometric latitude at all steps and its derivative per step"""
    n = len(a0); h = length/steps; y = np.stack([0*a0, 0*a0, np.cos(a0)/abs(p), np.sin(a0), 0*a0]); H, dH = np.empty((steps+1, n)), np.empty((steps+1, n))

    def F(y):
        t, _, dt, dl, _ = y; sn, cs = np.sin(t), np.cos(t); k = p+3*q*sn*sn; E = sn*sn+(cs*k)**2; dE = 2*sn*cs*(1-k*k+6*q*cs*cs*k)                  # E = squared length of the meridian per t
        return np.stack([dt, dl, (-sn*cs*dl*dl-.5*dE*dt*dt)/E, 2*sn/cs*dt*dl, np.sqrt(E)*dt/cs])
    for k in range(steps+1):
        k1 = F(y); H[k] = y[1]-T*y[4]; dH[k] = (k1[1]-T*k1[4])*h; k2 = F(y+h/2*k1); k3 = F(y+h/2*k2); k4 = F(y+h*k3); y = y+h/6*(k1+2*k2+2*k3+k4)
    return H, dH


def check_other_surfaces(n=150):
    """smooth closed surfaces of revolution with parallels of radius cos t at the height p sin t + q sin^3 t, |t| <= pi/2; M(t) is the meridian speed, and along a geodesic sin t = cos(a0) sin(s)"""
    print("5. Appendix A.7: count and secant law on two surfaces of revolution that are not ellipsoids"); y, v = np.polynomial.legendre.leggauss(40); y2, v2 = np.polynomial.legendre.leggauss(400)
    for name, p, q, seed in (("height 1.5 sin t - 0.3 sin^3 t", 1.5, -.3, 1), ("height sin t / 2 + sin^3 t / 3", .5, 1/3, 2)):
        M = lambda t: np.sqrt(np.sin(t)**2+(np.cos(t)*(p+3*q*np.sin(t)**2))**2)
        L = float(np.sum(v2*M((y2+1)*np.pi/4))*np.pi/4); Mp = float(M(np.pi/2)); rng = np.random.default_rng(seed)

        def G(s, sa, ca, T):                                                   # M(pi/2) times the spherical function, plus a smooth integral
            k = max(1, int(abs(s)/.2)+1); h = s/k; u = (np.arange(k)[:, None]+(y+1)/2)*h; t = np.arcsin(np.clip(ca*np.sin(u), -1, 1)); om = s+math.atan2((sa-1)*math.sin(s)*math.cos(s), math.cos(s)**2+sa*math.sin(s)**2)
            return Mp*(om-T*math.asinh(ca/sa*math.sin(om)))+float(np.sum(v*(M(t)-Mp)/(sa*sa+(ca*np.cos(u))**2)*sa*(1-T*ca/sa*np.cos(u))))*h/2

        def shape(a0, ar): sa, ca, T = math.sin(a0), math.cos(a0), math.tan(ar); rho = T*ca/sa; return sa, ca, T, rho, G(2*math.pi, sa, ca, T), -G(math.acos(1/rho), sa, ca, T) if rho > 1 else 0.0
        A, R, X = rng.uniform(.15, 1.4, n), rng.uniform(.3, 1.5, n), rng.uniform(-4, 4, n); S = [shape(a, r) for a, r in zip(A, R)]; turns = np.array([(abs(x)+v[5])/v[4]+1.6 for x, v in zip(X, S)]); H, dH = traced_on_surface(p, q, A, np.tan(R), turns*2*math.pi*float(np.max(M(np.linspace(0, np.pi/2, 999)))), 16000); wrong = top = 0
        for i, (x, (*_, D, xc)) in enumerate(zip(X, S)):
            N = 1+2*sum(abs(x-m*D) < xc for m in range(-60, 61)); _, g = with_extrema(H[:, i], dH[:, i]); g = np.concatenate([-g[:0:-1], g]); wrong += int(np.count_nonzero((g[1:] > x) != (g[:-1] > x))) != N; top = max(top, N)      # the arc south of the node is the mirror image
        err = 0.0
        for ar in (.2, .4, .9, 1.3, 1.5):
            tot = 0.0
            for lo, hi in ((0, ar), (ar, math.pi/2)):
                u = (y2+1)/2; al = lo+(hi-lo)*(u*u if lo == 0 else u); jac = (hi-lo)*(u if lo == 0 else .5*np.ones_like(u))
                for a0, w, j in zip(al, v2, jac): *_, D, xc = shape(a0, ar); tot += w*j*(D+4*xc)/(2*np.pi)*math.cos(a0)
            err = max(err, abs(tot*math.cos(ar)*math.pi/(2*L)-1))
        print("   %-32s %d random geodesics integrated from their differential equation, counts up to %d, formula wrong %d;  secant law: relative difference at most %.0e" % (name+":", n, top, wrong, err))


def check_limits():
    print("6. Proposition 16: two limits of the critical offset")
    for f in (0.0, WGS84, 0.3, -0.5):
        e = math.sqrt(abs(f*(2-f))); corr = e*math.atanh(e) if f > 0 else -e*math.atan(e); ar = 80*DEG; T = math.tan(ar); d = []
        for a0 in (1e-1, 1e-2, 1e-3): c = Curve(f, a0, ar); d.append(c.xc-(T*(math.log(2*math.sin(ar)/((1-f)*a0))-corr)-ar))
        q = []
        for h in (1e-2, 1e-3, 1e-4): a0 = .7; c = Exact(f, mp.mpf(a0), mp.atan((1+mp.mpf(h))*mp.tan(mp.mpf(a0)))); q.append(float(c.xc/(2*mp.sqrt(2)/3*(1-f)*mp.sin(a0)*mp.mpf(h)**1.5)))
        print("   f = %8.5f: near a meridian, xc minus its law at a0 = .1 .01 .001: %.1e %.1e %.1e;  at contact, ratio to the 3/2 law for rho - 1 = 1e-2 1e-3 1e-4: %.5f %.5f %.5f" % ((f,)+tuple(d)+tuple(q)))
    for f, name in ((0.0, "sphere"), (WGS84, "WGS84")):
        a = 6378137.0; dist = 100.0; lo, hi = 1e-7, 1e-3
        for _ in range(80):                                                    # geodesic whose vertex lies 100 m from the pole
            m = .5*(lo+hi); bv = math.pi/2-m; phi = math.atan(math.tan(bv)/(1-f)); r = a/(1-f)*(math.pi/2-phi); lo, hi = (m, hi) if r < dist else (lo, m)
        c = Curve(f, lo, 80*DEG); n0 = math.floor(2*c.xc/c.D); print("   %s, geodesic passing 100 m from the pole, bearing 80: mean count %.2f, possible counts %d and %d" % (name, 1+4*c.xc/c.D, 2*n0+1, 2*n0+3))


def bessel_like(n, A, nu):
    """closed form of I_n(A, nu)"""
    P = nu if n % 2 else mp.mpf(1)
    for j in range(1 if n % 2 else 0, n-1, 2): P *= nu*nu+j*j
    return (A/2)**n*P/mp.factorial(n)*mp.re(mp.hyp2f1((n+1j*nu)/2, (n-1j*nu)/2, n+1, -A*A))


def check_sphere_series():
    print("10. Theorem 21, sphere: hypergeometric coefficients, bounds, rates, and the complementary duality"); mp.mp.dps = 30; worst = 0
    for A, nu, n in ((.4, 3.1, 1), (1.7, 2.2, 4), (.9, 11.0, 7), (2.5, .8, 10)):
        A, nu = mp.mpf(A), mp.mpf(nu); q = mp.quad(lambda x: mp.cos(n*x-nu*mp.asinh(A*mp.sin(x))), [0, mp.pi/2, mp.pi])/mp.pi; worst = max(worst, abs(q-bessel_like(n, A, nu)))
    print("   closed form against its integral: %.0e;  I_3(x/500, 500) - J_3(x) at x = 1.3: %.0e" % (worst, abs(bessel_like(3, mp.mpf(1.3)/500, mp.mpf(500))-mp.besselj(3, 1.3))))
    for d0, dr in ((60, 40), (80, 20), (50, 45), (30, 60), (30, 45), (10, 80)):
        a0, ar = mp.mpf(d0)*mp.pi/180, mp.mpf(dr)*mp.pi/180; dual = dr > d0; x0, xr = (mp.pi/2-a0, mp.pi/2-ar) if dual else (a0, ar); A, T = mp.cot(x0), mp.tan(xr)
        eta = mp.acosh(mp.cos(xr)/mp.cos(x0))-T*mp.acos(mp.sin(xr)/mp.sin(x0)); N = int(mp.ceil(55/eta))+2; co = [bessel_like(n, A, n*T) for n in range(1, N+1)]; bound = all(abs(c) <= mp.exp(-n*eta) for n, c in enumerate(co, 1)); rate = dominant_exponent({n: bessel_like(n, A, n*T) for n in range(150, 171)}, mp.mpf(1)/2, p=2)
        if dual:
            xc = mp.tan(ar)*mp.acosh(mp.sin(ar)/mp.sin(a0))-mp.acos(mp.cos(ar)/mp.cos(a0)); xi = xc/3; pp = -xi*mp.cot(ar); y = pp+mp.fsum(2*c/n*mp.sinh(n*pp) for n, c in enumerate(co, 1)); w = xi+mp.tan(ar)*y; same = abs(xc*mp.cot(ar)-eta)
        else:
            xi = mp.mpf("2.1"); w = xi+mp.fsum(2*c/n*mp.sin(n*xi) for n, c in enumerate(co, 1)); y = (w-xi)/mp.tan(ar); same = mp.mpf(0)
        print("   a0 = %2d, ar = %2d, %s: %4d terms, |sinh psi - cot(a0) sin(omega)| = %.0e, bound held %s, observed exponent over the exact one minus 1: %.0e%s" % (d0, dr, "middle crossing" if dual else "only crossing  ", N, abs(mp.sinh(y)-mp.cot(a0)*mp.sin(w)), bound, abs(rate/eta-1), ", xc cot(ar) - eta = %.0e" % same if dual else ""))
    a0, ar = mp.pi/6, mp.pi/3; xc = mp.tan(ar)*mp.acosh(mp.sin(ar)/mp.sin(a0))-mp.acos(mp.cos(ar)/mp.cos(a0)); q = []
    for n in (100, 200, 400): q.append(2/mp.mpf(n)*bessel_like(n, mp.tan(a0), n*mp.cot(ar))*mp.sinh(n*xc*mp.cot(ar))*mp.mpf(n)**1.5)
    print("   a0 = 30, ar = 60, at the end point |xi| = xc: term n times n^(3/2) for n = 100, 200, 400: %.5f %.5f %.5f" % tuple(float(v) for v in q))


def trisection_rate(a0d, ard, N=512):
    """sphere, degrees: (predicted eta_*, whether it is claimed to be exact, observed rates for the longitude and the isometric latitude), 60 digits"""
    c = Curve(0.0, a0d*DEG, ard*DEG); a0, ar = a0d*mp.pi/180, ard*mp.pi/180; A, T = mp.cot(a0), mp.tan(ar); xc = T*mp.acosh(mp.sin(ar)/mp.sin(a0))-mp.acos(mp.cos(ar)/mp.cos(a0)); om = []
    t = (np.arange(N)+.5)*np.pi/N; s1 = float(c.solve(np.array([c.xc]), c.sc, 2*np.pi-c.sc)[0]); lo = np.where(t < np.pi/3, c.sc, np.where(t < 2*np.pi/3, -c.sc, -s1)); hi = np.where(t < np.pi/3, s1, np.where(t < 2*np.pi/3, c.sc, -c.sc))
    for k, x in enumerate(c.omega(c.solve(c.xc*np.cos(3*t), lo, hi))):                          # double precision, then one quotient of two sums in 60 digits
        xi = xc*mp.cos(3*(k+mp.mpf(1)/2)*mp.pi/N); om.append(polish(lambda x: x-T*mp.asinh(A*mp.sin(x))-xi, mp.mpf(float(x))))
    eta = mp.acosh(min(1+2*mp.pi/xc, mp.sqrt(1+(mp.pi*T/xc)**2)))/3; exact = mp.pi*T**2 >= 4*(mp.pi+xc); top = min(2*int(50/float(eta)/2)+1, 341); tab = [mp.cos(j*mp.pi/(2*N)) for j in range(4*N)]
    out = [dominant_exponent({n: 2*mp.fsum(x*tab[n*(2*k+1) % (4*N)] for k, x in enumerate(v))/N for n in range(max(1, top-60), top+1, 2)}, mp.mpf(3)/2) for v in (om, [mp.asinh(A*mp.sin(x)) for x in om])]
    return float(eta), bool(exact), [float(q/eta) for q in out]


def cubic_angles(xi, kap, tm, one):
    """|Im arccos(tau/tau_pi)| for the three roots of Q(tau) = xi, smallest first; one means rho = 1"""
    if one: r = [mp.cbrt(abs(xi)/kap)*mp.expj((mp.arg(xi)+2*mp.pi*j)/3) for j in range(3)]
    else: u = mp.acos(mp.mpc(xi)/(2*kap)); r = [2*mp.cos((u+2*mp.pi*j)/3) for j in range(3)]
    return sorted(abs(mp.im(mp.acos(mp.mpc(t)/tm))) for t in r)


def dominant_exponent(z, power, p=4, windows=8):
    """eta for coefficients z_n at equidistant orders n that behave like n^-power times a few terms exp(-n (eta_j + i theta_j)): linear recurrence of order p through 2 p consecutive orders, median over the last windows"""
    ns = sorted(z); step = ns[1]-ns[0]; y = [z[n]*mp.mpf(n)**power for n in ns]; out = []
    for i in range(len(y)-2*p+1-windows, len(y)-2*p+1):
        q = mp.lu_solve(mp.matrix([[y[i+r+k] for k in range(p)] for r in range(p)]), mp.matrix([-y[i+r+p] for r in range(p)])); out.append(-mp.log(max(abs(r) for r in mp.polyroots([1]+[q[p-1-j] for j in range(p)], maxsteps=300, extraprec=300)))/step)
    return sorted(out)[windows//2]


def series_all_rate(a0d, ard, digits, top, sigma=False):
    """sphere, degrees, a0 <= ar: eta_1 of Proposition 20(a), the exponents that belong to the nonreal critical offsets pi - xc + i pi T and pi + xc + i pi T (both equal eta_2 if rho = 1), and the observed exponent of the coefficients x_n for the longitude up to n = top; with sigma=True, the coefficients are those of sigma, and the other two exponents belong to two points with cos(sigma) = infinity, which are reached from the node along the imaginary axis and from sigma = pi along the path (44)"""
    mp.mp.dps = digits; a0, ar = mp.mpf(a0d)*mp.pi/180, mp.mpf(ard)*mp.pi/180; A, T, one, N = mp.cot(a0), mp.tan(ar), a0d == ard, 2*top+200; c = Curve(0.0, float(a0), float(ar)); th = (np.arange(N)+.5)*np.pi/N; om = []
    if one: xc, kap, tm, eta, P = mp.mpf(0), mp.pi, mp.mpf(1), mp.acosh(mp.cbrt(2)), lambda t: t**3
    else: xc = T*mp.acosh(mp.sin(ar)/mp.sin(a0))-mp.acos(mp.cos(ar)/mp.cos(a0)); big = lambda y: 2*(mp.cos(mp.acos(y)/3) if y <= 1 else mp.cosh(mp.acosh(y)/3)); kap, tm, P = xc/2, big(mp.pi/xc), lambda t: t**3-3*t; eta = mp.acosh(big((2*mp.pi+xc)/xc)/tm)
    t = float(tm)*np.cos(th); lo, hi = (np.full(N, -np.pi), np.full(N, np.pi)) if one else (np.where(t > 1, c.sc, np.where(t < -1, -np.pi, -c.sc)), np.where(t > 1, np.pi, np.where(t < -1, -c.sc, c.sc))); start = c.omega(c.solve(float(kap)*P(t), lo, hi))
    for k in range(N//2):                                                                  # the crossings at Chebyshev points; the other half is their mirror image
        X = kap*P(tm*mp.cos((k+mp.mpf(1)/2)*mp.pi/N)); om.append(polish(lambda x: x-T*mp.asinh(A*mp.sin(x))-X, mp.mpf(float(start[k]))))
    if sigma: om = [x+mp.atan2((1-mp.sin(a0))*mp.sin(x)*mp.cos(x), mp.sin(a0)*mp.cos(x)**2+mp.sin(x)**2) for x in om]
    tab = [mp.cos(j*mp.pi/(2*N)) for j in range(4*N)]; z = {n: 4*mp.fsum(x*tab[n*(2*k+1) % (4*N)] for k, x in enumerate(om))/N for n in range(top-60, top+1, 2)}
    if sigma: q = mp.pi*T/2-mp.atanh(mp.sin(a0)); t = mp.cbrt(q/kap) if one else 2*mp.sinh(mp.asinh(q/(2*kap))/3); return float(eta), [float(mp.asinh(t/tm)), float(cubic_angles(mp.pi+1j*(mp.pi*T-q), kap, tm, one)[0])], float(dominant_exponent(z, mp.mpf(1)))
    return float(eta), [float(cubic_angles(mp.pi+e*xc+1j*mp.pi*T, kap, tm, one)[0]) for e in (-1, 1)], float(dominant_exponent(z, mp.mpf(4)/3 if one else mp.mpf(3)/2))


def trisection_rate_arc(a0d, ard, digits=80, top=141, N=500):
    """sphere, degrees: exponent of the trisection coefficients for sigma that the points with cos(sigma) = infinity predict, and the observed one"""
    mp.mp.dps = digits; a0, ar = mp.mpf(a0d)*mp.pi/180, mp.mpf(ard)*mp.pi/180; c = Curve(0.0, float(a0), float(ar)); T, rho = mp.tan(ar), mp.tan(ar)/mp.tan(a0); xc = T*mp.acosh(mp.sin(ar)/mp.sin(a0))-mp.acos(mp.cos(ar)/mp.cos(a0)); t = (np.arange(N)+.5)*np.pi/N; s1 = float(c.solve(np.array([c.xc]), c.sc, 2*np.pi-c.sc)[0]); sig = []
    for k, x in enumerate(c.solve(c.xc*np.cos(3*t), np.where(t < np.pi/3, c.sc, np.where(t < 2*np.pi/3, -c.sc, -s1)), np.where(t < np.pi/3, s1, np.where(t < 2*np.pi/3, c.sc, -c.sc)))[:N//2]):
        X = xc*mp.cos(3*(k+mp.mpf(1)/2)*mp.pi/N); om = lambda x: x+mp.atan2((mp.sin(a0)-1)*mp.sin(x)*mp.cos(x), mp.cos(x)**2+mp.sin(a0)*mp.sin(x)**2); sig.append(polish(lambda x: om(x)-T*mp.asinh(mp.cot(a0)*mp.sin(om(x)))-X, mp.mpf(float(x))))
    z = {n: 4*mp.fsum(x*mp.cos(n*(k+mp.mpf(1)/2)*mp.pi/N) for k, x in enumerate(sig))/N for n in range(top-60, top+1, 2)}; off = mp.pi*T/2-mp.atanh(mp.sin(a0))
    return float(mp.acosh(mp.sqrt(1+(off/xc)**2))/3), float(dominant_exponent(z, mp.mpf(1)))


def check_rates():
    print("9. Proposition 20: rates of convergence"); mp.mp.dps = 60; lo, hi = 9.0, 0.0; big = lambda y: 2*(mp.cos(mp.acos(y)/3) if y <= 1 else mp.cosh(mp.acosh(y)/3))
    for e in range(-60, 61): x = mp.mpf(10)**(mp.mpf(e)/10); r = big(1+x)/big(x/2); lo, hi = min(lo, r), max(hi, r)
    print("   (a) tau_+/tau_pi for D/xc between 1e-6 and 1e6: from %.6f to %.6f; 2/sqrt 3 = %.6f, cube root of 2 = %.6f" % (lo, hi, 2/mp.sqrt(3), mp.cbrt(2)))
    for a0d, ard, digits, top in ((70, 70, 80, 121), (80, 80, 80, 121), (70, 88.6, 80, 151), (60, 85, 80, 151), (45, 80, 80, 151), (20, 20, 80, 161), (5, 5, 80, 201), (1, 1, 80, 201), (10, 40, 80, 181), (30, 60, 110, 221), (2, 85, 110, 301)):
        eta, near, seen = series_all_rate(a0d, ard, digits, top); want = min([eta]+near, key=lambda v: abs(v-seen)); print("   (a) sphere, a0 = %2d, ar = %4.1f: eta_1 = %.5f, nonreal critical offsets %s, observed exponent %.5f, relative difference from %s %.0e" % (a0d, ard, eta, "eta_2 = %.5f" % near[0] if a0d == ard else "%.5f and %.5f" % tuple(near), seen, "eta_1" if want == eta else "a nonreal one", abs(seen/want-1)), flush=True)
    for a0d, ard in ((10, 40), (20, 20)): eta, near, seen = series_all_rate(a0d, ard, 80, 181, sigma=True); print("   (a) the same for sigma, a0 = %2d, ar = %4.1f: exponents that belong to cos(sigma) = infinity %.5f and %.5f, observed exponent %.5f" % (a0d, ard, near[0], near[1], seen))
    print("   sphere, trisection series for sigma, a0 = 30, ar = 60: exponent predicted from cos(sigma) = infinity %.5f, observed %.5f" % trisection_rate_arc(30, 60)); mp.mp.dps = 60
    ex = []; bd = []
    for a0d, ard in ((70, 88.6), (39, 86.5), (60, 85), (45, 80), (2, 85), (20, 60), (10, 40), (6, 56), (3, 30), (1, 70), (25, 45)): eta, exact, r = trisection_rate(a0d, ard); (ex if exact else bd).extend(r)
    print("   (b), (d) trisection series on the sphere, longitude and isometric latitude: %d pairs with the exact rate, observed/exact - 1 at most %.0e;  %d pairs with a bound, observed exponent/bound between %.4f and %.2f" % (len(ex)//2, max(abs(v-1) for v in ex), len(bd)//2, min(bd), max(bd)))
    mp.mp.dps = 30


def check_series(cases=24):
    print("7. Theorem 18 and Proposition 19: explicit series with coefficients from their integrals (30 digits), eight figures, four coordinates"); mp.mp.dps = 30; rng = np.random.default_rng(9); W = {}

    def record(k, err, last): a, b, n = W.get(k, (0, 0, 0)); W[k] = max(a, err), max(b, last), n+1
    order = list(range(1, 160, 2))
    for i in range(cases):
        f = FIGURES[i % len(FIGURES)]; a0 = mp.mpf(rng.uniform(.6, 1.35)); kind = i % 6
        rho = [1+mp.mpf(10)**rng.uniform(-8, -2), 1-mp.mpf(10)**rng.uniform(-8, -2), mp.mpf(1), mp.mpf(rng.uniform(1.05, 3)), mp.mpf(rng.uniform(3, 8)), mp.mpf(rng.uniform(.2, .95))][kind]
        c = Exact(f, a0, mp.atan(rho*mp.tan(a0)) if rho != 1 else a0); c.rho = rho; x, kap, tm = series_all(c, order, 6); k, m = int(rng.integers(-3, 4)), int(rng.integers(-3, 4)); xi_k = m*c.D+c.D/2*mp.mpf(rng.uniform(-1, 1)); tests = [xi_k-m*c.D]
        if rho > 1 and c.xc < c.D/2: tests += [c.xc, -c.xc]                       # tangency
        for xi in tests+[c.D/2]:
            for r in roots_of_cubic(c, kap, xi):
                if abs(r) > tm*(1+mp.mpf(10)**-20): continue
                th = mp.acos(max(-1, min(1, r/tm))); cs = [mp.cos(n*th) for n in order]; v = {n: mp.fsum(p*q for p, q in zip(x[n], cs)) for n in NAMES}; eps = mp.mpf(10)**-12
                if rho <= 1: want = c.solve(xi, -mp.pi-eps, mp.pi+eps)
                elif abs(abs(r)-1) < mp.mpf(10)**-14: want = mp.sign(r)*c.sc                                                                        # tangency
                else: want = c.solve(xi, *((-c.sc, c.sc) if abs(r) < 1 else (c.sc, mp.pi+eps) if r > 0 else (-mp.pi-eps, -c.sc)))
                record("all, rho near or at 1" if kind < 3 else "all, other rho", max(abs(v[n]-c.coordinate(n)(want)) for n in NAMES), max(abs(x[n][-1]) for n in NAMES))
        c = Exact(f, a0, mp.atan(mp.mpf(rng.uniform(.05, .35))*mp.tan(a0))); xi = mp.mpf(rng.uniform(-9, 9)); m = mp.nint(xi/c.D); r = c.solve(xi-m*c.D, -mp.pi-mp.mpf(".01"), mp.pi+mp.mpf(".01"))+2*mp.pi*m; v, last = series_fourier(c, xi, 100, 14)
        record("Bessel's series", max(abs(v[n]-c.coordinate(n)(r)) for n in NAMES), last)
        c = Exact(f, a0, mp.atan(mp.mpf(1+10**rng.uniform(-6, -.2))*mp.tan(a0))); z, s1 = series_scurve(c, order, 9)
        for u in (1.0, -1.0, rng.uniform(-1, 1)):
            xi = c.xc*mp.mpf(u); r = [s1, -c.sc, -c.sc] if u == 1 else [c.sc, -s1, c.sc] if u == -1 else [c.solve(xi, c.sc, s1), c.solve(xi, -s1, -c.sc), c.solve(xi, -c.sc, c.sc)]
            record("trisection", max(abs(p-c.coordinate(n)(q)) for n in NAMES for p, q in zip(three_crossings(z[n], order, xi, c.xc), r)), max(abs(z[n][-1]) for n in NAMES))
    for k, (a, b, n) in W.items(): print("   %-24s %3d crossings or triples, tangency included: worst error %.0e, largest last term %.0e" % (k+":", n, a, b))
    mp.mp.dps = 50; line = []
    for k in (2, 4, 6):
        a0 = 40*mp.pi/180; c = Exact(WGS84, a0, mp.atan((1+mp.mpf(10)**-k)*mp.tan(a0)), nodes=36); order = list(range(1, 14, 2)); z, s1 = series_scurve(c, order, 5); xi = c.xc*mp.mpf("0.37"); r = [c.solve(xi, c.sc, s1), c.solve(xi, -s1, -c.sc), c.solve(xi, -c.sc, c.sc)]
        e = [max(abs(p-c.arc(q)) for p, q in zip(three_crossings(z["s_g"][:n], order[:n], xi, c.xc), r))*6378137 for n in (1, 2, 3)]; lead = z["s_g"][0]/(2*(1-c.f)*mp.sqrt(2*(c.rho-1)))
        line.append("   WGS84, rho - 1 = 1e-%d: trisection error with 1, 2, 3 terms %.1e, %.1e, %.1e m; z_1 over its closed leading term %.6f" % (k, e[0], e[1], e[2], lead))
    a0 = 40*mp.pi/180; c = Exact(WGS84, a0, a0, nodes=36); c.rho = mp.mpf(1); d = mp.mpf(1)/6378137; line.append("   WGS84, a0 = 40, triple contact: moving the loxodrome by 1 m along the equator moves the crossing by %.1f km, by the law of Remark 1 %.1f km" % (c.arc(c.solve(d, mp.mpf(0), mp.mpf(1)))*6378.137, mp.cbrt(6*d/((1-c.f)*c.sa))*6378.137))
    print("\n".join(line)); mp.mp.dps = 30
    d = [abs(eta_c(Exact(0.0, mp.mpf(a), mp.mpf(b)))-(mp.acosh(mp.cos(b)/mp.cos(a))-mp.tan(b)*mp.acos(mp.sin(b)/mp.sin(a)))) for a, b in ((1.0, .7), (1.3, .2), (.8, .75))]; print("   sphere, integral for eta_c against its closed form: %.0e" % max(d))


def odd_terms(c, x, kap, tm, orders, t, tol):
    """for the roots tau = t tau_pi: number of odd terms after which the Mercator distance stays below tol, the same for the error of sigma against the sum of all terms, and the Mercator distance with all terms"""
    P = (tm*t)**3+(0 if c.rho == 1 else 3*tm*t if c.rho < 1 else -3*tm*t); part = np.cumsum(x*np.cos(np.outer(np.arccos(t), orders)), axis=1); res = np.max(np.abs(c.G(part)-(kap*P)[:, None]), axis=0)/math.hypot(1, c.T); far = np.max(np.abs(part-part[:, -1:]), axis=0)
    last = lambda v: (lambda b: 1 if len(b) == 0 else int(b[-1])+2)(np.nonzero(v > tol)[0]); return last(res), last(far), float(res[-1])


def gauss_nodes_needed(c, kap, tm, x, orders, tol):
    """nodes of one Gauss rule in u, with sigma = pi - pi u^2, after which the coefficients x_n of sigma are correct to tol"""
    for N in (20, 30, 40, 60, 80, 120, 160, 240, 320, 480, 640, 960, 1300, 1800, 2400, 3200):
        y, v = np.polynomial.legendre.leggauss(N); u = (y+1)/2; s = np.pi*(1-u*u); t = np.arccos(np.clip(tau_array(c, kap, c.G(s), s)/tm, -1, 1)); z = 4/(np.pi*orders)*(np.sin(np.outer(orders, t))@(np.pi*u*v))
        if np.max(np.abs(z-x)) < tol: return N
    return None


def special_terms(c, tol, M):
    """terms after which the Mercator distance stays below tol at all sampled offsets, for Bessel's series (rho < 1) or the trisection series (rho > 1), with coefficients from equispaced samples of solved crossings"""
    if c.rho < 1:
        X = (np.arange(M)+.5)*c.D/(2*M); sig = c.solve(X, np.zeros(M), np.full(M, np.pi)); v = sig-2*np.pi/c.D*X; n = np.arange(1, M); b = -2*(np.fft.fft(np.concatenate([v, -v[::-1]]))[n]*np.exp(-1j*np.pi*n/(2*M))).imag/(2*M)
        x = c.D/2*np.linspace(.013, .987, 60); part = (2*np.pi/c.D*x)[:, None]+np.cumsum(b*np.sin(np.outer(2*np.pi*x/c.D, n)), axis=1); want = x
    else:
        t = (np.arange(M)+.5)*np.pi/M; n = np.arange(1, M//2, 2); s1 = float(c.solve(np.array([c.xc]), c.sc, 2*np.pi-c.sc)[0]); sig = c.solve(c.xc*np.cos(3*t), np.where(t < np.pi/3, c.sc, np.where(t < 2*np.pi/3, -c.sc, -s1)), np.where(t < np.pi/3, s1, np.where(t < 2*np.pi/3, c.sc, -c.sc)))
        z = (np.fft.fft(np.concatenate([sig, sig[::-1]]))[n]*np.exp(-1j*np.pi*n/(2*M))).real/M; th = np.linspace(0, np.pi, 41); ang = np.concatenate([(th+2*np.pi*j)/3 for j in range(3)]); part = np.cumsum(z*np.cos(np.outer(ang, n)), axis=1); want = np.tile(c.xc*np.cos(th), 3)
    res = np.max(np.abs(c.G(part)-want[:, None]), axis=0)/math.hypot(1, c.T); bad = np.nonzero(res > tol)[0]; return 1 if len(bad) == 0 else int(bad[-1])+2


def check_series_bulk(cases=100, M=2048, tol=1e-12):
    print("8. Theorem 18 in double precision, coefficients from their integrals: odd terms until the Mercator distance cos(ar) |G - xi_k| stays below %.0e" % tol); rng = np.random.default_rng(10)
    ratios = (.1, .25, .5, .9, .99, .999999, 1.0, 1.000001, 1.01, 1.1, 2.0, 4.0, 16.0); print("   WGS84, rho = "+" ".join("%.7g" % r for r in ratios)+", 401 roots each")
    for a in (60, 40, 20, 10, 5):
        got = []; nodes = []; n = np.arange(1, 700, 2)
        for r in ratios:
            c = Curve(WGS84, a*DEG, math.atan(r*math.tan(a*DEG))); c.rho = r; x, kap, tm = series_all_double(c, n, 700); got.append(odd_terms(c, x, kap, tm, n, np.linspace(-1, 1, 401), tol)); k = got[-1][0]; nodes.append(gauss_nodes_needed(c, kap, tm, x[:k], n[:k], tol))
        print("      a0 = %2d: odd terms %d to %d (%s), by the error of sigma %d to %d, distance with all terms at most %.0e; nodes of one Gauss rule for these coefficients: %d to %d" % (a, min(g[0] for g in got), max(g[0] for g in got), " ".join(str(g[0]) for g in got), min(g[1] for g in got), max(g[1] for g in got), max(g[2] for g in got), min(nodes), max(nodes)), flush=True)
    print("   WGS84, a0 = 40, Bessel's series, rho = .5 .7 .9 .97: terms "+" ".join(str(special_terms(Curve(WGS84, 40*DEG, math.atan(r*math.tan(40*DEG))), tol, M)) for r, M in ((.5, 512), (.7, 1024), (.9, 2048), (.97, 8192)))+";  trisection series, rho = 1.001 1.01 1.1 2 4 8: odd terms "+" ".join(str(special_terms(Curve(WGS84, 40*DEG, math.atan(r*math.tan(40*DEG))), tol, 2048)) for r in (1.001, 1.01, 1.1, 2, 4, 8)), flush=True)
    for f in FIGURES:
        need = {0: [], 1: []}; final = 0.0; n = np.arange(1, 1400 if f == .7 else 500, 2); panels = 1400 if f == .7 else 600
        for i in range(cases):
            a0 = rng.uniform(.1, 1.45); up = i % 2; rho = 1+10**rng.uniform(-6, 1) if up else 1-10**rng.uniform(-6, -.05); c = Curve(f, a0, math.atan(rho*math.tan(a0))); x, kap, tm = series_all_double(c, n, panels); k, _, v = odd_terms(c, x, kap, tm, n, np.r_[1.0, rng.uniform(-1, 1, 20)], tol); need[up].append(k); final = max(final, v)
        print("   f = %8.5f: %d pairs with rho > 1, median %d, 95%% within %d, most %d;  %d pairs with rho < 1, median %d, 95%% within %d, most %d;  distance with all terms at most %.0e" % ((f,)+sum(((len(need[u]), np.median(need[u]), np.percentile(need[u], 95), max(need[u])) for u in (1, 0)), ())+(final,)), flush=True)
    t = (np.arange(M)+.5)*np.pi/M; n = np.arange(1, M//2, 2); every = []                                                      # the trisection series, coefficients from equispaced samples of solved crossings
    for f in FIGURES:
        for _ in range(cases):
            a0 = rng.uniform(.1, 1.45); c = Curve(f, a0, math.atan((1+10**rng.uniform(-3, 1))*math.tan(a0)))
            s1 = float(c.solve(np.array([c.xc]), c.sc, 2*np.pi-c.sc)[0]); lo = np.where(t < np.pi/3, c.sc, np.where(t < 2*np.pi/3, -c.sc, -s1)); hi = np.where(t < np.pi/3, s1, np.where(t < 2*np.pi/3, c.sc, -c.sc)); sig = c.solve(c.xc*np.cos(3*t), lo, hi)
            z = (np.fft.fft(np.concatenate([sig, sig[::-1]]))[n]*np.exp(-1j*np.pi*n/(2*M))).real/M; th = rng.uniform(0, np.pi, 6); ang = np.concatenate([(th+2*np.pi*j)/3 for j in range(3)]); part = np.cumsum(z*np.cos(np.outer(ang, n)), axis=1)
            res = np.max(np.abs(c.G(part)-np.tile(c.xc*np.cos(th), 3)[:, None]), axis=0)/math.hypot(1, c.T); bad = np.nonzero(res > tol)[0]; every.append((1 if len(bad) == 0 else int(bad[-1])+2, f, a0, c.rho, float(res[-1])))
    k = [e[0] for e in every]; late = [e for e in every if e[0] > len(n)]; print("   Proposition 19(b), %d pairs, 18 crossings each: median %d, 95%% within %d; pairs that need more than %d odd terms: %s" % (len(k), np.median(k), np.percentile(k, 95), len(n), "; ".join("f = %.1f, a0 = %.3f, rho = %.2f, distance with all terms %.0e" % e[1:] for e in late) or "none"))


def check_example():
    print("11. Section 4.2: Cape Town (33.9 S, 18.4 E) to Tokyo (35.7 N, 139.7 E) on WGS84; the two cities are crossings known in advance")
    from geographiclib.geodesic import Geodesic
    geo = Geodesic.WGS84; a, f = geo.a, geo.f; e = math.sqrt(f*(2-f)); psi = lambda p: math.asinh(math.tan(p))-e*math.atanh(e*math.sin(p)); A, B = (-33.9, 18.4), (35.7, 139.7); g = geo.Inverse(*A, *B); line = geo.InverseLine(*A, *B)
    T = (B[1]-A[1])*DEG/(psi(B[0]*DEG)-psi(A[0]*DEG)); az, be = g["azi1"]*DEG, math.atan((1-f)*math.tan(A[0]*DEG)); a0 = math.asin(math.cos(be)*math.sin(az)); s1 = math.atan2(math.sin(be), math.cos(az)*math.cos(be))
    mp.mp.dps = 30; c = Exact(f, mp.mpf(a0), mp.atan(mp.mpf(T))); node = A[1]*DEG-float(c.Lam(mp.mpf(s1))); xi = A[1]*DEG-T*psi(A[0]*DEG)-node; order = list(range(1, 40, 2)); z = series_scurve(c, order, 9)[0]["s_g"]; th = mp.acos(xi/c.xc); start = c.arc(mp.mpf(s1))

    # the third crossing without the theory: bisection of the loxodrome equation along GeographicLib's geodesic
    def F(s): p = line.Position(s, Geodesic.STANDARD | Geodesic.LONG_UNROLL); return (p["lon2"]-A[1])*DEG-T*(psi(p["lat2"]*DEG)-psi(A[0]*DEG))
    lo, hi = .2*g["s12"], .8*g["s12"]
    for _ in range(200): m = .5*(lo+hi); lo, hi = (lo, m) if F(lo)*F(m) <= 0 else (m, hi)
    p = line.Position(lo, Geodesic.STANDARD | Geodesic.LONG_UNROLL); want = {1: 0.0, 2: lo, 0: g["s12"]}
    print("   geodesic %.3f km, a0 %.6f, bearing %.6f, rho %.6f, sc %.6f, D %.6f, xc %.6f, xi %.6f, crossings on the sheet %d" % (g["s12"]/1e3, a0/DEG, math.atan(T)/DEG, c.rho, c.sc/DEG, c.D/DEG, c.xc/DEG, xi/DEG, count_formula(c, xi)))
    print("   third crossing by bisection: %.6f km from Cape Town, latitude %.6f, longitude %.6f;  theta %.6f degrees" % (lo/1e3, p["lat2"], p["lon2"], th/DEG)); print("   coefficients of s_g in km: "+", ".join("z_%d = %.6f" % (n, float(q)*a/1e3) for n, q in zip(order[:8], z))+", "+", ".join("z_%d = %.2e" % (order[i], float(z[i])*a/1e3) for i in (8, 9)))
    for K in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20): s = [mp.fsum(q*mp.cos(n*(th+2*mp.pi*j)/3) for n, q in zip(order[:K], z[:K])) for j in range(3)]; print("   %2d terms: error in meters at Cape Town %9.1e, at the third crossing %9.1e, at Tokyo %9.1e" % ((K,)+tuple(float(s[j]-start)*a-want[j] for j in (1, 2, 0))))


# ---------------------------------------------------------------- the crossing curve
class CrossingCurve:
    """v^2 = (1 - c^2)(k0 - k1 c^2) with c = cos(sigma) and v = w sin(sigma), for complex offsets"""

    def __init__(s, f, a0, ar): e2 = f*(2-f); s.f, s.sa, s.ca, s.T = f, math.sin(a0), math.cos(a0), math.tan(ar); s.rho, s.k0, s.k1 = s.T*s.ca/s.sa, 1-e2*s.sa**2, e2*s.ca**2

    def S(s, c): return (1-c*c)*(s.k0-s.k1*c*c)

    def dS(s, c): return -2*c*(s.k0-s.k1*c*c)-2*s.k1*c*(1-c*c)

    def differential(s, c, v):
        """coefficient of dc in the crossing differential dG"""
        return -v*s.sa*(1-s.rho*c)/((1-c*c)*(s.sa**2+(s.ca*c)**2))

    def rates(s, c, v): q = -(s.sa**2+(s.ca*c)**2)/((s.k0-s.k1*c*c)*s.sa*(1-s.rho*c)); return v*q, s.dS(c)/2*q

    def _step(s, c, v, h):
        a1, b1 = s.rates(c, v); a2, b2 = s.rates(c+h*a1/2, v+h*b1/2); a3, b3 = s.rates(c+h*a2/2, v+h*b2/2); a4, b4 = s.rates(c+h*a3, v+h*b3); return c+h*(a1+2*a2+2*a3+a4)/6, v+h*(b1+2*b2+2*b3+b4)/6

    def carry(s, c, v, path, tol=1e-10):
        """continue branches along a polygon of offsets: Runge-Kutta steps with step doubling, after each of which v is replaced by the square root of S(c) next to it"""
        for a, b in zip(path[:-1], path[1:]):
            z, h, d = 0.0, .25, b-a
            while z < 1-1e-13:
                h = min(h, 1-z); c1, v1 = s._step(c, v, h*d); c2, v2 = s._step(*s._step(c, v, h*d/2), h*d/2); err = float(np.max(np.abs(c1-c2)/(1+np.abs(c2))+np.abs(v1-v2)/(1+np.abs(v2))))
                if not err < tol and h > 1e-10: h /= 2; continue
                c, v = c2+(c2-c1)/15, v2+(v2-v1)/15; k = np.abs(v) > 1e-3; v[k] *= np.sqrt(s.S(c[k])/v[k]**2); z += h; h *= 1.7 if err < tol/40 else 1
        return c, v

    def offset(s, path):
        """offset G at the end of a polygon in the sigma plane that starts at the node, with w continued from its positive value"""
        x, q = np.polynomial.legendre.leggauss(600); tot, last = 0j, cmath.sqrt(s.k0-s.k1)
        for a, b in zip(path[:-1], path[1:]):
            c = np.cos(a+(b-a)*(x+1)/2); w = np.sqrt((s.k0-s.k1*c*c).astype(complex))
            for i in range(len(w)):
                if abs(w[i]+last) < abs(w[i]-last): w[i] = -w[i]
                last = w[i]
            tot += np.sum(q*w*s.sa*(1-s.rho*c)/(s.sa**2+(s.ca*c)**2))*(b-a)/2
        return complex(tot)


def check_residues(cases=300):
    print("12. Lemma 22: residues of the crossing differential, +-(i +- T)/2 at the four points with cos(beta) = 0 and +-e T at the two points over c = infinity"); rng = np.random.default_rng(6); worst = far = same = 0.0; u = np.exp(2j*np.pi*np.arange(256)/256)
    for _ in range(cases):
        f = rng.choice(FIGURES); p = CrossingCurve(f, rng.uniform(.1, 1.45), rng.uniform(.1, 1.45))
        for s2 in (1, -1):
            c0 = 1j*s2*p.sa/p.ca; r = 1e-3*abs(c0); c = c0+r*u
            for s1 in (1, -1): v = np.sqrt(p.S(c)); v = v*np.where((v*s1).real > 0, 1, -1); worst = max(worst, abs(np.mean(p.differential(c, v)*r*u)-s1*s2*(1j+s2*p.T)/2)/abs(1j+p.T))
        if f: c = 1e4*u; v = cmath.sqrt(p.k1)*c*c*np.sqrt((1-1/c**2)*(1-p.k0/p.k1/c**2)); q = np.mean(p.differential(c, v)*c); e = cmath.sqrt(f*(2-f)); far = max(far, min(abs(q-e*p.T), abs(q+e*p.T))/(1+p.T))
        t = p.sa/p.ca; c = rng.uniform(-2, 2, 20)+1j*rng.uniform(-2, 2, 20); y = (c-1j*t)/(c+1j*t); a0, ar = math.asin(p.sa), math.atan(p.T); rate = 2j*t/((c+1j*t)**2*y*p.differential(c, np.sqrt(p.S(c)+0j)))
        phi = -4*math.cos(ar)**2*(1-y)**2*(1-2*math.cos(2*a0)*y+y*y)/((cmath.exp(-1j*ar)-cmath.exp(1j*ar)*y)**2*(1-(2-4*f*(2-f)*p.sa**2)*y+y*y)); same = max(same, np.max(abs(rate**2/phi-1)))
    print("   %d random pairs on eight figures: worst relative difference %.0e at the finite points, %.0e over infinity, %.0e in the equation for y = (c - i tan a0)/(c + i tan a0) in the proof of Lemma 23" % (cases, worst, far, same))


def check_monodromy(want=24, r=1e-5):
    print("13. Theorem 11: how the crossings are permuted when the complex offset runs once around a critical value; cycle lengths, one entry per loop"); far = lambda c, v, x, y: np.abs(c-x)/(1+np.abs(x))+np.abs(v-y)/(1+np.abs(y))
    lo, hi, total = 1e-3, 1.2, 0
    for _ in range(200): m = .5*(lo+hi); lo, hi = (m, hi) if critical_sphere(m, 80*DEG) > math.pi else (lo, m)                # bearing 80 degrees with xc = pi
    for f, a0, ar, note in ((0.0, .6, .95, ""), (0.0, .95, .6, ""), (0.0, lo, 80*DEG, "xc = pi, two tangencies at one offset"), (0.0, .8, .8, "triple contact"), (WGS84, .6, .95, ""), (.3, .6, .95, ""), (.3, .95, .45, ""), (-.5, .7, 1.0, ""), (.3, .8, .8, "triple contact")):
        p = CrossingCurve(f, a0, ar); x0 = .37+.41j; periods = (math.pi*(1+1j*p.T), math.pi*(1-1j*p.T)); q = 1/p.rho; zeros = []
        if abs(q-1) < 1e-12: zeros.append(("tangency", 0j))
        else: x = p.offset([0, cmath.acos(q)] if q < 1 else [0, .4, .4+1j*math.acosh(q), 1j*math.acosh(q)]); zeros += [("tangency", x), ("tangency", -x)]
        if f: z0 = cmath.acos(cmath.sqrt(p.k0/p.k1)); zeros += [("w = 0", p.offset([0, z0])), ("w = 0", p.offset([0, math.pi/2-.3, math.pi/2+.3, math.pi-z0]))]
        loops = []
        for kind, v0 in zeros:
            for i, j in ((0, 0), (1, 0), (0, 1)): t = v0+i*periods[0]+j*periods[1]; n = (x0-t)/abs(x0-t); near = t+r*n; loops.append((kind, [x0, near]+[t+r*n*cmath.exp(2j*math.pi*k/32) for k in range(1, 33)]+[x0]))
        c, v = p.carry(np.array([-1+0j]), np.array([0j]), [p.offset([0, math.pi]), 2+1j, x0])
        old = 0
        while old < len(c) < want:                                             # collect branches by following the loops from the branches found last
            nc, nv, old = c[old:], v[old:], len(c)
            for _, L in loops:
                for a, b in zip(*p.carry(nc, nv, L)):
                    if np.min(far(a, b, c, v)) > 1e-5 and len(c) < want: c, v = np.r_[c, a], np.r_[v, b]
        seen = {"tangency": {}, "w = 0": {}}; total += len(loops)
        for kind, L in loops:
            C, W = p.carry(c, v, L); done, lengths = set(), []
            for i in np.nonzero(far(C, W, c, v) > 1e-5)[0]:
                if i in done: continue
                a, b, n = c[i:i+1], v[i:i+1], 0
                while n < 12:
                    a, b = p.carry(a, b, L); n += 1; k = int(np.argmin(far(a, b, c, v)))
                    if far(a, b, c, v)[k] < 1e-5: done.add(k)
                    if far(a, b, c[i:i+1], v[i:i+1])[0] < 1e-5: break
                lengths.append(n)
            key = "+".join(map(str, sorted(lengths))) or "none met"; seen[kind][key] = seen[kind].get(key, 0)+1
        print("   f = %8.5f, a0 = %.2f, ar = %.2f, rho = %.2f: %2d branches; around tangencies %s%s%s" % (f, a0, ar, p.rho, len(c), seen["tangency"], ", around zeros of w %s" % seen["w = 0"] if f else "", "   ("+note+")" if note else ""), flush=True)
    print("   %d loops in all" % total)


def follow(o, z, L, A, T, slope):
    """the solution omega of sinh((omega - xi)/T) = A sin(omega) at xi = z + L that leaves the double root o at xi = z with the given slope in s, where xi = z + L s^2: Runge-Kutta steps of its differential equation, doubled in number until the equation holds at the end"""
    def rate(s, w): q = cmath.cosh((w-z-L*s*s)/T); return 2*L*s*q/(q-A*T*cmath.cos(w)) if s else slope
    N = max(600, int(120*abs(L)/min(1, T)))
    while True:
        w, h = o, 1/N
        for k in range(N): s = k*h; a = rate(s, w); b = rate(s+h/2, w+h/2*a); c = rate(s+h/2, w+h/2*b); w += h/6*(a+2*b+2*c+rate(s+h, w+h*c))
        if abs(cmath.sinh((w-z-L)/T)-A*cmath.sin(w)) < 1e-8*(1+abs(A*cmath.sin(w))): return w
        N *= 2


def small_permutations(a0, ar, x0, reach):
    """sphere: the permutations g of Appendix G.  Over every critical value within reach of x0, the branches that meet there are traced along the segment to x0 as solutions omega of sinh((omega - xi)/T) = A sin(omega)"""
    A, T = 1/math.tan(a0), math.tan(ar); ps, om = cmath.acosh(math.sin(ar)/math.sin(a0)), cmath.acos(math.cos(ar)/math.cos(a0)); ps, om = next((s*ps, t*om) for s in (1, -1) for t in (1, -1) if abs(cmath.sinh(s*ps)-A*cmath.sin(t*om)) < 1e-9 and abs(cmath.cosh(s*ps)-A*T*cmath.cos(t*om)) < 1e-9)
    size = reach+abs(x0)+abs(om-T*ps); pts, over = [], {}

    def name(o):
        for i, q in enumerate(pts):
            if abs(q-o) < 1e-6: return i
        pts.append(o); return len(pts)-1
    for s in (1, -1):
        for m in range(-int(size/math.pi)-2, int(size/math.pi)+3):
            for n in range(-int(size/math.pi/T)-2, int(size/math.pi/T)+3):
                p, o = s*ps+1j*math.pi*n, s*om+math.pi*m; z = o-T*p
                if (m-n) % 2 or abs(z-x0) >= reach: continue
                ch, sh = cmath.cosh(p), cmath.sinh(p); curv = T*(A*cmath.sin(o)/ch+A*cmath.cos(o)*sh*A*cmath.cos(o)/ch**3); L = x0-z; ends = [name(follow(o, z, L, A, T, side*cmath.sqrt(2*L/curv))) for side in (1, -1)]
                over.setdefault((round(z.real, 5)+0.0, round(z.imag, 5)+0.0), []).append(tuple(ends))
    return list(over.values()), len(pts)


def group_order(gens, n, trials=50):
    """random Schreier-Sims; the result never exceeds the true order"""
    mul = lambda p, q: tuple(q[i] for i in p); e = tuple(range(n)); rnd = random.Random(0); base, S, orbit = [], [], []

    def inverse(p): r = [0]*n; [r.__setitem__(j, i) for i, j in enumerate(p)]; return tuple(r)

    def spread(i):
        T, queue, g = {base[i]: e}, [base[i]], [x for L in S[i:] for x in L]
        for x in queue:
            for h in g:
                if h[x] not in T: T[h[x]] = mul(T[x], h); queue.append(h[x])
        orbit[i] = T

    def put(g):
        i = 0
        while i < len(base) and g[base[i]] in orbit[i]: g = mul(g, inverse(orbit[i][g[base[i]]])); i += 1
        if g == e: return False
        if i == len(base): base.append(next(k for k in range(n) if g[k] != k)); S.append([]); orbit.append({})
        S[i].append(g)
        for j in range(i, -1, -1): spread(j)
        return True
    for g in gens: put(g)
    quiet = 0
    while quiet < trials:
        g = e
        for _ in range(80): g = mul(g, rnd.choice(gens))
        quiet = 0 if put(g) else quiet+1
    return math.prod(len(t) for t in orbit)


def check_groups():
    print("14. Theorem 11(c): pairs on the sphere at which two tangencies share every critical offset, and the group that loops around single critical offsets generate"); x0 = .3712+.4345j

    def eta(a0, ar): return math.acosh(math.cos(ar)/math.cos(a0))-math.tan(ar)*math.acos(math.sin(ar)/math.sin(a0))
    for name, deg, target, reach, h in (("xc = pi", 70, math.pi, 22, critical_sphere), ("xc = pi", 60, math.pi, 16, critical_sphere), ("xc = 2 pi", 75, 2*math.pi, 20, critical_sphere), ("eta_c = pi T", 20, math.pi*math.tan(20*DEG), 8, eta), ("eta_c = 2 pi T", 20, 2*math.pi*math.tan(20*DEG), 8, eta)):
        ar = deg*DEG; lo, hi = (1e-4, ar-1e-9) if h is critical_sphere else (math.pi/2-1e-9, ar+1e-9)
        for _ in range(200): m = .5*(lo+hi); lo, hi = (m, hi) if h(m, ar) > target else (lo, m)
        cycles, n = small_permutations(lo, ar, x0, reach); gens = []
        for v in cycles:
            p = list(range(n))
            for a, b in v: p[a], p[b] = p[b], p[a]
            gens.append(tuple(p))
        print("   %-15s ar = %d, a0 = %.3f: %2d critical values with %s transpositions each, %2d branches, order of the group over n!/2: %.6f" % (name+",", deg, lo/DEG, len(cycles), "/".join(map(str, sorted({len(v) for v in cycles}))), n, group_order(gens, n)/(math.factorial(n)//2)), flush=True)


# ---------------------------------------------------------------- arithmetic
def tangency_gap(m, p1, p2, l2, pr, lr, br):
    """how far, in degrees of longitude, the loxodrome of bearing br through (pr, lr) must be shifted to touch the great circle through (p1, 0) and (p2, l2), for br > a0; m is numpy or mpmath"""
    d = m.pi/180; sn, cs, tn = m.sin, m.cos, m.tan; y, x, z = -cs(p1*d)*sn(p2*d), sn(p1*d)*0-sn(p1*d)*cs(p2*d)*sn(l2*d), cs(p1*d)*cs(p2*d)*sn(l2*d); y = y+sn(p1*d)*cs(p2*d)*cs(l2*d)
    if m is np: k = np.sign(z); h, at2, ac, ach, ash, rnd = np.hypot, np.arctan2, np.arccos, np.arccosh, np.arcsinh, np.rint
    else: k = m.sign(z); h, at2, ac, ach, ash, rnd = m.hypot, m.atan2, m.acos, m.acosh, m.asinh, m.nint
    x, y, z = k*x, k*y, k*z; flat = h(x, y); r = h(flat, z); node = at2(x, -y); T = tn(br*d); xc = T*ach(sn(br*d)*r/z)-ac(cs(br*d)*r/flat); xi = lr*d-T*ash(tn(pr*d))-node
    return [abs(v-rnd(v))*360 for v in ((xi-xc)/(2*m.pi), (xi+xc)/(2*m.pi))]


def check_arithmetic(random_pairs=40, size=10**6):
    print("15. Theorem 12(b): whole-degree data on the sphere, how close a loxodrome comes to tangency"); ph = np.arange(-89, 90); ps = np.arcsinh(np.tan(ph*DEG)); best = 9.0; triv = n = 0; ar = np.arange(1, 90); Tr = np.tan(ar*DEG)
    for g in range(0, 90):
        for z in range(1, 90):
            sa = math.cos(g*DEG)*math.sin(z*DEG); ca = math.hypot(math.cos(z*DEG), math.sin(z*DEG)*math.sin(g*DEG)); s1 = math.atan2(math.sin(g*DEG), math.cos(z*DEG)*math.cos(g*DEG)); o1 = math.atan2(sa*math.sin(s1), math.cos(s1)); q = sa/ca/Tr; k = np.abs(q) < 1-1e-9; T, r, th = Tr[k], ar[k], np.arccos(q[k])
            for sg in (1, -1):
                l = ((np.arctan2(sa*np.sin(sg*th), np.cos(th))-o1)[:, None]-T[:, None]*(np.arctanh(ca*np.sin(sg*th))[:, None]-ps[None, :]))/DEG; gap = np.abs(l-np.rint(l)); n += gap.size; t = (ph[None, :] == g) & (r[:, None] == z) & (np.abs(l) < 1e-6); triv += int(t.sum()); gap[t] = 9
                if gap.size: best = min(best, float(gap.min()))
    print("   %d configurations: %d tangencies, all at the loxodrome's own origin; closest other approach %.1e degrees of longitude" % (n, triv, best))
    rng = np.random.default_rng(15); done = touch = 0; close = 9.0; mp.mp.dps = 50
    for i in range(random_pairs):                                               # in every other batch the loxodrome starts at one of the two points
        p1, p2, pr = rng.integers(-89, 90, (3, size)); l2, lr = rng.integers(1, 360, (2, size)); br = rng.integers(1, 90, size)
        if i % 2: pr, lr = p1, 0*lr
        k = (l2 != 180) & ((p1 != 0) | (p2 != 0)); v = [q[k] for q in (p1, p2, l2, pr, lr, br)]; f = [q*1.0 for q in v]
        a = np.sin(f[0]*DEG), np.sin(f[1]*DEG), np.cos(f[0]*DEG), np.cos(f[1]*DEG); up = a[2]*a[3]*abs(np.sin(f[2]*DEG)); side = np.sqrt((a[2]*a[1]-a[0]*a[3]*np.cos(f[2]*DEG))**2+(a[0]*a[3]*np.sin(f[2]*DEG))**2)
        k = up/np.hypot(up, side) < np.sin(f[5]*DEG)-1e-12; f, v = [q[k] for q in f], [q[k] for q in v]; done += k.sum(); gap = np.minimum(*tangency_gap(np, *f)); good = gap > 1e-8; close = min(close, float(gap[good].min()))
        for j in np.nonzero(~good)[0]:                                          # these are decided in 50 digits
            w = [mp.mpf(int(q[j])) for q in v]; g = min(tangency_gap(mp, *w))
            if g > mp.mpf(10)**-40: close = min(close, float(g)); continue
            d = mp.pi/180; n = mp.matrix([-mp.sin(w[0]*d)*mp.cos(w[1]*d)*mp.sin(w[2]*d), mp.sin(w[0]*d)*mp.cos(w[1]*d)*mp.cos(w[2]*d)-mp.cos(w[0]*d)*mp.sin(w[1]*d), mp.cos(w[0]*d)*mp.cos(w[1]*d)*mp.sin(w[2]*d)]); P = [mp.cos(w[3]*d)*mp.cos(w[4]*d), mp.cos(w[3]*d)*mp.sin(w[4]*d), mp.sin(w[3]*d)]
            t = [-mp.sin(w[3]*d)*mp.cos(w[4]*d)*mp.cos(w[5]*d)-mp.sin(w[4]*d)*mp.sin(w[5]*d), -mp.sin(w[3]*d)*mp.sin(w[4]*d)*mp.cos(w[5]*d)+mp.cos(w[4]*d)*mp.sin(w[5]*d), mp.cos(w[3]*d)*mp.cos(w[5]*d)]; assert max(abs(sum(a*b for a, b in zip(n, q))) for q in (P, t)) < mp.mpf(10)**-40; touch += 1
    print("   circles through two points: %d random configurations with a0 < bearing: %d tangencies at the loxodrome's own origin and none elsewhere; closest other approach %.1e degrees of longitude" % (done, touch, close)); mp.mp.dps = 15
    print("   the 45 degree loxodrome from (0, 0) meets the antimeridian where tan(45 + phi/2) = %.12f, and exp(pi) = %.12f" % (math.tan(math.pi/4+math.atan(math.sinh(math.pi))/2), math.exp(math.pi)))
    N = 298257223563; v = (2*N-10**9)*10**9; r = math.isqrt(v); print("   WGS84: e^2 = %d/%d^2, numerator a perfect square: %s" % (v, N, r*r == v))


def check_dromic(pairs=5000):
    print("16. Theorem 2(c): the count formula against dromic's own enumeration over one full great circle")
    try: from dromic import Ellipsoid
    except ImportError: print("   dromic is not installed, check skipped"); return
    rng = np.random.default_rng(13); E0 = Ellipsoid(1.0e6, 0.0); wrong = n = top = 0
    for _ in range(pairs):
        lg, zg, lr, zr, dl = rng.uniform(-85, 85), rng.uniform(-179, 179), rng.uniform(-85, 85), rng.uniform(-179, 179), rng.uniform(-180, 180); T = math.tan(zr*DEG)
        sa = math.cos(lg*DEG)*math.sin(zg*DEG); a0 = math.asin(abs(sa)); ar = math.atan(abs(T)); xc = critical_sphere(a0, ar) if a0 < ar else 0.0
        s1 = math.atan2(math.sin(lg*DEG), math.cos(zg*DEG)*math.cos(lg*DEG)); node = -math.atan2(sa*math.sin(s1), math.cos(s1)); xi = dl*DEG-node-T*math.asinh(math.tan(lr*DEG))
        if T*sa < 0: xi -= math.pi                                             # the equatorial reflection moves the node by half a revolution
        up, dn = (xi+xc)/(2*math.pi), (xi-xc)/(2*math.pi)
        if xc and min(abs(up-round(up)), abs(dn-round(dn))) < 1e-6: continue      # closer to tangency than the enumeration resolves
        N = 1+2*(math.floor(up)-math.ceil(dn)+1) if xc else 1; h = len(E0.geodesic_rhumb_intersections_within(lg, 0.0, zg, lr, dl, zr, 2*math.pi*1.0e6*(1-1e-12), max_hits=50000)[0]); wrong += h != N; n += 1; top = max(top, N)
    print("   %d random pairs, counts up to %d, formula and enumeration differ in %d" % (n, top, wrong))


# ---------------------------------------------------------------- crossings from fixed samples
def quarter(a0):
    """length l0 = log cot(a0/4) of a quarter turn in the coordinate u with tan((pi/2 - sigma)/2) = tan(a0/2) sinh u"""
    return math.log(1/math.tan(a0/4))


def windows(a0, parts):
    """centers u0 of the windows that divide the half revolution |u| <= l0, and their common length"""
    l = quarter(a0)/parts
    return [sign*(i+.5)*l for i in range(parts) for sign in (1, -1)], l


def disc(f):
    """radius R of the disc |t| < R in Theorem 8, which is the same for all geodesics and all windows"""
    e = math.sqrt(max(0, f*(2-f))); return math.sqrt((1-e)/(1+e))


class Strip:
    """Lambda and psi for complex arcs in the strip -pi/2 < Re sigma < 3 pi/2, integrated along vertical lines"""

    def __init__(s, f, a0):
        s.f, s.e2, s.a0, s.sa, s.ca = f, f*(2-f), a0, math.sin(a0), math.cos(a0); s.e = math.sqrt(abs(s.e2)); s.y0 = math.atanh(s.sa)
        s.yw = math.asinh(math.sqrt(1-s.e2)/(s.e*s.ca)) if f > 0 else math.asinh(math.sqrt(s.sa**2-1/s.e2)/s.ca) if f < 0 else math.inf                      # w = 0 at i yw for f > 0 and at pi/2 + i yw for f < 0
        s.x, s.wt = np.polynomial.legendre.leggauss(6); s.q0 = math.acos(s.e) if f > 0 else math.pi/2                                                                              # half the width of the strip in Theorem 7

    def rates(s, z): c = np.cos(z); c2 = s.sa**2+(s.ca*c)**2; w = np.sqrt(1-s.e2*c2+0j); return w*s.sa/c2, w*s.ca*c/c2

    def line(s, x, extra=2.0):
        """heights y and the values of Lambda and psi at x + i y, integrated upward from the real axis, with small steps near the singular points"""
        top = max(s.y0, s.yw if s.f else 0)+extra; ys = [np.linspace(0, top, 1200)]; near = lambda *p: max(1e-6, min(abs(x-q*math.pi) for q in p))
        for c, d in ((s.y0, near(-.5, .5, 1.5)), (s.yw, near(0, 1) if s.f > 0 else near(-.5, .5, 1.5))):
            if c < top: g = np.geomspace(d/50, top, 400); ys += [c+g[c+g < top], c-g[c-g > 0]]
        ys = np.unique(np.concatenate(ys)); ys = ys[np.r_[True, np.diff(ys) > 1e-13]]; h = x/40; z = (np.arange(40)[:, None]+(s.x+1)/2)*h; v0 = [(r.real@s.wt).sum()*h/2 for r in s.rates(z+0j)]; h = np.diff(ys); r = s.rates(x+1j*(ys[:-1, None]+(s.x+1)/2*h[:, None]))
        return (ys,)+tuple(v+1j*np.r_[0, np.cumsum((q@s.wt)*h/2)] for v, q in zip(v0, r))

    def inside(s, z):
        """whether the arc z belongs to the domain of Theorem 7"""
        return abs(np.arcsinh(np.tan((math.pi/2-z)/2)/math.tan(s.a0/2)).imag) < s.q0

    def tau_line(s, T, x):
        """heights, the variable tau in units of sqrt|zeta| on the vertical line through the real arc x, continued from its real value, and the number of roots of the cubic equation in the first quadrant"""
        ys, L, P = s.line(x); rho = T*s.ca/s.sa; sign = -1 if rho > 1 else 1; sc = math.acos(1/rho) if rho > 1 else 0; q, w = np.polynomial.legendre.leggauss(200); q = (1-q)/2
        if rho > 1: z = sc*(1-q*q); a, b = s.rates(z+0j); kap = -((a-T*b).real*sc*q*w).sum()/2
        else: yc = min(math.acosh(1/rho), s.yw if s.f > 0 else math.inf); y = yc*(1-q*q); a, b = s.rates(1j*y); kap = ((a-T*b).real*yc*q*w).sum()/2
        g = (L-T*P)/kap; r = np.roots([1, 0, 3*sign, -g[0].real]); r = np.sort(r[abs(r.imag) < 1e-7*(1+abs(r))].real); t = np.empty(len(ys), complex); count = np.zeros(len(ys), int); t[0] = r[0] if len(r) == 1 or x < -sc else r[2] if x > sc else r[1]
        for i in range(1, len(ys)):
            u = (g[i]/2+np.sqrt(g[i]**2/4+sign+0j)); u = (u if abs(u) > 1e-9*abs(g[i]) else g[i]-u)**(1/3); r = np.array([u*z-sign/(u*z) for z in (1, cmath.exp(2j*math.pi/3), cmath.exp(-2j*math.pi/3))])
            t[i] = r[np.argmin(abs(r-t[i-1]-((t[i-1]-t[i-2])*(ys[i]-ys[i-1])/(ys[i-1]-ys[i-2]) if i > 1 else 0)))]; count[i] = ((r.real > 0) & (r.imag > 0)).sum()
        return ys, t, count


def check_real_values():
    print("17. Theorem 7: the variable tau is real only on the real axis, and one root of the cubic equation lies in the first quadrant"); rng = np.random.default_rng(17); far = lambda: next(x for x in iter(lambda: rng.uniform(-math.pi/2, 1.5*math.pi), None) if min(abs(x-q*math.pi/2) for q in range(-1, 4)) > .005); total = [0, 0]
    for f in FIGURES:
        n = bad = m = wrong = 0
        for _ in range(200):
            s = Strip(f, math.asin(rng.uniform(.02, .999))); rho = 10**rng.uniform(-2, 2.5) if rng.random() < .7 else 1+rng.choice([-1, 1])*10**rng.uniform(-5, -1); x = far(); y, t, count = s.tau_line(rho*s.sa/s.ca, x); keep = s.inside(x+1j*y) & (y > 0); n += 1; bad += not (t[keep].imag > 0).all()
            if x > 0: m += int(keep.sum()); wrong += int((count[keep] != 1).sum())
        total[0] += n; total[1] += m; print("   f = %-8.4g  %d vertical lines, Im tau not positive on %d;  %d points with Re sigma > 0, number of roots in the first quadrant not one at %d" % (f, n, bad, m, wrong)); assert bad == wrong == 0
    print("   together %d lines and %d points" % tuple(total))


def kernel(s):
    """upper bound of 1/|Y0(s)| for all functions Y0 with Y0(0) = 0 and Y0'(0) = 1 that are analytic in the unit disc and real only at real points, twice the minimum in Appendix D.1"""
    a = abs(s); v = 2*abs(s.imag)/(1-a*a)
    with np.errstate(divide="ignore"): return 2*np.minimum((1+a)**2/(2*a)*np.sqrt(1+v*v), v+1/v)


def samples_bound(a0, u0, l, R=1.0, tol=1e-16, nth=720, nx=61, nr=90, at=None):
    """smallest J for which the bound of Theorem 8 is below tol for Z = sigma, for every loxodrome and every crossing in the window, or the bound itself for J = at"""
    k = math.tan(a0/2); th = (np.arange(nth)+.5)*2*np.pi/nth; h = math.tanh(l/4)/R; top = 1/h+math.sqrt(1/h**2-1); x = np.linspace(-h, h, nx)                      # everything in units of R
    arc = lambda t: np.pi/2-(np.log(1+1j*k*np.sinh(u0+2*np.arctanh(R*t)))-np.log(1-1j*k*np.sinh(u0+2*np.arctanh(R*t))))/1j; q = 1+(top-1)*np.r_[np.linspace(.4, .99, nr), 1-np.geomspace(.008, .0005, 12)]; M = []
    for r in q:
        t = h/2*(r*np.exp(1j*th)+np.exp(-1j*th)/r); dt = abs(h/2*(r*np.exp(1j*th)-np.exp(-1j*th)/r))/nth; d = dt*kernel((t-x[:, None])/(1-t*x[:, None]))/(1-x**2)[:, None]; M.append((d.sum(1), (d*abs(arc(t)-arc(x+0j)[:, None])).sum(1)))
    M = np.array(M)
    for J in range(3, 600) if at is None else (at,):
        e = 2/(q**J-q**-J)[:, None]; v = e*M[:, 0]; b = np.where(v < 1, e*M[:, 1]/np.where(v < 1, 1-v, 1), np.inf)
        if at: return b.min(0).max()
        if b.min(0).max() < tol: return J


class Samples:
    """J fixed points of one window: weight, arc, Lambda and psi; nothing here depends on the loxodrome"""

    def __init__(s, c, u0, l, J):
        s.c, s.u0, s.l, s.k = c, u0, l, mp.tan(mp.asin(c.sa)/2); chi = [(2*j-1)*mp.pi/(2*J) for j in range(1, J+1)]; s.weight = [(-1)**j*mp.sin(x) for j, x in enumerate(chi, 1)]
        s.arcs = [s.arc(u0+2*mp.atanh(mp.tanh(mp.mpf(l)/4)*mp.cos(x))) for x in chi]; s.L, s.P = [c.Lam(x) for x in s.arcs], [c.psi(x) for x in s.arcs]

    def arc(s, u): return mp.pi/2-2*mp.atan(s.k*mp.sinh(u))

    def values(s, pair, kap): return [pair_tau(pair, kap, x, L-pair.T*P) for x, L, P in zip(s.arcs, s.L, s.P)]

    def quotient(s, Y, y, Z):
        """the quotient of the two sums"""
        if y in Y: return Z[Y.index(y)]
        q = [a/(b-y) for a, b in zip(s.weight, Y)]; return mp.fsum(a*b for a, b in zip(q, Z))/mp.fsum(q)


def example_pair():
    """the two curves from Cape Town to Tokyo on WGS84 in 40 digits: data of the pair and the three roots of the cubic equation in units of sqrt(zeta)"""
    from geographiclib.geodesic import Geodesic
    e = math.sqrt(WGS84*(2-WGS84)); iso = lambda p: math.asinh(math.tan(p))-e*math.atanh(e*math.sin(p)); A, B = (-33.9, 18.4), (35.7, 139.7); az = Geodesic.WGS84.Inverse(*A, *B)["azi1"]*DEG; be = math.atan((1-WGS84)*math.tan(A[0]*DEG)); a0 = math.asin(math.cos(be)*math.sin(az)); s1 = math.atan2(math.sin(be), math.cos(az)*math.cos(be))
    T = (B[1]-A[1])*DEG/(iso(B[0]*DEG)-iso(A[0]*DEG)); c = Exact(WGS84, mp.mpf(a0), mp.atan(mp.mpf(T))); xi = c.G(mp.mpf(s1)); th = mp.acos(xi/c.xc); return dict(a0=a0, c=c, xi=xi, roots=[2*mp.cos((th+2*mp.pi*j)/3) for j in (1, 2, 0)])


def pair_arc(c, kap, y):
    """the arc with tau = y >= 0 by bisection, as an independent reference"""
    lo, hi = (mp.mpf(0), c.sc) if y < 1 else (c.sc, mp.pi)
    for _ in range(140):
        m = (lo+hi)/2
        if pair_tau(c, kap, m, c.G(m)) < y: lo = m
        else: hi = m
    return (lo+hi)/2


def pair_tau(c, kap, x, g): return tau(c, kap, g, c.rho <= 1 or x > c.sc)


def with_bearing(c, T):
    """the same geodesic with another loxodrome"""
    d = copy.copy(c); d.T, d.rho = T, T*c.ca/c.sa
    if d.rho > 1: d.sc = mp.acos(1/d.rho); d.xc = -d.G(d.sc)
    return d


def check_samples(tol=1e-16):
    print("18. Lemma 6 and Theorem 8: crossings from fixed samples (40 digits), error of sigma in radians"); mp.mp.dps = 40; rng = random.Random(18); gen = np.random.default_rng(18); low = 9.0
    for _ in range(4000): z = math.sqrt(rng.random())*cmath.exp(1j*rng.uniform(0, math.pi)); n = rng.choice((1, 2, 3, 6)); p = gen.dirichlet(np.ones(n)*rng.choice((.2, 1, 5))); low = min(low, abs((p/(z+1/z-2*np.where(gen.random(n) < .5, gen.uniform(-1, 1, n), gen.choice([-1, 1], n)))).sum())*float(kernel(np.array(z))))
    print("   functions that are real only at real points and their lower bound: smallest ratio in 4000 random cases %.6f" % low); assert low > 1-1e-12
    for l in (.5, 1, 1.5, 2): print("   windows of length %.1f anywhere on the half revolution: %d samples suffice by the bound for all great circles and loxodromes on the sphere, %d for all geodesics and loxodromes on WGS84" % (l, *(max(samples_bound(a*DEG, u0, l, disc(f), nth=360, nx=41, nr=60) for a in (.001, .1, 1, 5, 15, 30, 45, 60, 75, 90-1e-6) for u0 in np.linspace(0, max(0, quarter(a*DEG)-l/2), 9)) for f in (0, WGS84))))
    print("   R = %.4f on WGS84, for windows shorter than %.3f" % (disc(WGS84), 4*math.atanh(disc(WGS84)))); print("   a0, l0 | windows per quarter turn, bound on the sphere and on WGS84, enough in the test on the sphere and on WGS84, errors on the sphere and on WGS84 with the numbers from the bounds"); most = [mp.mpf(0), mp.mpf(0)]
    for d in (90-1e-6, 75, 60, 45, 30, 15, 5, 2, 1):
        a0 = d*DEG; row = []
        for parts in (1, 2):
            centers, l = windows(a0, parts); nb = [max(samples_bound(a0, u0, l, disc(f)) for u0 in centers) for f in (0, WGS84)]; enough = []; left = []; at = [mp.mpf(0), mp.mpf(1)]+[mp.mpf(rng.random()) for _ in range(6)]
            for f in (0.0, WGS84):
                c = Exact(f, mp.mpf(a0), mp.mpf(a0)); pairs = [with_bearing(c, r*c.sa/c.ca) for r in (.05, .4, .8, .97, .9999, 1.0001, 1.03, 1.3, 3, 30, 1e4)]; pairs = [(q, normal_form(q)[0]) for q in pairs]

                def worst(J):
                    out = mp.mpf(0)
                    for u0 in centers:
                        w = Samples(c, mp.mpf(u0), mp.mpf(l), J); x = [w.arc(w.u0-w.l/2+p*w.l) for p in at]; LP = [(c.Lam(z), c.psi(z)) for z in x]
                        for q, kap in pairs: Y = w.values(q, kap); out = max([out]+[abs(w.quotient(Y, pair_tau(q, kap, z, L-q.T*P), w.arcs)-z) for z, (L, P) in zip(x, LP)])
                    return out
                J = max(4, int(.6*nb[0]))
                while worst(J) > tol: J += 1
                enough.append(J); left.append(worst(nb[f > 0]))
            row.append("%d: %d, %d, %d, %d, %.1e, %.1e" % (parts, *nb, *enough, *left)); most = [max(a, b) for a, b in zip(most, left)]
        print("   %6.2f  %.3f  |  %s  |  %s" % (d, quarter(a0), *row), flush=True)
    print("   largest of these errors: %.1e on the sphere and %.1e on WGS84" % tuple(most)); assert max(most) < tol
    c = Exact(0.0, mp.mpf(40*DEG), mp.mpf(40*DEG)); l = quarter(40*DEG)/4; places = [(i+.5)*l for i in range(4)]; worst = mp.mpf(0)      # the windows of Figure 4
    for u0 in places:
        w = Samples(c, mp.mpf(u0), mp.mpf(l), 16)
        for r in np.geomspace(.1, 100, 60): q = with_bearing(c, mp.mpf(r)*c.sa/c.ca); kap = normal_form(q)[0]; z = w.arc(w.u0+w.l*mp.mpf(rng.random()-.5)); worst = max(worst, abs(w.quotient(w.values(q, kap), pair_tau(q, kap, z, q.G(z)), w.arcs)-z))
    print("   Figure 4(b): sphere, a0 = 40, four windows of length %.3f, 16 samples: largest error for 60 loxodromes %.1e, bound for all loxodromes %.1e" % (l, worst, max(samples_bound(40*DEG, u0, l, at=16) for u0 in places)))
    geo = example_pair(); c, crossings = geo["c"], geo["roots"]; kap, _ = normal_form(c); l0 = mp.log(mp.cot(mp.mpf(geo["a0"])/4)); want = [mp.sign(q)*pair_arc(c, kap, abs(q)) for q in crossings]
    print("   Cape Town to Tokyo: T %.4f, l0 %.4f, arcs of the three crossings in degrees %s" % (c.T, l0, ", ".join("%.4f" % (float(x)/DEG) for x in want)))
    for J in (6, 8, 10, 12, 16, 20, 24):
        w = Samples(c, l0/2, l0, J); Y = w.values(c, kap); print("   J = %2d points on the quarter turn from the equator to the northernmost point: error of the distance s_g in meters %s" % (J, ", ".join("%.1e" % abs(float((mp.sign(q)*w.quotient(Y, abs(q), [c.arc(x) for x in w.arcs])-c.arc(z))*6378137)) for q, z in zip(crossings, want))))
    for J in (4, 8, 12, 16):                                                    # Table 1
        out = []
        for q, z in zip(crossings, want):
            u = mp.asinh(mp.tan((mp.pi/2-abs(z))/2)/mp.tan(mp.mpf(geo["a0"])/2)); w = Samples(c, (min(3, int(u/l0*4))+mp.mpf(1)/2)*l0/4, l0/4, J); out.append(abs(float((w.quotient(w.values(c, kap), abs(q), [c.arc(x) for x in w.arcs])-c.arc(abs(z)))*6378137)))
        print("   Table 1, J = %2d points in each of four windows of length %.3f: error of the distance s_g in meters %s" % (J, l0/4, ", ".join("%.1e" % v for v in out)))
    mp.mp.dps = 15


def ellipse_numbers(R, kap, l, J=16, b=.93):
    """the numbers in the table of Appendix E: A, r, delta, N, K and the bound of the error; also the largest ratio of the integrand and its bound 2.01 + 12.5 z on the ellipses, in units of R"""
    a = math.hypot(b, kap); z = np.linspace(0, np.pi, 4001); r = kap/(a+b); d = 2*r**J/(1-r**(2*J)); N = 2*a/(1-kap*kap)*(2.01+25/math.pi); K = l+2*math.log((1+a*R)/(1-a*R)); ratio = 0.0
    for h in kap*np.array([.01, .3, .6, .8, .9, 1]):
        t = math.hypot(b, h)*np.cos(z)+1j*b*np.sin(z); ratio = max([ratio]+[float((kernel((t-x)/(1-x*t))/2/(2.01+12.5*np.sin(z))).max()) for x in np.linspace(-h, h, 21)])
    return (a, r, d, N, K, d*K*N/(1-d*N)), ratio


def check_one_bound(every=4.6e-17, bound=2.5e-17, general=5.9e-17):
    print("19. Theorem 9: one bound for all ellipsoids and two for f <= 1/290 and f <= 1/100, the numbers in the proof, and tests"); rng = np.random.default_rng(19); points = 0; table = ((.9384, .066904, 3.23e-19, 19.1, 7.40, every), (.9381, .065578, 2.34e-19, 19.0, 5.60, bound), (.9391, .069714, 6.23e-19, 19.1, 4.94, general))
    for name, R, kap, length, printed in (("(a)", 1.0, .125, .5, table[0]), ("(b)", .915, .1225, .45, table[1]), ("(c)", .86, .1303, .45, table[2])):
        v, ratio = ellipse_numbers(R, kap, length); far = 0.0; h = math.tanh(length/4); B = .93*R; A = math.hypot(B, h); assert h <= kap*R
        for _ in range(4000):                                                    # distance of the arcs, for random geodesics and windows
            k = math.tan(10**rng.uniform(-3, math.log10(math.pi/2*.999))/2); u0 = rng.uniform(-1.5, 1.5)*math.log(4/k); arc = lambda u: np.pi/2-(np.log(1+1j*k*np.sinh(u))-np.log(1-1j*k*np.sinh(u)))/1j; th = np.linspace(0, 2*np.pi, 181); far = max(far, float(abs(arc(u0+2*np.arctanh(A*np.cos(th)+1j*B*np.sin(th)))-arc(u0+rng.uniform(-length/2, length/2)+0j)).max()))
        print("   part %s: A = %.6f, r = %.7f, delta = %.4e, N = %.4f, K = %.4f, error < %.3e; integrand at most %.4f of its bound, |sigma - sigma*| at most %.3f in 4000 windows" % (name, *v, ratio, far)); assert ratio < 1 and far < v[4] and all(p < q for p, q in zip(v, printed))
    for f, R in ((WGS84, .915), (-WGS84, .915), (.01, .86), (-.01, .86)):
        bad = n = 0; q = 2*math.atan(R); e2 = f*(2-f); least = 9.0; margin = 1-2*q/(math.pi*math.sin(q))-(e2*(2-math.log(math.cos(q))) if f > 0 else -e2/(math.pi*math.cos(q)))
        for _ in range(400):
            s = Strip(f, 10**rng.uniform(-3, math.log10(math.pi/2*.999))); x = next(x for x in iter(lambda: rng.uniform(-math.pi/2, 1.5*math.pi), None) if min(abs(x-p*math.pi/2) for p in range(-1, 4)) > .002)
            y, L, P = s.line(x); u = np.arcsinh(np.tan((math.pi/2-x-1j*y)/2)/math.tan(s.a0/2)); keep = (abs(u.imag) < q) & (y > 0); T = 2/math.pi*s.y0*rng.choice([1, rng.random()]); n += int(keep.sum()); bad += int(((L-T*P).imag[keep] <= 0).sum())
            if abs(x) < math.pi/2 and keep.any(): least = min(least, float(((L-2/math.pi*s.y0*P).imag[keep]/np.arctan(s.sa*np.tan(x+1j*y[keep])).imag).min()))
        points += n; print("   f = %+.4g, T <= T0: %d points of the strip |Im u| < q, Im G not positive at %d; for T = T0 the quotient of Im G and Im omega is at least %.4f, proved %.4f" % (f, n, bad, least, margin)); assert bad == 0 and least > margin > .007
    print("   together %d points" % points); mp.mp.dps = 40; l = mp.mpf(9)/20
    for f, limit in ((WGS84, bound), (-WGS84, bound), (.01, general), (-.01, general)):
        worst, tests = mp.mpf(0), 0
        for d in (90-1e-6, 75, 45, 20, 5, 1, .1, .001):
            a0 = d*DEG; c = Exact(f, mp.mpf(a0), mp.mpf(a0)); T0 = 2/mp.pi*mp.atanh(c.sa); l0 = quarter(a0); pairs = []
            for T in [T0*r for r in (mp.mpf("0.05"), mp.mpf("0.7"), 1, 1+mp.mpf("1e-9"))]+[c.sa/c.ca*r for r in (mp.mpf("0.9999"), mp.mpf("1.0001"), mp.mpf("1.3"), 30)]: p = with_bearing(c, T); kap = normal_form(p)[0]; pairs += [(p, plain, kap) for plain in ((False, True) if T <= T0 else (False,))]
            p = copy.copy(p); p.T = mp.mpf(0); pairs.append((p, True, None))         # a loxodrome along a meridian, for Y = G only
            for u0 in [mp.mpf(v) for v in (0, l0, .11, l0-.1, *(rng.random(3)*l0))]:
                w = Samples(c, u0, l, 16); LP = list(zip(w.L, w.P)); x = [w.arc(u0-l/2+l*mp.mpf(v)) for v in (0, 1, *rng.random(3))]; at = [(c.Lam(z), c.psi(z)) for z in x]
                for p, plain, kap in pairs:
                    value = lambda z, L, P: L-p.T*P if plain else mp.sign(z)*tau(p, kap, mp.sign(z)*(L-p.T*P), p.rho <= 1 or abs(z) > p.sc)
                    Y = [value(z, L, P) for z, (L, P) in zip(w.arcs, LP)]
                    for z, (L, P) in zip(x, at): worst = max(worst, abs(w.quotient(Y, value(z, L, P), w.arcs)-z)); tests += 1
        print("   f = %+.4g: 16 samples in windows of length 0.45 at any place, 40 digits, Y = tau and for T <= T0 also Y = G: largest error %.1e rad in %d tests, bound %.1e" % (f, worst, tests, limit), flush=True); assert worst < limit
    worst_all, tests_all = mp.mpf(0), 0
    for f, nodes in zip(FIGURES, (None, None, 260, 560, 1300, 260, 500, 640)):
        l = mp.mpf(disc(f))/2; worst, tests = mp.mpf(0), 0
        for d in (90-1e-6, 60, 20, 3, .1):
            a0 = d*DEG; c = Exact(f, mp.mpf(a0), mp.mpf(a0), nodes); l0 = quarter(a0); pairs = [with_bearing(c, c.sa/c.ca*r) for r in (mp.mpf("0.05"), mp.mpf("0.9999"), mp.mpf("1.0001"), mp.mpf("1.3"), 30)]; pairs = [(p, normal_form(p)[0]) for p in pairs]
            for u0 in [mp.mpf(v) for v in (0, l0, *(rng.random(4)*l0))]:
                w = Samples(c, u0, l, 16); LP = list(zip(w.L, w.P)); x = [w.arc(u0-l/2+l*mp.mpf(v)) for v in (0, 1, *rng.random(2))]; at = [(c.Lam(z), c.psi(z)) for z in x]
                for p, kap in pairs:
                    value = lambda z, L, P: mp.sign(z)*tau(p, kap, mp.sign(z)*(L-p.T*P), p.rho <= 1 or abs(z) > p.sc); Y = [value(z, L, P) for z, (L, P) in zip(w.arcs, LP)]
                    for z, (L, P) in zip(x, at): worst = max(worst, abs(w.quotient(Y, value(z, L, P), w.arcs)-z)); tests += 1
        print("   f = %-8.4g: 16 samples in windows of length R/2 = %.4f at any place, 40 digits: largest error %.1e rad in %d tests, bound %.1e" % (f, l, worst, tests, every), flush=True); assert worst < every; worst_all = max(worst_all, worst); tests_all += tests
    print("   together: largest error %.1e rad in %d tests" % (worst_all, tests_all)); worst = mp.mpf(0)
    for d in (45, .5):
        c = Exact(.5, mp.mpf(d*DEG), mp.mpf(d*DEG), 900); w = Samples(c, mp.mpf(quarter(d*DEG)), mp.mpf(9)/20, 16); LP = list(zip(w.L, w.P)); x = [w.arc(w.u0+w.l*mp.mpf(v)) for v in (-.5, -.3, .1, .5)]; at = [(c.Lam(z), c.psi(z)) for z in x]
        for r in (.05, 1.0001, 1.3):
            p = with_bearing(c, c.sa/c.ca*r); kap = normal_form(p)[0]; value = lambda z, L, P: mp.sign(z)*tau(p, kap, mp.sign(z)*(L-p.T*P), p.rho <= 1 or abs(z) > p.sc); Y = [value(z, L, P) for z, (L, P) in zip(w.arcs, LP)]
            for z, (L, P) in zip(x, at): worst = max(worst, abs(w.quotient(Y, value(z, L, P), w.arcs)-z))
    print("   f = 0.5 with windows of length 0.45 instead: error up to %.1e rad" % worst); mp.mp.dps = 15


def arc_between(f, s1, c1, s2, c2, omega, nodes=40):
    """arc of the great circle between two latitudes for the auxiliary longitude difference omega: its length, sin(alpha_0), and the integrals of w and 1/(1+w)"""
    e2 = f*(2-f); so, co = mp.sin(omega), mp.cos(omega); ss = mp.hypot(c2*so, c1*s2-s1*c2*co); sg = mp.atan2(ss, s1*s2+c1*c2*co)
    ws = [(b*sg, mp.sqrt(1-e2+e2*((s1*mp.sin((1-t)*sg)+s2*mp.sin(t*sg))/ss)**2)) for t, b in gauss(nodes)]
    return sg, c1*c2*so/ss, mp.fsum(b*w for b, w in ws), mp.fsum(b/(1+w) for b, w in ws)


def longitude_between(f, s1, c1, s2, c2, omega):
    """longitude difference on the ellipsoid that belongs to omega"""
    _, S, _, I = arc_between(f, s1, c1, s2, c2, omega); return omega-f*(2-f)*S*I


def sphere_terms(b, d, z, omega):
    """S, q, K and S', q', q'' for the auxiliary longitude difference omega; b = c1 c2, d = s1 s2, z = s1^2+s2^2"""
    so, co = mp.sin(omega), mp.cos(omega); C = d+b*co; ss = mp.sqrt((1-C)*(1+C)); sg = mp.atan2(ss, C); S = b*so/ss
    K = S*(sg-(z*(sg-ss*C)+2*d*(ss-sg*C))/(2*ss**2)); S1 = (b*co-S**2*C)/ss; S2 = -S*(1-S**2+3*S1*C/ss)
    return S, S*sg, K, S1, S1*sg+S**2, S2*sg+3*S*S1


def one_geodesic(f, s1, c1, s2, c2, lam):
    """part (b) of the theorem: omega and the length in units of a from one geodesic, and its gap delta"""
    E = f*(2-f)/2; b, d, z = c1*c2, s1*s2, s1**2+s2**2; _, q, K, _, q1, q2 = sphere_terms(b, d, z, lam)
    v = E*(q+E*K/2)*(1+E*q1+E**2*(q1**2+q*q2/2)); _, S, W, I = arc_between(f, s1, c1, s2, c2, lam+v); delta = 2*E*S*I-v
    _, _, _, S1, _, curve = sphere_terms(b, d, z, lam+v); length = W+2*E*S**2*I-S*v+S1*(1+E*q1)*delta**2/2
    slope = slope_between(f, s1, c1, s2, c2, lam+v); tau = delta/slope
    return lam+v+tau+E*curve*tau**2/(2*slope), length, delta


def solution(f, s1, c1, s2, c2, start, lam):
    """omega of the exact solution, by secant steps in the present precision, and the length in units of a"""
    x, y = start, start+mp.mpf(10)**-12; fx, fy = (longitude_between(f, s1, c1, s2, c2, t)-lam for t in (x, y))
    for _ in range(12):
        if fx == fy or abs(fy) < mp.mpf(10)**(4-mp.mp.dps): break
        x, y, fx = y, y-fy*(y-x)/(fy-fx), fy; fy = longitude_between(f, s1, c1, s2, c2, y)-lam
    return y, arc_between(f, s1, c1, s2, c2, y)[2]


def check_inverse(pairs=600, bound=3e-18):
    print("20. Theorem 34: the geodesic between two points from one geodesic (the inequalities of its proof are in inverse_bound.py)"); mp.mp.dps = 45; rng = np.random.default_rng(20); u = rng.uniform
    try:
        import inverse_bound as proof
    except ImportError:
        import os
        parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if parent not in sys.path:
            sys.path.insert(0, parent)
        try:
            import inverse_bound as proof
        except ImportError as missing:
            proof = None
            print("   %s, so the bounds of inverse_bound.py are not compared with the errors" % missing)
    total, largest, compared, slack = 0, [0.0, 0.0], 0, []
    for f in (WGS84, 1/290):
        fm = mp.mpf(f); worst = {}; far = 0.0
        for kind in ("anywhere", "at most 0.1 rad apart", "at the limit of the theorem", "next to the poles"):
            for i in range(pairs):
                b1 = math.asin(u(-1, 1)) if kind != "next to the poles" else rng.choice([-1, 1])*(math.pi/2-10**u(-6, -1)); r, d = 10**u(-7, -1), u(0, 2*math.pi)
                if kind == "at most 0.1 rad apart": b2, lam = b1+r*math.cos(d), r*abs(math.sin(d))/math.cos(b1)
                elif kind == "at the limit of the theorem": b1 *= .3; r = .356*(1+u(0, .1)); b2, lam = -b1+r*math.cos(d)*math.cos(b1), math.pi-r*abs(math.sin(d))
                else: b2, lam = (math.asin(u(-1, 1)) if rng.random() < .5 or kind == "anywhere" else -b1*(1-10**u(-9, -2))), u(0, math.pi)
                if not (abs(b2) < math.pi/2 and 0 < lam < math.pi and b1+b2 != 0): continue
                s1, c1, s2, c2, l = mp.sin(b1), mp.cos(b1), mp.sin(b2), mp.cos(b2), mp.mpf(lam); b, C = c1*c2, s1*s2+c1*c2*mp.cos(l)
                if 16*(1+C) < b: continue
                om, s, x = one_geodesic(fm, s1, c1, s2, c2, l); far = max(far, float(abs(x)))
                exact = solution(fm, s1, c1, s2, c2, om, l)[1]; e = float(abs(longitude_between(fm, s1, c1, s2, c2, om)-l)), float(abs(s-exact)/exact)
                total += 1; worst[kind] = [max(p, q) for p, q in zip(worst.get(kind, (0, 0)), e)]
                if proof and f == 1/290 and 16*(1+C) >= b*(1+1e-9) and (1+C)/(2*b) < 3.9:
                    # the bounds of the script for a tiny box around the pair
                    A = proof.arb; m2 = (1+C)/(2*b); v = [mp.nstr(t, 40) for t in (b, mp.cos(l/2)/mp.sqrt(m2), m2)]
                    box = [proof.hull((A(t)*(1-A("1e-12"))).lower(), (A(t)*(1+A("1e-12"))).upper().min(A(1) if j < 2 else A(9))) for j, t in enumerate(v)]
                    q = proof.Far(*box, proof.E); compared += 1
                    for error, limit in zip(e, (q.residual, q.length)):
                        assert error <= float(limit.upper())+1e-30
                        if error > 1e-24: slack.append(float(limit.upper())/error)
        print("   f = %.6g: error of the longitude and relative error of the length %s | delta at most %.1e rad" % (f, ", ".join("%s %.1e %.1e" % (k, *q) for k, q in worst.items()), far), flush=True)
        largest = [max(x, *(q[j] for q in worst.values())) for j, x in enumerate(largest)]; assert max(largest) < bound
    if compared: print("   the bounds of inverse_bound.py hold for %d pairs and are %.2f times as large as the errors in the median" % (compared, float(np.median(slack))))
    print("   %d pairs of points, largest errors %.1e rad and %.1e, bound %.0e" % (total, *largest, bound)); mp.mp.dps = 15; return total, largest


# ---------------------------------------------------------------- Appendix K: two geodesics, and the distance from a curve
@functools.lru_cache(None)
def gauss_nodes(n=20):
    x, v = [], []
    for t in np.polynomial.legendre.leggauss(n)[0]:
        t = mp.findroot(lambda y: mp.legendre(n, y), (mp.mpf(t), mp.mpf(t)+mp.mpf("1e-14"))); d = n*(t*mp.legendre(n, t)-mp.legendre(n-1, t))/(t*t-1); x.append(t); v.append(2/((1-t*t)*d*d))
    return x, v


def arc_integrals(e2, s, g, arc):
    """The integrals of 1/(1+w) and of w along a great circle that begins with sin(beta) = s and cos(beta) cos(azimuth) = g."""
    k = max(1, int(mp.ceil(abs(arc)*6/mp.pi))); h = arc/k; I = L = mp.mpf(0)
    for i in range(k):
        for x, v in zip(*gauss_nodes()): t = h*(i+(1+x)/2); y = s*mp.cos(t)+g*mp.sin(t); w = mp.sqrt(1-e2*(1-y*y)); I += v/(1+w); L += v*w
    return I*h/2, L*h/2


def crossing(e2, one, two, om, sign, near=None):
    """The crossing of two great circles. Each is given by the sine and the cosine of the latitude and of the azimuth of one point."""
    (s1, c1, p1, q1), (s2, c2, p2, q2) = one, two; co, si = mp.cos(om), mp.sin(om)
    P1, T1 = (c1, mp.mpf(0), s1), (-s1*q1, p1, c1*q1); turn = lambda x, y, z: (co*x-si*y, si*x+co*y, z)
    P2, T2 = turn(c2, mp.mpf(0), s2), turn(-s2*q2, p2, c2*q2); dot = lambda a, b: a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; cross = lambda a, b: (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
    X = cross(cross(P1, T1), cross(P2, T2)); m = sign/mp.sqrt(dot(X, X)); X = [m*x for x in X]; arcs = [mp.atan2(dot(X, T), dot(X, P)) for P, T in ((P1, T1), (P2, T2))]
    if near: arcs = [x+2*mp.pi*mp.nint((y-x)/(2*mp.pi)) for x, y in zip(arcs, near)]
    s, S1, S2 = X[2], c1*p1, c2*p2; g1, g2 = c1*q1*mp.cos(arcs[0])-s1*mp.sin(arcs[0]), c2*q2*mp.cos(arcs[1])-s2*mp.sin(arcs[1]); nu = (S1*g2-S2*g1)/(1-s*s); w = mp.sqrt(1-e2*(1-s*s))
    (I1, L1), (I2, L2) = arc_integrals(e2, s1, c1*q1, arcs[0]), arc_integrals(e2, s2, c2*q2, arcs[1])
    return dict(arcs=arcs, s=s, w=w, g=(g1, g2), S=(S1, S2), nu=nu, kappa=abs(nu)/mp.sqrt(1-(S1*S1+S2*S2)/2), Gamma=e2*(S1*I1-S2*I2), L=(L1, L2))


def with_variations(x, d):
    """The lengths from one sample and the difference d of the longitudes."""
    (g1, g2), (S1, S2), s, w, nu = x["g"], x["S"], x["s"], x["w"], x["nu"]
    return x["L"][0]+g2*d/nu-s*(2*g1+S2*nu)*d*d/(2*w*nu**2), x["L"][1]+g1*d/nu-s*(2*g2-S1*nu)*d*d/(2*w*nu**2)


def point_before(s, c, y, arc):
    """The point of a great circle that lies the given arc before a point with the latitude s, c and the azimuth y there, and the difference of the longitudes."""
    S, g = c*mp.sin(y), c*mp.cos(y); s1, g1 = s*mp.cos(arc)-g*mp.sin(arc), g*mp.cos(arc)+s*mp.sin(arc); c1 = mp.sqrt(S*S+g1*g1)
    return (s1, c1, S/c1, g1/c1), mp.atan2(S*mp.sin(arc), mp.cos(arc)-s*s1)


def check_two_geodesics(pairs=400, bound=4e-23):
    print("21. Theorem 37: crossings of two geodesics from two samples"); mp.mp.dps = 45; rng = np.random.default_rng(21); u = rng.uniform; total = use = 0; largest = [0.0]*3
    for f in (WGS84, 1/290):
        e2 = mp.mpf(f)*(2-mp.mpf(f)); worst = {}
        for kind in ("points anywhere", "points at most 0.1 rad apart", "angles down to 1e-3 rad", "points of the equator, angles down to 1e-14 rad"):
            for i in range(pairs):
                if "points a" in kind:
                    b, a = [math.asin(u(-1, 1)), math.asin(u(-1, 1))], u(-math.pi, math.pi, 2); om = mp.mpf(u(-math.pi, math.pi)); sign = int(rng.choice([-1, 1]))
                    if "at most" in kind: r, d = 10**u(-7, -1), u(0, 2*math.pi); b[1] = b[0]+r*math.cos(d); om = mp.mpf(r*math.sin(d)/math.cos(b[0]))
                    if abs(b[1]) >= math.pi/2: continue
                    ends = [(mp.sin(x), mp.cos(x), mp.sin(y), mp.cos(y)) for x, y in zip(b, a)]
                else:
                    # the crossing comes first, with its latitude and two azimuths
                    equator = "equator" in kind; beta, y = mp.mpf(math.asin(u(-1, 1))), mp.mpf(u(-math.pi, math.pi)); s, c = mp.sin(beta), mp.cos(beta); azimuths = y, y+rng.choice([-1, 1])*math.pi/2*10**u(-14 if equator else -3, 0); arcs = u(-math.pi, math.pi, 2)
                    if equator:
                        # the northward nodes if the crossing turns into a node when both nodes meet, and the southward ones otherwise
                        arcs = [mp.atan2(s, c*mp.cos(y)) for y in azimuths]; (p, x), (q, z) = (point_before(s, c, y, t) for y, t in zip(azimuths, arcs)); inside = mp.sin(x-z)*(p[2]*q[3]-p[3]*q[2])
                        if (inside > 0) != (s > 0): arcs = [t-math.copysign(1, t)*mp.pi for t in arcs]
                    (p, x), (q, z) = (point_before(s, c, y, t) for y, t in zip(azimuths, arcs)); ends = p, q; om = x-z; om -= 2*mp.pi*mp.nint(om/(2*mp.pi)); sign = min((1, -1), key=lambda t: -mp.cos(crossing(e2, *ends, om, t)["arcs"][0]-arcs[0]))
                truth = crossing(e2, *ends, om, sign); lam = om-truth["Gamma"]; first = crossing(e2, *ends, lam, sign, truth["arcs"]); k = first["kappa"]; total += 1
                if "equator" in kind: assert max(abs(t) for t in truth["arcs"]) < mp.pi and abs(first["Gamma"]) <= mp.pi*mp.mpf(f)*k*(1+mp.mpf("1e-20"))
                if abs(first["Gamma"]) <= k/32:
                    use += 1; G, w = first["Gamma"], first["w"]; v = G/w-e2*first["s"]*first["g"][0]*first["g"][1]/(w*first["nu"])*G*G/(2*w**3); x = crossing(e2, *ends, lam+v, sign, first["arcs"]); d = x["Gamma"]-v
                    e, r = max(float(abs(p-q)) for p, q in zip(with_variations(x, d), truth["L"])), float(abs(d)/x["kappa"]); assert r < 4e-8 and e < bound and e <= .5*r**3+1e-42/float(k); worst[kind] = [max(p, q) for p, q in zip(worst.get(kind, (0, 0)), (r, e))]
                # any other sample next to the solution
                h = float(truth["kappa"])*10**u(-6, -2.02)*rng.choice([-1, 1]); x = crossing(e2, *ends, om+h, sign, truth["arcs"]); d = lam-(om+h-x["Gamma"]); r = abs(d)/x["kappa"]
                if r <= .01 and r**3 > 1e-38/k: q = float(max(abs(p-q) for p, q in zip(with_variations(x, d), truth["L"]))/r**3); assert q <= .5; largest[2] = max(largest[2], q)
        print("   f = %.6g: delta/kappa and error of the lengths %s" % (f, ", ".join("%s %.1e %.1e" % (k, *q) for k, q in worst.items())), flush=True)
        for q in worst.values(): largest[0], largest[1] = max(largest[0], q[0]), max(largest[1], q[1])
    print("   %d pairs, two samples from the given points in %d of them; largest delta/kappa %.1e, error %.1e, error/(delta/kappa)^3 %.3f" % (total, use, *largest)); mp.mp.dps = 15; return total, use, largest


def foot_on_geodesic(e2, one, s3, c3, om, near=None):
    """The perpendicular from the latitude s3, c3 to a great circle, at the difference om of the longitudes on the sphere."""
    s1, c1, p1, q1 = one; P3 = c3*mp.cos(om), c3*mp.sin(om), s3; P1, T1, R = (c1, mp.mpf(0), s1), (-s1*q1, p1, c1*q1), (s1*p1, q1, -c1*p1); dot = lambda a, b: a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
    sx, a, b = dot(P3, R), dot(P3, T1), dot(P3, P1); cx = mp.hypot(a, b); sigma, chi = mp.atan2(a, b), mp.atan2(sx, cx)
    if near is not None: sigma += 2*mp.pi*mp.nint((near-sigma)/(2*mp.pi))
    S = c1*p1; s, g = s1*mp.cos(sigma)+c1*q1*mp.sin(sigma), c1*q1*mp.cos(sigma)-s1*mp.sin(sigma); g3 = -s*sx-S*cx; w = mp.sqrt(1-e2*(1-s*s)); (I1, L), (I2, D) = arc_integrals(e2, s1, c1*q1, sigma), arc_integrals(e2, s, -S, chi)
    # the geodesic scale of the perpendicular (Karney 2013)
    k2 = e2/(1-e2); C = mp.sqrt(1-g*g); n = max(1, int(mp.ceil(abs(chi)*6/mp.pi))); h = chi/n; J = mp.mpf(0)
    for i in range(n):
        for x, v in zip(*gauss_nodes()): y = s*mp.cos(h*(i+(1+x)/2))-S*mp.sin(h*(i+(1+x)/2)); J += v*k2*y*y/mp.sqrt(1+k2*y*y)
    J *= h/2; r1, r2 = mp.sqrt(1+k2*s*s), mp.sqrt(1+k2*s3*s3); M = (-S*g3+r2/r1*s*s3-s*g3*J/r1)/C**2
    t = sx/cx; d1 = S+s*t; d2 = g*(d1*t+s*(1+t*t)); return dict(sigma=sigma, chi=chi, S=S, s=s, g=g, w=w, cos=cx, Gamma=e2*(S*I1+g*I2), L=L, D=D, slope=M*w/cx, d1=d1, d2=d2, rho=cx/mp.sqrt(c3*mp.sqrt(1-S*S)))


def geodesic_foot(e2, one, s3, c3, lam, samples):
    """The distances from fixed samples (Appendix K.4)."""
    x = foot_on_geodesic(e2, one, s3, c3, lam); U = 1/x["slope"]; q2 = x["S"]*x["d2"]-3*x["g"]*x["s"]*x["d1"]-x["chi"]*(x["g"]*x["d1"]**2+x["s"]*x["d2"]); v = U*x["Gamma"]+e2/4*q2*U**3*x["Gamma"]**2
    for i in range(samples-1): x = foot_on_geodesic(e2, one, s3, c3, lam+v, x["sigma"]); U = 1/x["slope"]; d = x["Gamma"]-v; v += U*d
    return x["D"]+x["g"]*d-x["s"]*x["d1"]*U*d*d/2, x["L"]+x["w"]*(x["d1"]*U*d+x["d2"]*(U*d)**2/2)


def foot_on_loxodrome(e2, s3, c3, sa, ca, chi):
    """The perpendicular with the arc chi: its distances p in the Mercator plane and D on the ellipsoid, the position t of the foot along the loxodrome, measured from that of the point, and dt/dp."""
    sx, cx = mp.sin(chi), mp.cos(chi); X = mp.sqrt(c3*c3-(ca*sx)**2); R = cx*cx+(sa*sx)**2; s, c = (cx*s3+sa*sx*X)/R, (cx*X-sa*sx*s3)/R; g = -c*sa; g3 = g*cx-s*sx; w, w3 = (mp.sqrt(1-e2*q*q) for q in (c, c3))
    I, D = arc_integrals(e2, s, g, chi); om, u = mp.atan2(ca*sx, X), mp.asinh((s3-s)/(c3*c)); less = J = mp.mpf(0)
    for x, v in zip(*gauss_nodes()): y = s+(s3-s)*(1+x)/2; less += v/(1+mp.sqrt(1-e2*(1-y*y)))
    n = max(1, int(mp.ceil(abs(chi)*6/mp.pi))); h = chi/n
    for i in range(n):
        for x, v in zip(*gauss_nodes()): z = h*(i+(1+x)/2); y = (s*mp.cos(z)+g*mp.sin(z))**2; J += h/2*v*e2*y/mp.sqrt(1-e2*(1-y))
    lam, psi, k = om-e2*c*ca*I, u-e2*less*(s3-s)/2, 1-(c*ca)**2; m, M = (w3*g*s3-w*s*g3-g*g3*J)/k, (w3*s*s3+w*g*g3-s*g3*J)/(w*k)
    return dict(p=ca*lam-sa*psi, t=-(sa*lam+ca*psi), D=D, s=s, c=c, q=-g3/X, rate=ca*s*m/(w*c*M+sa*s*m))


def loxodrome_foot(e2, s3, c3, sa, ca, p):
    """The distance and the position of the foot from two geodesics, and the gap of the second one (Appendix K.5)."""
    if abs(p) <= .4:
        y = e2*c3*c3; q = p*(1+y/2+3*y*y/8); b2, s2 = ca*ca, s3*s3
        x = c3*q*(1+q*(-sa*s3/2*(1+y)+q*(-(3*b2*s2-b2-2*s2+1)/6+q*sa*s3*(15*b2*s2-10*b2-6*s2+5)/24)))
    else:
        # the foot on the sphere from six samples of an entire function
        sh, ch = s3, mp.mpf(1); top = bottom = mp.mpf(0)
        def at(t): r, th = p*sa+t*ca, t*sa-p*ca; return s3*mp.cosh(r)+mp.sinh(r), mp.cosh(r)+s3*mp.sinh(r), mp.sin(th), mp.cos(th)
        for j, b in enumerate((1, -5, 10, -10, 5, -1)): t = mp.mpf("0.44")*j-mp.mpf("1.1"); A, B, st, ct = at(t); H = ca*(A*ct-s3)+sa*B*st; top += b*t/H; bottom += b/H
        A, B, st, ct = at(top/bottom); s, c = A/B, c3/B; east, north, up = -c3*st, s3*c-s*c3*ct, s*s3+c*c3*ct; x = mp.atan2(ca*east-sa*north, up); x += e2/2*c*(ca*ca*c*x-sa*(s3-s))
    a = foot_on_loxodrome(e2, s3, c3, sa, ca, x); d, c, bend = p-a["p"], a["c"], a["s"]*a["q"]; y = e2/2*c*(sa*c*a["q"]+ca*ca*(c-x*bend))
    b = foot_on_loxodrome(e2, s3, c3, sa, ca, x+d*c*(1+y-bend*d/2)); d = p-b["p"]
    return b["D"]+b["c"]*d, b["t"]+b["rate"]*d, d, b["rate"]


def check_feet(cases=2000):
    print("22. Propositions 39 and 40: distances from geodesics and loxodromes"); mp.mp.dps = 40; rng = np.random.default_rng(22); u = rng.uniform; worst = dict.fromkeys(("two samples", "three samples", "|p| <= 0.4", "|p| > 0.4"), 0.0); count = dict.fromkeys(worst, 0); slope = [0.0]*5; bound = [0.0, 0.0]; h = mp.mpf(10)**-12
    for f in (WGS84, 1/290):
        e2 = mp.mpf(f)*(2-mp.mpf(f))
        for i in range(cases):
            b, a = math.asin(u(-1, 1)), u(-math.pi, math.pi); one = mp.sin(b), mp.cos(b), mp.sin(a), mp.cos(a); S = one[1]*one[2]
            if i % 2: d, t = 10**u(-1, .5), u(0, 2*math.pi); y = mp.atanh(S)+d*mp.sin(t); s3, c3 = mp.tanh(y), 1/mp.cosh(y); om = mp.atan2(-one[3], -one[0]*one[2])+d*mp.cos(t)  # around a pole of the great circle
            else: b3 = math.asin(u(-1, 1)); s3, c3, om = mp.sin(b3), mp.cos(b3), mp.mpf(u(-math.pi, math.pi))
            x = foot_on_geodesic(e2, one, s3, c3, om); lam = om-x["Gamma"]; first = foot_on_geodesic(e2, one, s3, c3, lam)
            if first["rho"] < .1 or abs(first["sigma"]-x["sigma"]) > 3: continue
            J = 2 if first["rho"] >= .4 else 3; k = "two samples" if J == 2 else "three samples"; D, L = geodesic_foot(e2, one, s3, c3, lam, J); count[k] += 1
            worst[k] = max(worst[k], float(abs(D-x["D"])), float(abs(L-x["L"])))
            if i % 8 < 2:
                p, m = foot_on_geodesic(e2, one, s3, c3, om+h, x["sigma"]), foot_on_geodesic(e2, one, s3, c3, om-h, x["sigma"]); dl = 2*h-p["Gamma"]+m["Gamma"]; slope[0] = max(slope[0], float(abs(dl/(2*h)-x["slope"]))); slope[1] = max(slope[1], float(abs((p["D"]-m["D"])/dl-x["g"])))
        for i in range(cases):
            b3 = math.asin(u(-1, 1)) if i % 4 else rng.choice([-1, 1])*(math.pi/2-10**u(-6, -1)); a = u(0, 2*math.pi) if i % 5 else math.pi/2*rng.integers(0, 4)+10**u(-8, -1); s3, c3, sa, ca = mp.sin(b3), mp.cos(b3), mp.sin(a), mp.cos(a)
            chi = mp.asin(u(-.88, .88)*c3*(10**u(-6, 0) if i % 3 == 0 else 1)); x = foot_on_loxodrome(e2, s3, c3, sa, ca, chi); p, D, c = x["p"], x["D"], x["c"]
            if c <= 0: continue
            k = "|p| <= 0.4" if abs(p) <= .4 else "|p| > 0.4"; count[k] += 1; d1, t1, gap, rate = loxodrome_foot(e2, s3, c3, sa, ca, p); error = float(abs(d1-D)); worst[k] = max(worst[k], error, float(abs(t1-x["t"])*c))
            # the bound of Proposition 40 for this gap
            limit = float(mp.sqrt(1+max(rate**2, x["rate"]**2))/(4*mp.sqrt(1-e2))*gap**2); assert error <= limit+1e-32, (error, limit, float(gap), float(p)); bound = [max(bound[0], limit), max(bound[1], float(abs(gap)))]
            if i % 8 < 2:
                q = c3*mp.mpf(10)**-10; v, y = foot_on_loxodrome(e2, s3, c3, sa, ca, chi+q), foot_on_loxodrome(e2, s3, c3, sa, ca, chi-q); slope[2] = max(slope[2], float(abs((v["D"]-y["D"])/(v["p"]-y["p"])/c-1))); slope[4] = max(slope[4], float(abs((v["t"]-y["t"])/(v["p"]-y["p"])-x["rate"])))
    # the function of the proof on the sphere against the derivative of the distance
    for i in range(cases):
        y3, y, a, l = u(-3, 3), u(-3, 3), u(0, 2*math.pi), u(-math.pi, math.pi); dist = lambda t: (mp.sinh(y+t*mp.cos(a))*mp.sinh(y3)+mp.cos(l+t*mp.sin(a)))/(mp.cosh(y+t*mp.cos(a))*mp.cosh(y3)); lhs = (mp.expj(-a)*mp.sinh(mp.mpc(y, l))).real
        slope[3] = max(slope[3], float(abs((dist(h)-dist(-h))/(2*h)*mp.cosh(y)**2*mp.cosh(y3)-(mp.cos(a)*mp.sinh(y3)-lhs))/mp.cosh(y)**2/mp.cosh(y3)))
    print("   slopes against differences: d lambda/d omega %.1e, d D/d lambda %.1e, d D/d p %.1e (relative), derivative on the sphere %.1e, d t/d p %.1e" % tuple(slope)); assert max(slope) < 1e-15
    print("   loxodromes: the second geodesic leaves a gap of at most %.1e, and the bound of Proposition 40 is at most %.1e" % (bound[1], bound[0]))
    print("   largest errors in units of a: "+", ".join("%s %.1e (%d cases)" % (k, v, count[k]) for k, v in worst.items())); mp.mp.dps = 15; return worst, count


# ---------------------------------------------------------------- Appendix K.3: two loxodromes
class MeridianSums:
    """The two series on one ellipsoid. The coefficients come from 96 equally spaced values of the conformal latitude."""

    def __init__(s, f, terms=12, points=96):
        s.f = mp.mpf(f); s.e2 = s.f*(2-s.f); s.e = mp.sqrt(s.e2); s.m = 2*mp.ellipe(s.e2)/mp.pi
        x = [mp.pi*(j+mp.mpf(1)/2)/points for j in range(points)]; phi = [s.latitude(mp.sin(y)) if mp.cos(y) > 0 else mp.pi-s.latitude(mp.sin(y)) for y in x]
        s.p = [2*mp.fsum((a-b)*mp.sin(2*k*b) for a, b in zip(phi, x))/points for k in range(1, terms+1)]
        s.q = [2*mp.fsum((s.length(a)/s.m-b)*mp.sin(2*k*b) for a, b in zip(phi, x))/points for k in range(1, terms+1)]

    def latitude(s, y):
        """The geodetic latitude for the sine y of the conformal latitude, by repeated substitution."""
        psi, t = mp.atanh(y), y
        while True:
            new = mp.tanh(psi+s.e*mp.atanh(s.e*t))
            if abs(new-t) < mp.mpf(10)**(3-mp.mp.dps): return mp.asin(new)
            t = new

    def isometric(s, phi): return mp.atanh(mp.sin(phi))-s.e*mp.atanh(s.e*mp.sin(phi))

    def length(s, phi):
        """The length of the meridian from the equator."""
        return mp.ellipe(phi, s.e2)-s.e2*mp.sin(phi)*mp.cos(phi)/mp.sqrt(1-s.e2*mp.sin(phi)**2)

    def at_length(s, mu):
        """The inverse of this function, by repeated substitution."""
        x = mu/s.m
        while abs(d := (mu-s.length(x))/s.m) > mp.mpf(10)**(3-mp.mp.dps): x += d
        return x+d

    def sums(s, x, terms=6): return x+mp.fsum(c*mp.sin(2*k*x) for k, c in enumerate(s.p[:terms], 1)), s.m*(x+mp.fsum(c*mp.sin(2*k*x) for k, c in enumerate(s.q[:terms], 1)))


def check_two_loxodromes(pairs=1200):
    print("23. Proposition 38: crossings of two loxodromes"); mp.mp.dps = 45; rng = np.random.default_rng(23); u = rng.uniform; b = MeridianSums(mp.mpf(10)**9/298257223563)
    # the constants in the proof of (c)
    C, H = mp.mpf(6), mp.acosh(6); Q = b.e*mp.atanh(b.e*C); M = C*Q/(2-mp.cosh(Q)-C*mp.sinh(Q)); r = mp.exp(-2*(H-mp.mpf("0.36"))); assert M < mp.mpf("0.36")
    slope = (1-b.e2)/b.m; far = max(slope*((1-b.e2*C*C)**mp.mpf(-1.5)-1)+abs(slope-1), 0)*H+abs(b.length(mp.pi/4)/b.m-mp.pi/4)*2+M; assert far < 2
    tail = lambda n, w: 2*w*r**n/(1-r)
    place = mp.fsum(abs(c) for c in b.p[6:])+tail(13, M); ratio = (mp.fsum(2*k*abs(c) for k, c in enumerate(b.q[6:], 7))+mp.fsum(2*k*2*far*r**k for k in range(13, 60)))/(1-mp.fsum(2*k*abs(c) for k, c in enumerate(b.q, 1))-mp.fsum(4*k*far*r**k for k in range(13, 60)))
    q_sum, q_all = (mp.fsum(2*k*abs(c) for k, c in enumerate(b.q[i:], i+1))+mp.mpf("1e-21") for i in (6, 0))
    print("   sums of the coefficients behind the sixth term %.4e and %.4e, errors that they allow %.4e for the latitude and %.4e for the lengths, claimed 2.2e-18 and 6e-19" % (place, q_sum, place, ratio)); assert place < 2.2e-18 and ratio < 6e-19 and q_all < .0017
    largest = [mp.mpf(0)]*3; turns = 0
    for i in range(pairs):
        kind = i % 4; phi = [mp.asin(mp.mpf(u(-1, 1))*mp.mpf("0.9999")) for _ in range(2)]; lam = mp.mpf(u(-math.pi, math.pi)); al = [mp.mpf(u(-math.pi, math.pi)) for _ in range(2)]
        if kind == 1: d = 10**u(-7, -1); phi[1] = phi[0]*(1-mp.mpf(d)); lam = mp.mpf(d*u(-1, 1))
        if kind == 2: al = [mp.pi/2*rng.choice([-1, 1])+mp.mpf(10**u(-4, -1)*rng.choice([-1, 1])) for _ in range(2)]
        if kind == 3: al[1] = al[0]+mp.mpf(10**u(-6, -1))
        psi, mu = [b.isometric(x) for x in phi], [b.length(x) for x in phi]; psi12 = psi[1]-psi[0]; (s1, c1), (s2, c2) = [(mp.sin(x), mp.cos(x)) for x in al]; nu = mp.sin(al[0]-al[1])
        if min(abs(c1), abs(c2), abs(nu)) < 1e-9: continue
        def ways(k): return ((lam+2*mp.pi*k)*c2-psi12*s2)/nu, ((lam+2*mp.pi*k)*c1-psi12*s1)/nu
        def lengths(k):
            t1, _ = ways(k); y = b.latitude(mp.tanh(psi[0]+t1*c1)); m = b.length(y); return y, (m-mu[0])/c1, (m-mu[1])/c2
        # (a) both lengths lead to the same point
        k = int(rng.integers(-3, 4)); t1, t2 = ways(k); x = psi[0]+t1*c1
        if abs(x) < 25:
            y, L1, L2 = lengths(k); assert abs(x-psi[1]-t2*c2) < 1e-30*(1+abs(x))
            ends = [lon+s/c*(b.isometric(b.at_length(m+L*c))-p) for lon, s, c, p, m, L in ((0, s1, c1, psi[0], mu[0], L1), (lam+2*mp.pi*k, s2, c2, psi[1], mu[1], L2))]; largest[0] = max(largest[0], abs(ends[0]-ends[1])*mp.cos(y))
            # (c) the six terms
            chi = [mp.asin(mp.tanh(p)) for p in (*psi, x)]; (p0, m0), (p1, m1), (p2, m2) = [b.sums(z) for z in chi]; largest[1] = max(largest[1], abs(p2-y))
            for L, c, m in ((L1, c1, m0), (L2, c2, m1)):
                if abs(L) > 1e-20: largest[2] = max(largest[2], abs((m2-m)/c/L-1))
        # (b) the smallest sum of the lengths
        flat = (s2, c2) if abs(c1) <= abs(c2) else (s1, c1); kappa = (psi12*flat[0]/flat[1]-lam)/(2*mp.pi); other = (psi12*(s1*c2 if flat == (s2, c2) else s2*c1)/(c1*c2)-lam)/(2*mp.pi)
        low, high = int(mp.floor(min(kappa, other)))-2, int(mp.ceil(max(kappa, other)))+2
        if high-low > 400: low, high = int(mp.floor(kappa))-200, int(mp.ceil(kappa))+200
        k = np.arange(low, high+1); x = np.arctan(np.sinh(np.clip(float(psi[0]+ways(low)[0]*c1)+(k-low)*float(2*mp.pi*c1*c2/nu), -40, 40)))
        m = float(b.m)*(x+sum(float(c)*np.sin(2*j*x) for j, c in enumerate(b.q[:6], 1))); cost = abs(m-float(mu[0]))/abs(float(c1))+abs(m-float(mu[1]))/abs(float(c2))
        near = min(cost[int(q(kappa))-low] for q in (mp.floor, mp.ceil)); assert near <= cost.min()*(1+1e-11)+1e-11, (i, kind, near, cost.min()); turns = max(turns, high-low+1)
    print("   %d pairs: gap between the ends %.1e, error of the latitude %.2e, relative error of the lengths %.2e; up to %d crossings compared" % (pairs, *largest, turns)); assert largest[0] < 1e-28 and largest[1] < 2.2e-18 and largest[2] < 6e-19; mp.mp.dps = 15
    return dict(pairs=pairs, turns=int(turns), gap=float(largest[0]), place=float(largest[1]), length=float(largest[2]), p_sum=float(place), q_sum=float(q_sum), q_all=float(q_all), bound_place=float(place), bound_length=float(ratio))


# ---------------------------------------------------------------- Appendix J.4: one formula for all pairs of points
def slope_between(f, s1, c1, s2, c2, omega, nodes=40):
    """d lambda / d omega = m12 / (a sin(sigma12)), with Karney's formula for the reduced length m12"""
    so, co = mp.sin(omega), mp.cos(omega); y1, x1, x2 = c2*so, c1*s2-s1*c2*co, c1*s2*co-s1*c2; ss = mp.hypot(y1, x1); sg = mp.atan2(ss, s1*s2+c1*c2*co); g1, g2 = c1*x1/ss, c2*x2/ss; ep2 = f*(2-f)/(1-f)**2
    d = [(b*sg, mp.sqrt(1+ep2*((s1*mp.sin((1-t)*sg)+s2*mp.sin(t*sg))/ss)**2)) for t, b in gauss(nodes)]; J = mp.fsum(b*(v-1/v) for b, v in d)
    return (1-f)*(mp.sqrt(1+ep2*s2*s2)*g1*s2-mp.sqrt(1+ep2*s1*s1)*s1*g2-g1*g2*J)/(s1*s1+g1*g1)/ss


def four_samples(f, s1, c1, s2, c2, lam, H=mp.mpf(1)/128):
    """the place from four samples, their center and scale, and whether the pair is next to the antipode"""
    e2 = f*(2-f); E = e2/2; b, d, z = c1*c2, s1*s2, s1**2+s2**2; C = d+b*mp.cos(lam); near = lam > mp.pi/2 and 8*(1-C)*(1+C) < b*b
    if near:
        X = mp.pi-lam; g = abs(s1+s2)/b; less = 1-E*b; k0 = e2*mp.sqrt(b)*mp.pi*mp.fsum(v/(1+mp.sqrt(1-e2+e2*(1-b)*mp.sin(mp.pi*t)**2)) for t, v in gauss(40)); p, q = (X/k0)**2, (less*g/k0)**2
        mu = max(mp.re(r) for r in mp.polyroots([1, 2, 1-p-q, -2*q, -q], maxsteps=200, extraprec=80) if abs(mp.im(r)) < mp.mpf(10)**-15*(1+abs(r))); x = X*mu/(1+mu)/less; center, W = mp.pi-x, mp.hypot(x, g)/4
    else:
        _, q, _, _, q1, _ = sphere_terms(b, d, z, lam); v = E*q*(1+E*q1); center, W = lam+v, 2*v
    N = D = mp.mpf(0)
    for j in range(4):
        th = (2*j+1)*mp.pi/8; t = H*mp.cos(th); F = lam-longitude_between(f, s1, c1, s2, c2, center+W*t)
        if F == 0: N, D = t, 1; break
        N += (-1)**j*mp.sin(th)/F*t; D += (-1)**j*mp.sin(th)/F
    return center+W*N/D, center, W, near


def at_place(f, s1, c1, s2, c2, lam, om):
    """omega and the length in units of a from the geodesic at the place om, with the terms of the second order in the missing longitude"""
    e2 = f*(2-f); _, S, w, I = arc_between(f, s1, c1, s2, c2, om); delta = lam-om+e2*S*I; slope = slope_between(f, s1, c1, s2, c2, om); _, _, _, S1, _, q2 = sphere_terms(c1*c2, s1*s2, s1**2+s2**2, om)
    return om+delta/slope+e2/2*q2/(2*slope)*(delta/slope)**2, w+e2*S*S*I+S*(lam-om)+S1/(2*slope)*delta**2, delta


def slopes(F, x, h):
    """the first four derivatives of F at x from five values"""
    v = [F(x+j*h) for j in (-2, -1, 0, 1, 2)]
    return (v[3]-v[1])/(2*h), (v[3]-2*v[2]+v[1])/h**2, (v[4]-2*v[3]+2*v[1]-v[0])/(2*h**3), (v[4]-4*v[3]+6*v[2]-4*v[1]+v[0])/h**4


def local_bounds(f, x, om):
    """left and right sides of the bounds of Appendix J.6 for the derivatives of lambda at one place, as quotients"""
    s1, c1, s2, c2 = x; e2 = f*(2-f); E = e2/2; E1 = mp.mpf("0.00175")*E; b, d, z = c1*c2, s1*s2, s1**2+s2**2; root = mp.sqrt(b); C = d+b*mp.cos(om); ss = mp.sqrt((1-C)*(1+C)); m = mp.sqrt((1+C)/(2*b)); i, M = 1/m, max(mp.mpf(1), 1/m)
    step = mp.mpf(10)**-10*min(mp.mpf(1), ss/root); G = slopes(lambda t: t-longitude_between(f, *x, t), om, step); _, _, _, S1, q1, q2 = sphere_terms(b, d, z, om); S = b*mp.sin(om)/ss; rest = abs(G[1]-E*q2); lam = 1-G[0]
    part = {"Gamma'": abs(G[0])*m/(mp.mpf("0.01631")*root), "Gamma''": abs(G[1])/(mp.mpf("0.01092")*root*(1+3.5*i**2)), "Gamma'''": abs(G[2])/(mp.mpf("0.01095")*root*i*(4.5+12.75*i**2)), "Gamma''''": abs(G[3])/(mp.mpf("0.01101")*root*(1+27.5*i**2+61.5*i**4)),
            "Gamma''-eq''": rest/(4*mp.pi*E1*root*(1+3.5*i**2)), "q''": abs(q2)/(mp.pi*root*(1+3.5*i**2)), "slope": mp.mpf("0.9")/lam, "lambda''": abs(G[1])/(mp.mpf("1.63")*M*lam), "lambda'''": abs(G[2])/(mp.mpf("4.4")*M**2*lam), "lambda''''": abs(G[3])/(mp.mpf("16.5")*M**3*lam), "rest": 90*rest/(M*lam),
            "S' plain": abs(S1)*ss/(2*b)}
    sine = slopes(lambda t: sphere_terms(b, d, z, t)[0], om, step); part["S'' plain"] = abs(sine[1])/(root*(1+6*b/ss**2))
    if m <= 0.25:
        turn = lambda v: v*e2*mp.pi*mp.fsum(k/(1+mp.sqrt(1-e2*(v*v+(1-v*v)*mp.cos(mp.pi*t)**2))) for t, k in gauss(40)); T = slopes(turn, S, mp.mpf(10)**-10*S); P = T[0]*abs(S1); a1 = abs(sine[0])
        part.update({"S'": a1/(mp.mpf("0.5165")*root*M), "sign of S'": S1/(mp.mpf("0.56")*root*m), "S''": abs(sine[1])/(S+1.6*M*a1), "S'''": abs(sine[2])/(a1*(2+mp.mpf("4.22")*M**2)+1.6*M*S), "S''''": abs(sine[3])/(S*(2+mp.mpf("6.67")*M**2)+a1*(9.5*M+mp.mpf("15.51")*M**3)),
                     "half 1": abs(T[0]-mp.pi*E)/(2*mp.pi*E1), "half 2": abs(T[1])/(5*mp.pi*E1), "half 3": abs(T[2])/(19*mp.pi*E1), "half 4": abs(T[3])/(78*mp.pi*E1), "slope, parts": abs(lam-P-1)/mp.mpf("0.02"), "rest near": rest/(mp.pi*E1*(3*M**2+21)), "rest near, slope": rest/(mp.mpf("0.0102")*M*P+mp.mpf("0.0004"))})
    return part


def center_bounds(f, x, l, star, center, W, near):
    """the same for the distance of the explicit center from the solution"""
    s1, c1, s2, c2 = x; e2 = f*(2-f); E = e2/2; b, d, z = c1*c2, s1*s2, s1**2+s2**2; root = mp.sqrt(b); C = d+b*mp.cos(star); ss = mp.sqrt((1-C)*(1+C)); m = mp.sqrt((1+C)/(2*b)); sg = mp.atan2(ss, C)
    if not near:
        v = star-l; _, _, _, _, q1, q2 = sphere_terms(b, d, z, l)
        return {"v": v/(mp.mpf("0.010854")*root), "v, arc": v/(mp.mpf("0.00346")*root*sg), "m": mp.mpf("0.17")*root/m, "q'": abs(q1)/(1+50*mp.pi/17), "q'', far": root*abs(q2)/(mp.mpf("122.2")*mp.pi), "center": abs(center-star)/(mp.mpf("0.0103")*v), "sine": b*sg/ss/mp.mpf("9.25"), "scale": W/(mp.mpf("2.03")*v)}
    X = mp.pi-star; g = abs(s1+s2)/b; rho = mp.hypot(X, g); S = b*mp.sin(X)/ss; k0 = e2*root*mp.pi*mp.fsum(k/(1+mp.sqrt(1-e2+e2*(1-b)*mp.sin(mp.pi*t)**2)) for t, k in gauss(40))
    return {"m": 30*m**2/b, "rho": rho/mp.mpf("0.3713"), "rho, low": 2*m/rho, "rho, top": rho/(2*m*mp.sqrt(1+m*m)), "S": abs(S-root*X/rho)/(mp.mpf("0.26")*root*X*rho), "short arc": abs(S*(mp.pi-sg)-b*X)/(mp.mpf("0.26")*b*X*rho**2),
            "equation": abs(mp.pi-l-(1-E*b)*X-k0*X/rho)/(mp.mpf("0.00119")*rho+mp.pi/2*mp.mpf("0.00175")*E*b*root*(g/rho)**2), "center": abs(center-star)/(mp.mpf("0.0013")*rho), "slope": (1-slopes(lambda t: t-longitude_between(f, *x, t), star, mp.mpf(10)**-10*m)[0])*m/mp.mpf("0.2"),
            "sine": root*m/ss/mp.mpf("0.51"), "length": 2/arc_between(f, *x, star)[2], "scale": W/(mp.mpf("0.2504")*rho)}


def step_bounds(f, x, l, star, exact, near, eta, side):
    """the errors of one step from a place at the distance eta in units of v or rho, as quotients of both sides"""
    s1, c1, s2, c2 = x; unit = mp.hypot(mp.pi-star, (s1+s2)/(c1*c2)) if near else star-l; om, s, _ = at_place(f, *x, l, star+side*eta*unit); error = abs(longitude_between(f, *x, om)-l), abs(om-star)/unit, abs(s-exact)/exact
    k = [mp.mpf(t) for t in (("1.45e-4", "4", "0.014", "11.3", "0", "1.68") if near else ("6e-7", "1.3e-4", "4.3e-4", "0.012", "0", "3.5e-5"))]; return {"step, "+name: e/(k[2*j]*eta**2+k[2*j+1]*eta**3) for j, (name, e) in enumerate(zip(("longitude", "place", "length"), error))}


def check_one_formula(pairs=2000, place=1.81e-10, bound=1e-24, length=1e-30, twice=(1e-18, 1e-21)):
    print("24. Theorem 35: one formula for all pairs of points, four samples and one geodesic, or two geodesics (70 digits)"); mp.mp.dps = 70; rng = np.random.default_rng(24); u = rng.uniform; worst = {}; total = 0; count = {}; slope_error = 0.0; gradient = [0.0, 0.0]; ratios = {}
    for f in (mp.mpf(10)**9/298257223563, mp.mpf(1)/290):
        e2 = f*(2-f)
        for kind in ("anywhere", "at most 0.1 rad apart", "next to the antipode", "between the two cases", "next to the poles"):
            for i in range(pairs//10):
                b1 = math.asin(u(-1, 1)) if kind != "next to the poles" else rng.choice([-1, 1])*(math.pi/2-10**u(-6, -1)); r, d = 10**u(-7, -1), u(0, 2*math.pi); k = math.cos(b1)
                if kind == "at most 0.1 rad apart": b2, lam = b1+r*math.cos(d), r*abs(math.sin(d))/k
                elif kind == "next to the antipode": r = 10**u(-7, -.6); b2, lam = -b1+r*math.cos(d)*k*k, math.pi-r*abs(math.sin(d))*k
                elif kind == "between the two cases": r = .354*(1+u(-.03, .03)); b2, lam = -b1+r*math.cos(d)*k*k, math.pi-r*abs(math.sin(d))*k
                else: b2, lam = (math.asin(u(-1, 1)) if rng.random() < .5 or kind == "anywhere" else -b1*(1-10**u(-9, -2))), u(0, math.pi)
                if not (abs(b2) < math.pi/2 and 0 < lam < math.pi and b1+b2 != 0): continue
                B1, B2, l = mp.mpf(b1), mp.mpf(b2), mp.mpf(lam); x = mp.sin(B1), mp.cos(B1), mp.sin(B2), mp.cos(B2); om, center, W, near = four_samples(f, *x, l); omega, s, delta = at_place(f, *x, l, om); star, exact = solution(f, *x, om, l)
                first = at_place(f, *x, l, center)[0]; second, s2, _ = at_place(f, *x, l, first)
                key = "next to the antipode" if near else "all others"; total += 1; count[key] = count.get(key, 0)+1
                e = [float(v) for v in (128*abs(star-center)/W, abs(star-om)/W, abs(longitude_between(f, *x, omega)-l), abs(s-exact)/exact, abs(longitude_between(f, *x, second)-l), abs(s2-exact)/exact)]; worst[key] = [max(p, q) for p, q in zip(worst.get(key, [0]*6), e)]
                # the inequalities of the proof, as quotients of both sides
                part = [("around the solution", local_bounds(f, x, star)), ("at a random place", local_bounds(f, x, mp.mpf(u(0, math.pi)))), (key, center_bounds(f, x, l, star, center, W, near)), (key, step_bounds(f, x, l, star, exact, near, mp.mpf(10)**u(-6, 0)*mp.mpf("0.0013" if near else "0.0103"), rng.choice([-1, 1])))]
                for group, values in part:
                    for a, v in values.items(): assert v <= 1, (kind, i, group, a, float(v)); ratios[group, a] = max(ratios.get((group, a), 0.0), float(v))
                if i < 4:
                    # the slope from the reduced length, and derivatives with a constant place against the exact ones
                    h = mp.mpf(10)**-22; G1 = 1-(longitude_between(f, *x, om+h)-longitude_between(f, *x, om-h))/(2*h); slope_error = max(slope_error, float(abs(slope_between(f, *x, om)/(1-G1)-1)))
                    so, co = mp.sin(star), mp.cos(star); y1, x1, x2 = x[3]*so, x[1]*x[2]-x[0]*x[3]*co, x[1]*x[2]*co-x[0]*x[3]; sn = mp.hypot(y1, x1); exact_slope = (longitude_between(f, *x, star+h)-longitude_between(f, *x, star-h))/(2*h)
                    want = [-mp.sqrt(1-e2*x[1]**2)*x1/sn, mp.sqrt(1-e2*x[3]**2)*x2/sn, x[1]*y1/sn]; got, turn = [], []
                    for j in range(3):
                        ends = []
                        for sign in (1, -1): v = [B1, B2, l]; v[j] += sign*h; ends.append(at_place(f, mp.sin(v[0]), mp.cos(v[0]), mp.sin(v[1]), mp.cos(v[1]), v[2], om)[:2])
                        got.append((ends[0][1]-ends[1][1])/(2*h)); turn.append((ends[0][0]-ends[1][0])/(2*h))
                    gradient[0] = max(gradient[0], float(max(abs(p-q) for p, q in zip(got, want)))); gradient[1] = max(gradient[1], float(abs(turn[2]*exact_slope-1)))
    for k, v in worst.items():
        print("   %s (%d pairs): solution within %.3f of the half width of the samples, error of the place %.1e of their scale, final error of the longitude %.1e, of the length %.1e (relative), with two geodesics %.1e and %.1e" % (k, count[k], *v))
        assert v[0] < 1 and v[1] < place and v[2] < bound and v[3] < length and v[4] < twice[0] and v[5] < twice[1]
    for k in dict.fromkeys(group for group, _ in ratios): print("   inequalities of the proof, %s, largest quotient of both sides: %s" % (k, ", ".join("%s %.2f" % (a, v) for (group, a), v in ratios.items() if group == k)))
    print("   d lambda/d omega from the reduced length: relative error %.1e" % slope_error); assert slope_error < 1e-20
    print("   derivatives with a constant place: largest error %.1e for the slopes of the length and %.1e (relative) for d omega/d lambda" % tuple(gradient)); assert gradient[0] < 1e-15 and gradient[1] < 1e-10; mp.mp.dps = 15
    both = [max(v[j] for v in worst.values()) for j in range(6)]; return dict(pairs=total, near=count["next to the antipode"], start=both[0], place=both[1], longitude=both[2], length=both[3], longitude_twice=both[4], length_twice=both[5], slope=gradient[0], turn=gradient[1])


# ---------------------------------------------------------------- Section 8: how a crossing moves
class Track:
    """A geodesic ("g") or a loxodrome ("r") through the point (phi, lam) with the azimuth al, in units of a.  Places on a geodesic are arcs from its node."""

    def __init__(s, f, kind, phi, lam, al):
        s.f, s.e2, s.kind, s.phi, s.lam, s.sn, s.cs = f, f*(2-f), kind, phi, lam, mp.sin(al), mp.cos(al)
        if kind == "g": b = mp.atan((1-f)*mp.tan(phi)); s.S, s.C = mp.cos(b)*s.sn, mp.hypot(s.cs, s.sn*mp.sin(b)); s.start = mp.atan2(mp.sin(b), mp.cos(b)*s.cs)

    def radii(s, phi):
        """radius of curvature of the meridian, and radius of the parallel"""
        w = mp.sqrt(1-s.e2*mp.sin(phi)**2); return (1-s.e2)/w**3, mp.cos(phi)/w

    def psi(s, phi): e = mp.sqrt(abs(s.e2)); x = e*mp.sin(phi); return mp.asinh(mp.tan(phi))-(e*mp.atanh(x) if s.f > 0 else -e*mp.atan(x))

    def meridian(s, a, b): return mp.fsum(v*s.radii(t)[0] for t, v in nodes_on(a, b, max(1, int(mp.ceil(abs(b-a)*16/mp.pi)))))

    def between(s, x, y):
        """longitude, length, reduced length, and scale between two arcs of a geodesic"""
        W = lambda t: mp.sqrt(1-s.e2+s.e2*(s.C*mp.sin(t))**2); k = 1-s.f; q = [(v, W(t)) for t, v in nodes_on(x, y, max(1, int(mp.ceil(abs(y-x)*16/mp.pi))))]; J = mp.fsum(v*(w/k-k/w) for v, w in q)
        (s1, c1, w1), (s2, c2, w2) = [(mp.sin(t), mp.cos(t), W(t)/k) for t in (x, y)]; turn = mp.atan2(s.S*s2, c2)-mp.atan2(s.S*s1, c1)-s.e2*s.S*mp.fsum(v/(1+w) for v, w in q)
        return turn, mp.fsum(v*w for v, w in q), k*(w2*c1*s2-w1*s1*c2-c1*c2*J), c1*c2+(w2*s1*s2-s1*c2*J)/w1

    def point(s, x):
        """latitude, longitude, and azimuth at an arc of a geodesic"""
        g = s.C*mp.cos(x); return mp.atan(s.C*mp.sin(x)/mp.hypot(s.S, g)/(1-s.f)), s.lam+s.between(s.start, x)[0], mp.atan2(s.S, g)

    def passage(s, phi, near):
        """longitude at which the curve reaches a latitude, and the length up to this point; the arc lies next to a given one"""
        if s.kind == "r": return s.lam+(s.psi(phi)-s.psi(s.phi))*s.sn/s.cs, s.meridian(s.phi, phi)/s.cs
        x = mp.asin(mp.sin(mp.atan((1-s.f)*mp.tan(phi)))/s.C); x = x if mp.cos(near) > 0 else mp.pi-x; x += 2*mp.pi*mp.nint((near-x)/(2*mp.pi)); turn, length, _, _ = s.between(s.start, x); return s.lam+turn, length

    def shift(s, rates, phi, near, azimuth):
        """velocity across the curve at a place from Theorem 14(b) and (c), for the rates of the latitude, the longitude, and the azimuth at its start"""
        M, R = s.radii(s.phi); r = s.radii(phi)[1]
        if s.kind == "r": return r*(s.cs*rates[1]-s.sn*M/R*rates[0]+(s.psi(phi)-s.psi(s.phi))/s.cs*rates[2])
        _, _, m, scale = s.between(s.start, near); return r*mp.cos(azimuth)*rates[1]-scale*M*s.sn*rates[0]+m*rates[2]


def motion(first, second, shifts, azimuths, phi):
    """rates of the latitude and of the longitude of a crossing from Theorem 14(a), and its velocity to the north and to the east"""
    (y1, y2), (a1, a2) = shifts, azimuths; nu = mp.sin(a1-a2); north, east = (y2*mp.cos(a1)-y1*mp.cos(a2))/nu, (y2*mp.sin(a1)-y1*mp.sin(a2))/nu; M, R = first.radii(phi); return north/M, east/R, north, east


def two_cities(f, x):
    """the third crossing of the curves between two places: the pair, its arcs, the crossing, and both lengths"""
    f = mp.mpf(f); p1, l1, p2, l2 = x; (s1, c1), (s2, c2) = [(mp.sin(t), mp.cos(t)) for t in (mp.atan((1-f)*mp.tan(p)) for p in (p1, p2))]; om, _ = solution(f, s1, c1, s2, c2, l2-l1+f, l2-l1); g = Track(f, "g", p1, l1, mp.atan2(c2*mp.sin(om), c1*s2-s1*c2*mp.cos(om)))
    r = Track(f, "r", p1, l1, mp.atan2(l2-l1, g.psi(p2)-g.psi(p1))); c = Exact(f, mp.atan2(g.S, g.C), mp.atan2(r.sn, r.cs)); xi = c.G(g.start); y = c.solve(xi, -c.sc, c.sc); phi, lam, az = g.point(y); end = g.start+mp.atan2(mp.hypot(c2*mp.sin(om), c1*s2-s1*c2*mp.cos(om)), s1*s2+c1*c2*mp.cos(om))
    return dict(g=g, r=r, c=c, xi=xi, arc=y, end=end, place=(phi, lam, g.between(g.start, y)[1], r.meridian(p1, phi)/r.cs), azimuth=az)


def check_motion(pairs=40, bulk=400):
    print("25. Theorem 14, Corollaries 15 and 33: how a crossing moves"); mp.mp.dps = 40; rng = np.random.default_rng(25); u = lambda a, b: mp.mpf(rng.uniform(a, b)); h = mp.mpf(10)**-13; worst = [0.0]*3; total = 0
    for f in FIGURES:
        f = mp.mpf(10)**9/298257223563 if f == WGS84 else mp.mpf(str(f))
        for kinds in ("gr", "gg", "rr"):
            for _ in range(pairs):
                # the crossing and the azimuths there come first
                phi = mp.asin(u(-.95, .95)); az = [u(-math.pi, math.pi) for _ in kinds]
                while abs(mp.sin(az[0]-az[1])) < .02 or min(abs(mp.cos(a)) for a in az) < .05: az = [u(-math.pi, math.pi) for _ in kinds]
                tracks, arcs, rates, shifts = [], [], [], []
                for kind, a in zip(kinds, az):
                    if kind == "g": way, arc = Track(f, "g", phi, mp.mpf(0), a), u(-4, 4); t = Track(f, "g", *way.point(way.start-arc)); near = t.start+arc
                    else: q = mp.asin(u(-.95, .95)); t = Track(f, "r", q, mp.mpf(0), a); t.lam = (t.psi(q)-t.psi(phi))*t.sn/t.cs; near = None
                    v = [u(-1, 1) for _ in range(3)]; tracks.append(t); arcs.append(near); rates.append(v); shifts.append(t.shift(v, phi, near, a))
                dp, dl, north, east = motion(*tracks, shifts, az, phi); size = mp.hypot(north, east); total += 1
                for kind, t, near, v, a, y in zip(kinds, tracks, arcs, rates, az, shifts):
                    # both changed curves pass the changed place, and the lengths follow
                    ends = []
                    for e in (h, -h): moved = Track(f, kind, t.phi+e*v[0], t.lam+e*v[1], mp.atan2(t.sn, t.cs)+e*v[2]); l, length = moved.passage(phi+e*dp, near); ends.append((l-e*dl, length))
                    M, R = t.radii(t.phi); gap = ends[0][0]-ends[1][0]; gap -= 2*mp.pi*mp.nint(gap/(2*mp.pi)); worst[0] = max(worst[0], float(abs(gap/(2*h))/(size+1)))
                    if kind == "g": want = north*mp.cos(a)+east*mp.sin(a)-M*v[0]*t.cs-R*v[1]*t.sn
                    else: want = (north-M*v[0])/t.cs+t.passage(phi, None)[1]*t.sn/t.cs*v[2]
                    worst[1] = max(worst[1], float(abs((ends[0][1]-ends[1][1])/(2*h)-want)/(size+abs(want)+1)))
                    # the levers
                    if kind == "g": x = near+u(-2, 2); q, _, b = t.point(x); lever = (t.between(near, x)[2]*t.shift(v, t.phi, t.start, mp.atan2(t.sn, t.cs))+t.between(t.start, near)[2]*t.shift(v, q, x, b))/t.between(t.start, x)[2]
                    else: q = mp.asin(u(-.95, .95)); way = lambda p: (t.psi(p)-t.psi(t.phi))/t.cs; r = t.radii(phi)[1]; lever = r*((way(q)-way(phi))*t.shift(v, t.phi, None, a)/R+way(phi)*t.shift(v, q, None, a)/t.radii(q)[1])/way(q)
                    worst[2] = max(worst[2], float(abs(lever-y)/(1+abs(y))))
    print("   %d pairs of curves: both changed curves pass the changed crossing to %.1e, slopes of the lengths %.1e, levers %.1e" % (total, *worst)); assert max(worst) < 1e-18
    # the third crossing between Cape Town and Tokyo, if one of the cities moves
    mp.mp.dps = 45; d = mp.pi/180; cities = [mp.mpf(x)*d for x in ("-33.9", "18.4", "35.7", "139.7")]; x = two_cities(mp.mpf(10)**9/298257223563, cities); g, r, (phi, lam, sg, sr) = x["g"], x["r"], x["place"]; al = mp.atan2(r.sn, r.cs); a1 = mp.atan2(g.sn, g.cs); _, _, a2 = g.point(x["end"]); m1, m2, m = g.between(g.start, x["arc"])[2], g.between(x["arc"], x["end"])[2], g.between(g.start, x["end"])[2]
    way = lambda p, q: (r.psi(q)-r.psi(p))/r.cs; t1, t2, t = way(cities[0], phi), way(phi, cities[2]), way(cities[0], cities[2]); gap = mp.mpf(0); a = mp.mpf("6378.137"); table = []
    print("   azimuths at the third crossing %.4f and %.4f, 1/|nu| = %.3f; motion in km for each km" % (x["azimuth"]/d, al/d, 1/abs(mp.sin(x["azimuth"]-al))))
    for j, name in enumerate(("Cape Town north", "Cape Town east", "Tokyo north", "Tokyo east")):
        p, b = (cities[0], a1) if j < 2 else (cities[2], a2); M, R = g.radii(p); right = (lambda b: -mp.sin(b)) if j % 2 == 0 else mp.cos; y = [(m2 if j < 2 else m1)/m*right(b), g.radii(phi)[1]*(t2 if j < 2 else t1)/t*right(al)/R]; dp, dl, north, east = motion(g, r, y, (x["azimuth"], al), phi)
        start = (mp.cos(a1), mp.sin(a1), 1, 0) if j == 0 else (mp.sin(a1), mp.cos(a1), 0, 1) if j == 1 else (0, 0, 0, 0); turn = {0: mp.sin(al)/R/t, 1: -mp.cos(al)/R/t, 2: -mp.sin(al)/R/t, 3: mp.cos(al)/R/t}[j]
        rate = [dp, dl, north*mp.cos(x["azimuth"])+east*mp.sin(x["azimuth"])-start[0], (north-start[2])/r.cs+sr*r.sn/r.cs*turn]; unit = 1/(M if j % 2 == 0 else R); ends = [two_cities(g.f, [c+e*unit*(i == j) for i, c in enumerate(cities)])["place"] for e in (mp.mpf(10)**-14, -mp.mpf(10)**-14)]
        gap = max(gap, max(abs((v-w)/(2*mp.mpf(10)**-14)/z-1) for v, w, z in zip(*ends, rate))); table.append([float(q) for q in (*y, north, east, *rate[2:])]); print("   %-16s shifts %7.3f %7.3f, crossing north %7.3f and east %7.3f, lengths %7.3f %7.3f" % (name, *table[-1]))
    c, xi = x["c"], x["xi"]; near = (1-mp.cos(x["azimuth"]-al))/mp.cos(al); print("   largest relative gap to differences %.1e; safe range %.4f degrees, lost after %.4f and %.4f degrees" % (gap, near/d, (c.xc-abs(xi))/d, (c.xc+abs(xi))/d)); assert gap < 1e-20
    # the exponent of the derivatives of order n
    mp.mp.dps = 100; bearing = mp.mpf(51)/50; c = Exact(mp.mpf(10)**9/298257223563, mp.mpf(9)/10, bearing, nodes=90); size = []
    for e in (-6, -8):
        D = mp.mpf(10)**e; step = D*mp.mpf(10)**-6; v = [c.solve(c.xc-D+k*step, -c.sc, c.sc) for k in (-2, -1, 0, 1, 2)]; nu = mp.sin(mp.atan2(c.sa, c.ca*mp.cos(v[2]))-bearing)
        orders = (v[3]-v[1])/(2*step), (v[3]-2*v[2]+v[1])/step**2, (v[4]-2*v[3]+2*v[1]-v[0])/(2*step**3), (v[4]-4*v[3]+6*v[2]-4*v[1]+v[0])/step**4; size.append([q*nu**(2*n-1) for n, q in enumerate(orders, 1)])
    change = [float(abs(p/q-1)) for p, q in zip(*size)]; print("   derivatives of order 1 to 4 times nu^(2n-1): %s, change by at most %.1e when the offset comes 100 times closer to a tangency" % (", ".join("%.3g" % float(q) for q in size[1]), max(change))); assert max(change) < .02 and min(abs(q) for q in size[1]) > .01; mp.mp.dps = 15
    # the safe range
    least, count = 9.0, 0
    for f in FIGURES:
        for i in range(bulk//8):
            a0 = rng.uniform(.02, 1.5) if i % 2 else 10**rng.uniform(-3, -1); ar = rng.uniform(a0, math.pi/2) if i % 2 else math.pi/2-10**rng.uniform(-3, -1)
            c = Curve(f, a0, ar)
            if c.rho <= 1.0001: continue
            for lo, hi in ((-c.sc, c.sc), (c.sc, 2*math.pi-c.sc)):
                q = rng.uniform(0, 1, 200); q = np.where(np.arange(200) % 2, q, 10**(-6*q)); q = np.where(np.arange(200) % 4 < 2, q, 1-q); y = lo+(hi-lo)*np.clip(q, 1e-6, 1-1e-6); ga = np.arctan2(math.sin(a0), math.cos(a0)*np.cos(y)); way = np.minimum(abs(c.G(y)-c.G(lo)), abs(c.G(hi)-c.G(y))); need = 2*np.sin((ga-ar)/2)**2/math.cos(ar); good = need > 1e-6*(1+c.T); least = min(least, float((way[good]/need[good]).min())); count += int(good.sum())
    print("   safe range: %d crossings, the way to the next tangency is at least %.4f times the range" % (count, least)); assert least > 1
    return dict(pairs=total, place=worst[0], length=worst[1], lever=worst[2], table=table, gap=float(gap), range=float(near/d), count=count, least=least)


CHECKS = (check_kepler, check_count, check_sphere_count, check_secant, check_other_surfaces, check_limits, check_series, check_series_bulk, check_rates, check_sphere_series, check_example, check_residues, check_monodromy, check_groups, check_arithmetic, check_dromic, check_real_values, check_samples, check_one_bound, check_inverse, check_two_geodesics, check_feet, check_two_loxodromes, check_one_formula, check_motion)
if __name__ == "__main__":
    pick = [int(a) for a in sys.argv[1:]]
    for i, c in enumerate(CHECKS, 1):
        if not pick or i in pick: t = time.time(); c(); print("   (%.0f s)" % (time.time()-t), flush=True)
