"""Independent 80-digit Decimal Gauss-Legendre ODE oracle for ellipsoidal geodesics & loxodromes.

Zero shared series tables, formulas, or runtime code with ``dromic``, ``GeographicLib``,
or ``pyproj``. All geodesic arc lengths, pole-safe unwrapped longitudes, meridian arcs,
and loxodrome isometric latitudes are evaluated directly from their exact differential
equations using 80-digit ``decimal.Decimal`` arithmetic and composite Gauss-Legendre
quadrature whose nodes and weights are computed from scratch from Legendre polynomials.

Equations integrated directly (valid for oblate ``f > 0``, spherical ``f == 0``, and
prolate ``f < 0`` ellipsoids with ``|f| <= 0.01``):
- Clairaut auxiliary sphere: ``tan(beta) = (1 - f) * tan(phi)``,
  ``sin(alpha0) = cos(beta1) * sin(alpha1)``, ``sin(beta(sigma)) = cos(alpha0) * sin(sigma)``.
- Geodesic arc length:
  ``s(sigma2) - s(sigma1) = int_{sigma1}^{sigma2} a * sqrt(1 - e^2 * cos^2(beta(u))) du``.
- Pole-safe unwrapped geodesic longitude (zero ``cos(beta)`` division in integrand):
  ``Lambda_g(sigma2) - Lambda_g(sigma1) = (omega(sigma2) - omega(sigma1))``
  ``  - e^2 * sin(alpha0) * int_{sigma1}^{sigma2} du / (1 + sqrt(1 - e^2 * cos^2(beta(u))))``.
- Isometric latitude:
  ``psi(phi) = asinh(tan(phi)) - e * atanh(e * sin(phi))`` (oblate),
  ``psi(phi) = asinh(tan(phi)) + |e| * atan(|e| * sin(phi))`` (prolate).
- Meridian arc length:
  ``m(beta2) - m(beta1) = int_{beta1}^{beta2} a * sqrt(1 - e^2 * cos^2(beta)) d(beta)``.
"""

from __future__ import annotations

import decimal
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

D = decimal.Decimal

# Internal working precision: 84 digits (4 guard digits above 80-digit target).
_PREC: int = 84
_CTX: decimal.Context = decimal.Context(prec=_PREC)

_PI: D = D(
    "3.14159265358979323846264338327950288419716939937510"
    "58209749445923078164062862089986280348253421170679"
)
_HALF_PI: D = _CTX.divide(_PI, D(2))
_QUARTER_PI: D = _CTX.divide(_PI, D(4))
_TWO_PI: D = _CTX.multiply(_PI, D(2))
_DEG2RAD: D = _CTX.divide(_PI, D(180))
_RAD2DEG: D = _CTX.divide(D(180), _PI)

_ZERO: D = D(0)
_ONE: D = D(1)
_TWO: D = D(2)
_HALF: D = D("0.5")
_TAYLOR_TOL: D = D("1e-82")
_ROOT_TOL: D = D("1e-64")
_DEFAULT_MAX_PANEL: D = D("0.8")
_DEFAULT_GL_ORDER: int = 24

# Canonical WGS84 parameters (exact Decimal representations of the standard definition)
WGS84_A_D: D = D(6378137)
WGS84_F_D: D = _CTX.divide(_ONE, D("298.257223563"))


# ---------------------------------------------------------------------------
# 80-digit transcendental primitives (pure stdlib decimal)
# ---------------------------------------------------------------------------


def _d_from_num(val: float | int | str | D) -> D:
    if isinstance(val, D):
        return val
    if isinstance(val, int):
        return D(val)
    if isinstance(val, str):
        return D(val)
    return D.from_float(float(val))


def d_sincos_rad(x: D) -> tuple[D, D]:
    """80-digit ``(sin(x), cos(x))`` for any finite radian value ``x``."""
    with decimal.localcontext(_CTX):
        # Quadrant reduction: x = q * (pi / 2) + r with |r| <= pi / 4.
        q_dec = (x / _HALF_PI).to_integral_value(rounding=decimal.ROUND_HALF_EVEN)
        r = x - q_dec * _HALF_PI
        q_mod = int(q_dec) % 4

        # Taylor series on |r| <= pi/4 (~27 terms to 1e-82).
        r2 = r * r
        s = _ZERO
        c = _ONE
        ts = r
        tc = _ONE
        for k in range(1, 50):
            s += ts
            ts = -ts * r2 / D((2 * k) * (2 * k + 1))
            tc = -tc * r2 / D((2 * k - 1) * (2 * k))
            c += tc
            if abs(ts) < _TAYLOR_TOL and abs(tc) < _TAYLOR_TOL:
                break

        if q_mod == 0:
            return s, c
        if q_mod == 1:
            return c, -s
        if q_mod == 2:
            return -s, -c
        return -c, s


def d_sincosd(deg: D) -> tuple[D, D]:
    """80-digit ``(sin(deg), cos(deg))`` with exact quadrant and pole-colatitude reduction."""
    with decimal.localcontext(_CTX):
        k = (deg / D(360)).to_integral_value(rounding=decimal.ROUND_HALF_EVEN)
        r = deg - D(360) * k
        if r == D(-180):
            r = D(180)
        q_dec = (r / D(90)).to_integral_value(rounding=decimal.ROUND_HALF_EVEN)
        rem_deg = r - D(90) * q_dec
        q_mod = int(q_dec) % 4
        if rem_deg == _ZERO:
            s, c = _ZERO, _ONE
        else:
            s, c = d_sincos_rad(rem_deg * _DEG2RAD)
        if q_mod == 0:
            return s, c
        if q_mod == 1:
            return c, -s
        if q_mod == 2:
            return -s, -c
        return -c, s


def d_atan(x: D) -> D:
    """80-digit ``atan(x)`` via repeated half-angle reduction and Taylor series."""
    with decimal.localcontext(_CTX):
        if x == _ZERO:
            return _ZERO
        neg = x < _ZERO
        ax = -x if neg else x
        recip = ax > _ONE
        if recip:
            ax = _ONE / ax
        # 4 half-angle reductions: |t| <= tan(pi/64) ~= 0.0491 -> ~31 Taylor terms for 1e-82.
        t = ax
        for _ in range(4):
            t = t / (_ONE + (_ONE + t * t).sqrt())
        t2 = t * t
        term = t
        total = t
        for k in range(1, 60):
            term = -term * t2
            delta = term / D(2 * k + 1)
            total += delta
            if abs(delta) < _TAYLOR_TOL:
                break
        res = total * D(16)
        if recip:
            res = _HALF_PI - res
        return -res if neg else res


def d_atan2(y: D, x: D) -> D:
    """80-digit ``atan2(y, x)`` in ``(-pi, pi]``."""
    with decimal.localcontext(_CTX):
        if x > _ZERO:
            return d_atan(y / x)
        if x < _ZERO:
            if y >= _ZERO:
                return d_atan(y / x) + _PI
            return d_atan(y / x) - _PI
        if y > _ZERO:
            return _HALF_PI
        if y < _ZERO:
            return -_HALF_PI
        return _ZERO


def d_asin(x: D) -> D:
    """80-digit ``asin(x)`` for ``|x| <= 1``."""
    with decimal.localcontext(_CTX):
        rem = _ONE - x * x
        if rem <= _ZERO:
            return _HALF_PI if x >= _ZERO else -_HALF_PI
        return d_atan2(x, rem.sqrt())


def d_acos(x: D) -> D:
    """80-digit ``acos(x)`` for ``|x| <= 1``."""
    with decimal.localcontext(_CTX):
        rem = _ONE - x * x
        if rem <= _ZERO:
            return _ZERO if x >= _ZERO else _PI
        return d_atan2(rem.sqrt(), x)


def d_asinh(x: D) -> D:
    """80-digit ``asinh(x)`` with cancellation-free small-argument series."""
    with decimal.localcontext(_CTX):
        if x == _ZERO:
            return _ZERO
        neg = x < _ZERO
        ax = -x if neg else x
        if ax < D("1e-5"):
            x2 = ax * ax
            term = ax
            total = ax
            for k in range(1, 30):
                term = -term * x2 * D((2 * k - 1) * (2 * k - 1)) / D((2 * k) * (2 * k + 1))
                total += term
                if abs(term) < _TAYLOR_TOL:
                    break
            res = total
        else:
            res = (ax + (_ONE + ax * ax).sqrt()).ln()
        return -res if neg else res


def d_atanh(x: D) -> D:
    """80-digit ``atanh(x)`` for ``|x| < 1`` with cancellation-free small-argument series."""
    with decimal.localcontext(_CTX):
        if x == _ZERO:
            return _ZERO
        ax = abs(x)
        if ax < D("1e-5"):
            x2 = x * x
            term = x
            total = x
            for k in range(1, 30):
                term *= x2
                delta = term / D(2 * k + 1)
                total += delta
                if abs(delta) < _TAYLOR_TOL:
                    break
            return total
        return _HALF * ((_ONE + x) / (_ONE - x)).ln()


def d_wrap_lon180(lon_deg: D) -> D:
    """Wrap degree longitude strictly into ``[-180, 180)``."""
    with decimal.localcontext(_CTX):
        k = (lon_deg / D(360)).to_integral_value(rounding=decimal.ROUND_FLOOR)
        r = lon_deg - D(360) * k
        if r >= D(180):
            r -= D(360)
        if r < D(-180):
            r += D(360)
        if r == D(180):
            r = D(-180)
        return r


def d_ang_diff_deg(lon1: D, lon2: D) -> D:
    """Exact 80-digit shortest signed longitude difference ``lon2 - lon1`` in ``(-180, 180]``."""
    with decimal.localcontext(_CTX):
        diff = lon2 - lon1
        k = (diff / D(360)).to_integral_value(rounding=decimal.ROUND_HALF_EVEN)
        r = diff - D(360) * k
        if r == D(-180):
            r = D(180)
        return r


# ---------------------------------------------------------------------------
# 80-digit Gauss-Legendre nodes & weights derived directly from P_n(x)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=8)
def gauss_legendre_nodes_weights(n: int = 32) -> tuple[tuple[D, ...], tuple[D, ...]]:
    """Compute ``n``-point Gauss-Legendre nodes and weights on ``[-1, 1]`` to 80+ digits."""
    with decimal.localcontext(_CTX):
        half_n = (n + 1) // 2
        xs: list[D] = [_ZERO] * n
        ws: list[D] = [_ZERO] * n
        dn = D(n)
        for i in range(half_n):
            # Tricomi / Szego initial guess in float64, polished by 84-digit Newton.
            theta = math.pi * (i + 0.75) / (n + 0.5)
            x = D.from_float(math.cos(theta))
            for _ in range(15):
                p0 = _ONE
                p1 = x
                for k in range(2, n + 1):
                    dk = D(k)
                    p0, p1 = p1, (D(2 * k - 1) * x * p1 - D(k - 1) * p0) / dk
                dp = dn * (x * p1 - p0) / (x * x - _ONE)
                dx = p1 / dp
                x -= dx
                if abs(dx) < _TAYLOR_TOL:
                    break
            # Final derivative for weight
            p0 = _ONE
            p1 = x
            for k in range(2, n + 1):
                dk = D(k)
                p0, p1 = p1, (D(2 * k - 1) * x * p1 - D(k - 1) * p0) / dk
            dp = dn * (x * p1 - p0) / (x * x - _ONE)
            w = _TWO / ((_ONE - x * x) * dp * dp)
            xs[i] = -x
            xs[n - 1 - i] = x
            ws[i] = w
            ws[n - 1 - i] = w
        return tuple(xs), tuple(ws)


# ---------------------------------------------------------------------------
# Ellipsoid & exact ODE geodesic / loxodrome structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecimalEllipsoid:
    """Exact 80-digit ellipsoid definition supporting oblate, sphere, and prolate shapes."""

    a: D
    f: D
    b: D
    e2: D
    e_abs: D
    is_sphere: bool
    is_prolate: bool

    @classmethod
    def from_af(cls, a: float | int | str | D, f: float | int | str | D) -> DecimalEllipsoid:
        with decimal.localcontext(_CTX):
            da = _d_from_num(a)
            df = _d_from_num(f)
            db = da * (_ONE - df)
            de2 = df * (_TWO - df)
            is_sphere = de2 == _ZERO
            is_prolate = de2 < _ZERO
            e_abs = _ZERO if is_sphere else abs(de2).sqrt()
            return cls(
                a=da,
                f=df,
                b=db,
                e2=de2,
                e_abs=e_abs,
                is_sphere=is_sphere,
                is_prolate=is_prolate,
            )


WGS84_DECIMAL: DecimalEllipsoid = DecimalEllipsoid.from_af(WGS84_A_D, WGS84_F_D)


def _gl_panel_integrate(
    a_lim: D,
    b_lim: D,
    fn_eval: Callable[[D], D],
    *,
    max_panel_width: D = _DEFAULT_MAX_PANEL,
    gl_order: int = _DEFAULT_GL_ORDER,
) -> D:
    """Composite ``gl_order``-point Gauss-Legendre integration on ``[a_lim, b_lim]``."""
    with decimal.localcontext(_CTX):
        span = b_lim - a_lim
        if span == _ZERO:
            return _ZERO
        n_panels = max(1, int(abs(span) / max_panel_width) + 1)
        h = span / D(n_panels)
        half_h = h * _HALF
        xs, ws = gauss_legendre_nodes_weights(gl_order)
        total = _ZERO
        for p in range(n_panels):
            mid = a_lim + (D(p) + _HALF) * h
            panel = _ZERO
            for xi, wi in zip(xs, ws, strict=True):
                panel += wi * fn_eval(mid + xi * half_h)
            total += panel * half_h
        return total


def reduced_sincos_from_geodetic_deg(ell: DecimalEllipsoid, lat_deg: D) -> tuple[D, D]:
    """Exact 80-digit ``(sin(beta), cos(beta))`` from geodetic latitude in degrees."""
    with decimal.localcontext(_CTX):
        sp, cp = d_sincosd(lat_deg)
        sb = (_ONE - ell.f) * sp
        cb = cp
        r = (sb * sb + cb * cb).sqrt()
        return sb / r, cb / r


def geodetic_sincos_from_reduced(ell: DecimalEllipsoid, sb: D, cb: D) -> tuple[D, D]:
    """Exact 80-digit ``(sin(phi), cos(phi))`` from ``(sin(beta), cos(beta))``."""
    with decimal.localcontext(_CTX):
        sp = sb
        cp = (_ONE - ell.f) * cb
        r = (sp * sp + cp * cp).sqrt()
        return sp / r, cp / r


def psi_from_sincos_phi(ell: DecimalEllipsoid, sp: D, cp: D) -> D:
    """Exact 80-digit isometric latitude ``psi(phi)`` from ``(sin(phi), cos(phi))``."""
    with decimal.localcontext(_CTX):
        psi_sph = d_asinh(sp / cp)
        if ell.is_sphere:
            return psi_sph
        if ell.is_prolate:
            return psi_sph + ell.e_abs * d_atan(ell.e_abs * sp)
        return psi_sph - ell.e_abs * d_atanh(ell.e_abs * sp)


def psi_from_lat_deg(ell: DecimalEllipsoid, lat_deg: D) -> D:
    """Exact 80-digit isometric latitude ``psi(lat_deg)``."""
    sp, cp = d_sincosd(lat_deg)
    return psi_from_sincos_phi(ell, sp, cp)


def meridian_arc_from_beta(ell: DecimalEllipsoid, beta1: D, beta2: D, *, gl_order: int = 32) -> D:
    """Exact 80-digit signed meridian arc ``m(beta2) - m(beta1)`` via Gauss-Legendre ODE."""
    with decimal.localcontext(_CTX):
        if beta1 == beta2:
            return _ZERO
        if ell.is_sphere:
            return ell.a * (beta2 - beta1)
        e2 = ell.e2
        a = ell.a

        def integrand(beta: D) -> D:
            _, cb = d_sincos_rad(beta)
            return a * (_ONE - e2 * cb * cb).sqrt()

        return _gl_panel_integrate(beta1, beta2, integrand, gl_order=gl_order)


def meridian_arc_from_deg(
    ell: DecimalEllipsoid, lat1_deg: D, lat2_deg: D, *, gl_order: int = 32
) -> D:
    """Exact 80-digit signed meridian arc between geodetic latitudes in degrees."""
    with decimal.localcontext(_CTX):
        sb1, cb1 = reduced_sincos_from_geodetic_deg(ell, lat1_deg)
        sb2, cb2 = reduced_sincos_from_geodetic_deg(ell, lat2_deg)
        return meridian_arc_from_beta(ell, d_atan2(sb1, cb1), d_atan2(sb2, cb2), gl_order=gl_order)


def parallel_radius_from_reduced(ell: DecimalEllipsoid, cb: D) -> D:
    """Exact 80-digit parallel circle radius ``R_par = a * cos(beta)``."""
    with decimal.localcontext(_CTX):
        return ell.a * cb


def ecef_from_latlon_deg(ell: DecimalEllipsoid, lat_deg: D, lon_deg: D) -> tuple[D, D, D]:
    """Exact 80-digit ellipsoidal ECEF ``(X, Y, Z)`` in meters."""
    with decimal.localcontext(_CTX):
        sb, cb = reduced_sincos_from_geodetic_deg(ell, lat_deg)
        sl, cl = d_sincosd(lon_deg)
        r = ell.a * cb
        return r * cl, r * sl, ell.b * sb


def surface_chord_distance_m(
    ell: DecimalEllipsoid,
    lat1_deg: D,
    lon1_deg: D,
    lat2_deg: D,
    lon2_deg: D,
) -> D:
    """Pole-safe 80-digit ECEF chord distance in meters (exact to <1e-18 m for errors <= 100 m)."""
    with decimal.localcontext(_CTX):
        x1, y1, z1 = ecef_from_latlon_deg(ell, lat1_deg, lon1_deg)
        x2, y2, z2 = ecef_from_latlon_deg(ell, lat2_deg, lon2_deg)
        dx = x2 - x1
        dy = y2 - y1
        dz = z2 - z1
        return (dx * dx + dy * dy + dz * dz).sqrt()


# ---------------------------------------------------------------------------
# Exact 80-digit Geodesic Line from ODE integrals
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecimalGeodesicLine:
    """Exact 80-digit geodesic line parameterized by auxiliary-sphere arc ``sigma``."""

    ell: DecimalEllipsoid
    lat1_deg: D
    lon1_deg: D
    lon1_rad: D
    azi1_deg: D
    salp0: D
    calp0: D
    sig1: D
    omg1: D

    @classmethod
    def from_start(
        cls,
        ell: DecimalEllipsoid,
        lat1_deg: float | str | D,
        lon1_deg: float | str | D,
        azi1_deg: float | str | D,
    ) -> DecimalGeodesicLine:
        with decimal.localcontext(_CTX):
            d_lat1 = _d_from_num(lat1_deg)
            d_lon1 = _d_from_num(lon1_deg)
            d_azi1 = _d_from_num(azi1_deg)
            sb1, cb1 = reduced_sincos_from_geodetic_deg(ell, d_lat1)
            sa1, ca1 = d_sincosd(d_azi1)
            salp0 = cb1 * sa1
            calp0 = (cb1 * ca1 * cb1 * ca1 + sb1 * sb1).sqrt()
            if sb1 == _ZERO and ca1 == _ZERO:
                sig1 = _ZERO
            else:
                sig1 = d_atan2(sb1, cb1 * ca1)
            omg1 = _omega_unwrapped(salp0, sig1)
            return cls(
                ell=ell,
                lat1_deg=d_lat1,
                lon1_deg=d_lon1,
                lon1_rad=d_lon1 * _DEG2RAD,
                azi1_deg=d_azi1,
                salp0=salp0,
                calp0=calp0,
                sig1=sig1,
                omg1=omg1,
            )

    def beta_sincos(self, sigma: D) -> tuple[D, D]:
        """Exact ``(sin(beta), cos(beta))`` at auxiliary arc ``sigma``."""
        with decimal.localcontext(_CTX):
            ss, cs = d_sincos_rad(sigma)
            sb = self.calp0 * ss
            cb = (self.salp0 * self.salp0 + self.calp0 * self.calp0 * cs * cs).sqrt()
            return sb, cb

    def lat_deg_at(self, sigma: D) -> D:
        """Exact geodetic latitude (degrees) at auxiliary arc ``sigma``."""
        with decimal.localcontext(_CTX):
            sb, cb = self.beta_sincos(sigma)
            return d_atan2(sb, (_ONE - self.ell.f) * cb) * _RAD2DEG

    def azi_rad_at(self, sigma: D) -> D:
        """Exact local forward azimuth (radians, ``(-pi, pi]``) at ``sigma``."""
        with decimal.localcontext(_CTX):
            _, cs = d_sincos_rad(sigma)
            return d_atan2(self.salp0, self.calp0 * cs)

    def arc_length_between(self, sig_a: D, sig_b: D, *, gl_order: int = 32) -> D:
        """Exact 80-digit geodesic arc length ``s(sig_b) - s(sig_a)`` via Gauss-Legendre ODE."""
        with decimal.localcontext(_CTX):
            if sig_a == sig_b:
                return _ZERO
            if self.ell.is_sphere:
                return self.ell.a * (sig_b - sig_a)
            e2 = self.ell.e2
            a = self.ell.a
            calp0_sq = self.calp0 * self.calp0

            def integrand(u: D) -> D:
                su, _ = d_sincos_rad(u)
                cb2 = _ONE - calp0_sq * su * su
                return a * (_ONE - e2 * cb2).sqrt()

            return _gl_panel_integrate(sig_a, sig_b, integrand, gl_order=gl_order)

    def arc_length_at(self, sigma: D, *, gl_order: int = 32) -> D:
        """Exact 80-digit signed arc length ``s(sigma)`` from start ``sig1``."""
        return self.arc_length_between(self.sig1, sigma, gl_order=gl_order)

    def unwrapped_lon_rad_at(self, sigma: D, *, gl_order: int = 32) -> D:
        """Exact 80-digit pole-safe unwrapped longitude ``Lambda_g(sigma)`` (radians)."""
        with decimal.localcontext(_CTX):
            if self.salp0 == _ZERO:
                # Exact meridian geodesic: constant longitude modulo pi jumps at poles.
                k1 = (self.sig1 / _PI).to_integral_value(rounding=decimal.ROUND_HALF_EVEN)
                k2 = (sigma / _PI).to_integral_value(rounding=decimal.ROUND_HALF_EVEN)
                return self.lon1_rad + _PI * (k2 - k1)
            domg = _omega_unwrapped(self.salp0, sigma) - self.omg1
            if self.ell.is_sphere:
                return self.lon1_rad + domg
            e2 = self.ell.e2
            calp0_sq = self.calp0 * self.calp0

            def integrand(u: D) -> D:
                su, _ = d_sincos_rad(u)
                cb2 = _ONE - calp0_sq * su * su
                return _ONE / (_ONE + (_ONE - e2 * cb2).sqrt())

            corr = (
                e2
                * self.salp0
                * _gl_panel_integrate(self.sig1, sigma, integrand, gl_order=gl_order)
            )
            return self.lon1_rad + domg - corr

    def eval_at(self, sigma: D, *, gl_order: int = 32) -> tuple[D, D, D, D]:
        """Return ``(lat_deg, unwrapped_lon_rad, s_m, psi)`` at ``sigma``."""
        with decimal.localcontext(_CTX):
            sb, cb = self.beta_sincos(sigma)
            sp, cp = geodetic_sincos_from_reduced(self.ell, sb, cb)
            lat_deg = d_atan2(sp, cp) * _RAD2DEG
            lon_u = self.unwrapped_lon_rad_at(sigma, gl_order=gl_order)
            s_m = self.arc_length_at(sigma, gl_order=gl_order)
            psi = psi_from_sincos_phi(self.ell, sp, cp) if cp > _ZERO else D("Infinity")
            return lat_deg, lon_u, s_m, psi

    def sigma_for_arc_length(self, s_target: D, *, gl_order: int = 32) -> D:
        """Invert ``s(sigma) == s_target`` to 75+ digits via Newton on exact ``ds/dsigma``."""
        with decimal.localcontext(_CTX):
            if s_target == _ZERO:
                return self.sig1
            sig = self.sig1 + s_target / self.ell.a
            e2 = self.ell.e2
            a = self.ell.a
            calp0_sq = self.calp0 * self.calp0
            for _ in range(25):
                err = self.arc_length_at(sig, gl_order=gl_order) - s_target
                su, _ = d_sincos_rad(sig)
                ds_dsig = a * (_ONE - e2 * (_ONE - calp0_sq * su * su)).sqrt()
                dsig = err / ds_dsig
                sig -= dsig
                if abs(dsig) < _ROOT_TOL:
                    break
            return sig


def _omega_unwrapped(salp0: D, sigma: D) -> D:
    """Continuous unwrapped auxiliary-sphere longitude ``omega(sigma)`` for ``salp0 != 0``."""
    with decimal.localcontext(_CTX):
        if salp0 == _ZERO:
            return _ZERO
        k = (sigma / _PI).to_integral_value(rounding=decimal.ROUND_HALF_EVEN)
        s_red = sigma - k * _PI
        ss, cs = d_sincos_rad(s_red)
        sgn = _ONE if salp0 > _ZERO else -_ONE
        return sgn * k * _PI + d_atan2(salp0 * ss, cs)


# ---------------------------------------------------------------------------
# Exact 80-digit Geodesic & Rhumb Inverse / Direct (from ODEs only)
# ---------------------------------------------------------------------------


def decimal_geodesic_direct(
    ell: DecimalEllipsoid,
    lat1_deg: float | str | D,
    lon1_deg: float | str | D,
    azi1_deg: float | str | D,
    s12_m: float | str | D,
    *,
    gl_order: int = 32,
) -> tuple[D, D, D]:
    """80-digit exact geodesic direct ``(lat2_deg, lon2_deg_wrapped, azi2_deg_0_360)``."""
    with decimal.localcontext(_CTX):
        line = DecimalGeodesicLine.from_start(ell, lat1_deg, lon1_deg, azi1_deg)
        sig2 = line.sigma_for_arc_length(_d_from_num(s12_m), gl_order=gl_order)
        lat2 = line.lat_deg_at(sig2)
        lon2 = d_wrap_lon180(line.unwrapped_lon_rad_at(sig2, gl_order=gl_order) * _RAD2DEG)
        azi2 = (line.azi_rad_at(sig2) * _RAD2DEG) % D(360)
        return lat2, lon2, azi2


def decimal_rhumb_inverse(
    ell: DecimalEllipsoid,
    lat1_deg: float | str | D,
    lon1_deg: float | str | D,
    lat2_deg: float | str | D,
    lon2_deg: float | str | D,
    *,
    gl_order: int = 32,
) -> tuple[D, D]:
    """80-digit exact rhumb inverse ``(azi_deg in [0, 360), s12_m)``."""
    with decimal.localcontext(_CTX):
        la1 = _d_from_num(lat1_deg)
        lo1 = _d_from_num(lon1_deg)
        la2 = _d_from_num(lat2_deg)
        lo2 = _d_from_num(lon2_deg)
        dlon_deg = d_ang_diff_deg(lo1, lo2)
        lam12 = dlon_deg * _DEG2RAD

        if la1 == la2:
            if abs(la1) == D(90) or lam12 == _ZERO:
                if lam12 == _ZERO:
                    return _ZERO, _ZERO
                return (D(90) if lam12 > _ZERO else D(270)), _ZERO
            _, cb1 = reduced_sincos_from_geodetic_deg(ell, la1)
            r_par = parallel_radius_from_reduced(ell, cb1)
            az = D(90) if lam12 > _ZERO else D(270)
            return az, r_par * abs(lam12)

        m12 = meridian_arc_from_deg(ell, la1, la2, gl_order=gl_order)
        if abs(la1) == D(90) or abs(la2) == D(90):
            az = _ZERO if la2 > la1 else D(180)
            return az, abs(m12)

        psi12 = psi_from_lat_deg(ell, la2) - psi_from_lat_deg(ell, la1)
        az_rad = d_atan2(lam12, psi12)
        az_deg = (az_rad * _RAD2DEG) % D(360)
        if abs(psi12) >= abs(lam12):
            ratio = lam12 / psi12
            s12 = abs(m12) * (_ONE + ratio * ratio).sqrt()
        else:
            ratio = psi12 / lam12
            s12 = abs(m12 / psi12) * abs(lam12) * (_ONE + ratio * ratio).sqrt()
        return az_deg, s12


def decimal_geodesic_inverse_from_guess(
    ell: DecimalEllipsoid,
    lat1_deg: float | str | D,
    lon1_deg: float | str | D,
    lat2_deg: float | str | D,
    lon2_deg: float | str | D,
    azi1_guess_deg: float | str | D,
    s12_guess_m: float | str | D,
    *,
    gl_order: int = 32,
) -> tuple[DecimalGeodesicLine, D, D]:
    """Polish a geodesic BVP ``(lat1,lon1) -> (lat2,lon2)`` to 70+ digits via 2-D shooting.

    Returns ``(line, sig2, s12_m)``. Handles oblique, equatorial, and exact meridian geodesics
    independently of the initial guess accuracy (guess only seeds Newton shooting).
    """
    with decimal.localcontext(_CTX):
        d_la1 = _d_from_num(lat1_deg)
        d_lo1 = _d_from_num(lon1_deg)
        d_la2 = _d_from_num(lat2_deg)
        d_lo2 = _d_from_num(lon2_deg)
        dlon_target_rad = d_ang_diff_deg(d_lo1, d_lo2) * _DEG2RAD
        lon2_target_rad = d_lo1 * _DEG2RAD + dlon_target_rad

        # Exact meridian check (same meridian or over-the-pole antimeridian)
        if (
            dlon_target_rad == _ZERO or abs(d_ang_diff_deg(d_lo1, d_lo2)) == D(180)
        ) and d_la1 != d_la2:
            if dlon_target_rad == _ZERO:
                az = _ZERO if d_la2 > d_la1 else D(180)
                line = DecimalGeodesicLine.from_start(ell, d_la1, d_lo1, az)
                sb2, cb2 = reduced_sincos_from_geodetic_deg(ell, d_la2)
                beta2 = d_atan2(sb2, cb2)
                sig2 = beta2 if az == _ZERO else (_PI - beta2)
                s12 = line.arc_length_at(sig2, gl_order=gl_order)
                return line, sig2, s12
            if d_la1 + d_la2 >= _ZERO:
                az = _ZERO
                line = DecimalGeodesicLine.from_start(ell, d_la1, d_lo1, az)
                sb2, cb2 = reduced_sincos_from_geodetic_deg(ell, d_la2)
                beta2 = d_atan2(sb2, cb2)
                sig2 = _PI - beta2
            else:
                az = D(180)
                line = DecimalGeodesicLine.from_start(ell, d_la1, d_lo1, az)
                sb2, cb2 = reduced_sincos_from_geodetic_deg(ell, d_la2)
                beta2 = d_atan2(sb2, cb2)
                sig2 = _TWO_PI + beta2
            s12 = line.arc_length_at(sig2, gl_order=gl_order)
            return line, sig2, s12

        # Exact equatorial check
        if d_la1 == _ZERO and d_la2 == _ZERO and abs(dlon_target_rad) < _PI * (_ONE - abs(ell.f)):
            az = D(90) if dlon_target_rad >= _ZERO else D(270)
            line = DecimalGeodesicLine.from_start(ell, d_la1, d_lo1, az)
            s12 = ell.a * abs(dlon_target_rad)
            sig2 = line.sigma_for_arc_length(s12, gl_order=gl_order)
            return line, sig2, s12

        az = _d_from_num(azi1_guess_deg)
        s = _d_from_num(s12_guess_m)
        line = DecimalGeodesicLine.from_start(ell, d_la1, d_lo1, az)
        sig2 = line.sigma_for_arc_length(s, gl_order=gl_order)

        # 2-D damped Newton / secant Jacobian in (azi1_deg, sig2) -> (lat2_deg, lon2_u_rad)
        h_az = D("1e-20")
        h_sg = D("1e-20")
        for _ in range(30):
            la_c = line.lat_deg_at(sig2)
            lo_c = line.unwrapped_lon_rad_at(sig2, gl_order=gl_order)
            # Align target sheet closest to lo_c
            k_sh = ((lo_c - lon2_target_rad) / _TWO_PI).to_integral_value(
                rounding=decimal.ROUND_HALF_EVEN
            )
            r_la = la_c - d_la2
            r_lo = lo_c - (lon2_target_rad + k_sh * _TWO_PI)
            if abs(r_la) < D("1e-70") and abs(r_lo) < D("1e-70"):
                break

            line_a = DecimalGeodesicLine.from_start(ell, d_la1, d_lo1, az + h_az)
            dla_da = (line_a.lat_deg_at(sig2) - la_c) / h_az
            dlo_da = (line_a.unwrapped_lon_rad_at(sig2, gl_order=gl_order) - lo_c) / h_az

            dla_ds = (line.lat_deg_at(sig2 + h_sg) - la_c) / h_sg
            dlo_ds = (line.unwrapped_lon_rad_at(sig2 + h_sg, gl_order=gl_order) - lo_c) / h_sg

            det = dla_da * dlo_ds - dla_ds * dlo_da
            if det == _ZERO:
                break
            d_az = (r_la * dlo_ds - r_lo * dla_ds) / det
            d_sg = (dla_da * r_lo - dlo_da * r_la) / det
            az -= d_az
            sig2 -= d_sg
            line = DecimalGeodesicLine.from_start(ell, d_la1, d_lo1, az)
            if abs(d_az) < D("1e-72") and abs(d_sg) < D("1e-72"):
                break

        s12 = line.arc_length_at(sig2, gl_order=gl_order)
        return line, sig2, s12


# ---------------------------------------------------------------------------
# Exact 80-digit Loxodrome-Orthodrome Intersection Solver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OracleHit:
    """Exact 80-digit loxodrome-orthodrome intersection ground truth."""

    lat_deg: D
    lon_deg: D
    s_geod: D
    s_rhumb: D
    sigma: D
    sheet_k: int
    residual_f: D
    surface_gap_m: D


def _rhumb_arc_length_to(
    ell: DecimalEllipsoid,
    lat_r_deg: D,
    lon_r_rad: D,
    sin_ar: D,
    cos_ar: D,
    lat_hit_deg: D,
    lon_hit_unwrapped_rad: D,
    sheet_k: int,
    *,
    gl_order: int = 32,
) -> D:
    """Exact 80-digit signed rhumb arc length ``s_r`` on sheet ``k``."""
    with decimal.localcontext(_CTX):
        if cos_ar == _ZERO:
            _, cb_r = reduced_sincos_from_geodetic_deg(ell, lat_r_deg)
            r_par = parallel_radius_from_reduced(ell, cb_r)
            dlam = lon_hit_unwrapped_rad - lon_r_rad - _TWO_PI * D(sheet_k)
            return r_par * dlam / sin_ar
        m12 = meridian_arc_from_deg(ell, lat_r_deg, lat_hit_deg, gl_order=gl_order)
        return m12 / cos_ar


def _rhumb_point_at_s(
    ell: DecimalEllipsoid,
    lat_r_deg: D,
    lon_r_deg: D,
    azi_r_deg: D,
    s_r: D,
    *,
    gl_order: int = 32,
) -> tuple[D, D]:
    """Exact 80-digit rhumb direct ``(lat2_deg, lon2_deg_wrapped)`` for residual verification."""
    with decimal.localcontext(_CTX):
        sin_ar, cos_ar = d_sincosd(azi_r_deg)
        if s_r == _ZERO:
            return lat_r_deg, d_wrap_lon180(lon_r_deg)
        if cos_ar == _ZERO:
            _, cb = reduced_sincos_from_geodetic_deg(ell, lat_r_deg)
            r_par = parallel_radius_from_reduced(ell, cb)
            dlon_deg = (s_r * sin_ar / r_par) * _RAD2DEG
            return lat_r_deg, d_wrap_lon180(lon_r_deg + dlon_deg)
        m_step = s_r * cos_ar
        sb1, cb1 = reduced_sincos_from_geodetic_deg(ell, lat_r_deg)
        beta1 = d_atan2(sb1, cb1)
        # Solve meridian_arc_from_beta(beta1, beta2) == m_step via 80-digit Newton.
        beta2 = beta1 + m_step / ell.a
        beta2 = max(-_HALF_PI + D("1e-70"), min(_HALF_PI - D("1e-70"), beta2))
        e2 = ell.e2
        for _ in range(25):
            err = meridian_arc_from_beta(ell, beta1, beta2, gl_order=gl_order) - m_step
            _, cb2 = d_sincos_rad(beta2)
            dm_db = ell.a * (_ONE - e2 * cb2 * cb2).sqrt()
            db = err / dm_db
            beta2 -= db
            if abs(db) < _ROOT_TOL:
                break
        sb2, cb2 = d_sincos_rad(beta2)
        sp2, cp2 = geodetic_sincos_from_reduced(ell, sb2, cb2)
        lat2_deg = d_atan2(sp2, cp2) * _RAD2DEG
        if sin_ar == _ZERO:
            return lat2_deg, d_wrap_lon180(lon_r_deg)
        psi12 = psi_from_sincos_phi(ell, sp2, cp2) - psi_from_lat_deg(ell, lat_r_deg)
        dlon_deg = (psi12 * sin_ar / cos_ar) * _RAD2DEG
        return lat2_deg, d_wrap_lon180(lon_r_deg + dlon_deg)


def _clairaut_critical_points(
    line: DecimalGeodesicLine,
    sin_ar: D,
    cos_ar: D,
    sig_lo: D,
    sig_hi: D,
) -> list[D]:
    """Exact 80-digit Clairaut critical points ``cos(sigma) = tan(a0) * cot(ar)``."""
    with decimal.localcontext(_CTX):
        pts: list[D] = []
        if sin_ar == _ZERO:
            # Meridian rhumb: critical points only if salp0 == 0 (parallel/collinear)
            return pts
        if line.calp0 == _ZERO:
            return pts
        rhs = (line.salp0 / line.calp0) * (cos_ar / sin_ar)
        if abs(rhs) >= _ONE:
            return pts
        base = d_acos(rhs)  # in (0, pi)
        # Solutions are sigma = 2*pi*m +- base
        m_min = int(((sig_lo - base) / _TWO_PI).to_integral_value(rounding=decimal.ROUND_FLOOR)) - 1
        m_max = (
            int(((sig_hi + base) / _TWO_PI).to_integral_value(rounding=decimal.ROUND_CEILING)) + 1
        )
        for m in range(m_min, m_max + 1):
            for cand in (D(m) * _TWO_PI + base, D(m) * _TWO_PI - base):
                if sig_lo < cand < sig_hi:
                    pts.append(cand)
        pts.sort()
        return pts


def _solve_sheet_roots_decimal(
    line: DecimalGeodesicLine,
    lat_r_deg: D,
    lon_r_deg: D,
    azi_r_deg: D,
    sin_ar: D,
    cos_ar: D,
    psi_r0: D,
    sheet_k: int,
    sig_lo: D,
    sig_hi: D,
    *,
    gl_order: int = 32,
) -> list[OracleHit]:
    """Find ALL 80-digit roots of ``F_k(sigma) == 0`` on ``[sig_lo, sig_hi]``."""
    with decimal.localcontext(_CTX):
        ell = line.ell
        lon_r_rad = lon_r_deg * _DEG2RAD
        shift = lon_r_rad + _TWO_PI * D(sheet_k)
        e2 = ell.e2

        def f_and_df(sigma: D) -> tuple[D, D]:
            sb, cb = line.beta_sincos(sigma)
            sp, cp = geodetic_sincos_from_reduced(ell, sb, cb)
            psi_g = psi_from_sincos_phi(ell, sp, cp)
            lon_u = line.unwrapped_lon_rad_at(sigma, gl_order=gl_order)
            f_val = cos_ar * (lon_u - shift) - sin_ar * (psi_g - psi_r0)
            _, cs = d_sincos_rad(sigma)
            w = (_ONE - e2 * cb * cb).sqrt()
            df_val = (w / (cb * cb)) * (cos_ar * line.salp0 - sin_ar * line.calp0 * cs)
            return f_val, df_val

        # Also split at exact poles if salp0 == 0 (never needed when salp0 != 0)
        crits = _clairaut_critical_points(line, sin_ar, cos_ar, sig_lo, sig_hi)
        knots = [sig_lo, *crits, sig_hi]
        f_knots = [f_and_df(u)[0] for u in knots]

        roots: list[D] = []

        # Check exact knot roots (including exact tangencies where f(crit) == 0!)
        for u, fu in zip(knots, f_knots, strict=True):
            if abs(fu) < D("1e-55"):
                roots.append(u)

        # Strictly monotonic bracket solve on every sub-interval
        for idx in range(len(knots) - 1):
            a_u, b_u = knots[idx], knots[idx + 1]
            fa, fb = f_knots[idx], f_knots[idx + 1]
            if fa == _ZERO or fb == _ZERO:
                continue
            if (fa > _ZERO) == (fb > _ZERO):
                continue
            lo, hi = a_u, b_u
            flo = fa
            u = (lo + hi) * _HALF
            for _ in range(90):
                fu, dfu = f_and_df(u)
                if (
                    abs(fu) < D("1e-70")
                    or abs(hi - lo) < _ROOT_TOL
                    or (dfu != _ZERO and abs(fu / dfu) < _ROOT_TOL)
                ):
                    break
                if (fu > _ZERO) == (flo > _ZERO):
                    lo = u
                    flo = fu
                else:
                    hi = u
                # Safeguarded Newton step
                if dfu != _ZERO:
                    cand = u - fu / dfu
                    if lo < cand < hi:
                        u = cand
                        continue
                u = (lo + hi) * _HALF
            roots.append(u)

        # Deduplicate roots within 1e-40 rad
        roots.sort()
        uniq: list[D] = []
        for r in roots:
            if not uniq or abs(r - uniq[-1]) > D("1e-40"):
                uniq.append(r)

        hits: list[OracleHit] = []
        for sig in uniq:
            lat_hit = line.lat_deg_at(sig)
            lon_u = line.unwrapped_lon_rad_at(sig, gl_order=gl_order)
            lon_w = d_wrap_lon180(lon_u * _RAD2DEG)
            s_g = line.arc_length_at(sig, gl_order=gl_order)
            s_r = _rhumb_arc_length_to(
                ell,
                lat_r_deg,
                lon_r_rad,
                sin_ar,
                cos_ar,
                lat_hit,
                lon_u,
                sheet_k,
                gl_order=gl_order,
            )
            f_res, _ = f_and_df(sig)
            # Independent 80-digit forward verification on the rhumb line!
            r_lat, r_lon = _rhumb_point_at_s(
                ell, lat_r_deg, lon_r_deg, azi_r_deg, s_r, gl_order=gl_order
            )
            gap_m = surface_chord_distance_m(ell, lat_hit, lon_w, r_lat, r_lon)
            hits.append(
                OracleHit(
                    lat_deg=lat_hit,
                    lon_deg=lon_w,
                    s_geod=s_g,
                    s_rhumb=s_r,
                    sigma=sig,
                    sheet_k=sheet_k,
                    residual_f=f_res,
                    surface_gap_m=gap_m,
                )
            )
        return hits


def oracle_geodesic_rhumb_segment_intersections(
    ell: DecimalEllipsoid,
    lat_g1: float | str | D,
    lon_g1: float | str | D,
    lat_g2: float | str | D,
    lon_g2: float | str | D,
    lat_r1: float | str | D,
    lon_r1: float | str | D,
    lat_r2: float | str | D,
    lon_r2: float | str | D,
    *,
    geod_azi1_guess: float,
    geod_s12_guess: float,
    gl_order: int = 32,
) -> list[OracleHit]:
    """Exact 80-digit ODE ground truth for all finite geodesic & rhumb segment intersections."""
    with decimal.localcontext(_CTX):
        line, sig2, s_g12 = decimal_geodesic_inverse_from_guess(
            ell,
            lat_g1,
            lon_g1,
            lat_g2,
            lon_g2,
            geod_azi1_guess,
            geod_s12_guess,
            gl_order=gl_order,
        )
        d_lr1 = _d_from_num(lat_r1)
        d_lo1 = _d_from_num(lon_r1)
        d_lr2 = _d_from_num(lat_r2)
        d_lo2 = _d_from_num(lon_r2)
        azi_r_deg, s_r12 = decimal_rhumb_inverse(ell, d_lr1, d_lo1, d_lr2, d_lo2, gl_order=gl_order)
        sin_ar, cos_ar = d_sincosd(azi_r_deg)
        psi_r0 = psi_from_lat_deg(ell, d_lr1)

        sig_lo = min(line.sig1, sig2)
        sig_hi = max(line.sig1, sig2)

        # Exact meridian geodesic special case (salp0 == 0): closed-form!
        if line.salp0 == _ZERO:
            return _solve_meridian_geodesic_segment(
                line,
                sig_lo,
                sig_hi,
                s_g12,
                d_lr1,
                d_lo1,
                azi_r_deg,
                sin_ar,
                cos_ar,
                psi_r0,
                s_r12,
                gl_order=gl_order,
            )

        # Determine exact sheet range covered by geodesic segment vs rhumb segment
        lon_r_rad = d_lo1 * _DEG2RAD
        lon_g_a = line.unwrapped_lon_rad_at(sig_lo, gl_order=gl_order)
        lon_g_b = line.unwrapped_lon_rad_at(sig_hi, gl_order=gl_order)
        lon_g_mid = line.unwrapped_lon_rad_at((sig_lo + sig_hi) * _HALF, gl_order=gl_order)
        lo_min = min(lon_g_a, lon_g_b, lon_g_mid)
        lo_max = max(lon_g_a, lon_g_b, lon_g_mid)
        dlon_r_rad = d_ang_diff_deg(d_lo1, d_lo2) * _DEG2RAD
        r_min = min(lon_r_rad, lon_r_rad + dlon_r_rad)
        r_max = max(lon_r_rad, lon_r_rad + dlon_r_rad)
        k_lo = int(((lo_min - r_max) / _TWO_PI).to_integral_value(rounding=decimal.ROUND_FLOOR)) - 1
        k_hi = (
            int(((lo_max - r_min) / _TWO_PI).to_integral_value(rounding=decimal.ROUND_CEILING)) + 1
        )

        all_hits: list[OracleHit] = []
        seg_tol = D("1e-35")
        for k in range(k_lo, k_hi + 1):
            for h in _solve_sheet_roots_decimal(
                line,
                d_lr1,
                d_lo1,
                azi_r_deg,
                sin_ar,
                cos_ar,
                psi_r0,
                k,
                sig_lo,
                sig_hi,
                gl_order=gl_order,
            ):
                if (
                    -seg_tol <= h.s_geod <= s_g12 + seg_tol
                    and -seg_tol <= h.s_rhumb <= s_r12 + seg_tol
                ):
                    all_hits.append(h)

        all_hits.sort(key=lambda h: h.s_geod)
        uniq: list[OracleHit] = []
        for h in all_hits:
            if not uniq or abs(h.s_geod - uniq[-1].s_geod) > D("1e-20"):
                uniq.append(h)
        return uniq


def _solve_meridian_geodesic_segment(
    line: DecimalGeodesicLine,
    sig_lo: D,
    sig_hi: D,
    s_g12: D,
    lat_r1: D,
    lon_r1: D,
    azi_r_deg: D,
    sin_ar: D,
    cos_ar: D,
    psi_r0: D,
    s_r12: D,
    *,
    gl_order: int = 32,
) -> list[OracleHit]:
    """Exact 80-digit closed-form intersection of a meridian geodesic with a rhumb segment."""
    with decimal.localcontext(_CTX):
        if sin_ar == _ZERO:
            return []
        ell = line.ell
        lon_g_deg = line.lon1_deg
        dlon_deg = d_ang_diff_deg(lon_r1, lon_g_deg)
        lam = dlon_deg * _DEG2RAD
        # Rhumb latitude where meridian lon_g is reached on principal sheet
        if cos_ar == _ZERO:
            lat_hit = lat_r1
        else:
            psi_hit = psi_r0 + lam * (cos_ar / sin_ar)
            # Invert psi(phi) == psi_hit to 80 digits via Newton
            phi = (
                d_atan(D.from_float(math.sinh(float(psi_hit))))
                if abs(psi_hit) < D(30)
                else (_HALF_PI - D("1e-15") if psi_hit > _ZERO else -_HALF_PI + D("1e-15"))
            )
            e2 = ell.e2
            for _ in range(30):
                sp, cp = d_sincos_rad(phi)
                err = psi_from_sincos_phi(ell, sp, cp) - psi_hit
                dpsi_dphi = (_ONE - e2) / (cp * (_ONE - e2 * sp * sp))
                dphi = err / dpsi_dphi
                phi -= dphi
                if abs(dphi) < _ROOT_TOL:
                    break
            lat_hit = phi * _RAD2DEG

        sb_h, cb_h = reduced_sincos_from_geodetic_deg(ell, lat_hit)
        beta_h = d_atan2(sb_h, cb_h)
        # Candidate sigma values on meridian (ascending sig=beta_h, descending sig=pi-beta_h)
        hits: list[OracleHit] = []
        seg_tol = D("1e-35")
        lon_r_rad = lon_r1 * _DEG2RAD
        for cand_sig in (beta_h, _PI - beta_h, -_PI - beta_h):
            if sig_lo - seg_tol <= cand_sig <= sig_hi + seg_tol:
                s_g = line.arc_length_at(cand_sig, gl_order=gl_order)
                lon_u = line.unwrapped_lon_rad_at(cand_sig, gl_order=gl_order)
                lon_w = d_wrap_lon180(lon_u * _RAD2DEG)
                # Check meridian matches (not antimeridian opposite side)
                if abs(d_ang_diff_deg(lon_w, lon_g_deg)) > D("1e-30"):
                    continue
                s_r = _rhumb_arc_length_to(
                    ell,
                    lat_r1,
                    lon_r_rad,
                    sin_ar,
                    cos_ar,
                    lat_hit,
                    lon_r_rad + lam,
                    0,
                    gl_order=gl_order,
                )
                if -seg_tol <= s_g <= s_g12 + seg_tol and -seg_tol <= s_r <= s_r12 + seg_tol:
                    r_lat, r_lon = _rhumb_point_at_s(
                        ell, lat_r1, lon_r1, azi_r_deg, s_r, gl_order=gl_order
                    )
                    gap_m = surface_chord_distance_m(ell, lat_hit, lon_w, r_lat, r_lon)
                    hits.append(
                        OracleHit(
                            lat_deg=lat_hit,
                            lon_deg=lon_w,
                            s_geod=s_g,
                            s_rhumb=s_r,
                            sigma=cand_sig,
                            sheet_k=0,
                            residual_f=_ZERO,
                            surface_gap_m=gap_m,
                        )
                    )
        hits.sort(key=lambda h: h.s_geod)
        return hits


def oracle_geodesic_rhumb_unbounded_near(
    ell: DecimalEllipsoid,
    lat_g: float | str | D,
    lon_g: float | str | D,
    azi_g: float | str | D,
    lat_r: float | str | D,
    lon_r: float | str | D,
    azi_r: float | str | D,
    *,
    s_geod_hint: float | None = None,
    sheet_window: int = 2,
    gl_order: int = 32,
) -> OracleHit | None:
    """Exact 80-digit unbounded intersection minimizing ``|s_g| + |s_r|`` (or near ``s_geod_hint``).

    When ``s_geod_hint`` is provided (e.g. for tightly-wound spirals where sheet ``k`` can be
    large), locates the exact sheet ``k0`` around the hint and scans
    ``[k0 - sheet_window, k0 + sheet_window]`` plus the analytical optimal-sheet anchors.
    """
    with decimal.localcontext(_CTX):
        line = DecimalGeodesicLine.from_start(ell, lat_g, lon_g, azi_g)
        d_lr = _d_from_num(lat_r)
        d_lor = _d_from_num(lon_r)
        d_azr = _d_from_num(azi_r)
        sin_ar, cos_ar = d_sincosd(d_azr)
        psi_r0 = psi_from_lat_deg(ell, d_lr)
        lon_r_rad = d_lor * _DEG2RAD

        sig_lo = line.sig1 - _PI - D("0.15")
        sig_hi = line.sig1 + _PI + D("0.15")

        if line.salp0 == _ZERO:
            # Exact meridian geodesic unbounded intersection
            if sin_ar == _ZERO:
                return None
            # Find sheet k minimizing |s_g| + |s_r|
            cand_hits: list[OracleHit] = []
            for k_off in (-1, 0, 1):
                for side_shift in (_ZERO, _PI):
                    lam = (
                        d_ang_diff_deg(d_lor, line.lon1_deg + side_shift * _RAD2DEG)
                    ) * _DEG2RAD + _TWO_PI * D(k_off)
                    if cos_ar == _ZERO:
                        lat_hit = d_lr
                    else:
                        psi_hit = psi_r0 + lam * (cos_ar / sin_ar)
                        if abs(psi_hit) > D(35):
                            continue
                        phi = d_atan(D.from_float(math.sinh(float(psi_hit))))
                        e2 = ell.e2
                        for _ in range(30):
                            sp, cp = d_sincos_rad(phi)
                            err = psi_from_sincos_phi(ell, sp, cp) - psi_hit
                            dpsi_dphi = (_ONE - e2) / (cp * (_ONE - e2 * sp * sp))
                            dphi = err / dpsi_dphi
                            phi -= dphi
                            if abs(dphi) < _ROOT_TOL:
                                break
                        lat_hit = phi * _RAD2DEG
                    sb_h, cb_h = reduced_sincos_from_geodetic_deg(ell, lat_hit)
                    bh = d_atan2(sb_h, cb_h)
                    for cand_sig in (bh, _PI - bh, -_PI - bh):
                        if sig_lo <= cand_sig <= sig_hi:
                            lon_u = line.unwrapped_lon_rad_at(cand_sig, gl_order=gl_order)
                            lon_w = d_wrap_lon180(lon_u * _RAD2DEG)
                            s_g = line.arc_length_at(cand_sig, gl_order=gl_order)
                            s_r = _rhumb_arc_length_to(
                                ell,
                                d_lr,
                                lon_r_rad,
                                sin_ar,
                                cos_ar,
                                lat_hit,
                                lon_r_rad + lam,
                                0,
                                gl_order=gl_order,
                            )
                            r_lat, r_lon = _rhumb_point_at_s(
                                ell, d_lr, d_lor, d_azr, s_r, gl_order=gl_order
                            )
                            gap_m = surface_chord_distance_m(ell, lat_hit, lon_w, r_lat, r_lon)
                            if gap_m < D("1e-20"):
                                cand_hits.append(
                                    OracleHit(
                                        lat_deg=lat_hit,
                                        lon_deg=lon_w,
                                        s_geod=s_g,
                                        s_rhumb=s_r,
                                        sigma=cand_sig,
                                        sheet_k=k_off,
                                        residual_f=_ZERO,
                                        surface_gap_m=gap_m,
                                    )
                                )
            if not cand_hits:
                return None
            return min(cand_hits, key=lambda h: abs(h.s_geod) + abs(h.s_rhumb))

        # Exact 84-digit minimum rhumb distance s_r_min to [-phi_max, phi_max]
        sb_r, _ = reduced_sincos_from_geodetic_deg(ell, d_lr)
        beta_r = d_asin(max(-_ONE, min(_ONE, sb_r)))
        beta_max = d_asin(max(-_ONE, min(_ONE, line.calp0)))
        if abs(beta_r) <= beta_max:
            s_r_min = _ZERO
        elif cos_ar == _ZERO:
            # Parallel strictly outside band (unless within 1e-6 m tangency)
            m_gap = abs(meridian_arc_from_beta(ell, beta_max, abs(beta_r), gl_order=gl_order))
            if m_gap > D("1e-6"):
                return None
            s_r_min = _ZERO
        else:
            m_gap = abs(meridian_arc_from_beta(ell, beta_max, abs(beta_r), gl_order=gl_order))
            s_r_min = max(m_gap / abs(cos_ar) - _ONE, _ZERO)

        def _search_shell(s_a: D, s_b: D) -> list[OracleHit]:
            anchors: list[D] = [s_a, s_b]
            if s_a <= line.sig1 <= s_b:
                anchors.append(line.sig1)
            # Same-latitude crossings phi_g(sigma) == lat_r
            if line.calp0 > _ZERO and abs(sb_r) <= line.calp0:
                sig_match = d_asin(sb_r / line.calp0)
                m_lo = int(((s_a - _PI) / _TWO_PI).to_integral_value(rounding=decimal.ROUND_FLOOR))
                m_hi = int(
                    ((s_b + _PI) / _TWO_PI).to_integral_value(rounding=decimal.ROUND_CEILING)
                )
                for m in range(m_lo, m_hi + 1):
                    for cand_s in (sig_match + D(m) * _TWO_PI, _PI - sig_match + D(m) * _TWO_PI):
                        if s_a <= cand_s <= s_b:
                            anchors.append(cand_s)
            # Geodesic vertices +-pi/2 + 2*pi*m inside shell
            mv_lo = (
                int(((s_a - _HALF_PI) / _PI).to_integral_value(rounding=decimal.ROUND_FLOOR)) - 1
            )
            mv_hi = (
                int(((s_b - _HALF_PI) / _PI).to_integral_value(rounding=decimal.ROUND_CEILING)) + 1
            )
            for m in range(mv_lo, mv_hi + 1):
                sv = _HALF_PI + D(m) * _PI
                if s_a <= sv <= s_b:
                    anchors.append(sv)
            # Clairaut critical points inside shell
            anchors.extend(_clairaut_critical_points(line, sin_ar, cos_ar, s_a, s_b))
            if s_geod_hint is not None and math.isfinite(s_geod_hint):
                sh = line.sigma_for_arc_length(_d_from_num(s_geod_hint), gl_order=gl_order)
                if s_a <= sh <= s_b:
                    anchors.append(sh)

            k_set: set[int] = set()
            if cos_ar == _ZERO:
                k_set.update((-1, 0, 1))
            else:
                tan_ar = sin_ar / cos_ar
                k_vals: list[int] = []
                for sig_a in anchors:
                    sb_a, cb_a = line.beta_sincos(sig_a)
                    sp_a, cp_a = geodetic_sincos_from_reduced(ell, sb_a, cb_a)
                    if cp_a <= _ZERO:
                        continue
                    psi_a = psi_from_sincos_phi(ell, sp_a, cp_a)
                    lon_a = line.unwrapped_lon_rad_at(sig_a, gl_order=gl_order)
                    k_est = (
                        (lon_a - lon_r_rad - tan_ar * (psi_a - psi_r0)) / _TWO_PI
                    ).to_integral_value(rounding=decimal.ROUND_HALF_EVEN)
                    ki = int(k_est)
                    k_vals.append(ki)
                    for dk in range(-sheet_window, sheet_window + 1):
                        k_set.add(ki + dk)
                # When total sheet range across the shell is moderate (<= 32), enumerate every sheet
                if k_vals and (max(k_vals) - min(k_vals)) <= 32:
                    for k_all in range(min(k_vals) - 1, max(k_vals) + 2):
                        k_set.add(k_all)

            hits_shell: list[OracleHit] = []
            for k in sorted(k_set):
                hits_shell.extend(
                    _solve_sheet_roots_decimal(
                        line,
                        d_lr,
                        d_lor,
                        d_azr,
                        sin_ar,
                        cos_ar,
                        psi_r0,
                        k,
                        s_a,
                        s_b,
                        gl_order=gl_order,
                    )
                )
            return hits_shell

        best: OracleHit | None = None
        best_cost: D | None = None

        def _update(hits: list[OracleHit]) -> None:
            nonlocal best, best_cost
            for h in hits:
                cost = abs(h.s_geod) + abs(h.s_rhumb)
                if best_cost is None or cost < best_cost:
                    best = h
                    best_cost = cost

        searched_lo = line.sig1 - _PI
        searched_hi = line.sig1 + _PI
        _update(_search_shell(searched_lo, searched_hi))

        for _ in range(12):
            if best_cost is not None:
                s_cap = max(best_cost - s_r_min, _ZERO) + _ONE
                s_lo_abs = abs(line.arc_length_at(searched_lo, gl_order=gl_order))
                s_hi_abs = abs(line.arc_length_at(searched_hi, gl_order=gl_order))
                if s_lo_abs >= s_cap and s_hi_abs >= s_cap:
                    break
                if s_lo_abs < s_cap:
                    new_lo = searched_lo - _PI
                    _update(_search_shell(new_lo, searched_lo))
                    searched_lo = new_lo
                if s_hi_abs < s_cap:
                    new_hi = searched_hi + _PI
                    _update(_search_shell(searched_hi, new_hi))
                    searched_hi = new_hi
            else:
                if cos_ar == _ZERO:
                    break
                new_lo = searched_lo - _PI
                new_hi = searched_hi + _PI
                _update(_search_shell(new_lo, searched_lo))
                _update(_search_shell(searched_hi, new_hi))
                searched_lo = new_lo
                searched_hi = new_hi
        return best


def oracle_geodesic_rhumb_next(
    ell: DecimalEllipsoid,
    lat_g: float | str | D,
    lon_g: float | str | D,
    azi_g: float | str | D,
    lat_r: float | str | D,
    lon_r: float | str | D,
    azi_r: float | str | D,
    s_geod_min: float | str | D,
    *,
    gl_order: int = 32,
) -> OracleHit | None:
    """Exact 80-digit earliest forward intersection with ``s_geod >= s_geod_min``."""
    with decimal.localcontext(_CTX):
        line = DecimalGeodesicLine.from_start(ell, lat_g, lon_g, azi_g)
        d_lr = _d_from_num(lat_r)
        d_lor = _d_from_num(lon_r)
        d_azr = _d_from_num(azi_r)
        d_smin = _d_from_num(s_geod_min)
        sin_ar, cos_ar = d_sincosd(d_azr)
        psi_r0 = psi_from_lat_deg(ell, d_lr)
        lon_r_rad = d_lor * _DEG2RAD

        sig_start = line.sigma_for_arc_length(d_smin, gl_order=gl_order)
        sig_pad = D("1e-12")
        cur = sig_start - sig_pad
        step = _TWO_PI * cos_ar
        max_shells = 3 if cos_ar == _ZERO else 8
        best: OracleHit | None = None

        for _ in range(max_shells):
            nxt = cur + _PI
            knots = [cur, nxt]
            knots.extend(_clairaut_critical_points(line, sin_ar, cos_ar, cur, nxt))
            knots.sort()
            uniq_k: list[D] = [knots[0]]
            for v in knots[1:]:
                if v - uniq_k[-1] > D("1e-25"):
                    uniq_k.append(v)
            uniq_k[-1] = nxt

            for idx in range(len(uniq_k) - 1):
                a_s, b_s = uniq_k[idx], uniq_k[idx + 1]
                if best is not None and line.arc_length_at(a_s, gl_order=gl_order) > best.s_geod:
                    return best
                if cos_ar == _ZERO:
                    ks = [0]
                else:
                    _, lon_a, _, psi_a = line.eval_at(a_s, gl_order=gl_order)
                    _, lon_b, _, psi_b = line.eval_at(b_s, gl_order=gl_order)
                    f0_a = cos_ar * (lon_a - lon_r_rad) - sin_ar * (psi_a - psi_r0)
                    f0_b = cos_ar * (lon_b - lon_r_rad) - sin_ar * (psi_b - psi_r0)
                    ka = f0_a / step
                    kb = f0_b / step
                    if kb >= ka:
                        k0 = int(ka.to_integral_value(rounding=decimal.ROUND_CEILING))
                        ks = [k0 - 1, k0, k0 + 1, k0 + 2]
                    else:
                        k0 = int(ka.to_integral_value(rounding=decimal.ROUND_FLOOR))
                        ks = [k0 + 1, k0, k0 - 1, k0 - 2]
                for k in ks:
                    for h in _solve_sheet_roots_decimal(
                        line,
                        d_lr,
                        d_lor,
                        d_azr,
                        sin_ar,
                        cos_ar,
                        psi_r0,
                        k,
                        a_s,
                        b_s,
                        gl_order=gl_order,
                    ):
                        if h.s_geod >= d_smin - D("1e-25") and (
                            best is None or h.s_geod < best.s_geod
                        ):
                            best = h
            if best is not None and best.s_geod < line.arc_length_at(nxt, gl_order=gl_order):
                return best
            cur = nxt
        return best


def oracle_perp_rhumb_error_m(
    ell: DecimalEllipsoid,
    lat_r_deg: float | str | D,
    lon_r_deg: float | str | D,
    azi_r_deg: float | str | D,
    sheet_k: int,
    hit_lat_deg: float | str | D,
    hit_lon_unwrapped_rad: D,
) -> D:
    """Exact 80-digit perpendicular distance (meters) from a surface point to sheet ``k``."""
    with decimal.localcontext(_CTX):
        d_lr = _d_from_num(lat_r_deg)
        d_lor = _d_from_num(lon_r_deg)
        d_azr = _d_from_num(azi_r_deg)
        d_hla = _d_from_num(hit_lat_deg)
        sin_ar, cos_ar = d_sincosd(d_azr)
        psi_r0 = psi_from_lat_deg(ell, d_lr)
        psi_h = psi_from_lat_deg(ell, d_hla)
        shift = d_lor * _DEG2RAD + _TWO_PI * D(sheet_k)
        f_val = cos_ar * (hit_lon_unwrapped_rad - shift) - sin_ar * (psi_h - psi_r0)
        _, cb = reduced_sincos_from_geodetic_deg(ell, d_hla)
        return abs(f_val) * ell.a * cb


def verify_oracle_self_consistency() -> dict[str, float]:
    """Cross-check the 80-digit ODE oracle against GL64, tests/_decimal_oracle, and pyproj."""
    import pyproj
    from tests import _decimal_oracle as ref60

    metrics: dict[str, float] = {}

    # 1. GL32 vs GL64 internal quadrature agreement (target: < 1e-70 m)
    line = DecimalGeodesicLine.from_start(WGS84_DECIMAL, "51.5074", "-0.1278", "288.3")
    sig_end = line.sig1 + D("1.2")
    s32 = line.arc_length_at(sig_end, gl_order=32)
    s64 = line.arc_length_at(sig_end, gl_order=64)
    l32 = line.unwrapped_lon_rad_at(sig_end, gl_order=32)
    l64 = line.unwrapped_lon_rad_at(sig_end, gl_order=64)
    metrics["gl32_vs_gl64_s_m"] = float(abs(s32 - s64))
    metrics["gl32_vs_gl64_lon_rad"] = float(abs(l32 - l64))

    # 2. Raw Decimal meridian-arc & isometric-latitude check vs tests/_decimal_oracle (60-digit)
    # (Compares exact Decimal integrals in reduced beta vs geodetic phi without float64 rounding!)
    max_merid_dec_m = 0.0
    max_psi_dec_rad = 0.0
    max_rhumb_f64_nm = 0.0
    for la1, lo1, la2, lo2 in [
        (51.5074, -0.1278, 40.7128, -74.0060),
        (89.99, 10.0, 89.9999, 145.0),
        (-45.0, 175.0, 30.0, -170.0),
    ]:
        with decimal.localcontext(_CTX):
            m_ref = ref60._d_meridian_arc(D.from_float(la1), D.from_float(la2))
            m_ode = meridian_arc_from_deg(WGS84_DECIMAL, D.from_float(la1), D.from_float(la2))
            max_merid_dec_m = max(max_merid_dec_m, float(abs(m_ode - m_ref)))
            psi_ref = ref60._d_psi_from_deg(D.from_float(la2)) - ref60._d_psi_from_deg(
                D.from_float(la1)
            )
            psi_ode = psi_from_lat_deg(WGS84_DECIMAL, D.from_float(la2)) - psi_from_lat_deg(
                WGS84_DECIMAL, D.from_float(la1)
            )
            max_psi_dec_rad = max(max_psi_dec_rad, float(abs(psi_ode - psi_ref)))
        _, s_ref = ref60.decimal_rhumb_inverse(la1, lo1, la2, lo2)
        _, s_ode = decimal_rhumb_inverse(WGS84_DECIMAL, la1, lo1, la2, lo2)
        max_rhumb_f64_nm = max(max_rhumb_f64_nm, abs(float(s_ode) - s_ref) * 1e9)
    metrics["meridian_arc_decimal_vs_60d_m"] = max_merid_dec_m
    metrics["psi_decimal_vs_60d_rad"] = max_psi_dec_rad
    metrics["rhumb_vs_decimal60_f64_nanometers"] = max_rhumb_f64_nm

    # 3. Geodesic direct vs pyproj.Geod across WGS84, Sphere, Oblate +0.01, Prolate -0.01
    max_geod_diff_nm = 0.0
    for a, f in [
        (6378137.0, 1.0 / 298.257223563),
        (6371008.8, 0.0),
        (6378137.0, 0.01),
        (6378137.0, -0.01),
    ]:
        ell = DecimalEllipsoid.from_af(a, f)
        g = pyproj.Geod(a=a, f=f)
        for la1, lo1, az1, s12 in [
            (51.5074, -0.1278, 288.3, 5570222.0),
            (89.999, 10.0, 35.0, 500000.0),
            (-30.0, 170.0, 42.0, 14000000.0),
        ]:
            lo2_p, la2_p, _ = g.fwd(lo1, la1, az1, s12)
            la2_d, lo2_d, _ = decimal_geodesic_direct(ell, la1, lo1, az1, s12)
            gap = surface_chord_distance_m(
                ell, la2_d, lo2_d, D.from_float(la2_p), D.from_float(lo2_p)
            )
            max_geod_diff_nm = max(max_geod_diff_nm, float(gap) * 1e9)
    metrics["geod_vs_pyproj_max_nanometers"] = max_geod_diff_nm
    return metrics


if __name__ == "__main__":
    import pathlib
    import sys

    _repo_root = str(pathlib.Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    print("80-digit ODE Oracle Self-Consistency:", verify_oracle_self_consistency())
