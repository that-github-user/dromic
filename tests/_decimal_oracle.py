"""Independent 60-digit exact WGS84 rhumb line oracle using Python's stdlib `decimal`.

Used in tests to validate ultra-near-polar legs (`89.95 < |lat| < 90.0 deg`) and
tiny-dlat limits where PyGeodesy's float64 `radians(lat)` conversion loses precision.
Shares zero formulas, series tables, or code with `src/dromic/`.
"""

from __future__ import annotations

import decimal
import math

_CTX = decimal.Context(prec=60)
D = decimal.Decimal

_PI = D("3.1415926535897932384626433832795028841971693993751058209749445923078")
_HALF_PI = _CTX.divide(_PI, D(2))
_DEG2RAD = _CTX.divide(_PI, D(180))
_RAD2DEG = _CTX.divide(D(180), _PI)

_A = D(6378137)
_F = _CTX.divide(D(1), D("298.257223563"))
_E2 = _CTX.multiply(_F, _CTX.subtract(D(2), _F))
_ONE_MINUS_E2 = _CTX.subtract(D(1), _E2)
_E = _CTX.sqrt(_E2)

# 8-point Gauss-Legendre nodes & weights on [-1, 1] (50+ digits)
_GL8_X = (
    D("-0.96028985649753623168356086856947299044439773558492"),
    D("-0.79666647741362673959155393647583043683717056006562"),
    D("-0.52553240991632898581773904918924634904238867763638"),
    D("-0.18343464249564980493947614236018398066677996402387"),
    D("0.18343464249564980493947614236018398066677996402387"),
    D("0.52553240991632898581773904918924634904238867763638"),
    D("0.79666647741362673959155393647583043683717056006562"),
    D("0.96028985649753623168356086856947299044439773558492"),
)
_GL8_W = (
    D("0.10122853629037625915253135430996219023309912432227"),
    D("0.22238103445337447054435599442624088435971019090301"),
    D("0.31370664587788728733796220198660131326030320898119"),
    D("0.36268378337836198296515044927719561214688747579353"),
    D("0.36268378337836198296515044927719561214688747579353"),
    D("0.31370664587788728733796220198660131326030320898119"),
    D("0.22238103445337447054435599442624088435971019090301"),
    D("0.10122853629037625915253135430996219023309912432227"),
)


def _d_sincos_rad(x: D) -> tuple[D, D]:
    """60-digit (sin x, cos x) for |x| <= pi/2 using Taylor series."""
    with decimal.localcontext(_CTX):
        s = D(0)
        c = D(1)
        x2 = x * x
        ts = x
        tc = D(1)
        for k in range(1, 36):
            s += ts
            ts = -ts * x2 / D((2 * k) * (2 * k + 1))
            tc = -tc * x2 / D((2 * k - 1) * (2 * k))
            c += tc
            if abs(ts) < D("1e-58") and abs(tc) < D("1e-58"):
                break
        return s, c


def _d_sincosd(deg: D) -> tuple[D, D]:
    """Exact 60-digit (sin, cos) in degrees with quadrant reduction at ±90 deg."""
    with decimal.localcontext(_CTX):
        sign = D(1)
        a = deg
        if a < 0:
            sign = D(-1)
            a = -a
        if a > D(45):
            # Use exact co-latitude 90 - |deg| so near-pole precision is 60 digits!
            colat = (D(90) - a) * _DEG2RAD
            sc, cc = _d_sincos_rad(colat)
            return sign * cc, sc
        rad = a * _DEG2RAD
        s, c = _d_sincos_rad(rad)
        return sign * s, c


def _d_psi_from_deg(lat_deg: D) -> D:
    """Exact 60-digit isometric latitude psi(phi) = asinh(tan phi) - e*atanh(e*sin phi)."""
    with decimal.localcontext(_CTX):
        s, c = _d_sincosd(lat_deg)
        t = s / c
        if t >= 0:
            psi_sph = (t + (D(1) + t * t).sqrt()).ln()
        else:
            at = -t
            psi_sph = -((at + (D(1) + at * at).sqrt()).ln())
        es = _E * s
        return psi_sph - (_E / D(2)) * ((D(1) + es) / (D(1) - es)).ln()


def _d_meridian_radius(lat_deg: D) -> D:
    """Exact 60-digit meridian radius of curvature M(phi) = a(1-e^2)/(1-e^2 sin^2 phi)^(3/2)."""
    with decimal.localcontext(_CTX):
        s, _ = _d_sincosd(lat_deg)
        w = D(1) - _E2 * s * s
        return _A * _ONE_MINUS_E2 / (w * w.sqrt())


def _d_meridian_arc(lat1_deg: D, lat2_deg: D) -> D:
    """Exact 60-digit signed meridian arc m(lat2) - m(lat1) via composite 8-pt Gauss-Legendre."""
    with decimal.localcontext(_CTX):
        span = lat2_deg - lat1_deg
        if span == 0:
            return D(0)
        # Choose enough panels so panel width <= 5 deg (8-pt GL error < 1e-35 on 5 deg!)
        n_panels = max(1, int(abs(span) / D(5)) + 1)
        h_deg = span / D(n_panels)
        half_h_deg = h_deg / D(2)
        half_h_rad = half_h_deg * _DEG2RAD
        total = D(0)
        for p in range(n_panels):
            mid = lat1_deg + (D(p) + D("0.5")) * h_deg
            panel_sum = D(0)
            for xi, wi in zip(_GL8_X, _GL8_W, strict=True):
                panel_sum += wi * _d_meridian_radius(mid + xi * half_h_deg)
            total += panel_sum * half_h_rad
        return total


def _d_ang_diff_deg(lon1: float, lon2: float) -> D:
    """Exact 60-digit shortest signed longitude difference in [-180, 180]."""
    with decimal.localcontext(_CTX):
        l1 = D.from_float(lon1)
        l2 = D.from_float(lon2)
        diff = l2 - l1
        # Reduce into [-180, 180] preserving sign at ±180
        k = (diff / D(360)).to_integral_value(rounding=decimal.ROUND_HALF_EVEN)
        r = diff - D(360) * k
        if r == D(180) and diff < 0:
            r = D(-180)
        elif r == D(-180) and diff > 0:
            r = D(180)
        return r


def decimal_rhumb_inverse(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> tuple[float, float]:
    """Exact 60-digit WGS84 rhumb_inverse returning (azi_deg in [0, 360), s12_m)."""
    with decimal.localcontext(_CTX):
        d_lat1 = D.from_float(lat1)
        d_lat2 = D.from_float(lat2)
        dlon_deg = _d_ang_diff_deg(lon1, lon2)
        lam12 = dlon_deg * _DEG2RAD

        if d_lat1 == d_lat2:
            if abs(d_lat1) == D(90) or lam12 == 0:
                if lam12 == 0:
                    return 0.0, 0.0
                az = 90.0 if lam12 > 0 else 270.0
                return az, 0.0
            s, c = _d_sincosd(d_lat1)
            r_par = _A * c / (D(1) - _E2 * s * s).sqrt()
            s12 = float(r_par * abs(lam12))
            az = 90.0 if lam12 > 0 else 270.0
            return az, s12

        m12 = _d_meridian_arc(d_lat1, d_lat2)
        if abs(d_lat1) == D(90) or abs(d_lat2) == D(90):
            az = 0.0 if d_lat2 > d_lat1 else 180.0
            return az, float(abs(m12))

        psi12 = _d_psi_from_deg(d_lat2) - _d_psi_from_deg(d_lat1)
        # Azimuth via math.atan2 on high-precision ratios (both float64 inputs already exact to 53b)
        az_deg = math.degrees(math.atan2(float(lam12), float(psi12))) % 360.0
        if az_deg >= 360.0:
            az_deg = 0.0
        if abs(psi12) >= abs(lam12):
            ratio = lam12 / psi12
            d_s12 = abs(m12) * (D(1) + ratio * ratio).sqrt()
        else:
            ratio = psi12 / lam12
            # s12 = |m12 / psi12| * |lam12| * sqrt(1 + ratio^2)
            d_s12 = abs(m12 / psi12) * abs(lam12) * (D(1) + ratio * ratio).sqrt()
        return az_deg, float(d_s12)


def decimal_rhumb_direct(
    lat1: float, lon1: float, azi_deg: float, s12: float
) -> tuple[float, float]:
    """Exact 60-digit WGS84 rhumb_direct returning (lat2_deg, lon2_deg in [-180, 180))."""
    with decimal.localcontext(_CTX):
        d_lat1 = D.from_float(lat1)
        d_lon1 = D.from_float(lon1)
        d_azi = D.from_float(azi_deg)
        d_s12 = D.from_float(s12)

        # Reduce azimuth to [-180, 180] and compute exact sin/cos
        k = (d_azi / D(360)).to_integral_value(rounding=decimal.ROUND_HALF_EVEN)
        az_r = d_azi - D(360) * k
        if abs(az_r) > D(90):
            # cos negative
            s_a, c_a = _d_sincosd(D(180) - az_r if az_r > 0 else D(-180) - az_r)
            c_a = -c_a
        else:
            s_a, c_a = _d_sincosd(az_r)

        if d_s12 == 0:
            lon2 = float(((d_lon1 + D(180)) % D(360)) - D(180))
            return lat1, lon2

        m_step = d_s12 * c_a
        if m_step == 0:
            if abs(d_lat1) == D(90):
                return lat1, float("nan")
            s_p, c_p = _d_sincosd(d_lat1)
            r_par = _A * c_p / (D(1) - _E2 * s_p * s_p).sqrt()
            dlon_deg = (d_s12 * s_a / r_par) * _RAD2DEG
            lon2_d = ((d_lon1 + dlon_deg + D(180)) % D(360)) - D(180)
            return lat1, float(lon2_d)

        # Check pole bounds
        m_to_north = _d_meridian_arc(d_lat1, D(90))
        m_to_south = _d_meridian_arc(d_lat1, D(-90))
        if m_step > m_to_north + D("1e-9") or m_step < m_to_south - D("1e-9"):
            return float("nan"), float("nan")
        if abs(m_step - m_to_north) <= D("1e-9"):
            lon2_d = ((d_lon1 + D(180)) % D(360)) - D(180)
            return 90.0, float(lon2_d) if s_a == 0 else float("nan")
        if abs(m_step - m_to_south) <= D("1e-9"):
            lon2_d = ((d_lon1 + D(180)) % D(360)) - D(180)
            return -90.0, float(lon2_d) if s_a == 0 else float("nan")

        # Newton-Raphson solve _d_meridian_arc(d_lat1, lat2) == m_step to 50 digits!
        lat2 = d_lat1 + (m_step / _d_meridian_radius(d_lat1)) * _RAD2DEG
        lat2 = max(D("-89.99999999999999"), min(D("89.99999999999999"), lat2))
        for _ in range(25):
            err = _d_meridian_arc(d_lat1, lat2) - m_step
            if abs(err) < D("1e-45"):
                break
            lat2 -= (err / _d_meridian_radius(lat2)) * _RAD2DEG

        if s_a == 0:
            lon2_d = ((d_lon1 + D(180)) % D(360)) - D(180)
            return float(lat2), float(lon2_d)
        if abs(d_lat1) == D(90):
            return float(lat2), float("nan")

        psi12 = _d_psi_from_deg(lat2) - _d_psi_from_deg(d_lat1)
        lam12 = psi12 * (s_a / c_a)
        dlon_deg = lam12 * _RAD2DEG
        lon2_d = ((d_lon1 + dlon_deg + D(180)) % D(360)) - D(180)
        return float(lat2), float(lon2_d)
