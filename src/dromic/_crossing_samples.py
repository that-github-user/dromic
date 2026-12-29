"""Crossings of a geodesic and a loxodrome from fixed samples of the geodesic, without iteration.

NumPy mirror of ``dromic-core/src/geometry/crossing_samples.rs``.

Every quarter turn of an oblique geodesic between a node (crossing of the equator) and a vertex
(northernmost or southernmost point) is a mirror image of one of two standard quarter turns. With
``chi = |sigma - vertex|`` and ``tan(chi / 2) = tan(alpha_0 / 2) sinh(u)``, a standard quarter turn
is the interval ``0 <= u <= log(cot(alpha_0 / 4))``. It is divided into equal windows of length at
most 0.45, and each window has 16 Chebyshev points in the coordinate ``tanh((u - u_0) / 2)``. The
crossing with the known value ``Y = y*`` of a function ``Y`` that is real only at real points of the
geodesic is::

    chi* = sum_j w_j chi_j / (Y_j - y*)  /  sum_j w_j / (Y_j - y*)

``Y`` is the residual ``F`` of the two curves in the Mercator plane if
``|tan(alpha_r)| <= (2 / pi) atanh(sin(alpha_0))``, and otherwise the root of a cubic equation with
the same critical values as ``F``. One error bound (``1e-16`` rad) holds for all loxodromes.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, NamedTuple, Protocol

import numpy as np
from numpy.typing import NDArray

from dromic._types import FloatArray

_BoolArray = NDArray[np.bool_]

SAMPLES: int = 16
WINDOW_MAX: float = 0.45
_MIN_SCALE: float = 1e-60
_SQRT3: float = math.sqrt(3.0)
_FRAC_PI_2: float = 0.5 * math.pi
_FRAC_2_PI: float = 2.0 / math.pi

_J = np.arange(SAMPLES, 0, -1)
_THETA = (2 * _J - 1) * (math.pi / (2 * SAMPLES))
_NODES: FloatArray = np.cos(_THETA)
_WEIGHTS: FloatArray = np.where(_J % 2 == 0, 1.0, -1.0) * np.sin(_THETA)

_Coeff5 = tuple[float, float, float, float, float]


class Arc(NamedTuple):
    """A point of the geodesic, described from the node of a northern half revolution."""

    x: float
    """Arc on the auxiliary sphere (rad)."""
    lam: float
    """Unwrapped longitude (rad)."""
    psi: float
    """Isometric latitude."""
    s: float
    """Length of the geodesic (m), if the query compares costs."""
    mu: float
    """Rectifying latitude (rad), if the query compares costs."""
    sbet: float
    cbet: float
    lam_series: float
    """``x + sum_l C3_l sin(2 l x)``."""


class Crossing(NamedTuple):
    """Crossing on the quarter turn that begins at the node of the half revolution ``m``."""

    m: int
    ahead: bool
    chi: float
    n: float


class Pair(Protocol):
    """What the samples need to know about a geodesic and a loxodrome."""

    s0: float
    c0: float
    tan: float
    a3: float
    c3: _Coeff5
    iso: tuple[float, ...]
    vertex: Arc
    critical: Arc | None

    def residual(self, m: int, lam: float, psi: float, n: float) -> float:
        """``F`` at a point of the geodesic."""
        ...

    def is_folded(self, m: int) -> bool:
        """Whether the half revolution contains the critical arcs, if there are any."""
        ...


class _Reference(NamedTuple):
    """Constants of a reference point ``p = tan(chi / 2) / tan(alpha_0 / 2)``."""

    p: float
    a: float
    b: float
    c: float
    lam: float
    psi: float

    def mirrored(self) -> _Reference:
        return self._replace(p=-self.p, lam=-self.lam)


class _Window(NamedTuple):
    v: FloatArray
    y: FloatArray
    chi: FloatArray
    place: str
    offset: float


@lru_cache(maxsize=32)
def isometric_series(e2: float) -> tuple[float, ...]:
    """``e^2 c_i`` in ``psi = atanh(x) - sum_i e^2 c_i x^(2i+1)``, ``x = sin(beta)``."""
    k = (0.5, 1 / 8, 1 / 16, 5 / 128, 7 / 256, 21 / 1024, 33 / 2048, 429 / 32768)
    out = [0.0] * 8
    power = [1.0] + [0.0] * 8
    for n in range(8):
        for i in range(n + 1):
            out[i] += k[n] * power[i]
        for i in range(n + 1, 0, -1):
            power[i] = e2 * (power[i] - power[i - 1])
        power[0] *= e2
    return tuple(e2 * c / (2 * i + 1) for i, c in enumerate(out))


def isometric_correction(iso: tuple[float, ...], x: float) -> float:
    """Ellipsoidal part of the isometric latitude at the sine ``x`` of the reduced latitude."""
    w = x * x
    acc = 0.0
    for c in reversed(iso):
        acc = acc * w + c
    return x * acc


def parity(m: int) -> float:
    """``(-1)^m``."""
    return 1.0 if m % 2 == 0 else -1.0


def _half_ln_ratio(a: Any, b: Any, diff: Any) -> Any:
    """``ln(a / b) / 2`` from ``diff = a - b`` with full relative precision near ``a = b``."""
    if isinstance(diff, float):
        return 0.5 * math.log1p(diff / b) if diff >= 0.0 else -0.5 * math.log1p(-diff / a)
    return np.copysign(0.5 * np.log1p(np.abs(diff) / np.where(diff >= 0.0, b, a)), diff)


class CrossingSamples:
    """Samples of the two standard quarter turns for one pair of curves."""

    def __init__(self, pair: Pair) -> None:
        self.pair = pair
        s0, c0 = pair.s0, pair.c0
        t = s0 / (1.0 + c0)
        k = t * t
        tan = abs(pair.tan)
        self.t = t
        self.k = k
        self.one_minus_k2 = 4.0 * c0 / ((1.0 + c0) * (1.0 + c0))
        self.tan = tan
        # Coefficients from the highest order down, without those that are too small to matter; chi
        # counts from the vertex, which alternates the signs of the longitude series
        c3 = [-c if i % 2 == 0 else c for i, c in enumerate(pair.c3)]
        self.c3 = tuple(reversed(c3)) if any(c3) else ()
        self.iso = tuple(c for c in reversed(pair.iso) if abs(c) > 1e-19)

        # Windows of equal length on 0 <= u <= log(cot(alpha_0 / 4))
        length = math.log((1.0 + math.sqrt(1.0 + k)) / t)
        self.windows = max(math.ceil(length / WINDOW_MAX), 1)
        self.step = length / self.windows
        self.half = math.tanh(0.25 * self.step)

        vertex, critical = pair.vertex, pair.critical
        quarter = vertex.lam
        psi_series = isometric_correction(pair.iso, vertex.sbet)
        self.vertex = _Reference(0.0, 1.0, 1.0, 1.0, 0.0, psi_series)
        self.node = _Reference(1.0 / t, 0.0, 1.0 + k, 1.0 + 1.0 / k, _FRAC_PI_2, 0.0)
        self.critical = self.vertex
        self.pc = 0.0
        self.scale = 1.0
        self.offset_vertex = 0.0
        self.offset_node = (0.0, 0.0)
        self.critical_window = 0
        if critical is not None:
            self.variable = "folded"
            self.scale = max(abs(tan * critical.psi - critical.lam), _MIN_SCALE)
            # tan(chi_c / 2) = sin(chi_c) / (1 + cos(chi_c)), chi_c = pi / 2 - sigma_c
            q = (s0 / (tan * c0)) / (1.0 + critical.sbet / c0)
            self.pc = q / t
            self.critical = _Reference(
                self.pc,
                (1.0 - q) * (1.0 + q),
                1.0 + k * q * q,
                1.0 + self.pc * self.pc,
                _FRAC_PI_2 - critical.lam_series,
                isometric_correction(pair.iso, critical.sbet),
            )
            self.critical_window = min(int(math.asinh(self.pc) / self.step), self.windows - 1)
            self.offset_vertex = (quarter - critical.lam) - tan * (vertex.psi - critical.psi)
            self.offset_node = (
                tan * critical.psi - critical.lam,
                tan * critical.psi + (2.0 * quarter - critical.lam),
            )
        elif tan > _FRAC_2_PI * math.asinh(s0 / c0):
            self.variable = "monotone"
            self.scale = max(self._imaginary_critical_value(), _MIN_SCALE)
            self.offset_vertex = quarter - tan * vertex.psi
            self.offset_node = (0.0, 2.0 * quarter)
        else:
            self.variable = "residual"
        self._cache: dict[tuple[bool, int], _Window] = {}
        self._keys: dict[tuple[bool, int], float] = {}

    def _imaginary_critical_value(self) -> float:
        """``F / i`` at the imaginary critical arcs ``+-i y``, ``cosh(y) = tan(alpha_0) / |T|``."""
        s0, c0 = self.pair.s0, self.pair.c0
        r = self.tan * c0
        rho = r / s0
        th = math.sqrt(max((s0 - r) * (s0 + r), 0.0)) / s0
        e = (1.0 + th) / rho
        if th < 0.5:
            y, lam_sphere = math.atanh(th), math.atanh(s0 * th)
        else:
            gap = c0 * c0 / (1.0 + s0) + s0 * (rho * rho / (1.0 + th))
            y, lam_sphere = math.log(e), 0.5 * math.log((1.0 + s0 * th) / gap)
        series, power = y, 1.0
        for c in self.pair.c3:
            power *= e * e
            series += c * 0.5 * (power - 1.0 / power)
        z = th * s0 / self.tan
        poly = 0.0
        for c in reversed(self.pair.iso):
            poly = c - poly * z * z
        return lam_sphere + self.pair.a3 * series - self.tan * (math.atan(z) - z * poly)

    def _residual_from(self, ref: _Reference, n: Any, d: Any) -> tuple[Any, Any]:
        """``F`` at ``p = n / d`` minus its value at the reference point, and ``chi``.

        ``n`` and ``d`` are arrays or numbers.
        """
        k, p, t = self.k, ref.p, self.t
        atan2: Any = math.atan2 if isinstance(n, float) else np.arctan2
        n2, d2, nd = n * n, d * d, n * d
        dp, kn2 = n - p * d, k * n2
        e, g = d2 - kn2, d2 + kn2
        k1 = 1.0 + k
        dom = atan2(k1 * dp * (d + (k * p) * n), e * ref.a + (k1 * k1 * p) * nd)
        dpsi = _half_ln_ratio(
            (d2 + n2) * ref.b, (d2 + k * kn2) * ref.c, self.one_minus_k2 * dp * (n + p * d)
        )
        y = (2.0 * t) * nd
        chi = atan2(y, e)
        cx = e / g
        lam = chi
        if self.c3:
            sx = y / g
            u = 2.0 * (cx - sx) * (cx + sx)
            b1: Any = 0.0
            b2: Any = 0.0
            for c in self.c3:
                b1, b2 = u * b1 - b2 + c, b1
            lam = chi + 2.0 * sx * cx * b1
        z = self.pair.c0 * cx
        w = z * z
        psi: Any = 0.0
        for c in self.iso:
            psi = psi * w + c
        dlam = dom + self.pair.a3 * (lam - ref.lam)
        return self.tan * (dpsi + (z * psi - ref.psi)) - dlam, chi

    def _cubic_variable(self, u: FloatArray, inner: _BoolArray | bool) -> FloatArray:
        """Normalized root of the cubic equation at the distance ``u`` from its origin."""
        if self.variable == "monotone":
            # r^3 + 3 r = 2 g
            g = u / self.scale
            r = np.cbrt(g + np.sqrt(g * g + 1.0))
            out: FloatArray = r - 1.0 / r
            return out
        # d^2 (d + 3) = 4 v2, -1 <= d <= 0 between the node and the critical arc, d >= 0 elsewhere
        v2 = np.maximum(u, 0.0) * (0.5 / self.scale)
        theta = np.arcsin(np.sqrt(np.minimum(v2, 1.0))) / 3.0
        s, c = np.sin(theta), np.cos(theta)
        d: FloatArray = np.where(inner, -2.0 * s * (_SQRT3 * c + s), 2.0 * s * (_SQRT3 * c - s))
        far = v2 > 1.0
        if far.any():
            vf = np.maximum(v2, 1.0)
            r = np.cbrt(np.sqrt(vf) + np.sqrt(vf - 1.0))
            d = np.where(far, r * r + 1.0 / (r * r) - 1.0, d)
        return d

    def _cubic_value(self, u: float, inner: bool) -> float:
        """:meth:`_cubic_variable` at one point."""
        if self.variable == "monotone":
            g = u / self.scale
            r = math.cbrt(g + math.sqrt(g * g + 1.0))
            return r - 1.0 / r
        v2 = max(u, 0.0) * (0.5 / self.scale)
        if v2 > 1.0:
            r = math.cbrt(math.sqrt(v2) + math.sqrt(v2 - 1.0))
            return r * r + 1.0 / (r * r) - 1.0
        theta = math.asin(math.sqrt(v2)) / 3.0
        s, c = math.sin(theta), math.cos(theta)
        return -2.0 * s * (_SQRT3 * c + s) if inner else 2.0 * s * (_SQRT3 * c - s)

    def _key(self, folded_side: bool, end: int) -> float:
        """Monotone function of ``F`` at the common end of the windows ``end - 1`` and ``end``."""
        key = self._keys.get((folded_side, end))
        if key is None:
            n = math.sinh(end * self.step)
            by_critical = folded_side and self.variable == "folded"
            ref = self.critical if by_critical else self.vertex
            key = float(self._residual_from(ref, n if folded_side else -n, 1.0)[0])
            if folded_side and not (by_critical and n > self.pc):
                key = -key
            self._keys[(folded_side, end)] = key
        return key

    def _window_index(self, folded_side: bool, key: float) -> int:
        """The window that contains the crossing with the given value of the monotone function."""
        low, high = 0, self.windows - 1
        while low < high:
            middle = (low + high) // 2
            if self._key(folded_side, middle + 1) >= key:
                high = middle
            else:
                low = middle + 1
        return low

    def _window(self, folded_side: bool, index: int) -> _Window:
        """The samples of a window, computed at its first use."""
        window = self._cache.get((folded_side, index))
        if window is not None:
            return window
        by_critical = folded_side and self.variable == "folded"
        if by_critical and abs(index - self.critical_window) <= 1:
            place, ref, offset = "critical", self.critical, 0.0
        elif 2 * index < self.windows:
            place, ref, offset = "vertex", self.vertex, self.offset_vertex
        elif folded_side:
            place, ref, offset = "node", self.node, self.offset_node[0]
        else:
            place, ref, offset = "node", self.node.mirrored(), self.offset_node[1]
        # p = sinh(u) with exp(u - u_0) = (1 + x) / (1 - x)
        middle = math.exp((index + 0.5) * self.step)
        x = self.half * _NODES
        up, down = 1.0 + x, 1.0 - x
        n = (middle * up) ** 2 - down * down
        d = 2.0 * middle * up * down
        v, chi = self._residual_from(ref, n if folded_side else -n, d)
        y = v
        if self.variable != "residual":
            beyond: _BoolArray = by_critical & (n > self.pc * d)
            y = self._cubic_variable(v + offset, beyond)
        window = _Window(v, y, np.abs(chi), place, offset)
        self._cache[(folded_side, index)] = window
        return window

    def crossing(self, m: int, ahead: bool, inner: bool, n: float) -> Crossing:
        """The crossing on the sheet ``n``, on one quarter turn, as a quotient of two sums.

        The quarter turn begins at the node of the half revolution ``m`` and goes forward
        (``ahead``) or backward along the geodesic. ``inner`` selects the part between the node and
        the critical arc.
        """
        pair = self.pair
        folded_side = pair.is_folded(m)
        by_critical = folded_side and self.variable == "folded"
        direction = 1.0 if ahead else -1.0
        vertex = m if ahead else m - 1
        sign = -parity(vertex) * (1.0 if pair.tan >= 0.0 else -1.0)

        def at(place: str) -> float:
            """``F`` at the crossing minus ``F`` at the reference point."""
            if place == "node":
                return sign * pair.residual(m, 0.0, 0.0, n)
            if place == "critical" and pair.critical is not None:
                arc = pair.critical
                lat = direction * parity(m) * arc.psi
                return sign * pair.residual(m, direction * arc.lam, lat, n)
            lat = parity(vertex) * pair.vertex.psi
            return sign * pair.residual(vertex, pair.vertex.lam, lat, n)

        seen = "critical" if by_critical else "vertex"
        value = at(seen)
        if by_critical:
            key = abs(value) if inner else -abs(value)
        else:
            key = -value if folded_side else value
        w = self._window(folded_side, self._window_index(folded_side, key))
        v = value if w.place == seen else at(w.place)

        dv = w.v - v
        den: FloatArray = dv
        num: FloatArray = _WEIGHTS
        if self.variable != "residual":
            # 1 / (Y_j - y*) = Q[Y_j, y*] / (F_j - F*) with the divided difference Q of the cubic
            star = self._cubic_value(v + w.offset, by_critical and inner)
            total = w.y + star
            quadratic = (w.y * total + star * star) / 3.0
            if self.variable == "monotone":
                num = _WEIGHTS * (1.0 + quadratic)
            else:
                same = w.y * star > 0.0
                num = _WEIGHTS * np.where(same, 1.5 * self.scale * (total + quadratic), 1.0)
                den = np.where(same, dv, w.y - star)
        h = num / np.where(den == 0.0, 1e-200, den)
        origin = float(w.chi[SAMPLES // 2])
        chi = origin + float((h * (w.chi - origin)).sum() / h.sum())
        return Crossing(m, ahead, chi, n)
