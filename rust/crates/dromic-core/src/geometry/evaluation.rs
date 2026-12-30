//! The crossing of a geodesic and a loxodrome from one evaluation in double precision.
//!
//! Let `x` be the arc of the geodesic on the auxiliary sphere, `lon(x)` its longitude and `psi(x)` its
//! isometric latitude. Its signed distance from the loxodrome on the Mercator map is
//!
//! `E(x) = cos(alpha_r) (lon(x) - lon_r - 2 pi n) - sin(alpha_r) (psi(x) - psi_r)`,
//!
//! where `n` is the number of turns of the loxodrome. The crossing next to a given arc `x_0` is a zero of
//! `E`. Once `E(x_0)` is known, all derivatives of `E` at `x_0` are short sums of the same numbers. Let
//! `c_j` be the Taylor coefficients of `1 / E` at `x_0`. If `|E''| <= |E'(x_0)| / (2 rho)` holds in the
//! circle of radius `rho` around `x_0`, and `|E(x_0)| <= rho |E'(x_0)| / 4`, then `E` has exactly one zero
//! `x_0 + d` in this circle, and
//!
//! `|c_2 / c_3 - d| <= d^4 / rho^3`.
//!
//! An `x_0` from single precision is about `1e-6` away from the crossing. With `rho = 0.1` the error is
//! then `1e-21` in the arc, or `1e-5` nanometers on the Earth. The error of the guess therefore does not
//! reach the digits of the result. The latitude, the longitude and both lengths follow from the same
//! evaluation by Taylor's formula. The radius `rho` does not have to be known. Four conditions on the
//! Taylor coefficients of `E` show that there is a crossing, and that the result is closer than
//! `1.3e-11` m to the loxodrome in exact arithmetic (Theorem 21 in `docs/derivation.md`). Polynomials of
//! the degree 4 or 5 take the place of the ellipsoidal series, which moves a point of the geodesic by
//! less than `1e-10` m within half a revolution.
//!
//! What remains are rounding errors. All sums therefore come with the digits that their rounding loses,
//! and the latitudes and longitudes enter as differences from the starts of both lines.

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, TAU};

use super::crossing_samples::two_sum;
use super::guess::Rough;
use crate::geodesic::inverse_samples::{
    InverseSeries, MAX_FLATTENING, Point, difference, powers_of_w, powers_of_z, quartic, shortened,
    slowness_of_degree,
};
use crate::geodesic::simd::wrap180_fast_simd;
use crate::simd::math::{
    DEG2RAD_HI, DEG2RAD_LO, LN2_HI, LN2_LO, RAD2DEG_HI, RAD2DEG_LO, after_quarter_turns,
    arc_octant_sum, ln_ratio_tail, sincos_any_deg_lean, sincos_short,
};
use crate::simd::single::{MixedStage, SimdMixed};

/// Low parts of `pi / 4` and `2 pi`.
const FRAC_PI_4_LO: f64 = 3.061_616_997_868_383e-17;
const TAU_LO: f64 = 2.449_293_598_294_706_4e-16;
/// Equatorial radii (m) of the ellipsoids for which the margins of rounding errors hold.
const RADII: [f64; 2] = [6.3e6, 6.5e6];
/// Largest step to the crossing, divided by the cosine of the latitude.
pub(super) const STEP: f64 = 2e-5;
/// Largest sum of the terms of second and third order of `E` at the end of Newton's step, divided by the
/// term of first order, and largest product of this sum and the step, divided by the cosine of the
/// latitude.
const BENT: [f64; 2] = [0.01, 6e-10];
/// Smallest sine of the angle between the lines at a crossing that counts.
const CROSSED: f64 = 1e-9;
/// Isometric latitudes (rad) closer than this have a mean radius of their parallels that follows from
/// a series.
pub(super) const LEVEL: f64 = 1.1e-3;

/// Constants of an ellipsoid with the size and the shape of the Earth. `z = sin(beta)^2`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) struct Earth {
    pub(super) inverse: InverseSeries,
    pub(super) rough: Rough,
    /// Reciprocal of the polar radius.
    pub(super) per_b: f64,
    /// Powers of `z` in `e^2 / (1 + w)`: the longitude on the auxiliary sphere minus the longitude is
    /// the integral of this function over the arc, times `sin(alpha_0)`.
    pub(super) longitude: [f64; 5],
    /// Powers of `z` in `w - 1`: the length, divided by the equatorial radius, minus the arc is the
    /// integral of this function.
    pub(super) length: [f64; 6],
    /// `(w - 1) / cos(beta)^2` in powers of `cos(beta)^2`.
    pub(super) width: [f64; 5],
    /// The isometric latitude is that of the sphere minus `sin(beta)` times this polynomial in `z`.
    pub(super) isometric: [f64; 5],
    /// `(phi - beta) / (sin(beta) cos(beta))` in powers of `z`.
    pub(super) geodetic: [f64; 5],
    /// The length of the meridian, divided by the equatorial radius, is `beta + meridian beta -
    /// sin(beta) cos(beta) wave(z)`.
    pub(super) meridian: f64,
    pub(super) wave: [f64; 5],
}

impl Earth {
    /// WGS84.
    pub(super) const WGS84: Self = Self::with_flattening(6_378_137.0, 1.0 / 298.257_223_563);

    /// The constants, if the ellipsoid resembles the Earth.
    pub(super) const fn new(a: f64, f: f64) -> Option<Self> {
        if a >= RADII[0] && a <= RADII[1] && f > 0.0 && f <= MAX_FLATTENING {
            Some(Self::with_flattening(a, f))
        } else {
            None
        }
    }

    const fn with_flattening(a: f64, f: f64) -> Self {
        let e2 = f * (2.0 - f);
        let [slow, mut length] = powers_of_w(e2);
        length[0] = 0.0;
        let length = shortened(powers_of_z(&length), 5);
        let longitude = slowness_of_degree(e2, 4);
        let width = shortened(slow, 4);

        // phi - beta = sum_k n^k sin(2 k beta) / k with n = f / (2 - f), and sin(2 k beta) =
        // 2 sin(beta) cos(beta) U_(k - 1)(1 - 2 z) with the Chebyshev polynomials of the second kind
        let n = f / (2.0 - f);
        let (mut geodetic, mut previous, mut current) = ([0.0; 9], [0.0; 9], [0.0; 9]);
        current[0] = 1.0;
        let (mut k, mut power) = (1, n);
        while k <= 7 {
            let mut next = [0.0; 9];
            let mut i = 0;
            while i < 9 {
                geodetic[i] += 2.0 * power / k as f64 * current[i];
                next[i] += 2.0 * current[i] - previous[i];
                if i + 1 < 9 {
                    next[i + 1] -= 4.0 * current[i];
                }
                i += 1;
            }
            (previous, current) = (current, next);
            power *= n;
            k += 1;
        }
        let geodetic = shortened(geodetic, 4);

        // J_m = int z^m = (2m - 1) / (2m) J_(m - 1) - sin(beta)^(2m - 1) cos(beta) / (2m)
        let (mut meridian, mut wave) = (length[0], [0.0; 5]);
        let (mut mean, mut ends) = (1.0, [0.0; 5]);
        let mut m = 1;
        while m <= 5 {
            let ratio = (2 * m - 1) as f64 / (2 * m) as f64;
            mean *= ratio;
            meridian += length[m] * mean;
            let mut i = 0;
            while i + 1 < m {
                ends[i] *= ratio;
                i += 1;
            }
            ends[m - 1] = 1.0 / (2 * m) as f64;
            i = 0;
            while i < m {
                wave[i] += length[m] * ends[i];
                i += 1;
            }
            m += 1;
        }

        let (l, t, u, g) = (length, longitude, width, geodetic);
        Self {
            inverse: InverseSeries::with_flattening(a, f),
            rough: Rough::new(f, [e2 * t[0], e2 * t[1], e2 * t[2]]),
            per_b: 1.0 / (a * (1.0 - f)),
            longitude: [e2 * t[0], e2 * t[1], e2 * t[2], e2 * t[3], e2 * t[4]],
            length: [l[0], l[1], l[2], l[3], l[4], l[5]],
            width: [-e2 * u[0], -e2 * u[1], -e2 * u[2], -e2 * u[3], -e2 * u[4]],
            isometric: [
                e2 * t[0],
                e2 * t[1] / 3.0,
                e2 * t[2] / 5.0,
                e2 * t[3] / 7.0,
                e2 * t[4] / 9.0,
            ],
            geodetic: [g[0], g[1], g[2], g[3], g[4]],
            meridian,
            wave,
        }
    }

    /// `w` from `cos(beta)^2`.
    #[inline(always)]
    pub(super) fn w<S: SimdMixed>(&self, cos_sq: S) -> S {
        cos_sq.fma(horner(cos_sq, &self.width), S::splat(1.0))
    }
}

/// A polynomial of degree 4 by Horner's rule.
#[inline(always)]
fn horner<S: SimdMixed>(x: S, c: &[f64; 5]) -> S {
    S::splat(c[4])
        .fma(x, S::splat(c[3]))
        .fma(x, S::splat(c[2]))
        .fma(x, S::splat(c[1]))
        .fma(x, S::splat(c[0]))
}

/// A polynomial of degree 4 by Estrin's rule.
#[inline(always)]
pub(super) fn polynomial<S: SimdMixed>(x: S, c: &[f64; 5]) -> S {
    let c = [
        S::splat(c[0]),
        S::splat(c[1]),
        S::splat(c[2]),
        S::splat(c[3]),
        S::splat(c[4]),
    ];
    quartic(x, &c)
}

/// `(s^2 + c^2 - 1) / 2` for the rounded sine and cosine of a latitude.
#[inline(always)]
fn excess<S: SimdMixed>(s: S, c: S) -> S {
    let size = s.abs();
    let (large, small) = (size.max(c), size.min(c));
    let square = large * large;
    let sum = small.fma(small, square - S::splat(1.0));
    S::splat(0.5) * (sum + large.fmsub(large, square))
}

/// Integrals of the powers of `z` over the arc `arc` of a geodesic, from the first one to the fifth.
///
/// `chi = cos(alpha_0)^2`, and `from` and `to` are the products `sin(beta) cos(beta) cos(alpha)` at both
/// ends with the values of `z` there.
#[inline(always)]
pub(super) fn arc_integrals<S: SimdMixed>(chi: S, arc: S, from: [S; 2], to: [S; 2]) -> [S; 5] {
    let (mut a, z_a) = (from[0], from[1]);
    let (mut b, z_b) = (to[0], to[1]);
    let j_1 = S::splat(0.5) * chi.fma(arc, a - b);
    a = a * z_a;
    b = b * z_b;
    let j_2 = (S::splat(0.75) * chi).fma(j_1, S::splat(0.25) * (a - b));
    a = a * z_a;
    b = b * z_b;
    let j_3 = (S::splat(5.0 / 6.0) * chi).fma(j_2, S::splat(1.0 / 6.0) * (a - b));
    a = a * z_a;
    b = b * z_b;
    let j_4 = (S::splat(0.875) * chi).fma(j_3, S::splat(0.125) * (a - b));
    a = a * z_a;
    b = b * z_b;
    let j_5 = (S::splat(0.9) * chi).fma(j_4, S::splat(0.1) * (a - b));
    [j_1, j_2, j_3, j_4, j_5]
}

/// `c[0] arc + c[1] j[0] + ... + c[N - 1] j[N - 2]`.
#[inline(always)]
pub(super) fn weighted<S: SimdMixed, const N: usize>(c: &[f64; N], arc: S, j: &[S; 5]) -> S {
    let mut sum = j[N - 2] * S::splat(c[N - 1]);
    let mut i = N - 2;
    while i > 0 {
        sum = j[i - 1].fma(S::splat(c[i]), sum);
        i -= 1;
    }
    arc.fma(S::splat(c[0]), sum)
}

/// Mean radius of the parallels between two latitudes that are `psi` apart in the isometric latitude,
/// for a small `psi` (Euler-Maclaurin formula). The unit is the equatorial radius.
#[inline(always)]
pub(super) fn mean_radius<S: SimdMixed>(psi: S, a: [S; 2], b: [S; 2], earth: &Earth) -> S {
    let ([s_a, c_a], [s_b, c_b]) = (a, b);
    let one = S::splat(1.0);
    let (z_a, z_b) = (c_a * c_a, c_b * c_b);
    let (p_a, p_b) = (s_a * c_a, s_b * c_b);
    let (d_a, d_b) = (p_a / earth.w(z_a), p_b / earth.w(z_b));
    let six = S::splat(6.0);
    let t_a = p_a * six.fnmadd(z_a, one);
    let t_b = p_b * six.fnmadd(z_b, one);
    let second = psi * psi * (S::splat(1.0 / 720.0) * (t_a - t_b));
    let rest = S::splat(1.0 / 12.0).fma(d_b - d_a, second);
    S::splat(0.5).fma(c_a + c_b, psi * rest)
}

/// A geodesic through a point. The latitudes here and below are reduced latitudes.
#[derive(Copy, Clone)]
pub(super) struct Geodesic<S> {
    pub(super) from: Point<S>,
    /// Sine and cosine of the azimuth.
    pub(super) sin: S,
    pub(super) cos: S,
    /// The cosine of the latitude times them. The first one is `sin(alpha_0)`.
    pub(super) east: S,
    pub(super) north: S,
}

impl<S: SimdMixed> Geodesic<S> {
    #[inline(always)]
    pub(super) fn new(from: Point<S>, sin: S, cos: S) -> Self {
        Self {
            from,
            sin,
            cos,
            east: from.c * sin,
            north: from.c * cos,
        }
    }
}

/// A geodesic and a loxodrome.
#[derive(Copy, Clone)]
pub(super) struct Lines<S> {
    pub(super) geodesic: Geodesic<S>,
    /// Start of the loxodrome, and sine and cosine of its bearing.
    pub(super) from_r: Point<S>,
    pub(super) sin_r: S,
    pub(super) cos_r: S,
    /// Longitude (deg) of the loxodrome's start from the geodesic's start as the sum of two numbers.
    pub(super) lon: [S; 2],
}

impl<S: SimdMixed> Lines<S> {
    /// The lines from `lat_g, lon_g, azi_g, lat_r, lon_r, azi_r`.
    #[inline(always)]
    pub(super) fn new(input: &[S; 6], earth: &Earth) -> Self {
        struct Stage<'a, S>(&'a [S; 6], &'a Earth);
        impl<S: SimdMixed> MixedStage<S> for Stage<'_, S> {
            type Output = Lines<S>;

            #[inline(always)]
            fn run(self) -> Lines<S> {
                Lines::new_inner(self.0, self.1)
            }
        }
        S::stage(Stage(input, earth))
    }

    #[inline(always)]
    fn new_inner(input: &[S; 6], earth: &Earth) -> Self {
        let [lat_g, lon_g, azi_g, lat_r, lon_r, azi_r] = *input;
        let from_g = Point::new(lat_g, lon_g, &earth.inverse);
        let from_r = Point::new(lat_r, lon_r, &earth.inverse);
        let (sin_g, cos_g) = sincos_any_deg_lean(azi_g);
        let (sin_r, cos_r) = sincos_any_deg_lean(azi_r);
        Self {
            geodesic: Geodesic::new(from_g, sin_g, cos_g),
            from_r,
            sin_r,
            cos_r,
            lon: longitude(&from_g, &from_r),
        }
    }
}

/// Longitude (deg) of `b` from `a` as the sum of two numbers, from -180 to 180.
#[inline(always)]
pub(super) fn longitude<S: SimdMixed>(a: &Point<S>, b: &Point<S>) -> [S; 2] {
    let (lon, lon_lo) = difference(a.lon, b.lon);
    [wrap180_fast_simd(lon), lon_lo]
}

/// The geodesic at one arc.
struct Place<S> {
    /// Sine and cosine of the latitude, the cosine times that of the azimuth, and square and reciprocal
    /// of the cosine of the latitude.
    s: S,
    c: S,
    g: S,
    cos_sq: S,
    inv_c: S,
    /// What the rounding of `s` and `c` changes in the latitude, and in the radius.
    lat_lo: S,
    radius_lo: S,
    /// Longitude on the auxiliary sphere from the start: `lon_k pi / 4 + lon_r`, and as a sum.
    lon_k: S,
    lon_r: S,
    lon: [S; 2],
    /// Longitude on the auxiliary sphere minus the longitude.
    twist: S,
    /// Length divided by the equatorial radius, minus the arc.
    stretch: S,
}

impl<S: SimdMixed> Place<S> {
    /// At the arc `q pi / 2 + r` from the start. `q` is an integer, and `r` has the digits of a number in
    /// single precision.
    #[inline(always)]
    pub(super) fn at(l: &Geodesic<S>, q: S, r: S, earth: &Earth) -> Self {
        let one = S::splat(1.0);
        let (s_1, c_1) = (l.from.s, l.from.c);
        let (sin, cos) = sincos_short(r);
        let (sin, cos) = after_quarter_turns(q, sin, cos);

        // The point on the auxiliary sphere, with the rounding errors of its coordinates
        let a = s_1 * cos;
        let b = l.north * sin;
        let (s, s_lo) = two_sum(a, b);
        let rest = s_1.fmsub(cos, a) + l.north.fmsub(sin, b);
        let s_lo = s_lo + c_1.fmsub(l.cos, l.north).fma(sin, rest);
        let a = c_1 * cos;
        let along = s_1 * l.cos;
        let b = along * sin;
        let (x, x_lo) = two_sum(a, -b);
        let rest = c_1.fmsub(cos, a) - along.fmsub(sin, b);
        let x_lo = x_lo + s_1.fmsub(l.cos, along).fnmadd(sin, rest);
        let y = l.sin * sin;
        let y_lo = l.sin.fmsub(sin, y);
        let g = l.north.fmsub(cos, s_1 * sin);
        let cos_sq = x.fma(x, y * y);
        let c = cos_sq.sqrt();
        let inv_c = one / c;
        let c_lo = x.fma(x_lo, y * y_lo) * inv_c;
        let lat_lo = c.fmsub(s_lo, s * c_lo);
        let radius_lo = excess(s, c);

        let side = one.copysign(y);
        let (k, r_lon) = arc_octant_sum([y.abs(), y_lo * side], [x, x_lo], inv_c);
        let (k, r_lon) = (k * side, r_lon * side);
        let eighth = S::splat(FRAC_PI_4);
        let turned = k * eighth;
        let lon = turned + r_lon;
        let rest = ((turned - lon) + r_lon) + k.fmsub(eighth, turned);
        let lon_lo = k.fma(S::splat(FRAC_PI_4_LO), rest);

        let chi = l.east.fnmadd(l.east, one);
        let arc = q.fma(S::splat(FRAC_PI_2), r);
        let j = arc_integrals(chi, arc, [s_1 * l.north, s_1 * s_1], [s * g, s * s]);
        Self {
            s,
            c,
            g,
            cos_sq,
            inv_c,
            lat_lo,
            radius_lo,
            lon_k: k,
            lon_r: r_lon,
            lon: [lon, lon_lo],
            twist: l.east * weighted(&earth.longitude, arc, &j),
            stretch: weighted(&earth.length, arc, &j),
        }
    }
}

/// Difference of the latitudes of the loxodrome's start and of a point.
struct Climb<S> {
    /// Reduced latitude: `k pi / 4 + r`.
    k: S,
    r: S,
    /// Isometric latitude as the sum of two numbers.
    psi: [S; 2],
}

impl<S: SimdMixed> Climb<S> {
    #[inline(always)]
    fn between(from: &Point<S>, to: &Place<S>, earth: &Earth) -> Self {
        let one = S::splat(1.0);
        let (s_r, c_r, s, c) = (from.s, from.c, to.s, to.c);
        let from_lo = excess(s_r, c_r);
        let both_lo = to.radius_lo + from_lo;

        // Sine and cosine of the difference. Next to a pole even the rounding error of the sine is large
        // compared with the denominator of the logarithm below
        let (a, b) = (s * c_r, c * s_r);
        let (high, low) = two_sum(a, -b);
        let low = low + (s.fmsub(c_r, a) - c.fmsub(s_r, b));
        let sine = high + low;
        let sine_lo = (high - sine) + low;
        let (a, b) = (s * s_r, c * c_r);
        let cosine = b + a;
        let first = b.abs().cmp_gt(a.abs());
        let (large, small) = (S::select(first, b, a), S::select(first, a, b));
        let rest = both_lo.fnmadd(cosine, c.fmsub(c_r, b));
        let cosine_lo = ((large - cosine) + small) + s.fmsub(s_r, a) + rest;
        let size = sine.abs();
        let side = one.copysign(sine);
        let size_lo = both_lo.fnmadd(size, sine_lo * side);
        let (k, r) = arc_octant_sum([size, size_lo], [cosine, cosine_lo], one);

        // The difference of the isometric latitudes on the sphere is the logarithm of
        // (c + c_r + |sine|) / (c + c_r - |sine|)
        let sum = c + c_r;
        let sum_lo = (c.max(c_r) - sum) + c.min(c_r);
        let sum_lo = to.radius_lo.fnmadd(c, from_lo.fnmadd(c_r, sum_lo));
        let (above, below) = (sum + size, sum - size);
        let (near_above, near_below) = (sum_lo + size_lo, sum_lo - size_lo);
        let (n, _) = (above / below).ln_pos_split();
        let scale = n.pow2i();
        let close = n.cmp_eq(S::splat(0.0));
        let above_lo = S::select(close, near_above, ((sum - above) + size) + near_above);
        let below_lo = S::select(
            close,
            near_below,
            (((sum - below) - size) + near_below) * scale,
        );
        let scaled = below * scale;
        let inverse = one / (above + scaled);
        let v = S::select(close, size + size, above - scaled) / (above + scaled);
        let v_lo = v.fnmadd(above_lo + below_lo, above_lo - below_lo);
        let twice = v + v;
        let high = n * S::splat(LN2_HI);
        let ln = high + twice;
        // The derivative of the logarithm is 2 / (1 - v^2). Next to a pole `v_lo` is so large that all
        // digits of this factor count
        let v_sq = v * v;
        let factor = v_sq.fma(v_sq.fma(v_sq + one, one), one);
        let rest = (factor * (v_lo + v_lo)).fma(inverse, n * S::splat(LN2_LO));
        let ln_lo = ((high - ln) + twice) + (v * v_sq).fma(ln_ratio_tail(v_sq), rest);

        let flat = s.fmsub(
            polynomial(s * s, &earth.isometric),
            s_r * polynomial(s_r * s_r, &earth.isometric),
        );
        Self {
            k: k * side,
            r: r * side,
            psi: [ln * side, to.lat_lo.fma(to.inv_c, ln_lo * side) - flat],
        }
    }
}

/// Isometric latitude of the northern vertex of a geodesic from the latitude of the loxodrome's start on
/// the northern hemisphere. `s_r` and `c_r` are the sine and the cosine of this latitude, and `c_0` and
/// `s_0` those of the vertex.
#[inline(always)]
pub(super) fn climb_to_vertex<S: SimdMixed>(from: [S; 2], vertex: [S; 2], earth: &Earth) -> S {
    struct Stage<'a, S>([S; 2], [S; 2], &'a Earth);
    impl<S: SimdMixed> MixedStage<S> for Stage<'_, S> {
        type Output = S;

        #[inline(always)]
        fn run(self) -> S {
            climb_to_vertex_inner(self.0, self.1, self.2)
        }
    }
    S::stage(Stage(from, vertex, earth))
}

#[inline(always)]
fn climb_to_vertex_inner<S: SimdMixed>([s_r, c_r]: [S; 2], [c_0, s_0]: [S; 2], earth: &Earth) -> S {
    let zero = S::splat(0.0);
    let from = Point {
        lat: zero,
        lon: zero,
        s: s_r,
        c: c_r,
        excess: zero,
    };
    let to = Place {
        s: c_0,
        c: s_0,
        g: zero,
        cos_sq: s_0 * s_0,
        inv_c: S::splat(1.0) / s_0,
        lat_lo: zero,
        radius_lo: excess(c_0, s_0),
        lon_k: zero,
        lon_r: zero,
        lon: [zero; 2],
        twist: zero,
        stretch: zero,
    };
    let [psi, psi_lo] = Climb::between(&from, &to, earth).psi;
    psi + psi_lo
}

/// Which of the points of the geodesic that lie on the given parallel the loxodrome has to meet: the
/// number of its turns is the integer next to `(lon - about - slope psi) / (2 pi)`, where `lon` and `psi`
/// count from its start.
#[derive(Copy, Clone)]
pub(super) struct Sheet<S> {
    pub(super) slope: S,
    pub(super) about: S,
}

/// The crossing next to an arc.
pub(super) struct Crossing<S: SimdMixed> {
    pub(super) lat: S,
    pub(super) lon: S,
    /// Signed lengths of the geodesic and of the loxodrome.
    pub(super) s_g: S,
    pub(super) s_r: S,
    /// Longitude of the given place on the auxiliary sphere from the start, between `-pi` and `pi`, and
    /// the number of turns that is left out of `E` for this longitude.
    pub(super) around: S,
    pub(super) turns: S,
    /// `E` at the given place, and the arc from there to the crossing.
    pub(super) miss: S,
    pub(super) step: S,
    /// Derivative of `E` with respect to the arc, and half of the second one.
    pub(super) rate: S,
    pub(super) bend: S,
    /// Cosine of the latitude of the given place, and size of the sine of the angle between the lines.
    pub(super) cos: S,
    pub(super) sine: S,
    /// There is a crossing, and the step is small enough for the error bound (Theorem 21 in
    /// `docs/derivation.md`).
    pub(super) good: S::Mask,
}

impl<S: SimdMixed> Crossing<S> {
    /// This crossing where `mask` is true, and otherwise the other one.
    #[inline(always)]
    pub(super) fn or(self, other: Self, mask: S::Mask) -> Self {
        Self {
            lat: S::select(mask, self.lat, other.lat),
            lon: S::select(mask, self.lon, other.lon),
            s_g: S::select(mask, self.s_g, other.s_g),
            s_r: S::select(mask, self.s_r, other.s_r),
            around: S::select(mask, self.around, other.around),
            turns: S::select(mask, self.turns, other.turns),
            miss: S::select(mask, self.miss, other.miss),
            step: S::select(mask, self.step, other.step),
            rate: S::select(mask, self.rate, other.rate),
            bend: S::select(mask, self.bend, other.bend),
            cos: S::select(mask, self.cos, other.cos),
            sine: S::select(mask, self.sine, other.sine),
            good: S::mask_or(
                S::mask_and(mask, self.good),
                S::mask_andnot(other.good, mask),
            ),
        }
    }
}

/// The crossing next to the arc `q pi / 2 + r` of the geodesic. `limit` is the largest step, divided by
/// the cosine of the latitude.
#[inline(always)]
pub(super) fn evaluate<S: SimdMixed>(
    l: &Lines<S>,
    place: (S, S),
    sheet: &Sheet<S>,
    limit: f64,
    earth: &Earth,
) -> Crossing<S> {
    struct Stage<'a, S>(&'a Lines<S>, (S, S), &'a Sheet<S>, f64, &'a Earth);
    impl<S: SimdMixed> MixedStage<S> for Stage<'_, S> {
        type Output = Crossing<S>;

        #[inline(always)]
        fn run(self) -> Crossing<S> {
            evaluate_inner(self.0, self.1, self.2, self.3, self.4)
        }
    }
    S::stage(Stage(l, place, sheet, limit, earth))
}

#[inline(always)]
fn evaluate_inner<S: SimdMixed>(
    l: &Lines<S>,
    (q, r): (S, S),
    sheet: &Sheet<S>,
    limit: f64,
    earth: &Earth,
) -> Crossing<S> {
    let (zero, half, one) = (S::splat(0.0), S::splat(0.5), S::splat(1.0));
    let (sin_r, cos_r) = (l.sin_r, l.cos_r);
    let to = Place::at(&l.geodesic, q, r, earth);
    let climb = Climb::between(&l.from_r, &to, earth);
    let [psi, psi_lo] = climb.psi;

    // Longitude from the loxodrome's start, without its turns
    let [lon_r, lon_lo] = l.lon;
    let radian = S::splat(DEG2RAD_HI);
    let start = lon_r * radian;
    let rest = lon_lo.fma(radian, lon_r.fmsub(radian, start));
    let start_lo = lon_r.fma(S::splat(DEG2RAD_LO), rest);
    let (near, near_lo) = two_sum(to.lon[0], -start);
    let turns = sheet
        .slope
        .fnmadd(psi + psi_lo, near - to.twist - sheet.about);
    let turns = (turns * S::splat(1.0 / TAU)).round_ties_even();
    let tau = S::splat(TAU);
    let turned = turns * tau;
    let turned_lo = turns.fma(S::splat(TAU_LO), turns.fmsub(tau, turned));
    let (lon, rest) = two_sum(near, -turned);
    let lon_lo = ((near_lo + rest) + to.lon[1]) - (to.twist + (turned_lo + start_lo));

    // Distance from the loxodrome on the Mercator map
    let rise = sin_r * psi;
    let rise_lo = sin_r.fma(psi_lo, sin_r.fmsub(psi, rise));
    let miss = cos_r.fmsub(lon, rise) + cos_r.fmsub(lon_lo, rise_lo);

    // Taylor coefficients of the longitude and of the isometric latitude in the arc. They are those of
    // the sphere times the ones of w / cos(beta)^2
    let (s, g) = (to.s, to.g);
    let cos_sq = to.cos_sq;
    let per_cos_sq = to.inv_c * to.inv_c;
    let w = earth.w(cos_sq);
    let y = S::splat(earth.inverse.e2) * cos_sq;
    let per_w_sq = y.fma(y.fma(y.fma(y.fma(y, one), one), one), one);
    let eta = half * y * per_w_sq;
    let d_1 = S::splat(-2.0) * (s * g * per_cos_sq);
    let d_2 = s.fmsub(s, g * g) * per_cos_sq;
    let w_1 = -(eta * d_1);
    let w_2 = -eta.fma(d_2, half * (w_1 * w_1));
    let r_1 = w_1 - d_1;
    let r_2 = d_1.fmsub(d_1, d_2) + w_1.fma(-d_1, w_2);
    let rho = w * per_cos_sq;
    let third = S::splat(1.0 / 3.0);
    let lon_1 = l.geodesic.east * rho;
    let lon_2 = half * lon_1 * r_1;
    let lon_3 = third * lon_1 * r_2;
    let psi_1 = g * rho;
    let psi_2 = half * rho * g.fmsub(r_1, s);
    let psi_3 = third * rho * (g.fmsub(r_2, s * r_1) - half * g);

    // The step to the crossing: the quotient of two coefficients of 1 / E
    let e_1 = cos_r.fmsub(lon_1, sin_r * psi_1);
    let e_2 = cos_r.fmsub(lon_2, sin_r * psi_2);
    let e_3 = cos_r.fmsub(lon_3, sin_r * psi_3);
    let d = -miss;
    let b_2 = e_2 * d;
    let b_3 = e_3 * (d * d);
    let a_2 = e_1.fma(e_1, b_2);
    let a_3 = e_1.fma(a_2, b_2.fma(e_1, b_3));
    let step = d * a_2 / a_3;
    // The conditions of Theorem 21 in `docs/derivation.md`. They exclude places without a crossing nearby
    let size = step.abs();
    let small = size.cmp_le(S::splat(limit) * to.c);
    let slope = e_1.abs();
    let bend = slope.fma(b_2.abs(), b_3.abs());
    let cube = slope * slope * slope;
    let straight = S::mask_and(
        bend.cmp_le(S::splat(BENT[0]) * cube),
        (bend * size).cmp_le(S::splat(BENT[1]) * (to.c * cube)),
    );
    let sine = slope * to.c;
    let crossed = sine.cmp_ge(S::splat(CROSSED));
    let lon_step = step * step.fma(step.fma(lon_3, lon_2), lon_1);
    let psi_step = step * step.fma(step.fma(psi_3, psi_2), psi_1);

    // Sine and cosine of the latitude at the crossing
    let s_sq = l.geodesic.east * l.geodesic.east;
    let c_3 = per_cos_sq * to.inv_c;
    let lat_1 = g * to.inv_c;
    let lat_2 = -(s * s_sq * c_3);
    let lat_3 = -(s_sq * g * c_3) * (S::splat(3.0) * (s * s)).fma(per_cos_sq, one);
    let lat_step = step.fma(S::splat(1.0 / 6.0) * lat_3, half * lat_2);
    let lat_step = step.fma(step.fma(lat_step, lat_1), to.lat_lo);
    let s_x = step.fma((half * step).fnmadd(s, g), s);
    let c_x = to.c - s.fma(lat_step, half * to.c * (lat_step * lat_step));

    // Latitude from that of the loxodrome's start
    let from = &l.from_r;
    let z_x = s_x * s_x;
    let z_r = from.s * from.s;
    let (p_x, p_r) = (s_x * c_x, from.s * from.c);
    let bulge = p_x.fmsub(
        polynomial(z_x, &earth.geodetic),
        p_r * polynomial(z_r, &earth.geodetic),
    );
    let rest = lat_step + bulge;
    let degree = S::splat(RAD2DEG_HI);
    let degree_lo = S::splat(RAD2DEG_LO);
    let eighth = S::splat(45.0);
    let angle = climb.r + rest;
    let angle_lo = (climb.r - angle) + rest;
    let (sum, sum_lo) = two_sum(from.lat, climb.k * eighth);
    let part = angle * degree;
    let part_lo = angle_lo.fma(degree, angle.fma(degree_lo, angle.fmsub(degree, part)));
    let (sum, rest) = two_sum(sum, part);
    let lat = sum + (rest + (sum_lo + part_lo));

    // Longitude from that of the geodesic's start
    let change = lon_step - to.twist;
    let angle = to.lon_r + change;
    let angle_lo = (to.lon_r - angle) + change;
    let part = angle * degree;
    let part_lo = angle_lo.fma(degree, angle.fma(degree_lo, angle.fmsub(degree, part)));
    let (sum, sum_lo) = two_sum(l.geodesic.from.lon, to.lon_k * eighth);
    let (sum, rest) = two_sum(wrap180_fast_simd(sum), part);
    let lon_x = wrapped(sum, rest + (sum_lo + part_lo));

    // Length of the geodesic
    let a = S::splat(earth.inverse.a);
    let quarter = S::splat(2.0 * earth.inverse.octant[0]);
    let quarter_lo = S::splat(2.0 * earth.inverse.octant[1]);
    let more = (half * step * step).fma(w_1 * w, to.stretch);
    let more = step.fma(w, more);
    let s_g = q.fma(quarter, a.fma(r, a.fma(more, q * quarter_lo)));

    // Length of the loxodrome: the way along the meridian divided by the cosine of the bearing, or
    // the longitude times the mean radius of the parallels divided by the sine
    let turn = climb.r + lat_step;
    let lat_x = climb.k.fma(S::splat(FRAC_PI_4), turn);
    let wave = p_x.fmsub(
        polynomial(z_x, &earth.wave),
        p_r * polynomial(z_r, &earth.wave),
    );
    let rest = S::splat(earth.meridian).fma(lat_x, (climb.r - turn) + lat_step) - wave;
    let octant = S::splat(earth.inverse.octant[0]);
    let octant_lo = S::splat(earth.inverse.octant[1]);
    let (way_a, way_b) = (climb.k * octant, a * turn);
    let way = way_a + way_b;
    let rest = a.fma(rest, climb.k.fma(octant_lo, a.fmsub(turn, way_b)));
    let way_lo = ((way_a - way) + way_b) + rest;
    let meridian = way + way_lo;
    let meridian_lo = (way - meridian) + way_lo;
    let lon_all = lon + (lon_lo + lon_step);
    let lon_all_lo = (lon - lon_all) + (lon_lo + lon_step);
    let psi_all = psi + (psi_lo + psi_step);
    let psi_all_lo = (psi - psi_all) + (psi_lo + psi_step);
    let above = meridian * lon_all;
    let above_lo = meridian_lo.fma(lon_all, meridian.fmsub(lon_all, above));
    let above_lo = meridian.fma(lon_all_lo, above_lo);
    let below = psi_all * sin_r;
    let below_lo = psi_all_lo.fma(sin_r, psi_all.fmsub(sin_r, below));
    let level = psi_all.abs().cmp_lt(S::splat(LEVEL));
    let radius = a * mean_radius(psi_all, [from.s, from.c], [s_x, c_x], earth);
    let parallel = radius * lon_all;
    let parallel_lo = radius.fma(lon_all_lo, radius.fmsub(lon_all, parallel));
    let above = S::select(level, parallel, above);
    let above_lo = S::select(level, parallel_lo, above_lo);
    let below = S::select(level, sin_r, below);
    let below_lo = S::select(level, zero, below_lo);
    let steep = cos_r.abs().cmp_ge(sin_r.abs());
    let above = S::select(steep, meridian, above);
    let above_lo = S::select(steep, meridian_lo, above_lo);
    let below = S::select(steep, cos_r, below);
    let below_lo = S::select(steep, zero, below_lo);
    let inverse = one / below;
    let quotient = above * inverse;
    let rest = quotient.fnmadd(below, above) + above_lo;
    let s_r = quotient.fnmadd(below_lo, rest).fma(inverse, quotient);

    Crossing {
        lat: lat + zero,
        lon: lon_x,
        s_g: s_g + zero,
        s_r: s_r + zero,
        around: to.lon[0],
        turns,
        miss,
        step,
        rate: e_1,
        bend: e_2,
        cos: to.c,
        sine,
        good: S::mask_and(small, S::mask_and(straight, crossed)),
    }
}

/// `x + lo` degrees from -180 to 180, without 180 itself and with a positive zero.
#[inline(always)]
fn wrapped<S: SimdMixed>(x: S, lo: S) -> S {
    let full = S::splat(360.0);
    let half = S::splat(180.0);
    let turns = ((x + lo) * S::splat(1.0 / 360.0)).round_ties_even();
    let lon = turns.fnmadd(full, x) + lo;
    S::select(lon.cmp_ge(half), -half, lon) + S::splat(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ellipsoid::EllipsoidParams;
    use crate::geodesic::scalar::{GeodesicEllipsoid, geodesic_inverse_ellipsoid_scalar};
    use crate::geometry::lanes::testing::Random;
    use crate::simd::single::{MixedKernel, dispatch_mixed_single};

    /// Flattenings of the Earth's ellipsoids lie between these.
    const FLATTENINGS: [f64; 4] = [
        1.0 / 298.257_223_563,
        1.0 / 290.0,
        1.0 / 293.465,
        1.0 / 310.0,
    ];

    fn value(x: f64, c: &[f64]) -> f64 {
        c.iter().rev().fold(0.0, |sum, c| sum * x + c)
    }

    #[test]
    fn polynomials_describe_the_ellipsoid() {
        for f in FLATTENINGS {
            let a = 6_378_137.0;
            let earth = Earth::new(a, f).unwrap();
            let e2 = f * (2.0 - f);
            let ell =
                &GeodesicEllipsoid::from_ellipsoid_params(&EllipsoidParams::new(a, f).unwrap());
            for i in 1..200 {
                let beta = f64::from(i) / 200.0 * FRAC_PI_2;
                let (s, c) = beta.sin_cos();
                let z = s * s;
                let w = (1.0 - e2 * c * c).sqrt();
                let close = |x: f64, y: f64, error: f64| {
                    assert!(
                        (x - y).abs() < error,
                        "f = {f}, beta = {beta}: {x:e}, {y:e}"
                    );
                };
                close(value(z, &earth.longitude), e2 / (1.0 + w), 3e-16);
                close(value(z, &earth.length), w - 1.0, 3e-16);
                close(value(c * c, &earth.width) * c * c, w - 1.0, 3e-16);
                // tan(beta) = (1 - f) tan(phi)
                let (x, y) = ((1.0 - f) * c, s);
                let phi = y.atan2(x);
                close(s * c * value(z, &earth.geodetic), phi - beta, 5e-16);
                let sphere = (s / c).asinh();
                let e = e2.sqrt();
                let isometric = (y / x).asinh() - e * (e * y / x.hypot(y)).atanh();
                let error = 1e-15 * (1.0 + sphere);
                close(sphere - s * value(z, &earth.isometric), isometric, error);
                // The length of the meridian
                let lat = phi.to_degrees();
                let (_, _, meridian) = geodesic_inverse_ellipsoid_scalar(0.0, 0.0, lat, 0.0, ell);
                let sum = beta + (earth.meridian * beta - s * c * value(z, &earth.wave));
                close(sum, meridian / a, 1e-15);
            }
        }
    }

    #[test]
    fn only_ellipsoids_like_the_earth_have_constants() {
        assert!(Earth::new(6_378_137.0, WGS84_F).is_some());
        for (a, f) in [
            (6_378_137.0, 0.0),
            (6_378_137.0, -1e-3),
            (6_378_137.0, 0.01),
            (3_396_190.0, 1.0 / 298.0),
            (1.0, 1.0 / 298.0),
            (f64::NAN, 1.0 / 298.0),
            (6_378_137.0, f64::NAN),
        ] {
            assert!(Earth::new(a, f).is_none(), "a = {a}, f = {f}");
        }
    }

    const WGS84_F: f64 = crate::constants::WGS84_F;

    /// The crossing next to an arc of the geodesic: latitude, longitude, both lengths, and the step.
    struct Next([f64; 6], f32);

    impl MixedKernel for Next {
        type Output = [f64; 5];

        #[inline(always)]
        fn run<S: SimdMixed>(self) -> [f64; 5] {
            let earth = &Earth::WGS84;
            let l = Lines::<S>::new(&self.0.map(S::splat), earth);
            let sheet = Sheet {
                slope: l.sin_r / l.cos_r,
                about: S::splat(0.0),
            };
            let place = (S::splat(0.0), S::splat(f64::from(self.1)));
            let x = evaluate(&l, place, &sheet, STEP, earth);
            [x.lat, x.lon, x.s_g, x.s_r, x.step].map(|x| {
                let mut lanes = [0.0; 8];
                x.store_unaligned(&mut lanes);
                lanes[0]
            })
        }
    }

    /// The result depends on the place of the evaluation only in its last digits.
    #[test]
    fn one_evaluation_is_sufficient() {
        let random = &mut Random(5);
        let mut most = 0.0_f64;
        for _ in 0..if cfg!(miri) { 20 } else { 20_000 } {
            // The loxodrome starts at a point of the geodesic and crosses it at a large angle
            let lat = random.between(-70.0, 70.0);
            let lon = random.between(-180.0, 180.0);
            let azi = random.between(0.0, 360.0);
            let bearing = azi + random.between(30.0, 150.0);
            if bearing.to_radians().cos().abs() < 0.01 {
                continue;
            }
            let lines = [lat, lon, azi, lat, lon, bearing];
            let shift = (1e-5 * random.between(-1.0, 1.0)) as f32;
            let x = dispatch_mixed_single(Next(lines, shift));
            let step = x[4] + f64::from(shift);
            assert!(step.abs() < 1e-15, "{lines:?}, {shift:e}: {x:?}");
            most = most.max(x[2].abs()).max(x[3].abs());
            assert!((x[0] - lat).abs() < 1e-13, "{lines:?}, {shift:e}: {x:?}");
        }
        assert!(most < 1e-8, "{most:e} m");
    }

    /// `E`, its rate, half of its second derivative, the step, and 1 if the step counts, at the start of
    /// the geodesic.
    struct Start([f64; 6]);

    impl MixedKernel for Start {
        type Output = [f64; 5];

        #[inline(always)]
        fn run<S: SimdMixed>(self) -> [f64; 5] {
            let earth = &Earth::WGS84;
            let l = Lines::<S>::new(&self.0.map(S::splat), earth);
            let (zero, one) = (S::splat(0.0), S::splat(1.0));
            let sheet = Sheet {
                slope: l.sin_r / l.cos_r,
                about: zero,
            };
            let x = evaluate(&l, (zero, zero), &sheet, STEP, earth);
            let good = S::select(x.good, one, zero);
            [x.miss, x.rate, x.bend, x.step, good].map(|x| {
                let mut lanes = [0.0; 8];
                x.store_unaligned(&mut lanes);
                lanes[0]
            })
        }
    }

    /// Next to lines that almost touch, the quotient can be zero at a place without a crossing.
    #[test]
    fn a_small_step_without_a_crossing_does_not_count() {
        let random = &mut Random(6);
        for i in 0..if cfg!(miri) { 20 } else { 4000 } {
            let north = [-1.0, 1.0][i % 2];
            let lat = north * random.between(10.0, 70.0);
            let azi = random.between(20.0, 70.0);
            let bearing = azi + random.between(0.01, 0.5);
            let lines = [lat, 0.0, azi, lat, 0.0, bearing];
            let [_, rate, bend, ..] = dispatch_mixed_single(Start(lines));
            // The loxodrome moves to the east or west until `E` has the given value
            let moved = |miss: f64| {
                let lon = -(miss / bearing.to_radians().cos()).to_degrees();
                let lines = [lat, 0.0, azi, lat, lon, bearing];
                dispatch_mixed_single(Start(lines))
            };
            let [miss, rate, bend, step, good] = moved(rate * rate / bend);
            assert!(
                step.abs() < 1e-9 && rate * rate < 2.0 * miss * bend,
                "{lines:?}"
            );
            assert!(
                good == 0.0,
                "{lines:?}: {miss:e}, {rate:e}, {bend:e}, {step:e}"
            );
            // A crossing in the middle of a small step counts
            let [miss, rate, _, step, good] = moved(1e-6 * rate * rate / bend);
            assert!(good == 1.0, "{lines:?}: {miss:e}, {rate:e}, {step:e}");
            assert!((step * rate + miss).abs() < 1e-5 * miss.abs(), "{lines:?}");
        }
    }

    /// The smaller a step, the closer to a contact it may be.
    #[test]
    fn small_steps_count_next_to_a_contact() {
        let random = &mut Random(7);
        for i in 0..if cfg!(miri) { 20 } else { 4000 } {
            let north = [-1.0, 1.0][i % 2];
            let lat = north * random.between(20.0, 60.0);
            let azi = random.between(30.0, 60.0);
            let bearing = azi + random.between(2e-5, 5e-5);
            let start = |lon: f64| dispatch_mixed_single(Start([lat, 0.0, azi, lat, lon, bearing]));
            let [_, rate, bend, ..] = start(0.0);
            let moved = |part: f64| {
                let miss = part * rate * rate / bend;
                start(-(miss / bearing.to_radians().cos()).to_degrees())
            };
            // The quadratic term is this part of the linear one at the end of Newton's step
            let [.., step, good] = moved(5e-3);
            assert!(good == 1.0, "{lat}, {azi}, {bearing}: {step:e}");
            let [.., good] = moved(0.02);
            assert!(good == 0.0, "{lat}, {azi}, {bearing}: {step:e}");
        }
    }
}
