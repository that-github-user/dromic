//! The geodesic and the loxodrome through the ends of two segments, in double precision.
//!
//! The geodesic between two points follows from the longitude difference `omega` on the auxiliary
//! sphere, which exceeds the longitude difference on the ellipsoid by a small amount `G`. Single
//! precision gives `G` with an error of about `1e-9` rad ([`super::segment_guess`]). One evaluation in
//! double precision and the known derivative of the longitude difference with respect to `omega` remove
//! this error, because its square is below the rounding errors.

use core::f64::consts::FRAC_PI_4;

use super::evaluation::{
    Earth, Geodesic, LEVEL, Lines, arc_integrals, longitude, mean_radius, polynomial, weighted,
};
use crate::geodesic::inverse_samples::{Point, difference};
use crate::simd::math::{
    DEG2RAD_HI, LN2_HI, LN2_LO, arc_octant_sum, ln_ratio_tail, sin_deg_lean_sum,
    sincos_deg_lean_sum,
};
use crate::simd::single::SimdMixed;

/// Two segments.
pub(super) struct SegmentLines<S> {
    /// Both lines through the first ends of the segments.
    pub(super) lines: Lines<S>,
    /// Lengths of the segments.
    pub(super) len_g: S,
    pub(super) len_r: S,
    /// Correction (rad) of the azimuth that the first estimate of `G` leads to.
    pub(super) turned: S,
    /// `cos(alpha_r) sin(alpha_0) - sin(alpha_r) cos(beta) cos(alpha)` at both ends of the geodesic, which
    /// has the sign of the rate of the distance from the loxodrome, and its value where the geodesic meets
    /// the equator. The last one repeats the first one if it does not.
    pub(super) rates: [S; 3],
}

/// `sin(beta_b - beta_a)` with a small relative error.
#[inline(always)]
fn sine_between<S: SimdMixed>(a: &Point<S>, b: &Point<S>, earth: &Earth) -> S {
    let limit = S::splat(45.0);
    let (climb, climb_lo) = difference(a.lat, b.lat);
    let sine = sin_deg_lean_sum(climb.min(limit).max(-limit), climb_lo);
    S::select(
        climb.abs().cmp_le(limit),
        a.sine_of_reduced(b, sine, &earth.inverse),
        b.s * a.c - b.c * a.s,
    )
}

/// The difference of the isometric latitudes with a small relative error, from `sin(beta_b - beta_a)`.
///
/// On the sphere it is `ln((sum + |sine|) / (sum - |sine|))` with the sum of both cosines, which keeps
/// the digits of close latitudes. The difference in the denominator loses them if one latitude is next
/// to a pole. With `exp(|psi|) = (1 + |s|) / c` for each latitude no digits are lost there.
#[inline(always)]
fn isometric_between<S: SimdMixed>(a: &Point<S>, b: &Point<S>, sine: S, earth: &Earth) -> S {
    let (one, size) = (S::splat(1.0), sine.abs());
    let sum = a.c + b.c;
    let (s_a, s_b) = (a.s.abs(), b.s.abs());
    let (x, y) = (s_b.fma(a.c, a.c), s_a.fma(b.c, b.c));
    let opposite = (a.s * b.s).cmp_lt(S::splat(0.0));
    let above = S::select(opposite, (one + s_a) * (one + s_b), x.max(y));
    let below = S::select(opposite, a.c * b.c, x.min(y));
    let (n, _) = (above / below).ln_pos_split();
    let scaled = below * n.pow2i();
    let close = n.cmp_eq(S::splat(0.0));
    let v = S::select(close, size, above - scaled) / S::select(close, sum, above + scaled);
    let v_sq = v * v;
    let rest = (v * v_sq).fma(ln_ratio_tail(v_sq), n * S::splat(LN2_LO));
    let ln = n.fma(S::splat(LN2_HI), v + v + rest);

    // P(s_b) - P(s_a) for the odd polynomial P of the ellipsoidal part: s_b - s_a times symmetric
    // polynomials h_k = (s_b^(2 k + 1) - s_a^(2 k + 1)) / (s_b - s_a)
    let cosine = a.c.fma(b.c, a.s * b.s);
    let change = sine * sum * (one / (one + cosine));
    let (x, y) = (a.s, b.s);
    let (xx, yy, xy) = (x * x, y * y, x * y);
    let h_1 = xx + xy + yy;
    let h_2 = xx.fma(xx, yy * yy) + xy * h_1;
    let h_3 = h_2.fma(xx, yy * yy * y * (x + y));
    let h_4 = h_3.fma(xx, yy * yy * yy * y * (x + y));
    let c = &earth.isometric;
    let sum = h_1.fma(S::splat(c[1]), S::splat(c[0]));
    let sum = h_2.fma(S::splat(c[2]), sum);
    let sum = h_3.fma(S::splat(c[3]), sum);
    let sum = h_4.fma(S::splat(c[4]), sum);
    ln.copysign(sine) - change * sum
}

/// Length of the meridian minus `(1 + meridian) beta`, divided by the equatorial radius.
#[inline(always)]
fn wave<S: SimdMixed>(p: &Point<S>, earth: &Earth) -> S {
    p.s * p.c * polynomial(p.s * p.s, &earth.wave)
}

impl<S: SimdMixed> SegmentLines<S> {
    /// From the ends `lat, lon` of the geodesic and of the loxodrome and from an estimate of `G`.
    #[inline(always)]
    pub(super) fn through(ends: &[S; 8], twist: S, earth: &Earth) -> Self {
        let (zero, half, one, two) = (S::splat(0.0), S::splat(0.5), S::splat(1.0), S::splat(2.0));
        let [
            lat_g1,
            lon_g1,
            lat_g2,
            lon_g2,
            lat_r1,
            lon_r1,
            lat_r2,
            lon_r2,
        ] = *ends;
        let g1 = Point::new(lat_g1, lon_g1, &earth.inverse);
        let g2 = Point::new(lat_g2, lon_g2, &earth.inverse);
        let r1 = Point::new(lat_r1, lon_r1, &earth.inverse);
        let r2 = Point::new(lat_r2, lon_r2, &earth.inverse);
        let radian = S::splat(DEG2RAD_HI);

        // Sine and cosine of half of omega = lambda + G
        let [lon, lon_lo] = longitude(&g1, &g2);
        let side = one.copysign(lon);
        let h = half * lon.abs();
        let h_lo = half * (lon_lo * side);
        let back = h.cmp_gt(S::splat(45.0));
        let x = S::select(back, S::splat(90.0) - h, h);
        let (a, b) = sincos_deg_lean_sum(x, S::select(back, -h_lo, h_lo));
        let sin = S::select(back, b, a) * side;
        let cos = S::select(back, a, b);
        let e = half * twist;
        let e_sq = e * e;
        let sin_e = e_sq.fma(e_sq.fma(S::splat(1.0 / 120.0), S::splat(-1.0 / 6.0)), one);
        let sin_e = e * sin_e;
        let versine_e = e_sq * e_sq.fnmadd(S::splat(1.0 / 24.0), half);
        let sin_half = sin + cos.fmsub(sin_e, sin * versine_e);
        let cos_half = cos - sin.fma(sin_e, cos * versine_e);
        let versine = two * sin_half * sin_half;
        let sine = two * sin_half * cos_half;

        // The triangle on the auxiliary sphere
        let climb = sine_between(&g1, &g2, earth);
        let east = g2.c * sine;
        let north_1 = (g1.s * g2.c).fma(versine, climb);
        let north_2 = (g2.s * g1.c).fnmadd(versine, climb);
        let sin_arc = east.fma(east, north_1 * north_1).sqrt();
        let inverse = one / sin_arc;
        let both = g1.c * g2.c;
        let cos_arc = both.fnmadd(versine, g1.s.fma(g2.s, both));
        let (k, r) = arc_octant_sum([sin_arc, zero], [cos_arc, zero], one);
        let arc = k.fma(S::splat(FRAC_PI_4), r);
        let (sin_g, cos_g) = (east * inverse, north_1 * inverse);
        let s0 = g1.c * sin_g;
        let slope_1 = g1.c * cos_g;
        let slope_2 = g2.c * (north_2 * inverse);
        let (z_1, z_2) = (g1.s * g1.s, g2.s * g2.s);
        let chi = g1.s.fma(g1.s, slope_1 * slope_1);
        let j = arc_integrals(chi, arc, [g1.s * slope_1, z_1], [g2.s * slope_2, z_2]);
        let excess = s0 * weighted(&earth.longitude, arc, &j) - twist;
        let stretch = weighted(&earth.length, arc, &j);

        // d lambda / d omega = m_12 / (a sin(sigma)) with the reduced length m_12
        let series = &earth.inverse;
        let w = earth.w(g1.c * g1.c) + earth.w(g2.c * g2.c);
        let ep2 = S::splat(series.ep2);
        let reduced = ep2.fma(S::splat(0.375) * j[2], S::splat(-0.5) * j[1]);
        let reduced = ep2 * (ep2 * reduced).fma(one, j[0]);
        let sum = g2.s.fma(slope_1, g1.s * slope_2);
        let first = half * S::splat(series.e2) * sum * sum * (one / w);
        let second = S::splat(series.f1) * slope_1 * slope_2 * reduced * inverse;
        let per_chi = one / chi.max(S::splat(1e-30));
        let rate = half * w + (first - second) * per_chi;
        let change = excess * (one / rate);
        let turn = slope_2 * inverse * change;
        let sin_t = turn.fma((half * sin_g).fnmadd(turn, cos_g), sin_g);
        let cos_t = turn.fnmadd((half * cos_g).fma(turn, sin_g), cos_g);
        let a = S::splat(series.a);
        let octant = S::splat(series.octant[0]);
        let len_g = k.fma(octant, a * (r + s0.fma(excess, stretch)));

        // The loxodrome
        let [lon, lon_lo] = longitude(&r1, &r2);
        let lon = lon * radian + lon_lo * radian;
        let climb = sine_between(&r1, &r2, earth);
        let psi = isometric_between(&r1, &r2, climb, earth);
        let inverse = one / lon.fma(lon, psi * psi).sqrt();
        let (sin_r, cos_r) = (lon * inverse, psi * inverse);
        let cosine = r1.c.fma(r2.c, r1.s * r2.s);
        let (k, r) = arc_octant_sum([climb.abs(), zero], [cosine, zero], one);
        let lat = k.fma(S::splat(FRAC_PI_4), r).copysign(climb);
        let way = lat * S::splat(1.0 + earth.meridian) - (wave(&r2, earth) - wave(&r1, earth));
        let way = way.abs();
        let least = S::splat(1e-30);
        let level = psi.abs().cmp_lt(S::splat(LEVEL));
        let radius = S::select(
            level,
            mean_radius(psi, [r1.s, r1.c], [r2.s, r2.c], earth),
            way * (one / psi.abs().max(least)),
        );
        let steep = cos_r.abs().cmp_ge(sin_r.abs());
        let along = way * (one / cos_r.abs().max(least));
        let across = radius * lon.abs() * (one / sin_r.abs().max(least));
        let east = cos_r * s0;
        let rate_1 = sin_r.fnmadd(slope_1, east);
        let rate_2 = sin_r.fnmadd(slope_2, east);
        let steepest = chi.sqrt().copysign(g2.s);
        let crossed = (g1.s * g2.s).cmp_le(zero);
        let rates = [
            rate_1,
            rate_2,
            S::select(crossed, sin_r.fnmadd(steepest, east), rate_1),
        ];
        Self {
            lines: Lines {
                geodesic: Geodesic::new(g1, sin_t, cos_t),
                from_r: r1,
                sin_r,
                cos_r,
                lon: longitude(&g1, &r1),
            },
            len_g,
            len_r: a * S::select(steep, along, across),
            turned: turn.abs(),
            rates,
        }
    }
}
