//! Whether two segments cross, in single precision.
//!
//! A segment of a geodesic and a segment of a loxodrome are given by their end points. On the Mercator
//! map the loxodrome is a straight line, and
//!
//! `E = m (lon - lon_r) - d (psi - psi_r)`
//!
//! is proportional to the distance from it. Here `lon_r`, `psi_r` belong to its first end, and `d` and `m`
//! are proportional to the longitude and to the isometric latitude from its first end to its second one.
//!
//! # First step
//!
//! [`decide`] computes `E` and its rate at both ends of the geodesic. `E` has a turning point only
//! where both lines make the same angle with the meridian. Therefore the rates at both ends and at the
//! node tell how often `E` turns in between:
//!
//! - It does not turn. Then the segment crosses the loxodrome exactly once if `E` has different signs at
//!   its ends, and otherwise never.
//! - It turns once and `E` has the same sign at both ends. If `|E|` grows from both ends inward, there is
//!   no crossing. Otherwise the smallest `|E|` in between decides.
//! - All other cases are left to the full solver.
//!
//! # Second step
//!
//! For the pairs that remain, [`look`] evaluates both lines once near the crossing, relative to the
//! first end of the geodesic so that short segments keep their digits. This shows whether the crossing
//! lies on the segment of the loxodrome, or whether the smallest `|E|` is above zero.
//!
//! # Errors
//!
//! Both steps answer only if the answer does not depend on their rounding errors and on the terms that
//! their series leave out. The longitude and the isometric latitude of a great circle are the real and
//! imaginary part of a sum of two logarithms, whose singular points are at least `cos(beta)` away. The
//! terms of order `j` in the arc `t` are therefore at most about `u^j / j` with `u = |t| / cos(beta)`.
//! All other pairs are left to the full solver, one in several thousand random ones. The crossings
//! themselves come from an evaluation in double precision ([`super::evaluation`]), for which the result
//! of the second step is the starting place.

use super::guess::{Rough, vectors};
use super::segment_pairs::Segments;
use crate::simd::math32::{angle_up, ln_ratio, sincos};
use crate::simd::single::SimdF32;

/// Rounding error of `E` for each unit of the coordinates that enter it.
const VALUE_ERROR: f32 = 4e-6;
/// Longest arc (rad) of a segment. Longer ones may end next to the antipode of their start.
const LONGEST: f32 = 2.6;
/// Largest step of [`look`], divided by the cosine of the latitude.
const STEP_MAX: f32 = 0.25;

vectors! {
    /// What the second step needs.
    Prospect[14] {
        /// Arc of the geodesic from its start to the place in question.
        arc,
        /// Longitude on the auxiliary sphere minus longitude from one end of the geodesic to the other.
        twist,
        /// Start of the geodesic: sine and cosine of the reduced latitude and of the azimuth.
        s1,
        c1,
        sin_g,
        cos_g,
        /// Isometric latitude and longitude of the geodesic's start and of the loxodrome's start from
        /// each other.
        psi_1,
        lon_r,
        /// `m` and `d`, and the coordinate difference along the loxodrome that is larger.
        m,
        d,
        extent,
        /// Size of the coordinates, which multiplies the rounding errors.
        size,
        /// The sign of `E` at the ends if they lie on the same side of the loxodrome, and otherwise 0.
        side,
        /// The sign of the rate of `E`.
        sense,
    }
}

/// Result of the first step. The pairs of both masks remain, and all others do not cross.
pub(super) struct Decision<F: SimdF32> {
    /// Pairs for the second step.
    pub(super) open: F::Mask,
    /// Pairs for the full solver.
    pub(super) left: F::Mask,
    pub(super) prospect: Prospect<F>,
}

/// Result of the second step, with the same meaning of the masks.
pub(super) struct Look<F: SimdF32> {
    /// Pairs with a crossing, for the evaluation in double precision.
    pub(super) open: F::Mask,
    pub(super) left: F::Mask,
    /// Arc of the geodesic up to the crossing, and its longitude from the loxodrome's start.
    pub(super) arc: F,
    pub(super) lon: F,
}

/// The end of a segment.
#[derive(Copy, Clone)]
struct End<F> {
    /// Sine and cosine of the reduced latitude.
    s: F,
    c: F,
    /// `(1 - e^2 sin(phi)^2)^(-1/2)`
    r: F,
}

impl<F: SimdF32> End<F> {
    #[inline(always)]
    fn new(lat: F, rough: &Rough) -> Self {
        let one = F::splat(1.0);
        let (s, c) = sincos(lat);
        let y = F::splat(rough.half_e2) * s * s;
        let r = y.fma(y.fma(F::splat(1.5), one), one);
        Self {
            s: F::splat(rough.f1) * s * r,
            c: c * r,
            r,
        }
    }

    /// The sine of the difference of the reduced latitudes from the difference `climb` of the latitudes.
    #[inline(always)]
    fn sine_to(&self, other: &Self, climb: F, rough: &Rough) -> F {
        F::splat(rough.f1) * self.r * other.r * sincos(climb).0
    }

    /// The difference of the isometric latitudes from the sine of the difference of the reduced ones.
    #[inline(always)]
    fn isometric_to(&self, other: &Self, sine: F, rough: &Rough) -> F {
        let sum = self.c + other.c;
        let cosine = self.c.fma(other.c, self.s * other.s);
        let rest = F::splat(rough.iso[0]) * sine * sum;
        rest.fnmadd(
            F::splat(1.0) / (F::splat(1.0) + cosine),
            ln_ratio(sine / sum),
        )
    }
}

/// `1 - cos(x)`, `sin(x)`, and the cosine of the double from sine and cosine of half the angle.
#[inline(always)]
fn doubled<F: SimdF32>(sin: F, cos: F) -> (F, F) {
    let two = F::splat(2.0);
    (two * sin * sin, two * sin * cos)
}

/// The first step.
#[inline(always)]
pub(super) fn decide<F: SimdF32>(x: &Segments<F>, rough: &Rough) -> Decision<F> {
    let (zero, half, one, two) = (F::splat(0.0), F::splat(0.5), F::splat(1.0), F::splat(2.0));
    let tiny = F::splat(1e-37);
    let g1 = End::new(x.lat_11, rough);
    let g2 = End::new(x.lat_12, rough);
    let r1 = End::new(x.lat_21, rough);
    let r2 = End::new(x.lat_22, rough);
    let climb = g1.sine_to(&g2, x.climb_1, rough);

    // The loxodrome on the Mercator map, and the ends of the geodesic from its start
    let m = r1.isometric_to(&r2, r1.sine_to(&r2, x.climb_2, rough), rough);
    let psi_1 = r1.isometric_to(&g1, r1.sine_to(&g1, x.climb_11, rough), rough);
    let psi_2 = r1.isometric_to(&g2, r1.sine_to(&g2, x.climb_12, rough), rough);
    let d = x.lon_2;
    let scale = one / (m.abs() + d.abs()).max(F::splat(1e-30));
    let (along_lon, along_psi) = (d, m);
    let (m, d) = (m * scale, d * scale);
    // With the same condition as in [`look`], also for bearings of 45 degrees
    let extent = F::select(d.abs().cmp_ge(m.abs()), along_lon, along_psi);

    // The triangle on the auxiliary sphere with the longitude difference of the ellipsoid: sine and
    // cosine of the azimuths, times the sine of the arc, are (east, north_1) and (.., north_2)
    let (sin_half, cos_half) = sincos(half * x.lon_1);
    let (versine, sine) = doubled(sin_half, cos_half);
    let cosine = one - versine;
    let east = g2.c * sine;
    let (across_1, across_2) = (g1.s * g2.c, g2.s * g1.c);
    let north_1 = across_1.fma(versine, climb);
    let north_2 = across_2.fnmadd(versine, climb);
    let sin_arc = east.fma(east, north_1 * north_1).max(tiny).sqrt();
    let cos_arc = g1.s.fma(g2.s, g1.c * g2.c * cosine);
    let arc = angle_up(sin_arc, cos_arc);
    let inclination = g1.c * east * (one / sin_arc);

    // The longitude on the auxiliary sphere is larger by `twist`. First with its value on the equator,
    // and then with the mean of sin(beta)^2 along the segment
    let twist = inclination * F::splat(rough.iso[0]) * arc;
    let east = (g2.c * cosine).fma(twist, east);
    let north_1 = (across_1 * sine).fma(twist, north_1);
    let north_2 = (across_2 * sine).fnmadd(twist, north_2);
    let longer = inclination * twist;
    let arc = arc + longer;
    let inverse = one / cos_arc.fma(longer, sin_arc).max(tiny);
    let inclination = g1.c * east * inverse;
    let (slope_1, slope_2) = (g1.c * north_1 * inverse, g2.c * north_2 * inverse);
    let chi = inclination.fnmadd(inclination, one);
    let change = g2.s.fmsub(slope_2, g1.s * slope_1) / arc.max(F::splat(1e-3));
    let mean = half * (chi - change);
    let ends = half * g1.s.fma(g1.s, g2.s * g2.s);
    let mean = F::select(arc.cmp_gt(F::splat(0.06)), mean, ends);
    let [t_0, t_1, t_2] = rough.twists;
    let series = mean.fma(mean.fma(F::splat(t_2), F::splat(t_1)), F::splat(t_0));
    let twist = inclination * arc * series;
    let turn = half * twist;
    let turn_sq = half * turn * turn;
    let sin_more = cos_half.fma(turn, sin_half.fnmadd(turn_sq, sin_half));
    let cos_more = sin_half.fnmadd(turn, cos_half.fnmadd(turn_sq, cos_half));
    let (versine, sine) = doubled(sin_more, cos_more);
    let east = g2.c * sine;
    let north_1 = across_1.fma(versine, climb);
    let north_2 = across_2.fnmadd(versine, climb);
    let sin_arc = east.fma(east, north_1 * north_1).max(tiny).sqrt();
    let inverse = one / sin_arc;
    let inclination = g1.c * east * inverse;

    // `E` at both ends of the geodesic, and its rate there for the whole length of the segment
    let lon_1 = -x.between;
    let lon_2 = x.lon_1 - x.between;
    let e_1 = m.fmsub(lon_1, d * psi_1);
    let e_2 = m.fmsub(lon_2, d * psi_2);
    let (inv_1, inv_2) = (one / g1.c, one / g2.c);
    let half_e2 = F::splat(rough.half_e2);
    let w_1 = (half_e2 * g1.c).fnmadd(g1.c, one) * arc;
    let w_2 = (half_e2 * g2.c).fnmadd(g2.c, one) * arc;
    let lon_rate = inclination * inv_1 * inv_1 * w_1;
    let psi_rate = north_1 * inverse * inv_1 * w_1;
    let rate_1 = m.fmsub(lon_rate, d * psi_rate);
    let lon_rate = inclination * inv_2 * inv_2 * w_2;
    let psi_rate = north_2 * inverse * inv_2 * w_2;
    let rate_2 = m.fmsub(lon_rate, d * psi_rate);
    // Close to a pole the rounding of the latitudes weighs more
    let least = one / r1.c.min(r2.c);
    let weight = F::splat(0.15).fma(inv_1.max(inv_2).max(least), one);
    let lon_size = x.lon_1.abs() + x.between.abs();
    let psi_size = psi_1.abs() + psi_2.abs();
    let size = m.abs().fma(lon_size, d.abs() * psi_size);
    let error = F::splat(VALUE_ERROR) * weight * size;

    // Turning arcs inside the segment: one between ends whose rates have different signs, or one on
    // each side of the node
    let c0 = inclination
        .fnmadd(inclination, one)
        .max(F::splat(1e-30))
        .sqrt();
    let rate_node = m.fmsub(inclination, d * c0.copysign(climb));
    let node = (g1.s * g2.s).cmp_lt(F::splat(1e-6));
    let sign = rate_1.sign();
    let once = rate_2.flip(sign).cmp_lt(zero);
    let twice = F::and(node, rate_node.flip(sign).cmp_lt(zero));
    let twice = F::and(twice, F::not(once));
    let sign = e_1.sign();
    let (size_1, other) = (e_1.abs(), e_2.flip(sign));
    let on_1 = size_1.cmp_le(error);
    let opposite = F::or(other.cmp_le(error), on_1);
    let (inward, outward) = (rate_1.flip(sign), rate_2.flip(sign));
    let valley = F::and(F::not(opposite), F::and(once, inward.cmp_lt(zero)));

    // The place in question: the crossing from both ends, each of which counts as two merged samples, or
    // the lowest point of the valley from both rates
    let (sq_1, sq_2) = (e_1 * e_1, e_2 * e_2);
    let above = sq_1.fnmadd(e_2 + rate_2, e_1 * sq_2);
    let below = sq_2.fmsub(two.fmsub(e_1, rate_1), sq_1 * two.fma(e_2, rate_2));
    let part = F::select(valley, inward / (inward - outward), above / below);
    let part = part.min(one).max(zero);

    let on_both = F::and(on_1, e_2.abs().cmp_le(error));
    let short = arc.cmp_le(F::splat(LONGEST));
    let special = F::or(F::or(twice, on_both), F::not(short));
    let left = F::or(F::and(opposite, once), special);
    let open = F::or(F::and(opposite, F::not(F::or(once, twice))), valley);
    let open = F::and(open, F::and(short, F::not(on_both)));
    Decision {
        open,
        left,
        prospect: Prospect {
            arc: part * arc,
            twist,
            s1: g1.s,
            c1: g1.c,
            sin_g: east * inverse,
            cos_g: north_1 * inverse,
            psi_1,
            lon_r: x.between,
            m,
            d,
            extent,
            size: (lon_size + psi_1.abs() + psi_2.abs()) * weight,
            side: F::select(valley, one.copysign(e_1), zero),
            sense: one.copysign(e_2 - e_1),
        },
    }
}

/// The second step.
#[inline(always)]
pub(super) fn look<F: SimdF32>(q: &Prospect<F>, rough: &Rough) -> Look<F> {
    let (zero, half, one, two) = (F::splat(0.0), F::splat(0.5), F::splat(1.0), F::splat(2.0));

    // The geodesic at this place, as differences from its start
    let (sin_half, cos_half) = sincos(half * q.arc);
    let sine = two * sin_half * cos_half;
    let versine = two * sin_half * sin_half;
    let cosine = one - versine;
    let inclination = q.c1 * q.sin_g;
    let north = q.c1 * q.cos_g;
    let change = north.fmsub(sine, q.s1 * versine);
    let s = q.s1 + change;
    let along = q.c1.fmsub(cosine, q.s1 * q.cos_g * sine);
    let across = q.sin_g * sine;
    let cos_sq = along.fma(along, across * across);
    let c = cos_sq.max(F::splat(1e-14)).sqrt();
    let inv_c = one / c;
    let per_cos_sq = inv_c * inv_c;
    let g = north.fmsub(cosine, q.s1 * sine);
    let squares = half * q.s1.fma(q.s1, s * s);
    let [t_0, t_1, _] = rough.twists;
    let series = squares.fma(F::splat(t_1), F::splat(t_0));
    let lon = angle_up(across.abs(), along).copysign(across);
    let lon = (inclination * q.arc).fnmadd(series, lon) - q.lon_r;
    let ratio = change / q.c1.fma(q.c1 + c, -(q.s1 * change));
    let squares = s.fma(s + q.s1, q.s1 * q.s1);
    let flat = F::splat(rough.iso[1]).fma(squares, F::splat(rough.iso[0]));
    let psi = q.psi_1 + change.fnmadd(flat, ln_ratio(ratio));

    // `E` and its Taylor coefficients in the arc, as in `guess::solve`
    let e = q.m.fmsub(lon, q.d * psi);
    let w = F::splat(rough.half_e2).fnmadd(cos_sq, one);
    let n_0 = q.m.fmsub(inclination, q.d * g);
    let n_1 = q.d * s;
    let n_2 = half * q.d * g;
    let n_3 = F::splat(-1.0 / 6.0) * n_1;
    let d_1 = F::splat(-2.0) * s * g;
    let d_2 = s.fmsub(s, g * g);
    let d_3 = F::splat(-2.0 / 3.0) * d_1;
    let g_0 = n_0 * per_cos_sq;
    let g_1 = d_1.fnmadd(g_0, n_1) * per_cos_sq;
    let g_2 = d_1.fnmadd(g_1, d_2.fnmadd(g_0, n_2)) * per_cos_sq;
    let g_3 = d_2.fnmadd(g_1, d_3.fnmadd(g_0, n_3));
    let g_3 = d_1.fnmadd(g_2, g_3) * per_cos_sq;
    let miss = -e;
    let scaled = w * miss;
    let f_1 = w * g_0;
    let f_2 = half * g_1 * scaled;
    let f_3 = F::splat(1.0 / 3.0) * g_2 * (scaled * miss);
    let f_4 = F::splat(0.25) * g_3 * (scaled * miss) * miss;
    let a_1 = f_1;
    let a_2 = f_1.fma(a_1, f_2);
    let a_3 = f_1.fma(a_2, f_2.fma(a_1, f_3));
    let a_4 = f_1.fma(a_3, f_2.fma(a_2, f_3.fma(a_1, f_4)));
    let step = miss * a_3 / a_4;
    let settled = (step - miss * a_2 / a_3).abs();
    let noise = F::splat(1.5e-7).fma(inv_c, F::splat(1e-6)) * q.size;
    let steepness = one / f_1.abs().max(F::splat(1e-20));
    // The last two approximations may agree by chance, but the terms of higher order have a bound
    let size = step.abs() * inv_c;
    let bend = size * inv_c * steepness;
    let error = noise.fma(steepness, settled);
    let error = (step.abs() * bend).fma(bend * bend, error);

    // The place on the loxodrome, from the coordinate that changes more along it
    let by_lon = q.d.abs().cmp_ge(q.m.abs());
    let l_0 = F::select(by_lon, inclination, g) * per_cos_sq;
    let l_1 = d_1.fnmadd(l_0, F::select(by_lon, zero, -s)) * per_cos_sq;
    let l_2 = F::select(by_lon, zero, F::splat(-0.5) * g);
    let l_2 = d_1.fnmadd(l_1, d_2.fnmadd(l_0, l_2)) * per_cos_sq;
    let last = F::splat(1.0 / 3.0) * l_2 * step;
    let rate = step.fma(half.fma(l_1, last), l_0);
    let at = (w * step).fma(rate, F::select(by_lon, lon, psi));
    // It has to be within half the extent of the middle, apart from the terms that the series leaves out
    let off = half.fnmadd(q.extent, at).abs();
    let size_sq = size * size;
    let rest = (F::splat(0.4) * size_sq).fma(size_sq, (last * step * step).abs());
    let room = F::splat(4.0).fma(noise, rest);
    let room = half.fma(q.extent.abs(), (F::splat(1.5) * inv_c).fma(error, room));
    let away = off.cmp_gt(room);
    // A large step, or one that has not settled, says little
    let small = size.cmp_le(F::splat(STEP_MAX));
    let clear = F::and(small, settled.cmp_le(F::splat(0.02) * step.abs()));

    // The lowest value of a valley. Twice the correction of the parabola is sufficient if the curvature
    // changes by less than its half on the way, which holds next to the bottom
    let valley = F::not(q.side.cmp_eq(zero));
    let side = q.side.sign();
    let curvature = g_1.flip(side);
    let bottom = (two * w * (half * curvature)).max(F::splat(1e-20));
    let lowest = e.flip(side).fmsub(one, f_1 * f_1 / bottom);
    let dry = F::and(lowest.cmp_gt(F::splat(4.0) * noise), curvature.cmp_gt(zero));
    let bent = cos_sq * g_1.abs();
    let round = g_0
        .abs()
        .cmp_le(F::splat(0.2) * c * g_1.abs() * bent.min(one));
    let dry = F::and(dry, round);

    let line = F::not(valley);
    let along = at * (q.d / F::select(by_lon, one, q.m));
    Look {
        open: F::and(line, F::and(F::not(away), clear)),
        left: F::or(F::and(valley, F::not(dry)), F::and(line, F::not(clear))),
        arc: q.arc + step,
        lon: F::select(by_lon, at, along),
    }
}
