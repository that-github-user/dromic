//! Where a segment of a geodesic and a segment of a loxodrome may meet, in single precision.
//!
//! Both segments are given by their end points. On the Mercator map the loxodrome is a straight line, and
//!
//! `E = m (lon - lon_r) - d (psi - psi_r)`
//!
//! is proportional to the distance from it. Here `lon_r`, `psi_r` belong to its first end, and `d` and `m`
//! are proportional to the longitude and to the isometric latitude from its first end to its second one.
//!
//! [`guess`] computes `E` and its rate at both ends of the geodesic, and from them a place on the
//! geodesic for the evaluation in double precision: the crossing if `E` has different signs at the ends,
//! and the place with the smallest `|E|` if this place lies between them. One evaluation of both lines
//! near this place improves it.
//!
//! None of these numbers has to be exact, because [`super::mixed_segments`] checks everything in double
//! precision. The only exception is [`Guess::side`], the sign of `E` at both ends. Its margin is the one
//! of [`super::segment_filter`] for the distance from a loxodrome.

use super::guess::Rough;
use super::segment_filter::{Latitudes, isometric};
use super::segment_pairs::Segments;
use crate::simd::math32::{angle_up, ln_ratio, sincos};
use crate::simd::single::SimdF32;

/// Longest arc (rad) of a segment. Longer ones may end next to the antipode of their start.
const LONGEST: f32 = 2.6;
/// Largest step to the place with the smallest `|E|`, divided by the cosine of the latitude.
const STEP_MAX: f32 = 0.25;

/// Result of [`guess`].
pub(super) struct Guess<F: SimdF32> {
    /// Pairs for the full solver.
    pub(super) left: F::Mask,
    /// Arc of the geodesic up to the place in question, and its longitude from the loxodrome's start.
    pub(super) arc: F,
    pub(super) lon: F,
    /// Longitude on the auxiliary sphere minus longitude from one end of the geodesic to the other.
    pub(super) twist: F,
    /// The sign of `E` at the ends if they certainly lie on the same side of the loxodrome, and
    /// otherwise 0.
    pub(super) side: F,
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
    /// From sine and cosine of the latitude.
    #[inline(always)]
    fn new((s, c): (F, F), rough: &Rough) -> Self {
        let one = F::splat(1.0);
        let y = F::splat(rough.half_e2) * s * s;
        let r = y.fma(y.fma(F::splat(1.5), one), one);
        Self {
            s: F::splat(rough.f1) * s * r,
            c: c * r,
            r,
        }
    }
}

/// `1 - cos(x)` and `sin(x)` from sine and cosine of half the angle.
#[inline(always)]
fn doubled<F: SimdF32>(sin: F, cos: F) -> (F, F) {
    let two = F::splat(2.0);
    (two * sin * sin, two * sin * cos)
}

/// What the second evaluation needs.
struct Near<F> {
    /// Start of the geodesic: sine and cosine of the reduced latitude and of the azimuth.
    s1: F,
    c1: F,
    sin_g: F,
    cos_g: F,
    /// Isometric latitude and longitude of the geodesic's start and of the loxodrome's start from each
    /// other.
    psi_1: F,
    lon_r: F,
    m: F,
    d: F,
}

/// The place of the pairs of segments that are not apart.
#[inline(always)]
pub(super) fn guess<F: SimdF32>(x: &Segments<F>, rough: &Rough) -> Guess<F> {
    let (zero, half, one, two) = (F::splat(0.0), F::splat(0.5), F::splat(1.0), F::splat(2.0));
    let tiny = F::splat(1e-37);
    let lat = Latitudes::new(x);
    let [p1, p2, q1, q2] = lat.ends;
    let (g1, g2) = (End::new(p1, rough), End::new(p2, rough));
    let climb = F::splat(rough.f1) * g1.r * g2.r * lat.along_1.0;

    // The loxodrome on the Mercator map, and both ends of the geodesic from its start
    let (along_psi, tanh_2) = isometric(q1, q2, lat.along_2, rough);
    let (psi_1, tanh) = isometric(q1, p1, lat.between, rough);
    let (psi, tanh_1) = isometric(p1, p2, lat.along_1, rough);
    let (lon_1, psi_2) = (-x.between, psi_1 + psi);
    let lon_2 = lon_1 + x.lon_1;
    let e_1 = lon_1.fmsub(along_psi, psi_1 * x.lon_2);
    let e_2 = lon_2.fmsub(along_psi, psi_2 * x.lon_2);
    let along = x.lon_2.abs() + along_psi.abs();
    let size = x.lon_1.abs() + psi.abs() + along + lon_1.abs() + psi_1.abs();
    let error = lat.map_error(size, tanh.max(tanh_1).max(tanh_2)) * along;
    let scale = one / along.max(F::splat(1e-30));
    let (m, d) = (along_psi * scale, x.lon_2 * scale);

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

    // The rates of `E` at both ends for the whole length of the segment
    let half_e2 = F::splat(rough.half_e2);
    let (inv_1, inv_2) = (one / g1.c, one / g2.c);
    let w_1 = (half_e2 * g1.c).fnmadd(g1.c, one) * arc;
    let w_2 = (half_e2 * g2.c).fnmadd(g2.c, one) * arc;
    let lon_rate = inclination * inv_1 * inv_1 * w_1;
    let psi_rate = north_1 * inverse * inv_1 * w_1;
    let rate_1 = m.fmsub(lon_rate, d * psi_rate);
    let lon_rate = inclination * inv_2 * inv_2 * w_2;
    let psi_rate = north_2 * inverse * inv_2 * w_2;
    let rate_2 = m.fmsub(lon_rate, d * psi_rate);

    // The crossing from both ends, each of which counts as two merged samples, or the lowest point of
    // `|E|` from both rates
    let sign = e_1.sign();
    let beyond_1 = e_1.abs().cmp_gt(error);
    let beyond_2 = e_2.flip(sign).cmp_gt(error);
    let same = F::and(beyond_1, beyond_2);
    let (inward, outward) = (rate_1.flip(sign), rate_2.flip(sign));
    let valley = F::and(inward.cmp_lt(zero), outward.cmp_gt(zero));
    let (e_1, e_2) = (e_1 * scale, e_2 * scale);
    let (sq_1, sq_2) = (e_1 * e_1, e_2 * e_2);
    let above = sq_1.fnmadd(e_2 + rate_2, e_1 * sq_2);
    let below = sq_2.fmsub(two.fmsub(e_1, rate_1), sq_1 * two.fma(e_2, rate_2));
    let lowest = F::select(valley, inward / (inward - outward), zero);
    let part = F::select(same, lowest, above / below);
    let part = part.min(one).max(zero);

    let near = Near {
        s1: g1.s,
        c1: g1.c,
        sin_g: east * inverse,
        cos_g: north_1 * inverse,
        psi_1,
        lon_r: x.between,
        m,
        d,
    };
    let (arc_x, lon) = near.improved(part * arc, same, rough);
    let on_both = F::not(F::or(beyond_1, e_2.abs().cmp_gt(error * scale)));
    Guess {
        left: F::or(on_both, F::not(arc.cmp_le(F::splat(LONGEST)))),
        arc: arc_x,
        lon,
        twist,
        side: F::select(same, one.copysign(e_1), zero),
    }
}

impl<F: SimdF32> Near<F> {
    /// The crossing next to an arc, or the place with the smallest `|E|` where `lowest` is true, and the
    /// longitude there from the loxodrome's start.
    #[inline(always)]
    fn improved(&self, arc: F, lowest: F::Mask, rough: &Rough) -> (F, F) {
        let (half, one, two) = (F::splat(0.5), F::splat(1.0), F::splat(2.0));

        // The geodesic at this place, as differences from its start
        let (sin_half, cos_half) = sincos(half * arc);
        let sine = two * sin_half * cos_half;
        let versine = two * sin_half * sin_half;
        let cosine = one - versine;
        let inclination = self.c1 * self.sin_g;
        let north = self.c1 * self.cos_g;
        let change = north.fmsub(sine, self.s1 * versine);
        let s = self.s1 + change;
        let along = self.c1.fmsub(cosine, self.s1 * self.cos_g * sine);
        let across = self.sin_g * sine;
        let cos_sq = along.fma(along, across * across);
        let c = cos_sq.max(F::splat(1e-14)).sqrt();
        let inv_c = one / c;
        let per_cos_sq = inv_c * inv_c;
        let g = north.fmsub(cosine, self.s1 * sine);
        let squares = half * self.s1.fma(self.s1, s * s);
        let [t_0, t_1, _] = rough.twists;
        let series = squares.fma(F::splat(t_1), F::splat(t_0));
        let lon = angle_up(across.abs(), along).copysign(across);
        let lon = (inclination * arc).fnmadd(series, lon) - self.lon_r;
        let ratio = change / self.c1.fma(self.c1 + c, -(self.s1 * change));
        let squares = s.fma(s + self.s1, self.s1 * self.s1);
        let flat = F::splat(rough.iso[1]).fma(squares, F::splat(rough.iso[0]));
        let psi = self.psi_1 + change.fnmadd(flat, ln_ratio(ratio));

        // `E` and its Taylor coefficients in the arc, as in `guess::solve`
        let e = self.m.fmsub(lon, self.d * psi);
        let w = F::splat(rough.half_e2).fnmadd(cos_sq, one);
        let n_0 = self.m.fmsub(inclination, self.d * g);
        let n_1 = self.d * s;
        let n_2 = half * self.d * g;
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
        let crossing = miss * a_3 / a_4;
        // A zero of the rate g_0 + g_1 t + g_2 t^2
        let most = F::splat(STEP_MAX) * c;
        let turning = -g_0 * g_1 / g_1.fmsub(g_1, g_0 * g_2);
        let turning = turning.min(most).max(-most);
        let step = F::select(lowest, turning, crossing);
        (arc + step, (w * step).fma(inclination * per_cos_sq, lon))
    }
}
