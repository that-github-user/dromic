//! Crossings of two loxodromes in closed form, without iteration.
//!
//! The longitude `lambda` and the isometric latitude `psi` are the coordinates of the Mercator plane, in
//! which loxodromes are straight lines. Let `Lambda` and `Psi` be the differences of these coordinates
//! between two given points, and let the loxodromes through them have the azimuths `alpha_1` and
//! `alpha_2`. In this plane the ways from the given points to the crossing have the lengths
//!
//! ```text
//! t_1 = (Lambda cos(alpha_2) - Psi sin(alpha_2)) / sin(alpha_1 - alpha_2),
//! t_2 = (Lambda cos(alpha_1) - Psi sin(alpha_1)) / sin(alpha_1 - alpha_2).
//! ```
//!
//! No equation is left. The rest leads back from the plane to the ellipsoid:
//!
//! - **Latitude.** On the way from the latitude `phi` the isometric latitude changes by
//!   `x = t cos(alpha)`. For `x >= 0` the conformal latitude `chi` changes by
//!
//!   ```text
//!   2 arctan(c E / (u E + u + v)),   E = exp(x) - 1,   c = cos(phi),   u = c exp(psi),   v = c exp(-psi).
//!   ```
//!
//!   For `x < 0` the numbers `u` and `v` change places, and `E` belongs to `|x|`. All terms are positive,
//!   so that nothing cancels.
//! - **Lengths.** Two finite sums of sines of multiples of `2 chi` give the geodetic latitude and the
//!   length of the meridian. For WGS84 six terms are enough. The length along the loxodrome is that of the
//!   meridian divided by `cos(alpha)`.
//! - **Nearest crossing.** `Lambda` may contain any number of revolutions, and each number belongs to one
//!   crossing. As a function of the length of the meridian, `|s_1| + |s_2|` is convex, and it is smallest
//!   at the given point of that loxodrome whose azimuth has the smaller `|cos(alpha)|`. Therefore only the
//!   two crossings next to this point are compared.
//!
//! The formulas hold for all azimuths. For a parallel, `cos(alpha) = 0` is replaced by a tiny number.
//!
//! If the angle between the loxodromes is small, rounding errors move the crossing along both of them. The
//! longer way then follows from the shorter one, so that both ways lead to the same point.

use core::f64::consts::{FRAC_PI_2, TAU};

use crate::constants::{C_CHI_MU_EXACT, RAD2DEG, WGS84_A, WGS84_F, compute_rq, eval_horner_n};
use crate::geodesic::inverse_samples::{difference, first};
use crate::geometry::geodesic_lines::{MANY_TURNS, azimuth, quadrant, wrap};
use crate::geometry::lanes::{Lanes, attempt};
use crate::geometry::rhumb_geodesic::C_PHI_CHI_8;
use crate::math::{ang_diff, canon_zero, f_asinh, f_rint, f_tan, rem360_ieee};
use crate::simd::math::{
    ArcRatio, asinh_fast, exp_pair, sin_deg_lean, sincos_deg_lean, sincos_deg_lean_sum,
};
use crate::simd::{SimdF64, SimdKernel, dispatch_single};

/// Number of terms of the series, for WGS84 and for all other ellipsoids.
pub(crate) const FEW: usize = 6;
pub(crate) const ORDER: usize = 8;
/// Loxodromes with a smaller sine of the angle between them do not cross.
const PARALLEL: f64 = 1e-12;
/// Takes the place of `cos(alpha) = 0`.
const ZONAL: f64 = 1e-25;
/// At this distance in the Mercator plane from any point the pole is reached.
const BEYOND: f64 = 80.0;
/// Latitudes with a smaller cosine are rounded to those of the poles.
const POLE: f64 = 1.24e-16;
/// The longer way follows from the shorter one if the sine of the angle is smaller than this.
const SHALLOW: f64 = 0.125;
/// Tolerance in meters at the ends of a segment.
const TOLERANCE: f64 = 1e-6;
/// Two sums `|s1| + |s2|` count as equal up to this difference in meters, or relative to the sum.
const SAME: f64 = 1e-7;
const RELATIVELY_SAME: f64 = 1e-13;
/// Segments shorter than this in the Mercator plane have no accurate square.
const TINY: f64 = 1e-140;
/// Largest number of crossings of two segments, touching ends included.
const MOST: usize = 5;

/// Conformal to rectifying latitude, `mu - chi = sum_k C_k(n) sin(2 k chi)`, to order `n^8`. The first
/// six orders are those of [`crate::constants::C_MU_CHI_EXACT`].
const C_MU_CHI_8: [&[(i64, i64)]; ORDER] = [
    &[
        (1, 2),
        (-2, 3),
        (5, 16),
        (41, 180),
        (-127, 288),
        (7_891, 37_800),
        (72_161, 387_072),
        (-18_975_107, 50_803_200),
    ],
    &[
        (13, 48),
        (-3, 5),
        (557, 1_440),
        (281, 630),
        (-1_983_433, 1_935_360),
        (13_769, 28_800),
        (148_003_883, 174_182_400),
    ],
    &[
        (61, 240),
        (-103, 140),
        (15_061, 26_880),
        (167_603, 181_440),
        (-67_102_379, 29_030_400),
        (79_682_431, 79_833_600),
    ],
    &[
        (49_561, 161_280),
        (-179, 168),
        (6_601_661, 7_257_600),
        (97_445, 49_896),
        (-40_176_129_013, 7_664_025_600),
    ],
    &[
        (34_729, 80_640),
        (-3_418_889, 1_995_840),
        (14_644_087, 9_123_840),
        (2_605_413_599, 622_702_080),
    ],
    &[
        (212_378_941, 319_334_400),
        (-30_705_481, 10_378_368),
        (175_214_326_799, 58_118_860_800),
    ],
    &[
        (1_522_256_789, 1_383_782_400),
        (-16_759_934_899, 3_113_510_400),
    ],
    &[(1_424_729_850_961, 743_921_418_240)],
];

/// The quotients of a table.
const fn quotients(table: &[&[(i64, i64)]; ORDER]) -> [[f64; ORDER]; ORDER] {
    let mut out = [[0.0; ORDER]; ORDER];
    let mut k = 0;
    while k < ORDER {
        let mut j = 0;
        while j < table[k].len() {
            out[k][j] = table[k][j].0 as f64 / table[k][j].1 as f64;
            j += 1;
        }
        k += 1;
    }
    out
}

const TO_GEODETIC: [[f64; ORDER]; ORDER] = quotients(&C_PHI_CHI_8);
const TO_RECTIFYING: [[f64; ORDER]; ORDER] = quotients(&C_MU_CHI_8);

/// `n^k (c_(k, 0) + c_(k, 1) n + ...)` for `k = 1, 2, ...`.
const fn coefficients(table: &[[f64; ORDER]; ORDER], n: f64) -> [f64; ORDER] {
    let mut out = [0.0; ORDER];
    let (mut k, mut power) = (0, n);
    while k < ORDER {
        let (mut sum, mut j) = (0.0, ORDER - k);
        while j > 0 {
            j -= 1;
            sum = sum * n + table[k][j];
        }
        out[k] = sum * power;
        power *= n;
        k += 1;
    }
    out
}

/// An ellipsoid of revolution with a flattening up to 1/100, described by series.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Spheroid {
    /// The meridian between two rectifying latitudes `mu` has the length `radius (mu_2 - mu_1)`
    radius: f64,
    /// A quarter of the meridian as the sum of two numbers
    quarter: [f64; 2],
    /// `e artanh(e s) = s (c_0 + c_1 s^2 + ...)`
    shift: [f64; ORDER + 1],
    /// `phi = chi + sum_k phi_k sin(2 k chi)` and `mu = chi + sum_k mu_k sin(2 k chi)`
    phi: [f64; ORDER],
    mu: [f64; ORDER],
    /// The third flattening
    n: f64,
}

impl Spheroid {
    pub(crate) const WGS84: Self = {
        let mut body = Self::new(WGS84_A, WGS84_F);
        body.radius = 6_367_449.145_823_415;
        body.quarter = [10_001_965.729_312_724, -6.907_771_304_097_5e-10];
        body
    };

    pub(crate) const fn new(a: f64, f: f64) -> Self {
        let n = f / (2.0 - f);
        let e2 = f * (2.0 - f);
        let mut shift = [0.0; ORDER + 1];
        let (mut m, mut power) = (0, e2);
        while m <= ORDER {
            shift[m] = power / (2 * m + 1) as f64;
            power *= e2;
            m += 1;
        }
        let radius = compute_rq(a, n);
        Self {
            radius,
            quarter: [radius * FRAC_PI_2, 0.0],
            shift,
            phi: coefficients(&TO_GEODETIC, n),
            mu: coefficients(&TO_RECTIFYING, n),
            n,
        }
    }
}

/// A given point.
#[derive(Copy, Clone)]
struct Place<S> {
    /// Coordinates in degrees
    lat: S,
    lon: S,
    /// Sine and cosine of the geodetic latitude
    s: S,
    c: S,
    /// `e artanh(e s)`
    shift: S,
}

impl<S: SimdF64> Place<S> {
    /// Latitudes beyond the poles make the results invalid.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn new<const N: usize>(lat: S, lon: S, body: &Spheroid) -> Self {
        let size = lat.abs();
        let high = size.cmp_gt(S::splat(45.0));
        let (s, c) = sincos_deg_lean(S::select(high, S::splat(90.0).sub(size), size));
        let y = S::select(high, c, s).copysign(lat);
        let z = y.mul(y);
        let mut sum = S::splat(body.shift[N]);
        let mut m = N;
        while m > 0 {
            m -= 1;
            sum = sum.fma(z, S::splat(body.shift[m]));
        }
        Self {
            lat,
            lon,
            s: y,
            c: S::select(high, s, c),
            shift: y.mul(sum),
        }
    }

    /// The isometric latitude of another point minus that of this one.
    #[inline(always)]
    fn rise(&self, q: &Self) -> S {
        let one = S::splat(1.0);
        // sin(phi_2) - sin(phi_1). Small differences of the latitudes enter without cancellation
        let limit = S::splat(45.0);
        let angle = q.lat.sub(self.lat);
        let small = sin_deg_lean(angle.max(limit.neg()).min(limit));
        let sine = S::select(
            angle.abs().cmp_le(limit),
            small,
            self.c.fmsub(q.s, self.s.mul(q.c)),
        );
        let cosine = self.c.fma(q.c, self.s.mul(q.s));
        let ahead = cosine.cmp_gt(S::splat(0.0));
        let top = S::select(ahead, sine.mul(self.c.add(q.c)), q.s.sub(self.s));
        let bottom = S::select(ahead, one.add(cosine), one);
        let sphere = asinh_fast(top.div(bottom.mul(self.c.mul(q.c))));
        sphere.sub(q.shift.sub(self.shift))
    }
}

/// What the ways from a given point to other parallels have in common.
#[derive(Copy, Clone)]
struct Base<S> {
    c: S,
    /// `c exp(psi)`, `c exp(-psi)`, and their sum
    up: S,
    down: S,
    sum: S,
    /// `8 c^2`
    square: S,
}

impl<S: SimdF64> Base<S> {
    /// For two points, with one division.
    #[inline(always)]
    fn both(p: &Place<S>, q: &Place<S>) -> [Self; 2] {
        let one = S::splat(1.0);
        let (more1, more2) = (one.add(p.s.abs()), one.add(q.s.abs()));
        let inv = one.div(more1.mul(more2));
        [
            Self::new(p, more1, inv.mul(more2)),
            Self::new(q, more2, inv.mul(more1)),
        ]
    }

    /// From `1 + |s|` and its reciprocal.
    #[inline(always)]
    fn new(p: &Place<S>, more: S, inv: S) -> Self {
        let one = S::splat(1.0);
        let side = one.copysign(p.s);
        let shift = p.shift.mul(side);
        // cosh and sinh
        let w = shift.mul(shift);
        let even = w.fma(S::splat(1.0 / 720.0), S::splat(1.0 / 24.0));
        let even = w.fma(w.fma(even, S::splat(0.5)), one);
        let odd = w.fma(S::splat(1.0 / 5040.0), S::splat(1.0 / 120.0));
        let odd = shift.mul(w.fma(w.fma(odd, S::splat(1.0 / 6.0)), one));
        let square = p.c.mul(p.c);
        let big = more.mul(even.sub(odd));
        let small = square.mul(inv).mul(even.add(odd));
        let north = side.cmp_gt(S::splat(0.0));
        let half = p.s.abs().fnmadd(odd, even);
        Self {
            c: p.c,
            up: S::select(north, big, small),
            down: S::select(north, small, big),
            sum: half.add(half),
            square: S::splat(8.0).mul(square),
        }
    }
}

/// The way from a given point to another parallel, before the division.
#[derive(Copy, Clone)]
struct Way<S: SimdF64> {
    /// Half the change of the conformal latitude, without its sign
    half: ArcRatio<S>,
    /// `u E^2 + v` times `u + v`, with the notation of the module and `E = exp(|x|)`
    bottom: S,
    /// Sine of the change times `bottom / 2`
    sine: S,
    /// The cosines of the sum and of the difference of both conformal latitudes times `bottom / 2`
    sum: S,
    difference: S,
    /// The cosine of the new conformal latitude times `bottom`
    cosine: S,
}

/// The change of the latitudes along the way, without its sign.
#[derive(Copy, Clone)]
struct Change<S> {
    /// The conformal latitude changes by `k pi / 2 + r`
    k: S,
    r: S,
    /// What the geodetic and the rectifying latitude change more than that
    phi: S,
    mu: S,
    /// Cosine of the new conformal latitude
    cosine: S,
}

impl<S: SimdF64> Way<S> {
    /// For the difference `x + lo` of the isometric latitudes.
    #[inline(always)]
    fn new(p: &Base<S>, x: S, lo: S) -> Self {
        let north = x.cmp_gt(S::splat(0.0));
        let size = x.abs();
        let far = size.cmp_gt(S::splat(BEYOND));
        let lo = S::select(far, S::splat(0.0), S::select(north, lo, lo.neg()));
        let (e, less) = exp_pair(S::select(far, S::splat(BEYOND), size), lo);
        let (u, v) = (
            S::select(north, p.up, p.down),
            S::select(north, p.down, p.up),
        );
        let top = p.c.mul(less);
        let below = u.fma(less, p.sum);
        let ue = u.mul(e);
        // Products of the sines and of the cosines of both latitudes
        let sines = u.sub(v).mul(ue.fmsub(e, v));
        let sines = sines.add(sines);
        let cosines = p.square.mul(e);
        let twice = p.c.mul(e).mul(p.sum);
        Self {
            half: ArcRatio::new(top, p.c.fmsub(less, top), below),
            bottom: ue.fma(e, v).mul(p.sum),
            sine: top.mul(below),
            sum: cosines.sub(sines),
            difference: cosines.add(sines),
            cosine: twice.add(twice),
        }
    }

    /// The product of the two denominators.
    #[inline(always)]
    fn denominator(&self) -> S {
        self.half.den.mul(self.bottom)
    }

    /// From the reciprocal of [`Self::denominator`].
    #[inline(always)]
    fn change<const N: usize>(&self, body: &Spheroid, inv: S) -> Change<S> {
        let two = S::splat(2.0);
        let (k, r) = self.half.angle(inv.mul(self.bottom));
        let inv = inv.mul(self.half.den);
        // Twice the cosines
        let (x, y) = (self.sum.mul(inv), self.difference.mul(inv));
        // 2 cos(k (chi_1 + chi_2)) sin(k (chi_2 - chi_1)) / sin(chi_2 - chi_1)
        let mut terms = [x; N];
        let (mut c0, mut c1) = (two, x);
        let (mut s0, mut s1) = (S::splat(0.0), S::splat(1.0));
        let mut i = 1;
        while i < N {
            (c0, c1) = (c1, x.fmsub(c1, c0));
            (s0, s1) = (s1, y.fmsub(s1, s0));
            terms[i] = c1.mul(s1);
            i += 1;
        }
        i = N - 1;
        let mut phi = terms[i].mul(S::splat(body.phi[i]));
        let mut mu = terms[i].mul(S::splat(body.mu[i]));
        while i > 0 {
            i -= 1;
            phi = terms[i].fma(S::splat(body.phi[i]), phi);
            mu = terms[i].fma(S::splat(body.mu[i]), mu);
        }
        let sine = two.mul(self.sine).mul(inv);
        Change {
            k,
            r: r.add(r),
            phi: sine.mul(phi),
            mu: sine.mul(mu),
            cosine: self.cosine.mul(inv),
        }
    }
}

impl<S: SimdF64> Change<S> {
    /// The change of the geodetic latitude in degrees.
    #[inline(always)]
    fn degrees(&self) -> S {
        let rest = self.r.add(self.phi).mul(S::splat(RAD2DEG));
        self.k.fma(S::splat(90.0), rest)
    }

    /// The length of the loxodrome in meters, from the cosine of its azimuth and from the reciprocal.
    #[inline(always)]
    fn meters(&self, body: &Spheroid, cosine: S, inv: S) -> S {
        let radius = S::splat(body.radius);
        let rest = self.k.fma(S::splat(body.quarter[1]), radius.mul(self.mu));
        let rest = radius.fma(self.r, rest);
        let meridian = self.k.fma(S::splat(body.quarter[0]), rest);
        let s = meridian.mul(inv);
        s.fnmadd(cosine, meridian).fma(inv, s)
    }
}

/// Two loxodromes through given points.
#[derive(Copy, Clone)]
struct Lines<S> {
    p: Place<S>,
    q: Place<S>,
    bases: [Base<S>; 2],
    /// Sine and cosine of the azimuths
    a: [S; 2],
    b: [S; 2],
    /// Sine and cosine of the first azimuth minus the second one
    turn: [S; 2],
    /// The cosines of both azimuths without zeros
    slopes: [S; 2],
    /// The reciprocals of `slopes` and of the sine in `turn`
    inv: [S; 3],
    /// Difference of the longitudes in degrees as the sum of two numbers, at most half a revolution
    lon: [S; 2],
    /// Difference of the isometric latitudes
    psi: S,
}

/// One crossing of two loxodromes.
#[derive(Copy, Clone)]
struct Crossing<S> {
    /// Latitude and longitude in degrees, and the lengths from the given points in meters
    result: [S; 4],
    /// The lengths in the Mercator plane
    ways: [S; 2],
}

impl<S: SimdF64> Crossing<S> {
    #[inline(always)]
    fn select(mask: S::Mask, x: Self, y: Self) -> Self {
        let mut out = x;
        let mut i = 0;
        while i < 4 {
            out.result[i] = S::select(mask, x.result[i], y.result[i]);
            i += 1;
        }
        out.ways = [
            S::select(mask, x.ways[0], y.ways[0]),
            S::select(mask, x.ways[1], y.ways[1]),
        ];
        out
    }

    /// `|s1| + |s2|`.
    #[inline(always)]
    fn cost(&self) -> S {
        self.result[2].abs().add(self.result[3].abs())
    }
}

/// `lambda c - psi s` for `lambda = hi + lo`, with little rounding error.
#[inline(always)]
fn across<S: SimdF64>([hi, lo]: [S; 2], psi: S, [s, c]: [S; 2]) -> S {
    let w = psi.mul(s);
    let rest = lo.fmsub(c, psi.fmsub(s, w));
    hi.fmsub(c, w).add(rest)
}

/// `t c` as the sum of two numbers for the quotient `t` of `n` and the number with the reciprocal `inv`.
#[inline(always)]
fn part<S: SimdF64>(t: S, rest: S, c: S) -> [S; 2] {
    let x = t.mul(c);
    [x, rest.fma(c, t.fmsub(c, x))]
}

impl<S: SimdF64> Lines<S> {
    #[inline(always)]
    fn new(p: Place<S>, q: Place<S>, a: [S; 2], b: [S; 2], turn: [S; 2]) -> Self {
        let zero = S::splat(0.0);
        let zonal = S::splat(ZONAL);
        let slope1 = S::select(a[1].cmp_eq(zero), zonal, a[1]);
        let slope2 = S::select(b[1].cmp_eq(zero), zonal, b[1]);
        let both = slope1.mul(slope2);
        let inv = S::splat(1.0).div(both.mul(turn[0]));
        let part = inv.mul(turn[0]);
        Self {
            bases: Base::both(&p, &q),
            a,
            b,
            turn,
            slopes: [slope1, slope2],
            inv: [part.mul(slope2), part.mul(slope1), inv.mul(both)],
            lon: longitude(p.lon, q.lon),
            psi: p.rise(&q),
            p,
            q,
        }
    }

    /// From the azimuths in degrees.
    #[inline(always)]
    fn from_azimuths<const N: usize>(
        [lat1, lon1, azi1, lat2, lon2, azi2]: &[S; 6],
        body: &Spheroid,
    ) -> Self {
        let p = Place::new::<N>(*lat1, *lon1, body);
        let q = Place::new::<N>(*lat2, *lon2, body);
        let [a, b, turn] = directions(*azi1, *azi2);
        Self::new(p, q, a, b, turn)
    }

    /// The crossing for `k` more revolutions of the second point.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn crossing<const N: usize>(&self, body: &Spheroid, k: S) -> Crossing<S> {
        let zero = S::splat(0.0);
        let Self {
            p, q, a, b, psi, ..
        } = self;
        let [sine, cosine] = self.turn;
        let [slope1, slope2] = self.slopes;
        let [inv1, inv2, inv] = self.inv;

        // Difference of the longitudes in radians
        let (degrees, rest) = difference(self.lon[0].neg(), k.mul(S::splat(360.0)));
        let lambda = radians(degrees, rest.add(self.lon[1]));
        // Both ways in the Mercator plane
        let (n1, n2) = (across(lambda, *psi, *b), across(lambda, *psi, *a));
        let (t1, t2) = (n1.mul(inv), n2.mul(inv));
        let rest1 = t1.fnmadd(sine, n1).mul(inv);
        let rest2 = t2.fnmadd(sine, n2).mul(inv);
        // For a small angle the longer one follows from the shorter one
        let shallow = sine.abs().cmp_lt(S::splat(SHALLOW));
        let first = n1.abs().cmp_le(n2.abs());
        let (new1, new2) = (S::mask_andnot(shallow, first), S::mask_and(shallow, first));
        let far1 = lambda[0].fma(a[0], psi.mul(a[1]));
        let far2 = lambda[0].fma(b[0], psi.mul(b[1]));
        let (far1, far2) = (t2.fma(cosine, far1), t1.fmsub(cosine, far2));
        let (t1, rest1) = (S::select(new1, far1, t1), S::select(new1, zero, rest1));
        let (t2, rest2) = (S::select(new2, far2, t2), S::select(new2, zero, rest2));

        // The same on the ellipsoid
        let [x1, lo1] = part(t1, rest1, slope1);
        let [x2, lo2] = part(t2, rest2, slope2);
        let one = Way::new(&self.bases[0], x1, lo1);
        let two = Way::new(&self.bases[1], x2, lo2);
        let (d1, d2) = (one.denominator(), two.denominator());
        let both = S::splat(1.0).div(d1.mul(d2));
        let one = one.change::<N>(body, both.mul(d2));
        let two = two.change::<N>(body, both.mul(d1));
        let s1 = one.meters(body, slope1.abs(), inv1.abs()).copysign(t1);
        let s2 = two.meters(body, slope2.abs(), inv2.abs()).copysign(t2);

        // The place follows from the nearer point
        let near = x1.abs().cmp_le(x2.abs());
        let change = S::select(near, one.degrees(), two.degrees());
        let change = change.copysign(S::select(near, x1, x2));
        // The latitude of a parallel stays as it is
        let zonal = S::select(near, a[1], b[1]).cmp_eq(zero);
        let change = S::select(zonal, zero, change);
        let lat = S::select(near, p.lat, q.lat).add(change);
        let small = S::select(near, one.cosine, two.cosine);
        let (o1, o2) = (t1.mul(a[0]), t2.mul(b[0]));
        let near = o1.abs().cmp_le(o2.abs());
        let change = S::select(near, o1, o2).mul(S::splat(RAD2DEG));
        let lon = wrap(S::select(near, p.lon, q.lon).add(change));
        // A pole has every longitude. That of a meridian is the most natural one
        let end = S::splat(90.0);
        let pole = S::mask_or(small.cmp_le(S::splat(POLE)), lat.abs().cmp_ge(end));
        let any = S::select(b[0].cmp_eq(zero), wrap(q.lon), zero);
        let any = S::select(a[0].cmp_eq(zero), wrap(p.lon), any);
        Crossing {
            result: [
                S::select(pole, end.copysign(lat), lat).add(zero),
                S::select(pole, any, lon),
                s1.add(zero),
                s2.add(zero),
            ],
            ways: [t1, t2],
        }
    }

    /// The nearest crossing, and the lanes in which it is certain.
    #[inline(always)]
    fn nearest<const N: usize>(&self, body: &Spheroid) -> ([S; 4], S::Mask) {
        let [slope1, slope2] = self.slopes;
        let (size1, size2) = (slope1.abs(), slope2.abs());
        // The loxodrome closer to a parallel. Without rounding, `start` is the number of revolutions for
        // which the crossing is its given point
        let first = size1.cmp_le(size2);
        let (sine, inv) = (
            S::select(first, self.b[0], self.a[0]),
            S::select(first, self.inv[1], self.inv[0]),
        );
        let start = self.psi.mul(sine).mul(inv).mul(S::splat(RAD2DEG));
        let start = start.sub(self.lon[0]).mul(S::splat(1.0 / 360.0));
        let k = start.round_ties_even();
        let mut best = self.crossing::<N>(body, k);

        // Change of the isometric latitude from one crossing to the next one
        let period = S::splat(TAU).mul(slope1.mul(slope2)).mul(self.inv[2]).abs();
        let (way, size, c) = (
            S::select(first, best.ways[0], best.ways[1]),
            size1.min(size2),
            S::select(first, self.p.c, self.q.c),
        );
        // The other crossing next to this point is certainly farther away if its distance from the
        // parallel of the point is large enough. At a distance y from this parallel in the Mercator plane
        // the loxodrome has at least the length 0.85 radius c y / (1 + y) / |cos(alpha)|
        let one = S::splat(1.0);
        let y = period.sub(way.mul(size).abs());
        let least = S::splat(0.85 * body.radius).mul(c).mul(y);
        let mut sure = best.cost().mul(size).mul(one.add(y)).cmp_lt(least);
        if !S::all_true(sure) {
            let other = self.crossing::<N>(body, k.add(one.copysign(start.sub(k))));
            let (cost, less) = (best.cost(), other.cost());
            let same = S::splat(SAME).add(S::splat(RELATIVELY_SAME).mul(cost.add(less)));
            let nearer = S::mask_andnot(less.cmp_lt(cost), sure);
            best = Crossing::select(nearer, other, best);
            sure = S::mask_or(sure, less.sub(cost).abs().cmp_gt(same));
        }
        // For equal cosines all crossings between the parallels of both points have the same sum
        let equal = size1.sub(size2).abs().cmp_le(S::splat(PARALLEL).mul(size1));
        let many = S::mask_and(equal, self.psi.abs().cmp_ge(S::splat(0.999).mul(period)));
        (best.result, S::mask_andnot(sure, many))
    }
}

/// The difference of two longitudes in degrees without whole revolutions, as the sum of two numbers.
#[inline(always)]
fn longitude<S: SimdF64>(from: S, to: S) -> [S; 2] {
    let (d, lo) = difference(from, to);
    let turns = d.mul(S::splat(1.0 / 360.0)).round_ties_even();
    difference(lo.neg(), turns.fnmadd(S::splat(360.0), d)).into()
}

/// `x + lo` degrees in radians as the sum of two numbers.
#[inline(always)]
fn radians<S: SimdF64>(x: S, lo: S) -> [S; 2] {
    let (hi, rest) = (
        S::splat(crate::constants::DEG2RAD),
        S::splat(2.948_652_270_870_168_7e-19),
    );
    let r = x.mul(hi);
    [r, x.fma(rest, lo.fma(hi, x.fmsub(hi, r)))]
}

/// Latitude, longitude, and both lengths of the nearest crossing of two loxodromes, each given by a point
/// and an azimuth in degrees.
#[derive(Copy, Clone)]
pub(crate) struct Nearest<'a, const N: usize>(pub(crate) &'a Spheroid);

impl<const N: usize> Lanes<6, 4> for Nearest<'_, N> {
    #[inline(always)]
    fn run<S: SimdF64>(&self, x: &[S; 6]) -> ([S; 4], S::Mask) {
        let lines = Lines::from_azimuths::<N>(x, self.0);
        let (result, sure) = lines.nearest::<N>(self.0);
        let [lat1, lon1, azi1, lat2, lon2, azi2] = *x;
        let size = lon1.abs().max(lon2.abs()).max(azi1.abs().max(azi2.abs()));
        let end = S::splat(90.0);
        let good = S::mask_and(
            S::mask_and(lat1.abs().cmp_lt(end), lat2.abs().cmp_lt(end)),
            S::mask_and(
                lines.turn[0].abs().cmp_gt(S::splat(PARALLEL)),
                size.cmp_le(S::splat(MANY_TURNS)),
            ),
        );
        (result, S::mask_and(good, sure))
    }

    #[cold]
    #[inline(never)]
    fn rest(&self, x: [f64; 6]) -> [f64; 4] {
        let [lat1, lon1, azi1, lat2, lon2, azi2] = x;
        let valid = lat1.abs() <= 90.0
            && lat2.abs() <= 90.0
            && [lon1, azi1, lon2, azi2].iter().all(|x| x.is_finite());
        if !valid {
            return [f64::NAN; 4];
        }
        let small = |x: f64| {
            if x.abs() > MANY_TURNS {
                rem360_ieee(x)
            } else {
                x
            }
        };
        let x = [
            lat1,
            small(lon1),
            small(azi1),
            lat2,
            small(lon2),
            small(azi2),
        ];
        if let Some(y) = attempt(*self, x) {
            return y;
        }
        nearest_of_all::<N>(self.0, x)
    }
}

/// The first crossing of two segments, each given by two points: latitude, longitude, and the lengths from
/// the first points.
#[derive(Copy, Clone)]
pub(crate) struct Segments<'a, const N: usize>(pub(crate) &'a Spheroid);

impl<const N: usize> Lanes<8, 4> for Segments<'_, N> {
    #[inline(always)]
    fn run<S: SimdF64>(&self, x: &[S; 8]) -> ([S; 4], S::Mask) {
        let body = self.0;
        let nothing = [S::splat(f64::NAN); 4];
        let [lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4] = *x;
        // Along a loxodrome the latitude changes in one direction only
        let (low1, high1) = (lat1.min(lat2), lat1.max(lat2));
        let (low2, high2) = (lat3.min(lat4), lat3.max(lat4));
        let margin = S::splat(1e-10);
        let apart = S::mask_or(
            low1.sub(high2).cmp_gt(margin),
            low2.sub(high1).cmp_gt(margin),
        );
        if S::all_true(apart) {
            return (nothing, apart);
        }

        let p1 = Place::new::<N>(lat1, lon1, body);
        let p2 = Place::new::<N>(lat2, lon2, body);
        let p3 = Place::new::<N>(lat3, lon3, body);
        let p4 = Place::new::<N>(lat4, lon4, body);
        let (one, zero) = (S::splat(1.0), S::splat(0.0));
        // The segments and the way between their first points in the Mercator plane
        let (east1, north1) = (shorter(lon1, lon2), p1.rise(&p2));
        let (east2, north2) = (shorter(lon3, lon4), p3.rise(&p4));
        let size1 = east1.fma(east1, north1.mul(north1)).sqrt();
        let size2 = east2.fma(east2, north2.mul(north2)).sqrt();
        let (inv1, inv2) = (one.div(size1), one.div(size2));
        let a = [east1.mul(inv1), north1.mul(inv1)];
        let b = [east2.mul(inv2), north2.mul(inv2)];
        let turn = angle(a, b);
        let [d, lo] = longitude(lon1, lon3);
        let psi = p1.rise(&p3);

        // Two numbers of revolutions are possible
        let inv = one.div(turn[0]);
        let other = one.copysign(d).neg();
        let ends = [
            size1,
            size2,
            S::splat(2e-13).div(p1.c.min(p2.c)),
            S::splat(2e-13).div(p3.c.min(p4.c)),
        ];
        let first = Touch::new(radians(d, lo)[0], psi, a, b, inv, ends);
        let lambda = radians(other.fma(S::splat(360.0), d), lo)[0];
        let second = Touch::new(lambda, psi, a, b, inv, ends);

        let end = S::splat(90.0);
        let high = high1.max(high2).max(low1.neg().max(low2.neg()));
        let far = lon1.abs().max(lon2.abs()).max(lon3.abs().max(lon4.abs()));
        let valid = S::mask_and(
            S::mask_and(high.cmp_lt(end), far.cmp_le(S::splat(MANY_TURNS))),
            size1.min(size2).cmp_gt(S::splat(TINY)),
        );
        // Two half revolutions can touch each other after a third number of revolutions
        let small = east1.abs().add(east2.abs()).cmp_le(S::splat(0.999 * TAU));
        let good = S::mask_and(
            S::mask_and(valid, small),
            S::mask_and(first.clear, second.clear),
        );
        let parallel = turn[0].abs().cmp_le(S::splat(PARALLEL));
        let none = S::mask_or(apart, S::mask_and(valid, parallel));
        let good = S::mask_or(none, good);
        let hit = S::mask_andnot(S::mask_or(first.hit, second.hit), none);
        if !S::any_true(S::mask_and(hit, good)) {
            return (nothing, good);
        }
        let use_other = S::mask_and(
            second.hit,
            S::mask_or(S::mask_not(first.hit), second.way.cmp_lt(first.way)),
        );
        let lines = Lines::new(p1, p3, a, b, turn);
        let mut out = lines
            .crossing::<N>(body, S::select(use_other, other, zero))
            .result;
        let mut i = 0;
        while i < 4 {
            out[i] = S::select(hit, out[i], nothing[i]);
            i += 1;
        }
        (out, good)
    }

    #[cold]
    #[inline(never)]
    fn rest(&self, x: [f64; 8]) -> [f64; 4] {
        let hits = all_crossings::<N>(self.0, x);
        if hits.count == 0 {
            [f64::NAN; 4]
        } else {
            hits.list[0]
        }
    }
}

/// Sine and cosine of the first azimuth minus the second one.
#[inline(always)]
fn angle<S: SimdF64>(a: [S; 2], b: [S; 2]) -> [S; 2] {
    let w = a[1].mul(b[0]);
    let rest = a[1].fmsub(b[0], w);
    [
        a[0].fmsub(b[1], w).sub(rest),
        a[1].fma(b[1], a[0].mul(b[0])),
    ]
}

/// The difference of the longitudes in radians along a segment, at most half a revolution.
#[inline(always)]
fn shorter<S: SimdF64>(from: S, to: S) -> S {
    let half = S::splat(180.0);
    let [r, lo] = longitude(from, to);
    // Half a revolution goes in the direction of the given numbers
    let side = S::select(lo.cmp_eq(S::splat(0.0)), to.sub(from), lo.neg());
    let r = S::select(r.abs().cmp_eq(half), half.copysign(side), r);
    radians(r, lo)[0]
}

/// Whether two segments cross for a certain number of revolutions.
struct Touch<S: SimdF64> {
    /// The way to the crossing along the first segment in the Mercator plane
    way: S,
    hit: S::Mask,
    /// Whether this is certain
    clear: S::Mask,
}

impl<S: SimdF64> Touch<S> {
    /// `ends` contains the lengths of the segments, and the tolerances at their ends.
    #[inline(always)]
    fn new(lambda: S, psi: S, a: [S; 2], b: [S; 2], inv: S, ends: [S; 4]) -> Self {
        let [size1, size2, tolerance1, tolerance2] = ends;
        let t1 = lambda.fmsub(b[1], psi.mul(b[0])).mul(inv);
        let t2 = lambda.fmsub(a[1], psi.mul(a[0])).mul(inv);
        // Rounding errors of the directions count if the segments are almost parallel
        let size = lambda.abs().add(psi.abs()).add(size1.add(size2));
        let error = S::splat(2e-15).mul(size).mul(inv.abs());
        let (in1, out1) = Self::between(t1, size1, tolerance1.add(error));
        let (in2, out2) = Self::between(t2, size2, tolerance2.add(error));
        let hit = S::mask_and(in1, in2);
        Self {
            way: t1,
            hit,
            clear: S::mask_or(hit, S::mask_or(out1, out2)),
        }
    }

    /// Whether `0 < t < size` and whether `t` is outside, both with a margin.
    #[inline(always)]
    fn between(t: S, size: S, margin: S) -> (S::Mask, S::Mask) {
        // Distance beyond the nearer end
        let half = S::splat(0.5).mul(size);
        let beyond = t.sub(half).abs().sub(half);
        (beyond.cmp_lt(margin.neg()), beyond.cmp_gt(margin))
    }
}

// ---------------------------------------------------------------------------
// General search for single problems
// ---------------------------------------------------------------------------

/// Distances in meters from a point to the North Pole and to the South Pole.
fn to_poles<const N: usize>(body: &Spheroid, lat: f64) -> [f64; 2] {
    struct Kernel<'a, const N: usize>(&'a Spheroid, f64);
    impl<const N: usize> SimdKernel for Kernel<'_, N> {
        type Output = [f64; 2];

        #[inline(always)]
        fn run<S: SimdF64>(self) -> [f64; 2] {
            let (zero, one) = (S::splat(0.0), S::splat(1.0));
            let p = Place::new::<N>(S::splat(self.1), zero, self.0);
            let [base, _] = Base::both(&p, &p);
            [1.0, -1.0].map(|side| {
                let way = Way::new(&base, S::splat(side * 2.0 * BEYOND), zero);
                let change = way.change::<N>(self.0, one.div(way.denominator()));
                first(change.meters(self.0, one, one))
            })
        }
    }
    let [hi, lo] = body.quarter;
    let all = 2.0 * (hi + lo);
    if lat == 90.0 {
        [0.0, all]
    } else if lat == -90.0 {
        [all, 0.0]
    } else {
        dispatch_single(Kernel::<N>(body, lat))
    }
}

/// A loxodrome, or a segment of one.
#[derive(Copy, Clone)]
struct Track {
    /// Latitude and longitude in degrees of one of its points that is not a pole
    place: [f64; 2],
    /// Sine and cosine of the azimuth
    azimuth: [f64; 2],
    /// Length from the start up to this point in meters, and that of the segment
    offset: f64,
    length: f64,
}

/// One crossing of two loxodromes for each number of revolutions.
struct Turns<'a, const N: usize, const M: usize> {
    body: &'a Spheroid,
    tracks: [Track; 2],
    /// Sine and cosine of the first azimuth minus the second one
    turn: [f64; 2],
    k: [f64; M],
}

impl<const N: usize, const M: usize> SimdKernel for Turns<'_, N, M> {
    type Output = [[f64; 4]; M];

    #[inline(always)]
    fn run<S: SimdF64>(self) -> Self::Output {
        let lines = self.lines::<S>();
        self.k.map(|k| {
            let c = lines.crossing::<N>(self.body, S::splat(k)).result;
            let [lat, lon, s1, s2] = c.map(first);
            [
                lat,
                lon,
                self.tracks[0].offset + s1,
                self.tracks[1].offset + s2,
            ]
        })
    }
}

impl<const N: usize, const M: usize> Turns<'_, N, M> {
    #[inline(always)]
    fn lines<S: SimdF64>(&self) -> Lines<S> {
        let [p, q] = self.tracks.map(|x| {
            let [lat, lon] = x.place;
            Place::new::<N>(S::splat(lat), S::splat(lon), self.body)
        });
        let [a, b] = self.tracks.map(|x| x.azimuth.map(S::splat));
        Lines::new(p, q, a, b, self.turn.map(S::splat))
    }
}

/// Differences of the longitudes and of the isometric latitudes between the given points of two tracks.
struct Apart<'a, const N: usize>(&'a Spheroid, [[f64; 2]; 2]);

impl<const N: usize> SimdKernel for Apart<'_, N> {
    /// In radians, and the isometric latitude of the first point
    type Output = [f64; 3];

    #[inline(always)]
    fn run<S: SimdF64>(self) -> [f64; 3] {
        let [p, q] = self
            .1
            .map(|x| Place::new::<N>(S::splat(x[0]), S::splat(x[1]), self.0));
        let sphere = asinh_fast(p.s.div(p.c));
        let [d, lo] = longitude(p.lon, q.lon);
        [radians(d, lo)[0], p.rise(&q), sphere.sub(p.shift)].map(first)
    }
}

/// The best one of several crossings.
struct Best {
    cost: f64,
    longest: f64,
    result: [f64; 4],
}

impl Best {
    const NONE: Self = Self {
        cost: f64::INFINITY,
        longest: f64::INFINITY,
        result: [f64::NAN; 4],
    };

    /// The smallest `|s1| + |s2|` counts. Among equal sums it is the smaller one of the longer ways, then
    /// the higher latitude, then the smaller longitude, and then the ways ahead.
    fn compare(&mut self, x: [f64; 4]) {
        let [lat, lon, s1, s2] = x;
        let (cost, longest) = (s1.abs() + s2.abs(), s1.abs().max(s2.abs()));
        if !cost.is_finite() {
            return;
        }
        let same = SAME.max(RELATIVELY_SAME * cost);
        let better = if (cost - self.cost).abs() > same {
            cost < self.cost
        } else if (longest - self.longest).abs() > same {
            longest < self.longest
        } else if lat != self.result[0] {
            lat > self.result[0]
        } else if lon.abs() != self.result[1].abs() {
            lon.abs() < self.result[1].abs()
        } else {
            s1 + s2 > self.result[2] + self.result[3]
        };
        if better {
            *self = Self {
                cost,
                longest,
                result: x.map(canon_zero),
            };
        }
    }
}

/// Whether two meridians in degrees are neither the same nor opposite ones. The others meet only at the
/// poles.
fn meridians_cross(lon1: f64, lon2: f64) -> bool {
    let d = ang_diff(lon1, lon2).abs();
    d > PARALLEL && 180.0 - d > PARALLEL
}

/// Lengths from the starts of two meridians to the North Pole and to the South Pole.
fn lengths_to_poles<const N: usize>(body: &Spheroid, tracks: [Track; 2]) -> [[f64; 4]; 2] {
    let lon = wrapped(tracks[0].place[1]);
    let [one, two] = tracks.map(|x| {
        let [north, south] = to_poles::<N>(body, x.place[0]);
        [
            x.offset + x.azimuth[1] * north,
            x.offset - x.azimuth[1] * south,
        ]
    });
    [[90.0, lon, one[0], two[0]], [-90.0, lon, one[1], two[1]]]
}

/// The longitude in `[-180, 180)`.
fn wrapped(lon: f64) -> f64 {
    crate::math::wrap_lon180(lon)
}

/// The nearest crossing of two loxodromes for all cases that the vectors leave over: starts at a pole, two
/// meridians, and several crossings with almost the same sum `|s1| + |s2|`.
fn nearest_of_all<const N: usize>(body: &Spheroid, x: [f64; 6]) -> [f64; 4] {
    struct Directions(f64, f64);
    impl SimdKernel for Directions {
        type Output = [[f64; 2]; 3];

        #[inline(always)]
        fn run<S: SimdF64>(self) -> Self::Output {
            let [a, b, turn] = directions(S::splat(self.0), S::splat(self.1));
            [a.map(first), b.map(first), turn.map(first)]
        }
    }
    let [lat1, lon1, azi1, lat2, lon2, azi2] = x;
    let [a, b, turn] = dispatch_single(Directions(azi1, azi2));
    let track = |place, azimuth| Track {
        place,
        azimuth,
        offset: 0.0,
        length: f64::INFINITY,
    };
    let mut tracks = [track([lat1, lon1], a), track([lat2, lon2], b)];
    let mut best = Best::NONE;
    if a[0] == 0.0 && b[0] == 0.0 {
        if meridians_cross(lon1, lon2) {
            lengths_to_poles::<N>(body, tracks)
                .iter()
                .for_each(|x| best.compare(*x));
        }
        return best.result;
    }
    let poles = [lat1.abs() == 90.0, lat2.abs() == 90.0];
    // A loxodrome that is not a meridian ends at a pole, and there is no other one in this place
    for (i, other) in [(0, 1), (1, 0)] {
        if poles[i] && tracks[i].azimuth[0] != 0.0 {
            let [north, south] = to_poles::<N>(body, tracks[other].place[0]);
            let slope = tracks[other].azimuth[1];
            if tracks[other].azimuth[0] == 0.0 {
                let pole = tracks[i].place[0];
                let s = if pole > 0.0 {
                    slope * north
                } else {
                    -slope * south
                };
                let mut out = [pole, wrapped(tracks[other].place[1]), 0.0, 0.0];
                out[2 + other] = canon_zero(s);
                return out;
            }
            return [f64::NAN; 4];
        }
    }
    if turn[0].abs() <= PARALLEL {
        return best.result;
    }
    // A meridian that starts at a pole is given by its point on the parallel of the other point
    for (i, other) in [(0, 1), (1, 0)] {
        if poles[i] {
            let lat = tracks[other].place[0];
            let [north, south] = to_poles::<N>(body, lat);
            let way = if tracks[i].place[0] > 0.0 {
                -north
            } else {
                south
            };
            tracks[i].offset = way / tracks[i].azimuth[1];
            tracks[i].place[0] = lat;
        }
    }

    let [lambda, psi, psi1] = dispatch_single(Apart::<N>(body, tracks.map(|x| x.place)));
    let slopes = tracks.map(|x| {
        if x.azimuth[1] == 0.0 {
            ZONAL
        } else {
            x.azimuth[1]
        }
    });
    // Number of revolutions for which the crossing is the first point or the second one
    let start = |azimuth: [f64; 2], slope: f64| (psi * azimuth[0] / slope - lambda) / TAU;
    let (size1, size2) = (slopes[0].abs(), slopes[1].abs());
    let k = f_rint(if size1 <= size2 {
        start(b, slopes[1])
    } else {
        start(a, slopes[0])
    });
    let mut all = [k - 1.0, k, k + 1.0, k, k, k];
    if (size1 - size2).abs() <= PARALLEL * size1 {
        // All crossings between both parallels have the same sum. The one in the middle is the best
        let radius = body.radius;
        let [one, two] = tracks.map(|x| to_poles::<N>(body, x.place[0])[0]);
        let mu = FRAC_PI_2 - 0.5 * (one + two) / radius;
        let middle = body.isometric(mu) - psi1;
        let period = TAU * slopes[0] * slopes[1] / turn[0];
        let k = f_rint(start(b, slopes[1]) + middle / period);
        if k.is_finite() {
            all[3..].copy_from_slice(&[k - 1.0, k, k + 1.0]);
        }
    }
    let hits = dispatch_single(Turns::<N, 6> {
        body,
        tracks,
        turn,
        k: all,
    });
    hits.iter().for_each(|x| best.compare(*x));
    best.result
}

impl Spheroid {
    /// The isometric latitude for a rectifying latitude, for the choice between crossings.
    fn isometric(&self, mu: f64) -> f64 {
        let c = eval_horner_n(&C_CHI_MU_EXACT, self.n);
        let mut chi = mu;
        for (k, c) in c.iter().enumerate() {
            chi += c * crate::math::f_sin(2.0 * (k + 1) as f64 * mu);
        }
        f_asinh(f_tan(chi))
    }
}

/// Sines and cosines of two azimuths in degrees, and those of the first one minus the second one.
#[inline(always)]
fn directions<S: SimdF64>(azi1: S, azi2: S) -> [[S; 2]; 3] {
    // The exact difference of the azimuths
    let (d, lo) = difference(azi2, azi1);
    let quarters = d.mul(S::splat(1.0 / 90.0)).round_ties_even();
    let (s, c) = sincos_deg_lean_sum(quarters.fnmadd(S::splat(90.0), d), lo);
    [
        azimuth(azi1).into(),
        azimuth(azi2).into(),
        quadrant(quarters, s, c).into(),
    ]
}

/// Crossings of two segments, sorted by their distance from the first point of the first segment.
#[derive(Copy, Clone)]
pub(crate) struct Hits {
    /// Latitude, longitude, and the lengths from the first points
    pub(crate) list: [[f64; 4]; MOST],
    pub(crate) count: usize,
}

impl Hits {
    /// Adds a crossing if it lies on both segments, and moves lengths next to the ends to the ends.
    fn add(&mut self, x: [f64; 4], lengths: [f64; 2]) {
        let [lat, lon, s1, s2] = x;
        let inside = |s: f64, length: f64| (-TOLERANCE..=length + TOLERANCE).contains(&s);
        if !(inside(s1, lengths[0]) && inside(s2, lengths[1])) || self.count == MOST {
            return;
        }
        let x = [
            lat,
            lon,
            s1.clamp(0.0, lengths[0]),
            s2.clamp(0.0, lengths[1]),
        ];
        let mut i = self.count;
        while i > 0 && self.list[i - 1][2] > x[2] {
            self.list[i] = self.list[i - 1];
            i -= 1;
        }
        self.list[i] = x.map(canon_zero);
        self.count += 1;
    }
}

/// A segment between two points that are not poles in the Mercator plane: sine and cosine of the azimuth,
/// length in meters, and the difference of the longitudes in radians.
struct Leg<'a, const N: usize>(&'a Spheroid, [[f64; 2]; 2]);

impl<const N: usize> SimdKernel for Leg<'_, N> {
    type Output = [f64; 4];

    #[inline(always)]
    fn run<S: SimdF64>(self) -> [f64; 4] {
        let body = self.0;
        let [p, q] = self
            .1
            .map(|x| Place::new::<N>(S::splat(x[0]), S::splat(x[1]), body));
        let (one, zero) = (S::splat(1.0), S::splat(0.0));
        let (east, north) = (shorter(p.lon, q.lon), p.rise(&q));
        // The square of a very small number would vanish
        let small = east.abs().max(north.abs()).cmp_le(S::splat(TINY));
        let scale = S::select(small, S::splat(LARGE), one);
        let (x, y) = (east.mul(scale), north.mul(scale));
        let size = x.fma(x, y.mul(y)).sqrt();
        let inv = one.div(size);
        let azimuth = [x.mul(inv), y.mul(inv)];
        let slope = S::select(north.cmp_eq(zero), S::splat(ZONAL), azimuth[1]);
        let rise = S::select(north.cmp_eq(zero), slope.mul(size), north);
        let [base, _] = Base::both(&p, &q);
        let way = Way::new(&base, rise, zero);
        let change = way.change::<N>(body, one.div(way.denominator()));
        let length = change.meters(body, slope.abs(), one.div(slope.abs()));
        [azimuth[0], azimuth[1], length, east].map(first)
    }
}

/// `2^900`.
const LARGE: f64 = f64::from_bits((1023 + 900) << 52);

impl Track {
    /// The segment between two points, and the difference of its longitudes in radians.
    fn between<const N: usize>(body: &Spheroid, p: [f64; 2], q: [f64; 2]) -> Option<(Self, f64)> {
        let poles = [p, q].map(|x| x[0].abs() == 90.0);
        if !poles[0] && !poles[1] {
            let [sine, cosine, length, east] = dispatch_single(Leg::<N>(body, [p, q]));
            let track = Self {
                place: p,
                azimuth: [sine, cosine],
                offset: 0.0,
                length,
            };
            return (length > 0.0).then_some((track, east));
        }
        if p[0] == q[0] {
            return None;
        }
        // A meridian. It belongs to the end that is not a pole
        let north = q[0] > p[0];
        let azimuth = [0.0, if north { 1.0 } else { -1.0 }];
        let [start, end] = [p, q].map(|x| to_poles::<N>(body, x[0])[0]);
        let length = (start - end).abs();
        let (place, offset) = match poles {
            [false, _] => (p, 0.0),
            [_, false] => (q, length),
            _ => ([0.0, p[1]], 0.5 * length),
        };
        let track = Self {
            place,
            azimuth,
            offset,
            length,
        };
        Some((track, 0.0))
    }
}

/// All crossings of two segments.
#[cold]
#[inline(never)]
pub(crate) fn all_crossings<const N: usize>(body: &Spheroid, x: [f64; 8]) -> Hits {
    let mut hits = Hits {
        list: [[f64::NAN; 4]; MOST],
        count: 0,
    };
    let small = |x: f64| {
        if x.abs() > MANY_TURNS {
            rem360_ieee(x)
        } else {
            x
        }
    };
    let [p1, p2, p3, p4] = [0, 2, 4, 6].map(|i| [x[i], small(x[i + 1])]);
    if ![p1, p2, p3, p4]
        .iter()
        .all(|p| p[0].abs() <= 90.0 && p[1].is_finite())
    {
        return hits;
    }
    let (Some((one, east1)), Some((two, east2))) = (
        Track::between::<N>(body, p1, p2),
        Track::between::<N>(body, p3, p4),
    ) else {
        return hits;
    };
    let (tracks, lengths) = ([one, two], [one.length, two.length]);
    let (a, b) = (one.azimuth, two.azimuth);
    if a[0] == 0.0 && b[0] == 0.0 {
        if meridians_cross(one.place[1], two.place[1]) {
            lengths_to_poles::<N>(body, tracks)
                .iter()
                .for_each(|x| hits.add(*x, lengths));
        }
        return hits;
    }
    let turn = {
        struct Kernel([f64; 2], [f64; 2]);
        impl SimdKernel for Kernel {
            type Output = [f64; 2];

            #[inline(always)]
            fn run<S: SimdF64>(self) -> [f64; 2] {
                angle(self.0.map(S::splat), self.1.map(S::splat)).map(first)
            }
        }
        dispatch_single(Kernel(a, b))
    };
    if turn[0].abs() <= PARALLEL {
        return hits;
    }

    // Common ends are crossings, however small the angle is
    let mut k = [-2.0, -1.0, 0.0, 1.0, 2.0];
    let lambda = {
        struct Kernel(f64, f64);
        impl SimdKernel for Kernel {
            type Output = f64;

            #[inline(always)]
            fn run<S: SimdF64>(self) -> f64 {
                let [d, lo] = longitude(S::splat(self.0), S::splat(self.1));
                first(radians(d, lo)[0])
            }
        }
        dispatch_single(Kernel(one.place[1], two.place[1]))
    };
    for (p, s1, x1) in [(p1, 0.0, 0.0), (p2, one.length, east1)] {
        for (q, s2, x2) in [(p3, 0.0, 0.0), (p4, two.length, east2)] {
            if p[0] == q[0] && p[0].abs() != 90.0 && ang_diff(p[1], q[1]) == 0.0 {
                let turns = f_rint((x1 - x2 - lambda) / TAU);
                if let Some(k) = k.iter_mut().find(|k| **k == turns) {
                    // There is no other crossing for this number of revolutions
                    *k = f64::NAN;
                    hits.add([p[0], wrapped(p[1]), s1, s2], lengths);
                }
            }
        }
    }
    let found = dispatch_single(Turns::<N, 5> {
        body,
        tracks,
        turn,
        k,
    });
    for x in found {
        if x.iter().all(|x| x.is_finite()) {
            hits.add(x, lengths);
        }
    }
    hits
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use super::*;
    use crate::geodesic::scalar::geodesic_distance_scalar;
    use crate::geometry::lanes::single;
    use crate::geometry::lanes::testing::{Random, everywhere};
    use crate::rhumb::scalar::{rhumb_direct_scalar, rhumb_distance_scalar};

    const BODY: &Spheroid = &Spheroid::WGS84;

    /// Two points with azimuths. The results are latitude, longitude, and both lengths from quadruple
    /// precision, and the sine of the angle between the loxodromes.
    const CROSSINGS: [([f64; 6], [f64; 5]); 17] = [
        (
            [36.85, -76.29, 60.0, 50.11, -5.53, 210.0],
            [
                67.271_091_301_958_65,
                13.979_913_221_232_76,
                6_769_444.837_058_636,
                -2_207_215.393_589_196,
                0.5,
            ],
        ),
        (
            [0.0, 0.0, 45.0, 0.0, 10.0, 315.0],
            [
                5.027_148_481_109_636,
                5.0,
                786_143.790_049_250_5,
                786_143.790_049_250_5,
                1.0,
            ],
        ),
        (
            [-34.2, 151.3, 77.7, 35.4, 140.1, 160.5],
            [
                -31.645_660_174_157_836,
                165.192_820_743_510_2,
                1_329_783.830_537_811_4,
                7_873_123.119_344_045,
                0.9921147,
            ],
        ),
        (
            [10.0, 20.0, 30.0, 10.001, 20.002, 120.0],
            [
                10.001_608_440_252_417,
                20.000_936_838_012_333,
                205.428_142_657_485_4,
                -134.596_443_557_527_98,
                1.0,
            ],
        ),
        // 24 revolutions
        (
            [48.1, 11.5, 90.0, 48.2, 11.6, 90.001],
            [
                48.1,
                -66.363_302_196_410_16,
                -5_799_338.292_953_595_5,
                637_090_334.244_242_3,
                1.7453293e-5,
            ],
        ),
        (
            [60.0, 179.9, 100.0, 61.0, -179.5, 200.0],
            [
                60.011_450_323_676_904,
                179.770_319_910_109_44,
                -7_346.508_809_689_656,
                117_213.882_035_811_64,
                0.98480775,
            ],
        ),
        (
            [89.0, 10.0, 5.0, 88.5, -170.0, 20.0],
            [
                89.999_980_182_058_1,
                64.282_601_389_072_38,
                112_118.295_332_581_62,
                178_290.608_217_559_9,
                0.25881905,
            ],
        ),
        (
            [-20.0, -50.0, 270.0, 25.0, 130.0, 271.5],
            [
                -20.0,
                85.097_837_507_153_81,
                -14_137_595.061_886_828,
                -190_183_376.792_638_36,
                0.026176948,
            ],
        ),
        (
            [0.001, 0.0, 90.0, -0.001, 1.0, 89.99],
            [
                0.001,
                12.382_443_843_641_518,
                1_378_407.343_241_941,
                1_267_087.871_892_158_4,
                0.00017453292,
            ],
        ),
        (
            [45.0, 0.0, 0.0, 30.0, 100.0, 270.0],
            [
                30.0,
                0.0,
                -1_664_830.980_037_360_7,
                9_648_628.025_089_651,
                1.0,
            ],
        ),
        (
            [-70.5, 33.3, 123.4, 12.3, -98.7, 321.0],
            [
                -39.718_779_965_841_94,
                -53.826_883_906_017_88,
                -6_224_484.225_476_496,
                -7_409_902.935_338_677,
                0.30236989,
            ],
        ),
        (
            [51.477_8, 0.0, 90.0, 51.477_9, 0.000_1, 89.999_9],
            [
                51.477_8,
                -91.754_574_846_325_45,
                -6_374_580.114_294_614,
                -6_374_580.092_008_882,
                1.7453293e-6,
            ],
        ),
        // 15 revolutions
        (
            [52.0, 4.0, 89.5, -33.0, 18.0, 271.0],
            [
                51.780_302_687_987_2,
                -36.686_322_588_840_92,
                -2_801_189.500_117_064,
                538_129_050.989_414_7,
                0.026176948,
            ],
        ),
        (
            [70.0, -150.0, 85.0, -60.0, 20.0, 94.0],
            [
                -59.979_573_631_086_716,
                19.416_941_905_356_037,
                -165_459_869.283_359_5,
                -32_624.139_623_566_818,
                0.15643447,
            ],
        ),
        // Next to a pole, where the longitude has no meaning
        (
            [-45.0, 170.0, 45.0, -45.5, -175.0, 45.000_1],
            [
                -90.0,
                0.0,
                -7_095_139.637_773_32,
                -7_016_566.395_901_934,
                1.7453293e-6,
            ],
        ),
        (
            [89.999, 30.0, 91.0, 89.99, -60.0, 10.0],
            [
                89.999_020_065_037_06,
                -36.532_687_925_429_46,
                -128.414_602_761_288_53,
                1_023.029_070_065_649,
                0.98768834,
            ],
        ),
        (
            [1.0, 0.0, 180.0, -1.0, 179.0, 91.0],
            [
                2.144_954_526_400_576_3,
                0.0,
                -126_603.517_176_512_25,
                -19_925_750.385_299_753,
                0.9998477,
            ],
        ),
    ];

    /// Two segments, with the same results.
    const SEGMENTS: [([f64; 8], [f64; 4]); 9] = [
        (
            [-1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0],
            [0.0, 0.0, 156_899.568_453_113_75, 156_899.568_453_113_75],
        ),
        (
            [40.7, -74.0, 38.7, -9.1, 60.0, -45.0, 10.0, -30.0],
            [
                39.585_031_399_541_53,
                -37.585_853_172_352_19,
                3_105_419.972_407_466,
                2_330_043.170_355_67,
            ],
        ),
        (
            [35.0, 139.0, 37.0, -122.0, 60.0, 170.0, 10.0, 180.0],
            [
                35.747_058_879_599_02,
                175.684_267_319_272_83,
                3_334_532.873_101_078_4,
                2_728_187.071_329_477,
            ],
        ),
        (
            [10.0, 0.0, 40.0, 170.0, 30.0, -10.0, 20.0, 165.0],
            [
                24.984_951_907_653_23,
                79.566_623_593_183_25,
                8_583_180.182_846_062,
                8_863_946.496_359_894,
            ],
        ),
        (
            [-80.0, -100.0, -60.0, 70.0, -60.0, -100.0, -80.0, 60.0],
            [
                -72.881_769_380_678_12,
                -17.575_757_575_757_574,
                2_252_700.310_441_552,
                3_863_366.944_715_303,
            ],
        ),
        (
            [48.0, 11.0, 48.1, 11.1, 48.1, 11.0, 48.0, 11.1],
            [
                48.050_024_418_144_45,
                11.05,
                6_696.833_814_233_248,
                6_690.354_548_324_156,
            ],
        ),
        (
            [5.0, 0.0, 5.0, 90.0, 0.0, 45.0, 10.0, 45.0],
            [5.0, 45.0, 4_990_441.780_445_731, 552_885.451_058_36],
        ),
        (
            [0.0, -179.0, 20.0, 179.0, 20.0, -179.5, 0.0, 179.5],
            [
                10.157_897_612_975_175,
                -180.0,
                1_128_764.815_526_774,
                1_090_368.797_338_994_2,
            ],
        ),
        (
            [60.0, 10.0, -60.0, -160.0, -30.0, -120.0, 40.0, 50.0],
            [
                -22.426_556_067_118_03,
                -100.883_312_323_324_89,
                13_794_399.659_051_344,
                2_084_699.844_115_856_3,
            ],
        ),
    ];

    /// Errors in meters.
    fn errors(y: [f64; 4], [lat, lon, s1, s2]: [f64; 4]) -> [f64; 4] {
        [
            111e3 * (y[0] - lat).abs(),
            111e3 * lat.to_radians().cos() * ang_diff(y[1], lon).abs(),
            (y[2] - s1).abs(),
            (y[3] - s2).abs(),
        ]
    }

    #[test]
    fn agrees_with_quadruple_precision() {
        for (x, [lat, lon, s1, s2, sine]) in CROSSINGS {
            let error = errors(
                everywhere(Nearest::<FEW>(BODY), &[x])[0],
                [lat, lon, s1, s2],
            );
            assert!(error.iter().all(|e| e * sine <= 4e-9), "{x:?}: {error:?}");
        }
        for (x, y) in SEGMENTS {
            let error = errors(everywhere(Segments::<FEW>(BODY), &[x])[0], y);
            assert!(error.iter().all(|e| *e <= 1.2e-8), "{x:?}: {error:?}");
            // Both functions have the same bits
            let all = all_crossings::<FEW>(BODY, x);
            assert_eq!(all.count, 1);
            assert_eq!(all.list[0], single(Segments::<FEW>(BODY), x));
        }
        // More terms change nothing on WGS84
        for (x, _) in CROSSINGS {
            let few = single(Nearest::<FEW>(BODY), x);
            let error = errors(single(Nearest::<ORDER>(BODY), x), few);
            let size = few[2].abs() + few[3].abs();
            assert!(
                error.iter().all(|e| *e <= 4e-9 + 4e-16 * size),
                "{x:?}: {error:?}"
            );
        }
    }

    #[test]
    fn series_of_wgs84_agree_with_the_constants() {
        let general = Spheroid::new(WGS84_A, WGS84_F);
        assert!((general.radius - BODY.radius).abs() <= 2e-9);
        let [hi, lo] = BODY.quarter;
        assert!((general.quarter[0] - hi - lo).abs() <= 4e-9);
        let six = eval_horner_n(&crate::constants::C_MU_CHI_EXACT, general.n);
        for (k, x) in six.iter().enumerate() {
            // The table of the constants ends with the power 6 of n
            let rest = 100.0 * general.n.powi(7);
            assert!((general.mu[k] - x).abs() <= 1e-15 * x.abs() + rest);
        }
    }

    /// The point of a loxodrome after `s` meters.
    fn ahead(lat: f64, lon: f64, azi: f64, s: f64) -> [f64; 2] {
        rhumb_direct_scalar(lat, lon, azi, s).into()
    }

    /// Whether both loxodromes end at the same point. The function for the ends has errors as well, and
    /// they are proportional to the lengths.
    fn meet([lat1, lon1, azi1, lat2, lon2, azi2]: [f64; 6], s1: f64, s2: f64) -> bool {
        let (p, q) = (ahead(lat1, lon1, azi1, s1), ahead(lat2, lon2, azi2, s2));
        let gap = if p[0].abs().max(q[0].abs()) == 90.0 {
            // A pole has no longitude
            111e3 * (p[0] - q[0]).abs()
        } else {
            geodesic_distance_scalar(p[0], p[1], q[0], q[1])
        };
        gap <= 1.2e-8 + 1e-15 * (s1.abs() + s2.abs())
    }

    #[test]
    fn small_angles_and_special_directions() {
        let mut random = Random(5);
        for i in 0..4000 {
            // Two loxodromes through one point with a small angle between them
            let center = [random.between(-80.0, 80.0), random.between(-180.0, 180.0)];
            let azi = random.between(-180.0, 180.0);
            let turn = 10f64.powi(-(i % 9)) * random.between(0.1, 1.0);
            let back = if i % 2 == 0 { 0.0 } else { 180.0 };
            let ways = [(); 2].map(|()| random.between(-1e6, 1e6));
            let one = ahead(center[0], center[1], azi, ways[0]);
            let other = azi + turn + back;
            let two = ahead(center[0], center[1], other, ways[1]);
            let x = [one[0], one[1], azi, two[0], two[1], other];
            let [lat, lon, s1, s2] = single(Nearest::<FEW>(BODY), x);
            assert!(lat.abs() <= 90.0 && (-180.0..180.0).contains(&lon), "{x:?}");
            assert!(meet(x, s1, s2), "{x:?}: {s1} {s2}");
            let known = ways[0].abs() + ways[1].abs();
            assert!(s1.abs() + s2.abs() <= known + 1e-6 / turn, "{x:?}");
        }
        let special = [-180.0, -90.0, -1e-9, 0.0, 1e-300, 45.0, 90.0, 180.0, 270.0];
        let latitudes = [-90.0, -45.0, -1e-9, 0.0, 1e-300, 30.0, 90.0];
        let mut hits = 0;
        for lat1 in latitudes {
            for lat2 in latitudes {
                for azi1 in special {
                    for azi2 in special {
                        for lon in [0.0, 1e-9, 60.0, 180.0] {
                            let x = [lat1, 10.0, azi1, lat2, 10.0 + lon, azi2];
                            let y = single(Nearest::<FEW>(BODY), x);
                            let [lat, lon2, s1, s2] = y;
                            if lat.is_nan() {
                                assert!(lon2.is_nan() && s1.is_nan() && s2.is_nan());
                                continue;
                            }
                            assert!((-180.0..180.0).contains(&lon2), "{x:?}");
                            assert!(meet(x, s1, s2), "{x:?}: {s1} {s2}");
                            // Parallels keep their latitude, and meridians their longitude
                            if lat.abs() != 90.0 {
                                assert!(azi1.abs() % 180.0 != 90.0 || lat == lat1, "{x:?}: {y:?}");
                                assert!(azi2.abs() % 180.0 != 90.0 || lat == lat2, "{x:?}: {y:?}");
                            }
                            let lon3 = wrapped(10.0 + lon);
                            assert!(azi1 % 180.0 != 0.0 || lon2 == 10.0, "{x:?}: {y:?}");
                            assert!(
                                azi2 % 180.0 != 0.0 || azi1 % 180.0 == 0.0 || lon2 == lon3,
                                "{x:?}: {y:?}"
                            );
                            hits += 1;
                        }
                    }
                }
            }
        }
        assert!(hits > 5_000, "{hits}");
    }

    #[test]
    fn no_other_crossing_is_nearer() {
        let mut random = Random(7);
        let mut turns = 0.0_f64;
        for i in 0..3000 {
            let p = random.point(0, [0.0; 2]).map(|x| 0.99 * x);
            let q = random.point(i, p).map(|x| 0.99 * x);
            // Every second loxodrome is a tight spiral
            let azimuth = |random: &mut Random, tight: bool| {
                let side = if random.between(0.0, 1.0) < 0.5 {
                    90.0
                } else {
                    270.0
                };
                side + if tight { 1.0 } else { 90.0 } * random.between(-1.0, 1.0)
            };
            let azi1 = azimuth(&mut random, i % 2 == 0);
            let azi2 = azimuth(&mut random, i % 3 == 0);
            let x = [p[0], p[1], azi1, q[0], q[1], azi2];
            let [lat, _, s1, s2] = single(Nearest::<FEW>(BODY), x);
            assert_eq!(
                lat.to_bits(),
                nearest_of_all::<FEW>(BODY, x)[0].to_bits(),
                "{x:?}"
            );

            // All crossings between the given points, and some more
            struct Turn(f64, f64);
            impl SimdKernel for Turn {
                type Output = [[f64; 2]; 3];

                #[inline(always)]
                fn run<S: SimdF64>(self) -> Self::Output {
                    let x = directions(S::splat(self.0), S::splat(self.1));
                    x.map(|x| x.map(first))
                }
            }
            let [a, b, turn] = dispatch_single(Turn(azi1, azi2));
            let track = |place, azimuth| Track {
                place,
                azimuth,
                offset: 0.0,
                length: f64::INFINITY,
            };
            let tracks = [track(p, a), track(q, b)];
            let [lambda, psi, _] = dispatch_single(Apart::<FEW>(BODY, [p, q]));
            let at = |[s, c]: [f64; 2]| (psi * s / c - lambda) / TAU;
            let (from, to) = (
                at(a).min(at(b)).floor() - 2.0,
                at(a).max(at(b)).ceil() + 2.0,
            );
            turns = turns.max(to - from);
            let mut k = from;
            while k <= to {
                let found = dispatch_single(Turns::<FEW, 1> {
                    body: BODY,
                    tracks,
                    turn,
                    k: [k],
                });
                let cost = found[0][2].abs() + found[0][3].abs();
                let best = s1.abs() + s2.abs();
                assert!(
                    cost >= best - 2e-7 - 1e-12 * best,
                    "{x:?}: {k} {cost} {best}"
                );
                k += 1.0;
            }
        }
        assert!(turns > 1000.0, "{turns}");
    }

    #[test]
    fn equal_sums_take_the_crossing_in_the_middle() {
        // Between both parallels |s1| + |s2| is the same for all crossings
        for (lat1, lat2, slope) in [(-10.0, 10.0, 1.0), (20.0, -5.0, 0.25), (50.0, 51.0, 0.01)] {
            for lon in [0.0, 33.0, 180.0] {
                let x = [lat1, 0.0, 90.0 - slope, lat2, lon, 90.0 + slope];
                let [_, _, s1, s2] = single(Nearest::<FEW>(BODY), x);
                assert!(meet(x, s1, s2), "{x:?}");
                // One revolution changes both ways by half the circumference of the smaller parallel
                let around = 4.1e7 * f64::to_radians(lat1).cos();
                assert!((s1.abs() - s2.abs()).abs() <= around, "{x:?}: {s1} {s2}");
            }
        }
        // Half a revolution in both directions
        let [lat, lon, s1, s2] = single(Nearest::<FEW>(BODY), [0.0, 0.0, 270.0, 30.0, 180.0, 0.0]);
        assert_eq!((lat, lon), (0.0, -180.0));
        assert!(s1 > 2.0e7 && s2 < 0.0);
    }

    #[test]
    fn common_ends_are_found_once() {
        let mut random = Random(11);
        let mut parallel = 0;
        for i in 0..2000 {
            // The sum of the longitude and 360 degrees has no rounding error
            let lon = (random.between(-180.0, 180.0) * 1e9).round() / 1_073_741_824.0;
            let p = [random.between(-85.0, 85.0), lon];
            let azi = random.between(-180.0, 180.0);
            let turn = 10f64.powi(-(i % 10)) * random.between(0.2, 1.0);
            let [r1, r2] = [(); 2].map(|()| 10f64.powf(random.between(-2.0, 6.0)));
            let q = ahead(p[0], p[1], azi, r1);
            let r = ahead(p[0], p[1], azi + turn, r2);
            // The same point with another longitude
            let p2 = [p[0], p[1] + 360.0];
            for (one, two, ends) in [
                ([p, q], [p2, r], [0.0, 0.0]),
                ([p, q], [r, p2], [0.0, 1.0]),
                ([q, p], [p2, r], [1.0, 0.0]),
                ([q, p], [r, p2], [1.0, 1.0]),
            ] {
                let x = [
                    one[0][0], one[0][1], one[1][0], one[1][1], two[0][0], two[0][1], two[1][0],
                    two[1][1],
                ];
                let all = all_crossings::<FEW>(BODY, x);
                assert_eq!(
                    all.list[0].map(f64::to_bits),
                    single(Segments::<FEW>(BODY), x).map(f64::to_bits)
                );
                let [one, two] =
                    [one, two].map(|[p, q]| Track::between::<FEW>(BODY, p, q).unwrap().0);
                // The rounded coordinates can lie on parallel loxodromes
                let ([s1, c1], [s2, c2]) = (one.azimuth, two.azimuth);
                if (s1 * c2 - c1 * s2).abs() < 1.001 * PARALLEL {
                    parallel += 1;
                    continue;
                }
                assert_eq!(all.count, 1, "{x:?}");
                let [lat, lon, s1, s2] = all.list[0];
                assert_eq!((lat, lon), (p[0], wrapped(p2[1])), "{x:?}");
                assert_eq!([s1, s2], [ends[0] * one.length, ends[1] * two.length]);
            }
        }
        assert!(parallel < 80, "{parallel}");
    }

    #[test]
    fn special_segments_have_every_crossing_once() {
        let mut random = Random(17);
        let latitudes = [-90.0, -45.0, 0.0, 1e-9, 30.0, 90.0];
        let longitudes = [0.0, 1e-9, 60.0, 180.0, -180.0, 360.0];
        let mut common = 0;
        for _ in 0..40_000 {
            let x: [f64; 8] = core::array::from_fn(|i| {
                let at = random.between(0.0, 6.0) as usize;
                [latitudes, longitudes][i % 2][at]
            });
            let ends = [[x[0], x[1]], [x[2], x[3]], [x[4], x[5]], [x[6], x[7]]];
            let all = all_crossings::<FEW>(BODY, x);
            let hits = &all.list[..all.count];
            assert_eq!(
                all.list[0].map(f64::to_bits),
                single(Segments::<FEW>(BODY), x).map(f64::to_bits)
            );
            for (i, a) in hits.iter().enumerate() {
                for b in &hits[..i] {
                    let same = (a[2] - b[2]).abs().max((a[3] - b[3]).abs());
                    assert!(same > 1e-3, "{x:?}: {hits:?}");
                }
            }
            let (Some((one, _)), Some((two, _))) = (
                Track::between::<FEW>(BODY, ends[0], ends[1]),
                Track::between::<FEW>(BODY, ends[2], ends[3]),
            ) else {
                assert_eq!(all.count, 0);
                continue;
            };
            let ([s1, c1], [s2, c2]) = (one.azimuth, two.azimuth);
            if (s1 * c2 - c1 * s2).abs() < 1.001 * PARALLEL {
                continue;
            }
            for (p, at1) in [(ends[0], 0.0), (ends[1], one.length)] {
                for (q, at2) in [(ends[2], 0.0), (ends[3], two.length)] {
                    if p[0] == q[0] && p[0].abs() != 90.0 && ang_diff(p[1], q[1]) == 0.0 {
                        let y = [p[0], wrapped(p[1]), at1, at2];
                        assert_eq!(
                            hits.iter().filter(|x| **x == y).count(),
                            1,
                            "{x:?}: {hits:?}"
                        );
                        common += 1;
                    }
                }
            }
        }
        assert!(common > 3_000, "{common}");
    }

    #[test]
    fn segments_that_only_touch() {
        let mut random = Random(13);
        for i in 0..2000 {
            // The second segment starts on the first one, or beyond its end
            let p = [random.between(-80.0, 80.0), random.between(-180.0, 180.0)];
            let azi = random.between(-180.0, 180.0);
            let length = 10f64.powf(random.between(1.0, 6.0));
            let q = ahead(p[0], p[1], azi, length);
            let part = [0.5, 1.0, 1.01][i % 3];
            let r = ahead(p[0], p[1], azi, part * length);
            let side = azi + random.between(30.0, 150.0);
            let s = ahead(r[0], r[1], side, length);
            let x = [p[0], p[1], q[0], q[1], r[0], r[1], s[0], s[1]];
            let [_, _, s1, s2] = single(Segments::<FEW>(BODY), x);
            if part > 1.0 {
                assert!(s1.is_nan(), "{x:?}: {s1}");
            } else {
                assert!((s1 - part * length).abs() <= 2e-7, "{x:?}: {s1}");
                assert!((0.0..=1e-7).contains(&s2), "{x:?}: {s2}");
            }
        }
        // Half revolutions that touch each other at both ends
        let hits = all_crossings::<FEW>(BODY, [0.0, 0.0, 20.0, 180.0, 20.0, -180.0, 0.0, 0.0]);
        assert_eq!(hits.count, 2);
        assert_eq!(hits.list[0][..2], [0.0, 0.0]);
        assert_eq!(hits.list[1][..2], [20.0, -180.0]);
        // A segment that leaves a pole follows the meridian of its other end
        let y = single(
            Segments::<FEW>(BODY),
            [90.0, 77.0, 0.0, 30.0, 50.0, 20.0, 50.0, 40.0],
        );
        assert_eq!(y[..2], [50.0, 30.0]);
        let ways = [
            rhumb_distance_scalar(90.0, 30.0, 50.0, 30.0),
            rhumb_distance_scalar(50.0, 20.0, 50.0, 30.0),
        ];
        assert!((y[2] - ways[0]).abs() <= 4e-9 && (y[3] - ways[1]).abs() <= 4e-9);
        // Very small segments
        let tiny = 1e-160;
        let y = single(
            Segments::<FEW>(BODY),
            [0.0, 0.0, tiny, tiny, tiny, 0.0, 0.0, tiny],
        );
        assert!(y.iter().all(|x| x.is_finite() && *x <= 1e-150), "{y:?}");
    }

    #[test]
    fn all_instruction_sets_and_single_calls_agree() {
        let mut random = Random(6);
        let mut lines = Vec::new();
        let mut segments = Vec::new();
        for i in 0..600 {
            let p = random.point(0, [0.0; 2]);
            let [q, r, s] = [(); 3].map(|()| random.point(i, p));
            let azi = random.between(-360.0, 360.0);
            let turn = if i % 5 == 0 { 1e-6 } else { 360.0 };
            let other = azi + random.between(0.0, turn);
            lines.push([p[0], p[1], azi, q[0], q[1], other]);
            lines.push([
                p[0],
                p[1],
                90.0 + 1e-3 * azi,
                q[0],
                q[1],
                90.0 - 1e-3 * other,
            ]);
            segments.push([p[0], p[1], r[0], r[1], q[0], q[1], s[0], s[1]]);
        }
        for bad in [f64::NAN, f64::INFINITY, 91.0, 1e300, 90.0, 0.0] {
            for i in 0..8 {
                if i < 6 {
                    let mut x = lines[i];
                    x[i] = bad;
                    lines.push(x);
                }
                let mut x = segments[i];
                x[i] = bad;
                segments.push(x);
            }
        }
        everywhere(Nearest::<FEW>(BODY), &lines);
        let hits = everywhere(Segments::<FEW>(BODY), &segments);
        assert!(hits.iter().filter(|x| x[0].is_finite()).count() > 50);
        for f in [0.01, 0.0, -0.01] {
            let body = Spheroid::new(1.0, f);
            everywhere(Nearest::<ORDER>(&body), &lines[..200]);
            everywhere(Segments::<ORDER>(&body), &segments[..200]);
        }
    }
}
