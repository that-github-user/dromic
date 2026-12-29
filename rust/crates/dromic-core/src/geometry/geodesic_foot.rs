//! The point of a WGS84 geodesic next to a given point, from two samples and without iteration.
//!
//! At the foot, the geodesic to the given point is perpendicular to the first one. On the auxiliary
//! sphere both are great circles that meet at a right angle, see [`super::geodesic_lines`]. Let `omega`
//! be the difference of the longitudes of the base point and the given point on the sphere, measured
//! over the foot. The right triangle is an elementary function of `omega`, and the difference of the
//! longitudes on the ellipsoid is
//!
//! ```text
//! lambda(omega) = omega - Gamma(omega),
//! Gamma = e^2 (S int d sigma / (1 + w) + S' int d chi / (1 + w)),
//! ```
//!
//! with the arc `sigma` from the base point to the foot, the arc `chi` from the foot to the given
//! point, and `S = cos(beta) sin(alpha)` and `S' = cos(beta) cos(alpha)` at the foot. The slope has a
//! closed form as well,
//!
//! ```text
//! d lambda / d omega = M w / cos(chi),
//! ```
//!
//! with the geodesic scale `M` of the way from the foot to the given point and `w` at the foot.
//!
//! - **First sample**, `omega = lambda_13`. Its value and its slope, and the leading term of the
//!   curvature, give `omega_0`.
//! - **Second sample**, `omega_0`. The first and the second variation remove the gap
//!   `delta = Gamma(omega_0) - (omega_0 - lambda_13)` that is left. Both distances follow from this
//!   sample.
//!
//! The problem is singular if the given point is a focal point of the geodesic, which happens only
//! next to the poles of its great circle, a quarter of a revolution away. Let `rho` be the distance to
//! the next pole in the Mercator plane of the sphere. A third sample is taken for `rho < 0.4`. For
//! `rho < 0.1` fixed samples of the distance itself replace the formulas ([`Scan`]).

use core::f64::consts::PI;

use crate::constants::{DEG2RAD, RAD2DEG, WGS84_F};
use crate::geodesic::inverse_samples::{
    ArcIntegral, InverseSeries, Point, direction_simd, distance_simd, first, rotation, single_point,
};
use crate::geodesic::scalar::{geodesic_distance_scalar, geodesic_inverse_full_scalar};
use crate::geometry::geodesic_lines::{
    Along, Arc, Direction, Line, MANY_TURNS, SERIES, Separation, arcsin_small, coincident, linear,
};
use crate::geometry::lanes::{Lanes, attempt, single};
use crate::math::{ang_diff, canon_zero, rem360_ieee};
use crate::simd::math::{atan2d_lat_simd, atan2d_simd, sincos_rad_simd};
use crate::simd::{SimdF64, SimdKernel, dispatch, dispatch_single};

/// Integral of `e'^2 z / (1 + e'^2 z)^(1/2)` with an error of about `1e-9`.
pub(super) const ROUGH_REDUCED: ArcIntegral = {
    let ep2 = InverseSeries::WGS84.ep2;
    ArcIntegral::from_powers(
        [
            0.0,
            ep2,
            -0.5 * ep2 * ep2,
            0.375 * ep2 * ep2 * ep2,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        2,
    )
};
/// Two samples are sufficient for a distance of 0.4 from the pole of the geodesic in the Mercator
/// plane, and three for a distance of 0.1. These are the fourth powers.
const FAR: f64 = 0.0256;
const NOT_FOCAL: f64 = 0.0001;

/// A segment of a geodesic.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Leg<S> {
    pub(crate) p1: Point<S>,
    pub(crate) p2: Point<S>,
    /// Sine and cosine of the azimuth at the first point
    pub(crate) azimuth: [S; 2],
    pub(crate) length: S,
}

impl<S: SimdF64> Leg<S> {
    /// The same segment in all lanes.
    #[inline(always)]
    fn splat(leg: &Leg<f64>) -> Self {
        Self {
            p1: Point::splat(&leg.p1),
            p2: Point::splat(&leg.p2),
            azimuth: [S::splat(leg.azimuth[0]), S::splat(leg.azimuth[1])],
            length: S::splat(leg.length),
        }
    }
}

/// The right triangle of one sample.
#[derive(Copy, Clone)]
struct Triangle<S> {
    /// Sine and cosine of the arc `sigma` along the geodesic, and of the arc `chi`, positive to the
    /// right
    sin1: S,
    cos1: S,
    sin2: S,
    cos2: S,
    /// Tangent of `chi`, or `sin(chi)` if the foot is not determined
    tan2: S,
    /// `sin(beta)` and `cos(beta) cos(alpha)` at the foot
    s: S,
    g: S,
    /// `cos(beta) cos(alpha)` of the perpendicular at the given point
    g3: S,
    /// `S^2 + s^2 = cos(alpha_0)^2` of the perpendicular
    chi: S,
}

/// The geodesic through the base point, and the given point.
struct Problem<S> {
    line: Line<S>,
    s3: S,
    z3: S,
    /// `cos(beta_3)^2`
    c2: S,
    /// Sine of `chi`, `cos(chi)` times the sine and the cosine of `sigma`, as linear functions of
    /// `sin(omega)` and `1 - cos(omega)`
    right: [S; 3],
    ahead: [S; 3],
    up: [S; 3],
    sin: S,
    versine: S,
}

/// The two distances in meters, and the arc along the geodesic.
struct Foot<S: SimdF64> {
    right: S,
    along: S,
    sigma: S,
    /// Next to a pole of the geodesic, and far enough from it for two samples
    focal: S::Mask,
    far: S::Mask,
}

impl<S: SimdF64> Problem<S> {
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn new(line: Line<S>, base: &Point<S>, p: &Point<S>) -> Self {
        let sep = Separation::new(base, p);
        let zero = S::splat(0.0);
        let (sa, ca) = (line.sa, line.ca);
        let sc = base.s.mul(p.c);
        let cc = base.c.mul(p.c);
        Self {
            line,
            s3: p.s,
            z3: p.s.mul(p.s),
            c2: p.c.mul(p.c),
            right: [sep.near.mul(sa).neg(), p.c.mul(ca), sc.mul(sa).neg()],
            ahead: [sep.near.mul(ca), p.c.mul(sa), sc.mul(ca)],
            up: [base.s.fma(p.s, cc), zero, cc.neg()],
            sin: sep.sin,
            versine: sep.versine,
        }
    }

    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn triangle(&self, sin: S, versine: S) -> Triangle<S> {
        let sin2 = linear(&self.right, sin, versine);
        let ahead = linear(&self.ahead, sin, versine);
        let up = versine.fma(self.up[2], self.up[0]);
        let cos2 = ahead.fma(ahead, up.mul(up)).sqrt();
        // A pole of the geodesic has the same distance from all of its points
        let pole = cos2.cmp_eq(S::splat(0.0));
        let one = S::splat(1.0);
        let inv = one.div(S::select(pole, one, cos2));
        let (sin1, cos1) = (ahead.mul(inv), S::select(pole, one, up.mul(inv)));
        let (s, g) = self.line.at(sin1, cos1);
        let sin0 = self.line.sin0;
        Triangle {
            sin1,
            cos1,
            sin2,
            cos2,
            tan2: sin2.mul(inv),
            s,
            g,
            g3: s.fma(sin2, sin0.mul(cos2)).neg(),
            chi: s.fma(s, sin0.mul(sin0)),
        }
    }

    /// `1 / (1 - Gamma')`, from `integral` of `e'^2 z / (1 + e'^2 z)^(1/2)` along the perpendicular.
    #[inline(always)]
    fn stretch(&self, t: &Triangle<S>, integral: S) -> S {
        let one = S::splat(1.0);
        let less = |z: S| {
            // 1 - w
            let y = S::splat(SERIES.e2).mul(one.sub(z));
            let c = y.fma(
                y.fma(S::splat(5.0 / 128.0), S::splat(1.0 / 16.0)),
                S::splat(0.125),
            );
            y.mul(y.fma(c, S::splat(0.5)))
        };
        let ss = t.s.mul(self.s3);
        let sum = less(t.s.mul(t.s))
            .mul(self.line.sin0.mul(t.g3))
            .fnmadd(one, less(self.z3).mul(ss));
        let gap = S::splat(SERIES.f1).mul(t.s.mul(t.g3)).fma(integral, sum);
        let whole = t.chi.mul(t.cos2);
        // Along the equator, w = 1 - f everywhere
        let equator = whole.cmp_eq(S::splat(0.0));
        let (num, den) = (
            S::select(equator, one, whole),
            S::select(equator, S::splat(1.0 - WGS84_F), whole.sub(gap)),
        );
        num.div(den)
    }

    /// The foot from two samples or from three, after a number of revolutions.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn foot<const THREE: bool>(&self, turns: S) -> Foot<S> {
        let (zero, one, half) = (S::splat(0.0), S::splat(1.0), S::splat(0.5));
        let e2 = S::splat(SERIES.e2);
        let line = &self.line;
        let sin0 = line.sin0;

        // First sample
        let o = self.triangle(self.sin, self.versine);
        let arc1 = Arc::new(o.sin1, o.cos1, turns);
        let arc2 = Arc::new(o.sin2, o.cos2, zero);
        let (z, zg, z3g) = (o.s.mul(o.s), o.s.mul(sin0), self.s3.mul(o.g3));
        let rough = |table: &ArcIntegral| {
            // Along the perpendicular
            let (a, h) = (&table.a, &table.h);
            let low = o.chi.fma(S::splat(2.0 * h[1][0]), S::splat(2.0 * h[0][0]));
            let high = S::splat(2.0 * h[0][1]);
            let mean = o
                .chi
                .fma(o.chi.fma(S::splat(a[2]), S::splat(a[1])), S::splat(a[0]));
            let ends = zg.fma(high.fma(z, low), z3g.mul(high.fma(self.z3, low)));
            mean.fmsub(arc2.sigma, ends)
        };
        let gamma = e2.mul(sin0.fma(
            line.rough(arc1.sigma, o.s, o.g),
            o.g.mul(rough(&SERIES.slope)),
        ));
        let u = self.stretch(&o, rough(&ROUGH_REDUCED));
        // The derivatives of sigma, and the second derivative of S sigma + S' chi
        let tan = o.tan2;
        let d1 = o.s.fma(tan, sin0);
        let d2 = o.g.mul(d1.fma(tan, o.s.mul(tan.fma(tan, one))));
        let bend = arc2
            .sigma
            .mul(o.g.mul(d1).fma(d1, o.s.mul(d2)))
            .fnmadd(one, sin0.mul(d2));
        let bend = S::splat(3.0).mul(o.g.mul(o.s)).fnmadd(d1, bend);
        let step = gamma.mul(u);
        let mut v = S::splat(0.25 * SERIES.e2)
            .mul(bend)
            .mul(u)
            .fma(step.mul(step), step);

        // Next samples
        let cosine = one.sub(self.versine);
        let mut left = if THREE { 2 } else { 1 };
        loop {
            left -= 1;
            let (sv, vv) = rotation(v);
            let sin = self.sin.add(cosine.fmsub(sv, self.sin.mul(vv)));
            let versine = self.versine.add(self.sin.fma(sv, cosine.mul(vv)));
            let n = self.triangle(sin, versine);
            let (arc1, arc2) = if THREE {
                (
                    Arc::new(n.sin1, n.cos1, zero).beside(arc1.sigma),
                    Arc::new(n.sin2, n.cos2, zero),
                )
            } else {
                (
                    arc1.plus(arcsin_small(n.sin1.fmsub(o.cos1, n.cos1.mul(o.sin1)))),
                    arc2.plus(arcsin_small(n.sin2.fmsub(o.cos2, n.cos2.mul(o.sin2)))),
                )
            };
            let (chi, chi2) = (n.chi, n.chi.mul(n.chi));
            let back = sin0.neg();
            let along =
                |table: &ArcIntegral, mean: S| Along::new(table, mean, chi, chi2, n.s, back);
            let table = &SERIES.longitude;
            let gamma2 = e2
                .mul(n.g)
                .mul(along(table, table.mean(chi, chi2)).to(arc2.sigma, self.s3, n.g3));
            let gamma1 = line.gamma(arc1.sigma, n.s, n.g);
            let delta = gamma1.add(gamma2).sub(v);
            let table = &SERIES.reduced;
            let u = self.stretch(
                &n,
                along(table, table.mean(chi, chi2)).to(arc2.sigma, self.s3, n.g3),
            );
            let gap = u.mul(delta);
            if left > 0 {
                v = v.add(gap);
                continue;
            }

            // First and second variation
            let tan = n.tan2;
            let d1 = n.s.fma(tan, sin0);
            let d2 = n.g.mul(d1.fma(tan, n.s.mul(tan.fma(tan, one))));
            let shift = d1.mul(gap);
            let w = {
                let y = e2.mul(n.s.fnmadd(n.s, one));
                y.fnmadd(
                    y.fma(y.fma(S::splat(1.0 / 16.0), S::splat(0.125)), half),
                    one,
                )
            };
            let more1 = w.mul(half.mul(d2).fma(gap.mul(gap), shift));
            let more2 = n.g.fma(delta, half.mul(n.s).mul(shift).mul(delta).neg());
            let table = &SERIES.length;
            let a = &table.a;
            let mean = chi.mul(chi2.fma(
                chi2.fma(S::splat(a[5]), chi.fma(S::splat(a[4]), S::splat(a[3]))),
                chi.fma(S::splat(a[2]), S::splat(a[1])),
            ));
            let rest = along(table, mean).to(arc2.sigma, self.s3, n.g3);
            let quarter = {
                let c = o.cos2.mul(o.cos2);
                c.mul(c)
            };
            let size = self.c2.mul(line.chi);
            return Foot {
                right: arc2.meters(more2.add(n.g.fnmadd(gamma2, rest))),
                along: line.length(&arc1, n.s, n.g, gamma1, more1),
                sigma: arc1.sigma,
                focal: quarter.cmp_lt(S::splat(NOT_FOCAL).mul(size)),
                far: quarter.cmp_ge(S::splat(FAR).mul(size)),
            };
        }
    }
}

/// Distances from a segment to a point, `right` of the segment and `along` it. The mask holds the lanes
/// that are complete.
#[inline(always)]
fn cross_track_simd<S: SimdF64>(leg: &Leg<S>, p: &Point<S>, clamp: bool) -> ([S; 2], S::Mask) {
    let zero = S::splat(0.0);
    let line = Line::new(leg.p1.s, leg.p1.c, leg.azimuth[0], leg.azimuth[1]);
    let problem = Problem::new(line, &leg.p1, p);
    let foot = problem.foot::<false>(zero);
    let (mut right, mut along) = (foot.right, foot.along);
    if !S::all_true(foot.far) {
        let other = problem.foot::<true>(zero);
        right = S::select(foot.far, right, other.right);
        along = S::select(foot.far, along, other.along);
    }
    let end = leg.length;
    let mut good = S::mask_and(
        S::mask_not(foot.focal),
        S::mask_and(
            along.abs().cmp_le(S::splat(HALF_WAY)),
            leg.p1
                .lon
                .abs()
                .max(leg.p2.lon.abs())
                .max(p.lon.abs())
                .cmp_le(S::splat(MANY_TURNS)),
        ),
    );
    if clamp {
        let inside = S::mask_and(along.cmp_ge(zero), along.cmp_le(end));
        if !S::all_true(inside) {
            // The nearer end of the segment
            let (d1, known1) = distance_simd(&leg.p1, p, SERIES);
            let (d2, known2) = distance_simd(&leg.p2, p, SERIES);
            let nearer = d1.cmp_le(d2);
            let side = S::select(right.cmp_eq(zero), S::splat(1.0), right);
            let distance = S::select(nearer, d1, d2).copysign(side);
            right = S::select(inside, right, distance);
            along = S::select(inside, along, S::select(nearer, zero, end));
            good = S::mask_and(good, S::mask_or(inside, S::mask_and(known1, known2)));
        }
    }
    // The ends of the segment themselves
    let at_end = coincident(&leg.p2, p);
    let at_start = coincident(&leg.p1, p);
    right = S::select(S::mask_or(at_start, at_end), zero, right);
    along = S::select(at_start, zero, S::select(at_end, end, along));
    ([right.add(zero), along.add(zero)], good)
}

/// Farther along the geodesic the foot may lie in the other direction as well.
const HALF_WAY: f64 = 19_800_000.0;

/// Cross-track and along-track distance of points from one segment.
#[derive(Copy, Clone)]
pub(crate) struct FromLeg {
    pub(crate) leg: Leg<f64>,
    pub(crate) clamp: bool,
}

impl Lanes<2, 2> for FromLeg {
    #[inline(always)]
    fn run<S: SimdF64>(&self, x: &[S; 2]) -> ([S; 2], S::Mask) {
        let leg = Leg::splat(&self.leg);
        let p = Point::new(x[0], x[1], SERIES);
        cross_track_simd(&leg, &p, self.clamp)
    }

    #[cold]
    #[inline(never)]
    fn rest(&self, [lat, lon]: [f64; 2]) -> [f64; 2] {
        if !(lat.abs() <= 90.0 && lon.is_finite()) {
            return [f64::NAN; 2];
        }
        let lon = if lon.abs() > MANY_TURNS {
            let lon = rem360_ieee(lon);
            if let Some(x) = attempt(*self, [lat, lon]) {
                return x;
            }
            lon
        } else {
            lon
        };
        let leg = &self.leg;
        let coincident =
            |q: &Point<f64>| lat == q.lat && (lat.abs() == 90.0 || ang_diff(q.lon, lon) == 0.0);
        if coincident(&leg.p1) {
            return [0.0, 0.0];
        }
        if coincident(&leg.p2) {
            return [0.0, leg.length];
        }
        let p = single_point(lat, lon, SERIES);
        let [right, along] = match dispatch_single(BothWays { leg, p: &p }) {
            Some(x) => x,
            None if self.clamp => {
                // Next to a pole of the geodesic, the segment can have a nearest point of its own
                let (p1, p2) = (&leg.p1, &leg.p2);
                let all = geodesic_inverse_full_scalar(p1.lat, p1.lon, p2.lat, p2.lon);
                let [right, along] = nearest_on_curve(leg, &p, [0.0, all.3 * DEG2RAD], 0.0);
                [right, along.max(0.0).min(leg.length)]
            }
            None => nearest_on_curve(leg, &p, [-PI, PI], 0.02),
        };
        if !self.clamp || (0.0..=leg.length).contains(&along) {
            return [canon_zero(right), canon_zero(along)];
        }
        clamped([&leg.p1, &leg.p2], leg.length, &p, right)
    }
}

/// The distances from the nearer end of a segment, on the given side.
pub(super) fn clamped(ends: [&Point<f64>; 2], length: f64, p: &Point<f64>, right: f64) -> [f64; 2] {
    let [d1, d2] = ends.map(|q| geodesic_distance_scalar(q.lat, q.lon, p.lat, p.lon));
    let side = if right == 0.0 { 1.0 } else { right };
    if d1 <= d2 {
        [canon_zero(d1.copysign(side)), 0.0]
    } else {
        [canon_zero(d2.copysign(side)), length]
    }
}

/// The nearest point after at most half a revolution in both directions. There is none for a point
/// next to a pole of the geodesic.
struct BothWays<'a> {
    leg: &'a Leg<f64>,
    p: &'a Point<f64>,
}

impl SimdKernel for BothWays<'_> {
    type Output = Option<[f64; 2]>;

    #[inline(always)]
    fn run<S: SimdF64>(self) -> Self::Output {
        let leg = Leg::<S>::splat(self.leg);
        let line = Line::new(leg.p1.s, leg.p1.c, leg.azimuth[0], leg.azimuth[1]);
        let problem = Problem::new(line, &leg.p1, &Point::splat(self.p));
        let one = problem.foot::<true>(S::splat(0.0));
        if S::any_true(one.focal) {
            return None;
        }
        let mut best = [first(one.right), first(one.along)];
        let sigma = first(one.sigma);
        if sigma.abs() > PI {
            // On an ellipsoid the geodesic is not closed. Next to its far end both ways are possible.
            let other = problem.foot::<true>(S::splat(-1f64.copysign(sigma)));
            if first(other.right).abs() < best[0].abs() {
                best = [first(other.right), first(other.along)];
            }
        }
        Some(best)
    }
}

/// A curve with the arc on the auxiliary sphere as its parameter.
pub(super) trait Curve: Copy {
    /// The points of the curve, and sine and cosine of its azimuth there.
    fn at<S: SimdF64>(&self, t: S) -> (Point<S>, S, S);

    /// Length in meters from the first point.
    fn length(&self, t: f64) -> f64;
}

impl Curve for Leg<f64> {
    #[inline(always)]
    fn at<S: SimdF64>(&self, t: S) -> (Point<S>, S, S) {
        let one = S::splat(1.0);
        let leg = Leg::<S>::splat(self);
        let line = Line::new(leg.p1.s, leg.p1.c, leg.azimuth[0], leg.azimuth[1]);
        let (sin, cos) = sincos_rad_simd(t);
        let (s, g) = line.at(sin, cos);
        let x = line.c.fmsub(cos, line.s.mul(line.ca).mul(sin));
        let y = line.sa.mul(sin);
        let c = x.fma(x, y.mul(y)).sqrt();
        let gamma = line.gamma(t, s, g);
        let w = S::splat(SERIES.e2)
            .mul(s.fnmadd(s, one))
            .fnmadd(one, one)
            .sqrt();
        let point = Point {
            lat: atan2d_lat_simd(s, S::splat(SERIES.f1).mul(c)),
            lon: leg
                .p1
                .lon
                .add(gamma.fnmadd(S::splat(RAD2DEG), atan2d_simd(y, x))),
            s,
            c,
            excess: w.fmsub(S::splat(1.0 / SERIES.f1), one),
        };
        let inv = one.div(c.max(S::splat(1e-300)));
        (point, line.sin0.mul(inv), g.mul(inv))
    }

    fn length(&self, t: f64) -> f64 {
        dispatch_single(LengthTo { leg: self, t })
    }
}

/// Length of a geodesic up to an arc in radians.
struct LengthTo<'a> {
    leg: &'a Leg<f64>,
    t: f64,
}

impl SimdKernel for LengthTo<'_> {
    type Output = f64;

    #[inline(always)]
    fn run<S: SimdF64>(self) -> f64 {
        let leg = Leg::<S>::splat(self.leg);
        let line = Line::new(leg.p1.s, leg.p1.c, leg.azimuth[0], leg.azimuth[1]);
        let t = S::splat(self.t);
        let (sin, cos) = sincos_rad_simd(t);
        let (s, g) = line.at(sin, cos);
        let arc = Arc::new(sin, cos, S::splat(0.0)).beside(t);
        let gamma = line.gamma(t, s, g);
        first(line.length(&arc, s, g, gamma, S::splat(0.0)))
    }
}

/// The distance in meters with its sign, positive to the right of the curve, and its derivative, the
/// negative cosine of the angle between the curve and the geodesic to the point.
#[derive(Copy, Clone, Default)]
struct Look {
    t: f64,
    distance: f64,
    slope: f64,
}

/// Samples of the distance between a curve and a point.
struct Scan<'a, C> {
    curve: &'a C,
    p: &'a Point<f64>,
    out: &'a mut [Look],
}

impl<C: Curve> SimdKernel for Scan<'_, C> {
    type Output = ();

    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let p = Point::<S>::splat(self.p);
        for out in self.out.chunks_mut(S::LANES) {
            let mut t = [0.0; 8];
            for (t, x) in t.iter_mut().zip(&*out) {
                *t = x.t;
            }
            let (foot, sa, ca) = self.curve.at(S::load_unaligned(&t));
            let (sb, cb, length, _) = direction_simd(&foot, &p, SERIES);
            let slope = sa.fma(sb, ca.mul(cb)).neg();
            let side = ca.fmsub(sb, sa.mul(cb));
            let (mut x, mut y) = ([0.0; 8], [0.0; 8]);
            length.copysign(side).store_unaligned(&mut x);
            slope.store_unaligned(&mut y);
            for (i, out) in out.iter_mut().enumerate() {
                (out.distance, out.slope) = (x[i], y[i]);
            }
        }
    }
}

/// Samples of the first scan and of the second one.
const COARSE: usize = 42;
const FINE: usize = 16;
/// Samples for the last step.
const LAST: usize = 8;

/// Distances to the right of a curve and along it for the point between two parameters that is nearest
/// to `p`. If the distance has no minimum there, the search goes on by `more` in both directions.
///
/// The derivative of the distance is known at all samples. Two scans find an interval where it
/// changes its sign. There the quotient of two sums over eight samples gives the zero.
#[cold]
#[inline(never)]
pub(super) fn nearest_on_curve<C: Curve>(
    curve: &C,
    p: &Point<f64>,
    [from, to]: [f64; 2],
    more: f64,
) -> [f64; 2] {
    let scan = |out: &mut [Look]| dispatch(Scan { curve, p, out });
    let mut coarse = looks::<COARSE>(from - more, to + more);
    let mut t = [0.0; COARSE - 2];
    spread(&mut t, from, to);
    for (x, t) in coarse[1..].iter_mut().zip(t) {
        x.t = t;
    }
    scan(&mut coarse);

    // Every minimum that can be the smallest one
    let estimate = |a: &Look, b: &Look| {
        let part = a.slope / (a.slope - b.slope);
        a.distance.abs() + 0.5 * SERIES.a * (b.t - a.t) * a.slope * part
    };
    let falls = |a: &Look, b: &Look| a.slope < 0.0 && b.slope >= 0.0;
    let smallest = |samples: &[Look]| {
        samples
            .windows(2)
            .filter(|w| falls(&w[0], &w[1]))
            .map(|w| estimate(&w[0], &w[1]))
            .fold(f64::INFINITY, f64::min)
    };
    let inner = &coarse[1..COARSE - 1];
    let mut best = inner[0];
    for x in inner {
        if x.distance.abs() < best.distance.abs() {
            best = *x;
        }
    }
    let (samples, smallest) = match smallest(inner) {
        x if x < f64::INFINITY => (inner, x),
        _ => (&coarse[..], smallest(&coarse)),
    };
    for w in samples.windows(2) {
        if !(falls(&w[0], &w[1]) && estimate(&w[0], &w[1]) < smallest + 2e4) {
            continue;
        }
        let mut fine = looks::<FINE>(w[0].t, w[1].t);
        scan(&mut fine);
        for w in fine.windows(2) {
            if !falls(&w[0], &w[1]) {
                continue;
            }
            let (middle, half) = (0.5 * (w[0].t + w[1].t), 0.5 * (w[1].t - w[0].t));
            let mut last = [Look::default(); LAST];
            for (x, [t, _]) in last.iter_mut().zip(&NODES) {
                x.t = half * *t + middle;
            }
            scan(&mut last);
            let mut found = [Look {
                t: half * quotient(&last.map(|x| x.slope)) + middle,
                ..Look::default()
            }];
            scan(&mut found);
            let [found] = found;
            if found.distance.abs() <= best.distance.abs() {
                best = found;
            }
        }
    }
    [best.distance, curve.length(best.t)]
}

/// Equally spaced parameters, the ends included.
fn looks<const N: usize>(from: f64, to: f64) -> [Look; N] {
    let mut t = [0.0; N];
    spread(&mut t, from, to);
    t.map(|t| Look {
        t,
        ..Look::default()
    })
}

/// Equally spaced numbers, the ends included.
pub(super) fn spread(out: &mut [f64], from: f64, to: f64) {
    let step = (to - from) / (out.len() - 1) as f64;
    for (i, x) in out.iter_mut().enumerate() {
        *x = from + step * i as f64;
    }
}

/// The zero of a function in `-1 <= t <= 1` from its values at [`NODES`].
pub(super) fn quotient(values: &[f64; LAST]) -> f64 {
    let (mut top, mut bottom) = (0.0, 0.0);
    for (x, [t, weight]) in values.iter().zip(&NODES) {
        if *x == 0.0 {
            return *t;
        }
        top += weight * t / x;
        bottom += weight / x;
    }
    (top / bottom).clamp(-1.0, 1.0)
}

/// Chebyshev points `cos(theta_j)` with `theta_j = (2j + 1) pi / 16`, and weights
/// `(-1)^j sin(theta_j)`.
pub(super) const NODES: [[f64; 2]; LAST] = [
    [0.980_785_280_403_230_4, 0.195_090_322_016_128_28],
    [0.831_469_612_302_545_2, -0.555_570_233_019_602_2],
    [0.555_570_233_019_602_2, 0.831_469_612_302_545_2],
    [0.195_090_322_016_128_28, -0.980_785_280_403_230_4],
    [-0.195_090_322_016_128_28, 0.980_785_280_403_230_4],
    [-0.555_570_233_019_602_2, -0.831_469_612_302_545_2],
    [-0.831_469_612_302_545_2, 0.555_570_233_019_602_2],
    [-0.980_785_280_403_230_4, -0.195_090_322_016_128_28],
];

/// Cross-track and along-track distance of a point from a segment, both given by coordinates.
#[derive(Copy, Clone)]
pub(crate) struct CrossTrack {
    pub(crate) clamp: bool,
}

impl Lanes<6, 2> for CrossTrack {
    #[inline(always)]
    fn run<S: SimdF64>(&self, x: &[S; 6]) -> ([S; 2], S::Mask) {
        let p1 = Point::new(x[0], x[1], SERIES);
        let p2 = Point::new(x[2], x[3], SERIES);
        let p = Point::new(x[4], x[5], SERIES);
        let (sin, cos, length, known) = direction_simd(&p1, &p2, SERIES);
        let leg = Leg {
            p1,
            p2,
            azimuth: [sin, cos],
            length,
        };
        let (y, good) = cross_track_simd(&leg, &p, self.clamp);
        (y, S::mask_and(good, known))
    }

    #[cold]
    #[inline(never)]
    fn rest(&self, x: [f64; 6]) -> [f64; 2] {
        let Some(leg) = Leg::between([x[0], x[1]], [x[2], x[3]]) else {
            return [f64::NAN; 2];
        };
        // The segment may have been the reason, for example if its ends are nearly antipodal
        single(
            FromLeg {
                leg,
                clamp: self.clamp,
            },
            [x[4], x[5]],
        )
    }
}

/// Sine and cosine of the azimuth, and the length, of a segment.
#[derive(Copy, Clone)]
struct Ahead;

impl Lanes<4, 3> for Ahead {
    #[inline(always)]
    fn run<S: SimdF64>(&self, x: &[S; 4]) -> ([S; 3], S::Mask) {
        let p = Point::new(x[0], x[1], SERIES);
        let q = Point::new(x[2], x[3], SERIES);
        let (sin, cos, length, known) = direction_simd(&p, &q, SERIES);
        ([sin, cos, length], known)
    }

    #[cold]
    #[inline(never)]
    fn rest(&self, x: [f64; 4]) -> [f64; 3] {
        match Direction::between([x[0], x[1]], [x[2], x[3]]) {
            Some(d) => [d.azimuth[0], d.azimuth[1], d.length],
            None => [f64::NAN; 3],
        }
    }
}

impl Leg<f64> {
    /// The segment between two points, or `None` if they coincide or are not valid.
    pub(crate) fn between(p: [f64; 2], q: [f64; 2]) -> Option<Self> {
        if !(p[0].abs() <= 90.0 && q[0].abs() <= 90.0 && p[1].is_finite() && q[1].is_finite()) {
            return None;
        }
        let small = |lon: f64| {
            if lon.abs() > MANY_TURNS {
                rem360_ieee(lon)
            } else {
                lon
            }
        };
        let (p, q) = ([p[0], small(p[1])], [q[0], small(q[1])]);
        let [sin, cos, length] = single(Ahead, [p[0], p[1], q[0], q[1]]);
        (length > 0.0).then(|| Self {
            p1: single_point(p[0], p[1], SERIES),
            p2: single_point(q[0], q[1], SERIES),
            azimuth: [sin, cos],
            length,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use super::*;
    use crate::geodesic::scalar::geodesic_direct_scalar;
    use crate::geometry::lanes::testing::{Random, everywhere};

    /// The ends of a segment and a point. The results are the distance to the right of the segment and
    /// the one along it from quadruple precision.
    const EXACT: [([f64; 6], [f64; 2]); 12] = [
        (
            [36.85, -76.29, 50.11, -5.53, 45.2, -42.1],
            [500_924.164_850_895_64, 2_956_410.382_326_043],
        ),
        (
            [0.0, 0.0, 0.0, 10.0, 1.0, 5.0],
            [-110_574.388_557_798_8, 556_597.453_966_367_9],
        ),
        (
            [37.5, -122.4, 35.676_2, 139.650_3, 21.3, -157.8],
            [-2_919_634.558_895_322_5, 2_596_439.479_700_003_8],
        ),
        (
            [48.0, 11.0, 48.01, 11.02, 48.004, 11.005],
            [-133.676_713_399_589_46, 564.939_025_466_059_4],
        ),
        (
            [-10.0, 170.0, 20.0, -150.0, 60.0, 100.0],
            [-8_985_555.592_785_178, 9_180_531.492_653_64],
        ),
        (
            [0.0, 0.0, 0.5, 90.0, 88.0, 10.0],
            [-9_762_634.985_150_39, 2_580_368.192_142_47],
        ),
        (
            [0.3, 0.0, -0.4, 80.0, -89.2, 45.0],
            [9_884_129.719_283_009, 8_371_606.326_536_722_5],
        ),
        (
            [10.0, 20.0, 40.0, 20.0, 25.0, 22.0],
            [201_892.854_568_979_5, 1_661_689.165_494_305_3],
        ),
        (
            [0.0, 0.0, 10.0, 10.0, -30.0, -120.0],
            [-1_155_068.873_119_877_2, -12_923_595.834_569_113],
        ),
        (
            [-45.0, 60.0, -44.999_9, 60.000_1, -44.99, 60.02],
            [643.393_583_084_973_3, 1_818.854_478_493_217_4],
        ),
        (
            [89.5, 0.0, 89.4, 120.0, 89.9, 60.0],
            [-19_266.762_415_659_84, 47_420.030_710_190_986],
        ),
        (
            [30.0, 0.0, -29.9, 179.2, 5.0, 60.0],
            [3_046_102.741_084_396_4, 6_415_872.284_819_392],
        ),
    ];

    #[test]
    fn agrees_with_quadruple_precision() {
        for (x, [right, along]) in EXACT {
            let y = everywhere(CrossTrack { clamp: false }, &[x])[0];
            // The place of the foot is less certain far away from the geodesic
            let error = [(y[0] - right).abs(), (y[1] - along).abs() * scale(right)];
            assert!(error.iter().all(|e| *e <= 6e-9), "{x:?}: {error:?}");
            let leg = Leg::between([x[0], x[1]], [x[2], x[3]]).unwrap();
            let z = everywhere(FromLeg { leg, clamp: false }, &[[x[4], x[5]]])[0];
            assert_eq!(y, z, "{x:?}");
        }
    }

    fn scale(right: f64) -> f64 {
        (right / 6_371e3).cos().abs()
    }

    #[test]
    fn all_instruction_sets_and_single_calls_agree() {
        let mut random = Random(7);
        let mut x: Vec<[f64; 6]> = Vec::new();
        for i in 0..400 {
            let p = random.point(0, [0.0; 2]);
            let q = random.point(i, p);
            let r = random.point(i, p);
            x.push([p[0], p[1], q[0], q[1], r[0], r[1]]);
        }
        // Next to the poles of the geodesic, next to the antipode, and special points
        for i in 0..40 {
            let (e, f) = (random.between(-3.0, 3.0), random.between(-3.0, 3.0));
            x.push([e, 0.0, f, 70.0, 90.0 - e.abs(), f * i as f64]);
            x.push([e, 0.0, f - e, 179.8, random.between(-90.0, 90.0), 60.0 * f]);
        }
        for lat in [-90.0, 0.0, 1e-300, 45.0, 90.0] {
            for lon in [-180.0, 0.0, 90.0, 180.0, 540.0, 1e9] {
                x.push([0.0, 0.0, 0.0, 90.0, lat, lon]);
                x.push([45.0, lon, lat, 20.0, 10.0, 20.0]);
                x.push([lat, lon, 45.0, 20.0, lat, lon]);
                x.push([45.0, 20.0, lat, lon, lat, lon]);
            }
        }
        for bad in [f64::NAN, f64::INFINITY, 91.0] {
            for i in 0..6 {
                let mut y = x[i];
                y[i] = bad;
                x.push(y);
            }
        }
        for clamp in [false, true] {
            let all = everywhere(CrossTrack { clamp }, &x);
            for (x, y) in x.iter().zip(all) {
                let valid = x.iter().all(|x| x.is_finite())
                    && [x[0], x[2], x[4]].iter().all(|x| x.abs() <= 90.0)
                    && Leg::between([x[0], x[1]], [x[2], x[3]]).is_some();
                assert!(y.iter().all(|y| y.is_finite() == valid), "{x:?}: {y:?}");
            }
        }
    }

    /// Next to a pole of the geodesic, several of its points can have the smallest distance. The
    /// nearest point of a segment is not nearer than any other one.
    #[test]
    fn segments_next_to_their_poles() {
        let mut random = Random(12);
        for i in 0..400 {
            let p = random.point(0, [0.0; 2]).map(|x| 0.99 * x);
            let azi = random.between(0.0, 360.0);
            let length = random.between(1e6, 1.9e7);
            let end = geodesic_direct_scalar(p[0], p[1], azi, length);
            let middle = geodesic_direct_scalar(p[0], p[1], azi, random.between(0.0, length));
            let side = if i % 2 == 0 { 90.0 } else { -90.0 };
            let way = random.between(9.9e6, 1.01e7);
            let point = geodesic_direct_scalar(middle.0, middle.1, middle.2 + side, way);
            let x = [p[0], p[1], end.0, end.1, point.0, point.1];
            let [right, along] = everywhere(CrossTrack { clamp: true }, &[x])[0];
            for j in 0..=60 {
                let s = length * j as f64 / 60.0;
                let q = geodesic_direct_scalar(p[0], p[1], azi, s);
                let distance = geodesic_distance_scalar(q.0, q.1, point.0, point.1);
                assert!(right.abs() <= distance + 1e-7, "{x:?}: {right} {distance}");
            }
            let q = geodesic_direct_scalar(p[0], p[1], azi, along);
            let distance = geodesic_distance_scalar(q.0, q.1, point.0, point.1);
            assert!((right.abs() - distance).abs() <= 2e-8, "{x:?}: {right}");
        }
    }

    #[test]
    fn the_foot_is_the_nearest_point() {
        let mut random = Random(8);
        for i in 0..2000 {
            let p = random.point(0, [0.0; 2]);
            let [q, r] = [(); 2].map(|()| random.point(i, p));
            let x = [p[0], p[1], q[0], q[1], r[0], r[1]];
            let [right, along] = single(CrossTrack { clamp: false }, x);
            let leg = Leg::between(p, q).unwrap();
            let point = single_point(r[0], r[1], SERIES);
            let mut looks = [Look::default(); 40];
            for (j, look) in looks.iter_mut().enumerate() {
                look.t = -PI + 2.0 * PI * j as f64 / 39.0;
            }
            dispatch(Scan {
                curve: &leg,
                p: &point,
                out: &mut looks,
            });
            assert!(along.abs() <= 2.002e7, "{x:?}: {along}");
            // The geodesic is not closed. Half a revolution away, or next to its pole, a strand without
            // a foot can be a little nearer.
            if along.abs() > 1.8e7 || right.abs() > 8e6 {
                continue;
            }
            for look in looks {
                assert!(right.abs() <= look.distance.abs() + 1e-8, "{x:?}: {right}");
            }
        }
    }
}
