//! Crossings of two geodesics of WGS84 from two samples, without iteration.
//!
//! Every geodesic belongs to a great circle of the auxiliary sphere with the same reduced latitudes
//! `beta` and the same azimuths `alpha`. Two geodesics cross if their great circles cross and if both
//! ways to the crossing give the same longitude. Let `omega` be the difference of the longitudes of
//! the two given points on the sphere. The crossing of the great circles is an elementary function
//! of `omega`, and the difference of the longitudes on the ellipsoid is
//!
//! ```text
//! lambda(omega) = omega - Gamma(omega),   Gamma = e^2 (S_1 int d sigma / (1 + w) - S_2 int d sigma / (1 + w)),
//! ```
//!
//! with `S = cos(beta) sin(alpha)`, `w^2 = 1 - e^2 cos(beta)^2`, and the integrals along both
//! geodesics from the given points to the crossing. If the second geodesic turns about the axis, both
//! surfaces have the same angles at the crossing, their lengths there differ by the factor `w`, and
//! the parallel has the radius `a cos(beta)` on both. This gives the slope in closed form,
//!
//! ```text
//! d lambda / d omega = w(beta) at the crossing,   1 - f <= w <= 1,
//! ```
//!
//! for every pair of geodesics and every angle between them. Therefore two samples are enough:
//!
//! - **First sample**, `omega = lambda_12`. Its value, its slope, and the curvature of `Gamma`, which
//!   has a closed form as well, give `omega_0 = lambda_12 + v_0`.
//! - **Second sample**, `omega_0`. It is the crossing with a geodesic whose longitude is wrong by only
//!   `delta = Gamma(omega_0) - v_0`. The first variation moves it to its place,
//!   `d s_i = a cos(beta) cos(alpha_j) / sin(alpha_1 - alpha_2) delta`, and the second variation,
//!   which has a closed form as well, removes the next term.
//!
//! The error is of third order in `delta / kappa`, and `delta / kappa` itself is of third order in
//! `Gamma / kappa`. Here `kappa = |sin(alpha_1 - alpha_2)| / sqrt(1 - (S_1^2 + S_2^2) / 2)` with the
//! angle at the crossing, which is small if the geodesics are almost parallel. In this case the problem
//! starts from the points where both geodesics cross the equator, and a third sample is taken. Then
//! `|Gamma| <= pi f kappa`, however small the angle is.
//!
//! A small angle makes the place of the crossing uncertain, but both lengths have to lead to the same
//! point. If the sine of the angle is smaller than the distance of the given points, the second length
//! is therefore adapted to the first one ([`Lines::agree`]).

use core::f64::consts::{FRAC_PI_4, PI, TAU};

use crate::constants::RAD2DEG;
use crate::geodesic::inverse_samples::{
    ArcIntegral, DEGREE, InverseSeries, Point, difference, direction_simd, first, geodesic,
    quartic, rotation,
};
use crate::geodesic::scalar::{WGS84_GEOD, geodesic_inverse_scalar};
use crate::geometry::lanes::{Lanes, attempt};
use crate::math::{f_rint, rem360_ieee, sincosd};
use crate::simd::math::{
    arc_octant, atan2_rad_simd, atan2d_lat_simd, atan2d_simd, sin_deg_lean, sincos_deg_lean,
    sincos_deg_lean_sum, sincos_rad_simd,
};
use crate::simd::{SimdF64, SimdKernel, dispatch_single};

pub(super) const SERIES: &InverseSeries = &InverseSeries::WGS84;
/// A crossing with `|s1| + |s2|` below `pi b` is the nearest one (Karney 2024).
const NEAREST: f64 = 19_970_000.0;
/// Two samples are sufficient for `|Gamma| <= kappa / 32`, and three for `|Gamma| <= kappa / 4`.
const REGULAR: f64 = 1024.0;
const ALMOST_REGULAR: f64 = 16.0;
/// Geodesics with a smaller sine of the angle between them do not cross.
const PARALLEL: f64 = 1e-12;
/// Tolerance in meters at the ends of a segment.
const TOLERANCE: f64 = 1e-6;
/// Longitudes and azimuths beyond this value in degrees are reduced before.
pub(super) const MANY_TURNS: f64 = 36_000.0;

/// An integral along one geodesic, `mean sigma - 2 [s g h(s^2)]` with `s = sin(beta)` and
/// `g = cos(beta) cos(alpha)`.
#[derive(Copy, Clone)]
pub(super) struct Along<S> {
    mean: S,
    h: [S; DEGREE],
    /// `2 s g h` at the given point
    start: S,
}

impl<S: SimdF64> Along<S> {
    #[inline(always)]
    pub(super) fn new(table: &ArcIntegral, mean: S, chi: S, chi2: S, s: S, g: S) -> Self {
        let mut all = Self {
            mean,
            h: table.powers_of_z(chi, chi2),
            start: mean,
        };
        all.start = all.end(s, g);
        all
    }

    #[inline(always)]
    fn end(&self, s: S, g: S) -> S {
        let sg = s.mul(g);
        sg.add(sg).mul(quartic(s.mul(s), &self.h))
    }

    /// The integral from the given point to the point with `s` and `g` at the arc `sigma`.
    #[inline(always)]
    pub(super) fn to(&self, sigma: S, s: S, g: S) -> S {
        self.mean.fma(sigma, self.start.sub(self.end(s, g)))
    }
}

/// A geodesic through a given point.
#[derive(Copy, Clone)]
pub(super) struct Line<S> {
    /// Sine and cosine of the reduced latitude
    pub(super) s: S,
    pub(super) c: S,
    /// Sine and cosine of the azimuth
    pub(super) sa: S,
    pub(super) ca: S,
    /// `sin(alpha_0) = cos(beta) sin(alpha)` and `cos(beta) cos(alpha)`
    pub(super) sin0: S,
    pub(super) g: S,
    /// `cos(alpha_0)^2`
    pub(super) chi: S,
    /// Integral of `1 / (1 + w)`
    longitude: Along<S>,
    /// Integral of `w + e^2 S^2 / (1 + w) - 1`
    length: Along<S>,
    /// Integral of `1 / (1 + w)` with an error of about `1e-9`: mean value, `2 h`, and the start
    rough: [S; 4],
}

impl<S: SimdF64> Line<S> {
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn new(s: S, c: S, sa: S, ca: S) -> Self {
        let (sin0, g) = (c.mul(sa), c.mul(ca));
        let chi = sin0.fnmadd(sin0, S::splat(1.0));
        let chi2 = chi.mul(chi);
        let a = &SERIES.length.a;
        let mean = chi.mul(chi2.fma(
            chi2.fma(S::splat(a[5]), chi.fma(S::splat(a[4]), S::splat(a[3]))),
            chi.fma(S::splat(a[2]), S::splat(a[1])),
        ));
        let table = &SERIES.slope;
        let rough = chi.fma(
            chi.fma(S::splat(table.a[2]), S::splat(table.a[1])),
            S::splat(table.a[0]),
        );
        let low = chi.fma(S::splat(2.0 * table.h[1][0]), S::splat(2.0 * table.h[0][0]));
        let high = S::splat(2.0 * table.h[0][1]);
        Self {
            s,
            c,
            sa,
            ca,
            sin0,
            g,
            chi,
            longitude: Along::new(
                &SERIES.longitude,
                SERIES.longitude.mean(chi, chi2),
                chi,
                chi2,
                s,
                g,
            ),
            length: Along::new(&SERIES.length, mean, chi, chi2, s, g),
            rough: [rough, low, high, s.mul(g).mul(high.fma(s.mul(s), low))],
        }
    }

    /// `sin(beta)` and `cos(beta) cos(alpha)` at the arc with the given sine and cosine.
    #[inline(always)]
    pub(super) fn at(&self, sin: S, cos: S) -> (S, S) {
        (
            self.s.fma(cos, self.g.mul(sin)),
            self.g.fma(cos, self.s.mul(sin).neg()),
        )
    }

    /// Integral of `1 / (1 + w)` with a few digits.
    #[inline(always)]
    pub(super) fn rough(&self, sigma: S, s: S, g: S) -> S {
        let [mean, low, high, start] = self.rough;
        mean.fma(sigma, start.sub(s.mul(g).mul(high.fma(s.mul(s), low))))
    }

    /// `Gamma` of this geodesic alone.
    #[inline(always)]
    pub(super) fn gamma(&self, sigma: S, s: S, g: S) -> S {
        S::splat(SERIES.e2)
            .mul(self.sin0)
            .mul(self.longitude.to(sigma, s, g))
    }

    /// Length in meters up to the arc `sigma = k pi / 4 + r`, plus the arc `more` of the true length.
    #[inline(always)]
    pub(super) fn length(&self, arc: &Arc<S>, s: S, g: S, gamma: S, more: S) -> S {
        let rest = self.length.to(arc.sigma, s, g);
        arc.meters(more.add(self.sin0.fnmadd(gamma, rest)))
    }
}

/// An arc `sigma = k pi / 4 + r`.
#[derive(Copy, Clone)]
pub(super) struct Arc<S> {
    k: S,
    r: S,
    pub(super) sigma: S,
}

impl<S: SimdF64> Arc<S> {
    /// `atan2(sin, cos)` for a point of the unit circle, and a number of revolutions.
    #[inline(always)]
    pub(super) fn new(sin: S, cos: S, turns: S) -> Self {
        let (k, r) = arc_octant(sin.abs(), cos);
        let sign = S::splat(1.0).copysign(sin);
        let k = turns.fma(S::splat(8.0), k.mul(sign));
        let r = r.mul(sign);
        Self {
            k,
            r,
            sigma: k.fma(S::splat(FRAC_PI_4), r),
        }
    }

    /// The length `a (sigma + rest)` in meters.
    #[inline(always)]
    pub(super) fn meters(&self, rest: S) -> S {
        let a = S::splat(SERIES.a);
        let [hi, lo] = SERIES.octant;
        let part = a.fma(rest, self.k.mul(S::splat(lo)));
        self.k.fma(S::splat(hi), a.fma(self.r, part))
    }

    /// The number of revolutions that makes the arc most similar to `sigma`.
    #[inline(always)]
    pub(super) fn beside(self, sigma: S) -> Self {
        let turns = sigma
            .sub(self.sigma)
            .mul(S::splat(1.0 / TAU))
            .round_ties_even();
        self.turned(turns)
    }

    /// The arc with more revolutions.
    #[inline(always)]
    fn turned(self, turns: S) -> Self {
        let k = turns.fma(S::splat(8.0), self.k);
        Self {
            k,
            r: self.r,
            sigma: k.fma(S::splat(FRAC_PI_4), self.r),
        }
    }

    /// The arc that is longer by `d`.
    #[inline(always)]
    pub(super) fn plus(&self, d: S) -> Self {
        Self {
            k: self.k,
            r: self.r.add(d),
            sigma: self.sigma.add(d),
        }
    }
}

/// `arcsin(d)` for `|d| <= 0.07`.
#[inline(always)]
pub(super) fn arcsin_small<S: SimdF64>(d: S) -> S {
    let w = d.mul(d);
    let c = w.fma(
        w.fma(S::splat(63.0 / 2816.0), S::splat(35.0 / 1152.0)),
        S::splat(5.0 / 112.0),
    );
    d.mul(w).fma(
        w.fma(w.fma(c, S::splat(3.0 / 40.0)), S::splat(1.0 / 6.0)),
        d,
    )
}

/// `1 / w` with a few digits, for `y = e^2 cos(beta)^2`.
#[inline(always)]
fn inverse_w<S: SimdF64>(y: S) -> S {
    let c = y.fma(S::splat(5.0 / 16.0), S::splat(3.0 / 8.0));
    y.fma(y.fma(c, S::splat(0.5)), S::splat(1.0))
}

/// Sine and cosine of an azimuth in degrees. All multiples of 90 degrees are exact.
#[inline(always)]
pub(super) fn azimuth<S: SimdF64>(azi: S) -> (S, S) {
    let q = azi.mul(S::splat(1.0 / 90.0)).round_ties_even();
    let (s, c) = sincos_deg_lean(q.fnmadd(S::splat(90.0), azi));
    quadrant(q, s, c)
}

/// Sine and cosine after `q` more quarters of a revolution.
#[inline(always)]
pub(super) fn quadrant<S: SimdF64>(q: S, s: S, c: S) -> (S, S) {
    let zero = S::splat(0.0);
    let m = q
        .mul(S::splat(0.25))
        .round_ties_even()
        .fnmadd(S::splat(4.0), q);
    let odd = m.abs().cmp_eq(S::splat(1.0));
    let back = S::mask_or(m.cmp_lt(zero), m.cmp_eq(S::splat(2.0)));
    let (s, c) = (S::select(odd, c, s), S::select(odd, s.neg(), c));
    (S::select(back, s.neg(), s), S::select(back, c.neg(), c))
}

/// Where a second point lies as seen from a first one.
#[derive(Copy, Clone)]
pub(super) struct Separation<S> {
    /// `sin(beta_2 - beta_1)`
    pub(super) near: S,
    /// `sin(lambda)` and `1 - cos(lambda)`
    pub(super) sin: S,
    pub(super) versine: S,
}

impl<S: SimdF64> Separation<S> {
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn new(p: &Point<S>, q: &Point<S>) -> Self {
        let (one, half, limit) = (S::splat(1.0), S::splat(0.5), S::splat(45.0));
        let (d, lo) = difference(p.lon, q.lon);
        let turns = d.mul(S::splat(1.0 / 360.0)).round_ties_even();
        let degrees = turns.fnmadd(S::splat(360.0), d);
        // Half of it, or the rest to 90 degrees
        let h = degrees.abs().mul(half);
        let back = h.cmp_gt(limit);
        let t = S::select(back, S::splat(-1.0), one);
        let x = S::select(back, S::splat(90.0).sub(h), h);
        let (u, v) = sincos_deg_lean_sum(x, lo.mul(half.copysign(degrees)).mul(t));
        let (sine, cosine) = (S::select(back, v, u), S::select(back, u, v));
        let twice = sine.add(sine);
        // Small differences of the latitudes enter without cancellation
        let angle = q.lat.sub(p.lat);
        let small = sin_deg_lean(angle.max(limit.neg()).min(limit));
        let near = S::select(
            angle.abs().cmp_le(limit),
            p.sine_of_reduced(q, small, SERIES),
            p.c.fmsub(q.s, p.s.mul(q.c)),
        );
        Self {
            near,
            sin: twice.mul(cosine).copysign(degrees),
            versine: twice.mul(sine),
        }
    }
}

/// `c[0] + c[1] sin(omega) + c[2] (1 - cos(omega))`.
#[inline(always)]
pub(super) fn linear<S: SimdF64>(c: &[S; 3], sin: S, versine: S) -> S {
    versine.fma(c[2], sin.fma(c[1], c[0]))
}

/// Two geodesics.
#[derive(Copy, Clone)]
struct Lines<S> {
    a: Line<S>,
    b: Line<S>,
    /// Sine and cosine of the arcs to the crossing times the sine of the angle there, as linear
    /// functions of `sin(omega)` and `1 - cos(omega)`
    n1: [S; 3],
    d1: [S; 3],
    n2: [S; 3],
    d2: [S; 3],
    /// `sin(lambda)` and `1 - cos(lambda)`, and `sin(beta_2 - beta_1)`
    sin: S,
    versine: S,
    near: S,
}

/// One crossing of two geodesics.
#[derive(Copy, Clone)]
struct Crossing<S: SimdF64> {
    /// Lengths in meters from the given points
    s1: S,
    s2: S,
    /// The arcs of the first sample
    arc1: S,
    arc2: S,
    /// The crossing on the sphere. The first point lies on the meridian `y = 0`.
    x: S,
    y: S,
    z: S,
    /// `Gamma` of the first geodesic
    gamma: S,
    /// Sine of the angle between the geodesics
    sine: S,
    /// Whether two samples are sufficient
    regular: S::Mask,
}

/// `sin(sigma)` and `cos(sigma)` of the arcs to the crossing, and the sine of the angle there.
#[derive(Copy, Clone)]
struct Arcs<S> {
    s1: S,
    c1: S,
    s2: S,
    c2: S,
    /// The sine of the angle and its reciprocal
    sine: S,
    inv: S,
}

/// The great circles of the second or the third sample.
#[derive(Copy, Clone)]
struct Sample<S> {
    at: Arcs<S>,
    arcs: [Arc<S>; 2],
    /// `sin(beta)` at the crossing from both geodesics, and `cos(beta) cos(alpha)` of both
    s: S,
    t: S,
    g1: S,
    g2: S,
    gamma1: S,
    gamma2: S,
    /// Difference between the given longitude and that of this sample
    delta: S,
    /// Sine and versed sine of the longitude on the sphere
    sin: S,
    versine: S,
    /// `e^2 cos(beta)^2`
    y: S,
}

impl<S: SimdF64> Lines<S> {
    /// `turn` is `sin(alpha_1 - alpha_2)`.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn new(a: Line<S>, b: Line<S>, turn: S, sep: &Separation<S>) -> Self {
        let one = S::splat(1.0);
        let both = a.c.fma(b.c, a.s.mul(b.s));
        // 1 - cos(beta_2 - beta_1)
        let ahead = both.cmp_gt(S::splat(0.0));
        let quotient = sep.near.mul(sep.near).div(both.abs().add(one));
        let gap = S::select(ahead, quotient, one.sub(both));
        let (p, q) = (a.sa.mul(b.ca), a.ca.mul(b.sa));
        let (cc, ss) = (a.ca.mul(b.ca), a.sa.mul(b.sa));
        let s12 = a.s.mul(b.s);
        Self {
            n1: [
                sep.near.mul(b.sa).neg(),
                a.c.mul(b.ca),
                b.s.mul(a.c).mul(b.sa),
            ],
            d1: [q.fma(gap, turn), cc.fma(a.s, ss.mul(b.s)), q.fmsub(s12, p)],
            n2: [
                sep.near.mul(a.sa).neg(),
                b.c.mul(a.ca),
                a.s.mul(b.c).mul(a.sa).neg(),
            ],
            d2: [
                p.fnmadd(gap, turn),
                cc.fma(b.s, ss.mul(a.s)),
                p.fnmadd(s12, q),
            ],
            a,
            b,
            sin: sep.sin,
            versine: sep.versine,
            near: sep.near,
        }
    }

    /// The four linear functions for `omega = lambda`.
    #[inline(always)]
    fn values(&self, sin: S, versine: S) -> [S; 4] {
        [
            linear(&self.n1, sin, versine),
            linear(&self.d1, sin, versine),
            linear(&self.n2, sin, versine),
            linear(&self.d2, sin, versine),
        ]
    }

    /// The sign that belongs to the crossing with the smaller sum of the arcs.
    #[inline(always)]
    fn nearer(&self) -> S {
        let [n1, d1, n2, d2] = self.values(self.sin, self.versine);
        let sum = n1.abs().fma(d2, d1.mul(n2.abs()));
        S::splat(1.0).copysign(sum)
    }

    #[inline(always)]
    fn arcs(&self, sign: S, sin: S, versine: S) -> Arcs<S> {
        let [n1, d1, n2, d2] = self.values(sin, versine);
        let (n1, d1, n2, d2) = (n1.mul(sign), d1.mul(sign), n2.mul(sign), d2.mul(sign));
        let m1 = n1.fma(n1, d1.mul(d1)).sqrt();
        let m2 = n2.fma(n2, d2.mul(d2)).sqrt();
        let inv = S::splat(1.0).div(m1.mul(m2));
        let (i1, i2) = (inv.mul(m2), inv.mul(m1));
        Arcs {
            s1: n1.mul(i1),
            c1: d1.mul(i1),
            s2: n2.mul(i2),
            c2: d2.mul(i2),
            sine: m1,
            inv: i1.mul(sign),
        }
    }

    /// The great circles for `omega = lambda + v`, whose arcs are close to those of the first sample.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn sample<const THREE: bool>(
        &self,
        sign: S,
        v: S,
        o: &Arcs<S>,
        arcs: &[Arc<S>; 2],
    ) -> Sample<S> {
        let (a, b) = (&self.a, &self.b);
        let cosine = S::splat(1.0).sub(self.versine);
        let (sv, vv) = if THREE {
            // Also for more revolutions
            let v2 = v.mul(v);
            let (sv, vv) = rotation(v);
            let v8 = v2.mul(v2).mul(v2.mul(v2));
            (
                v.mul(v8).fma(S::splat(1.0 / 362_880.0), sv),
                v8.fma(S::splat(-1.0 / 40_320.0), vv),
            )
        } else {
            rotation(v)
        };
        let sin = self.sin.add(cosine.fmsub(sv, self.sin.mul(vv)));
        let versine = self.versine.add(self.sin.fma(sv, cosine.mul(vv)));
        let n = self.arcs(sign, sin, versine);
        let zero = S::splat(0.0);
        let arcs = if THREE {
            // The arcs can change by more
            [
                Arc::new(n.s1, n.c1, zero).beside(arcs[0].sigma),
                Arc::new(n.s2, n.c2, zero).beside(arcs[1].sigma),
            ]
        } else {
            [
                arcs[0].plus(arcsin_small(n.s1.fmsub(o.c1, n.c1.mul(o.s1)))),
                arcs[1].plus(arcsin_small(n.s2.fmsub(o.c2, n.c2.mul(o.s2)))),
            ]
        };
        let (s, g1) = a.at(n.s1, n.c1);
        let (t, g2) = b.at(n.s2, n.c2);
        let gamma1 = a.gamma(arcs[0].sigma, s, g1);
        let gamma2 = b.gamma(arcs[1].sigma, t, g2);
        Sample {
            at: n,
            arcs,
            s,
            t,
            g1,
            g2,
            gamma1,
            gamma2,
            delta: gamma1.sub(gamma2).sub(v),
            sin,
            versine,
            y: S::splat(SERIES.e2).mul(s.fnmadd(s, S::splat(1.0))),
        }
    }

    /// The change of the second arc that brings both ends together.
    ///
    /// Rounding errors move the ends of the two arcs apart by some units of the last digit times the
    /// distance of the given points, divided by the sine of the angle. The scalar product of the first
    /// end with the direction of the second geodesic at the second end shows this difference.
    #[inline(always)]
    fn agree(&self, n: &Sample<S>) -> S {
        let (a, b, at) = (&self.a, &self.b, &n.at);
        let x = a.c.fmsub(at.c1, a.s.mul(a.ca).mul(at.s1));
        let y = a.sa.mul(at.s1);
        let u = b.c.fma(at.s2, b.s.mul(b.ca).mul(at.c2)).neg();
        let v = b.sa.mul(at.c2);
        let cosine = S::splat(1.0).sub(n.versine);
        let apart = x.mul(u.fmsub(cosine, v.mul(n.sin)));
        let apart = y.fma(v.fma(cosine, u.mul(n.sin)), apart);
        let apart = n.s.fma(n.g2, apart);
        let (near, across) = (self.near, a.c.mul(b.c).mul(self.versine));
        let square = near.fma(near, across.add(across));
        let needed = square.cmp_gt(at.sine.mul(at.sine));
        S::select(needed, apart, S::splat(0.0))
    }

    /// The crossing that belongs to a sign and to numbers of revolutions on both geodesics, from two
    /// samples or from three.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn crossing<const THREE: bool>(&self, sign: S, turns1: S, turns2: S) -> Crossing<S> {
        let one = S::splat(1.0);
        let e2 = S::splat(SERIES.e2);
        let (a, b) = (&self.a, &self.b);

        // First sample
        let o = self.arcs(sign, self.sin, self.versine);
        let arcs = [Arc::new(o.s1, o.c1, turns1), Arc::new(o.s2, o.c2, turns2)];
        let (s, g1) = a.at(o.s1, o.c1);
        let (t, g2) = b.at(o.s2, o.c2);
        let gamma = e2.mul(a.sin0.fmsub(
            a.rough(arcs[0].sigma, s, g1),
            b.sin0.mul(b.rough(arcs[1].sigma, t, g2)),
        ));
        let p = inverse_w(e2.mul(s.fnmadd(s, one)));
        let step = gamma.mul(p);
        let curve = S::splat(-0.5 * SERIES.e2).mul(s).mul(g1.mul(g2)).mul(o.inv);
        let v = step.mul(p).fma(step.mul(p).mul(curve), step);
        let limit = if THREE { ALMOST_REGULAR } else { REGULAR };
        let regular = gamma
            .mul(gamma)
            .mul(S::splat(0.5 * limit).mul(a.chi.add(b.chi)))
            .cmp_le(o.sine.mul(o.sine));

        // Second sample, and the third one
        let mut n = self.sample::<THREE>(sign, v, &o, &arcs);
        if THREE {
            let v = n.delta.fma(inverse_w(n.y), v);
            n = self.sample::<THREE>(sign, v, &o, &arcs);
        }

        // The first and the second variation close the gap that is left
        let half = S::splat(0.5);
        let inv_w = inverse_w(n.y);
        let bend = n.s.mul(n.delta).mul(inv_w);
        let part1 = bend.fnmadd(n.g1.fma(n.at.inv, half.mul(b.sin0)), n.g2);
        let part2 = bend.fnmadd(n.g2.fmsub(n.at.inv, half.mul(a.sin0)), n.g1);
        let gap = n.at.inv.mul(n.delta);
        let (more1, more2) = (gap.mul(part1), gap.mul(part2).add(self.agree(&n)));
        let shift = more1.mul(inv_w);
        let second = half.mul(shift);
        let sin = shift.fma(second.fnmadd(n.at.s1, n.at.c1), n.at.s1);
        let cos = shift.fnmadd(second.fma(n.at.c1, n.at.s1), n.at.c1);
        let share =
            n.y.fma(n.y.fma(S::splat(1.0 / 16.0), S::splat(1.0 / 8.0)), half);
        Crossing {
            s1: a.length(&n.arcs[0], n.s, n.g1, n.gamma1, more1),
            s2: b.length(&n.arcs[1], n.t, n.g2, n.gamma2, more2),
            arc1: arcs[0].sigma,
            arc2: arcs[1].sigma,
            x: a.c.fmsub(cos, a.s.mul(a.ca).mul(sin)),
            y: a.sa.mul(sin),
            z: shift.fma(second.fnmadd(n.s, n.g1), n.s),
            gamma: share.mul(e2.mul(a.sin0).mul(shift)).add(n.gamma1),
            sine: n.at.sine,
            regular,
        }
    }
}

impl<S: SimdF64> Crossing<S> {
    /// Latitude and longitude in degrees if the first point has the longitude `lon`.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn position(&self, lon: S) -> (S, S) {
        let r = self.x.fma(self.x, self.y.mul(self.y)).sqrt();
        let lat = atan2d_lat_simd(self.z, S::splat(SERIES.f1).mul(r));
        // A pole has every longitude
        let (zero, one) = (S::splat(0.0), S::splat(1.0));
        let pole = r.cmp_eq(zero);
        let omega = atan2d_simd(S::select(pole, zero, self.y), S::select(pole, one, self.x));
        (
            lat,
            wrap(lon.add(self.gamma.fnmadd(S::splat(RAD2DEG), omega))),
        )
    }
}

/// Whether two points are the same.
#[inline(always)]
pub(super) fn coincident<S: SimdF64>(p: &Point<S>, q: &Point<S>) -> S::Mask {
    let (d, lo) = difference(p.lon, q.lon);
    let turns = d.mul(S::splat(1.0 / 360.0)).round_ties_even();
    let rest = turns.fnmadd(S::splat(360.0), d).add(lo);
    S::mask_and(
        p.lat.cmp_eq(q.lat),
        S::mask_or(
            rest.cmp_eq(S::splat(0.0)),
            q.lat.abs().cmp_eq(S::splat(90.0)),
        ),
    )
}

/// The longitude in `[-180, 180)`.
#[inline(always)]
pub(super) fn wrap<S: SimdF64>(lon: S) -> S {
    let half = S::splat(180.0);
    let turns = lon.mul(S::splat(1.0 / 360.0)).round_ties_even();
    let r = turns.fnmadd(S::splat(360.0), lon);
    let inside = S::mask_and(lon.cmp_ge(half.neg()), lon.cmp_lt(half));
    let r = S::select(inside, lon, r);
    S::select(r.cmp_ge(half), half.neg(), r).add(S::splat(0.0))
}

/// Latitude, longitude, and both lengths of the nearest crossing of two geodesics, each given by a
/// point and an azimuth. The mask holds the lanes that are complete.
#[inline(always)]
fn nearest_simd<S: SimdF64>(x: &[S; 6]) -> ([S; 4], S::Mask) {
    let [lat1, lon1, azi1, lat2, lon2, azi2] = *x;
    let p = Point::new(lat1, lon1, SERIES);
    let q = Point::new(lat2, lon2, SERIES);
    let lines = lines_from_azimuths(&p, azi1, &q, azi2);
    let c = lines.crossing::<false>(lines.nearer(), S::splat(0.0), S::splat(0.0));
    let (lat, lon) = c.position(lon1);
    // The first point itself
    let still = S::mask_and(c.s1.cmp_eq(S::splat(0.0)), c.regular);
    let lat = S::select(still, lat1.add(S::splat(0.0)), lat);
    let lon = S::select(still, wrap(lon1), lon);
    let size = lon1.abs().max(lon2.abs()).max(azi1.abs().max(azi2.abs()));
    let good = S::mask_and(
        S::mask_and(
            c.regular,
            c.s1.abs().add(c.s2.abs()).cmp_le(S::splat(NEAREST)),
        ),
        S::mask_and(
            c.sine.cmp_gt(S::splat(PARALLEL)),
            size.cmp_le(S::splat(MANY_TURNS)),
        ),
    );
    let zero = S::splat(0.0);
    ([lat, lon, c.s1.add(zero), c.s2.add(zero)], good)
}

#[inline(always)]
fn lines_from_azimuths<S: SimdF64>(p: &Point<S>, azi1: S, q: &Point<S>, azi2: S) -> Lines<S> {
    let (sa1, ca1) = azimuth(azi1);
    let (sa2, ca2) = azimuth(azi2);
    // The sine of the exact difference of the azimuths
    let (d, lo) = difference(azi2, azi1);
    let quarters = d.mul(S::splat(1.0 / 90.0)).round_ties_even();
    let (s, c) = sincos_deg_lean_sum(quarters.fnmadd(S::splat(90.0), d), lo);
    let (turn, _) = quadrant(quarters, s, c);
    Lines::new(
        Line::new(p.s, p.c, sa1, ca1),
        Line::new(q.s, q.c, sa2, ca2),
        turn,
        &Separation::new(p, q),
    )
}

/// The same for two points with the sine and the cosine of the azimuths.
#[inline(always)]
fn lines_from_directions<S: SimdF64>(p: &Point<S>, d: [S; 2], q: &Point<S>, e: [S; 2]) -> Lines<S> {
    Lines::new(
        Line::new(p.s, p.c, d[0], d[1]),
        Line::new(q.s, q.c, e[0], e[1]),
        d[0].fmsub(e[1], d[1].mul(e[0])),
        &Separation::new(p, q),
    )
}

/// Searches among several crossings. All vectors have a single lane.
struct Search {
    points: [[f64; 2]; 2],
    /// The azimuths in degrees, or their sines and cosines
    azimuths: Result<[f64; 2], [[f64; 2]; 2]>,
    /// Lengths of the segments in meters, or infinity for geodesics without ends
    lengths: [f64; 2],
}

impl SimdKernel for Search {
    type Output = [f64; 4];

    #[inline(always)]
    fn run<S: SimdF64>(self) -> [f64; 4] {
        let [p, q] = self.points;
        let p = Point::new(S::splat(p[0]), S::splat(p[1]), SERIES);
        let q = Point::new(S::splat(q[0]), S::splat(q[1]), SERIES);
        let lines = match self.azimuths {
            Ok([azi1, azi2]) => lines_from_azimuths(&p, S::splat(azi1), &q, S::splat(azi2)),
            Err([d, e]) => lines_from_directions(
                &p,
                [S::splat(d[0]), S::splat(d[1])],
                &q,
                [S::splat(e[0]), S::splat(e[1])],
            ),
        };
        let mut best = Best {
            lengths: self.lengths,
            middles: self
                .lengths
                .map(|x| if x < f64::INFINITY { 0.5 * x } else { 0.0 }),
            cost: f64::INFINITY,
            result: [f64::NAN; 4],
        };
        let lon = self.points[0][1];
        if !from_points(&lines, lon, &mut best) {
            from_nodes(&lines, lon, &mut best);
        }
        best.result
    }
}

/// The nearest crossing so far.
struct Best {
    lengths: [f64; 2],
    middles: [f64; 2],
    cost: f64,
    result: [f64; 4],
}

impl Best {
    /// Whether a crossing with these arcs on the sphere may be nearer than the best one.
    fn may_be_nearer(&self, arcs: [f64; 2]) -> bool {
        let a = SERIES.a;
        let cost = (a * arcs[0] - self.middles[0]).abs() + (a * arcs[1] - self.middles[1]).abs();
        cost < self.cost.min(NEAREST) + 0.6 * a
    }

    /// Takes the crossing if it is nearer to the given points, or to the middles of the segments.
    #[inline(always)]
    fn compare<S: SimdF64>(&mut self, c: &Crossing<S>, lengths: [f64; 2], lon: f64) {
        let inside = |s: f64, length: f64| {
            length == f64::INFINITY || (-TOLERANCE..=length + TOLERANCE).contains(&s)
        };
        let [s1, s2] = lengths;
        let cost = (s1 - self.middles[0]).abs() + (s2 - self.middles[1]).abs();
        if inside(s1, self.lengths[0]) && inside(s2, self.lengths[1]) && cost < self.cost {
            let (lat, lon) = c.position(S::splat(lon));
            self.cost = cost;
            self.result = [first(lat), first(lon), s1, s2];
        }
    }
}

const BOTH_SIGNS: [f64; 2] = [1.0, -1.0];

/// All crossings that may be the nearest one. The result is false for geodesics that are almost
/// parallel.
#[inline(always)]
fn from_points<S: SimdF64>(lines: &Lines<S>, lon: f64, best: &mut Best) -> bool {
    for sign in BOTH_SIGNS {
        let mut arcs = [0.0; 2];
        // Also the other way round on both geodesics
        for (one, two) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
            let turns = [one * -1f64.copysign(arcs[0]), two * -1f64.copysign(arcs[1])];
            let other = [arcs[0] + TAU * turns[0], arcs[1] + TAU * turns[1]];
            if one + two > 0.0 && !best.may_be_nearer(other) {
                continue;
            }
            let c = lines.crossing::<true>(S::splat(sign), S::splat(turns[0]), S::splat(turns[1]));
            if !(first(c.sine) > PARALLEL && S::all_true(c.regular)) {
                return false;
            }
            if one + two == 0.0 {
                arcs = [first(c.arc1), first(c.arc2)];
            }
            best.compare(&c, [first(c.s1), first(c.s2)], lon);
        }
    }
    true
}

/// The point where a geodesic crosses the equator to the north, and the way from there to the given
/// point.
struct Node<S> {
    line: Line<S>,
    arc: Arc<S>,
    /// Sine and cosine of the difference of the longitudes on the sphere
    sin: S,
    cos: S,
    gamma: S,
    length: S,
}

impl<S: SimdF64> Node<S> {
    #[inline(always)]
    fn new(line: &Line<S>) -> Self {
        let (zero, one) = (S::splat(0.0), S::splat(1.0));
        let cos0 = line.s.fma(line.s, line.g.mul(line.g)).sqrt();
        // The equator starts from the given point
        let equator = cos0.cmp_eq(zero);
        let inv = one.div(S::select(equator, one, cos0));
        let (sin, cos) = (line.s.mul(inv), S::select(equator, one, line.g.mul(inv)));
        let arc = Arc::new(sin, cos, zero);
        // The factor cos(beta) is left out, so that this holds for lines from a pole as well
        let (y, x) = (line.sa.mul(line.s), line.ca);
        let size = x.fma(x, y.mul(y)).sqrt();
        let still = size.cmp_eq(zero);
        let inv = one.div(S::select(still, one, size));
        let mut node = Self {
            line: Line::new(zero, one, line.sin0, cos0),
            arc,
            sin: y.mul(inv),
            cos: S::select(still, one, x.mul(inv)),
            gamma: zero,
            length: zero,
        };
        node.turn(arc, line);
        node
    }

    /// Changes the number of revolutions between the node and the given point.
    #[inline(always)]
    fn turn(&mut self, arc: Arc<S>, line: &Line<S>) {
        self.arc = arc;
        self.gamma = self.line.gamma(arc.sigma, line.s, line.g);
        self.length = self
            .line
            .length(&arc, line.s, line.g, self.gamma, S::splat(0.0));
    }
}

/// The nearest crossing of two geodesics that are almost parallel, or almost opposite.
#[inline(always)]
fn from_nodes<S: SimdF64>(lines: &Lines<S>, lon: f64, best: &mut Best) {
    let one = S::splat(1.0);
    let (a, b) = (&lines.a, &lines.b);
    // The cosine of the angle between the great circles. Both shall go the same way.
    let cosine = one.sub(lines.versine);
    let parallels = a.c.fma(b.c, a.s.mul(b.s).mul(cosine));
    let turned = a.ca.mul(b.sa).mul(b.s).sub(a.sa.mul(b.ca).mul(a.s));
    let same =
        a.ca.mul(b.ca)
            .fma(cosine, a.sa.mul(b.sa).fma(parallels, lines.sin.mul(turned)));
    let way = one.copysign(same);
    let b = &Line::new(b.s, b.c, b.sa.mul(way), b.ca.mul(way));

    let from = Node::new(a);
    let mut to = Node::new(b);
    to.turn(to.arc.beside(from.arc.sigma), b);
    let apart = first(to.arc.sigma) - first(from.arc.sigma);
    // Difference of the longitudes of the nodes on the sphere, without angles
    let cos = from.cos.fma(to.cos, from.sin.mul(to.sin));
    let sin = from.sin.fmsub(to.cos, from.cos.mul(to.sin));
    let east = [
        lines.sin.fma(cos, cosine.mul(sin)),
        cosine.fmsub(cos, lines.sin.mul(sin)),
    ];
    for other in [false, true] {
        if other {
            // Two segments can also meet after the longer way around the Earth. The nearest crossing
            // lies there only if both ways between the given points are almost equally long.
            if apart.abs() < PI - 0.1 && best.lengths[0] == f64::INFINITY {
                break;
            }
            to.turn(to.arc.turned(S::splat(-1f64.copysign(apart))), b);
        }
        // The same on the ellipsoid
        let (sin, cos) = sincos_rad_simd(to.gamma.sub(from.gamma));
        let [sin, cos] = [
            east[0].fma(cos, east[1].mul(sin)),
            east[1].fmsub(cos, east[0].mul(sin)),
        ];
        let small = sin.mul(sin).div(one.add(cos.abs()));
        let separation = Separation {
            near: S::splat(0.0),
            sin,
            versine: S::select(cos.cmp_gt(S::splat(0.0)), small, one.sub(cos)),
        };
        let turn = from.line.sa.fmsub(to.line.ca, from.line.ca.mul(to.line.sa));
        let nodes = Lines::new(from.line, to.line, turn, &separation);
        let lon = lon + first(from.gamma.sub(atan2_rad_simd(from.sin, from.cos))) * RAD2DEG;

        for sign in BOTH_SIGNS {
            let sign = S::splat(sign);
            let zero = S::splat(0.0);
            let c = nodes.crossing::<true>(sign, zero, zero);
            // Both geodesics make the same number of revolutions
            let more = f_rint(first(c.arc1.sub(c.arc2)) / TAU);
            for turns in [0.0, 1.0, -1.0] {
                let arcs = [
                    first(c.arc1.sub(from.arc.sigma)) + TAU * turns,
                    (first(c.arc2.sub(to.arc.sigma)) + TAU * (turns + more)) * first(way),
                ];
                if !best.may_be_nearer(arcs) {
                    continue;
                }
                let c = nodes.crossing::<true>(sign, S::splat(turns), S::splat(turns + more));
                if first(c.sine) > PARALLEL {
                    let s1 = first(c.s1.sub(from.length));
                    let s2 = first(c.s2.sub(to.length).mul(way));
                    best.compare(&c, [s1, s2], lon);
                }
            }
        }
    }
}

/// Latitude, longitude, and both lengths of the nearest crossing of two geodesics, each of them given
/// by a point and an azimuth in degrees.
#[derive(Copy, Clone)]
pub(crate) struct Nearest;

impl Lanes<6, 4> for Nearest {
    #[inline(always)]
    fn run<S: SimdF64>(&self, x: &[S; 6]) -> ([S; 4], S::Mask) {
        nearest_simd(x)
    }

    #[cold]
    #[inline(never)]
    fn rest(&self, [lat1, lon1, azi1, lat2, lon2, azi2]: [f64; 6]) -> [f64; 4] {
        let angles = [lon1, azi1, lon2, azi2];
        if !(lat1.abs() <= 90.0 && lat2.abs() <= 90.0 && angles.iter().all(|x| x.is_finite())) {
            return [f64::NAN; 4];
        }
        let many = angles.iter().any(|x| x.abs() > MANY_TURNS);
        let [lon1, azi1, lon2, azi2] = if many {
            angles.map(rem360_ieee)
        } else {
            angles
        };
        if many && let Some(x) = attempt(Self, [lat1, lon1, azi1, lat2, lon2, azi2]) {
            return x;
        }
        dispatch_single(Search {
            points: [[lat1, lon1], [lat2, lon2]],
            azimuths: Ok([azi1, azi2]),
            lengths: [f64::INFINITY; 2],
        })
    }
}

/// Longest segment in meters whose crossings the kernel finds. It ends well before the antipode.
const LONGEST: f64 = 19_300_000.0;

/// Latitude, longitude, and the lengths from the first points of the crossing of two segments, each of
/// them given by two points.
#[derive(Copy, Clone)]
pub(crate) struct Segments;

impl Lanes<8, 4> for Segments {
    #[inline(always)]
    fn run<S: SimdF64>(&self, x: &[S; 8]) -> ([S; 4], S::Mask) {
        let zero = S::splat(0.0);
        let p1 = Point::new(x[0], x[1], SERIES);
        let p2 = Point::new(x[2], x[3], SERIES);
        let p3 = Point::new(x[4], x[5], SERIES);
        let p4 = Point::new(x[6], x[7], SERIES);
        let (sa1, ca1, length1, known1) = direction_simd(&p1, &p2, SERIES);
        let (sa2, ca2, length2, known2) = direction_simd(&p3, &p4, SERIES);
        let lines = lines_from_directions(&p1, [sa1, ca1], &p3, [sa2, ca2]);

        // Of two opposite crossings on the sphere, only one can lie ahead of both first points. If both
        // are next to these points and their antipodes, the points themselves count.
        let [n1, d1, n2, d2] = lines.values(lines.sin, lines.versine);
        let close = n1
            .abs()
            .add(n2.abs())
            .cmp_lt(S::splat(0.05).mul(d1.abs().add(d2.abs())));
        let ahead = S::select(close, d1.add(d2), n1.add(n2));
        let c = lines.crossing::<false>(S::splat(1.0).copysign(ahead), zero, zero);

        let tolerance = S::splat(TOLERANCE);
        let inside = |s: S, length: S| {
            S::mask_and(s.cmp_ge(tolerance.neg()), s.cmp_le(length.add(tolerance)))
        };
        let hit = S::mask_and(inside(c.s1, length1), inside(c.s2, length2));
        let (lat, lon) = c.position(x[1]);
        let nan = S::splat(f64::NAN);
        let size = x[1].abs().max(x[3].abs()).max(x[5].abs().max(x[7].abs()));
        let good = S::mask_and(
            S::mask_and(
                S::mask_and(known1, known2),
                length1.max(length2).cmp_le(S::splat(LONGEST)),
            ),
            S::mask_and(
                S::mask_and(c.regular, c.sine.cmp_gt(S::splat(PARALLEL))),
                size.cmp_le(S::splat(MANY_TURNS)),
            ),
        );
        (
            [
                S::select(hit, lat, nan),
                S::select(hit, lon, nan),
                S::select(hit, c.s1.max(zero).min(length1).add(zero), nan),
                S::select(hit, c.s2.max(zero).min(length2).add(zero), nan),
            ],
            good,
        )
    }

    #[cold]
    #[inline(never)]
    fn rest(&self, x: [f64; 8]) -> [f64; 4] {
        let none = [f64::NAN; 4];
        let mut points = [[x[0], x[1]], [x[2], x[3]], [x[4], x[5]], [x[6], x[7]]];
        if !points
            .iter()
            .all(|p| p[0].abs() <= 90.0 && p[1].is_finite())
        {
            return none;
        }
        if points.iter().any(|p| p[1].abs() > MANY_TURNS) {
            for p in &mut points {
                p[1] = rem360_ieee(p[1]);
            }
            let [p1, p2, p3, p4] = points;
            let x = [p1[0], p1[1], p2[0], p2[1], p3[0], p3[1], p4[0], p4[1]];
            if let Some(y) = attempt(Self, x) {
                return y;
            }
        }
        let [p1, p2, p3, p4] = points;
        let (first, second) = (Direction::between(p1, p2), Direction::between(p3, p4));
        let (Some(first), Some(second)) = (first, second) else {
            return none;
        };
        let mut y = dispatch_single(Search {
            points: [p1, p3],
            azimuths: Err([first.azimuth, second.azimuth]),
            lengths: [first.length, second.length],
        });
        if y[0].is_finite() {
            y[2] = y[2].max(0.0).min(first.length);
            y[3] = y[3].max(0.0).min(second.length);
        }
        y
    }
}

/// The shortest geodesic between two points.
pub(super) struct Direction {
    /// Sine and cosine of the azimuth at the first point
    pub(super) azimuth: [f64; 2],
    pub(super) length: f64,
}

impl Direction {
    /// `None` for coincident points.
    pub(super) fn between(p: [f64; 2], q: [f64; 2]) -> Option<Self> {
        let ell = &WGS84_GEOD;
        if let Some(line) = geodesic::<false>([p[0], p[1], q[0], q[1]], ell, SERIES) {
            return Some(Self {
                azimuth: line.ends[0],
                length: line.columns[2],
            });
        }
        let (azi, _, length) = geodesic_inverse_scalar(p[0], p[1], q[0], q[1]);
        let (sin, cos) = sincosd(azi);
        (length > 0.0 && length.is_finite()).then_some(Self {
            azimuth: [sin, cos],
            length,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use super::*;
    use crate::geodesic::scalar::{geodesic_direct_scalar, geodesic_distance_scalar};
    use crate::geometry::lanes::single;
    use crate::geometry::lanes::testing::{Random, everywhere};

    /// Two points with azimuths. The results are latitude, longitude, and both lengths from quadruple
    /// precision, and the sine of the angle between the geodesics.
    const CROSSINGS: [([f64; 6], [f64; 5]); 12] = [
        (
            [36.85, -76.29, 60.0, 50.11, -5.53, 210.0],
            [
                43.977_972_572_801_07,
                -10.342_202_208_695_737,
                5_503_450.768_148_153,
                773_205.063_127_576,
                0.98242048,
            ],
        ),
        (
            [0.0, 0.0, 45.0, 0.0, 10.0, 315.0],
            [
                5.014_383_417_542_911,
                5.0,
                785_148.316_633_958_6,
                785_148.316_633_958_6,
                0.99997076,
            ],
        ),
        (
            [-34.2, 151.3, 77.7, 35.4, 140.1, 160.5],
            [
                -31.825_634_477_291_484,
                161.689_019_155_032_64,
                1_005_294.669_596_958_7,
                7_776_116.222_815_481,
                0.99992347,
            ],
        ),
        (
            [10.0, 20.0, 30.0, 10.001, 20.002, 120.0],
            [
                10.001_608_437_235_983,
                20.000_936_839_327_032,
                205.427_925_787_621_23,
                -134.596_151_906_759_1,
                1.0,
            ],
        ),
        (
            [48.1, 11.5, 90.0, 48.2, 11.6, 90.001],
            [
                26.158_983_971_332_223,
                -52.230_775_277_529_816,
                -5_969_467.006_513_86,
                -5_976_907.790_250_803,
                0.00216466,
            ],
        ),
        (
            [60.0, 179.9, 100.0, 61.0, -179.5, 200.0],
            [
                60.010_366_072_688_42,
                179.781_986_088_433_77,
                -6_684.667_910_919_576,
                117_109.584_262_475_12,
                0.98635113,
            ],
        ),
        (
            [89.0, 10.0, 5.0, 88.5, -170.0, 20.0],
            [
                87.691_451_219_833_55,
                -177.161_602_175_251_77,
                368_934.803_007_172_3,
                -93_965.615_966_137_94,
                0.25892491,
            ],
        ),
        (
            [-20.0, -50.0, 270.0, 25.0, 130.0, 271.5],
            [
                -4.820_884_916_567_500_5,
                26.362_779_730_551_317,
                -8_409_559.429_964_15,
                11_615_848.256_530_853,
                0.08989425,
            ],
        ),
        (
            [0.001, 0.0, 90.0, -0.001, 1.0, 89.99],
            [
                0.000_977_207_510_567_7,
                12.215_276_841_756_9,
                1_359_798.397_723_741_1,
                1_248_478.926_210_999_3,
                0.00017826,
            ],
        ),
        (
            [45.0, 0.0, 0.0, 30.0, 100.0, 270.0],
            [
                -5.891_541_486_705_769,
                0.0,
                -5_636_420.319_433_629_5,
                11_302_624.059_941_102,
                0.87132278,
            ],
        ),
        (
            [-70.5, 33.3, 123.4, 12.3, -98.7, 321.0],
            [
                -52.142_056_131_034_44,
                0.222_114_824_268_133_14,
                -2_638_624.854_141_546_4,
                -11_686_653.155_688_332,
                0.88685147,
            ],
        ),
        (
            [51.477_8, 0.0, 90.0, 51.477_9, 0.000_1, 89.999_9],
            [
                43.033_903_708_685_99,
                -41.931_630_770_826_42,
                -3_259_889.448_557_378,
                -3_259_896.395_984_319_5,
                3.56602355e-6,
            ],
        ),
    ];

    /// Two segments, with the same results.
    const SEGMENTS: [([f64; 8], [f64; 5]); 7] = [
        (
            [-1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0],
            [0.0, 0.0, 156_899.568_291_34, 156_899.568_291_34, 0.99997846],
        ),
        (
            [40.7, -74.0, 38.7, -9.1, 60.0, -45.0, 10.0, -30.0],
            [
                44.390_866_170_891_854,
                -37.653_872_379_774_576,
                2_988_532.163_089_789,
                1_805_338.300_242_142_5,
                0.94980096,
            ],
        ),
        (
            [35.0, 139.0, 37.0, -122.0, 60.0, 170.0, 10.0, 180.0],
            [
                47.145_680_303_623_61,
                174.232_119_336_495_17,
                3_218_328.869_511_316,
                1_457_094.194_333_650_9,
                0.99903922,
            ],
        ),
        (
            [48.0, 11.0, 48.01, 11.01, 48.005, 10.99, 48.005, 11.02],
            [
                48.005_000_979_297_26,
                11.005_000_385_076_352,
                669.652_987_822_622_3,
                1_119.300_862_670_579_6,
                0.83035341,
            ],
        ),
        (
            [0.5, 0.0, -0.3, 179.0, -40.0, 90.0, 40.0, 92.0],
            [
                23.946_018_672_224_714,
                91.529_045_117_050_56,
                10_149_254.190_143_095,
                7_080_619.717_464_635,
                0.9999977,
            ],
        ),
        (
            [80.0, 0.0, 80.0, 179.5, 80.0, 90.0, 80.0, -90.3],
            [
                89.948_558_129_602_73,
                120.787_319_098_757_95,
                1_119_777.602_294_170_5,
                1_111_893.689_826_363,
                0.99999848,
            ],
        ),
        (
            [-33.9, 18.4, -34.6, -58.4, -60.0, -20.0, -10.0, -15.0],
            [
                -40.960_243_114_719_17,
                -17.218_765_865_040_33,
                3_224_450.465_744_461_4,
                2_126_633.628_390_013,
                0.99315836,
            ],
        ),
    ];

    #[test]
    fn agrees_with_quadruple_precision() {
        let far = |lat: f64, a: f64, b: f64| 111e3 * lat.to_radians().cos() * ang(a - b).abs();
        for (x, [lat, lon, s1, s2, sine]) in CROSSINGS {
            let y = everywhere(Nearest, &[x])[0];
            let error = [
                111e3 * (y[0] - lat).abs(),
                far(lat, y[1], lon),
                (y[2] - s1).abs(),
                (y[3] - s2).abs(),
            ];
            assert!(error.iter().all(|e| e * sine <= 6e-9), "{x:?}: {error:?}");
        }
        for (x, [lat, lon, s1, s2, sine]) in SEGMENTS {
            let y = everywhere(Segments, &[x])[0];
            let error = [
                111e3 * (y[0] - lat).abs(),
                far(lat, y[1], lon),
                (y[2] - s1).abs(),
                (y[3] - s2).abs(),
            ];
            assert!(error.iter().all(|e| e * sine <= 6e-9), "{x:?}: {error:?}");
        }
    }

    fn ang(d: f64) -> f64 {
        d - 360.0 * f_rint(d / 360.0)
    }

    /// Distance between the ends of both geodesics.
    fn gap([lat1, lon1, azi1, lat2, lon2, azi2]: [f64; 6], s1: f64, s2: f64) -> f64 {
        let p = geodesic_direct_scalar(lat1, lon1, azi1, s1);
        let q = geodesic_direct_scalar(lat2, lon2, azi2, s2);
        geodesic_distance_scalar(p.0, p.1, q.0, q.1)
    }

    #[test]
    fn small_angles_and_special_directions() {
        let mut random = Random(5);
        for i in 0..4000 {
            // Two geodesics through one point with a small angle between them
            let center = random.point(0, [0.0; 2]);
            let azi = random.between(-180.0, 180.0);
            let turn = 10f64.powi(-(i % 9)) * random.between(0.1, 1.0);
            let back = if i % 2 == 0 { 0.0 } else { 180.0 };
            let ways = [(); 2].map(|()| random.between(-9.9e6, 9.9e6));
            let one = geodesic_direct_scalar(center[0], center[1], azi, ways[0]);
            let two = geodesic_direct_scalar(center[0], center[1], azi + turn + back, ways[1]);
            let x = [one.0, one.1, one.2, two.0, two.1, two.2];
            let [lat, lon, s1, s2] = single(Nearest, x);
            assert!(lat.abs() <= 90.0 && (-180.0..180.0).contains(&lon), "{x:?}");
            assert!(gap(x, s1, s2) <= 1.2e-8, "{x:?}: {s1} {s2}");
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
                            let [lat, lon2, s1, s2] = single(Nearest, x);
                            if lat.is_nan() {
                                assert!(lon2.is_nan() && s1.is_nan() && s2.is_nan());
                                continue;
                            }
                            assert!((-180.0..180.0).contains(&lon2), "{x:?}");
                            hits += 1;
                            assert!(gap(x, s1, s2) <= 1.2e-8, "{x:?}: {s1} {s2}");
                        }
                    }
                }
            }
        }
        assert!(hits > 10_000, "{hits}");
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
            lines.push([p[0], p[1], azi, q[0], q[1], azi + random.between(0.0, turn)]);
            segments.push([p[0], p[1], r[0], r[1], q[0], q[1], s[0], s[1]]);
        }
        for bad in [f64::NAN, f64::INFINITY, 91.0, 1e300] {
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
        everywhere(Nearest, &lines);
        let hits = everywhere(Segments, &segments);
        assert!(hits.iter().filter(|x| x[0].is_finite()).count() > 50);
    }
}
