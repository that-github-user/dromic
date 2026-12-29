//! The point of a WGS84 loxodrome next to a given point, from two exact geodesics and without iteration.
//!
//! In the Mercator plane a loxodrome is a straight line. Its distance `p` from the given point is known
//! from the coordinates alone. On the ellipsoid the nearest point of the loxodrome is the foot of a
//! geodesic that meets it at a right angle. Let `chi` be the arc of this geodesic on the auxiliary
//! sphere. The latitude of the foot and the longitude on the sphere are elementary functions of `chi`,
//! because the azimuth at the foot is known. Together with the integrals of the geodesic, and with the
//! isometric latitude, they give the function `p(chi)`, which has to have the given value.
//!
//! Lengths next to the foot are larger by the factor `a cos(beta)` than in the Mercator plane.
//! Therefore the distance `x` in meters satisfies
//!
//! ```text
//! d x = a cos(beta) d p.
//! ```
//!
//! The factor is positive and bounded between the poles, so a small error of `p` stays small. The foot
//! itself moves along the loxodrome at a rate that has a closed form as well, see [`Problem::drift`].
//!
//! - **Start.** For `|p| <= 0.4` a polynomial in `p` gives `chi` to a few digits. For larger values
//!   the start is the foot on the sphere. It is a zero of the function
//!   `H(t) = Re(exp(-i alpha) sinh(zeta(t)))` minus a constant, where `zeta` runs along the line in the
//!   Mercator plane. `H` is an entire function, and the quotient of two sums over six equally spaced
//!   samples in `|t| <= 1.1` gives the zero.
//! - **First geodesic.** The gap between `p(chi)` for the start and the given value, with the slope
//!   and the curvature of `p(chi)`, leads to a second arc.
//! - **Second geodesic.** The gap `delta` that is left in the Mercator plane is smaller than `6e-9`.
//!   The rates of both distances remove it. What remains is a term of the order `delta^2 / 2`, and
//!   `delta` is known, so every result carries its own bound.
//!
//! An oblique loxodrome turns about the poles infinitely often and passes the given point again and
//! again. The result belongs to the turns next to the segment: the longitude of the given point lies at
//! most half a revolution before the first point of the segment or behind the second one. Only if a
//! pole is nearer than the feet on these turns, the nearest point of all turns is returned.
//!
//! The vectors leave over the points beyond 0.89 of the distance to the pole, and points with two feet
//! at almost the same distance. For them the start comes from a fixed number of samples of `H`
//! ([`Passage`]), and the same two geodesics follow. Only if the nearest and the farthest point of a
//! passage almost meet, the distance itself is sampled along the curve ([`nearest_on_curve`]).

use core::f64::consts::{FRAC_PI_2, PI, TAU};

use crate::constants::{DEG2RAD, RAD2DEG, WGS84_A};
use crate::geodesic::inverse_samples::{
    ArcIntegral, DEGREE, InverseSeries, Point, difference, distance_simd, first, rotation,
    single_point, slowness, slowness_of_degree,
};
use crate::geodesic::scalar::{geodesic_distance_scalar, geodesic_inverse_scalar};
use crate::geometry::geodesic_foot::{
    Curve, NODES as CHEBYSHEV, ROUGH_REDUCED, clamped, nearest_on_curve, quotient, spread,
};
use crate::geometry::geodesic_lines::{Along, MANY_TURNS, SERIES, coincident};
use crate::geometry::lanes::{Lanes, attempt, single};
use crate::math::{ang_diff, canon_zero, f_atan2, f_rint, rem360_ieee};
use crate::simd::math::{
    asinh_fast, atan2_rad_simd, atan2d_lat_simd, sin_deg_lean, sincos_rad_simd,
};
use crate::simd::{SimdF64, SimdKernel, dispatch, dispatch_single};

/// The polynomial gives the start for distances in the Mercator plane up to this value.
const NEAR: f64 = 0.4;
/// The gap in the Mercator plane that the second geodesic may leave, times `1 + |drift|`.
const GAP: f64 = 6e-9;
/// Half the distance between the samples of `H`.
const PART: f64 = 0.22;
/// A little less than a quarter of a revolution.
const QUARTER: f64 = 1.5;
/// Smaller segments in the Mercator plane have no accurate square.
const TINY: f64 = 1e-140;
/// `2^900`.
const LARGE: f64 = f64::from_bits((1023 + 900) << 52);
/// Relative difference of two distances that the start can still tell apart.
const SAME: f64 = 1e-4;
/// Square of the largest distance on the sphere, in units of the sine of the distance to the pole.
const BEYOND: f64 = 0.79;

/// `t_m / (2 m + 1)` for the polynomial `1 / (1 + w) = sum_m t_m sin(beta)^(2 m)`.
const PARALLELS: [f64; DEGREE + 1] = {
    let t = slowness(InverseSeries::WGS84.e2);
    let mut c = [0.0; DEGREE + 1];
    let mut m = 0;
    while m <= DEGREE {
        c[m] = t[m] / (2 * m + 1) as f64;
        m += 1;
    }
    c
};

/// The same with a polynomial of degree 2 in `sin(beta)^2`.
const ROUGH_PARALLELS: [f64; 3] = {
    let t = slowness_of_degree(InverseSeries::WGS84.e2, 2);
    [t[0], t[1] / 3.0, t[2] / 5.0]
};

/// `int w d beta = c_0 beta + sum_k (c_k / 2) sin(2 k beta)`.
const MERIDIAN: [f64; 5] = {
    let n = {
        let f = 1.0 - InverseSeries::WGS84.f1;
        f / (2.0 - f)
    };
    let n2 = n * n;
    let c0 = (1.0 + n2 / 4.0 + n2 * n2 / 64.0) / (1.0 + n);
    [
        c0,
        c0 * n * (-1.0 + n2 * (3.0 / 8.0 - n2 / 16.0)),
        c0 * n2 * (-1.0 / 8.0 + n2 / 16.0),
        c0 * n * n2 * (-1.0 / 24.0 + n2 * (3.0 / 128.0)),
        c0 * n2 * n2 * (-5.0 / 256.0),
    ]
};

/// Mean value of `1 / (1 + w)` for `sin(beta)` between two values.
#[inline(always)]
fn mean_slowness<S: SimdF64, const ROUGH: bool>(s1: S, s2: S) -> S {
    // Complete symmetric polynomials of degree 2, 4, ...
    let (q, r) = (s1.fma(s1, s2.mul(s2)), s1.mul(s2));
    let r2 = r.mul(r);
    let h1 = q.add(r);
    let h2 = q.fmsub(h1, r2);
    if ROUGH {
        // With an error of about 1e-9
        let c = |m: usize| S::splat(ROUGH_PARALLELS[m]);
        return h2.fma(c(2), h1.fma(c(1), c(0)));
    }
    let c = |m: usize| S::splat(PARALLELS[m]);
    let h3 = q.fmsub(h2, r2.mul(h1));
    let h4 = q.fmsub(h3, r2.mul(h2));
    let h5 = q.fmsub(h4, r2.mul(h3));
    let low = h1.fma(c(1), c(0));
    let high = h3.fma(c(3), h2.mul(c(2)));
    low.add(high.add(h5.fma(c(5), h4.mul(c(4)))))
}

/// An integral along the perpendicular with an error of about `1e-9`, from the point with
/// `s = sin(beta)` and `g = cos(beta) cos(azimuth)` to that with `s3` and `g3`. `square` is
/// `cos(alpha_0)^2`.
#[inline(always)]
fn rough<S: SimdF64>(
    table: &ArcIntegral,
    square: S,
    sigma: S,
    [s, g]: [S; 2],
    [s3, g3]: [S; 2],
) -> S {
    let (a, h) = (&table.a, &table.h);
    let low = square.fma(S::splat(2.0 * h[1][0]), S::splat(2.0 * h[0][0]));
    let high = S::splat(2.0 * h[0][1]);
    let mean = square.fma(square.fma(S::splat(a[2]), S::splat(a[1])), S::splat(a[0]));
    let ends = s.mul(g).fmsub(
        high.fma(s.mul(s), low),
        s3.mul(g3).mul(high.fma(s3.mul(s3), low)),
    );
    mean.fma(sigma, ends)
}

/// The change from one parallel to another one.
#[derive(Copy, Clone)]
struct Step<S> {
    /// Sine and cosine of the difference of the reduced latitudes
    sin: S,
    cos: S,
    /// Difference of the isometric latitudes
    psi: S,
}

impl<S: SimdF64> Step<S> {
    #[inline(always)]
    fn new([s1, c1]: [S; 2], [s2, c2]: [S; 2], sin: S, cos: S) -> Self {
        let one = S::splat(1.0);
        // sin(beta_2) - sin(beta_1), and the same divided by the cosines
        let ahead = cos.cmp_gt(S::splat(0.0));
        let top = S::select(ahead, sin.mul(c1.add(c2)), s2.sub(s1));
        let bottom = S::select(ahead, one.add(cos), one);
        let cc = c1.mul(c2);
        let x = top.div(bottom.mul(cc));
        let gap = x.mul(cc);
        let less = S::splat(SERIES.e2).mul(gap.mul(mean_slowness::<S, false>(s1, s2)));
        Self {
            sin,
            cos,
            psi: asinh_fast(x).sub(less),
        }
    }

    /// Between two points.
    #[inline(always)]
    fn between(p: &Point<S>, q: &Point<S>) -> Self {
        // Small differences of the latitudes enter without cancellation
        let limit = S::splat(45.0);
        let angle = q.lat.sub(p.lat);
        let small = sin_deg_lean(angle.max(limit.neg()).min(limit));
        let sin = S::select(
            angle.abs().cmp_le(limit),
            p.sine_of_reduced(q, small, SERIES),
            p.c.fmsub(q.s, p.s.mul(q.c)),
        );
        let cos = p.c.fma(q.c, p.s.mul(q.s));
        Self::new([p.s, p.c], [q.s, q.c], sin, cos)
    }

    /// Length of the meridian in units of `a`, with `cos(beta_1 + beta_2)`.
    #[inline(always)]
    fn meridian(&self, sum: S) -> S {
        let c = |k: usize| S::splat(MERIDIAN[k]);
        let (x, y) = (sum.add(sum), self.cos.add(self.cos));
        // 2 cos(k (beta_1 + beta_2)) and sin(k (beta_2 - beta_1)) / sin(beta_2 - beta_1)
        let two = S::splat(2.0);
        let t2 = x.fmsub(x, two);
        let t3 = x.fmsub(t2, x);
        let t4 = x.fmsub(t3, t2);
        let u3 = y.fmsub(y, S::splat(1.0));
        let u4 = y.fmsub(u3, y);
        let low = t2.mul(y).fma(c(2), x.mul(c(1)));
        let high = t4.mul(u4).fma(c(4), t3.mul(u3).mul(c(3)));
        let ends = S::splat(0.5).mul(low.add(high));
        c(0).fma(atan2_rad_simd(self.sin, self.cos), self.sin.mul(ends))
    }

    /// Length along a loxodrome in units of `a`, divided by that in the Mercator plane.
    #[inline(always)]
    fn radius(&self, [s1, c1]: [S; 2], [s2, c2]: [S; 2]) -> S {
        let zonal = self.psi.cmp_eq(S::splat(0.0));
        let length = self.meridian(c1.fmsub(c2, s1.mul(s2)));
        S::select(
            zonal,
            c1,
            length.div(S::select(zonal, S::splat(1.0), self.psi)),
        )
    }

    /// Length along a loxodrome in units of `a`, from the cosine of its azimuth and from its length
    /// `flat` in the Mercator plane.
    #[inline(always)]
    fn along(&self, [s1, c1]: [S; 2], [s2, c2]: [S; 2], ca: S, flat: S) -> S {
        let (zero, one) = (S::splat(0.0), S::splat(1.0));
        let zonal = S::mask_or(self.psi.cmp_eq(zero), ca.cmp_eq(zero));
        let length = self.meridian(c1.fmsub(c2, s1.mul(s2)));
        // Next to a pole the isometric latitude is not accurate, but the length of the meridian is
        let polar = S::splat(8.0)
            .mul(c2)
            .mul(self.psi.abs())
            .cmp_lt(length.mul(ca).abs());
        let top = S::select(
            zonal,
            c1.mul(flat),
            S::select(polar, length, length.mul(flat)),
        );
        top.div(S::select(zonal, one, S::select(polar, ca, self.psi)))
    }
}

/// The difference of the longitudes in radians, at most half a revolution.
#[inline(always)]
fn longitude<S: SimdF64>(p: &Point<S>, q: &Point<S>) -> S {
    let half = S::splat(180.0);
    let (d, lo) = difference(p.lon, q.lon);
    let turns = d.mul(S::splat(1.0 / 360.0)).round_ties_even();
    let r = turns.fnmadd(S::splat(360.0), d);
    // Half a revolution goes in the direction of the given numbers
    let side = S::select(lo.cmp_eq(S::splat(0.0)), d, lo.neg());
    let r = S::select(r.abs().cmp_eq(half), half.copysign(side), r);
    let rad = S::splat(DEG2RAD);
    r.fma(rad, lo.mul(rad))
}

/// A segment of a loxodrome.
#[derive(Copy, Clone, Debug)]
pub(crate) struct RhumbLeg<S> {
    pub(crate) p1: Point<S>,
    pub(crate) p2: Point<S>,
    /// Sine and cosine of the azimuth
    azimuth: [S; 2],
    /// Difference of the longitudes in radians
    lambda: S,
    /// Length in the Mercator plane, and in meters
    size: S,
    pub(crate) length: S,
}

impl<S: SimdF64> RhumbLeg<S> {
    /// The segment between two points. It is not valid if one of them is a pole, and for a size below
    /// [`TINY`] divided by `scale`.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn new(p1: Point<S>, p2: Point<S>, scale: f64) -> Self {
        let lambda = longitude(&p1, &p2);
        let step = Step::between(&p1, &p2);
        let scale = S::splat(scale);
        let (x, y) = (lambda.mul(scale), step.psi.mul(scale));
        let size = x.fma(x, y.mul(y)).sqrt();
        let inv = S::splat(1.0).div(size);
        let radius = step.radius([p1.s, p1.c], [p2.s, p2.c]);
        let size = size.div(scale);
        Self {
            p1,
            p2,
            azimuth: [x.mul(inv), y.mul(inv)],
            lambda,
            size,
            length: S::splat(SERIES.a).mul(radius).mul(size),
        }
    }

    /// The same segment in all lanes.
    #[inline(always)]
    fn splat(leg: &RhumbLeg<f64>) -> Self {
        Self {
            p1: Point::splat(&leg.p1),
            p2: Point::splat(&leg.p2),
            azimuth: leg.azimuth.map(S::splat),
            lambda: S::splat(leg.lambda),
            size: S::splat(leg.size),
            length: S::splat(leg.length),
        }
    }
}

/// The given point and the azimuth of the loxodrome.
struct Problem<S> {
    s3: S,
    c3: S,
    sa: S,
    ca: S,
}

/// The right triangle for one arc `chi`, without angles.
#[derive(Copy, Clone)]
struct Shape<S> {
    sine: S,
    cosine: S,
    /// Sine and cosine of the reduced latitude of the foot, and the reciprocal of the cosine
    s: S,
    c: S,
    inv: S,
    /// `sin(beta_3) - sin(beta)`
    gap: S,
    /// `cos(beta_3)` times the cosine and the sine of the longitude `omega` on the sphere
    x: S,
    y: S,
}

/// The same triangle on the ellipsoid.
struct Triangle<S> {
    /// Differences of the longitude and of the isometric latitude from the foot to the given point
    lambda: S,
    psi: S,
    /// `Gamma` and `cos(beta) sin(azimuth)` of the perpendicular
    gamma: S,
    sin0: S,
    /// `cos(beta) cos(azimuth)` at the foot and at the given point
    g: S,
    g3: S,
}

/// The first geodesic, with its longitude and its isometric latitude on the sphere.
struct Center<S: SimdF64> {
    near: S::Mask,
    shape: Shape<S>,
    omega: S,
    u: S,
    chi: S,
    /// `cos(beta_3)^(-2)`
    square: S,
}

/// Distances in meters.
struct Distances<S, M> {
    right: S,
    along: S,
    /// Cosine of the reduced latitude of the foot
    radius: S,
    /// Cosine of the longitude between the foot and the given point, times that of its latitude
    root: S,
    /// Whether the gap of the second geodesic is small enough
    good: M,
}

/// Start for the first geodesic.
struct Start<S: SimdF64> {
    chi: S,
    /// Whether the point is next to the loxodrome
    near: S::Mask,
    good: S::Mask,
}

/// A point of the Mercator plane.
struct Place<S> {
    /// `cos(beta_3) sinh(psi)` and `cos(beta_3) cosh(psi)`
    sinh: S,
    cosh: S,
    /// Sine and cosine of the longitude, which starts from the given point
    sin: S,
    cos: S,
}

impl<S: SimdF64> Place<S> {
    /// The real part of `sinh(zeta) exp(-i alpha)`, times `cos(beta_3)`.
    #[inline(always)]
    fn along(&self, sa: S, ca: S) -> S {
        ca.fma(self.sinh.mul(self.cos), sa.mul(self.cosh.mul(self.sin)))
    }
}

/// A complex number.
#[derive(Copy, Clone)]
struct Complex<S>(S, S);

impl<S: SimdF64> Complex<S> {
    #[inline(always)]
    fn plus(self, o: Self) -> Self {
        Self(self.0.add(o.0), self.1.add(o.1))
    }

    #[inline(always)]
    fn minus(self, o: Self) -> Self {
        Self(self.0.sub(o.0), self.1.sub(o.1))
    }

    #[inline(always)]
    fn times(self, o: Self) -> Self {
        Self(self.real(o), self.0.fma(o.1, self.1.mul(o.0)))
    }

    /// The real part of the product.
    #[inline(always)]
    fn real(self, o: Self) -> S {
        self.0.fmsub(o.0, self.1.mul(o.1))
    }

    /// `cosh` and `sinh` for an absolute value up to 0.25, with an error of about `1e-10`.
    #[inline(always)]
    fn hyperbolic(self) -> (Self, Self) {
        let (x, y) = (self.0.mul(self.0), self.1.mul(self.1).neg());
        let (cosh, sinh) = (even(x), self.0.mul(odd(x)));
        let (cos, sin) = (even(y), self.1.mul(odd(y)));
        (
            Self(cosh.mul(cos), sinh.mul(sin)),
            Self(sinh.mul(cos), cosh.mul(sin)),
        )
    }
}

/// `cosh(sqrt(z))` for `|z| <= 0.0625`, which is `cos(sqrt(-z))` for negative values.
#[inline(always)]
fn even<S: SimdF64>(z: S) -> S {
    let c = z.fma(S::splat(1.0 / 720.0), S::splat(1.0 / 24.0));
    z.fma(z.fma(c, S::splat(0.5)), S::splat(1.0))
}

/// `sinh(sqrt(z)) / sqrt(z)` for `|z| <= 0.0625`.
#[inline(always)]
fn odd<S: SimdF64>(z: S) -> S {
    let c = z.fma(S::splat(1.0 / 5040.0), S::splat(1.0 / 120.0));
    z.fma(z.fma(c, S::splat(1.0 / 6.0)), S::splat(1.0))
}

impl<S: SimdF64> Start<S> {
    #[inline(always)]
    fn select(mask: S::Mask, a: Self, b: Self) -> Self {
        Self {
            chi: S::select(mask, a.chi, b.chi),
            near: S::mask_or(S::mask_and(mask, a.near), S::mask_andnot(b.near, mask)),
            good: S::mask_or(S::mask_and(mask, a.good), S::mask_andnot(b.good, mask)),
        }
    }

    /// Whether this foot is nearer than the other one, and whether the start is not accurate enough to
    /// decide.
    #[inline(always)]
    fn nearer(&self, other: &Self) -> (S::Mask, S::Mask) {
        let (one, two) = (self.chi.abs(), other.chi.abs());
        let nearer = S::mask_and(
            self.good,
            S::mask_or(S::mask_not(other.good), one.cmp_lt(two)),
        );
        let same = one.sub(two).abs().cmp_le(two.mul(S::splat(SAME)));
        (
            nearer,
            S::mask_and(same, S::mask_and(self.good, other.good)),
        )
    }
}

/// `sinh(x)` and `cosh(x)` for `|x| <= 100` with an error of about `1e-9`.
#[inline(always)]
fn hyperbolic<S: SimdF64>(x: S) -> (S, S) {
    let (half, one) = (S::splat(0.5), S::splat(1.0));
    let k = x.mul(S::splat(core::f64::consts::LOG2_E)).round_ties_even();
    let r = k.fnmadd(S::splat(core::f64::consts::LN_2), x);
    let r2 = r.mul(r);
    let odd = r.mul(r2.fma(
        r2.fma(
            r2.fma(S::splat(1.0 / 5040.0), S::splat(1.0 / 120.0)),
            S::splat(1.0 / 6.0),
        ),
        one,
    ));
    let even = r2.fma(
        r2.fma(
            r2.fma(
                r2.fma(S::splat(1.0 / 40_320.0), S::splat(1.0 / 720.0)),
                S::splat(1.0 / 24.0),
            ),
            half,
        ),
        one,
    );
    let (up, down) = (k.pow2i(), k.neg().pow2i());
    let (up, down) = (
        even.add(odd).mul(up.mul(half)),
        even.sub(odd).mul(down.mul(half)),
    );
    (up.sub(down), up.add(down))
}

impl<S: SimdF64> Problem<S> {
    /// `sine` and `versine` are `sin(chi)` and `1 - cos(chi)`.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn shape(&self, [sine, versine]: [S; 2]) -> Shape<S> {
        let Self { s3, c3, sa, ca } = *self;
        let one = S::splat(1.0);
        let cosine = one.sub(versine);
        let y = ca.mul(sine);
        let x = c3.sub(y).mul(c3.add(y)).sqrt();
        let z = sa.mul(sine);
        let r = cosine.fma(cosine, z.mul(z));
        // r times the cosine of the latitude of the foot, and times sin(beta_3) - sin(beta)
        let c = cosine.fmsub(x, z.mul(s3));
        let gap = z.fmsub(z, cosine.mul(versine)).fmsub(s3, z.mul(x));
        let both = one.div(r.mul(c));
        let shrink = both.mul(c);
        let gap = gap.mul(shrink);
        Shape {
            sine,
            cosine,
            s: s3.sub(gap),
            c: c.mul(shrink),
            inv: r.mul(r).mul(both),
            gap,
            x,
            y,
        }
    }

    /// The first geodesic.
    #[inline(always)]
    fn center(&self, start: &Start<S>, angle: [S; 2]) -> Center<S> {
        let shape = self.shape(angle);
        let inv = S::splat(1.0).div(self.c3);
        Center {
            near: start.near,
            omega: atan2_rad_simd(shape.y, shape.x),
            u: asinh_fast(shape.gap.mul(shape.inv).mul(inv)),
            shape,
            chi: start.chi,
            square: inv.mul(inv),
        }
    }

    /// Longitude and isometric latitude for the second geodesic.
    #[inline(always)]
    fn beside(&self, a: &Shape<S>, o: &Center<S>) -> [S; 2] {
        // Sine of the difference of the longitudes, and sinh of that of the isometric latitudes
        let d = a.y.fmsub(o.shape.x, a.x.mul(o.shape.y)).mul(o.square);
        let inv = a.inv.mul(o.shape.inv);
        let mut e = a.gap.sub(o.shape.gap).mul(inv);
        if !S::all_true(o.near) {
            // Next to a pole the sines are almost equal. The same from the difference of the latitudes
            let turn = o.shape.s.fmsub(a.c, o.shape.c.mul(a.s));
            let half = turn.mul(turn).fma(S::splat(0.125), S::splat(0.5));
            let far = turn.mul(a.c.add(o.shape.c)).mul(inv.mul(half));
            e = S::select(o.near, e, far);
        }
        let (d2, e2) = (d.mul(d), e.mul(e));
        let (c3, c5) = (S::splat(1.0 / 6.0), S::splat(3.0 / 40.0));
        [
            o.omega.add(d.mul(d2).fma(d2.fma(c5, c3), d)),
            o.u.add(e.mul(e2).fma(e2.fmsub(c5, c3), e)),
        ]
    }

    /// The triangle on the ellipsoid.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn triangle<const ROUGH: bool>(&self, chi: S, a: &Shape<S>, [omega, u]: [S; 2]) -> Triangle<S> {
        let (sin0, g) = (a.c.mul(self.ca), a.c.mul(self.sa).neg());
        let g3 = g.fmsub(a.cosine, a.s.mul(a.sine));
        let square = sin0.fnmadd(sin0, S::splat(1.0));
        let e2 = S::splat(SERIES.e2);
        let integral = if ROUGH {
            rough(&SERIES.slope, square, chi, [a.s, g], [self.s3, g3])
        } else {
            let square2 = square.mul(square);
            let table = &SERIES.longitude;
            let mean = table.mean(square, square2);
            Along::new(table, mean, square, square2, a.s, g).to(chi, self.s3, g3)
        };
        let gamma = e2.mul(sin0).mul(integral);
        Triangle {
            lambda: omega.sub(gamma),
            psi: u.sub(e2.mul(a.gap.mul(mean_slowness::<S, ROUGH>(a.s, self.s3)))),
            gamma,
            sin0,
            g,
            g3,
        }
    }

    /// The start for a point next to the loxodrome.
    #[inline(always)]
    fn near(&self, p: S) -> Start<S> {
        let Self { s3, c3, sa, ca } = *self;
        let one = S::splat(1.0);
        // p / w, with 1 / w^2 = 1 + y + ...
        let y = S::splat(SERIES.e2).mul(c3.mul(c3));
        let q = y.mul(y.fma(S::splat(0.375), S::splat(0.5))).fma(p, p);
        let (b2, s2) = (ca.mul(ca), s3.mul(s3));
        let bs = b2.mul(s2);
        let slant = sa.mul(s3);
        // (b2 - 1 + 2 s2 - 3 b2 s2) / 6
        let third = S::splat(1.0 / 6.0)
            .mul(b2.sub(one).add(s2.add(s2)))
            .sub(S::splat(0.5).mul(bs));
        // slant (5 - 10 b2 - 6 s2 + 15 b2 s2) / 24
        let fourth = slant.mul(S::splat(0.625).fma(
            bs,
            S::splat(5.0 / 24.0).sub(S::splat(5.0 / 12.0).fma(b2, S::splat(0.25).mul(s2))),
        ));
        let second = S::splat(-0.5).mul(y.fma(slant, slant));
        let series = q.fma(q.fma(q.fma(fourth, third), second), one);
        let near = p.abs().cmp_le(S::splat(NEAR));
        Start {
            chi: c3.mul(q).mul(series),
            near,
            good: near,
        }
    }

    /// The start for other points, from the foot on the sphere.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn far(&self, p: S) -> Start<S> {
        let Self { s3, sa, ca, .. } = *self;
        let part = S::splat(PART);
        // c3 sinh(zeta) and c3 cosh(zeta) times exp(-i alpha) at the foot in the Mercator plane
        let x = self.at(p, S::splat(0.0));
        let back = Complex(ca, sa.neg());
        let a = Complex(x.sinh.mul(x.cos), x.cosh.mul(x.sin)).times(back);
        let b = Complex(x.cosh.mul(x.cos), x.sinh.mul(x.sin)).times(back);
        // cosh(tau) and sinh(tau) for tau = PART exp(i alpha), and the same for 3 tau and 5 tau
        let (cosh, sinh) = Complex(ca.mul(part), sa.mul(part)).hyperbolic();
        let square = cosh.times(cosh);
        let two = Complex(
            square.0.fma(S::splat(4.0), S::splat(-2.0)),
            square.1.mul(S::splat(4.0)),
        );
        let cosh3 = two.times(cosh).minus(cosh);
        let cosh5 = two.times(cosh3).minus(cosh);
        let sinh3 = two.times(sinh).plus(sinh);
        let sinh5 = two.times(sinh3).minus(sinh);
        // Half the sums and half the differences of H(t) and H(-t)
        let level = ca.mul(s3);
        let (e1, o1) = (a.real(cosh).sub(level), b.real(sinh));
        let (e3, o3) = (a.real(cosh3).sub(level), b.real(sinh3));
        let (e5, o5) = (a.real(cosh5).sub(level), b.real(sinh5));
        // Products of both values
        let d1 = e1.sub(o1).mul(e1.add(o1));
        let d3 = e3.sub(o3).mul(e3.add(o3));
        let d5 = e5.sub(o5).mul(e5.add(o5));
        // The weights are 10, -5, 1
        let w1 = S::splat(10.0).mul(d3).mul(d5);
        let w3 = S::splat(-5.0).mul(d1).mul(d5);
        let w5 = d1.mul(d3);
        let top = w1.fma(
            e1,
            S::splat(3.0).mul(w3).fma(e3, S::splat(5.0).mul(w5).mul(e5)),
        );
        let bottom = w1.fma(o1, w3.fma(o3, w5.mul(o5)));
        self.start(p, top.div(bottom).mul(part.neg()))
    }

    /// The start from the foot on the sphere, which is the point `t` of the line.
    #[inline(always)]
    fn start(&self, p: S, t: S) -> Start<S> {
        let Self { s3, c3, sa, ca } = *self;
        let x = self.at(p, t);
        let inv = S::splat(1.0).div(x.cosh);
        let (s, c) = (x.sinh.mul(inv), c3.mul(inv));
        let north = c.mul(x.sinh.fnmadd(x.cos, s3));
        let east = c3.mul(x.sin).neg();
        let up = inv.mul(x.sinh.fma(s3, c3.mul(c3).mul(x.cos)));
        let right = ca.fmsub(east, sa.mul(north));
        let ahead = sa.fma(east, ca.mul(north));
        let chi = atan2_rad_simd(right, up);
        // First term of the difference between ellipsoid and sphere
        let shift = S::splat(0.5 * SERIES.e2)
            .mul(c)
            .mul(ca.mul(ca).mul(c).fmsub(chi, sa.mul(s3.sub(s))));
        let zero = S::splat(0.0);
        let good = S::mask_and(
            S::mask_and(
                ahead.abs().cmp_le(c.mul(S::splat(0.004))),
                right.mul(right).cmp_le(c3.mul(c3).mul(S::splat(BEYOND))),
            ),
            S::mask_and(up.cmp_gt(zero), x.cos.cmp_gt(zero)),
        );
        Start {
            chi: chi.add(shift),
            near: zero.cmp_gt(zero),
            good,
        }
    }

    /// The point `t` of the line in the Mercator plane that has the distance `p` from the given point.
    #[inline(always)]
    fn at(&self, p: S, t: S) -> Place<S> {
        let (sh, ch) = hyperbolic(p.fma(self.sa, t.mul(self.ca)));
        let (sin, cos) = sincos_rad_simd(t.fmsub(self.sa, p.mul(self.ca)));
        Place {
            sinh: self.s3.fma(ch, sh),
            cosh: self.s3.fma(sh, ch),
            sin,
            cos,
        }
    }

    /// Whether the sphere has no foot next to the line that is nearer than the pole.
    ///
    /// On the side of the pole there is always one. On the other side the distance `p` is limited.
    #[inline(always)]
    fn beyond(&self, p: S) -> S::Mask {
        let Self { s3, c3, sa, ca } = *self;
        let one = S::splat(1.0);
        // A little more than the distance to the pole, but not more than a quarter of a revolution, and
        // not beyond the point where the nearest and the farthest point meet
        let sine = c3
            .mul(S::splat(1.01).min(one.div(ca.abs())))
            .min(one)
            .copysign(sa.mul(s3).neg());
        let y = ca.mul(sine);
        let x = c3.fma(c3, y.mul(y).neg()).max(S::splat(0.0)).sqrt();
        let z = sa.mul(sine);
        let square = sine.fnmadd(sine, one).max(S::splat(0.0));
        let cosine = square.sqrt();
        let r = square.add(z.mul(z));
        let c = cosine.fmsub(x, z.mul(s3));
        let gap = s3.fma(r.sub(cosine), z.mul(x).neg());
        let limit = ca.fmsub(atan2_rad_simd(y, x), sa.mul(asinh_fast(gap.div(c3.mul(c)))));
        S::mask_and(
            p.mul(sine).cmp_gt(S::splat(0.0)),
            p.abs().cmp_gt(limit.abs()),
        )
    }

    /// Whether the segment between two arcs of the line in the Mercator plane has certainly no foot.
    #[inline(always)]
    fn without_foot(&self, p: S, from: S, to: S) -> S::Mask {
        let quarter = S::splat(FRAC_PI_2);
        // Less than a quarter of a revolution from the given point
        let shift = p.mul(self.ca);
        let inv = S::splat(1.0).div(self.sa);
        let one = shift.sub(quarter).mul(inv);
        let two = shift.add(quarter).mul(inv);
        let from = one.min(two).max(from);
        let to = one.max(two).min(to);
        let level = self.ca.mul(self.s3);
        let limit = S::splat(0.02);
        let x = self.at(p, from);
        let start = x.along(self.sa, self.ca).sub(level);
        let y = self.at(p, to);
        let end = y.along(self.sa, self.ca).sub(level);
        S::mask_or(
            from.cmp_ge(to),
            S::mask_or(
                start.cmp_gt(limit.mul(x.cosh)),
                end.cmp_lt(limit.mul(y.cosh).neg()),
            ),
        )
    }

    /// The arc of the second geodesic, its triangle, and the gap that it leaves in the Mercator plane.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn foot(&self, p: S, start: &Start<S>) -> (S, Shape<S>, Triangle<S>, S) {
        let (half, one) = (S::splat(0.5), S::splat(1.0));
        let (sin, cos) = sincos_rad_simd(start.chi.mul(half));
        let twice = sin.add(sin);
        let angle = [twice.mul(cos), twice.mul(sin)];
        let o = self.center(start, angle);
        let x = self.triangle::<true>(o.chi, &o.shape, [o.omega, o.u]);
        let gap = self.gap(p, &x);

        // Here q = d beta / d chi. The slope of p(chi) is 1 / (c (1 + y)) up to terms of order e^4, and
        // its derivative is s q / c^2 up to terms of order e^2
        let Shape { s, c, .. } = o.shape;
        let q = x.g3.div(o.shape.x).neg();
        let bend = s.mul(q);
        let y = S::splat(0.5 * SERIES.e2).mul(c).mul(
            self.sa
                .mul(c)
                .fma(q, self.ca.mul(self.ca).mul(o.chi.fnmadd(bend, c))),
        );
        let t = gap.mul(c).mul(half.mul(bend).fnmadd(gap, one.add(y)));

        let shape = self.shape(turned(&angle, t));
        let chi = o.chi.add(t);
        let x = self.triangle::<false>(chi, &shape, self.beside(&shape, &o));
        let gap = self.gap(p, &x);
        (chi, shape, x, gap)
    }

    /// The rate `d t / d p` at which the foot moves along the loxodrome, both measured in the Mercator
    /// plane, and `1 / w` at the foot.
    ///
    /// The second derivative of the distance along the loxodrome vanishes only where the nearest and
    /// the farthest point meet. With the integral `J = e^2 int sin(beta)^2 / w d chi` of the
    /// perpendicular and with `B = w_3 sin(beta_3) - g_3 J`,
    ///
    /// ```text
    /// d t / d p = b s (c a B + w s g_3) / (c b^2 s B - a w g_3),
    /// ```
    ///
    /// where `a` and `b` are the sine and the cosine of the azimuth, and `s` and `c` those of the
    /// reduced latitude of the foot.
    #[inline(always)]
    fn drift(&self, chi: S, foot: &Shape<S>, x: &Triangle<S>) -> [S; 2] {
        let Self { s3, c3, sa, ca } = *self;
        let one = S::splat(1.0);
        let e2 = S::splat(SERIES.e2);
        let w = |y: S| {
            let c = y.fma(S::splat(1.0 / 16.0), S::splat(0.125));
            y.fnmadd(y.fma(c, S::splat(0.5)), one)
        };
        let Shape { s, c, .. } = *foot;
        let y = e2.mul(c.mul(c));
        let (w1, w3) = (w(y), w(e2.mul(c3.mul(c3))));
        let square = x.sin0.fnmadd(x.sin0, one);
        let j = S::splat(SERIES.f1).mul(rough(&ROUGH_REDUCED, square, chi, [s, x.g], [s3, x.g3]));
        let b = w3.fmsub(s3, x.g3.mul(j));
        let wg = w1.mul(x.g3);
        let up = c.mul(sa).fma(b, s.mul(wg));
        let down = c.mul(ca.mul(ca)).mul(s).fmsub(b, sa.mul(wg));
        // Both vanish on the equator
        let down = S::select(down.cmp_eq(S::splat(0.0)), one, down);
        let inv = {
            let c = y.fma(S::splat(35.0 / 128.0), S::splat(5.0 / 16.0));
            y.fma(y.fma(y.fma(c, S::splat(0.375)), S::splat(0.5)), one)
        };
        [ca.mul(s).mul(up).div(down), inv]
    }

    /// `p - p(chi)`.
    #[inline(always)]
    fn gap(&self, p: S, x: &Triangle<S>) -> S {
        p.sub(self.ca.fmsub(x.lambda, self.sa.mul(x.psi)))
    }

    /// Distances to the right of the loxodrome, and along it from a point with the given latitude. The
    /// given point has the coordinates `across` and `along` in the Mercator plane.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn distances(
        &self,
        from: [S; 2],
        across: S,
        along: S,
        start: &Start<S>,
    ) -> Distances<S, S::Mask> {
        let a = S::splat(SERIES.a);
        let (chi, shape, x, gap) = self.foot(across, start);
        let [drift, inv] = self.drift(chi, &shape, &x);
        let square = x.sin0.fnmadd(x.sin0, S::splat(1.0));
        let square2 = square.mul(square);
        let table = &SERIES.length;
        let t = &table.a;
        let mean = square.mul(square2.fma(
            square2.fma(S::splat(t[5]), square.fma(S::splat(t[4]), S::splat(t[3]))),
            square.fma(S::splat(t[2]), S::splat(t[1])),
        ));
        let rest = Along::new(table, mean, square, square2, shape.s, x.g).to(chi, self.s3, x.g3);
        // From the first point to the foot in the Mercator plane, and on the ellipsoid
        let flat = along
            .sub(self.sa.fma(x.lambda, self.ca.mul(x.psi)))
            .sub(drift.mul(gap));
        let [s1, c1] = from;
        let rise = gap
            .mul(self.ca.fnmadd(drift, self.sa))
            .mul(shape.c.mul(inv));
        let to = [shape.c.fma(rise, shape.s), shape.s.fnmadd(rise, shape.c)];
        let step = Step::new(
            from,
            to,
            c1.fmsub(to[0], s1.mul(to[1])),
            c1.fma(to[1], s1.mul(to[0])),
        );
        Distances {
            right: a.fma(chi, a.mul(shape.c.fma(gap, x.sin0.fnmadd(x.gamma, rest)))),
            along: a.mul(step.along(from, to, self.ca, flat)),
            radius: shape.c,
            root: shape.x,
            good: gap
                .abs()
                .mul(drift.abs().add(S::splat(1.0)))
                .cmp_le(S::splat(GAP)),
        }
    }
}

/// `sin` and `1 - cos` of an angle that is larger by `t`.
#[inline(always)]
fn turned<S: SimdF64>([sine, versine]: &[S; 2], t: S) -> [S; 2] {
    let cosine = S::splat(1.0).sub(*versine);
    let (st, vt) = rotation(t);
    [
        sine.add(cosine.fmsub(st, sine.mul(vt))),
        versine.add(sine.fma(st, cosine.mul(vt))),
    ]
}

/// Distances from a segment to a point, `right` of the segment and `along` it. The mask holds the lanes
/// that are complete.
#[inline(always)]
fn cross_track_simd<S: SimdF64>(leg: &RhumbLeg<S>, p: &Point<S>, clamp: bool) -> ([S; 2], S::Mask) {
    let zero = S::splat(0.0);
    let [sa, ca] = leg.azimuth;
    let problem = Problem {
        s3: p.s,
        c3: p.c,
        sa,
        ca,
    };
    let lambda = longitude(&leg.p1, p);
    let step = Step::between(&leg.p1, p);

    // The same point one revolution farther, if it is as close to the segment
    let side = S::splat(1.0).copysign(leg.lambda);
    let whole = side.mul(S::splat(TAU));
    let gap = lambda.mul(side).neg();
    let other_gap = S::splat(TAU).sub(gap).sub(leg.lambda.abs());
    let mut both = other_gap.cmp_le(S::splat(PI));
    let mut lambda = lambda;
    if clamp {
        // Only the point with the smaller difference of the longitudes can have its foot on the segment
        let next = S::mask_and(both, other_gap.cmp_lt(gap));
        lambda = S::select(next, lambda.add(whole), lambda);
        both = zero.cmp_gt(zero);
    }
    let mut across = ca.fmsub(lambda, sa.mul(step.psi));
    let mut along = sa.fma(lambda, ca.mul(step.psi));
    let next = whole.fma(ca, across);
    let mut start = problem.near(across);
    let near = S::mask_and(
        start.good,
        S::mask_or(
            S::mask_not(both),
            next.abs().cmp_ge(across.abs().add(across.abs())),
        ),
    );
    // Segments that are certainly without a foot
    let mut ends_only = zero.cmp_gt(zero);
    // Two feet with almost the same distance
    let mut unclear = ends_only;
    if !S::all_true(near) {
        let zonal = ca.cmp_eq(zero);
        let mut other = problem.far(across);
        both = S::mask_and(both, S::mask_not(S::mask_or(near, zonal)));
        if S::any_true(both) {
            let second = problem.far(next);
            let (nearer, same) = second.nearer(&other);
            unclear = S::mask_and(both, same);
            let take = S::mask_and(both, nearer);
            across = S::select(take, next, across);
            along = S::select(take, whole.fma(sa, along), along);
            other = Start::select(take, second, other);
        }
        let known = S::mask_or(S::mask_or(near, zonal), other.good);
        if !S::all_true(known) {
            if clamp {
                let none = problem.without_foot(across, along.neg(), leg.size.sub(along));
                ends_only = S::mask_andnot(none, known);
            } else {
                // All other turns if the pole is nearer than the turns next to the segment
                let mut all = S::mask_andnot(problem.beyond(across), known);
                all = S::mask_and(all, S::mask_or(S::mask_not(both), problem.beyond(next)));
                let period = S::splat(TAU).mul(ca);
                let turns = across.div(period).round_ties_even().neg();
                let first = turns.fma(period, across);
                let back = S::splat(1.0).copysign(first.mul(ca)).neg();
                let second = back.fma(period, first);
                let one = problem.far(first);
                let two = problem.far(second);
                let (take, same) = two.nearer(&one);
                let turns = S::select(take, turns.add(back), turns);
                let best = Start::select(take, two, one);
                all = S::mask_and(all, best.good);
                unclear = S::mask_or(unclear, S::mask_and(all, same));
                across = S::select(all, S::select(take, second, first), across);
                along = S::select(all, turns.mul(S::splat(TAU)).fma(sa, along), along);
                other = Start::select(all, best, other);
            }
        }
        // The foot on a parallel is known
        let parallel = Start {
            chi: atan2_rad_simd(sa.mul(step.sin).neg(), step.cos),
            near: zero.cmp_gt(zero),
            good: zonal,
        };
        start = Start::select(near, start, Start::select(zonal, parallel, other));
    }

    let Distances {
        mut right,
        mut along,
        good: inside,
        ..
    } = problem.distances([leg.p1.s, leg.p1.c], across, along, &start);

    let end = leg.length;
    let mut good = S::mask_and(
        S::mask_or(
            ends_only,
            S::mask_and(S::mask_andnot(start.good, unclear), inside),
        ),
        S::mask_and(
            leg.size.cmp_gt(S::splat(TINY)),
            leg.p1
                .lon
                .abs()
                .max(leg.p2.lon.abs())
                .max(p.lon.abs())
                .cmp_le(S::splat(MANY_TURNS)),
        ),
    );
    if clamp {
        right = S::select(ends_only, across, right);
        let inside = S::mask_and(along.cmp_ge(zero), along.cmp_le(end));
        let inside = S::mask_andnot(inside, ends_only);
        // Up to a quarter of a revolution on both sides of the point, the distance has no maximum, and
        // a foot is nearer than both ends
        let sides = lambda.abs().max(leg.lambda.sub(lambda).abs());
        let sure = S::mask_and(inside, sides.cmp_le(S::splat(QUARTER)));
        if !S::all_true(sure) {
            // The nearer end of the segment, or a foot that is still nearer
            let (d1, known1) = distance_simd(&leg.p1, p, SERIES);
            let (d2, known2) = distance_simd(&leg.p2, p, SERIES);
            let nearer = d1.cmp_le(d2);
            let distance = S::select(nearer, d1, d2);
            let foot = S::mask_and(inside, right.abs().cmp_le(distance));
            let foot = S::mask_or(sure, foot);
            let side = S::select(right.cmp_eq(zero), S::splat(1.0), right);
            right = S::select(foot, right, distance.copysign(side));
            along = S::select(foot, along, S::select(nearer, zero, end));
            good = S::mask_and(good, S::mask_or(sure, S::mask_and(known1, known2)));
        }
    }
    // The ends of the segment themselves
    let at_end = coincident(&leg.p2, p);
    let at_start = coincident(&leg.p1, p);
    right = S::select(S::mask_or(at_start, at_end), zero, right);
    along = S::select(at_start, zero, S::select(at_end, end, along));
    ([right.add(zero), along.add(zero)], good)
}

/// Cross-track and along-track distance of points from one segment.
#[derive(Copy, Clone)]
pub(crate) struct FromRhumbLeg {
    pub(crate) leg: RhumbLeg<f64>,
    pub(crate) clamp: bool,
}

impl Lanes<2, 2> for FromRhumbLeg {
    #[inline(always)]
    fn run<S: SimdF64>(&self, x: &[S; 2]) -> ([S; 2], S::Mask) {
        let leg = RhumbLeg::splat(&self.leg);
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
        if !self.clamp {
            return leg.nearest(&p).map(canon_zero);
        }
        let foot = leg.nearest_inside(&p);
        let side = foot.map_or_else(|side| side, |x| x[0]);
        let end = clamped([&leg.p1, &leg.p2], leg.length, &p, side);
        match foot {
            Ok(x) if x[0].abs() <= end[0].abs() => x.map(canon_zero),
            _ => end,
        }
    }
}

/// The foot on the sphere next to one passage of the loxodrome, for a point that the vectors leave
/// over. The result is the arc of the first geodesic and the foot as a point `t` of the line in the
/// Mercator plane.
struct Passage<'a> {
    problem: &'a Problem<f64>,
    across: f64,
}

/// Samples of the first search on the sphere and of the second one.
const WIDE: usize = 40;
const NARROW: usize = 16;

/// Points `t` of the line on both sides of the foot in the Mercator plane, with growing distances up
/// to 61.
const TIMES: [f64; WIDE / 2] = {
    let mut t = [0.0; WIDE / 2];
    let (mut j, mut x) = (0, 1.118_033_988_749_895);
    while j < WIDE / 2 {
        t[j] = 0.8 * (x - 1.0);
        x *= 1.25;
        j += 1;
    }
    t
};

impl SimdKernel for Passage<'_> {
    type Output = Option<[f64; 2]>;

    /// The function `H(t)` increases as long as the longitude differs by less than a quarter of a
    /// revolution from that of the given point.
    #[inline(always)]
    fn run<S: SimdF64>(self) -> Self::Output {
        let Problem { sa, ca, .. } = *self.problem;
        let problem = Problem::<S>::splat(self.problem);
        let p = self.across;
        let end = TIMES[WIDE / 2 - 1];
        let (mut from, mut to) = (-end, end);
        if sa == 0.0 {
            if (p * ca).abs() >= FRAC_PI_2 {
                return None;
            }
        } else {
            let (x, y) = ((p * ca - FRAC_PI_2) / sa, (p * ca + FRAC_PI_2) / sa);
            from = from.max(x.min(y));
            to = to.min(x.max(y));
        }
        let mut ends = [to; 8];
        ends[0] = from;
        let x = problem.values(p, &ends);
        if !(from < to && x[0] < 0.0 && x[1] > 0.0) {
            return None;
        }
        let mut t = [0.0; WIDE];
        for (j, x) in TIMES.iter().enumerate() {
            t[WIDE / 2 + j] = x.clamp(from, to);
            t[WIDE / 2 - 1 - j] = (-x).clamp(from, to);
        }
        (t[0], t[WIDE - 1]) = (from, to);
        let x = problem.values(p, &t);
        let j = x.iter().position(|x| *x > 0.0).unwrap_or(WIDE - 1).max(1);
        let (from, to) = (t[j - 1], t[j]);
        let mut t = [0.0; NARROW];
        spread(&mut t, from, to);
        let x = problem.values(p, &t);
        let j = x.iter().position(|x| *x > 0.0).unwrap_or(NARROW - 1).max(1);
        let (middle, half) = (0.5 * (t[j - 1] + t[j]), 0.5 * (t[j] - t[j - 1]));
        let t = CHEBYSHEV.map(|[node, _]| half * node + middle);
        let x = problem.values(p, &t);
        let t = half * quotient(&x) + middle;

        let start = problem.start(S::splat(p), S::splat(t));
        Some([first(start.chi), t])
    }
}

/// Both distances for one start.
struct Exact<'a> {
    problem: &'a Problem<f64>,
    from: [f64; 2],
    across: f64,
    along: f64,
    start: f64,
}

impl SimdKernel for Exact<'_> {
    type Output = Distances<f64, bool>;

    #[inline(always)]
    fn run<S: SimdF64>(self) -> Self::Output {
        let zero = S::splat(0.0);
        let start = Start {
            chi: S::splat(self.start),
            near: zero.cmp_gt(zero),
            good: zero.cmp_eq(zero),
        };
        let x = Problem::<S>::splat(self.problem).distances(
            self.from.map(S::splat),
            S::splat(self.across),
            S::splat(self.along),
            &start,
        );
        Distances {
            right: first(x.right),
            along: first(x.along),
            radius: first(x.radius),
            root: first(x.root),
            good: S::all_true(x.good),
        }
    }
}

impl<S: SimdF64> Problem<S> {
    /// The same problem in all lanes.
    #[inline(always)]
    fn splat(x: &Problem<f64>) -> Self {
        Self {
            s3: S::splat(x.s3),
            c3: S::splat(x.c3),
            sa: S::splat(x.sa),
            ca: S::splat(x.ca),
        }
    }

    /// `H(t)` at several points of the line.
    #[inline(always)]
    fn values<const N: usize>(&self, p: f64, t: &[f64; N]) -> [f64; N] {
        let level = self.ca.mul(self.s3);
        let mut out = [0.0; N];
        for (t, out) in t.chunks_exact(S::LANES).zip(out.chunks_exact_mut(S::LANES)) {
            let x = self.at(S::splat(p), S::load_unaligned(t));
            x.along(self.sa, self.ca).sub(level).store_unaligned(out);
        }
        out
    }
}

/// The loxodrome through a point.
#[derive(Copy, Clone)]
struct Loxodrome {
    s: f64,
    c: f64,
    /// Longitude in degrees
    lon: f64,
    sa: f64,
    ca: f64,
}

/// The arc `t` is measured on the auxiliary sphere.
impl Curve for Loxodrome {
    #[inline(always)]
    fn at<S: SimdF64>(&self, t: S) -> (Point<S>, S, S) {
        let (zero, one) = (S::splat(0.0), S::splat(1.0));
        let (s1, c1) = (S::splat(self.s), S::splat(self.c));
        let (sa, ca) = (S::splat(self.sa), S::splat(self.ca));
        let (sin, cos) = sincos_rad_simd(ca.mul(t));
        let s = s1.fma(cos, c1.mul(sin));
        let c = c1.fmsub(cos, s1.mul(sin)).max(zero);
        let lambda = if self.sa == 0.0 {
            zero
        } else {
            let step = Step::new([s1, c1], [s, c], sin, cos);
            sa.mul(step.psi.div(ca))
        };
        let w = S::splat(SERIES.e2)
            .mul(s.fnmadd(s, one))
            .fnmadd(one, one)
            .sqrt();
        let point = Point {
            lat: atan2d_lat_simd(s, S::splat(SERIES.f1).mul(c)),
            lon: S::splat(self.lon).add(lambda.mul(S::splat(RAD2DEG))),
            s,
            c,
            excess: w.fmsub(S::splat(1.0 / SERIES.f1), one),
        };
        (point, sa, ca)
    }

    fn length(&self, t: f64) -> f64 {
        struct Kernel<'a>(&'a Loxodrome, f64);
        impl SimdKernel for Kernel<'_> {
            type Output = f64;

            #[inline(always)]
            fn run<S: SimdF64>(self) -> f64 {
                let Self(line, t) = self;
                let (s1, c1) = (S::splat(line.s), S::splat(line.c));
                let (sin, cos) = sincos_rad_simd(S::splat(line.ca * t));
                let s = s1.fma(cos, c1.mul(sin));
                let c = c1.fmsub(cos, s1.mul(sin));
                let step = Step { sin, cos, psi: sin };
                let length = step.meridian(c1.fmsub(c, s1.mul(s)));
                first(length.mul(S::splat(WGS84_A)).div(S::splat(line.ca)))
            }
        }
        dispatch_single(Kernel(self, t))
    }
}

impl Loxodrome {
    /// Latitude and longitude in degrees at the arc `t`.
    fn point(&self, t: f64) -> [f64; 2] {
        struct Kernel<'a>(&'a Loxodrome, f64);
        impl SimdKernel for Kernel<'_> {
            type Output = [f64; 2];

            #[inline(always)]
            fn run<S: SimdF64>(self) -> [f64; 2] {
                let (p, ..) = self.0.at(S::splat(self.1));
                [first(p.lat), first(p.lon)]
            }
        }
        let [lat, lon] = dispatch_single(Kernel(self, t));
        // A line next to a parallel turns about the pole too often for a longitude
        [lat, if lon.is_finite() { lon } else { self.lon }]
    }

    /// Arc up to a point with the difference `psi` of the isometric latitudes, on the sphere and not
    /// beyond the given limits.
    fn arc(&self, psi: f64, [from, to]: [f64; 2]) -> f64 {
        // tan(d beta / 2) = sinh(d psi / 2) / cosh(psi_1 + d psi / 2)
        let half = 0.5 * psi;
        if half.abs() > 30.0 {
            return if half * self.ca > 0.0 { to } else { from };
        }
        let (sinh, cosh) = {
            struct Kernel(f64);
            impl SimdKernel for Kernel {
                type Output = (f64, f64);

                #[inline(always)]
                fn run<S: SimdF64>(self) -> (f64, f64) {
                    let (s, c) = hyperbolic(S::splat(self.0));
                    (first(s), first(c))
                }
            }
            dispatch_single(Kernel(half))
        };
        let beta = 2.0 * f_atan2(self.c * sinh, cosh + self.s * sinh);
        (beta / self.ca).clamp(from, to)
    }
}

impl RhumbLeg<f64> {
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
        let p1 = single_point(p[0], small(p[1]), SERIES);
        let p2 = single_point(q[0], small(q[1]), SERIES);
        let mut leg = dispatch_single(Between(&p1, &p2, 1.0));
        if leg.size <= TINY {
            // Now the square does not vanish
            leg = dispatch_single(Between(&p1, &p2, LARGE));
        }
        if (p1.c == 0.0 || p2.c == 0.0) && p1.lat != p2.lat {
            // A meridian
            leg.azimuth = [0.0, 1f64.copysign(p2.lat - p1.lat)];
            leg.lambda = 0.0;
            leg.length = Loxodrome {
                s: p1.s,
                c: p1.c,
                lon: 0.0,
                sa: 0.0,
                ca: leg.azimuth[1],
            }
            .length((f_atan2(p2.s, p2.c) - f_atan2(p1.s, p1.c)).abs());
        }
        (leg.length > 0.0).then_some(leg)
    }

    /// The point where the coordinates start, and the length from the first point to there. This is the
    /// first point if it is not a pole. A segment that begins at a pole follows the meridian of its
    /// second point.
    fn base(&self) -> (Point<f64>, f64) {
        if self.p1.c != 0.0 {
            (self.p1, 0.0)
        } else if self.p2.c != 0.0 {
            (self.p2, self.length)
        } else {
            (single_point(0.0, self.p1.lon, SERIES), 0.5 * self.length)
        }
    }

    /// The loxodrome from there, and the arcs to the poles. A meridian ends at the poles, all other
    /// loxodromes shortly before them.
    fn line(&self) -> (Loxodrome, [f64; 2]) {
        let [sa, ca] = self.azimuth;
        let (base, _) = self.base();
        let line = Loxodrome {
            s: base.s,
            c: base.c,
            lon: base.lon,
            sa,
            ca,
        };
        let back = if sa == 0.0 { 0.0 } else { 1e-12 };
        let beta = f_atan2(base.s, base.c);
        let north = (FRAC_PI_2 - beta - back).max(0.0) / ca;
        let south = -(FRAC_PI_2 + beta - back).max(0.0) / ca;
        (line, [north.min(south), north.max(south)])
    }

    /// Longitudes of the given point, in radians from the point where [`Self::line`] starts, that count
    /// for this segment.
    fn turns(&self, line: &Loxodrome, p: &Point<f64>) -> [Option<f64>; 2] {
        let lambda = ang_diff(line.lon, p.lon) * DEG2RAD;
        let side = 1f64.copysign(self.lambda);
        let other = TAU + lambda * side - self.lambda.abs();
        [Some(lambda), (other <= PI).then_some(lambda + side * TAU)]
    }

    /// Difference of the isometric latitudes from the start of the line to the point.
    fn rise(line: &Loxodrome, p: &Point<f64>) -> f64 {
        struct Kernel<'a>(&'a Loxodrome, &'a Point<f64>);
        impl SimdKernel for Kernel<'_> {
            type Output = f64;

            #[inline(always)]
            fn run<S: SimdF64>(self) -> f64 {
                let from = [S::splat(self.0.s), S::splat(self.0.c)];
                let to = [S::splat(self.1.s), S::splat(self.1.c)];
                let sin = from[1].fmsub(to[0], from[0].mul(to[1]));
                let cos = from[1].fma(to[1], from[0].mul(to[0]));
                first(Step::new(from, to, sin, cos).psi)
            }
        }
        dispatch_single(Kernel(line, p))
    }

    /// The nearest foot for one or two longitudes of the point, in radians from the start of the line.
    /// Between the longitude of the foot and that of the point is less than a quarter of a revolution.
    fn foot(
        &self,
        line: &Loxodrome,
        p: &Point<f64>,
        lambdas: [Option<f64>; 2],
        rise: f64,
        poles: [f64; 2],
    ) -> Option<[f64; 2]> {
        if p.c == 0.0 {
            return None;
        }
        let Loxodrome { s, c, sa, ca, .. } = *line;
        let problem = Problem {
            s3: p.s,
            c3: p.c,
            sa,
            ca,
        };
        let mut near = lambdas.map(|lambda| {
            let lambda = lambda?;
            let start = dispatch(Passage {
                problem: &problem,
                across: ca * lambda - sa * rise,
            })?;
            Some((lambda, start))
        });
        if let [Some((_, one)), Some((_, two))] = near {
            let (one, two) = (one[0].abs(), two[0].abs());
            if (one - two).abs() > SAME * two {
                near[usize::from(one < two)] = None;
            }
        }
        // Two feet are left if their distances are almost the same
        let [one, two] = near.map(|x| {
            let (lambda, start) = x?;
            let (across, along) = (ca * lambda - sa * rise, sa * lambda + ca * rise);
            let x = dispatch_single(Exact {
                problem: &problem,
                from: [s, c],
                across,
                along,
                start: start[0],
            });
            if sa != 0.0 && x.radius < 1e-12 {
                // Next to a pole the end of the loxodrome takes its place
                None
            } else if x.good && x.root > 0.1 * p.c {
                Some([x.right, x.along])
            } else {
                // The nearest and the farthest point almost meet
                let t = along + start[1];
                let ends = [t - 0.5, t + 0.5].map(|t| line.arc(t * ca, poles));
                Some(nearest_on_curve(
                    line,
                    p,
                    [ends[0].min(ends[1]), ends[0].max(ends[1])],
                    0.0,
                ))
            }
        });
        nearer(one, two)
    }

    /// Distances to the nearest point of the loxodrome.
    fn nearest(&self, p: &Point<f64>) -> [f64; 2] {
        let [sa, ca] = self.azimuth;
        if ca == 0.0 {
            // The foot on a parallel has the longitude of the point
            let distance = geodesic_distance_scalar(self.p1.lat, p.lon, p.lat, p.lon);
            let side = -sa * (p.lat - self.p1.lat);
            let along = WGS84_A * self.p1.c * (ang_diff(self.p1.lon, p.lon) * DEG2RAD) * sa;
            return [distance.copysign(side), along];
        }
        let (line, poles) = self.line();
        let (_, before) = self.base();
        let rise = Self::rise(&line, p);
        let mut best = self.foot(&line, p, self.turns(&line, p), rise, poles);
        let to_pole = geodesic_distance_scalar(90f64.copysign(p.lat), 0.0, p.lat, p.lon);
        if best.is_none_or(|x| x[0].abs() > to_pole) {
            best = None;
            if sa != 0.0 && p.c != 0.0 {
                // The passages on both sides of the point
                let lambda = ang_diff(line.lon, p.lon) * DEG2RAD;
                let turns = (lambda - rise * sa / ca) / TAU;
                let whole = f_rint(turns);
                let other = whole + 1f64.copysign(turns - whole);
                let passages = [whole, other].map(|turn| Some(lambda - TAU * turn));
                best = self.foot(&line, p, passages, rise, poles);
            }
            if best.is_none_or(|x| x[0].abs() > to_pole) {
                best = nearer(best, Some(self.pole(p)));
            }
        }
        let [right, along] = best.unwrap_or([f64::NAN; 2]);
        [right, before + along]
    }

    /// The foot on the segment, or the side of the loxodrome where the point lies.
    fn nearest_inside(&self, p: &Point<f64>) -> Result<[f64; 2], f64> {
        let [sa, ca] = self.azimuth;
        if ca == 0.0 {
            let [right, along] = self.nearest(p);
            return if (0.0..=self.length).contains(&along) {
                Ok([right, along])
            } else {
                Err(right)
            };
        }
        let (line, poles) = self.line();
        let (_, before) = self.base();
        let rise = Self::rise(&line, p);
        // Only the point with the smaller difference of the longitudes can have its foot on the segment
        let [lambda, other] = self.turns(&line, p);
        let lambda = match (lambda, other) {
            (Some(x), Some(y)) if y.abs() - self.lambda.abs() < x.abs() => y,
            (x, _) => x.unwrap_or(0.0),
        };
        match self.foot(&line, p, [Some(lambda), None], rise, poles) {
            Some([right, along]) if (0.0..=self.length).contains(&(before + along)) => {
                Ok([right, before + along])
            }
            _ if p.c == 0.0 => Err(-sa * p.lat),
            _ => Err(ca * lambda - sa * rise),
        }
    }

    /// Distances to the nearer end of the loxodrome at a pole.
    fn pole(&self, p: &Point<f64>) -> [f64; 2] {
        let azimuth = f_atan2(self.azimuth[0], self.azimuth[1]) * RAD2DEG;
        let (line, poles) = self.line();
        let mut best = [f64::INFINITY, 0.0];
        for t in poles {
            let [lat, lon] = line.point(t);
            let (azi, _, distance) = geodesic_inverse_scalar(lat, lon, p.lat, p.lon);
            if distance < best[0].abs() {
                let side = rem360_ieee(azi - azimuth);
                best = [
                    if side >= 0.0 { distance } else { -distance },
                    line.length(t),
                ];
            }
        }
        best
    }
}

/// The nearer one of two feet.
fn nearer(one: Option<[f64; 2]>, two: Option<[f64; 2]>) -> Option<[f64; 2]> {
    match (one, two) {
        (Some(x), Some(y)) if y[0].abs() < x[0].abs() => Some(y),
        (Some(x), _) => Some(x),
        (None, y) => y,
    }
}

/// [`RhumbLeg::new`] for two points.
struct Between<'a>(&'a Point<f64>, &'a Point<f64>, f64);

impl SimdKernel for Between<'_> {
    type Output = RhumbLeg<f64>;

    #[inline(always)]
    fn run<S: SimdF64>(self) -> RhumbLeg<f64> {
        let leg = RhumbLeg::<S>::new(Point::splat(self.0), Point::splat(self.1), self.2);
        RhumbLeg {
            p1: *self.0,
            p2: *self.1,
            azimuth: leg.azimuth.map(first),
            lambda: first(leg.lambda),
            size: first(leg.size),
            length: first(leg.length),
        }
    }
}

/// Cross-track and along-track distance of a point from a segment, both given by coordinates.
#[derive(Copy, Clone)]
pub(crate) struct RhumbCrossTrack {
    pub(crate) clamp: bool,
}

impl Lanes<6, 2> for RhumbCrossTrack {
    #[inline(always)]
    fn run<S: SimdF64>(&self, x: &[S; 6]) -> ([S; 2], S::Mask) {
        let p1 = Point::new(x[0], x[1], SERIES);
        let p2 = Point::new(x[2], x[3], SERIES);
        let p = Point::new(x[4], x[5], SERIES);
        cross_track_simd(&RhumbLeg::new(p1, p2, 1.0), &p, self.clamp)
    }

    #[cold]
    #[inline(never)]
    fn rest(&self, x: [f64; 6]) -> [f64; 2] {
        let Some(leg) = RhumbLeg::between([x[0], x[1]], [x[2], x[3]]) else {
            return [f64::NAN; 2];
        };
        let one = FromRhumbLeg {
            leg,
            clamp: self.clamp,
        };
        if x[1].abs().max(x[3].abs()) > MANY_TURNS {
            // Now the longitudes are smaller
            single(one, [x[4], x[5]])
        } else {
            one.rest([x[4], x[5]])
        }
    }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use super::*;
    use crate::geometry::lanes::testing::{Random, everywhere};
    use crate::rhumb::scalar::{rhumb_direct_scalar, rhumb_inverse_scalar};

    /// The ends of a segment and a point. The results are the distance to the right of the segment and
    /// the one along it from quadruple precision.
    const EXACT: [([f64; 6], [f64; 2]); 12] = [
        (
            [36.85, -76.29, 50.11, -5.53, 45.2, -42.1],
            [-169_169.713_861_138_24, 3_046_114.334_312_771_4],
        ),
        (
            [50.0, 0.0, 50.0, 60.0, 30.0, 20.0],
            [2_220_733.643_743_766, 1_433_915.072_320_06],
        ),
        (
            [10.0, 20.0, 40.0, 20.0, 25.0, 22.0],
            [201_892.854_568_979_5, 1_661_689.165_494_305_3],
        ),
        (
            [37.774_9, -122.419_4, 35.676_2, 139.650_3, -69.96, -122.58],
            [155_622.777_808_892_7, 454_707_828.823_759_9],
        ),
        (
            [-60.0, 10.0, -58.0, -170.0, -70.0, 100.0],
            [-1_007_968.090_547_787_5, -4_980_724.913_870_199],
        ),
        (
            [48.0, 11.0, 48.01, 11.02, 48.004, 11.005],
            [-133.727_747_261_064_8, 564.932_212_529_738_2],
        ),
        (
            [0.0, 0.0, 80.0, 170.0, 85.0, -60.0],
            [348_246.098_428_025_6, 15_402_487.487_283_083],
        ),
        (
            [
                -29.880_405_494_106_043,
                -136.847_489_214_491_36,
                23.130_046_177_145_43,
                -142.871_342_048_704_52,
                -18.971_942_144_005_97,
                117.758_376_793_046_3,
            ],
            [7_903_403.387_728_118, -6_735_469.848_175_487],
        ),
        (
            [10.0, 0.0, 20.0, 179.0, 15.0, -10.0],
            [-615_258.771_778_886_2, -1_063_042.677_521_875_8],
        ),
        (
            [89.0, 10.0, 88.0, 50.0, 88.9, 30.0],
            [-23_288.114_288_094_916, 37_743.154_712_089_63],
        ),
        (
            [-35.0, 150.0, 35.0, -120.0, 0.0, 0.0],
            [8_421_680.136_046_108, 18_610_692.262_888_67],
        ),
        (
            [20.0, 30.0, 20.5, 30.2, 60.0, -150.0],
            [3_329_336.434_351_583, 8_270_953.948_870_894_5],
        ),
    ];

    #[test]
    fn agrees_with_quadruple_precision() {
        for (x, [right, along]) in EXACT {
            let y = everywhere(RhumbCrossTrack { clamp: false }, &[x])[0];
            let error = [(y[0] - right).abs(), (y[1] - along).abs()];
            // One loxodrome is 450 000 km long up to the foot
            let limit = 2e-8f64.max(4e-16 * along.abs());
            assert!(error[0] <= 6e-9 && error[1] <= limit, "{x:?}: {error:?}");
            let leg = RhumbLeg::between([x[0], x[1]], [x[2], x[3]]).unwrap();
            let z = everywhere(FromRhumbLeg { leg, clamp: false }, &[[x[4], x[5]]])[0];
            assert_eq!(y, z, "{x:?}");
        }
    }

    #[test]
    fn all_instruction_sets_and_single_calls_agree() {
        let mut random = Random(9);
        let mut x: Vec<[f64; 6]> = Vec::new();
        for i in 0..400 {
            let p = random.point(0, [0.0; 2]);
            let q = random.point(i, p);
            let r = random.point(i, p);
            x.push([p[0], p[1], q[0], q[1], r[0], r[1]]);
        }
        // Next to the poles, parallels, meridians, and special points
        for i in 0..40 {
            let (e, f) = (random.between(-3.0, 3.0), random.between(-90.0, 90.0));
            x.push([f, 0.0, f, 70.0 * e, f + e, 60.0]);
            x.push([f, 0.0, f + 1e-9 * e, 70.0 * e, f + e, 60.0]);
            x.push([f, 0.0, -f, 1e-9 * e, 0.5 * f, 60.0 * e]);
            x.push([
                90.0 - e.abs(),
                0.0,
                f,
                179.0,
                90.0 - e.abs() / i as f64,
                60.0 * e,
            ]);
        }
        for lat in [-90.0, 0.0, 1e-300, 45.0, 90.0] {
            for lon in [-180.0, 0.0, 90.0, 180.0, 540.0, 1e9] {
                x.push([0.0, 0.0, 0.0, 90.0, lat, lon]);
                x.push([45.0, lon, lat, 20.0, 10.0, 20.0]);
                x.push([lat, lon, 45.0, 20.0, lat, lon]);
                x.push([45.0, 20.0, lat, lon, lat, lon]);
                x.push([lat, 20.0, -10.0, 25.0, -45.0, lon]);
            }
        }
        for x in &mut x {
            for i in [0, 2, 4] {
                x[i] = x[i].clamp(-90.0, 90.0);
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
            let all = everywhere(RhumbCrossTrack { clamp }, &x);
            for (x, y) in x.iter().zip(all) {
                let valid = x.iter().all(|x| x.is_finite())
                    && [x[0], x[2], x[4]].iter().all(|x| x.abs() <= 90.0)
                    && RhumbLeg::between([x[0], x[1]], [x[2], x[3]]).is_some();
                assert!(y.iter().all(|y| y.is_finite() == valid), "{x:?}: {y:?}");
            }
        }
    }

    /// Next to the segment no point of the loxodrome is nearer, and the foot has the distance found.
    #[test]
    fn the_foot_is_the_nearest_point() {
        let mut random = Random(10);
        for i in 0..2000 {
            let p = random.point(0, [0.0; 2]).map(|x| 0.95 * x);
            let [q, r] = [(); 2].map(|()| random.point(i, p));
            let x = [p[0], p[1], q[0], q[1], r[0], r[1]];
            let (azi, length) = rhumb_inverse_scalar(p[0], p[1], q[0], q[1]);
            let [right, along] = single(RhumbCrossTrack { clamp: false }, x);
            let foot = rhumb_direct_scalar(p[0], p[1], azi, along);
            let exact = geodesic_distance_scalar(foot.0, foot.1, r[0], r[1]);
            // Some of these loxodromes are longer than a million kilometers, and the last digit of
            // their azimuths in degrees matters
            let limit = 2e-8 + 1e-15 * along.abs();
            assert!((right.abs() - exact).abs() <= limit, "{x:?}: {right}");
            let [inside, at] = single(RhumbCrossTrack { clamp: true }, x);
            let end = length * (1.0 + 4e-15);
            assert!((0.0..=end).contains(&at), "{x:?}: {at}");
            assert!(
                right.abs() <= inside.abs() + 1e-8,
                "{x:?}: {right} {inside}"
            );
            for j in 0..=20 {
                let s = length * j as f64 / 20.0;
                let point = rhumb_direct_scalar(p[0], p[1], azi, s);
                let distance = geodesic_distance_scalar(point.0, point.1, r[0], r[1]);
                assert!(
                    inside.abs() <= distance + 2e-8 + 1e-15 * length,
                    "{x:?}: {inside} {distance}"
                );
            }
        }
    }
}
