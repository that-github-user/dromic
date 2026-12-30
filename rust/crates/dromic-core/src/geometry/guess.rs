//! The closest crossing of a geodesic and a loxodrome in single precision.
//!
//! Let `x` be the arc of the geodesic on the auxiliary sphere from its node, `s(x)` its length up to
//! there, `lon(x)` its longitude, `psi(x)` its isometric latitude, and `m(x)` the length of the meridian
//! up to its latitude. The loxodrome starts at `lon_r`, `psi_r`, `m_r` with the bearing `alpha_r`. It
//! passes the point `x` of the geodesic where the number of turns
//!
//! `K(x) = (lon(x) - lon_r - tan(alpha_r) (psi(x) - psi_r)) / (2 pi)`
//!
//! is an integer, and the sum of both lengths up to this point is
//!
//! `C(x) = |s(x) - s(x_1)| + |m(x) - m_r| / |cos(alpha_r)|`.
//!
//! # Search
//!
//! `C` and `K` change their directions at no more than three kinds of places: at the start `x_1`, on
//! the parallel of the loxodrome's start, and where both lines make the same angle with the meridian
//! (the *turning arcs*, `cos(beta) = sin(alpha_0) / |sin(alpha_r)|`). One revolution of the geodesic
//! contains at most eight of them. Between two neighbors both functions are monotone. The best crossing
//! of such a piece is therefore on the first integer from its cheaper end, and the cost of this end is
//! a lower bound. All eight values follow from closed formulas ([`search`]).
//!
//! The closest crossing is less than half a revolution of the geodesic away from its start, with two
//! exceptions that [`Search::limit`] excludes.
//!
//! # Crossing
//!
//! With the arc `chi` from the vertex and `tan(chi / 2) = tan(alpha_0 / 2) sinh(z)`, the coordinate `z`
//! spreads the neighborhood of the vertex. The crossing follows from the two ends of a quarter turn as a
//! quotient of two sums whose samples merge in pairs, and then from one evaluation of both lines and the
//! quotient of two Taylor coefficients of `1 / (K - n)` ([`solve`]). No step is repeated.
//!
//! # Errors
//!
//! Every estimate comes with a bound of its error. The constants behind these bounds have a proof for all
//! lines and all flattenings up to 1/290 (`paper/margin_bound.py`). [`super::one_evaluation`] accepts a
//! crossing only if no other one can be closer in spite of these errors. Its final place does not depend
//! on this module: it comes from an evaluation in double precision ([`super::evaluation`]).

use core::f32::consts::{FRAC_1_PI, FRAC_PI_2, PI, TAU};

use crate::simd::math32::{angle, angle_right, angle_up, atan_unit, exp_pair, ln, sincos};
use crate::simd::single::SimdF32;

/// Pieces of one revolution.
pub(super) const PIECES: usize = 8;
/// Largest `|tan(alpha_r)|`. Loxodromes closer to a parallel are treated in [`super::parallels`].
pub(super) const STEEPEST: f32 = 500.0;
/// `1 / (2 pi)`.
const FRAC_1_TAU: f32 = 0.159_154_94;
/// Errors of `K` at the ends of the pieces, for each unit of [`Frame::noise`]. `paper/margin_bound.py`
/// proves this bound and the following ones for all lines.
pub(super) const SHEET_ERROR: f32 = 2.6e-6;
/// Errors of `2 pi K` at a place of [`spot`] in the same unit, and of its Taylor polynomial for each
/// unit of the step divided by the cosine of the latitude.
const VALUE_ERROR: f32 = 2.1e-5;
const POLYNOMIAL_ERROR: f32 = 3.3e-5;
/// Rest of the Taylor series there after its fifth power, for each sixth power of the arc divided by the
/// cosine of the latitude, if this quotient is at most 1/2, and the effect of the changing `w` for each
/// square of the arc.
const SERIES: f32 = 0.36;
const WIDTH: f32 = 0.0052;
/// Rounding error of an arc (rad).
const ARC_ERROR: f32 = 4.5e-6;
/// Errors of the costs, for each unit of the cost plus `1 + 1 / |cos(alpha_r)|`.
pub(super) const COST_ERROR: f32 = 7e-6;
/// Smallest distance of `2 pi K` from the value at a turning arc, in the same unit: more than twice the
/// error of this distance. Closer to it the two crossings on both sides of the arc merge.
const TURNING_GAP: f32 = 5e-5;
/// `ln(1 + sqrt(1 + k))` for `0 <= k <= 1`.
const NODE: [f32; 5] = [
    6.931_557_7e-1,
    2.495_157_3e-1,
    -8.930_547e-2,
    3.684_503_6e-2,
    -8.846_079e-3,
];

/// Constants of an ellipsoid in single precision.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) struct Rough {
    /// Powers of `sin(beta)^2` in the ellipsoidal part of the isometric latitude, divided by `sin(beta)`.
    pub(super) iso: [f32; 2],
    /// The longitude on the auxiliary sphere minus the longitude, for each radian of the arc and unit of
    /// `sin(alpha_0)`: the coefficient of `cos(alpha_0)^2` in its mean over a revolution, and powers of
    /// `sin(beta)^2` in its value at one place.
    pub(super) twist: f32,
    pub(super) twists: [f32; 3],
    /// `e^2` and `e^4 / 3`, for the isometric latitude from the geodetic one.
    pub(super) flat: [f32; 2],
    /// `1 - f`, the factor of `cos(beta)^2` in `1 - sqrt(1 - e^2 cos(beta)^2)`, `e^2 / (1 - e^2)`, and
    /// `2 (1 - f)`.
    pub(super) f1: f32,
    pub(super) half_e2: f32,
    pub(super) ep2: f32,
    twice_f1: f32,
    /// Length of the meridian in units of the polar radius: `meridian[0] beta - meridian[1] sin(beta)
    /// cos(beta)`.
    meridian: [f32; 2],
}

impl Rough {
    /// `twists` are the powers of `sin(beta)^2` in `e^2 / (1 + w)`.
    pub(super) const fn new(f: f64, twists: [f64; 3]) -> Self {
        let e2 = f * (2.0 - f);
        let ep2 = e2 / ((1.0 - f) * (1.0 - f));
        Self {
            iso: [
                (0.5 * e2 * (1.0 + 0.25 * e2)) as f32,
                (e2 * e2 / 24.0) as f32,
            ],
            twist: (e2 * e2 / 16.0) as f32,
            twists: [twists[0] as f32, twists[1] as f32, twists[2] as f32],
            flat: [e2 as f32, (e2 * e2 / 3.0) as f32],
            f1: (1.0 - f) as f32,
            half_e2: (0.5 * e2 * (1.0 + 0.21 * e2)) as f32,
            ep2: ep2 as f32,
            twice_f1: (2.0 * (1.0 - f)) as f32,
            meridian: [
                (1.0 + 0.25 * ep2 - 3.0 / 64.0 * ep2 * ep2) as f32,
                (0.25 * ep2 * (1.0 - 0.25 * ep2)) as f32,
            ],
        }
    }

    /// Isometric latitude from `|sin(beta)|` and `1 / cos(beta)`.
    #[inline(always)]
    pub(super) fn isometric<F: SimdF32>(&self, s: F, inv_c: F) -> F {
        let rest = F::splat(self.iso[1]).fnmadd(s * s, F::splat(self.iso[0]));
        s.fnmadd(rest, ln((F::splat(1.0) + s) * inv_c))
    }

    /// Length of the meridian from the equator, in units of the polar radius.
    #[inline(always)]
    fn meridian<F: SimdF32>(&self, s: F, c: F) -> F {
        let beta = angle(s, c);
        F::splat(self.meridian[1]).fnmadd(s * c, F::splat(self.meridian[0]) * beta)
    }
}

/// Two lines. All latitudes are reduced latitudes.
#[derive(Copy, Clone)]
pub(super) struct Lines<F> {
    /// Start of the geodesic: sine and cosine of the latitude, and the cosine times the sine and the
    /// cosine of the azimuth.
    pub(super) s1: F,
    pub(super) c1: F,
    pub(super) east: F,
    pub(super) north: F,
    /// Start of the loxodrome, and its bearing.
    pub(super) s_r: F,
    pub(super) c_r: F,
    pub(super) sin_r: F,
    pub(super) cos_r: F,
    /// Longitude (rad) of the loxodrome's start from the geodesic's start.
    pub(super) lon: F,
    /// `cos(beta)^2 - sin(alpha_0)^2` for the loxodrome's start: `cos(alpha_0)^2` times the squared
    /// cosine of the arc on its parallel. It is lost in single precision next to the vertex.
    pub(super) level: F,
    /// `sin(alpha_r)^2 - sin(alpha_0)^2`, which is positive if there are turning arcs. It is lost in
    /// single precision if they are next to the equator.
    pub(super) turn: F,
}

/// A structure of vectors, one per field.
macro_rules! vectors {
    ($(#[$doc:meta])* $name:ident [$width:literal] { $($(#[$field_doc:meta])* $field:ident,)* }) => {
        $(#[$doc])*
        #[derive(Copy, Clone)]
        pub(super) struct $name<F> {
            $($(#[$field_doc])* pub(super) $field: F,)*
        }

        impl<F: SimdF32> $name<F> {
            /// All fields in their order.
            #[inline(always)]
            pub(super) fn fields(&self) -> [F; $width] {
                [$(self.$field,)*]
            }

            /// The inverse of [`Self::fields`].
            #[inline(always)]
            pub(super) fn from_fields([$($field,)*]: [F; $width]) -> Self {
                Self { $($field,)* }
            }
        }
    };
}
pub(super) use vectors;

vectors! {
    /// What all quarter turns of a geodesic have in common.
    ///
    /// The picture is reflected so that the geodesic runs eastward and starts northward. Lengths are in
    /// units of the polar radius. `h` is the longitude from the vertex minus `slope` times the isometric
    /// latitude below the vertex, and `y` the square root of its distance from the value at the turning
    /// arc (or `h` itself if there is no such arc).
    Shared[30] {
        /// `|tan(alpha_r)|`, `1 / |cos(alpha_r)|`, and zero with the sign of the tangent.
        slope,
        stretch,
        sense,
        /// Unit of the rounding errors of `K` ([`Frame::noise`]).
        noise,
        /// `cos(alpha_0)`, `sin(alpha_0)`, `tan(alpha_0 / 2)` and its square.
        c0,
        s0,
        t,
        k,
        /// Longitude on the auxiliary sphere minus longitude, per radian of the arc.
        excess,
        /// `2 pi K` at the node, its increase per half revolution, and `slope` times the isometric
        /// latitude of the vertex.
        turns,
        half_turn,
        climb,
        /// 1 if there are turning arcs, and otherwise 0.
        turning,
        /// `z` at the turning arc and at the node.
        z_c,
        z_n,
        /// `h` at the turning arc, at the node behind it, and at the node on the other side of the
        /// vertex.
        h_c,
        h_n,
        h_m,
        /// `y` at the vertex and at both nodes.
        y_v,
        y_n,
        y_m,
        /// `dy / dz` at the vertex, at the turning arc and at both nodes.
        dy_v,
        dy_c,
        dy_n,
        dy_m,
        /// Start of the geodesic: arc and length from the node.
        x_1,
        s_1,
        /// Length of the geodesic: `length x - wave sin(x) cos(x)`.
        length,
        wave,
        /// Length of the meridian up to the loxodrome's start.
        m_r,
    }
}

impl<F: SimdF32> Shared<F> {
    /// Lanes of two structures that follow each other.
    #[inline(always)]
    pub(super) fn pick(a: &Self, b: &Self, index: F::Index) -> Self {
        let (mut fields, others) = (a.fields(), b.fields());
        let mut i = 0;
        while i < fields.len() {
            fields[i] = F::pick([fields[i], others[i]], index);
            i += 1;
        }
        Self::from_fields(fields)
    }

    /// `2 pi K` at the vertex of the half revolution `i`. `sense` is [`Shared::sense`] there.
    #[inline(always)]
    pub(super) fn at_vertex(&self, i: F, sense: F) -> F {
        (i + F::splat(0.5)).fma(self.half_turn, self.turns) - self.climb.flip(sense)
    }

    /// Both lines at the place with the coordinate `z`.
    #[inline(always)]
    pub(super) fn at(&self, z: F, rough: &Rough) -> Here<F> {
        let (half, one, two) = (F::splat(0.5), F::splat(1.0), F::splat(2.0));
        let (up, down) = exp_pair(z);
        let sinh = half * (up - down);
        let cosh = half * (up + down);
        let ks = self.k * sinh;
        let ks_sq = ks * sinh;
        let inverse = one / (one + ks_sq);
        let ts = self.t * sinh;
        let sin = two * ts * inverse;
        let cos = ks_sq.fnmadd(inverse, inverse);
        let chi = two * angle(ts.abs(), one).copysign(ts);
        let lon = angle_up(self.k.fma(sinh.abs(), sinh.abs()), one - ks_sq).copysign(sinh);
        let fall = half * ln(cosh * cosh / ks.fma(ks, one));
        let sin_beta = self.c0 * cos;
        let sum = sin_beta.fma(self.c0 + sin_beta, self.c0 * self.c0);
        let rest = F::splat(rough.iso[1]).fnmadd(sum, F::splat(rough.iso[0]));
        let rest = (self.c0 - sin_beta) * rest;
        let h = self.slope.fnmadd(fall - rest, self.excess.fnmadd(chi, lon));
        Here {
            ts,
            sin,
            cos,
            chi,
            h,
        }
    }

    /// Arc from the start to a place, and the sum of both lengths. `before` is 1 for a place one
    /// revolution before, and otherwise 0.
    #[inline(always)]
    pub(super) fn cost(&self, to: &Spot<F>, before: F, rough: &Rough) -> [F; 2] {
        let x = before.fnmadd(F::splat(TAU), to.x);
        let sin_beta = self.c0 * to.cos;
        let cos_beta = (self.c0 * self.c0)
            .fma(to.sin * to.sin, self.s0 * self.s0)
            .sqrt();
        let m = rough.meridian(sin_beta.abs(), cos_beta);
        let m = m.copysign(sin_beta).flip(to.odd);
        let s = self
            .length
            .fma(x, -(self.wave * (to.sin * to.cos)).flip(to.side));
        let cost = (m - self.m_r).abs().fma(self.stretch, (s - self.s_1).abs());
        [x - self.x_1, cost]
    }

    /// The first five Taylor coefficients of `dh / dchi` there, up to the slowly varying factor `w`.
    #[inline(always)]
    pub(super) fn rates(&self, sin: F, cos: F, rough: &Rough) -> Rates<F> {
        let (half, one, two) = (F::splat(0.5), F::splat(1.0), F::splat(2.0));
        let c0_sq = self.c0 * self.c0;
        let cos_sq = c0_sq.fma(sin * sin, self.s0 * self.s0);
        let per_cos_sq = one / cos_sq;
        let p = self.slope * self.c0;
        let n_0 = p.fnmadd(sin, self.s0);
        let n_1 = -(p * cos);
        let n_2 = half * p * sin;
        let n_3 = F::splat(-1.0 / 6.0) * n_1;
        let n_4 = F::splat(-1.0 / 12.0) * n_2;
        let d_1 = two * c0_sq * sin * cos;
        let d_2 = c0_sq * cos.fmsub(cos, sin * sin);
        let d_3 = F::splat(-2.0 / 3.0) * d_1;
        let d_4 = F::splat(-1.0 / 3.0) * d_2;
        let g_0 = n_0 * per_cos_sq;
        let g_1 = d_1.fnmadd(g_0, n_1) * per_cos_sq;
        let g_2 = d_1.fnmadd(g_1, d_2.fnmadd(g_0, n_2)) * per_cos_sq;
        let g_3 = d_2.fnmadd(g_1, d_3.fnmadd(g_0, n_3));
        let g_3 = d_1.fnmadd(g_2, g_3) * per_cos_sq;
        let g_4 = d_3.fnmadd(g_1, d_4.fnmadd(g_0, n_4));
        let g_4 = d_1.fnmadd(g_3, d_2.fnmadd(g_2, g_4)) * per_cos_sq;
        Rates {
            per_cos_sq,
            w: F::splat(rough.half_e2).fnmadd(cos_sq, one),
            g: [g_0, g_1, g_2, g_3, g_4],
        }
    }
}

/// Result of [`Shared::at`].
pub(super) struct Here<F> {
    /// The tangent of half the arc from the vertex, and the sine, the cosine and the arc itself.
    pub(super) ts: F,
    pub(super) sin: F,
    pub(super) cos: F,
    pub(super) chi: F,
    /// The longitude from the vertex minus the slope times the isometric latitude below the vertex.
    pub(super) h: F,
}

/// Result of [`Shared::rates`].
pub(super) struct Rates<F> {
    /// `1 / cos(beta)^2`.
    pub(super) per_cos_sq: F,
    pub(super) w: F,
    pub(super) g: [F; 5],
}

/// A piece of the geodesic with the sheet whose crossing it may contain.
#[derive(Copy, Clone)]
pub(super) struct Candidate<F> {
    /// The half revolution `i` as `i` if the piece lies next to its node, and as `i + 1/2` if it lies
    /// next to its vertex.
    pub(super) place: F,
    /// Number of turns of the loxodrome.
    pub(super) sheet: F,
    /// 1 if the piece belongs to the revolution before, and otherwise 0.
    pub(super) before: F,
}

/// Result of [`search`].
#[derive(Copy, Clone)]
pub(super) struct Search<F> {
    pub(super) shared: Shared<F>,
    /// All pieces, and the smallest costs that their crossings can have (infinite without a crossing).
    pub(super) pieces: [Candidate<F>; PIECES],
    pub(super) bounds: [F; PIECES],
    /// The piece whose crossing seems to be the closest one, its number, and its smallest cost.
    pub(super) first: Candidate<F>,
    pub(super) number: F,
    pub(super) bound: F,
    /// The search is complete for costs up to this one.
    pub(super) limit: F,
}

/// Result of [`solve`].
pub(super) struct Guess<F> {
    /// Arc of the geodesic from its start.
    pub(super) arc: F,
    /// Sum of both lengths.
    pub(super) cost: F,
    /// Distance in `2 pi K` from the value at the closest turning arc, negative where `K` falls.
    pub(super) gap: F,
    /// Error of the cost, infinite if it is not known.
    pub(super) error: F,
}

/// The pieces of one revolution, one after the other.
struct Walk<F> {
    best: F,
    first: Candidate<F>,
    number: F,
    bound: F,
    /// Smallest cost of a crossing that may have been missed because of rounding errors.
    open: F,
    /// `1 + 1 / |cos(alpha_r)|`.
    size: F,
}

impl<F: SimdF32> Walk<F> {
    /// The candidate of the piece between two places, and the smallest cost of its crossing.
    /// `turns` and `costs` are the values of `K` and `C` at its ends, and `error` that of `K`.
    #[inline(always)]
    fn piece(
        &mut self,
        number: f32,
        turns: [F; 2],
        costs: [F; 2],
        place: F,
        before: F,
        error: F,
    ) -> (Candidate<F>, F) {
        let (one, infinity) = (F::splat(1.0), F::splat(f32::INFINITY));
        let rising = costs[0].cmp_le(costs[1]);
        let cheaper = costs[0].min(costs[1]);
        let more = (costs[1] - costs[0]).abs();
        let from = F::select(rising, turns[0], turns[1]);
        let to = F::select(rising, turns[1], turns[0]);
        let change = to - from;
        let sign = change.sign();
        let (from, to) = (from.flip(sign), to.flip(sign));
        let sheet = from.ceil();
        let part = sheet - from;
        let whole = change.abs();
        let hit = sheet.cmp_le(to);
        // The end of the piece just misses a sheet, or its beginning lies on one or just past it. Rounding
        // errors can exchange both ends if `K` hardly changes, and then both count, also if a sheet lies
        // between them
        let two_errors = error + error;
        let tight = whole.cmp_lt(two_errors);
        let short = F::or((to.floor() + one - to).cmp_le(error), F::and(hit, tight));
        let dearer = F::select(tight, cheaper, cheaper + more);
        self.open = F::select(short, self.open.min(dearer), self.open);
        let behind = (from - from.floor()).cmp_le(error);
        // Both ends may cost the same in spite of several crossings between them
        let same = more.cmp_le(F::splat(2.0 * COST_ERROR) * (self.size + costs[0]));
        let several = F::and(same, (whole + two_errors).cmp_ge(one));
        let unclear = F::or(behind, several);
        self.open = F::select(unclear, self.open.min(cheaper), self.open);
        let inverse = one / whole.max(F::splat(1e-20));
        let estimate = F::select(hit, (more * part).fma(inverse, cheaper), infinity);
        let candidate = Candidate {
            place,
            sheet: sheet.flip(sign),
            before,
        };
        let better = estimate.cmp_lt(self.best);
        self.best = F::select(better, estimate, self.best);
        self.first = Candidate {
            place: F::select(better, place, self.first.place),
            sheet: F::select(better, candidate.sheet, self.first.sheet),
            before: F::select(better, before, self.first.before),
        };
        self.number = F::select(better, F::splat(number), self.number);
        self.bound = F::select(better, cheaper, self.bound);
        (candidate, F::select(hit, cheaper, infinity))
    }
}

/// `a` where `x` lies before the first place, `b` where it lies between both, and otherwise `c`.
#[inline(always)]
fn sorted<F: SimdF32>(before: [F::Mask; 2], a: F, b: F, c: F) -> F {
    F::select(before[0], a, F::select(before[1], b, c))
}

/// Both lines in the picture in which the geodesic runs eastward and starts northward. Lengths are in
/// units of the polar radius. Arcs, lengths, and longitudes of the geodesic count from its node.
pub(super) struct Frame<F: SimdF32> {
    /// `|tan(alpha_r)|`, `1 / |cos(alpha_r)|`, and zero with the sign of the tangent.
    pub(super) slope: F,
    pub(super) stretch: F,
    pub(super) sense: F,
    /// The loxodrome's start: longitude from the geodesic's start, zero with the sign of its latitude,
    /// and length and isometric latitude of the meridian up to there.
    pub(super) lon_r: F,
    pub(super) side: F,
    pub(super) m_r: F,
    pub(super) psi_r: F,
    /// The geodesic at its node: `sin(alpha_0)`, `cos(alpha_0)` with its square and its reciprocal,
    /// and `tan(alpha_0 / 2)`.
    pub(super) s0: F,
    pub(super) c0: F,
    pub(super) c0_sq: F,
    pub(super) inv_c0: F,
    pub(super) t: F,
    /// `slope / tan(alpha_0)`.
    pub(super) ratio: F,
    /// Longitude on the auxiliary sphere minus longitude, per radian of the arc.
    pub(super) excess: F,
    /// Length of the geodesic: `length x - wave sin(x) cos(x)`.
    pub(super) length: F,
    pub(super) wave: F,
    /// The geodesic's start: cosine of the latitude times that of the azimuth, reciprocal of the
    /// cosine of the latitude, length and isometric latitude of the meridian, arc, and length.
    pub(super) g: F,
    pub(super) inv_c1: F,
    pub(super) m_1: F,
    pub(super) psi_1: F,
    pub(super) x_1: F,
    pub(super) l_1: F,
    /// The turning arc behind the node: whether there is one, cosine of the latitude, `sinh(z)`, arc,
    /// length, and length of the meridian. The last three are zero without a turning arc.
    pub(super) turning: F::Mask,
    pub(super) c_c: F,
    pub(super) sinh_c: F,
    pub(super) x_c: F,
    pub(super) l_c: F,
    pub(super) m_c: F,
    /// `2 pi K` there minus the value at the node, if the loxodrome turns with the geodesic, and
    /// otherwise. Both are zero without a turning arc.
    pub(super) near: F,
    pub(super) far: F,
    /// `ln(1 / t)`, isometric latitude of the vertex, and longitudes of a quarter and of half a
    /// revolution.
    pub(super) log_t: F,
    pub(super) psi_v: F,
    pub(super) quarter_turn: F,
    pub(super) half_turn: F,
    /// `2 pi K` at the node without and with the part of the loxodrome's start.
    pub(super) origin: F,
    pub(super) turns: F,
    /// Unit of the rounding errors of `K`: `1 + slope (1 + (|psi_r| + psi_v) / 8)`.
    pub(super) noise: F,
}

impl<F: SimdF32> Frame<F> {
    #[inline(always)]
    pub(super) fn new(lines: &Lines<F>, rough: &Rough) -> Self {
        let (zero, one, two) = (F::splat(0.0), F::splat(1.0), F::splat(2.0));
        let quarter = F::splat(FRAC_PI_2);

        let (east, north) = (lines.east.sign(), lines.north.sign());
        let (s0, g) = (lines.east.abs(), lines.north.abs());
        let y_1 = lines.s1.flip(north);
        let y_r = lines.s_r.flip(north);
        let lon_r = lines.lon.flip(east);
        let sin_r = lines.sin_r.abs();
        let stretch = one / lines.cos_r.abs();
        let slope = sin_r * stretch;
        let sense = east
            .flip(north)
            .flip(lines.sin_r.sign())
            .flip(lines.cos_r.sign());

        // The geodesic at its node and at its start
        let c0_sq = g.fma(g, y_1 * y_1);
        let c0 = c0_sq.sqrt();
        let inv_c0 = one / c0;
        let inv_s0 = one / s0;
        let more = one + c0;
        let t = s0 / more;
        let inv_t = more * inv_s0;
        let excess = s0 * c0_sq.fnmadd(F::splat(rough.twist), F::splat(rough.iso[0]));
        let ratio = slope * c0 * inv_s0;
        let turning = lines.turn.cmp_gt(zero);
        let kk = F::splat(rough.ep2) * c0_sq;
        let length = kk.fma(kk.fma(F::splat(-3.0 / 64.0), F::splat(0.25)), one);
        let wave = kk * kk.fma(F::splat(-1.0 / 16.0), F::splat(0.25));
        let inv_c1 = one / lines.c1;
        let inv_cr = one / lines.c_r;
        let (s_1, s_r) = (lines.s1.abs(), lines.s_r.abs());
        let m_1 = rough.meridian(s_1, lines.c1).copysign(y_1);
        let m_r = rough.meridian(s_r, lines.c_r);
        let side = y_r.sign();
        let psi_r = rough.isometric(s_r, inv_cr).flip(side);
        let psi_1 = rough.isometric(s_1, inv_c1).copysign(y_1);
        let x_1 = angle_right(y_1, g);
        let lon_1 = excess.fnmadd(x_1, angle_right(s0 * y_1, g));
        let l_1 = wave.fnmadd(y_1 * g * (inv_c0 * inv_c0), length * x_1);

        // The turning arcs. Zero stands for a missing one, here and below: the powers of a very small
        // number would be denormal, and computing with them takes much longer
        let r = F::select(turning, ratio.max(one), one);
        let root = lines.turn.max(zero).sqrt() * (stretch * inv_s0);
        let tau = one / (r + root);
        let inv_r = one / r;
        let sinh_c = tau * inv_t;
        let x_c = two.fnmadd(atan_unit(tau), quarter);
        let s_c = c0 * root * inv_r;
        let c_c = s0 * (one / sin_r);
        let psi_c = rough.isometric(s_c, sin_r * inv_s0);
        let m_c = rough.meridian(s_c, c_c);
        let l_c = wave.fnmadd(root * inv_r * inv_r, length * x_c);
        let lon_c = excess.fnmadd(x_c, angle(s0 * root, one));
        let near = slope.fnmadd(psi_c, lon_c);
        let far = slope.fma(psi_c, lon_c);

        // The vertex
        let log_t = -ln(t);
        let iso = F::splat(rough.iso[1]).fnmadd(c0_sq, F::splat(rough.iso[0]));
        let psi_v = c0.fnmadd(iso, log_t);
        let rest = one - excess;

        let origin = -(lon_1 + lon_r);
        let size = psi_r.abs() + psi_v;
        Self {
            slope,
            stretch,
            sense,
            lon_r,
            side,
            m_r,
            psi_r,
            s0,
            c0,
            c0_sq,
            inv_c0,
            t,
            ratio,
            excess,
            length,
            wave,
            g,
            inv_c1,
            m_1,
            psi_1,
            x_1,
            l_1,
            turning,
            c_c,
            sinh_c,
            x_c: F::select(turning, x_c, zero),
            l_c: F::select(turning, l_c, zero),
            m_c: F::select(turning, m_c, zero),
            near: F::select(turning, near, zero),
            far: F::select(turning, far, zero),
            log_t,
            psi_v,
            quarter_turn: quarter * rest,
            half_turn: F::splat(PI) * rest,
            origin,
            turns: origin + (slope * psi_r).flip(sense),
            noise: slope.fma(size.fma(F::splat(0.125), one), one),
        }
    }

    /// What all quarter turns have in common, with `2 pi K` at the node.
    #[inline(always)]
    pub(super) fn shared(&self, turns: F, rough: &Rough) -> Shared<F> {
        let (zero, half, one) = (F::splat(0.0), F::splat(0.5), F::splat(1.0));
        let Self {
            slope,
            s0,
            c0,
            t,
            ratio,
            turning,
            c_c,
            sinh_c,
            ..
        } = *self;
        let k = t * t;
        let k_more = one + k;
        let node = k
            .fma(F::splat(NODE[4]), F::splat(NODE[3]))
            .fma(k, F::splat(NODE[2]))
            .fma(k, F::splat(NODE[1]))
            .fma(k, F::splat(NODE[0]));
        let z_n = self.log_t + node;
        let z_c = ln(sinh_c + sinh_c.fma(sinh_c, one).sqrt());
        let climb = slope * self.psi_v;
        let h_n = self.quarter_turn - climb;
        let h_m = -(self.quarter_turn + climb);
        let small = sinh_c.cmp_lt(F::splat(0.05));
        let h_c = F::select(small, half * k_more * sinh_c, h_n - self.near);
        let tiny = F::splat(1e-20);
        let y_v = h_c.max(tiny).sqrt();
        let y_n = (h_c - h_n).max(tiny).sqrt();
        let y_m = (h_c - h_m).max(tiny).sqrt();
        let (inv_v, inv_n, inv_m) = (one / y_v, one / y_n, one / y_m);
        let half_e2 = F::splat(rough.half_e2);
        let dh_v = k_more * half_e2.fnmadd(s0 * s0, one);
        let dh = F::splat(rough.twice_f1) * t * (half * (one + c0)).sqrt();
        let dh_n = dh.fnmadd(ratio, dh);
        let dh_m = dh.fma(ratio, dh);
        let ks = k * sinh_c * sinh_c;
        let second = (one - ks) * k_more / (sinh_c * ks.fma(k, one));
        let second = second * half_e2.fnmadd(c_c * c_c, one);
        let factor = F::splat(-0.5);
        Shared {
            slope,
            stretch: self.stretch,
            sense: self.sense,
            noise: self.noise,
            c0,
            s0,
            t,
            k,
            excess: self.excess,
            turns,
            half_turn: self.half_turn,
            climb,
            turning: F::select(turning, one, zero),
            z_c,
            z_n,
            h_c,
            h_n,
            h_m,
            y_v: F::select(turning, y_v, zero),
            y_n: F::select(turning, y_n, h_n),
            y_m: F::select(turning, y_m, h_m),
            dy_v: F::select(turning, factor * dh_v * inv_v, dh_v),
            dy_c: (half * second).max(tiny).sqrt(),
            dy_n: F::select(turning, factor * dh_n * inv_n, dh_n),
            dy_m: F::select(turning, factor * dh_m * inv_m, dh_m),
            x_1: self.x_1,
            s_1: self.l_1,
            length: self.length,
            wave: self.wave,
            m_r: self.m_r.flip(self.side),
        }
    }
}

/// Zero, with a negative sign for odd integers.
#[inline(always)]
fn alternating<F: SimdF32>(i: F) -> F {
    let zero = F::splat(0.0);
    let half = F::splat(0.5) * i;
    F::select(half.floor().cmp_eq(half), zero, -zero)
}

/// A place given by the length of the geodesic from its node.
pub(super) struct Given<F> {
    /// Its arc from the node, `1 / cos(beta)`, and `2 pi K`.
    pub(super) x: F,
    pub(super) per_cos: F,
    pub(super) value: F,
}

impl<F: SimdF32> Given<F> {
    /// The place whose length from the node is `y` times the mean length of a radian, `1 / per_length`.
    /// `turns` is the value of `2 pi K` at the node.
    #[inline(always)]
    pub(super) fn new(frame: &Frame<F>, y: F, per_length: F, turns: F, rough: &Rough) -> Self {
        let (half, one, two) = (F::splat(0.5), F::splat(1.0), F::splat(2.0));
        // The length is `length (x - bend sin(x) cos(x))`
        let bend = frame.wave * per_length;
        let (sin, cos) = sincos(y);
        let double = (two * sin).fnmadd(sin, one);
        let change = bend * (sin * cos) * bend.fma(double, one);
        let x = y + change;
        let sin_x = change.fma((half * change).fnmadd(sin, cos), sin);
        let cos_x = change.fnmadd((half * change).fma(cos, sin), cos);

        let i = (x * F::splat(FRAC_1_PI)).round();
        let u = i.fnmadd(F::splat(PI), x);
        let odd = alternating(i);
        let (sin_u, cos_u) = (sin_x.flip(odd), cos_x.flip(odd));
        let lon = angle_up(frame.s0 * sin_u.abs(), cos_u).copysign(sin_u);
        let sin_beta = frame.c0 * sin_x;
        let cos_sq = frame.c0_sq.fma(cos_x * cos_x, frame.s0 * frame.s0);
        let per_cos = one / cos_sq.sqrt();
        let psi = rough.isometric(sin_beta.abs(), per_cos).copysign(sin_beta);
        let around = i.fma(frame.half_turn, turns) + frame.excess.fnmadd(u, lon);
        Self {
            x,
            per_cos,
            value: around - (frame.slope * psi).flip(frame.sense),
        }
    }
}

/// Longest arc of the geodesic on which `2 pi K` changes by at most `change`, if there is no turning arc
/// on it. `rate` is `|tan(alpha_r)| cos(alpha_0)`.
///
/// The derivative of `2 pi K` is `w (sin(alpha_0) - rate cos(x)) / cos(beta)^2` or the same with the other
/// sign, where `1 - f <= w <= 1`. Its integral over an interval of the length `y <= pi` is at least
/// `(1 - f) rate (y - 2 sin(y / 2)) >= rate y^3 / 28`, and at least `(1 - f) (sin(alpha_0) - rate) y`
/// (Theorem 16 in `docs/derivation.md`).
#[inline(always)]
fn longest_arc<F: SimdF32>(change: F, s0: F, rate: F) -> F {
    let cube = F::splat(28.0) * change / rate.max(F::splat(1e-30));
    // At least the cube root: the arithmetic mean of `cube / t^2`, `t` and `t` with `t^4 = cube`
    let root = cube.sqrt();
    let y = F::splat(1.0 / 3.0) * F::splat(2.0).fma(root.sqrt(), root);
    let steady = s0 - rate;
    y.min(F::splat(1.01) * change / steady.max(F::splat(1e-30)))
}

/// The places at which `C` or `K` can change its direction, with the values of both.
pub(super) struct Places<F: SimdF32> {
    /// `2 pi K` and the cost at the three places of the half revolution with the start (a) and at those
    /// of the next one (b): at both turning arcs, and on the parallel of the loxodrome's start between
    /// them. A loxodrome that starts beyond the turning arc has this arc itself as its closest point.
    /// Without turning arcs all three places are the node.
    pub(super) a: [F; 3],
    pub(super) b: [F; 3],
    pub(super) cost_a: [F; 3],
    pub(super) cost_b: [F; 3],
    /// The same at the start of the geodesic and at the opposite place.
    pub(super) start: F,
    pub(super) cost_start: F,
    pub(super) opposite: F,
    pub(super) cost_opposite: F,
    /// Whether the loxodrome starts beyond the turning arc. Only `paper/margin_bound` reads it.
    #[allow(dead_code)]
    pub(super) beyond: F::Mask,
    /// The arc of the second place.
    pub(super) x_level: F,
    /// Length of half a revolution, and from the start to its end.
    half_length: F,
    half_way: F,
    /// The loxodrome's part of the costs at the second place and at the turning arcs, ahead of the node
    /// and behind it.
    level: F,
    ahead: F,
    back: F,
}

impl<F: SimdF32> Places<F> {
    #[inline(always)]
    pub(super) fn new(frame: &Frame<F>, lines: &Lines<F>) -> Self {
        let (zero, one) = (F::splat(0.0), F::splat(1.0));
        let Frame {
            slope,
            stretch,
            sense,
            lon_r,
            side,
            m_r,
            psi_r,
            s0,
            inv_c0,
            excess,
            length,
            wave,
            m_1,
            psi_1,
            l_1,
            turning,
            x_c,
            l_c,
            m_c,
            near,
            far,
            half_turn,
            origin,
            turns,
            ..
        } = *frame;

        // The arc on the parallel of the loxodrome's start. A loxodrome that starts beyond the turning arc has
        // this arc itself as its closest point. Then `cos(beta_r)^2 sin(alpha_r)^2 - sin(alpha_0)^2` is not
        // positive. The sum has the sign of this difference also next to the equator, where single precision
        // cannot distinguish the cosines
        let within = lines.level.fma(
            lines.turn,
            s0 * s0 * lines.s_r.fnmadd(lines.s_r, lines.turn),
        );
        let beyond = F::or(F::not(turning), within.cmp_le(zero));
        let sin_l = (lines.s_r.abs() * inv_c0).min(one);
        let cos_l = lines.level.max(zero).sqrt() * inv_c0;
        let x_l = angle(sin_l, cos_l);
        let lon_l = excess.fnmadd(x_l, angle(s0 * sin_l, cos_l));
        let l_l = wave.fnmadd(sin_l * cos_l, length * x_l);

        // `2 pi K` and the cost at the three places of the half revolution with the start (a) and at those
        // of the next one (b)
        let rising = one.copysign(sense).cmp_ge(zero);
        let (h_a, h_b) = (F::select(rising, near, far), F::select(rising, far, near));
        let half_length = length * F::splat(PI);
        let low = (m_c - m_r).abs() * stretch;
        let high = (m_c + m_r) * stretch;
        let level = F::select(beyond, low, zero);
        let south = one.copysign(side).cmp_lt(zero);
        let ahead = F::select(south, high, low);
        let back = F::select(south, low, high);
        let l_l = F::select(beyond, l_c, l_l).flip(side);
        let lon_l = lon_l.flip(side);
        let a = [
            turns - h_a,
            F::select(beyond, turns + h_a.flip(side), origin + lon_l),
            turns + h_a,
        ];
        let next = turns + half_turn;
        let b = [
            next - h_b,
            F::select(beyond, turns - h_b.flip(side), origin - lon_l) + half_turn,
            next + h_b,
        ];
        let cost_a = [
            (l_1 + l_c).abs() + back,
            (l_l - l_1).abs() + level,
            (l_c - l_1).abs() + ahead,
        ];
        let half_way = half_length - l_1;
        let whole = half_length + half_length;
        let cost_b = [
            shorter(half_way - l_c, whole) + ahead,
            shorter(half_way - l_l, whole) + level,
            shorter(half_way + l_c, whole) + back,
        ];

        // The start of the geodesic and the opposite place
        let m_side = m_r.flip(side);
        let start = -(lon_r + (slope * (psi_1 - psi_r)).flip(sense));
        let cost_start = (m_1 - m_side).abs() * stretch;
        let opposite = (half_turn - lon_r) + (slope * (psi_1 + psi_r)).flip(sense);
        let cost_opposite = (m_1 + m_side).abs().fma(stretch, half_length);
        let x_level = F::select(beyond, x_c, x_l).flip(side);
        Self {
            a,
            b,
            cost_a,
            cost_b,
            start,
            cost_start,
            opposite,
            cost_opposite,
            beyond,
            x_level,
            half_length,
            half_way,
            level,
            ahead,
            back,
        }
    }
}

/// Finds the pieces of the geodesic that can contain the closest crossing.
#[inline(always)]
pub(super) fn search<F: SimdF32>(lines: &Lines<F>, rough: &Rough) -> Search<F> {
    let (zero, half, one) = (F::splat(0.0), F::splat(0.5), F::splat(1.0));
    let (quarter, tau) = (F::splat(FRAC_PI_2), F::splat(TAU));
    let frame = Frame::new(lines, rough);
    let Frame {
        slope,
        stretch,
        sense,
        s0,
        c0,
        excess,
        length,
        g,
        inv_c1,
        x_1,
        l_1,
        turning,
        x_c,
        l_c,
        turns,
        ..
    } = frame;
    let rest = one - excess;
    let Places {
        a,
        b,
        cost_a,
        cost_b,
        start,
        cost_start,
        opposite,
        cost_opposite,
        x_level,
        half_length,
        half_way,
        level,
        ahead,
        back,
        ..
    } = Places::new(&frame, lines);
    let rising = one.copysign(sense).cmp_ge(zero);
    let whole = half_length + half_length;

    // The start and the opposite place, sorted in among the others
    let first = x_1.cmp_lt(-x_c);
    let second = x_1.cmp_lt(x_level);
    let third = x_1.cmp_lt(x_c);
    let second_b = x_1.cmp_lt(-x_level);
    let scale = F::splat(FRAC_1_TAU);
    let k_0 = F::select(first, start, a[0]) * scale;
    let c_0 = F::select(first, cost_start, cost_a[0]);
    let k_1 = sorted([first, second], a[0], start, a[1]) * scale;
    let c_1 = sorted([first, second], cost_a[0], cost_start, cost_a[1]);
    let k_2 = sorted([second, third], a[1], start, a[2]) * scale;
    let c_2 = sorted([second, third], cost_a[1], cost_start, cost_a[2]);
    let k_3 = F::select(third, a[2], start) * scale;
    let c_3 = F::select(third, cost_a[2], cost_start);
    let k_4 = F::select(first, opposite, b[0]) * scale;
    let c_4 = F::select(first, cost_opposite, cost_b[0]);
    let k_5 = sorted([first, second_b], b[0], opposite, b[1]) * scale;
    let c_5 = sorted([first, second_b], cost_b[0], cost_opposite, cost_b[1]);
    let k_6 = sorted([second_b, third], b[1], opposite, b[2]) * scale;
    let c_6 = sorted([second_b, third], cost_b[1], cost_opposite, cost_b[2]);
    let k_7 = F::select(third, b[2], opposite) * scale;
    let c_7 = F::select(third, cost_b[2], cost_opposite);
    let (k_8, c_8) = (k_0 + rest, c_0);

    // The pieces. Those behind the opposite place lie closer to the start one revolution before
    let error = F::splat(SHEET_ERROR) * frame.noise;
    let infinity = F::splat(f32::INFINITY);
    let mut walk = Walk {
        best: infinity,
        first: Candidate {
            place: zero,
            sheet: zero,
            before: zero,
        },
        number: -one,
        bound: infinity,
        open: infinity,
        size: stretch + one,
    };
    let last = F::splat(1.5);
    let place = F::select(first, F::splat(-0.5), zero);
    let piece_0 = walk.piece(0.0, [k_0, k_1], [c_0, c_1], place, zero, error);
    let piece_1 = walk.piece(1.0, [k_1, k_2], [c_1, c_2], zero, zero, error);
    let place = F::select(third, zero, half);
    let piece_2 = walk.piece(2.0, [k_2, k_3], [c_2, c_3], place, zero, error);
    let piece_3 = walk.piece(3.0, [k_3, k_4], [c_3, c_4], half, zero, error);
    let before = F::select(first, one, zero);
    let shift = before * rest;
    let ends = [k_4 - shift, k_5 - shift];
    let place = F::select(first, half, one);
    let piece_4 = walk.piece(4.0, ends, [c_4, c_5], place, before, error);
    let before = F::select(second_b, one, zero);
    let shift = before * rest;
    let ends = [k_5 - shift, k_6 - shift];
    let piece_5 = walk.piece(5.0, ends, [c_5, c_6], one, before, error);
    let before = F::select(third, one, zero);
    let shift = before * rest;
    let ends = [k_6 - shift, k_7 - shift];
    let place = F::select(third, one, last);
    let piece_6 = walk.piece(6.0, ends, [c_6, c_7], place, before, error);
    let ends = [k_7 - rest, k_8 - rest];
    let piece_7 = walk.piece(7.0, ends, [c_7, c_8], last, one, error);

    // A crossing more than half a revolution away has a closer one a revolution before, unless `K`
    // turns within `excess` of the sheet or the crossing lies next to the place opposite to the start.
    // Without these exceptions the search is complete up to three half revolutions and the way of the
    // loxodrome to the latitudes that such a geodesic reaches. Between the turning arc and the vertex,
    // or between the node and the vertex without such an arc, this way decreases by less than the
    // length of the geodesic
    let way = (quarter - x_c).fnmadd(length, level).max(zero);
    let limit = F::splat(3.0).fma(half_length, way);
    // The least and the largest value of `K` at the turning arcs of the revolution around the start
    let margin = excess + error + error;
    let least = F::select(rising, a[2], b[2]) * scale;
    let least = F::select(F::or(rising, F::not(third)), least, least - rest) + error;
    let most = F::select(rising, a[0], b[0]) * scale;
    let most = F::select(F::or(rising, F::not(first)), most, most - rest) - error;
    let near_least = F::and((least - least.floor()).cmp_lt(margin), turning);
    let near_most = F::and((most.ceil() - most).cmp_lt(margin), turning);
    // Between the opposite place and such a crossing `K` changes by at most `wider`, or `excess` more on
    // one side. `steeper` is the rate of the loxodrome's length there (Theorem 22 in
    // `docs/derivation.md`)
    let steeper = stretch * g * inv_c1;
    let wider = F::splat(0.55).fma(steeper, F::splat(0.0016).fma(slope, F::splat(0.55)));
    let wider = excess.fma(wider.max(one), error);
    let one_way = opposite * scale;
    let other_way = one_way + excess;
    let close = F::or(
        (one_way - one_way.round()).abs().cmp_lt(wider),
        (other_way - other_way.round()).abs().cmp_lt(wider),
    );
    let missed = walk.open.cmp_lt(infinity);
    let rare = F::or(F::or(near_least, near_most), F::or(close, missed));
    let limit = if F::any(rare) {
        // Such a crossing lies next to one of these places. On an arc `y` on which `2 pi K` changes by at
        // most `change`, the length of the loxodrome changes by at most `sqrt(2) (y + change)`
        let rate = slope * c0;
        let (more, both) = (F::splat(1.5), F::splat(2.5));
        let change = tau * margin;
        let less = both.fma(longest_arc(change, s0, rate), more * change);
        let way = F::select(rising, (l_c - l_1).abs(), shorter(half_way + l_c, whole));
        let way = F::select(F::xor(rising, third), way.neg(), way);
        let cost = (whole + way) + F::select(rising, ahead, back) - less;
        let limit = F::select(near_least, limit.min(cost), limit);
        let way = F::select(rising, (l_1 + l_c).abs(), shorter(half_way - l_c, whole));
        let way = F::select(F::xor(rising, first), way, way.neg());
        let cost = (whole + way) + F::select(rising, back, ahead) - less;
        let limit = F::select(near_most, limit.min(cost), limit);
        // Beyond the opposite place the cost falls by less than `2 pi K` changes
        let less = F::splat(1.01 * TAU) * (excess + wider);
        let limit = F::select(close, limit.min(cost_opposite - less), limit);
        let change = tau * error;
        let less = both.fma(longest_arc(change, s0, rate), more * change);
        limit.min(walk.open - less)
    } else {
        limit
    };

    Search {
        shared: frame.shared(turns, rough),
        pieces: [
            piece_0.0, piece_1.0, piece_2.0, piece_3.0, piece_4.0, piece_5.0, piece_6.0, piece_7.0,
        ],
        bounds: [
            piece_0.1, piece_1.1, piece_2.1, piece_3.1, piece_4.1, piece_5.1, piece_6.1, piece_7.1,
        ],
        first: walk.first,
        number: walk.number,
        bound: walk.bound,
        limit,
    }
}

/// The shorter way around a circle.
#[inline(always)]
fn shorter<F: SimdF32>(way: F, whole: F) -> F {
    way.min(whole - way)
}

/// Sine and cosine of an angle after a step of at most 1/2. The errors are less than `step^7 / 5040` and
/// `step^6 / 720`.
#[inline(always)]
pub(super) fn turned<F: SimdF32>([sin, cos]: [F; 2], step: F) -> [F; 2] {
    let step_sq = step * step;
    let sixth = step_sq.fnmadd(F::splat(1.0 / 120.0), F::splat(1.0 / 6.0));
    let sin_step = step * step_sq.fnmadd(sixth, F::splat(1.0));
    let versine = step_sq * step_sq.fnmadd(F::splat(1.0 / 24.0), F::splat(0.5));
    [
        sin + cos.fmsub(sin_step, sin * versine),
        cos - sin.fma(sin_step, cos * versine),
    ]
}

/// Zero, with a negative sign for odd half revolutions (`i` is -1, 0, or 1).
#[inline(always)]
fn parity<F: SimdF32>(i: F) -> F {
    let zero = F::splat(0.0);
    F::select(i.cmp_eq(zero), zero, -zero)
}

/// The place of a crossing in single precision.
pub(super) struct Spot<F: SimdF32> {
    /// Arc from the node, sine and cosine of the arc from the vertex next to it, and zeros with the
    /// signs of the latitude there and of the side.
    pub(super) x: F,
    pub(super) sin: F,
    pub(super) cos: F,
    pub(super) odd: F,
    pub(super) side: F,
    /// Error of the arc.
    pub(super) error: F,
    /// Distance in `2 pi K` from the value at the closest turning arc, negative where `K` falls.
    pub(super) gap: F,
    /// Whether the errors are known and small enough, so that the place belongs to its own crossing.
    pub(super) known: F::Mask,
}

/// The place on a piece at which `2 pi K` has the value `target`. The piece is given like in
/// [`Candidate`].
///
/// The quarter turn between the vertex and a node on the side of the crossing is described by `h(z)`
/// (see [`Shared`]). On the piece the coordinate `y` has no turning point. At both of its ends `y`, `z`
/// and `dy / dz` are known, which gives `z` as the quotient of two sums with two samples merged at each
/// end. One evaluation of `h` follows, and the quotient of the last two Taylor coefficients of
/// `1 / (h - target)` that five derivatives determine.
#[inline(always)]
pub(super) fn spot<F: SimdF32>(q: &Shared<F>, place: F, target: F, rough: &Rough) -> Spot<F> {
    let (zero, half, one, two) = (F::splat(0.0), F::splat(0.5), F::splat(1.0), F::splat(2.0));

    // The vertex next to the piece, and the side of it on which the crossing lies: the picture is
    // reflected once more so that this side is behind the vertex and `h` decreases with the sheet
    let i = place.floor();
    let flat = place.cmp_gt(i);
    let steep = F::not(flat);
    let turning = q.turning.cmp_gt(zero);
    let odd = parity(i);
    let upward = one.copysign(q.sense.flip(odd)).cmp_ge(zero);
    let at_node = i.fma(q.half_turn, q.turns);
    let ahead = (target - at_node).flip(q.sense.flip(odd)).cmp_lt(zero);
    let i = F::select(F::and(steep, F::not(ahead)), i - one, i);
    let odd = parity(i);
    let sense = q.sense.flip(odd);
    let inner = F::and(steep, F::and(upward, turning));
    let target = (q.at_vertex(i, sense) - target).flip(sense);

    // The place from both ends of the piece
    let other = F::and(target.cmp_lt(zero), F::not(inner));
    let to_arc = F::and(turning, F::not(F::or(other, inner)));
    let z_a = F::select(inner, q.z_c, zero);
    let y_a = F::select(inner, zero, q.y_v);
    let dy_a = F::select(inner, q.dy_c, q.dy_v);
    let z_b = F::select(other, -q.z_n, F::select(to_arc, q.z_c, q.z_n));
    let y_b = F::select(other, q.y_m, F::select(to_arc, zero, q.y_n));
    let dy_b = F::select(other, q.dy_m, F::select(to_arc, -q.dy_c, q.dy_n));
    let from_arc = q.h_c - target;
    let y = F::select(turning, from_arc.max(F::splat(1e-20)).sqrt(), target);
    let way = z_b - z_a;
    let y_a = y_a - y;
    let y_b = y_b - y;
    let (a_sq, b_sq) = (y_a * y_a, y_b * y_b);
    let above = a_sq.fnmadd(dy_b.fma(way, y_b), y_a * b_sq);
    let below = b_sq.fmsub(dy_a.fnmadd(way, y_a + y_a), a_sq * dy_b.fma(way, y_b + y_b));
    let z = way.fma(above / below, z_a);

    let Here {
        ts,
        sin,
        cos,
        chi,
        h,
    } = q.at(z, rough);
    let Rates { per_cos_sq, w, g } = q.rates(sin, cos, rough);

    // The coefficients of `1 / (h - target)`, each multiplied by the powers of `miss` that keep them of
    // the same size, and the step to the crossing
    let miss = target - h;
    let e = w * miss;
    let miss_sq = miss * miss;
    let f_1 = w * g[0];
    let f_2 = half * g[1] * e;
    let f_3 = F::splat(1.0 / 3.0) * g[2] * (e * miss);
    let f_4 = F::splat(0.25) * g[3] * (e * miss_sq);
    let f_5 = F::splat(0.2) * g[4] * (e * miss) * miss_sq;
    let a_1 = f_1;
    let a_2 = f_1.fma(a_1, f_2);
    let a_3 = f_1.fma(a_2, f_2.fma(a_1, f_3));
    let a_4 = f_1.fma(a_3, f_2.fma(a_2, f_3.fma(a_1, f_4)));
    let a_5 = f_1.fma(a_4, f_2.fma(a_3, f_3.fma(a_2, f_4.fma(a_1, f_5))));
    let share = a_4 / a_5;
    let step = miss * share;
    let [sin_to, cos_to] = turned([sin, cos], step);

    // Error of the arc. At the new place `h` misses the target by less than `left`: by what is left of
    // its Taylor polynomial, by the rest of the series, and by the rounding errors. Its rate there is
    // `steep / there`, and next to this place it changes by less than `1.2 unit / there` for each radian.
    // If `steep^2` is larger than `4.8 unit left there`, the crossing is therefore less than twice `left`
    // divided by the rate away (Theorem 17 in `docs/derivation.md`). The numbers here are a little larger
    // because of the rounding errors of this condition
    let unit = q.slope + one;
    let size = step.abs() * per_cos_sq.sqrt();
    let size_sq = size * size;
    let polynomial = share.fma(share.fma(share.fma(share.fma(f_5, f_4), f_3), f_2), f_1);
    let rest = share.fnmadd(polynomial, one) * miss;
    let series = F::splat(SERIES) * size_sq;
    let series = (size_sq * size_sq).fma(series, F::splat(WIDTH) * (step * step));
    let rounding = F::splat(POLYNOMIAL_ERROR).fma(size, F::splat(VALUE_ERROR));
    let left = unit.fma(series, rounding.fma(q.noise, rest.abs()));
    let steep = w * (q.slope * q.c0).fnmadd(sin_to, q.s0);
    let steep = F::select(inner, -steep, steep);
    let there = (q.c0 * q.c0).fma(sin_to * sin_to, q.s0 * q.s0);
    let error = F::splat(2.05) * left * there / steep.max(F::splat(1e-12));
    let certain = F::and(
        (F::splat(5.0) * unit * left * there).cmp_le(steep * steep.max(zero)),
        left.cmp_le(F::splat(0.0075) * unit),
    );
    // The place has to be closer to its own sheet than to all others, because the evaluation in double
    // precision takes the nearest one
    let sheets = (error + F::splat(ARC_ERROR)) * unit * per_cos_sq.sqrt();
    let gap = from_arc.min(target - two.fmsub(q.h_n, q.h_c));
    let gap = F::select(inner, gap, from_arc);
    let gap = F::select(turning, gap, one);
    // The sign of `steep` belongs to the piece. The next piece with the same sign begins more than a
    // quarter turn behind the vertex
    let nearer = F::or(cos_to.cmp_ge(zero), ts.cmp_le(zero));
    let same = F::or(nearer, F::or(inner, F::not(turning)));
    // The bounds of rounding errors hold up to an arc of 2.6 from the vertex
    let near = size.max(F::splat(0.125) * ts.abs());
    let known = F::and(
        F::and(certain, gap.cmp_ge(F::splat(TURNING_GAP) * q.noise)),
        F::and(same, F::and(near.cmp_le(half), sheets.cmp_le(one))),
    );
    Spot {
        x: i.fma(F::splat(PI), F::splat(FRAC_PI_2)) - (chi + step).flip(sense),
        sin: sin_to,
        cos: cos_to,
        odd,
        side: sense,
        error,
        gap: F::select(inner, -gap, gap),
        known,
    }
}

/// The crossing of a candidate, with the error of its cost.
#[inline(always)]
pub(super) fn solve<F: SimdF32>(q: &Shared<F>, at: &Candidate<F>, rough: &Rough) -> Guess<F> {
    let one = F::splat(1.0);
    let tau = F::splat(TAU);
    let target = tau * at.before.fnmadd(q.excess, at.sheet + at.before);
    let to = spot(q, at.place, target, rough);

    let [arc, cost] = q.cost(&to, at.before, rough);
    let error = (q.stretch + one) * to.error;
    Guess {
        arc,
        cost,
        gap: to.gap,
        error: F::select(to.known, error, F::splat(f32::INFINITY)),
    }
}
