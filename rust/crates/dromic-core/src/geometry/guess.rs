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
//! Every estimate comes with a bound of its error, and [`super::one_evaluation`] accepts a crossing only
//! if no other one can be closer in spite of these errors. Its final place does not depend on this
//! module: it comes from an evaluation in double precision ([`super::evaluation`]).

use core::f32::consts::{FRAC_PI_2, PI, TAU};

use crate::simd::math32::{angle, angle_right, angle_up, atan_unit, exp_pair, ln};
use crate::simd::single::SimdF32;

/// Pieces of one revolution.
pub(super) const PIECES: usize = 8;
/// Largest `|tan(alpha_r)|`. The sheets of steeper loxodromes are too close for single precision.
pub(super) const STEEPEST: f32 = 2e4;
/// `1 / (2 pi)`.
const FRAC_1_TAU: f32 = 0.159_154_94;
/// Rounding error of `K`, for each unit of `1 + |tan(alpha_r)|`.
const SHEET_ERROR: f32 = 3e-6;
/// Rounding error of `2 pi K` at the crossing of [`solve`], in the same unit.
const VALUE_ERROR: f32 = 2.5e-6;
/// Rounding error of an arc (rad).
const ARC_ERROR: f32 = 3e-7;
/// Smallest distance of `2 pi K` from the value at a turning arc, in the same unit. Closer to it the
/// two crossings on both sides of the arc merge.
const TURNING_GAP: f32 = 2e-5;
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
    twist: f32,
    pub(super) twists: [f32; 3],
    /// `e^2` and `e^4 / 3`, for the isometric latitude from the geodetic one.
    pub(super) flat: [f32; 2],
    /// `1 - f`, `e^2 / 2`, `e^2 / (1 - e^2)`, and `2 (1 - f)`.
    pub(super) f1: f32,
    pub(super) half_e2: f32,
    ep2: f32,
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
            half_e2: (0.5 * e2) as f32,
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
    fn isometric<F: SimdF32>(&self, s: F, inv_c: F) -> F {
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
    Shared[29] {
        /// `|tan(alpha_r)|`, `1 / |cos(alpha_r)|`, and zero with the sign of the tangent.
        slope,
        stretch,
        sense,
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
    /// The piece whose crossing seems to be the closest one, and its number.
    pub(super) first: Candidate<F>,
    pub(super) number: F,
    /// The search is complete for costs up to this one.
    pub(super) limit: F,
}

/// Result of [`solve`].
pub(super) struct Guess<F> {
    /// Arc of the geodesic from its start.
    pub(super) arc: F,
    /// Sum of both lengths.
    pub(super) cost: F,
    /// Distance in `2 pi K` from the value at the closest turning arc.
    pub(super) gap: F,
    /// Error of the cost, infinite if it is not known.
    pub(super) error: F,
}

/// The pieces of one revolution, one after the other.
struct Walk<F> {
    best: F,
    first: Candidate<F>,
    number: F,
    /// Smallest cost of a crossing that may have been missed because of rounding errors.
    open: F,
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
        let infinity = F::splat(f32::INFINITY);
        let rising = costs[0].cmp_le(costs[1]);
        let cheaper = costs[0].min(costs[1]);
        let more = (costs[1] - costs[0]).abs();
        let from = F::select(rising, turns[0], turns[1]);
        let change = F::select(rising, turns[1], turns[0]) - from;
        let sign = change.sign();
        let from = from.flip(sign);
        let sheet = from.ceil();
        let part = sheet - from;
        let whole = change.abs();
        let hit = part.cmp_le(whole);
        // The end of the piece just misses a sheet, or its beginning lies just behind one
        let short = F::and(F::not(hit), part.cmp_le(whole + error));
        self.open = F::select(short, self.open.min(cheaper + more), self.open);
        let behind = (part + error).cmp_ge(F::splat(1.0));
        self.open = F::select(behind, self.open.min(cheaper), self.open);
        let inverse = F::splat(1.0) / whole.max(F::splat(1e-20));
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
        (candidate, F::select(hit, cheaper, infinity))
    }
}

/// `a` where `x` lies before the first place, `b` where it lies between both, and otherwise `c`.
#[inline(always)]
fn sorted<F: SimdF32>(before: [F::Mask; 2], a: F, b: F, c: F) -> F {
    F::select(before[0], a, F::select(before[1], b, c))
}

/// Finds the pieces of the geodesic that can contain the closest crossing.
#[inline(always)]
pub(super) fn search<F: SimdF32>(lines: &Lines<F>, rough: &Rough) -> Search<F> {
    let (zero, half, one, two) = (F::splat(0.0), F::splat(0.5), F::splat(1.0), F::splat(2.0));
    let (pi, quarter) = (F::splat(PI), F::splat(FRAC_PI_2));

    // The picture in which the geodesic runs eastward and starts northward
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
    let k = t * t;
    let k_more = one + k;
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

    // The turning arcs. Zero stands for a missing one, here and below: the powers of a very small number
    // would be denormal, and computing with them takes much longer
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
    let x_c = F::select(turning, x_c, zero);
    let m_c = F::select(turning, m_c, zero);
    let l_c = F::select(turning, l_c, zero);
    let (h_near, h_far) = (
        F::select(turning, near, zero),
        F::select(turning, far, zero),
    );

    // The vertex, and the arc on the parallel of the loxodrome's start. A loxodrome that starts beyond
    // the turning arc has this arc itself as its closest point
    let log_t = -ln(t);
    let iso = F::splat(rough.iso[1]).fnmadd(c0_sq, F::splat(rough.iso[0]));
    let psi_v = c0.fnmadd(iso, log_t);
    let rest = one - excess;
    let quarter_turn = quarter * rest;
    let half_turn = pi * rest;
    let beyond = F::or(F::not(turning), lines.c_r.cmp_le(c_c));
    let sin_l = (s_r * inv_c0).min(one);
    let cos_l = lines.level.max(zero).sqrt() * inv_c0;
    let x_l = angle(sin_l, cos_l);
    let lon_l = excess.fnmadd(x_l, angle(s0 * sin_l, cos_l));
    let l_l = wave.fnmadd(sin_l * cos_l, length * x_l);

    // `2 pi K` and the cost at the three places of the half revolution with the start (a) and at those
    // of the next one (b)
    let origin = -(lon_1 + lon_r);
    let turns = origin + (slope * psi_r).flip(sense);
    let rising = one.copysign(sense).cmp_ge(zero);
    let (h_a, h_b) = (
        F::select(rising, h_near, h_far),
        F::select(rising, h_far, h_near),
    );
    let half_length = length * pi;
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

    // The start of the geodesic and the opposite place, sorted in among them
    let m_side = m_r.flip(side);
    let start = -(lon_r + (slope * (psi_1 - psi_r)).flip(sense));
    let cost_start = (m_1 - m_side).abs() * stretch;
    let opposite = (half_turn - lon_r) + (slope * (psi_1 + psi_r)).flip(sense);
    let cost_opposite = (m_1 + m_side).abs().fma(stretch, half_length);
    let x_level = F::select(beyond, x_c, x_l).flip(side);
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
    let error = F::splat(SHEET_ERROR) * (slope + one);
    let infinity = F::splat(f32::INFINITY);
    let mut walk = Walk {
        best: infinity,
        first: Candidate {
            place: zero,
            sheet: zero,
            before: zero,
        },
        number: -one,
        open: infinity,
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
    let margin = excess + error + error;
    let least = F::select(rising, a[2], b[2]) * scale;
    let least = F::select(rising, least, least - rest) + error;
    let most = F::select(rising, a[0], b[0]) * scale - error;
    let near_least = F::and((least - least.floor()).cmp_lt(margin), turning);
    let near_most = F::and((most.ceil() - most).cmp_lt(margin), turning);
    let way = F::select(rising, (l_c - l_1).abs(), shorter(half_way + l_c, whole));
    let way = F::select(F::xor(rising, third), way.neg(), way);
    let cost = (whole + way) + F::select(rising, ahead, back) - F::splat(0.7);
    let limit = F::select(near_least, limit.min(cost), limit);
    let way = F::select(rising, (l_1 + l_c).abs(), shorter(half_way - l_c, whole));
    let way = F::select(F::xor(rising, first), way, way.neg());
    let cost = (whole + way) + F::select(rising, back, ahead) - F::splat(0.7);
    let limit = F::select(near_most, limit.min(cost), limit);
    let width = (stretch * g).fma(inv_c1, one);
    let margin = (half * excess).fma(width, error);
    let one_way = opposite * scale;
    let other_way = one_way + excess;
    let close = F::or(
        (one_way - one_way.round()).abs().cmp_lt(margin),
        (other_way - other_way.round()).abs().cmp_lt(margin),
    );
    let rate = F::select(rising, s0 + slope * g, s0 - slope * g).abs();
    let cost = cost_opposite
        - F::splat(0.02)
        - F::splat(TAU) * margin * width * lines.c1 * lines.c1 * (one / rate);
    let limit = F::select(close, limit.min(cost), limit);
    let limit = limit.min(walk.open - F::splat(0.01));

    // What the quarter turns have in common
    let node = k
        .fma(F::splat(NODE[4]), F::splat(NODE[3]))
        .fma(k, F::splat(NODE[2]))
        .fma(k, F::splat(NODE[1]))
        .fma(k, F::splat(NODE[0]));
    let z_n = log_t + node;
    let z_c = ln(sinh_c + sinh_c.fma(sinh_c, one).sqrt());
    let climb = slope * psi_v;
    let h_n = quarter_turn - climb;
    let h_m = -(quarter_turn + climb);
    let small = sinh_c.cmp_lt(F::splat(0.05));
    let h_c = F::select(small, half * k_more * sinh_c, h_n - near);
    let tiny = F::splat(1e-20);
    let y_v = h_c.max(tiny).sqrt();
    let y_n = (h_c - h_n).max(tiny).sqrt();
    let y_m = (h_c - h_m).max(tiny).sqrt();
    let (inv_v, inv_n, inv_m) = (one / y_v, one / y_n, one / y_m);
    let half_e2 = F::splat(rough.half_e2);
    let dh_v = k_more * half_e2.fnmadd(s0 * s0, one);
    let dh = F::splat(rough.twice_f1) * t * (half * more).sqrt();
    let dh_n = dh.fnmadd(ratio, dh);
    let dh_m = dh.fma(ratio, dh);
    let ks = k * sinh_c * sinh_c;
    let second = (one - ks) * k_more / (sinh_c * ks.fma(k, one));
    let second = second * half_e2.fnmadd(c_c * c_c, one);
    let factor = F::splat(-0.5);
    let shared = Shared {
        slope,
        stretch,
        sense,
        c0,
        s0,
        t,
        k,
        excess,
        turns,
        half_turn,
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
        x_1,
        s_1: l_1,
        length,
        wave,
        m_r: m_side,
    };
    Search {
        shared,
        pieces: [
            piece_0.0, piece_1.0, piece_2.0, piece_3.0, piece_4.0, piece_5.0, piece_6.0, piece_7.0,
        ],
        bounds: [
            piece_0.1, piece_1.1, piece_2.1, piece_3.1, piece_4.1, piece_5.1, piece_6.1, piece_7.1,
        ],
        first: walk.first,
        number: walk.number,
        limit,
    }
}

/// The shorter way around a circle.
#[inline(always)]
fn shorter<F: SimdF32>(way: F, whole: F) -> F {
    way.min(whole - way)
}

/// Zero, with a negative sign for odd half revolutions (`i` is -1, 0, or 1).
#[inline(always)]
fn parity<F: SimdF32>(i: F) -> F {
    let zero = F::splat(0.0);
    F::select(i.cmp_eq(zero), zero, -zero)
}

/// The crossing of a candidate, with the error of its cost.
///
/// The quarter turn between the vertex and a node on the side of the crossing is described by `h(z)`
/// (see [`Shared`]). On the piece the coordinate `y` has no turning point. At both of its ends `y`, `z`
/// and `dy / dz` are known, which gives `z` as the quotient of two sums with two samples merged at each
/// end. One evaluation of `h` follows, and the quotient of the last two Taylor coefficients of
/// `1 / (h - target)` that five derivatives determine.
#[inline(always)]
pub(super) fn solve<F: SimdF32>(q: &Shared<F>, at: &Candidate<F>, rough: &Rough) -> Guess<F> {
    let (zero, half, one, two) = (F::splat(0.0), F::splat(0.5), F::splat(1.0), F::splat(2.0));
    let tau = F::splat(TAU);

    // The vertex next to the piece, and the side of it on which the crossing lies: the picture is
    // reflected once more so that this side is behind the vertex and `h` decreases with the sheet
    let i = at.place.floor();
    let flat = at.place.cmp_gt(i);
    let steep = F::not(flat);
    let turning = q.turning.cmp_gt(zero);
    let target = tau * at.before.fnmadd(q.excess, at.sheet + at.before);
    let odd = parity(i);
    let upward = one.copysign(q.sense.flip(odd)).cmp_ge(zero);
    let at_node = i.fma(q.half_turn, q.turns);
    let ahead = (target - at_node).flip(q.sense.flip(odd)).cmp_lt(zero);
    let i = F::select(F::and(steep, F::not(ahead)), i - one, i);
    let odd = parity(i);
    let sense = q.sense.flip(odd);
    let inner = F::and(steep, F::and(upward, turning));
    let at_vertex = (i + half).fma(q.half_turn, q.turns) - q.climb.flip(sense);
    let target = (at_vertex - target).flip(sense);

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

    // Both lines at this place
    let (up, down) = exp_pair(z);
    let sinh = half * (up - down);
    let cosh = half * (up + down);
    let ks = q.k * sinh;
    let ks_sq = ks * sinh;
    let inverse = one / (one + ks_sq);
    let ts = q.t * sinh;
    let sin = two * ts * inverse;
    let cos = ks_sq.fnmadd(inverse, inverse);
    let chi = two * angle(ts.abs(), one).copysign(ts);
    let lon = angle_up(q.k.fma(sinh.abs(), sinh.abs()), one - ks_sq).copysign(sinh);
    let fall = half * ln(cosh * cosh / ks.fma(ks, one));
    let c0_sq = q.c0 * q.c0;
    let s0_sq = q.s0 * q.s0;
    let sin_beta = q.c0 * cos;
    let rest =
        F::splat(rough.iso[1]).fnmadd(sin_beta.fma(q.c0 + sin_beta, c0_sq), F::splat(rough.iso[0]));
    let rest = (q.c0 - sin_beta) * rest;
    let h = q.slope.fnmadd(fall - rest, q.excess.fnmadd(chi, lon));

    // Taylor coefficients of `dh / dchi`, up to the slowly varying factor `w`
    let cos_sq = c0_sq.fma(sin * sin, s0_sq);
    let per_cos_sq = one / cos_sq;
    let w = F::splat(rough.half_e2).fnmadd(cos_sq, one);
    let p = q.slope * q.c0;
    let n_0 = p.fnmadd(sin, q.s0);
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

    // The coefficients of `1 / (h - target)`, each multiplied by the powers of `miss` that keep them of
    // the same size, and the step to the crossing
    let miss = target - h;
    let e = w * miss;
    let miss_sq = miss * miss;
    let f_1 = w * g_0;
    let f_2 = half * g_1 * e;
    let f_3 = F::splat(1.0 / 3.0) * g_2 * (e * miss);
    let f_4 = F::splat(0.25) * g_3 * (e * miss_sq);
    let f_5 = F::splat(0.2) * g_4 * (e * miss) * miss_sq;
    let a_1 = f_1;
    let a_2 = f_1.fma(a_1, f_2);
    let a_3 = f_1.fma(a_2, f_2.fma(a_1, f_3));
    let a_4 = f_1.fma(a_3, f_2.fma(a_2, f_3.fma(a_1, f_4)));
    let a_5 = f_1.fma(a_4, f_2.fma(a_3, f_3.fma(a_2, f_4.fma(a_1, f_5))));
    let step = miss * a_4 / a_5;
    let step_sq = step * step;
    let sixth = step_sq.fnmadd(F::splat(1.0 / 120.0), F::splat(1.0 / 6.0));
    let sin_step = step * step_sq.fnmadd(sixth, one);
    let versine = step_sq * step_sq.fnmadd(F::splat(1.0 / 24.0), half);
    let sin_to = sin + cos.fmsub(sin_step, sin * versine);
    let cos_to = cos - sin.fma(sin_step, cos * versine);
    let chi = chi + step;

    // Arc from the start, and the sum of both lengths
    let x = i.fma(F::splat(PI), F::splat(FRAC_PI_2)) - chi.flip(sense);
    let x = at.before.fnmadd(tau, x);
    let sin_beta = q.c0 * cos_to;
    let cos_beta = c0_sq.fma(sin_to * sin_to, s0_sq).sqrt();
    let m = rough.meridian(sin_beta.abs(), cos_beta);
    let m = m.copysign(sin_beta).flip(odd);
    let s = q.length.fma(x, -(q.wave * (sin_to * cos_to)).flip(sense));
    let cost = (m - q.m_r).abs().fma(q.stretch, (s - q.s_1).abs());

    // Error of the cost: of the value `h`, and of the step from its last two approximations and from
    // its size compared with the distance to the pole, which limits the radius of convergence
    let per_cos = per_cos_sq.sqrt();
    let size = step.abs() * per_cos;
    let size_sq = size * size;
    let error = step.fnmadd(a_4, miss * a_3).abs().fma(
        one / a_4.abs().max(F::splat(1e-30)),
        (step + step).abs() * (size_sq * size_sq),
    );
    // `h` changes by at most `(slope + 1) / cos(beta)` per radian. The place has to be closer to its own
    // sheet than to all others, because the evaluation in double precision takes the nearest one
    let sheets = (error + F::splat(ARC_ERROR)) * (q.slope + one) * per_cos;
    let steepness = one / g_0.abs().max(F::splat(1e-12));
    let error = steepness.fma(F::splat(VALUE_ERROR) * (q.slope + one), error);
    let error = (q.stretch + one) * error;
    let gap = from_arc.min(target - two.fmsub(q.h_n, q.h_c));
    let gap = F::select(inner, gap, from_arc);
    let gap = F::select(turning, gap, one);
    let known = F::and(
        gap.cmp_ge(F::splat(TURNING_GAP) * (q.slope + one)),
        F::and(size.cmp_le(half), sheets.cmp_le(one)),
    );
    Guess {
        arc: x - q.x_1,
        cost,
        gap,
        error: F::select(known, error, F::splat(f32::INFINITY)),
    }
}
