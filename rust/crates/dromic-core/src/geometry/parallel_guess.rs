//! Crossings of a geodesic with a parallel, or with a loxodrome close to one, in single precision.
//!
//! In the picture of this module the geodesic runs eastward and the loxodrome starts on the northern
//! hemisphere. `V` is the northern vertex of the geodesic that is closest to its start, `y` an arc from
//! there to one side, `F(y)` the isometric latitude below `V`, and `Lambda(y)` the longitude from there.
//! With `u = |cot(alpha_r)|`, the crossings on the side `side` of `V` are the solutions of
//!
//! `G(y) = F(y) + side w Lambda(y) = T`, `w = +-u`,
//!
//! where `T` falls by `2 pi u` from one turn of the loxodrome to the next one. `G` rises for all `y` with
//! `c_0 sin(y) + side w s_0 > 0`, and it has exactly one solution there if `T > 0`. If `T` is below 0 by
//! more than `0.52 u^2 / c_0`, there is no solution. Section 6.3.11 in `docs/derivation.md` contains the
//! proofs of what follows, and `paper/margin_bound.py` proves the bounds of the rounding errors.

use core::f32::consts::{FRAC_PI_2, TAU};

use super::ahead::{Ahead, quarters};
use super::guess::Rough;
use crate::simd::math32::{angle, angle_up, ln, ln_ratio, sincos, sinh_exp};
use crate::simd::single::SimdF32;

/// Smallest `sin(alpha_0)` that enters the formulas. Smaller ones change longitudes by less than
/// `1e-6`.
pub(super) const SMALLEST: f64 = 1e-9;
/// Error of the lengths, for each unit of the sum of both and one polar radius.
const COST_ERROR: f32 = 2e-5;
/// Errors of `G - T`, for each unit of `u` and of `F` on the sphere.
const TURN_ERROR: f32 = 1e-5;
const FALL_ERROR: f32 = 4.5e-6;
/// Largest arc from the vertex, for each unit of `s_0`, with simpler formulas for a first value.
const NEAR: f32 = 0.3;
/// Parts of a turn: a margin of rounding errors, and a little more than what `T` can be below 0, for each
/// unit of `u / c_0`.
const CLOSE: [f32; 2] = [1e-4, 0.085];
/// More than the longitude (rad) that the loxodrome covers up to its first crossing on one side of its
/// parallel on one half of the geodesic, which is at most `3 pi`.
const COVERED: f32 = 20.0;
/// The part of `cos(alpha_0)` that counts as isometric latitude of the vertex, which is larger.
const NORTH: f32 = 0.9;
/// Margin of the comparisons of lengths (polar radii).
const LENGTH: f32 = 1e-4;
/// More than the largest step of the evaluation in double precision (rad).
const REPEATED: f32 = 0.06;
/// The arc by which the first crossing moves from one northern vertex to the next one is at most
/// `STRAY cos(beta)^2` times [`Rough::iso`]`[0]`.
pub(super) const STRAY: f64 = 1.06 * core::f64::consts::TAU;

/// A geodesic and a loxodrome.
pub(super) struct Pair<F> {
    /// Start of the geodesic: sine of the latitude, and its cosine times that of the azimuth.
    pub(super) s_1: F,
    pub(super) g_1: F,
    /// Sine of the azimuth at the equator.
    pub(super) s_0: F,
    /// Start of the loxodrome: sine and cosine of the latitude, and longitude from the geodesic's start.
    pub(super) s_r: F,
    pub(super) c_r: F,
    pub(super) lon_r: F,
    /// `c_r^2 - s_0^2`, which is positive if the geodesic reaches the parallel of the loxodrome's start.
    pub(super) level: F,
    /// `w`, and the isometric latitude of `V` from the loxodrome's start.
    pub(super) cot: F,
    pub(super) climb: F,
}

/// A place at some arc from the vertex.
#[derive(Copy, Clone)]
pub(super) struct Place<F> {
    /// The arc with its sine and cosine, the square of the cosine of the latitude, and the longitude from
    /// the vertex.
    pub(super) arc: F,
    pub(super) sin: F,
    pub(super) cos: F,
    pub(super) cos_sq: F,
    pub(super) lon: F,
}

/// A geodesic seen from its northern vertex.
pub(super) struct Vertex<F> {
    /// Sine and cosine of the latitude of the vertex, `k = tan(alpha_0 / 2)^2`, and `1 - k^2`.
    pub(super) c0: F,
    pub(super) s0: F,
    pub(super) k: F,
    pub(super) open: F,
    /// Longitude on the auxiliary sphere minus longitude, per radian of the arc.
    pub(super) excess: F,
    /// Powers of `sin(beta)^2` in the ellipsoidal part of the isometric latitude.
    iso: [F; 2],
}

impl<F: SimdF32> Vertex<F> {
    #[inline(always)]
    pub(super) fn new([s0, c0]: [F; 2], c0_sq: F, rough: &Rough) -> Self {
        let one = F::splat(1.0);
        let more = one + c0;
        let t = s0 / more;
        let k = t * t;
        let slow = c0_sq.fnmadd(F::splat(rough.twist), F::splat(rough.iso[0]));
        Self {
            c0,
            s0,
            k,
            open: (c0 + c0) / more * (one + k),
            excess: s0 * slow,
            iso: [F::splat(rough.iso[0]), F::splat(rough.iso[1])],
        }
    }

    /// The place at an arc with the given sine and cosine.
    #[inline(always)]
    pub(super) fn at(&self, sin: F, cos: F, arc: F) -> Place<F> {
        let along = self.c0 * sin;
        Place {
            arc,
            sin,
            cos,
            cos_sq: self.s0.fma(self.s0, along * along),
            lon: self.excess.fnmadd(arc, angle_up(sin, self.s0 * cos)),
        }
    }

    /// The square of `tan(y / 2)` for the place whose isometric latitude on the sphere is `fall` below
    /// that of the vertex.
    #[inline(always)]
    pub(super) fn square(&self, fall: F) -> F {
        // e^(2 fall) - 1
        let (sinh, up) = sinh_exp(fall);
        let growth = F::splat(2.0) * up * sinh;
        self.k * growth / (self.k * self.k).fnmadd(growth, self.open)
    }

    /// The place at the arc `y` whose `tan(y / 2)` has the given square.
    #[inline(always)]
    pub(super) fn place(&self, square: F) -> Place<F> {
        let (one, two) = (F::splat(1.0), F::splat(2.0));
        let tangent = square.sqrt();
        let inverse = one / (one + square);
        self.at(
            two * tangent * inverse,
            (one - square) * inverse,
            two * angle(tangent, one),
        )
    }

    /// What the ellipsoid takes from the isometric latitude on the sphere from this place to the vertex.
    #[inline(always)]
    pub(super) fn rest(&self, at: &Place<F>) -> F {
        let sin_beta = self.c0 * at.cos;
        // c0 - sin(beta), also next to the vertex
        let way = self.c0 * (at.sin * at.sin) / (F::splat(1.0) + at.cos);
        let sum = sin_beta.fma(self.c0 + sin_beta, self.c0 * self.c0);
        way * self.iso[1].fnmadd(sum, self.iso[0])
    }

    /// An approximate arc with `F + bend Lambda = target` next to the vertex. There `F = steepness y^2`
    /// and `Lambda = y / s0`.
    #[inline(always)]
    fn first(&self, bend: F, target: F) -> F {
        let (zero, two) = (F::splat(0.0), F::splat(2.0));
        let per_s0 = F::splat(1.0) / self.s0;
        let steepness = F::splat(0.5) * self.c0 * per_s0 * per_s0;
        let b = bend * per_s0;
        let four = F::splat(4.0) * steepness * target;
        let sum = b.fma(b, four).max(zero).sqrt() + b.abs();
        // The quotient without cancellation
        F::select(b.cmp_ge(zero), two * target / sum, sum / (two * steepness))
    }

    /// An approximate value of `F` on the sphere for the place with `F + bend Lambda = target`. Next to
    /// the vertex it follows from [`Self::first`], and elsewhere from a point with almost the same
    /// longitude, at which `F` on the sphere is `scale` times the one on the ellipsoid.
    #[inline(always)]
    fn start(&self, bend: F, target: F, lon: F, scale: F) -> F {
        let y = self.first(bend, target);
        let near = y.cmp_lt(F::splat(NEAR) * self.s0);
        let lon = F::select(near, y / self.s0, lon);
        let close = self.iso[0].fma(self.s0 * self.s0, F::splat(1.0));
        let start = bend.fnmadd(lon, target) * F::select(near, close, scale);
        start.max(F::splat(0.0))
    }

    /// The place with `F + bend Lambda = target` from an approximate value of `F` on the sphere.
    #[inline(always)]
    fn solve(&self, fall: F, bend: F, target: F) -> Place<F> {
        let one = F::splat(1.0);
        let near = self.place(self.square(fall));
        let miss = bend.fma(near.lon, fall - self.rest(&near) - target);
        // Derivatives of `F` on the sphere and of the whole sum with respect to the arc, both times
        // cos(beta)^2
        let climb = self.c0 * near.sin;
        let lon = self.excess.fnmadd(near.cos_sq, self.s0);
        let sum = climb.fma(self.iso[0].fnmadd(near.cos_sq, one), bend * lon);
        let fall = fall - miss * climb / sum;
        self.place(self.square(fall.max(F::splat(0.0))))
    }
}

/// Isometric latitude on the sphere from a parallel up to the vertex of a geodesic. `level` is
/// `c_r^2 - s_0^2`.
#[inline(always)]
fn isometric_below<F: SimdF32>([s_0, c_0]: [F; 2], [s_r, c_r]: [F; 2], level: F) -> F {
    let (half, one) = (F::splat(0.5), F::splat(1.0));
    // Its hyperbolic tangent is accurate if it is small, also next to a pole
    let polar = (s_0 * s_r).fma(s_0 * s_r, c_r * c_r);
    let tanh = level * c_0.fma(s_r, one) / ((c_0 + s_r) * polar);
    let quotient = (one + c_0) * c_r / ((one + s_r) * s_0);
    let small = tanh.cmp_lt(F::splat(0.3));
    F::select(small, half * ln_ratio(tanh.min(half)), ln(quotient))
}

/// A crossing for the evaluation in double precision, and what makes it the closest one.
pub(super) struct Found<F: SimdF32> {
    /// `1` behind the vertex and `-1` before it, and the arc from the geodesic's start.
    pub(super) side: F,
    pub(super) arc: F,
    /// `T`, and the longitude of the crossing from the loxodrome's start, or from the vertex.
    pub(super) target: F,
    pub(super) turn: F,
    /// The crossing is the closest one if this mask is true and if a length is at most `most` (polar
    /// radii): the sum of both lengths, or the number of [`Frame::below_vertex`].
    pub(super) sure: F::Mask,
    pub(super) most: F,
}

/// The numbers of a pair that all its crossings have in common.
pub(super) struct Frame<F> {
    pub(super) vertex: Vertex<F>,
    /// `w` and `u`, and the isometric latitude of the vertex from the loxodrome's start.
    cot: F,
    u: F,
    climb: F,
    /// Arc from the geodesic's start to the vertex, and longitude of the vertex from the loxodrome's
    /// start.
    pub(super) to_vertex: F,
    pub(super) lon_v: F,
    /// The length up to the arc `x` from the start, if the arc from the vertex is `y`:
    /// `length x + wave sin(y) cos(y) + start_wave`.
    pub(super) length: F,
    pub(super) wave: F,
    pub(super) start_wave: F,
    /// Length of a revolution, and what its longitude lacks to a whole turn.
    pub(super) revolution: F,
    pub(super) shift: F,
    /// The equatorial radius.
    radius: F,
    /// Part of a turn next to 0 and 1 for which it is not certain which sheet comes first.
    close: F,
}

/// The parallel of the loxodrome's start.
struct Level<F> {
    /// The place where the geodesic meets it behind the vertex.
    at: Place<F>,
    /// `F` on the sphere there divided by its value on the ellipsoid.
    scale: F,
    /// The mean radius of the parallels up to an isometric latitude `way` above it is
    /// `c_r - way (narrower - way curve)`.
    c_r: F,
    narrower: F,
    curve: F,
}

/// A crossing on one of the first sheets.
#[derive(Copy, Clone)]
struct Candidate<F> {
    /// Sum of both lengths, infinite if there is no such crossing, and the smallest value that it can
    /// have.
    cost: F,
    least: F,
    /// Side of the vertex, whole revolutions that are taken off, longitudes of the loxodrome and of the
    /// geodesic from the vertex, `T`, and an approximate value of `F` on the sphere.
    side: F,
    whole: F,
    turn: F,
    lon: F,
    target: F,
    start: F,
}

impl<F: SimdF32> Frame<F> {
    #[inline(always)]
    pub(super) fn new(pair: &Pair<F>, rough: &Rough) -> Self {
        let one = F::splat(1.0);
        let tau = F::splat(TAU);
        let Pair { s_1, g_1, .. } = *pair;
        let s0 = pair.s_0.max(F::splat(SMALLEST as f32));
        let c0_sq = g_1.fma(g_1, s_1 * s_1);
        let c0 = c0_sq.sqrt();
        let vertex = Vertex::new([s0, c0], c0_sq, rough);
        let kk = F::splat(rough.ep2) * c0_sq;
        let length = kk.fma(kk.fma(F::splat(-3.0 / 64.0), F::splat(0.25)), one);
        let wave = kk * kk.fma(F::splat(-1.0 / 16.0), F::splat(0.25));
        let to_vertex = angle_up(g_1.abs(), s_1).copysign(g_1);
        let lon = angle_up(g_1.abs(), s0 * s_1).copysign(g_1);
        let u = pair.cot.abs();
        Self {
            cot: pair.cot,
            u,
            climb: pair.climb,
            to_vertex,
            lon_v: vertex.excess.fnmadd(to_vertex, lon) - pair.lon_r,
            length,
            wave,
            start_wave: wave * (g_1 * s_1 / c0_sq),
            revolution: tau * length,
            shift: tau * vertex.excess,
            radius: one / F::splat(rough.f1),
            close: F::splat(CLOSE[1]).fma(u / c0, F::splat(CLOSE[0])),
            vertex,
        }
    }

    /// Arc and length from the start of the geodesic up to a place on one side of the vertex, without
    /// `whole` revolutions.
    #[inline(always)]
    pub(super) fn way(&self, side: F, place: &Place<F>, whole: F) -> [F; 2] {
        let arc = whole.fnmadd(F::splat(TAU), side.fma(place.arc, self.to_vertex));
        let wave = (self.wave * side).fma(place.sin * place.cos, self.start_wave);
        [arc, self.length.fma(arc, wave)]
    }

    #[inline(always)]
    fn level(&self, pair: &Pair<F>) -> Level<F> {
        let (zero, half, one) = (F::splat(0.0), F::splat(0.5), F::splat(1.0));
        let Pair {
            s_r, c_r, level, ..
        } = *pair;
        let Vertex { s0, c0, iso, .. } = self.vertex;
        let sin = level.max(zero).sqrt() / c0;
        let cos = (s_r / c0).min(one);
        let square = c_r * c_r;
        let sixth = F::splat(1.0 / 6.0);
        Level {
            at: self.vertex.at(sin, cos, angle(sin, cos)),
            scale: isometric_below([s0, c0], [s_r, c_r], level) / self.climb,
            c_r,
            narrower: half * s_r * iso[0].fma(square * c_r, c_r),
            curve: c_r * square.fnmadd(F::splat(1.0 / 3.0), sixth),
        }
    }

    /// The closest crossing if the geodesic meets the parallel of the loxodrome's start.
    ///
    /// It does so before and behind the vertex. On each of the two halves of the geodesic only the first
    /// crossings above and below this parallel count, which leaves four candidates. Those on other
    /// revolutions are farther away than a bound that follows from the candidates.
    #[inline(always)]
    pub(super) fn near_parallel(&self, pair: &Pair<F>) -> Found<F> {
        let (zero, one) = (F::splat(0.0), F::splat(1.0));
        let (tau, per_tau) = (F::splat(TAU), F::splat(1.0 / TAU));
        let infinity = F::splat(f32::INFINITY);
        let Self {
            vertex,
            cot,
            u,
            climb,
            shift,
            revolution,
            radius,
            ..
        } = self;
        let (cot, u, climb, shift) = (*cot, *u, *climb, *shift);
        let level = self.level(pair);
        // Change of `T` from one revolution to the next, and margin of `T` next to 0
        let drift = u * shift;
        let edge = self.close.fma(tau * u, F::splat(1e-6).fma(climb, drift));

        let none = Candidate {
            cost: infinity,
            least: infinity,
            side: one,
            whole: zero,
            turn: zero,
            lon: zero,
            target: zero,
            start: zero,
        };
        let (mut best, mut next) = (none, infinity);
        let mut i = 0;
        while i < 4 {
            let side = if i % 2 == 0 { one } else { -one };
            let whole = (side.fma(level.at.arc, self.to_vertex) * per_tau).round();
            let turn = side.fma(level.at.lon, self.lon_v) + whole * shift;
            let turn = (turn * per_tau).floor().fnmadd(tau, turn);
            let turn = if i < 2 { turn } else { turn - tau };
            let bend = side * cot;
            let target = bend.fma(level.at.lon, cot.fnmadd(turn, climb));
            let start = vertex.start(bend, target, level.at.lon, level.scale);
            let place = vertex.place(vertex.square(start));
            let turn = side.fma(place.lon - level.at.lon, turn);
            let [_, s_g] = self.way(side, &place, whole);
            let s_g = s_g.abs();
            let s_r = *radius * level.mean(cot * turn) * turn.abs();
            let cost = s_g + s_r;

            // The equation of the place is satisfied up to `miss`. Its rate tells how far the place is
            // off, and how much farther it moves when `T` changes by `drift`
            let miss = bend.fma(place.lon, start - vertex.rest(&place) - target);
            let noise = F::splat(TURN_ERROR).fma(u, F::splat(FALL_ERROR) * start);
            let rate = bend.fma(vertex.s0, vertex.c0 * place.sin);
            let per_fall = F::splat(2.1) * place.cos_sq / rate.max(F::splat(1e-12));
            let off = (miss.abs() + noise) * per_fall;
            let stray = drift * per_fall;
            let steady = ((off + stray) * (F::splat(4.0) * vertex.c0)).cmp_le(rate);
            // An error of the arc changes the way of the loxodrome by at most as much
            let both = F::splat(2.05);
            let error = both.fma(off, F::splat(COST_ERROR) * (cost + one));
            // The same sheet one revolution farther
            let farther = (*revolution - s_g) + (s_r - shift * *radius).max(zero);
            let farther = both.fnmadd(stray, farther) - error;

            // The sheet may lie beyond the vertex, and next to it nothing is certain
            let missing = target.cmp_lt(-edge);
            let there = F::and(target.cmp_gt(edge), steady);
            let open = F::select(missing, infinity, -infinity);
            let found = Candidate {
                cost: F::select(there, cost, infinity),
                least: F::select(there, cost - error, open),
                side,
                whole,
                turn,
                lon: place.lon,
                target,
                start,
            };
            let better = found.cost.cmp_lt(best.cost);
            next = next.min(F::select(there, farther, open));
            next = next.min(F::select(better, best.least, found.least));
            best = found.or(&best, better);
            i += 1;
        }

        let place = vertex.solve(best.start, best.side * cot, best.target);
        let [arc, _] = self.way(best.side, &place, best.whole);
        let clear = (climb - u * level.at.lon).cmp_gt(edge);
        // The first sheets below the parallel are reached before the southern vertex
        let wide = F::splat(NORTH).fma(vertex.c0, pair.s_r);
        let sure = (F::splat(COVERED) * u).cmp_lt(wide);
        Found {
            side: best.side,
            arc,
            target: best.target,
            turn: best.side.fma(place.lon - best.lon, best.turn),
            sure: F::and(sure, clear),
            most: next.min(*revolution - F::splat(LENGTH)),
        }
    }

    /// Longitude (rad, from 0 to a whole turn) that the loxodrome covers up to the vertex, without whole
    /// turns, if it starts farther north.
    #[inline(always)]
    pub(super) fn turn_to_vertex(&self) -> F {
        let turn = -self.lon_v.flip(self.cot.sign());
        (turn * F::splat(1.0 / TAU))
            .floor()
            .fnmadd(F::splat(TAU), turn)
    }

    /// The closest crossing if the geodesic does not reach the parallel of the loxodrome's start. `over`
    /// is the isometric latitude by which the loxodrome passes below the vertex when it meets its
    /// longitude for the first time below it.
    ///
    /// The first crossing next to the vertex is closer than all that the loxodrome reaches later. Those
    /// that it reaches earlier lie next to other northern vertices. They are farther away if twice the
    /// length of the geodesic up to the first one, plus [`STRAY`] times the squared cosine of its
    /// latitude, is at most `most`.
    #[inline(always)]
    pub(super) fn below_vertex(&self, over: F) -> Found<F> {
        let (zero, one, two) = (F::splat(0.0), F::splat(1.0), F::splat(2.0));
        let Self {
            vertex,
            cot,
            u,
            shift,
            revolution,
            radius,
            ..
        } = self;
        let (u, radius, revolution) = (*u, *radius, *revolution);
        let side = one.copysign(*cot);
        let place = vertex.solve(vertex.start(u, over, zero, one), u, over);
        let [arc, _] = self.way(side, &place, zero);

        // Other vertices are met on the same turn
        let covered = over / u;
        let part = covered * F::splat(1.0 / TAU);
        let margin = self.close + vertex.excess;
        let sure = F::and(part.cmp_gt(margin), part.cmp_lt(one - margin));
        let first = radius.fnmadd(*shift, revolution);
        let beyond = two.fma(place.arc + F::splat(REPEATED), covered);
        let second = radius.fnmadd(beyond, revolution + revolution);
        Found {
            side,
            arc,
            target: over,
            turn: side * place.lon,
            // The crossing lies north of the equator
            sure: F::and(
                sure,
                F::splat(1.6)
                    .fma(u, over)
                    .cmp_lt(F::splat(NORTH) * vertex.c0),
            ),
            most: first.min(second) - F::splat(LENGTH),
        }
    }
}

impl<F: SimdF32> Level<F> {
    /// The mean radius of the parallels up to an isometric latitude `way` above this one.
    #[inline(always)]
    fn mean(&self, way: F) -> F {
        way.fnmadd(way.fnmadd(self.curve, self.narrower), self.c_r)
    }
}

impl<F: SimdF32> Candidate<F> {
    /// This one where `mask` is true, and otherwise the other one.
    #[inline(always)]
    fn or(&self, other: &Self, mask: F::Mask) -> Self {
        Self {
            cost: F::select(mask, self.cost, other.cost),
            least: F::select(mask, self.least, other.least),
            side: F::select(mask, self.side, other.side),
            whole: F::select(mask, self.whole, other.whole),
            turn: F::select(mask, self.turn, other.turn),
            lon: F::select(mask, self.lon, other.lon),
            target: F::select(mask, self.target, other.target),
            start: F::select(mask, self.start, other.start),
        }
    }
}

/// Largest rounding error (rad) of an arc up to the parallel.
const ARC_ERROR: f32 = 1e-5;
/// Smallest arc (rad) from the vertex to the parallel. Closer to it single precision confuses the
/// crossings on both sides.
const CONTACT: f32 = 1e-4;

/// A geodesic and a parallel in single precision.
pub(super) struct Next<F> {
    /// Sine of the latitude of the geodesic's start, its cosine times that of the azimuth, and
    /// `|sin(alpha_0)|`.
    pub(super) s_1: F,
    pub(super) g_1: F,
    pub(super) s_0: F,
    /// Sine and cosine of the latitude of the parallel.
    pub(super) s_r: F,
    pub(super) c_r: F,
    /// `c_r^2 - s_0^2`, which is positive if the geodesic reaches the parallel.
    pub(super) above: F,
}

/// Finds the first place on the parallel ahead of the place whose length, divided by the mean length of
/// a radian of the arc, is `reach` plus `rounds` whole revolutions.
#[inline(always)]
pub(super) fn next_on_parallel<F: SimdF32>(
    l: &Next<F>,
    reach: F,
    rounds: F,
    rough: &Rough,
) -> Ahead<F> {
    let (zero, one, two) = (F::splat(0.0), F::splat(1.0), F::splat(2.0));
    let quarter = F::splat(FRAC_PI_2);
    // The parallel is north of the equator
    let north = l.s_r.sign();
    let (s_1, g_1, s_r) = (l.s_1.flip(north), l.g_1.flip(north), l.s_r.abs());
    let c0_sq = g_1.fma(g_1, s_1 * s_1);
    let c0 = c0_sq.sqrt();
    let x_1 = angle_up(s_1.abs(), g_1).copysign(s_1);

    // The arc of the given place from the node, as for other loxodromes
    let k = F::splat(rough.ep2) * c0_sq;
    let length = k.fma(k.fma(F::splat(-3.0 / 64.0), F::splat(0.25)), one);
    let bend = k * k.fma(F::splat(-1.0 / 16.0), F::splat(0.25)) / length;
    let y = (bend * (g_1 * s_1 / c0_sq)).fnmadd(one, x_1) + reach;
    let (sin, cos) = sincos(y);
    let double = (two * sin).fnmadd(sin, one);
    let x = (bend * (sin * cos) * bend.fma(double, one)) + y;

    // Arcs up to the places on both sides of the northern vertex. Next to the given place the following
    // one counts
    let chi = angle(l.above.max(zero).sqrt(), s_r);
    let error = F::splat(ARC_ERROR);
    let rising = up_to(quarter - chi, x, error);
    let falling = up_to(quarter + chi, x, error);
    let first = rising.way.cmp_le(falling.way);
    let to = F::select(first, quarter - chi, quarter + chi);
    let more = F::select(first, rising.rounds, falling.rounds);
    let near = F::or(rising.near, falling.near);
    let both = F::and(rising.near, falling.near);

    // The isometric latitude rises up to the northern vertex and falls behind it
    let s_0 = l.s_0.max(F::splat(SMALLEST as f32));
    let gap = isometric_below([s_0, c0], [s_r, l.c_r], l.above);
    Ahead {
        place: quarters(to - x_1, rounds + more),
        gap: F::select(first, gap, -gap),
        sure: F::and(chi.cmp_ge(F::splat(CONTACT)), F::not(both)),
        from: quarters(x - x_1, rounds),
        near,
        from_gap: F::select(rising.near, gap, -gap),
        slope: zero,
    }
}

/// The way from a place to the next one of the places `to + 2 pi k`.
struct Way<F: SimdF32> {
    way: F,
    /// The number `k`.
    rounds: F,
    /// Whether one of these places lies next to the given one, up to an error. Then `way` leads to the
    /// following one.
    near: F::Mask,
}

#[inline(always)]
fn up_to<F: SimdF32>(to: F, from: F, error: F) -> Way<F> {
    let tau = F::splat(TAU);
    let rounds = ((from + error - to) * F::splat(1.0 / TAU)).ceil();
    let way = rounds.fma(tau, to - from);
    Way {
        way,
        rounds,
        near: way.cmp_ge(tau - (error + error)),
    }
}
