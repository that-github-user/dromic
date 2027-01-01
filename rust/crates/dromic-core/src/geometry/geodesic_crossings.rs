//! All crossings of two geodesics of WGS84 within given lengths, without a search.
//!
//! A geodesic passes through the northern and the southern hemisphere in turn. Its pass with the number
//! `p` runs from the arc `p pi` to the arc `(p + 1) pi`, counted from a crossing of the equator to the
//! north. Two facts make the enumeration simple (`docs/derivation.md`, Section 6.2.1).
//!
//! **Which passes cross.** Two passes through the same hemisphere cross if their ends on the equator
//! interlace, and then once. Otherwise they do not cross. With both geodesics directed to the east, let
//! `P_1 >= P_2` be the longitudes that belong to a pass, and let `x` be the longitude between the
//! starts of both passes, `0 <= x < 2 pi`. Then the passes cross
//!
//! - in the first half of the pass of the steeper geodesic 1 for `x >= 2 pi - P_2`,
//! - in its second half for `P_1 - P_2 <= x < P_1`.
//!
//! Longitudes are integers here, with `2^64` for a revolution, so that sums have no rounding errors. The
//! intervals of all passes fit together without gaps, as long as `P_1 >= P_2` ([`Passes::new`] takes care
//! of it for almost equal numbers). If rounding errors move a crossing across the equator, one pair of
//! passes loses it, and the next one receives it. Therefore they can neither lose a crossing nor find it
//! twice ([`Grid::numbers`] visits all passes that can receive one).
//!
//! **Where they cross.** Counted from the starts of both passes, the longitudes on the ellipsoid and on the
//! auxiliary sphere differ by at most `pi f kappa`, where `kappa` measures the angle at the crossing.
//! Therefore two samples are sufficient, however small the angle is ([`Lines::crossing`]).
//!
//! The nearest crossing is one of these, too. The ways between two different crossings on both geodesics
//! are together at least as long as a pass of each geodesic. Therefore a crossing is the nearest one if
//! `|s1| + |s2|` is less than half of that, which is at least `pi b`, whatever way it was found
//! ([`Passes::nearest`]).

#[cfg(any(feature = "std", feature = "alloc"))]
use alloc::{vec, vec::Vec};
use core::f64::consts::PI;

use crate::geodesic::inverse_samples::first;
use crate::geometry::geodesic_lines::{
    Line, Lines, MANY_TURNS, Node, PARALLEL, Separation, TOLERANCE, on_both, splats,
};
use crate::math::{f_rint, rem360_ieee};
use crate::simd::math::{atan2_rad_simd, sincos_rad_simd};
use crate::simd::{SimdF64, SimdKernel, dispatch, dispatch_single};

/// Largest number of lanes of a vector.
const WIDEST: usize = 8;
/// Half a revolution as an integer.
const HALF: u64 = 1 << 63;
/// Longer ways in meters are not valid. They have rounding errors of more than 0.1 mm.
const LONGEST_WAY: f64 = 1e12;
/// A segment that starts at most this many meters behind the start of a pass also touches the pass before. It
/// ends in the same pass if it is shorter than a pass by twice this length.
const MARGIN: f64 = 5e-4;

/// An angle of up to half a revolution as an integer modulo `2^64`.
#[inline]
fn parts(angle: f64) -> u64 {
    (angle * (HALF as f64 / PI)) as i64 as u64
}

/// Whether two passes through the same hemisphere cross, in parts of a revolution. `x` is the longitude where
/// the flatter pass starts, as seen from the start of the steeper one. The result is `Some(true)` for a crossing
/// in the first half of the steeper pass, and `Some(false)` for one in its second half.
///
/// This is `rule` in `paper/lean/Crossings/Program.lean`, which proves it for all integers.
#[inline(always)]
fn crosses(x: u64, steep: u64, flat: u64) -> Option<bool> {
    if x.overflowing_add(flat).1 {
        Some(true)
    } else if x.wrapping_sub(steep.wrapping_sub(flat)) < flat {
        Some(false)
    } else {
        None
    }
}

/// `(-1)^h`.
#[inline(always)]
fn parity<S: SimdF64>(h: S) -> S {
    let half = h.mul(S::splat(0.5));
    let odd = half.cmp_ne(half.round_ties_even());
    S::select(odd, S::splat(-1.0), S::splat(1.0))
}

/// Two geodesics as seen from their crossings of the equator.
#[derive(Copy, Clone)]
pub(super) struct Passes<S> {
    /// Both geodesics from a crossing of the equator to the northeast
    lines: [Line<S>; 2],
    /// Sine of the angle between them there
    angle: S,
    /// `1` for a geodesic to the east, `-1` for one to the west
    way: [S; 2],
    /// `1` if the first geodesic is steeper, `-1` if the second one is
    steep: S,
    /// Sine and cosine of the longitude of the second geodesic at its crossing 0 of the equator as seen from
    /// that of the first one, plus half a revolution if only one of them runs to the west
    apart: [S; 2],
    /// Longitude that a pass loses on the ellipsoid, and its length. The flatter geodesic loses at least as
    /// much as the steeper one
    lost: [S; 2],
    length: [S; 2],
    /// Lengths from the crossings 0 of the equator to the given points
    start: [S; 2],
    /// Longitude of the first given point in degrees, sine and cosine of its longitude on the sphere as
    /// seen from the crossing 0 of the equator, and `Gamma` between both
    point: [S; 4],
}

/// Two passes through the same hemisphere: the numbers of the crossings of the equator where they start
/// to the east, `1` in the north and `-1` in the south, and `1` if they cross in the first half of the
/// steeper pass and `-1` if they cross in the second half.
type Pair<S> = [S; 4];

impl<S: SimdF64> Passes<S> {
    /// `lon` is the longitude of the first given point in degrees.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn new(lines: &Lines<S>, lon: S) -> Self {
        let (zero, one) = (S::splat(0.0), S::splat(1.0));
        let (from, to) = (Node::new(&lines.a), Node::new(&lines.b));

        // Difference of the longitudes of the nodes, first on the sphere and without angles
        let cosine = one.sub(lines.versine);
        let cos = from.cos.fma(to.cos, from.sin.mul(to.sin));
        let sin = from.sin.fmsub(to.cos, from.cos.mul(to.sin));
        let (sin, cos) = (
            lines.sin.fma(cos, cosine.mul(sin)),
            cosine.fmsub(cos, lines.sin.mul(sin)),
        );
        let (s, c) = sincos_rad_simd(to.gamma.sub(from.gamma));
        let (sin, cos) = (sin.fma(c, cos.mul(s)), cos.fmsub(c, sin.mul(s)));

        let lost = [from.lost(), to.lost()];
        let way = [
            S::select(lost[0].cmp_lt(zero), one.neg(), one),
            S::select(lost[1].cmp_lt(zero), one.neg(), one),
        ];
        let sign = way[0].mul(way[1]);
        let (a, b) = (from.line.eastward(), to.line.eastward());
        // Its sign is right also for two geodesics close to the equator, which lose the same longitude
        let angle = a.sa.fmsub(b.ca, a.ca.mul(b.sa));
        let steep = S::select(angle.cmp_gt(zero), one.neg(), one);
        // The flatter geodesic loses more, and rounding errors must not change this order. Otherwise the
        // passes of two geodesics close to the equator would not fit together
        let first = steep.cmp_gt(zero);
        let most = lost[0].abs().max(lost[1].abs());
        let lost = [
            S::select(first, lost[0], most.copysign(lost[0])),
            S::select(first, most.copysign(lost[1]), lost[1]),
        ];
        Self {
            angle,
            lines: [a, b],
            way,
            steep,
            apart: [sign.mul(sin), sign.mul(cos)],
            lost,
            length: [from.pass(), to.pass()],
            start: [from.length, to.length],
            point: [lon, from.sin, from.cos, from.gamma],
        }
    }

    /// The same pair in all lanes.
    #[inline(always)]
    fn splat(x: &Passes<f64>) -> Self {
        Self {
            lines: [Line::splat(&x.lines[0]), Line::splat(&x.lines[1])],
            angle: S::splat(x.angle),
            way: splats(&x.way),
            steep: S::splat(x.steep),
            apart: splats(&x.apart),
            lost: splats(&x.lost),
            length: splats(&x.length),
            start: splats(&x.start),
            point: splats(&x.point),
        }
    }

    /// The first lane.
    #[inline(always)]
    fn first(&self) -> Passes<f64> {
        Passes {
            lines: [self.lines[0].first(), self.lines[1].first()],
            angle: first(self.angle),
            way: self.way.map(first),
            steep: first(self.steep),
            apart: self.apart.map(first),
            lost: self.lost.map(first),
            length: self.length.map(first),
            start: self.start.map(first),
            point: self.point.map(first),
        }
    }

    /// Longitude of the start of the second pass as seen from the start of the first one.
    #[inline(always)]
    fn between(&self, i: S, j: S) -> Separation<S> {
        let (zero, one) = (S::splat(0.0), S::splat(1.0));
        let (s, c) = sincos_rad_simd(i.fmsub(self.lost[0], j.mul(self.lost[1])));
        let [sin, cos] = self.apart;
        let (sin, cos) = (sin.fma(c, cos.mul(s)), cos.fmsub(c, sin.mul(s)));
        let small = sin.mul(sin).div(one.add(cos.abs()));
        Separation {
            near: zero,
            sin,
            versine: S::select(cos.cmp_gt(zero), small, one.sub(cos)),
        }
    }

    /// The sign of the crossing in the hemisphere of the passes, from [`Lines::values`]. The arc on the
    /// steeper geodesic lies within a quarter of a revolution from 45 or 135 degrees.
    #[inline(always)]
    fn sign(&self, [n1, d1, n2, d2]: [S; 4], rise: S) -> S {
        let first = self.steep.cmp_gt(S::splat(0.0));
        let (n, d) = (S::select(first, n1, n2), S::select(first, d1, d2));
        S::splat(1.0).copysign(rise.fma(d, n))
    }

    /// Latitude, longitude, and both lengths of the crossing of two passes, and the sine of the angle
    /// there. The sine is 0 if both geodesics are the same.
    #[inline(always)]
    fn crossing(&self, [i, j, side, rise]: Pair<S>) -> [S; 5] {
        let zero = S::splat(0.0);
        let between = self.between(i, j);
        let lines = Lines::new(self.lines[0], self.lines[1], self.angle, &between);
        let sign = self.sign(lines.values(between.sin, between.versine), rise);
        let mut hit = lines.crossing::<true>(sign);
        // Two samples are always sufficient here, unless both geodesics are the same up to rounding errors
        let sine = S::select(hit.regular, hit.sine, zero);

        // Back to the given points
        let [lon, sin, cos, gamma] = self.point;
        let (x, y, e) = (hit.x, hit.y, side.mul(self.way[0]));
        hit.x = e.mul(x.fma(cos, y.mul(sin)));
        hit.y = e.mul(y.fmsub(cos, x.mul(sin)));
        hit.z = hit.z.mul(side);
        hit.gamma = hit.gamma.add(i.fmsub(self.lost[0], gamma));
        let (lat, lon) = hit.position(lon);
        let s1 = i.fma(self.length[0], self.way[0].fmsub(hit.s1, self.start[0]));
        let s2 = j.fma(self.length[1], self.way[1].fmsub(hit.s2, self.start[1]));
        [lat, lon, s1.add(zero), s2.add(zero), sine]
    }

    /// The numbers of the passes with the given points, the places there between 0 and 1, and whether both
    /// passes lie in the same hemisphere. A point up to `margin` meters behind the start of a pass counts for
    /// the pass before.
    #[inline(always)]
    fn given(&self, margin: f64) -> ([S; 2], [S; 2], S::Mask) {
        let (half, margin) = (S::splat(0.5), S::splat(margin));
        let u1 = self.start[0].sub(margin).div(self.length[0]);
        let u2 = self.start[1].sub(margin).div(self.length[1]);
        let p1 = u1.sub(half).round_ties_even();
        let p2 = u2.sub(half).round_ties_even();
        let same = parity(p1.add(p2)).cmp_gt(S::splat(0.0));
        ([p1, p2], [u1.sub(p1), u2.sub(p2)], same)
    }

    /// Two passes through the same hemisphere, and the longitude between their starts.
    #[inline(always)]
    fn pair(&self, [h1, h2]: [S; 2]) -> (Pair<S>, Separation<S>) {
        let (one, half) = (S::splat(1.0), S::splat(0.5));
        // A pass to the west starts at its other end
        let i = h1.add(self.way[0].fnmadd(half, half));
        let j = h2.add(self.way[1].fnmadd(half, half));
        let between = self.between(i, j);
        // The middle of the flatter pass lies in the west of the middle of the other one, or in the east.
        // Next to a crossing on the equator the starts of both passes do not decide it
        let more = half.mul(self.lost[1].abs().sub(self.lost[0].abs()));
        let east = one.sub(between.versine).fnmadd(more, between.sin);
        let rise = one.copysign(east.mul(self.steep).neg());
        ([i, j, parity(h1), rise], between)
    }

    /// The nearest crossing. The mask holds the lanes where it is certain.
    #[inline(always)]
    pub(super) fn nearest(&self) -> ([S; 4], S::Mask) {
        let (hit, good) = self.guess();
        if S::all_true(good) {
            return (hit, good);
        }
        let (mut best, certain) = self.nearest_of_neighbors();
        let mut k = 0;
        while k < 4 {
            best[k] = S::select(good, hit[k], best[k]);
            k += 1;
        }
        (best, S::mask_or(good, certain))
    }

    /// The nearest crossing if its lengths add up to less than half a pass of each geodesic. The mask holds
    /// the lanes that have one.
    ///
    /// The great circles show which of the neighboring passes have it. Errors of this choice do no harm,
    /// because every crossing with such lengths is the nearest one.
    #[inline(always)]
    fn guess(&self) -> ([S; 4], S::Mask) {
        let (zero, one) = (S::splat(0.0), S::splat(1.0));
        let ([p1, p2], [u1, u2], same) = self.given(0.0);
        let along = one.copysign(u1.add(u2).sub(one));
        let across = one.copysign(u1.sub(u2));

        let mut best = [zero; 4];
        let mut cost = S::splat(f64::INFINITY);
        // The same passes and their neighbors, or one pass and a neighbor of the other one
        for [d1, d2] in [
            [zero, S::select(same, zero, one)],
            [
                S::select(same, along, zero),
                S::select(same, along, one.neg()),
            ],
            [
                S::select(same, across, one),
                S::select(same, across.neg(), zero),
            ],
            [S::select(same, zero, one.neg()), zero],
        ] {
            let (pair, between) = self.pair([p1.add(d1), p2.add(d2)]);
            let [i, j, _, rise] = pair;
            let [a, b] = &self.lines;
            let turn = between.versine;
            let values = [
                b.ca.mul(between.sin),
                a.sa.mul(b.ca).fnmadd(turn, self.angle),
                a.ca.mul(between.sin),
                a.ca.mul(b.sa).fma(turn, self.angle),
            ];
            let sign = self.sign(values, rise);
            let [n1, d1, n2, d2] = values;
            let part = S::splat(1.0 / PI);
            let arc1 = atan2_rad_simd(sign.mul(n1), sign.mul(d1)).mul(part);
            let arc2 = atan2_rad_simd(sign.mul(n2), sign.mul(d2)).mul(part);
            let s1 = i
                .add(self.way[0].mul(arc1))
                .fmsub(self.length[0], self.start[0]);
            let s2 = j
                .add(self.way[1].mul(arc2))
                .fmsub(self.length[1], self.start[1]);
            let sum = s1.abs().add(s2.abs());
            let less = sum.cmp_lt(cost);
            cost = S::select(less, sum, cost);
            let mut k = 0;
            while k < 4 {
                best[k] = S::select(less, pair[k], best[k]);
                k += 1;
            }
        }
        let [lat, lon, s1, s2, sine] = self.crossing(best);
        // One millimeter is left for rounding errors
        let half = S::splat(0.5).fmsub(self.length[0].add(self.length[1]), S::splat(1e-3));
        let good = S::mask_and(
            s1.abs().add(s2.abs()).cmp_le(half),
            sine.cmp_gt(S::splat(PARALLEL)),
        );
        ([lat, lon, s1, s2], good)
    }

    /// The nearest crossing on the passes of the given points and on those before and behind them. The mask
    /// holds the lanes where all other passes are farther away.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn nearest_of_neighbors(&self) -> ([S; 4], S::Mask) {
        let (zero, one) = (S::splat(0.0), S::splat(1.0));
        let ([p1, p2], [u1, u2], same) = self.given(0.0);
        let before = one.neg();
        let mut best = [zero; 4];
        let mut cost = S::splat(f64::INFINITY);
        let mut good = zero.cmp_eq(zero);
        // Five pairs if both points lie in the same hemisphere, otherwise four and one of them again
        for [d1, d2] in [
            [zero, S::select(same, zero, one)],
            [S::select(same, one, zero), S::select(same, one, before)],
            [S::select(same, before, one), S::select(same, before, zero)],
            [S::select(same, one, before), S::select(same, before, zero)],
            [S::select(same, before, zero), one],
        ] {
            let pair = self.pair([p1.add(d1), p2.add(d2)]).0;
            let [lat, lon, s1, s2, sine] = self.crossing(pair);
            good = S::mask_and(good, sine.cmp_gt(S::splat(PARALLEL)));
            let sum = s1.abs().add(s2.abs());
            let less = sum.cmp_lt(cost);
            cost = S::select(less, sum, cost);
            let hit = [lat, lon, s1, s2];
            let mut k = 0;
            while k < 4 {
                best[k] = S::select(less, hit[k], best[k]);
                k += 1;
            }
        }
        // The shortest way that leaves these passes, less one millimeter for rounding errors
        let way = |u: S, length: S| u.min(one.sub(u)).fma(length, length);
        let reach = way(u1, self.length[0]).min(way(u2, self.length[1]));
        let near = cost.cmp_le(reach.sub(S::splat(1e-3)));
        (best, S::mask_and(good, near))
    }

    /// The crossing of two segments that start at the given points, or NaN. The mask holds the lanes where
    /// the result is certain. Both segments have to be shorter than a pass by at least one millimeter.
    ///
    /// Then each of them touches at most two passes, so only two pairs of passes through the same hemisphere
    /// are left. The ways between different crossings are longer than both segments, so at most one crossing
    /// lies on both. If a segment starts on the equator, its start belongs to the passes on both sides. This
    /// matters if the other geodesic is the equator, which rounding errors can move to either side.
    #[inline(always)]
    pub(super) fn on_segments(&self, lengths: [S; 2]) -> ([S; 4], S::Mask) {
        let ([p1, p2], _, same) = self.given(MARGIN);
        let (q1, q2) = (p1.add(S::splat(1.0)), p2.add(S::splat(1.0)));
        let mut found = [S::splat(f64::NAN); 4];
        let left = self.length[0]
            .sub(lengths[0])
            .min(self.length[1].sub(lengths[1]));
        let mut good = left.cmp_gt(S::splat(2.0 * MARGIN));
        for passes in [[S::select(same, p1, q1), p2], [S::select(same, q1, p1), q2]] {
            let [lat, lon, s1, s2, sine] = self.crossing(self.pair(passes).0);
            good = S::mask_and(good, sine.cmp_gt(S::splat(PARALLEL)));
            let (hit, inside) = on_both([lat, lon, s1, s2], lengths);
            let mut k = 0;
            while k < 4 {
                found[k] = S::select(inside, hit[k], found[k]);
                k += 1;
            }
        }
        (found, good)
    }
}

/// Takes the crossings.
pub(super) trait Receiver {
    /// Latitude, longitude, and both lengths.
    fn take(&mut self, hit: [f64; 4]);

    /// The geodesics are the same up to rounding errors.
    fn same(&mut self) {}

    /// The same crossing with smaller errors, if the receiver knows it.
    #[inline(always)]
    fn refined(&self, hit: [f64; 4]) -> [f64; 4] {
        hit
    }

    /// Whether crossings with a longer way than this one on the first geodesic are not needed any more.
    fn full(&self, _s1: f64) -> bool {
        false
    }
}

/// The wanted lengths: a range for each geodesic, and the largest sum of their absolute values.
#[derive(Copy, Clone)]
struct Limits {
    ranges: [[f64; 2]; 2],
    sum: f64,
}

impl Limits {
    /// Whether two lengths are wanted, with a tolerance.
    #[inline(always)]
    fn hold(&self, s1: f64, s2: f64) -> bool {
        let inside = |s: f64, [low, high]: [f64; 2]| s >= low - TOLERANCE && s <= high + TOLERANCE;
        inside(s1, self.ranges[0])
            && inside(s2, self.ranges[1])
            && s1.abs() + s2.abs() <= self.sum + TOLERANCE
    }
}

/// All pairs of passes of two geodesics.
pub(super) struct Grid {
    passes: Passes<f64>,
    /// Longitude of the second geodesic at its crossing 0 of the equator as seen from that of the first one,
    /// and the longitudes of a pass
    apart: u64,
    turn: [u64; 2],
}

impl Grid {
    /// `lon` is the longitude of the first given point in degrees.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn new<S: SimdF64>(lines: &Lines<S>, lon: f64) -> Self {
        let passes = Passes::new(lines, S::splat(lon));
        let [sin, cos] = passes.apart;
        let sign = passes.way[0].mul(passes.way[1]);
        let apart = first(atan2_rad_simd(sign.mul(sin), sign.mul(cos)));
        let passes = passes.first();
        Self {
            apart: parts(apart),
            turn: passes.lost.map(|x| HALF - parts(x.abs())),
            passes,
        }
    }

    /// How far rounding errors can move a crossing next to the equator, in meters. The errors of the
    /// longitudes are below `2e-15`, and below `1e-17` for each pass on the way. An angle `theta` between
    /// the geodesics enlarges them by up to `1 / sin(theta)`. One pass is always sufficient.
    #[inline]
    fn blur(&self, ranges: &[[f64; 2]; 2]) -> f64 {
        let size = ranges
            .as_flattened()
            .iter()
            .fold(0.0, |most: f64, s| most.max(s.abs()));
        let Passes { angle, length, .. } = &self.passes;
        ((4e-8 + 1e-17 * size) / angle.abs()).min(length[0].min(length[1]))
    }

    /// The passes that can have a crossing with a length in the range. Behind the ends of the range they
    /// include every pass whose crossing can lie in the range because of rounding errors.
    #[inline]
    fn numbers(&self, i: usize, [low, high]: [f64; 2], blur: f64) -> [i64; 2] {
        // The crossings are compared with the range later
        let Passes { start, length, .. } = &self.passes;
        let more = 1e-3 + blur;
        [low - more, high + more].map(|s| f_rint((start[i] + s) / length[i] - 0.5) as i64)
    }

    /// What the largest sum leaves of the range of the second length on a pass of the first geodesic.
    #[inline]
    fn left(&self, pass: i64, limits: &Limits, blur: f64) -> [f64; 2] {
        let from = pass as f64 * self.passes.length[0] - self.passes.start[0];
        let shortest = from.max(-from - self.passes.length[0]).max(0.0);
        let rest = limits.sum - shortest + blur;
        let [low, high] = limits.ranges[1];
        [low.max(-rest), high.min(rest)]
    }

    /// The number of pairs of passes with lengths in the two ranges. There are not more crossings.
    #[cfg(any(feature = "std", feature = "alloc"))]
    fn pairs(&self, ranges: &[[f64; 2]; 2]) -> usize {
        let blur = self.blur(ranges);
        let [one, two] = [0, 1]
            .map(|i| self.numbers(i, ranges[i], blur))
            .map(|[low, high]| (high + 1 - low).max(0) as usize);
        one.saturating_mul(two / 2 + 1)
    }

    /// Gives all crossings with lengths in the two ranges to the receiver, ordered by the passes of the
    /// first geodesic.
    #[inline]
    pub(super) fn visit(&self, ranges: [[f64; 2]; 2], to: &mut impl Receiver) {
        let sum = f64::INFINITY;
        self.visit_limited(Limits { ranges, sum }, to);
    }

    #[inline]
    fn visit_limited(&self, limits: Limits, to: &mut impl Receiver) {
        dispatch(Visit {
            grid: self,
            limits,
            to,
        });
    }
}

/// Finds all pairs of passes that cross, and where they cross.
struct Visit<'a, R> {
    grid: &'a Grid,
    limits: Limits,
    to: &'a mut R,
}

/// Pairs of passes that cross.
struct Pairs {
    columns: Pair<[f64; WIDEST]>,
    n: usize,
}

impl<R: Receiver> SimdKernel for Visit<'_, R> {
    type Output = ();

    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let Self { grid, limits, to } = self;
        let passes = Passes::<S>::splat(&grid.passes);
        let mut pairs = Pairs {
            columns: [[0.0; WIDEST]; 4],
            n: 0,
        };
        let [west1, west2] = grid.passes.way.map(|x| x < 0.0);
        let [turn1, turn2] = grid.turn;
        let first_is_steep = grid.passes.steep > 0.0;
        let (steep, flat) = if first_is_steep {
            (turn1, turn2)
        } else {
            (turn2, turn1)
        };
        let blur = grid.blur(&limits.ranges);
        let [one, all] = [0, 1].map(|i| grid.numbers(i, limits.ranges[i], blur));
        for h1 in one[0]..=one[1] {
            // The crossings of this pass do not lie before its start, up to rounding errors
            if to.full(h1 as f64 * grid.passes.length[0] - grid.passes.start[0] - blur) {
                break;
            }
            let two = if limits.sum == f64::INFINITY {
                all
            } else {
                grid.numbers(1, grid.left(h1, &limits, blur), blur)
            };
            // A pass to the west starts at its other end
            let i = h1 + i64::from(west1);
            let way = (i as u64).wrapping_mul(turn1);
            let row = grid
                .apart
                .wrapping_add(if west1 { way } else { way.wrapping_neg() });
            // Passes through the same hemisphere
            let mut h2 = two[0] + ((h1 ^ two[0]) & 1);
            while h2 <= two[1] {
                let j = h2 + i64::from(west2);
                let way = (j as u64).wrapping_mul(turn2);
                let x = row.wrapping_add(if west2 { way.wrapping_neg() } else { way });
                let x = if first_is_steep { x } else { x.wrapping_neg() };
                if let Some(rise) = crosses(x, steep, flat) {
                    let side = if h1 & 1 == 0 { 1.0 } else { -1.0 };
                    let rise = if rise { 1.0 } else { -1.0 };
                    let pair = [i as f64, j as f64, side, rise];
                    for (column, x) in pairs.columns.iter_mut().zip(pair) {
                        column[pairs.n] = x;
                    }
                    pairs.n += 1;
                    if pairs.n == S::LANES {
                        solve(&passes, &mut pairs, &limits, to);
                    }
                }
                h2 += 2;
            }
        }
        if pairs.n > 0 {
            solve(&passes, &mut pairs, &limits, to);
        }
    }
}

/// Gives the crossings of some pairs of passes to the receiver.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn solve<S: SimdF64>(
    passes: &Passes<S>,
    pairs: &mut Pairs,
    limits: &Limits,
    to: &mut impl Receiver,
) {
    let n = pairs.n;
    pairs.n = 0;
    let mut pair = [S::splat(0.0); 4];
    for (x, column) in pair.iter_mut().zip(&mut pairs.columns) {
        let last = column[n - 1];
        column[n..].fill(last);
        *x = S::load_unaligned(column);
    }
    let hit = passes.crossing(pair);
    let mut lanes = [[0.0; WIDEST]; 5];
    for i in 0..5 {
        hit[i].store_unaligned(&mut lanes[i]);
    }
    let [lat, lon, s1, s2, sine] = &lanes;
    for i in 0..n {
        if sine[i] <= PARALLEL {
            to.same();
            continue;
        }
        let hit = to.refined([lat[i], lon[i], s1[i], s2[i]]);
        if limits.hold(hit[2], hit[3]) {
            to.take(hit);
        }
    }
}

/// A crossing of two geodesics.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GeodesicHit {
    /// Latitude of the crossing in degrees.
    pub lat: f64,
    /// Longitude of the crossing in degrees, in `[-180, 180)`.
    pub lon: f64,
    /// Length in meters from the first point along the first geodesic, negative behind the point.
    pub s1: f64,
    /// Length in meters from the second point along the second geodesic, negative behind the point.
    pub s2: f64,
}

impl GeodesicHit {
    /// No crossing.
    pub const NAN: Self = Self {
        lat: f64::NAN,
        lon: f64::NAN,
        s1: f64::NAN,
        s2: f64::NAN,
    };

    /// `(lat, lon, s1, s2)`.
    #[inline]
    pub const fn to_tuple(self) -> (f64, f64, f64, f64) {
        (self.lat, self.lon, self.s1, self.s2)
    }
}

/// The first crossings in the order of their lengths on the first geodesic.
struct List<'a> {
    out: &'a mut [GeodesicHit],
    n: usize,
    /// The nearest crossing, computed from the given points. It is more accurate next to them.
    nearest: Option<[f64; 4]>,
}

impl Receiver for List<'_> {
    #[inline(always)]
    fn refined(&self, hit: [f64; 4]) -> [f64; 4] {
        match self.nearest {
            // Different crossings are 40,000 km apart
            Some(nearest) if (hit[2] - nearest[2]).abs() + (hit[3] - nearest[3]).abs() < 1e6 => {
                nearest
            }
            _ => hit,
        }
    }

    #[inline(always)]
    fn take(&mut self, [lat, lon, s1, s2]: [f64; 4]) {
        let mut at = self.n;
        while at > 0 && self.out[at - 1].s1 > s1 {
            at -= 1;
        }
        if at < self.out.len() {
            self.n = (self.n + 1).min(self.out.len());
            self.out.copy_within(at..self.n - 1, at + 1);
            self.out[at] = GeodesicHit { lat, lon, s1, s2 };
        }
    }

    fn full(&self, s1: f64) -> bool {
        self.n == self.out.len() && self.out.last().is_none_or(|last| last.s1 <= s1)
    }
}

/// The grid of two geodesics, and the nearest crossing if two samples give it. All vectors have a single
/// lane.
struct Prepare([f64; 6]);

impl SimdKernel for Prepare {
    type Output = (Grid, Option<[f64; 4]>);

    #[inline(always)]
    fn run<S: SimdF64>(self) -> Self::Output {
        let [lat1, lon1, azi1, lat2, lon2, azi2] = self.0;
        let lines = Lines::<S>::of([[lat1, lon1], [lat2, lon2]], Ok([azi1, azi2]));
        let ([lat, lon, s1, s2], good) = lines.nearest(S::splat(lat1), S::splat(lon1));
        let nearest = [first(lat), first(lon), first(s1), first(s2)];
        (
            Grid::new(&lines, lon1),
            S::all_true(good).then_some(nearest),
        )
    }
}

/// The grid of two geodesics and their nearest crossing, or `None` for coordinates and limits that are not
/// valid.
fn prepare(x: [f64; 6], limits: &mut Limits) -> Option<(Grid, Option<[f64; 4]>)> {
    let [lat1, lon1, azi1, lat2, lon2, azi2] = x;
    let angles = [lon1, azi1, lon2, azi2];
    let valid = |[low, high]: [f64; 2]| low >= -LONGEST_WAY && high <= LONGEST_WAY && low <= high;
    let sum = limits.sum;
    if !(lat1.abs() <= 90.0 && lat2.abs() <= 90.0 && angles.iter().all(|x| x.is_finite()))
        || !limits.ranges.into_iter().all(valid)
        || sum.is_nan()
    {
        return None;
    }
    // No length is larger than the sum
    limits.ranges = limits
        .ranges
        .map(|[low, high]| [low.max(-sum), high.min(sum)]);
    if !limits.ranges.into_iter().all(valid) {
        return None;
    }
    let [lon1, azi1, lon2, azi2] = if angles.iter().any(|x| x.abs() > MANY_TURNS) {
        angles.map(rem360_ieee)
    } else {
        angles
    };
    Some(dispatch_single(Prepare([
        lat1, lon1, azi1, lat2, lon2, azi2,
    ])))
}

/// Writes the crossings of two WGS84 geodesics with `s1` and `s2` in the given ranges into `out`, ordered
/// by `s1`, and returns their number.
///
/// Each geodesic is given by a point and an azimuth in degrees. `s1` and `s2` are the signed lengths in
/// meters from the two points, and both ends of the ranges belong to them with a tolerance of `1e-6`
/// meters. `sum` is the largest value of `|s1| + |s2|` with the same tolerance, the distance of a crossing
/// from the two points. It can be `f64::INFINITY`. If `out` is too short, it receives the crossings with the
/// smallest `s1`. For two descriptions of the same geodesic, these are the places where it crosses itself.
/// There is no crossing for coordinates and limits that are not valid, and for lengths beyond `1e12` meters.
#[allow(clippy::too_many_arguments)]
pub fn geodesic_intersections_within_into(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    lat2: f64,
    lon2: f64,
    azi2: f64,
    s1: [f64; 2],
    s2: [f64; 2],
    sum: f64,
    out: &mut [GeodesicHit],
) -> usize {
    let ranges = [s1, s2];
    let mut limits = Limits { ranges, sum };
    let Some((grid, nearest)) = prepare([lat1, lon1, azi1, lat2, lon2, azi2], &mut limits) else {
        return 0;
    };
    let mut list = List { out, n: 0, nearest };
    grid.visit_limited(limits, &mut list);
    list.n
}

/// [`geodesic_intersections_within_into`] with a list of up to `max_hits` crossings as result.
///
/// # Example
///
/// ```
/// use dromic_core::geometry::geodesic_intersections_within_scalar;
///
/// // Once around the Earth on both geodesics
/// let around = [0.0, 40_000_000.0];
/// let hits = geodesic_intersections_within_scalar(
///     0.0, 0.0, 45.0, 10.0, 20.0, 300.0, around, around, f64::INFINITY, 16,
/// );
/// assert_eq!(hits.len(), 2);
/// assert!(hits[0].s1 < hits[1].s1);
/// ```
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_intersections_within_scalar(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    lat2: f64,
    lon2: f64,
    azi2: f64,
    s1: [f64; 2],
    s2: [f64; 2],
    sum: f64,
    max_hits: usize,
) -> Vec<GeodesicHit> {
    let ranges = [s1, s2];
    let mut limits = Limits { ranges, sum };
    let Some((grid, nearest)) = prepare([lat1, lon1, azi1, lat2, lon2, azi2], &mut limits) else {
        return Vec::new();
    };
    let mut hits = vec![GeodesicHit::NAN; grid.pairs(&limits.ranges).min(max_hits)];
    let mut list = List {
        out: &mut hits,
        n: 0,
        nearest,
    };
    grid.visit_limited(limits, &mut list);
    let n = list.n;
    hits.truncate(n);
    hits
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use super::*;
    use crate::geodesic::scalar::{geodesic_direct_scalar, geodesic_distance_scalar};
    use crate::geometry::lanes::testing::Random;
    use crate::geometry::{geodesic_intersect_scalar, geodesic_segment_intersect_scalar};
    use crate::simd::{CpuIsa, dispatch_isa};

    /// The crossings with lengths in two ranges and a largest sum, up to `most` of them.
    fn some_of(x: [f64; 6], [s1, s2]: [[f64; 2]; 2], sum: f64, most: usize) -> Vec<GeodesicHit> {
        let [lat1, lon1, azi1, lat2, lon2, azi2] = x;
        let mut hits = std::vec![GeodesicHit::NAN; most];
        let n = geodesic_intersections_within_into(
            lat1, lon1, azi1, lat2, lon2, azi2, s1, s2, sum, &mut hits,
        );
        hits.truncate(n);
        #[cfg(any(feature = "std", feature = "alloc"))]
        assert_eq!(
            hits,
            geodesic_intersections_within_scalar(
                lat1, lon1, azi1, lat2, lon2, azi2, s1, s2, sum, most
            )
        );
        hits
    }

    fn some(x: [f64; 6], ranges: [[f64; 2]; 2], most: usize) -> Vec<GeodesicHit> {
        some_of(x, ranges, f64::INFINITY, most)
    }

    /// All crossings, with the same bits for all instruction sets.
    fn all(x: [f64; 6], ranges: [[f64; 2]; 2]) -> Vec<GeodesicHit> {
        let hits = some(x, ranges, 2000);
        let (grid, nearest) = dispatch_single(Prepare(x));
        for isa in [
            CpuIsa::Scalar,
            CpuIsa::Neon,
            CpuIsa::Avx2Fma,
            CpuIsa::Avx512,
        ] {
            let mut out = std::vec![GeodesicHit::NAN; 2000];
            let mut list = List {
                out: &mut out,
                n: 0,
                nearest,
            };
            dispatch_isa(
                isa,
                Visit {
                    grid: &grid,
                    limits: Limits {
                        ranges,
                        sum: f64::INFINITY,
                    },
                    to: &mut list,
                },
            );
            let n = list.n;
            assert_eq!(out[..n], hits, "{isa:?}, {x:?}");
        }
        hits
    }

    /// Distance between the ends of both geodesics, and from there to the position.
    fn gap(x: [f64; 6], hit: &GeodesicHit) -> f64 {
        let [lat1, lon1, azi1, lat2, lon2, azi2] = x;
        let p = geodesic_direct_scalar(lat1, lon1, azi1, hit.s1);
        let q = geodesic_direct_scalar(lat2, lon2, azi2, hit.s2);
        let ends = geodesic_distance_scalar(p.0, p.1, q.0, q.1);
        ends.max(geodesic_distance_scalar(p.0, p.1, hit.lat, hit.lon))
    }

    /// Two geodesics, ranges of both lengths, and all crossings from extended precision with the sine of
    /// the angle.
    type Reference = ([f64; 6], [[f64; 2]; 2], &'static [[f64; 5]]);
    const LISTS: [Reference; 5] = [
        (
            [36.85, -76.29, 60.0, 50.11, -5.53, 210.0],
            [[0.0, 3e7], [-2.5e7, 1.5e7]],
            &[
                [
                    43.977_972_572_801_07,
                    -10.342_202_208_695_737,
                    5_503_450.768_148_153,
                    773_205.063_127_576,
                    0.98242,
                ],
                [
                    -43.937_739_445_796_52,
                    169.436_318_702_045_4,
                    25_507_652.221_860_16,
                    -19_222_267.765_185_406,
                    0.982925,
                ],
            ],
        ),
        (
            [10.0, 20.0, 75.0, -5.0, 30.0, -104.0],
            [[-3e7, 3e7], [-3e7, 3e7]],
            &[
                [
                    13.957_940_309_043_195,
                    118.093_257_189_897_34,
                    -29_456_696.516_379_877,
                    -9_945_206.199_705_76,
                    0.286936,
                ],
                [
                    -13.958_508_536_931_76,
                    -62.483_713_588_687_03,
                    -9_483_492.819_788_477,
                    -29_918_431.068_109_1,
                    0.286898,
                ],
                [
                    -13.885_723_034_579_553,
                    -62.117_215_524_123_91,
                    -9_443_074.925_286_85,
                    10_113_486.485_048_074,
                    0.291588,
                ],
                [
                    13.886_307_130_010_481,
                    117.305_757_403_560_98,
                    10_530_122.364_519_56,
                    -9_859_732.700_225_635,
                    0.291551,
                ],
            ],
        ),
        (
            [48.1, 11.5, 90.0, 48.2, 11.6, 90.001],
            [[-3.5e7, 1e7], [-3.5e7, 1e7]],
            &[
                [
                    -26.012_653_212_084_005,
                    127.992_134_364_142_86,
                    -25_982_647.330_021_69,
                    -25_990_088.113_690_53,
                    0.00215865,
                ],
                [
                    26.158_983_971_332_223,
                    -52.230_775_277_529_816,
                    -5_969_467.006_513_86,
                    -5_976_907.790_250_803,
                    0.00216466,
                ],
            ],
        ),
        (
            [0.0, 0.0, 0.01, 60.0, 100.0, 179.99],
            [[-2.2e7, 2.2e7], [-2.2e7, 2.2e7]],
            &[
                [
                    -89.989_496_960_640_48,
                    -108.393_209_773_649_35,
                    -10_002_335.894_073_126,
                    16_657_070.511_854_055,
                    0.984782,
                ],
                [
                    89.989_496_968_803_55,
                    71.606_818_900_988_35,
                    10_001_595.566_419_514,
                    -3_346_860.947_551_036,
                    0.984781,
                ],
            ],
        ),
        (
            [0.0, 0.0, 90.0, -20.0, 130.0, 33.0],
            [[-3e7, 3e7], [-1.8e7, 1.8e7]],
            &[
                [
                    0.0,
                    142.446_626_064_983_92,
                    -24_217_930.806_804_625,
                    2_595_370.154_766_790_5,
                    0.858989,
                ],
                [
                    0.0,
                    -37.244_574_042_227_47,
                    -4_146_047.017_193_136_5,
                    -17_399_760.329_576_245,
                    0.858989,
                ],
                [
                    0.0,
                    142.446_626_064_983_92,
                    15_857_085.878_773_86,
                    2_595_370.154_766_790_5,
                    0.858989,
                ],
            ],
        ),
    ];

    /// The rule in wrapping integers against the same one in wide integers, next to all of its limits.
    #[test]
    fn rule_for_two_passes() {
        let mut random = Random(16);
        for _ in 0..20_000 {
            let mut part = |most: u64| (random.between(0.0, 1.0) * most as f64) as u64;
            let steep = HALF - [0, 1, part(1 << 40), part(1 << 58)][part(4).min(3) as usize];
            let flat = steep - [0, 1, part(1 << 40), part(1 << 58)][part(4).min(3) as usize];
            let gap = steep - flat;
            for limit in [0, gap, steep, flat.wrapping_neg(), HALF, part(u64::MAX)] {
                for x in [limit.wrapping_sub(1), limit, limit.wrapping_add(1)] {
                    let wide = if u128::from(x) + u128::from(flat) >= 1 << 64 {
                        Some(true)
                    } else {
                        (gap..steep).contains(&x).then_some(false)
                    };
                    assert_eq!(crosses(x, steep, flat), wide, "{x} {steep} {flat}");
                }
            }
        }
    }

    #[test]
    fn lists_agree_with_extended_precision() {
        for (x, ranges, reference) in LISTS {
            let hits = all(x, ranges);
            assert_eq!(hits.len(), reference.len(), "{x:?}");
            for (hit, [lat, lon, s1, s2, sine]) in hits.iter().zip(reference) {
                let error = [
                    geodesic_distance_scalar(hit.lat, hit.lon, *lat, *lon),
                    (hit.s1 - s1).abs(),
                    (hit.s2 - s2).abs(),
                ];
                assert!(error.iter().all(|e| e * sine <= 1.2e-8), "{x:?}: {error:?}");
            }
        }
    }

    /// Two random geodesics, two that are almost parallel or almost opposite, two whose nearest crossing is
    /// almost half a revolution away, or two next to the equator.
    fn pair(random: &mut Random, i: usize) -> [f64; 6] {
        let p = random.point(0, [0.0; 2]);
        let azi1 = random.between(-180.0, 180.0);
        let size = 10f64.powi(-((i / 5 % 9) as i32));
        let mut more = |size: f64| size * random.between(-1.0, 1.0);
        let q = match i % 5 {
            0 => [90.0 * more(1.0), more(180.0), more(180.0)],
            1 | 2 => {
                let q = geodesic_direct_scalar(p[0], p[1], azi1, more(2e7));
                let back = if i % 5 == 1 { 0.0 } else { 180.0 };
                [q.0 + more(size), q.1 + more(size), q.2 + back + more(size)]
            }
            3 => {
                let q = geodesic_direct_scalar(p[0], p[1], azi1, 1.9985e7 + more(2e4));
                [q.0 + more(0.5), q.1 + more(0.5), more(180.0)]
            }
            _ => {
                let mut side = || 90f64.copysign(more(1.0)) + more(size);
                let [azi1, azi2] = [side(), side()];
                return [more(size), p[1], azi1, more(size), more(180.0), azi2];
            }
        };
        [p[0], p[1], azi1, q[0].clamp(-90.0, 90.0), q[1], q[2]]
    }

    #[test]
    fn no_crossing_is_missing() {
        // The nearest crossings from many places on both geodesics are all crossings
        let mut random = Random(21);
        for i in 0..300 {
            let x = pair(&mut random, i);
            let range = 5e7;
            let hits = all(x, [[-range, range]; 2]);
            for (n, hit) in hits.iter().enumerate() {
                // Rounding errors of the check included
                let gap = gap(x, hit);
                assert!(gap <= 4e-8, "{x:?}: {hit:?}, {gap:e}");
                assert!(n == 0 || hits[n - 1].s1 <= hit.s1);
                assert!((-180.0..180.0).contains(&hit.lon) && hit.lat.abs() <= 90.0);
            }
            // The ways between two crossings are at least as long as half a revolution of each geodesic.
            // Small angles leave the places uncertain.
            let [half1, half2] = dispatch_single(Prepare(x)).0.passes.length;
            assert!(half1 + half2 > 39_940_652.7);
            for (n, a) in hits.iter().enumerate() {
                for b in &hits[..n] {
                    let apart = (a.s1 - b.s1).abs() + (a.s2 - b.s2).abs();
                    assert!(apart >= half1 + half2 - 100.0, "{x:?}: {a:?} {b:?}");
                }
            }
            let mut found = std::vec![false; hits.len()];
            for one in -5..=5 {
                for two in -5..=5 {
                    let (d1, d2) = (one as f64 * 1e7, two as f64 * 1e7);
                    let p = geodesic_direct_scalar(x[0], x[1], x[2], d1);
                    let q = geodesic_direct_scalar(x[3], x[4], x[5], d2);
                    let near = geodesic_intersect_scalar(p.0, p.1, p.2, q.0, q.1, q.2);
                    let (s1, s2) = (near.2 + d1, near.3 + d2);
                    if s1.abs().max(s2.abs()) > range - 1e4 {
                        continue;
                    }
                    let same = |h: &GeodesicHit| (h.s1 - s1).abs() + (h.s2 - s2).abs() < 1e4;
                    let n = hits.iter().position(same);
                    assert!(n.is_some(), "{x:?}: {s1} {s2}");
                    found[n.unwrap()] = true;
                }
            }
            for (hit, found) in hits.iter().zip(found) {
                assert!(found || hit.s1.abs().max(hit.s2.abs()) > range - 1e4);
            }
        }
    }

    #[test]
    fn nearest_crossing_is_part_of_the_list() {
        let mut random = Random(22);
        for i in 0..4000 {
            let x = pair(&mut random, i);
            let [lat1, lon1, azi1, lat2, lon2, azi2] = x;
            let near = geodesic_intersect_scalar(lat1, lon1, azi1, lat2, lon2, azi2);
            let hits = all(x, [[-2.1e7, 2.1e7]; 2]);
            let cost = |h: &GeodesicHit| h.s1.abs() + h.s2.abs();
            let best = hits
                .iter()
                .min_by(|a, b| cost(a).total_cmp(&cost(b)))
                .unwrap();
            // Small angles leave the place uncertain, and two crossings can be equally near
            let same = (best.s1 - near.2).abs() + (best.s2 - near.3).abs() < 1e3;
            let equal = (cost(best) - near.2.abs() - near.3.abs()).abs() <= 1e-6;
            assert!(same || equal, "{x:?}: {best:?} {near:?}");
        }
        // Both lose the same longitude, and only the angle shows which one is steeper
        let x = [
            -3.030_029_482_738_896_4e-8,
            -90.469_743_833_682_4,
            -90.000_000_047_062_63,
            2.117_595_538_009_213_8e-8,
            96.993_663_549_011_74,
            90.000_000_061_865_92,
        ];
        let near = geodesic_intersect_scalar(x[0], x[1], x[2], x[3], x[4], x[5]);
        assert!((near.2 - 976_654.867).abs() < 0.1 && (near.3 - 18_230_030.766).abs() < 0.1);
    }

    #[test]
    fn special_directions_and_points() {
        let mut count = 0;
        let azimuths = [-180.0, -90.0, -1e-9, 0.0, 1e-300, 45.0, 89.999, 90.0, 180.0];
        let latitudes = [-90.0, -45.0, -1e-9, 0.0, 1e-300, 30.0, 89.999_999, 90.0];
        for lat1 in latitudes {
            for lat2 in latitudes {
                for azi1 in azimuths {
                    for azi2 in azimuths {
                        for lon in [0.0, 1e-9, 60.0, 180.0, -179.9999] {
                            let x = [lat1, 10.0, azi1, lat2, 10.0 + lon, azi2];
                            for hit in all(x, [[-1e7, 3.1e7], [-3e7, 1e6]]) {
                                assert!(gap(x, &hit) <= 1.5e-8, "{x:?}: {hit:?}");
                                count += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(count > 39_000, "{count}");
        // Two meridians cross at the poles, and nowhere else
        let hits = all([10.0, 0.0, 0.0, 20.0, 50.0, 180.0], [[-3e7, 3e7]; 2]);
        assert_eq!(hits.len(), 5);
        assert!(hits.iter().all(|h| h.lat.abs() == 90.0));
        // The equator
        let hits = all([0.0, 0.0, 90.0, 0.0, 50.0, 0.0], [[0.0, 4e7]; 2]);
        assert_eq!(hits.len(), 2);
        assert!(hits.iter().all(|h| h.lat == 0.0));
        // A geodesic crosses itself at small angles
        let hits = all([30.0, 0.0, 90.0, 30.0, 0.0, 90.0], [[-4.1e7, 4.1e7]; 2]);
        assert!(!hits.is_empty() && hits.iter().all(|h| (h.s1 - h.s2).abs() > 1e6));
        let same = [0.0, 0.0, 90.0, 0.0, 77.0, -90.0];
        assert!(all(same, [[-4.1e7, 4.1e7]; 2]).is_empty());
    }

    #[test]
    fn crossings_between_the_equator_and_the_end_of_a_range() {
        // The geodesics have almost the same or almost opposite directions. Rounding errors of the longitudes
        // move their crossing by many meters, also across the equator. The references have 50 digits.
        let known = [
            (
                [0.0, 0.0, 5.0, 0.0, 1e-14, 184.999_999_999],
                63.539_334_582_930_09,
                1.745e-11,
            ),
            (
                [
                    0.0,
                    -125.760_913_412_931_16,
                    23.172_037_793_660_376,
                    0.0,
                    -125.760_913_412_931_19,
                    203.172_037_793_824_5,
                ],
                1_015.407_339_078_006,
                2.865e-12,
            ),
        ];
        for (x, s1, sine) in known {
            let hits = all(x, [[1.0, 1e7], [-3e7, 3e7]]);
            assert_eq!(hits.len(), 1, "{x:?}");
            assert!((hits[0].s1 - s1).abs() * sine < 1e-14, "{x:?}: {hits:?}");
        }
        // The two parts of a range have the same crossings as the whole range
        let mut random = Random(23);
        let mut count = 0;
        for i in 0..6000 {
            let mut between = |low: f64, high: f64| random.between(low, high);
            let (lon, azi) = (between(-180.0, 180.0), between(1.0, 89.0));
            let small = 10f64
                .powf(between(-10.0, -7.0))
                .copysign(between(-1.0, 1.0));
            let aside = 10f64.powf(between(-15.0, -12.0)) * between(-3.0, 3.0);
            let back = if i % 2 == 0 { 180.0 } else { 0.0 };
            let x = [0.0, lon, azi, 0.0, lon + aside, azi + back + small];
            let other = [-3e7, 3e7];
            let hits = some(x, [[-1e7, 1e7], other], 99);
            for hit in hits
                .iter()
                .filter(|h| h.s1.abs() > 3e-3 && h.s1.abs() < 1e6)
            {
                let middle = 0.5 * hit.s1;
                let mut parts = some(x, [[-1e7, middle], other], 99);
                parts.extend(some(x, [[middle, 1e7], other], 99));
                assert_eq!(parts, hits, "{x:?}, {middle}");
                count += 1;
            }
        }
        assert!(count > 4000, "{count}");
    }

    #[test]
    fn common_crossing_next_to_the_equator() {
        // A pass of the one geodesic takes the same longitude as a pass of the other one, up to rounding
        // errors. The second geodesic starts at the common point.
        let x = [
            1.362e-5,
            89.698_247_040_172_73,
            90.0,
            0.0,
            0.0,
            89.999_986_431_2,
        ];
        let y = geodesic_intersect_scalar(x[0], x[1], x[2], x[3], x[4], x[5]);
        assert!(
            (y.2 + 9_985_163.186).abs() < 0.1 && y.3.abs() < 0.1,
            "{y:?}"
        );
        let hits = all(x, [[-2.5e7, 2.5e7]; 2]);
        assert_eq!(hits.len(), 3, "{hits:?}");
        assert!((hits[0].s1 - y.2).abs() < 1e-6, "{hits:?}");
        // Both segments run through the point (0, 0) by symmetry
        let mut random = Random(29);
        for _ in 0..20_000 {
            let mut end = || {
                let high = 10f64.powf(random.between(-8.0, -3.0));
                (high, random.between(1.0, 85.0))
            };
            let ((h1, w1), (h2, w2)) = (end(), end());
            let slope = |h: f64, w: f64| (h / w.to_radians().sin()).to_radians();
            let angle = (slope(h1, w1) - slope(h2, w2)).abs();
            if angle > 3e-12 {
                let y = geodesic_segment_intersect_scalar(-h1, -w1, h1, w1, -h2, -w2, h2, w2);
                assert!(
                    y.1.to_radians().abs() * angle < 1e-14,
                    "{h1} {w1} {h2} {w2}: {y:?}"
                );
            }
        }
    }

    #[test]
    fn largest_sum_of_both_lengths() {
        let mut random = Random(24);
        for i in 0..1500 {
            let x = pair(&mut random, i);
            let long = 9e7;
            let mut ranges = [[-long, long]; 2];
            if i % 3 == 0 {
                ranges = [0, 1].map(|_| {
                    let (a, b) = (random.between(-long, long), random.between(-long, long));
                    [a.min(b), a.max(b)]
                });
            }
            let hits = some(x, ranges, 99);
            for sum in [
                -1.0,
                0.0,
                1e6,
                2e7,
                random.between(0.0, 2.0 * long),
                3.0 * long,
            ] {
                // Small angles leave the lengths uncertain
                if hits
                    .iter()
                    .any(|h| (h.s1.abs() + h.s2.abs() - sum).abs() < 1e-3)
                {
                    continue;
                }
                let mut short = hits.clone();
                short.retain(|h| h.s1.abs() + h.s2.abs() <= sum);
                assert_eq!(
                    some_of(x, ranges, sum, 99),
                    short,
                    "{x:?}, {ranges:?}, {sum}"
                );
                let few = short.len().min(2);
                assert_eq!(some_of(x, ranges, sum, few), short[..few]);
            }
            // The largest sum belongs to the list
            if let Some(hit) = hits.first() {
                let own = some_of(x, ranges, hit.s1.abs() + hit.s2.abs(), 99);
                assert!(own.contains(hit), "{x:?}, {hit:?}");
            }
        }
        let x = [10.0, 20.0, 75.0, -5.0, 30.0, -104.0];
        assert!(some_of(x, [[-1e8, 1e8]; 2], f64::NAN, 9).is_empty());
    }

    #[test]
    fn ranges_and_the_number_of_hits() {
        let x = [10.0, 20.0, 75.0, -5.0, 30.0, -104.0];
        let long = [[-2e8, 2e8]; 2];
        let hits = all(x, long);
        assert!(hits.len() > 180, "{}", hits.len());
        for n in [0, 1, 2, 7, 8, 9, 100, hits.len()] {
            assert_eq!(some(x, long, n), hits[..n]);
        }
        // Both ends belong to the range
        let hit = hits[hits.len() / 2];
        assert_eq!(some(x, [[hit.s1; 2], [hit.s2; 2]], 9), [hit]);
        let edge = [[hit.s1 - 1.0, hit.s1], [hit.s2, 1e8]];
        assert_eq!(some(x, edge, 9), [hit]);
        let outside = [[hit.s1 + 1e-5, hit.s1 + 1.0], [hit.s2; 2]];
        assert!(some(x, outside, 9).is_empty());
        // More revolutions of the angles
        let mut turned = x;
        turned[1] += 360e6;
        turned[2] -= 360e3;
        turned[5] += 720.0;
        let range = [[0.0, 2e7], [-2e7, 0.0]];
        assert_eq!(some(turned, range, 9), some(x, range, 9));
        // Not valid
        let nan = f64::NAN;
        for ranges in [
            [[1.0, 0.0], [0.0, 1e8]],
            [[0.0, nan], [0.0, 1e8]],
            [[0.0, 1e8], [nan, 1e8]],
            [[0.0, f64::INFINITY], [0.0, 1e8]],
            [[0.0, 1e13], [0.0, 1e8]],
        ] {
            assert!(some(x, ranges, 9).is_empty());
        }
        for i in 0..6 {
            for bad in [nan, f64::INFINITY] {
                let mut y = x;
                y[i] = bad;
                assert!(some(y, long, 9).is_empty());
            }
        }
    }
}
