//! Crossings of geodesics and loxodromes on the Earth with one evaluation each.
//!
//! A crossing passes through two stages.
//!
//! 1. *Guess*: single precision finds the crossing ([`super::guess`]). It is also sufficient to exclude
//!    all others, because it comes with bounds of its errors.
//! 2. *Evaluation*: both lines are evaluated once in double precision at this place, which gives the
//!    crossing, both lengths, and the size of the step from the guess ([`super::evaluation`]).
//!
//! A result counts if the guess certainly belongs to its crossing, if the step is small, if no other
//! crossing can be closer in spite of the errors of single precision, and if the search was complete.
//! Rarely the first step is too large, and the evaluation is repeated from its result. All other pairs,
//! one in two hundred random ones, are left to the solver of [`super::lockstep`], and so are all special
//! lines: meridians, parallels, the equator, and lines next to a contact.
//!
//! The operations are the same for all instruction sets, for all block sizes and for single pairs, and
//! so are the results, bit for bit.

use core::f32::consts::{FRAC_2_PI, FRAC_PI_2};

use super::evaluation::{Crossing, Earth, Lines, STEP, Sheet, evaluate};
use super::guess::{self, Candidate, PIECES, STEEPEST, Search, Shared, search, solve};
use super::rhumb_geodesic::SEG_TOL_M;
use super::segment_guess::{Prospect, decide, look};
use super::segment_lines::SegmentLines;
use super::segment_pairs::{Coordinates, Segments, TURNS, Waiting, gather, places};
use crate::simd::math::DEG2RAD_HI;
use crate::simd::single::{
    MixedKernel, SimdF32, SimdMixed, WIDEST_SINGLE, dispatch_mixed, dispatch_mixed_single,
};

/// Vectors in single precision per block, and the largest number of pairs in them.
const VECTORS: usize = 2;
const WIDEST: usize = VECTORS * WIDEST_SINGLE;
/// Rounding errors of the costs in single precision, for each unit of the cost plus `1 + 1 /
/// |cos(alpha_r)|`: those of one cost, and the margin for the crossings that are computed as well.
const COST_ERROR: f32 = 6e-6;
const COST_MARGIN: f32 = 1.2e-5;
/// Steps (rad) up to this one are repeated from their result.
const REPEATED: f64 = 0.05;
/// Smallest ratio of the distances of `E` from the value at a turning arc and from zero.
const CLEARANCE: f64 = 4096.0;
/// Smallest sine and cosine of the azimuth at the equator, and of the latitudes of both starts.
const OBLIQUE: f64 = 1e-6;

/// The columns `lat`, `lon`, `s_geod`, `s_rhumb`.
pub(super) type Output<'a> = [&'a mut [f64]; 4];

/// Best crossings of a block so far, and what is known of the others. All numbers are in single
/// precision.
struct Best {
    /// Cost, arc from the start of the geodesic, distance from the value at a turning arc, and error of
    /// the cost.
    cost: [f32; WIDEST],
    arc: [f32; WIDEST],
    gap: [f32; WIDEST],
    error: [f32; WIDEST],
    /// Smallest cost of all other crossings.
    next: [f32; WIDEST],
}

impl Best {
    /// Compares a crossing with the best one of its pair.
    #[inline(always)]
    fn offer(&mut self, pair: usize, [cost, arc, gap, error]: [f32; 4]) {
        let mut other = cost - error;
        if cost < self.cost[pair] {
            other = self.cost[pair] - self.error[pair];
            self.cost[pair] = cost;
            self.arc[pair] = arc;
            self.gap[pair] = gap;
            self.error[pair] = error;
        }
        if other.is_nan() {
            // Without an estimate nothing is certain
            other = f32::NEG_INFINITY;
        }
        if other < self.next[pair] {
            self.next[pair] = other;
        }
    }
}

/// Pieces that may contain a closer crossing than the first one, on their way through [`solve`].
struct Queue {
    len: usize,
    pair: [u32; WIDEST],
    place: [f32; WIDEST],
    sheet: [f32; WIDEST],
    before: [f32; WIDEST],
}

impl Queue {
    /// Takes the lanes of a candidate whose bits are set in `open`.
    #[inline(always)]
    fn push<F: SimdF32>(&mut self, candidate: &Candidate<F>, first: usize, mut open: u32) {
        if open == 0 {
            return;
        }
        let mut rows = [[0.0; WIDEST_SINGLE]; 3];
        candidate.place.store(&mut rows[0]);
        candidate.sheet.store(&mut rows[1]);
        candidate.before.store(&mut rows[2]);
        while open != 0 {
            let lane = open.trailing_zeros() as usize % WIDEST_SINGLE;
            open &= open - 1;
            let i = self.len % WIDEST;
            self.pair[i] = (first + lane) as u32;
            self.place[i] = rows[0][lane];
            self.sheet[i] = rows[1][lane];
            self.before[i] = rows[2][lane];
            self.len += 1;
        }
    }

    /// The first lanes of the queue: their pairs and candidates.
    #[inline(always)]
    fn front<F: SimdF32>(&self) -> ([u32; WIDEST_SINGLE], Candidate<F>) {
        let mut pairs = [0; WIDEST_SINGLE];
        pairs.copy_from_slice(&self.pair[..WIDEST_SINGLE]);
        let candidate = Candidate {
            place: F::load(&self.place),
            sheet: F::load(&self.sheet),
            before: F::load(&self.before),
        };
        (pairs, candidate)
    }

    /// Removes the first lanes.
    #[inline(always)]
    fn advance(&mut self, lanes: usize) {
        self.len = self.len.saturating_sub(lanes);
        if self.len > 0 {
            self.pair.copy_within(lanes..2 * lanes, 0);
            self.place.copy_within(lanes..2 * lanes, 0);
            self.sheet.copy_within(lanes..2 * lanes, 0);
            self.before.copy_within(lanes..2 * lanes, 0);
        }
    }
}

/// The closest crossings of whole blocks of `V` vectors. The result is the number of pairs per block.
struct ClosestKernel<'a, 'b, const V: usize> {
    /// `lat_g, lon_g, azi_g, lat_r, lon_r, azi_r`
    input: [&'a [f64]; 6],
    out: Output<'b>,
    /// One bit for each pair that is left over.
    left: &'a mut [u64],
    earth: &'a Earth,
}

impl<const V: usize> MixedKernel for ClosestKernel<'_, '_, V> {
    type Output = usize;

    #[inline(always)]
    fn run<S: SimdMixed>(mut self) -> usize {
        let lanes = <S::Single as SimdF32>::LANES;
        let block = V * lanes;
        let n = self.input[0].len();
        let mut best = Best {
            cost: [0.0; WIDEST],
            arc: [0.0; WIDEST],
            gap: [0.0; WIDEST],
            error: [0.0; WIDEST],
            next: [0.0; WIDEST],
        };
        let mut queue = Queue {
            len: 0,
            pair: [0; WIDEST],
            place: [0.0; WIDEST],
            sheet: [0.0; WIDEST],
            before: [0.0; WIDEST],
        };
        let mut at = 0;
        while at + block <= n {
            let certain = self.block::<S>(at, &mut best, &mut queue);
            let all = u64::MAX >> (64 - block);
            self.left[at / 64] |= (!certain & all) << (at % 64);
            at += block;
        }
        block
    }
}

impl<const V: usize> ClosestKernel<'_, '_, V> {
    /// The crossings of the block that starts with the pair `at`. The result has one bit for each pair
    /// whose crossing is certain.
    #[inline(always)]
    fn block<S: SimdMixed>(&mut self, at: usize, best: &mut Best, queue: &mut Queue) -> u64 {
        let lanes = <S::Single as SimdF32>::LANES;
        let rough = &self.earth.rough;
        let (first, usual) = self.lines::<S>(at);
        let (mut pairs, mut usuals) = ([first; 4], [usual; 4]);
        let mut any = S::any_true(usual);
        let mut i = 1;
        while i < V * S::HALVES {
            (pairs[i], usuals[i]) = self.lines::<S>(at + i * S::LANES);
            any |= S::any_true(usuals[i]);
            i += 1;
        }
        if !any {
            return 0;
        }

        // The most promising piece of every pair
        let first = search(&single(&pairs, 0), rough);
        let second = if V > 1 {
            search(&single(&pairs, 1), rough)
        } else {
            first
        };
        let searches = [first, second];
        let mut limits = [<S::Single as SimdF32>::splat(0.0); VECTORS];
        let mut v = 0;
        while v < V {
            limits[v] = first_crossing(&searches[v], v * lanes, best, rough);
            v += 1;
        }

        // All others that can be closer, from all pairs together
        let mut group = 0;
        loop {
            let last = group == V * PIECES;
            if !last {
                let (v, piece) = (group / PIECES, group % PIECES);
                let open = open_lanes(&searches[v], piece, limits[v]);
                queue.push(&searches[v].pieces[piece], v * lanes, open);
            }
            while queue.len >= lanes || last && queue.len > 0 {
                let (places, candidate) = queue.front();
                let index = <S::Single as SimdF32>::index(&places);
                let shared = Shared::pick(&searches[0].shared, &searches[1].shared, index);
                let guess = solve(&shared, &candidate, rough);
                let mut rows = [[0.0; WIDEST_SINGLE]; 4];
                guess.cost.store(&mut rows[0]);
                guess.arc.store(&mut rows[1]);
                guess.gap.store(&mut rows[2]);
                guess.error.store(&mut rows[3]);
                let mut i = 0;
                while i < queue.len.min(lanes) {
                    let values = [rows[0][i], rows[1][i], rows[2][i], rows[3][i]];
                    best.offer(places[i] as usize % WIDEST, values);
                    i += 1;
                }
                queue.advance(lanes);
            }
            if last {
                break;
            }
            group += 1;
        }

        // One evaluation in double precision
        let mut certain = 0;
        v = 0;
        while v < V {
            let found = &searches[v];
            let sure = self.confirmed::<S>(at, v, &pairs, &usuals, found, limits[v], best);
            certain |= u64::from(sure) << (v * lanes);
            v += 1;
        }
        certain
    }

    /// The lines of a vector of pairs, and the lanes that single precision can treat.
    #[inline(always)]
    fn lines<S: SimdMixed>(&self, at: usize) -> (Lines<S>, S::Mask) {
        let mut x = [S::splat(0.0); 6];
        let mut i = 0;
        while i < 6 {
            x[i] = S::load_unaligned(&self.input[i][at..]);
            i += 1;
        }
        let lines = Lines::new(&x, self.earth);
        // The cosines of latitudes beyond the poles are `NaN`
        let across = lines.geodesic.north.abs().max(lines.geodesic.from.s.abs());
        let small = lines.geodesic.from.c.min(lines.from_r.c);
        let small = small.min(lines.geodesic.east.abs()).min(across);
        let large = x[1].abs().max(x[4].abs());
        let large = large.max(x[2].abs()).max(x[5].abs());
        let usual = S::mask_and(
            small.cmp_ge(S::splat(OBLIQUE)),
            large.cmp_le(S::splat(TURNS)),
        );
        // No loxodrome is too close to a parallel
        let height = lines.cos_r.abs() * S::splat(STEEPEST as f64);
        let usual = S::mask_and(usual, lines.sin_r.abs().cmp_le(height));
        (lines, usual)
    }

    /// Evaluates the best crossings of the vector `v` in double precision and writes them. The result
    /// has one bit for each lane whose crossing is certain.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn confirmed<S: SimdMixed>(
        &mut self,
        at: usize,
        v: usize,
        pairs: &[Lines<S>; 4],
        usuals: &[S::Mask; 4],
        found: &Search<S::Single>,
        limit: S::Single,
        best: &Best,
    ) -> u32 {
        type F<S> = <S as SimdMixed>::Single;
        let one = <F<S>>::splat(1.0);
        let first = v * <F<S>>::LANES;
        let cost = <F<S>>::load(&best.cost[first..]);
        let arc = <F<S>>::load(&best.arc[first..]);
        let gap = <F<S>>::load(&best.gap[first..]);
        let error = <F<S>>::load(&best.error[first..]);
        let next = <F<S>>::load(&best.next[first..]);
        let slope = found.shared.slope;
        let noise = <F<S>>::splat(COST_ERROR) * (cost + found.shared.stretch + one);
        let safe = <F<S>>::and(cost.cmp_le(found.limit), next.cmp_ge(cost + noise));
        // Without a bound of the error the evaluation may find another crossing, even one that is more
        // than half a revolution away
        let safe = <F<S>>::and(safe, error.cmp_le(<F<S>>::splat(f32::MAX)));
        let most = next.min(limit.min(found.limit)) - noise;
        let margin = noise + error;
        let quarters = (arc * <F<S>>::splat(FRAC_2_PI)).round();
        let rest = quarters.fnmadd(<F<S>>::splat(FRAC_PI_2), arc);

        let mut certain = 0;
        let mut half = 0;
        while half < S::HALVES {
            let i = v * S::HALVES + half;
            let l = &pairs[i];
            let safe = S::mask_and(S::widen_mask(safe, half), usuals[i]);
            let q = S::widen(quarters, half);
            let r = S::widen(rest, half);
            let gap = S::widen(gap, half) * l.cos_r.abs();
            let sheet = Sheet {
                slope: S::widen(slope, half).copysign(l.sin_r * l.cos_r),
                about: S::splat(0.0),
            };
            let mut x = evaluate(l, (q, r), &sheet, STEP, self.earth);
            let mut good = S::mask_and(x.good, clear(&x, gap));
            if S::any_true(S::mask_andnot(safe, good)) {
                // Once more from the result
                let again = S::mask_andnot(x.step.abs().cmp_le(S::splat(REPEATED)), good);
                let to = S::widen(S::narrow([r + x.step; 2]), 0);
                let y = evaluate(l, (q, S::select(again, to, r)), &sheet, STEP, self.earth);
                let better = S::mask_and(y.good, clear(&y, gap));
                good = S::mask_or(good, S::mask_and(again, better));
                x = y.or(x, again);
            }

            // The costs in single and in double precision agree, and no other crossing competes
            let exact = (x.s_g.abs() + x.s_r.abs()) * S::splat(self.earth.per_b);
            let same = (exact - S::widen(cost, half)).abs();
            let same = same.cmp_le(S::widen(margin, half));
            let least = exact.cmp_le(S::widen(most, half));
            let sure = S::mask_and(S::mask_and(good, safe), S::mask_and(same, least));
            certain |= S::bitmask(sure) << (half * S::LANES);

            let from = at + i * S::LANES;
            x.lat.store_unaligned(&mut self.out[0][from..]);
            x.lon.store_unaligned(&mut self.out[1][from..]);
            x.s_g.store_unaligned(&mut self.out[2][from..]);
            x.s_r.store_unaligned(&mut self.out[3][from..]);
            half += 1;
        }
        certain
    }
}

/// The difference of two squares.
#[inline(always)]
fn squares<S: SimdMixed>(x: S, y: S) -> S {
    let (x, y) = (x.abs(), y.abs());
    (x - y) * (x + y)
}

/// The lines of the vector `v` in single precision.
#[inline(always)]
fn single<S: SimdMixed>(pairs: &[Lines<S>; 4], v: usize) -> guess::Lines<S::Single> {
    let a = &pairs[v * S::HALVES];
    let b = &pairs[v * S::HALVES + S::HALVES - 1];
    let radian = S::splat(DEG2RAD_HI);
    guess::Lines {
        s1: S::narrow([a.geodesic.from.s, b.geodesic.from.s]),
        c1: S::narrow([a.geodesic.from.c, b.geodesic.from.c]),
        east: S::narrow([a.geodesic.east, b.geodesic.east]),
        north: S::narrow([a.geodesic.north, b.geodesic.north]),
        s_r: S::narrow([a.from_r.s, b.from_r.s]),
        c_r: S::narrow([a.from_r.c, b.from_r.c]),
        sin_r: S::narrow([a.sin_r, b.sin_r]),
        cos_r: S::narrow([a.cos_r, b.cos_r]),
        lon: S::narrow([a.lon[0] * radian, b.lon[0] * radian]),
        level: S::narrow([
            squares(a.from_r.c, a.geodesic.east),
            squares(b.from_r.c, b.geodesic.east),
        ]),
        turn: S::narrow([
            squares(a.sin_r, a.geodesic.east),
            squares(b.sin_r, b.geodesic.east),
        ]),
    }
}

/// Solves the most promising piece of the pairs from `at` on. The result is the cost up to which other
/// crossings have to be computed.
#[inline(always)]
fn first_crossing<F: SimdF32>(
    found: &Search<F>,
    at: usize,
    best: &mut Best,
    rough: &guess::Rough,
) -> F {
    let guess = solve(&found.shared, &found.first, rough);
    // Next to the place opposite to the start there may be no piece with a crossing
    let infinity = F::splat(f32::INFINITY);
    let error = F::select(found.number.cmp_ge(F::splat(0.0)), guess.error, infinity);
    guess.cost.store(&mut best.cost[at..]);
    guess.arc.store(&mut best.arc[at..]);
    guess.gap.store(&mut best.gap[at..]);
    error.store(&mut best.error[at..]);
    infinity.store(&mut best.next[at..]);
    let size = guess.cost + found.shared.stretch + F::splat(1.0);
    guess.cost + error + F::splat(COST_MARGIN) * size
}

/// The lanes for which a piece may contain a crossing with a cost below `limit`, without the one that
/// has been solved first.
#[inline(always)]
fn open_lanes<F: SimdF32>(found: &Search<F>, piece: usize, limit: F) -> u32 {
    let closer = found.bounds[piece].cmp_lt(limit);
    let first = found.number.cmp_eq(F::splat(piece as f32));
    F::bitmask(F::and(closer, F::not(first)))
}

/// Whether the crossing is far enough from the next turning arc.
#[inline(always)]
fn clear<S: SimdMixed>(x: &Crossing<S>, gap: S) -> S::Mask {
    (x.miss.abs() * S::splat(CLEARANCE)).cmp_le(gap)
}

/// Computes the closest crossings of the pairs `lat_g, lon_g, azi_g, lat_r, lon_r, azi_r`. Those whose
/// bits in `left` are set are left over, and their results have no meaning.
pub(super) fn closest_crossings(input: [&[f64]; 6], out: Output, left: &mut [u64], earth: &Earth) {
    left.fill(0);
    if input[0].len() == 1 {
        dispatch_mixed_single(ClosestKernel::<1> {
            input,
            out,
            left,
            earth,
        });
        return;
    }
    let n = input[0].len();
    let [lat, lon, s_g, s_r] = out;
    let block = dispatch_mixed(ClosestKernel::<VECTORS> {
        input,
        out: [&mut *lat, &mut *lon, &mut *s_g, &mut *s_r],
        left,
        earth,
    });
    let whole = n - n % block;
    if whole == n {
        return;
    }
    // The last pairs repeat until they fill a block
    let mut ends = [[0.0; WIDEST]; 6];
    for (end, column) in ends.iter_mut().zip(input) {
        end[..n - whole].copy_from_slice(&column[whole..]);
        end[n - whole..].fill(column[n - 1]);
    }
    let mut results = [[0.0; WIDEST]; 4];
    let mut rest = [0];
    dispatch_mixed(ClosestKernel::<VECTORS> {
        input: ends.each_ref().map(|end| &end[..block]),
        out: results.each_mut().map(|column| &mut column[..]),
        left: &mut rest,
        earth,
    });
    for (column, result) in [lat, lon, s_g, s_r].into_iter().zip(&results) {
        column[whole..n].copy_from_slice(&result[..n - whole]);
    }
    left[whole / 64] |= (rest[0] & ((1 << (n - whole)) - 1)) << (whole % 64);
}

// ---------------------------------------------------------------------------
// Segments
// ---------------------------------------------------------------------------

/// Largest step of the evaluation for segments, divided by the cosine of the latitude.
const SEGMENT_STEP: f64 = 3e-5;
/// Largest correction (rad) of the azimuth whose square is below the rounding errors.
const TURNED: f64 = 3e-8;
/// Distance (m) from the edges of the tolerance below which rounding errors decide, and its increase
/// for each unit of the reciprocal of the angle between the lines.
const EDGE: [f64; 2] = [1e-7, 3e-9];

/// The crossings of pairs of segments that have no crossing or one. The pairs move through four stages
/// in whole vectors: the longitudes, two steps in single precision, and the evaluation in double
/// precision.
struct SegmentsKernel<'a, 'b> {
    /// `lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2`
    input: [&'a [f64]; 8],
    /// `NaN` for pairs without a crossing.
    out: Output<'b>,
    left: &'a mut [u64],
    earth: &'a Earth,
}

impl MixedKernel for SegmentsKernel<'_, '_> {
    type Output = ();

    #[inline(always)]
    fn run<S: SimdMixed>(mut self) {
        let lanes = <S::Single as SimdF32>::LANES;
        let n = self.input[0].len();
        let mut near = Waiting::<11>::NONE;
        let mut prospects = Waiting::<14>::NONE;
        let mut found = Waiting::<4>::NONE;
        let mut at = 0;
        // Later stages go first, so that there is always room for one more vector
        loop {
            let no_more = at >= n;
            let decided = no_more && near.len == 0;
            if found.len >= S::LANES || decided && prospects.len == 0 && found.len > 0 {
                self.evaluated::<S>(&mut found);
            } else if prospects.len >= lanes || decided && prospects.len > 0 {
                self.looked_at::<S>(&mut prospects, &mut found);
            } else if near.len >= lanes || no_more && near.len > 0 {
                self.decided::<S>(&mut near, &mut prospects);
            } else if no_more {
                break;
            } else {
                self.with_common_longitudes::<S>(at, &mut near);
                at += lanes;
            }
        }
    }
}

impl SegmentsKernel<'_, '_> {
    /// Leaves the pairs of a mask over.
    #[inline(always)]
    fn leave<F: SimdF32>(&mut self, mask: F::Mask, pair: F) {
        let mut open = F::bitmask(mask);
        if open == 0 {
            return;
        }
        let mut places = [0.0; WIDEST_SINGLE];
        pair.store(&mut places);
        while open != 0 {
            let i = places[open.trailing_zeros() as usize % WIDEST_SINGLE] as usize;
            open &= open - 1;
            self.left[i / 64] |= 1 << (i % 64);
        }
    }

    /// The pairs from `at` on whose segments have common longitudes.
    #[inline(always)]
    fn with_common_longitudes<S: SimdMixed>(&mut self, at: usize, near: &mut Waiting<11>) {
        type F<S> = <S as SimdMixed>::Single;
        let x = Coordinates::<S>::load(&self.input, at);
        let beyond = S::narrow(x.beyond);
        let usual = S::narrow(x.size).cmp_le(<F<S>>::splat(TURNS as f32));
        let place = places::<F<S>>(at);
        let number = beyond.cmp_eq(beyond);
        self.leave(<F<S>>::and(number, <F<S>>::not(usual)), place);
        let meet = <F<S>>::and(beyond.cmp_le(<F<S>>::splat(0.0)), usual);
        if <F<S>>::any(meet) {
            near.push(meet, &x.segments().fields(), place);
        }
    }

    /// The first step in single precision for one vector.
    #[inline(always)]
    fn decided<S: SimdMixed>(&mut self, near: &mut Waiting<11>, prospects: &mut Waiting<14>) {
        type F<S> = <S as SimdMixed>::Single;
        let (fields, pair, used) = near.take::<F<S>>();
        let x = decide(&Segments::from_fields(fields), &self.earth.rough);
        self.leave(<F<S>>::and(x.left, used), pair);
        prospects.push(<F<S>>::and(x.open, used), &x.prospect.fields(), pair);
    }

    /// The second step in single precision for one vector.
    #[inline(always)]
    fn looked_at<S: SimdMixed>(&mut self, prospects: &mut Waiting<14>, found: &mut Waiting<4>) {
        type F<S> = <S as SimdMixed>::Single;
        let (fields, pair, used) = prospects.take::<F<S>>();
        let q = Prospect::from_fields(fields);
        let x = look(&q, &self.earth.rough);
        self.leave(<F<S>>::and(x.left, used), pair);
        let fields = [x.arc, q.twist, q.sense, x.lon];
        found.push(<F<S>>::and(x.open, used), &fields, pair);
    }

    /// The evaluation in double precision for one vector.
    #[inline(always)]
    fn evaluated<S: SimdMixed>(&mut self, found: &mut Waiting<4>) {
        type F<S> = <S as SimdMixed>::Single;
        let count = found.len.min(S::LANES);
        // Empty lanes contain any pair
        let [arc, twist, sense, about] = found.front::<F<S>>();
        let mut pairs = [0.0; 8];
        pairs.copy_from_slice(&found.pair[..8]);
        let ends = gather::<S>(&self.input, &pairs);
        found.advance::<F<S>>(count);

        let l = SegmentLines::through(&ends, S::widen(twist, 0), self.earth);
        let quarters = (arc * <F<S>>::splat(FRAC_2_PI)).round();
        let rest = quarters.fnmadd(<F<S>>::splat(FRAC_PI_2), arc);
        let (q, r) = (S::widen(quarters, 0), S::widen(rest, 0));
        let zero = S::splat(0.0);
        let sheet = Sheet {
            slope: zero,
            about: S::widen(about, 0),
        };
        let mut x = evaluate(&l.lines, (q, r), &sheet, SEGMENT_STEP, self.earth);
        let used = (1 << count) - 1;
        if !S::bitmask(x.good) & used != 0 {
            // Once more from the result
            let again = S::mask_andnot(x.step.abs().cmp_le(S::splat(REPEATED)), x.good);
            let to = S::widen(S::narrow([r + x.step; 2]), 0);
            let place = (q, S::select(again, to, r));
            let y = evaluate(&l.lines, place, &sheet, SEGMENT_STEP, self.earth);
            x = y.or(x, again);
        }

        // Two lines that are almost tangent cross twice, with rates of different signs
        let expected = (x.rate * S::widen(sense, 0)).cmp_gt(zero);
        let exact = l.turned.cmp_le(S::splat(TURNED));
        let good = S::mask_and(x.good, S::mask_and(expected, exact));
        // The crossing counts if it lies on both segments up to the tolerance. Next to its edge the
        // full solver decides
        let tolerance = S::splat(SEG_TOL_M);
        let (last_g, last_r) = (l.len_g + tolerance, l.len_r + tolerance);
        let on_g = S::mask_and(x.s_g.cmp_ge(-tolerance), x.s_g.cmp_le(last_g));
        let on_r = S::mask_and(x.s_r.cmp_ge(-tolerance), x.s_r.cmp_le(last_r));
        let on_both = S::bitmask(S::mask_and(on_g, on_r));
        let edge_g = (x.s_g + tolerance).abs().min((x.s_g - last_g).abs());
        let edge_r = (x.s_r + tolerance).abs().min((x.s_r - last_r).abs());
        let slowness = S::splat(1.0) / x.sine.max(S::splat(1e-9));
        let clear = S::splat(EDGE[0]) + S::splat(EDGE[1]) * slowness;
        let clear = edge_g.min(edge_r).cmp_ge(clear);
        // It also reports a common end of both segments with exactly the given coordinates
        let end_g = x.s_g.abs().min((x.s_g - l.len_g).abs());
        let end_r = x.s_r.abs().min((x.s_r - l.len_r).abs());
        let inside = end_g.max(end_r).cmp_gt(tolerance);
        let good = S::bitmask(S::mask_and(good, S::mask_and(clear, inside)));

        let mut rows = [[0.0; 8]; 4];
        x.lat.store_unaligned(&mut rows[0]);
        x.lon.store_unaligned(&mut rows[1]);
        x.s_g.min(l.len_g).max(zero).store_unaligned(&mut rows[2]);
        x.s_r.min(l.len_r).max(zero).store_unaligned(&mut rows[3]);
        let mut lane = 0;
        while lane < count {
            let i = pairs[lane] as usize;
            if good >> lane & 1 == 0 {
                self.left[i / 64] |= 1 << (i % 64);
            } else if on_both >> lane & 1 == 1 {
                let mut k = 0;
                while k < 4 {
                    self.out[k][i] = rows[k][lane];
                    k += 1;
                }
            }
            lane += 1;
        }
    }
}

/// Computes the common points of pairs of segments that have none or one, from their ends `lat_g1,
/// lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2`. Pairs without a common point have the result
/// `NaN`. Those whose bits in `left` are set are left over, and their results have no meaning.
pub(super) fn segment_crossings(input: [&[f64]; 8], out: Output, left: &mut [u64], earth: &Earth) {
    left.fill(0);
    let [lat, lon, s_g, s_r] = out;
    for column in [&mut *lat, &mut *lon, &mut *s_g, &mut *s_r] {
        column.fill(f64::NAN);
    }
    let one = input[0].len() == 1;
    let kernel = SegmentsKernel {
        input,
        out: [lat, lon, s_g, s_r],
        left,
        earth,
    };
    if one {
        dispatch_mixed_single(kernel);
    } else {
        dispatch_mixed(kernel);
    }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use super::*;
    use crate::geodesic::scalar::geodesic_direct_scalar;
    use crate::geometry::lanes::testing::Random;
    use crate::rhumb::scalar::rhumb_direct_ellipsoid_scalar;
    use crate::simd::CpuIsa;
    use crate::simd::single::dispatch_mixed_isa;

    const ISAS: [CpuIsa; 4] = [
        CpuIsa::Scalar,
        CpuIsa::Neon,
        CpuIsa::Avx2Fma,
        CpuIsa::Avx512,
    ];

    /// The results of a list and the pairs that are left over.
    type List = (Vec<[f64; 4]>, Vec<bool>);

    fn columns<const W: usize>(pairs: &[[f64; W]]) -> [Vec<f64>; W] {
        core::array::from_fn(|k| pairs.iter().map(|pair| pair[k]).collect())
    }

    fn rows(out: &[Vec<f64>; 4], left: &[u64], n: usize) -> List {
        (
            (0..n).map(|i| out.each_ref().map(|x| x[i])).collect(),
            (0..n).map(|i| left[i / 64] >> (i % 64) & 1 == 1).collect(),
        )
    }

    /// The same pairs are certain everywhere, and their results have the same bits.
    fn assert_same(a: &List, b: &List, name: &str) {
        let bits = |x: &[f64; 4]| x.map(|x| if x.is_nan() { u64::MAX } else { x.to_bits() });
        for i in 0..a.0.len() {
            assert_eq!(a.1[i], b.1[i], "{name}, pair {i}");
            assert!(a.1[i] || bits(&a.0[i]) == bits(&b.0[i]), "{name}, pair {i}");
        }
    }

    /// Any lines, and lines that are difficult: almost tangent ones, starts that are almost on the other
    /// line, and crossings next to the place opposite to the start.
    fn lines(count: usize) -> Vec<[f64; 6]> {
        let ell = &crate::ellipsoid::EllipsoidParams::WGS84;
        let random = &mut Random(7);
        let mut all = Vec::new();
        while all.len() < count {
            let mut one: [f64; 6] =
                [89.0, 180.0, 180.0, 89.0, 180.0, 180.0].map(|x| random.between(-x, x));
            let small = 10f64.powf(random.between(-9.0, 0.0)) * random.between(-1.0, 1.0);
            let length = 10f64.powf(random.between(-3.0, 7.3));
            match all.len() % 6 {
                0 => {
                    let [lat, lon, azi, ..] = one;
                    let (lat, lon, azi) = geodesic_direct_scalar(lat, lon, azi, length);
                    let azi = azi + small;
                    let (lat, lon) = rhumb_direct_ellipsoid_scalar(lat, lon, azi, 1e6, ell);
                    (one[3], one[4], one[5]) = (lat, lon, azi);
                }
                1 => (one[3], one[4]) = (one[0] + small, one[1] + small),
                2 => {
                    let [lat, lon, azi, ..] = one;
                    let half = 20_003_931.0 + 1e4 * small;
                    let (lat, lon, _) = geodesic_direct_scalar(lat, lon, azi, half);
                    let azi = one[5];
                    let (lat, lon) = rhumb_direct_ellipsoid_scalar(lat, lon, azi, length, ell);
                    (one[3], one[4]) = (lat, lon);
                }
                3 => one[5] = 90.0 + 10.0 * small,
                4 => one[2] = 10.0 * small,
                _ => {}
            }
            if one.iter().all(|x| x.is_finite()) {
                all.push(one);
            }
        }
        // Special lines and coordinates that are not valid
        for i in 0..6 {
            for value in [0.0, 90.0, -90.0, 180.0, 90.1, 1e7, f64::NAN, f64::INFINITY] {
                let mut one = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
                one[i] = value;
                all.push(one);
            }
        }
        all
    }

    #[test]
    fn closest_crossings_have_the_same_bits_everywhere() {
        let pairs = lines(if cfg!(miri) { 60 } else { 6000 });
        let earth = &Earth::WGS84;
        let columns = columns(&pairs);
        let list = |n: usize| {
            let mut out = [(); 4].map(|()| std::vec![0.0; n]);
            let mut left = std::vec![0; n.div_ceil(64)];
            closest_crossings(
                columns.each_ref().map(|column| &column[..n]),
                out.each_mut().map(|column| &mut column[..]),
                &mut left,
                earth,
            );
            rows(&out, &left, n)
        };
        let all = list(pairs.len());
        for isa in ISAS {
            // Whole blocks of all vectors
            let n = pairs.len() / WIDEST * WIDEST;
            let mut out = [(); 4].map(|()| std::vec![0.0; n]);
            let mut left = std::vec![0; n.div_ceil(64)];
            let kernel = ClosestKernel::<VECTORS> {
                input: columns.each_ref().map(|column| &column[..n]),
                out: out.each_mut().map(|column| &mut column[..]),
                left: &mut left,
                earth,
            };
            dispatch_mixed_isa(isa, kernel);
            let part = (all.0[..n].to_vec(), all.1[..n].to_vec());
            assert_same(&part, &rows(&out, &left, n), isa.as_str());
        }
        for n in [1, 2, 31, 33, 100] {
            let part = (all.0[..n].to_vec(), all.1[..n].to_vec());
            assert_same(&part, &list(n), "part");
        }
        let mut one_by_one = (Vec::new(), Vec::new());
        for pair in &pairs {
            let mut out = [[0.0]; 4];
            let mut left = [0];
            closest_crossings(
                pair.each_ref().map(core::slice::from_ref),
                out.each_mut().map(|x| &mut x[..]),
                &mut left,
                earth,
            );
            one_by_one.0.push(out.map(|x| x[0]));
            one_by_one.1.push(left == [1]);
        }
        assert_same(&all, &one_by_one, "single pairs");
        // Nearly all pairs of random lines are certain
        let rest = (5..pairs.len() - 48)
            .step_by(6)
            .filter(|&i| all.1[i])
            .count();
        assert!(rest * 50 <= pairs.len() / 6, "{rest} pairs left over");
    }

    /// Single precision misses this crossing because the geodesic is almost parallel to the loxodrome
    /// at the equator. The place that it finds instead is next to a crossing that is farther away.
    #[test]
    fn a_wrong_guess_does_not_count() {
        let pair = [
            -58.7897543223444,
            -38.81429524758778,
            1.0832896655635045,
            -39.97755754604952,
            -38.35958024343566,
            -179.4385613899357,
        ];
        let mut out = [[0.0]; 4];
        let mut left = [0];
        closest_crossings(
            pair.each_ref().map(core::slice::from_ref),
            out.each_mut().map(|x| &mut x[..]),
            &mut left,
            &Earth::WGS84,
        );
        let cost = out[2][0].abs() + out[3][0].abs();
        assert!(
            left == [1] || (cost - 2_092_460.489).abs() < 1e-2,
            "{out:?}"
        );
    }

    #[test]
    fn segments_have_the_same_bits_everywhere() {
        let random = &mut Random(9);
        let mut pairs: Vec<[f64; 8]> = Vec::new();
        for i in 0..if cfg!(miri) { 60 } else { 6000 } {
            let (lat, lon) = (random.between(-85.0, 85.0), random.between(-180.0, 180.0));
            let size = [4.0, 0.01, 180.0][i % 3];
            pairs.push(core::array::from_fn(|k| {
                let shift = random.between(-size, size);
                match k % 2 {
                    0 if size > 90.0 => 0.5 * shift,
                    0 => lat + shift,
                    _ => lon + shift,
                }
            }));
            if i % 5 == 0 {
                // A common end
                let pair = pairs.last_mut().unwrap();
                (pair[6], pair[7]) = (pair[2], pair[3] + 360.0 * (i % 2) as f64);
            }
        }
        for i in 0..8 {
            for value in [0.0, 90.0, -90.0, 180.0, 90.1, 1e7, f64::NAN, f64::INFINITY] {
                let mut one = [10.0, 20.0, 12.0, 24.0, 9.0, 22.0, 13.0, 21.0];
                one[i] = value;
                pairs.push(one);
            }
        }
        let earth = &Earth::WGS84;
        let columns = columns(&pairs);
        let on = |isa: Option<CpuIsa>, from: usize, n: usize| {
            let input = columns.each_ref().map(|column| &column[from..from + n]);
            let mut out = [(); 4].map(|()| std::vec![f64::NAN; n]);
            let mut left = std::vec![0; n.div_ceil(64)];
            let to = out.each_mut().map(|column| &mut column[..]);
            if let Some(isa) = isa {
                let kernel = SegmentsKernel {
                    input,
                    out: to,
                    left: &mut left,
                    earth,
                };
                dispatch_mixed_isa(isa, kernel);
            } else {
                segment_crossings(input, to, &mut left, earth);
            }
            rows(&out, &left, n)
        };
        let all = on(None, 0, pairs.len());
        for isa in ISAS {
            for n in [1, 13, 100, pairs.len()] {
                let part = (all.0[..n].to_vec(), all.1[..n].to_vec());
                assert_same(&part, &on(Some(isa), 0, n), isa.as_str());
            }
        }
        for i in 0..pairs.len() {
            let part = (all.0[i..=i].to_vec(), all.1[i..=i].to_vec());
            assert_same(&part, &on(None, i, 1), "single pair");
        }
        let hits = all.0.iter().filter(|x| !x[0].is_nan()).count();
        assert!(hits * 10 > pairs.len(), "{hits} crossings");
        // A common end is reported with the given coordinates, which is the task of the full solver
        for i in (0..pairs.len().min(6000)).step_by(5).filter(|i| i % 3 < 2) {
            assert!(all.1[i], "{:?}", pairs[i]);
        }
    }

    /// Crossings close to the start of a loxodrome that is almost parallel to the geodesic. The step in
    /// single precision is long there, and its two last approximations agree by chance.
    #[test]
    fn difficult_crossings_of_segments_are_not_lost() {
        let pairs = [
            [
                62.87055989365384,
                60.610668218895086,
                22.125864953705882,
                -68.84816156528706,
                70.57466234003175,
                24.699552600985427,
                70.57043012771045,
                24.70046031967363,
            ],
            [
                14.786348437157097,
                35.803091388973584,
                26.46330878860234,
                -126.57564937313686,
                67.80897295939046,
                -60.78637306103405,
                67.83175410022912,
                -60.77626690795958,
            ],
            [
                -76.90206806071556,
                -139.41647435798959,
                -35.62207185614448,
                -18.98108368131672,
                -79.38772204649648,
                -113.36211939201108,
                -82.13388183582396,
                -105.03395070273575,
            ],
            [
                -38.51752053493331,
                -43.48045306529309,
                -66.57733521387337,
                82.42964385651734,
                -63.86259093133139,
                -21.210715157818385,
                -58.473916503506985,
                -11.47616105253448,
            ],
            [
                -69.11857075802405,
                -130.43605341363357,
                -58.261980861455484,
                -13.38856694400877,
                -75.9184624925802,
                -93.82576388516969,
                -76.26830863910199,
                -93.04058961645325,
            ],
            // A loxodrome with a bearing of 135 degrees, along which both coordinates change alike
            [
                7.517428202448985,
                -55.839373378623506,
                7.51741786739701,
                -55.83938974697499,
                7.51742770593321,
                -55.839375387996085,
                7.517407200026166,
                -55.83935484042572,
            ],
        ];
        let from_start = [
            6.484072, 3.136783, 10.747558, 126.353121, 1.929479, 0.073974,
        ];
        let earth = &Earth::WGS84;
        let columns = columns(&pairs);
        let mut out = [(); 4].map(|()| std::vec![f64::NAN; pairs.len()]);
        let mut left = [0];
        segment_crossings(
            columns.each_ref().map(|column| &column[..]),
            out.each_mut().map(|column| &mut column[..]),
            &mut left,
            earth,
        );
        for i in 0..pairs.len() {
            let found = (out[3][i] - from_start[i]).abs() < 1e-5;
            assert!(found || left[0] >> i & 1 == 1, "{:?}", pairs[i]);
        }
    }
}
