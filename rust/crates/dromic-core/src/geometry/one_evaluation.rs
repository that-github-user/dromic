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
//! seven in a thousand random ones, are left to the solver of [`super::lockstep`], and so are special
//! lines: meridians, the equator, and lines next to a contact.
//!
//! `paper/margin_bound.py` proves the bounds of the errors of single precision for lines, and Theorem 18
//! in `docs/derivation.md` shows that no closer crossing is missed. [`super::parallels`] treats
//! loxodromes close to a parallel, and [`super::mixed_segments`] segments.
//!
//! The operations are the same for all instruction sets, for all block sizes and for single pairs, and
//! so are the results, bit for bit.

use core::f32::consts::{FRAC_2_PI, FRAC_PI_2};
use core::f64::consts::TAU;

use super::evaluation::{Crossing, Earth, Lines, STEP, Sheet, evaluate};
use super::guess::{self, COST_ERROR, Candidate, PIECES, STEEPEST, Search, Shared, search, solve};
use super::parallels::parallel_crossings;
use super::segment_pairs::TURNS;
use crate::simd::math::DEG2RAD_HI;
use crate::simd::single::{
    MixedKernel, MixedStage, SimdF32, SimdMixed, WIDEST_SINGLE, dispatch_mixed,
    dispatch_mixed_single,
};

/// Vectors in single precision per block, and the largest number of pairs in them.
const VECTORS: usize = 2;
const WIDEST: usize = VECTORS * WIDEST_SINGLE;
/// Margin of the costs for the crossings that are computed as well, for each unit of the cost plus
/// `1 + 1 / |cos(alpha_r)|`.
const COST_MARGIN: f32 = 2.0 * COST_ERROR;
/// Steps (rad) up to this one are repeated from their result.
pub(super) const REPEATED: f64 = 0.05;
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
    /// Smallest cost that this crossing can have.
    least: [f32; WIDEST],
    /// Smallest cost of all other crossings.
    next: [f32; WIDEST],
}

impl Best {
    /// Compares a crossing with the best one of its pair. `bound` is the smallest cost on its piece. If
    /// the error of the crossing is not known, only this bound counts.
    #[inline(always)]
    fn offer(&mut self, pair: usize, [cost, arc, gap, error]: [f32; 4], bound: f32) {
        let known = error <= f32::MAX;
        let mut other = bound.max(cost - error);
        let unknown = self.error[pair] > f32::MAX;
        if known && (unknown || cost < self.cost[pair]) {
            core::mem::swap(&mut other, &mut self.least[pair]);
            self.cost[pair] = cost;
            self.arc[pair] = arc;
            self.gap[pair] = gap;
            self.error[pair] = error;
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
    bound: [f32; WIDEST],
}

impl Queue {
    /// Takes the lanes of a candidate whose bits are set in `open`.
    #[inline(always)]
    fn push<F: SimdF32>(
        &mut self,
        candidate: &Candidate<F>,
        bound: F,
        first: usize,
        mut open: u32,
    ) {
        if open == 0 {
            return;
        }
        let mut rows = [[0.0; WIDEST_SINGLE]; 4];
        candidate.place.store(&mut rows[0]);
        candidate.sheet.store(&mut rows[1]);
        candidate.before.store(&mut rows[2]);
        bound.store(&mut rows[3]);
        while open != 0 {
            let lane = open.trailing_zeros() as usize % WIDEST_SINGLE;
            open &= open - 1;
            let i = self.len % WIDEST;
            self.pair[i] = (first + lane) as u32;
            self.place[i] = rows[0][lane];
            self.sheet[i] = rows[1][lane];
            self.before[i] = rows[2][lane];
            self.bound[i] = rows[3][lane];
            self.len += 1;
        }
    }

    /// The first lanes of the queue: their pairs, bounds, and candidates.
    #[inline(always)]
    fn front<F: SimdF32>(&self) -> ([u32; WIDEST_SINGLE], [f32; WIDEST_SINGLE], Candidate<F>) {
        let mut pairs = [0; WIDEST_SINGLE];
        pairs.copy_from_slice(&self.pair[..WIDEST_SINGLE]);
        let mut bounds = [0.0; WIDEST_SINGLE];
        bounds.copy_from_slice(&self.bound[..WIDEST_SINGLE]);
        let candidate = Candidate {
            place: F::load(&self.place),
            sheet: F::load(&self.sheet),
            before: F::load(&self.before),
        };
        (pairs, bounds, candidate)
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
            self.bound.copy_within(lanes..2 * lanes, 0);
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
            least: [0.0; WIDEST],
            next: [0.0; WIDEST],
        };
        let mut queue = Queue {
            len: 0,
            pair: [0; WIDEST],
            place: [0.0; WIDEST],
            sheet: [0.0; WIDEST],
            before: [0.0; WIDEST],
            bound: [0.0; WIDEST],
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
        let (first, usual) = lines::<S>(&self.input, at, STEEPEST, self.earth);
        let (mut pairs, mut usuals) = ([first; 4], [usual; 4]);
        let mut any = S::any_true(usual);
        let mut i = 1;
        while i < V * S::HALVES {
            (pairs[i], usuals[i]) =
                lines::<S>(&self.input, at + i * S::LANES, STEEPEST, self.earth);
            any |= S::any_true(usuals[i]);
            i += 1;
        }
        if !any {
            return 0;
        }

        // The most promising piece of every pair
        struct SearchStage<'a, S: SimdMixed>(&'a [Lines<S>; 4], usize, &'a guess::Rough);
        impl<S: SimdMixed> MixedStage<S> for SearchStage<'_, S> {
            type Output = Search<S::Single>;

            #[inline(always)]
            fn run(self) -> Search<S::Single> {
                search(&single(self.0, self.1), self.2)
            }
        }
        let first = S::stage(SearchStage(&pairs, 0, rough));
        let second = if V > 1 {
            S::stage(SearchStage(&pairs, 1, rough))
        } else {
            first
        };
        let searches = [first, second];
        let mut limits = [<S::Single as SimdF32>::splat(0.0); VECTORS];
        struct FirstStage<'a, S: SimdMixed>(
            &'a Search<S::Single>,
            usize,
            &'a mut Best,
            &'a guess::Rough,
        );
        impl<S: SimdMixed> MixedStage<S> for FirstStage<'_, S> {
            type Output = S::Single;

            #[inline(always)]
            fn run(self) -> S::Single {
                first_crossing(self.0, self.1, self.2, self.3)
            }
        }
        let mut v = 0;
        while v < V {
            limits[v] = S::stage(FirstStage(&searches[v], v * lanes, best, rough));
            v += 1;
        }

        // All others that can be closer, from all pairs together
        struct SolveStage<'a, S: SimdMixed>(
            &'a Shared<S::Single>,
            &'a Candidate<S::Single>,
            &'a guess::Rough,
        );
        impl<S: SimdMixed> MixedStage<S> for SolveStage<'_, S> {
            type Output = guess::Guess<S::Single>;

            #[inline(always)]
            fn run(self) -> guess::Guess<S::Single> {
                solve(self.0, self.1, self.2)
            }
        }
        let mut group = 0;
        loop {
            let last = group == V * PIECES;
            if !last {
                let (v, piece) = (group / PIECES, group % PIECES);
                let open = open_lanes(&searches[v], piece, limits[v]);
                let bound = searches[v].bounds[piece];
                queue.push(&searches[v].pieces[piece], bound, v * lanes, open);
            }
            while queue.len >= lanes || last && queue.len > 0 {
                let (places, bounds, candidate) = queue.front();
                let index = <S::Single as SimdF32>::index(&places);
                let shared = Shared::pick(&searches[0].shared, &searches[1].shared, index);
                let guess = S::stage(SolveStage(&shared, &candidate, rough));
                let mut rows = [[0.0; WIDEST_SINGLE]; 4];
                guess.cost.store(&mut rows[0]);
                guess.arc.store(&mut rows[1]);
                guess.gap.store(&mut rows[2]);
                guess.error.store(&mut rows[3]);
                let mut i = 0;
                while i < queue.len.min(lanes) {
                    let values = [rows[0][i], rows[1][i], rows[2][i], rows[3][i]];
                    best.offer(places[i] as usize % WIDEST, values, bounds[i]);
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
            let gap = S::widen(gap, half) * l.cos_r * S::splat(1.0).copysign(l.geodesic.east);
            let sheet = Sheet {
                slope: S::widen(slope, half).copysign(l.sin_r * l.cos_r),
                about: S::splat(0.0),
            };
            let (x, good) = evaluated(l, (q, r), gap, &sheet, safe, self.earth);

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

/// The lines `lat_g, lon_g, azi_g, lat_r, lon_r, azi_r` of a vector of pairs, and the lanes that single
/// precision can treat. `steepest` is the largest `|tan(alpha_r)|`.
#[inline(always)]
pub(super) fn lines<S: SimdMixed>(
    input: &[&[f64]; 6],
    at: usize,
    steepest: f32,
    earth: &Earth,
) -> (Lines<S>, S::Mask) {
    let mut x = [S::splat(0.0); 6];
    let mut i = 0;
    while i < 6 {
        x[i] = S::load_unaligned(&input[i][at..]);
        i += 1;
    }
    let lines = Lines::new(&x, earth);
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
    let height = lines.cos_r.abs() * S::splat(steepest as f64);
    let usual = S::mask_and(usual, lines.sin_r.abs().cmp_le(height));
    (lines, usual)
}

/// The crossing next to the arc `q pi / 2 + r`, and the lanes with a small enough step. If this is false
/// for one of the lanes `needed`, the evaluation is repeated from its result. `gap` is the distance of
/// `E` from its value at the closest turning arc, whose sign is that of the rate of `E` at the crossing.
#[inline(always)]
pub(super) fn evaluated<S: SimdMixed>(
    l: &Lines<S>,
    (q, r): (S, S),
    gap: S,
    sheet: &Sheet<S>,
    needed: S::Mask,
    earth: &Earth,
) -> (Crossing<S>, S::Mask) {
    let x = evaluate(l, (q, r), sheet, STEP, earth);
    let good = counts(&x, gap);
    if !S::any_true(S::mask_andnot(needed, good)) {
        return (x, good);
    }
    let again = S::mask_andnot(x.step.abs().cmp_le(S::splat(REPEATED)), good);
    let to = S::widen(S::narrow([r + x.step; 2]), 0);
    let y = evaluate(l, (q, S::select(again, to, r)), sheet, STEP, earth);
    // Far from the crossing, `E` can be closer to zero for another turn of the loxodrome. Both longitudes
    // lie between `-pi` and `pi`, and the step changes them by less than `pi`
    let round = ((y.around - x.around) * S::splat(1.0 / TAU)).round_ties_even();
    let same = S::mask_and(again, y.turns.cmp_eq(x.turns + round));
    let good = S::mask_or(good, S::mask_and(same, counts(&y, gap)));
    (y.or(x, again), good)
}

/// The difference of two squares.
#[inline(always)]
pub(super) fn squares<S: SimdMixed>(x: S, y: S) -> S {
    let (x, y) = (x.abs(), y.abs());
    (x - y) * (x + y)
}

/// The lines of the vector `v` in single precision.
#[inline(always)]
pub(super) fn single<S: SimdMixed>(pairs: &[Lines<S>; 4], v: usize) -> guess::Lines<S::Single> {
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
    found
        .bound
        .max(guess.cost - error)
        .store(&mut best.least[at..]);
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

/// Whether a step counts, and the crossing lies on the right side of the next turning arc.
#[inline(always)]
fn counts<S: SimdMixed>(x: &Crossing<S>, gap: S) -> S::Mask {
    S::mask_and(x.good, (x.rate * gap).cmp_gt(S::splat(0.0)))
}

/// Computes the closest crossings of the pairs `lat_g, lon_g, azi_g, lat_r, lon_r, azi_r`. Those whose
/// bits in `left` are set are left over, and their results have no meaning.
pub(super) fn closest_crossings(
    input: [&[f64]; 6],
    mut out: Output,
    left: &mut [u64],
    earth: &Earth,
) {
    left.fill(0);
    if input[0].len() == 1 {
        dispatch_mixed_single(ClosestKernel::<1> {
            input,
            out: out.each_mut().map(|column| &mut column[..]),
            left,
            earth,
        });
    } else {
        closest_in_blocks(input, &mut out, left, earth);
    }
    if left.iter().any(|&bits| bits != 0) {
        parallel_crossings(input, &mut out, left, earth);
    }
}

/// The same for all pairs whose loxodrome is not close to a parallel.
fn closest_in_blocks(input: [&[f64]; 6], out: &mut Output, left: &mut [u64], earth: &Earth) {
    let n = input[0].len();
    let block = dispatch_mixed(ClosestKernel::<VECTORS> {
        input,
        out: out.each_mut().map(|column| &mut column[..]),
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
    for (column, result) in out.iter_mut().zip(&results) {
        column[whole..n].copy_from_slice(&result[..n - whole]);
    }
    left[whole / 64] |= (rest[0] & ((1 << (n - whole)) - 1)) << (whole % 64);
}

/// Lists of lines, and comparisons of results bit for bit.
#[cfg(test)]
pub(super) mod testing {
    use std::vec::Vec;

    use crate::geodesic::scalar::geodesic_direct_scalar;
    use crate::geometry::lanes::testing::Random;
    use crate::rhumb::scalar::rhumb_direct_ellipsoid_scalar;
    use crate::simd::CpuIsa;

    pub(in crate::geometry) const ISAS: [CpuIsa; 4] = [
        CpuIsa::Scalar,
        CpuIsa::Neon,
        CpuIsa::Avx2Fma,
        CpuIsa::Avx512,
    ];

    /// The results of a list and the pairs that are left over.
    pub(in crate::geometry) type List = (Vec<[f64; 4]>, Vec<bool>);

    pub(in crate::geometry) fn columns<const W: usize>(pairs: &[[f64; W]]) -> [Vec<f64>; W] {
        core::array::from_fn(|k| pairs.iter().map(|pair| pair[k]).collect())
    }

    pub(in crate::geometry) fn rows(out: &[Vec<f64>; 4], left: &[u64], n: usize) -> List {
        (
            (0..n).map(|i| out.each_ref().map(|x| x[i])).collect(),
            (0..n).map(|i| left[i / 64] >> (i % 64) & 1 == 1).collect(),
        )
    }

    /// The same pairs are certain everywhere, and their results have the same bits.
    pub(in crate::geometry) fn assert_same(a: &List, b: &List, name: &str) {
        let bits = |x: &[f64; 4]| x.map(|x| if x.is_nan() { u64::MAX } else { x.to_bits() });
        for i in 0..a.0.len() {
            assert_eq!(a.1[i], b.1[i], "{name}, pair {i}");
            assert!(a.1[i] || bits(&a.0[i]) == bits(&b.0[i]), "{name}, pair {i}");
        }
    }

    /// Any lines, and lines that are difficult: almost tangent ones, starts that are almost on the other
    /// line, and crossings next to the place opposite to the start.
    pub(in crate::geometry) fn difficult_lines(count: usize) -> Vec<[f64; 6]> {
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
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use super::testing::{ISAS, assert_same, columns, difficult_lines, rows};
    use super::*;
    use crate::simd::single::dispatch_mixed_isa;

    #[test]
    fn closest_crossings_have_the_same_bits_everywhere() {
        let pairs = difficult_lines(if cfg!(miri) { 60 } else { 6000 });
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
            parallel_crossings(
                columns.each_ref().map(|column| &column[..n]),
                &mut out.each_mut().map(|column| &mut column[..]),
                &mut left,
                earth,
            );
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
}
