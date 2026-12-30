//! The first crossing of a geodesic and a loxodrome ahead of a place on the geodesic, with one
//! evaluation in double precision.
//!
//! Along the geodesic the number `K` of turns of the loxodrome ([`super::guess`]) changes its direction
//! only where both lines have the same azimuth, up to half a turn. This happens at most twice in a
//! revolution. If the geodesic runs eastward, `K` falls on the short piece between two such turning arcs
//! on both sides of a node, and rises everywhere else. In a whole revolution it grows by `1 - excess`,
//! where `0 <= excess <= f`.
//!
//! The next crossing is the first integer that `K` reaches. It is therefore the first integer from the
//! beginning of the piece that contains the place, of the next piece, or of the one after that (Theorems
//! 13 and 23 in `docs/derivation.md`). The third piece ends at the next turning arc, so the three
//! together cover more than a revolution. If `K` never turns, there is only one piece without an end.
//!
//! Single precision decides which integer comes first, and where. Next to an integer it cannot decide
//! whether the crossing lies ahead or behind. Then a second evaluation computes this crossing, and its
//! length decides. The usual reason is a query that starts at the result of another one.
//!
//! The bound of the error of `K` at the start of the query must be at most 0.05. Loxodromes within about
//! 0.005 degrees of a parallel therefore go to the full solver, and parallels to [`super::parallels`].

use core::f32::consts::{FRAC_1_PI, FRAC_2_PI, FRAC_PI_2, PI, TAU};

use super::evaluation::{self, Crossing, Earth, Sheet};
use super::guess::{Frame, Given, Lines, Rough, SHEET_ERROR, spot};
use super::one_evaluation::{Output, evaluated, lines, single};
use super::parallels::next_parallel_crossings;
use super::rhumb_geodesic::NEXT_BOUND_TOL_M;
use crate::simd::single::{
    MixedKernel, MixedStage, SimdF32, SimdMixed, WIDEST_SINGLE, dispatch_mixed,
    dispatch_mixed_single,
};

/// `1 / (2 pi)`.
const FRAC_1_TAU: f32 = 0.159_154_94;
/// Rounding error of `K` at the given place because of its arc, for each unit of
/// `(1 + |tan(alpha_r)|) / cos(beta)`.
const PLACE_ERROR: f32 = 1e-6;
/// Largest rounding error of `K` at the given place.
const CERTAIN: f32 = 0.05;
/// Largest `|tan(alpha_r)|`.
const STEEPEST: f32 = 2e4;
/// Largest distance of the given place from the start (rad).
const FARTHEST: f64 = 100.0;
/// Distance (m) of a crossing from the given place below which the full solver decides whether it lies
/// ahead, and its increase for each meter of both lengths.
const EDGE: [f64; 2] = [1e-5, 1e-12];

/// The next crossing in single precision. Places are quarter turns from the start of the geodesic and a
/// rest.
pub(super) struct Ahead<F: SimdF32> {
    /// The next crossing, or the one behind it if the given place lies next to a crossing.
    pub(super) place: (F, F),
    /// Distance in `2 pi K` from the value at the closest turning arc, for each unit of the numbers
    /// `unit` of [`confirmed`], and negative where `K` falls.
    pub(super) gap: F,
    /// Whether rounding errors cannot change this result.
    pub(super) sure: F::Mask,
    /// The given place, whether it lies next to a crossing, and its distance as above. This crossing
    /// counts only if `sure` is true as well.
    pub(super) from: (F, F),
    pub(super) near: F::Mask,
    pub(super) from_gap: F,
    /// `|tan(alpha_r)|`, or 0 for a parallel.
    pub(super) slope: F,
}

/// Finds the first crossing ahead of the place whose length, divided by the mean length of a radian of
/// the arc, is `reach` plus `rounds` whole revolutions.
#[inline(always)]
fn ahead<F: SimdF32>(lines: &Lines<F>, reach: F, rounds: F, rough: &Rough) -> Ahead<F> {
    let (zero, half, one, two) = (F::splat(0.0), F::splat(0.5), F::splat(1.0), F::splat(2.0));
    let (pi, tau) = (F::splat(PI), F::splat(TAU));
    let (per_pi, per_tau) = (F::splat(FRAC_1_PI), F::splat(FRAC_1_TAU));
    let frame = Frame::new(lines, rough);
    let Frame {
        slope,
        sense,
        excess,
        turning,
        x_c,
        near,
        half_turn,
        ..
    } = frame;

    // Whole revolutions change `2 pi K` by an integer and by `excess`
    let turns = (tau * rounds).fnmadd(excess, frame.turns);
    let per_length = one / frame.length;
    let y = frame.l_1.fma(per_length, reach);
    let Given { x, per_cos, value } = Given::new(&frame, y, per_length, turns, rough);

    // The short piece around the node `p pi` that lies ahead or contains the place
    let first = F::select(one.copysign(sense).cmp_ge(zero), zero, one);
    let p = two * ((x * per_pi - first) * half).round() + first;
    let v = p.fnmadd(pi, x);
    let past = F::and(turning, v.cmp_ge(x_c));
    let p = F::select(past, p + two, p);
    let falls = F::and(F::and(turning, v.cmp_ge(-x_c)), F::not(past));

    // `2 pi K` at the turning arcs around the place and behind it
    let revolution = two * half_turn;
    let at_node = p.fma(half_turn, turns);
    let (top, bottom) = (at_node - near, at_node + near);
    let last = F::select(falls, top, bottom - revolution);
    let end_1 = F::select(
        turning,
        F::select(falls, bottom, top),
        F::splat(f32::INFINITY),
    );
    let end_2 = F::select(falls, top + revolution, bottom);
    let end_3 = F::select(falls, bottom, top) + revolution;

    // The first integers on the three pieces, in the direction of each of them. If a piece ends before
    // the first integer `n` that lies ahead, `K` turns between `n - 1` and `n`, so the next piece reaches
    // `n - 1` first, and the one after it `n` again (Theorem 23 in `docs/derivation.md`). The values at
    // the turning arcs would give the same integers, but only up to their rounding errors
    let down = F::select(falls, -zero, zero);
    let up = -down;
    let error = F::splat(SHEET_ERROR) * frame.noise;
    let start_error = F::splat(PLACE_ERROR).fma(per_cos * (slope + one), error);
    let start = (value * per_tau).flip(down);
    let next = start.round();
    let close = (start - next).abs().cmp_le(start_error);
    let n_1 = F::select(close, next + one, start.ceil());
    let n_2 = one - n_1;
    let n_3 = n_1;
    let to_1 = (end_1 * per_tau).flip(down);
    let to_2 = (end_2 * per_tau).flip(up);
    let to_3 = (end_3 * per_tau).flip(down);
    let hit_1 = n_1.cmp_le(to_1);
    let hit_2 = n_2.cmp_le(to_2);
    let hit_3 = n_3.cmp_le(to_3);
    let missed_1 = n_1.cmp_gt(to_1 + error);
    let missed_2 = n_2.cmp_gt(to_2 + error);
    let sure = F::or(hit_2, F::and(missed_2, hit_3));
    let sure = F::or(hit_1, F::and(missed_1, sure));

    // The crossing, on a piece around a vertex or around a node
    let sheet = F::select(hit_2, n_2.flip(up), n_3.flip(down));
    let sheet = F::select(hit_1, n_1.flip(down), sheet);
    let flat = F::xor(falls, F::or(hit_1, F::not(hit_2)));
    let shift = F::select(falls, one, zero);
    let node = F::select(hit_2, p + shift, p + one + shift);
    let node = F::select(hit_1, p - one + shift, node);
    let target = tau * sheet;
    let i = ((target - turns) / half_turn).floor();
    let i = F::select(turning, i.max(node - one).min(node), i);
    let i = F::select(flat, i, node);
    let whole = (half * i).floor();
    let place = two.fnmadd(whole, F::select(flat, i + half, i));
    let shared = frame.shared(turns, rough);
    let to = spot(&shared, place, whole.fnmadd(revolution, target), rough);

    // Next to a turning arc a crossing next to the given place has a partner on the other side of the arc.
    // Farther away than all errors together, this crossing lies on the same piece as the place
    let gap = (value - end_1).abs().min((value - last).abs());
    let gap = F::select(turning, gap, one);
    let clear = gap.cmp_ge(F::splat(2.0 * TAU) * start_error);
    let sure = F::and(sure, start_error.cmp_le(F::splat(CERTAIN)));
    let sure = F::and(sure, F::or(clear, F::not(close)));
    Ahead {
        place: quarters(to.x - frame.x_1, rounds + whole),
        gap: to.gap,
        sure: F::and(sure, to.known),
        from: quarters(x - frame.x_1, rounds),
        near: close,
        from_gap: F::select(falls, -gap, gap),
        slope,
    }
}

/// Splits an arc with `rounds` more revolutions into quarter turns and a rest.
#[inline(always)]
pub(super) fn quarters<F: SimdF32>(arc: F, rounds: F) -> (F, F) {
    let q = (arc * F::splat(FRAC_2_PI)).round();
    let r = q.fnmadd(F::splat(FRAC_PI_2), arc);
    (F::splat(4.0).fma(rounds, q), r)
}

/// One half of the lanes of a place.
#[inline(always)]
fn widened<S: SimdMixed>((q, r): (S::Single, S::Single), half: usize) -> (S, S) {
    (S::widen(q, half), S::widen(r, half))
}

/// Whole revolutions of the geodesic up to the length `from`, and the rest of this length, divided by
/// the mean length of a radian of the arc. The mask is true if this is not too far away.
#[inline(always)]
pub(super) fn revolutions<S: SimdMixed>(
    l: &evaluation::Lines<S>,
    from: S,
    earth: &Earth,
) -> (S, S, S::Mask) {
    let (one, tau) = (S::splat(1.0), core::f64::consts::TAU);
    // The reciprocal of the mean length of a radian in units of the polar radius
    let e2 = earth.inverse.e2;
    let east = l.geodesic.east;
    let k = S::splat(e2 / (1.0 - e2)) * east.fnmadd(east, one);
    let c = S::splat(-15.0 / 256.0).fma(k, S::splat(7.0 / 64.0));
    let per_radian = c.fma(k, S::splat(-0.25)).fma(k, one);
    let arc = from * S::splat(earth.per_b) * per_radian;
    let rounds = (arc * S::splat(1.0 / tau)).round_ties_even();
    let reach = rounds.fnmadd(S::splat(tau), arc);
    (rounds, reach, arc.abs().cmp_le(S::splat(FARTHEST)))
}

/// The first crossing at or behind the length `from` in one half of the lanes, and whether it is
/// certain. `unit` is the factor between [`Ahead::gap`] and the distance on the Mercator map, whose sign
/// is that of the rate of this distance where `K` rises.
#[inline(always)]
pub(super) fn confirmed<S: SimdMixed>(
    l: &evaluation::Lines<S>,
    found: &Ahead<S::Single>,
    half: usize,
    unit: S,
    from: S,
    usual: S::Mask,
    earth: &Earth,
) -> (Crossing<S>, S::Mask) {
    let sheet = Sheet {
        slope: S::widen(found.slope, half).copysign(l.sin_r * l.cos_r),
        about: S::splat(0.0),
    };
    let safe = S::mask_and(S::widen_mask(found.sure, half), usual);
    let near = S::mask_and(S::widen_mask(found.near, half), safe);
    let gap = S::widen(found.gap, half) * unit;
    let (x, good) = evaluated(l, widened(found.place, half), gap, &sheet, safe, earth);
    let ahead = (x.s_g - from).cmp_ge(edge(&x));
    let sure = S::mask_and(S::mask_and(good, safe), ahead);
    if !S::any_true(near) {
        return (x, sure);
    }

    // The crossing next to the given place counts if it lies there or ahead
    let gap = S::widen(found.from_gap, half) * unit;
    let (mut y, good) = evaluated(l, widened(found.from, half), gap, &sheet, near, earth);
    let way = y.s_g - from;
    let edge = edge(&y);
    let here = way.abs().cmp_le(S::splat(NEXT_BOUND_TOL_M));
    y.s_g = S::select(here, y.s_g.max(from) + S::splat(0.0), y.s_g);
    let good = S::mask_and(good, near);
    let counts = S::mask_and(good, S::mask_or(here, way.cmp_ge(edge)));
    let behind = S::mask_and(good, (-way).cmp_ge(edge));
    let sure = S::mask_and(sure, S::mask_or(behind, S::mask_not(near)));
    (y.or(x, counts), S::mask_or(sure, counts))
}

/// Distance of a crossing from the given place that is certain in spite of rounding errors.
#[inline(always)]
fn edge<S: SimdMixed>(x: &Crossing<S>) -> S {
    S::splat(EDGE[1]).fma(x.s_g.abs() + x.s_r.abs(), S::splat(EDGE[0]))
}

/// The next crossings of whole vectors in single precision.
struct AheadKernel<'a, 'b> {
    /// `lat_g, lon_g, azi_g, lat_r, lon_r, azi_r`, and the lengths of the geodesic up to the given
    /// places.
    input: [&'a [f64]; 6],
    from: &'a [f64],
    out: Output<'b>,
    /// One bit for each pair that is left over.
    left: &'a mut [u64],
    earth: &'a Earth,
}

impl MixedKernel for AheadKernel<'_, '_> {
    /// The number of pairs in a vector.
    type Output = usize;

    #[inline(always)]
    fn run<S: SimdMixed>(mut self) -> usize {
        let lanes = <S::Single as SimdF32>::LANES;
        let mut at = 0;
        while at + lanes <= self.from.len() {
            let certain = self.vector::<S>(at);
            let all = u32::MAX >> (32 - lanes);
            self.left[at / 64] |= u64::from(!certain & all) << (at % 64);
            at += lanes;
        }
        lanes
    }
}

impl AheadKernel<'_, '_> {
    /// The next crossings of the vector that starts with the pair `at`. The result has one bit for each
    /// pair whose crossing is certain.
    #[inline(always)]
    fn vector<S: SimdMixed>(&mut self, at: usize) -> u32 {
        let (first, usual) = lines::<S>(&self.input, at, STEEPEST, self.earth);
        let (mut pairs, mut usuals) = ([first; 4], [usual; 4]);
        let mut from = [S::load_unaligned(&self.from[at..]); 2];
        if S::HALVES > 1 {
            (pairs[1], usuals[1]) = lines::<S>(&self.input, at + S::LANES, STEEPEST, self.earth);
            from[1] = S::load_unaligned(&self.from[at + S::LANES..]);
        }

        // The given lengths in whole revolutions and a rest
        let (mut reach, mut rounds) = (from, from);
        let mut half = 0;
        while half < S::HALVES {
            let near;
            (rounds[half], reach[half], near) = revolutions(&pairs[half], from[half], self.earth);
            usuals[half] = S::mask_and(usuals[half], near);
            half += 1;
        }
        let last = S::HALVES - 1;
        if !S::any_true(S::mask_or(usuals[0], usuals[last])) {
            return 0;
        }
        let reach = S::narrow([reach[0], reach[last]]);
        let rounds = S::narrow([rounds[0], rounds[last]]);
        struct AheadStage<'a, S: SimdMixed>(
            &'a [evaluation::Lines<S>; 4],
            S::Single,
            S::Single,
            &'a Rough,
        );
        impl<S: SimdMixed> MixedStage<S> for AheadStage<'_, S> {
            type Output = Ahead<S::Single>;

            #[inline(always)]
            fn run(self) -> Ahead<S::Single> {
                ahead(&single(self.0, 0), self.1, self.2, self.3)
            }
        }
        let found = S::stage(AheadStage(&pairs, reach, rounds, &self.earth.rough));

        let mut certain = 0;
        half = 0;
        while half < S::HALVES {
            let l = &pairs[half];
            let unit = l.cos_r * S::splat(1.0).copysign(l.geodesic.east);
            let (x, sure) = confirmed(l, &found, half, unit, from[half], usuals[half], self.earth);
            certain |= S::bitmask(sure) << (half * S::LANES);
            let to = at + half * S::LANES;
            x.lat.store_unaligned(&mut self.out[0][to..]);
            x.lon.store_unaligned(&mut self.out[1][to..]);
            x.s_g.store_unaligned(&mut self.out[2][to..]);
            x.s_r.store_unaligned(&mut self.out[3][to..]);
            half += 1;
        }
        certain
    }
}

/// Computes the first crossings of the pairs `lat_g, lon_g, azi_g, lat_r, lon_r, azi_r` at or behind the
/// place of the geodesic with the length `s_geod_min`. Those whose bits in `left` are set are left over,
/// and their results have no meaning.
pub(super) fn next_crossings(input: [&[f64]; 7], mut out: Output, left: &mut [u64], earth: &Earth) {
    left.fill(0);
    let [a, b, c, d, e, f, from] = input;
    if from.len() == 1 {
        dispatch_mixed_single(AheadKernel {
            input: [a, b, c, d, e, f],
            from,
            out: out.each_mut().map(|column| &mut column[..]),
            left,
            earth,
        });
    } else {
        next_in_vectors(input, &mut out, left, earth);
    }
    if left.iter().any(|&bits| bits != 0) {
        next_parallel_crossings(input, &mut out, left, earth);
    }
}

/// The same for all pairs whose loxodrome is not close to a parallel.
fn next_in_vectors(input: [&[f64]; 7], out: &mut Output, left: &mut [u64], earth: &Earth) {
    let [a, b, c, d, e, f, from] = input;
    let n = from.len();
    let block = dispatch_mixed(AheadKernel {
        input: [a, b, c, d, e, f],
        from,
        out: out.each_mut().map(|column| &mut column[..]),
        left,
        earth,
    });
    let whole = n - n % block;
    if whole == n {
        return;
    }
    // The last pairs repeat until they fill a vector
    let mut ends = [[0.0; WIDEST_SINGLE]; 7];
    for (end, column) in ends.iter_mut().zip(input) {
        end[..n - whole].copy_from_slice(&column[whole..]);
        end[n - whole..].fill(column[n - 1]);
    }
    let [a, b, c, d, e, f, from] = ends.each_ref().map(|end| &end[..block]);
    let mut results = [[0.0; WIDEST_SINGLE]; 4];
    let mut rest = [0];
    dispatch_mixed(AheadKernel {
        input: [a, b, c, d, e, f],
        from,
        out: results.each_mut().map(|column| &mut column[..]),
        left: &mut rest,
        earth,
    });
    for (column, result) in out.iter_mut().zip(&results) {
        column[whole..n].copy_from_slice(&result[..n - whole]);
    }
    left[whole / 64] |= (rest[0] & ((1 << (n - whole)) - 1)) << (whole % 64);
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use super::super::one_evaluation::testing::{
        ISAS, List, assert_same, columns, difficult_lines, rows,
    };
    use super::*;
    use crate::geometry::lanes::testing::Random;
    use crate::simd::single::dispatch_mixed_isa;

    fn next(pairs: &[[f64; 7]]) -> List {
        let n = pairs.len();
        let columns = columns(pairs);
        let mut out = [(); 4].map(|()| std::vec![0.0; n]);
        let mut left = std::vec![0; n.div_ceil(64)];
        next_crossings(
            columns.each_ref().map(|column| &column[..]),
            out.each_mut().map(|column| &mut column[..]),
            &mut left,
            &Earth::WGS84,
        );
        rows(&out, &left, n)
    }

    /// Difficult lines, and starts at any place, in front of a crossing, at it, and behind it.
    fn queries(count: usize) -> Vec<[f64; 7]> {
        let random = &mut Random(12);
        let mut pairs: Vec<[f64; 7]> = difficult_lines(count)
            .iter()
            .enumerate()
            .map(|(i, &[a, b, c, d, e, f])| {
                let from = 10f64.powf(random.between(0.0, 8.5)) * random.between(-1.0, 1.0);
                [a, b, c, d, e, f, if i % 4 == 0 { 0.0 } else { from }]
            })
            .collect();
        let hits = next(&pairs).0;
        for (i, (pair, hit)) in pairs.iter_mut().zip(hits).enumerate() {
            let shift = 10f64.powf(random.between(-9.0, 4.0)) * random.between(-1.0, 1.0);
            if hit[2].is_finite() && i % 3 > 0 {
                pair[6] = hit[2] + if i % 3 == 1 { shift } else { 0.0 };
            }
        }
        pairs.extend([f64::NAN, f64::INFINITY, 1e12].map(|x| [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, x]));
        pairs
    }

    #[test]
    fn next_crossings_have_the_same_bits_everywhere() {
        let pairs = queries(if cfg!(miri) { 60 } else { 6000 });
        let all = next(&pairs);
        let part = |n: usize| (all.0[..n].to_vec(), all.1[..n].to_vec());
        for isa in ISAS {
            // Whole vectors
            let n = pairs.len() / WIDEST_SINGLE * WIDEST_SINGLE;
            let columns = columns(&pairs[..n]);
            let input = columns.each_ref().map(|column| &column[..]);
            let mut out = [(); 4].map(|()| std::vec![0.0; n]);
            let mut left = std::vec![0; n.div_ceil(64)];
            let [a, b, c, d, e, f, from] = input;
            let kernel = AheadKernel {
                input: [a, b, c, d, e, f],
                from,
                out: out.each_mut().map(|column| &mut column[..]),
                left: &mut left,
                earth: &Earth::WGS84,
            };
            dispatch_mixed_isa(isa, kernel);
            let to = &mut out.each_mut().map(|column| &mut column[..]);
            next_parallel_crossings(input, to, &mut left, &Earth::WGS84);
            assert_same(&part(n), &rows(&out, &left, n), isa.as_str());
        }
        for n in [1, 2, 15, 17, 100] {
            assert_same(&part(n), &next(&pairs[..n]), "part");
        }
        let ones: Vec<List> = pairs.chunks(1).map(next).collect();
        let ones = (
            ones.iter().map(|one| one.0[0]).collect(),
            ones.iter().map(|one| one.1[0]).collect(),
        );
        assert_same(&all, &ones, "single pairs");
    }

    /// A query that starts at the result of another one returns it, and one that starts a little farther
    /// returns the following crossing.
    #[test]
    fn a_crossing_at_the_start_counts() {
        let count = if cfg!(miri) { 60 } else { 6000 };
        let mut pairs: Vec<[f64; 7]> = queries(count)[..count]
            .iter()
            .skip(5)
            .step_by(6)
            .copied()
            .collect();
        let first = next(&pairs);
        for behind in [0.0, 1e-2] {
            for (pair, hit) in pairs.iter_mut().zip(&first.0) {
                pair[6] = hit[2] + behind;
            }
            let second = next(&pairs);
            let mut rest = 0;
            for (i, pair) in pairs.iter().enumerate() {
                if first.1[i] || second.1[i] {
                    rest += 1;
                    continue;
                }
                let way = second.0[i][2] - first.0[i][2];
                if behind == 0.0 {
                    assert!((0.0..1e-7).contains(&way), "{pair:?}");
                } else {
                    assert!(way > behind, "{pair:?}");
                }
            }
            assert!(rest * 20 <= pairs.len(), "{rest} pairs left over");
        }
    }
}
