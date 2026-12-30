//! The closest crossing of a geodesic with a parallel or with a loxodrome close to one, and the next
//! crossing with a parallel.
//!
//! A loxodrome that is almost a parallel winds around the Earth many times before its latitude changes
//! noticeably. The number `K` of its turns ([`super::guess`]) therefore changes so fast along the geodesic
//! that single precision cannot count it. It does not have to. Seen from a vertex of the geodesic all
//! terms are small or accurate, and the isometric latitude has an inverse in closed form on the sphere
//! ([`super::parallel_guess`]). Theorems 14, 15 and 19 in `docs/derivation.md` contain the proofs of what
//! follows.
//!
//! # The geodesic meets the parallel of the loxodrome's start
//!
//! It does so before and behind the vertex. The sum of both lengths grows from each of these places in
//! both directions, because the loxodrome is so much longer than the change of its latitude. The closest
//! crossing is therefore on the first sheet on either side of one of them, which leaves four candidates.
//!
//! # It does not
//!
//! The loxodrome makes a number of turns before it comes within reach of the geodesic, and the closest
//! crossing is the first one next to the vertex. Double precision counts the turns. A parallel has no
//! crossing at all.
//!
//! # The next crossing with a parallel
//!
//! The geodesic meets a parallel twice in each revolution, at the same distance before and behind a
//! vertex. The first of these places counts, and the shorter way along the parallel.
//!
//! The digits of the result come from one evaluation in double precision ([`super::evaluation`]). It also
//! shows on which side of the vertex the crossing lies, because the rates have different signs.

use super::ahead::{confirmed, revolutions};
use super::evaluation::{Earth, Lines, Sheet, climb_to_vertex};
use super::guess::{Rough, STEEPEST};
use super::one_evaluation::{Output, evaluated, squares};
use super::parallel_guess::{Frame, Next, Pair, SMALLEST, STRAY, next_on_parallel};
use crate::simd::math::DEG2RAD_HI;
use crate::simd::single::{
    MixedKernel, MixedStage, SimdF32, SimdMixed, WIDEST_SINGLE, dispatch_mixed,
    dispatch_mixed_single,
};
use core::f32::consts::{FRAC_2_PI, FRAC_PI_2};
use core::f64::consts::TAU;

/// Smallest sine and cosine of the azimuth at the equator, and smallest cosine of the latitudes of both
/// starts. If the loxodrome is a parallel, this sine may be 0.
const OBLIQUE: f64 = 1e-3;
/// Largest size of the coordinates (deg).
const TURNS: f64 = 1e4;
/// Largest number of turns that are counted, and smallest `|cot(alpha_r)|` for which they are.
const MOST: f64 = 1e10;
const FLATTEST: f64 = 1e-10;
/// Distance (rad) of a parallel from the latitudes of the geodesic at which it certainly has no
/// crossing.
const APART: f64 = 1e-6;

/// Pairs of a geodesic and a loxodrome close to a parallel.
struct ParallelKernel<'a> {
    /// `lat_g, lon_g, azi_g, lat_r, lon_r, azi_r`
    input: &'a [[f64; WIDEST_SINGLE]; 6],
    out: &'a mut [[f64; WIDEST_SINGLE]; 4],
    /// The number of pairs. Places behind them contain any pair.
    count: usize,
    earth: &'a Earth,
}

impl MixedKernel for ParallelKernel<'_> {
    /// One bit for each pair whose crossing is certain.
    type Output = u32;

    #[inline(always)]
    fn run<S: SimdMixed>(mut self) -> u32 {
        let mut certain = 0;
        let mut at = 0;
        while at < self.count {
            certain |= self.vector::<S>(at) << at;
            at += <S::Single as SimdF32>::LANES;
        }
        certain
    }
}

impl ParallelKernel<'_> {
    /// The crossings of the vector that starts with the pair `at`. The result has one bit for each pair
    /// whose crossing is certain.
    #[inline(always)]
    fn vector<S: SimdMixed>(&mut self, at: usize) -> u32 {
        type F<S> = <S as SimdMixed>::Single;
        let one = <F<S>>::splat(1.0);
        let rough: &Rough = &self.earth.rough;

        // The picture in which the geodesic runs eastward and the loxodrome starts on the northern
        // hemisphere
        let mut x = [S::splat(0.0); 6];
        let mut i = 0;
        while i < 6 {
            x[i] = S::load_unaligned(&self.input[i][at..]);
            i += 1;
        }
        let first = Lines::new(&x, self.earth);
        let mut pairs = [first; 2];
        if S::HALVES > 1 {
            i = 0;
            while i < 6 {
                x[i] = S::load_unaligned(&self.input[i][at + S::LANES..]);
                i += 1;
            }
            pairs[1] = Lines::new(&x, self.earth);
        }
        let none = S::splat(0.0);
        let (mut usual, mut climb, mut cot) = ([none.cmp_eq(none); 2], [none; 2], [none; 2]);
        let mut half = 0;
        while half < S::HALVES {
            let l = &pairs[half];
            let g = &l.geodesic;
            let north = S::splat(1.0).copysign(l.from_r.s);
            let east = S::splat(1.0).copysign(g.east);
            let c_0 = g.north.fma(g.north, g.from.s * g.from.s).sqrt();
            let parallel = l.cos_r.cmp_eq(S::splat(0.0));
            let s_0 = g.east.abs();
            let oblique = S::select(parallel, S::splat(1.0), s_0);
            let s_0 = s_0.max(S::splat(SMALLEST));
            let small = g.from.c.min(l.from_r.c).min(c_0).min(oblique);
            let mut k = 0;
            let mut large = S::splat(0.0);
            while k < 6 {
                let column = S::load_unaligned(&self.input[k][at + half * S::LANES..]);
                large = large.max(column.abs());
                k += 1;
            }
            let fine = S::mask_and(
                small.cmp_ge(S::splat(OBLIQUE)),
                large.cmp_le(S::splat(TURNS)),
            );
            let flat = l.cos_r.abs() * S::splat(STEEPEST as f64);
            usual[half] = S::mask_and(fine, flat.cmp_le(l.sin_r.abs()));
            climb[half] = climb_to_vertex([l.from_r.s.abs(), l.from_r.c], [c_0, s_0], self.earth);
            cot[half] = (l.cos_r * north) / (l.sin_r * east);
            half += 1;
        }
        let last = S::HALVES - 1;
        let (a, b) = (&pairs[0], &pairs[last]);
        let radian = S::splat(DEG2RAD_HI);
        let north = S::narrow([a.from_r.s, b.from_r.s]).sign();
        let east = S::narrow([a.geodesic.east, b.geodesic.east]).sign();
        let pair = Pair {
            s_1: S::narrow([a.geodesic.from.s, b.geodesic.from.s]).flip(north),
            g_1: S::narrow([a.geodesic.north, b.geodesic.north]).flip(north),
            s_0: S::narrow([a.geodesic.east, b.geodesic.east]).abs(),
            s_r: S::narrow([a.from_r.s, b.from_r.s]).abs(),
            c_r: S::narrow([a.from_r.c, b.from_r.c]),
            lon_r: S::narrow([a.lon[0] * radian, b.lon[0] * radian]).flip(east),
            level: S::narrow([
                squares(a.from_r.c, a.geodesic.east),
                squares(b.from_r.c, b.geodesic.east),
            ]),
            cot: S::narrow([cot[0], cot[last]]),
            climb: S::narrow([climb[0], climb[last]]),
        };
        struct NearStage<'a, S: SimdMixed>(&'a Pair<S::Single>, &'a Rough);
        impl<S: SimdMixed> MixedStage<S> for NearStage<'_, S> {
            type Output = (Frame<S::Single>, super::parallel_guess::Found<S::Single>);

            #[inline(always)]
            fn run(self) -> Self::Output {
                let frame = Frame::new(self.0, self.1);
                let near = frame.near_parallel(self.0);
                (frame, near)
            }
        }
        let (frame, near) = S::stage(NearStage(&pair, rough));

        // The turns up to the vertex, if the geodesic does not reach the parallel
        let to_vertex = frame.turn_to_vertex();
        let (mut turns, mut over) = ([none; 2], [none; 2]);
        half = 0;
        while half < S::HALVES {
            let u = cot[half].abs();
            let theta = S::widen(to_vertex, half);
            let whole = (climb[half].abs() / u - theta) * S::splat(1.0 / TAU);
            // The smallest integer that is not below it
            let nearest = whole.round_ties_even();
            let above = S::select(nearest.cmp_lt(whole), nearest + S::splat(1.0), nearest);
            let above = above.max(S::splat(0.0));
            turns[half] = above.fma(S::splat(TAU), theta);
            over[half] = turns[half].fmsub(u, climb[half].abs());
            half += 1;
        }
        struct FarStage<'a, S: SimdMixed>(&'a Frame<S::Single>, S::Single);
        impl<S: SimdMixed> MixedStage<S> for FarStage<'_, S> {
            type Output = super::parallel_guess::Found<S::Single>;

            #[inline(always)]
            fn run(self) -> Self::Output {
                self.0.below_vertex(self.1)
            }
        }
        let far = S::stage(FarStage(&frame, S::narrow([over[0], over[last]])));

        let reached = pair.climb.cmp_gt(<F<S>>::splat(0.0));
        let side = <F<S>>::select(reached, near.side, far.side);
        let target = <F<S>>::select(reached, near.target, far.target);
        let arc = <F<S>>::select(reached, near.arc, far.arc);
        let turn = <F<S>>::select(reached, near.turn, far.turn).flip(east);
        let most = <F<S>>::select(reached, near.most, far.most);
        let sure = <F<S>>::or(
            <F<S>>::and(reached, near.sure),
            <F<S>>::and(<F<S>>::not(reached), far.sure),
        );
        let direction = -one.copysign(pair.cot).flip(east);
        let quarters = (arc * <F<S>>::splat(FRAC_2_PI)).round();
        let rest = quarters.fnmadd(<F<S>>::splat(FRAC_PI_2), arc);

        let mut certain = 0;
        half = 0;
        while half < S::HALVES {
            let l = &pairs[half];
            let reached = S::widen_mask(reached, half);
            let turn = S::widen(turn, half);
            let far = S::widen(direction, half).fma(turns[half], turn);
            let sheet = Sheet {
                slope: S::splat(0.0),
                about: S::select(reached, turn, far),
            };
            // Behind the northern vertex the isometric latitude falls
            let north = S::splat(1.0).copysign(l.from_r.s);
            let falling = S::widen(side, half) * north;
            let gap = S::widen(target, half) * l.sin_r * falling;
            let counted = S::mask_and(
                turns[half].cmp_le(S::splat(MOST)),
                cot[half].abs().cmp_ge(S::splat(FLATTEST)),
            );
            let safe = S::mask_and(S::widen_mask(sure, half), usual[half]);
            let safe = S::mask_and(safe, S::mask_or(reached, counted));
            let place = (S::widen(quarters, half), S::widen(rest, half));
            let (x, good) = evaluated(l, place, gap, &sheet, safe, self.earth);
            // No other crossing is closer
            let s_g = x.s_g.abs();
            let stray = S::splat(STRAY * rough.iso[0] as f64 / rough.f1 as f64) * x.cos * x.cos;
            let other = S::select(reached, x.s_r.abs(), s_g);
            let sum = (s_g + other) * S::splat(self.earth.per_b);
            let sum = S::select(reached, sum, sum + stray);
            let closest = sum.cmp_le(S::widen(most, half));
            let mut sure = S::mask_and(S::mask_and(safe, good), closest);
            // Parallels keep their latitude, and have no crossing beyond the geodesic
            let parallel = l.cos_r.cmp_eq(S::splat(0.0));
            let lat = S::select(parallel, l.from_r.lat + S::splat(0.0), x.lat);
            let apart = climb[half].cmp_lt(S::splat(-APART));
            let without = S::mask_and(S::mask_and(parallel, apart), usual[half]);
            sure = S::mask_or(sure, without);
            sure = S::mask_and(
                sure,
                S::mask_or(without, S::mask_or(reached, S::mask_not(parallel))),
            );
            certain |= S::bitmask(sure) << (half * S::LANES);

            let none = S::splat(f64::NAN);
            let to = at + half * S::LANES;
            S::select(without, none, lat).store_unaligned(&mut self.out[0][to..]);
            S::select(without, none, x.lon).store_unaligned(&mut self.out[1][to..]);
            S::select(without, none, x.s_g).store_unaligned(&mut self.out[2][to..]);
            S::select(without, none, x.s_r).store_unaligned(&mut self.out[3][to..]);
            half += 1;
        }
        certain
    }
}

/// Pairs of a geodesic and a parallel.
struct NextParallelKernel<'a> {
    /// `lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_min`
    input: &'a [[f64; WIDEST_SINGLE]; 7],
    out: &'a mut [[f64; WIDEST_SINGLE]; 4],
    /// The number of pairs. Places behind them contain any pair.
    count: usize,
    earth: &'a Earth,
}

impl MixedKernel for NextParallelKernel<'_> {
    /// One bit for each pair whose crossing is certain.
    type Output = u32;

    #[inline(always)]
    fn run<S: SimdMixed>(mut self) -> u32 {
        let mut certain = 0;
        let mut at = 0;
        while at < self.count {
            certain |= self.vector::<S>(at) << at;
            at += <S::Single as SimdF32>::LANES;
        }
        certain
    }
}

impl NextParallelKernel<'_> {
    /// The crossings of the vector that starts with the pair `at`. The result has one bit for each pair
    /// whose crossing is certain.
    #[inline(always)]
    fn vector<S: SimdMixed>(&mut self, at: usize) -> u32 {
        let none = S::splat(0.0);
        let mut pairs = [Lines::new(&[none; 6], self.earth); 2];
        let (mut from, mut reach, mut rounds) = ([none; 2], [none; 2], [none; 2]);
        let mut usual = [none.cmp_eq(none); 2];
        let mut half = 0;
        while half < S::HALVES {
            let mut x = [none; 6];
            let mut large = none;
            let mut i = 0;
            while i < 6 {
                x[i] = S::load_unaligned(&self.input[i][at + half * S::LANES..]);
                large = large.max(x[i].abs());
                i += 1;
            }
            let l = Lines::new(&x, self.earth);
            let g = &l.geodesic;
            let c_0 = g.north.fma(g.north, g.from.s * g.from.s).sqrt();
            let small = g.from.c.min(l.from_r.c).min(c_0);
            from[half] = S::load_unaligned(&self.input[6][at + half * S::LANES..]);
            let near;
            (rounds[half], reach[half], near) = revolutions(&l, from[half], self.earth);
            let fine = S::mask_and(
                small.cmp_ge(S::splat(OBLIQUE)),
                large.cmp_le(S::splat(TURNS)),
            );
            usual[half] = S::mask_and(fine, near);
            pairs[half] = l;
            half += 1;
        }
        let last = S::HALVES - 1;
        let (a, b) = (&pairs[0], &pairs[last]);
        let next = Next {
            s_1: S::narrow([a.geodesic.from.s, b.geodesic.from.s]),
            g_1: S::narrow([a.geodesic.north, b.geodesic.north]),
            s_0: S::narrow([a.geodesic.east, b.geodesic.east]).abs(),
            s_r: S::narrow([a.from_r.s, b.from_r.s]),
            c_r: S::narrow([a.from_r.c, b.from_r.c]),
            above: S::narrow([
                squares(a.from_r.c, a.geodesic.east),
                squares(b.from_r.c, b.geodesic.east),
            ]),
        };
        struct NextStage<'a, S: SimdMixed>(&'a Next<S::Single>, S::Single, S::Single, &'a Rough);
        impl<S: SimdMixed> MixedStage<S> for NextStage<'_, S> {
            type Output = super::ahead::Ahead<S::Single>;

            #[inline(always)]
            fn run(self) -> Self::Output {
                next_on_parallel(self.0, self.1, self.2, self.3)
            }
        }
        let found = S::stage(NextStage(
            &next,
            S::narrow([reach[0], reach[last]]),
            S::narrow([rounds[0], rounds[last]]),
            &self.earth.rough,
        ));

        let mut certain = 0;
        half = 0;
        while half < S::HALVES {
            let l = &pairs[half];
            let unit = l.sin_r * -S::splat(1.0).copysign(l.from_r.s);
            let (x, sure) = confirmed(l, &found, half, unit, from[half], usual[half], self.earth);
            // A parallel beyond the geodesic
            let apart = squares(l.from_r.c, l.geodesic.east).cmp_lt(S::splat(-APART));
            let without = S::mask_and(apart, usual[half]);
            certain |= S::bitmask(S::mask_or(sure, without)) << (half * S::LANES);

            let none = S::splat(f64::NAN);
            let lat = l.from_r.lat + S::splat(0.0);
            let to = at + half * S::LANES;
            S::select(without, none, lat).store_unaligned(&mut self.out[0][to..]);
            S::select(without, none, x.lon).store_unaligned(&mut self.out[1][to..]);
            S::select(without, none, x.s_g).store_unaligned(&mut self.out[2][to..]);
            S::select(without, none, x.s_r).store_unaligned(&mut self.out[3][to..]);
            half += 1;
        }
        certain
    }
}

/// Largest angle (deg) between the loxodromes of this module and the parallels, and a little more.
const FLAT: f64 = 0.115;

/// Whether a loxodrome with this bearing (deg) can be close enough to a parallel.
fn is_flat(azi_r: f64) -> bool {
    let below_vertex = azi_r.abs() % 180.0;
    (below_vertex - 90.0).abs() < FLAT
}

/// Whether a loxodrome with this bearing (deg) is a parallel.
fn is_parallel(azi_r: f64) -> bool {
    azi_r.abs() % 180.0 == 90.0
}

/// Computes the closest crossings of those pairs `lat_g, lon_g, azi_g, lat_r, lon_r, azi_r` whose bits in
/// `left` are set and whose loxodromes are parallels or close to one. The bits of all certain results are
/// deleted.
pub(super) fn parallel_crossings(
    input: [&[f64]; 6],
    out: &mut Output,
    left: &mut [u64],
    earth: &Earth,
) {
    let single = input[0].len() == 1;
    in_vectors(input, out, left, is_flat, |input, out, count| {
        let kernel = ParallelKernel {
            input,
            out,
            count,
            earth,
        };
        if single {
            dispatch_mixed_single(kernel)
        } else {
            dispatch_mixed(kernel)
        }
    });
}

/// The same for the first crossings of the pairs `lat_g, lon_g, azi_g, lat_r, lon_r, azi_r` at or behind
/// the length `s_geod_min`, if the loxodrome is a parallel.
pub(super) fn next_parallel_crossings(
    input: [&[f64]; 7],
    out: &mut Output,
    left: &mut [u64],
    earth: &Earth,
) {
    let single = input[0].len() == 1;
    in_vectors(input, out, left, is_parallel, |input, out, count| {
        let kernel = NextParallelKernel {
            input,
            out,
            count,
            earth,
        };
        if single {
            dispatch_mixed_single(kernel)
        } else {
            dispatch_mixed(kernel)
        }
    });
}

/// Gathers the pairs whose bits in `left` are set and whose bearings `azi_r` in the column 5 are meant,
/// and solves them in vectors. `solve` returns one bit for each certain result.
fn in_vectors<const W: usize>(
    input: [&[f64]; W],
    out: &mut Output,
    left: &mut [u64],
    is_meant: impl Fn(f64) -> bool,
    solve: impl Fn(&[[f64; WIDEST_SINGLE]; W], &mut [[f64; WIDEST_SINGLE]; 4], usize) -> u32,
) {
    let mut pairs = [[0.0; WIDEST_SINGLE]; W];
    let mut places = [0; WIDEST_SINGLE];
    let mut results = [[0.0; WIDEST_SINGLE]; 4];
    let mut count = 0;
    let mut word = 0;
    while word < left.len() {
        let mut open = left[word];
        while open != 0 {
            let i = 64 * word + open.trailing_zeros() as usize;
            open &= open - 1;
            if is_meant(input[5][i]) {
                places[count] = i;
                for (to, column) in pairs.iter_mut().zip(&input) {
                    to[count] = column[i];
                }
                count += 1;
            }
            if count == WIDEST_SINGLE {
                let certain = solve(&pairs, &mut results, count);
                write(&places, certain, &results, out, left);
                count = 0;
            }
        }
        word += 1;
    }
    if count > 0 {
        // Empty lanes repeat the last pair
        for column in &mut pairs {
            let last = column[count - 1];
            column[count..].fill(last);
        }
        let certain = solve(&pairs, &mut results, count);
        write(&places[..count], certain, &results, out, left);
    }
}

/// Writes the certain results to their places.
fn write(
    places: &[usize],
    certain: u32,
    results: &[[f64; WIDEST_SINGLE]; 4],
    out: &mut Output,
    left: &mut [u64],
) {
    for (lane, &i) in places.iter().enumerate() {
        if certain >> lane & 1 == 1 {
            for (column, result) in out.iter_mut().zip(results) {
                column[i] = result[lane];
            }
            left[i / 64] &= !(1 << (i % 64));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use super::super::one_evaluation::testing::{ISAS, List, assert_same, rows};
    use super::*;
    use crate::geodesic::scalar::geodesic_inverse_scalar;
    use crate::geometry::lanes::testing::Random;
    use crate::simd::CpuIsa;
    use crate::simd::single::dispatch_mixed_isa;

    /// Geodesics and loxodromes that are parallels or close to one, also next to the vertex, and lengths
    /// up to the starts of queries.
    fn pairs(count: usize, exact: bool) -> Vec<[f64; 7]> {
        let random = &mut Random(13);
        let mut all = Vec::new();
        for i in 0..count {
            let mut one =
                [85.0, 180.0, 180.0, 85.0, 180.0, 1.0, 5e7].map(|x| random.between(-x, x));
            let small = 10f64.powf(random.between(-12.0, 0.0));
            if i % 3 == 0 {
                // The latitude of the vertex on the sphere
                let [sin, cos] = [one[2].to_radians().sin(), one[0].to_radians().cos()];
                one[3] = (sin * cos).abs().acos().to_degrees() - small;
            }
            let angle = if exact { 0.0 } else { 0.1 * small * one[5] };
            one[5] = angle + [90.0, -90.0, 270.0][i % 3];
            all.push(one);
        }
        all
    }

    /// The results of a kernel for vectors and for single pairs.
    fn everywhere<const W: usize>(
        pairs: &[[f64; 7]],
        run: impl Fn(Option<CpuIsa>, &[[f64; WIDEST_SINGLE]; W], &mut Results, usize) -> u32,
    ) -> List {
        let mut first: Option<List> = None;
        for isa in ISAS.map(Some).into_iter().chain([None]) {
            let size = if isa.is_some() { WIDEST_SINGLE } else { 1 };
            let mut list = (Vec::new(), Vec::new());
            for pairs in pairs.chunks_exact(size) {
                let mut input = [[0.0; WIDEST_SINGLE]; W];
                for (k, column) in input.iter_mut().enumerate() {
                    *column = core::array::from_fn(|i| pairs[i % size][k]);
                }
                let mut out = [[0.0; WIDEST_SINGLE]; 4];
                let certain = run(isa, &input, &mut out, size);
                let out = out.map(|column| column.to_vec());
                let (hits, left) = rows(&out, &[!u64::from(certain)], size);
                list.0.extend(hits);
                list.1.extend(left);
            }
            match &first {
                Some(first) => assert_same(first, &list, isa.map_or("single", CpuIsa::as_str)),
                None => first = Some(list),
            }
        }
        first.unwrap()
    }

    type Results = [[f64; WIDEST_SINGLE]; 4];

    #[test]
    fn parallels_have_the_same_bits_everywhere() {
        let count = if cfg!(miri) { 48 } else { 9600 };
        let earth = &Earth::WGS84;
        for exact in [false, true] {
            let pairs = pairs(count, exact);
            let closest = everywhere(&pairs, |isa, input, out, count| {
                let kernel = ParallelKernel {
                    input,
                    out,
                    count,
                    earth,
                };
                match isa {
                    Some(isa) => dispatch_mixed_isa(isa, kernel),
                    None => dispatch_mixed_single(kernel),
                }
            });
            // Most of them touch the parallel, almost
            let rest = closest.1.iter().filter(|&&left| left).count();
            assert!(rest * 10 <= 3 * count, "{rest} pairs left over");
            if exact {
                let next = everywhere(&pairs, |isa, input, out, count| {
                    let kernel = NextParallelKernel {
                        input,
                        out,
                        count,
                        earth,
                    };
                    match isa {
                        Some(isa) => dispatch_mixed_isa(isa, kernel),
                        None => dispatch_mixed_single(kernel),
                    }
                });
                let rest = next.1.iter().filter(|&&left| left).count();
                assert!(rest * 10 <= 3 * count, "{rest} pairs left over");
                for list in [closest, next] {
                    for i in (0..count).filter(|&i| !list.1[i]) {
                        // On the parallel or nowhere
                        let hit = list.0[i];
                        assert!(hit[0] == pairs[i][3] || hit.iter().all(|x| x.is_nan()));
                    }
                }
            }
        }
    }

    /// Loxodromes that wind around the Earth a billion times are not more difficult than others.
    #[test]
    fn the_number_of_turns_does_not_matter() {
        let count = if cfg!(miri) { 16 } else { 4800 };
        for turns in [1e4, 1e6, 1e8] {
            let random = &mut Random(15);
            let mut rest = 0;
            for _ in 0..count / WIDEST_SINGLE {
                let mut input = [[0.0; WIDEST_SINGLE]; 6];
                for lane in 0..WIDEST_SINGLE {
                    let size = [75.0, 180.0, 180.0, 75.0, 180.0];
                    for (column, x) in input.iter_mut().zip(size) {
                        column[lane] = random.between(-x, x);
                    }
                    let angle = (random.between(0.1, 1.0) / turns).to_degrees();
                    input[5][lane] = [90.0, -90.0][lane % 2] + angle;
                }
                let kernel = ParallelKernel {
                    input: &input,
                    out: &mut [[0.0; WIDEST_SINGLE]; 4],
                    count: WIDEST_SINGLE,
                    earth: &Earth::WGS84,
                };
                rest += WIDEST_SINGLE - dispatch_mixed(kernel).count_ones() as usize;
            }
            assert!(100 * rest <= 2 * count, "{turns}: {rest} pairs left over");
        }
    }

    /// The geodesic from one point to another one meets the parallel of the second point there.
    #[test]
    fn the_end_of_a_geodesic_lies_on_its_parallel() {
        let random = &mut Random(14);
        for _ in 0..if cfg!(miri) { 20 } else { 2000 } {
            let [lat, lon, lat_r, to, lon_r] =
                [85.0, 180.0, 85.0, 180.0, 180.0].map(|x| random.between(-x, x));
            let (azi, _, length) = geodesic_inverse_scalar(lat, lon, lat_r, to);
            let pair = [lat, lon, azi, lat_r, lon_r, 90.0, length - 1.0];
            let mut out = [[0.0]; 4];
            let mut left = [1];
            next_parallel_crossings(
                pair.each_ref().map(core::slice::from_ref),
                &mut out.each_mut().map(|x| &mut x[..]),
                &mut left,
                &Earth::WGS84,
            );
            if left == [1] {
                continue;
            }
            // Small angles between the lines enlarge the rounding errors of the azimuth
            let [[hit_lat], [hit_lon], [s_g], [s_r]] = out;
            assert!(hit_lat == lat_r && (s_g - length).abs() < 1e-5, "{pair:?}");
            assert!((hit_lon - to).abs() < 1e-9, "{pair:?}: {hit_lon}");
            let turned = (to - lon_r + 540.0).rem_euclid(360.0) - 180.0;
            assert!(s_r * turned >= 0.0, "{pair:?}: {s_r}");
        }
    }
}
