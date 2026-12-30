//! Crossings of geodesic segments and loxodrome segments on the Earth.
//!
//! The pairs of a list move through three stages in whole vectors.
//!
//! 1. Single precision excludes nearly all pairs that are apart: those with separate longitudes, and
//!    those of [`super::segment_filter`].
//! 2. Single precision finds a place on the geodesic for the other pairs ([`super::segment_guess`]).
//! 3. Double precision evaluates both lines once at this place and decides.
//!
//! # The decision
//!
//! Let `E` be the signed distance from the loxodrome on the Mercator map along the geodesic. Its rate has
//! the sign of
//!
//! `N = cos(alpha_r) sin(alpha_0) - sin(alpha_r) cos(beta) cos(alpha)`.
//!
//! The last product is a sine wave along the arc of the geodesic, whose extreme values lie on the
//! equator. `N` therefore changes its sign at most twice on a segment, and its signs at both ends and on
//! the equator tell where. Three cases are certain (Theorem 20 in `docs/derivation.md`):
//!
//! - `E` has the same sign at both ends and nowhere a smallest size in between. Then the segments do not
//!   cross.
//! - It has a smallest size in between, and the evaluation next to this place shows that it is not zero.
//!   Then they do not cross either.
//! - `E` rises or falls all the way. Then the lines have at most one common point on the segment of the
//!   geodesic. The evaluation gives it, and both lengths show whether it lies on both segments.
//!
//! All other pairs are left to the solver of [`super::lockstep`], and so are those with a crossing within
//! the tolerance of an end.

use core::f32::consts::{FRAC_2_PI, FRAC_PI_2};

use super::evaluation::{Earth, Sheet, evaluate};
use super::one_evaluation::{Output, REPEATED};
use super::rhumb_geodesic::SEG_TOL_M;
use super::segment_filter::geodesics_apart;
use super::segment_guess::guess;
use super::segment_lines::SegmentLines;
use super::segment_pairs::{Coordinates, Segments, Waiting, from_pole_to_pole, gather, places};
use crate::simd::single::{
    MixedKernel, MixedStage, SimdF32, SimdMixed, WIDEST_SINGLE, dispatch_mixed,
    dispatch_mixed_single,
};

/// Largest step of the evaluation, divided by the cosine of the latitude.
const STEP: f64 = 3e-5;
/// Largest correction (rad) of the azimuth whose square is below the rounding errors.
const TURNED: f64 = 3e-8;
/// Distance (m) from the edges of the tolerance below which rounding errors decide, and its increase
/// for each unit of the reciprocal of the angle between the lines.
const EDGE: [f64; 2] = [1e-7, 3e-9];
/// Smallest size of `N` whose sign counts.
const CERTAIN: f64 = 1e-6;
/// Largest distance (m) of a crossing from the segment of the geodesic.
const BEYOND: f64 = 5e3;
/// Largest distance from the place with the smallest `|E|`, in terms of the first two rates of `E`, and
/// smallest `|E|` that counts.
const BOTTOM: f64 = 0.06;
const DRY: f64 = 1e-11;

/// The common points of pairs of segments that have none or one.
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
        let mut close = Waiting::<11>::NONE;
        let mut found = Waiting::<4>::NONE;
        let mut at = 0;
        struct DecidedStage<'a, 'b, 'c>(&'c mut SegmentsKernel<'a, 'b>, &'c mut Waiting<4>);
        impl<S: SimdMixed> MixedStage<S> for DecidedStage<'_, '_, '_> {
            type Output = ();

            #[inline(always)]
            fn run(self) {
                self.0.decided::<S>(self.1);
            }
        }
        struct GuessedStage<'a, 'b, 'c>(
            &'c mut SegmentsKernel<'a, 'b>,
            &'c mut Waiting<11>,
            &'c mut Waiting<4>,
        );
        impl<S: SimdMixed> MixedStage<S> for GuessedStage<'_, '_, '_> {
            type Output = ();

            #[inline(always)]
            fn run(self) {
                self.0.guessed::<S>(self.1, self.2);
            }
        }
        struct FilterStage<'a>(&'a mut Waiting<11>, &'a mut Waiting<11>);
        impl<S: SimdMixed> MixedStage<S> for FilterStage<'_> {
            type Output = ();

            #[inline(always)]
            fn run(self) {
                let (fields, pair, used) = self.0.take::<S::Single>();
                let apart = geodesics_apart::<_, true>(&Segments::from_fields(fields));
                let rest = <S::Single>::and(used, <S::Single>::not(apart));
                self.1.push(rest, &fields, pair);
            }
        }
        struct CommonStage<'a, 'b, 'c>(&'c mut SegmentsKernel<'a, 'b>, usize, &'c mut Waiting<11>);
        impl<S: SimdMixed> MixedStage<S> for CommonStage<'_, '_, '_> {
            type Output = ();

            #[inline(always)]
            fn run(self) {
                self.0.with_common_longitudes::<S>(self.1, self.2);
            }
        }
        // Later stages go first, so that there is always room for one more vector
        loop {
            let no_more = at >= n;
            let filtered = no_more && near.len == 0;
            if found.len >= S::LANES || filtered && close.len == 0 && found.len > 0 {
                S::stage(DecidedStage(&mut self, &mut found));
            } else if close.len >= lanes || filtered && close.len > 0 {
                S::stage(GuessedStage(&mut self, &mut close, &mut found));
            } else if near.len >= lanes || no_more && near.len > 0 {
                S::stage(FilterStage(&mut near, &mut close));
            } else if no_more {
                break;
            } else {
                S::stage(CommonStage(&mut self, at, &mut near));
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

    /// The pairs from `at` on whose segments have common longitudes. Unusual coordinates go to the full
    /// solver at once.
    #[inline(always)]
    fn with_common_longitudes<S: SimdMixed>(&mut self, at: usize, near: &mut Waiting<11>) {
        type F<S> = <S as SimdMixed>::Single;
        let x = Coordinates::<S>::load(&self.input, at);
        let beyond = S::narrow(x.beyond);
        let mut unusual = [S::splat(0.0); 2];
        let mut half = 0;
        while half < S::HALVES {
            let latitudes = x.latitudes(half);
            let wide = from_pole_to_pole(latitudes, x.beyond[half]);
            unusual[half] = x.unusual(half, latitudes).max(wide);
            half += 1;
        }
        let usual = S::narrow(unusual).cmp_le(<F<S>>::splat(0.0));
        let place = places::<F<S>>(at);
        let number = beyond.cmp_eq(beyond);
        self.leave(<F<S>>::and(number, <F<S>>::not(usual)), place);
        let meet = <F<S>>::and(beyond.cmp_le(<F<S>>::splat(0.0)), usual);
        if <F<S>>::any(meet) {
            near.push(meet, &x.segments().fields(), place);
        }
    }

    /// The places in question for one vector.
    #[inline(always)]
    fn guessed<S: SimdMixed>(&mut self, close: &mut Waiting<11>, found: &mut Waiting<4>) {
        type F<S> = <S as SimdMixed>::Single;
        let (fields, pair, used) = close.take::<F<S>>();
        let x = guess(&Segments::from_fields(fields), &self.earth.rough);
        self.leave(<F<S>>::and(x.left, used), pair);
        let open = <F<S>>::and(<F<S>>::not(x.left), used);
        found.push(open, &[x.arc, x.lon, x.twist, x.side], pair);
    }

    /// The decision in double precision for one vector.
    #[inline(always)]
    fn decided<S: SimdMixed>(&mut self, found: &mut Waiting<4>) {
        type F<S> = <S as SimdMixed>::Single;
        let count = found.len.min(S::LANES);
        // Empty lanes contain any pair
        let [arc, about, twist, side] = found.front::<F<S>>();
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
        let mut x = evaluate(&l.lines, (q, r), &sheet, STEP, self.earth);
        let side = S::widen(side, 0);
        let same = S::mask_not(side.cmp_eq(zero));
        let used = (1 << count) - 1;
        if !(S::bitmask(x.good) | S::bitmask(same)) & used != 0 {
            // Once more from the result
            let again = S::mask_andnot(x.step.abs().cmp_le(S::splat(REPEATED)), x.good);
            let again = S::mask_andnot(again, same);
            let to = S::widen(S::narrow([r + x.step; 2]), 0);
            let place = (q, S::select(again, to, r));
            let y = evaluate(&l.lines, place, &sheet, STEP, self.earth);
            x = y.or(x, again);
        }

        // Signs of the rate of `E` at both ends and on the equator
        let [rate_1, rate_2, rate_0] = l.rates;
        let certain = S::splat(CERTAIN);
        let rising = rate_1.min(rate_2).min(rate_0).cmp_ge(certain);
        let falling = rate_1.max(rate_2).max(rate_0).cmp_le(-certain);
        let monotone = S::mask_or(rising, falling);
        // `|E|` has no smallest value between two ends on the same side
        let (a, b, c) = (rate_1 * side, rate_2 * side, rate_0 * side);
        let first = S::mask_or(a.cmp_ge(certain), c.cmp_le(-certain));
        let second = S::mask_or(c.cmp_ge(certain), b.cmp_le(-certain));
        let one_piece = S::mask_or(a.cmp_ge(certain), b.cmp_le(-certain));
        let meets_equator = S::mask_not(rate_0.cmp_eq(rate_1));
        let without = S::mask_or(
            S::mask_and(first, second),
            S::mask_andnot(one_piece, meets_equator),
        );
        // It has one, which is not zero
        let curvature = x.bend * side * S::splat(2.0);
        let (slope, scale) = (x.rate.abs(), x.cos * x.cos * curvature);
        let next = slope.cmp_le(S::splat(BOTTOM) * x.cos * curvature * scale.min(S::splat(1.0)));
        let lowest = (x.miss * side).fmsub(curvature, slope * slope);
        let dry = lowest.cmp_ge(S::splat(DRY) * curvature);
        let dry = S::mask_and(S::mask_and(next, dry), curvature.cmp_gt(zero));
        let valley = S::mask_and(a.cmp_le(-certain), b.cmp_ge(certain));
        let apart = S::mask_or(without, S::mask_and(valley, dry));
        let exact = l.turned.cmp_le(S::splat(TURNED));
        let apart = S::bitmask(S::mask_and(S::mask_and(same, exact), apart));

        // The only common point of the lines on the segment of the geodesic
        let expected = (x.rate * rate_1).cmp_gt(zero);
        let good = S::mask_and(x.good, S::mask_and(expected, exact));
        let good = S::mask_andnot(S::mask_and(good, monotone), same);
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
        let near = (-x.s_g).max(x.s_g - l.len_g).cmp_le(S::splat(BEYOND));
        let good = S::mask_and(good, S::mask_and(clear, S::mask_and(inside, near)));
        let good = S::bitmask(good);

        let mut rows = [[0.0; 8]; 4];
        x.lat.store_unaligned(&mut rows[0]);
        x.lon.store_unaligned(&mut rows[1]);
        x.s_g.min(l.len_g).max(zero).store_unaligned(&mut rows[2]);
        x.s_r.min(l.len_r).max(zero).store_unaligned(&mut rows[3]);
        let mut lane = 0;
        while lane < count {
            let i = pairs[lane] as usize;
            if (good | apart) >> lane & 1 == 0 {
                self.left[i / 64] |= 1 << (i % 64);
            } else if (good & on_both) >> lane & 1 == 1 {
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

    use super::super::one_evaluation::testing::{ISAS, assert_same, columns, rows};
    use super::*;
    use crate::geometry::lanes::testing::Random;
    use crate::simd::CpuIsa;
    use crate::simd::single::dispatch_mixed_isa;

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
