//! Pairs of segments that are certainly apart, in single precision.
//!
//! Two segments of a long list rarely cross. This module excludes most of those that do not, for two
//! geodesics, for two loxodromes, and for a geodesic and a loxodrome. The full solver treats the others,
//! and [`super::mixed_segments`] those of different kinds. The results do not change.
//!
//! # Loxodromes
//!
//! On the Mercator map loxodromes are straight lines. If both ends of one segment lie on the same side of
//! the line through the other one, the segments are apart. The sides are signs of cross products, and
//! only their rounding errors matter.
//!
//! # Geodesics
//!
//! We draw both geodesics on the unit sphere with the same geodetic latitudes and longitudes. There they
//! are no great circles, but almost: the geodesic curvature of their images is at most `kappa`, which is
//! `e^2 / (2 (1 - e^2))`. An image whose ends are the arc `sigma < pi` apart therefore leaves the great
//! circle through them by at most
//!
//! `delta = kappa (1 / cos(sigma / 2) - 1) <= kappa / 2 (1 - cos(sigma)) / (1 + cos(sigma))`,
//!
//! because the distance `y` from it satisfies `|y'' + y| <= kappa` and vanishes at both ends. This is 66 m
//! for a segment of 1000 km. Let both ends of one segment lie on the same side of the great circle
//! through the other one, farther away than both values of `delta` together. A great circle between two
//! such points keeps this distance, and the segment itself comes closer by at most its own `delta`. The
//! segments are therefore apart. No geodesic has to be computed for this decision.
//!
//! # A geodesic and a loxodrome
//!
//! The same argument holds for any two curves with bounds of their geodesic curvature. The image of a
//! loxodrome has at most the curvature `tan(phi) + 0.0026` with its highest latitude `phi`, and its
//! length is at most that of the hypotenuse with the legs `|phi_2 - phi_1|` and `cos(phi) |lon|`, where
//! `phi` is now its lowest latitude, up to one part in 10,000.

use super::guess::Rough;
use super::lanes::{Lanes, Left};
use super::segment_pairs::{
    Coordinates, Segments, Waiting, from_pole_to_pole, gather, places, strain,
};
use crate::pool::ExecOpts;
use crate::simd::math32::{ln_ratio, sincos};
use crate::simd::single::{MixedKernel, SimdF32, SimdMixed, dispatch_mixed};

/// Upper bound of the geodesic curvature of a geodesic of WGS84 on the sphere with the same latitudes and
/// longitudes. The largest value is `0.00337`.
const CURVATURE: f32 = 0.0035;
/// Smallest `1 + cos(sigma)` of the segments that are excluded.
const NOT_OPPOSITE: f32 = 0.15;
/// More than the difference between the curvature of the image of a loxodrome and `tan(phi)`.
const TILT: f32 = 0.003;
/// Largest square of the length of such an image. Up to this length `l` a curve with the curvature 1
/// leaves the great circle through its ends by at most `BULGE[0] l^2 / (1 - BULGE[1] l^2)`.
const LONGEST_SQUARED: f32 = 2.5;
const BULGE: [f32; 2] = [0.126, 0.113];
/// Rounding errors of the distances, for each unit of the differences between the coordinates and of
/// [`Latitudes::weight`]. `paper/margin_bound.py` proves this bound.
const DISTANCE_ERROR: f32 = 1.5e-5;
/// Tolerance of the solvers at the ends of the segments (rad), and more.
const TOLERANCE: f32 = 1e-12;
/// Distance (deg) between the latitudes of two loxodrome segments that are apart.
const LATITUDE_MARGIN: f64 = 1e-5;
/// Largest number of pairs in one call.
const RUN: usize = 1 << 16;

/// Sine and cosine of a sum from those of its parts.
#[inline(always)]
fn sum<F: SimdF32>(a: (F, F), b: (F, F)) -> (F, F) {
    (a.0.fma(b.1, a.1 * b.0), a.1.fmsub(b.1, a.0 * b.0))
}

/// The same angle with the other sign.
#[inline(always)]
fn minus<F: SimdF32>(a: (F, F)) -> (F, F) {
    (-a.0, a.1)
}

/// The latitudes of the four ends by sine and cosine, and those of the differences between them.
pub(super) struct Latitudes<F> {
    /// Start and end of the first segment, and of the second one.
    pub(super) ends: [(F, F); 4],
    /// From the start of the second segment to the start of the first one, and along both segments.
    pub(super) between: (F, F),
    pub(super) along_1: (F, F),
    pub(super) along_2: (F, F),
}

impl<F: SimdF32> Latitudes<F> {
    #[inline(always)]
    pub(super) fn new(x: &Segments<F>) -> Self {
        let start = sincos(x.lat_21);
        let between = sincos(x.climb_11);
        let along_1 = sincos(x.climb_1);
        let along_2 = sincos(x.climb_2);
        let first = sum(start, between);
        Self {
            ends: [first, sum(first, along_1), start, sum(start, along_2)],
            between,
            along_1,
            along_2,
        }
    }

    /// Size of the coordinate differences in the errors, which weigh more next to a pole.
    #[inline(always)]
    fn weight(&self) -> F {
        let least = self.ends[0].1.min(self.ends[1].1);
        let least = least.min(self.ends[2].1).min(self.ends[3].1);
        let one = F::splat(1.0);
        one + one / least
    }

    /// Error of distances on the Mercator map from the sum of all coordinate differences. `tanh` is the
    /// largest result of [`isometric`].
    #[inline(always)]
    pub(super) fn map_error(&self, size: F, tanh: F) -> F {
        // The scale of the map is the reciprocal of the cosine of the latitude
        let error = F::splat(DISTANCE_ERROR).fma(size, F::splat(1000.0 * TOLERANCE));
        error * (self.weight() + strain(tanh))
    }
}

/// The direction from a point to another one on the unit sphere, times the sine of their distance, as
/// components to the east and to the north. `lon` is half the difference of the longitudes, and `climb`
/// that of the latitudes.
#[inline(always)]
fn direction<F: SimdF32>(from: (F, F), to: (F, F), climb: (F, F), lon: (F, F)) -> (F, F, F) {
    let two = F::splat(2.0);
    let versine = two * lon.0 * lon.0;
    let sine = two * lon.0 * lon.1;
    (to.1 * sine, (from.0 * to.1).fma(versine, climb.0), versine)
}

/// Whether two points with the given directions lie on the same side of the great circle or line with
/// the direction `along`, both farther away than `margin` times the length of `along`.
#[inline(always)]
fn beside<F: SimdF32>(along: (F, F), a: (F, F), b: (F, F), margin: F) -> F::Mask {
    let first = a.0.fmsub(along.1, a.1 * along.0);
    let second = b.0.fmsub(along.1, b.1 * along.0);
    let same = first.sign().flip(second.sign());
    // The nearer one, with a negative sign if the points lie on different sides
    let nearer = first.abs().min(second.abs()).flip(same);
    nearer.cmp_gt(margin)
}

/// Largest distance of a loxodrome segment from the great circle through its ends, infinite for long
/// ones.
#[inline(always)]
fn loxodrome_bulge<F: SimdF32>([start, end]: [(F, F); 2], climb: F, lon: F) -> F {
    let one = F::splat(1.0);
    let tangent = (start.0 / start.1).abs().max((end.0 / end.1).abs());
    let widest = start.1.max(end.1);
    let crossed = (start.0 * end.0).cmp_lt(F::splat(0.0));
    let across = F::select(crossed, one, widest) * lon;
    let square = climb.fma(climb, across * across);
    let bulge = F::splat(BULGE[0]) * square / F::splat(BULGE[1]).fnmadd(square, one);
    let short = square.cmp_le(F::splat(LONGEST_SQUARED));
    let bulge = bulge * (tangent + F::splat(TILT));
    F::select(short, bulge, F::splat(f32::INFINITY))
}

/// The pairs of geodesic segments that are certainly apart. If `MIXED` is true, the second segment is a
/// loxodrome.
#[inline(always)]
pub(super) fn geodesics_apart<F: SimdF32, const MIXED: bool>(x: &Segments<F>) -> F::Mask {
    let (half, one, two) = (F::splat(0.5), F::splat(1.0), F::splat(2.0));
    let lat = Latitudes::new(x);
    let [p1, p2, q1, q2] = lat.ends;
    let lon_1 = sincos(half * x.lon_1);
    let lon_2 = sincos(half * x.lon_2);
    let between = sincos(half * x.between);

    // From the start of the first segment, and from the start of the second one
    let along_1 = direction(p1, p2, lat.along_1, lon_1);
    let to_q1 = direction(p1, q1, minus(lat.between), between);
    let climb = sum(lat.along_2, minus(lat.between));
    let to_q2 = direction(p1, q2, climb, sum(between, lon_2));
    let along_2 = direction(q1, q2, lat.along_2, lon_2);
    let to_p1 = direction(q1, p1, lat.between, minus(between));
    let climb = sum(lat.between, lat.along_1);
    let to_p2 = direction(q1, p2, climb, sum(lon_1, minus(between)));

    // 1 - cos(sigma) of both segments, and the distances from their great circles
    let versine_1 = (p1.1 * p2.1).fma(along_1.2, one - lat.along_1.1);
    let versine_2 = (q1.1 * q2.1).fma(along_2.2, one - lat.along_2.1);
    let (rest_1, rest_2) = (two - versine_1, two - versine_2);
    let curvature = F::splat(0.5 * CURVATURE);
    let bulge = if MIXED {
        let second = loxodrome_bulge([q1, q2], x.climb_2, x.lon_2);
        curvature.fma(versine_1 / rest_1, second)
    } else {
        curvature * (versine_1.fma(rest_2, versine_2 * rest_1) / (rest_1 * rest_2))
    };
    let size = x.climb_1.abs() + x.climb_2.abs() + x.climb_11.abs();
    let size = size + x.lon_1.abs() + x.lon_2.abs() + x.between.abs();
    let margin = F::splat(DISTANCE_ERROR) * lat.weight() * size + F::splat(TOLERANCE);
    let margin = margin + bulge;
    let short = rest_1.min(rest_2).cmp_ge(F::splat(NOT_OPPOSITE));

    let (along_1, along_2) = ((along_1.0, along_1.1), (along_2.0, along_2.1));
    let sine_1 = along_1.0.fma(along_1.0, along_1.1 * along_1.1).sqrt();
    let sine_2 = along_2.0.fma(along_2.0, along_2.1 * along_2.1).sqrt();
    let first = beside(
        along_1,
        (to_q1.0, to_q1.1),
        (to_q2.0, to_q2.1),
        margin * sine_1,
    );
    let second = beside(
        along_2,
        (to_p1.0, to_p1.1),
        (to_p2.0, to_p2.1),
        margin * sine_2,
    );
    F::and(short, F::or(first, second))
}

/// Difference of the isometric latitudes of two points, and the size of the hyperbolic tangent of its
/// half.
#[inline(always)]
pub(super) fn isometric<F: SimdF32>(
    from: (F, F),
    to: (F, F),
    climb: (F, F),
    rough: &Rough,
) -> (F, F) {
    let one = F::splat(1.0);
    let sum = from.1 + to.1;
    // e artanh(e sin(phi)) = e^2 sin(phi) + e^4 sin(phi)^3 / 3 + ...
    let change = climb.0 * sum / (one + climb.1);
    let squares = from.0.fma(from.0 + to.0, to.0 * to.0);
    let [e2, e4] = rough.flat;
    let factor = squares.fma(F::splat(e4), F::splat(e2));
    let tanh = climb.0 / sum;
    (change.fnmadd(factor, ln_ratio(tanh)), tanh.abs())
}

/// The pairs of loxodrome segments that are certainly apart.
#[inline(always)]
fn loxodromes_apart<F: SimdF32>(x: &Segments<F>, rough: &Rough) -> F::Mask {
    let lat = Latitudes::new(x);
    let [p1, p2, q1, q2] = lat.ends;
    let (psi, tanh_1) = isometric(p1, p2, lat.along_1, rough);
    let along_1 = (x.lon_1, psi);
    let (psi, tanh_2) = isometric(q1, q2, lat.along_2, rough);
    let along_2 = (x.lon_2, psi);
    let (psi, tanh) = isometric(q1, p1, lat.between, rough);
    let to_p1 = (-x.between, psi);
    let to_p2 = (to_p1.0 + along_1.0, to_p1.1 + along_1.1);
    let to_q1 = (-to_p1.0, -to_p1.1);
    let to_q2 = (to_q1.0 + along_2.0, to_q1.1 + along_2.1);

    let size_1 = along_1.0.abs() + along_1.1.abs();
    let size_2 = along_2.0.abs() + along_2.1.abs();
    let size = size_1 + size_2 + to_p1.0.abs() + to_p1.1.abs();
    // The scale of the map is the reciprocal of the cosine of the latitude
    let margin = lat.map_error(size, tanh.max(tanh_1).max(tanh_2));
    F::or(
        beside(along_1, to_q1, to_q2, margin * size_1),
        beside(along_2, to_p1, to_p2, margin * size_2),
    )
}

/// A kind of segments with its full solver.
pub(crate) trait Kind: Copy + Sync {
    /// The solver for all pairs that are not excluded.
    type Full: Lanes<8, 4>;
    /// Whether the latitudes between the ends of a segment lie between those of its ends.
    const MONOTONE: bool;

    fn full(&self) -> Self::Full;

    /// The pairs that are certainly apart.
    fn apart<F: SimdF32>(&self, x: &Segments<F>) -> F::Mask;
}

/// Geodesics of WGS84.
#[derive(Copy, Clone)]
pub(crate) struct Geodesics;

impl Kind for Geodesics {
    type Full = super::geodesic_lines::Segments;
    const MONOTONE: bool = false;

    #[inline(always)]
    fn full(&self) -> Self::Full {
        super::geodesic_lines::Segments
    }

    #[inline(always)]
    fn apart<F: SimdF32>(&self, x: &Segments<F>) -> F::Mask {
        geodesics_apart::<F, false>(x)
    }
}

/// Loxodromes of WGS84.
#[derive(Copy, Clone)]
pub(crate) struct Loxodromes;

impl Kind for Loxodromes {
    type Full = super::rhumb_lines::Segments<'static, { super::rhumb_lines::FEW }>;
    const MONOTONE: bool = true;

    #[inline(always)]
    fn full(&self) -> Self::Full {
        super::rhumb_lines::Segments(&super::rhumb_lines::Spheroid::WGS84)
    }

    #[inline(always)]
    fn apart<F: SimdF32>(&self, x: &Segments<F>) -> F::Mask {
        loxodromes_apart(x, &super::evaluation::Earth::WGS84.rough)
    }
}

/// The first common points of pairs of segments of the same kind.
struct SegmentsKernel<'a, 'b, K> {
    kind: K,
    /// `lat, lon` of the four ends.
    input: [&'a [f64]; 8],
    out: [&'b mut [f64]; 4],
    /// Pairs that need another method.
    left: Left,
}

impl<K: Kind> MixedKernel for SegmentsKernel<'_, '_, K> {
    type Output = ();

    #[inline(always)]
    fn run<S: SimdMixed>(mut self) {
        type F<S> = <S as SimdMixed>::Single;
        let n = self.input[0].len();
        let mut near = Waiting::<11>::NONE;
        let mut open = Waiting::<0>::NONE;
        let mut at = 0;
        // Later stages go first, so that there is always room for one more vector
        loop {
            let no_more = at >= n;
            if open.len >= S::LANES || no_more && near.len == 0 && open.len > 0 {
                self.solve::<S>(&mut open);
            } else if near.len >= <F<S>>::LANES || no_more && near.len > 0 {
                let (fields, pair, used) = near.take::<F<S>>();
                let apart = self.kind.apart(&Segments::from_fields(fields));
                open.push(<F<S>>::and(used, <F<S>>::not(apart)), &[], pair);
            } else if no_more {
                break;
            } else {
                self.with_common_coordinates::<S>(at, &mut near, &mut open);
                at += <F<S>>::LANES;
            }
        }
        self.left
            .finish::<S, _, 8, 4>(&self.kind.full(), &self.input, &mut self.out);
    }
}

impl<K: Kind> SegmentsKernel<'_, '_, K> {
    /// The pairs from `at` on whose segments have common longitudes, and for loxodromes also common
    /// latitudes. Unusual coordinates go to the full solver at once.
    #[inline(always)]
    fn with_common_coordinates<S: SimdMixed>(
        &mut self,
        at: usize,
        near: &mut Waiting<11>,
        open: &mut Waiting<0>,
    ) {
        type F<S> = <S as SimdMixed>::Single;
        let zero = S::splat(0.0);
        let x = Coordinates::<S>::load(&self.input, at);
        let mut beyond = [zero; 2];
        let mut unusual = [zero; 2];
        let mut h = 0;
        while h < S::HALVES {
            let latitudes = x.latitudes(h);
            unusual[h] = x.unusual(h, latitudes);
            beyond[h] = x.beyond[h];
            if K::MONOTONE {
                let [[low_1, high_1], [low_2, high_2]] = latitudes;
                let gap = (low_1 - high_2).max(low_2 - high_1);
                beyond[h] = beyond[h].max(gap - S::splat(LATITUDE_MARGIN));
                unusual[h] = unusual[h].max(from_pole_to_pole(latitudes, beyond[h]));
            }
            h += 1;
        }
        let zero = <F<S>>::splat(0.0);
        let place = places::<F<S>>(at);
        let (beyond, unusual) = (S::narrow(beyond), S::narrow(unusual));
        let special = <F<S>>::not(unusual.cmp_le(zero));
        if <F<S>>::any(special) {
            // Lanes behind the end of the list contain nothing
            let last = <F<S>>::splat(self.input[0].len() as f32);
            open.push(<F<S>>::and(special, place.cmp_lt(last)), &[], place);
        }
        let meet = <F<S>>::and(beyond.cmp_le(zero), <F<S>>::not(special));
        if <F<S>>::any(meet) {
            near.push(meet, &x.segments().fields(), place);
        }
    }

    /// The full solver for one vector of pairs.
    #[inline(always)]
    fn solve<S: SimdMixed>(&mut self, open: &mut Waiting<0>) {
        type F<S> = <S as SimdMixed>::Single;
        let count = open.len.min(S::LANES);
        // Empty lanes contain any pair
        let mut pairs = [0.0; 8];
        pairs.copy_from_slice(&open.pair[..8]);
        open.advance::<F<S>>(count);
        let x = gather::<S>(&self.input, &pairs);
        let full = self.kind.full();
        let (y, good) = full.run(&x);
        let good = S::bitmask(good);
        let mut rows = [[0.0; 8]; 4];
        let mut k = 0;
        while k < 4 {
            y[k].store_unaligned(&mut rows[k]);
            k += 1;
        }
        let mut lane = 0;
        while lane < count {
            let i = pairs[lane] as usize;
            if good >> lane & 1 == 0 {
                self.left
                    .add::<S, _, 8, 4>(i, &full, &self.input, &mut self.out);
            } else {
                k = 0;
                while k < 4 {
                    self.out[k][i] = rows[k][lane];
                    k += 1;
                }
            }
            lane += 1;
        }
    }
}

/// The first common points of pairs of segments, `NaN` for pairs without one, on several threads if the
/// options say so.
pub(crate) fn segment_crossings(
    kind: impl Kind,
    input: [&[f64]; 8],
    out: [&mut [f64]; 4],
    opts: ExecOpts,
) {
    super::lanes::in_parts(input, out, opts, |input, mut out| {
        let n = input[0].len();
        let mut at = 0;
        while at < n {
            let end = (at + RUN).min(n);
            let mut part = out.each_mut().map(|column| &mut column[at..end]);
            for column in &mut part {
                column.fill(f64::NAN);
            }
            dispatch_mixed(SegmentsKernel {
                kind,
                input: input.map(|column| &column[at..end]),
                out: part,
                left: Left::NONE,
            });
            at = end;
        }
    });
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use super::*;
    use crate::ellipsoid::EllipsoidParams;
    use crate::geodesic::scalar::geodesic_direct_scalar;
    use crate::geometry::lanes::single;
    use crate::geometry::lanes::testing::Random;
    use crate::rhumb::scalar::rhumb_direct_ellipsoid_scalar;
    use crate::simd::CpuIsa;
    use crate::simd::single::dispatch_mixed_isa;

    /// Latitude, longitude and azimuth at the length `s`.
    type Direct = fn(f64, f64, f64, f64) -> (f64, f64, f64);

    fn along_loxodrome(lat: f64, lon: f64, azi: f64, s: f64) -> (f64, f64, f64) {
        let (lat, lon) = rhumb_direct_ellipsoid_scalar(lat, lon, azi, s, &EllipsoidParams::WGS84);
        (lat, lon, azi)
    }

    /// Two segments of up to 17,000 km. One end of the second segment is `1e-9` m to 10 km away from the
    /// first one.
    fn almost_touching(random: &mut Random, direct: Direct) -> [f64; 8] {
        loop {
            let mut size = |low, high| 10f64.powf(random.between(low, high));
            let (length_1, length_2) = (size(0.0, 7.24), size(0.0, 7.24));
            let (off, small) = (size(-9.0, 4.0), size(-6.0, 2.0));
            let lat = random.between(-1.0, 1.0).asin().to_degrees();
            let lon = random.between(-180.0, 180.0);
            let azi = match random.between(0.0, 5.0) as u32 {
                0 => 90.0 * random.between(0.0, 4.0).floor(),
                _ => random.between(0.0, 360.0),
            };
            let part = random.between(-0.3, 1.3).clamp(0.0, 1.0);
            let (lat2, lon2, _) = direct(lat, lon, azi, length_1);
            let (a, b, course) = direct(lat, lon, azi, part * length_1);
            let side = 1f64.copysign(random.between(-1.0, 1.0));
            let (a, b, _) = direct(a, b, course + 90.0, side * off);
            let turn = match random.between(0.0, 3.0) as u32 {
                0 => small,
                1 => 180.0 + small,
                _ => random.between(0.0, 360.0),
            };
            let (c, d, _) = direct(a, b, course + side * turn, length_2);
            let x = match random.between(0.0, 4.0) as u32 {
                0 => [lat, lon, lat2, lon2, a, b, c, d],
                1 => [lat2, lon2, lat, lon, c, d, a, b],
                2 => [a, b, c, d, lat, lon, lat2, lon2],
                _ => [c, d, a, b, lat2, lon2, lat, lon],
            };
            if x.iter().all(|x| x.is_finite()) {
                return x;
            }
        }
    }

    /// The filter must not change any result, bit for bit.
    fn check(kind: impl Kind, direct: Direct, seed: u64) {
        let random = &mut Random(seed);
        let count = if cfg!(miri) { 40 } else { 6000 };
        let mut pairs: Vec<[f64; 8]> = (0..count)
            .map(|_| almost_touching(random, direct))
            .collect();
        for i in 0..2 * count {
            // Next to each other, and anywhere
            let (lat, lon) = (random.between(-85.0, 85.0), random.between(-180.0, 180.0));
            pairs.push(core::array::from_fn(|k| match (i % 2, k % 2) {
                (0, 0) => lat + random.between(-4.0, 4.0),
                (0, _) => lon + random.between(-4.0, 4.0),
                (_, 0) => random.between(-90.0, 90.0),
                _ => random.between(-180.0, 180.0),
            }));
        }
        // Poles, half revolutions, points, and coordinates that are not valid
        let special = [0.0, 1.0, -1.0, 45.0, 89.95, 90.0, -90.0, 90.1, f64::NAN];
        for _ in 0..count {
            pairs.push(core::array::from_fn(|k| {
                let lat = special[random.between(0.0, special.len() as f64) as usize];
                let turns = [0.0, 1.0, 90.0, 180.0, -180.0, 360.0, 1e7, f64::INFINITY];
                let lon = turns[random.between(0.0, turns.len() as f64) as usize];
                if k % 2 == 0 { lat } else { lon }
            }));
        }
        let columns: [Vec<f64>; 8] =
            core::array::from_fn(|k| pairs.iter().map(|pair| pair[k]).collect());
        let input = columns.each_ref().map(|column| &column[..]);
        let wanted: Vec<[u64; 4]> = pairs
            .iter()
            .map(|pair| single(kind.full(), *pair).map(bits))
            .collect();
        for isa in [
            CpuIsa::Scalar,
            CpuIsa::Neon,
            CpuIsa::Avx2Fma,
            CpuIsa::Avx512,
        ] {
            for n in [0, 1, 7, 33, pairs.len()] {
                let mut out = [(); 4].map(|()| std::vec![f64::NAN; n]);
                dispatch_mixed_isa(
                    isa,
                    SegmentsKernel {
                        kind,
                        input: input.map(|column| &column[..n]),
                        out: out.each_mut().map(|column| &mut column[..]),
                        left: Left::NONE,
                    },
                );
                for i in 0..n {
                    let result = out.each_ref().map(|column| bits(column[i]));
                    assert_eq!(result, wanted[i], "{:?} with {isa:?}", pairs[i]);
                }
            }
        }
    }

    /// One bit pattern for all kinds of `NaN`.
    fn bits(x: f64) -> u64 {
        if x.is_nan() { f64::NAN } else { x }.to_bits()
    }

    #[test]
    fn filters_do_not_change_results() {
        check(Geodesics, geodesic_direct_scalar, 1);
        check(Loxodromes, along_loxodrome, 2);
    }

    /// The bound `delta` for the distance of a geodesic from the great circle through its ends.
    #[test]
    fn geodesics_stay_close_to_great_circles() {
        let random = &mut Random(3);
        let unit = |lat: f64, lon: f64| {
            let ((s, c), (u, v)) = (lat.to_radians().sin_cos(), lon.to_radians().sin_cos());
            [c * v, c * u, s]
        };
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let mut most = 0.0_f64;
        for _ in 0..if cfg!(miri) { 20 } else { 20_000 } {
            let lat = random.between(-90.0, 90.0);
            let azi = random.between(0.0, 360.0);
            let length = random.between(1e4, 1.65e7);
            let (lat2, lon2, _) = geodesic_direct_scalar(lat, 0.0, azi, length);
            let (a, b) = (unit(lat, 0.0), unit(lat2, lon2));
            let normal = [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ];
            let (sine, cosine) = (dot(normal, normal).sqrt(), dot(a, b));
            let bulge = 0.5 * (1.0 - cosine) / (1.0 + cosine);
            for i in 1..8 {
                let s = length * f64::from(i) / 8.0;
                let (lat, lon, _) = geodesic_direct_scalar(lat, 0.0, azi, s);
                let distance = (dot(normal, unit(lat, lon)) / sine).abs();
                most = most.max(distance / bulge);
            }
        }
        assert!(most < 0.98 * f64::from(CURVATURE), "{most}");
        assert!(cfg!(miri) || most > 0.003, "{most}");
    }
}
