//! Pairs of segments on their way from lists in double precision to vectors in single precision.
//!
//! Most pairs of a long list have nothing in common, and few of them need the full solver. The kernels
//! therefore work in stages. Each stage takes one vector of pairs, excludes some of them, and lets the
//! others wait until they fill a vector for the next stage ([`Waiting`]). The first stage compares the
//! longitudes ([`Coordinates`]).

use super::guess::vectors;
use crate::simd::math::DEG2RAD_HI;
use crate::simd::single::{SimdF32, SimdMixed, WIDEST_SINGLE};

/// Distance (deg) between the longitudes of two segments up to which they are looked at.
const LONGITUDE_MARGIN: f64 = 1e-5;
/// Largest differences (deg) of the longitudes whose rounding errors are small enough.
pub(super) const TURNS: f64 = 1e6;

vectors! {
    /// Coordinates (rad) of two segments with the longitudes from the start of the first one, and
    /// differences between them that do not lose digits.
    Segments[11] {
        /// Longitudes from the start of the first segment to its end, to the start of the second
        /// segment, and from there to the end of the second one.
        lon_1,
        between,
        lon_2,
        /// Latitudes of the ends of both segments.
        lat_11,
        lat_12,
        lat_21,
        lat_22,
        /// Latitudes from one end of each segment to the other, and from the start of the second one to
        /// both ends of the first one.
        climb_1,
        climb_2,
        climb_11,
        climb_12,
    }
}

/// Coordinates (deg) of a vector of pairs in single precision, in one or two vectors of doubles.
pub(super) struct Coordinates<S> {
    /// `lat, lon` of the ends of the first segment and of the second one.
    pub(super) ends: [[S; 8]; 2],
    /// The three differences of the longitudes in [`Segments`].
    pub(super) lon: [[S; 3]; 2],
    /// Distance between both intervals of longitudes minus a margin. It is not positive for segments
    /// that may meet, and `NaN` for coordinates that are no numbers.
    pub(super) beyond: [S; 2],
    /// Size of the differences before whole revolutions were taken off.
    pub(super) size: [S; 2],
}

impl<S: SimdMixed> Coordinates<S> {
    /// The pairs of the lists from `at` on. Lanes beyond the end contain `NaN`.
    #[inline(always)]
    pub(super) fn load(input: &[&[f64]; 8], at: usize) -> Self {
        let n = input[0].len();
        let whole = at + <S::Single as SimdF32>::LANES <= n;
        let mut padded = [[f64::NAN; WIDEST_SINGLE]; 8];
        if !whole {
            let mut i = 0;
            while i < 8 {
                padded[i][..n - at].copy_from_slice(&input[i][at..]);
                i += 1;
            }
        }
        let (half, full) = (S::splat(0.5), S::splat(360.0));
        let per_turn = S::splat(1.0 / 360.0);
        let zero = S::splat(0.0);
        let mut all = Self {
            ends: [[zero; 8]; 2],
            lon: [[zero; 3]; 2],
            beyond: [zero; 2],
            size: [zero; 2],
        };
        let mut h = 0;
        while h < S::HALVES {
            let from = h * S::LANES;
            let mut i = 0;
            while i < 8 {
                all.ends[h][i] = if whole {
                    S::load_unaligned(&input[i][at + from..])
                } else {
                    S::load_unaligned(&padded[i][from..])
                };
                i += 1;
            }
            let [_, lon_11, _, lon_12, _, lon_21, _, lon_22] = all.ends[h];
            let across_1 = lon_12 - lon_11;
            let across_2 = lon_22 - lon_21;
            let between = lon_21 - lon_11;
            all.size[h] = across_1.abs().max(across_2.abs()).max(between.abs());
            let turns = (across_1 * per_turn).round_ties_even();
            let across_1 = turns.fnmadd(full, across_1);
            let turns = (across_2 * per_turn).round_ties_even();
            let across_2 = turns.fnmadd(full, across_2);
            // Distance of the middle points, for the nearest copy of the second segment
            let middle = half.fma(across_2 - across_1, between);
            let turn = (middle * per_turn).round_ties_even() * full;
            all.lon[h] = [across_1, between - turn, across_2];
            let reach = half * (across_1.abs() + across_2.abs());
            all.beyond[h] = (middle - turn).abs() - (reach + S::splat(LONGITUDE_MARGIN));
            h += 1;
        }
        all
    }

    /// The same in single precision and in radians.
    #[inline(always)]
    pub(super) fn segments(&self) -> Segments<S::Single> {
        let (a, b) = (0, S::HALVES - 1);
        let radian = S::splat(DEG2RAD_HI);
        let ([x, y], [u, v]) = ([&self.ends[a], &self.ends[b]], [&self.lon[a], &self.lon[b]]);
        Segments {
            lon_1: S::narrow([u[0] * radian, v[0] * radian]),
            between: S::narrow([u[1] * radian, v[1] * radian]),
            lon_2: S::narrow([u[2] * radian, v[2] * radian]),
            lat_11: S::narrow([x[0] * radian, y[0] * radian]),
            lat_12: S::narrow([x[2] * radian, y[2] * radian]),
            lat_21: S::narrow([x[4] * radian, y[4] * radian]),
            lat_22: S::narrow([x[6] * radian, y[6] * radian]),
            climb_1: S::narrow([(x[2] - x[0]) * radian, (y[2] - y[0]) * radian]),
            climb_2: S::narrow([(x[6] - x[4]) * radian, (y[6] - y[4]) * radian]),
            climb_11: S::narrow([(x[0] - x[4]) * radian, (y[0] - y[4]) * radian]),
            climb_12: S::narrow([(x[2] - x[4]) * radian, (y[2] - y[4]) * radian]),
        }
    }
}

/// Places in a list that wait.
const ROOM: usize = 2 * WIDEST_SINGLE;

/// Pairs that wait until they fill a vector, with `W` numbers in single precision for each of them.
pub(super) struct Waiting<const W: usize> {
    pub(super) len: usize,
    rows: [[f32; ROOM]; W],
    /// The places of the pairs in the lists.
    pub(super) pair: [f32; ROOM],
}

impl<const W: usize> Waiting<W> {
    pub(super) const NONE: Self = Self {
        len: 0,
        rows: [[0.0; ROOM]; W],
        pair: [0.0; ROOM],
    };

    /// Adds the lanes for which `mask` is true. Less than one vector may be waiting before.
    #[inline(always)]
    pub(super) fn push<F: SimdF32>(&mut self, mask: F::Mask, fields: &[F; W], pair: F) {
        let count = F::bitmask(mask).count_ones() as usize;
        if count == 0 {
            return;
        }
        let at = self.len.min(ROOM - F::LANES);
        let mut i = 0;
        while i < W {
            fields[i].pack(mask, &mut self.rows[i][at..]);
            i += 1;
        }
        pair.pack(mask, &mut self.pair[at..]);
        self.len += count;
    }

    /// Takes the first pairs away, at most one vector: their numbers, their places, and the lanes that
    /// contain a pair.
    #[inline(always)]
    pub(super) fn take<F: SimdF32>(&mut self) -> ([F; W], F, F::Mask) {
        let count = self.len.min(F::LANES);
        let mut fields = [F::splat(0.0); W];
        let mut i = 0;
        while i < W {
            fields[i] = F::load(&self.rows[i]);
            i += 1;
        }
        let pair = F::load(&self.pair);
        let used = F::load(&PLACES).cmp_lt(F::splat(count as f32));
        self.advance::<F>(count);
        (fields, pair, used)
    }

    /// The numbers of the first vector.
    #[inline(always)]
    pub(super) fn front<F: SimdF32>(&self) -> [F; W] {
        let mut fields = [F::splat(0.0); W];
        let mut i = 0;
        while i < W {
            fields[i] = F::load(&self.rows[i]);
            i += 1;
        }
        fields
    }

    /// Removes the first `count` pairs, at most one vector.
    #[inline(always)]
    pub(super) fn advance<F: SimdF32>(&mut self, count: usize) {
        self.len = self.len.saturating_sub(count);
        if self.len == 0 {
            return;
        }
        let from = count.min(ROOM - F::LANES);
        let mut i = 0;
        while i < W {
            F::load(&self.rows[i][from..]).store(&mut self.rows[i]);
            i += 1;
        }
        F::load(&self.pair[from..]).store(&mut self.pair);
    }
}

/// 0, 1, 2, ...
const PLACES: [f32; WIDEST_SINGLE] = {
    let mut places = [0.0; WIDEST_SINGLE];
    let mut i = 0;
    while i < WIDEST_SINGLE {
        places[i] = i as f32;
        i += 1;
    }
    places
};

/// The places `at, at + 1, ...` of a vector of pairs. Lists contain at most `2^24` pairs.
#[inline(always)]
pub(super) fn places<F: SimdF32>(at: usize) -> F {
    F::splat(at as f32) + F::load(&PLACES)
}

/// Copies the pairs whose places are given into the first `S::LANES` lanes of columns.
#[inline(always)]
pub(super) fn gather<S: SimdMixed>(input: &[&[f64]; 8], places: &[f32]) -> [S; 8] {
    let mut columns = [[0.0; 8]; 8];
    let mut lane = 0;
    while lane < S::LANES {
        let i = places[lane] as usize;
        let mut k = 0;
        while k < 8 {
            columns[k][lane] = input[k][i];
            k += 1;
        }
        lane += 1;
    }
    let mut x = [S::splat(0.0); 8];
    let mut k = 0;
    while k < 8 {
        x[k] = S::load_unaligned(&columns[k]);
        k += 1;
    }
    x
}
