//! Runs single pairs of points in parallel with the intervals of a tiny box around them. Every number
//! that the program computes has to lie in its interval, and the library has to return the same length,
//! bit for bit, for all 16 forms of the pair.

use crate::bounds::{NOBODY, Outcome, SEEN, Seen, WITNESS, bound};
use crate::cells::{Cell, DEGREE, Kind, Part, TINY, clip};
use crate::geodesic::inverse_samples::{
    InverseSeries, Pair, Point, antipodes, distance_simd, explicit_start, first, opposite,
};
use crate::interval::I;
use crate::simd::{SimdF64, SimdKernel, dispatch};

/// Splitmix64.
pub struct Rng(pub u64);

impl Rng {
    /// A number between 0 and 1.
    pub fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / 9_007_199_254_740_992.0
    }

    /// `10^x` for `x` between two numbers.
    fn power(&mut self, lo: f64, hi: f64) -> f64 {
        10f64.powf(lo + (hi - lo) * self.next())
    }

    fn sign(&mut self) -> f64 {
        if self.next() < 0.5 { -1.0 } else { 1.0 }
    }

    /// A latitude, uniformly distributed on the sphere.
    fn latitude(&mut self) -> f64 {
        (2.0 * self.next() - 1.0).asin().to_degrees()
    }
}

/// The program itself: whether the pair is next to the antipode, and there the place to which the
/// first geodesic leads, the start, and the distance of the latitudes.
struct Itself<'a>([f64; 4], &'a InverseSeries);

impl SimdKernel for Itself<'_> {
    type Output = Option<[f64; 3]>;

    fn run<S: SimdF64>(self) -> Self::Output {
        let Self(points, series) = self;
        let [lat1, lon1, lat2, lon2] = points.map(S::splat);
        let (p, q) = (Point::new(lat1, lon1, series), Point::new(lat2, lon2, series));
        if !S::all_true(Pair::new(&p, &q, series).start(series).1) {
            return None;
        }
        let (pair, x) = antipodes(&p, &q, series);
        let place = explicit_start(&pair, x, series);
        let (_, sample, _) = opposite(&pair, &place, series);
        let [sin, cos, xi, eta] = [sample.sin, sample.cos, place.xi, place.eta].map(first);
        Some([sin.atan2(-cos), xi, eta])
    }
}

/// The length that the library returns.
struct Length<'a>([f64; 4], &'a InverseSeries);

impl SimdKernel for Length<'_> {
    type Output = f64;

    fn run<S: SimdF64>(self) -> f64 {
        let [lat1, lon1, lat2, lon2] = self.0.map(S::splat);
        let (p, q) = (Point::new(lat1, lon1, self.1), Point::new(lat2, lon2, self.1));
        first(distance_simd(&p, &q, self.1).0)
    }
}

/// Whether the library returns this length for the pair, for its mirror images, and for the other
/// order of the points.
fn returned(length: f64, points: [f64; 4], series: &InverseSeries) -> bool {
    (0..8).all(|form| {
        let [mut lat1, mut lon1, mut lat2, mut lon2] = points;
        if form & 1 != 0 {
            (lat1, lon1, lat2, lon2) = (lat2, lon2, lat1, lon1);
        }
        if form & 2 != 0 {
            (lat1, lat2) = (-lat1, -lat2);
        }
        if form & 4 != 0 {
            (lon1, lon2) = (-lon1, -lon2);
        }
        dispatch(Length([lat1, lon1, lat2, lon2], series)).to_bits() == length.to_bits()
    })
}

/// The cosine of the reduced latitude.
struct Reduced<'a>(f64, &'a InverseSeries);

impl SimdKernel for Reduced<'_> {
    type Output = f64;

    fn run<S: SimdF64>(self) -> f64 {
        first(Point::new(S::splat(self.0), S::splat(0.0), self.1).c)
    }
}

/// A random pair of points: anywhere, close to each other, next to the antipode, on the same or on
/// opposite parallels, at a cusp of the astroid, next to a pole, or half a revolution apart, up to a
/// rest that the difference of the longitudes loses.
fn pair(k: usize, rng: &mut Rng, series: &InverseSeries) -> [f64; 4] {
    let (mut lat1, mut lon1) = (rng.latitude(), 360.0 * rng.next() - 180.0);
    if rng.next() < 0.2 {
        lat1 = rng.sign() * (90.0 - rng.power(-13.0, 1.0));
    }
    if rng.next() < 0.2 {
        lat1 = rng.sign() * rng.power(-20.0, 1.0);
    }
    if rng.next() < 0.2 {
        lon1 = 0.0;
    }
    let (lat2, lon2) = match k % 7 {
        0 => (rng.latitude(), 360.0 * rng.next() - 180.0),
        1 => (lat1 + rng.sign() * rng.power(-14.0, 1.0), lon1 + rng.sign() * rng.power(-14.0, 1.0)),
        2 => (
            -lat1 + rng.sign() * rng.power(-14.0, 1.0),
            lon1 + 180.0 + rng.sign() * rng.power(-14.0, 1.0),
        ),
        3 => (rng.sign() * lat1, lon1 + rng.power(-10.0, 2.2)),
        4 => {
            let q = if rng.next() < 0.3 { 0.0 } else { rng.power(-16.0, -9.0) };
            let c = dispatch(Reduced(lat1, series));
            let (xi, g) = (rng.power(-18.0, -8.0) * c, q.to_radians() / c.max(1e-17));
            // The missing longitude after half a revolution
            let mean = series.longitude.a.iter().rev();
            let mean = mean.fold(0.0, |sum, a| sum * (1.0 - c * c) + a);
            let missing = std::f64::consts::PI * series.e2 * c * mean;
            let x = xi / xi.hypot(g) * missing + xi;
            (-lat1 + rng.sign() * q, lon1 + rng.sign() * (180.0 - x.to_degrees()))
        }
        5 => (rng.sign() * (90.0 - rng.power(-13.0, 1.9)), lon1 + 180.0 * rng.next()),
        _ => {
            lon1 = rng.sign() * rng.power(-25.0, -13.8);
            let far = rng.sign() * lat1 + rng.sign() * rng.power(-14.0, 1.0);
            (if rng.next() < 0.5 { far } else { rng.latitude() }, 180.0)
        }
    };
    // The same meridian with another number
    if rng.next() < 0.3 {
        let (other, rest) = sum(lon1, if lon1 > 0.0 { -360.0 } else { 360.0 });
        lon1 = if rest == 0.0 { other } else { lon1 };
    }
    [lat1, lon1, lat2.clamp(-90.0, 90.0), lon2]
}

/// `x + y`, and what this number lacks.
fn sum(x: f64, y: f64) -> (f64, f64) {
    let s = x + y;
    let t = s - x;
    (s, (x - (s - t)) + (y - t))
}

/// `x + y` without rounding.
fn exact(x: f64, y: f64) -> I {
    let (s, rest) = sum(x, y);
    I::point(s).add(I::point(rest))
}

/// The longitudes of the pair or of its mirror image with the second point to the east, their
/// difference without whole revolutions, and the rest that this number lacks.
fn eastward(lon1: f64, lon2: f64) -> [f64; 4] {
    let (d, rest) = sum(lon2, -lon1);
    let d = d - 360.0 * (d / 360.0).round_ties_even();
    if d < 0.0 || d == 0.0 && rest < 0.0 {
        [-lon1, -lon2, -d, -rest]
    } else {
        [lon1, lon2, d, rest]
    }
}

/// Compares `count` pairs of points with their intervals. Writes the pairs that have a result, with
/// their lengths and the bounds of the errors, to a file. Returns whether all numbers were inside.
pub fn audit(
    count: usize,
    seed: u64,
    file: &str,
    enough: impl Fn(&Outcome) -> bool,
    series: &InverseSeries,
) -> bool {
    let mut rng = Rng(seed);
    let mut out = Vec::<u8>::new();
    let (mut pairs, mut bad) = ([0usize; 3], 0usize);
    for k in 0..count {
        let points = pair(k, &mut rng, series);
        let [lat1, lon1, lat2, lon2] = points;
        // The first point is the one farther from the equator, on the northern side
        let (mut u, mut v) = if lat1.abs() >= lat2.abs() { (lat1, lat2) } else { (lat2, lat1) };
        if u < 0.0 {
            (u, v) = (-u, -v);
        }
        let [mut lon1, mut lon2, d, mut rest] = eastward(lon1, lon2);
        if d == 180.0 && rest > 0.0 {
            // A pair with the opposite rest is the mirror image
            let mut others =
                [[rest, 180.0], [-180.0 - rest, 360.0]].map(|[x, y]| eastward(x, y)).into_iter();
            [lon1, lon2, _, rest] =
                others.find(|o| o[2] == 180.0 && o[3] == -rest).expect("a pair for each rest");
        }
        if u == v && d == 0.0 && rest == 0.0 || u == 90.0 && v.abs() == 90.0 {
            continue;
        }
        assert!((0.0..=180.0).contains(&d));
        let rest = I::point(rest);
        let kind = match (u < 1.0, v < 0.0, d <= 90.0) {
            (false, false, _) | (true, false, true) => Kind::Same,
            (false, true, _) | (true, true, false) => Kind::Other,
            (true, false, false) => Kind::SameLow,
            (true, true, true) => Kind::OtherLow,
        };
        let cell = Cell { kind, p: I::ZERO, q: I::ZERO, l: I::ZERO };
        let (p, q) = if cell.low() {
            (I::point(u), I::point(v.abs()))
        } else {
            (clip(exact(90.0, -u)), clip(exact(u, -v.abs())))
        };
        let l = if cell.back() { exact(180.0, -d).sub(rest) } else { I::point(d).add(rest) };
        let cell = Cell { kind, p, q, l: clip(l) };
        let near = dispatch(Itself([u, lon1, v, lon2], series));
        SEEN.set(Seen::NOTHING);
        let mut part = Part::Regular;
        let outcome = if let Some([place, xi, eta]) = near {
            WITNESS.set([u, v, lon1, lon2, xi, eta]);
            // The box belongs to the solution, which is close to the place of the second geodesic
            part = Part::Antipodal;
            let place = clip(I::point(place).wider(xi.hypot(eta) * 2e-6)).mul(DEGREE);
            let outcome = bound(&Cell { l: place, ..cell }, part, series);
            if SEEN.get().runs > 0 {
                outcome
            } else {
                part = Part::Cusp;
                let start = clip(I::point(xi).wider(1e-12 * xi + 1e-30 * TINY)).mul(DEGREE);
                bound(&Cell { l: start, ..cell }, part, series)
            }
        } else {
            WITNESS.set([u, v, lon1, lon2, f64::NAN, f64::NAN]);
            bound(&cell, part, series)
        };
        WITNESS.set(NOBODY);
        let seen = SEEN.get();
        pairs[part as usize] += 1;
        let good = seen.runs > seen.outside && returned(seen.length, points, series);
        if !good || !outcome.is_some_and(|o| enough(&o)) {
            bad += 1;
            if bad <= 5 {
                println!("{u:e} {lon1:e} {v:e} {lon2:e}: {part:?} {cell:?} {seen:?} {outcome:?}");
            }
        }
        for x in [u, lon1, v, lon2, seen.length, seen.bound] {
            out.extend(x.to_le_bytes());
        }
    }
    println!(
        "{{\"pairs\": {}, \"antipodal\": {}, \"cusps\": {}, \"outside\": {bad}}}",
        pairs.iter().sum::<usize>(),
        pairs[1],
        pairs[2]
    );
    std::fs::write(file, out).expect("the file of the pairs");
    bad == 0
}
