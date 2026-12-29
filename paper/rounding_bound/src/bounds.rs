//! Bounds of the rounding errors for all pairs of points of a box.

use std::cell::Cell as Shared;

use crate::cells::{Case, Cell, Latitudes, PI, Part, RADIAN, clip, sine_of_degrees, slowness};
use crate::geodesic::inverse_samples::{InverseSeries, Pair, Place, Point, antipodes, opposite};
use crate::interval::I;
use crate::tape::{self, Facts, N, TAPE, Tag};

/// Next to the antipode the computed start is closer to the solution than this, in units of the
/// distance `rho` from the antipode. The theory gives 0.0013 for the exact start.
const START: f64 = 0.0014;
/// Then the step from there is shorter than this, and so is its first term.
const STEP: f64 = 0.00147;
/// In exact arithmetic the step leads to a place that is closer to the solution than this.
const PLACE: f64 = 7e-8;
/// Largest rounding error of the step. All of these numbers are in units of `rho`.
const STEP_ERROR: f64 = 9e-7;
/// The slopes `d lambda / d omega` at both places differ at most by this part of them.
const TURN: f64 = 0.0101;
/// Error of the longitude that is missing at the second place, in units of `sqrt(b)`, because a
/// polynomial of degree 2 replaces the integrand.
const ROUGH: f64 = 8.8e-12;
/// Largest distance, and the semi-major axis, in meters.
const LONGEST: f64 = 2.000_4e7;
const AXIS: f64 = 6_378_137.0;
/// Around the cusps of the astroid, `rho < CUSP varpi` and `g < SHARP rho`, the rounding errors of the
/// start can be larger than `rho`. The computed start satisfies `xi < 1.25 CUSP varpi`, and the
/// distance from the solution changes the length by less than `HAIR` meters.
const CUSP: f64 = 1e-7;
const SHARP: f64 = 2e-4;
const HAIR: f64 = 1e-12;

/// Result for one box: the largest error over all courses of the program, the smallest length, and
/// the number of courses.
#[derive(Copy, Clone, Debug)]
pub struct Outcome {
    pub error: f64,
    pub shortest: f64,
    pub runs: usize,
}

impl Outcome {
    /// For boxes without pairs of the part that is asked for.
    const NOTHING: Outcome = Outcome { error: 0.0, shortest: f64::INFINITY, runs: 0 };

    fn and(self, other: Outcome) -> Outcome {
        Outcome {
            error: self.error.max(other.error),
            shortest: self.shortest.min(other.shortest),
            runs: self.runs + other.runs,
        }
    }
}

/// Bound of the rounding errors in one box, if it can be given without dividing the box.
pub fn bound(cell: &Cell, part: Part, series: &InverseSeries) -> Option<Outcome> {
    match part {
        Part::Regular => regular(cell, series),
        Part::Antipodal => antipodal(cell, series),
        Part::Cusp => cusp(cell, series),
    }
}

/// Pairs that the program does not count as next to the antipode.
fn regular(cell: &Cell, series: &InverseSeries) -> Option<Outcome> {
    if cell.tiny() {
        return Some(Outcome::NOTHING);
    }
    let [height, width] = cell.antipode();
    if height.hi < 21.0 && width.hi < 21.0 {
        // The pairs with 16 (1 + cos(sigma)) < b, that is, with
        // m^2 = sin(width / 2)^2 + m_0^2 < 1 / 32, belong to the other part
        let sine = sine_of_degrees(I::new(0.0, 0.5 * width.hi)).hi;
        if sine * sine + Latitudes::of(cell).m02.hi < 0.031_249_9 {
            return Some(Outcome::NOTHING);
        }
    }
    let mut all = Outcome::NOTHING;
    for &case in cell.cases() {
        all = all.and(regular_case(cell, case, series)?);
    }
    Some(all)
}

fn regular_case(cell: &Cell, case: Case, series: &InverseSeries) -> Option<Outcome> {
    let (u, v, facts) = cell.facts(case);
    let w = WITNESS.get();
    courses(facts, || {
        let [lat1, lat2, lon1, lon2] = points(u, v, facts, w);
        let (p, q) = (Point::new(lat1, lon1, series), Point::new(lat2, lon2, series));
        let pair = Pair::new(&p, &q, series);
        let (start, near) = pair.start(series);
        if near {
            return Some(Outcome::NOTHING);
        }
        let sample = pair.sample(&start, series);
        let s = pair.length(&start, &sample, series);
        let error = TAPE.with_borrow_mut(|t| t.effect(s));
        witnessed(s, error);
        Some(Outcome { error, shortest: s.v.lo, runs: 1 })
    })
}

/// Pairs next to the antipode, outside of the cusps.
fn antipodal(cell: &Cell, series: &InverseSeries) -> Option<Outcome> {
    let (one, two, half) = (I::ONE, I::point(2.0), I::point(0.5));
    let Latitudes { b, m02, g, varpi } = Latitudes::of(cell);
    // xi / 2, and m^2 = sin(xi / 2)^2 + m_0^2
    let xi = cell.l.mul(RADIAN);
    let h = xi.mul(half);
    let (sh, ch) = (tape::sine(h), tape::cosine(h));
    let sh = clip(sh);
    let m2 = sh.square().add(m02);
    if m2.lo > 0.031_250_1 {
        return Some(Outcome::NOTHING);
    }
    let rho = xi.square().add(g.square()).sqrt();
    if rho.hi < CUSP * varpi.lo && g.hi < SHARP * rho.lo {
        return Some(Outcome::NOTHING);
    }
    let m2 = I::new(m2.lo, m2.hi.min(0.04));
    // S = sqrt(b) cos(xi / 2) sin(xi / 2) / m / sqrt(1 - b m^2)
    let share =
        |s: f64, m0: f64| if s == 0.0 { 0.0 } else { 1.0 / (1.0 + (m0 / s).powi(2)).sqrt() };
    let share = I::new(
        share(sh.lo, m02.hi.sqrt()) * (1.0 - 1e-14),
        (share(sh.hi, m02.lo.sqrt()) * (1.0 + 1e-14)).min(1.0),
    );
    let bm2 = b.mul(m2);
    let big_s = b.sqrt().mul(ch).mul(share).div(one.sub(bm2).sqrt());
    let big_s = I::new(big_s.lo, big_s.hi.min(1.0));
    // The arc is pi - 2 arcsin(y) for y^2 = b m^2 < 0.04
    let short = two.mul(bm2.sqrt()).mul(one.add(I::new(0.0, 0.18).mul(bm2)));
    let gamma = big_s.mul(PI.sub(short)).mul(slowness());
    let start = clip(xi.wider(START * rho.hi));
    let ways = Ways {
        x: xi.add(gamma),
        start,
        g,
        ahead: gamma.wider(START * rho.hi),
        step: I::around(STEP * rho.hi),
        away: Some((rho, b.sqrt().hi)),
    };
    two_geodesics(cell, &ways, series)
}

/// Pairs around the cusps. Here `l` is the computed start in degrees.
fn cusp(cell: &Cell, series: &InverseSeries) -> Option<Outcome> {
    let Latitudes { g, varpi, .. } = Latitudes::of(cell);
    let xi = cell.l.mul(RADIAN);
    if xi.lo > 1.25 * CUSP * varpi.hi || g.lo > SHARP * CUSP * varpi.hi {
        return Some(Outcome::NOTHING);
    }
    // pi - lambda differs from varpi by less than this
    let x = varpi.mul(I::new(1.0 - 3e-7, 1.0 + 3e-7));
    let rho = xi.square().add(g.square()).sqrt();
    let step = I::around(rho.hi / 511.0);
    let ways = Ways { x, start: xi, g, ahead: x.sub(xi), step, away: None };
    two_geodesics(cell, &ways, series)
}

/// Ranges of the numbers next to the antipode: `x = pi - lambda`, the start `xi`, the distance `g` of
/// the latitudes, `x - xi`, and the step, together with `rho` and `sqrt(b)` outside of the cusps.
struct Ways {
    x: I,
    start: I,
    g: I,
    ahead: I,
    step: I,
    away: Option<(I, f64)>,
}

/// The program for points next to the antipode from the start on. The start and the rounded step are
/// numbers of their own, because the formula for the length holds for all places close to the
/// solution. The bound contains the error of this formula.
fn two_geodesics(cell: &Cell, ways: &Ways, series: &InverseSeries) -> Option<Outcome> {
    let (u, v, facts) = cell.facts_for(ways.x);
    let first = if ways.away.is_some() { ways.step } else { I::ZERO };
    let facts = Facts { ahead: ways.ahead, step: ways.step, first, ..facts };
    let w = WITNESS.get();
    courses(facts, || {
        let [lat1, lat2, lon1, lon2] = points(u, v, facts, w);
        let [xi, eta] = TAPE.with_borrow_mut(|t| {
            let g = ways.g.wider(1e-6 * ways.g.hi);
            [t.leaf(ways.start, Tag::Xi).with(w[4]), t.leaf(g, Tag::None).with(w[5])]
        });
        let (p, q) = (Point::new(lat1, lon1, series), Point::new(lat2, lon2, series));
        let (pair, x) = antipodes(&p, &q, series);
        let (start, sample, _) = opposite(&pair, &Place { x, xi, eta }, series);
        let s = pair.length(&start, &sample, series);
        let mut error = TAPE.with_borrow_mut(|t| t.effect(s));
        if let Some((rho, root)) = ways.away {
            let step = TAPE.with_borrow_mut(|t| {
                let step = t.step;
                t.effect(step)
            });
            if !(step <= STEP_ERROR * rho.lo) {
                return None;
            }
            error +=
                misplaced(PLACE * rho.hi + step, rho, root, start.stretch.v, sample.circle.rate.v);
        } else {
            error += HAIR;
        }
        // Not for a pair whose start is elsewhere
        if xi.x >= ways.start.lo && xi.x <= ways.start.hi {
            witnessed(s, error);
        }
        Some(Outcome { error, shortest: s.v.lo, runs: 1 })
    })
}

/// Error of the formula for the length at a place whose distance from the solution is at most `d`.
///
/// The length of the geodesic there and its first two derivatives with respect to the longitude give
/// the length, `s = s(x) + a (S delta + S' delta^2 / (2 lambda'))`, with an error of third order in
/// `d / rho`. The program takes the slope `lambda'` from the first place and `delta` from a
/// polynomial of degree 2. `stretch` is the reciprocal of this slope, and `rate` is `S'`.
fn misplaced(d: f64, rho: I, root: f64, stretch: I, rate: I) -> f64 {
    if !(stretch.lo > 0.0) {
        return f64::INFINITY;
    }
    let delta = 1.02 * d / stretch.lo;
    let rough = ROUGH * root;
    let square = TURN * (delta + rough).powi(2) + rough * (2.0 * delta + rough);
    let second = 0.5 * AXIS * rate.mag() * stretch.hi * (1.0 + TURN) * square;
    let third = 1.68 * (d / rho.lo).powi(3) * LONGEST;
    (second + third) * (1.0 + 1e-12)
}

/// Both points as numbers on the tape.
fn points(u: I, v: I, facts: Facts, w: Witness) -> [N; 4] {
    TAPE.with_borrow_mut(|t| {
        [
            t.leaf(u, Tag::Lat1).with(w[0]),
            t.leaf(v, Tag::Lat2).with(w[1]),
            // Only the difference of the longitudes matters
            N::fixed(I::ZERO, Tag::Lon1).with(w[2]),
            t.leaf(facts.exact, Tag::Lon2).with(w[3]),
        ]
    })
}

/// Runs the program once for each course that some pairs of the box can take. There is no result if one
/// of these runs could not be bounded.
fn courses(facts: Facts, run: impl Fn() -> Option<Outcome>) -> Option<Outcome> {
    let mut all = Outcome::NOTHING;
    TAPE.with_borrow_mut(|t| t.reset(facts));
    loop {
        TAPE.with_borrow_mut(|t| t.begin());
        let outcome = run();
        let (failed, empty) = TAPE.with_borrow(|t| (t.failed, t.empty));
        if !empty {
            if failed {
                return None;
            }
            all = all.and(outcome?);
        }
        if !TAPE.with_borrow_mut(|t| t.next()) {
            return Some(all);
        }
    }
}

/// A pair of points that the runs carry along: two latitudes, two longitudes, and next to the antipode
/// the computed start and the distance of the latitudes.
pub type Witness = [f64; 6];
pub const NOBODY: Witness = [f64::NAN; 6];

/// What the runs say about this pair: how many followed its course, in how many of them a number was
/// outside of its interval, its length, and the bound of its error.
#[derive(Copy, Clone, Debug)]
pub struct Seen {
    pub runs: usize,
    pub outside: usize,
    pub length: f64,
    pub bound: f64,
}

impl Seen {
    pub const NOTHING: Seen = Seen { runs: 0, outside: 0, length: f64::NAN, bound: 0.0 };
}

thread_local! {
    pub static WITNESS: Shared<Witness> = const { Shared::new(NOBODY) };
    pub static SEEN: Shared<Seen> = const { Shared::new(Seen::NOTHING) };
}

fn witnessed(s: N, error: f64) {
    if s.x.is_nan() || TAPE.with_borrow(|t| t.astray) {
        return;
    }
    let mut seen = SEEN.get();
    seen.runs += 1;
    if s.outside.is_some() || TAPE.with_borrow(|t| t.empty) {
        seen.outside += 1;
        if std::env::var("WHERE").is_ok() {
            println!("outside at {:?}", s.outside);
        }
    }
    (seen.length, seen.bound) = (s.x, seen.bound.max(error));
    SEEN.set(seen);
}
