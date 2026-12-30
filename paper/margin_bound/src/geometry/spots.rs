//! The value of `2 pi K`, its rates, the arc and the cost at the place of a guess.
//!
//! The starts of both lines enter only through a few numbers whose errors `ends.rs` bounds. Boxes of the
//! azimuth of the geodesic at its node, of the bearing, and of the place are therefore sufficient.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use super::ends::{Box4, Cell, FRAC_1_TAU, SMALLEST, STEEPEST, cells};
use super::guess::{self, Frame, Here, Rough, Shared, Spot, turned};
use crate::interval::{I, up};
use crate::near::{Near, Sign, U, courses};
use crate::simd::single::SimdF32;

/// What `ends.rs` finds for the numbers of one line alone.
#[derive(Copy, Clone, Debug, Default)]
pub(super) struct Starts {
    /// Errors of the arc and of the length up to the start of the geodesic, and of the length of the
    /// meridian up to the start of the loxodrome.
    pub x_1: f64,
    pub s_1: f64,
    pub m_r: f64,
    /// Error of `2 pi K` at the four vertices, for each unit of [`Frame::noise`], together with the
    /// rounding errors that are proportional to this value.
    pub vertex: f64,
    /// Error of `2 pi K` at the node in the same unit.
    pub turns: f64,
}

/// Largest errors at the places of guesses.
#[derive(Copy, Clone, Debug, Default)]
pub(super) struct Values {
    /// Of `2 pi K`, for each unit of [`Frame::noise`], without [`Starts::vertex`], and of the Taylor
    /// polynomial of this value for a step of half the cosine of the latitude.
    pub value: f64,
    pub polynomial: f64,
    /// Of `steep`, for each unit of `(1 + |tan(alpha_r)|) cos(beta)`, and of `there`, for each unit of
    /// `cos(beta)^2`, after the step.
    pub steep: f64,
    pub there: f64,
}

/// The place of a guess is at most so far away from the vertex: `tan(chi / 2) <= 4`.
const FARTHEST: f64 = 4.000_01;
/// Parts of a step to one side.
const STEPS: usize = 8;

/// What all places of a geodesic have in common, for one box of its azimuth at the node and of the
/// bearing. The starts have no influence on the numbers that are used here, except for their errors.
fn frames(node: Cell, bearing: Cell, starts: &Starts, rough: &Rough) -> Vec<Shared<Near>> {
    let half = Cell { small_sine: true, a: 0.3465, b: 0.3466 };
    // A start next to the equator leaves the smallest unit for the rounding errors
    let equator = Cell { small_sine: true, a: 30.0, b: 30.001 };
    let lines = Box4 { node, start: half, from_r: equator, bearing, signs: [false; 3] };
    // Any number up to `size` with an error
    let any = |size: f64, err: f64| Near::new(I::around(size), err, f64::INFINITY);
    let mut all = Vec::new();
    for turning in [true, false] {
        let Some(lines) = lines.lines(turning, true) else { continue };
        courses(|| {
            let frame = Frame::new(&lines, rough);
            all.push(Shared {
                x_1: any(1.571, starts.x_1),
                s_1: any(1.577, starts.s_1),
                m_r: any(1.577, starts.m_r),
                ..frame.shared(frame.turns, rough)
            });
        });
    }
    all
}

/// The place with the coordinate `z`, on each course.
fn places(shared: &Shared<Near>, [a, b]: [f64; 2], rough: &Rough) -> Vec<Here<Near>> {
    let mut all = Vec::new();
    courses(|| all.push(shared.at(Near::exact(I::new(a, b)), rough)));
    all.retain(|here| here.ts.x.lo <= FARTHEST && here.ts.x.hi >= -FARTHEST);
    for here in &mut all {
        // The sine and the cosine as functions of the tangent of half the arc, which rise or fall there
        let ts = here.ts.x;
        let sine = |x: f64| 2.0 * x / (1.0 + x * x);
        let cosine = |x: f64| (1.0 - x * x) / (1.0 + x * x);
        let (a, b) = (sine(ts.lo), sine(ts.hi));
        let turns = |x: f64| ts.lo <= x && x <= ts.hi;
        let lo = if turns(-1.0) { -1.0 } else { a.min(b) };
        let hi = if turns(1.0) { 1.0 } else { a.max(b) };
        here.sin = sharper(here.sin, lo, hi);
        here.cos = sharper(here.cos, cosine(ts.mag()), cosine(ts.mig()));
    }
    all
}

/// The same number with a better interval, whose ends come from functions of the C library.
fn sharper(x: Near, lo: f64, hi: f64) -> Near {
    let x_i = x.x.meet(I::new(lo - 1e-14, hi + 1e-14)).expect("the same number");
    Near::new(x_i, x.err, x.rel)
}

/// A part of a step of at most half the cosine of the latitude, `i < 2 STEPS`.
fn part(i: usize, cos_beta: f64) -> Near {
    let end = |i: usize| (i as f64 / STEPS as f64 - 1.0) * up(0.5 * cos_beta);
    Near::exact(I::new(end(i), end(i + 1)))
}

impl Values {
    fn new(shared: &Shared<Near>, z: [f64; 2], rough: &Rough) -> Self {
        let mut all = Self::default();
        let noise = shared.noise.x.lo;
        let slope = 1.0 + shared.slope.x.lo;
        let places = places(shared, z, rough);
        let Some(here) = places.first() else { return all };
        for here in &places {
            // Rounding errors of the value and of the target, which are the size of the value
            let e = up(here.h.err + 4.6 * U * here.h.x.mag());
            all.value = all.value.max(up(e / noise));
        }
        let rates = shared.rates(here.sin, here.cos, rough);
        // The Taylor polynomial at a step of half the cosine of the latitude
        let cos_beta = up(1.0 / rates.per_cos_sq.x.lo).sqrt();
        let mut error = 0.0;
        for (i, g) in rates.g.iter().enumerate() {
            let n = (i + 1) as f64;
            let power = up((0.5 * cos_beta).powi(i as i32 + 1));
            // The products and the powers of the step, the sum, and the difference of the value and the
            // target, which is not much larger than the sum of all terms
            error = up(error + (rates.w * *g).err * power / n + 24.0 * U * g.x.mag() * power / n);
        }
        all.polynomial = up(error / noise);
        for i in 0..2 * STEPS {
            let [sin, _] = turned([here.sin, here.cos], part(i, cos_beta));
            let steep = rates.w * (shared.slope * shared.c0).fnmadd(sin, shared.s0);
            let there = (shared.c0 * shared.c0).fma(sin * sin, shared.s0 * shared.s0);
            all.steep = all.steep.max(up(steep.err / (slope * there.x.lo.sqrt())));
            all.there = all.there.max(up(there.err / there.x.lo));
        }
        all
    }

    fn merge(&mut self, o: &Self) {
        self.value = self.value.max(o.value);
        self.polynomial = self.polynomial.max(o.polynomial);
        self.steep = self.steep.max(o.steep);
        self.there = self.there.max(o.there);
    }

    fn below(&self, limit: &Self) -> bool {
        self.value <= limit.value
            && self.polynomial <= limit.polynomial
            && self.steep <= limit.steep
            && self.there <= limit.there
    }
}

/// Divides all boxes until the bounds are at most `limit`.
pub(super) fn values(starts: &Starts, rough: &Rough, width: f64, limit: Values) -> (Values, usize) {
    let mut work = Vec::new();
    for &node in &cells(width, SMALLEST, SMALLEST) {
        for &bearing in &cells(width, f64::INFINITY, STEEPEST) {
            work.push((node, bearing));
        }
    }
    // `t sinh(z) <= 4` with `t >= 5e-7` leaves less than 17 for `z`
    let n = (17.0 / width).ceil() as i32;
    let next = AtomicUsize::new(0);
    let total = Mutex::new((Values::default(), 0usize));
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, usize::from) {
            scope.spawn(|| {
                let (mut all, mut count) = (Values::default(), 0);
                while let Some(&(node, bearing)) = work.get(next.fetch_add(1, Relaxed)) {
                    let z = (-n..n).map(|i| [i as f64 * width, (i + 1) as f64 * width]).collect();
                    let mut stack: Vec<(Cell, Cell, Vec<[f64; 2]>)> = vec![(node, bearing, z)];
                    while let Some((node, bearing, mut z)) = stack.pop() {
                        let shared = frames(node, bearing, starts, rough);
                        let mut rest = Vec::new();
                        while let Some([a, b]) = z.pop() {
                            let mut found = Values::default();
                            for s in &shared {
                                found.merge(&Values::new(s, [a, b], rough));
                            }
                            let middle = 0.5 * (a + b);
                            if found.below(&limit) {
                                all.merge(&found);
                                count += 1;
                            } else if b - a > 0.3 * (node.b - node.a) {
                                z.extend([[a, middle], [middle, b]]);
                            } else {
                                rest.push([a, b]);
                            }
                        }
                        if !rest.is_empty() {
                            assert!(node.b - node.a > 1e-4, "{node:?} {bearing:?} {rest:?}");
                            // The bearing enters only by a factor
                            let bearings = if bearing.b - bearing.a > 2.0 * (node.b - node.a) {
                                bearing.split().to_vec()
                            } else {
                                vec![bearing]
                            };
                            for bearing in bearings {
                                for node in node.split() {
                                    stack.push((node, bearing, rest.clone()));
                                }
                            }
                        }
                    }
                }
                let mut t = total.lock().unwrap();
                t.0.merge(&all);
                t.1 += count;
            });
        }
    });
    total.into_inner().unwrap()
}

/// Largest errors of the arc from the start, and of the cost for each unit of `1 + 1 / |cos(alpha_r)|`.
#[derive(Copy, Clone, Debug, Default)]
pub(super) struct Costs {
    pub arc: f64,
    pub cost: f64,
}

impl Costs {
    fn new(shared: &Shared<Near>, z: [f64; 2], rough: &Rough) -> Self {
        let mut all = Self::default();
        let stretch = 1.0 + shared.stretch.x.lo;
        let places = places(shared, z, rough);
        let Some(here) = places.first() else { return all };
        let cos_sq = (shared.c0 * shared.c0).fma(here.sin * here.sin, shared.s0 * shared.s0);
        let cos_beta = up(cos_sq.x.hi).sqrt();
        for i in 0..2 * STEPS {
            let step = part(i, cos_beta);
            let [sin, cos] = turned([here.sin, here.cos], step);
            for here in &places {
                // The meridian up to the start of the loxodrome has any sign, so that the one of the latitude
                // does not matter
                let sign = |s| Near::exact(I::ZERO).with_zero(s);
                for side in [sign(Sign::Plus), sign(Sign::Minus)] {
                    for (i, before) in [(-1.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                        courses(|| {
                            let pi = Near::splat(std::f32::consts::PI);
                            let quarter = Near::splat(std::f32::consts::FRAC_PI_2);
                            let x = Near::splat(i).fma(pi, quarter) - (here.chi + step).flip(side);
                            let zero = Near::splat(0.0);
                            let to = Spot {
                                x,
                                sin,
                                cos,
                                odd: zero,
                                side,
                                error: zero,
                                gap: zero,
                                known: true,
                            };
                            let [arc, cost] = shared.cost(&to, Near::splat(before), rough);
                            all.arc = all.arc.max(arc.err);
                            all.cost = all.cost.max(up(cost.err / stretch));
                        });
                    }
                }
            }
        }
        all
    }
}

/// The same for the arc and the cost. For a given place, the error of the cost is a linear function of
/// `1 / |cos(alpha_r)|`, so that its quotient with `1 + 1 / |cos(alpha_r)|` is largest at one of both ends.
pub(super) fn costs(starts: &Starts, rough: &Rough, width: f64, limit: Costs) -> (Costs, usize) {
    let work = cells(width, SMALLEST, SMALLEST);
    let n = (17.0 / width).ceil() as i32;
    let next = AtomicUsize::new(0);
    let total = Mutex::new((Costs::default(), 0usize));
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, usize::from) {
            scope.spawn(|| {
                let (mut all, mut count) = (Costs::default(), 0);
                while let Some(&node) = work.get(next.fetch_add(1, Relaxed)) {
                    let z = (-n..n).map(|i| [i as f64 * width, (i + 1) as f64 * width]).collect();
                    let mut stack: Vec<(Cell, Vec<[f64; 2]>)> = vec![(node, z)];
                    while let Some((node, mut z)) = stack.pop() {
                        let ends = [
                            Cell { small_sine: true, a: 12.0, b: 12.001 },
                            Cell { small_sine: false, a: STEEPEST, b: STEEPEST + 0.001 },
                        ];
                        let shared: Vec<_> =
                            ends.iter().flat_map(|&end| frames(node, end, starts, rough)).collect();
                        let mut rest = Vec::new();
                        while let Some([a, b]) = z.pop() {
                            let mut found = Costs::default();
                            for s in &shared {
                                let o = Costs::new(s, [a, b], rough);
                                found = Costs {
                                    arc: found.arc.max(o.arc),
                                    cost: found.cost.max(o.cost),
                                };
                            }
                            let middle = 0.5 * (a + b);
                            if found.arc <= limit.arc && found.cost <= limit.cost {
                                all = Costs {
                                    arc: found.arc.max(all.arc),
                                    cost: found.cost.max(all.cost),
                                };
                                count += 1;
                            } else if b - a > 0.6 * (node.b - node.a) {
                                z.extend([[a, middle], [middle, b]]);
                            } else {
                                rest.push([a, b]);
                            }
                        }
                        if !rest.is_empty() {
                            assert!(node.b - node.a > 1e-4, "{node:?} {rest:?}");
                            stack.extend(node.split().map(|node| (node, rest.clone())));
                        }
                    }
                }
                let mut t = total.lock().unwrap();
                t.0 = Costs { arc: all.arc.max(t.0.arc), cost: all.cost.max(t.0.cost) };
                t.1 += count;
            });
        }
    });
    total.into_inner().unwrap()
}

/// Errors of `K` at a given place: for each unit of `(1 + |tan(alpha_r)|) / cos(beta)`, and for each unit of
/// `1 + |tan(alpha_r)|`.
#[derive(Copy, Clone, Debug)]
pub(super) struct Given {
    pub place: f64,
    pub sheet: f64,
    /// Largest error (turns) with which the program works.
    pub certain: f64,
}

/// Checks both bounds for all places up to a revolution and a half away from the node. The result is the
/// largest quotient of an error and of its bound.
pub(super) fn given(starts: &Starts, rough: &Rough, width: f64, limit: Given) -> (f64, usize) {
    let mut work = Vec::new();
    for &node in &cells(width, SMALLEST, SMALLEST) {
        for &bearing in &cells(width, f64::INFINITY, STEEPEST) {
            work.push((node, bearing));
        }
    }
    let far = 1.5 * std::f64::consts::PI + 0.01;
    let n = (2.0 * far / width).ceil() as usize;
    let part = |i: usize| -far + 2.0 * far * i as f64 / n as f64;
    let next = AtomicUsize::new(0);
    let total = Mutex::new((0.0f64, 0usize));
    let half = Cell { small_sine: true, a: 0.3465, b: 0.3466 };
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, usize::from) {
            scope.spawn(|| {
                let (mut most, mut count) = (0.0f64, 0);
                while let Some(&(node, bearing)) = work.get(next.fetch_add(1, Relaxed)) {
                    let mut all = Vec::new();
                    for from_r in cells(2.0, SMALLEST, SMALLEST) {
                        for signs in [[false; 3], [false, false, true]] {
                            for turning in [true, false] {
                                let lines = Box4 { node, start: half, from_r, bearing, signs };
                                let Some(lines) = lines.lines(turning, true) else { continue };
                                courses(|| all.push(Frame::new(&lines, rough)));
                            }
                        }
                    }
                    let mut places: Vec<_> = (0..n).map(|i| [part(i), part(i + 1)]).collect();
                    while let Some([a, b]) = places.pop() {
                        let mut worst = 0.0f64;
                        for frame in &all {
                            // The length from the node in units of the mean length of a radian, whose rest after
                            // whole revolutions is rounded
                            let per_length = Near::splat(1.0) / frame.length;
                            let start = Near::new(I::around(1.577), starts.s_1, f64::INFINITY);
                            let reach = Near::new(I::around(3.1416), 3.1416 * U, f64::INFINITY);
                            let y = start.fma(per_length, reach);
                            let y = Near::new(I::new(a, b), y.err, f64::INFINITY);
                            // `2 pi K` at the node. Up to 16 revolutions change it by the excess
                            let slope = 1.0 + frame.slope.x.lo;
                            let noise = frame.noise.x.lo;
                            // Another start of the geodesic changes its longitude by less than 2
                            let turns = Near::new(
                                I::around(frame.turns.x.mag() + 2.0),
                                up(starts.turns * noise).max(frame.turns.err),
                                f64::INFINITY,
                            );
                            let rounds = Near::new(I::around(16.0), 0.0, 0.0);
                            let tau = Near::splat(std::f32::consts::TAU);
                            let turns = (tau * rounds).fnmadd(frame.excess, turns);
                            courses(|| {
                                let to = guess::Given::new(frame, y, per_length, turns, rough);
                                let k = to.value * Near::splat(FRAC_1_TAU);
                                // The bound itself is rounded, and so are two sums
                                let error = up(k.err + U * (3.0 * k.x.mag() + 4.0));
                                let bound = noise * limit.sheet
                                    + slope * limit.place * to.per_cos.x.lo.max(1.0);
                                // The program leaves places over at which the bound is larger
                                if bound <= limit.certain {
                                    worst = worst.max(up(error / bound));
                                }
                            });
                        }
                        if worst <= 1.0 {
                            most = most.max(worst);
                            count += 1;
                        } else {
                            assert!(b - a > 1e-9, "{node:?} {bearing:?} {a} {b} {worst}");
                            let middle = 0.5 * (a + b);
                            places.extend([[a, middle], [middle, b]]);
                        }
                    }
                }
                let mut t = total.lock().unwrap();
                t.0 = t.0.max(most);
                t.1 += count;
            });
        }
    });
    total.into_inner().unwrap()
}
