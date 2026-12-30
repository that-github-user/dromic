//! `K` and the costs at the places where one of them can change its direction.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use super::guess::{Frame, Lines, Places, Rough};
use super::spots::Starts;
use crate::interval::{I, up};
use crate::near::{Near, Sign, U, courses};
use crate::simd::single::SimdF32;

/// A cell of angles between 0 and a quarter turn: its sine or its cosine lies between `e^-b` and `e^-a`.
#[derive(Copy, Clone, Debug)]
pub(super) struct Cell {
    /// Whether the numbers belong to the sine, and otherwise to the cosine.
    pub small_sine: bool,
    pub a: f64,
    pub b: f64,
}

/// The sines and cosines that the kernel takes are at least `e^-SMALLEST`, and the tangent of the bearing
/// is at most `e^STEEPEST`.
pub(super) const SMALLEST: f64 = 13.815_511;
pub(super) const STEEPEST: f64 = 9.91;

/// `1 / (2 pi)` as in the kernels.
pub(super) const FRAC_1_TAU: f32 = 0.159_154_94;
/// `ln(2) / 2`
const HALF: f64 = 0.346_573_590_279_972_7;
const LIBRARY: f64 = 1e-15;

impl Cell {
    pub(super) fn sin_cos(&self) -> (I, I) {
        let hi = ((-self.a).exp() * (1.0 + LIBRARY)).min(1.0);
        let lo = if self.b == f64::INFINITY { 0.0 } else { (-self.b).exp() * (1.0 - LIBRARY) };
        let x = I::new(lo, hi);
        let y = I::ONE.sub(x.square()).sqrt();
        let y = I::new(y.lo, y.hi.min(1.0));
        if self.small_sine { (x, y) } else { (y, x) }
    }

    pub(super) fn split(&self) -> [Cell; 2] {
        let m = if self.b == f64::INFINITY { self.a + 4.0 } else { 0.5 * (self.a + self.b) };
        [Cell { b: m, ..*self }, Cell { a: m, ..*self }]
    }

    fn width(&self) -> f64 {
        self.b - self.a
    }
}

/// Cells of the width `w` for angles whose sine and cosine are at least `e^-s` and `e^-c`. The last cell
/// of a side goes down to zero if the limit is infinite.
pub(super) fn cells(w: f64, s: f64, c: f64) -> Vec<Cell> {
    let mut all = Vec::new();
    for (small_sine, limit) in [(true, s), (false, c)] {
        let mut a = HALF - 1e-12;
        while a < limit {
            let mut b = a + w;
            if limit == f64::INFINITY && b > 16.0 {
                b = f64::INFINITY;
            } else if b >= limit {
                b = limit;
            }
            all.push(Cell { small_sine, a, b });
            a = b;
        }
    }
    all
}

#[derive(Copy, Clone, Debug)]
pub(super) struct Box4 {
    pub node: Cell,
    pub start: Cell,
    pub from_r: Cell,
    pub bearing: Cell,
    /// Whether the geodesic starts behind its node, the loxodrome on the southern hemisphere, and with a
    /// negative tangent.
    pub signs: [bool; 3],
}

/// More than the relative errors of sines, cosines and differences of their squares in double precision.
const DOUBLE: f64 = 1e-12;

/// The width of the cells of the other angles divided by that of the bearings.
const BEARING: f64 = 8.0;

fn difference(a: (I, I), b: (I, I)) -> I {
    // cos(b)^2 - sin(a)^2 = cos(a)^2 - sin(b)^2
    let x = b.1.square().sub(a.0.square());
    let y = a.1.square().sub(b.0.square());
    x.meet(y).expect("the same number")
}

impl Box4 {
    /// The lines of the box with turning arcs or without them, and for which the geodesic reaches the
    /// parallel of the loxodrome's start or not. The result is nothing if there are none.
    pub(super) fn lines(&self, turning: bool, reached: bool) -> Option<Lines<Near>> {
        let (s0, c0) = self.node.sin_cos();
        let (sx, cx) = self.start.sin_cos();
        let (s_r, c_r) = self.from_r.sin_cos();
        let (sin_r, cos_r) = self.bearing.sin_cos();
        let y = c0.mul(sx);
        let g = c0.mul(cx);
        let c1 = s0.square().add(g.square()).sqrt();
        let c1 = I::new(c1.lo.max(s0.lo), c1.hi.min(1.0));
        let near = |x: I| Near::given(x, DOUBLE);
        let sign = |x: Near, minus: bool| if minus { -x } else { x };
        // cos(beta_r)^2 - sin(alpha_0)^2 and sin(alpha_r)^2 - sin(alpha_0)^2
        let level = difference((s0, c0), (s_r, c_r));
        let turn = difference((s0, c0), (cos_r, sin_r));
        let part = |x: I, positive: bool| {
            if positive { I::new(x.lo.max(0.0), x.hi) } else { I::new(x.lo, x.hi.min(0.0)) }
        };
        let (level, turn) = (part(level, reached), part(turn, turning));
        if turn.lo > turn.hi || level.lo > level.hi {
            return None;
        }
        Some(Lines {
            s1: sign(near(y), self.signs[0]),
            c1: near(c1),
            east: near(s0),
            north: near(g).with_zero(Sign::Plus),
            s_r: sign(near(s_r), self.signs[1]),
            c_r: near(c_r),
            sin_r: sign(near(sin_r), self.signs[2]),
            cos_r: near(cos_r),
            lon: Near::given(I::new(-std::f64::consts::PI, std::f64::consts::PI), DOUBLE),
            level: near(level).with_zero(if reached { Sign::Plus } else { Sign::Minus }),
            turn: near(turn).with_zero(if turning { Sign::Plus } else { Sign::Minus }),
        })
    }
}

/// Bounds of the errors at the ends of the pieces.
#[derive(Copy, Clone, Debug, Default)]
pub(super) struct Found {
    /// Of `K`, for each unit of [`Frame::noise`].
    pub turns: f64,
    /// The same with the rounding errors of all sums and differences of `K` in the search, of which
    /// those of the other end are left out, and these.
    pub sheet: f64,
    pub other: f64,
    /// Of the costs, for each unit of the cost plus `1 + 1 / |cos(alpha_r)|`.
    pub costs: f64,
    pub starts: Starts,
}

impl Found {
    fn merge(&mut self, o: &Found) {
        self.turns = self.turns.max(o.turns);
        self.sheet = self.sheet.max(o.sheet);
        self.other = self.other.max(o.other);
        self.costs = self.costs.max(o.costs);
        let (a, b) = (&mut self.starts, &o.starts);
        a.x_1 = a.x_1.max(b.x_1);
        a.s_1 = a.s_1.max(b.s_1);
        a.m_r = a.m_r.max(b.m_r);
        a.vertex = a.vertex.max(b.vertex);
        a.turns = a.turns.max(b.turns);
    }
}

fn bounds(b: &Box4, rough: &Rough) -> Found {
    let mut found = Found::default();
    for case in 0..4 {
        let (turning, reached) = (case & 1 == 0, case & 2 == 0);
        let Some(lines) = b.lines(turning, reached) else { continue };
        courses(|| {
            let frame = Frame::new(&lines, rough);
            let p = Places::new(&frame, &lines);
            // The sign of `within` is certain if the geodesic does not reach the parallel
            if !reached && !p.beyond {
                return;
            }
            let noise = frame.noise.x.lo;
            let mut now = Found::default();
            let shared = frame.shared(frame.turns, rough);
            let one = Near::splat(1.0);
            for sense in [one.sign(), (-one).sign()] {
                for i in [-2.0, -1.0, 0.0, 1.0] {
                    let x = shared.at_vertex(Near::splat(i), sense);
                    // The rounding errors of the target and of its distance from this value
                    let e = up(x.err + 3.6 * U * x.x.mag());
                    now.starts.vertex = now.starts.vertex.max(up(e / noise));
                }
            }
            now.starts.x_1 = frame.x_1.err;
            now.starts.s_1 = frame.l_1.err;
            now.starts.m_r = frame.m_r.err;
            now.starts.turns = up(frame.turns.err / noise);
            for k in [p.a[0], p.a[1], p.a[2], p.b[0], p.b[1], p.b[2], p.start, p.opposite] {
                now.turns = now.turns.max(up(k.err / noise / std::f64::consts::TAU));
                let scaled = k * Near::splat(FRAC_1_TAU);
                let size = scaled.x.mag();
                now.sheet = now.sheet.max(up((scaled.err + U * (3.0 * size + 4.0)) / noise));
                now.other = now.other.max(up(2.0 * U * size / noise));
            }
            let stretch = 1.0 + frame.stretch.x.lo;
            for c in [
                p.cost_a[0],
                p.cost_a[1],
                p.cost_a[2],
                p.cost_b[0],
                p.cost_b[1],
                p.cost_b[2],
                p.cost_start,
                p.cost_opposite,
            ] {
                now.costs = now.costs.max(up(c.err / (stretch + c.x.lo.max(0.0))));
            }
            found.merge(&now);
        });
    }
    found
}

impl Box4 {
    fn split(&self) -> [Self; 2] {
        // Most errors are proportional to the tangent of the bearing, or to the reciprocal of its cosine
        let widths = [
            self.node.width(),
            self.start.width(),
            self.from_r.width(),
            BEARING * self.bearing.width(),
        ];
        let i = (0..4).max_by(|&i, &j| widths[i].total_cmp(&widths[j])).unwrap();
        let mut two = [*self; 2];
        for (j, part) in two.iter_mut().enumerate() {
            match i {
                0 => part.node = self.node.split()[j],
                1 => part.start = self.start.split()[j],
                2 => part.from_r = self.from_r.split()[j],
                _ => part.bearing = self.bearing.split()[j],
            }
        }
        two
    }
}

/// Divides all boxes until the bounds are at most `limit`, for the turns and for the costs. The result
/// also has the number of boxes.
pub(super) fn cover(rough: &Rough, w: f64, limit: [f64; 2]) -> (Found, usize) {
    let mut work = Vec::new();
    for &node in &cells(w, SMALLEST, SMALLEST) {
        for &start in &cells(w, f64::INFINITY, f64::INFINITY) {
            work.push((node, start));
        }
    }
    let from_r = cells(w, f64::INFINITY, SMALLEST);
    let bearings = cells(w / BEARING, f64::INFINITY, STEEPEST);
    let (next, total) = (AtomicUsize::new(0), Mutex::new((Found::default(), 0usize)));
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, usize::from) {
            scope.spawn(|| {
                let (mut all, mut boxes) = (Found::default(), 0);
                while let Some(&(node, start)) = work.get(next.fetch_add(1, Relaxed)) {
                    for &from_r in &from_r {
                        for &bearing in &bearings {
                            for bits in 0..8 {
                                let signs = [bits & 1 == 1, bits & 2 == 2, bits & 4 == 4];
                                let mut stack = vec![Box4 { node, start, from_r, bearing, signs }];
                                while let Some(b) = stack.pop() {
                                    let found = bounds(&b, rough);
                                    if found.turns <= limit[0] && found.costs <= limit[1] {
                                        all.merge(&found);
                                        boxes += 1;
                                    } else {
                                        assert!(b.node.width() > 1e-3, "{b:?} {found:?}");
                                        stack.extend(b.split());
                                    }
                                }
                            }
                        }
                    }
                }
                let mut t = total.lock().unwrap();
                t.0.merge(&all);
                t.1 += boxes;
            });
        }
    });
    total.into_inner().unwrap()
}
