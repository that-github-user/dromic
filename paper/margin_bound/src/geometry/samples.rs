//! The same errors as in `ends.rs` and `spots.rs` for random lines, computed in single and in double
//! precision. They have to stay below the bounds of the covers, and show how sharp these are.

use std::f64::consts::{FRAC_PI_2, PI};

use margin_bound::{Function, value};

use super::ends::{SMALLEST, STEEPEST};
use super::guess::{Frame, Given, Lines, Places, Rough, Spot, turned};
use super::parallel_guess;
use crate::plain::{CONSTANTS, Plain};
use crate::simd::single::SimdF32;

struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn between(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.next()
    }
    fn coin(&mut self) -> bool {
        self.next() < 0.5
    }
    /// Sine and cosine of an angle between 0 and a quarter turn that are at least `e^-s` and `e^-c`.
    fn angle(&mut self, s: f64, c: f64) -> (f64, f64) {
        if self.coin() {
            return self.between(1e-5, FRAC_PI_2 - 1e-5).sin_cos();
        }
        let small_sine = self.coin();
        let x = (-self.between(0.35, if small_sine { s } else { c })).exp();
        let y = ((1.0 - x) * (1.0 + x)).sqrt();
        if small_sine { (x, y) } else { (y, x) }
    }
}

type Pair = (Lines<Plain<f64>>, Lines<Plain<f32>>);

fn lines(random: &mut Random) -> Pair {
    let (s0, c0) = random.angle(SMALLEST - 0.01, SMALLEST - 0.01);
    let (sx, cx) = random.angle(30.0, 30.0);
    let (s_r, c_r) = random.angle(30.0, SMALLEST - 0.01);
    let (sin_r, cos_r) = random.angle(30.0, STEEPEST - 0.01);
    let mut sign = |x: f64| if random.coin() { -x } else { x };
    let (y, g) = (c0 * sx, c0 * cx);
    let square = |a: f64, b: f64| (a - b) * (a + b);
    let level = if s_r < 0.5 { square(c0, s_r) } else { square(c_r, s0) };
    let turn = if cos_r < 0.5 { square(c0, cos_r) } else { square(sin_r, s0) };
    let numbers =
        [sign(y), s0.hypot(g), s0, g, sign(s_r), c_r, sign(sin_r), cos_r, 0.0, level, turn];
    let mut numbers = numbers;
    numbers[8] = random.between(-PI, PI);
    fn pack<T>(
        [s1, c1, east, north, s_r, c_r, sin_r, cos_r, lon, level, turn]: [T; 11],
    ) -> Lines<T> {
        Lines { s1, c1, east, north, s_r, c_r, sin_r, cos_r, lon, level, turn }
    }
    (pack(numbers.map(Plain)), pack(numbers.map(|x| Plain(x as f32))))
}

/// The largest numbers of a list, with their names.
#[derive(Default)]
struct Most(Vec<(&'static str, f64)>);

impl Most {
    fn note(&mut self, name: &'static str, x: f64) {
        assert!(!x.is_nan(), "{name}");
        match self.0.iter_mut().find(|(n, _)| *n == name) {
            Some((_, y)) => *y = y.max(x),
            None => self.0.push((name, x)),
        }
    }
}

/// The errors of `levels.rs` for a random loxodrome close to a parallel.
fn level(random: &mut Random, most: &mut Most, rough: &Rough) {
    // sin(alpha_0) may be tiny for parallels
    let smallest = if random.coin() { 20.7 } else { 6.9 };
    let (s0, c0) = random.angle(smallest, 6.9);
    let (sx, cx) = random.angle(30.0, 30.0);
    let (s_r, c_r) = random.angle(30.0, 6.9);
    let sign = if random.coin() { -1.0 } else { 1.0 };
    let cot = 10f64.powf(-random.between(2.7, 12.0));
    let lon = random.between(-PI, PI);
    let numbers = [sign * c0 * sx, c0 * cx, s0, s_r, c_r, lon, 1.0, cot, 1.0];
    fn pack<T>(
        [s_1, g_1, s_0, s_r, c_r, lon_r, level, cot, climb]: [T; 9],
    ) -> parallel_guess::Pair<T> {
        parallel_guess::Pair { s_1, g_1, s_0, s_r, c_r, lon_r, level, cot, climb }
    }
    let e = parallel_guess::Frame::new(&pack(numbers.map(Plain)), rough);
    let n = parallel_guess::Frame::new(&pack(numbers.map(|x| Plain(x as f32))), rough);
    let gap = |a: Plain<f64>, b: Plain<f32>| (a.0 - b.0 as f64).abs();
    most.note("level_to_vertex", gap(e.to_vertex, n.to_vertex));
    most.note("level_lon_v", gap(e.lon_v, n.lon_v));
    most.note("level_shift", gap(e.shift, n.shift));
    most.note("level_revolution", gap(e.revolution, n.revolution));

    // The exact place is the one that belongs to the rounded square
    let vertex = ((1.0 + e.vertex.c0.0) / e.vertex.s0.0).ln();
    let fall =
        if random.coin() { vertex * random.next() } else { (-random.between(0.0, 25.0)).exp() };
    let fall = fall.min(1.4 * vertex) as f32;
    let square = n.vertex.square(Plain(fall));
    let (k, q) = (e.vertex.k.0, square.0 as f64);
    let exact = 0.5 * (q * (1.0 - k * k) / (k + k * k * q)).ln_1p();
    most.note("level_fall", (exact - fall as f64).abs() / fall as f64);
    let (a, b) = (e.vertex.place(Plain(q)), n.vertex.place(square));
    most.note("level_arc", gap(a.arc, b.arc));
    most.note("level_lon", gap(a.lon, b.lon));
    most.note("level_cos_sq", gap(a.cos_sq, b.cos_sq) / a.cos_sq.0);
    let way = e.vertex.c0.0 * 2.0 * q / (1.0 + q);
    most.note("level_rest", gap(e.vertex.rest(&a), n.vertex.rest(&b)) / way);
    let (side, whole) = (if random.coin() { 1.0 } else { -1.0 }, random.between(-1.0, 1.0).round());
    let ways = [e.way(Plain(side), &a, Plain(whole))[1].0];
    let near = n.way(Plain(side as f32), &b, Plain(whole as f32));
    most.note("level_length", (ways[0] - near[1].0 as f64).abs());
}

/// The constants of an ellipsoid, each with its value for a sphere.
pub(super) fn constants(f: f64) -> [(f64, f64); 9] {
    let e2 = f * (2.0 - f);
    let ep2 = e2 / ((1.0 - f) * (1.0 - f));
    [
        (0.5 * e2 * (1.0 + 0.25 * e2), 0.0),
        (e2 * e2 / 24.0, 0.0),
        (e2 * e2 / 16.0, 0.0),
        (0.5 * e2 * (1.0 + 0.21 * e2), 0.0),
        (ep2, 0.0),
        (1.0 + 0.25 * ep2 - 3.0 / 64.0 * ep2 * ep2, 1.0),
        (0.25 * ep2 * (1.0 - 0.25 * ep2), 0.0),
        (1.0 - f, 1.0),
        (2.0 * (1.0 - f), 2.0),
    ]
}

/// The largest errors for `count` lines on the ellipsoid with the flattening `f`.
pub(super) fn run(count: usize, f: f64) -> Vec<(&'static str, f64)> {
    let rough = Rough::new(f, [0.0; 3]);
    CONSTANTS.with_borrow_mut(|list| *list = constants(f).map(|c| c.0).to_vec());
    let (mut most, random) = (Most::default(), &mut Random(7));
    let single = |x: f64| Plain(x as f32);
    for _ in 0..count {
        level(random, &mut most, &rough);
        let (exact, near) = lines(random);
        let (e, n) = (Frame::new(&exact, &rough), Frame::new(&near, &rough));
        let (p, q) = (Places::new(&e, &exact), Places::new(&n, &near));
        let noise = e.noise.0;
        let gap = |a: Plain<f64>, b: Plain<f32>| (a.0 - b.0 as f64).abs();
        most.note("noise", gap(e.noise, n.noise) / noise);
        // A place in the middle that changes its kind has the same value with either formula
        if p.beyond == q.beyond {
            for i in 0..3 {
                most.note("turns", gap(p.a[i], q.a[i]) / noise / (2.0 * PI));
                most.note("turns", gap(p.b[i], q.b[i]) / noise / (2.0 * PI));
                for (a, b) in [(p.cost_a[i], q.cost_a[i]), (p.cost_b[i], q.cost_b[i])] {
                    most.note("costs", gap(a, b) / (a.0 + e.stretch.0 + 1.0));
                }
            }
        }
        for (a, b) in [(p.start, q.start), (p.opposite, q.opposite)] {
            most.note("turns", gap(a, b) / noise / (2.0 * PI));
        }
        for (a, b) in [(p.cost_start, q.cost_start), (p.cost_opposite, q.cost_opposite)] {
            most.note("costs", gap(a, b) / (a.0 + e.stretch.0 + 1.0));
        }
        most.note("x_1", gap(e.x_1, n.x_1));
        most.note("s_1", gap(e.l_1, n.l_1));
        most.note("m_r", gap(e.m_r, n.m_r));

        // The place of a guess. Its exact coordinate is the one that belongs to the rounded exponential
        let (se, sn) = (e.shared(e.turns, &rough), n.shared(n.turns, &rough));
        let (i, half) = (random.between(-2.0, 2.0).floor(), random.coin());
        let sense = if half { 0.0 } else { -0.0 };
        let vertex =
            gap(se.at_vertex(Plain(i), Plain(sense)), sn.at_vertex(single(i), single(sense)));
        most.note("vertex", vertex / noise);
        let far = (4.0 / se.t.0).asinh();
        let z = if random.coin() { random.between(-far, far) } else { random.between(-3.0, 3.0) };
        let z = z.clamp(-far, far) as f32;
        let up = value(Function::ExpPair, z.abs()).0 as f64;
        let (a, b) = (se.at(Plain(up.ln().copysign(z as f64)), &rough), sn.at(Plain(z), &rough));
        if a.ts.0.abs() > 4.0 {
            continue;
        }
        most.note("value", gap(a.h, b.h) / noise);
        let (g, k) = (se.rates(a.sin, a.cos, &rough), sn.rates(b.sin, b.cos, &rough));
        let cos_beta = (1.0 / g.per_cos_sq.0).sqrt();
        let size = 0.5 * if random.coin() { 1.0 } else { random.next() };
        let step = (if random.coin() { size } else { -size }) * cos_beta;
        let (mut sum, mut power) = (0.0, step);
        for j in 0..5 {
            sum += (g.w.0 * g.g[j].0 - k.w.0 as f64 * k.g[j].0 as f64) * power / (j + 1) as f64;
            power *= step;
        }
        most.note("polynomial", sum.abs() / size / noise);
        let step = step as f32;
        let to = turned([a.sin, a.cos], Plain(step as f64));
        let on = turned([b.sin, b.cos], Plain(step));
        let there = |sin: f64| (se.c0.0 * sin).powi(2) + se.s0.0.powi(2);
        let steep = |s0: f64, slope: f64, c0: f64, w: f64, sin: f64| w * (s0 - slope * c0 * sin);
        let exact_steep = steep(se.s0.0, se.slope.0, se.c0.0, g.w.0, to[0].0);
        let rounded = k.w * (sn.slope * sn.c0).fnmadd(on[0], sn.s0);
        let cos_beta = there(to[0].0).sqrt();
        most.note("steep", (exact_steep - rounded.0 as f64).abs() / ((1.0 + e.slope.0) * cos_beta));
        let (odd, side) = (random.coin(), random.coin());
        let sign = |x: bool| if x { 0.0 } else { -0.0 };
        let (i, before) = [(-1.0, 0.0), (0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
            [(random.next() * 5.0) as usize];
        let x = |chi: f64| (i + 0.5) * PI - if side { chi } else { -chi };
        let zero = Plain(0.0f64);
        let spot = Spot {
            x: Plain(x(a.chi.0 + step as f64)),
            sin: to[0],
            cos: to[1],
            odd: Plain(sign(odd)),
            side: Plain(sign(side)),
            error: zero,
            gap: zero,
            known: true,
        };
        let zero = Plain(0.0f32);
        let pi = Plain::<f32>::splat(std::f32::consts::PI);
        let middle = single(i).fma(pi, Plain::splat(std::f32::consts::FRAC_PI_2));
        let near_spot = Spot {
            x: middle - (b.chi + Plain(step)).flip(single(sign(side))),
            sin: on[0],
            cos: on[1],
            odd: single(sign(odd)),
            side: single(sign(side)),
            error: zero,
            gap: zero,
            known: true,
        };
        let [arc, cost] = se.cost(&spot, Plain(before), &rough);
        let [near_arc, near_cost] = sn.cost(&near_spot, single(before), &rough);
        most.note("arc", gap(arc, near_arc));
        most.note("cost", gap(cost, near_cost) / (e.stretch.0 + 1.0));

        // A given place, whose rounded length counts
        let reach = random.between(-PI, PI);
        let rounds = random.between(-16.0, 16.0).round();
        let one = Plain(1.0);
        let turns = Plain(2.0 * PI * rounds).fnmadd(e.excess, e.turns);
        let y = e.l_1.fma(one / e.length, Plain(reach));
        let a = Given::new(&e, y, one / e.length, turns, &rough);
        let one = Plain(1.0f32);
        let tau = Plain::<f32>::splat(std::f32::consts::TAU);
        let turns = (tau * single(rounds)).fnmadd(n.excess, n.turns);
        let y = n.l_1.fma(one / n.length, single(reach));
        let b = Given::new(&n, y, one / n.length, turns, &rough);
        let error = gap(a.value, b.value) / (2.0 * PI);
        let bound =
            |sheet: f64, place: f64| sheet * noise + place * (1.0 + e.slope.0) * a.per_cos.0;
        if bound(1.8e-6, 8e-7) <= 0.05 {
            most.note("given", error / bound(1.8e-6, 8e-7));
        }
    }
    most.0
}
