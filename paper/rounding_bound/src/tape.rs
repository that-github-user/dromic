//! A number for the kernels that stands for all values in an interval.
//!
//! In exact arithmetic the program computes the numbers `v_1, v_2, ...`, each one from earlier ones by
//! one operation, `v_i = op_i(v)`. The computer multiplies each of them by `1 + d_i`, where
//! `|d_i| <= 2^-53`, and changes it by at most half a unit in the last place. For `0 <= t <= 1` let
//! `v_i(t) = op_i(v(t)) (1 + t d_i)`. These numbers lead from the exact results to the rounded ones,
//! and the chain rule gives
//!
//! ```text
//! rounded result - exact result = int_0^1 sum_i d_i op_i(v(t)) (d result / d v_i)(v(t)) dt.
//! ```
//!
//! Every operation is recorded with an interval that contains `v_i(t)` for all `t` and all pairs of
//! points of a box, with a bound of `|d_i op_i(v(t))|`, and with intervals for its partial
//! derivatives. A backward sweep then encloses the derivatives of the result and bounds the sum.
//!
//! A comparison that some points of a box answer differently than others splits the run. Each run
//! follows one course of the program, and all of them together cover the box.

use std::cell::RefCell;
use std::panic::Location;

use crate::interval::{I, down, half_ulp, up};
use crate::simd::SimdF64;

pub const NO: u32 = u32::MAX;
const CONST: u32 = 0x8000_0000;

/// What the analysis knows about a number beyond its interval.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Tag {
    None,
    Lat1,
    Lat2,
    Lon1,
    Lon2,
    /// `fl(lon2 - lon1)`, reduced
    Degrees,
    /// The steps of the exact difference, and its rest
    Sum1,
    Sum2,
    Sum3,
    Sum4,
    Rest,
    /// `1/360` of the degrees
    Turn,
    /// Half of the degrees, and its complement
    Half,
    CoHalf,
    /// `180 - degrees`
    Back,
    /// `180 - degrees - rest`
    BackExact,
    /// The start next to the antipode
    Xi,
    Lambda,
    /// `x - xi`, and the difference between it and the longitude there
    Ahead,
    Gap,
    /// The largest step from the start
    Reach,
    /// The argument of a sine, its square, and the main part of the cosine
    Radians,
    Square,
    Cosine,
}

#[derive(Copy, Clone, Debug)]
pub struct N {
    pub v: I,
    pub i: u32,
    pub tag: Tag,
    /// Largest difference between two of the values `v_i(t)` for one pair of points
    pub off: f64,
    /// The number that the program computes for one pair of points of the box, or not a number
    pub x: f64,
    /// Where such a number, or one on which this one depends, is not in its interval
    pub outside: Option<&'static Location<'static>>,
}

impl N {
    /// An exact number that does not depend on anything.
    pub const fn fixed(v: I, tag: Tag) -> N {
        N { v, i: NO, tag, off: 0.0, x: f64::NAN, outside: None }
    }

    pub const fn with(self, x: f64) -> N {
        N { x, ..self }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Kind {
    Other,
    Mul,
    Sub,
    Fma,
}

#[derive(Copy, Clone, Debug)]
struct Node {
    ids: [u32; 3],
    kind: Kind,
    /// The constant operand of a product, a difference, or a sum
    constant: f64,
    d: [I; 3],
    /// Bound of the rounding error
    e: f64,
    at: &'static Location<'static>,
}

/// Exact relations between the coordinates of a box.
#[derive(Copy, Clone, Debug)]
pub struct Facts {
    /// `90 - |lat|`
    pub co1: I,
    pub co2: I,
    /// `lat2 - lat1` and `lat2 + lat1`
    pub minus: I,
    pub plus: I,
    /// `lon2 - lon1` and `180 - (lon2 - lon1)`, both exact
    pub exact: I,
    pub back: I,
    /// The rounded difference of the longitudes, the same from 180, and the rest
    pub degrees: I,
    pub from180: I,
    pub rest: I,
    /// Next to the antipode: `x - xi`, and the step from the start
    pub ahead: I,
    pub step: I,
    /// The step without its last term, if something is known about it
    pub first: I,
}

impl Facts {
    pub const NONE: Facts = Facts {
        co1: I::ZERO,
        co2: I::ZERO,
        minus: I::ZERO,
        plus: I::ZERO,
        exact: I::ZERO,
        back: I::ZERO,
        degrees: I::ZERO,
        from180: I::ZERO,
        rest: I::ZERO,
        ahead: I::ZERO,
        step: I::ZERO,
        first: I::ZERO,
    };
}

pub struct Tape {
    nodes: Vec<Node>,
    adjoint: Vec<I>,
    order: Vec<(u64, u64, bool)>,
    /// What the comparisons of this course say about single numbers
    narrow: Vec<(u32, I)>,
    decisions: Vec<bool>,
    at: usize,
    pub failed: bool,
    /// Whether no pair of points of the box follows this course
    pub empty: bool,
    /// Whether the pair of points in `x` follows another course than this run
    pub astray: bool,
    /// Where the first failure happened
    pub why: &'static Location<'static>,
    constants: Vec<(u64, f64)>,
    cache: [(u64, u32); 256],
    /// The errors of the constants, by their bits
    pub known: Vec<(u64, f64)>,
    /// Whether unknown constants are allowed, for listing them
    pub lenient: bool,
    pub facts: Facts,
    angle: I,
    /// The step from the start next to the antipode
    pub step: N,
    place: &'static Location<'static>,
}

thread_local! {
    pub static TAPE: RefCell<Tape> = const { RefCell::new(Tape {
        nodes: Vec::new(),
        adjoint: Vec::new(),
        order: Vec::new(),
        narrow: Vec::new(),
        decisions: Vec::new(),
        at: 0,
        failed: false,
        empty: false,
        astray: false,
        why: Location::caller(),
        constants: Vec::new(),
        cache: [(0, NO); 256],
        known: Vec::new(),
        lenient: false,
        facts: Facts::NONE,
        angle: I::ZERO,
        step: N::fixed(I::ZERO, Tag::None),
        place: Location::caller(),
    }) };
}

/// Whether a constant is a fraction with a denominator of up to `2^16`, like `3 / 8`. All others are
/// compared with the numbers for which they stand (`constants.py`).
fn simple(x: f64) -> bool {
    !x.is_finite() || (x * 65536.0).fract() == 0.0
}

fn power_of_two(x: I) -> bool {
    x.lo == x.hi && x.lo != 0.0 && (x.lo.to_bits() & 0x000F_FFFF_FFFF_FFFF) == 0
}

/// Whether `a - b` is always exact (Sterbenz).
fn close(a: I, b: I) -> bool {
    (a.lo > 0.0 && b.lo > 0.0 && a.hi <= 2.0 * b.lo && b.hi <= 2.0 * a.lo)
        || (a.hi < 0.0 && b.hi < 0.0 && a.lo >= 2.0 * b.hi && b.lo >= 2.0 * a.hi)
        || a.is_zero()
        || b.is_zero()
}

/// Sine and cosine of an interval in `[0, 0.8]` or its mirror image, a little wider than needed.
pub fn sine(x: I) -> I {
    let one = |x: f64, more: bool| {
        let a = x.abs();
        let a3 = a * a * a;
        let low = a - a3 / 6.0;
        let s = if more == (x >= 0.0) { low + a3 * a * a / 120.0 } else { low };
        s.copysign(x)
    };
    let (lo, hi) = (one(x.lo, false), one(x.hi, true));
    I::new(lo - lo.abs() * 1e-12, hi + hi.abs() * 1e-12)
}

pub fn cosine(x: I) -> I {
    let (a, b) = (x.mig(), x.mag());
    let (a2, b2) = (a * a, b * b);
    let hi = 1.0 - a2 / 2.0 + a2 * a2 / 24.0;
    let lo = 1.0 - b2 / 2.0 + b2 * b2 / 24.0 - b2 * b2 * b2 / 720.0;
    I::new(lo * (1.0 - 1e-12), hi * (1.0 + 1e-12))
}

const RAD: f64 = 0.017_453_292_519_943_295;

impl Tape {
    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        ids: [u32; 3],
        d: [I; 3],
        w: I,
        exact: bool,
        off: f64,
        kind: Kind,
        constant: f64,
    ) -> N {
        let (v, e) = if exact {
            (w, 0.0)
        } else {
            // The rounding error at t = 1, and what it can become for other values of t
            let v = w.rounded();
            (v, up(half_ulp(v.mag()) + 1.12e-16 * off))
        };
        if !(v.lo.is_finite() && v.hi.is_finite()) {
            self.fail();
        }
        self.nodes.push(Node { ids, kind, constant, d, e, at: self.place });
        N {
            v,
            i: (self.nodes.len() - 1) as u32,
            tag: Tag::None,
            off: up(off + e),
            x: f64::NAN,
            outside: None,
        }
    }

    fn fail(&mut self) {
        if !self.failed {
            self.why = self.place;
        }
        self.failed = true;
    }

    /// The common part of two intervals that contain the same number. Without one, no pair of points of
    /// the box follows this course of the program.
    fn meet(&mut self, a: I, b: I) -> I {
        a.meet(b).unwrap_or_else(|| {
            self.empty = true;
            a
        })
    }

    pub fn leaf(&mut self, v: I, tag: Tag) -> N {
        let mut n = self.push([NO; 3], [I::ZERO; 3], v, true, 0.0, Kind::Other, 0.0);
        n.tag = tag;
        n
    }

    /// A constant. Its interval is the rounded number alone, and `see` adds its error.
    fn constant(&mut self, x: f64) -> N {
        let mut n = N::fixed(I::point(x), Tag::None);
        if simple(x) {
            return n;
        }
        let bits = x.to_bits();
        let key = ((bits ^ (bits >> 17) ^ (bits >> 41)) & 255) as usize;
        if self.cache[key].0 == bits && self.cache[key].1 != NO {
            n.i = self.cache[key].1;
        } else {
            let slot = self.constants.iter().position(|c| c.0 == bits).unwrap_or_else(|| {
                let e = self.known.iter().find(|k| k.0 == bits).map_or_else(
                    || if self.lenient { half_ulp(x) } else { panic!("unknown constant {x:e}") },
                    |k| k.1,
                );
                self.constants.push((bits, e));
                self.constants.len() - 1
            });
            n.i = CONST | slot as u32;
            self.cache[key] = (bits, n.i);
        }
        n.off = self.constants[(n.i & !CONST) as usize].1;
        if n.off == 0.0 {
            n.i = NO;
        }
        n
    }

    /// Whether `a < b`, for the course of the program that this run follows.
    fn less(&mut self, a: N, b: N) -> bool {
        let r = self.decide(a, b);
        // Not for numbers that do not belong to a pair of points
        if a.x < b.x && !r || a.x >= b.x && r {
            self.astray = true;
        }
        r
    }

    fn decide(&mut self, a: N, b: N) -> bool {
        if a.v.hi < b.v.lo {
            return true;
        }
        if a.v.lo >= b.v.hi {
            return false;
        }
        let key = |n: N| if n.i == NO { n.v.lo.to_bits() } else { u64::from(n.i) << 1 | 1 };
        let (ka, kb) = (key(a), key(b));
        for &(x, y, r) in &self.order {
            if x == ka && y == kb {
                return r;
            }
            if x == kb && y == ka {
                return !r;
            }
        }
        if self.empty {
            return true;
        }
        if self.at == self.decisions.len() {
            self.decisions.push(true);
        }
        let r = self.decisions[self.at];
        self.at += 1;
        self.order.push((ka, kb, r));
        // The rounded numbers satisfy the comparison, and all others are close to them
        let (low, high) = if r { (a, b) } else { (b, a) };
        if low.i != NO && low.i & CONST == 0 {
            self.narrow.push((low.i, I::new(f64::NEG_INFINITY, up(high.v.hi + 2.0 * low.off))));
        }
        if high.i != NO && high.i & CONST == 0 {
            self.narrow.push((high.i, I::new(down(low.v.lo - 2.0 * high.off), f64::INFINITY)));
        }
        if self.at > 14 {
            self.fail();
        }
        r
    }

    /// The number with everything that is known about it.
    #[inline(always)]
    fn see(&mut self, mut n: N) -> N {
        if n.i != NO && n.i & CONST != 0 {
            n.v = n.v.wider(n.off);
        } else if !self.narrow.is_empty() && n.i != NO {
            for k in 0..self.narrow.len() {
                if self.narrow[k].0 == n.i {
                    n.v = self.meet(n.v, self.narrow[k].1);
                }
            }
        }
        n
    }

    pub fn begin(&mut self) {
        self.nodes.clear();
        self.order.clear();
        self.narrow.clear();
        self.at = 0;
        self.failed = false;
        self.empty = false;
        self.astray = false;
    }

    /// The result `n` of an operation on `from`, which is `x` for one pair of points.
    fn seal(&mut self, mut n: N, x: f64, from: &[N]) -> N {
        n.x = x;
        n.outside = from.iter().find_map(|a| a.outside);
        let out = x < n.v.lo || x > n.v.hi;
        match n.tag {
            // The difference of the longitudes arises in another way than this run supposes
            Tag::Degrees if !n.v.has(x - 360.0 * (x / 360.0).round_ties_even()) => {
                self.astray = true
            }
            Tag::Degrees => {}
            Tag::Rest if out => self.astray = true,
            // The steps of the exact difference and the number of revolutions have no intervals
            Tag::Sum1 | Tag::Sum2 | Tag::Sum3 | Tag::Sum4 | Tag::Turn => {}
            _ if out && n.outside.is_none() => n.outside = Some(self.place),
            _ => {}
        }
        n
    }

    /// The next course of the program for the same box, if there is one.
    pub fn next(&mut self) -> bool {
        self.decisions.truncate(self.at);
        while let Some(last) = self.decisions.pop() {
            if last {
                self.decisions.push(false);
                return true;
            }
        }
        false
    }

    /// Prepares the runs for another box.
    pub fn reset(&mut self, facts: Facts) {
        self.decisions.clear();
        self.facts = facts;
    }

    /// Bound of the effect of all rounding errors on the result `n`.
    pub fn effect(&mut self, n: N) -> f64 {
        let (count, total) = (self.nodes.len(), self.nodes.len() + self.constants.len());
        self.adjoint.clear();
        self.adjoint.resize(total, I::ZERO);
        if n.i == NO || n.i & CONST != 0 {
            return 0.0;
        }
        self.adjoint[n.i as usize] = I::ONE;
        let mut sum = 0.0;
        for k in (0..=n.i as usize).rev() {
            let g = self.adjoint[k];
            if g.is_zero() {
                continue;
            }
            let node = &self.nodes[k];
            sum += g.mag() * node.e;
            // The factor 1 + t d_i
            let g = if node.e > 0.0 { g.rounded() } else { g };
            for j in 0..3 {
                let id = node.ids[j];
                if id == NO {
                    continue;
                }
                let at = if id & CONST != 0 { count + (id & !CONST) as usize } else { id as usize };
                self.adjoint[at] = self.adjoint[at].add(g.mul(node.d[j]));
            }
        }
        for (k, c) in self.constants.iter().enumerate() {
            sum += self.adjoint[count + k].mag() * c.1;
        }
        // The sum itself has some hundred rounding errors
        sum * (1.0 + 1e-12)
    }

    /// The contributions of the single operations.
    pub fn parts(&self) -> Vec<(String, f64)> {
        let mut all = std::collections::BTreeMap::<String, f64>::new();
        for (k, n) in self.nodes.iter().enumerate() {
            let file = n.at.file().rsplit('/').next().unwrap();
            *all.entry(format!("{file}:{}:{}", n.at.line(), n.at.column())).or_default() +=
                self.adjoint[k].mag() * n.e;
        }
        for (k, c) in self.constants.iter().enumerate() {
            *all.entry(format!("constant {:e}", f64::from_bits(c.0))).or_default() +=
                self.adjoint[self.nodes.len() + k].mag() * c.1;
        }
        let mut all: Vec<_> = all.into_iter().collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        all
    }

    pub fn constants(&self) -> &[(u64, f64)] {
        &self.constants
    }

    fn folded(&self, a: N, b: N, c: Option<N>) -> bool {
        a.i == NO
            && b.i == NO
            && c.is_none_or(|c| c.i == NO)
            && a.v.lo == a.v.hi
            && b.v.lo == b.v.hi
    }

    fn sum(&mut self, a: N, b: N, minus: bool) -> N {
        let (a, b) = (self.see(a), self.see(b));
        let off = a.off + b.off;
        let negative = if minus { b.v.neg() } else { b.v };
        if minus {
            match (a.tag, b.tag) {
                (Tag::Lon2, Tag::Lon1) => return self.leaf(self.facts.degrees, Tag::Degrees),
                (Tag::Degrees, Tag::Lon2) => return N::fixed(I::ZERO, Tag::Sum1),
                (Tag::Degrees, Tag::Sum1) => return N::fixed(I::ZERO, Tag::Sum2),
                (Tag::Lon2, Tag::Sum2) => return N::fixed(I::ZERO, Tag::Sum3),
                (Tag::Sum3, Tag::Sum4) => return self.leaf(self.facts.rest, Tag::Rest),
                (Tag::Back, Tag::Rest) => {
                    let v = self.facts.back;
                    let mut n = self.push([NO; 3], [I::ZERO; 3], v, false, 0.0, Kind::Other, 0.0);
                    n.tag = Tag::BackExact;
                    return n;
                }
                (Tag::Lambda, Tag::Xi) => {
                    let v = self.facts.ahead.wider(off);
                    let mut n = self.push(
                        [a.i, b.i, NO],
                        [I::ONE, I::ONE.neg(), I::ZERO],
                        v,
                        false,
                        off,
                        Kind::Other,
                        0.0,
                    );
                    n.tag = Tag::Ahead;
                    return n;
                }
                _ => {}
            }
            if a.i == NO && a.v == I::point(90.0) {
                let known = match b.tag {
                    Tag::Lat1 => Some(self.facts.co1),
                    Tag::Lat2 => Some(self.facts.co2),
                    Tag::Half => {
                        Some(I::new(0.5 * self.facts.from180.lo, 0.5 * self.facts.from180.hi))
                    }
                    _ => None,
                };
                if let Some(v) = known {
                    let v = if v.lo < 0.0 { I::new(0.0, v.hi) } else { v };
                    let half = b.tag == Tag::Half;
                    // The latitudes and half of the longitude are exact, and this course has them
                    // above 45
                    let v = I::new(v.lo.min(45.0), v.hi.min(45.0));
                    let mut n = self.push(
                        [b.i, NO, NO],
                        [I::ONE.neg(), I::ZERO, I::ZERO],
                        v,
                        close(a.v, b.v),
                        off,
                        Kind::Other,
                        0.0,
                    );
                    n.tag = if half { Tag::CoHalf } else { Tag::None };
                    return n;
                }
            }
            if a.i == NO && a.v == I::point(180.0) && b.tag == Tag::Degrees {
                let v = self.facts.from180;
                let mut n = self.push(
                    [b.i, NO, NO],
                    [I::ONE.neg(), I::ZERO, I::ZERO],
                    v,
                    true,
                    off,
                    Kind::Other,
                    0.0,
                );
                n.tag = Tag::Back;
                return n;
            }
        } else if a.tag == Tag::Lon1 && b.tag == Tag::Sum1 {
            return N::fixed(I::ZERO, Tag::Sum4);
        }
        // Exact sums of constants
        if self.folded(a, b, None) {
            let (x, y) = (a.v.lo, negative.lo);
            let s = x + y;
            let t = s - x;
            if (x - (s - t)) + (y - t) == 0.0 {
                return N::fixed(I::point(s), Tag::None);
            }
        }
        if a.i == b.i && a.i != NO {
            if minus {
                return N::fixed(I::ZERO, Tag::None);
            }
            let two = I::point(2.0);
            return self.push(
                [a.i, NO, NO],
                [two, I::ZERO, I::ZERO],
                I::new(2.0 * a.v.lo, 2.0 * a.v.hi),
                true,
                off,
                Kind::Other,
                0.0,
            );
        }
        // Zero changes nothing
        if b.i == NO && b.v.is_zero() {
            return a;
        }
        if a.i == NO && a.v.is_zero() {
            return if minus { self.negative(b) } else { b };
        }
        let mut w = a.v.add(negative);
        if !minus {
            // The last steps of the sine and the cosine
            if a.tag == Tag::Radians {
                w = self.meet(w, sine(self.angle).wider(off));
            } else if a.tag == Tag::Cosine {
                w = self.meet(w, cosine(self.angle).wider(off));
            }
        }
        let exact = close(a.v, negative.neg());
        let one = if minus { I::ONE.neg() } else { I::ONE };
        let (kind, constant) =
            if minus && a.i == NO { (Kind::Sub, a.v.lo) } else { (Kind::Other, 0.0) };
        let mut n =
            self.push([a.i, b.i, NO], [I::ONE, one, I::ZERO], w, exact, off, kind, constant);
        if minus && b.tag == Tag::Ahead {
            n.tag = Tag::Gap;
        }
        n
    }

    fn negative(&mut self, a: N) -> N {
        if a.i == NO {
            return N::fixed(a.v.neg(), a.tag);
        }
        let a = self.see(a);
        let mut n = self.push(
            [a.i, NO, NO],
            [I::ONE.neg(), I::ZERO, I::ZERO],
            a.v.neg(),
            true,
            a.off,
            Kind::Other,
            0.0,
        );
        n.tag = a.tag;
        n
    }

    fn product(&mut self, a: N, b: N) -> N {
        for (x, y) in [(a, b), (b, a)] {
            if x.i == NO && x.v.lo == x.v.hi {
                if x.v.lo == 1.0 {
                    return y;
                }
                if x.v.lo == -1.0 {
                    return self.negative(y);
                }
                if x.v.lo == 0.0 {
                    return N::fixed(I::ZERO, Tag::None);
                }
            }
        }
        if self.folded(a, b, None) {
            let p = a.v.lo * b.v.lo;
            if a.v.lo.mul_add(b.v.lo, -p) == 0.0 {
                return N::fixed(I::point(p), Tag::None);
            }
        }
        let is_constant = |x: N| x.i == NO || x.i & CONST != 0;
        let constant = if is_constant(a) {
            a.v.lo
        } else if is_constant(b) {
            b.v.lo
        } else {
            0.0
        };
        let (mut a, b) = (self.see(a), self.see(b));
        if matches!(a.tag, Tag::Half | Tag::Lat1 | Tag::Lat2) && constant == RAD {
            // This course has h <= 45
            a.v = I::new(a.v.lo.min(45.0), a.v.hi.min(45.0));
        }
        let same = a.i == b.i && a.i != NO;
        let mut w = if same { a.v.square() } else { a.v.mul(b.v) };
        let off = up(a.v.mag() * b.off + b.v.mag() * a.off);
        if a.tag == Tag::Gap && !self.facts.first.is_zero() {
            w = self.meet(w, self.facts.first.wider(off));
        }
        let exact = (a.i == NO && power_of_two(a.v)) || (b.i == NO && power_of_two(b.v));
        let mut n =
            self.push([a.i, b.i, NO], [b.v, a.v, I::ZERO], w, exact, off, Kind::Mul, constant);
        n.tag = match (a.tag, b.tag) {
            (Tag::Radians, Tag::Radians) if same => Tag::Square,
            (Tag::Degrees, _) if constant == 0.5 => Tag::Half,
            (Tag::Degrees, _) if (constant - 1.0 / 360.0).abs() < 1e-15 => Tag::Turn,
            (Tag::Xi, _) | (_, Tag::Xi) if constant == 0.5 => Tag::Radians,
            (Tag::BackExact, _) if constant == RAD => Tag::Lambda,
            _ if constant == 1.0 / 512.0 => Tag::Reach,
            (Tag::Rest, _) | (_, Tag::Rest) if constant.abs() == 0.5 || constant.abs() == 1.0 => {
                Tag::Rest
            }
            (tag, _) if constant == RAD => {
                self.angle = match tag {
                    Tag::Half => self.half_angle(self.facts.exact),
                    Tag::CoHalf => self.half_angle(self.facts.back),
                    _ => n.v,
                };
                Tag::Radians
            }
            _ => Tag::None,
        };
        if n.tag == Tag::Radians && constant == 0.5 {
            self.angle = n.v;
        }
        if n.tag == Tag::Lambda {
            // The constant is only one number here
            let last = self.nodes.len() - 1;
            self.nodes[last].e += n.v.mag() * 1.7e-17;
        }
        n
    }

    /// Half of an exact angle of up to 90 degrees, in radians.
    fn half_angle(&self, x: I) -> I {
        let half = I::new((0.5 * x.lo).min(45.0), (0.5 * x.hi).min(45.000_001));
        let r = half.mul(I::new(RAD * (1.0 - 1e-15), RAD * (1.0 + 1e-15)));
        I::new(r.lo.max(0.0), r.hi)
    }

    /// `s a b + r c` for signs `s` and `r`.
    fn fused(&mut self, a: N, b: N, c: N, s: bool, r: bool) -> N {
        // A factor zero or one
        for x in [a, b] {
            if x.i == NO && x.v.is_zero() {
                return if r { self.negative(c) } else { c };
            }
        }
        if c.i == NO && c.v.is_zero() {
            let p = self.product(a, b);
            return if s { self.negative(p) } else { p };
        }
        let sign = |v: I, minus: bool| if minus { v.neg() } else { v };
        // The constants themselves
        let (a0, b0, c0) = (a.v.lo, b.v.lo, c.v.lo);
        let (a, b, c) = (self.see(a), self.see(b), self.see(c));
        let off = up(a.v.mag() * b.off + b.v.mag() * a.off + c.off);
        // t lat1 from lat2
        if a.i == NO && b.tag == Tag::Lat1 && c.tag == Tag::Lat2 && s && !r {
            let same = a.v.lo == 1.0;
            let v = if same { self.facts.minus } else { self.facts.plus };
            let exact = v.is_zero() || (if same { close(c.v, b.v) } else { close(c.v, b.v.neg()) });
            return self.push(
                [b.i, c.i, NO],
                [sign(a.v, true), I::ONE, I::ZERO],
                v,
                exact,
                0.0,
                Kind::Other,
                0.0,
            );
        }
        // The rounding error of a product, which is a double
        if r && !s && c.i != NO && c.i & CONST == 0 {
            let node = self.nodes[c.i as usize];
            let constant = |x: N| x.i == NO || x.i & CONST != 0;
            let same = (node.ids[0] == a.i && node.ids[1] == b.i)
                || (node.ids[0] == b.i && node.ids[1] == a.i);
            let fits =
                !(constant(a) && node.constant != a0) && !(constant(b) && node.constant != b0);
            if node.kind == Kind::Mul && same && fits {
                let v = I::around(node.e);
                return self.push(
                    [a.i, b.i, c.i],
                    [b.v, a.v, I::ONE.neg()],
                    v,
                    true,
                    node.e,
                    Kind::Other,
                    0.0,
                );
            }
        }
        // The rounding error of 1 - w / 2
        if !r && !s && c.i != NO && c.i & CONST == 0 && b.i == NO {
            let node = self.nodes[c.i as usize];
            if node.kind == Kind::Sub
                && node.constant == 1.0
                && node.ids[1] != NO
                && node.ids[1] & CONST == 0
            {
                let main = self.nodes[node.ids[1] as usize];
                if main.kind == Kind::Fma
                    && main.ids[0] == a.i
                    && main.constant == 1.0
                    && main.d[0] == b.v
                {
                    let v = I::around(main.e);
                    return self.push(
                        [a.i, b.i, c.i],
                        [b.v, a.v, I::ONE],
                        v,
                        true,
                        main.e,
                        Kind::Other,
                        0.0,
                    );
                }
            }
        }
        let same = a.i == b.i && a.i != NO;
        let p = sign(if same { a.v.square() } else { a.v.mul(b.v) }, s);
        let q = sign(c.v, r);
        let w = p.add(q);
        let whole = (a.i == NO && power_of_two(a.v)) || (b.i == NO && power_of_two(b.v));
        let exact = whole && close(p, q.neg());
        let (da, db) = (sign(b.v, s), sign(a.v, s));
        let dc = if r { I::ONE.neg() } else { I::ONE };
        let constant = if c.i == NO { c0 } else { 0.0 };
        let mut n = self.push([a.i, b.i, c.i], [da, db, dc], w, exact, off, Kind::Fma, constant);
        if a.tag == Tag::Square && constant == 1.0 && b.v == I::point(-0.5) {
            n.tag = Tag::Cosine;
        }
        n
    }
}

#[track_caller]
fn with<R>(f: impl FnOnce(&mut Tape) -> R) -> R {
    let place = Location::caller();
    TAPE.with_borrow_mut(|t| {
        t.place = place;
        f(t)
    })
}

impl SimdF64 for N {
    const LANES: usize = 1;
    type Mask = bool;

    fn splat(v: f64) -> Self {
        with(|t| t.constant(v).with(v))
    }
    fn load_unaligned(_: &[f64]) -> Self {
        unreachable!()
    }
    fn load_f32_unaligned(_: &[f32]) -> Self {
        unreachable!()
    }
    fn load_deinterleave_3(_: &[[f64; 3]]) -> (Self, Self, Self) {
        unreachable!()
    }
    fn store_unaligned(self, _: &mut [f64]) {
        unreachable!()
    }
    #[track_caller]
    fn add(self, b: Self) -> Self {
        with(|t| {
            let n = t.sum(self, b, false);
            t.seal(n, self.x + b.x, &[self, b])
        })
    }
    #[track_caller]
    fn sub(self, b: Self) -> Self {
        with(|t| {
            let n = t.sum(self, b, true);
            t.seal(n, self.x - b.x, &[self, b])
        })
    }
    #[track_caller]
    fn mul(self, b: Self) -> Self {
        with(|t| {
            let n = t.product(self, b);
            t.seal(n, self.x * b.x, &[self, b])
        })
    }
    #[track_caller]
    fn div(self, b: Self) -> Self {
        with(|t| {
            let (a, b) = (t.see(self), t.see(b));
            if b.v.lo <= 0.0 && b.v.hi >= 0.0 {
                t.fail();
                return N::fixed(I::ONE, Tag::None);
            }
            let w = a.v.div(b.v);
            let d = I::ONE.div(b.v);
            let v = w.rounded();
            let off = up((a.off + v.mag() * b.off) * d.mag());
            let n = t.push(
                [a.i, b.i, NO],
                [d, v.mul(d).neg(), I::ZERO],
                w,
                false,
                off,
                Kind::Other,
                0.0,
            );
            t.seal(n, a.x / b.x, &[a, b])
        })
    }
    #[track_caller]
    fn neg(self) -> Self {
        with(|t| N { x: -self.x, outside: self.outside, ..t.negative(self) })
    }
    #[track_caller]
    fn abs(self) -> Self {
        with(|t| {
            let zero = t.constant(0.0).with(0.0);
            if t.less(self, zero) {
                N { x: -self.x, outside: self.outside, ..t.negative(self) }
            } else {
                self
            }
        })
    }
    #[track_caller]
    fn sqrt(self) -> Self {
        with(|t| {
            let a = t.see(self);
            if a.v.lo <= 0.0 {
                t.fail();
                return N::fixed(I::ONE, Tag::None);
            }
            let w = a.v.sqrt();
            let d = I::point(0.5).div(w.rounded());
            let n = t.push(
                [a.i, NO, NO],
                [d, I::ZERO, I::ZERO],
                w,
                false,
                up(a.off * d.mag()),
                Kind::Other,
                0.0,
            );
            t.seal(n, a.x.sqrt(), &[a])
        })
    }
    #[track_caller]
    fn fma(self, b: Self, c: Self) -> Self {
        with(|t| {
            let n = t.fused(self, b, c, false, false);
            t.seal(n, self.x.mul_add(b.x, c.x), &[self, b, c])
        })
    }
    #[track_caller]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        with(|t| {
            let n = t.fused(self, b, c, true, false);
            t.seal(n, (-self.x).mul_add(b.x, c.x), &[self, b, c])
        })
    }
    #[track_caller]
    fn fmsub(self, b: Self, c: Self) -> Self {
        with(|t| {
            let n = t.fused(self, b, c, false, true);
            t.seal(n, self.x.mul_add(b.x, -c.x), &[self, b, c])
        })
    }
    #[track_caller]
    fn min(self, b: Self) -> Self {
        if b.tag == Tag::Reach {
            // The step is known to be shorter
            return with(|t| t.seal(self, self.x.min(b.x), &[self]));
        }
        if with(|t| t.less(self, b)) { self } else { b }
    }
    #[track_caller]
    fn max(self, b: Self) -> Self {
        if b.tag == Tag::Reach {
            // The rounded step is a number of its own, because the rest holds for every place
            return with(|t| {
                t.step = self;
                // The other limit comes next
                N { x: self.x.max(b.x), outside: self.outside, ..t.leaf(t.facts.step, Tag::None) }
            });
        }
        if with(|t| t.less(b, self)) { self } else { b }
    }
    fn round_ties_even(self) -> Self {
        // The reduction to half a revolution is exact
        assert!(self.tag == Tag::Turn);
        N::fixed(I::ZERO, Tag::None).with(self.x.round_ties_even())
    }
    #[track_caller]
    fn copysign(self, sign: Self) -> Self {
        with(|t| {
            let zero = t.constant(0.0).with(0.0);
            let (a, b) = (t.less(self, zero), t.less(sign, zero));
            let n = if a == b { self } else { t.negative(self) };
            t.seal(n, self.x.copysign(sign.x), &[self, sign])
        })
    }
    #[track_caller]
    fn approximates(self, x: Self, limit: f64, relative: f64) -> Self {
        with(|t| {
            let x = t.see(x);
            if x.v.mag() > limit * (1.0 + 1e-12) {
                t.fail();
            }
            let e = up(self.v.mag() * relative);
            let mut n = t.push(
                [self.i, NO, NO],
                [I::ONE, I::ZERO, I::ZERO],
                self.v.rounded(),
                true,
                self.off + e,
                Kind::Other,
                0.0,
            );
            let last = t.nodes.len() - 1;
            t.nodes[last].e = e;
            n.tag = self.tag;
            t.seal(n, self.x, &[self])
        })
    }
    #[track_caller]
    fn at_most(self, limit: f64) -> Self {
        // All values between the exact and the rounded one
        with(|t| {
            let v = t.meet(self.v, I::around(limit * (1.0 + 1e-13)));
            t.seal(N { v, ..self }, self.x, &[self])
        })
    }
    fn cmp_eq(self, b: Self) -> bool {
        // Only for exact zeros
        self.v == b.v && self.v.lo == self.v.hi
    }
    fn cmp_ne(self, b: Self) -> bool {
        !self.cmp_eq(b)
    }
    fn cmp_lt(self, b: Self) -> bool {
        with(|t| t.less(self, b))
    }
    fn cmp_le(self, b: Self) -> bool {
        !with(|t| t.less(b, self))
    }
    fn cmp_gt(self, b: Self) -> bool {
        with(|t| t.less(b, self))
    }
    fn cmp_ge(self, b: Self) -> bool {
        !with(|t| t.less(self, b))
    }
    fn mask_and(a: bool, b: bool) -> bool {
        a & b
    }
    fn mask_or(a: bool, b: bool) -> bool {
        a | b
    }
    fn mask_andnot(a: bool, b: bool) -> bool {
        a & !b
    }
    fn mask_not(a: bool) -> bool {
        !a
    }
    fn select(m: bool, a: Self, b: Self) -> Self {
        if m { a } else { b }
    }
    fn all_true(m: bool) -> bool {
        m
    }
    fn any_true(m: bool) -> bool {
        m
    }
    fn bitmask(m: bool) -> u32 {
        u32::from(m)
    }
    fn is_finite(self) -> bool {
        true
    }
    fn ln_pos_split(self) -> (Self, Self) {
        unreachable!()
    }
    fn pow2i(self) -> Self {
        unreachable!()
    }
}
