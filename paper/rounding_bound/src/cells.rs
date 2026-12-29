//! Boxes of pairs of points, in coordinates that keep all digits of short lines, poles, and
//! antipodes.

use crate::interval::I;
use crate::tape::{self, Facts};

/// Coordinates of a box, all in degrees. By symmetry `lat1 >= |lat2|`, and the difference `d` of the
/// longitudes is between 0 and 180. All coordinates are exact differences.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `p = 90 - lat1`, `q = lat1 - lat2`, `l = d` with `lat2 >= 0`
    Same,
    /// `p = 90 - lat1`, `q = lat1 + lat2`, `l = 180 - d` with `lat2 <= 0`
    Other,
    /// `p = lat1`, `q = lat2 >= 0`, `l = 180 - d`, next to the equator
    SameLow,
    /// `p = lat1`, `q = -lat2 >= 0`, `l = d`, next to the equator
    OtherLow,
}

use Kind::{Other, OtherLow, Same, SameLow};

/// A box of pairs of points.
#[derive(Copy, Clone, Debug)]
pub struct Cell {
    pub kind: Kind,
    pub p: I,
    pub q: I,
    pub l: I,
}

/// How the difference of the longitudes `d + rest` arises: with a rest far smaller than `d`, over
/// the date line with `d` a multiple of its last place, or with `d = 0`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Case {
    Any,
    Plain,
    Line,
    Zero,
}

/// The part of the domain that a list of boxes covers.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Part {
    /// Pairs away from the antipode
    Regular,
    /// Pairs next to the antipode. In the place of `l` stands the supplement `xi` of the solution on
    /// the auxiliary sphere, which every pair has exactly once.
    Antipodal,
    /// Pairs within a hair of the cusps of the astroid. In the place of `l` stands the computed
    /// start, whatever it is.
    Cusp,
}

/// Largest rest of the difference of two longitudes of up to 360 degrees, half a unit in the last
/// place of 720.
pub const REST: f64 = 5.7e-14;
/// The kernel does not let the distance from the antipode become smaller.
pub const TINY: f64 = 1e-70;
/// The kernel leaves shorter arcs to another function.
pub const SMALL: f64 = 1e-42;
/// The smallest positive numbers `90 - lat`, and `lat1 - |lat2|` for `lat1 >= 1`.
const LEAST_P: f64 = 1.42e-14;
const LEAST_Q: f64 = 1.1e-16;

const FLATTENING: I = I { lo: 0.003_352_810_664_747, hi: 0.003_352_810_664_748 };
pub const PI: I = I { lo: std::f64::consts::PI, hi: 3.141_592_653_589_794 };
pub const RADIAN: I = I { lo: 0.017_453_292_519_943_2, hi: 0.017_453_292_519_943_4 };
pub const DEGREE: I = I { lo: 57.295_779_513_082_3, hi: 57.295_779_513_082_34 };

/// Without negative numbers.
pub fn clip(v: I) -> I {
    I::new(v.lo.max(0.0), v.hi.max(0.0))
}

impl Cell {
    pub fn low(&self) -> bool {
        matches!(self.kind, SameLow | OtherLow)
    }

    /// Whether `l` is the distance from 180 degrees of longitude.
    pub fn back(&self) -> bool {
        matches!(self.kind, Other | SameLow)
    }

    /// The two latitudes without signs, their distances from 90, their sum, and their difference.
    fn latitudes(&self) -> [I; 6] {
        let (p, q, ninety) = (self.p, self.q, I::point(90.0));
        if self.low() {
            [p, q, ninety.sub(p), ninety.sub(q), p.add(q), clip(p.sub(q))]
        } else {
            let co2 = p.add(q);
            let sum = clip(I::point(180.0).sub(p).sub(co2));
            [clip(ninety.sub(p)), clip(ninety.sub(co2)), p, co2, sum, q]
        }
    }

    /// Distances from the parallel and from the meridian of the antipode.
    pub fn antipode(&self) -> [I; 2] {
        let [.., sum, difference] = self.latitudes();
        let same = matches!(self.kind, Same | SameLow);
        let far = clip(I::point(180.0).sub(self.l));
        [if same { sum } else { difference }, if self.back() { self.l } else { far }]
    }

    /// Whether all arcs of the box are shorter than [`SMALL`] on the auxiliary sphere.
    pub fn tiny(&self) -> bool {
        let [.., sum, difference] = self.latitudes();
        let height = if self.kind == OtherLow { sum } else { difference };
        !self.back() && height.hi + self.l.hi < 50.0 * SMALL
    }

    /// Whether the box is outside of the domain.
    pub fn empty(&self) -> bool {
        if self.low() { self.q.lo > self.p.hi } else { self.p.lo + self.q.lo > 90.0 }
    }

    pub fn cases(&self) -> &'static [Case] {
        if self.l.hi >= 1e-6 {
            return &[Case::Any];
        }
        match (self.back(), self.l.hi >= 1.4e-14, self.l.lo <= REST) {
            (false, false, _) => &[Case::Plain, Case::Zero],
            (false, true, true) => &[Case::Plain, Case::Line, Case::Zero],
            (false, true, false) => &[Case::Plain, Case::Line],
            (true, false, _) => &[Case::Zero],
            (true, true, true) => &[Case::Line, Case::Zero],
            (true, true, false) => &[Case::Line],
        }
    }

    /// Both latitudes, and what the tape has to know about the coordinates.
    pub fn facts(&self, case: Case) -> (I, I, Facts) {
        let l = self.l;
        let [u, v, co1, co2, sum, difference] = self.latitudes();
        let south = matches!(self.kind, Other | OtherLow);
        let far = clip(I::point(180.0).sub(l));
        // The rounded number next to l, the one next to 180 - l, and the rest
        let (near, rest) = match case {
            Case::Any => (clip(l.wider(REST)), I::around(REST)),
            Case::Plain => (l.rounded(), I::around(l.hi * 1.2e-16)),
            Case::Line => {
                // d is a multiple of 1.4e-14, so l is at least half of that away from zero
                let rest = REST.min(l.hi * 1.01);
                (I::new((l.lo * 0.66).max(l.lo - REST), l.hi + rest), I::around(rest))
            }
            // One half of these pairs mirrors the other
            Case::Zero => (I::ZERO, if self.back() { l.neg() } else { l }),
        };
        let beyond = clip(far.wider(REST));
        let beyond = I::new(beyond.lo, beyond.hi.min(180.0));
        let near = I::new(near.lo, near.hi.min(180.0));
        let facts = Facts {
            co1,
            co2,
            minus: if south { sum.neg() } else { difference.neg() },
            plus: if south { difference } else { sum },
            exact: if self.back() { far } else { l },
            back: if self.back() { l } else { far },
            degrees: if self.back() { beyond } else { near },
            from180: if self.back() { near } else { beyond },
            rest,
            ..Facts::NONE
        };
        (u, if south { v.neg() } else { v }, facts)
    }

    /// The same if the longitudes enter through `x = pi - lambda` alone.
    pub fn facts_for(&self, x: I) -> (I, I, Facts) {
        let kind = if self.low() { SameLow } else { Other };
        let back = Cell { kind, l: x.mul(DEGREE), ..*self }.facts(Case::Any).2;
        let (u, v, facts) = self.facts(Case::Any);
        let Facts { exact, back, degrees, from180, .. } = back;
        (u, v, Facts { exact, back, degrees, from180, ..facts })
    }

    /// The two halves of the box in the direction that matters most.
    pub fn split(&self, part: Part) -> [Cell; 2] {
        let c = self;
        // The size of the box, and how much of it one degree of p, q, and l is
        let (far, scale) = if c.low() {
            ((c.p.hi + c.q.hi).max(c.l.hi), [1.0; 3])
        } else if part != Part::Regular && c.kind == Same {
            (c.antipode()[0].hi.max(c.l.hi), [2.0, 1.0, 1.0])
        } else {
            let cos = c.p.hi.to_radians().sin();
            let far = c.q.hi.max(c.l.hi * cos).min(60.0);
            (far, [far / (c.p.lo + 0.5 * far).clamp(1e-300, 60.0), 1.0, cos])
        };
        let far = far.min(60.0);
        let x = [c.p, c.q, c.l];
        let with = |k: usize| {
            halves(x[k]).map(|half| {
                let mut x = x;
                x[k] = half;
                Cell { kind: c.kind, p: x[0], q: x[1], l: x[2] }
            })
        };
        let largest = |w: [f64; 3]| (0..3).max_by(|&i, &j| w[i].total_cmp(&w[j])).unwrap();
        // Ranges that begin at zero first, the longest one of them
        let size = [0, 1, 2].map(|k| if x[k].lo == 0.0 { x[k].hi * scale[k] } else { 0.0 });
        let k = largest(size);
        if size[k] > 1e-3 * far {
            return with(k);
        }
        if !c.low() && c.p.hi > 16.0 * c.p.lo && c.p.lo < 1.0 {
            return with(0);
        }
        // Ranges over several octaves matter even where they are short, and next to the cusps of the
        // astroid even where they are far shorter than the others
        let octaves = |k: usize| {
            if x[k].hi == 0.0 {
                0.0
            } else if x[k].lo > 0.0 {
                0.01 * (x[k].hi / x[k].lo).ln()
            } else if k == 1 && c.low() {
                0.02 * (c.p.hi / far).powf(0.25) * (c.q.hi / c.p.hi)
            } else {
                0.02 * (x[k].hi * scale[k] / far).powf(0.25)
            }
        };
        with(largest([0, 1, 2].map(|k| (x[k].width() * scale[k] / far).max(octaves(k)))))
    }

    /// Whether the box is too small to be divided any further.
    pub fn point(&self) -> bool {
        [self.p, self.q, self.l].iter().all(|x| x.width() <= 1e-9 * x.hi)
    }
}

/// The halves of a range, or its parts below and above the geometric mean if it is wide.
fn halves(x: I) -> [I; 2] {
    let m = if x.lo > 0.0 && x.hi > 4.0 * x.lo {
        (x.lo * x.hi).sqrt()
    } else if x.lo == 0.0 {
        x.hi / 8.0
    } else {
        x.mid()
    };
    [I::new(x.lo, m), I::new(m, x.hi)]
}

/// `sin(x)` for `x` in degrees between 0 and 90.
pub fn sine_of_degrees(x: I) -> I {
    let one = |x: I| {
        if x.hi <= 45.0 {
            tape::sine(x.mul(RADIAN))
        } else {
            tape::cosine(clip(I::point(90.0).sub(x)).mul(RADIAN))
        }
    };
    if x.lo < 45.0 && x.hi > 45.0 {
        one(I::new(x.lo, 45.0)).hull(one(I::new(45.0, x.hi)))
    } else {
        one(x)
    }
}

/// What the great circles through two latitudes have in common next to the antipode:
/// `b = cos(beta_1) cos(beta_2)`, `m_0^2`, `g`, and the longitude `varpi` that is missing after half
/// a revolution.
pub struct Latitudes {
    pub b: I,
    pub m02: I,
    pub g: I,
    pub varpi: I,
}

impl Latitudes {
    pub fn of(cell: &Cell) -> Self {
        let (one, two) = (I::ONE, I::point(2.0));
        let e2 = FLATTENING.mul(two.sub(FLATTENING));
        // cos(phi) and (1 - e^2 sin(phi)^2)^(-1/2)
        let root = |co: I| {
            let cos = sine_of_degrees(I::new(co.lo, co.hi.min(90.0)));
            let sin2 = clip(one.sub(cos.square()));
            (cos, one.div(one.sub(e2.mul(sin2)).sqrt()))
        };
        let [_, _, co1, co2, ..] = cell.latitudes();
        let ((c1, r1), (c2, r2)) = (root(co1), root(co2));
        let b = c1.mul(r1).mul(c2.mul(r2));
        let b = I::new(b.lo, b.hi.min(1.0));
        // sin(beta_1 + beta_2) = (1 - f) r1 r2 sin(phi_1 + phi_2)
        let height = cell.antipode()[0];
        let sine = sine_of_degrees(I::new(height.lo.min(90.0), height.hi.min(90.0)));
        let near = one.sub(FLATTENING).mul(r1.mul(r2)).mul(sine);
        let near = I::new(near.lo.max(TINY), near.hi.max(TINY));
        let cos = one.sub(near.square()).sqrt();
        let m02 = near.square().div(two.mul(b).mul(one.add(cos)));
        let g = two.mul(m02.sqrt()).mul(one.add(m02).sqrt());
        // The integrand of the missing longitude is between e^2 / 2 and f
        let varpi = b.sqrt().mul(PI).mul(half_e2().hull(FLATTENING));
        Self { b, m02, g, varpi }
    }
}

/// Between these numbers lies the integrand `e^2 / (1 + w)`.
pub fn slowness() -> I {
    half_e2().hull(FLATTENING)
}

fn half_e2() -> I {
    FLATTENING.mul(I::point(2.0).sub(FLATTENING)).mul(I::point(0.5))
}

/// Ranges between which the work is divided.
fn grid(lo: f64, hi: f64, step: f64) -> Vec<I> {
    let mut v = vec![lo];
    let mut x = (lo / step).floor() * step + step;
    while x < hi - 1e-9 * hi {
        v.push(x);
        x += step;
    }
    v.push(hi);
    v.windows(2).map(|w| I::new(w[0], w[1])).collect()
}

/// Boxes that cover one part of the domain.
pub fn cells(part: Part) -> Vec<Cell> {
    let mut cells = Vec::new();
    let mut add = |kind: Kind, p: &[I], q: &[I], l: &[I]| {
        for &p in p {
            for &q in q {
                for &l in l {
                    let cell = Cell { kind, p, q, l };
                    if !cell.empty() {
                        cells.push(cell);
                    }
                }
            }
        }
    };
    let zero = [I::ZERO];
    let (low, equator) = ([I::new(0.0, 1.0)], [I::new(89.0, 90.0)]);
    match part {
        Part::Regular => {
            let (half, whole) = (grid(0.0, 90.0, 22.5), grid(0.0, 180.0, 22.5));
            let (p, q) = (grid(LEAST_P, 89.0, 11.25), grid(LEAST_Q, 90.0, 11.25));
            for kind in [Same, Other] {
                add(kind, &zero, &grid(LEAST_P, 90.0, 15.0), &whole);
                add(kind, &p, &zero, &whole);
                add(kind, &p, &q, &whole);
                add(kind, &equator, &low, &half);
            }
            add(SameLow, &low, &low, &half);
            add(OtherLow, &low, &low, &half);
        }
        Part::Antipodal => {
            // Next to the antipode the sum of the latitudes and xi are less than 21 degrees
            let (p, l) = (grid(LEAST_P, 89.0, 5.0), grid(0.0, 21.0, 5.25));
            add(Other, &p, &zero, &l);
            add(Other, &p, &grid(LEAST_Q, 22.0, 5.5), &l);
            add(Other, &equator, &low, &l);
            add(Same, &grid(67.5, 89.0, 5.0), &grid(0.0, 22.5, 5.5), &l);
            add(SameLow, &low, &low, &l);
        }
        Part::Cusp => {
            // In degrees: g < 2e-11 varpi and xi < 1.25e-7 varpi, where varpi < 0.0109
            let (l, tiny) = ([I::new(0.0, 1e-7)], [I::new(0.0, 1e-10)]);
            let p = grid(LEAST_P, 89.0, 5.0);
            add(Other, &p, &zero, &l);
            add(Other, &p, &[I::new(LEAST_Q, 1e-10)], &l);
            add(Other, &equator, &tiny, &l);
            add(SameLow, &tiny, &tiny, &l);
        }
    }
    cells
}
