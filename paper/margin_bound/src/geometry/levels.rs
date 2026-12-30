//! Errors for loxodromes close to a parallel.
//!
//! The start of the geodesic enters only through a few numbers. The exact place that belongs to a computed
//! one is the arc `y` whose `tan(y / 2)^2` is the computed number. The error of its isometric latitude
//! follows from those of the numbers of the vertex (`paper/margin_bound.py`). Two covers with boxes in two
//! dimensions are therefore sufficient.

use super::ends::{Cell, cells};
use super::guess::Rough;
use super::parallel_guess::{Frame, Pair};
use crate::interval::{I, up};
use crate::near::{Near, courses};
use crate::simd::single::SimdF32;

/// Largest `|cot(alpha_r)|`.
const FLAT: f64 = 1.0 / 500.0;
/// `sin(alpha_0) >= e^-SINE` and `cos(alpha_0) >= e^-COSINE`.
const SINE: f64 = 20.723_266;
const COSINE: f64 = 6.907_756;
/// `tan(y / 2)` is at most this number and at least its reciprocal times `e^-FAR`.
const TANGENT: f64 = 2.0;
/// More than the relative errors of numbers in double precision.
const DOUBLE: f64 = 1e-12;

/// Largest errors of the numbers of a geodesic: `cos(alpha_0)`, `k`, and `1 - k^2` (relative), the arc up
/// to the vertex, the longitude of the vertex from the loxodrome's start, the part of the length at the
/// start, the length of a revolution, and what its longitude lacks to a whole turn.
#[derive(Copy, Clone, Debug, Default)]
pub(super) struct Starts {
    pub c0: f64,
    pub k: f64,
    pub open: f64,
    pub arc: f64,
    pub lon: f64,
    pub wave: f64,
    pub revolution: f64,
    pub shift: f64,
}

/// Largest errors at a place: arc, longitude, square of the cosine of the latitude and `cos(alpha_0)
/// sin(y)` (both relative), the part of the ellipsoid (relative to `cos(alpha_0) (1 - cos(y))`), and the
/// length from the start.
#[derive(Copy, Clone, Debug, Default)]
pub(super) struct Places {
    pub arc: f64,
    pub lon: f64,
    pub cos_sq: f64,
    pub sin: f64,
    pub rest: f64,
    pub length: f64,
}

/// A number with any value up to `size`.
fn any(size: f64, err: f64) -> Near {
    Near::new(I::around(size), err, f64::INFINITY)
}

/// A geodesic with its start in a box, and any loxodrome.
fn pair(node: Cell, start: Cell, south: bool) -> Pair<Near> {
    let (s0, c0) = node.sin_cos();
    let (sx, cx) = start.sin_cos();
    let near = |x: I| Near::given(x, DOUBLE);
    let s_1 = near(c0.mul(sx));
    let pi = std::f64::consts::PI;
    Pair {
        s_1: if south { -s_1 } else { s_1 },
        g_1: near(c0.mul(cx)),
        s_0: near(s0),
        s_r: near(I::new(0.0, 1.0)),
        c_r: near(I::new(1e-3, 1.0)),
        lon_r: Near::given(I::new(-pi, pi), DOUBLE),
        level: near(I::new(0.0, 1.0)),
        cot: Near::given(I::new(1e-300, FLAT), DOUBLE),
        climb: near(I::new(1e-12, 25.0)),
    }
}

/// Boxes of all geodesics with their starts.
pub(super) fn starts(rough: &Rough, width: f64) -> (Starts, usize) {
    let (mut all, mut count) = (Starts::default(), 0);
    for &node in &cells(width, SINE, COSINE) {
        for &start in &cells(width, f64::INFINITY, f64::INFINITY) {
            for south in [false, true] {
                courses(|| {
                    let frame = Frame::new(&pair(node, start, south), rough);
                    let most = |x: &mut f64, y: f64| *x = x.max(y);
                    most(&mut all.c0, frame.vertex.c0.rel);
                    most(&mut all.k, frame.vertex.k.rel);
                    most(&mut all.open, frame.vertex.open.rel);
                    most(&mut all.arc, frame.to_vertex.err);
                    most(&mut all.lon, frame.lon_v.err);
                    most(&mut all.wave, frame.start_wave.err);
                    most(&mut all.revolution, frame.revolution.err);
                    most(&mut all.shift, frame.shift.err);
                });
                count += 1;
            }
        }
    }
    (all, count)
}

/// Boxes of all geodesics with all places up to `tan(y / 2) = TANGENT`.
pub(super) fn places(starts: &Starts, rough: &Rough, width: f64) -> (Places, usize) {
    let (mut all, mut count) = (Places::default(), 0);
    let half = Cell { small_sine: true, a: 0.3465, b: 0.3466 };
    for &node in &cells(width, SINE, COSINE) {
        let mut frames = Vec::new();
        courses(|| frames.push(Frame::new(&pair(node, half, false), rough)));
        for frame in &mut frames {
            frame.to_vertex = any(3.141_593, starts.arc);
            frame.start_wave = any(1e-3, starts.wave);
        }
        // The last box goes down to zero
        let mut b = TANGENT;
        while b > 0.0 {
            let a = if b > 1e-12 { b * (1.0 - width) } else { 0.0 };
            let square = Near::exact(I::new(a * a, b * b));
            for frame in &frames {
                courses(|| {
                    let place = frame.vertex.place(square);
                    let rest = frame.vertex.rest(&place);
                    // c0 (1 - cos(y)) is c0 times 2 tan(y / 2)^2 / (1 + tan(y / 2)^2)
                    let way = frame.vertex.c0.x.lo * 2.0 * a * a / (1.0 + a * a);
                    let most = |x: &mut f64, y: f64| *x = x.max(y);
                    most(&mut all.arc, place.arc.err);
                    most(&mut all.lon, place.lon.err);
                    most(&mut all.cos_sq, place.cos_sq.rel);
                    most(&mut all.sin, (frame.vertex.c0 * place.sin).rel);
                    if a > 0.0 {
                        most(&mut all.rest, up(rest.err / way));
                    }
                });
                for side in [1.0, -1.0] {
                    for whole in [-1.0, 0.0, 1.0] {
                        courses(|| {
                            let place = frame.vertex.place(square);
                            let way = frame.way(Near::splat(side), &place, Near::splat(whole));
                            all.length = all.length.max(way[1].err);
                        });
                    }
                }
            }
            count += 1;
            b = a;
        }
    }
    (all, count)
}
