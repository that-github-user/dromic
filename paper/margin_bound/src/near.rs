//! A number in single precision together with the exact number for which it stands.
//!
//! [`Near`] implements the operations of the vectors in single precision ([`SimdF32`]) for one lane. In
//! the place of the number itself it keeps an interval that contains the exact number, and bounds of the
//! absolute and of the relative error. All bounds hold for the whole interval, so that one run of the
//! kernel covers a whole box of inputs.
//!
//! A comparison whose result differs within a box is decided both ways, one after the other
//! ([`courses`]). The exact number is then the one on the same course.

use std::cell::RefCell;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::sync::OnceLock;

use crate::interval::{I, down, up};
use crate::simd::single::SimdF32;

/// Relative rounding error of one operation in single precision, and the absolute one next to zero.
pub const U: f64 = 1.0 / (1u32 << 24) as f64;
const TINY: f64 = 1e-45;
/// Divisors are larger than this number.
const SMALL: f64 = 1e-30;

/// The sign bit of a number.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Sign {
    Plus,
    Minus,
    Open,
}

#[derive(Copy, Clone, Debug)]
pub struct Near {
    /// Interval of the exact number.
    pub x: I,
    /// Bounds of the absolute and of the relative error. The relative one leaves out what is lost below
    /// the smallest normal number, which is part of the absolute error only.
    pub err: f64,
    pub rel: f64,
    /// The sign of a zero.
    zero: Sign,
}

/// The interval of the absolute values.
#[inline(always)]
fn size(x: I) -> I {
    I::new(x.mig(), x.mag())
}

/// Constants of the flattest ellipsoid, each with its value for a sphere. They stand for all numbers in
/// between, so that one run covers all ellipsoids.
pub static ELLIPSOIDS: OnceLock<Vec<(f32, f64)>> = OnceLock::new();

thread_local! {
    static COURSE: RefCell<(Vec<bool>, usize)> = const { RefCell::new((Vec::new(), usize::MAX)) };
}

/// Runs `f` once for each course that undecided comparisons leave open.
pub fn courses(mut f: impl FnMut()) -> usize {
    COURSE.with_borrow_mut(|c| *c = (Vec::new(), 0));
    let mut runs = 0;
    loop {
        COURSE.with_borrow_mut(|c| c.1 = 0);
        f();
        runs += 1;
        let more = COURSE.with_borrow_mut(|c| {
            c.0.truncate(c.1);
            while let Some(last) = c.0.pop() {
                if last {
                    c.0.push(false);
                    return true;
                }
            }
            false
        });
        if !more {
            // No comparison outside of a course may be undecided
            COURSE.with_borrow_mut(|c| *c = (Vec::new(), usize::MAX));
            return runs;
        }
    }
}

/// The next undecided comparison.
fn decide() -> bool {
    COURSE.with_borrow_mut(|c| {
        assert!(c.1 != usize::MAX, "an undecided comparison outside of `courses`");
        if c.1 == c.0.len() {
            c.0.push(true);
        }
        c.1 += 1;
        c.0[c.1 - 1]
    })
}

impl Near {
    /// The number itself if it is known and one in single precision.
    #[inline(always)]
    fn single(self) -> Option<f64> {
        let x = self.x.lo;
        (self.err == 0.0 && x == self.x.hi && (x as f32) as f64 == x).then_some(x)
    }

    /// Combines both bounds.
    #[inline(always)]
    pub fn new(x: I, err: f64, rel: f64) -> Self {
        let err = err.min(up(rel * x.mag()));
        let rel = if x.mig() > 0.0 { rel.min(up(err / x.mig())) } else { rel };
        Self { x, err, rel, zero: Sign::Plus }
    }

    /// Any number, with any error.
    pub fn unknown() -> Self {
        Self { x: I::new(-1e30, 1e30), err: f64::INFINITY, rel: f64::INFINITY, zero: Sign::Open }
    }

    /// Without an error.
    pub fn exact(x: I) -> Self {
        Self::new(x, 0.0, 0.0)
    }

    /// An exact number that was rounded to single precision.
    pub fn rounded(x: I) -> Self {
        Self::new(x, up(U * x.mag() + TINY), U * 1.000_001)
    }

    /// The same with a relative error before.
    pub fn given(x: I, rel: f64) -> Self {
        Self::new(x, up((U + rel) * x.mag() + TINY), (U + rel) * 1.000_001)
    }

    pub fn with_zero(mut self, sign: Sign) -> Self {
        self.zero = sign;
        self
    }

    /// The interval of the computed number.
    #[inline(always)]
    pub fn computed(self) -> I {
        let wide = I::new(down(self.x.lo - self.err), up(self.x.hi + self.err));
        // A relative error below 1 keeps the sign
        if self.rel < 1.0 {
            if self.x.lo >= 0.0 {
                return I::new(wide.lo.max(0.0), wide.hi);
            }
            if self.x.hi <= 0.0 {
                return I::new(wide.lo, wide.hi.min(0.0));
            }
        }
        wide
    }

    /// Adds the rounding error of the operation that gives `x`, after the errors `err` and `rel` of its
    /// arguments.
    #[inline(always)]
    fn after(x: I, err: f64, rel: f64) -> Self {
        let size = up(x.mag() + err);
        Self::new(x, up(up(err) + U * size + TINY), up((1.0 + rel) * (1.0 + U) - 1.0) + 1e-22)
    }

    /// Adds the error of a formula.
    pub fn plus_error(self, err: f64) -> Self {
        Self { err: up(self.err + err), rel: f64::INFINITY, ..self }.normal()
    }

    fn normal(self) -> Self {
        Self { zero: self.zero, ..Self::new(self.x, self.err, self.rel) }
    }

    /// The sign bit.
    fn bit(self) -> Sign {
        let c = self.computed();
        if c.lo > 0.0 {
            Sign::Plus
        } else if c.hi < 0.0 {
            Sign::Minus
        } else if c.lo == 0.0 && c.hi == 0.0 {
            self.zero
        } else if c.lo == 0.0 && self.zero == Sign::Plus {
            Sign::Plus
        } else if c.hi == 0.0 && self.zero == Sign::Minus {
            Sign::Minus
        } else {
            Sign::Open
        }
    }

    /// A function that rises or falls everywhere, with the largest size of its derivative on the computed
    /// numbers, and the errors of its value in single precision.
    pub fn map(self, f: impl Fn(I) -> I, slope: f64, err: f64, rel: f64) -> Self {
        let y = f(self.x);
        let before = up(slope * self.err);
        Self::new(y, up(before + err.min(up(rel * (y.mag() + before)))), f64::INFINITY)
    }
}

impl Add for Near {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        let x = self.x.add(o.x);
        let same = (self.x.lo >= 0.0 && o.x.lo >= 0.0) || (self.x.hi <= 0.0 && o.x.hi <= 0.0);
        let rel = if same { self.rel.max(o.rel) } else { f64::INFINITY };
        Self::after(x, self.err + o.err, rel)
    }
}

impl Neg for Near {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        let zero = match self.zero {
            Sign::Plus => Sign::Minus,
            Sign::Minus => Sign::Plus,
            Sign::Open => Sign::Open,
        };
        Self { x: self.x.neg(), zero, ..self }
    }
}

impl Sub for Near {
    type Output = Self;
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        self + -o
    }
}

/// Bounds of the errors of a product.
#[inline(always)]
fn product(a: Near, b: Near) -> (I, f64, f64) {
    let (p, q) = (a.x.mag(), b.x.mag());
    let err = up(up(p * b.err) + up(q * a.err) + up(a.err * b.err));
    (a.x.mul(b.x), err, up((1.0 + a.rel) * (1.0 + b.rel) - 1.0) + 1e-22)
}

/// The larger relative error of two numbers that are not negative.
#[inline(always)]
fn positive(a: Near, b: Near) -> f64 {
    if a.x.lo >= 0.0 && b.x.lo >= 0.0 { a.rel.max(b.rel) } else { f64::INFINITY }
}

impl Mul for Near {
    type Output = Self;
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        if let (Some(a), Some(b)) = (self.single(), o.single()) {
            // Such a product is exact in double precision, and not rounded if it needs no more digits
            if ((a * b) as f32) as f64 == a * b {
                return Self::exact(I::point(a * b));
            }
        }
        let (x, err, rel) = product(self, o);
        Self::after(x, err, rel)
    }
}

impl Div for Near {
    type Output = Self;
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        let c = o.computed();
        let x = self.x.div(o.x);
        let rel = if o.rel < 0.5 && o.x.mig() > SMALL {
            up((1.0 + self.rel) / (1.0 - o.rel) - 1.0) + 1e-22
        } else {
            f64::INFINITY
        };
        let err = if c.mig() > 0.0 {
            up((self.err + up(x.mag() * o.err)) / c.mig())
        } else {
            f64::INFINITY
        };
        Self::after(x, err, rel)
    }
}

impl SimdF32 for Near {
    type Mask = bool;

    /// Short dyadic fractions stand for themselves, and all other constants for a number that rounds to
    /// them.
    #[inline(always)]
    fn splat(v: f32) -> Self {
        let x = v as f64;
        if (x * 4096.0).fract() == 0.0 || x.abs() <= 1.1e-9 {
            let zero = if v.is_sign_negative() { Sign::Minus } else { Sign::Plus };
            return Self::exact(I::point(x)).with_zero(zero);
        }
        let constants = ELLIPSOIDS.get().expect("the constants of the ellipsoid");
        if let Some(&(_, round)) = constants.iter().find(|c| c.0 == v) {
            let (lo, hi) = (round.min(x), round.max(x));
            return Self::rounded(I::new(lo * (1.0 - 2.0 * U), hi * (1.0 + 2.0 * U)));
        }
        let wide = I::new(x - x.abs() * U * 1.001, x + x.abs() * U * 1.001);
        Self::new(wide, x.abs() * U * 1.001, U * 1.002)
    }

    #[inline(always)]
    fn abs(self) -> Self {
        Self { x: size(self.x), zero: Sign::Plus, ..self }
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        assert!(self.computed().hi >= 0.0);
        let x = I::new(self.x.lo.max(0.0), self.x.hi.max(0.0)).sqrt();
        let low = x.lo;
        let root = up(self.err.sqrt());
        let err = if low > 0.0 { root.min(up(self.err / low)) } else { root };
        let rel = if self.rel < 0.5 {
            up(self.rel * 0.5 / (1.0 - self.rel)) + 1e-22
        } else {
            f64::INFINITY
        };
        Self::after(x, err, rel)
    }
    #[inline(always)]
    fn fma(self, b: Self, c: Self) -> Self {
        let (p, err, rel) = product(self, b);
        let same = (p.lo >= 0.0 && c.x.lo >= 0.0) || (p.hi <= 0.0 && c.x.hi <= 0.0);
        let rel = if same { rel.max(c.rel) } else { f64::INFINITY };
        Self::after(p.add(c.x), err + c.err, rel)
    }
    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        (-self).fma(b, c)
    }
    #[inline(always)]
    fn fmsub(self, b: Self, c: Self) -> Self {
        self.fma(b, -c)
    }
    #[inline(always)]
    fn min(self, o: Self) -> Self {
        let x = I::new(self.x.lo.min(o.x.lo), self.x.hi.min(o.x.hi));
        Self::new(x, self.err.max(o.err), positive(self, o))
    }
    #[inline(always)]
    fn max(self, o: Self) -> Self {
        let x = I::new(self.x.lo.max(o.x.lo), self.x.hi.max(o.x.hi));
        Self::new(x, self.err.max(o.err), positive(self, o))
    }
    /// The integer next to the computed number.
    fn round(self) -> Self {
        let c = self.computed();
        let mut i = c.lo.round_ties_even();
        while i < c.hi.round_ties_even() && !decide() {
            i += 1.0;
        }
        Self::exact(I::point(i))
    }
    fn floor(self) -> Self {
        assert!(self.err == 0.0 && self.x.lo == self.x.hi);
        Self::exact(I::point(self.x.lo.floor()))
    }
    fn ceil(self) -> Self {
        unimplemented!()
    }
    #[inline(always)]
    fn sign(self) -> Self {
        let zero = match self.bit() {
            Sign::Open => {
                if decide() {
                    Sign::Plus
                } else {
                    Sign::Minus
                }
            }
            sign => sign,
        };
        Self::exact(I::ZERO).with_zero(zero)
    }
    #[inline(always)]
    fn flip(self, sign: Self) -> Self {
        match sign.zero {
            Sign::Minus => -self,
            Sign::Plus => self,
            Sign::Open => unreachable!(),
        }
    }

    fn cmp_eq(self, o: Self) -> bool {
        assert!(self.err == 0.0 && self.x.lo == self.x.hi && o.err == 0.0 && o.x.lo == o.x.hi);
        self.x.lo == o.x.lo
    }
    #[inline(always)]
    fn cmp_lt(self, o: Self) -> bool {
        // A number with a relative error has the sign of the exact one
        let zero = |x: Self| x.x.is_zero() && x.err == 0.0;
        if zero(self) && o.rel < 1.0 && o.zero != Sign::Open && (o.x.lo == 0.0 || o.x.hi == 0.0) {
            return o.x.lo == 0.0;
        }
        let (a, b) = (self.computed(), o.computed());
        if a.hi < b.lo {
            true
        } else if a.lo >= b.hi {
            false
        } else {
            decide()
        }
    }
    #[inline(always)]
    fn cmp_le(self, o: Self) -> bool {
        let (a, b) = (self.computed(), o.computed());
        if a.hi <= b.lo {
            true
        } else if a.lo > b.hi {
            false
        } else {
            decide()
        }
    }
    #[inline(always)]
    fn and(a: bool, b: bool) -> bool {
        a & b
    }
    #[inline(always)]
    fn or(a: bool, b: bool) -> bool {
        a | b
    }
    #[inline(always)]
    fn xor(a: bool, b: bool) -> bool {
        a ^ b
    }
    #[inline(always)]
    fn not(a: bool) -> bool {
        !a
    }
    #[inline(always)]
    fn any(mask: bool) -> bool {
        mask
    }
    #[inline(always)]
    fn select(mask: bool, t: Self, f: Self) -> Self {
        if mask { t } else { f }
    }
    type Index = ();
    fn pick(_: [Self; 2], (): ()) -> Self {
        unimplemented!()
    }

    fn atan_unit(self) -> Self {
        assert!(self.x.lo >= 0.0 && self.x.hi <= 1.000_001);
        let y = outward(self.x.lo.atan(), self.x.hi.atan());
        let own = atan_error(y);
        let rel = up((1.0 + self.rel) * (1.0 + (ATAN[1] + 1.01) * U) - 1.0) + 1e-22;
        Self::new(y, up(self.err + own), rel)
    }
    fn angle(self, x: Self, up: bool, right: bool) -> Self {
        self.angle_of(x, up, right)
    }
    fn ln(self) -> Self {
        self.ln_of()
    }
    fn exp_pair(self) -> (Self, Self) {
        self.exp_of()
    }
    fn sinh_exp(self) -> (Self, Self) {
        self.sinh_exp_of()
    }
    fn sincos(self) -> (Self, Self) {
        assert!(self.computed().mag() <= 6.4);
        let quarter = std::f64::consts::FRAC_PI_2;
        let sine = |a: f64, b: f64| {
            // The places where the sine is -1 or 1
            let (mut lo, mut hi) = (a.sin().min(b.sin()), a.sin().max(b.sin()));
            for i in -5..6 {
                let x = (2 * i + 1) as f64 * quarter;
                if a <= x && x <= b {
                    if i % 2 == 0 { hi = 1.0 } else { lo = -1.0 }
                }
            }
            I::new((lo - LIBRARY).max(-1.0), (hi + LIBRARY).min(1.0))
        };
        let (a, b) = (self.x.lo, self.x.hi);
        let make = |x: I, own: f64| Self::new(x, up(self.err + own * U), f64::INFINITY);
        // The shift by a quarter turn is rounded, which the errors of the library include
        (make(sine(a, b), SIN), make(sine(a + quarter, b + quarter), COS))
    }
}

/// Largest relative errors of the logarithm in units of `U`, for arguments from `2^-43` on between
/// neighboring powers of 2, and of the other functions (`src/bin/functions.rs`).
const LN: [f64; 90] = [
    0.651, 0.664, 0.681, 0.697, 0.715, 0.734, 0.752, 0.770, 0.791, 0.811, 0.837, 0.862, 0.890,
    0.920, 0.950, 0.980, 1.016, 1.050, 1.095, 1.139, 0.675, 0.707, 0.741, 0.775, 0.810, 0.857,
    0.909, 0.962, 1.021, 1.097, 1.184, 1.249, 0.849, 0.928, 1.038, 1.162, 1.346, 1.194, 1.307,
    1.701, 1.824, 3.056, 7.167, 5.782, 2.967, 1.827, 1.733, 1.363, 1.273, 1.389, 1.217, 1.076,
    0.972, 0.881, 1.308, 1.212, 1.118, 1.045, 0.984, 0.931, 0.874, 0.830, 0.793, 0.759, 0.720,
    0.691, 1.154, 1.111, 1.071, 1.027, 0.993, 0.960, 0.929, 0.900, 0.873, 0.849, 0.827, 0.800,
    0.780, 0.760, 0.741, 0.723, 0.706, 0.691, 0.677, 0.659, 0.645, 0.632, 0.619, 1.102,
];
/// The arctangent for arguments up to 1/8, and up to 1.
const ATAN: [f64; 2] = [2.727, 4.883];
/// The larger one of `exp_pair`, and the product of both.
const EXP: f64 = 6.483;
const EXP_BOTH: f64 = 7.386;
/// The hyperbolic sine for arguments up to [`SINH_SMALL`], where it comes from its own polynomial.
const SINH: f64 = 2.5;
const SINH_SMALL: f64 = 0.34;
/// Largest absolute errors of `sincos` for arguments up to 6.4.
const SIN: f64 = 1.480;
const COS: f64 = 1.622;
/// More than `|pi / 2 - fl(pi / 2)|`.
const QUARTER: f64 = 4.3712e-8;

/// More than the errors of the C library in double precision.
const LIBRARY: f64 = 2e-15;

fn outward(lo: f64, hi: f64) -> I {
    I::new(lo - lo.abs() * LIBRARY, hi + hi.abs() * LIBRARY)
}

/// Error of the arctangent of a quotient, for values `v` up to a quarter of a half turn.
fn atan_error(v: I) -> f64 {
    let first = if v.hi <= 0.124 { ATAN[0] } else { ATAN[1] };
    up(v.hi * (first + 1.0) * 1.000_01 * U)
}

impl Near {
    fn angle_of(self, x: Self, up_to_pi: bool, right: bool) -> Self {
        let (y, sign) = if right { (self.abs(), Some(self)) } else { (self, None) };
        assert!(y.x.lo >= 0.0 && (up_to_pi || x.x.lo >= 0.0));
        let (xa, ya) = (size(x.x), y.x);
        let straddles = x.x.lo < 0.0 && x.x.hi > 0.0;
        // The angle, which rises with y and falls with x
        let acute = outward(ya.lo.atan2(xa.hi), ya.hi.atan2(xa.lo));
        let pi = std::f64::consts::PI;
        let exact = if straddles {
            outward(ya.lo.atan2(x.x.hi), pi - ya.lo.atan2(-x.x.lo))
        } else if x.x.hi <= 0.0 && x.x.lo < 0.0 {
            outward(pi - acute.hi, pi - acute.lo)
        } else {
            acute
        };
        // Errors of the arguments
        let (ry, rx) = (y.rel, x.rel);
        let mut before = f64::INFINITY;
        if ry + rx < 0.1 {
            // atan(q) changes by at most (q / (1 + q^2)) dq / q, and q / (1 + q^2) <= 1/2
            let t = (up(ya.hi / xa.lo.max(1e-300))).min(up(xa.hi / ya.lo.max(1e-300))).min(1.0);
            let part = t / (1.0 + t * t);
            before = up((ry + rx) * (1.0 + 2.0 * (ry + rx)) * part);
        }
        let e = up(y.err.hypot(x.err));
        let r = down(ya.mig().hypot(xa.mig()));
        if r > 2.0 * e {
            before = before.min(up(e / (r - e)));
            // The sine of the angle between both directions
            let across = up(up(xa.hi * y.err) + up(ya.hi * x.err)) / down(r * (r - e));
            if across < 1e-2 {
                before = before.min(across * 1.000_02);
            }
        }
        if xa.mig() > 2.0 * x.err {
            before = before.min(up((y.err + up(ya.hi / xa.mig()) * x.err) / (xa.mig() - x.err)));
        }
        // Errors of the function
        let quarter = std::f64::consts::FRAC_PI_4;
        let mut own = 0.0f64;
        let (lo, hi) = (acute.lo - before.min(1.0), acute.hi + before.min(1.0));
        if lo <= quarter {
            own = own.max(atan_error(I::new(0.0, hi.min(quarter + 1e-6))));
        }
        if hi >= quarter {
            let rest = I::new(0.0, (2.0 * quarter - lo).min(quarter + 1e-6));
            own = own.max(QUARTER + atan_error(rest) + U * hi.min(1.5708));
        }
        if x.computed().lo < 0.0 {
            own += 2.0 * QUARTER + U * pi;
        }
        let rel = if x.x.lo >= 0.0 && hi <= quarter && ry + rx < 0.1 {
            up((1.0 + ry) / (1.0 - rx) * (1.0 + (ATAN[1] + 1.01) * U) - 1.0) + 1e-22
        } else {
            f64::INFINITY
        };
        let found = Self::new(exact, up(before + own), rel);
        match sign {
            Some(y) => found.flip(y.sign()),
            None => found,
        }
    }

    fn ln_of(self) -> Self {
        let c = self.computed();
        // The kernel does not use such a value
        if !(c.lo > 1.2e-13 && c.hi < 1.4e14 && self.x.lo > 0.0) {
            return Self::unknown();
        }
        let y = outward(self.x.lo.ln(), self.x.hi.ln());
        let before = up(self.err / c.lo);
        let before =
            if self.rel < 0.5 { before.min(up(self.rel / (1.0 - self.rel))) } else { before };
        let (from, to) = (c.lo.log2().floor() as i32 + 43, c.hi.log2().floor() as i32 + 43);
        let mut own = 0.0f64;
        for k in from..=to {
            // The size of the logarithm in this interval
            let (a, b) = (2f64.powi(k - 43).max(c.lo), 2f64.powi(k - 42).min(c.hi));
            own = own.max(LN[k as usize] * U * a.ln().abs().max(b.ln().abs()) * (1.0 + LIBRARY));
        }
        Self::new(y, up(before + own), f64::INFINITY)
    }

    /// `sinh(x)` and `e^x` for an exact argument that is not negative.
    fn sinh_exp_of(self) -> (Self, Self) {
        assert!(self.err == 0.0 && self.x.lo >= 0.0 && self.x.hi <= 25.0);
        let I { lo, hi } = self.x;
        let up = Self::new(outward(lo.exp(), hi.exp()), f64::INFINITY, EXP * U);
        let mut rel = 0.0f64;
        if lo < SINH_SMALL {
            rel = SINH * U;
        }
        if hi >= SINH_SMALL {
            // Half the difference of `e^x` and `e^-x`, whose errors weigh most for small `x`
            let x = lo.max(SINH_SMALL);
            rel = rel.max((EXP / x.tanh() + 1.0) * U * 1.000_001);
        }
        (Self::new(outward(lo.sinh(), hi.sinh()), f64::INFINITY, rel), up)
    }

    /// `e^x` and `e^-x`. The exact argument is the one for which the larger of both values is exact. It
    /// differs from `x` by less than the error of the function.
    fn exp_of(self) -> (Self, Self) {
        assert!(self.err == 0.0 && self.x.mag() <= 25.0);
        assert!(self.x.lo >= 0.0 || self.x.hi <= 0.0);
        let size = size(self.x);
        let (lo, hi) =
            (size.lo.exp() * (1.0 - EXP * U - LIBRARY), size.hi.exp() * (1.0 + EXP * U + LIBRARY));
        let large = Self::exact(I::new(lo, hi));
        let small = Self::new(outward(1.0 / hi, 1.0 / lo), f64::INFINITY, EXP_BOTH * U);
        if self.x.lo >= 0.0 { (large, small) } else { (small, large) }
    }
}
