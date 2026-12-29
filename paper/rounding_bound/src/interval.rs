//! Interval arithmetic with outward rounding. Every operation of the computer has a relative error of
//! at most `2^-53`, so that a margin of twice as much contains the exact result.

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct I {
    pub lo: f64,
    pub hi: f64,
}

/// More than two rounding errors, relative and absolute.
const WIDE: f64 = 2.3e-16;
const TINY: f64 = 1e-323;

#[inline(always)]
pub fn down(x: f64) -> f64 {
    x - (x.abs() * WIDE + TINY)
}

#[inline(always)]
pub fn up(x: f64) -> f64 {
    x + (x.abs() * WIDE + TINY)
}

impl I {
    pub const ZERO: I = I { lo: 0.0, hi: 0.0 };
    pub const ONE: I = I { lo: 1.0, hi: 1.0 };

    #[inline(always)]
    pub fn new(lo: f64, hi: f64) -> I {
        I { lo, hi }
    }
    #[inline(always)]
    pub fn point(x: f64) -> I {
        I { lo: x, hi: x }
    }
    #[inline(always)]
    pub fn around(e: f64) -> I {
        I { lo: -e, hi: e }
    }
    #[inline(always)]
    pub fn is_zero(self) -> bool {
        self.lo == 0.0 && self.hi == 0.0
    }
    #[inline(always)]
    pub fn mag(self) -> f64 {
        self.lo.abs().max(self.hi.abs())
    }
    /// Smallest absolute value.
    #[inline(always)]
    pub fn mig(self) -> f64 {
        if self.lo > 0.0 {
            self.lo
        } else if self.hi < 0.0 {
            -self.hi
        } else {
            0.0
        }
    }
    #[inline(always)]
    pub fn mid(self) -> f64 {
        0.5 * (self.lo + self.hi)
    }
    #[inline(always)]
    pub fn width(self) -> f64 {
        self.hi - self.lo
    }
    #[inline(always)]
    pub fn neg(self) -> I {
        I { lo: -self.hi, hi: -self.lo }
    }
    #[inline(always)]
    pub fn add(self, o: I) -> I {
        if o.is_zero() {
            return self;
        }
        if self.is_zero() {
            return o;
        }
        let (mut lo, mut hi) = (down(self.lo + o.lo), up(self.hi + o.hi));
        if self.lo >= 0.0 && o.lo >= 0.0 {
            lo = lo.max(0.0);
        }
        if self.hi <= 0.0 && o.hi <= 0.0 {
            hi = hi.min(0.0);
        }
        I { lo, hi }
    }
    #[inline(always)]
    pub fn sub(self, o: I) -> I {
        self.add(o.neg())
    }
    #[inline(always)]
    pub fn mul(self, o: I) -> I {
        if self.is_zero() || o.is_zero() {
            return I::ZERO;
        }
        if self == I::ONE {
            return o;
        }
        if o == I::ONE {
            return self;
        }
        if self.lo >= 0.0 && o.lo >= 0.0 {
            return I { lo: down(self.lo * o.lo).max(0.0), hi: up(self.hi * o.hi) };
        }
        let (a, b, c, d) = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi);
        let (mut lo, mut hi) = (a.min(b).min(c.min(d)), a.max(b).max(c.max(d)));
        // The sign is certain if no factor changes it
        lo = if lo >= 0.0 { down(lo).max(0.0) } else { down(lo) };
        hi = if hi <= 0.0 { up(hi).min(0.0) } else { up(hi) };
        I { lo, hi }
    }
    /// The quotient, for a divisor that is not zero.
    #[inline(always)]
    pub fn div(self, o: I) -> I {
        if self.is_zero() {
            return I::ZERO;
        }
        let (a, b, c, d) = (self.lo / o.lo, self.lo / o.hi, self.hi / o.lo, self.hi / o.hi);
        I { lo: down(a.min(b).min(c.min(d))), hi: up(a.max(b).max(c.max(d))) }
    }
    #[inline(always)]
    pub fn sqrt(self) -> I {
        I { lo: down(self.lo.max(0.0).sqrt()).max(0.0), hi: up(self.hi.sqrt()) }
    }
    #[inline(always)]
    pub fn square(self) -> I {
        let (a, b) = (self.mig(), self.mag());
        I { lo: down(a * a).max(0.0), hi: up(b * b) }
    }
    #[inline(always)]
    pub fn hull(self, o: I) -> I {
        I { lo: self.lo.min(o.lo), hi: self.hi.max(o.hi) }
    }
    /// The common part of two intervals that contain the same number, if they have one.
    #[inline(always)]
    pub fn meet(self, o: I) -> Option<I> {
        let r = I { lo: self.lo.max(o.lo), hi: self.hi.min(o.hi) };
        (r.lo <= r.hi).then_some(r)
    }
    #[inline(always)]
    pub fn wider(self, e: f64) -> I {
        if e == 0.0 { self } else { I { lo: down(self.lo - e), hi: up(self.hi + e) } }
    }
    /// The results of rounding numbers of the interval, and everything between them and the numbers.
    #[inline(always)]
    pub fn rounded(self) -> I {
        I {
            lo: if self.lo >= 0.0 { down(self.lo).max(0.0) } else { down(self.lo) },
            hi: if self.hi <= 0.0 { up(self.hi).min(0.0) } else { up(self.hi) },
        }
    }
    #[inline(always)]
    pub fn has(self, x: f64) -> bool {
        self.lo <= x && x <= self.hi
    }
}

/// Half a unit in the last place of the largest double in the interval, which bounds the rounding
/// error of every result in it.
#[inline(always)]
pub fn half_ulp(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7FF0_0000_0000_0000) * 1.110_223_024_625_156_5e-16 + 5e-324
}
