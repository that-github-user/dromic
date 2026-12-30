//! Plain numbers in the place of [`super::near::Near`]: single precision as in the kernels, and double
//! precision for the exact numbers. Random lines show whether the bounds of the errors hold.

use std::ops::{Add, Div, Mul, Neg, Sub};

use margin_bound::{Function, value};

use crate::simd::single::SimdF32;

pub trait Number:
    Copy
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    fn constant(v: f32) -> Self;
    fn get(self) -> f64;
    fn fused(self, b: Self, c: Self) -> Self;
    fn root(self) -> Self;
    fn whole(self) -> Self;
    fn below(self) -> Self;
    fn minus(self) -> bool;
    fn call(self, function: Function) -> (Self, Self);
}

impl Number for f32 {
    fn constant(v: f32) -> f32 {
        v
    }
    fn get(self) -> f64 {
        self as f64
    }
    fn fused(self, b: f32, c: f32) -> f32 {
        self.mul_add(b, c)
    }
    fn root(self) -> f32 {
        self.sqrt()
    }
    fn whole(self) -> f32 {
        self.round_ties_even()
    }
    fn below(self) -> f32 {
        self.floor()
    }
    fn minus(self) -> bool {
        self.is_sign_negative()
    }
    fn call(self, function: Function) -> (f32, f32) {
        value(function, self)
    }
}

thread_local! {
    /// The constants of the ellipsoid in double precision.
    pub static CONSTANTS: std::cell::RefCell<Vec<f64>> = const { std::cell::RefCell::new(Vec::new()) };
}

impl Number for f64 {
    /// The number for which a constant stands. Every constant that is no short dyadic fraction has to be in
    /// the list, and has to be rounded correctly.
    fn constant(v: f32) -> f64 {
        let x = v as f64;
        if (x * 4096.0).fract() == 0.0 || x.abs() <= 1.1e-9 {
            return x;
        }
        let (pi, third) = (std::f64::consts::PI, 1.0 / 3.0);
        let known = [
            pi,
            0.5 * pi,
            2.0 * pi,
            1.0 / pi,
            0.5 / pi,
            third,
            0.5 * third,
            0.25 * third,
            2.0 * third,
            0.2,
            0.05 * 0.5 * third,
            0.125 * third,
            0.05,
        ];
        let near = |c: &f64| (x.abs() - c).abs() <= 1.001 / (1u32 << 24) as f64 * x.abs();
        let found = known.iter().copied().find(near);
        let found = found.or_else(|| CONSTANTS.with_borrow(|list| list.iter().copied().find(near)));
        found
            .unwrap_or_else(|| {
                // Constants that only the first estimate of a place uses, and margins
                let free = NODE.iter().chain(&CLOSE).any(|&c| c == v.abs());
                assert!(free, "unknown constant {v}");
                x.abs()
            })
            .copysign(x)
    }
    fn get(self) -> f64 {
        self
    }
    fn fused(self, b: f64, c: f64) -> f64 {
        self.mul_add(b, c)
    }
    fn root(self) -> f64 {
        self.sqrt()
    }
    fn whole(self) -> f64 {
        self.round_ties_even()
    }
    fn below(self) -> f64 {
        self.floor()
    }
    fn minus(self) -> bool {
        self.is_sign_negative()
    }
    fn call(self, function: Function) -> (f64, f64) {
        match function {
            Function::Atan => (self.atan(), 0.0),
            Function::Ln => (self.ln(), 0.0),
            Function::ExpPair => (self.exp(), (-self).exp()),
            Function::SinhExp => (self.sinh(), self.exp()),
            Function::Sincos => self.sin_cos(),
        }
    }
}

const CLOSE: [f32; 2] = [1e-4, 0.085];
const NODE: [f32; 5] = [6.931_557_7e-1, 2.495_157_3e-1, 8.930_547e-2, 3.684_503_6e-2, 8.846_079e-3];

#[derive(Copy, Clone, Debug)]
pub struct Plain<T>(pub T);

macro_rules! operator {
    ($($name:ident $method:ident),*) => {
        $(impl<T: Number> $name for Plain<T> {
            type Output = Self;
            fn $method(self, o: Self) -> Self {
                Self($name::$method(self.0, o.0))
            }
        })*
    };
}
operator!(Add add, Sub sub, Mul mul, Div div);

impl<T: Number> Neg for Plain<T> {
    type Output = Self;
    fn neg(self) -> Self {
        Self(-self.0)
    }
}

impl<T: Number> SimdF32 for Plain<T> {
    type Mask = bool;
    type Index = ();

    fn splat(v: f32) -> Self {
        Self(T::constant(v))
    }
    fn abs(self) -> Self {
        if self.0.minus() { -self } else { self }
    }
    fn sqrt(self) -> Self {
        Self(self.0.root())
    }
    fn fma(self, b: Self, c: Self) -> Self {
        Self(self.0.fused(b.0, c.0))
    }
    fn fnmadd(self, b: Self, c: Self) -> Self {
        Self((-self.0).fused(b.0, c.0))
    }
    fn fmsub(self, b: Self, c: Self) -> Self {
        Self(self.0.fused(b.0, -c.0))
    }
    fn min(self, o: Self) -> Self {
        if self.0 < o.0 { self } else { o }
    }
    fn max(self, o: Self) -> Self {
        if self.0 > o.0 { self } else { o }
    }
    fn round(self) -> Self {
        Self(self.0.whole())
    }
    fn floor(self) -> Self {
        Self(self.0.below())
    }
    fn ceil(self) -> Self {
        Self(-(-self.0).below())
    }
    fn sign(self) -> Self {
        let zero = Self::splat(0.0);
        if self.0.minus() { -zero } else { zero }
    }
    fn flip(self, sign: Self) -> Self {
        if sign.0.minus() { -self } else { self }
    }
    fn cmp_eq(self, o: Self) -> bool {
        self.0 == o.0
    }
    fn cmp_lt(self, o: Self) -> bool {
        self.0 < o.0
    }
    fn cmp_le(self, o: Self) -> bool {
        self.0 <= o.0
    }
    fn and(a: bool, b: bool) -> bool {
        a & b
    }
    fn or(a: bool, b: bool) -> bool {
        a | b
    }
    fn xor(a: bool, b: bool) -> bool {
        a ^ b
    }
    fn not(a: bool) -> bool {
        !a
    }
    fn any(mask: bool) -> bool {
        mask
    }
    fn select(mask: bool, t: Self, f: Self) -> Self {
        if mask { t } else { f }
    }
    fn pick(two: [Self; 2], (): ()) -> Self {
        two[0]
    }

    fn atan_unit(self) -> Self {
        Self(self.0.call(Function::Atan).0)
    }
    /// The same operations as in `math32.rs`.
    fn angle(self, x: Self, up: bool, right: bool) -> Self {
        let y = self;
        let first = |y: Self, x: Self| {
            let steep = x.0 < y.0;
            let r = (y.min(x) / y.max(x)).atan_unit();
            if steep { Self::splat(std::f32::consts::FRAC_PI_2) - r } else { r }
        };
        if right {
            return first(y.abs(), x).copysign(y);
        }
        if up {
            let r = first(y, x.abs());
            return if x.0 < Self::splat(0.0).0 {
                Self::splat(std::f32::consts::PI) - r
            } else {
                r
            };
        }
        first(y, x)
    }
    fn ln(self) -> Self {
        Self(self.0.call(Function::Ln).0)
    }
    fn exp_pair(self) -> (Self, Self) {
        let (a, b) = self.0.call(Function::ExpPair);
        (Self(a), Self(b))
    }
    fn sinh_exp(self) -> (Self, Self) {
        let (a, b) = self.0.call(Function::SinhExp);
        (Self(a), Self(b))
    }
    fn sincos(self) -> (Self, Self) {
        let (a, b) = self.0.call(Function::Sincos);
        (Self(a), Self(b))
    }
}
