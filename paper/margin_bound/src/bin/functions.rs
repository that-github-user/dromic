//! The largest errors of the elementary functions in single precision, from all their arguments.
//!
//! The functions of `simd/math32.rs` with one argument are compared with those of the C library in double
//! precision, whose errors are smaller by a factor of about `1e8`. The program prints the largest relative
//! errors in units of `2^-24`.

#[path = "../../../../rust/crates/dromic-core/src/simd/mod.rs"]
mod simd;

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use simd::math32::{atan_unit, exp_pair, ln, ln_ratio, sincos, sinh_exp};
use simd::single::{MixedKernel, SimdF32, SimdMixed, WIDEST_SINGLE, dispatch_mixed};

const U: f64 = 1.0 / (1u32 << 24) as f64;

#[derive(Copy, Clone, Debug)]
enum Function {
    Atan,
    Ln,
    ExpUp,
    ExpDown,
    ExpBoth,
    Sinh,
    Sin,
    Cos,
    /// The sine with its relative error.
    SinSmall,
    LnRatio,
}

struct Range {
    function: Function,
    from: u32,
    to: u32,
}

impl MixedKernel for Range {
    type Output = f64;

    #[inline(always)]
    fn run<S: SimdMixed>(self) -> f64 {
        let lanes = <S::Single as SimdF32>::LANES;
        let (mut x, mut y) = ([0.0f32; WIDEST_SINGLE], [0.0f32; WIDEST_SINGLE]);
        let mut worst = 0.0f64;
        let mut at = self.from;
        while at < self.to {
            for (i, x) in x.iter_mut().enumerate() {
                *x = f32::from_bits((at + i as u32).min(self.to - 1));
            }
            let v = S::Single::load(&x);
            let value = match self.function {
                Function::Atan => atan_unit(v),
                Function::Ln => ln(v),
                Function::ExpUp | Function::ExpBoth => exp_pair(v).0,
                Function::ExpDown => exp_pair(v).1,
                Function::Sinh => sinh_exp(v).0,
                Function::Sin | Function::SinSmall => sincos(v).0,
                Function::LnRatio => ln_ratio(v),
                Function::Cos => sincos(v).1,
            };
            value.store(&mut y);
            if let Function::ExpBoth = self.function {
                // The product of both values, which should be 1
                let mut z = [0.0f32; WIDEST_SINGLE];
                exp_pair(v).1.store(&mut z);
                for i in 0..lanes {
                    worst = worst.max((y[i] as f64 * z[i] as f64 - 1.0).abs());
                }
                at += lanes as u32;
                continue;
            }
            for i in 0..lanes {
                let x = x[i] as f64;
                let exact = match self.function {
                    Function::Atan => x.atan(),
                    Function::Ln => x.ln(),
                    Function::ExpUp | Function::ExpBoth => x.exp(),
                    Function::ExpDown => (-x).exp(),
                    Function::Sinh => x.sinh(),
                    Function::Sin | Function::SinSmall => x.sin(),
                    // Both sums are exact in double precision
                    Function::LnRatio => (2.0 * x / (1.0 - x)).ln_1p(),
                    Function::Cos => x.cos(),
                };
                let miss = (y[i] as f64 - exact).abs();
                let size = match self.function {
                    // The errors of the sine and of the cosine are absolute ones
                    Function::Sin | Function::Cos => 1.0,
                    _ => exact.abs(),
                };
                if miss > 0.0 {
                    worst = worst.max(miss / size);
                }
            }
            at += lanes as u32;
        }
        worst
    }
}

/// All numbers from `from` up to `to`, with both signs if `signs` is true.
fn largest(function: Function, from: f32, to: f32) -> f64 {
    let (first, last) = (from.to_bits(), to.to_bits());
    let step = 1u32 << 20;
    let (next, worst) = (AtomicU32::new(0), Mutex::new(0.0f64));
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, usize::from) {
            scope.spawn(|| {
                loop {
                    let from = first as u64 + next.fetch_add(1, Relaxed) as u64 * step as u64;
                    if from > last as u64 {
                        break;
                    }
                    let to = (from + step as u64).min(last as u64 + 1) as u32;
                    let e = dispatch_mixed(Range { function, from: from as u32, to });
                    let mut w = worst.lock().unwrap();
                    *w = w.max(e);
                }
            });
        }
    });
    worst.into_inner().unwrap() / U
}

fn main() {
    println!("{{");
    // Relative errors between neighboring powers of 2
    let atan = |k: i32| largest(Function::Atan, 2f32.powi(k), 2f32.powi(k + 1));
    let parts: Vec<String> = (-50..0).map(|k| format!("{:.3}", atan(k))).collect();
    println!(" \"atan_unit\": [{}],", parts.join(", "));
    let ln = |k: i32| {
        let (from, to) = (2f32.powi(k), 2f32.powi(k + 1));
        largest(Function::Ln, from, to)
    };
    let parts: Vec<String> = (-43..47).map(|k| format!("{:.3}", ln(k))).collect();
    println!(" \"ln\": [{}],", parts.join(", "));
    println!(" \"exp_up\": {:.3},", largest(Function::ExpUp, 1e-10, 25.0));
    println!(" \"exp_down\": {:.3},", largest(Function::ExpDown, 1e-10, 25.0));
    println!(" \"exp_both\": {:.3},", largest(Function::ExpBoth, 1e-10, 25.0));
    println!(" \"sinh_small\": {:.3},", largest(Function::Sinh, 1e-10, 0.34));
    println!(" \"sin\": {:.3},", largest(Function::Sin, 1e-10, 6.4));
    println!(" \"cos\": {:.3},", largest(Function::Cos, 1e-10, 6.4));
    println!(" \"sin_small\": {:.3},", largest(Function::SinSmall, 1e-10, 0.786));
    println!(" \"ln_ratio\": {:.3}", largest(Function::LnRatio, 1e-10, 0.999_999_94));
    println!("}}");
}
