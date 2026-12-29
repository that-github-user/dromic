//! Applies a function of vectors to single arguments and to lists of them.

use crate::pool::{ExecOpts, run_with_opts};
use crate::simd::{SimdF64, SimdKernel, dispatch, dispatch_single};

/// Largest number of lanes of a vector.
const WIDEST: usize = 8;

/// A function of `N` numbers with `M` results.
///
/// The results of a lane do not depend on the other lanes. Therefore single calls and lists agree bit
/// for bit.
pub(crate) trait Lanes<const N: usize, const M: usize>: Copy + Sync {
    /// The results, and the lanes that have them.
    fn run<S: SimdF64>(&self, x: &[S; N]) -> ([S; M], S::Mask);

    /// The results for a lane that [`Lanes::run`] leaves over.
    fn rest(&self, x: [f64; N]) -> [f64; M];
}

/// [`Lanes::run`] for one set of arguments.
struct Attempt<F, const N: usize, const M: usize>(F, [f64; N]);

impl<F: Lanes<N, M>, const N: usize, const M: usize> SimdKernel for Attempt<F, N, M> {
    type Output = Option<[f64; M]>;

    #[inline(always)]
    fn run<S: SimdF64>(self) -> Self::Output {
        let mut x = [S::splat(0.0); N];
        let mut i = 0;
        while i < N {
            x[i] = S::splat(self.1[i]);
            i += 1;
        }
        let (y, good) = self.0.run(&x);
        if !S::all_true(good) {
            return None;
        }
        let mut out = [0.0; M];
        let mut lanes = [0.0; WIDEST];
        i = 0;
        while i < M {
            y[i].store_unaligned(&mut lanes);
            out[i] = lanes[0];
            i += 1;
        }
        Some(out)
    }
}

/// The results of [`Lanes::run`] for one set of arguments, if it has any.
#[inline]
pub(crate) fn attempt<F: Lanes<N, M>, const N: usize, const M: usize>(
    f: F,
    x: [f64; N],
) -> Option<[f64; M]> {
    dispatch_single(Attempt(f, x))
}

/// The results for one set of arguments.
#[inline]
pub(crate) fn single<F: Lanes<N, M>, const N: usize, const M: usize>(
    f: F,
    x: [f64; N],
) -> [f64; M] {
    attempt(f, x).unwrap_or_else(|| f.rest(x))
}

/// Lists of the same length.
struct Lists<'a, F, const N: usize, const M: usize> {
    f: F,
    x: [&'a [f64]; N],
    y: [&'a mut [f64]; M],
    n: usize,
}

impl<F: Lanes<N, M>, const N: usize, const M: usize> SimdKernel for Lists<'_, F, N, M> {
    type Output = ();

    #[inline(always)]
    fn run<S: SimdF64>(self) {
        let Self { f, x, y, n } = self;
        let mut at = 0;
        while at < n {
            let count = (n - at).min(S::LANES);
            let mut from = [S::splat(0.0); N];
            let mut i = 0;
            while i < N {
                from[i] = if count == S::LANES {
                    S::load_unaligned(&x[i][at..])
                } else {
                    // The lanes behind the end repeat the last one
                    let mut lanes = [x[i][n - 1]; WIDEST];
                    lanes[..count].copy_from_slice(&x[i][at..n]);
                    S::load_unaligned(&lanes)
                };
                i += 1;
            }
            let (to, good) = f.run(&from);
            i = 0;
            while i < M {
                if count == S::LANES {
                    to[i].store_unaligned(&mut y[i][at..]);
                } else {
                    let mut lanes = [0.0; WIDEST];
                    to[i].store_unaligned(&mut lanes);
                    y[i][at..n].copy_from_slice(&lanes[..count]);
                }
                i += 1;
            }
            let mut left = !S::bitmask(good) & ((1 << count) - 1);
            while left != 0 {
                let j = at + left.trailing_zeros() as usize;
                left &= left - 1;
                let mut one = [0.0; N];
                i = 0;
                while i < N {
                    one[i] = x[i][j];
                    i += 1;
                }
                let other = f.rest(one);
                i = 0;
                while i < M {
                    y[i][j] = other[i];
                    i += 1;
                }
            }
            at += count;
        }
    }
}

/// The results for the first `n` elements of all lists, on several threads if the options say so.
pub(crate) fn map<F: Lanes<N, M>, const N: usize, const M: usize>(
    f: F,
    x: [&[f64]; N],
    y: [&mut [f64]; M],
    opts: ExecOpts,
) {
    in_parts(x, y, opts, |x, y| {
        let n = x[0].len();
        dispatch(Lists { f, x, y, n });
    });
}

/// Calls `run` for parts of the lists, on several threads if the options say so. All lists of a part have
/// the same length.
pub(crate) fn in_parts<const N: usize, const M: usize>(
    x: [&[f64]; N],
    mut y: [&mut [f64]; M],
    opts: ExecOpts,
    run: impl Fn([&[f64]; N], [&mut [f64]; M]) + Sync + Send,
) {
    let n = x.iter().map(|x| x.len());
    let n = n.chain(y.iter().map(|y| y.len())).min().unwrap_or(0);
    if n == 0 {
        return;
    }
    let x = x.map(|x| &x[..n]);
    run_with_opts(n, opts, |parallel, threads| {
        #[cfg(feature = "rayon")]
        if parallel {
            use rayon::prelude::*;
            let size = (n / (4 * threads.max(1))).clamp(64, 4096).div_ceil(8) * 8;
            let mut parts = std::vec::Vec::with_capacity(n.div_ceil(size));
            let mut left = y.each_mut().map(|y| &mut y[..n]);
            for at in (0..n).step_by(size) {
                let end = (at + size).min(n);
                let part = left.each_mut().map(|y| {
                    let (part, rest) = core::mem::take(y).split_at_mut(end - at);
                    *y = rest;
                    part
                });
                parts.push((x.map(|x| &x[at..end]), part));
            }
            parts.into_par_iter().for_each(|(x, y)| run(x, y));
            return;
        }
        let _ = (parallel, threads);
        run(x, y.each_mut().map(|y| &mut y[..n]));
    });
}

#[cfg(test)]
pub(super) mod testing {
    use std::vec::Vec;

    use super::*;
    use crate::simd::{CpuIsa, dispatch_isa};

    /// Random numbers.
    pub(in crate::geometry) struct Random(pub(in crate::geometry) u64);

    impl Random {
        /// Between two numbers.
        pub(in crate::geometry) fn between(&mut self, from: f64, to: f64) -> f64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let u = ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64;
            from + (to - from) * u
        }

        /// A point anywhere for even `i`, and at most `near` degrees from another one otherwise.
        pub(in crate::geometry) fn point(&mut self, i: usize, center: [f64; 2]) -> [f64; 2] {
            let near = [180.0, 5.0, 180.0, 0.05, 180.0, 1e-4][i % 6];
            if i.is_multiple_of(2) {
                return [self.between(-90.0, 90.0), self.between(-180.0, 180.0)];
            }
            [
                (center[0] + self.between(-near, near)).clamp(-90.0, 90.0),
                center[1] + self.between(-near, near),
            ]
        }
    }

    /// The results for a list. They have to be the same for all instruction sets, for every length of
    /// the list, and for single arguments.
    pub(in crate::geometry) fn everywhere<F: Lanes<N, M>, const N: usize, const M: usize>(
        f: F,
        x: &[[f64; N]],
    ) -> Vec<[f64; M]> {
        let one: Vec<[f64; M]> = x.iter().map(|x| single(f, *x)).collect();
        for isa in [
            CpuIsa::Scalar,
            CpuIsa::Neon,
            CpuIsa::Avx2Fma,
            CpuIsa::Avx512,
        ] {
            for start in [0, 3, x.len().saturating_sub(5)] {
                let x = &x[start.min(x.len())..];
                let from: [Vec<f64>; N] =
                    core::array::from_fn(|i| x.iter().map(|x| x[i]).collect());
                let mut to: [Vec<f64>; M] = core::array::from_fn(|_| std::vec![0.0; x.len()]);
                dispatch_isa(
                    isa,
                    Lists {
                        f,
                        x: from.each_ref().map(|x| &x[..]),
                        y: to.each_mut().map(|y| &mut y[..]),
                        n: x.len(),
                    },
                );
                for (j, x) in x.iter().enumerate() {
                    for (i, to) in to.iter().enumerate() {
                        let (a, b) = (to[j], one[start + j][i]);
                        assert!(
                            a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(),
                            "{isa:?}, {x:?}: {a:e} and {b:e}"
                        );
                    }
                }
            }
        }
        one
    }
}
