//! Functions whose results come with their slopes, for whole lists.

#[cfg(feature = "rayon")]
use crate::pool::compute_tile_size;
use crate::pool::{ExecOpts, run_with_opts};
use crate::simd::{SimdF64, SimdKernel, dispatch};

/// Largest number of lanes.
const LANES: usize = 8;

/// A function with `K` arguments and `N` results, first its values and then their slopes.
pub(crate) trait WithSlopes<const K: usize, const N: usize>: Sync {
    /// The results in all lanes, and the lanes in which the values and the slopes are right.
    fn lanes<S: SimdF64>(&self, x: [S; K]) -> ([S; N], [S::Mask; 2]);

    /// Replaces the values, the slopes, or both in the results for one element if they are not
    /// `right`.
    fn finish(&self, x: [f64; K], right: [bool; 2], results: &mut [f64; N]);
}

/// A part of a list.
struct Tile<'a, F, const K: usize, const N: usize> {
    function: &'a F,
    x: [&'a [f64]; K],
    out: [&'a mut [f64]; N],
    /// Whether the whole list has one element. Like in the lists without slopes, scalar functions
    /// compute its values.
    alone: bool,
}

impl<F: WithSlopes<K, N>, const K: usize, const N: usize> SimdKernel for Tile<'_, F, K, N> {
    type Output = ();

    #[inline(always)]
    fn run<S: SimdF64>(mut self) {
        let n = self.out[0].len();
        let mut at = 0;
        while at < n {
            let count = S::LANES.min(n - at);
            let full = count == S::LANES;
            let mut x = [S::splat(0.0); K];
            let mut i = 0;
            while i < K {
                x[i] = if full {
                    S::load_unaligned(&self.x[i][at..])
                } else {
                    // Lanes to spare repeat an element
                    let mut last = [self.x[i][at]; LANES];
                    last[..count].copy_from_slice(&self.x[i][at..at + count]);
                    S::load_unaligned(&last)
                };
                i += 1;
            }
            let (results, right) = self.function.lanes(x);
            let mut i = 0;
            while i < N {
                if full {
                    results[i].store_unaligned(&mut self.out[i][at..]);
                } else {
                    let mut last = [0.0; LANES];
                    results[i].store_unaligned(&mut last);
                    self.out[i][at..n].copy_from_slice(&last[..count]);
                }
                i += 1;
            }
            let values = if self.alone { 0 } else { S::bitmask(right[0]) };
            let slopes = S::bitmask(right[1]);
            let mut left = !(values & slopes) & ((1 << count) - 1);
            while left != 0 {
                let lane = left.trailing_zeros();
                let right = [values, slopes].map(|lanes| lanes >> lane & 1 == 1);
                self.finish(at + lane as usize, right);
                left &= left - 1;
            }
            at += count;
        }
    }
}

impl<F: WithSlopes<K, N>, const K: usize, const N: usize> Tile<'_, F, K, N> {
    #[inline(never)]
    fn finish(&mut self, place: usize, right: [bool; 2]) {
        let mut results = core::array::from_fn(|i| self.out[i][place]);
        let x = self.x.map(|x| x[place]);
        self.function.finish(x, right, &mut results);
        for (out, result) in self.out.iter_mut().zip(results) {
            out[place] = result;
        }
    }
}

/// Evaluates a function for all elements that the slices have in common.
pub(crate) fn evaluate<F: WithSlopes<K, N>, const K: usize, const N: usize>(
    function: &F,
    x: [&[f64]; K],
    out: [&mut [f64]; N],
    opts: ExecOpts,
) {
    let n = common(x, &out);
    for_tiles(n, out, opts, |from, out| {
        dispatch(Tile {
            function,
            x: x.map(|x| &x[from..from + out[0].len()]),
            out,
            alone: n == 1,
        });
    });
}

/// The first lane of each number.
#[inline(always)]
pub(crate) fn first<S: SimdF64, const N: usize>(x: [S; N]) -> [f64; N] {
    let mut found = [0.0; N];
    let mut i = 0;
    while i < N {
        let mut lanes = [0.0; LANES];
        x[i].store_unaligned(&mut lanes);
        found[i] = lanes[0];
        i += 1;
    }
    found
}

/// The number of elements that all slices have.
pub(crate) fn common<const K: usize, const N: usize>(
    x: [&[f64]; K],
    out: &[&mut [f64]; N],
) -> usize {
    let n = x.iter().fold(usize::MAX, |n, x| n.min(x.len()));
    out.iter().fold(n, |n, out| n.min(out.len()))
}

/// Calls `solve` for parts of the first `n` results, on all processors that `opts` allows.
///
/// The first argument of `solve` is the place where the part begins.
pub(crate) fn for_tiles<const N: usize>(
    n: usize,
    out: [&mut [f64]; N],
    opts: ExecOpts,
    solve: impl Fn(usize, [&mut [f64]; N]) + Sync,
) {
    if n == 0 {
        return;
    }
    let out = out.map(|out| &mut out[..n]);
    run_with_opts(n, opts, |is_par, nt| {
        #[cfg(feature = "rayon")]
        if is_par {
            use rayon::prelude::*;
            let tile = compute_tile_size(n, LANES, nt);
            let mut tiles = out.map(|out| out.chunks_mut(tile));
            let parts: Vec<_> = (0..n)
                .step_by(tile)
                .map(|from| (from, tiles.each_mut().map(|x| x.next().unwrap_or(&mut []))))
                .collect();
            return parts
                .into_par_iter()
                .for_each(|(from, out)| solve(from, out));
        }
        let _ = (is_par, nt);
        solve(0, out);
    });
}

/// [`evaluate`] on one thread and on a given instruction set, or with single lanes if this processor
/// does not have it.
#[cfg(test)]
pub(crate) fn evaluate_on<F: WithSlopes<K, N>, const K: usize, const N: usize>(
    isa: crate::simd::CpuIsa,
    function: &F,
    x: [&[f64]; K],
    out: [&mut [f64]; N],
) {
    let n = common(x, &out);
    if n > 0 {
        let tile = Tile {
            function,
            x: x.map(|x| &x[..n]),
            out: out.map(|out| &mut out[..n]),
            alone: n == 1,
        };
        crate::simd::dispatch_isa(isa, tile);
    }
}
