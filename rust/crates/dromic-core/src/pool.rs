//! Lazy fork-safe Rayon execution options and cached custom-thread pool dispatch.
//!
//! Critical invariant: when `threads == Some(1)`, `!parallel`, or `n < parallel_threshold`,
//! work executes inline on the calling thread **without initializing Rayon**. This keeps
//! `os.fork()` safe in single-threaded callers and eliminates pool-init latency on tiny batches.
//!
//! # Example
//!
//! ```
//! use dromic_core::pool::ExecOpts;
//!
//! assert!(!ExecOpts::SERIAL.should_parallelize(1_000_000));
//! let opts = ExecOpts::default();
//! assert!(!opts.should_parallelize(16));
//! ```

#[cfg(feature = "rayon")]
use std::collections::HashMap;
#[cfg(feature = "rayon")]
use std::sync::{Arc, Mutex, OnceLock};

/// Execution policy for batch, matrix, table, and spatial kernels.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExecOpts {
    /// Enable multi-core Rayon execution when `n >= parallel_threshold`.
    pub parallel: bool,
    /// Minimum work item count required before parallel dispatch.
    pub parallel_threshold: usize,
    /// Optional explicit worker thread count (`Some(1)` forces inline serial execution;
    /// `None` uses the global Rayon thread pool when parallel).
    pub threads: Option<usize>,
}

impl Default for ExecOpts {
    #[inline]
    fn default() -> Self {
        Self {
            parallel: true,
            parallel_threshold: 512,
            threads: None,
        }
    }
}

impl ExecOpts {
    /// Strictly inline single-threaded execution (never touches Rayon).
    pub const SERIAL: Self = Self {
        parallel: false,
        parallel_threshold: usize::MAX,
        threads: Some(1),
    };

    /// Return `true` iff `n` work items should execute in parallel under these options.
    #[inline]
    pub fn should_parallelize(self, n: usize) -> bool {
        #[cfg(feature = "rayon")]
        {
            self.parallel && n >= self.parallel_threshold && self.threads != Some(1)
        }
        #[cfg(not(feature = "rayon"))]
        {
            let _ = n;
            false
        }
    }
}

#[cfg(feature = "rayon")]
static CUSTOM_POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();

#[cfg(feature = "rayon")]
fn max_custom_threads() -> usize {
    std::thread::available_parallelism()
        .map(|p| p.get().saturating_mul(2))
        .unwrap_or(2)
        .max(1)
}

#[cfg(feature = "rayon")]
fn get_or_create_pool(threads: usize) -> Option<Arc<rayon::ThreadPool>> {
    let clamped = threads.clamp(1, max_custom_threads());
    if clamped <= 1 {
        return None;
    }
    let map_lock = CUSTOM_POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let guard = map_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pool) = guard.get(&clamped) {
            return Some(Arc::clone(pool));
        }
    }
    let built = rayon::ThreadPoolBuilder::new()
        .num_threads(clamped)
        .thread_name(move |idx| format!("dromic-t{clamped}-{idx}"))
        .build()
        .ok()
        .map(Arc::new)?;
    let mut guard = map_lock.lock().unwrap_or_else(|e| e.into_inner());
    let entry = guard.entry(clamped).or_insert_with(|| Arc::clone(&built));
    Some(Arc::clone(entry))
}

/// Compute an L1/L2-friendly tile size aligned to `align` (always `>= align.max(1)`).
///
/// Aligning every chunk boundary to a multiple of `max(S::LANES, 8)` ensures every item
/// executes in the exact same SIMD lane in both 1T and MT, guaranteeing `0-ULP` `1T == MT`
/// determinism on the same host ISA.
#[inline]
pub fn compute_tile_size(n: usize, align: usize, n_threads: usize) -> usize {
    let a = align.max(8);
    let nt = n_threads.max(1);
    let min_tile = if n >= 65_536 { 2_048 } else { 256 };
    let target = (n / (4 * nt)).clamp(min_tile, 16_384);
    let rounded = target.div_ceil(a) * a;
    rounded.max(a)
}

/// Execute `f(is_parallel, n_threads)` inline if serial, on the global Rayon pool if
/// `opts.threads == None`, or inside a lazily cached custom-size Rayon pool if
/// `opts.threads == Some(k)` (`k > 1`).
///
/// Never initializes Rayon when `!opts.should_parallelize(n)`.
#[inline]
pub fn run_with_opts<R: Send>(
    n: usize,
    opts: ExecOpts,
    f: impl FnOnce(bool, usize) -> R + Send,
) -> R {
    if !opts.should_parallelize(n) {
        return f(false, 1);
    }
    #[cfg(feature = "rayon")]
    {
        match opts.threads {
            None => {
                let nt = rayon::current_num_threads();
                if nt <= 1 { f(false, 1) } else { f(true, nt) }
            }
            Some(k) => {
                if let Some(pool) = get_or_create_pool(k) {
                    let nt = pool.current_num_threads();
                    pool.install(|| f(true, nt))
                } else {
                    f(false, 1)
                }
            }
        }
    }
    #[cfg(not(feature = "rayon"))]
    {
        f(false, 1)
    }
}

/// Execute a range-chunked kernel `f(lo, hi)` over `0..n` with alignment `align`.
///
/// Guarantees every chunk start `lo` is a multiple of `align.max(8)` so SIMD lane
/// alignment is identical between serial and parallel execution.
#[inline]
pub fn for_each_aligned_chunk(
    n: usize,
    align: usize,
    opts: ExecOpts,
    f: impl Fn(usize, usize) + Sync + Send,
) {
    if n == 0 {
        return;
    }
    run_with_opts(n, opts, |is_par, nt| {
        if !is_par {
            f(0, n);
            return;
        }
        #[cfg(feature = "rayon")]
        {
            use rayon::prelude::*;
            let tile = compute_tile_size(n, align, nt);
            let n_chunks = n.div_ceil(tile);
            if n_chunks <= 1 {
                f(0, n);
                return;
            }
            (0..n_chunks).into_par_iter().for_each(|c| {
                let lo = c * tile;
                let hi = (lo + tile).min(n);
                f(lo, hi);
            });
        }
        #[cfg(not(feature = "rayon"))]
        {
            let _ = (align, nt);
            f(0, n);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serial_never_parallelizes() {
        assert!(!ExecOpts::SERIAL.should_parallelize(1_000_000));
        let opts = ExecOpts {
            parallel: true,
            parallel_threshold: 512,
            threads: Some(1),
        };
        assert!(!opts.should_parallelize(1_000_000));
        let ran_par = run_with_opts(10_000, opts, |is_par, nt| (is_par, nt));
        assert_eq!(ran_par, (false, 1));
    }

    #[test]
    fn tile_alignment_is_multiple_of_8() {
        for n in [1, 100, 1_000, 50_000, 10_000_000] {
            for align in [1, 2, 4, 8] {
                let t = compute_tile_size(n, align, 16);
                assert_eq!(t % 8, 0);
                assert!(t >= align);
            }
        }
    }

    #[test]
    fn custom_thread_pool_executes() {
        let opts = ExecOpts {
            parallel: true,
            parallel_threshold: 8,
            threads: Some(2),
        };
        let sum: usize = run_with_opts(100, opts, |is_par, _nt| {
            #[cfg(feature = "rayon")]
            if is_par {
                use rayon::prelude::*;
                return (0..100).into_par_iter().sum();
            }
            let _ = is_par;
            (0..100).sum()
        });
        assert_eq!(sum, 4950);
    }
}
