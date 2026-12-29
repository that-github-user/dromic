//! Runtime-dispatched multi-ISA SIMD abstraction (`AVX-512` / `AVX2+FMA` / `NEON` / `Scalar`).
//!
//! All batch transcendental, rhumb, geodesic, and spatial kernels are monomorphized over
//! [`SimdF64`] and invoked through [`dispatch`], which caches the active host ISA in an
//! `AtomicU8` once at startup (honoring `DROMIC_SIMD=scalar|neon|avx2|avx512` when supported
//! by the host).
//!
//! # Example
//!
//! ```
//! use dromic_core::simd::{CpuIsa, active_isa, host_supports};
//!
//! let isa = active_isa();
//! assert!(host_supports(isa));
//! assert!(host_supports(CpuIsa::Scalar));
//! assert!(!isa.as_str().is_empty());
//! ```

mod arch;
pub mod math;
pub(crate) mod math32;
pub(crate) mod single;

use core::sync::atomic::{AtomicU8, Ordering};

/// Runtime-selected SIMD instruction set architecture.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum CpuIsa {
    /// Portable 1-lane IEEE 754 scalar fallback.
    Scalar = 0,
    /// AArch64 128-bit NEON (`float64x2_t`, 2 lanes).
    Neon = 1,
    /// x86_64 256-bit AVX2 + FMA (`__m256d`, 4 lanes).
    Avx2Fma = 2,
    /// x86_64 512-bit AVX-512F + DQ (`__m512d`, 8 lanes).
    Avx512 = 3,
}

impl CpuIsa {
    /// Human-readable canonical ISA name.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Neon => "neon",
            Self::Avx2Fma => "avx2+fma",
            Self::Avx512 => "avx512",
        }
    }

    #[inline]
    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Neon,
            2 => Self::Avx2Fma,
            3 => Self::Avx512,
            _ => Self::Scalar,
        }
    }
}

const ISA_UNINIT: u8 = u8::MAX;
static ACTIVE_ISA: AtomicU8 = AtomicU8::new(ISA_UNINIT);

/// Returns `true` if the host CPU supports running `isa` kernels safely.
#[inline]
pub fn host_supports(isa: CpuIsa) -> bool {
    match isa {
        CpuIsa::Scalar => true,
        CpuIsa::Neon => {
            #[cfg(all(target_arch = "aarch64", feature = "std"))]
            {
                std::arch::is_aarch64_feature_detected!("neon")
            }
            #[cfg(all(target_arch = "aarch64", not(feature = "std"), target_feature = "neon"))]
            {
                true
            }
            #[cfg(not(any(
                all(target_arch = "aarch64", feature = "std"),
                all(target_arch = "aarch64", not(feature = "std"), target_feature = "neon")
            )))]
            {
                false
            }
        }
        CpuIsa::Avx2Fma => {
            #[cfg(all(target_arch = "x86_64", feature = "std"))]
            {
                std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
            }
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "std"),
                target_feature = "avx2",
                target_feature = "fma"
            ))]
            {
                true
            }
            #[cfg(not(any(
                all(target_arch = "x86_64", feature = "std"),
                all(
                    target_arch = "x86_64",
                    not(feature = "std"),
                    target_feature = "avx2",
                    target_feature = "fma"
                )
            )))]
            {
                false
            }
        }
        CpuIsa::Avx512 => {
            #[cfg(all(target_arch = "x86_64", feature = "std"))]
            {
                std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512dq")
            }
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "std"),
                target_feature = "avx512f",
                target_feature = "avx512dq"
            ))]
            {
                true
            }
            #[cfg(not(any(
                all(target_arch = "x86_64", feature = "std"),
                all(
                    target_arch = "x86_64",
                    not(feature = "std"),
                    target_feature = "avx512f",
                    target_feature = "avx512dq"
                )
            )))]
            {
                false
            }
        }
    }
}

#[cold]
fn detect_and_cache_isa() -> CpuIsa {
    let auto = if host_supports(CpuIsa::Avx512) {
        CpuIsa::Avx512
    } else if host_supports(CpuIsa::Avx2Fma) {
        CpuIsa::Avx2Fma
    } else if host_supports(CpuIsa::Neon) {
        CpuIsa::Neon
    } else {
        CpuIsa::Scalar
    };

    #[cfg(feature = "std")]
    let chosen = match std::env::var("DROMIC_SIMD") {
        Ok(raw) => {
            let requested = match raw.trim().to_ascii_lowercase().as_str() {
                "scalar" => Some(CpuIsa::Scalar),
                "neon" => Some(CpuIsa::Neon),
                "avx2" | "avx2+fma" => Some(CpuIsa::Avx2Fma),
                "avx512" => Some(CpuIsa::Avx512),
                _ => None,
            };
            match requested {
                Some(isa) if host_supports(isa) => isa,
                _ => auto,
            }
        }
        Err(_) => auto,
    };

    #[cfg(not(feature = "std"))]
    let chosen = auto;

    ACTIVE_ISA.store(chosen as u8, Ordering::Relaxed);
    chosen
}

/// Returns the active runtime-selected SIMD ISA (cached once via `AtomicU8`).
///
/// Honors `DROMIC_SIMD=scalar|neon|avx2|avx512` when set to an ISA supported by the host CPU.
#[inline]
pub fn active_isa() -> CpuIsa {
    let cached = ACTIVE_ISA.load(Ordering::Relaxed);
    if cached != ISA_UNINIT {
        CpuIsa::from_u8(cached)
    } else {
        detect_and_cache_isa()
    }
}

/// Portable SIMD `f64` vector abstraction implemented for Scalar, NEON, AVX2+FMA, and AVX-512.
///
/// All methods are marked `#[inline(always)]` in every implementation so LLVM inlines the
/// entire kernel body directly into the active `#[target_feature]` dispatch wrapper.
pub trait SimdF64: Copy + Sized {
    /// Number of `f64` lanes processed in parallel.
    const LANES: usize;
    /// Architecture-native lane comparison mask type.
    type Mask: Copy;

    /// Broadcasts `v` to all lanes.
    fn splat(v: f64) -> Self;
    /// Loads `Self::LANES` `f64` values from `slice` (panics if `slice.len() < Self::LANES`).
    fn load_unaligned(slice: &[f64]) -> Self;
    /// Loads `Self::LANES` `f32` values from `slice` and widens them in-register to `f64`.
    fn load_f32_unaligned(slice: &[f32]) -> Self;
    /// Loads `Self::LANES` contiguous 3-D points `[x, y, z]` and deinterleaves them in-register
    /// into `(xs, ys, zs)` with zero stack store-to-load forwarding stalls.
    fn load_deinterleave_3(pts: &[[f64; 3]]) -> (Self, Self, Self);
    /// Stores `Self::LANES` `f64` values into `slice` (panics if `slice.len() < Self::LANES`).
    fn store_unaligned(self, slice: &mut [f64]);

    /// Lane-wise `self + rhs`.
    fn add(self, rhs: Self) -> Self;
    /// Lane-wise `self - rhs`.
    fn sub(self, rhs: Self) -> Self;
    /// Lane-wise `self * rhs`.
    fn mul(self, rhs: Self) -> Self;
    /// Lane-wise `self / rhs`.
    fn div(self, rhs: Self) -> Self;
    /// Lane-wise IEEE sign flip `-self`.
    fn neg(self) -> Self;
    /// Lane-wise IEEE absolute value `|self|`.
    fn abs(self) -> Self;
    /// Lane-wise IEEE square root `sqrt(self)`.
    fn sqrt(self) -> Self;
    /// Lane-wise single-rounding fused multiply-add: `self * b + c`.
    fn fma(self, b: Self, c: Self) -> Self;
    /// Lane-wise single-rounding fused negative multiply-add: `-self * b + c`.
    fn fnmadd(self, b: Self, c: Self) -> Self;
    /// Lane-wise single-rounding fused multiply-subtract: `self * b - c`.
    #[inline(always)]
    fn fmsub(self, b: Self, c: Self) -> Self {
        self.fma(b, c.neg())
    }
    /// Lane-wise minimum (hardware semantics for finite operands).
    ///
    /// # NaN Invariant
    /// Hardware `min` differs on `NaN` across ISAs (x86 `_mm*_min_pd` returns `rhs` when either
    /// operand is `NaN`, whereas AArch64 NEON `vminq_f64` propagates `NaN`). Callers MUST guard
    /// inputs against `NaN` upstream (or mask out `NaN` lanes via [`SimdF64::is_finite`] /
    /// ordered comparisons) to preserve `0-ULP` cross-ISA determinism.
    fn min(self, rhs: Self) -> Self;
    /// Lane-wise maximum (hardware semantics for finite operands).
    ///
    /// # NaN Invariant
    /// Hardware `max` differs on `NaN` across ISAs (x86 `_mm*_max_pd` returns `rhs` when either
    /// operand is `NaN`, whereas AArch64 NEON `vmaxq_f64` propagates `NaN`). Callers MUST guard
    /// inputs against `NaN` upstream (or mask out `NaN` lanes via [`SimdF64::is_finite`] /
    /// ordered comparisons) to preserve `0-ULP` cross-ISA determinism.
    fn max(self, rhs: Self) -> Self;
    /// Lane-wise IEEE round-to-nearest-integer, ties to even.
    fn round_ties_even(self) -> Self;
    /// Lane-wise IEEE `copysign(self, sign)`.
    fn copysign(self, sign: Self) -> Self;
    /// The value itself, for the proof of the error bounds.
    ///
    /// It states that the value approximates a function of `x` with the given relative error if
    /// `|x| <= limit` and all operations are exact. `paper/rounding_bound` runs the kernels with
    /// intervals in place of numbers, checks the limit, and adds the error.
    #[inline(always)]
    fn approximates(self, x: Self, limit: f64, error: f64) -> Self {
        let _ = (x, limit, error);
        self
    }
    /// The value itself. For the same proof it states that the exact number is at most this large.
    #[inline(always)]
    fn at_most(self, limit: f64) -> Self {
        let _ = limit;
        self
    }

    /// Ordered lane-wise `self == rhs` (`false` if either operand is `NaN`).
    fn cmp_eq(self, rhs: Self) -> Self::Mask;
    /// Unordered lane-wise `self != rhs` (`true` if either operand is `NaN`).
    fn cmp_ne(self, rhs: Self) -> Self::Mask;
    /// Ordered lane-wise `self < rhs`.
    fn cmp_lt(self, rhs: Self) -> Self::Mask;
    /// Ordered lane-wise `self <= rhs`.
    fn cmp_le(self, rhs: Self) -> Self::Mask;
    /// Ordered lane-wise `self > rhs`.
    fn cmp_gt(self, rhs: Self) -> Self::Mask;
    /// Ordered lane-wise `self >= rhs`.
    fn cmp_ge(self, rhs: Self) -> Self::Mask;

    /// Lane-wise logical AND: `a & b`.
    fn mask_and(a: Self::Mask, b: Self::Mask) -> Self::Mask;
    /// Lane-wise logical OR: `a | b`.
    fn mask_or(a: Self::Mask, b: Self::Mask) -> Self::Mask;
    /// Lane-wise logical AND-NOT: `a & !b` (keeps bits of `a` where `b` is false).
    fn mask_andnot(a: Self::Mask, b: Self::Mask) -> Self::Mask;
    /// Lane-wise logical NOT: `!a`.
    fn mask_not(a: Self::Mask) -> Self::Mask;
    /// Lane-wise blend: selects `t` where `mask` is true, `f` where `mask` is false.
    fn select(mask: Self::Mask, t: Self, f: Self) -> Self;

    /// Returns `true` iff every lane in `mask` is true.
    fn all_true(mask: Self::Mask) -> bool;
    /// Returns `true` iff at least one lane in `mask` is true.
    fn any_true(mask: Self::Mask) -> bool;
    /// Packs lane mask bits into the lowest `Self::LANES` bits of a `u32` (upper bits zero).
    fn bitmask(mask: Self::Mask) -> u32;
    /// Returns a mask that is true for lanes containing finite (non-NaN, non-infinite) values.
    fn is_finite(self) -> Self::Mask;

    /// Splits finite positive normal `self` into `(k, m)` such that `self == 2^k * m`,
    /// where `k` is an exact integer in `f64` and `m` lies in `[sqrt(0.5), sqrt(2)]`,
    /// using pure-register SIMD integer bit operations.
    fn ln_pos_split(self) -> (Self, Self);

    /// Returns `2^self` for integer-valued `self` in `[-1022, 1023]`. The backends use pure-register
    /// SIMD integer bit operations.
    #[inline(always)]
    fn pow2i(self) -> Self {
        let mut lanes = [0.0; 8];
        self.store_unaligned(&mut lanes);
        for x in &mut lanes[..Self::LANES] {
            // Adding 2^52 + 1023 leaves the biased exponent in the lowest bits
            *x = f64::from_bits((*x + 4_503_599_627_371_519.0).to_bits() << 52);
        }
        Self::load_unaligned(&lanes)
    }
}

/// Generic SIMD kernel executable on any [`SimdF64`] backend via [`dispatch`].
///
/// Implementors SHOULD mark `run` with `#[inline(always)]` so LLVM compiles the entire
/// kernel body under the dispatched ISA's `#[target_feature]` attributes.
pub trait SimdKernel {
    /// Return value of the kernel.
    type Output;

    /// Executes the kernel specialized for vector backend `S`.
    fn run<S: SimdF64>(self) -> Self::Output;
}

/// Dispatches `kernel` to the host's [`active_isa`] target-feature wrapper.
///
/// Zero per-call feature probing overhead: [`active_isa`] verifies host support once via
/// [`host_supports`] and caches the result in `ACTIVE_ISA`.
#[allow(unsafe_code)]
#[inline]
pub fn dispatch<K: SimdKernel>(kernel: K) -> K::Output {
    let isa = active_isa();
    // SAFETY: `active_isa()` only ever returns a `CpuIsa` verified via `host_supports(...)`
    // and cached in `ACTIVE_ISA`.
    unsafe { dispatch_isa_unchecked(isa, kernel) }
}

/// Dispatches `kernel` with a single lane, compiled for the active instruction set.
///
/// The results are the same as those of [`dispatch`], bit for bit. A single problem is solved faster
/// this way than in one lane of a wide register.
#[allow(unsafe_code)]
#[inline]
pub(crate) fn dispatch_single<K: SimdKernel>(kernel: K) -> K::Output {
    #[cfg(target_arch = "x86_64")]
    if matches!(active_isa(), CpuIsa::Avx512 | CpuIsa::Avx2Fma) {
        // SAFETY: `active_isa()` only returns instruction sets verified via `host_supports(...)`, and
        // AVX-512F includes AVX2 and FMA.
        return unsafe { run_single(kernel) };
    }
    kernel.run::<arch::scalar::ScalarF64>()
}

/// Dispatches `kernel` to `isa` assuming the caller has already verified `host_supports(isa)`.
#[allow(unsafe_code)]
#[inline]
unsafe fn dispatch_isa_unchecked<K: SimdKernel>(isa: CpuIsa, kernel: K) -> K::Output {
    #[cfg(target_arch = "x86_64")]
    {
        match isa {
            CpuIsa::Avx512 => {
                // SAFETY: caller guarantees `host_supports(CpuIsa::Avx512)`.
                unsafe { run_avx512(kernel) }
            }
            CpuIsa::Avx2Fma => {
                // SAFETY: caller guarantees `host_supports(CpuIsa::Avx2Fma)`.
                unsafe { run_avx2(kernel) }
            }
            _ => kernel.run::<arch::scalar::ScalarF64>(),
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        match isa {
            CpuIsa::Neon => {
                // SAFETY: caller guarantees `host_supports(CpuIsa::Neon)`.
                unsafe { run_neon(kernel) }
            }
            _ => kernel.run::<arch::scalar::ScalarF64>(),
        }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = isa;
        kernel.run::<arch::scalar::ScalarF64>()
    }
}

#[cfg(test)]
#[allow(unsafe_code)]
#[inline]
pub(crate) fn dispatch_isa<K: SimdKernel>(isa: CpuIsa, kernel: K) -> K::Output {
    if host_supports(isa) {
        // SAFETY: `host_supports(isa)` confirmed the required target features on this host.
        unsafe { dispatch_isa_unchecked(isa, kernel) }
    } else {
        kernel.run::<arch::scalar::ScalarF64>()
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn run_avx512<K: SimdKernel>(kernel: K) -> K::Output {
    kernel.run::<arch::avx512::Avx512F64>()
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2,fma")]
unsafe fn run_avx2<K: SimdKernel>(kernel: K) -> K::Output {
    kernel.run::<arch::avx2::Avx2F64>()
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2,fma")]
unsafe fn run_single<K: SimdKernel>(kernel: K) -> K::Output {
    kernel.run::<arch::scalar::ScalarF64>()
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
#[target_feature(enable = "neon")]
unsafe fn run_neon<K: SimdKernel>(kernel: K) -> K::Output {
    kernel.run::<arch::neon::NeonF64>()
}
