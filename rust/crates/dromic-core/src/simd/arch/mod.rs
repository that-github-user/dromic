//! Architecture-specific [`super::SimdF64`] implementations.

pub(super) mod scalar;

#[cfg(target_arch = "x86_64")]
pub(super) mod avx2;

#[cfg(target_arch = "x86_64")]
pub(super) mod avx512;

#[cfg(target_arch = "aarch64")]
pub(super) mod neon;
