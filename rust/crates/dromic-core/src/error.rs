//! Typed error definitions for `dromic-core`.
//!
//! [`DromicError`] is `#[non_exhaustive]`, implements [`core::fmt::Display`] and
//! [`core::error::Error`], and works in `#![no_std]` environments without `alloc`.

use core::fmt;

/// Convenience `Result` alias using [`DromicError`].
pub type Result<T> = core::result::Result<T, DromicError>;

/// Error returned by fallible `dromic-core` constructors and validated operations.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum DromicError {
    /// Equatorial semi-major axis `a` is not finite or is `<= 0`.
    InvalidSemiMajorAxis {
        /// The rejected semi-major axis value in meters.
        a: f64,
    },
    /// Flattening `f` is not finite or exceeds the nanometer-accurate `|f| <= 0.01` bound.
    InvalidFlattening {
        /// The rejected flattening value.
        f: f64,
    },
    /// Inverse flattening `inv_f` is `NaN` (must be finite, `0.0`, or `±inf` for a sphere).
    InvalidInverseFlattening {
        /// The rejected inverse flattening value.
        inv_f: f64,
    },
    /// Both or neither of `n_points` and `max_del_s` were supplied when sampling intermediate points.
    AmbiguousSampleSpec,
    /// `max_del_s` is not a finite positive distance in meters.
    InvalidMaxStep {
        /// The rejected maximum step distance in meters.
        max_del_s: f64,
    },
    /// `n_points` is `< 2` when both `include_start` and `include_end` are `true`.
    TooFewSamplePoints {
        /// The rejected point count.
        n_points: usize,
    },
    /// `max_del_s` would produce more segments than can be represented in `usize`.
    TooManySegments,
    /// A packed state buffer had an unexpected element length.
    InvalidBufferLength {
        /// Expected number of `f64` elements (or row stride multiple).
        expected: usize,
        /// Actual number of `f64` elements supplied.
        actual: usize,
    },
    /// Two correlated input slices had mismatched lengths.
    LengthMismatch {
        /// Expected slice length.
        expected: usize,
        /// Actual slice length.
        actual: usize,
    },
}

impl fmt::Display for DromicError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidSemiMajorAxis { .. } => {
                f.write_str("Equatorial radius a must be finite and > 0.")
            }
            Self::InvalidFlattening { .. } => f.write_str(
                "Flattening f must satisfy |f| <= 0.01 (1/100) for O(n^6) nanometer accuracy.",
            ),
            Self::InvalidInverseFlattening { .. } => {
                f.write_str("inv_f must be finite or infinite (sphere).")
            }
            Self::AmbiguousSampleSpec => {
                f.write_str("Exactly one of n_points or max_del_s must be given.")
            }
            Self::InvalidMaxStep { .. } => f.write_str("max_del_s must be a finite float > 0."),
            Self::TooFewSamplePoints { .. } => f.write_str(
                "n_points must be >= 2 when both include_start and include_end are True.",
            ),
            Self::TooManySegments => f.write_str("max_del_s produces too many segments."),
            Self::InvalidBufferLength { expected, actual } => {
                write!(f, "Expected packed buffer length {expected}, got {actual}.")
            }
            Self::LengthMismatch { expected, actual } => {
                write!(f, "Expected slice length {expected}, got {actual}.")
            }
        }
    }
}

impl core::error::Error for DromicError {}

#[cfg(test)]
mod tests {
    extern crate alloc;
    use alloc::string::ToString;

    use super::*;

    #[test]
    fn display_and_error_trait_work_in_no_std() {
        fn assert_error<E: core::error::Error>(e: &E) {
            let _ = e.source();
        }

        let cases = [
            (
                DromicError::InvalidSemiMajorAxis { a: -1.0 },
                "Equatorial radius a must be finite and > 0.",
            ),
            (
                DromicError::InvalidFlattening { f: 0.5 },
                "Flattening f must satisfy |f| <= 0.01 (1/100) for O(n^6) nanometer accuracy.",
            ),
            (
                DromicError::InvalidInverseFlattening { inv_f: f64::NAN },
                "inv_f must be finite or infinite (sphere).",
            ),
            (
                DromicError::AmbiguousSampleSpec,
                "Exactly one of n_points or max_del_s must be given.",
            ),
            (
                DromicError::InvalidMaxStep { max_del_s: 0.0 },
                "max_del_s must be a finite float > 0.",
            ),
            (
                DromicError::TooFewSamplePoints { n_points: 1 },
                "n_points must be >= 2 when both include_start and include_end are True.",
            ),
            (
                DromicError::TooManySegments,
                "max_del_s produces too many segments.",
            ),
        ];

        for (err, expected) in cases {
            assert_error(&err);
            assert_eq!(err.to_string(), expected);
        }

        let buf_err = DromicError::InvalidBufferLength {
            expected: 29,
            actual: 28,
        };
        assert_error(&buf_err);
        assert!(buf_err.to_string().contains("29"));
        assert!(buf_err.to_string().contains("28"));

        let len_err = DromicError::LengthMismatch {
            expected: 4,
            actual: 3,
        };
        assert_error(&len_err);
        assert!(len_err.to_string().contains('4'));
    }
}
