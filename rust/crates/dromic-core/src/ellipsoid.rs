//! Arbitrary-ellipsoid parameters (`EllipsoidParams`) compatible with `dromic`'s 29-f64 ABI.
//!
//! Layout of packed 29-`f64` buffer (`dromic._rhumb_numba.pack_ellipsoid_params`):
//! - `[0]`: `a` (equatorial semi-major axis, m)
//! - `[1]`: `f` (flattening)
//! - `[2]`: `e2` (first eccentricity squared)
//! - `[3]`: `rq` (rectifying radius, m)
//! - `[4]`: `is_sphere` (`1.0` when `f == 0.0`, else `0.0`)
//! - `[5..11]`: `c_mu_phi` (6th-order Geodetic -> Rectifying Fourier coefficients)
//! - `[11..17]`: `c_chi_phi` (6th-order Geodetic -> Conformal Fourier coefficients)
//! - `[17..23]`: `c_phi_mu` (6th-order Rectifying -> Geodetic Fourier coefficients)
//! - `[23..29]`: `c_chi_mu` (6th-order Rectifying -> Conformal Fourier coefficients)
//!
//! # Example
//!
//! ```
//! use dromic_core::ellipsoid::EllipsoidParams;
//!
//! let sphere = EllipsoidParams::new(6_371_000.0, 0.0).unwrap();
//! assert!(sphere.is_sphere);
//! assert_eq!(sphere.rq, 6_371_000.0);
//! ```

use crate::constants::{
    C_CHI_MU, C_CHI_MU_EXACT, C_CHI_PHI, C_CHI_PHI_EXACT, C_MU_PHI, C_MU_PHI_EXACT, C_PHI_MU,
    C_PHI_MU_EXACT, F_MAX, WGS84_A, WGS84_E2, WGS84_F, WGS84_RQ, compute_rq, eval_horner_n,
};

/// Immutable reference ellipsoid parameters for exact `O(n^6)` rhumb calculations.
///
/// Supports oblate (`f > 0`), spherical (`f == 0`, Clenshaw-free fast path), and prolate
/// (`f < 0`) bodies with `|f| <= 0.01`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct EllipsoidParams {
    /// Equatorial semi-major axis in meters.
    pub a: f64,
    /// Flattening `(a - b) / a`.
    pub f: f64,
    /// First eccentricity squared `f * (2 - f)`.
    pub e2: f64,
    /// Rectifying radius `QuarterMeridian / (pi / 2)` in meters.
    pub rq: f64,
    /// `true` when `f == 0.0` (enables exact Clenshaw-free spherical fast path).
    pub is_sphere: bool,
    /// 6th-order Geodetic -> Rectifying Fourier coefficients.
    pub c_mu_phi: [f64; 6],
    /// 6th-order Geodetic -> Conformal Fourier coefficients.
    pub c_chi_phi: [f64; 6],
    /// 6th-order Rectifying -> Geodetic Fourier coefficients.
    pub c_phi_mu: [f64; 6],
    /// 6th-order Rectifying -> Conformal Fourier coefficients.
    pub c_chi_mu: [f64; 6],
}

impl EllipsoidParams {
    /// Canonical WGS84 reference ellipsoid.
    pub const WGS84: Self = Self {
        a: WGS84_A,
        f: WGS84_F,
        e2: WGS84_E2,
        rq: WGS84_RQ,
        is_sphere: false,
        c_mu_phi: C_MU_PHI,
        c_chi_phi: C_CHI_PHI,
        c_phi_mu: C_PHI_MU,
        c_chi_mu: C_CHI_MU,
    };

    /// Construct from equatorial radius `a` (m) and flattening `f` (`|f| <= 0.01`).
    pub fn new(a: f64, f: f64) -> Result<Self, &'static str> {
        if !(a.is_finite() && a > 0.0) {
            return Err("Equatorial radius a must be finite and > 0.");
        }
        if !(f.is_finite() && f.abs() <= F_MAX) {
            return Err(
                "Flattening f must satisfy |f| <= 0.01 (1/100) for O(n^6) nanometer accuracy.",
            );
        }
        if f == 0.0 {
            return Ok(Self {
                a,
                f: 0.0,
                e2: 0.0,
                rq: a,
                is_sphere: true,
                c_mu_phi: [0.0; 6],
                c_chi_phi: [0.0; 6],
                c_phi_mu: [0.0; 6],
                c_chi_mu: [0.0; 6],
            });
        }
        let n = f / (2.0 - f);
        let e2 = f * (2.0 - f);
        let rq = compute_rq(a, n);
        Ok(Self {
            a,
            f,
            e2,
            rq,
            is_sphere: false,
            c_mu_phi: eval_horner_n(&C_MU_PHI_EXACT, n),
            c_chi_phi: eval_horner_n(&C_CHI_PHI_EXACT, n),
            c_phi_mu: eval_horner_n(&C_PHI_MU_EXACT, n),
            c_chi_mu: eval_horner_n(&C_CHI_MU_EXACT, n),
        })
    }

    /// Construct from equatorial radius `a` (m) and inverse flattening `1 / f` (`0` or `+-inf` -> sphere).
    pub fn from_inv_f(a: f64, inv_f: f64) -> Result<Self, &'static str> {
        if inv_f == 0.0 || inv_f.is_infinite() {
            return Self::new(a, 0.0);
        }
        if !inv_f.is_finite() {
            return Err("inv_f must be finite or infinite (sphere).");
        }
        Self::new(a, 1.0 / inv_f)
    }

    /// Unpack from `dromic`'s exact 29-`f64` ABI buffer (`None` if `buf.len() != 29`).
    #[inline]
    pub fn from_packed_29(buf: &[f64]) -> Option<Self> {
        if buf.len() != 29 {
            return None;
        }
        Some(Self {
            a: buf[0],
            f: buf[1],
            e2: buf[2],
            rq: buf[3],
            is_sphere: buf[4] != 0.0,
            c_mu_phi: [buf[5], buf[6], buf[7], buf[8], buf[9], buf[10]],
            c_chi_phi: [buf[11], buf[12], buf[13], buf[14], buf[15], buf[16]],
            c_phi_mu: [buf[17], buf[18], buf[19], buf[20], buf[21], buf[22]],
            c_chi_mu: [buf[23], buf[24], buf[25], buf[26], buf[27], buf[28]],
        })
    }

    /// Pack into `dromic`'s exact 29-`f64` ABI buffer.
    #[inline]
    pub fn to_packed_29(&self) -> [f64; 29] {
        pack_ellipsoid_params(
            self.a,
            self.f,
            self.e2,
            self.rq,
            self.is_sphere,
            self.c_mu_phi,
            self.c_chi_phi,
            self.c_phi_mu,
            self.c_chi_mu,
        )
    }
}

/// Pack explicit ellipsoid fields into the canonical 29-`f64` ABI buffer.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn pack_ellipsoid_params(
    a: f64,
    f: f64,
    e2: f64,
    rq: f64,
    is_sphere: bool,
    c_mu_phi: [f64; 6],
    c_chi_phi: [f64; 6],
    c_phi_mu: [f64; 6],
    c_chi_mu: [f64; 6],
) -> [f64; 29] {
    [
        a,
        f,
        e2,
        rq,
        if is_sphere { 1.0 } else { 0.0 },
        c_mu_phi[0],
        c_mu_phi[1],
        c_mu_phi[2],
        c_mu_phi[3],
        c_mu_phi[4],
        c_mu_phi[5],
        c_chi_phi[0],
        c_chi_phi[1],
        c_chi_phi[2],
        c_chi_phi[3],
        c_chi_phi[4],
        c_chi_phi[5],
        c_phi_mu[0],
        c_phi_mu[1],
        c_phi_mu[2],
        c_phi_mu[3],
        c_phi_mu[4],
        c_phi_mu[5],
        c_chi_mu[0],
        c_chi_mu[1],
        c_chi_mu[2],
        c_chi_mu[3],
        c_chi_mu[4],
        c_chi_mu[5],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_wgs84_and_sphere() {
        let w = EllipsoidParams::new(WGS84_A, WGS84_F).unwrap();
        assert_eq!(w, EllipsoidParams::WGS84);
        let packed = w.to_packed_29();
        assert_eq!(packed[4], 0.0);
        let unpacked = EllipsoidParams::from_packed_29(&packed).unwrap();
        assert_eq!(unpacked, w);

        let sphere = EllipsoidParams::new(6_371_000.0, 0.0).unwrap();
        assert!(sphere.is_sphere);
        assert_eq!(sphere.rq, 6_371_000.0);
        assert_eq!(sphere.to_packed_29()[4], 1.0);
        assert_eq!(
            EllipsoidParams::from_inv_f(6_371_000.0, f64::INFINITY).unwrap(),
            sphere
        );
        assert_eq!(
            EllipsoidParams::from_inv_f(6_371_000.0, 0.0).unwrap(),
            sphere
        );

        assert!(EllipsoidParams::new(0.0, 0.0).is_err());
        assert!(EllipsoidParams::new(-1.0, 0.0).is_err());
        assert!(EllipsoidParams::new(f64::NAN, 0.0).is_err());
        assert!(EllipsoidParams::new(6_378_137.0, 0.02).is_err());
        assert!(EllipsoidParams::from_packed_29(&[0.0; 28]).is_none());
    }
}
