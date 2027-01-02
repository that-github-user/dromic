//! Unified reference ellipsoid facade ([`Ellipsoid`]), standard geodetic/planetary presets,
//! and 29-`f64` ABI-compatible rhumb parameters ([`EllipsoidParams`]).
//!
//! # Presets
//!
//! All seven standard presets match Python's `dromic` constants bit-for-bit:
//! [`Ellipsoid::WGS84`], [`Ellipsoid::GRS80`], [`Ellipsoid::NAD83`], [`Ellipsoid::CLARKE1866`],
//! [`Ellipsoid::FAI_SPHERE`], [`Ellipsoid::MARS`], and [`Ellipsoid::MOON`].
//!
//! # Packed 29-`f64` ABI Layout (`EllipsoidParams`)
//!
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
//! use dromic_core::Ellipsoid;
//!
//! let (azi1, azi2, s12) = Ellipsoid::WGS84.geodesic_inverse(36.85, -76.29, 50.80, -1.09);
//! assert!((s12 - 5_970_583.542).abs() < 1e-3);
//! assert!((0.0..360.0).contains(&azi1) && (0.0..360.0).contains(&azi2));
//!
//! let mars_dist = Ellipsoid::MARS.geodesic_distance(0.0, 0.0, 10.0, 10.0);
//! assert!(mars_dist > 800_000.0);
//! ```

#[cfg(any(feature = "std", feature = "alloc"))]
use alloc::vec::Vec;

use crate::constants::{
    C_CHI_MU, C_CHI_MU_EXACT, C_CHI_PHI, C_CHI_PHI_EXACT, C_MU_PHI, C_MU_PHI_EXACT, C_PHI_MU,
    C_PHI_MU_EXACT, F_MAX, WGS84_A, WGS84_E2, WGS84_F, WGS84_RQ, compute_rq, eval_horner_n,
};
use crate::error::DromicError;
use crate::geodesic::batch::{
    geodesic_azimuth_1tok_ellipsoid_f64, geodesic_azimuth_1tok_f64, geodesic_azimuth_batch_f64,
    geodesic_azimuth_ellipsoid_batch_f64, geodesic_azimuth_kto1_ellipsoid_f64,
    geodesic_azimuth_kto1_f64, geodesic_direct_1tok_ellipsoid_f64, geodesic_direct_1tok_f64,
    geodesic_direct_batch_f64, geodesic_direct_ellipsoid_batch_f64,
    geodesic_distance_1tok_ellipsoid_f64, geodesic_distance_1tok_f64, geodesic_distance_batch_f64,
    geodesic_distance_ellipsoid_batch_f64, geodesic_distance_kto1_ellipsoid_f64,
    geodesic_distance_kto1_f64, geodesic_inverse_1tok_ellipsoid_f64, geodesic_inverse_1tok_f64,
    geodesic_inverse_batch_f64, geodesic_inverse_ellipsoid_batch_f64,
    geodesic_inverse_full_ellipsoid_f64, geodesic_inverse_full_wgs84_f64,
    geodesic_inverse_kto1_ellipsoid_f64, geodesic_inverse_kto1_f64,
};
use crate::geodesic::line::GeodLineState;
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::geodesic::line::{geodesic_intermediate, geodesic_intermediate_ellipsoid};
use crate::geodesic::matrix::{
    geodesic_cdist_ellipsoid_f64, geodesic_cdist_f64, geodesic_leg_lengths_ellipsoid_f64,
    geodesic_leg_lengths_f64, geodesic_path_length_ellipsoid_f64, geodesic_path_length_f64,
    geodesic_pdist_condensed_ellipsoid_f64, geodesic_pdist_condensed_f64,
    geodesic_pdist_square_ellipsoid_f64, geodesic_pdist_square_f64,
};
use crate::geodesic::polygon::{
    GeodPolygonArea, geodesic_polygon_area_perimeter, geodesic_polygon_area_perimeter_ellipsoid,
};
use crate::geodesic::scalar::{
    GenInverseResult, GeodesicEllipsoid, WGS84_GEOD, gen_inverse_ellipsoid, gen_inverse_wgs84,
    geodesic_azimuth_ellipsoid_scalar, geodesic_azimuth_scalar, geodesic_direct_ellipsoid_scalar,
    geodesic_direct_scalar, geodesic_distance_ellipsoid_scalar, geodesic_distance_scalar,
    geodesic_inverse_ellipsoid_scalar, geodesic_inverse_full_ellipsoid_scalar,
    geodesic_inverse_full_scalar, geodesic_inverse_scalar,
};
use crate::geometry::rhumb_geodesic::{
    GeodRhumbHit, SegmentIntersections, geodesic_rhumb_intersect_batch,
    geodesic_rhumb_intersect_ellipsoid_batch, geodesic_rhumb_intersect_ellipsoid_scalar,
    geodesic_rhumb_intersect_next_batch, geodesic_rhumb_intersect_next_ellipsoid_batch,
    geodesic_rhumb_intersect_next_ellipsoid_scalar, geodesic_rhumb_intersect_next_scalar,
    geodesic_rhumb_intersect_scalar, geodesic_rhumb_intersections_within_ellipsoid_into,
    geodesic_rhumb_intersections_within_into, geodesic_rhumb_segment_intersect_batch,
    geodesic_rhumb_segment_intersect_ellipsoid_batch,
    geodesic_rhumb_segment_intersect_ellipsoid_scalar, geodesic_rhumb_segment_intersect_scalar,
    geodesic_rhumb_segment_intersections_ellipsoid_scalar,
    geodesic_rhumb_segment_intersections_scalar,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::geometry::rhumb_geodesic::{
    geodesic_rhumb_intersections_within_ellipsoid_scalar,
    geodesic_rhumb_intersections_within_scalar,
};
use crate::geometry::rhumb_rhumb::{
    RhumbSegmentIntersections, rhumb_intersect_batch, rhumb_intersect_ellipsoid_batch,
    rhumb_intersect_ellipsoid_scalar, rhumb_intersect_scalar, rhumb_segment_intersect_batch,
    rhumb_segment_intersect_ellipsoid_batch, rhumb_segment_intersect_ellipsoid_scalar,
    rhumb_segment_intersect_scalar, rhumb_segment_intersections_ellipsoid_scalar,
    rhumb_segment_intersections_scalar,
};
use crate::pool::ExecOpts;
use crate::rhumb::batch::{
    rhumb_azimuth_batch_f64, rhumb_azimuth_ellipsoid_batch_f64, rhumb_direct_batch_f64,
    rhumb_direct_ellipsoid_batch_f64, rhumb_distance_batch_f64, rhumb_distance_ellipsoid_batch_f64,
    rhumb_inverse_batch_f64, rhumb_inverse_ellipsoid_batch_f64,
};
use crate::rhumb::polygon::{
    RhumbPolygonArea, rhumb_polygon_area_perimeter, rhumb_polygon_area_perimeter_ellipsoid,
};
use crate::rhumb::scalar::{
    rhumb_azimuth_ellipsoid_scalar, rhumb_azimuth_scalar, rhumb_direct_ellipsoid_scalar,
    rhumb_direct_scalar, rhumb_distance_ellipsoid_scalar, rhumb_distance_scalar,
    rhumb_inverse_ellipsoid_scalar, rhumb_inverse_scalar,
};

/// Immutable reference ellipsoid parameters for exact `O(n^6)` rhumb calculations.
///
/// Supports oblate (`f > 0`), spherical (`f == 0`, Clenshaw-free fast path), and prolate
/// (`f < 0`) bodies with `|f| <= 0.01`.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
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

    /// Compile-time constructor for validated preset ellipsoids (`a > 0`, `|f| <= 0.01`).
    pub(crate) const fn const_from_valid(a: f64, f: f64) -> Self {
        if f == 0.0 {
            return Self {
                a,
                f: 0.0,
                e2: 0.0,
                rq: a,
                is_sphere: true,
                c_mu_phi: [0.0; 6],
                c_chi_phi: [0.0; 6],
                c_phi_mu: [0.0; 6],
                c_chi_mu: [0.0; 6],
            };
        }
        let n = f / (2.0 - f);
        let e2 = f * (2.0 - f);
        let rq = compute_rq(a, n);
        Self {
            a,
            f,
            e2,
            rq,
            is_sphere: false,
            c_mu_phi: eval_horner_n(&C_MU_PHI_EXACT, n),
            c_chi_phi: eval_horner_n(&C_CHI_PHI_EXACT, n),
            c_phi_mu: eval_horner_n(&C_PHI_MU_EXACT, n),
            c_chi_mu: eval_horner_n(&C_CHI_MU_EXACT, n),
        }
    }

    /// Construct from equatorial radius `a` (m) and flattening `f` (`|f| <= 0.01`).
    pub fn new(a: f64, f: f64) -> Result<Self, DromicError> {
        if !(a.is_finite() && a > 0.0) {
            return Err(DromicError::InvalidSemiMajorAxis { a });
        }
        if !(f.is_finite() && f.abs() <= F_MAX) {
            return Err(DromicError::InvalidFlattening { f });
        }
        Ok(Self::const_from_valid(a, f))
    }

    /// Construct from equatorial radius `a` (m) and inverse flattening `1 / f` (`0` or `+-inf` -> sphere).
    pub fn from_inv_f(a: f64, inv_f: f64) -> Result<Self, DromicError> {
        if inv_f == 0.0 || inv_f.is_infinite() {
            return Self::new(a, 0.0);
        }
        if !inv_f.is_finite() {
            return Err(DromicError::InvalidInverseFlattening { inv_f });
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

// ---------------------------------------------------------------------------
// Unified Ellipsoid Facade & Standard Presets
// ---------------------------------------------------------------------------

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
struct EllipsoidSerde {
    a: f64,
    f: f64,
}

#[cfg(feature = "serde")]
impl From<Ellipsoid> for EllipsoidSerde {
    #[inline]
    fn from(e: Ellipsoid) -> Self {
        Self {
            a: e.rhumb.a,
            f: e.rhumb.f,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<EllipsoidSerde> for Ellipsoid {
    type Error = DromicError;

    #[inline]
    fn try_from(v: EllipsoidSerde) -> Result<Self, Self::Error> {
        Self::new(v.a, v.f)
    }
}

/// Unified reference ellipsoid facade combining validated rhumb ([`EllipsoidParams`]) and
/// Karney geodesic ([`GeodesicEllipsoid`]) parameters behind an ergonomic Rust API.
///
/// Mirrors Python's `dromic.Ellipsoid` with all 7 standard presets ([`Self::WGS84`],
/// [`Self::GRS80`], [`Self::NAD83`], [`Self::CLARKE1866`], [`Self::FAI_SPHERE`], [`Self::MARS`],
/// [`Self::MOON`]). Every method delegates directly to the underlying `dromic-core` kernels,
/// preserving bitwise `0-ULP` cross-ISA and `1T == MT` determinism.
///
/// With `feature = "serde"`, `Ellipsoid` serializes compactly as `{ a, f }` and validates both
/// parameters through [`Ellipsoid::new`] on deserialization.
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(try_from = "EllipsoidSerde", into = "EllipsoidSerde")
)]
pub struct Ellipsoid {
    rhumb: EllipsoidParams,
    geod: GeodesicEllipsoid,
    is_wgs84: bool,
}

impl Default for Ellipsoid {
    #[inline]
    fn default() -> Self {
        Self::WGS84
    }
}

impl From<EllipsoidParams> for Ellipsoid {
    #[inline]
    fn from(rhumb: EllipsoidParams) -> Self {
        Self::from_params(rhumb)
    }
}

impl Ellipsoid {
    /// WGS 84 reference ellipsoid (`a = 6_378_137.0 m`, `1/f = 298.257223563`).
    pub const WGS84: Self = Self {
        rhumb: EllipsoidParams::WGS84,
        geod: WGS84_GEOD,
        is_wgs84: true,
    };

    /// GRS 80 reference ellipsoid (`a = 6_378_137.0 m`, `1/f = 298.257222101`).
    pub const GRS80: Self = Self::const_from_valid(6_378_137.0, 1.0 / 298.257_222_101);

    /// NAD 83 reference ellipsoid (`a = 6_378_137.0 m`, `1/f = 298.257222101`).
    pub const NAD83: Self = Self::const_from_valid(6_378_137.0, 1.0 / 298.257_222_101);

    /// Clarke 1866 reference ellipsoid (`a = 6_378_206.4 m`, `b = 6_356_583.8 m`).
    pub const CLARKE1866: Self =
        Self::const_from_valid(6_378_206.4, 1.0 - 6_356_583.8 / 6_378_206.4);

    /// FAI aviation sphere (`a = 6_371_000.0 m`, `f = 0.0`).
    pub const FAI_SPHERE: Self = Self::const_from_valid(6_371_000.0, 0.0);

    /// Mars IAU 2000 reference ellipsoid (`a = 3_396_190.0 m`, `b = 3_376_200.0 m`).
    pub const MARS: Self =
        Self::const_from_valid(3_396_190.0, (3_396_190.0 - 3_376_200.0) / 3_396_190.0);

    /// Lunar IAU 2000 reference sphere (`a = 1_737_400.0 m`, `f = 0.0`).
    pub const MOON: Self = Self::const_from_valid(1_737_400.0, 0.0);

    const fn const_from_valid(a: f64, f: f64) -> Self {
        let is_wgs84 = a == WGS84_A && f == WGS84_F;
        if is_wgs84 {
            return Self::WGS84;
        }
        Self {
            rhumb: EllipsoidParams::const_from_valid(a, f),
            geod: GeodesicEllipsoid::const_from_valid(a, f),
            is_wgs84: false,
        }
    }

    /// Construct a validated ellipsoid from equatorial radius `a` (meters) and flattening `f`
    /// (`|f| <= 0.01`, supporting oblate, spherical, and prolate bodies).
    pub fn new(a: f64, f: f64) -> Result<Self, DromicError> {
        let rhumb = EllipsoidParams::new(a, f)?;
        if a == WGS84_A && f == WGS84_F {
            return Ok(Self::WGS84);
        }
        let geod = GeodesicEllipsoid::from_ellipsoid_params(&rhumb);
        Ok(Self {
            rhumb,
            geod,
            is_wgs84: false,
        })
    }

    /// Construct from equatorial radius `a` (meters) and inverse flattening `1 / f`
    /// (`0.0` or `±inf` constructs an exact sphere `f = 0.0`).
    pub fn from_inv_f(a: f64, inv_f: f64) -> Result<Self, DromicError> {
        if inv_f == 0.0 || inv_f.is_infinite() {
            return Self::new(a, 0.0);
        }
        if !inv_f.is_finite() {
            return Err(DromicError::InvalidInverseFlattening { inv_f });
        }
        Self::new(a, 1.0 / inv_f)
    }

    /// Build from an already-validated [`EllipsoidParams`].
    #[inline]
    pub fn from_params(rhumb: EllipsoidParams) -> Self {
        if rhumb.a == WGS84_A && rhumb.f == WGS84_F {
            return Self::WGS84;
        }
        let geod = GeodesicEllipsoid::from_ellipsoid_params(&rhumb);
        Self {
            rhumb,
            geod,
            is_wgs84: false,
        }
    }

    /// Unpack from `dromic`'s 29-`f64` ABI buffer.
    #[inline]
    pub fn from_packed_29(buf: &[f64]) -> Result<Self, DromicError> {
        let params =
            EllipsoidParams::from_packed_29(buf).ok_or(DromicError::InvalidBufferLength {
                expected: 29,
                actual: buf.len(),
            })?;
        Ok(Self::from_params(params))
    }

    /// Pack into `dromic`'s 29-`f64` ABI buffer.
    #[inline]
    pub fn to_packed_29(&self) -> [f64; 29] {
        self.rhumb.to_packed_29()
    }

    /// Equatorial semi-major axis `a` in meters.
    #[inline]
    pub const fn a(&self) -> f64 {
        self.rhumb.a
    }

    /// Polar semi-minor axis `b = a * (1 - f)` in meters.
    #[inline]
    pub const fn b(&self) -> f64 {
        self.geod.b
    }

    /// Flattening `f = (a - b) / a`.
    #[inline]
    pub const fn f(&self) -> f64 {
        self.rhumb.f
    }

    /// First eccentricity squared `e^2 = f * (2 - f)`.
    #[inline]
    pub const fn e2(&self) -> f64 {
        self.rhumb.e2
    }

    /// Third flattening `n = f / (2 - f)`.
    #[inline]
    pub const fn n(&self) -> f64 {
        self.geod.n
    }

    /// Rectifying radius `R_q` in meters.
    #[inline]
    pub const fn rq(&self) -> f64 {
        self.rhumb.rq
    }

    /// Returns `true` if `f == 0.0` (exact Clenshaw-free sphere).
    #[inline]
    pub const fn is_sphere(&self) -> bool {
        self.rhumb.is_sphere
    }

    /// Total surface area of the ellipsoid in square meters (`4 * pi * c^2`).
    #[inline]
    pub const fn total_area(&self) -> f64 {
        self.geod.total_area()
    }

    /// Borrow the underlying rhumb [`EllipsoidParams`].
    #[inline]
    pub const fn rhumb_params(&self) -> &EllipsoidParams {
        &self.rhumb
    }

    /// Borrow the underlying geodesic [`GeodesicEllipsoid`].
    #[inline]
    pub const fn geodesic_params(&self) -> &GeodesicEllipsoid {
        &self.geod
    }

    // -----------------------------------------------------------------------
    // Rhumb Scalar & Batch
    // -----------------------------------------------------------------------

    /// Scalar rhumb inverse problem: returns `(azimuth_deg, distance_m)`.
    #[inline]
    pub fn rhumb_inverse(&self, lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> (f64, f64) {
        if self.is_wgs84 {
            rhumb_inverse_scalar(lat1, lon1, lat2, lon2)
        } else {
            rhumb_inverse_ellipsoid_scalar(lat1, lon1, lat2, lon2, &self.rhumb)
        }
    }

    /// Scalar rhumb distance in meters.
    #[inline]
    pub fn rhumb_distance(&self, lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
        if self.is_wgs84 {
            rhumb_distance_scalar(lat1, lon1, lat2, lon2)
        } else {
            rhumb_distance_ellipsoid_scalar(lat1, lon1, lat2, lon2, &self.rhumb)
        }
    }

    /// Scalar rhumb forward azimuth in degrees `[0, 360)`.
    #[inline]
    pub fn rhumb_azimuth(&self, lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
        if self.is_wgs84 {
            rhumb_azimuth_scalar(lat1, lon1, lat2, lon2)
        } else {
            rhumb_azimuth_ellipsoid_scalar(lat1, lon1, lat2, lon2, &self.rhumb)
        }
    }

    /// Scalar rhumb direct problem: returns `(lat2_deg, lon2_deg)`.
    #[inline]
    pub fn rhumb_direct(&self, lat1: f64, lon1: f64, azi: f64, s12: f64) -> (f64, f64) {
        if self.is_wgs84 {
            rhumb_direct_scalar(lat1, lon1, azi, s12)
        } else {
            rhumb_direct_ellipsoid_scalar(lat1, lon1, azi, s12, &self.rhumb)
        }
    }

    /// Multi-ISA SIMD batch rhumb inverse problem.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn rhumb_inverse_batch(
        &self,
        lat1: &[f64],
        lon1: &[f64],
        lat2: &[f64],
        lon2: &[f64],
        out_azi: &mut [f64],
        out_s12: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            rhumb_inverse_batch_f64(lat1, lon1, lat2, lon2, out_azi, out_s12, opts);
        } else {
            rhumb_inverse_ellipsoid_batch_f64(
                lat1,
                lon1,
                lat2,
                lon2,
                &self.rhumb,
                out_azi,
                out_s12,
                opts,
            );
        }
    }

    /// Multi-ISA SIMD batch rhumb distance in meters.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn rhumb_distance_batch(
        &self,
        lat1: &[f64],
        lon1: &[f64],
        lat2: &[f64],
        lon2: &[f64],
        out_s12: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            rhumb_distance_batch_f64(lat1, lon1, lat2, lon2, out_s12, opts);
        } else {
            rhumb_distance_ellipsoid_batch_f64(lat1, lon1, lat2, lon2, &self.rhumb, out_s12, opts);
        }
    }

    /// Multi-ISA SIMD batch rhumb forward azimuth in degrees `[0, 360)`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn rhumb_azimuth_batch(
        &self,
        lat1: &[f64],
        lon1: &[f64],
        lat2: &[f64],
        lon2: &[f64],
        out_azi: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            rhumb_azimuth_batch_f64(lat1, lon1, lat2, lon2, out_azi, opts);
        } else {
            rhumb_azimuth_ellipsoid_batch_f64(lat1, lon1, lat2, lon2, &self.rhumb, out_azi, opts);
        }
    }

    /// Multi-ISA SIMD batch rhumb direct problem.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn rhumb_direct_batch(
        &self,
        lat1: &[f64],
        lon1: &[f64],
        azi: &[f64],
        s12: &[f64],
        out_lat2: &mut [f64],
        out_lon2: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            rhumb_direct_batch_f64(lat1, lon1, azi, s12, out_lat2, out_lon2, opts);
        } else {
            rhumb_direct_ellipsoid_batch_f64(
                lat1,
                lon1,
                azi,
                s12,
                &self.rhumb,
                out_lat2,
                out_lon2,
                opts,
            );
        }
    }

    // -----------------------------------------------------------------------
    // Geodesic Scalar & Batch
    // -----------------------------------------------------------------------

    /// Scalar geodesic inverse problem: returns `(azi1_deg, azi2_deg, distance_m)`.
    #[inline]
    pub fn geodesic_inverse(&self, lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> (f64, f64, f64) {
        if self.is_wgs84 {
            geodesic_inverse_scalar(lat1, lon1, lat2, lon2)
        } else {
            geodesic_inverse_ellipsoid_scalar(lat1, lon1, lat2, lon2, &self.geod)
        }
    }

    /// Full scalar geodesic inverse returning `(azi1, azi2, s12, a12, m12, M12, M21, S12)`.
    #[inline]
    pub fn geodesic_inverse_full(
        &self,
        lat1: f64,
        lon1: f64,
        lat2: f64,
        lon2: f64,
    ) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
        if self.is_wgs84 {
            geodesic_inverse_full_scalar(lat1, lon1, lat2, lon2)
        } else {
            geodesic_inverse_full_ellipsoid_scalar(lat1, lon1, lat2, lon2, &self.geod)
        }
    }

    /// Low-level general inverse solver controlled by `OUT_*` bitmask flags.
    #[inline]
    pub fn gen_inverse(
        &self,
        lat1: f64,
        lon1: f64,
        lat2: f64,
        lon2: f64,
        outmask: u32,
    ) -> GenInverseResult {
        if self.is_wgs84 {
            gen_inverse_wgs84(lat1, lon1, lat2, lon2, outmask)
        } else {
            gen_inverse_ellipsoid(&self.geod, lat1, lon1, lat2, lon2, outmask)
        }
    }

    /// Scalar geodesic distance in meters.
    #[inline]
    pub fn geodesic_distance(&self, lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
        if self.is_wgs84 {
            geodesic_distance_scalar(lat1, lon1, lat2, lon2)
        } else {
            geodesic_distance_ellipsoid_scalar(lat1, lon1, lat2, lon2, &self.geod)
        }
    }

    /// Scalar geodesic initial forward azimuth in degrees `[0, 360)`.
    #[inline]
    pub fn geodesic_azimuth(&self, lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
        if self.is_wgs84 {
            geodesic_azimuth_scalar(lat1, lon1, lat2, lon2)
        } else {
            geodesic_azimuth_ellipsoid_scalar(lat1, lon1, lat2, lon2, &self.geod)
        }
    }

    /// Scalar Karney geodesic direct problem: returns `(lat2_deg, lon2_deg, azi2_deg)`.
    #[inline]
    pub fn geodesic_direct(&self, lat1: f64, lon1: f64, azi1: f64, s12: f64) -> (f64, f64, f64) {
        if self.is_wgs84 {
            geodesic_direct_scalar(lat1, lon1, azi1, s12)
        } else {
            geodesic_direct_ellipsoid_scalar(lat1, lon1, azi1, s12, &self.geod)
        }
    }

    /// Multi-ISA SIMD batch geodesic inverse problem.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_inverse_batch(
        &self,
        lat1: &[f64],
        lon1: &[f64],
        lat2: &[f64],
        lon2: &[f64],
        out_azi1: &mut [f64],
        out_azi2: &mut [f64],
        out_s12: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            geodesic_inverse_batch_f64(lat1, lon1, lat2, lon2, out_azi1, out_azi2, out_s12, opts);
        } else {
            geodesic_inverse_ellipsoid_batch_f64(
                lat1, lon1, lat2, lon2, &self.geod, out_azi1, out_azi2, out_s12, opts,
            );
        }
    }

    /// Batch full geodesic inverse problem (`azi1, azi2, s12, a12, m12, M12, M21, S12`).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_inverse_full_batch(
        &self,
        lat1: &[f64],
        lon1: &[f64],
        lat2: &[f64],
        lon2: &[f64],
        out_azi1: &mut [f64],
        out_azi2: &mut [f64],
        out_s12: &mut [f64],
        out_a12: &mut [f64],
        out_m12: &mut [f64],
        out_big_m12: &mut [f64],
        out_big_m21: &mut [f64],
        out_big_s12: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            geodesic_inverse_full_wgs84_f64(
                lat1,
                lon1,
                lat2,
                lon2,
                out_azi1,
                out_azi2,
                out_s12,
                out_a12,
                out_m12,
                out_big_m12,
                out_big_m21,
                out_big_s12,
                opts,
            );
        } else {
            geodesic_inverse_full_ellipsoid_f64(
                lat1,
                lon1,
                lat2,
                lon2,
                &self.geod,
                out_azi1,
                out_azi2,
                out_s12,
                out_a12,
                out_m12,
                out_big_m12,
                out_big_m21,
                out_big_s12,
                opts,
            );
        }
    }

    /// Multi-ISA SIMD batch geodesic distance in meters.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_distance_batch(
        &self,
        lat1: &[f64],
        lon1: &[f64],
        lat2: &[f64],
        lon2: &[f64],
        out_s12: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            geodesic_distance_batch_f64(lat1, lon1, lat2, lon2, out_s12, opts);
        } else {
            geodesic_distance_ellipsoid_batch_f64(
                lat1, lon1, lat2, lon2, &self.geod, out_s12, opts,
            );
        }
    }

    /// Multi-ISA SIMD batch geodesic initial forward azimuth in degrees `[0, 360)`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_azimuth_batch(
        &self,
        lat1: &[f64],
        lon1: &[f64],
        lat2: &[f64],
        lon2: &[f64],
        out_azi1: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            geodesic_azimuth_batch_f64(lat1, lon1, lat2, lon2, out_azi1, opts);
        } else {
            geodesic_azimuth_ellipsoid_batch_f64(
                lat1, lon1, lat2, lon2, &self.geod, out_azi1, opts,
            );
        }
    }

    /// Multi-ISA SIMD batch geodesic direct problem.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_direct_batch(
        &self,
        lat1: &[f64],
        lon1: &[f64],
        azi1: &[f64],
        s12: &[f64],
        out_lat2: &mut [f64],
        out_lon2: &mut [f64],
        out_azi2: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            geodesic_direct_batch_f64(lat1, lon1, azi1, s12, out_lat2, out_lon2, out_azi2, opts);
        } else {
            geodesic_direct_ellipsoid_batch_f64(
                lat1, lon1, azi1, s12, &self.geod, out_lat2, out_lon2, out_azi2, opts,
            );
        }
    }

    /// Hoisted `1->K` geodesic inverse from one origin `(lat1, lon1)` to `K` targets.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_inverse_1tok(
        &self,
        lat1: f64,
        lon1: f64,
        lat2: &[f64],
        lon2: &[f64],
        out_azi1: &mut [f64],
        out_azi2: &mut [f64],
        out_s12: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            geodesic_inverse_1tok_f64(lat1, lon1, lat2, lon2, out_azi1, out_azi2, out_s12, opts);
        } else {
            geodesic_inverse_1tok_ellipsoid_f64(
                lat1, lon1, lat2, lon2, &self.geod, out_azi1, out_azi2, out_s12, opts,
            );
        }
    }

    /// Hoisted `1->K` geodesic distance from one origin `(lat1, lon1)` to `K` targets.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_distance_1tok(
        &self,
        lat1: f64,
        lon1: f64,
        lat2: &[f64],
        lon2: &[f64],
        out_s12: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            geodesic_distance_1tok_f64(lat1, lon1, lat2, lon2, out_s12, opts);
        } else {
            geodesic_distance_1tok_ellipsoid_f64(lat1, lon1, lat2, lon2, &self.geod, out_s12, opts);
        }
    }

    /// Hoisted `1->K` geodesic initial azimuth from one origin `(lat1, lon1)` to `K` targets.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_azimuth_1tok(
        &self,
        lat1: f64,
        lon1: f64,
        lat2: &[f64],
        lon2: &[f64],
        out_azi1: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            geodesic_azimuth_1tok_f64(lat1, lon1, lat2, lon2, out_azi1, opts);
        } else {
            geodesic_azimuth_1tok_ellipsoid_f64(lat1, lon1, lat2, lon2, &self.geod, out_azi1, opts);
        }
    }

    /// Hoisted `K->1` geodesic inverse from `K` origins to one target `(lat2, lon2)`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_inverse_kto1(
        &self,
        lat1: &[f64],
        lon1: &[f64],
        lat2: f64,
        lon2: f64,
        out_azi1: &mut [f64],
        out_azi2: &mut [f64],
        out_s12: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            geodesic_inverse_kto1_f64(lat1, lon1, lat2, lon2, out_azi1, out_azi2, out_s12, opts);
        } else {
            geodesic_inverse_kto1_ellipsoid_f64(
                lat1, lon1, lat2, lon2, &self.geod, out_azi1, out_azi2, out_s12, opts,
            );
        }
    }

    /// Hoisted `K->1` geodesic distance from `K` origins to one target `(lat2, lon2)`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_distance_kto1(
        &self,
        lat1: &[f64],
        lon1: &[f64],
        lat2: f64,
        lon2: f64,
        out_s12: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            geodesic_distance_kto1_f64(lat1, lon1, lat2, lon2, out_s12, opts);
        } else {
            geodesic_distance_kto1_ellipsoid_f64(lat1, lon1, lat2, lon2, &self.geod, out_s12, opts);
        }
    }

    /// Hoisted `K->1` geodesic azimuth from `K` origins to one target `(lat2, lon2)`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_azimuth_kto1(
        &self,
        lat1: &[f64],
        lon1: &[f64],
        lat2: f64,
        lon2: f64,
        out_azi1: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            geodesic_azimuth_kto1_f64(lat1, lon1, lat2, lon2, out_azi1, opts);
        } else {
            geodesic_azimuth_kto1_ellipsoid_f64(lat1, lon1, lat2, lon2, &self.geod, out_azi1, opts);
        }
    }

    /// Hoisted `1->K` geodesic direct from one origin `(lat1, lon1)` along `K` `(azi1, s12)` rays.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_direct_1tok(
        &self,
        lat1: f64,
        lon1: f64,
        azi1: &[f64],
        s12: &[f64],
        out_lat2: &mut [f64],
        out_lon2: &mut [f64],
        out_azi2: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            geodesic_direct_1tok_f64(lat1, lon1, azi1, s12, out_lat2, out_lon2, out_azi2, opts);
        } else {
            geodesic_direct_1tok_ellipsoid_f64(
                lat1, lon1, azi1, s12, &self.geod, out_lat2, out_lon2, out_azi2, opts,
            );
        }
    }

    // -----------------------------------------------------------------------
    // Geodesic Lines, Sampling, Matrices & Polylines
    // -----------------------------------------------------------------------

    /// Construct a precomputed [`GeodLineState`] starting at `(lat1, lon1)` with azimuth `azi1`.
    #[inline]
    pub fn geodesic_line(&self, lat1: f64, lon1: f64, azi1: f64) -> GeodLineState {
        GeodLineState::new_ellipsoid(lat1, lon1, azi1, &self.geod)
    }

    /// Construct a precomputed [`GeodLineState`] connecting `(lat1, lon1)` to `(lat2, lon2)`,
    /// returning `(line, s12_m)`.
    #[inline]
    pub fn geodesic_line_between(
        &self,
        lat1: f64,
        lon1: f64,
        lat2: f64,
        lon2: f64,
    ) -> (GeodLineState, f64) {
        GeodLineState::from_inverse_ellipsoid(lat1, lon1, lat2, lon2, &self.geod)
    }

    /// Sample equally spaced intermediate points along the geodesic between `(lat1, lon1)` and
    /// `(lat2, lon2)`.
    #[cfg(any(feature = "std", feature = "alloc"))]
    #[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_intermediate(
        &self,
        lat1: f64,
        lon1: f64,
        lat2: f64,
        lon2: f64,
        n_points: Option<usize>,
        max_del_s: Option<f64>,
        include_start: bool,
        include_end: bool,
        opts: ExecOpts,
    ) -> Result<(Vec<f64>, Vec<f64>), DromicError> {
        if self.is_wgs84 {
            geodesic_intermediate(
                lat1,
                lon1,
                lat2,
                lon2,
                n_points,
                max_del_s,
                include_start,
                include_end,
                opts,
            )
        } else {
            geodesic_intermediate_ellipsoid(
                lat1,
                lon1,
                lat2,
                lon2,
                n_points,
                max_del_s,
                include_start,
                include_end,
                &self.geod,
                opts,
            )
        }
    }

    /// Fill the `(M, N)` row-major pairwise geodesic distance matrix.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_cdist(
        &self,
        lats1: &[f64],
        lons1: &[f64],
        lats2: &[f64],
        lons2: &[f64],
        out_mat: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            geodesic_cdist_f64(lats1, lons1, lats2, lons2, out_mat, opts);
        } else {
            geodesic_cdist_ellipsoid_f64(lats1, lons1, lats2, lons2, &self.geod, out_mat, opts);
        }
    }

    /// Fill the symmetric `(N, N)` row-major pairwise geodesic distance matrix.
    #[inline]
    pub fn geodesic_pdist_square(
        &self,
        lats: &[f64],
        lons: &[f64],
        out_mat: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            geodesic_pdist_square_f64(lats, lons, out_mat, opts);
        } else {
            geodesic_pdist_square_ellipsoid_f64(lats, lons, &self.geod, out_mat, opts);
        }
    }

    /// Fill the condensed upper-triangular `N * (N - 1) / 2` pairwise geodesic distance vector.
    #[inline]
    pub fn geodesic_pdist_condensed(
        &self,
        lats: &[f64],
        lons: &[f64],
        out_cond: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            geodesic_pdist_condensed_f64(lats, lons, out_cond, opts);
        } else {
            geodesic_pdist_condensed_ellipsoid_f64(lats, lons, &self.geod, out_cond, opts);
        }
    }

    /// Compute consecutive geodesic leg lengths in meters along a polyline.
    #[inline]
    pub fn geodesic_leg_lengths(
        &self,
        lats: &[f64],
        lons: &[f64],
        out: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            geodesic_leg_lengths_f64(lats, lons, out, opts);
        } else {
            geodesic_leg_lengths_ellipsoid_f64(lats, lons, &self.geod, out, opts);
        }
    }

    /// Compute total geodesic path length in meters along a polyline.
    #[inline]
    pub fn geodesic_path_length(&self, lats: &[f64], lons: &[f64], opts: ExecOpts) -> f64 {
        if self.is_wgs84 {
            geodesic_path_length_f64(lats, lons, opts)
        } else {
            geodesic_path_length_ellipsoid_f64(lats, lons, &self.geod, opts)
        }
    }

    // -----------------------------------------------------------------------
    // Polygons
    // -----------------------------------------------------------------------

    /// Compute Karney geodesic polygon `(area_m2, perimeter_m)` (or `(0.0, length_m)` if `polyline`).
    #[inline]
    pub fn geodesic_polygon_area_perimeter(
        &self,
        lats: &[f64],
        lons: &[f64],
        polyline: bool,
    ) -> (f64, f64) {
        if self.is_wgs84 {
            geodesic_polygon_area_perimeter(lats, lons, polyline)
        } else {
            geodesic_polygon_area_perimeter_ellipsoid(lats, lons, &self.geod, polyline)
        }
    }

    /// Compute Karney rhumb polygon `(area_m2, perimeter_m)` (or `(0.0, length_m)` if `polyline`).
    #[inline]
    pub fn rhumb_polygon_area_perimeter(
        &self,
        lats: &[f64],
        lons: &[f64],
        polyline: bool,
    ) -> (f64, f64) {
        if self.is_wgs84 {
            rhumb_polygon_area_perimeter(lats, lons, polyline)
        } else {
            rhumb_polygon_area_perimeter_ellipsoid(lats, lons, &self.rhumb, polyline)
        }
    }

    /// Create a streaming [`GeodPolygonArea`] accumulator bound to this ellipsoid.
    #[inline]
    pub fn geodesic_polygon_accumulator(&self, polyline: bool) -> GeodPolygonArea<'_> {
        GeodPolygonArea::new(&self.geod, polyline)
    }

    /// Create a streaming [`RhumbPolygonArea`] accumulator bound to this ellipsoid.
    #[inline]
    pub fn rhumb_polygon_accumulator(&self, polyline: bool) -> RhumbPolygonArea<'_> {
        RhumbPolygonArea::new(&self.rhumb, polyline)
    }

    // -----------------------------------------------------------------------
    // Geodesic-Rhumb (Loxodrome-Orthodrome) Intersections
    // -----------------------------------------------------------------------

    /// Closest intersection `(lat, lon, s_geod, s_rhumb)` between a geodesic ray and a rhumb line.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_rhumb_intersect(
        &self,
        lat_g: f64,
        lon_g: f64,
        azi_g: f64,
        lat_r: f64,
        lon_r: f64,
        azi_r: f64,
    ) -> (f64, f64, f64, f64) {
        if self.is_wgs84 {
            geodesic_rhumb_intersect_scalar(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r)
        } else {
            geodesic_rhumb_intersect_ellipsoid_scalar(
                lat_g,
                lon_g,
                azi_g,
                lat_r,
                lon_r,
                azi_r,
                &self.rhumb,
            )
        }
    }

    /// Batch closest geodesic–rhumb intersections.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_rhumb_intersect_batch(
        &self,
        lat_g: &[f64],
        lon_g: &[f64],
        azi_g: &[f64],
        lat_r: &[f64],
        lon_r: &[f64],
        azi_r: &[f64],
        out_lat: &mut [f64],
        out_lon: &mut [f64],
        out_s_geod: &mut [f64],
        out_s_rhumb: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            geodesic_rhumb_intersect_batch(
                lat_g,
                lon_g,
                azi_g,
                lat_r,
                lon_r,
                azi_r,
                out_lat,
                out_lon,
                out_s_geod,
                out_s_rhumb,
                opts,
            );
        } else {
            geodesic_rhumb_intersect_ellipsoid_batch(
                lat_g,
                lon_g,
                azi_g,
                lat_r,
                lon_r,
                azi_r,
                &self.rhumb,
                out_lat,
                out_lon,
                out_s_geod,
                out_s_rhumb,
                opts,
            );
        }
    }

    /// First intersection along the geodesic with `s_geod >= s_geod_min`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_rhumb_intersect_next(
        &self,
        lat_g: f64,
        lon_g: f64,
        azi_g: f64,
        lat_r: f64,
        lon_r: f64,
        azi_r: f64,
        s_geod_min: f64,
    ) -> (f64, f64, f64, f64) {
        if self.is_wgs84 {
            geodesic_rhumb_intersect_next_scalar(
                lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_min,
            )
        } else {
            geodesic_rhumb_intersect_next_ellipsoid_scalar(
                lat_g,
                lon_g,
                azi_g,
                lat_r,
                lon_r,
                azi_r,
                s_geod_min,
                &self.rhumb,
            )
        }
    }

    /// Batch first geodesic–rhumb intersections with `s_geod >= s_geod_min`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_rhumb_intersect_next_batch(
        &self,
        lat_g: &[f64],
        lon_g: &[f64],
        azi_g: &[f64],
        lat_r: &[f64],
        lon_r: &[f64],
        azi_r: &[f64],
        s_geod_min: &[f64],
        out_lat: &mut [f64],
        out_lon: &mut [f64],
        out_s_geod: &mut [f64],
        out_s_rhumb: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            geodesic_rhumb_intersect_next_batch(
                lat_g,
                lon_g,
                azi_g,
                lat_r,
                lon_r,
                azi_r,
                s_geod_min,
                out_lat,
                out_lon,
                out_s_geod,
                out_s_rhumb,
                opts,
            );
        } else {
            geodesic_rhumb_intersect_next_ellipsoid_batch(
                lat_g,
                lon_g,
                azi_g,
                lat_r,
                lon_r,
                azi_r,
                s_geod_min,
                &self.rhumb,
                out_lat,
                out_lon,
                out_s_geod,
                out_s_rhumb,
                opts,
            );
        }
    }

    /// Stack-allocated (`no_std`) enumeration of geodesic–rhumb intersections in `[s_geod_min, s_geod_max]`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_rhumb_intersections_within_into(
        &self,
        lat_g: f64,
        lon_g: f64,
        azi_g: f64,
        lat_r: f64,
        lon_r: f64,
        azi_r: f64,
        s_geod_min: f64,
        s_geod_max: f64,
        s_rhumb_max: Option<f64>,
        out: &mut [GeodRhumbHit],
    ) -> usize {
        if self.is_wgs84 {
            geodesic_rhumb_intersections_within_into(
                lat_g,
                lon_g,
                azi_g,
                lat_r,
                lon_r,
                azi_r,
                s_geod_min,
                s_geod_max,
                s_rhumb_max,
                out,
            )
        } else {
            geodesic_rhumb_intersections_within_ellipsoid_into(
                lat_g,
                lon_g,
                azi_g,
                lat_r,
                lon_r,
                azi_r,
                s_geod_min,
                s_geod_max,
                s_rhumb_max,
                &self.rhumb,
                out,
            )
        }
    }

    /// Enumerate all geodesic–rhumb intersections in `[s_geod_min, s_geod_max]` into a `Vec`.
    #[cfg(any(feature = "std", feature = "alloc"))]
    #[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_rhumb_intersections_within(
        &self,
        lat_g: f64,
        lon_g: f64,
        azi_g: f64,
        lat_r: f64,
        lon_r: f64,
        azi_r: f64,
        s_geod_min: f64,
        s_geod_max: f64,
        s_rhumb_max: Option<f64>,
        max_hits: usize,
    ) -> Vec<GeodRhumbHit> {
        if self.is_wgs84 {
            geodesic_rhumb_intersections_within_scalar(
                lat_g,
                lon_g,
                azi_g,
                lat_r,
                lon_r,
                azi_r,
                s_geod_min,
                s_geod_max,
                s_rhumb_max,
                max_hits,
            )
        } else {
            geodesic_rhumb_intersections_within_ellipsoid_scalar(
                lat_g,
                lon_g,
                azi_g,
                lat_r,
                lon_r,
                azi_r,
                s_geod_min,
                s_geod_max,
                s_rhumb_max,
                max_hits,
                &self.rhumb,
            )
        }
    }

    /// First intersection `(lat, lon, s_geod, s_rhumb)` between a finite geodesic segment and a finite rhumb segment.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_rhumb_segment_intersect(
        &self,
        lat_g1: f64,
        lon_g1: f64,
        lat_g2: f64,
        lon_g2: f64,
        lat_r1: f64,
        lon_r1: f64,
        lat_r2: f64,
        lon_r2: f64,
    ) -> (f64, f64, f64, f64) {
        if self.is_wgs84 {
            geodesic_rhumb_segment_intersect_scalar(
                lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2,
            )
        } else {
            geodesic_rhumb_segment_intersect_ellipsoid_scalar(
                lat_g1,
                lon_g1,
                lat_g2,
                lon_g2,
                lat_r1,
                lon_r1,
                lat_r2,
                lon_r2,
                &self.rhumb,
            )
        }
    }

    /// Batch first intersections between finite geodesic and rhumb segments.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_rhumb_segment_intersect_batch(
        &self,
        lat_g1: &[f64],
        lon_g1: &[f64],
        lat_g2: &[f64],
        lon_g2: &[f64],
        lat_r1: &[f64],
        lon_r1: &[f64],
        lat_r2: &[f64],
        lon_r2: &[f64],
        out_lat: &mut [f64],
        out_lon: &mut [f64],
        out_s_geod: &mut [f64],
        out_s_rhumb: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            geodesic_rhumb_segment_intersect_batch(
                lat_g1,
                lon_g1,
                lat_g2,
                lon_g2,
                lat_r1,
                lon_r1,
                lat_r2,
                lon_r2,
                out_lat,
                out_lon,
                out_s_geod,
                out_s_rhumb,
                opts,
            );
        } else {
            geodesic_rhumb_segment_intersect_ellipsoid_batch(
                lat_g1,
                lon_g1,
                lat_g2,
                lon_g2,
                lat_r1,
                lon_r1,
                lat_r2,
                lon_r2,
                &self.rhumb,
                out_lat,
                out_lon,
                out_s_geod,
                out_s_rhumb,
                opts,
            );
        }
    }

    /// All intersections (`0..=3`) between a finite geodesic segment and a finite rhumb segment,
    /// sorted by ascending `s_geod`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn geodesic_rhumb_segment_intersections(
        &self,
        lat_g1: f64,
        lon_g1: f64,
        lat_g2: f64,
        lon_g2: f64,
        lat_r1: f64,
        lon_r1: f64,
        lat_r2: f64,
        lon_r2: f64,
    ) -> SegmentIntersections {
        if self.is_wgs84 {
            geodesic_rhumb_segment_intersections_scalar(
                lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2,
            )
        } else {
            geodesic_rhumb_segment_intersections_ellipsoid_scalar(
                lat_g1,
                lon_g1,
                lat_g2,
                lon_g2,
                lat_r1,
                lon_r1,
                lat_r2,
                lon_r2,
                &self.rhumb,
            )
        }
    }

    // -----------------------------------------------------------------------
    // Rhumb-Rhumb (Loxodrome-Loxodrome) Intersections
    // -----------------------------------------------------------------------

    /// Closest intersection `(lat, lon, s1, s2)` between two unbounded rhumb lines.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn rhumb_intersect(
        &self,
        lat1: f64,
        lon1: f64,
        azi1: f64,
        lat2: f64,
        lon2: f64,
        azi2: f64,
    ) -> (f64, f64, f64, f64) {
        if self.is_wgs84 {
            rhumb_intersect_scalar(lat1, lon1, azi1, lat2, lon2, azi2)
        } else {
            rhumb_intersect_ellipsoid_scalar(lat1, lon1, azi1, lat2, lon2, azi2, &self.rhumb)
        }
    }

    /// Batch closest rhumb–rhumb intersections.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn rhumb_intersect_batch(
        &self,
        lat1: &[f64],
        lon1: &[f64],
        azi1: &[f64],
        lat2: &[f64],
        lon2: &[f64],
        azi2: &[f64],
        out_lat: &mut [f64],
        out_lon: &mut [f64],
        out_s1: &mut [f64],
        out_s2: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            rhumb_intersect_batch(
                lat1, lon1, azi1, lat2, lon2, azi2, out_lat, out_lon, out_s1, out_s2, opts,
            );
        } else {
            rhumb_intersect_ellipsoid_batch(
                lat1,
                lon1,
                azi1,
                lat2,
                lon2,
                azi2,
                &self.rhumb,
                out_lat,
                out_lon,
                out_s1,
                out_s2,
                opts,
            );
        }
    }

    /// First intersection `(lat, lon, s1, s2)` between two finite shortest rhumb segments.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn rhumb_segment_intersect(
        &self,
        lat1: f64,
        lon1: f64,
        lat2: f64,
        lon2: f64,
        lat3: f64,
        lon3: f64,
        lat4: f64,
        lon4: f64,
    ) -> (f64, f64, f64, f64) {
        if self.is_wgs84 {
            rhumb_segment_intersect_scalar(lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4)
        } else {
            rhumb_segment_intersect_ellipsoid_scalar(
                lat1,
                lon1,
                lat2,
                lon2,
                lat3,
                lon3,
                lat4,
                lon4,
                &self.rhumb,
            )
        }
    }

    /// Batch first intersections between finite shortest rhumb segments.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn rhumb_segment_intersect_batch(
        &self,
        lat1: &[f64],
        lon1: &[f64],
        lat2: &[f64],
        lon2: &[f64],
        lat3: &[f64],
        lon3: &[f64],
        lat4: &[f64],
        lon4: &[f64],
        out_lat: &mut [f64],
        out_lon: &mut [f64],
        out_s1: &mut [f64],
        out_s2: &mut [f64],
        opts: ExecOpts,
    ) {
        if self.is_wgs84 {
            rhumb_segment_intersect_batch(
                lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4, out_lat, out_lon, out_s1, out_s2,
                opts,
            );
        } else {
            rhumb_segment_intersect_ellipsoid_batch(
                lat1,
                lon1,
                lat2,
                lon2,
                lat3,
                lon3,
                lat4,
                lon4,
                &self.rhumb,
                out_lat,
                out_lon,
                out_s1,
                out_s2,
                opts,
            );
        }
    }

    /// All intersections (`0..=2`) between two finite shortest rhumb segments, sorted by ascending `s1`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn rhumb_segment_intersections(
        &self,
        lat1: f64,
        lon1: f64,
        lat2: f64,
        lon2: f64,
        lat3: f64,
        lon3: f64,
        lat4: f64,
        lon4: f64,
    ) -> RhumbSegmentIntersections {
        if self.is_wgs84 {
            rhumb_segment_intersections_scalar(lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4)
        } else {
            rhumb_segment_intersections_ellipsoid_scalar(
                lat1,
                lon1,
                lat2,
                lon2,
                lat3,
                lon3,
                lat4,
                lon4,
                &self.rhumb,
            )
        }
    }

    // -----------------------------------------------------------------------
    // Optional geo-types Helpers
    // -----------------------------------------------------------------------

    /// Hole-aware geodesic `(area_m2, perimeter_m)` of a [`geo_types::Polygon`].
    #[cfg(feature = "geo-types")]
    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    #[inline]
    pub fn geodesic_polygon_area_perimeter_geo(
        &self,
        poly: &geo_types::Polygon<f64>,
    ) -> (f64, f64) {
        crate::geo_interop::geodesic_polygon_area_perimeter_geo(poly, self)
    }

    /// Hole-aware rhumb `(area_m2, perimeter_m)` of a [`geo_types::Polygon`].
    #[cfg(feature = "geo-types")]
    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    #[inline]
    pub fn rhumb_polygon_area_perimeter_geo(&self, poly: &geo_types::Polygon<f64>) -> (f64, f64) {
        crate::geo_interop::rhumb_polygon_area_perimeter_geo(poly, self)
    }

    /// Total geodesic length in meters of a [`geo_types::LineString`].
    #[cfg(feature = "geo-types")]
    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    #[inline]
    pub fn geodesic_linestring_length(
        &self,
        line: &geo_types::LineString<f64>,
        opts: ExecOpts,
    ) -> f64 {
        crate::geo_interop::geodesic_linestring_length(line, self, opts)
    }

    /// Geodesic distance in meters between two [`geo_types::Point`] coordinates (`x = lon, y = lat`).
    #[cfg(feature = "geo-types")]
    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    #[inline]
    pub fn geodesic_point_distance(
        &self,
        p1: geo_types::Point<f64>,
        p2: geo_types::Point<f64>,
    ) -> f64 {
        crate::geo_interop::geodesic_point_distance(p1, p2, self)
    }

    /// Rhumb distance in meters between two [`geo_types::Point`] coordinates (`x = lon, y = lat`).
    #[cfg(feature = "geo-types")]
    #[cfg_attr(docsrs, doc(cfg(feature = "geo-types")))]
    #[inline]
    pub fn rhumb_point_distance(
        &self,
        p1: geo_types::Point<f64>,
        p2: geo_types::Point<f64>,
    ) -> f64 {
        crate::geo_interop::rhumb_point_distance(p1, p2, self)
    }

    // --- 3-D Geodetic / ECEF / ENU / NED / AER / Line-of-Sight / Horizon ---

    /// Convert geodetic `(lat_deg, lon_deg, h_m)` to Cartesian ECEF `(x, y, z)` in meters.
    #[inline]
    pub fn geodetic_to_ecef(&self, lat: f64, lon: f64, h: f64) -> (f64, f64, f64) {
        if self.is_wgs84 {
            crate::cartesian::geodetic_to_ecef_scalar(lat, lon, h)
        } else {
            crate::cartesian::geodetic_to_ecef_ellipsoid_scalar(lat, lon, h, &self.rhumb)
        }
    }

    /// Convert Cartesian ECEF `(x, y, z)` in meters to geodetic `(lat_deg, lon_deg, h_m)`.
    #[inline]
    pub fn ecef_to_geodetic(&self, x: f64, y: f64, z: f64) -> (f64, f64, f64) {
        if self.is_wgs84 {
            crate::cartesian::ecef_to_geodetic_scalar(x, y, z)
        } else {
            crate::cartesian::ecef_to_geodetic_ellipsoid_scalar(x, y, z, &self.rhumb)
        }
    }

    /// Convert geodetic `(lat, lon, h)` to local `(East, North, Up)` meters at `(lat0, lon0, h0)`.
    #[inline]
    pub fn geodetic_to_enu(
        &self,
        lat: f64,
        lon: f64,
        h: f64,
        lat0: f64,
        lon0: f64,
        h0: f64,
    ) -> (f64, f64, f64) {
        if self.is_wgs84 {
            crate::cartesian::geodetic_to_enu_scalar(lat, lon, h, lat0, lon0, h0)
        } else {
            crate::cartesian::geodetic_to_enu_ellipsoid_scalar(
                lat,
                lon,
                h,
                lat0,
                lon0,
                h0,
                &self.rhumb,
            )
        }
    }

    /// Convert local `(East, North, Up)` meters at `(lat0, lon0, h0)` to geodetic `(lat, lon, h)`.
    #[inline]
    pub fn enu_to_geodetic(
        &self,
        e: f64,
        n: f64,
        u: f64,
        lat0: f64,
        lon0: f64,
        h0: f64,
    ) -> (f64, f64, f64) {
        if self.is_wgs84 {
            crate::cartesian::enu_to_geodetic_scalar(e, n, u, lat0, lon0, h0)
        } else {
            crate::cartesian::enu_to_geodetic_ellipsoid_scalar(e, n, u, lat0, lon0, h0, &self.rhumb)
        }
    }

    /// Convert geodetic `(lat, lon, h)` to local `(azimuth_deg, elevation_deg, slant_range_m)`.
    #[inline]
    pub fn geodetic_to_aer(
        &self,
        lat: f64,
        lon: f64,
        h: f64,
        lat0: f64,
        lon0: f64,
        h0: f64,
    ) -> (f64, f64, f64) {
        if self.is_wgs84 {
            crate::cartesian::geodetic_to_aer_scalar(lat, lon, h, lat0, lon0, h0)
        } else {
            crate::cartesian::geodetic_to_aer_ellipsoid_scalar(
                lat,
                lon,
                h,
                lat0,
                lon0,
                h0,
                &self.rhumb,
            )
        }
    }

    /// Convert local `(azimuth_deg, elevation_deg, slant_range_m)` to geodetic `(lat, lon, h)`.
    #[inline]
    pub fn aer_to_geodetic(
        &self,
        azi: f64,
        elev: f64,
        slant_range: f64,
        lat0: f64,
        lon0: f64,
        h0: f64,
    ) -> (f64, f64, f64) {
        if self.is_wgs84 {
            crate::cartesian::aer_to_geodetic_scalar(azi, elev, slant_range, lat0, lon0, h0)
        } else {
            crate::cartesian::aer_to_geodetic_ellipsoid_scalar(
                azi,
                elev,
                slant_range,
                lat0,
                lon0,
                h0,
                &self.rhumb,
            )
        }
    }

    /// Test exact line-of-sight between `(lat1, lon1, h1)` and `(lat2, lon2, h2)`.
    #[inline]
    pub fn geodetic_line_of_sight(
        &self,
        lat1: f64,
        lon1: f64,
        h1: f64,
        lat2: f64,
        lon2: f64,
        h2: f64,
    ) -> (bool, f64, f64) {
        if self.is_wgs84 {
            crate::cartesian::geodetic_line_of_sight_scalar(lat1, lon1, h1, lat2, lon2, h2)
        } else {
            crate::cartesian::geodetic_line_of_sight_ellipsoid_scalar(
                lat1,
                lon1,
                h1,
                lat2,
                lon2,
                h2,
                &self.rhumb,
            )
        }
    }

    /// Compute the first pierce point `(lat_deg, lon_deg, slant_range_m)` of a 3-D ray on this ellipsoid.
    #[inline]
    pub fn ray_ellipsoid_intersect(
        &self,
        lat0: f64,
        lon0: f64,
        h0: f64,
        azi: f64,
        elev: f64,
    ) -> (f64, f64, f64) {
        if self.is_wgs84 {
            crate::cartesian::ray_ellipsoid_intersect_scalar(lat0, lon0, h0, azi, elev)
        } else {
            crate::cartesian::ray_ellipsoid_intersect_ellipsoid_scalar(
                lat0,
                lon0,
                h0,
                azi,
                elev,
                &self.rhumb,
            )
        }
    }

    /// Exact geometric horizon `(slant_range_m, ground_dist_m, dip_deg)` along `azi_deg`.
    #[inline]
    pub fn geodetic_horizon(&self, lat: f64, lon: f64, h: f64, azi: f64) -> (f64, f64, f64) {
        if self.is_wgs84 {
            crate::cartesian::geodetic_horizon_scalar(lat, lon, h, azi)
        } else {
            crate::cartesian::geodetic_horizon_ellipsoid_scalar(
                lat,
                lon,
                h,
                azi,
                &self.rhumb,
                &self.geod,
            )
        }
    }
}

/// WGS 84 reference ellipsoid preset (`Ellipsoid::WGS84`).
pub const WGS84: Ellipsoid = Ellipsoid::WGS84;
/// GRS 80 reference ellipsoid preset (`Ellipsoid::GRS80`).
pub const GRS80: Ellipsoid = Ellipsoid::GRS80;
/// NAD 83 reference ellipsoid preset (`Ellipsoid::NAD83`).
pub const NAD83: Ellipsoid = Ellipsoid::NAD83;
/// Clarke 1866 reference ellipsoid preset (`Ellipsoid::CLARKE1866`).
pub const CLARKE1866: Ellipsoid = Ellipsoid::CLARKE1866;
/// FAI aviation sphere preset (`Ellipsoid::FAI_SPHERE`).
pub const FAI_SPHERE: Ellipsoid = Ellipsoid::FAI_SPHERE;
/// Mars IAU 2000 reference ellipsoid preset (`Ellipsoid::MARS`).
pub const MARS: Ellipsoid = Ellipsoid::MARS;
/// Lunar IAU 2000 reference sphere preset (`Ellipsoid::MOON`).
pub const MOON: Ellipsoid = Ellipsoid::MOON;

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

        assert!(matches!(
            EllipsoidParams::new(0.0, 0.0),
            Err(DromicError::InvalidSemiMajorAxis { .. })
        ));
        assert!(matches!(
            EllipsoidParams::new(-1.0, 0.0),
            Err(DromicError::InvalidSemiMajorAxis { .. })
        ));
        assert!(matches!(
            EllipsoidParams::new(f64::NAN, 0.0),
            Err(DromicError::InvalidSemiMajorAxis { .. })
        ));
        assert!(matches!(
            EllipsoidParams::new(6_378_137.0, 0.02),
            Err(DromicError::InvalidFlattening { .. })
        ));
        assert!(matches!(
            EllipsoidParams::from_inv_f(6_378_137.0, f64::NAN),
            Err(DromicError::InvalidInverseFlattening { .. })
        ));
        assert!(EllipsoidParams::from_packed_29(&[0.0; 28]).is_none());
    }

    #[test]
    fn all_seven_presets_match_runtime_constructors_and_python_constants() {
        let presets: &[(Ellipsoid, f64, f64)] = &[
            (Ellipsoid::WGS84, 6_378_137.0, 1.0 / 298.257_223_563),
            (Ellipsoid::GRS80, 6_378_137.0, 1.0 / 298.257_222_101),
            (Ellipsoid::NAD83, 6_378_137.0, 1.0 / 298.257_222_101),
            (
                Ellipsoid::CLARKE1866,
                6_378_206.4,
                1.0 - 6_356_583.8 / 6_378_206.4,
            ),
            (Ellipsoid::FAI_SPHERE, 6_371_000.0, 0.0),
            (
                Ellipsoid::MARS,
                3_396_190.0,
                (3_396_190.0 - 3_376_200.0) / 3_396_190.0,
            ),
            (Ellipsoid::MOON, 1_737_400.0, 0.0),
        ];

        for &(preset, a, f) in presets {
            let built = Ellipsoid::new(a, f).unwrap();
            assert_eq!(preset.a().to_bits(), a.to_bits());
            assert_eq!(preset.f().to_bits(), f.to_bits());
            assert_eq!(preset.rhumb_params(), built.rhumb_params());
            assert_eq!(
                preset.geodesic_params().a.to_bits(),
                built.geodesic_params().a.to_bits()
            );
            assert_eq!(
                preset.geodesic_params().f.to_bits(),
                built.geodesic_params().f.to_bits()
            );
            assert_eq!(
                preset.geodesic_params().b.to_bits(),
                built.geodesic_params().b.to_bits()
            );
            assert_eq!(preset.geodesic_params().a3x, built.geodesic_params().a3x);
            assert_eq!(preset.geodesic_params().c3x, built.geodesic_params().c3x);
            assert_eq!(preset.geodesic_params().c4x, built.geodesic_params().c4x);
            // c2 / es / etol2: verify exact or <= 1 ULP between const_atanh_small and libm/std
            assert!(
                (preset.geodesic_params().c2 - built.geodesic_params().c2).abs()
                    <= 2.0 * f64::EPSILON * built.geodesic_params().c2
            );
            assert!(
                (preset.geodesic_params().es - built.geodesic_params().es).abs()
                    <= 2.0 * f64::EPSILON
            );
            assert!(
                (preset.geodesic_params().etol2 - built.geodesic_params().etol2).abs()
                    <= 2.0 * f64::EPSILON * built.geodesic_params().etol2
            );
        }

        assert_eq!(Ellipsoid::GRS80, Ellipsoid::NAD83);
        assert!(Ellipsoid::FAI_SPHERE.is_sphere());
        assert!(Ellipsoid::MOON.is_sphere());
        assert!(!Ellipsoid::WGS84.is_sphere());
        assert_eq!(Ellipsoid::default(), Ellipsoid::WGS84);
    }

    #[test]
    fn facade_delegation_is_bitwise_identical_to_kernels() {
        let (a1, a2, s12) = Ellipsoid::WGS84.geodesic_inverse(36.85, -76.29, 50.80, -1.09);
        let (ka1, ka2, ks12) = geodesic_inverse_scalar(36.85, -76.29, 50.80, -1.09);
        assert_eq!(a1.to_bits(), ka1.to_bits());
        assert_eq!(a2.to_bits(), ka2.to_bits());
        assert_eq!(s12.to_bits(), ks12.to_bits());

        let (ra, rs) = Ellipsoid::MARS.rhumb_inverse(10.0, 20.0, -30.0, 50.0);
        let (kra, krs) =
            rhumb_inverse_ellipsoid_scalar(10.0, 20.0, -30.0, 50.0, Ellipsoid::MARS.rhumb_params());
        assert_eq!(ra.to_bits(), kra.to_bits());
        assert_eq!(rs.to_bits(), krs.to_bits());

        let (ma1, ma2, ms) = Ellipsoid::MARS.geodesic_inverse(10.0, 20.0, -30.0, 50.0);
        let (kma1, kma2, kms) = geodesic_inverse_ellipsoid_scalar(
            10.0,
            20.0,
            -30.0,
            50.0,
            Ellipsoid::MARS.geodesic_params(),
        );
        assert_eq!(ma1.to_bits(), kma1.to_bits());
        assert_eq!(ma2.to_bits(), kma2.to_bits());
        assert_eq!(ms.to_bits(), kms.to_bits());

        let (ga, gp) = Ellipsoid::WGS84.geodesic_polygon_area_perimeter(
            &[0.0, 0.0, 1.0, 1.0],
            &[0.0, 1.0, 1.0, 0.0],
            false,
        );
        let (kga, kgp) =
            geodesic_polygon_area_perimeter(&[0.0, 0.0, 1.0, 1.0], &[0.0, 1.0, 1.0, 0.0], false);
        assert_eq!(ga.to_bits(), kga.to_bits());
        assert_eq!(gp.to_bits(), kgp.to_bits());

        let hits = Ellipsoid::WGS84
            .geodesic_rhumb_segment_intersections(0.0, 0.0, 20.0, 20.0, 20.0, 0.0, 0.0, 20.0);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0], hits.as_slice()[0]);
        let collected_count = (&hits).into_iter().count();
        assert_eq!(collected_count, 1);
        let owned_count = hits.into_iter().count();
        assert_eq!(owned_count, 1);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serde_trait_bounds_and_validation() {
        fn assert_serde<T: serde::Serialize + serde::de::DeserializeOwned>() {}

        assert_serde::<DromicError>();
        assert_serde::<Ellipsoid>();
        assert_serde::<EllipsoidParams>();
        assert_serde::<GeodesicEllipsoid>();
        assert_serde::<GenInverseResult>();
        assert_serde::<GeodLineState>();
        assert_serde::<ExecOpts>();
        assert_serde::<GeodRhumbHit>();
        assert_serde::<SegmentIntersections>();
        assert_serde::<crate::RhumbPoint>();
        assert_serde::<crate::RhumbLine>();
        #[cfg(any(feature = "std", feature = "alloc"))]
        assert_serde::<crate::RhumbPointTable>();

        // Verify TryFrom<EllipsoidSerde> validates invalid flattening on deserialize
        let valid_raw = EllipsoidSerde::from(Ellipsoid::MARS);
        assert_eq!(Ellipsoid::try_from(valid_raw).unwrap(), Ellipsoid::MARS);
        let bad_raw = EllipsoidSerde {
            a: 6_378_137.0,
            f: 0.25,
        };
        assert!(matches!(
            Ellipsoid::try_from(bad_raw),
            Err(DromicError::InvalidFlattening { .. })
        ));
    }
}
