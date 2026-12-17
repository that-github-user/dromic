//! Ergonomic typed wrappers over packed WGS84 rhumb state buffers:
//! [`RhumbPoint`], [`RhumbLine`], and [`RhumbPointTable`].
//!
//! Each wrapper stores the exact binary layout defined in [`crate::table`]
//! (`11`-`f64` point rows, `17`-`f64` rhumb line state, `(V, 11)` packed tables) and delegates
//! directly to the underlying kernels for bitwise-identical, `0-ULP` deterministic results.

#[cfg(any(feature = "std", feature = "alloc"))]
use alloc::{vec, vec::Vec};
#[cfg(feature = "std")]
use std::sync::OnceLock;

use crate::error::DromicError;
use crate::pool::ExecOpts;
use crate::rhumb::scalar::rhumb_inverse_scalar;
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::spatial::EcefPointBvh;
use crate::table::{
    RHUMB_LINE_LEN, RHUMB_POINT_LEN, pack_rhumb_line, pack_rhumb_point, rhumb_line_pos_batch,
    rhumb_line_pos_batch_f32, rhumb_line_pos_scalar, rhumb_point_azimuth, rhumb_point_distance,
    rhumb_point_inverse,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::table::{
    build_point_table, table_azimuth_1tok, table_azimuth_edges, table_build_ecef, table_cdist,
    table_distance_1tok, table_distance_edges, table_inverse_1tok, table_inverse_edges,
    table_nearest_k_geodesic, table_nearest_k_geodesic_indexed, table_nearest_k_rhumb,
    table_nearest_k_rhumb_indexed, table_pdist_condensed, table_pdist_square,
    table_within_radius_geodesic, table_within_radius_geodesic_indexed, table_within_radius_rhumb,
    table_within_radius_rhumb_indexed,
};

/// Precomputed WGS84 rhumb point state (`11`-`f64` layout compatible with [`crate::table`]).
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RhumbPoint {
    state: [f64; RHUMB_POINT_LEN],
}

impl RhumbPoint {
    /// Precompute WGS84 rhumb vertex state for `(lat, lon)` in degrees.
    #[inline]
    pub fn new(lat: f64, lon: f64) -> Self {
        Self {
            state: pack_rhumb_point(lat, lon),
        }
    }

    /// Construct from an exact `11`-`f64` packed state slice.
    #[inline]
    pub fn from_packed(buf: &[f64]) -> Result<Self, DromicError> {
        if buf.len() != RHUMB_POINT_LEN {
            return Err(DromicError::InvalidBufferLength {
                expected: RHUMB_POINT_LEN,
                actual: buf.len(),
            });
        }
        let mut state = [0.0; RHUMB_POINT_LEN];
        state.copy_from_slice(buf);
        Ok(Self { state })
    }

    /// Borrow the underlying packed `11`-`f64` state buffer.
    #[inline]
    pub const fn as_packed(&self) -> &[f64; RHUMB_POINT_LEN] {
        &self.state
    }

    /// Consume into the underlying packed `11`-`f64` state array.
    #[inline]
    pub const fn into_packed(self) -> [f64; RHUMB_POINT_LEN] {
        self.state
    }

    /// Stored geodetic latitude in degrees.
    #[inline]
    pub const fn lat(&self) -> f64 {
        self.state[0]
    }

    /// Stored geodetic longitude in degrees.
    #[inline]
    pub const fn lon(&self) -> f64 {
        self.state[1]
    }

    /// Solve the WGS84 rhumb inverse problem `(azi_deg, distance_m)` from `self` to `other`.
    #[inline]
    pub fn inverse_to(&self, other: &Self) -> (f64, f64) {
        rhumb_point_inverse(&self.state, &other.state)
    }

    /// Compute the WGS84 rhumb distance in meters from `self` to `other`.
    #[inline]
    pub fn distance_to(&self, other: &Self) -> f64 {
        rhumb_point_distance(&self.state, &other.state)
    }

    /// Compute the WGS84 rhumb azimuth in degrees `[0, 360)` from `self` to `other`.
    #[inline]
    pub fn azimuth_to(&self, other: &Self) -> f64 {
        rhumb_point_azimuth(&self.state, &other.state)
    }
}

/// Precomputed WGS84 rhumb line state (`17`-`f64` layout compatible with [`crate::table`])
/// for fast repeated evaluations along a fixed constant-bearing course.
///
/// # Example
///
/// ```
/// use dromic_core::RhumbLine;
///
/// let (line, s12) = RhumbLine::from_inverse(36.85, -76.29, 50.80, -1.09);
/// let (lat2, lon2) = line.position(s12);
/// assert!((lat2 - 50.80).abs() < 1e-11);
/// assert!((lon2 - (-1.09)).abs() < 1e-11);
/// ```
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RhumbLine {
    state: [f64; RHUMB_LINE_LEN],
}

impl RhumbLine {
    /// Precompute a WGS84 rhumb line starting at `(lat1, lon1)` with constant azimuth `azi` (degrees).
    #[inline]
    pub fn new(lat1: f64, lon1: f64, azi: f64) -> Self {
        Self {
            state: pack_rhumb_line(lat1, lon1, azi),
        }
    }

    /// Construct a WGS84 rhumb line connecting `(lat1, lon1)` to `(lat2, lon2)`, returning
    /// `(line, distance_m)`.
    #[inline]
    pub fn from_inverse(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> (Self, f64) {
        let (azi, s12) = rhumb_inverse_scalar(lat1, lon1, lat2, lon2);
        (Self::new(lat1, lon1, azi), s12)
    }

    /// Construct from an exact `17`-`f64` packed state slice.
    #[inline]
    pub fn from_packed(buf: &[f64]) -> Result<Self, DromicError> {
        if buf.len() != RHUMB_LINE_LEN {
            return Err(DromicError::InvalidBufferLength {
                expected: RHUMB_LINE_LEN,
                actual: buf.len(),
            });
        }
        let mut state = [0.0; RHUMB_LINE_LEN];
        state.copy_from_slice(buf);
        Ok(Self { state })
    }

    /// Borrow the underlying packed `17`-`f64` state buffer.
    #[inline]
    pub const fn as_packed(&self) -> &[f64; RHUMB_LINE_LEN] {
        &self.state
    }

    /// Consume into the underlying packed `17`-`f64` state array.
    #[inline]
    pub const fn into_packed(self) -> [f64; RHUMB_LINE_LEN] {
        self.state
    }

    /// Start latitude in degrees.
    #[inline]
    pub const fn lat1(&self) -> f64 {
        self.state[0]
    }

    /// Normalized start longitude in `[-180, 180)` degrees.
    #[inline]
    pub const fn lon1(&self) -> f64 {
        self.state[2]
    }

    /// Evaluate `(lat2, lon2)` in degrees at signed distance `s12` meters along the rhumb line.
    #[inline]
    pub fn position(&self, s12: f64) -> (f64, f64) {
        rhumb_line_pos_scalar(s12, &self.state)
    }

    /// Evaluate `(lat2, lon2)` for a batch of `f64` distances along this rhumb line.
    #[inline]
    pub fn position_batch(
        &self,
        s12: &[f64],
        out_lat: &mut [f64],
        out_lon: &mut [f64],
        opts: ExecOpts,
    ) {
        rhumb_line_pos_batch(s12, &self.state, out_lat, out_lon, opts);
    }

    /// Evaluate `(lat2, lon2)` for a batch of `f32` distances along this rhumb line.
    #[inline]
    pub fn position_batch_f32(
        &self,
        s12: &[f32],
        out_lat: &mut [f64],
        out_lon: &mut [f64],
        opts: ExecOpts,
    ) {
        rhumb_line_pos_batch_f32(s12, &self.state, out_lat, out_lon, opts);
    }
}

/// Minimum vertex count for lazily constructing an [`EcefPointBvh`] on spatial queries.
#[cfg(feature = "std")]
const LAZY_BVH_MIN_VERTS: usize = 1_024;

/// Owned table of precomputed WGS84 rhumb vertices (`(V, 11)` packed layout) supporting fast
/// edge queries, `1->K` fans, pairwise matrices, and ECEF-prefiltered spatial radius / k-NN search.
///
/// # Example
///
/// ```
/// use dromic_core::RhumbPointTable;
/// use dromic_core::pool::ExecOpts;
///
/// let lats = [36.85, 50.80, 40.7128, 51.5074];
/// let lons = [-76.29, -1.09, -74.0060, -0.1278];
/// let table = RhumbPointTable::new(&lats, &lons, ExecOpts::SERIAL).unwrap();
/// assert_eq!(table.len(), 4);
///
/// let mut edge_dists = [0.0; 2];
/// table.distance_edges(&[0, 2], &[1, 3], &mut edge_dists, ExecOpts::SERIAL);
/// assert!(edge_dists[0] > 5_000_000.0 && edge_dists[1] > 5_000_000.0);
///
/// let (idx, dists) = table.nearest_k_rhumb(40.7, -74.0, 2, ExecOpts::SERIAL);
/// assert_eq!(idx[0], 2);
/// assert!(dists[0] < dists[1]);
/// ```
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
#[derive(Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RhumbPointTable {
    state: Vec<f64>,
    ecef: Option<Vec<f64>>,
    #[cfg(feature = "std")]
    #[cfg_attr(feature = "serde", serde(skip))]
    bvh: OnceLock<EcefPointBvh>,
    #[cfg(not(feature = "std"))]
    #[cfg_attr(feature = "serde", serde(skip))]
    bvh: Option<EcefPointBvh>,
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl Clone for RhumbPointTable {
    fn clone(&self) -> Self {
        #[cfg(feature = "std")]
        let bvh = {
            let cell = OnceLock::new();
            if let Some(tree) = self.bvh.get() {
                let _ = cell.set(tree.clone());
            }
            cell
        };
        #[cfg(not(feature = "std"))]
        let bvh = self.bvh.clone();
        Self {
            state: self.state.clone(),
            ecef: self.ecef.clone(),
            bvh,
        }
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl PartialEq for RhumbPointTable {
    fn eq(&self, other: &Self) -> bool {
        self.state == other.state && self.ecef == other.ecef
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
impl RhumbPointTable {
    /// Build a precomputed WGS84 vertex table from equal-length `(lats, lons)` slices in degrees.
    pub fn new(lats: &[f64], lons: &[f64], opts: ExecOpts) -> Result<Self, DromicError> {
        if lats.len() != lons.len() {
            return Err(DromicError::LengthMismatch {
                expected: lats.len(),
                actual: lons.len(),
            });
        }
        let mut state = vec![0.0; lats.len() * RHUMB_POINT_LEN];
        build_point_table(lats, lons, &mut state, opts);
        Ok(Self {
            state,
            ecef: None,
            #[cfg(feature = "std")]
            bvh: OnceLock::new(),
            #[cfg(not(feature = "std"))]
            bvh: None,
        })
    }

    /// Wrap an existing packed `(V * 11)` state vector without recomputation.
    pub fn from_packed(state: Vec<f64>) -> Result<Self, DromicError> {
        if !state.len().is_multiple_of(RHUMB_POINT_LEN) {
            return Err(DromicError::InvalidBufferLength {
                expected: RHUMB_POINT_LEN,
                actual: state.len(),
            });
        }
        Ok(Self {
            state,
            ecef: None,
            #[cfg(feature = "std")]
            bvh: OnceLock::new(),
            #[cfg(not(feature = "std"))]
            bvh: None,
        })
    }

    /// Precompute and cache the 3-D WGS84 ECEF coordinates used by spatial radius and k-NN queries.
    pub fn ensure_ecef(&mut self, opts: ExecOpts) -> &[f64] {
        if self.ecef.is_none() {
            let mut ecef = vec![0.0; self.len() * 3];
            table_build_ecef(&self.state, &mut ecef, opts);
            self.ecef = Some(ecef);
        }
        self.ecef.as_deref().unwrap_or(&[])
    }

    /// Precompute and cache the 3-D ECEF [`EcefPointBvh`] spatial index for `O(log V)`
    /// multi-query `within_radius` and `nearest_k` searches.
    pub fn ensure_spatial_index(&mut self, opts: ExecOpts) -> &EcefPointBvh {
        if self.ecef.is_none() {
            let mut ecef = vec![0.0; self.len() * 3];
            table_build_ecef(&self.state, &mut ecef, opts);
            self.ecef = Some(ecef);
        }
        let ecef = self.ecef.as_deref().unwrap_or(&[]);
        #[cfg(feature = "std")]
        {
            self.bvh.get_or_init(|| EcefPointBvh::build(ecef))
        }
        #[cfg(not(feature = "std"))]
        {
            self.bvh.get_or_insert_with(|| EcefPointBvh::build(ecef))
        }
    }

    /// Borrow the cached [`EcefPointBvh`] if built, or lazily initialize it when `ecef` is cached
    /// and `self.len() >= 1024` (under `std`).
    #[inline]
    fn get_or_lazy_bvh(&self) -> Option<&EcefPointBvh> {
        #[cfg(feature = "std")]
        {
            if let Some(tree) = self.bvh.get() {
                return Some(tree);
            }
            if let Some(ecef) = self.ecef.as_deref()
                && self.len() >= LAZY_BVH_MIN_VERTS
            {
                return Some(self.bvh.get_or_init(|| EcefPointBvh::build(ecef)));
            }
            None
        }
        #[cfg(not(feature = "std"))]
        {
            self.bvh.as_ref()
        }
    }

    /// Number of vertices stored in the table.
    #[inline]
    pub fn len(&self) -> usize {
        self.state.len() / RHUMB_POINT_LEN
    }

    /// Returns `true` if the table contains no vertices.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.state.is_empty()
    }

    /// Borrow the underlying packed `(V * 11)` state buffer.
    #[inline]
    pub fn as_packed(&self) -> &[f64] {
        &self.state
    }

    /// Borrow the cached `(V * 3)` ECEF buffer if [`Self::ensure_ecef`] has been called.
    #[inline]
    pub fn ecef(&self) -> Option<&[f64]> {
        self.ecef.as_deref()
    }

    /// Return the `idx`-th precomputed [`RhumbPoint`], or `None` if out of bounds.
    #[inline]
    pub fn point(&self, idx: usize) -> Option<RhumbPoint> {
        let off = idx.checked_mul(RHUMB_POINT_LEN)?;
        let row = self.state.get(off..off + RHUMB_POINT_LEN)?;
        let mut state = [0.0; RHUMB_POINT_LEN];
        state.copy_from_slice(row);
        Some(RhumbPoint { state })
    }

    /// Compute rhumb distances (meters) for indexed edges `(u_idx[e], v_idx[e])`.
    #[inline]
    pub fn distance_edges(
        &self,
        u_idx: &[isize],
        v_idx: &[isize],
        out: &mut [f64],
        opts: ExecOpts,
    ) {
        table_distance_edges(&self.state, u_idx, v_idx, out, opts);
    }

    /// Compute rhumb `(azi_deg, distance_m)` for indexed edges `(u_idx[e], v_idx[e])`.
    #[inline]
    pub fn inverse_edges(
        &self,
        u_idx: &[isize],
        v_idx: &[isize],
        out_azi: &mut [f64],
        out_s12: &mut [f64],
        opts: ExecOpts,
    ) {
        table_inverse_edges(&self.state, u_idx, v_idx, out_azi, out_s12, opts);
    }

    /// Compute rhumb azimuths (degrees) for indexed edges `(u_idx[e], v_idx[e])`.
    #[inline]
    pub fn azimuth_edges(
        &self,
        u_idx: &[isize],
        v_idx: &[isize],
        out_azi: &mut [f64],
        opts: ExecOpts,
    ) {
        table_azimuth_edges(&self.state, u_idx, v_idx, out_azi, opts);
    }

    /// Compute `1->K` rhumb distances (meters) from `source` to table vertices `v_idx`.
    #[inline]
    pub fn distance_1tok(
        &self,
        source: &RhumbPoint,
        v_idx: &[isize],
        out: &mut [f64],
        opts: ExecOpts,
    ) {
        table_distance_1tok(source.as_packed(), &self.state, v_idx, out, opts);
    }

    /// Compute `1->K` rhumb `(azi_deg, distance_m)` from `source` to table vertices `v_idx`.
    #[inline]
    pub fn inverse_1tok(
        &self,
        source: &RhumbPoint,
        v_idx: &[isize],
        out_azi: &mut [f64],
        out_s12: &mut [f64],
        opts: ExecOpts,
    ) {
        table_inverse_1tok(
            source.as_packed(),
            &self.state,
            v_idx,
            out_azi,
            out_s12,
            opts,
        );
    }

    /// Compute `1->K` rhumb azimuths (degrees) from `source` to table vertices `v_idx`.
    #[inline]
    pub fn azimuth_1tok(
        &self,
        source: &RhumbPoint,
        v_idx: &[isize],
        out_azi: &mut [f64],
        opts: ExecOpts,
    ) {
        table_azimuth_1tok(source.as_packed(), &self.state, v_idx, out_azi, opts);
    }

    /// Fill the condensed upper-triangular pairwise rhumb distance vector of length `V * (V - 1) / 2`.
    #[inline]
    pub fn pdist_condensed(&self, out_cond: &mut [f64], opts: ExecOpts) {
        table_pdist_condensed(&self.state, out_cond, opts);
    }

    /// Fill the square `(V, V)` row-major pairwise rhumb distance matrix.
    #[inline]
    pub fn pdist_square(&self, out_mat: &mut [f64], opts: ExecOpts) {
        table_pdist_square(&self.state, out_mat, opts);
    }

    /// Fill the `(self.len(), other.len())` row-major pairwise rhumb distance matrix.
    #[inline]
    pub fn cdist(&self, other: &Self, out_mat: &mut [f64], opts: ExecOpts) {
        table_cdist(&self.state, &other.state, out_mat, opts);
    }

    /// Return all vertices within `radius_m` meters (exact WGS84 rhumb distance) of `(lat, lon)`.
    ///
    /// Uses cached ECEF coordinates if [`Self::ensure_ecef`] was called, otherwise computes them
    /// for this call.
    pub fn within_radius_rhumb(
        &self,
        lat: f64,
        lon: f64,
        radius_m: f64,
        opts: ExecOpts,
    ) -> (Vec<isize>, Vec<f64>) {
        if let Some(bvh) = self.get_or_lazy_bvh() {
            return table_within_radius_rhumb_indexed(&self.state, bvh, lat, lon, radius_m);
        }
        if let Some(ecef) = self.ecef.as_deref() {
            table_within_radius_rhumb(&self.state, ecef, lat, lon, radius_m, opts)
        } else {
            let mut ecef = vec![0.0; self.len() * 3];
            table_build_ecef(&self.state, &mut ecef, opts);
            table_within_radius_rhumb(&self.state, &ecef, lat, lon, radius_m, opts)
        }
    }

    /// Return the `k` nearest vertices (exact WGS84 rhumb distance) to `(lat, lon)`.
    pub fn nearest_k_rhumb(
        &self,
        lat: f64,
        lon: f64,
        k: usize,
        opts: ExecOpts,
    ) -> (Vec<isize>, Vec<f64>) {
        if let Some(bvh) = self.get_or_lazy_bvh() {
            return table_nearest_k_rhumb_indexed(&self.state, bvh, lat, lon, k);
        }
        if let Some(ecef) = self.ecef.as_deref() {
            table_nearest_k_rhumb(&self.state, ecef, lat, lon, k, opts)
        } else {
            let mut ecef = vec![0.0; self.len() * 3];
            table_build_ecef(&self.state, &mut ecef, opts);
            table_nearest_k_rhumb(&self.state, &ecef, lat, lon, k, opts)
        }
    }

    /// Return all vertices within `radius_m` meters (exact WGS84 geodesic distance) of `(lat, lon)`.
    pub fn within_radius_geodesic(
        &self,
        lat: f64,
        lon: f64,
        radius_m: f64,
        opts: ExecOpts,
    ) -> (Vec<isize>, Vec<f64>) {
        if let Some(bvh) = self.get_or_lazy_bvh() {
            return table_within_radius_geodesic_indexed(&self.state, bvh, lat, lon, radius_m);
        }
        if let Some(ecef) = self.ecef.as_deref() {
            table_within_radius_geodesic(&self.state, ecef, lat, lon, radius_m, opts)
        } else {
            let mut ecef = vec![0.0; self.len() * 3];
            table_build_ecef(&self.state, &mut ecef, opts);
            table_within_radius_geodesic(&self.state, &ecef, lat, lon, radius_m, opts)
        }
    }

    /// Return the `k` nearest vertices (exact WGS84 geodesic distance) to `(lat, lon)`.
    pub fn nearest_k_geodesic(
        &self,
        lat: f64,
        lon: f64,
        k: usize,
        opts: ExecOpts,
    ) -> (Vec<isize>, Vec<f64>) {
        if let Some(bvh) = self.get_or_lazy_bvh() {
            return table_nearest_k_geodesic_indexed(&self.state, bvh, lat, lon, k);
        }
        if let Some(ecef) = self.ecef.as_deref() {
            table_nearest_k_geodesic(&self.state, ecef, lat, lon, k, opts)
        } else {
            let mut ecef = vec![0.0; self.len() * 3];
            table_build_ecef(&self.state, &mut ecef, opts);
            table_nearest_k_geodesic(&self.state, &ecef, lat, lon, k, opts)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rhumb_point_and_line_roundtrip() {
        let p1 = RhumbPoint::new(36.85, -76.29);
        let p2 = RhumbPoint::new(50.80, -1.09);
        let (azi, s12) = p1.inverse_to(&p2);
        assert_eq!(p1.distance_to(&p2).to_bits(), s12.to_bits());
        assert_eq!(p1.azimuth_to(&p2).to_bits(), azi.to_bits());

        let (line, s12_line) = RhumbLine::from_inverse(36.85, -76.29, 50.80, -1.09);
        assert_eq!(s12_line.to_bits(), s12.to_bits());
        let (lat2, lon2) = line.position(s12);
        assert!((lat2 - 50.80).abs() < 1e-11);
        assert!((lon2 - (-1.09)).abs() < 1e-11);

        let p1_rt = RhumbPoint::from_packed(p1.as_packed()).unwrap();
        assert_eq!(p1_rt, p1);
        assert!(matches!(
            RhumbPoint::from_packed(&[0.0; 10]),
            Err(DromicError::InvalidBufferLength {
                expected: 11,
                actual: 10
            })
        ));

        let line_rt = RhumbLine::from_packed(line.as_packed()).unwrap();
        assert_eq!(line_rt, line);
        assert!(matches!(
            RhumbLine::from_packed(&[0.0; 16]),
            Err(DromicError::InvalidBufferLength {
                expected: 17,
                actual: 16
            })
        ));
    }

    #[cfg(any(feature = "std", feature = "alloc"))]
    #[test]
    fn rhumb_point_table_queries_and_validation() {
        let lats = [36.85, 50.80, 40.7128, 51.5074];
        let lons = [-76.29, -1.09, -74.0060, -0.1278];
        let mut table = RhumbPointTable::new(&lats, &lons, ExecOpts::SERIAL).unwrap();
        assert_eq!(table.len(), 4);
        assert!(!table.is_empty());
        assert!(table.point(4).is_none());

        // N == 1 matches scalar point.distance_to bit-for-bit; N >= 2 runs uniform SIMD (< 2.5e-8 m).
        let mut d_edge1 = [0.0; 1];
        table.distance_edges(&[0], &[1], &mut d_edge1, ExecOpts::SERIAL);
        let d_scalar = table
            .point(0)
            .unwrap()
            .distance_to(&table.point(1).unwrap());
        assert_eq!(d_edge1[0].to_bits(), d_scalar.to_bits());

        let mut d_edges = [0.0; 2];
        table.distance_edges(&[0, 2], &[1, 3], &mut d_edges, ExecOpts::SERIAL);
        assert!((d_edges[0] - d_scalar).abs() < 2.5e-8);

        let mut d_1tok = [0.0; 2];
        let src = table.point(0).unwrap();
        table.distance_1tok(&src, &[1, 3], &mut d_1tok, ExecOpts::SERIAL);
        assert_eq!(d_1tok[0].to_bits(), d_edges[0].to_bits());

        let (idx_no_cache, dist_no_cache) = table.nearest_k_rhumb(40.7, -74.0, 2, ExecOpts::SERIAL);
        table.ensure_ecef(ExecOpts::SERIAL);
        assert!(table.ecef().is_some());
        let (idx_cached, dist_cached) = table.nearest_k_rhumb(40.7, -74.0, 2, ExecOpts::SERIAL);
        assert_eq!(idx_no_cache, idx_cached);
        assert_eq!(dist_no_cache, dist_cached);
        assert_eq!(idx_cached[0], 2);

        let (g_idx, _) = table.nearest_k_geodesic(51.5, -0.1, 1, ExecOpts::SERIAL);
        assert_eq!(g_idx, vec![3]);

        assert!(matches!(
            RhumbPointTable::new(&[0.0, 1.0], &[0.0], ExecOpts::SERIAL),
            Err(DromicError::LengthMismatch {
                expected: 2,
                actual: 1
            })
        ));
        assert!(matches!(
            RhumbPointTable::from_packed(vec![0.0; 12]),
            Err(DromicError::InvalidBufferLength {
                expected: 11,
                actual: 12
            })
        ));
    }
}
