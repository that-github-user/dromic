//! Crossings of two WGS84 geodesics and of two geodesic segments.
//!
//! The solution comes from two samples of one function of one variable, see the notes in
//! `geodesic_lines.rs`. There is no iteration and no convergence criterion. In lists of segments a test in
//! single precision excludes most of the pairs that do not cross, see `segment_filter.rs`.
//!
//! Conventions:
//! - Two geodesics cross again and again. The result is the crossing with the smallest `|s1| + |s2|`,
//!   for segments the one with the smallest sum of the distances from the middles of both segments.
//! - Segments include their ends with a tolerance of `1e-6` meters. Lengths are clamped to the segments.
//!   An end that both segments share exactly is their crossing for every angle above the limit.
//! - Geodesics that belong to the same great circle of the auxiliary sphere (sine of the angle between
//!   them up to `1e-12`) have no crossing.
//! - Without a crossing, for coordinates that are not valid, and for segments without length, all
//!   results are `NaN`.

use crate::geometry::geodesic_lines::{Nearest, Segments};
use crate::geometry::lanes::{map, single};
use crate::geometry::segment_filter::{Geodesics, segment_crossings};
use crate::pool::ExecOpts;

/// Finds the nearest crossing `(lat, lon, s1, s2)` of two WGS84 geodesics, each given by a point and
/// an azimuth in degrees.
///
/// `s1` and `s2` are the signed distances in meters from the two points, and `|s1| + |s2|` is as small
/// as possible. All results are `NaN` for coordinates that are not valid and for geodesics that
/// coincide.
#[inline]
pub fn geodesic_intersect_scalar(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    lat2: f64,
    lon2: f64,
    azi2: f64,
) -> (f64, f64, f64, f64) {
    single(Nearest, [lat1, lon1, azi1, lat2, lon2, azi2]).into()
}

/// Finds the crossing `(lat, lon, s1, s2)` of two WGS84 geodesic segments.
///
/// `s1` and `s2` are the distances in meters from the first points. The ends of a segment belong to it
/// with a tolerance of `1e-6` meters, and a common end has exactly the given coordinates. All results are
/// `NaN` if the segments do not cross, for coordinates that are not valid, and for segments that coincide
/// or have no length.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_segment_intersect_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    lat3: f64,
    lon3: f64,
    lat4: f64,
    lon4: f64,
) -> (f64, f64, f64, f64) {
    single(Segments, [lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4]).into()
}

/// [`geodesic_intersect_scalar`] for lists, with the same results bit for bit, for any number of
/// threads.
#[allow(clippy::too_many_arguments)]
pub fn geodesic_intersect_batch(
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
    map(
        Nearest,
        [lat1, lon1, azi1, lat2, lon2, azi2],
        [out_lat, out_lon, out_s1, out_s2],
        opts,
    );
}

/// [`geodesic_segment_intersect_scalar`] for lists, with the same results bit for bit, for any number
/// of threads.
#[allow(clippy::too_many_arguments)]
pub fn geodesic_segment_intersect_batch(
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
    segment_crossings(
        Geodesics,
        [lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4],
        [out_lat, out_lon, out_s1, out_s2],
        opts,
    );
}

#[cfg(test)]
mod tests {
    #[cfg(not(feature = "std"))]
    use std::{vec, vec::Vec};

    use super::*;
    use crate::geodesic::scalar::{
        geodesic_direct_scalar, geodesic_distance_scalar, geodesic_inverse_scalar,
    };

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
            let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            lo + (hi - lo) * u
        }
    }

    #[test]
    fn intersect_accuracy_b3_b4_and_edge_cases() {
        // Symmetric equator crossing
        let (lat, lon, s1, s2) = geodesic_intersect_scalar(0.0, 0.0, 45.0, 0.0, 2.0, 315.0);
        assert!((lat - 1.006_619_1).abs() < 1e-4);
        assert!((lon - 1.0).abs() < 1e-12);
        let (p1_la, p1_lo, _) = geodesic_direct_scalar(0.0, 0.0, 45.0, s1);
        let (p2_la, p2_lo, _) = geodesic_direct_scalar(0.0, 2.0, 315.0, s2);
        assert!(geodesic_distance_scalar(p1_la, p1_lo, p2_la, p2_lo) <= 8.7e-9);

        // 60 stratified crossings: residual <= 8.7 nanometers
        let mut rng = SplitMix64(2026_1212);
        let mut max_res = 0.0_f64;
        for _ in 0..60 {
            let tx = rng.uniform(-80.0, 80.0);
            let tlon = rng.uniform(-180.0, 180.0);
            let a1 = rng.uniform(0.0, 360.0);
            let delta = rng.uniform(10.0, 170.0);
            let a2 = (a1 + delta) % 360.0;
            let s1_true = rng.uniform(-4_000_000.0, 4_000_000.0);
            let s2_true = rng.uniform(-4_000_000.0, 4_000_000.0);

            let (la1, lo1, az1_at_1) = geodesic_direct_scalar(tx, tlon, a1, -s1_true);
            let (la2, lo2, az2_at_2) = geodesic_direct_scalar(tx, tlon, a2, -s2_true);
            let (ilat, ilon, rs1, rs2) =
                geodesic_intersect_scalar(la1, lo1, az1_at_1, la2, lo2, az2_at_2);

            assert!(ilat.is_finite() && ilon.is_finite());
            assert!((-180.0..180.0).contains(&ilon));
            let (q1_la, q1_lo, _) = geodesic_direct_scalar(la1, lo1, az1_at_1, rs1);
            let (q2_la, q2_lo, _) = geodesic_direct_scalar(la2, lo2, az2_at_2, rs2);
            let res_m = geodesic_distance_scalar(q1_la, q1_lo, q2_la, q2_lo);
            max_res = max_res.max(res_m);
            assert!(res_m <= 8.7e-9, "residual too large: {res_m} m");
            assert!(rs1.abs() + rs2.abs() <= s1_true.abs() + s2_true.abs() + 1e-3);
        }
        assert!(max_res <= 8.7e-9);

        // Coincident start across antimeridian -> canonical (lat1, -180.0, 0.0, 0.0)
        let (la_c, lo_c, s1_c, s2_c) =
            geodesic_intersect_scalar(35.0, 180.0, 30.0, 35.0, -180.0, 120.0);
        assert_eq!((la_c, lo_c, s1_c, s2_c), (35.0, -180.0, 0.0, 0.0));

        // B3: perpendicular meridians at North Pole intersect AT the pole
        let (lp, op, sp1, sp2) = geodesic_intersect_scalar(90.0, 0.0, 180.0, 90.0, 90.0, 180.0);
        assert_eq!(lp, 90.0);
        assert!(op.is_finite() && sp1 == 0.0 && sp2 == 0.0);

        // B3: collinear meridians at North Pole -> NaN
        let c_pole = geodesic_intersect_scalar(90.0, 0.0, 0.0, 90.0, 90.0, 90.0);
        assert!(c_pole.0.is_nan() && c_pole.1.is_nan() && c_pole.2.is_nan() && c_pole.3.is_nan());

        // B3: collinear equator and shifted oblique geodesic -> NaN
        let c_eq = geodesic_intersect_scalar(0.0, 0.0, 90.0, 0.0, 10.0, 90.0);
        assert!(c_eq.0.is_nan());
        let c_opp = geodesic_intersect_scalar(0.0, 0.0, 90.0, 0.0, 0.0, 270.0);
        assert!(c_opp.0.is_nan());
        let (ob_la, ob_lo, ob_az) = geodesic_direct_scalar(45.0, 0.0, 45.0, 100_000.0);
        let c_ob = geodesic_intersect_scalar(45.0, 0.0, 45.0, ob_la, ob_lo, ob_az);
        assert!(c_ob.0.is_nan());

        // Huge lon (3.6e18) and huge azimuths (360e12 + 45, 360e14)
        let r_i = geodesic_intersect_scalar(0.0, 0.0, 45.0, 0.0, 10.0, 315.0);
        let b_i = geodesic_intersect_scalar(0.0, 3.6e18, 360e12 + 45.0, 0.0, 10.0, 315.0);
        assert!((b_i.0 - r_i.0).abs() < 1e-11 && (b_i.1 - r_i.1).abs() < 1e-11);
        let r_z = geodesic_intersect_scalar(0.0, 0.0, 0.0, 10.0, 10.0, 270.0);
        let b_z = geodesic_intersect_scalar(0.0, 3.6e18, 360e14, 10.0, 10.0, 270.0);
        assert!((b_z.0 - r_z.0).abs() < 1e-11 && (b_z.1 - r_z.1).abs() < 1e-11);

        // B3: perpendicular vs collinear meridians at South Pole
        let (sp_l, sp_o, sp_s1, sp_s2) =
            geodesic_intersect_scalar(-90.0, 10.0, 0.0, -90.0, 100.0, 0.0);
        assert_eq!(sp_l, -90.0);
        assert!(sp_o.is_finite() && sp_s1 == 0.0 && sp_s2 == 0.0);
        let c_spole = geodesic_intersect_scalar(-90.0, 0.0, 0.0, -90.0, 90.0, 270.0);
        assert!(c_spole.0.is_nan());

        // Near-antipodal 2-seed primary selection (|s1| + |s2| > 18.5 Mm)
        let (na_la, na_lo, na_s1, na_s2) =
            geodesic_intersect_scalar(0.0, 0.0, 45.0, 0.0, 179.0, 315.0);
        assert!(na_la.is_finite() && na_lo.is_finite());
        let (q1a, q1o, _) = geodesic_direct_scalar(0.0, 0.0, 45.0, na_s1);
        let (q2a, q2o, _) = geodesic_direct_scalar(0.0, 179.0, 315.0, na_s2);
        assert!(geodesic_distance_scalar(q1a, q1o, q2a, q2o) <= 8.7e-9);

        // Domain invalid -> NaN
        let bad = geodesic_intersect_scalar(95.0, 0.0, 45.0, 0.0, 1.0, 315.0);
        assert!(bad.0.is_nan() && bad.1.is_nan() && bad.2.is_nan() && bad.3.is_nan());

        // Empty batch n == 0 must not panic
        geodesic_intersect_batch(
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &mut [],
            &mut [],
            &mut [],
            &mut [],
            ExecOpts::default(),
        );
        geodesic_segment_intersect_batch(
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &mut [],
            &mut [],
            &mut [],
            &mut [],
            ExecOpts::default(),
        );
    }

    #[test]
    fn segment_intersect_and_batch_1t_mt_determinism() {
        // 1. X-cross
        let (xl, xo, xs1, xs2) =
            geodesic_segment_intersect_scalar(-1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0);
        assert!(xl.abs() < 1e-12 && xo.abs() < 1e-12 && xs1 > 0.0 && xs2 > 0.0);

        // 2. Disjoint
        let d = geodesic_segment_intersect_scalar(0.0, 0.0, 0.0, 5.0, 10.0, 0.0, 10.0, 5.0);
        assert!(d.0.is_nan() && d.1.is_nan() && d.2.is_nan() && d.3.is_nan());

        // 3. T-endpoint
        let (tl, to, _, ts2) =
            geodesic_segment_intersect_scalar(0.0, -5.0, 0.0, 5.0, 0.0, 0.0, 5.0, 0.0);
        assert!(tl.abs() < 1e-12 && to.abs() < 1e-12 && ts2.abs() < 1e-6);

        // 4. Antimeridian cross
        let (al, ao, _, _) =
            geodesic_segment_intersect_scalar(-5.0, 178.0, 5.0, -178.0, 5.0, 178.0, -5.0, -178.0);
        assert!(al.abs() < 1e-10 && (ao.abs() - 180.0).abs() < 1e-10);

        // 5. 15 Mm segment crossing near endpoint (2-seed fallback)
        let (az_l, _, _) = geodesic_inverse_scalar(0.0, 0.0, 0.0, 135.0);
        let (e_la, e_lo, _) = geodesic_direct_scalar(0.0, 0.0, az_l, 15_000_000.0);
        let (ll, lo, ls1, _) =
            geodesic_segment_intersect_scalar(0.0, 0.0, e_la, e_lo, -5.0, 130.0, 5.0, 130.0);
        assert!(ll.abs() < 1e-8 && (lo - 130.0).abs() < 1e-8 && ls1 > 14_000_000.0);

        // 6. 19.9 Mm near-antipodal segment
        let (na_la, na_lo, _) = geodesic_direct_scalar(0.0, 0.0, 90.0, 19_900_000.0);
        let (nl, no, _, _) =
            geodesic_segment_intersect_scalar(0.0, 0.0, na_la, na_lo, -5.0, 90.0, 5.0, 90.0);
        assert!(nl.abs() < 1e-8 && (no - 90.0).abs() < 1e-8);

        // 7. North Pole cross
        let (pl, _, _, _) =
            geodesic_segment_intersect_scalar(80.0, 0.0, 80.0, 180.0, 80.0, 90.0, 80.0, -90.0);
        assert!((pl - 90.0).abs() < 1e-9);

        // 8. Collinear overlap -> NaN
        let co = geodesic_segment_intersect_scalar(0.0, 0.0, 0.0, 10.0, 0.0, 5.0, 0.0, 15.0);
        assert!(co.0.is_nan());

        // 9. Batch 0-ULP 1T == MT parity (intersect & segment_intersect)
        let mut rng = SplitMix64(407);
        let n = 256;
        let la1: Vec<f64> = (0..n).map(|_| rng.uniform(-60.0, 60.0)).collect();
        let lo1: Vec<f64> = (0..n).map(|_| rng.uniform(-180.0, 180.0)).collect();
        let az1: Vec<f64> = (0..n).map(|_| rng.uniform(0.0, 360.0)).collect();
        let la2: Vec<f64> = (0..n).map(|_| rng.uniform(-60.0, 60.0)).collect();
        let lo2: Vec<f64> = (0..n).map(|_| rng.uniform(-180.0, 180.0)).collect();
        let az2: Vec<f64> = (0..n).map(|_| rng.uniform(0.0, 360.0)).collect();

        let (mut la_1t, mut lo_1t, mut s1_1t, mut s2_1t) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let (mut la_mt, mut lo_mt, mut s1_mt, mut s2_mt) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let par_opts = ExecOpts {
            parallel: true,
            parallel_threshold: 16,
            threads: Some(4),
        };
        geodesic_intersect_batch(
            &la1,
            &lo1,
            &az1,
            &la2,
            &lo2,
            &az2,
            &mut la_1t,
            &mut lo_1t,
            &mut s1_1t,
            &mut s2_1t,
            ExecOpts::SERIAL,
        );
        geodesic_intersect_batch(
            &la1, &lo1, &az1, &la2, &lo2, &az2, &mut la_mt, &mut lo_mt, &mut s1_mt, &mut s2_mt,
            par_opts,
        );
        for i in 0..n {
            assert_eq!(la_1t[i].to_bits(), la_mt[i].to_bits());
            assert_eq!(lo_1t[i].to_bits(), lo_mt[i].to_bits());
            assert_eq!(s1_1t[i].to_bits(), s1_mt[i].to_bits());
            assert_eq!(s2_1t[i].to_bits(), s2_mt[i].to_bits());
        }

        let la3: Vec<f64> = (0..n).map(|_| rng.uniform(-60.0, 60.0)).collect();
        let lo3: Vec<f64> = (0..n).map(|_| rng.uniform(-180.0, 180.0)).collect();
        let la4: Vec<f64> = (0..n).map(|_| rng.uniform(-60.0, 60.0)).collect();
        let lo4: Vec<f64> = (0..n).map(|_| rng.uniform(-180.0, 180.0)).collect();
        geodesic_segment_intersect_batch(
            &la1,
            &lo1,
            &la2,
            &lo2,
            &la3,
            &lo3,
            &la4,
            &lo4,
            &mut la_1t,
            &mut lo_1t,
            &mut s1_1t,
            &mut s2_1t,
            ExecOpts::SERIAL,
        );
        geodesic_segment_intersect_batch(
            &la1, &lo1, &la2, &lo2, &la3, &lo3, &la4, &lo4, &mut la_mt, &mut lo_mt, &mut s1_mt,
            &mut s2_mt, par_opts,
        );
        for i in 0..n {
            assert_eq!(la_1t[i].to_bits(), la_mt[i].to_bits());
            assert_eq!(lo_1t[i].to_bits(), lo_mt[i].to_bits());
            assert_eq!(s1_1t[i].to_bits(), s1_mt[i].to_bits());
            assert_eq!(s2_1t[i].to_bits(), s2_mt[i].to_bits());
        }
    }
}
