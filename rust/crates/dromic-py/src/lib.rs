//! PyO3 0.30 + rust-numpy 0.30 free-threaded Python accelerator module (`dromic_rs`).

mod array;
mod cartesian;
mod ellipsoid;
mod geodesic;
mod geometry;
mod rhumb;
mod riemannian;
mod slopes;
mod table;

use pyo3::prelude::*;

#[pymodule(gil_used = false)]
mod dromic_rs {
    use super::*;

    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add("__version__", env!("CARGO_PKG_VERSION"))?;
        m.add("__abi_version__", dromic_core::ABI_VERSION)?;
        Ok(())
    }

    /// Return the integer ABI version shared between `dromic` and `dromic-rs`.
    #[pyfunction]
    fn abi_version() -> u32 {
        dromic_core::ABI_VERSION
    }

    /// Return the runtime-dispatched SIMD instruction set (`"scalar"`, `"neon"`, `"avx2+fma"`, or `"avx512"`).
    #[pyfunction]
    fn cpu_isa() -> &'static str {
        dromic_core::simd::active_isa().as_str()
    }

    #[pyfunction]
    fn _set_default_parallel(parallel: bool, parallel_threshold: usize) {
        crate::array::set_default_parallel_opts(parallel, parallel_threshold);
    }

    #[pyfunction]
    fn _set_default_geod_parallel(parallel: bool, parallel_threshold: usize) {
        crate::array::set_default_geod_parallel_opts(parallel, parallel_threshold);
    }

    // WGS84 scalar & batch / matrix / polyline / polygon kernels
    #[pymodule_export]
    use crate::rhumb::{
        _rhumb_azimuth_fast, _rhumb_direct_fast, _rhumb_distance_fast, _rhumb_inverse_fast,
        rhumb_azimuth_batch, rhumb_azimuth_scalar, rhumb_cdist, rhumb_direct_batch,
        rhumb_direct_scalar, rhumb_distance_batch, rhumb_distance_scalar, rhumb_inverse_batch,
        rhumb_inverse_scalar, rhumb_leg_lengths, rhumb_path_length, rhumb_pdist,
        rhumb_polygon_area_perimeter,
    };

    // Custom ellipsoid (29-f64 ABI) scalar, batch & polygon kernels
    #[pymodule_export]
    use crate::ellipsoid::{
        pack_ellipsoid_params, rhumb_azimuth_ellipsoid_batch, rhumb_azimuth_ellipsoid_scalar,
        rhumb_direct_ellipsoid_batch, rhumb_direct_ellipsoid_scalar,
        rhumb_distance_ellipsoid_batch, rhumb_distance_ellipsoid_scalar,
        rhumb_inverse_ellipsoid_batch, rhumb_inverse_ellipsoid_scalar,
        rhumb_polygon_area_perimeter_ellipsoid,
    };

    // RhumbLine, RhumbPoint, RhumbPointTable, ECEF spatial & nearest_on_path prefilter
    #[pymodule_export]
    use crate::table::{
        EcefPointIndex, build_point_table, pack_rhumb_line, pack_rhumb_point, rhumb_line_pos_array,
        rhumb_line_pos_scalar, rhumb_nearest_on_path, rhumb_point_azimuth_scalar,
        rhumb_point_distance_scalar, rhumb_point_inverse_scalar, table_azimuth_1tok,
        table_azimuth_edges, table_build_ecef, table_build_ecef_index, table_cdist,
        table_distance_1tok, table_distance_edges, table_ecef_dist_sq, table_inverse_1tok,
        table_inverse_edges, table_nearest_k_geodesic, table_nearest_k_rhumb, table_pdist,
        table_within_radius_ecef_candidates, table_within_radius_geodesic,
        table_within_radius_rhumb,
    };

    // Native Karney (2013) WGS84 & custom-ellipsoid geodesic scalars, SIMD/Rayon batches,
    // differential inverse, GeodesicLine, intermediate, polylines, matrices & polygons
    #[pymodule_export]
    use crate::geodesic::{
        _geodesic_azimuth_fast, _geodesic_direct_fast, _geodesic_distance_fast,
        _geodesic_inverse_fast, geodesic_azimuth_batch, geodesic_azimuth_ellipsoid_batch,
        geodesic_azimuth_ellipsoid_scalar, geodesic_azimuth_scalar, geodesic_cdist,
        geodesic_cdist_ellipsoid, geodesic_direct_batch, geodesic_direct_ellipsoid_batch,
        geodesic_direct_ellipsoid_scalar, geodesic_direct_scalar, geodesic_distance_batch,
        geodesic_distance_ellipsoid_batch, geodesic_distance_ellipsoid_scalar,
        geodesic_distance_scalar, geodesic_intermediate, geodesic_intermediate_ellipsoid,
        geodesic_inverse_batch, geodesic_inverse_ellipsoid_batch,
        geodesic_inverse_ellipsoid_scalar, geodesic_inverse_full_batch,
        geodesic_inverse_full_ellipsoid_batch, geodesic_inverse_full_ellipsoid_scalar,
        geodesic_inverse_full_scalar, geodesic_inverse_scalar, geodesic_leg_lengths,
        geodesic_leg_lengths_ellipsoid, geodesic_line_pos_array, geodesic_line_pos_scalar,
        geodesic_line_sample_uniform, geodesic_path_length, geodesic_path_length_ellipsoid,
        geodesic_pdist, geodesic_pdist_ellipsoid, geodesic_polygon_area_perimeter,
        geodesic_polygon_area_perimeter_ellipsoid, pack_geodesic_line,
        pack_geodesic_line_ellipsoid, pack_geodesic_line_from_inverse,
        pack_geodesic_line_from_inverse_ellipsoid,
    };

    // Results of geodesics and rhumb lines together with their slopes, and slopes of their crossings
    #[pymodule_export]
    use crate::slopes::{
        geodesic_direct_slopes_batch, geodesic_rhumb_slopes_batch, geodesic_slopes_batch,
        rhumb_direct_slopes_batch, rhumb_slopes_batch,
    };

    // Fused native geometry solvers (intersect, segment_intersect, rhumb-geodesic intersect,
    // cross_track, nearest_on_path)
    #[pymodule_export]
    use crate::geometry::{
        geodesic_cross_track_batch, geodesic_cross_track_scalar, geodesic_intersect_batch,
        geodesic_intersect_scalar, geodesic_intersections_within_scalar, geodesic_nearest_on_path,
        geodesic_nearest_on_path_scalar, geodesic_rhumb_intersect_batch,
        geodesic_rhumb_intersect_ellipsoid_batch, geodesic_rhumb_intersect_ellipsoid_scalar,
        geodesic_rhumb_intersect_next_batch, geodesic_rhumb_intersect_next_ellipsoid_batch,
        geodesic_rhumb_intersect_next_ellipsoid_scalar, geodesic_rhumb_intersect_next_scalar,
        geodesic_rhumb_intersect_scalar, geodesic_rhumb_intersections_within_ellipsoid_scalar,
        geodesic_rhumb_intersections_within_scalar, geodesic_rhumb_segment_intersect_batch,
        geodesic_rhumb_segment_intersect_ellipsoid_batch,
        geodesic_rhumb_segment_intersect_ellipsoid_scalar, geodesic_rhumb_segment_intersect_scalar,
        geodesic_rhumb_segment_intersections_ellipsoid_scalar,
        geodesic_rhumb_segment_intersections_scalar, geodesic_segment_intersect_batch,
        geodesic_segment_intersect_scalar, rhumb_cross_track_batch, rhumb_cross_track_scalar,
        rhumb_intersect_batch, rhumb_intersect_ellipsoid_batch, rhumb_intersect_ellipsoid_scalar,
        rhumb_intersect_scalar, rhumb_nearest_on_path_full, rhumb_nearest_on_path_full_scalar,
        rhumb_segment_intersect_batch, rhumb_segment_intersect_ellipsoid_batch,
        rhumb_segment_intersect_ellipsoid_scalar, rhumb_segment_intersect_scalar,
        rhumb_segment_intersections_ellipsoid_scalar, rhumb_segment_intersections_scalar,
    };

    // 3-D Earth geodetic Cartesian transforms (LLA <-> ECEF <-> ENU/NED/AER), LOS, Ray & Horizon
    #[pymodule_export]
    use crate::cartesian::{
        aer_to_geodetic_batch, aer_to_geodetic_ellipsoid_scalar, aer_to_geodetic_scalar,
        ecef_to_enu_batch, ecef_to_enu_ellipsoid_scalar, ecef_to_enu_scalar,
        ecef_to_geodetic_batch, ecef_to_geodetic_ellipsoid_batch,
        ecef_to_geodetic_ellipsoid_scalar, ecef_to_geodetic_scalar, enu_to_ecef_batch,
        enu_to_ecef_ellipsoid_scalar, enu_to_ecef_scalar, enu_to_geodetic_batch,
        enu_to_geodetic_ellipsoid_scalar, enu_to_geodetic_scalar, geodetic_horizon_batch,
        geodetic_horizon_ellipsoid_scalar, geodetic_horizon_scalar, geodetic_line_of_sight_batch,
        geodetic_line_of_sight_ellipsoid_scalar, geodetic_line_of_sight_scalar,
        geodetic_to_aer_batch, geodetic_to_aer_ellipsoid_scalar, geodetic_to_aer_scalar,
        geodetic_to_ecef_batch, geodetic_to_ecef_ellipsoid_batch,
        geodetic_to_ecef_ellipsoid_scalar, geodetic_to_ecef_scalar, geodetic_to_enu_batch,
        geodetic_to_enu_ellipsoid_scalar, geodetic_to_enu_scalar, geodetic_to_ned_batch,
        geodetic_to_ned_ellipsoid_scalar, geodetic_to_ned_scalar, ned_to_geodetic_batch,
        ned_to_geodetic_ellipsoid_scalar, ned_to_geodetic_scalar, ray_ellipsoid_intersect_batch,
        ray_ellipsoid_intersect_ellipsoid_scalar, ray_ellipsoid_intersect_scalar,
    };

    // WGS84 Riemannian statistics & Closest Point of Approach (CPA)
    #[pymodule_export]
    use crate::riemannian::{
        geodesic_cpa_batch, geodesic_cpa_scalar, geodesic_enclosing_circle_wgs84,
        geodesic_mean_wgs84, geodesic_median_wgs84, rhumb_cpa_batch, rhumb_cpa_scalar,
    };
}
