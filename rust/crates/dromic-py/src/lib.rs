//! PyO3 0.30 + rust-numpy 0.30 free-threaded Python accelerator module (`dromic_rs`).

mod array;
mod ellipsoid;
mod rhumb;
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

    #[pyfunction]
    fn abi_version() -> u32 {
        dromic_core::ABI_VERSION
    }

    #[pyfunction]
    fn cpu_isa() -> &'static str {
        dromic_core::simd::active_isa().as_str()
    }

    #[pyfunction]
    fn _set_default_parallel(parallel: bool, parallel_threshold: usize) {
        crate::array::set_default_parallel_opts(parallel, parallel_threshold);
    }

    // WGS84 scalar & batch / matrix / polyline kernels
    #[pymodule_export]
    use crate::rhumb::{
        _rhumb_azimuth_fast, _rhumb_direct_fast, _rhumb_distance_fast, _rhumb_inverse_fast,
        rhumb_azimuth_batch, rhumb_azimuth_scalar, rhumb_cdist, rhumb_direct_batch,
        rhumb_direct_scalar, rhumb_distance_batch, rhumb_distance_scalar, rhumb_inverse_batch,
        rhumb_inverse_scalar, rhumb_leg_lengths, rhumb_path_length, rhumb_pdist,
    };

    // Custom ellipsoid (29-f64 ABI) scalar & batch kernels
    #[pymodule_export]
    use crate::ellipsoid::{
        pack_ellipsoid_params, rhumb_azimuth_ellipsoid_batch, rhumb_azimuth_ellipsoid_scalar,
        rhumb_direct_ellipsoid_batch, rhumb_direct_ellipsoid_scalar,
        rhumb_distance_ellipsoid_batch, rhumb_distance_ellipsoid_scalar,
        rhumb_inverse_ellipsoid_batch, rhumb_inverse_ellipsoid_scalar,
    };

    // RhumbLine, RhumbPoint, RhumbPointTable, ECEF spatial & nearest_on_path prefilter
    #[pymodule_export]
    use crate::table::{
        build_point_table, pack_rhumb_line, pack_rhumb_point, rhumb_line_pos_array,
        rhumb_line_pos_scalar, rhumb_nearest_on_path, rhumb_point_azimuth_scalar,
        rhumb_point_distance_scalar, rhumb_point_inverse_scalar, table_azimuth_1tok,
        table_azimuth_edges, table_build_ecef, table_cdist, table_distance_1tok,
        table_distance_edges, table_ecef_dist_sq, table_inverse_1tok, table_inverse_edges,
        table_nearest_k_rhumb, table_pdist, table_within_radius_ecef_candidates,
        table_within_radius_rhumb,
    };
}
