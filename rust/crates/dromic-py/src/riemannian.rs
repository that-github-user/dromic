//! PyO3 bindings for WGS84 Riemannian statistics (`geodesic_mean`, `geodesic_median`,
//! `geodesic_enclosing_circle`) and Closest Point of Approach (`geodesic_cpa`, `rhumb_cpa`).

#![allow(unsafe_code)]

use dromic_core::riemannian::{
    cpa_batch_f64 as core_cpa_batch, geodesic_cpa_scalar as core_geod_cpa_scalar,
    geodesic_enclosing_circle_wgs84 as core_enclosing_circle,
    geodesic_mean_wgs84 as core_geod_mean, geodesic_median_wgs84 as core_geod_median,
    rhumb_cpa_scalar as core_rhumb_cpa_scalar,
};
use numpy::PyArrayDyn;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::array::{
    FloatInput, alloc_f64_dyn, broadcast_shape_many, make_exec_opts, maybe_detach, out_as_slice_mut,
};

type F64ArraySextet<'py> = (
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
);

fn extract_1d_f64(py: Python<'_>, obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    let inp = FloatInput::from_py(py, obj)?;
    if inp.ndim() != 1 {
        return Err(PyValueError::new_err(format!(
            "{name} must be a 1-D array, got shape {:?}",
            inp.shape()
        )));
    }
    let n = inp.size();
    let shape = [n];
    Ok(inp.materialize_f64(&shape, n, &[]).as_slice().to_vec())
}

/// Compute the exact weighted WGS84 Fréchet / Karcher mean `(lat_deg, lon_deg, rms_dist_m)`.
#[pyfunction]
#[pyo3(signature = (lats, lons, weights=None, tol=1e-9, max_iter=50))]
pub fn geodesic_mean_wgs84(
    py: Python<'_>,
    lats: &Bound<'_, PyAny>,
    lons: &Bound<'_, PyAny>,
    weights: Option<&Bound<'_, PyAny>>,
    tol: f64,
    max_iter: usize,
) -> PyResult<(f64, f64, f64)> {
    let la = extract_1d_f64(py, lats, "lats")?;
    let lo = extract_1d_f64(py, lons, "lons")?;
    let w = match weights {
        Some(obj) => Some(extract_1d_f64(py, obj, "weights")?),
        None => None,
    };
    Ok(py.detach(|| core_geod_mean(&la, &lo, w.as_deref(), tol, max_iter)))
}

/// Compute the exact weighted WGS84 Riemannian geometric median `(lat_deg, lon_deg, mean_dist_m)`.
#[pyfunction]
#[pyo3(signature = (lats, lons, weights=None, tol=1e-9, max_iter=100))]
pub fn geodesic_median_wgs84(
    py: Python<'_>,
    lats: &Bound<'_, PyAny>,
    lons: &Bound<'_, PyAny>,
    weights: Option<&Bound<'_, PyAny>>,
    tol: f64,
    max_iter: usize,
) -> PyResult<(f64, f64, f64)> {
    let la = extract_1d_f64(py, lats, "lats")?;
    let lo = extract_1d_f64(py, lons, "lons")?;
    let w = match weights {
        Some(obj) => Some(extract_1d_f64(py, obj, "weights")?),
        None => None,
    };
    Ok(py.detach(|| core_geod_median(&la, &lo, w.as_deref(), tol, max_iter)))
}

/// Compute the smallest WGS84 geodesic circle `(center_lat_deg, center_lon_deg, radius_m)`.
#[pyfunction]
pub fn geodesic_enclosing_circle_wgs84(
    py: Python<'_>,
    lats: &Bound<'_, PyAny>,
    lons: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64)> {
    let la = extract_1d_f64(py, lats, "lats")?;
    let lo = extract_1d_f64(py, lons, "lons")?;
    Ok(py.detach(|| core_enclosing_circle(&la, &lo)))
}

/// Compute scalar exact WGS84 Closest Point of Approach for two constant-speed geodesic tracks.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, azi1, speed1, lat2, lon2, azi2, speed2, t_min=0.0, t_max=None))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_cpa_scalar(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    speed1: f64,
    lat2: f64,
    lon2: f64,
    azi2: f64,
    speed2: f64,
    t_min: f64,
    t_max: Option<f64>,
) -> (f64, f64, f64, f64, f64, f64) {
    core_geod_cpa_scalar(
        lat1, lon1, azi1, speed1, lat2, lon2, azi2, speed2, t_min, t_max,
    )
}

/// Compute scalar exact WGS84 Closest Point of Approach for two constant-speed rhumb tracks.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, azi1, speed1, lat2, lon2, azi2, speed2, t_min=0.0, t_max=None))]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_cpa_scalar(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    speed1: f64,
    lat2: f64,
    lon2: f64,
    azi2: f64,
    speed2: f64,
    t_min: f64,
    t_max: Option<f64>,
) -> (f64, f64, f64, f64, f64, f64) {
    core_rhumb_cpa_scalar(
        lat1, lon1, azi1, speed1, lat2, lon2, azi2, speed2, t_min, t_max,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_cpa_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    azi1: &Bound<'py, PyAny>,
    speed1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    azi2: &Bound<'py, PyAny>,
    speed2: &Bound<'py, PyAny>,
    t_min: &Bound<'py, PyAny>,
    t_max: Option<&Bound<'py, PyAny>>,
    is_rhumb: bool,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArraySextet<'py>> {
    let i0 = FloatInput::from_py(py, lat1)?;
    let i1 = FloatInput::from_py(py, lon1)?;
    let i2 = FloatInput::from_py(py, azi1)?;
    let i3 = FloatInput::from_py(py, speed1)?;
    let i4 = FloatInput::from_py(py, lat2)?;
    let i5 = FloatInput::from_py(py, lon2)?;
    let i6 = FloatInput::from_py(py, azi2)?;
    let i7 = FloatInput::from_py(py, speed2)?;
    let i8 = FloatInput::from_py(py, t_min)?;
    let i9 = match t_max {
        Some(obj) => Some(FloatInput::from_py(py, obj)?),
        None => None,
    };

    let mut shapes: Vec<&[usize]> = vec![
        i0.shape(),
        i1.shape(),
        i2.shape(),
        i3.shape(),
        i4.shape(),
        i5.shape(),
        i6.shape(),
        i7.shape(),
        i8.shape(),
    ];
    if let Some(ref tm) = i9 {
        shapes.push(tm.shape());
    }
    let (out_shape, n) = broadcast_shape_many(&shapes)?;

    let o0 = alloc_f64_dyn(py, &out_shape);
    let o1 = alloc_f64_dyn(py, &out_shape);
    let o2 = alloc_f64_dyn(py, &out_shape);
    let o3 = alloc_f64_dyn(py, &out_shape);
    let o4 = alloc_f64_dyn(py, &out_shape);
    let o5 = alloc_f64_dyn(py, &out_shape);
    if n == 0 {
        return Ok((o0, o1, o2, o3, o4, o5));
    }

    let c0 = i0.materialize_f64(&out_shape, n, &[]);
    let c1 = i1.materialize_f64(&out_shape, n, &[]);
    let c2 = i2.materialize_f64(&out_shape, n, &[]);
    let c3 = i3.materialize_f64(&out_shape, n, &[]);
    let c4 = i4.materialize_f64(&out_shape, n, &[]);
    let c5 = i5.materialize_f64(&out_shape, n, &[]);
    let c6 = i6.materialize_f64(&out_shape, n, &[]);
    let c7 = i7.materialize_f64(&out_shape, n, &[]);
    let c8 = i8.materialize_f64(&out_shape, n, &[]);
    let c9 = i9.as_ref().map(|tm| tm.materialize_f64(&out_shape, n, &[]));
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    let s0 = unsafe { out_as_slice_mut(&o0, n) };
    let s1 = unsafe { out_as_slice_mut(&o1, n) };
    let s2 = unsafe { out_as_slice_mut(&o2, n) };
    let s3 = unsafe { out_as_slice_mut(&o3, n) };
    let s4 = unsafe { out_as_slice_mut(&o4, n) };
    let s5 = unsafe { out_as_slice_mut(&o5, n) };

    let tm_slice = c9.as_ref().map(|b| b.as_slice());
    maybe_detach(
        py,
        n.saturating_mul(32),
        opts.parallel,
        opts.parallel_threshold,
        || {
            core_cpa_batch(
                c0.as_slice(),
                c1.as_slice(),
                c2.as_slice(),
                c3.as_slice(),
                c4.as_slice(),
                c5.as_slice(),
                c6.as_slice(),
                c7.as_slice(),
                c8.as_slice(),
                tm_slice,
                is_rhumb,
                s0,
                s1,
                s2,
                s3,
                s4,
                s5,
                opts,
            );
        },
    );
    Ok((o0, o1, o2, o3, o4, o5))
}

#[pyfunction]
#[pyo3(signature = (lat1, lon1, azi1, speed1, lat2, lon2, azi2, speed2, t_min=None, t_max=None, threads=None, parallel=true, parallel_threshold=64))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_cpa_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    azi1: &Bound<'py, PyAny>,
    speed1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    azi2: &Bound<'py, PyAny>,
    speed2: &Bound<'py, PyAny>,
    t_min: Option<&Bound<'py, PyAny>>,
    t_max: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArraySextet<'py>> {
    let zero_obj = 0.0_f64.into_pyobject(py)?.into_any();
    let t_min_ref = t_min.unwrap_or(&zero_obj);
    run_cpa_batch(
        py,
        lat1,
        lon1,
        azi1,
        speed1,
        lat2,
        lon2,
        azi2,
        speed2,
        t_min_ref,
        t_max,
        false,
        threads,
        parallel,
        parallel_threshold,
    )
}

#[pyfunction]
#[pyo3(signature = (lat1, lon1, azi1, speed1, lat2, lon2, azi2, speed2, t_min=None, t_max=None, threads=None, parallel=true, parallel_threshold=64))]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_cpa_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    azi1: &Bound<'py, PyAny>,
    speed1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    azi2: &Bound<'py, PyAny>,
    speed2: &Bound<'py, PyAny>,
    t_min: Option<&Bound<'py, PyAny>>,
    t_max: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArraySextet<'py>> {
    let zero_obj = 0.0_f64.into_pyobject(py)?.into_any();
    let t_min_ref = t_min.unwrap_or(&zero_obj);
    run_cpa_batch(
        py,
        lat1,
        lon1,
        azi1,
        speed1,
        lat2,
        lon2,
        azi2,
        speed2,
        t_min_ref,
        t_max,
        true,
        threads,
        parallel,
        parallel_threshold,
    )
}
