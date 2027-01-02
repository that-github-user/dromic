//! PyO3 bindings for 3-D Earth geodetic Cartesian transforms (`LLA <-> ECEF <-> ENU/NED/AER`),
//! ellipsoidal line-of-sight, ray–ellipsoid intersection, and geometric horizon.

#![allow(unsafe_code)]

use dromic_core::cartesian::{
    aer_to_geodetic_batch_f64 as core_aer_to_geod_batch,
    aer_to_geodetic_ellipsoid_scalar as core_aer_to_geod_ell_scalar,
    aer_to_geodetic_scalar as core_aer_to_geod_scalar,
    ecef_to_enu_batch_f64 as core_ecef_to_enu_batch,
    ecef_to_enu_ellipsoid_scalar as core_ecef_to_enu_ell_scalar,
    ecef_to_enu_scalar as core_ecef_to_enu_scalar,
    ecef_to_geodetic_batch_f32 as core_ecef_to_geod_batch_f32,
    ecef_to_geodetic_batch_f64 as core_ecef_to_geod_batch_f64,
    ecef_to_geodetic_ellipsoid_batch_f64 as core_ecef_to_geod_ell_batch,
    ecef_to_geodetic_ellipsoid_scalar as core_ecef_to_geod_ell_scalar,
    ecef_to_geodetic_scalar as core_ecef_to_geod_scalar,
    enu_to_ecef_batch_f64 as core_enu_to_ecef_batch,
    enu_to_ecef_ellipsoid_scalar as core_enu_to_ecef_ell_scalar,
    enu_to_ecef_scalar as core_enu_to_ecef_scalar,
    enu_to_geodetic_batch_f64 as core_enu_to_geod_batch,
    enu_to_geodetic_ellipsoid_scalar as core_enu_to_geod_ell_scalar,
    enu_to_geodetic_scalar as core_enu_to_geod_scalar,
    geodetic_horizon_batch_f64 as core_horizon_batch,
    geodetic_horizon_ellipsoid_scalar as core_horizon_ell_scalar,
    geodetic_horizon_scalar as core_horizon_scalar,
    geodetic_line_of_sight_batch_f64 as core_los_batch,
    geodetic_line_of_sight_ellipsoid_scalar as core_los_ell_scalar,
    geodetic_line_of_sight_scalar as core_los_scalar,
    geodetic_to_aer_batch_f64 as core_geod_to_aer_batch,
    geodetic_to_aer_ellipsoid_scalar as core_geod_to_aer_ell_scalar,
    geodetic_to_aer_scalar as core_geod_to_aer_scalar,
    geodetic_to_ecef_batch_f32 as core_geod_to_ecef_batch_f32,
    geodetic_to_ecef_batch_f64 as core_geod_to_ecef_batch_f64,
    geodetic_to_ecef_ellipsoid_batch_f64 as core_geod_to_ecef_ell_batch,
    geodetic_to_ecef_ellipsoid_scalar as core_geod_to_ecef_ell_scalar,
    geodetic_to_ecef_scalar as core_geod_to_ecef_scalar,
    geodetic_to_enu_batch_f64 as core_geod_to_enu_batch,
    geodetic_to_enu_ellipsoid_scalar as core_geod_to_enu_ell_scalar,
    geodetic_to_enu_scalar as core_geod_to_enu_scalar,
    geodetic_to_ned_batch_f64 as core_geod_to_ned_batch,
    geodetic_to_ned_ellipsoid_scalar as core_geod_to_ned_ell_scalar,
    geodetic_to_ned_scalar as core_geod_to_ned_scalar,
    ned_to_geodetic_batch_f64 as core_ned_to_geod_batch,
    ned_to_geodetic_ellipsoid_scalar as core_ned_to_geod_ell_scalar,
    ned_to_geodetic_scalar as core_ned_to_geod_scalar,
    ray_ellipsoid_intersect_batch_f64 as core_ray_batch,
    ray_ellipsoid_intersect_ellipsoid_scalar as core_ray_ell_scalar,
    ray_ellipsoid_intersect_scalar as core_ray_scalar,
};
use dromic_core::geodesic::scalar::GeodesicEllipsoid;
use numpy::ndarray::IxDyn;
use numpy::{PyArray, PyArrayDyn, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::array::{
    F64ArrayTriple, FloatInput, alloc_f64_dyn, broadcast_shape_many, make_exec_opts, maybe_detach,
    out_as_slice_mut, typed_byte_bounds, validate_out3,
};
use crate::ellipsoid::extract_ellipsoid;

type LosTriple<'py> = (
    Bound<'py, PyArrayDyn<bool>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
);

// ---------------------------------------------------------------------------
// Direct METH_FASTCALL Scalars (WGS84 & Custom Ellipsoid)
// ---------------------------------------------------------------------------

/// Convert scalar WGS84 geodetic `(lat_deg, lon_deg, h_m)` to ECEF `(x, y, z)` meters.
#[pyfunction]
#[inline]
pub fn geodetic_to_ecef_scalar(lat: f64, lon: f64, h: f64) -> (f64, f64, f64) {
    core_geod_to_ecef_scalar(lat, lon, h)
}

/// Convert scalar geodetic `(lat_deg, lon_deg, h_m)` to ECEF `(x, y, z)` on a custom ellipsoid.
#[pyfunction]
#[inline]
pub fn geodetic_to_ecef_ellipsoid_scalar(
    lat: f64,
    lon: f64,
    h: f64,
    params: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64)> {
    let ell = extract_ellipsoid(params)?;
    Ok(core_geod_to_ecef_ell_scalar(lat, lon, h, &ell))
}

/// Convert scalar WGS84 ECEF `(x, y, z)` meters to geodetic `(lat_deg, lon_deg, h_m)` (Vermeille 2011).
#[pyfunction]
#[inline]
pub fn ecef_to_geodetic_scalar(x: f64, y: f64, z: f64) -> (f64, f64, f64) {
    core_ecef_to_geod_scalar(x, y, z)
}

/// Convert scalar ECEF `(x, y, z)` meters to geodetic `(lat_deg, lon_deg, h_m)` on a custom ellipsoid.
#[pyfunction]
#[inline]
pub fn ecef_to_geodetic_ellipsoid_scalar(
    x: f64,
    y: f64,
    z: f64,
    params: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64)> {
    let ell = extract_ellipsoid(params)?;
    Ok(core_ecef_to_geod_ell_scalar(x, y, z, &ell))
}

/// Convert scalar WGS84 ECEF `(x, y, z)` meters to local `(East, North, Up)` meters at `(lat0, lon0, h0)`.
#[pyfunction]
#[inline]
pub fn ecef_to_enu_scalar(
    x: f64,
    y: f64,
    z: f64,
    lat0: f64,
    lon0: f64,
    h0: f64,
) -> (f64, f64, f64) {
    core_ecef_to_enu_scalar(x, y, z, lat0, lon0, h0)
}

/// Convert scalar ECEF `(x, y, z)` meters to local ENU meters on a custom ellipsoid.
#[pyfunction]
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ecef_to_enu_ellipsoid_scalar(
    x: f64,
    y: f64,
    z: f64,
    lat0: f64,
    lon0: f64,
    h0: f64,
    params: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64)> {
    let ell = extract_ellipsoid(params)?;
    Ok(core_ecef_to_enu_ell_scalar(x, y, z, lat0, lon0, h0, &ell))
}

/// Convert scalar local `(East, North, Up)` meters at `(lat0, lon0, h0)` to WGS84 ECEF `(x, y, z)`.
#[pyfunction]
#[inline]
pub fn enu_to_ecef_scalar(
    e: f64,
    n: f64,
    u: f64,
    lat0: f64,
    lon0: f64,
    h0: f64,
) -> (f64, f64, f64) {
    core_enu_to_ecef_scalar(e, n, u, lat0, lon0, h0)
}

/// Convert scalar local ENU meters to ECEF `(x, y, z)` on a custom ellipsoid.
#[pyfunction]
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn enu_to_ecef_ellipsoid_scalar(
    e: f64,
    n: f64,
    u: f64,
    lat0: f64,
    lon0: f64,
    h0: f64,
    params: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64)> {
    let ell = extract_ellipsoid(params)?;
    Ok(core_enu_to_ecef_ell_scalar(e, n, u, lat0, lon0, h0, &ell))
}

/// Convert scalar WGS84 `(lat, lon, h)` to local `(East, North, Up)` meters at `(lat0, lon0, h0)`.
#[pyfunction]
#[inline]
pub fn geodetic_to_enu_scalar(
    lat: f64,
    lon: f64,
    h: f64,
    lat0: f64,
    lon0: f64,
    h0: f64,
) -> (f64, f64, f64) {
    core_geod_to_enu_scalar(lat, lon, h, lat0, lon0, h0)
}

/// Convert scalar geodetic `(lat, lon, h)` to local ENU meters on a custom ellipsoid.
#[pyfunction]
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn geodetic_to_enu_ellipsoid_scalar(
    lat: f64,
    lon: f64,
    h: f64,
    lat0: f64,
    lon0: f64,
    h0: f64,
    params: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64)> {
    let ell = extract_ellipsoid(params)?;
    Ok(core_geod_to_enu_ell_scalar(
        lat, lon, h, lat0, lon0, h0, &ell,
    ))
}

/// Convert scalar local `(East, North, Up)` meters at `(lat0, lon0, h0)` to WGS84 `(lat, lon, h)`.
#[pyfunction]
#[inline]
pub fn enu_to_geodetic_scalar(
    e: f64,
    n: f64,
    u: f64,
    lat0: f64,
    lon0: f64,
    h0: f64,
) -> (f64, f64, f64) {
    core_enu_to_geod_scalar(e, n, u, lat0, lon0, h0)
}

/// Convert scalar local ENU meters to geodetic `(lat, lon, h)` on a custom ellipsoid.
#[pyfunction]
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn enu_to_geodetic_ellipsoid_scalar(
    e: f64,
    n: f64,
    u: f64,
    lat0: f64,
    lon0: f64,
    h0: f64,
    params: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64)> {
    let ell = extract_ellipsoid(params)?;
    Ok(core_enu_to_geod_ell_scalar(e, n, u, lat0, lon0, h0, &ell))
}

/// Convert scalar WGS84 `(lat, lon, h)` to local `(North, East, Down)` meters at `(lat0, lon0, h0)`.
#[pyfunction]
#[inline]
pub fn geodetic_to_ned_scalar(
    lat: f64,
    lon: f64,
    h: f64,
    lat0: f64,
    lon0: f64,
    h0: f64,
) -> (f64, f64, f64) {
    core_geod_to_ned_scalar(lat, lon, h, lat0, lon0, h0)
}

/// Convert scalar geodetic `(lat, lon, h)` to local NED meters on a custom ellipsoid.
#[pyfunction]
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn geodetic_to_ned_ellipsoid_scalar(
    lat: f64,
    lon: f64,
    h: f64,
    lat0: f64,
    lon0: f64,
    h0: f64,
    params: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64)> {
    let ell = extract_ellipsoid(params)?;
    Ok(core_geod_to_ned_ell_scalar(
        lat, lon, h, lat0, lon0, h0, &ell,
    ))
}

/// Convert scalar local `(North, East, Down)` meters at `(lat0, lon0, h0)` to WGS84 `(lat, lon, h)`.
#[pyfunction]
#[inline]
pub fn ned_to_geodetic_scalar(
    n: f64,
    e: f64,
    d: f64,
    lat0: f64,
    lon0: f64,
    h0: f64,
) -> (f64, f64, f64) {
    core_ned_to_geod_scalar(n, e, d, lat0, lon0, h0)
}

/// Convert scalar local NED meters to geodetic `(lat, lon, h)` on a custom ellipsoid.
#[pyfunction]
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ned_to_geodetic_ellipsoid_scalar(
    n: f64,
    e: f64,
    d: f64,
    lat0: f64,
    lon0: f64,
    h0: f64,
    params: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64)> {
    let ell = extract_ellipsoid(params)?;
    Ok(core_ned_to_geod_ell_scalar(n, e, d, lat0, lon0, h0, &ell))
}

/// Convert scalar WGS84 `(lat, lon, h)` to local `(azimuth_deg, elevation_deg, slant_range_m)`.
#[pyfunction]
#[inline]
pub fn geodetic_to_aer_scalar(
    lat: f64,
    lon: f64,
    h: f64,
    lat0: f64,
    lon0: f64,
    h0: f64,
) -> (f64, f64, f64) {
    core_geod_to_aer_scalar(lat, lon, h, lat0, lon0, h0)
}

/// Convert scalar geodetic `(lat, lon, h)` to local AER on a custom ellipsoid.
#[pyfunction]
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn geodetic_to_aer_ellipsoid_scalar(
    lat: f64,
    lon: f64,
    h: f64,
    lat0: f64,
    lon0: f64,
    h0: f64,
    params: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64)> {
    let ell = extract_ellipsoid(params)?;
    Ok(core_geod_to_aer_ell_scalar(
        lat, lon, h, lat0, lon0, h0, &ell,
    ))
}

/// Convert scalar `(azimuth_deg, elevation_deg, slant_range_m)` at `(lat0, lon0, h0)` to WGS84 `(lat, lon, h)`.
#[pyfunction]
#[inline]
pub fn aer_to_geodetic_scalar(
    azi: f64,
    elev: f64,
    slant_range: f64,
    lat0: f64,
    lon0: f64,
    h0: f64,
) -> (f64, f64, f64) {
    core_aer_to_geod_scalar(azi, elev, slant_range, lat0, lon0, h0)
}

/// Convert scalar local AER to geodetic `(lat, lon, h)` on a custom ellipsoid.
#[pyfunction]
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn aer_to_geodetic_ellipsoid_scalar(
    azi: f64,
    elev: f64,
    slant_range: f64,
    lat0: f64,
    lon0: f64,
    h0: f64,
    params: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64)> {
    let ell = extract_ellipsoid(params)?;
    Ok(core_aer_to_geod_ell_scalar(
        azi,
        elev,
        slant_range,
        lat0,
        lon0,
        h0,
        &ell,
    ))
}

/// Test exact WGS84 line-of-sight returning `(visible, clearance_m, slant_range_m)`.
#[pyfunction]
#[inline]
pub fn geodetic_line_of_sight_scalar(
    lat1: f64,
    lon1: f64,
    h1: f64,
    lat2: f64,
    lon2: f64,
    h2: f64,
) -> (bool, f64, f64) {
    core_los_scalar(lat1, lon1, h1, lat2, lon2, h2)
}

/// Test exact line-of-sight returning `(visible, clearance_m, slant_range_m)` on a custom ellipsoid.
#[pyfunction]
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn geodetic_line_of_sight_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    h1: f64,
    lat2: f64,
    lon2: f64,
    h2: f64,
    params: &Bound<'_, PyAny>,
) -> PyResult<(bool, f64, f64)> {
    let ell = extract_ellipsoid(params)?;
    Ok(core_los_ell_scalar(lat1, lon1, h1, lat2, lon2, h2, &ell))
}

/// Compute scalar first pierce point `(lat_deg, lon_deg, slant_range_m)` of a 3-D ray on WGS84.
#[pyfunction]
#[inline]
pub fn ray_ellipsoid_intersect_scalar(
    lat0: f64,
    lon0: f64,
    h0: f64,
    azi: f64,
    elev: f64,
) -> (f64, f64, f64) {
    core_ray_scalar(lat0, lon0, h0, azi, elev)
}

/// Compute scalar first pierce point `(lat_deg, lon_deg, slant_range_m)` of a 3-D ray on a custom ellipsoid.
#[pyfunction]
#[inline]
pub fn ray_ellipsoid_intersect_ellipsoid_scalar(
    lat0: f64,
    lon0: f64,
    h0: f64,
    azi: f64,
    elev: f64,
    params: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64)> {
    let ell = extract_ellipsoid(params)?;
    Ok(core_ray_ell_scalar(lat0, lon0, h0, azi, elev, &ell))
}

/// Compute scalar exact WGS84 geometric horizon `(slant_range_m, ground_dist_m, dip_deg)`.
#[pyfunction]
#[inline]
pub fn geodetic_horizon_scalar(lat: f64, lon: f64, h: f64, azi: f64) -> (f64, f64, f64) {
    core_horizon_scalar(lat, lon, h, azi)
}

/// Compute scalar exact geometric horizon `(slant_range_m, ground_dist_m, dip_deg)` on a custom ellipsoid.
#[pyfunction]
#[inline]
pub fn geodetic_horizon_ellipsoid_scalar(
    lat: f64,
    lon: f64,
    h: f64,
    azi: f64,
    params: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64)> {
    let ell = extract_ellipsoid(params)?;
    let geod =
        GeodesicEllipsoid::new(ell.a, ell.f).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(core_horizon_ell_scalar(lat, lon, h, azi, &ell, &geod))
}

// ---------------------------------------------------------------------------
// Vectorized SIMD + Rayon Batch Entrypoints (with out= & N-D Broadcasting)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn run_3_to_3_batch<'py, F64Fn, F32Fn>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    c: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
    f64_fn: F64Fn,
    f32_fn: Option<F32Fn>,
) -> PyResult<F64ArrayTriple<'py>>
where
    F64Fn: FnOnce(
            &[f64],
            &[f64],
            &[f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
            dromic_core::pool::ExecOpts,
        ) + Send,
    F32Fn: FnOnce(
            &[f32],
            &[f32],
            &[f32],
            &mut [f64],
            &mut [f64],
            &mut [f64],
            dromic_core::pool::ExecOpts,
        ) + Send,
{
    let ia = FloatInput::from_py(py, a)?;
    let ib = FloatInput::from_py(py, b)?;
    let ic = FloatInput::from_py(py, c)?;
    let (out_shape, n) = broadcast_shape_many(&[ia.shape(), ib.shape(), ic.shape()])?;

    let (o0, o1, o2, out_bounds) = match out {
        Some(obj) => {
            let (x0, x1, x2) = validate_out3(py, obj, &out_shape)?;
            let bs = [
                typed_byte_bounds(&x0),
                typed_byte_bounds(&x1),
                typed_byte_bounds(&x2),
            ];
            (x0, x1, x2, bs)
        }
        None => (
            alloc_f64_dyn(py, &out_shape),
            alloc_f64_dyn(py, &out_shape),
            alloc_f64_dyn(py, &out_shape),
            [None, None, None],
        ),
    };
    if n == 0 {
        return Ok((o0, o1, o2));
    }

    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    let s0 = unsafe { out_as_slice_mut(&o0, n) };
    let s1 = unsafe { out_as_slice_mut(&o1, n) };
    let s2 = unsafe { out_as_slice_mut(&o2, n) };

    if let Some(f32_kernel) = f32_fn
        && ia.is_f32()
        && ib.is_f32()
        && ic.is_f32()
        && ia.shape() == out_shape.as_slice()
        && ib.shape() == out_shape.as_slice()
        && ic.shape() == out_shape.as_slice()
    {
        let ca = ia.borrow_or_copy_f32(n, &out_bounds);
        let cb = ib.borrow_or_copy_f32(n, &out_bounds);
        let cc = ic.borrow_or_copy_f32(n, &out_bounds);
        let (ra, rb, rc) = (ca.as_slice(), cb.as_slice(), cc.as_slice());
        maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
            f32_kernel(ra, rb, rc, s0, s1, s2, opts);
        });
        return Ok((o0, o1, o2));
    }

    let ca = ia.materialize_f64(&out_shape, n, &out_bounds);
    let cb = ib.materialize_f64(&out_shape, n, &out_bounds);
    let cc = ic.materialize_f64(&out_shape, n, &out_bounds);
    let (ra, rb, rc) = (ca.as_slice(), cb.as_slice(), cc.as_slice());
    maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
        f64_fn(ra, rb, rc, s0, s1, s2, opts);
    });
    Ok((o0, o1, o2))
}

#[allow(clippy::too_many_arguments)]
fn run_6_to_3_py<'py, F>(
    py: Python<'py>,
    a0: &Bound<'py, PyAny>,
    a1: &Bound<'py, PyAny>,
    a2: &Bound<'py, PyAny>,
    b0: &Bound<'py, PyAny>,
    b1: &Bound<'py, PyAny>,
    b2: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
    kernel: F,
) -> PyResult<F64ArrayTriple<'py>>
where
    F: FnOnce(
            &[f64],
            &[f64],
            &[f64],
            &[f64],
            &[f64],
            &[f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
            dromic_core::pool::ExecOpts,
        ) + Send,
{
    let i0 = FloatInput::from_py(py, a0)?;
    let i1 = FloatInput::from_py(py, a1)?;
    let i2 = FloatInput::from_py(py, a2)?;
    let i3 = FloatInput::from_py(py, b0)?;
    let i4 = FloatInput::from_py(py, b1)?;
    let i5 = FloatInput::from_py(py, b2)?;
    let (out_shape, n) = broadcast_shape_many(&[
        i0.shape(),
        i1.shape(),
        i2.shape(),
        i3.shape(),
        i4.shape(),
        i5.shape(),
    ])?;

    let (o0, o1, o2, out_bounds) = match out {
        Some(obj) => {
            let (x0, x1, x2) = validate_out3(py, obj, &out_shape)?;
            let bs = [
                typed_byte_bounds(&x0),
                typed_byte_bounds(&x1),
                typed_byte_bounds(&x2),
            ];
            (x0, x1, x2, bs)
        }
        None => (
            alloc_f64_dyn(py, &out_shape),
            alloc_f64_dyn(py, &out_shape),
            alloc_f64_dyn(py, &out_shape),
            [None, None, None],
        ),
    };
    if n == 0 {
        return Ok((o0, o1, o2));
    }
    let c0 = i0.materialize_f64(&out_shape, n, &out_bounds);
    let c1 = i1.materialize_f64(&out_shape, n, &out_bounds);
    let c2 = i2.materialize_f64(&out_shape, n, &out_bounds);
    let c3 = i3.materialize_f64(&out_shape, n, &out_bounds);
    let c4 = i4.materialize_f64(&out_shape, n, &out_bounds);
    let c5 = i5.materialize_f64(&out_shape, n, &out_bounds);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    let s0 = unsafe { out_as_slice_mut(&o0, n) };
    let s1 = unsafe { out_as_slice_mut(&o1, n) };
    let s2 = unsafe { out_as_slice_mut(&o2, n) };
    let (r0, r1, r2, r3, r4, r5) = (
        c0.as_slice(),
        c1.as_slice(),
        c2.as_slice(),
        c3.as_slice(),
        c4.as_slice(),
        c5.as_slice(),
    );
    maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
        kernel(r0, r1, r2, r3, r4, r5, s0, s1, s2, opts);
    });
    Ok((o0, o1, o2))
}

#[pyfunction]
#[pyo3(signature = (lat, lon, h, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn geodetic_to_ecef_batch<'py>(
    py: Python<'py>,
    lat: &Bound<'py, PyAny>,
    lon: &Bound<'py, PyAny>,
    h: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayTriple<'py>> {
    run_3_to_3_batch(
        py,
        lat,
        lon,
        h,
        out,
        threads,
        parallel,
        parallel_threshold,
        core_geod_to_ecef_batch_f64,
        Some(core_geod_to_ecef_batch_f32),
    )
}

#[pyfunction]
#[pyo3(signature = (lat, lon, h, params, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn geodetic_to_ecef_ellipsoid_batch<'py>(
    py: Python<'py>,
    lat: &Bound<'py, PyAny>,
    lon: &Bound<'py, PyAny>,
    h: &Bound<'py, PyAny>,
    params: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayTriple<'py>> {
    let ell = extract_ellipsoid(params)?;
    run_3_to_3_batch(
        py,
        lat,
        lon,
        h,
        out,
        threads,
        parallel,
        parallel_threshold,
        move |la, lo, hv, ox, oy, oz, opts| {
            core_geod_to_ecef_ell_batch(la, lo, hv, &ell, ox, oy, oz, opts);
        },
        None::<
            fn(
                &[f32],
                &[f32],
                &[f32],
                &mut [f64],
                &mut [f64],
                &mut [f64],
                dromic_core::pool::ExecOpts,
            ),
        >,
    )
}

#[pyfunction]
#[pyo3(signature = (x, y, z, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn ecef_to_geodetic_batch<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayTriple<'py>> {
    run_3_to_3_batch(
        py,
        x,
        y,
        z,
        out,
        threads,
        parallel,
        parallel_threshold,
        core_ecef_to_geod_batch_f64,
        Some(core_ecef_to_geod_batch_f32),
    )
}

#[pyfunction]
#[pyo3(signature = (x, y, z, params, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn ecef_to_geodetic_ellipsoid_batch<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
    params: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayTriple<'py>> {
    let ell = extract_ellipsoid(params)?;
    run_3_to_3_batch(
        py,
        x,
        y,
        z,
        out,
        threads,
        parallel,
        parallel_threshold,
        move |xv, yv, zv, ola, olo, oh, opts| {
            core_ecef_to_geod_ell_batch(xv, yv, zv, &ell, ola, olo, oh, opts);
        },
        None::<
            fn(
                &[f32],
                &[f32],
                &[f32],
                &mut [f64],
                &mut [f64],
                &mut [f64],
                dromic_core::pool::ExecOpts,
            ),
        >,
    )
}

#[pyfunction]
#[pyo3(signature = (x, y, z, lat0, lon0, h0, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn ecef_to_enu_batch<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
    lat0: &Bound<'py, PyAny>,
    lon0: &Bound<'py, PyAny>,
    h0: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayTriple<'py>> {
    run_6_to_3_py(
        py,
        x,
        y,
        z,
        lat0,
        lon0,
        h0,
        out,
        threads,
        parallel,
        parallel_threshold,
        core_ecef_to_enu_batch,
    )
}

#[pyfunction]
#[pyo3(signature = (e, n, u, lat0, lon0, h0, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn enu_to_ecef_batch<'py>(
    py: Python<'py>,
    e: &Bound<'py, PyAny>,
    n: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    lat0: &Bound<'py, PyAny>,
    lon0: &Bound<'py, PyAny>,
    h0: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayTriple<'py>> {
    run_6_to_3_py(
        py,
        e,
        n,
        u,
        lat0,
        lon0,
        h0,
        out,
        threads,
        parallel,
        parallel_threshold,
        core_enu_to_ecef_batch,
    )
}

#[pyfunction]
#[pyo3(signature = (lat, lon, h, lat0, lon0, h0, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn geodetic_to_enu_batch<'py>(
    py: Python<'py>,
    lat: &Bound<'py, PyAny>,
    lon: &Bound<'py, PyAny>,
    h: &Bound<'py, PyAny>,
    lat0: &Bound<'py, PyAny>,
    lon0: &Bound<'py, PyAny>,
    h0: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayTriple<'py>> {
    run_6_to_3_py(
        py,
        lat,
        lon,
        h,
        lat0,
        lon0,
        h0,
        out,
        threads,
        parallel,
        parallel_threshold,
        core_geod_to_enu_batch,
    )
}

#[pyfunction]
#[pyo3(signature = (e, n, u, lat0, lon0, h0, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn enu_to_geodetic_batch<'py>(
    py: Python<'py>,
    e: &Bound<'py, PyAny>,
    n: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    lat0: &Bound<'py, PyAny>,
    lon0: &Bound<'py, PyAny>,
    h0: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayTriple<'py>> {
    run_6_to_3_py(
        py,
        e,
        n,
        u,
        lat0,
        lon0,
        h0,
        out,
        threads,
        parallel,
        parallel_threshold,
        core_enu_to_geod_batch,
    )
}

#[pyfunction]
#[pyo3(signature = (lat, lon, h, lat0, lon0, h0, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn geodetic_to_ned_batch<'py>(
    py: Python<'py>,
    lat: &Bound<'py, PyAny>,
    lon: &Bound<'py, PyAny>,
    h: &Bound<'py, PyAny>,
    lat0: &Bound<'py, PyAny>,
    lon0: &Bound<'py, PyAny>,
    h0: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayTriple<'py>> {
    run_6_to_3_py(
        py,
        lat,
        lon,
        h,
        lat0,
        lon0,
        h0,
        out,
        threads,
        parallel,
        parallel_threshold,
        core_geod_to_ned_batch,
    )
}

#[pyfunction]
#[pyo3(signature = (n, e, d, lat0, lon0, h0, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn ned_to_geodetic_batch<'py>(
    py: Python<'py>,
    n: &Bound<'py, PyAny>,
    e: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    lat0: &Bound<'py, PyAny>,
    lon0: &Bound<'py, PyAny>,
    h0: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayTriple<'py>> {
    run_6_to_3_py(
        py,
        n,
        e,
        d,
        lat0,
        lon0,
        h0,
        out,
        threads,
        parallel,
        parallel_threshold,
        core_ned_to_geod_batch,
    )
}

#[pyfunction]
#[pyo3(signature = (lat, lon, h, lat0, lon0, h0, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn geodetic_to_aer_batch<'py>(
    py: Python<'py>,
    lat: &Bound<'py, PyAny>,
    lon: &Bound<'py, PyAny>,
    h: &Bound<'py, PyAny>,
    lat0: &Bound<'py, PyAny>,
    lon0: &Bound<'py, PyAny>,
    h0: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayTriple<'py>> {
    run_6_to_3_py(
        py,
        lat,
        lon,
        h,
        lat0,
        lon0,
        h0,
        out,
        threads,
        parallel,
        parallel_threshold,
        core_geod_to_aer_batch,
    )
}

#[pyfunction]
#[pyo3(signature = (azi, elev, slant_range, lat0, lon0, h0, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn aer_to_geodetic_batch<'py>(
    py: Python<'py>,
    azi: &Bound<'py, PyAny>,
    elev: &Bound<'py, PyAny>,
    slant_range: &Bound<'py, PyAny>,
    lat0: &Bound<'py, PyAny>,
    lon0: &Bound<'py, PyAny>,
    h0: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayTriple<'py>> {
    run_6_to_3_py(
        py,
        azi,
        elev,
        slant_range,
        lat0,
        lon0,
        h0,
        out,
        threads,
        parallel,
        parallel_threshold,
        core_aer_to_geod_batch,
    )
}

#[pyfunction]
#[pyo3(signature = (lat1, lon1, h1, lat2, lon2, h2, threads=None, parallel=true, parallel_threshold=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodetic_line_of_sight_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    h1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    h2: &Bound<'py, PyAny>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<LosTriple<'py>> {
    let i0 = FloatInput::from_py(py, lat1)?;
    let i1 = FloatInput::from_py(py, lon1)?;
    let i2 = FloatInput::from_py(py, h1)?;
    let i3 = FloatInput::from_py(py, lat2)?;
    let i4 = FloatInput::from_py(py, lon2)?;
    let i5 = FloatInput::from_py(py, h2)?;
    let (out_shape, n) = broadcast_shape_many(&[
        i0.shape(),
        i1.shape(),
        i2.shape(),
        i3.shape(),
        i4.shape(),
        i5.shape(),
    ])?;

    let o_clr = alloc_f64_dyn(py, &out_shape);
    let o_sl = alloc_f64_dyn(py, &out_shape);
    let mut vis_vec = vec![false; n];
    if n > 0 {
        let c0 = i0.materialize_f64(&out_shape, n, &[]);
        let c1 = i1.materialize_f64(&out_shape, n, &[]);
        let c2 = i2.materialize_f64(&out_shape, n, &[]);
        let c3 = i3.materialize_f64(&out_shape, n, &[]);
        let c4 = i4.materialize_f64(&out_shape, n, &[]);
        let c5 = i5.materialize_f64(&out_shape, n, &[]);
        let opts = make_exec_opts(threads, parallel, parallel_threshold);
        let s_clr = unsafe { out_as_slice_mut(&o_clr, n) };
        let s_sl = unsafe { out_as_slice_mut(&o_sl, n) };
        let (r0, r1, r2, r3, r4, r5) = (
            c0.as_slice(),
            c1.as_slice(),
            c2.as_slice(),
            c3.as_slice(),
            c4.as_slice(),
            c5.as_slice(),
        );
        maybe_detach(
            py,
            n.saturating_mul(4),
            opts.parallel,
            opts.parallel_threshold,
            || {
                core_los_batch(r0, r1, r2, r3, r4, r5, &mut vis_vec, s_clr, s_sl, opts);
            },
        );
    }
    let o_vis = PyArray::from_vec(py, vis_vec)
        .reshape(IxDyn(&out_shape))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((o_vis, o_clr, o_sl))
}

#[pyfunction]
#[pyo3(signature = (lat0, lon0, h0, azi, elev, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn ray_ellipsoid_intersect_batch<'py>(
    py: Python<'py>,
    lat0: &Bound<'py, PyAny>,
    lon0: &Bound<'py, PyAny>,
    h0: &Bound<'py, PyAny>,
    azi: &Bound<'py, PyAny>,
    elev: &Bound<'py, PyAny>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayTriple<'py>> {
    let i0 = FloatInput::from_py(py, lat0)?;
    let i1 = FloatInput::from_py(py, lon0)?;
    let i2 = FloatInput::from_py(py, h0)?;
    let i3 = FloatInput::from_py(py, azi)?;
    let i4 = FloatInput::from_py(py, elev)?;
    let (out_shape, n) =
        broadcast_shape_many(&[i0.shape(), i1.shape(), i2.shape(), i3.shape(), i4.shape()])?;
    let o0 = alloc_f64_dyn(py, &out_shape);
    let o1 = alloc_f64_dyn(py, &out_shape);
    let o2 = alloc_f64_dyn(py, &out_shape);
    if n == 0 {
        return Ok((o0, o1, o2));
    }
    let c0 = i0.materialize_f64(&out_shape, n, &[]);
    let c1 = i1.materialize_f64(&out_shape, n, &[]);
    let c2 = i2.materialize_f64(&out_shape, n, &[]);
    let c3 = i3.materialize_f64(&out_shape, n, &[]);
    let c4 = i4.materialize_f64(&out_shape, n, &[]);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    let s0 = unsafe { out_as_slice_mut(&o0, n) };
    let s1 = unsafe { out_as_slice_mut(&o1, n) };
    let s2 = unsafe { out_as_slice_mut(&o2, n) };
    let (r0, r1, r2, r3, r4) = (
        c0.as_slice(),
        c1.as_slice(),
        c2.as_slice(),
        c3.as_slice(),
        c4.as_slice(),
    );
    maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
        core_ray_batch(r0, r1, r2, r3, r4, s0, s1, s2, opts);
    });
    Ok((o0, o1, o2))
}

#[pyfunction]
#[pyo3(signature = (lat, lon, h, azi, threads=None, parallel=true, parallel_threshold=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodetic_horizon_batch<'py>(
    py: Python<'py>,
    lat: &Bound<'py, PyAny>,
    lon: &Bound<'py, PyAny>,
    h: &Bound<'py, PyAny>,
    azi: &Bound<'py, PyAny>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayTriple<'py>> {
    let i0 = FloatInput::from_py(py, lat)?;
    let i1 = FloatInput::from_py(py, lon)?;
    let i2 = FloatInput::from_py(py, h)?;
    let i3 = FloatInput::from_py(py, azi)?;
    let (out_shape, n) = broadcast_shape_many(&[i0.shape(), i1.shape(), i2.shape(), i3.shape()])?;
    let o0 = alloc_f64_dyn(py, &out_shape);
    let o1 = alloc_f64_dyn(py, &out_shape);
    let o2 = alloc_f64_dyn(py, &out_shape);
    if n == 0 {
        return Ok((o0, o1, o2));
    }
    let c0 = i0.materialize_f64(&out_shape, n, &[]);
    let c1 = i1.materialize_f64(&out_shape, n, &[]);
    let c2 = i2.materialize_f64(&out_shape, n, &[]);
    let c3 = i3.materialize_f64(&out_shape, n, &[]);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    let s0 = unsafe { out_as_slice_mut(&o0, n) };
    let s1 = unsafe { out_as_slice_mut(&o1, n) };
    let s2 = unsafe { out_as_slice_mut(&o2, n) };
    let (r0, r1, r2, r3) = (c0.as_slice(), c1.as_slice(), c2.as_slice(), c3.as_slice());
    maybe_detach(
        py,
        n.saturating_mul(4),
        opts.parallel,
        opts.parallel_threshold,
        || {
            core_horizon_batch(r0, r1, r2, r3, s0, s1, s2, opts);
        },
    );
    Ok((o0, o1, o2))
}
