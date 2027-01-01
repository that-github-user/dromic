//! PyO3 bindings for fused native Rust WGS84 geometry solvers:
//! `geodesic_intersect`, `geodesic_segment_intersect`, `geodesic_cross_track`,
//! `rhumb_cross_track`, `geodesic_nearest_on_path`, and `rhumb_nearest_on_path_full`.

#![allow(unsafe_code)]

use dromic_core::geometry::{
    geodesic_cross_track_batch as core_geod_xtd_batch,
    geodesic_cross_track_hoisted as core_geod_xtd_hoisted,
    geodesic_cross_track_scalar as core_geod_xtd_scalar,
    geodesic_intersect_batch as core_geod_intersect_batch,
    geodesic_intersect_scalar as core_geod_intersect_scalar,
    geodesic_intersections_within_scalar as core_geod_intersections_within_scalar,
    geodesic_nearest_on_path_batch as core_geod_nearest_batch,
    geodesic_nearest_on_path_scalar as core_geod_nearest_scalar,
    geodesic_rhumb_intersect_batch as core_geod_rhumb_intersect_batch,
    geodesic_rhumb_intersect_ellipsoid_batch as core_geod_rhumb_intersect_ell_batch,
    geodesic_rhumb_intersect_ellipsoid_scalar as core_geod_rhumb_intersect_ell_scalar,
    geodesic_rhumb_intersect_next_batch as core_geod_rhumb_intersect_next_batch,
    geodesic_rhumb_intersect_next_ellipsoid_batch as core_geod_rhumb_intersect_next_ell_batch,
    geodesic_rhumb_intersect_next_ellipsoid_scalar as core_geod_rhumb_intersect_next_ell_scalar,
    geodesic_rhumb_intersect_next_scalar as core_geod_rhumb_intersect_next_scalar,
    geodesic_rhumb_intersect_scalar as core_geod_rhumb_intersect_scalar,
    geodesic_rhumb_intersections_within_ellipsoid_scalar as core_geod_rhumb_intersections_within_ell_scalar,
    geodesic_rhumb_intersections_within_scalar as core_geod_rhumb_intersections_within_scalar,
    geodesic_rhumb_segment_intersect_batch as core_geod_rhumb_seg_intersect_batch,
    geodesic_rhumb_segment_intersect_ellipsoid_batch as core_geod_rhumb_seg_intersect_ell_batch,
    geodesic_rhumb_segment_intersect_ellipsoid_scalar as core_geod_rhumb_seg_intersect_ell_scalar,
    geodesic_rhumb_segment_intersect_scalar as core_geod_rhumb_seg_intersect_scalar,
    geodesic_rhumb_segment_intersections_ellipsoid_scalar as core_geod_rhumb_seg_intersections_ell_scalar,
    geodesic_rhumb_segment_intersections_scalar as core_geod_rhumb_seg_intersections_scalar,
    geodesic_segment_intersect_batch as core_geod_seg_intersect_batch,
    geodesic_segment_intersect_scalar as core_geod_seg_intersect_scalar,
    rhumb_cross_track_batch as core_rhumb_xtd_batch,
    rhumb_cross_track_hoisted as core_rhumb_xtd_hoisted,
    rhumb_cross_track_scalar as core_rhumb_xtd_scalar,
    rhumb_intersect_batch as core_rhumb_intersect_batch,
    rhumb_intersect_ellipsoid_batch as core_rhumb_intersect_ell_batch,
    rhumb_intersect_ellipsoid_scalar as core_rhumb_intersect_ell_scalar,
    rhumb_intersect_scalar as core_rhumb_intersect_scalar,
    rhumb_nearest_on_path_batch as core_rhumb_nearest_batch,
    rhumb_nearest_on_path_scalar as core_rhumb_nearest_scalar,
    rhumb_segment_intersect_batch as core_rhumb_seg_intersect_batch,
    rhumb_segment_intersect_ellipsoid_batch as core_rhumb_seg_intersect_ell_batch,
    rhumb_segment_intersect_ellipsoid_scalar as core_rhumb_seg_intersect_ell_scalar,
    rhumb_segment_intersect_scalar as core_rhumb_seg_intersect_scalar,
    rhumb_segment_intersections_ellipsoid_scalar as core_rhumb_seg_intersections_ell_scalar,
    rhumb_segment_intersections_scalar as core_rhumb_seg_intersections_scalar,
};
use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::array::{
    F64ArrayPair, F64ArrayQuad, FloatInput, NearestPathTriple, OutBuf, alloc_f64_1d, alloc_f64_dyn,
    alloc_isize_1d, broadcast_shape_many, format_shape, make_exec_opts, maybe_detach,
    out_1d_as_slice_mut, out_as_slice_mut, out_isize_1d_as_slice_mut, typed_byte_bounds,
    validate_out2_geod,
};
use crate::ellipsoid::extract_ellipsoid;

type F64Array1Quad<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

// ---------------------------------------------------------------------------
// Direct METH_FASTCALL Geometry Scalars
// ---------------------------------------------------------------------------

/// Direct WGS84 scalar infinite geodesic intersection `(lat, lon, s1, s2)`.
#[pyfunction]
#[inline]
pub fn geodesic_intersect_scalar(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    lat2: f64,
    lon2: f64,
    azi2: f64,
) -> (f64, f64, f64, f64) {
    core_geod_intersect_scalar(lat1, lon1, azi1, lat2, lon2, azi2)
}

/// Direct WGS84 scalar finite geodesic segment intersection `(lat, lon, s1, s2)`.
#[pyfunction]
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
    core_geod_seg_intersect_scalar(lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4)
}

/// Direct WGS84 scalar geodesic cross-track & along-track distance `(xtd, atd)`.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, lat3, lon3, clamp=false))]
#[inline]
pub fn geodesic_cross_track_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    lat3: f64,
    lon3: f64,
    clamp: bool,
) -> (f64, f64) {
    core_geod_xtd_scalar(lat1, lon1, lat2, lon2, lat3, lon3, clamp)
}

/// Direct WGS84 scalar rhumb cross-track & along-track distance `(xtd, atd)`.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, lat3, lon3, clamp=false))]
#[inline]
pub fn rhumb_cross_track_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    lat3: f64,
    lon3: f64,
    clamp: bool,
) -> (f64, f64) {
    core_rhumb_xtd_scalar(lat1, lon1, lat2, lon2, lat3, lon3, clamp)
}

// ---------------------------------------------------------------------------
// Batch Geodesic Intersection & Segment Intersection
// ---------------------------------------------------------------------------

/// Vectorized WGS84 infinite geodesic intersection `(lat, lon, s1, s2)` with Rayon parallelism.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, azi1, lat2, lon2, azi2, threads=None, parallel=true, parallel_threshold=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_intersect_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    azi1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    azi2: &Bound<'py, PyAny>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayQuad<'py>> {
    let i1 = FloatInput::from_py(py, lat1)?;
    let i2 = FloatInput::from_py(py, lon1)?;
    let i3 = FloatInput::from_py(py, azi1)?;
    let i4 = FloatInput::from_py(py, lat2)?;
    let i5 = FloatInput::from_py(py, lon2)?;
    let i6 = FloatInput::from_py(py, azi2)?;
    let (out_shape, n) = broadcast_shape_many(&[
        i1.shape(),
        i2.shape(),
        i3.shape(),
        i4.shape(),
        i5.shape(),
        i6.shape(),
    ])?;

    let o_lat = alloc_f64_dyn(py, &out_shape);
    let o_lon = alloc_f64_dyn(py, &out_shape);
    let o_s1 = alloc_f64_dyn(py, &out_shape);
    let o_s2 = alloc_f64_dyn(py, &out_shape);
    if n == 0 {
        return Ok((o_lat, o_lon, o_s1, o_s2));
    }

    let c1 = i1.materialize_f64(&out_shape, n, &[]);
    let c2 = i2.materialize_f64(&out_shape, n, &[]);
    let c3 = i3.materialize_f64(&out_shape, n, &[]);
    let c4 = i4.materialize_f64(&out_shape, n, &[]);
    let c5 = i5.materialize_f64(&out_shape, n, &[]);
    let c6 = i6.materialize_f64(&out_shape, n, &[]);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    // SAFETY: `o_lat..o_s2` are freshly allocated C-contiguous arrays disjoint from inputs.
    let s_lat = unsafe { out_as_slice_mut(&o_lat, n) };
    let s_lon = unsafe { out_as_slice_mut(&o_lon, n) };
    let s_s1 = unsafe { out_as_slice_mut(&o_s1, n) };
    let s_s2 = unsafe { out_as_slice_mut(&o_s2, n) };
    let (r1, r2, r3, r4, r5, r6) = (
        c1.as_slice(),
        c2.as_slice(),
        c3.as_slice(),
        c4.as_slice(),
        c5.as_slice(),
        c6.as_slice(),
    );
    maybe_detach(
        py,
        n.saturating_mul(8),
        opts.parallel,
        opts.parallel_threshold,
        || {
            core_geod_intersect_batch(r1, r2, r3, r4, r5, r6, s_lat, s_lon, s_s1, s_s2, opts);
        },
    );
    Ok((o_lat, o_lon, o_s1, o_s2))
}

/// Vectorized WGS84 finite geodesic segment intersection `(lat, lon, s1, s2)` with Rayon parallelism.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4, threads=None, parallel=true, parallel_threshold=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_segment_intersect_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    lat3: &Bound<'py, PyAny>,
    lon3: &Bound<'py, PyAny>,
    lat4: &Bound<'py, PyAny>,
    lon4: &Bound<'py, PyAny>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayQuad<'py>> {
    let i1 = FloatInput::from_py(py, lat1)?;
    let i2 = FloatInput::from_py(py, lon1)?;
    let i3 = FloatInput::from_py(py, lat2)?;
    let i4 = FloatInput::from_py(py, lon2)?;
    let i5 = FloatInput::from_py(py, lat3)?;
    let i6 = FloatInput::from_py(py, lon3)?;
    let i7 = FloatInput::from_py(py, lat4)?;
    let i8 = FloatInput::from_py(py, lon4)?;
    let (out_shape, n) = broadcast_shape_many(&[
        i1.shape(),
        i2.shape(),
        i3.shape(),
        i4.shape(),
        i5.shape(),
        i6.shape(),
        i7.shape(),
        i8.shape(),
    ])?;

    let o_lat = alloc_f64_dyn(py, &out_shape);
    let o_lon = alloc_f64_dyn(py, &out_shape);
    let o_s1 = alloc_f64_dyn(py, &out_shape);
    let o_s2 = alloc_f64_dyn(py, &out_shape);
    if n == 0 {
        return Ok((o_lat, o_lon, o_s1, o_s2));
    }

    let c1 = i1.materialize_f64(&out_shape, n, &[]);
    let c2 = i2.materialize_f64(&out_shape, n, &[]);
    let c3 = i3.materialize_f64(&out_shape, n, &[]);
    let c4 = i4.materialize_f64(&out_shape, n, &[]);
    let c5 = i5.materialize_f64(&out_shape, n, &[]);
    let c6 = i6.materialize_f64(&out_shape, n, &[]);
    let c7 = i7.materialize_f64(&out_shape, n, &[]);
    let c8 = i8.materialize_f64(&out_shape, n, &[]);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    let s_lat = unsafe { out_as_slice_mut(&o_lat, n) };
    let s_lon = unsafe { out_as_slice_mut(&o_lon, n) };
    let s_s1 = unsafe { out_as_slice_mut(&o_s1, n) };
    let s_s2 = unsafe { out_as_slice_mut(&o_s2, n) };
    let (r1, r2, r3, r4, r5, r6, r7, r8) = (
        c1.as_slice(),
        c2.as_slice(),
        c3.as_slice(),
        c4.as_slice(),
        c5.as_slice(),
        c6.as_slice(),
        c7.as_slice(),
        c8.as_slice(),
    );
    maybe_detach(
        py,
        n.saturating_mul(8),
        opts.parallel,
        opts.parallel_threshold,
        || {
            core_geod_seg_intersect_batch(
                r1, r2, r3, r4, r5, r6, r7, r8, s_lat, s_lon, s_s1, s_s2, opts,
            );
        },
    );
    Ok((o_lat, o_lon, o_s1, o_s2))
}

// ---------------------------------------------------------------------------
// Batch Geodesic & Rhumb Cross-Track / Along-Track (Hoisted + General + out=)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn run_cross_track_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    lat3: &Bound<'py, PyAny>,
    lon3: &Bound<'py, PyAny>,
    clamp: bool,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
    is_rhumb: bool,
) -> PyResult<F64ArrayPair<'py>> {
    let i1 = FloatInput::from_py(py, lat1)?;
    let i2 = FloatInput::from_py(py, lon1)?;
    let i3 = FloatInput::from_py(py, lat2)?;
    let i4 = FloatInput::from_py(py, lon2)?;
    let i5 = FloatInput::from_py(py, lat3)?;
    let i6 = FloatInput::from_py(py, lon3)?;
    let (out_shape, n) = broadcast_shape_many(&[
        i1.shape(),
        i2.shape(),
        i3.shape(),
        i4.shape(),
        i5.shape(),
        i6.shape(),
    ])?;

    let (o_xtd, o_atd, user_out) = match out {
        Some(o) => {
            let (u0, u1) = validate_out2_geod(py, o, &out_shape)?;
            (u0, u1, true)
        }
        None => (
            alloc_f64_dyn(py, &out_shape),
            alloc_f64_dyn(py, &out_shape),
            false,
        ),
    };
    if n == 0 {
        return Ok((o_xtd, o_atd));
    }

    let out_bounds = if user_out {
        vec![typed_byte_bounds(&o_xtd), typed_byte_bounds(&o_atd)]
    } else {
        Vec::new()
    };
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    // Hoisted single-line fast path: constant (lat1, lon1, lat2, lon2) vs N query points
    if i1.is_constant() && i2.is_constant() && i3.is_constant() && i4.is_constant() {
        let s_la1 = i1.first_f64();
        let s_lo1 = i2.first_f64();
        let s_la2 = i3.first_f64();
        let s_lo2 = i4.first_f64();
        let c5 = i5.materialize_f64(&out_shape, n, &out_bounds);
        let c6 = i6.materialize_f64(&out_shape, n, &out_bounds);
        {
            let mut ob_x = unsafe { OutBuf::from_dyn(&o_xtd, n) };
            let mut ob_a = unsafe { OutBuf::from_dyn(&o_atd, n) };
            let sx = ob_x.as_mut_slice();
            let sa = ob_a.as_mut_slice();
            let (r5, r6) = (c5.as_slice(), c6.as_slice());
            maybe_detach(
                py,
                n.saturating_mul(8),
                opts.parallel,
                opts.parallel_threshold,
                || {
                    if is_rhumb {
                        core_rhumb_xtd_hoisted(
                            s_la1, s_lo1, s_la2, s_lo2, r5, r6, clamp, sx, sa, opts,
                        );
                    } else {
                        core_geod_xtd_hoisted(
                            s_la1, s_lo1, s_la2, s_lo2, r5, r6, clamp, sx, sa, opts,
                        );
                    }
                },
            );
        }
        return Ok((o_xtd, o_atd));
    }

    let c1 = i1.materialize_f64(&out_shape, n, &out_bounds);
    let c2 = i2.materialize_f64(&out_shape, n, &out_bounds);
    let c3 = i3.materialize_f64(&out_shape, n, &out_bounds);
    let c4 = i4.materialize_f64(&out_shape, n, &out_bounds);
    let c5 = i5.materialize_f64(&out_shape, n, &out_bounds);
    let c6 = i6.materialize_f64(&out_shape, n, &out_bounds);
    {
        let mut ob_x = unsafe { OutBuf::from_dyn(&o_xtd, n) };
        let mut ob_a = unsafe { OutBuf::from_dyn(&o_atd, n) };
        let sx = ob_x.as_mut_slice();
        let sa = ob_a.as_mut_slice();
        let (r1, r2, r3, r4, r5, r6) = (
            c1.as_slice(),
            c2.as_slice(),
            c3.as_slice(),
            c4.as_slice(),
            c5.as_slice(),
            c6.as_slice(),
        );
        maybe_detach(
            py,
            n.saturating_mul(8),
            opts.parallel,
            opts.parallel_threshold,
            || {
                if is_rhumb {
                    core_rhumb_xtd_batch(r1, r2, r3, r4, r5, r6, clamp, sx, sa, opts);
                } else {
                    core_geod_xtd_batch(r1, r2, r3, r4, r5, r6, clamp, sx, sa, opts);
                }
            },
        );
    }
    Ok((o_xtd, o_atd))
}

/// Vectorized WGS84 geodesic cross-track & along-track distance `(xtd, atd)`.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, lat3, lon3, clamp=false, out=None, threads=None, parallel=true, parallel_threshold=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_cross_track_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    lat3: &Bound<'py, PyAny>,
    lon3: &Bound<'py, PyAny>,
    clamp: bool,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayPair<'py>> {
    run_cross_track_batch(
        py,
        lat1,
        lon1,
        lat2,
        lon2,
        lat3,
        lon3,
        clamp,
        out,
        threads,
        parallel,
        parallel_threshold,
        false,
    )
}

/// Vectorized WGS84 rhumb cross-track & along-track distance `(xtd, atd)`.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, lat3, lon3, clamp=false, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_cross_track_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    lat3: &Bound<'py, PyAny>,
    lon3: &Bound<'py, PyAny>,
    clamp: bool,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayPair<'py>> {
    run_cross_track_batch(
        py,
        lat1,
        lon1,
        lat2,
        lon2,
        lat3,
        lon3,
        clamp,
        out,
        threads,
        parallel,
        parallel_threshold,
        true,
    )
}

// ---------------------------------------------------------------------------
// Full Native Nearest-Leg-on-Polyline Solvers (Geodesic & Rhumb)
// ---------------------------------------------------------------------------

fn run_nearest_on_path_scalar(
    py: Python<'_>,
    lats: &Bound<'_, PyAny>,
    lons: &Bound<'_, PyAny>,
    lat3: f64,
    lon3: f64,
    is_rhumb: bool,
) -> PyResult<(isize, f64, f64)> {
    let la_inp = FloatInput::from_py(py, lats)?;
    let lo_inp = FloatInput::from_py(py, lons)?;
    if la_inp.ndim() != 1 || lo_inp.ndim() != 1 || la_inp.shape() != lo_inp.shape() {
        return Err(PyValueError::new_err(format!(
            "lats and lons must be 1-D arrays of equal length, got {} and {}.",
            format_shape(la_inp.shape()),
            format_shape(lo_inp.shape()),
        )));
    }
    let m = la_inp.shape()[0];
    if m < 2 {
        return Err(PyValueError::new_err(format!(
            "Polyline must contain at least 2 vertices, got {m}."
        )));
    }
    let la = la_inp.materialize_f64(&[m], m, &[]);
    let lo = lo_inp.materialize_f64(&[m], m, &[]);
    let (rla, rlo) = (la.as_slice(), lo.as_slice());
    let res = maybe_detach(py, m, false, usize::MAX, || {
        if is_rhumb {
            core_rhumb_nearest_scalar(rla, rlo, lat3, lon3)
        } else {
            core_geod_nearest_scalar(rla, rlo, lat3, lon3)
        }
    });
    Ok(res)
}

#[allow(clippy::too_many_arguments)]
fn run_nearest_on_path_batch<'py>(
    py: Python<'py>,
    lats: &Bound<'py, PyAny>,
    lons: &Bound<'py, PyAny>,
    q_lats: &Bound<'py, PyAny>,
    q_lons: &Bound<'py, PyAny>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
    is_rhumb: bool,
) -> PyResult<NearestPathTriple<'py>> {
    let la_inp = FloatInput::from_py(py, lats)?;
    let lo_inp = FloatInput::from_py(py, lons)?;
    if la_inp.ndim() != 1 || lo_inp.ndim() != 1 || la_inp.shape() != lo_inp.shape() {
        return Err(PyValueError::new_err(format!(
            "lats and lons must be 1-D arrays of equal length, got {} and {}.",
            format_shape(la_inp.shape()),
            format_shape(lo_inp.shape()),
        )));
    }
    let m = la_inp.shape()[0];
    if m < 2 {
        return Err(PyValueError::new_err(format!(
            "Polyline must contain at least 2 vertices, got {m}."
        )));
    }
    let qla_inp = FloatInput::from_py(py, q_lats)?;
    let qlo_inp = FloatInput::from_py(py, q_lons)?;
    if qla_inp.ndim() != 1 || qlo_inp.ndim() != 1 || qla_inp.shape() != qlo_inp.shape() {
        return Err(PyValueError::new_err(format!(
            "q_lats and q_lons must be 1-D arrays of equal length, got {} and {}.",
            format_shape(qla_inp.shape()),
            format_shape(qlo_inp.shape()),
        )));
    }
    let q_n = qla_inp.shape()[0];
    let o_idx = alloc_isize_1d(py, q_n);
    let o_xtd = alloc_f64_1d(py, q_n);
    let o_atd = alloc_f64_1d(py, q_n);
    if q_n == 0 {
        return Ok((o_idx, o_xtd, o_atd));
    }

    let la = la_inp.materialize_f64(&[m], m, &[]);
    let lo = lo_inp.materialize_f64(&[m], m, &[]);
    let qla = qla_inp.materialize_f64(&[q_n], q_n, &[]);
    let qlo = qlo_inp.materialize_f64(&[q_n], q_n, &[]);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    let s_idx = unsafe { out_isize_1d_as_slice_mut(&o_idx, q_n) };
    let s_xtd = unsafe { out_1d_as_slice_mut(&o_xtd, q_n) };
    let s_atd = unsafe { out_1d_as_slice_mut(&o_atd, q_n) };
    let (rla, rlo, rqla, rqlo) = (la.as_slice(), lo.as_slice(), qla.as_slice(), qlo.as_slice());
    maybe_detach(
        py,
        q_n.saturating_mul(m),
        opts.parallel,
        opts.parallel_threshold,
        || {
            if is_rhumb {
                core_rhumb_nearest_batch(rla, rlo, rqla, rqlo, s_idx, s_xtd, s_atd, opts);
            } else {
                core_geod_nearest_batch(rla, rlo, rqla, rqlo, s_idx, s_xtd, s_atd, opts);
            }
        },
    );
    Ok((o_idx, o_xtd, o_atd))
}

/// Scalar nearest finite WGS84 geodesic leg on a polyline `(leg_idx, xtd, atd)`.
#[pyfunction]
pub fn geodesic_nearest_on_path_scalar(
    py: Python<'_>,
    lats: &Bound<'_, PyAny>,
    lons: &Bound<'_, PyAny>,
    lat3: f64,
    lon3: f64,
) -> PyResult<(isize, f64, f64)> {
    run_nearest_on_path_scalar(py, lats, lons, lat3, lon3, false)
}

/// Batch nearest finite WGS84 geodesic leg on a polyline `(leg_idx, xtd, atd)`.
#[pyfunction]
#[pyo3(signature = (lats, lons, q_lats, q_lons, parallel=true, parallel_threshold=1024, threads=None))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_nearest_on_path<'py>(
    py: Python<'py>,
    lats: &Bound<'py, PyAny>,
    lons: &Bound<'py, PyAny>,
    q_lats: &Bound<'py, PyAny>,
    q_lons: &Bound<'py, PyAny>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<NearestPathTriple<'py>> {
    run_nearest_on_path_batch(
        py,
        lats,
        lons,
        q_lats,
        q_lons,
        parallel,
        parallel_threshold,
        threads,
        false,
    )
}

/// Scalar full native nearest WGS84 rhumb leg on a polyline `(leg_idx, xtd, atd)`.
#[pyfunction]
pub fn rhumb_nearest_on_path_full_scalar(
    py: Python<'_>,
    lats: &Bound<'_, PyAny>,
    lons: &Bound<'_, PyAny>,
    lat3: f64,
    lon3: f64,
) -> PyResult<(isize, f64, f64)> {
    run_nearest_on_path_scalar(py, lats, lons, lat3, lon3, true)
}

/// Batch full native nearest WGS84 rhumb leg on a polyline `(leg_idx, xtd, atd)`.
#[pyfunction]
#[pyo3(signature = (lats, lons, q_lats, q_lons, parallel=true, parallel_threshold=2048, threads=None))]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_nearest_on_path_full<'py>(
    py: Python<'py>,
    lats: &Bound<'py, PyAny>,
    lons: &Bound<'py, PyAny>,
    q_lats: &Bound<'py, PyAny>,
    q_lons: &Bound<'py, PyAny>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<NearestPathTriple<'py>> {
    run_nearest_on_path_batch(
        py,
        lats,
        lons,
        q_lats,
        q_lons,
        parallel,
        parallel_threshold,
        threads,
        true,
    )
}

// ---------------------------------------------------------------------------
// WGS84 Geodesic–Rhumb (Orthodrome–Loxodrome) Intersection Solvers
// ---------------------------------------------------------------------------

/// Direct WGS84 scalar unbounded geodesic–rhumb line intersection `(lat, lon, s_geod, s_rhumb)`.
#[pyfunction]
#[inline]
pub fn geodesic_rhumb_intersect_scalar(
    lat_g: f64,
    lon_g: f64,
    azi_g: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
) -> (f64, f64, f64, f64) {
    core_geod_rhumb_intersect_scalar(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r)
}

/// Direct WGS84 scalar finite geodesic–rhumb segment intersection (first hit, smallest `s_geod`).
#[pyfunction]
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_segment_intersect_scalar(
    lat_g1: f64,
    lon_g1: f64,
    lat_g2: f64,
    lon_g2: f64,
    lat_r1: f64,
    lon_r1: f64,
    lat_r2: f64,
    lon_r2: f64,
) -> (f64, f64, f64, f64) {
    core_geod_rhumb_seg_intersect_scalar(
        lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2,
    )
}

/// Direct WGS84 scalar multi-root finite geodesic–rhumb segment intersections.
///
/// Returns `(lats, lons, s_geod, s_rhumb)` 1-D `float64` NumPy arrays of length `0..=N`
/// sorted by ascending `s_geod`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_segment_intersections_scalar<'py>(
    py: Python<'py>,
    lat_g1: f64,
    lon_g1: f64,
    lat_g2: f64,
    lon_g2: f64,
    lat_r1: f64,
    lon_r1: f64,
    lat_r2: f64,
    lon_r2: f64,
) -> F64Array1Quad<'py> {
    let hits = core_geod_rhumb_seg_intersections_scalar(
        lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2,
    );
    let slice = hits.as_slice();
    let k = slice.len();
    let o_lat = alloc_f64_1d(py, k);
    let o_lon = alloc_f64_1d(py, k);
    let o_sg = alloc_f64_1d(py, k);
    let o_sr = alloc_f64_1d(py, k);
    if k > 0 {
        let s_lat = unsafe { out_1d_as_slice_mut(&o_lat, k) };
        let s_lon = unsafe { out_1d_as_slice_mut(&o_lon, k) };
        let s_sg = unsafe { out_1d_as_slice_mut(&o_sg, k) };
        let s_sr = unsafe { out_1d_as_slice_mut(&o_sr, k) };
        for (i, h) in slice.iter().enumerate() {
            s_lat[i] = h.lat;
            s_lon[i] = h.lon;
            s_sg[i] = h.s_geod;
            s_sr[i] = h.s_rhumb;
        }
    }
    (o_lat, o_lon, o_sg, o_sr)
}

/// Vectorized WGS84 unbounded geodesic–rhumb line intersection `(lat, lon, s_geod, s_rhumb)`.
#[pyfunction]
#[pyo3(signature = (lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, threads=None, parallel=true, parallel_threshold=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_intersect_batch<'py>(
    py: Python<'py>,
    lat_g: &Bound<'py, PyAny>,
    lon_g: &Bound<'py, PyAny>,
    azi_g: &Bound<'py, PyAny>,
    lat_r: &Bound<'py, PyAny>,
    lon_r: &Bound<'py, PyAny>,
    azi_r: &Bound<'py, PyAny>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayQuad<'py>> {
    let i1 = FloatInput::from_py(py, lat_g)?;
    let i2 = FloatInput::from_py(py, lon_g)?;
    let i3 = FloatInput::from_py(py, azi_g)?;
    let i4 = FloatInput::from_py(py, lat_r)?;
    let i5 = FloatInput::from_py(py, lon_r)?;
    let i6 = FloatInput::from_py(py, azi_r)?;
    let (out_shape, n) = broadcast_shape_many(&[
        i1.shape(),
        i2.shape(),
        i3.shape(),
        i4.shape(),
        i5.shape(),
        i6.shape(),
    ])?;

    let o_lat = alloc_f64_dyn(py, &out_shape);
    let o_lon = alloc_f64_dyn(py, &out_shape);
    let o_sg = alloc_f64_dyn(py, &out_shape);
    let o_sr = alloc_f64_dyn(py, &out_shape);
    if n == 0 {
        return Ok((o_lat, o_lon, o_sg, o_sr));
    }

    let c1 = i1.materialize_f64(&out_shape, n, &[]);
    let c2 = i2.materialize_f64(&out_shape, n, &[]);
    let c3 = i3.materialize_f64(&out_shape, n, &[]);
    let c4 = i4.materialize_f64(&out_shape, n, &[]);
    let c5 = i5.materialize_f64(&out_shape, n, &[]);
    let c6 = i6.materialize_f64(&out_shape, n, &[]);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    let s_lat = unsafe { out_as_slice_mut(&o_lat, n) };
    let s_lon = unsafe { out_as_slice_mut(&o_lon, n) };
    let s_sg = unsafe { out_as_slice_mut(&o_sg, n) };
    let s_sr = unsafe { out_as_slice_mut(&o_sr, n) };
    let (r1, r2, r3, r4, r5, r6) = (
        c1.as_slice(),
        c2.as_slice(),
        c3.as_slice(),
        c4.as_slice(),
        c5.as_slice(),
        c6.as_slice(),
    );
    maybe_detach(
        py,
        n.saturating_mul(8),
        opts.parallel,
        opts.parallel_threshold,
        || {
            core_geod_rhumb_intersect_batch(r1, r2, r3, r4, r5, r6, s_lat, s_lon, s_sg, s_sr, opts);
        },
    );
    Ok((o_lat, o_lon, o_sg, o_sr))
}

/// Vectorized WGS84 finite geodesic–rhumb segment intersection `(lat, lon, s_geod, s_rhumb)` (first hit).
#[pyfunction]
#[pyo3(signature = (lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2, threads=None, parallel=true, parallel_threshold=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_segment_intersect_batch<'py>(
    py: Python<'py>,
    lat_g1: &Bound<'py, PyAny>,
    lon_g1: &Bound<'py, PyAny>,
    lat_g2: &Bound<'py, PyAny>,
    lon_g2: &Bound<'py, PyAny>,
    lat_r1: &Bound<'py, PyAny>,
    lon_r1: &Bound<'py, PyAny>,
    lat_r2: &Bound<'py, PyAny>,
    lon_r2: &Bound<'py, PyAny>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayQuad<'py>> {
    let i1 = FloatInput::from_py(py, lat_g1)?;
    let i2 = FloatInput::from_py(py, lon_g1)?;
    let i3 = FloatInput::from_py(py, lat_g2)?;
    let i4 = FloatInput::from_py(py, lon_g2)?;
    let i5 = FloatInput::from_py(py, lat_r1)?;
    let i6 = FloatInput::from_py(py, lon_r1)?;
    let i7 = FloatInput::from_py(py, lat_r2)?;
    let i8 = FloatInput::from_py(py, lon_r2)?;
    let (out_shape, n) = broadcast_shape_many(&[
        i1.shape(),
        i2.shape(),
        i3.shape(),
        i4.shape(),
        i5.shape(),
        i6.shape(),
        i7.shape(),
        i8.shape(),
    ])?;

    let o_lat = alloc_f64_dyn(py, &out_shape);
    let o_lon = alloc_f64_dyn(py, &out_shape);
    let o_sg = alloc_f64_dyn(py, &out_shape);
    let o_sr = alloc_f64_dyn(py, &out_shape);
    if n == 0 {
        return Ok((o_lat, o_lon, o_sg, o_sr));
    }

    let c1 = i1.materialize_f64(&out_shape, n, &[]);
    let c2 = i2.materialize_f64(&out_shape, n, &[]);
    let c3 = i3.materialize_f64(&out_shape, n, &[]);
    let c4 = i4.materialize_f64(&out_shape, n, &[]);
    let c5 = i5.materialize_f64(&out_shape, n, &[]);
    let c6 = i6.materialize_f64(&out_shape, n, &[]);
    let c7 = i7.materialize_f64(&out_shape, n, &[]);
    let c8 = i8.materialize_f64(&out_shape, n, &[]);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    let s_lat = unsafe { out_as_slice_mut(&o_lat, n) };
    let s_lon = unsafe { out_as_slice_mut(&o_lon, n) };
    let s_sg = unsafe { out_as_slice_mut(&o_sg, n) };
    let s_sr = unsafe { out_as_slice_mut(&o_sr, n) };
    let (r1, r2, r3, r4, r5, r6, r7, r8) = (
        c1.as_slice(),
        c2.as_slice(),
        c3.as_slice(),
        c4.as_slice(),
        c5.as_slice(),
        c6.as_slice(),
        c7.as_slice(),
        c8.as_slice(),
    );
    maybe_detach(
        py,
        n.saturating_mul(8),
        opts.parallel,
        opts.parallel_threshold,
        || {
            core_geod_rhumb_seg_intersect_batch(
                r1, r2, r3, r4, r5, r6, r7, r8, s_lat, s_lon, s_sg, s_sr, opts,
            );
        },
    );
    Ok((o_lat, o_lon, o_sg, o_sr))
}

/// Direct WGS84 scalar next forward geodesic–rhumb line intersection (`s_geod >= s_geod_min`).
#[pyfunction]
#[pyo3(signature = (lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_min=0.0))]
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_intersect_next_scalar(
    lat_g: f64,
    lon_g: f64,
    azi_g: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    s_geod_min: f64,
) -> (f64, f64, f64, f64) {
    core_geod_rhumb_intersect_next_scalar(lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_min)
}

/// Vectorized WGS84 next forward geodesic–rhumb line intersection (`s_geod >= s_geod_min`).
#[pyfunction]
#[pyo3(signature = (lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_min, threads=None, parallel=true, parallel_threshold=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_intersect_next_batch<'py>(
    py: Python<'py>,
    lat_g: &Bound<'py, PyAny>,
    lon_g: &Bound<'py, PyAny>,
    azi_g: &Bound<'py, PyAny>,
    lat_r: &Bound<'py, PyAny>,
    lon_r: &Bound<'py, PyAny>,
    azi_r: &Bound<'py, PyAny>,
    s_geod_min: &Bound<'py, PyAny>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayQuad<'py>> {
    let i1 = FloatInput::from_py(py, lat_g)?;
    let i2 = FloatInput::from_py(py, lon_g)?;
    let i3 = FloatInput::from_py(py, azi_g)?;
    let i4 = FloatInput::from_py(py, lat_r)?;
    let i5 = FloatInput::from_py(py, lon_r)?;
    let i6 = FloatInput::from_py(py, azi_r)?;
    let i7 = FloatInput::from_py(py, s_geod_min)?;
    let (out_shape, n) = broadcast_shape_many(&[
        i1.shape(),
        i2.shape(),
        i3.shape(),
        i4.shape(),
        i5.shape(),
        i6.shape(),
        i7.shape(),
    ])?;

    let o_lat = alloc_f64_dyn(py, &out_shape);
    let o_lon = alloc_f64_dyn(py, &out_shape);
    let o_sg = alloc_f64_dyn(py, &out_shape);
    let o_sr = alloc_f64_dyn(py, &out_shape);
    if n == 0 {
        return Ok((o_lat, o_lon, o_sg, o_sr));
    }

    let c1 = i1.materialize_f64(&out_shape, n, &[]);
    let c2 = i2.materialize_f64(&out_shape, n, &[]);
    let c3 = i3.materialize_f64(&out_shape, n, &[]);
    let c4 = i4.materialize_f64(&out_shape, n, &[]);
    let c5 = i5.materialize_f64(&out_shape, n, &[]);
    let c6 = i6.materialize_f64(&out_shape, n, &[]);
    let c7 = i7.materialize_f64(&out_shape, n, &[]);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    let s_lat = unsafe { out_as_slice_mut(&o_lat, n) };
    let s_lon = unsafe { out_as_slice_mut(&o_lon, n) };
    let s_sg = unsafe { out_as_slice_mut(&o_sg, n) };
    let s_sr = unsafe { out_as_slice_mut(&o_sr, n) };
    let (r1, r2, r3, r4, r5, r6, r7) = (
        c1.as_slice(),
        c2.as_slice(),
        c3.as_slice(),
        c4.as_slice(),
        c5.as_slice(),
        c6.as_slice(),
        c7.as_slice(),
    );
    maybe_detach(
        py,
        n.saturating_mul(8),
        opts.parallel,
        opts.parallel_threshold,
        || {
            core_geod_rhumb_intersect_next_batch(
                r1, r2, r3, r4, r5, r6, r7, s_lat, s_lon, s_sg, s_sr, opts,
            );
        },
    );
    Ok((o_lat, o_lon, o_sg, o_sr))
}

/// Direct WGS84 scalar range enumeration of geodesic–rhumb intersections within
/// `s_geod in [s_geod_min, s_geod_max]` (and optional `|s_rhumb| <= s_rhumb_max`).
#[pyfunction]
#[pyo3(signature = (lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_max, s_geod_min=0.0, s_rhumb_max=None, max_hits=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_intersections_within_scalar<'py>(
    py: Python<'py>,
    lat_g: f64,
    lon_g: f64,
    azi_g: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    s_geod_max: f64,
    s_geod_min: f64,
    s_rhumb_max: Option<f64>,
    max_hits: usize,
) -> F64Array1Quad<'py> {
    let hits = py.detach(|| {
        core_geod_rhumb_intersections_within_scalar(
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
    });
    pack_hits_1d(py, &hits)
}

/// All crossings of two WGS84 geodesics with lengths in `[s1_min, s1_max]` and `[s2_min, s2_max]`, and with
/// `|s1| + |s2|` up to `sum_max`, ordered by the length on the first geodesic.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, azi1, lat2, lon2, azi2, s1_max, s2_max, s1_min=0.0, s2_min=0.0, sum_max=None, max_hits=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_intersections_within_scalar<'py>(
    py: Python<'py>,
    lat1: f64,
    lon1: f64,
    azi1: f64,
    lat2: f64,
    lon2: f64,
    azi2: f64,
    s1_max: f64,
    s2_max: f64,
    s1_min: f64,
    s2_min: f64,
    sum_max: Option<f64>,
    max_hits: usize,
) -> F64Array1Quad<'py> {
    let hits = py.detach(|| {
        core_geod_intersections_within_scalar(
            lat1,
            lon1,
            azi1,
            lat2,
            lon2,
            azi2,
            [s1_min, s1_max],
            [s2_min, s2_max],
            sum_max.unwrap_or(f64::INFINITY),
            max_hits,
        )
    });
    let columns = [
        alloc_f64_1d(py, hits.len()),
        alloc_f64_1d(py, hits.len()),
        alloc_f64_1d(py, hits.len()),
        alloc_f64_1d(py, hits.len()),
    ];
    for (i, column) in columns.iter().enumerate() {
        let out = unsafe { out_1d_as_slice_mut(column, hits.len()) };
        for (x, hit) in out.iter_mut().zip(&hits) {
            *x = [hit.lat, hit.lon, hit.s1, hit.s2][i];
        }
    }
    let [lats, lons, s1, s2] = columns;
    (lats, lons, s1, s2)
}

#[inline]
fn pack_hits_1d<'py>(
    py: Python<'py>,
    hits: &[dromic_core::geometry::GeodRhumbHit],
) -> F64Array1Quad<'py> {
    let k = hits.len();
    let o_lat = alloc_f64_1d(py, k);
    let o_lon = alloc_f64_1d(py, k);
    let o_sg = alloc_f64_1d(py, k);
    let o_sr = alloc_f64_1d(py, k);
    if k > 0 {
        let s_lat = unsafe { out_1d_as_slice_mut(&o_lat, k) };
        let s_lon = unsafe { out_1d_as_slice_mut(&o_lon, k) };
        let s_sg = unsafe { out_1d_as_slice_mut(&o_sg, k) };
        let s_sr = unsafe { out_1d_as_slice_mut(&o_sr, k) };
        for (i, h) in hits.iter().enumerate() {
            s_lat[i] = h.lat;
            s_lon[i] = h.lon;
            s_sg[i] = h.s_geod;
            s_sr[i] = h.s_rhumb;
        }
    }
    (o_lat, o_lon, o_sg, o_sr)
}

// ---------------------------------------------------------------------------
// Custom-Ellipsoid Geodesic–Rhumb (Orthodrome–Loxodrome) Intersection Solvers
// ---------------------------------------------------------------------------

/// Direct custom-ellipsoid scalar unbounded geodesic–rhumb intersection `(lat, lon, s_geod, s_rhumb)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_intersect_ellipsoid_scalar(
    lat_g: f64,
    lon_g: f64,
    azi_g: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    ell_buf: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64, f64)> {
    let ell = extract_ellipsoid(ell_buf)?;
    Ok(core_geod_rhumb_intersect_ell_scalar(
        lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, &ell,
    ))
}

/// Vectorized custom-ellipsoid unbounded geodesic–rhumb intersection `(lat, lon, s_geod, s_rhumb)`.
#[pyfunction]
#[pyo3(signature = (lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, ell_buf, threads=None, parallel=true, parallel_threshold=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_intersect_ellipsoid_batch<'py>(
    py: Python<'py>,
    lat_g: &Bound<'py, PyAny>,
    lon_g: &Bound<'py, PyAny>,
    azi_g: &Bound<'py, PyAny>,
    lat_r: &Bound<'py, PyAny>,
    lon_r: &Bound<'py, PyAny>,
    azi_r: &Bound<'py, PyAny>,
    ell_buf: &Bound<'py, PyAny>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayQuad<'py>> {
    let ell = extract_ellipsoid(ell_buf)?;
    let i1 = FloatInput::from_py(py, lat_g)?;
    let i2 = FloatInput::from_py(py, lon_g)?;
    let i3 = FloatInput::from_py(py, azi_g)?;
    let i4 = FloatInput::from_py(py, lat_r)?;
    let i5 = FloatInput::from_py(py, lon_r)?;
    let i6 = FloatInput::from_py(py, azi_r)?;
    let (out_shape, n) = broadcast_shape_many(&[
        i1.shape(),
        i2.shape(),
        i3.shape(),
        i4.shape(),
        i5.shape(),
        i6.shape(),
    ])?;

    let o_lat = alloc_f64_dyn(py, &out_shape);
    let o_lon = alloc_f64_dyn(py, &out_shape);
    let o_sg = alloc_f64_dyn(py, &out_shape);
    let o_sr = alloc_f64_dyn(py, &out_shape);
    if n == 0 {
        return Ok((o_lat, o_lon, o_sg, o_sr));
    }

    let c1 = i1.materialize_f64(&out_shape, n, &[]);
    let c2 = i2.materialize_f64(&out_shape, n, &[]);
    let c3 = i3.materialize_f64(&out_shape, n, &[]);
    let c4 = i4.materialize_f64(&out_shape, n, &[]);
    let c5 = i5.materialize_f64(&out_shape, n, &[]);
    let c6 = i6.materialize_f64(&out_shape, n, &[]);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    let s_lat = unsafe { out_as_slice_mut(&o_lat, n) };
    let s_lon = unsafe { out_as_slice_mut(&o_lon, n) };
    let s_sg = unsafe { out_as_slice_mut(&o_sg, n) };
    let s_sr = unsafe { out_as_slice_mut(&o_sr, n) };
    let (r1, r2, r3, r4, r5, r6) = (
        c1.as_slice(),
        c2.as_slice(),
        c3.as_slice(),
        c4.as_slice(),
        c5.as_slice(),
        c6.as_slice(),
    );
    maybe_detach(
        py,
        n.saturating_mul(8),
        opts.parallel,
        opts.parallel_threshold,
        || {
            core_geod_rhumb_intersect_ell_batch(
                r1, r2, r3, r4, r5, r6, &ell, s_lat, s_lon, s_sg, s_sr, opts,
            );
        },
    );
    Ok((o_lat, o_lon, o_sg, o_sr))
}

/// Direct custom-ellipsoid scalar next forward geodesic–rhumb intersection (`s_geod >= s_geod_min`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_intersect_next_ellipsoid_scalar(
    lat_g: f64,
    lon_g: f64,
    azi_g: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    s_geod_min: f64,
    ell_buf: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64, f64)> {
    let ell = extract_ellipsoid(ell_buf)?;
    Ok(core_geod_rhumb_intersect_next_ell_scalar(
        lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_min, &ell,
    ))
}

/// Vectorized custom-ellipsoid next forward geodesic–rhumb intersection (`s_geod >= s_geod_min`).
#[pyfunction]
#[pyo3(signature = (lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_min, ell_buf, threads=None, parallel=true, parallel_threshold=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_intersect_next_ellipsoid_batch<'py>(
    py: Python<'py>,
    lat_g: &Bound<'py, PyAny>,
    lon_g: &Bound<'py, PyAny>,
    azi_g: &Bound<'py, PyAny>,
    lat_r: &Bound<'py, PyAny>,
    lon_r: &Bound<'py, PyAny>,
    azi_r: &Bound<'py, PyAny>,
    s_geod_min: &Bound<'py, PyAny>,
    ell_buf: &Bound<'py, PyAny>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayQuad<'py>> {
    let ell = extract_ellipsoid(ell_buf)?;
    let i1 = FloatInput::from_py(py, lat_g)?;
    let i2 = FloatInput::from_py(py, lon_g)?;
    let i3 = FloatInput::from_py(py, azi_g)?;
    let i4 = FloatInput::from_py(py, lat_r)?;
    let i5 = FloatInput::from_py(py, lon_r)?;
    let i6 = FloatInput::from_py(py, azi_r)?;
    let i7 = FloatInput::from_py(py, s_geod_min)?;
    let (out_shape, n) = broadcast_shape_many(&[
        i1.shape(),
        i2.shape(),
        i3.shape(),
        i4.shape(),
        i5.shape(),
        i6.shape(),
        i7.shape(),
    ])?;

    let o_lat = alloc_f64_dyn(py, &out_shape);
    let o_lon = alloc_f64_dyn(py, &out_shape);
    let o_sg = alloc_f64_dyn(py, &out_shape);
    let o_sr = alloc_f64_dyn(py, &out_shape);
    if n == 0 {
        return Ok((o_lat, o_lon, o_sg, o_sr));
    }

    let c1 = i1.materialize_f64(&out_shape, n, &[]);
    let c2 = i2.materialize_f64(&out_shape, n, &[]);
    let c3 = i3.materialize_f64(&out_shape, n, &[]);
    let c4 = i4.materialize_f64(&out_shape, n, &[]);
    let c5 = i5.materialize_f64(&out_shape, n, &[]);
    let c6 = i6.materialize_f64(&out_shape, n, &[]);
    let c7 = i7.materialize_f64(&out_shape, n, &[]);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    let s_lat = unsafe { out_as_slice_mut(&o_lat, n) };
    let s_lon = unsafe { out_as_slice_mut(&o_lon, n) };
    let s_sg = unsafe { out_as_slice_mut(&o_sg, n) };
    let s_sr = unsafe { out_as_slice_mut(&o_sr, n) };
    let (r1, r2, r3, r4, r5, r6, r7) = (
        c1.as_slice(),
        c2.as_slice(),
        c3.as_slice(),
        c4.as_slice(),
        c5.as_slice(),
        c6.as_slice(),
        c7.as_slice(),
    );
    maybe_detach(
        py,
        n.saturating_mul(8),
        opts.parallel,
        opts.parallel_threshold,
        || {
            core_geod_rhumb_intersect_next_ell_batch(
                r1, r2, r3, r4, r5, r6, r7, &ell, s_lat, s_lon, s_sg, s_sr, opts,
            );
        },
    );
    Ok((o_lat, o_lon, o_sg, o_sr))
}

/// Direct custom-ellipsoid scalar range enumeration of geodesic–rhumb intersections within
/// `s_geod in [s_geod_min, s_geod_max]` (and optional `|s_rhumb| <= s_rhumb_max`).
#[pyfunction]
#[pyo3(signature = (lat_g, lon_g, azi_g, lat_r, lon_r, azi_r, s_geod_max, ell_buf, s_geod_min=0.0, s_rhumb_max=None, max_hits=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_intersections_within_ellipsoid_scalar<'py>(
    py: Python<'py>,
    lat_g: f64,
    lon_g: f64,
    azi_g: f64,
    lat_r: f64,
    lon_r: f64,
    azi_r: f64,
    s_geod_max: f64,
    ell_buf: &Bound<'py, PyAny>,
    s_geod_min: f64,
    s_rhumb_max: Option<f64>,
    max_hits: usize,
) -> PyResult<F64Array1Quad<'py>> {
    let ell = extract_ellipsoid(ell_buf)?;
    let hits = py.detach(|| {
        core_geod_rhumb_intersections_within_ell_scalar(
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
            &ell,
        )
    });
    Ok(pack_hits_1d(py, &hits))
}

/// Direct custom-ellipsoid scalar finite geodesic–rhumb segment intersection (first hit).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_segment_intersect_ellipsoid_scalar(
    lat_g1: f64,
    lon_g1: f64,
    lat_g2: f64,
    lon_g2: f64,
    lat_r1: f64,
    lon_r1: f64,
    lat_r2: f64,
    lon_r2: f64,
    ell_buf: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64, f64)> {
    let ell = extract_ellipsoid(ell_buf)?;
    Ok(core_geod_rhumb_seg_intersect_ell_scalar(
        lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2, &ell,
    ))
}

/// Vectorized custom-ellipsoid finite geodesic–rhumb segment intersection (first hit).
#[pyfunction]
#[pyo3(signature = (lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2, ell_buf, threads=None, parallel=true, parallel_threshold=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_segment_intersect_ellipsoid_batch<'py>(
    py: Python<'py>,
    lat_g1: &Bound<'py, PyAny>,
    lon_g1: &Bound<'py, PyAny>,
    lat_g2: &Bound<'py, PyAny>,
    lon_g2: &Bound<'py, PyAny>,
    lat_r1: &Bound<'py, PyAny>,
    lon_r1: &Bound<'py, PyAny>,
    lat_r2: &Bound<'py, PyAny>,
    lon_r2: &Bound<'py, PyAny>,
    ell_buf: &Bound<'py, PyAny>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayQuad<'py>> {
    let ell = extract_ellipsoid(ell_buf)?;
    let i1 = FloatInput::from_py(py, lat_g1)?;
    let i2 = FloatInput::from_py(py, lon_g1)?;
    let i3 = FloatInput::from_py(py, lat_g2)?;
    let i4 = FloatInput::from_py(py, lon_g2)?;
    let i5 = FloatInput::from_py(py, lat_r1)?;
    let i6 = FloatInput::from_py(py, lon_r1)?;
    let i7 = FloatInput::from_py(py, lat_r2)?;
    let i8 = FloatInput::from_py(py, lon_r2)?;
    let (out_shape, n) = broadcast_shape_many(&[
        i1.shape(),
        i2.shape(),
        i3.shape(),
        i4.shape(),
        i5.shape(),
        i6.shape(),
        i7.shape(),
        i8.shape(),
    ])?;

    let o_lat = alloc_f64_dyn(py, &out_shape);
    let o_lon = alloc_f64_dyn(py, &out_shape);
    let o_sg = alloc_f64_dyn(py, &out_shape);
    let o_sr = alloc_f64_dyn(py, &out_shape);
    if n == 0 {
        return Ok((o_lat, o_lon, o_sg, o_sr));
    }

    let c1 = i1.materialize_f64(&out_shape, n, &[]);
    let c2 = i2.materialize_f64(&out_shape, n, &[]);
    let c3 = i3.materialize_f64(&out_shape, n, &[]);
    let c4 = i4.materialize_f64(&out_shape, n, &[]);
    let c5 = i5.materialize_f64(&out_shape, n, &[]);
    let c6 = i6.materialize_f64(&out_shape, n, &[]);
    let c7 = i7.materialize_f64(&out_shape, n, &[]);
    let c8 = i8.materialize_f64(&out_shape, n, &[]);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    let s_lat = unsafe { out_as_slice_mut(&o_lat, n) };
    let s_lon = unsafe { out_as_slice_mut(&o_lon, n) };
    let s_sg = unsafe { out_as_slice_mut(&o_sg, n) };
    let s_sr = unsafe { out_as_slice_mut(&o_sr, n) };
    let (r1, r2, r3, r4, r5, r6, r7, r8) = (
        c1.as_slice(),
        c2.as_slice(),
        c3.as_slice(),
        c4.as_slice(),
        c5.as_slice(),
        c6.as_slice(),
        c7.as_slice(),
        c8.as_slice(),
    );
    maybe_detach(
        py,
        n.saturating_mul(8),
        opts.parallel,
        opts.parallel_threshold,
        || {
            core_geod_rhumb_seg_intersect_ell_batch(
                r1, r2, r3, r4, r5, r6, r7, r8, &ell, s_lat, s_lon, s_sg, s_sr, opts,
            );
        },
    );
    Ok((o_lat, o_lon, o_sg, o_sr))
}

/// Direct custom-ellipsoid scalar multi-root finite geodesic–rhumb segment intersections.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_rhumb_segment_intersections_ellipsoid_scalar<'py>(
    py: Python<'py>,
    lat_g1: f64,
    lon_g1: f64,
    lat_g2: f64,
    lon_g2: f64,
    lat_r1: f64,
    lon_r1: f64,
    lat_r2: f64,
    lon_r2: f64,
    ell_buf: &Bound<'py, PyAny>,
) -> PyResult<F64Array1Quad<'py>> {
    let ell = extract_ellipsoid(ell_buf)?;
    let hits = core_geod_rhumb_seg_intersections_ell_scalar(
        lat_g1, lon_g1, lat_g2, lon_g2, lat_r1, lon_r1, lat_r2, lon_r2, &ell,
    );
    Ok(pack_hits_1d(py, hits.as_slice()))
}

// ---------------------------------------------------------------------------
// WGS84 & Custom-Ellipsoid Rhumb–Rhumb (Loxodrome–Loxodrome) Intersection Solvers
// ---------------------------------------------------------------------------

#[inline]
fn pack_rhumb_hits_1d<'py>(
    py: Python<'py>,
    hits: &[dromic_core::geometry::RhumbHit],
) -> F64Array1Quad<'py> {
    let k = hits.len();
    let o_lat = alloc_f64_1d(py, k);
    let o_lon = alloc_f64_1d(py, k);
    let o_s1 = alloc_f64_1d(py, k);
    let o_s2 = alloc_f64_1d(py, k);
    if k > 0 {
        let s_lat = unsafe { out_1d_as_slice_mut(&o_lat, k) };
        let s_lon = unsafe { out_1d_as_slice_mut(&o_lon, k) };
        let s_s1 = unsafe { out_1d_as_slice_mut(&o_s1, k) };
        let s_s2 = unsafe { out_1d_as_slice_mut(&o_s2, k) };
        for (i, h) in hits.iter().enumerate() {
            s_lat[i] = h.lat;
            s_lon[i] = h.lon;
            s_s1[i] = h.s1;
            s_s2[i] = h.s2;
        }
    }
    (o_lat, o_lon, o_s1, o_s2)
}

/// Direct WGS84 scalar unbounded rhumb–rhumb line intersection `(lat, lon, s1, s2)`.
#[pyfunction]
#[inline]
pub fn rhumb_intersect_scalar(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    lat2: f64,
    lon2: f64,
    azi2: f64,
) -> (f64, f64, f64, f64) {
    core_rhumb_intersect_scalar(lat1, lon1, azi1, lat2, lon2, azi2)
}

/// Vectorized WGS84 unbounded rhumb–rhumb line intersection `(lat, lon, s1, s2)`.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, azi1, lat2, lon2, azi2, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_intersect_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    azi1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    azi2: &Bound<'py, PyAny>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayQuad<'py>> {
    let i1 = FloatInput::from_py(py, lat1)?;
    let i2 = FloatInput::from_py(py, lon1)?;
    let i3 = FloatInput::from_py(py, azi1)?;
    let i4 = FloatInput::from_py(py, lat2)?;
    let i5 = FloatInput::from_py(py, lon2)?;
    let i6 = FloatInput::from_py(py, azi2)?;
    let (out_shape, n) = broadcast_shape_many(&[
        i1.shape(),
        i2.shape(),
        i3.shape(),
        i4.shape(),
        i5.shape(),
        i6.shape(),
    ])?;

    let o_lat = alloc_f64_dyn(py, &out_shape);
    let o_lon = alloc_f64_dyn(py, &out_shape);
    let o_s1 = alloc_f64_dyn(py, &out_shape);
    let o_s2 = alloc_f64_dyn(py, &out_shape);
    if n == 0 {
        return Ok((o_lat, o_lon, o_s1, o_s2));
    }

    let c1 = i1.materialize_f64(&out_shape, n, &[]);
    let c2 = i2.materialize_f64(&out_shape, n, &[]);
    let c3 = i3.materialize_f64(&out_shape, n, &[]);
    let c4 = i4.materialize_f64(&out_shape, n, &[]);
    let c5 = i5.materialize_f64(&out_shape, n, &[]);
    let c6 = i6.materialize_f64(&out_shape, n, &[]);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    let s_lat = unsafe { out_as_slice_mut(&o_lat, n) };
    let s_lon = unsafe { out_as_slice_mut(&o_lon, n) };
    let s_s1 = unsafe { out_as_slice_mut(&o_s1, n) };
    let s_s2 = unsafe { out_as_slice_mut(&o_s2, n) };
    let (r1, r2, r3, r4, r5, r6) = (
        c1.as_slice(),
        c2.as_slice(),
        c3.as_slice(),
        c4.as_slice(),
        c5.as_slice(),
        c6.as_slice(),
    );
    maybe_detach(
        py,
        n.saturating_mul(8),
        opts.parallel,
        opts.parallel_threshold,
        || {
            core_rhumb_intersect_batch(r1, r2, r3, r4, r5, r6, s_lat, s_lon, s_s1, s_s2, opts);
        },
    );
    Ok((o_lat, o_lon, o_s1, o_s2))
}

/// Direct custom-ellipsoid scalar unbounded rhumb–rhumb line intersection `(lat, lon, s1, s2)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_intersect_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    lat2: f64,
    lon2: f64,
    azi2: f64,
    ell_buf: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64, f64)> {
    let ell = extract_ellipsoid(ell_buf)?;
    Ok(core_rhumb_intersect_ell_scalar(
        lat1, lon1, azi1, lat2, lon2, azi2, &ell,
    ))
}

/// Vectorized custom-ellipsoid unbounded rhumb–rhumb line intersection `(lat, lon, s1, s2)`.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, azi1, lat2, lon2, azi2, ell_buf, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_intersect_ellipsoid_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    azi1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    azi2: &Bound<'py, PyAny>,
    ell_buf: &Bound<'py, PyAny>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayQuad<'py>> {
    let ell = extract_ellipsoid(ell_buf)?;
    let i1 = FloatInput::from_py(py, lat1)?;
    let i2 = FloatInput::from_py(py, lon1)?;
    let i3 = FloatInput::from_py(py, azi1)?;
    let i4 = FloatInput::from_py(py, lat2)?;
    let i5 = FloatInput::from_py(py, lon2)?;
    let i6 = FloatInput::from_py(py, azi2)?;
    let (out_shape, n) = broadcast_shape_many(&[
        i1.shape(),
        i2.shape(),
        i3.shape(),
        i4.shape(),
        i5.shape(),
        i6.shape(),
    ])?;

    let o_lat = alloc_f64_dyn(py, &out_shape);
    let o_lon = alloc_f64_dyn(py, &out_shape);
    let o_s1 = alloc_f64_dyn(py, &out_shape);
    let o_s2 = alloc_f64_dyn(py, &out_shape);
    if n == 0 {
        return Ok((o_lat, o_lon, o_s1, o_s2));
    }

    let c1 = i1.materialize_f64(&out_shape, n, &[]);
    let c2 = i2.materialize_f64(&out_shape, n, &[]);
    let c3 = i3.materialize_f64(&out_shape, n, &[]);
    let c4 = i4.materialize_f64(&out_shape, n, &[]);
    let c5 = i5.materialize_f64(&out_shape, n, &[]);
    let c6 = i6.materialize_f64(&out_shape, n, &[]);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    let s_lat = unsafe { out_as_slice_mut(&o_lat, n) };
    let s_lon = unsafe { out_as_slice_mut(&o_lon, n) };
    let s_s1 = unsafe { out_as_slice_mut(&o_s1, n) };
    let s_s2 = unsafe { out_as_slice_mut(&o_s2, n) };
    let (r1, r2, r3, r4, r5, r6) = (
        c1.as_slice(),
        c2.as_slice(),
        c3.as_slice(),
        c4.as_slice(),
        c5.as_slice(),
        c6.as_slice(),
    );
    maybe_detach(
        py,
        n.saturating_mul(8),
        opts.parallel,
        opts.parallel_threshold,
        || {
            core_rhumb_intersect_ell_batch(
                r1, r2, r3, r4, r5, r6, &ell, s_lat, s_lon, s_s1, s_s2, opts,
            );
        },
    );
    Ok((o_lat, o_lon, o_s1, o_s2))
}

/// Direct WGS84 scalar finite rhumb–rhumb segment intersection (first hit, smallest `s1`).
#[pyfunction]
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_segment_intersect_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    lat3: f64,
    lon3: f64,
    lat4: f64,
    lon4: f64,
) -> (f64, f64, f64, f64) {
    core_rhumb_seg_intersect_scalar(lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4)
}

/// Vectorized WGS84 finite rhumb–rhumb segment intersection (first hit per pair).
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_segment_intersect_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    lat3: &Bound<'py, PyAny>,
    lon3: &Bound<'py, PyAny>,
    lat4: &Bound<'py, PyAny>,
    lon4: &Bound<'py, PyAny>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayQuad<'py>> {
    let i1 = FloatInput::from_py(py, lat1)?;
    let i2 = FloatInput::from_py(py, lon1)?;
    let i3 = FloatInput::from_py(py, lat2)?;
    let i4 = FloatInput::from_py(py, lon2)?;
    let i5 = FloatInput::from_py(py, lat3)?;
    let i6 = FloatInput::from_py(py, lon3)?;
    let i7 = FloatInput::from_py(py, lat4)?;
    let i8 = FloatInput::from_py(py, lon4)?;
    let (out_shape, n) = broadcast_shape_many(&[
        i1.shape(),
        i2.shape(),
        i3.shape(),
        i4.shape(),
        i5.shape(),
        i6.shape(),
        i7.shape(),
        i8.shape(),
    ])?;

    let o_lat = alloc_f64_dyn(py, &out_shape);
    let o_lon = alloc_f64_dyn(py, &out_shape);
    let o_s1 = alloc_f64_dyn(py, &out_shape);
    let o_s2 = alloc_f64_dyn(py, &out_shape);
    if n == 0 {
        return Ok((o_lat, o_lon, o_s1, o_s2));
    }

    let c1 = i1.materialize_f64(&out_shape, n, &[]);
    let c2 = i2.materialize_f64(&out_shape, n, &[]);
    let c3 = i3.materialize_f64(&out_shape, n, &[]);
    let c4 = i4.materialize_f64(&out_shape, n, &[]);
    let c5 = i5.materialize_f64(&out_shape, n, &[]);
    let c6 = i6.materialize_f64(&out_shape, n, &[]);
    let c7 = i7.materialize_f64(&out_shape, n, &[]);
    let c8 = i8.materialize_f64(&out_shape, n, &[]);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    let s_lat = unsafe { out_as_slice_mut(&o_lat, n) };
    let s_lon = unsafe { out_as_slice_mut(&o_lon, n) };
    let s_s1 = unsafe { out_as_slice_mut(&o_s1, n) };
    let s_s2 = unsafe { out_as_slice_mut(&o_s2, n) };
    let (r1, r2, r3, r4, r5, r6, r7, r8) = (
        c1.as_slice(),
        c2.as_slice(),
        c3.as_slice(),
        c4.as_slice(),
        c5.as_slice(),
        c6.as_slice(),
        c7.as_slice(),
        c8.as_slice(),
    );
    maybe_detach(
        py,
        n.saturating_mul(8),
        opts.parallel,
        opts.parallel_threshold,
        || {
            core_rhumb_seg_intersect_batch(
                r1, r2, r3, r4, r5, r6, r7, r8, s_lat, s_lon, s_s1, s_s2, opts,
            );
        },
    );
    Ok((o_lat, o_lon, o_s1, o_s2))
}

/// Direct custom-ellipsoid scalar finite rhumb–rhumb segment intersection (first hit).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_segment_intersect_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    lat3: f64,
    lon3: f64,
    lat4: f64,
    lon4: f64,
    ell_buf: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64, f64)> {
    let ell = extract_ellipsoid(ell_buf)?;
    Ok(core_rhumb_seg_intersect_ell_scalar(
        lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4, &ell,
    ))
}

/// Vectorized custom-ellipsoid finite rhumb–rhumb segment intersection (first hit per pair).
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4, ell_buf, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_segment_intersect_ellipsoid_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    lat3: &Bound<'py, PyAny>,
    lon3: &Bound<'py, PyAny>,
    lat4: &Bound<'py, PyAny>,
    lon4: &Bound<'py, PyAny>,
    ell_buf: &Bound<'py, PyAny>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayQuad<'py>> {
    let ell = extract_ellipsoid(ell_buf)?;
    let i1 = FloatInput::from_py(py, lat1)?;
    let i2 = FloatInput::from_py(py, lon1)?;
    let i3 = FloatInput::from_py(py, lat2)?;
    let i4 = FloatInput::from_py(py, lon2)?;
    let i5 = FloatInput::from_py(py, lat3)?;
    let i6 = FloatInput::from_py(py, lon3)?;
    let i7 = FloatInput::from_py(py, lat4)?;
    let i8 = FloatInput::from_py(py, lon4)?;
    let (out_shape, n) = broadcast_shape_many(&[
        i1.shape(),
        i2.shape(),
        i3.shape(),
        i4.shape(),
        i5.shape(),
        i6.shape(),
        i7.shape(),
        i8.shape(),
    ])?;

    let o_lat = alloc_f64_dyn(py, &out_shape);
    let o_lon = alloc_f64_dyn(py, &out_shape);
    let o_s1 = alloc_f64_dyn(py, &out_shape);
    let o_s2 = alloc_f64_dyn(py, &out_shape);
    if n == 0 {
        return Ok((o_lat, o_lon, o_s1, o_s2));
    }

    let c1 = i1.materialize_f64(&out_shape, n, &[]);
    let c2 = i2.materialize_f64(&out_shape, n, &[]);
    let c3 = i3.materialize_f64(&out_shape, n, &[]);
    let c4 = i4.materialize_f64(&out_shape, n, &[]);
    let c5 = i5.materialize_f64(&out_shape, n, &[]);
    let c6 = i6.materialize_f64(&out_shape, n, &[]);
    let c7 = i7.materialize_f64(&out_shape, n, &[]);
    let c8 = i8.materialize_f64(&out_shape, n, &[]);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    let s_lat = unsafe { out_as_slice_mut(&o_lat, n) };
    let s_lon = unsafe { out_as_slice_mut(&o_lon, n) };
    let s_s1 = unsafe { out_as_slice_mut(&o_s1, n) };
    let s_s2 = unsafe { out_as_slice_mut(&o_s2, n) };
    let (r1, r2, r3, r4, r5, r6, r7, r8) = (
        c1.as_slice(),
        c2.as_slice(),
        c3.as_slice(),
        c4.as_slice(),
        c5.as_slice(),
        c6.as_slice(),
        c7.as_slice(),
        c8.as_slice(),
    );
    maybe_detach(
        py,
        n.saturating_mul(8),
        opts.parallel,
        opts.parallel_threshold,
        || {
            core_rhumb_seg_intersect_ell_batch(
                r1, r2, r3, r4, r5, r6, r7, r8, &ell, s_lat, s_lon, s_s1, s_s2, opts,
            );
        },
    );
    Ok((o_lat, o_lon, o_s1, o_s2))
}

/// Direct WGS84 scalar multi-hit finite rhumb–rhumb segment intersections.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_segment_intersections_scalar<'py>(
    py: Python<'py>,
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    lat3: f64,
    lon3: f64,
    lat4: f64,
    lon4: f64,
) -> F64Array1Quad<'py> {
    let hits = core_rhumb_seg_intersections_scalar(lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4);
    pack_rhumb_hits_1d(py, hits.as_slice())
}

/// Direct custom-ellipsoid scalar multi-hit finite rhumb–rhumb segment intersections.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_segment_intersections_ellipsoid_scalar<'py>(
    py: Python<'py>,
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    lat3: f64,
    lon3: f64,
    lat4: f64,
    lon4: f64,
    ell_buf: &Bound<'py, PyAny>,
) -> PyResult<F64Array1Quad<'py>> {
    let ell = extract_ellipsoid(ell_buf)?;
    let hits = core_rhumb_seg_intersections_ell_scalar(
        lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4, &ell,
    );
    Ok(pack_rhumb_hits_1d(py, hits.as_slice()))
}
