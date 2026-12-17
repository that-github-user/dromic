//! PyO3 bindings for `RhumbLine`, `RhumbPoint`, `RhumbPointTable`, ECEF spatial queries,
//! and the Prolate-Spheroid / Schur-Bow `rhumb_nearest_on_path` prefilter.

#![allow(unsafe_code)]

use dromic_core::nearest_rhumb::rhumb_nearest_on_path_prefilter;
use dromic_core::spatial::EcefPointBvh;
use dromic_core::table::{
    RHUMB_LINE_LEN, RHUMB_POINT_LEN, build_point_table as core_build_point_table,
    pack_rhumb_line as core_pack_rhumb_line, pack_rhumb_point as core_pack_rhumb_point,
    rhumb_line_pos_batch, rhumb_line_pos_batch_f32,
    rhumb_line_pos_scalar as core_rhumb_line_pos_scalar, rhumb_point_azimuth, rhumb_point_distance,
    rhumb_point_inverse, table_azimuth_1tok as core_table_azimuth_1tok,
    table_azimuth_edges as core_table_azimuth_edges, table_build_ecef as core_table_build_ecef,
    table_cdist as core_table_cdist, table_distance_1tok as core_table_distance_1tok,
    table_distance_edges as core_table_distance_edges,
    table_ecef_dist_sq as core_table_ecef_dist_sq, table_inverse_1tok as core_table_inverse_1tok,
    table_inverse_edges as core_table_inverse_edges,
    table_nearest_k_geodesic as core_table_nearest_k_geodesic,
    table_nearest_k_geodesic_indexed as core_table_nearest_k_geodesic_indexed,
    table_nearest_k_rhumb as core_table_nearest_k_rhumb,
    table_nearest_k_rhumb_indexed as core_table_nearest_k_rhumb_indexed, table_pdist_condensed,
    table_pdist_square,
    table_within_radius_ecef_candidates as core_table_within_radius_ecef_candidates,
    table_within_radius_geodesic as core_table_within_radius_geodesic,
    table_within_radius_geodesic_indexed as core_table_within_radius_geodesic_indexed,
    table_within_radius_rhumb as core_table_within_radius_rhumb,
    table_within_radius_rhumb_indexed as core_table_within_radius_rhumb_indexed,
};
use numpy::{PyArray1, PyArray2, PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::array::{
    CowSlice, F64ArrayPair, FloatInput, IdxDistPair, IdxPair, OutBuf, alloc_f64_2d, alloc_f64_dyn,
    borrow_or_copy_2d, borrow_or_copy_isize_1d, bounds_overlap, copy_unaligned_vec,
    extract_fixed_f64, extract_isize_1d, extract_table_2d, format_shape, is_array_aligned,
    make_exec_opts, maybe_detach, out_as_slice_mut, overlaps_any, typed_byte_bounds,
    validate_out_1d_f64, validate_out1, with_fixed_f64,
};

/// Pack a single WGS84 `(lat, lon)` into the 11-float64 `RhumbPoint` state vector.
#[pyfunction]
pub fn pack_rhumb_point<'py>(py: Python<'py>, lat: f64, lon: f64) -> Bound<'py, PyArray1<f64>> {
    let st = core_pack_rhumb_point(lat, lon);
    PyArray1::from_slice(py, &st)
}

/// Pack a WGS84 `(lat1, lon1, azi)` into the 17-float64 `RhumbLine` state vector.
#[pyfunction]
pub fn pack_rhumb_line<'py>(
    py: Python<'py>,
    lat1: f64,
    lon1: f64,
    azi: f64,
) -> Bound<'py, PyArray1<f64>> {
    let st = core_pack_rhumb_line(lat1, lon1, azi);
    PyArray1::from_slice(py, &st)
}

/// Direct scalar `RhumbLine.position_scalar` over packed 17-float64 state.
#[pyfunction]
pub fn rhumb_line_pos_scalar(s12: f64, state: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    with_fixed_f64::<RHUMB_LINE_LEN, _>(state, "state", |st| core_rhumb_line_pos_scalar(s12, st))
}

/// Vectorized `RhumbLine.position` over packed 17-float64 state (supports `f64`, `f32`, N-D, strided).
#[pyfunction]
#[pyo3(signature = (s12_arr, state, parallel=true, parallel_threshold=2048, threads=None))]
pub fn rhumb_line_pos_array<'py>(
    py: Python<'py>,
    s12_arr: &Bound<'py, PyAny>,
    state: &Bound<'py, PyAny>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<F64ArrayPair<'py>> {
    let st = extract_fixed_f64::<RHUMB_LINE_LEN>(state, "state")?;
    let inp = FloatInput::from_py(py, s12_arr)?;
    let orig_shape = inp.shape().to_vec();
    let n = inp.size();
    let out_lat = alloc_f64_dyn(py, &orig_shape);
    let out_lon = alloc_f64_dyn(py, &orig_shape);
    if n == 0 {
        return Ok((out_lat, out_lon));
    }
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    if inp.is_f32() && inp.is_c_contiguous() {
        let s32 = inp.borrow_or_copy_f32(n, &[]);
        // SAFETY: `out_lat` and `out_lon` are freshly allocated and disjoint.
        let o_lat = unsafe { out_as_slice_mut(&out_lat, n) };
        let o_lon = unsafe { out_as_slice_mut(&out_lon, n) };
        let s32_ref = s32.as_slice();
        maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
            rhumb_line_pos_batch_f32(s32_ref, &st, o_lat, o_lon, opts);
        });
    } else {
        let s64 = inp.materialize_f64(&orig_shape, n, &[]);
        let o_lat = unsafe { out_as_slice_mut(&out_lat, n) };
        let o_lon = unsafe { out_as_slice_mut(&out_lon, n) };
        let s64_ref = s64.as_slice();
        maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
            rhumb_line_pos_batch(s64_ref, &st, o_lat, o_lon, opts);
        });
    }
    Ok((out_lat, out_lon))
}

/// Direct scalar `RhumbPoint.inverse_to` over packed 11-float64 states.
#[pyfunction]
pub fn rhumb_point_inverse_scalar(
    s1: &Bound<'_, PyAny>,
    s2: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64)> {
    with_fixed_f64::<RHUMB_POINT_LEN, _>(s1, "s1", |a| {
        with_fixed_f64::<RHUMB_POINT_LEN, _>(s2, "s2", |b| rhumb_point_inverse(a, b))
    })?
}

/// Direct scalar `RhumbPoint.distance_to` over packed 11-float64 states.
#[pyfunction]
pub fn rhumb_point_distance_scalar(s1: &Bound<'_, PyAny>, s2: &Bound<'_, PyAny>) -> PyResult<f64> {
    with_fixed_f64::<RHUMB_POINT_LEN, _>(s1, "s1", |a| {
        with_fixed_f64::<RHUMB_POINT_LEN, _>(s2, "s2", |b| rhumb_point_distance(a, b))
    })?
}

/// Direct scalar `RhumbPoint.azimuth_to` over packed 11-float64 states.
#[pyfunction]
pub fn rhumb_point_azimuth_scalar(s1: &Bound<'_, PyAny>, s2: &Bound<'_, PyAny>) -> PyResult<f64> {
    with_fixed_f64::<RHUMB_POINT_LEN, _>(s1, "s1", |a| {
        with_fixed_f64::<RHUMB_POINT_LEN, _>(s2, "s2", |b| rhumb_point_azimuth(a, b))
    })?
}

/// Build packed `(V, 11)` float64 vertex table matching `RhumbPoint._nb_state`.
#[pyfunction]
#[pyo3(signature = (lats, lons, parallel=true, parallel_threshold=2048, threads=None))]
pub fn build_point_table<'py>(
    py: Python<'py>,
    lats: &Bound<'py, PyAny>,
    lons: &Bound<'py, PyAny>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let la_inp = FloatInput::from_py(py, lats)?;
    let lo_inp = FloatInput::from_py(py, lons)?;
    if la_inp.ndim() != 1 || lo_inp.ndim() != 1 || la_inp.shape() != lo_inp.shape() {
        return Err(PyValueError::new_err(format!(
            "lats and lons must be 1-D arrays of equal length, got {} and {}.",
            format_shape(la_inp.shape()),
            format_shape(lo_inp.shape()),
        )));
    }
    let v = la_inp.shape()[0];
    let out = alloc_f64_2d(py, v, RHUMB_POINT_LEN);
    if v == 0 {
        return Ok(out);
    }
    let sh = [v];
    let la = la_inp.materialize_f64(&sh, v, &[]);
    let lo = lo_inp.materialize_f64(&sh, v, &[]);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    // SAFETY: `out` is freshly allocated `(v, 11)` C-contiguous `f64`.
    let out_slice = unsafe { std::slice::from_raw_parts_mut(out.data(), v * RHUMB_POINT_LEN) };
    let la_s = la.as_slice();
    let lo_s = lo.as_slice();
    maybe_detach(py, v, opts.parallel, opts.parallel_threshold, || {
        core_build_point_table(la_s, lo_s, out_slice, opts);
    });
    Ok(out)
}

/// Borrow or copy a `(V, COLS)` table, ensuring it is copied if unaligned or aliased with any output bounds.
fn borrow_table_dealiased<'a, const COLS: usize>(
    arr: &'a Bound<'_, PyArray2<f64>>,
    v: usize,
    is_c: bool,
    out_bounds: &[Option<(usize, usize)>],
) -> CowSlice<'a, f64> {
    if v == 0 {
        return CowSlice::Borrowed(&[]);
    }
    let aliased = overlaps_any(typed_byte_bounds(arr), out_bounds);
    if is_c && is_array_aligned(arr) && !aliased {
        let s = unsafe { std::slice::from_raw_parts(arr.data(), v * COLS) };
        CowSlice::Borrowed(s)
    } else if is_c {
        CowSlice::Owned(unsafe { copy_unaligned_vec(arr.data(), v * COLS) })
    } else {
        borrow_or_copy_2d::<COLS>(arr, v, false)
    }
}

/// In-place indexed edge distances `(u_idx[k] -> v_idx[k])`.
#[pyfunction]
#[pyo3(signature = (state, u_idx, v_idx, out, parallel=true, parallel_threshold=2048, threads=None))]
#[allow(clippy::too_many_arguments)]
pub fn table_distance_edges(
    py: Python<'_>,
    state: &Bound<'_, PyAny>,
    u_idx: &Bound<'_, PyAny>,
    v_idx: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<()> {
    let (st_arr, v, st_c) = extract_table_2d::<RHUMB_POINT_LEN>(state, "state")?;
    let u_arr = extract_isize_1d(py, u_idx, "u_idx")?;
    let v_arr = extract_isize_1d(py, v_idx, "v_idx")?;
    let e = u_arr.len();
    if v_arr.len() != e {
        return Err(PyValueError::new_err(format!(
            "u_idx and v_idx must have equal length, got {e} and {}.",
            v_arr.len()
        )));
    }
    let out_arr = validate_out_1d_f64(py, out, e, "out")?;
    if e == 0 {
        return Ok(());
    }
    let ob = [typed_byte_bounds(&out_arr)];
    let st = borrow_table_dealiased::<RHUMB_POINT_LEN>(&st_arr, v, st_c, &ob);
    let u = borrow_or_copy_isize_1d(&u_arr, &ob);
    let vi = borrow_or_copy_isize_1d(&v_arr, &ob);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    // SAFETY: `out_arr` validated C-contiguous writeable, all inputs de-aliased above.
    let mut out_buf = unsafe { OutBuf::from_1d(&out_arr, e) };
    let out_s = out_buf.as_mut_slice();
    let st_s = st.as_slice();
    let u_s = u.as_slice();
    let vi_s = vi.as_slice();
    maybe_detach(py, e, opts.parallel, opts.parallel_threshold, || {
        core_table_distance_edges(st_s, u_s, vi_s, out_s, opts);
    });
    Ok(())
}

/// In-place indexed edge inverse `(azi, s12)` for `(u_idx[k] -> v_idx[k])`.
#[pyfunction]
#[pyo3(signature = (state, u_idx, v_idx, out_azi, out_s12, parallel=true, parallel_threshold=2048, threads=None))]
#[allow(clippy::too_many_arguments)]
pub fn table_inverse_edges(
    py: Python<'_>,
    state: &Bound<'_, PyAny>,
    u_idx: &Bound<'_, PyAny>,
    v_idx: &Bound<'_, PyAny>,
    out_azi: &Bound<'_, PyAny>,
    out_s12: &Bound<'_, PyAny>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<()> {
    let (st_arr, v, st_c) = extract_table_2d::<RHUMB_POINT_LEN>(state, "state")?;
    let u_arr = extract_isize_1d(py, u_idx, "u_idx")?;
    let v_arr = extract_isize_1d(py, v_idx, "v_idx")?;
    let e = u_arr.len();
    if v_arr.len() != e {
        return Err(PyValueError::new_err(format!(
            "u_idx and v_idx must have equal length, got {e} and {}.",
            v_arr.len()
        )));
    }
    let az_arr = validate_out_1d_f64(py, out_azi, e, "out_azi")?;
    let s_arr = validate_out_1d_f64(py, out_s12, e, "out_s12")?;
    let b0 = typed_byte_bounds(&az_arr);
    let b1 = typed_byte_bounds(&s_arr);
    if az_arr.as_ptr() == s_arr.as_ptr() || bounds_overlap(b0, b1) {
        return Err(PyValueError::new_err(
            "out buffers must not share memory with each other.",
        ));
    }
    if e == 0 {
        return Ok(());
    }
    let ob = [b0, b1];
    let st = borrow_table_dealiased::<RHUMB_POINT_LEN>(&st_arr, v, st_c, &ob);
    let u = borrow_or_copy_isize_1d(&u_arr, &ob);
    let vi = borrow_or_copy_isize_1d(&v_arr, &ob);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    let mut az_buf = unsafe { OutBuf::from_1d(&az_arr, e) };
    let mut s_buf = unsafe { OutBuf::from_1d(&s_arr, e) };
    let az_s = az_buf.as_mut_slice();
    let s_s = s_buf.as_mut_slice();
    let st_s = st.as_slice();
    let u_s = u.as_slice();
    let vi_s = vi.as_slice();
    maybe_detach(py, e, opts.parallel, opts.parallel_threshold, || {
        core_table_inverse_edges(st_s, u_s, vi_s, az_s, s_s, opts);
    });
    Ok(())
}

/// In-place indexed edge azimuths `[0, 360)` for `(u_idx[k] -> v_idx[k])`.
#[pyfunction]
#[pyo3(signature = (state, u_idx, v_idx, out_azi, parallel=true, parallel_threshold=2048, threads=None))]
#[allow(clippy::too_many_arguments)]
pub fn table_azimuth_edges(
    py: Python<'_>,
    state: &Bound<'_, PyAny>,
    u_idx: &Bound<'_, PyAny>,
    v_idx: &Bound<'_, PyAny>,
    out_azi: &Bound<'_, PyAny>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<()> {
    let (st_arr, v, st_c) = extract_table_2d::<RHUMB_POINT_LEN>(state, "state")?;
    let u_arr = extract_isize_1d(py, u_idx, "u_idx")?;
    let v_arr = extract_isize_1d(py, v_idx, "v_idx")?;
    let e = u_arr.len();
    if v_arr.len() != e {
        return Err(PyValueError::new_err(format!(
            "u_idx and v_idx must have equal length, got {e} and {}.",
            v_arr.len()
        )));
    }
    let az_arr = validate_out_1d_f64(py, out_azi, e, "out_azi")?;
    if e == 0 {
        return Ok(());
    }
    let ob = [typed_byte_bounds(&az_arr)];
    let st = borrow_table_dealiased::<RHUMB_POINT_LEN>(&st_arr, v, st_c, &ob);
    let u = borrow_or_copy_isize_1d(&u_arr, &ob);
    let vi = borrow_or_copy_isize_1d(&v_arr, &ob);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    let mut az_buf = unsafe { OutBuf::from_1d(&az_arr, e) };
    let az_s = az_buf.as_mut_slice();
    let st_s = st.as_slice();
    let u_s = u.as_slice();
    let vi_s = vi.as_slice();
    maybe_detach(py, e, opts.parallel, opts.parallel_threshold, || {
        core_table_azimuth_edges(st_s, u_s, vi_s, az_s, opts);
    });
    Ok(())
}

/// In-place `1 -> K` distances from packed 11-float64 `u_state` to `v_idx`.
#[pyfunction]
#[pyo3(signature = (u_state, state, v_idx, out, parallel=true, parallel_threshold=2048, threads=None))]
#[allow(clippy::too_many_arguments)]
pub fn table_distance_1tok(
    py: Python<'_>,
    u_state: &Bound<'_, PyAny>,
    state: &Bound<'_, PyAny>,
    v_idx: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<()> {
    let u_st = extract_fixed_f64::<RHUMB_POINT_LEN>(u_state, "u_state")?;
    let (st_arr, v, st_c) = extract_table_2d::<RHUMB_POINT_LEN>(state, "state")?;
    let v_arr = extract_isize_1d(py, v_idx, "v_idx")?;
    let n = v_arr.len();
    let out_arr = validate_out_1d_f64(py, out, n, "out")?;
    if n == 0 {
        return Ok(());
    }
    let ob = [typed_byte_bounds(&out_arr)];
    let st = borrow_table_dealiased::<RHUMB_POINT_LEN>(&st_arr, v, st_c, &ob);
    let vi = borrow_or_copy_isize_1d(&v_arr, &ob);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    let mut out_buf = unsafe { OutBuf::from_1d(&out_arr, n) };
    let out_s = out_buf.as_mut_slice();
    let st_s = st.as_slice();
    let vi_s = vi.as_slice();
    maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
        core_table_distance_1tok(&u_st, st_s, vi_s, out_s, opts);
    });
    Ok(())
}

/// In-place `1 -> K` inverse `(azi, s12)` from packed 11-float64 `u_state` to `v_idx`.
#[pyfunction]
#[pyo3(signature = (u_state, state, v_idx, out_azi, out_s12, parallel=true, parallel_threshold=2048, threads=None))]
#[allow(clippy::too_many_arguments)]
pub fn table_inverse_1tok(
    py: Python<'_>,
    u_state: &Bound<'_, PyAny>,
    state: &Bound<'_, PyAny>,
    v_idx: &Bound<'_, PyAny>,
    out_azi: &Bound<'_, PyAny>,
    out_s12: &Bound<'_, PyAny>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<()> {
    let u_st = extract_fixed_f64::<RHUMB_POINT_LEN>(u_state, "u_state")?;
    let (st_arr, v, st_c) = extract_table_2d::<RHUMB_POINT_LEN>(state, "state")?;
    let v_arr = extract_isize_1d(py, v_idx, "v_idx")?;
    let n = v_arr.len();
    let az_arr = validate_out_1d_f64(py, out_azi, n, "out_azi")?;
    let s_arr = validate_out_1d_f64(py, out_s12, n, "out_s12")?;
    let b0 = typed_byte_bounds(&az_arr);
    let b1 = typed_byte_bounds(&s_arr);
    if az_arr.as_ptr() == s_arr.as_ptr() || bounds_overlap(b0, b1) {
        return Err(PyValueError::new_err(
            "out buffers must not share memory with each other.",
        ));
    }
    if n == 0 {
        return Ok(());
    }
    let ob = [b0, b1];
    let st = borrow_table_dealiased::<RHUMB_POINT_LEN>(&st_arr, v, st_c, &ob);
    let vi = borrow_or_copy_isize_1d(&v_arr, &ob);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    let mut az_buf = unsafe { OutBuf::from_1d(&az_arr, n) };
    let mut s_buf = unsafe { OutBuf::from_1d(&s_arr, n) };
    let az_s = az_buf.as_mut_slice();
    let s_s = s_buf.as_mut_slice();
    let st_s = st.as_slice();
    let vi_s = vi.as_slice();
    maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
        core_table_inverse_1tok(&u_st, st_s, vi_s, az_s, s_s, opts);
    });
    Ok(())
}

/// In-place `1 -> K` azimuths from packed 11-float64 `u_state` to `v_idx`.
#[pyfunction]
#[pyo3(signature = (u_state, state, v_idx, out_azi, parallel=true, parallel_threshold=2048, threads=None))]
#[allow(clippy::too_many_arguments)]
pub fn table_azimuth_1tok(
    py: Python<'_>,
    u_state: &Bound<'_, PyAny>,
    state: &Bound<'_, PyAny>,
    v_idx: &Bound<'_, PyAny>,
    out_azi: &Bound<'_, PyAny>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<()> {
    let u_st = extract_fixed_f64::<RHUMB_POINT_LEN>(u_state, "u_state")?;
    let (st_arr, v, st_c) = extract_table_2d::<RHUMB_POINT_LEN>(state, "state")?;
    let v_arr = extract_isize_1d(py, v_idx, "v_idx")?;
    let n = v_arr.len();
    let az_arr = validate_out_1d_f64(py, out_azi, n, "out_azi")?;
    if n == 0 {
        return Ok(());
    }
    let ob = [typed_byte_bounds(&az_arr)];
    let st = borrow_table_dealiased::<RHUMB_POINT_LEN>(&st_arr, v, st_c, &ob);
    let vi = borrow_or_copy_isize_1d(&v_arr, &ob);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    let mut az_buf = unsafe { OutBuf::from_1d(&az_arr, n) };
    let az_s = az_buf.as_mut_slice();
    let st_s = st.as_slice();
    let vi_s = vi.as_slice();
    maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
        core_table_azimuth_1tok(&u_st, st_s, vi_s, az_s, opts);
    });
    Ok(())
}

/// Symmetric pairwise rhumb distances directly from packed `(V, 11)` table state.
#[pyfunction]
#[pyo3(signature = (state, condensed=false, out=None, parallel=true, parallel_threshold=2048, threads=None))]
pub fn table_pdist<'py>(
    py: Python<'py>,
    state: &Bound<'py, PyAny>,
    condensed: bool,
    out: Option<&Bound<'py, PyAny>>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (st_arr, m, st_c) = extract_table_2d::<RHUMB_POINT_LEN>(state, "state")?;
    let k_pairs = m.saturating_mul(m.saturating_sub(1)) / 2;
    let expected_shape: Vec<usize> = if condensed { vec![k_pairs] } else { vec![m, m] };
    let out_arr = match out {
        Some(o) => validate_out1(py, o, &expected_shape)?,
        None => alloc_f64_dyn(py, &expected_shape),
    };
    let out_len = if condensed { k_pairs } else { m * m };
    if out_len == 0 {
        return Ok(out_arr);
    }
    let ob = [typed_byte_bounds(&out_arr)];
    let st = borrow_table_dealiased::<RHUMB_POINT_LEN>(&st_arr, m, st_c, &ob);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    {
        let mut out_buf = unsafe { OutBuf::from_dyn(&out_arr, out_len) };
        let out_s = out_buf.as_mut_slice();
        let st_s = st.as_slice();
        maybe_detach(py, k_pairs, opts.parallel, opts.parallel_threshold, || {
            if condensed {
                table_pdist_condensed(st_s, out_s, opts);
            } else {
                table_pdist_square(st_s, out_s, opts);
            }
        });
    }
    Ok(out_arr)
}

/// Pairwise `(M, N)` rhumb distance matrix between two packed `(V, 11)` tables.
#[pyfunction]
#[pyo3(signature = (state1, state2, out=None, parallel=true, parallel_threshold=2048, threads=None))]
pub fn table_cdist<'py>(
    py: Python<'py>,
    state1: &Bound<'py, PyAny>,
    state2: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (st1_arr, m, st1_c) = extract_table_2d::<RHUMB_POINT_LEN>(state1, "state1")?;
    let (st2_arr, n, st2_c) = extract_table_2d::<RHUMB_POINT_LEN>(state2, "state2")?;
    let expected_shape = [m, n];
    let out_arr = match out {
        Some(o) => validate_out1(py, o, &expected_shape)?,
        None => alloc_f64_dyn(py, &expected_shape),
    };
    let total = m.saturating_mul(n);
    if total == 0 {
        return Ok(out_arr);
    }
    let ob = [typed_byte_bounds(&out_arr)];
    let st1 = borrow_table_dealiased::<RHUMB_POINT_LEN>(&st1_arr, m, st1_c, &ob);
    let st2 = borrow_table_dealiased::<RHUMB_POINT_LEN>(&st2_arr, n, st2_c, &ob);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    {
        let mut out_buf = unsafe { OutBuf::from_dyn(&out_arr, total) };
        let out_s = out_buf.as_mut_slice();
        let s1 = st1.as_slice();
        let s2 = st2.as_slice();
        maybe_detach(py, total, opts.parallel, opts.parallel_threshold, || {
            core_table_cdist(s1, s2, out_s, opts);
        });
    }
    Ok(out_arr)
}

/// Build `(V, 3)` WGS84 ECEF coordinates from packed `(V, 11)` table state.
#[pyfunction]
#[pyo3(signature = (state, parallel=true, parallel_threshold=2048, threads=None))]
pub fn table_build_ecef<'py>(
    py: Python<'py>,
    state: &Bound<'py, PyAny>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (st_arr, v, st_c) = extract_table_2d::<RHUMB_POINT_LEN>(state, "state")?;
    let out = alloc_f64_2d(py, v, 3);
    if v == 0 {
        return Ok(out);
    }
    let st = borrow_or_copy_2d::<RHUMB_POINT_LEN>(&st_arr, v, st_c);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    let out_s = unsafe { std::slice::from_raw_parts_mut(out.data(), v * 3) };
    let st_s = st.as_slice();
    maybe_detach(py, v, opts.parallel, opts.parallel_threshold, || {
        core_table_build_ecef(st_s, out_s, opts);
    });
    Ok(out)
}

/// Compute squared 3-D ECEF chord distances from `(qx, qy, qz)` to every vertex in `(V, 3)` `ecef`.
#[pyfunction]
#[pyo3(signature = (ecef, qx, qy, qz, out=None, parallel=true, parallel_threshold=2048, threads=None))]
#[allow(clippy::too_many_arguments)]
pub fn table_ecef_dist_sq<'py>(
    py: Python<'py>,
    ecef: &Bound<'py, PyAny>,
    qx: f64,
    qy: f64,
    qz: f64,
    out: Option<&Bound<'py, PyAny>>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (ec_arr, v, ec_c) = extract_table_2d::<3>(ecef, "ecef")?;
    let expected_shape = [v];
    let out_arr = match out {
        Some(o) => validate_out1(py, o, &expected_shape)?,
        None => alloc_f64_dyn(py, &expected_shape),
    };
    if v == 0 {
        return Ok(out_arr);
    }
    let ob = [typed_byte_bounds(&out_arr)];
    let ec = borrow_table_dealiased::<3>(&ec_arr, v, ec_c, &ob);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    {
        let mut out_buf = unsafe { OutBuf::from_dyn(&out_arr, v) };
        let out_s = out_buf.as_mut_slice();
        let ec_s = ec.as_slice();
        maybe_detach(py, v, opts.parallel, opts.parallel_threshold, || {
            core_table_ecef_dist_sq(ec_s, qx, qy, qz, out_s, opts);
        });
    }
    Ok(out_arr)
}

/// Return ascending `intp` indices of vertices with 3-D ECEF `dist_sq <= r_guard_sq`.
#[pyfunction]
#[pyo3(signature = (ecef, qx, qy, qz, r_guard_sq, parallel=true, parallel_threshold=2048, threads=None))]
#[allow(clippy::too_many_arguments)]
pub fn table_within_radius_ecef_candidates<'py>(
    py: Python<'py>,
    ecef: &Bound<'py, PyAny>,
    qx: f64,
    qy: f64,
    qz: f64,
    r_guard_sq: f64,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<isize>>> {
    let (ec_arr, v, ec_c) = extract_table_2d::<3>(ecef, "ecef")?;
    if v == 0 {
        return Ok(PyArray1::from_vec(py, Vec::new()));
    }
    let ec = borrow_or_copy_2d::<3>(&ec_arr, v, ec_c);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    let ec_s = ec.as_slice();
    let cands = maybe_detach(py, v, opts.parallel, opts.parallel_threshold, || {
        core_table_within_radius_ecef_candidates(ec_s, qx, qy, qz, r_guard_sq, opts)
    });
    Ok(PyArray1::from_vec(py, cands))
}

/// Immutable 3-D ECEF BVH spatial index for `O(log V)` multi-query `RhumbPointTable` searches.
#[pyclass(frozen)]
pub struct EcefPointIndex {
    bvh: EcefPointBvh,
}

#[pymethods]
impl EcefPointIndex {
    /// Total number of source vertices (including invalid rows).
    #[getter]
    fn n_total(&self) -> usize {
        self.bvh.n_total()
    }

    /// Number of valid finite vertices indexed in the BVH.
    #[getter]
    fn n_valid(&self) -> usize {
        self.bvh.n_valid()
    }
}

/// Build an immutable 3-D ECEF BVH spatial index from `(V, 3)` WGS84 ECEF coordinates.
#[pyfunction]
pub fn table_build_ecef_index(py: Python<'_>, ecef: &Bound<'_, PyAny>) -> PyResult<EcefPointIndex> {
    let (ec_arr, v, ec_c) = extract_table_2d::<3>(ecef, "ecef")?;
    if v == 0 {
        return Ok(EcefPointIndex {
            bvh: EcefPointBvh::build(&[]),
        });
    }
    let ec = borrow_or_copy_2d::<3>(&ec_arr, v, ec_c);
    let ec_s = ec.as_slice();
    let bvh = maybe_detach(py, v, true, 2048, || EcefPointBvh::build(ec_s));
    Ok(EcefPointIndex { bvh })
}

/// Fused ECEF-prefiltered exact rhumb `within_radius` query returning `(indices, distances)`.
#[pyfunction]
#[pyo3(signature = (state, ecef, lat, lon, radius_m, parallel=true, parallel_threshold=2048, threads=None, index=None))]
#[allow(clippy::too_many_arguments)]
pub fn table_within_radius_rhumb<'py>(
    py: Python<'py>,
    state: &Bound<'py, PyAny>,
    ecef: &Bound<'py, PyAny>,
    lat: f64,
    lon: f64,
    radius_m: f64,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
    index: Option<PyRef<'_, EcefPointIndex>>,
) -> PyResult<IdxDistPair<'py>> {
    let (st_arr, v_st, st_c) = extract_table_2d::<RHUMB_POINT_LEN>(state, "state")?;
    if v_st == 0 {
        let (_, v_ec, _) = extract_table_2d::<3>(ecef, "ecef")?;
        if v_st != v_ec {
            return Err(PyValueError::new_err(format!(
                "state length {v_st} does not match ecef length {v_ec}."
            )));
        }
        return Ok((
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
        ));
    }
    if let Some(idx_ref) = index
        && idx_ref.bvh.n_total() == v_st
    {
        let st = borrow_or_copy_2d::<RHUMB_POINT_LEN>(&st_arr, v_st, st_c);
        let st_s = st.as_slice();
        let bvh = &idx_ref.bvh;
        let (idx, dist) = core_table_within_radius_rhumb_indexed(st_s, bvh, lat, lon, radius_m);
        return Ok((PyArray1::from_vec(py, idx), PyArray1::from_vec(py, dist)));
    }
    let (ec_arr, v_ec, ec_c) = extract_table_2d::<3>(ecef, "ecef")?;
    if v_st != v_ec {
        return Err(PyValueError::new_err(format!(
            "state length {v_st} does not match ecef length {v_ec}."
        )));
    }
    let st = borrow_or_copy_2d::<RHUMB_POINT_LEN>(&st_arr, v_st, st_c);
    let ec = borrow_or_copy_2d::<3>(&ec_arr, v_ec, ec_c);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    let st_s = st.as_slice();
    let ec_s = ec.as_slice();
    let (idx, dist) = maybe_detach(py, v_st, opts.parallel, opts.parallel_threshold, || {
        core_table_within_radius_rhumb(st_s, ec_s, lat, lon, radius_m, opts)
    });
    Ok((PyArray1::from_vec(py, idx), PyArray1::from_vec(py, dist)))
}

/// Fused streaming-ECEF binary-max-heap exact rhumb `nearest_k` query returning `(indices, distances)`.
#[pyfunction]
#[pyo3(signature = (state, ecef, lat, lon, k, parallel=true, parallel_threshold=2048, threads=None, index=None))]
#[allow(clippy::too_many_arguments)]
pub fn table_nearest_k_rhumb<'py>(
    py: Python<'py>,
    state: &Bound<'py, PyAny>,
    ecef: &Bound<'py, PyAny>,
    lat: f64,
    lon: f64,
    k: usize,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
    index: Option<PyRef<'_, EcefPointIndex>>,
) -> PyResult<IdxDistPair<'py>> {
    let (st_arr, v_st, st_c) = extract_table_2d::<RHUMB_POINT_LEN>(state, "state")?;
    if k == 0 || v_st == 0 {
        let (_, v_ec, _) = extract_table_2d::<3>(ecef, "ecef")?;
        if v_st != v_ec {
            return Err(PyValueError::new_err(format!(
                "state length {v_st} does not match ecef length {v_ec}."
            )));
        }
        return Ok((
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
        ));
    }
    if let Some(idx_ref) = index
        && idx_ref.bvh.n_total() == v_st
    {
        let st = borrow_or_copy_2d::<RHUMB_POINT_LEN>(&st_arr, v_st, st_c);
        let st_s = st.as_slice();
        let bvh = &idx_ref.bvh;
        let (idx, dist) = core_table_nearest_k_rhumb_indexed(st_s, bvh, lat, lon, k);
        return Ok((PyArray1::from_vec(py, idx), PyArray1::from_vec(py, dist)));
    }
    let (ec_arr, v_ec, ec_c) = extract_table_2d::<3>(ecef, "ecef")?;
    if v_st != v_ec {
        return Err(PyValueError::new_err(format!(
            "state length {v_st} does not match ecef length {v_ec}."
        )));
    }
    let st = borrow_or_copy_2d::<RHUMB_POINT_LEN>(&st_arr, v_st, st_c);
    let ec = borrow_or_copy_2d::<3>(&ec_arr, v_ec, ec_c);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    let st_s = st.as_slice();
    let ec_s = ec.as_slice();
    let (idx, dist) = maybe_detach(py, v_st, opts.parallel, opts.parallel_threshold, || {
        core_table_nearest_k_rhumb(st_s, ec_s, lat, lon, k, opts)
    });
    Ok((PyArray1::from_vec(py, idx), PyArray1::from_vec(py, dist)))
}

/// Fused ECEF-prefiltered exact geodesic `within_radius` query returning `(indices, distances)`.
#[pyfunction]
#[pyo3(signature = (state, ecef, lat, lon, radius_m, parallel=true, parallel_threshold=1024, threads=None, index=None))]
#[allow(clippy::too_many_arguments)]
pub fn table_within_radius_geodesic<'py>(
    py: Python<'py>,
    state: &Bound<'py, PyAny>,
    ecef: &Bound<'py, PyAny>,
    lat: f64,
    lon: f64,
    radius_m: f64,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
    index: Option<PyRef<'_, EcefPointIndex>>,
) -> PyResult<IdxDistPair<'py>> {
    let (st_arr, v_st, st_c) = extract_table_2d::<RHUMB_POINT_LEN>(state, "state")?;
    if v_st == 0 {
        let (_, v_ec, _) = extract_table_2d::<3>(ecef, "ecef")?;
        if v_st != v_ec {
            return Err(PyValueError::new_err(format!(
                "state length {v_st} does not match ecef length {v_ec}."
            )));
        }
        return Ok((
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
        ));
    }
    if let Some(idx_ref) = index
        && idx_ref.bvh.n_total() == v_st
    {
        let st = borrow_or_copy_2d::<RHUMB_POINT_LEN>(&st_arr, v_st, st_c);
        let st_s = st.as_slice();
        let bvh = &idx_ref.bvh;
        let (idx, dist) = core_table_within_radius_geodesic_indexed(st_s, bvh, lat, lon, radius_m);
        return Ok((PyArray1::from_vec(py, idx), PyArray1::from_vec(py, dist)));
    }
    let (ec_arr, v_ec, ec_c) = extract_table_2d::<3>(ecef, "ecef")?;
    if v_st != v_ec {
        return Err(PyValueError::new_err(format!(
            "state length {v_st} does not match ecef length {v_ec}."
        )));
    }
    let st = borrow_or_copy_2d::<RHUMB_POINT_LEN>(&st_arr, v_st, st_c);
    let ec = borrow_or_copy_2d::<3>(&ec_arr, v_ec, ec_c);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    let st_s = st.as_slice();
    let ec_s = ec.as_slice();
    let (idx, dist) = maybe_detach(py, v_st, opts.parallel, opts.parallel_threshold, || {
        core_table_within_radius_geodesic(st_s, ec_s, lat, lon, radius_m, opts)
    });
    Ok((PyArray1::from_vec(py, idx), PyArray1::from_vec(py, dist)))
}

/// Fused streaming-ECEF binary-max-heap exact geodesic `nearest_k` query returning `(indices, distances)`.
#[pyfunction]
#[pyo3(signature = (state, ecef, lat, lon, k, parallel=true, parallel_threshold=1024, threads=None, index=None))]
#[allow(clippy::too_many_arguments)]
pub fn table_nearest_k_geodesic<'py>(
    py: Python<'py>,
    state: &Bound<'py, PyAny>,
    ecef: &Bound<'py, PyAny>,
    lat: f64,
    lon: f64,
    k: usize,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
    index: Option<PyRef<'_, EcefPointIndex>>,
) -> PyResult<IdxDistPair<'py>> {
    let (st_arr, v_st, st_c) = extract_table_2d::<RHUMB_POINT_LEN>(state, "state")?;
    if k == 0 || v_st == 0 {
        let (_, v_ec, _) = extract_table_2d::<3>(ecef, "ecef")?;
        if v_st != v_ec {
            return Err(PyValueError::new_err(format!(
                "state length {v_st} does not match ecef length {v_ec}."
            )));
        }
        return Ok((
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
        ));
    }
    if let Some(idx_ref) = index
        && idx_ref.bvh.n_total() == v_st
    {
        let st = borrow_or_copy_2d::<RHUMB_POINT_LEN>(&st_arr, v_st, st_c);
        let st_s = st.as_slice();
        let bvh = &idx_ref.bvh;
        let (idx, dist) = core_table_nearest_k_geodesic_indexed(st_s, bvh, lat, lon, k);
        return Ok((PyArray1::from_vec(py, idx), PyArray1::from_vec(py, dist)));
    }
    let (ec_arr, v_ec, ec_c) = extract_table_2d::<3>(ecef, "ecef")?;
    if v_st != v_ec {
        return Err(PyValueError::new_err(format!(
            "state length {v_st} does not match ecef length {v_ec}."
        )));
    }
    let st = borrow_or_copy_2d::<RHUMB_POINT_LEN>(&st_arr, v_st, st_c);
    let ec = borrow_or_copy_2d::<3>(&ec_arr, v_ec, ec_c);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    let st_s = st.as_slice();
    let ec_s = ec.as_slice();
    let (idx, dist) = maybe_detach(py, v_st, opts.parallel, opts.parallel_threshold, || {
        core_table_nearest_k_geodesic(st_s, ec_s, lat, lon, k, opts)
    });
    Ok((PyArray1::from_vec(py, idx), PyArray1::from_vec(py, dist)))
}

/// Prolate-Spheroid / Schur-Bow ECEF prefilter for `rhumb_nearest_on_path`.
///
/// Returns `(cand_q, cand_leg)` `intp` index arrays of all unpruned `(query, leg)` candidates.
#[pyfunction]
#[pyo3(signature = (lats, lons, q_lats, q_lons, parallel=true, parallel_threshold=2048, threads=None))]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_nearest_on_path<'py>(
    py: Python<'py>,
    lats: &Bound<'py, PyAny>,
    lons: &Bound<'py, PyAny>,
    q_lats: &Bound<'py, PyAny>,
    q_lons: &Bound<'py, PyAny>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<IdxPair<'py>> {
    let la_inp = FloatInput::from_py(py, lats)?;
    let lo_inp = FloatInput::from_py(py, lons)?;
    if la_inp.ndim() != 1 || lo_inp.ndim() != 1 || la_inp.shape() != lo_inp.shape() {
        return Err(PyValueError::new_err(format!(
            "lats and lons must be 1-D arrays of equal length, got {} and {}.",
            format_shape(la_inp.shape()),
            format_shape(lo_inp.shape()),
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
    let m = la_inp.shape()[0];
    let q_n = qla_inp.shape()[0];
    if m < 2 || q_n == 0 {
        return Ok((
            PyArray1::from_vec(py, Vec::new()),
            PyArray1::from_vec(py, Vec::new()),
        ));
    }
    let la = la_inp.materialize_f64(&[m], m, &[]);
    let lo = lo_inp.materialize_f64(&[m], m, &[]);
    let qla = qla_inp.materialize_f64(&[q_n], q_n, &[]);
    let qlo = qlo_inp.materialize_f64(&[q_n], q_n, &[]);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    let work = q_n.saturating_mul(m - 1);
    let la_s = la.as_slice();
    let lo_s = lo.as_slice();
    let qla_s = qla.as_slice();
    let qlo_s = qlo.as_slice();
    let (cq, cl) = maybe_detach(py, work, opts.parallel, opts.parallel_threshold, || {
        rhumb_nearest_on_path_prefilter(la_s, lo_s, qla_s, qlo_s, opts)
    });
    Ok((PyArray1::from_vec(py, cq), PyArray1::from_vec(py, cl)))
}
