//! PyO3 bindings for arbitrary-ellipsoid (`EllipsoidParams`, 29-f64 ABI) scalar & SIMD batch kernels.

#![allow(unsafe_code)]

use dromic_core::ellipsoid::{
    EllipsoidParams, pack_ellipsoid_params as core_pack_ellipsoid_params,
};
use dromic_core::rhumb::batch::{
    rhumb_azimuth_ellipsoid_batch_f32, rhumb_azimuth_ellipsoid_batch_f64,
    rhumb_direct_ellipsoid_batch_f32, rhumb_direct_ellipsoid_batch_f64,
    rhumb_distance_ellipsoid_batch_f32, rhumb_distance_ellipsoid_batch_f64,
    rhumb_inverse_ellipsoid_batch_f32, rhumb_inverse_ellipsoid_batch_f64,
};
use dromic_core::rhumb::polygon::rhumb_polygon_area_perimeter_ellipsoid as core_rhumb_polygon_ell;
use dromic_core::rhumb::scalar::{
    rhumb_azimuth_ellipsoid_scalar as core_azi_ell_scalar,
    rhumb_direct_ellipsoid_scalar as core_dir_ell_scalar,
    rhumb_distance_ellipsoid_scalar as core_dist_ell_scalar,
    rhumb_inverse_ellipsoid_scalar as core_inv_ell_scalar,
};
use numpy::{PyArray1, PyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::array::{
    F64ArrayPair, FloatInput, Matched4, OutBuf, alloc_f64_1d, alloc_f64_dyn, broadcast_shape4,
    format_shape, inspect_4_fast, make_exec_opts, maybe_detach, out_1d_as_slice_mut,
    set_array_readonly, slice_byte_range, try_out1_1d_disjoint, try_out2_1d_disjoint,
    typed_byte_bounds, validate_out1, validate_out2, with_fixed_f64,
};

const ELLIPSOID_BUF_LEN: usize = 29;

fn extract_coeff6(obj: &Bound<'_, PyAny>) -> PyResult<[f64; 6]> {
    let vals: Vec<f64> = obj.extract()?;
    if vals.len() != 6 {
        return Err(PyValueError::new_err(
            "Auxiliary latitude coefficient tables must each have length 6.",
        ));
    }
    Ok([vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]])
}

#[inline]
pub(crate) fn extract_ellipsoid(ell_buf: &Bound<'_, PyAny>) -> PyResult<EllipsoidParams> {
    with_fixed_f64::<ELLIPSOID_BUF_LEN, _>(ell_buf, "ell_buf", |s| {
        EllipsoidParams::from_packed_29(s)
    })?
    .ok_or_else(|| PyValueError::new_err("ell_buf must have length 29."))
}

/// Pack ellipsoid parameters into a read-only 29-float64 buffer matching `dromic.numba`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn pack_ellipsoid_params<'py>(
    py: Python<'py>,
    a: f64,
    f: f64,
    e2: f64,
    rq: f64,
    is_sphere: bool,
    c_mu_phi: &Bound<'py, PyAny>,
    c_chi_phi: &Bound<'py, PyAny>,
    c_phi_mu: &Bound<'py, PyAny>,
    c_chi_mu: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let cm = extract_coeff6(c_mu_phi)?;
    let cc = extract_coeff6(c_chi_phi)?;
    let cp = extract_coeff6(c_phi_mu)?;
    let cx = extract_coeff6(c_chi_mu)?;
    let packed = core_pack_ellipsoid_params(a, f, e2, rq, is_sphere, cm, cc, cp, cx);
    let arr = PyArray1::from_slice(py, &packed);
    set_array_readonly(&arr);
    Ok(arr)
}

/// Direct scalar custom-ellipsoid inverse rhumb `(azi, s12)`.
#[pyfunction]
pub fn rhumb_inverse_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    ell_buf: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64)> {
    let ell = extract_ellipsoid(ell_buf)?;
    Ok(core_inv_ell_scalar(lat1, lon1, lat2, lon2, &ell))
}

/// Direct scalar custom-ellipsoid direct rhumb `(lat2, lon2)`.
#[pyfunction]
pub fn rhumb_direct_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    azi: f64,
    s12: f64,
    ell_buf: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64)> {
    let ell = extract_ellipsoid(ell_buf)?;
    Ok(core_dir_ell_scalar(lat1, lon1, azi, s12, &ell))
}

/// Direct scalar custom-ellipsoid distance-only rhumb `s12`.
#[pyfunction]
pub fn rhumb_distance_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    ell_buf: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let ell = extract_ellipsoid(ell_buf)?;
    Ok(core_dist_ell_scalar(lat1, lon1, lat2, lon2, &ell))
}

/// Direct scalar custom-ellipsoid azimuth-only rhumb `azi`.
#[pyfunction]
pub fn rhumb_azimuth_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    ell_buf: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let ell = extract_ellipsoid(ell_buf)?;
    Ok(core_azi_ell_scalar(lat1, lon1, lat2, lon2, &ell))
}

#[allow(clippy::too_many_arguments)]
fn run_ell_pair_batch<'py>(
    py: Python<'py>,
    a_obj: &Bound<'py, PyAny>,
    b_obj: &Bound<'py, PyAny>,
    c_obj: &Bound<'py, PyAny>,
    d_obj: &Bound<'py, PyAny>,
    ell_buf: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
    is_direct: bool,
) -> PyResult<F64ArrayPair<'py>> {
    let ell = extract_ellipsoid(ell_buf)?;
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    // Zero-overhead 1-D matched C-contiguous fast path (supports both no out= and disjoint out=)
    match inspect_4_fast(py, a_obj, b_obj, c_obj, d_obj) {
        Matched4::F64(sa, sb, sc, sd) => {
            let n = sa.len();
            match out {
                None => {
                    let o0 = alloc_f64_1d(py, n);
                    let o1 = alloc_f64_1d(py, n);
                    if n > 0 {
                        let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                        let so1 = unsafe { out_1d_as_slice_mut(&o1, n) };
                        maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                            if is_direct {
                                rhumb_direct_ellipsoid_batch_f64(
                                    sa, sb, sc, sd, &ell, so0, so1, opts,
                                );
                            } else {
                                rhumb_inverse_ellipsoid_batch_f64(
                                    sa, sb, sc, sd, &ell, so0, so1, opts,
                                );
                            }
                        });
                    }
                    return Ok(unsafe {
                        (
                            o0.into_any().cast_into_unchecked(),
                            o1.into_any().cast_into_unchecked(),
                        )
                    });
                }
                Some(out_obj) => {
                    let ranges = [
                        slice_byte_range(sa),
                        slice_byte_range(sb),
                        slice_byte_range(sc),
                        slice_byte_range(sd),
                    ];
                    if let Some((o0, p0, o1, p1)) = try_out2_1d_disjoint(py, out_obj, n, ranges) {
                        if n > 0 {
                            let so0 = unsafe { std::slice::from_raw_parts_mut(p0, n) };
                            let so1 = unsafe { std::slice::from_raw_parts_mut(p1, n) };
                            maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                                if is_direct {
                                    rhumb_direct_ellipsoid_batch_f64(
                                        sa, sb, sc, sd, &ell, so0, so1, opts,
                                    );
                                } else {
                                    rhumb_inverse_ellipsoid_batch_f64(
                                        sa, sb, sc, sd, &ell, so0, so1, opts,
                                    );
                                }
                            });
                        }
                        return Ok((o0, o1));
                    }
                }
            }
        }
        Matched4::F32(sa, sb, sc, sd) => {
            let n = sa.len();
            match out {
                None => {
                    let o0 = alloc_f64_1d(py, n);
                    let o1 = alloc_f64_1d(py, n);
                    if n > 0 {
                        let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                        let so1 = unsafe { out_1d_as_slice_mut(&o1, n) };
                        maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                            if is_direct {
                                rhumb_direct_ellipsoid_batch_f32(
                                    sa, sb, sc, sd, &ell, so0, so1, opts,
                                );
                            } else {
                                rhumb_inverse_ellipsoid_batch_f32(
                                    sa, sb, sc, sd, &ell, so0, so1, opts,
                                );
                            }
                        });
                    }
                    return Ok(unsafe {
                        (
                            o0.into_any().cast_into_unchecked(),
                            o1.into_any().cast_into_unchecked(),
                        )
                    });
                }
                Some(out_obj) => {
                    let ranges = [
                        slice_byte_range(sa),
                        slice_byte_range(sb),
                        slice_byte_range(sc),
                        slice_byte_range(sd),
                    ];
                    if let Some((o0, p0, o1, p1)) = try_out2_1d_disjoint(py, out_obj, n, ranges) {
                        if n > 0 {
                            let so0 = unsafe { std::slice::from_raw_parts_mut(p0, n) };
                            let so1 = unsafe { std::slice::from_raw_parts_mut(p1, n) };
                            maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                                if is_direct {
                                    rhumb_direct_ellipsoid_batch_f32(
                                        sa, sb, sc, sd, &ell, so0, so1, opts,
                                    );
                                } else {
                                    rhumb_inverse_ellipsoid_batch_f32(
                                        sa, sb, sc, sd, &ell, so0, so1, opts,
                                    );
                                }
                            });
                        }
                        return Ok((o0, o1));
                    }
                }
            }
        }
        Matched4::AllZeroD(_, _, _, _) | Matched4::Fallback => {}
    }

    let ia = FloatInput::from_py(py, a_obj)?;
    let ib = FloatInput::from_py(py, b_obj)?;
    let ic = FloatInput::from_py(py, c_obj)?;
    let id = FloatInput::from_py(py, d_obj)?;
    let (out_shape, n) = broadcast_shape4(ia.shape(), ib.shape(), ic.shape(), id.shape())?;

    let (o0, o1, user_out) = match out {
        Some(o) => {
            let (u0, u1) = validate_out2(py, o, &out_shape)?;
            (u0, u1, true)
        }
        None => (
            alloc_f64_dyn(py, &out_shape),
            alloc_f64_dyn(py, &out_shape),
            false,
        ),
    };
    if n == 0 {
        return Ok((o0, o1));
    }
    let out_bounds = if user_out {
        vec![typed_byte_bounds(&o0), typed_byte_bounds(&o1)]
    } else {
        Vec::new()
    };

    let same_shape = ia.shape() == out_shape
        && ib.shape() == out_shape
        && ic.shape() == out_shape
        && id.shape() == out_shape;
    if same_shape
        && ia.is_f32()
        && ib.is_f32()
        && ic.is_f32()
        && id.is_f32()
        && ia.is_c_contiguous()
        && ib.is_c_contiguous()
        && ic.is_c_contiguous()
        && id.is_c_contiguous()
    {
        let sa = ia.borrow_or_copy_f32(n, &out_bounds);
        let sb = ib.borrow_or_copy_f32(n, &out_bounds);
        let sc = ic.borrow_or_copy_f32(n, &out_bounds);
        let sd = id.borrow_or_copy_f32(n, &out_bounds);
        {
            let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
            let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
            let so0 = ob0.as_mut_slice();
            let so1 = ob1.as_mut_slice();
            let (ra, rb, rc, rd) = (sa.as_slice(), sb.as_slice(), sc.as_slice(), sd.as_slice());
            maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                if is_direct {
                    rhumb_direct_ellipsoid_batch_f32(ra, rb, rc, rd, &ell, so0, so1, opts);
                } else {
                    rhumb_inverse_ellipsoid_batch_f32(ra, rb, rc, rd, &ell, so0, so1, opts);
                }
            });
        }
        return Ok((o0, o1));
    }

    let sa = ia.materialize_f64(&out_shape, n, &out_bounds);
    let sb = ib.materialize_f64(&out_shape, n, &out_bounds);
    let sc = ic.materialize_f64(&out_shape, n, &out_bounds);
    let sd = id.materialize_f64(&out_shape, n, &out_bounds);
    {
        let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
        let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
        let so0 = ob0.as_mut_slice();
        let so1 = ob1.as_mut_slice();
        let (ra, rb, rc, rd) = (sa.as_slice(), sb.as_slice(), sc.as_slice(), sd.as_slice());
        maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
            if is_direct {
                rhumb_direct_ellipsoid_batch_f64(ra, rb, rc, rd, &ell, so0, so1, opts);
            } else {
                rhumb_inverse_ellipsoid_batch_f64(ra, rb, rc, rd, &ell, so0, so1, opts);
            }
        });
    }
    Ok((o0, o1))
}

#[allow(clippy::too_many_arguments)]
fn run_ell_single_batch<'py>(
    py: Python<'py>,
    a_obj: &Bound<'py, PyAny>,
    b_obj: &Bound<'py, PyAny>,
    c_obj: &Bound<'py, PyAny>,
    d_obj: &Bound<'py, PyAny>,
    ell_buf: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
    is_azimuth: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let ell = extract_ellipsoid(ell_buf)?;
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    match inspect_4_fast(py, a_obj, b_obj, c_obj, d_obj) {
        Matched4::F64(sa, sb, sc, sd) => {
            let n = sa.len();
            match out {
                None => {
                    let o0 = alloc_f64_1d(py, n);
                    if n > 0 {
                        let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                        maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                            if is_azimuth {
                                rhumb_azimuth_ellipsoid_batch_f64(sa, sb, sc, sd, &ell, so0, opts);
                            } else {
                                rhumb_distance_ellipsoid_batch_f64(sa, sb, sc, sd, &ell, so0, opts);
                            }
                        });
                    }
                    return Ok(unsafe { o0.into_any().cast_into_unchecked() });
                }
                Some(out_obj) => {
                    let ranges = [
                        slice_byte_range(sa),
                        slice_byte_range(sb),
                        slice_byte_range(sc),
                        slice_byte_range(sd),
                    ];
                    if let Some((o0, p0)) = try_out1_1d_disjoint(py, out_obj, n, ranges) {
                        if n > 0 {
                            let so0 = unsafe { std::slice::from_raw_parts_mut(p0, n) };
                            maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                                if is_azimuth {
                                    rhumb_azimuth_ellipsoid_batch_f64(
                                        sa, sb, sc, sd, &ell, so0, opts,
                                    );
                                } else {
                                    rhumb_distance_ellipsoid_batch_f64(
                                        sa, sb, sc, sd, &ell, so0, opts,
                                    );
                                }
                            });
                        }
                        return Ok(o0);
                    }
                }
            }
        }
        Matched4::F32(sa, sb, sc, sd) => {
            let n = sa.len();
            match out {
                None => {
                    let o0 = alloc_f64_1d(py, n);
                    if n > 0 {
                        let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                        maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                            if is_azimuth {
                                rhumb_azimuth_ellipsoid_batch_f32(sa, sb, sc, sd, &ell, so0, opts);
                            } else {
                                rhumb_distance_ellipsoid_batch_f32(sa, sb, sc, sd, &ell, so0, opts);
                            }
                        });
                    }
                    return Ok(unsafe { o0.into_any().cast_into_unchecked() });
                }
                Some(out_obj) => {
                    let ranges = [
                        slice_byte_range(sa),
                        slice_byte_range(sb),
                        slice_byte_range(sc),
                        slice_byte_range(sd),
                    ];
                    if let Some((o0, p0)) = try_out1_1d_disjoint(py, out_obj, n, ranges) {
                        if n > 0 {
                            let so0 = unsafe { std::slice::from_raw_parts_mut(p0, n) };
                            maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                                if is_azimuth {
                                    rhumb_azimuth_ellipsoid_batch_f32(
                                        sa, sb, sc, sd, &ell, so0, opts,
                                    );
                                } else {
                                    rhumb_distance_ellipsoid_batch_f32(
                                        sa, sb, sc, sd, &ell, so0, opts,
                                    );
                                }
                            });
                        }
                        return Ok(o0);
                    }
                }
            }
        }
        Matched4::AllZeroD(_, _, _, _) | Matched4::Fallback => {}
    }

    let ia = FloatInput::from_py(py, a_obj)?;
    let ib = FloatInput::from_py(py, b_obj)?;
    let ic = FloatInput::from_py(py, c_obj)?;
    let id = FloatInput::from_py(py, d_obj)?;
    let (out_shape, n) = broadcast_shape4(ia.shape(), ib.shape(), ic.shape(), id.shape())?;

    let (o0, user_out) = match out {
        Some(o) => (validate_out1(py, o, &out_shape)?, true),
        None => (alloc_f64_dyn(py, &out_shape), false),
    };
    if n == 0 {
        return Ok(o0);
    }
    let out_bounds = if user_out {
        vec![typed_byte_bounds(&o0)]
    } else {
        Vec::new()
    };

    let same_shape = ia.shape() == out_shape
        && ib.shape() == out_shape
        && ic.shape() == out_shape
        && id.shape() == out_shape;
    if same_shape
        && ia.is_f32()
        && ib.is_f32()
        && ic.is_f32()
        && id.is_f32()
        && ia.is_c_contiguous()
        && ib.is_c_contiguous()
        && ic.is_c_contiguous()
        && id.is_c_contiguous()
    {
        let sa = ia.borrow_or_copy_f32(n, &out_bounds);
        let sb = ib.borrow_or_copy_f32(n, &out_bounds);
        let sc = ic.borrow_or_copy_f32(n, &out_bounds);
        let sd = id.borrow_or_copy_f32(n, &out_bounds);
        {
            let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
            let so0 = ob0.as_mut_slice();
            let (ra, rb, rc, rd) = (sa.as_slice(), sb.as_slice(), sc.as_slice(), sd.as_slice());
            maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                if is_azimuth {
                    rhumb_azimuth_ellipsoid_batch_f32(ra, rb, rc, rd, &ell, so0, opts);
                } else {
                    rhumb_distance_ellipsoid_batch_f32(ra, rb, rc, rd, &ell, so0, opts);
                }
            });
        }
        return Ok(o0);
    }

    let sa = ia.materialize_f64(&out_shape, n, &out_bounds);
    let sb = ib.materialize_f64(&out_shape, n, &out_bounds);
    let sc = ic.materialize_f64(&out_shape, n, &out_bounds);
    let sd = id.materialize_f64(&out_shape, n, &out_bounds);
    {
        let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
        let so0 = ob0.as_mut_slice();
        let (ra, rb, rc, rd) = (sa.as_slice(), sb.as_slice(), sc.as_slice(), sd.as_slice());
        maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
            if is_azimuth {
                rhumb_azimuth_ellipsoid_batch_f64(ra, rb, rc, rd, &ell, so0, opts);
            } else {
                rhumb_distance_ellipsoid_batch_f64(ra, rb, rc, rd, &ell, so0, opts);
            }
        });
    }
    Ok(o0)
}

/// Custom-ellipsoid inverse rhumb batch `(azi, s12)`.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, ell_buf, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_inverse_ellipsoid_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    ell_buf: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayPair<'py>> {
    run_ell_pair_batch(
        py,
        lat1,
        lon1,
        lat2,
        lon2,
        ell_buf,
        out,
        threads,
        parallel,
        parallel_threshold,
        false,
    )
}

/// Custom-ellipsoid direct rhumb batch `(lat2, lon2)`.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, azi, s12, ell_buf, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_direct_ellipsoid_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    azi: &Bound<'py, PyAny>,
    s12: &Bound<'py, PyAny>,
    ell_buf: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayPair<'py>> {
    run_ell_pair_batch(
        py,
        lat1,
        lon1,
        azi,
        s12,
        ell_buf,
        out,
        threads,
        parallel,
        parallel_threshold,
        true,
    )
}

/// Custom-ellipsoid distance-only rhumb batch `s12`.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, ell_buf, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_distance_ellipsoid_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    ell_buf: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    run_ell_single_batch(
        py,
        lat1,
        lon1,
        lat2,
        lon2,
        ell_buf,
        out,
        threads,
        parallel,
        parallel_threshold,
        false,
    )
}

/// Custom-ellipsoid azimuth-only rhumb batch `azi`.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, ell_buf, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_azimuth_ellipsoid_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    ell_buf: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    run_ell_single_batch(
        py,
        lat1,
        lon1,
        lat2,
        lon2,
        ell_buf,
        out,
        threads,
        parallel,
        parallel_threshold,
        true,
    )
}

/// Custom-ellipsoid rhumb polygon signed `(area_m2, perimeter_m)` over packed 29-f64 buffer.
#[pyfunction]
#[pyo3(signature = (lats, lons, ell_buf, polyline=false))]
pub fn rhumb_polygon_area_perimeter_ellipsoid(
    py: Python<'_>,
    lats: &Bound<'_, PyAny>,
    lons: &Bound<'_, PyAny>,
    ell_buf: &Bound<'_, PyAny>,
    polyline: bool,
) -> PyResult<(f64, f64)> {
    let ell = extract_ellipsoid(ell_buf)?;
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
    if m <= 1 {
        return Ok((0.0, 0.0));
    }
    let la = la_inp.materialize_f64(&[m], m, &[]);
    let lo = lo_inp.materialize_f64(&[m], m, &[]);
    let (ra, ro) = (la.as_slice(), lo.as_slice());
    Ok(maybe_detach(
        py,
        m.saturating_mul(2),
        false,
        usize::MAX,
        || core_rhumb_polygon_ell(ra, ro, &ell, polyline),
    ))
}
