//! PyO3 bindings for WGS84 rhumb scalars (`METH_FASTCALL`), SIMD batch, broadcast-hoisted
//! (`1 -> K`, `K -> 1`, `(M, 1) x (1, K)`), polyline, `cdist`, and symmetric `pdist` kernels.

#![allow(unsafe_code)]

use dromic_core::rhumb::batch::{
    rhumb_azimuth_1tok_f32, rhumb_azimuth_1tok_f64, rhumb_azimuth_batch_f32,
    rhumb_azimuth_batch_f64, rhumb_azimuth_kto1_f32, rhumb_azimuth_kto1_f64,
    rhumb_direct_1tok_const_azi_f32, rhumb_direct_1tok_const_azi_f64, rhumb_direct_1tok_f32,
    rhumb_direct_1tok_f64, rhumb_direct_batch_f32, rhumb_direct_batch_f64, rhumb_distance_1tok_f32,
    rhumb_distance_1tok_f64, rhumb_distance_batch_f32, rhumb_distance_batch_f64,
    rhumb_distance_kto1_f32, rhumb_distance_kto1_f64, rhumb_inverse_1tok_f32,
    rhumb_inverse_1tok_f64, rhumb_inverse_batch_f32, rhumb_inverse_batch_f64,
    rhumb_inverse_kto1_f32, rhumb_inverse_kto1_f64,
};
use dromic_core::rhumb::matrix::{
    rhumb_cdist_azimuth_f64, rhumb_cdist_f64, rhumb_cdist_inverse_f64, rhumb_leg_lengths_f32,
    rhumb_leg_lengths_f64, rhumb_path_length_f32, rhumb_path_length_f64, rhumb_pdist_condensed_f64,
    rhumb_pdist_square_f64,
};
use dromic_core::rhumb::polygon::rhumb_polygon_area_perimeter as core_rhumb_polygon_wgs84;
use dromic_core::rhumb::scalar::{
    rhumb_azimuth_scalar as core_azi_scalar, rhumb_direct_scalar as core_dir_scalar,
    rhumb_distance_scalar as core_dist_scalar, rhumb_inverse_scalar as core_inv_scalar,
};
use numpy::{PyArray1, PyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::array::{
    F64ArrayPair, FloatInput, Matched4, OutBuf, alloc_f64_1d, alloc_f64_dyn, broadcast_shape4,
    default_exec_opts, extract_coords_2d, format_shape, inspect_4_fast, make_exec_opts,
    maybe_detach, out_1d_as_slice_mut, slice_byte_range, try_out1_1d_disjoint,
    try_out2_1d_disjoint, typed_byte_bounds, validate_out1, validate_out2,
};

// ---------------------------------------------------------------------------
// Zero-overhead METH_FASTCALL WGS84 scalar functions
// ---------------------------------------------------------------------------

/// Direct WGS84 scalar inverse rhumb `(azi, s12)`.
#[pyfunction]
#[inline]
pub fn rhumb_inverse_scalar(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> (f64, f64) {
    core_inv_scalar(lat1, lon1, lat2, lon2)
}

/// Direct WGS84 scalar direct rhumb `(lat2, lon2)`.
#[pyfunction]
#[inline]
pub fn rhumb_direct_scalar(lat1: f64, lon1: f64, azi: f64, s12: f64) -> (f64, f64) {
    core_dir_scalar(lat1, lon1, azi, s12)
}

/// Direct WGS84 scalar distance-only rhumb `s12` (meters).
#[pyfunction]
#[inline]
pub fn rhumb_distance_scalar(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    core_dist_scalar(lat1, lon1, lat2, lon2)
}

/// Direct WGS84 scalar azimuth-only rhumb `azi` (degrees in `[0, 360)`).
#[pyfunction]
#[inline]
pub fn rhumb_azimuth_scalar(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    core_azi_scalar(lat1, lon1, lat2, lon2)
}

// ---------------------------------------------------------------------------
// Single-call WGS84 batch / broadcast-hoisted / f32-widening / alias-safe out=
// ---------------------------------------------------------------------------

#[inline]
fn run_wgs84_inv_general<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    opts: dromic_core::pool::ExecOpts,
) -> PyResult<F64ArrayPair<'py>> {
    let ia = FloatInput::from_py(py, lat1)?;
    let ib = FloatInput::from_py(py, lon1)?;
    let ic = FloatInput::from_py(py, lat2)?;
    let id = FloatInput::from_py(py, lon2)?;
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

    // Matched C-contiguous f32 widening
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
                rhumb_inverse_batch_f32(ra, rb, rc, rd, so0, so1, opts);
            });
        }
        return Ok((o0, o1));
    }

    // Hoisted 1 -> K
    if n >= 2 && ia.is_constant() && ib.is_constant() {
        let la1_s = ia.first_f64();
        let lo1_s = ib.first_f64();
        if ic.shape() == out_shape
            && id.shape() == out_shape
            && ic.is_f32()
            && id.is_f32()
            && ic.is_c_contiguous()
            && id.is_c_contiguous()
        {
            let sc = ic.borrow_or_copy_f32(n, &out_bounds);
            let sd = id.borrow_or_copy_f32(n, &out_bounds);
            {
                let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
                let so0 = ob0.as_mut_slice();
                let so1 = ob1.as_mut_slice();
                let (rc, rd) = (sc.as_slice(), sd.as_slice());
                maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                    rhumb_inverse_1tok_f32(la1_s, lo1_s, rc, rd, so0, so1, opts);
                });
            }
            return Ok((o0, o1));
        }
        let sc = ic.materialize_f64(&out_shape, n, &out_bounds);
        let sd = id.materialize_f64(&out_shape, n, &out_bounds);
        {
            let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
            let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
            let so0 = ob0.as_mut_slice();
            let so1 = ob1.as_mut_slice();
            let (rc, rd) = (sc.as_slice(), sd.as_slice());
            maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                rhumb_inverse_1tok_f64(la1_s, lo1_s, rc, rd, so0, so1, opts);
            });
        }
        return Ok((o0, o1));
    }

    // Hoisted K -> 1
    if n >= 2 && ic.is_constant() && id.is_constant() {
        let la2_s = ic.first_f64();
        let lo2_s = id.first_f64();
        if ia.shape() == out_shape
            && ib.shape() == out_shape
            && ia.is_f32()
            && ib.is_f32()
            && ia.is_c_contiguous()
            && ib.is_c_contiguous()
        {
            let sa = ia.borrow_or_copy_f32(n, &out_bounds);
            let sb = ib.borrow_or_copy_f32(n, &out_bounds);
            {
                let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
                let so0 = ob0.as_mut_slice();
                let so1 = ob1.as_mut_slice();
                let (ra, rb) = (sa.as_slice(), sb.as_slice());
                maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                    rhumb_inverse_kto1_f32(ra, rb, la2_s, lo2_s, so0, so1, opts);
                });
            }
            return Ok((o0, o1));
        }
        let sa = ia.materialize_f64(&out_shape, n, &out_bounds);
        let sb = ib.materialize_f64(&out_shape, n, &out_bounds);
        {
            let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
            let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
            let so0 = ob0.as_mut_slice();
            let so1 = ob1.as_mut_slice();
            let (ra, rb) = (sa.as_slice(), sb.as_slice());
            maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                rhumb_inverse_kto1_f64(ra, rb, la2_s, lo2_s, so0, so1, opts);
            });
        }
        return Ok((o0, o1));
    }

    // Hoisted (M, 1) x (1, K) via SoA vertex-hoisted cdist_inverse
    if out_shape.len() == 2 && out_shape[0] >= 2 && out_shape[1] >= 2 {
        let (m, k) = (out_shape[0], out_shape[1]);
        if let (Some(la1_m), Some(lo1_m), Some(la2_k), Some(lo2_k)) = (
            ia.extract_axis0_f64(m, &out_bounds),
            ib.extract_axis0_f64(m, &out_bounds),
            ic.extract_axis1_f64(k, &out_bounds),
            id.extract_axis1_f64(k, &out_bounds),
        ) {
            {
                let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
                let so0 = ob0.as_mut_slice();
                let so1 = ob1.as_mut_slice();
                let (a1, o1s, a2, o2s) = (
                    la1_m.as_slice(),
                    lo1_m.as_slice(),
                    la2_k.as_slice(),
                    lo2_k.as_slice(),
                );
                maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                    rhumb_cdist_inverse_f64(a1, o1s, a2, o2s, so0, so1, opts);
                });
            }
            return Ok((o0, o1));
        }
    }

    // General N-D / strided / mixed-dtype path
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
            rhumb_inverse_batch_f64(ra, rb, rc, rd, so0, so1, opts);
        });
    }
    Ok((o0, o1))
}

/// Zero-overhead 4-arg `METH_FASTCALL` WGS84 inverse entry point for default-config ndarrays.
/// Handles 1-D `f64`/`f32`, 0-D ndarrays (returning Python `(float, float)`), and N-D broadcast.
#[pyfunction]
pub fn _rhumb_inverse_fast<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let opts = default_exec_opts();
    match inspect_4_fast(py, lat1, lon1, lat2, lon2) {
        Matched4::F64(sa, sb, sc, sd) => {
            let n = sa.len();
            let o0 = alloc_f64_1d(py, n);
            let o1 = alloc_f64_1d(py, n);
            if n > 0 {
                let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                let so1 = unsafe { out_1d_as_slice_mut(&o1, n) };
                maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                    rhumb_inverse_batch_f64(sa, sb, sc, sd, so0, so1, opts);
                });
            }
            Ok((o0, o1).into_pyobject(py)?.into_any())
        }
        Matched4::F32(sa, sb, sc, sd) => {
            let n = sa.len();
            let o0 = alloc_f64_1d(py, n);
            let o1 = alloc_f64_1d(py, n);
            if n > 0 {
                let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                let so1 = unsafe { out_1d_as_slice_mut(&o1, n) };
                maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                    rhumb_inverse_batch_f32(sa, sb, sc, sd, so0, so1, opts);
                });
            }
            Ok((o0, o1).into_pyobject(py)?.into_any())
        }
        Matched4::AllZeroD(a, b, c, d) => {
            let (az, s) = core_inv_scalar(a, b, c, d);
            Ok((az, s).into_pyobject(py)?.into_any())
        }
        Matched4::Fallback => {
            let (o0, o1) = run_wgs84_inv_general(py, lat1, lon1, lat2, lon2, None, opts)?;
            if numpy::PyUntypedArrayMethods::ndim(&o0) == 0 {
                let az = unsafe { numpy::PyArrayMethods::data(&o0).read_unaligned() };
                let s = unsafe { numpy::PyArrayMethods::data(&o1).read_unaligned() };
                return Ok((az, s).into_pyobject(py)?.into_any());
            }
            Ok((o0, o1).into_pyobject(py)?.into_any())
        }
    }
}

/// WGS84 inverse rhumb batch `(azi, s12)`.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_inverse_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayPair<'py>> {
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    match inspect_4_fast(py, lat1, lon1, lat2, lon2) {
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
                            rhumb_inverse_batch_f64(sa, sb, sc, sd, so0, so1, opts);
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
                                rhumb_inverse_batch_f64(sa, sb, sc, sd, so0, so1, opts);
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
                            rhumb_inverse_batch_f32(sa, sb, sc, sd, so0, so1, opts);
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
                                rhumb_inverse_batch_f32(sa, sb, sc, sd, so0, so1, opts);
                            });
                        }
                        return Ok((o0, o1));
                    }
                }
            }
        }
        Matched4::AllZeroD(_, _, _, _) | Matched4::Fallback => {}
    }

    run_wgs84_inv_general(py, lat1, lon1, lat2, lon2, out, opts)
}

#[inline]
fn run_wgs84_dir_general<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    azi: &Bound<'py, PyAny>,
    s12: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    opts: dromic_core::pool::ExecOpts,
) -> PyResult<F64ArrayPair<'py>> {
    let ia = FloatInput::from_py(py, lat1)?;
    let ib = FloatInput::from_py(py, lon1)?;
    let ic = FloatInput::from_py(py, azi)?;
    let id = FloatInput::from_py(py, s12)?;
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
                rhumb_direct_batch_f32(ra, rb, rc, rd, so0, so1, opts);
            });
        }
        return Ok((o0, o1));
    }

    // Hoisted 1 -> K direct (both constant-azimuth RhumbLine fast path and general azimuth fan-out)
    if n >= 2 && ia.is_constant() && ib.is_constant() {
        let la1_s = ia.first_f64();
        let lo1_s = ib.first_f64();
        if ic.is_constant() {
            let az_s = ic.first_f64();
            if id.shape() == out_shape && id.is_f32() && id.is_c_contiguous() {
                let sd = id.borrow_or_copy_f32(n, &out_bounds);
                {
                    let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                    let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
                    let so0 = ob0.as_mut_slice();
                    let so1 = ob1.as_mut_slice();
                    let rd = sd.as_slice();
                    maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                        rhumb_direct_1tok_const_azi_f32(la1_s, lo1_s, az_s, rd, so0, so1, opts);
                    });
                }
                return Ok((o0, o1));
            }
            let sd = id.materialize_f64(&out_shape, n, &out_bounds);
            {
                let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
                let so0 = ob0.as_mut_slice();
                let so1 = ob1.as_mut_slice();
                let rd = sd.as_slice();
                maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                    rhumb_direct_1tok_const_azi_f64(la1_s, lo1_s, az_s, rd, so0, so1, opts);
                });
            }
            return Ok((o0, o1));
        }
        if ic.shape() == out_shape
            && id.shape() == out_shape
            && ic.is_f32()
            && id.is_f32()
            && ic.is_c_contiguous()
            && id.is_c_contiguous()
        {
            let sc = ic.borrow_or_copy_f32(n, &out_bounds);
            let sd = id.borrow_or_copy_f32(n, &out_bounds);
            {
                let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
                let so0 = ob0.as_mut_slice();
                let so1 = ob1.as_mut_slice();
                let (rc, rd) = (sc.as_slice(), sd.as_slice());
                maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                    rhumb_direct_1tok_f32(la1_s, lo1_s, rc, rd, so0, so1, opts);
                });
            }
            return Ok((o0, o1));
        }
        let sc = ic.materialize_f64(&out_shape, n, &out_bounds);
        let sd = id.materialize_f64(&out_shape, n, &out_bounds);
        {
            let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
            let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
            let so0 = ob0.as_mut_slice();
            let so1 = ob1.as_mut_slice();
            let (rc, rd) = (sc.as_slice(), sd.as_slice());
            maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                rhumb_direct_1tok_f64(la1_s, lo1_s, rc, rd, so0, so1, opts);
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
            rhumb_direct_batch_f64(ra, rb, rc, rd, so0, so1, opts);
        });
    }
    Ok((o0, o1))
}

/// Zero-overhead 4-arg `METH_FASTCALL` WGS84 direct entry point for default-config ndarrays.
#[pyfunction]
pub fn _rhumb_direct_fast<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    azi: &Bound<'py, PyAny>,
    s12: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let opts = default_exec_opts();
    match inspect_4_fast(py, lat1, lon1, azi, s12) {
        Matched4::F64(sa, sb, sc, sd) => {
            let n = sa.len();
            let o0 = alloc_f64_1d(py, n);
            let o1 = alloc_f64_1d(py, n);
            if n > 0 {
                let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                let so1 = unsafe { out_1d_as_slice_mut(&o1, n) };
                maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                    rhumb_direct_batch_f64(sa, sb, sc, sd, so0, so1, opts);
                });
            }
            Ok((o0, o1).into_pyobject(py)?.into_any())
        }
        Matched4::F32(sa, sb, sc, sd) => {
            let n = sa.len();
            let o0 = alloc_f64_1d(py, n);
            let o1 = alloc_f64_1d(py, n);
            if n > 0 {
                let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                let so1 = unsafe { out_1d_as_slice_mut(&o1, n) };
                maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                    rhumb_direct_batch_f32(sa, sb, sc, sd, so0, so1, opts);
                });
            }
            Ok((o0, o1).into_pyobject(py)?.into_any())
        }
        Matched4::AllZeroD(a, b, c, d) => {
            let (la2, lo2) = core_dir_scalar(a, b, c, d);
            Ok((la2, lo2).into_pyobject(py)?.into_any())
        }
        Matched4::Fallback => {
            let (o0, o1) = run_wgs84_dir_general(py, lat1, lon1, azi, s12, None, opts)?;
            if numpy::PyUntypedArrayMethods::ndim(&o0) == 0 {
                let la2 = unsafe { numpy::PyArrayMethods::data(&o0).read_unaligned() };
                let lo2 = unsafe { numpy::PyArrayMethods::data(&o1).read_unaligned() };
                return Ok((la2, lo2).into_pyobject(py)?.into_any());
            }
            Ok((o0, o1).into_pyobject(py)?.into_any())
        }
    }
}

/// WGS84 direct rhumb batch `(lat2, lon2)`.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, azi, s12, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_direct_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    azi: &Bound<'py, PyAny>,
    s12: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayPair<'py>> {
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    match inspect_4_fast(py, lat1, lon1, azi, s12) {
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
                            rhumb_direct_batch_f64(sa, sb, sc, sd, so0, so1, opts);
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
                                rhumb_direct_batch_f64(sa, sb, sc, sd, so0, so1, opts);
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
                            rhumb_direct_batch_f32(sa, sb, sc, sd, so0, so1, opts);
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
                                rhumb_direct_batch_f32(sa, sb, sc, sd, so0, so1, opts);
                            });
                        }
                        return Ok((o0, o1));
                    }
                }
            }
        }
        Matched4::AllZeroD(_, _, _, _) | Matched4::Fallback => {}
    }

    run_wgs84_dir_general(py, lat1, lon1, azi, s12, out, opts)
}

#[allow(clippy::too_many_arguments)]
fn run_wgs84_single_general<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    opts: dromic_core::pool::ExecOpts,
    is_azimuth: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let ia = FloatInput::from_py(py, lat1)?;
    let ib = FloatInput::from_py(py, lon1)?;
    let ic = FloatInput::from_py(py, lat2)?;
    let id = FloatInput::from_py(py, lon2)?;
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
                    rhumb_azimuth_batch_f32(ra, rb, rc, rd, so0, opts);
                } else {
                    rhumb_distance_batch_f32(ra, rb, rc, rd, so0, opts);
                }
            });
        }
        return Ok(o0);
    }

    if n >= 2 && ia.is_constant() && ib.is_constant() {
        let la1_s = ia.first_f64();
        let lo1_s = ib.first_f64();
        if ic.shape() == out_shape
            && id.shape() == out_shape
            && ic.is_f32()
            && id.is_f32()
            && ic.is_c_contiguous()
            && id.is_c_contiguous()
        {
            let sc = ic.borrow_or_copy_f32(n, &out_bounds);
            let sd = id.borrow_or_copy_f32(n, &out_bounds);
            {
                let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                let so0 = ob0.as_mut_slice();
                let (rc, rd) = (sc.as_slice(), sd.as_slice());
                maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                    if is_azimuth {
                        rhumb_azimuth_1tok_f32(la1_s, lo1_s, rc, rd, so0, opts);
                    } else {
                        rhumb_distance_1tok_f32(la1_s, lo1_s, rc, rd, so0, opts);
                    }
                });
            }
            return Ok(o0);
        }
        let sc = ic.materialize_f64(&out_shape, n, &out_bounds);
        let sd = id.materialize_f64(&out_shape, n, &out_bounds);
        {
            let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
            let so0 = ob0.as_mut_slice();
            let (rc, rd) = (sc.as_slice(), sd.as_slice());
            maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                if is_azimuth {
                    rhumb_azimuth_1tok_f64(la1_s, lo1_s, rc, rd, so0, opts);
                } else {
                    rhumb_distance_1tok_f64(la1_s, lo1_s, rc, rd, so0, opts);
                }
            });
        }
        return Ok(o0);
    }

    if n >= 2 && ic.is_constant() && id.is_constant() {
        let la2_s = ic.first_f64();
        let lo2_s = id.first_f64();
        if ia.shape() == out_shape
            && ib.shape() == out_shape
            && ia.is_f32()
            && ib.is_f32()
            && ia.is_c_contiguous()
            && ib.is_c_contiguous()
        {
            let sa = ia.borrow_or_copy_f32(n, &out_bounds);
            let sb = ib.borrow_or_copy_f32(n, &out_bounds);
            {
                let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                let so0 = ob0.as_mut_slice();
                let (ra, rb) = (sa.as_slice(), sb.as_slice());
                maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                    if is_azimuth {
                        rhumb_azimuth_kto1_f32(ra, rb, la2_s, lo2_s, so0, opts);
                    } else {
                        rhumb_distance_kto1_f32(ra, rb, la2_s, lo2_s, so0, opts);
                    }
                });
            }
            return Ok(o0);
        }
        let sa = ia.materialize_f64(&out_shape, n, &out_bounds);
        let sb = ib.materialize_f64(&out_shape, n, &out_bounds);
        {
            let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
            let so0 = ob0.as_mut_slice();
            let (ra, rb) = (sa.as_slice(), sb.as_slice());
            maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                if is_azimuth {
                    rhumb_azimuth_kto1_f64(ra, rb, la2_s, lo2_s, so0, opts);
                } else {
                    rhumb_distance_kto1_f64(ra, rb, la2_s, lo2_s, so0, opts);
                }
            });
        }
        return Ok(o0);
    }

    if out_shape.len() == 2 && out_shape[0] >= 2 && out_shape[1] >= 2 {
        let (m, k) = (out_shape[0], out_shape[1]);
        if let (Some(la1_m), Some(lo1_m), Some(la2_k), Some(lo2_k)) = (
            ia.extract_axis0_f64(m, &out_bounds),
            ib.extract_axis0_f64(m, &out_bounds),
            ic.extract_axis1_f64(k, &out_bounds),
            id.extract_axis1_f64(k, &out_bounds),
        ) {
            {
                let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                let so0 = ob0.as_mut_slice();
                let (a1, o1s, a2, o2s) = (
                    la1_m.as_slice(),
                    lo1_m.as_slice(),
                    la2_k.as_slice(),
                    lo2_k.as_slice(),
                );
                maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                    if is_azimuth {
                        rhumb_cdist_azimuth_f64(a1, o1s, a2, o2s, so0, opts);
                    } else {
                        rhumb_cdist_f64(a1, o1s, a2, o2s, so0, opts);
                    }
                });
            }
            return Ok(o0);
        }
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
                rhumb_azimuth_batch_f64(ra, rb, rc, rd, so0, opts);
            } else {
                rhumb_distance_batch_f64(ra, rb, rc, rd, so0, opts);
            }
        });
    }
    Ok(o0)
}

#[inline]
fn run_wgs84_single_fast<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    is_azimuth: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let opts = default_exec_opts();
    match inspect_4_fast(py, lat1, lon1, lat2, lon2) {
        Matched4::F64(sa, sb, sc, sd) => {
            let n = sa.len();
            let o0 = alloc_f64_1d(py, n);
            if n > 0 {
                let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                    if is_azimuth {
                        rhumb_azimuth_batch_f64(sa, sb, sc, sd, so0, opts);
                    } else {
                        rhumb_distance_batch_f64(sa, sb, sc, sd, so0, opts);
                    }
                });
            }
            Ok(o0.into_any())
        }
        Matched4::F32(sa, sb, sc, sd) => {
            let n = sa.len();
            let o0 = alloc_f64_1d(py, n);
            if n > 0 {
                let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                    if is_azimuth {
                        rhumb_azimuth_batch_f32(sa, sb, sc, sd, so0, opts);
                    } else {
                        rhumb_distance_batch_f32(sa, sb, sc, sd, so0, opts);
                    }
                });
            }
            Ok(o0.into_any())
        }
        Matched4::AllZeroD(a, b, c, d) => {
            let v = if is_azimuth {
                core_azi_scalar(a, b, c, d)
            } else {
                core_dist_scalar(a, b, c, d)
            };
            Ok(v.into_pyobject(py)?.into_any())
        }
        Matched4::Fallback => {
            let o0 = run_wgs84_single_general(py, lat1, lon1, lat2, lon2, None, opts, is_azimuth)?;
            if numpy::PyUntypedArrayMethods::ndim(&o0) == 0 {
                let v = unsafe { numpy::PyArrayMethods::data(&o0).read_unaligned() };
                return Ok(v.into_pyobject(py)?.into_any());
            }
            Ok(o0.into_any())
        }
    }
}

/// Zero-overhead 4-arg `METH_FASTCALL` WGS84 distance entry point for default-config ndarrays.
#[pyfunction]
pub fn _rhumb_distance_fast<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    run_wgs84_single_fast(py, lat1, lon1, lat2, lon2, false)
}

/// Zero-overhead 4-arg `METH_FASTCALL` WGS84 azimuth entry point for default-config ndarrays.
#[pyfunction]
pub fn _rhumb_azimuth_fast<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    run_wgs84_single_fast(py, lat1, lon1, lat2, lon2, true)
}

#[allow(clippy::too_many_arguments)]
fn run_wgs84_single_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
    is_azimuth: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    match inspect_4_fast(py, lat1, lon1, lat2, lon2) {
        Matched4::F64(sa, sb, sc, sd) => {
            let n = sa.len();
            match out {
                None => {
                    let o0 = alloc_f64_1d(py, n);
                    if n > 0 {
                        let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                        maybe_detach(py, n, opts.parallel, opts.parallel_threshold, || {
                            if is_azimuth {
                                rhumb_azimuth_batch_f64(sa, sb, sc, sd, so0, opts);
                            } else {
                                rhumb_distance_batch_f64(sa, sb, sc, sd, so0, opts);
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
                                    rhumb_azimuth_batch_f64(sa, sb, sc, sd, so0, opts);
                                } else {
                                    rhumb_distance_batch_f64(sa, sb, sc, sd, so0, opts);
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
                                rhumb_azimuth_batch_f32(sa, sb, sc, sd, so0, opts);
                            } else {
                                rhumb_distance_batch_f32(sa, sb, sc, sd, so0, opts);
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
                                    rhumb_azimuth_batch_f32(sa, sb, sc, sd, so0, opts);
                                } else {
                                    rhumb_distance_batch_f32(sa, sb, sc, sd, so0, opts);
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

    run_wgs84_single_general(py, lat1, lon1, lat2, lon2, out, opts, is_azimuth)
}

/// WGS84 distance-only rhumb batch `s12`.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_distance_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    run_wgs84_single_batch(
        py,
        lat1,
        lon1,
        lat2,
        lon2,
        out,
        threads,
        parallel,
        parallel_threshold,
        false,
    )
}

/// WGS84 azimuth-only rhumb batch `azi`.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn rhumb_azimuth_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    run_wgs84_single_batch(
        py,
        lat1,
        lon1,
        lat2,
        lon2,
        out,
        threads,
        parallel,
        parallel_threshold,
        true,
    )
}

// ---------------------------------------------------------------------------
// Vertex-hoisted polyline & pairwise matrix kernels
// ---------------------------------------------------------------------------

/// Vertex-hoisted WGS84 rhumb polyline leg lengths `(max(0, M - 1),)`.
#[pyfunction]
#[pyo3(signature = (lats, lons, parallel=true, parallel_threshold=2048, threads=None))]
pub fn rhumb_leg_lengths<'py>(
    py: Python<'py>,
    lats: &Bound<'py, PyAny>,
    lons: &Bound<'py, PyAny>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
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
        return Ok(alloc_f64_1d(py, 0));
    }
    let n_legs = m - 1;
    let out = alloc_f64_1d(py, n_legs);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    if la_inp.is_f32() && lo_inp.is_f32() && la_inp.is_c_contiguous() && lo_inp.is_c_contiguous() {
        let la32 = la_inp.borrow_or_copy_f32(m, &[]);
        let lo32 = lo_inp.borrow_or_copy_f32(m, &[]);
        let out_s = unsafe { out_1d_as_slice_mut(&out, n_legs) };
        let (ra, ro) = (la32.as_slice(), lo32.as_slice());
        maybe_detach(py, n_legs, opts.parallel, opts.parallel_threshold, || {
            rhumb_leg_lengths_f32(ra, ro, out_s, opts);
        });
        return Ok(out);
    }
    let la = la_inp.materialize_f64(&[m], m, &[]);
    let lo = lo_inp.materialize_f64(&[m], m, &[]);
    let out_s = unsafe { out_1d_as_slice_mut(&out, n_legs) };
    let (ra, ro) = (la.as_slice(), lo.as_slice());
    maybe_detach(py, n_legs, opts.parallel, opts.parallel_threshold, || {
        rhumb_leg_lengths_f64(ra, ro, out_s, opts);
    });
    Ok(out)
}

/// Vertex-hoisted Neumaier-compensated WGS84 rhumb polyline total path length (meters).
#[pyfunction]
#[pyo3(signature = (lats, lons, parallel=true, parallel_threshold=2048, threads=None))]
pub fn rhumb_path_length(
    py: Python<'_>,
    lats: &Bound<'_, PyAny>,
    lons: &Bound<'_, PyAny>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<f64> {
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
        return Ok(0.0);
    }
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    if la_inp.is_f32() && lo_inp.is_f32() && la_inp.is_c_contiguous() && lo_inp.is_c_contiguous() {
        let la32 = la_inp.borrow_or_copy_f32(m, &[]);
        let lo32 = lo_inp.borrow_or_copy_f32(m, &[]);
        let (ra, ro) = (la32.as_slice(), lo32.as_slice());
        let total = maybe_detach(py, m - 1, opts.parallel, opts.parallel_threshold, || {
            rhumb_path_length_f32(ra, ro, opts)
        });
        return Ok(if total == 0.0 { 0.0 } else { total });
    }
    let la = la_inp.materialize_f64(&[m], m, &[]);
    let lo = lo_inp.materialize_f64(&[m], m, &[]);
    let (ra, ro) = (la.as_slice(), lo.as_slice());
    let total = maybe_detach(py, m - 1, opts.parallel, opts.parallel_threshold, || {
        rhumb_path_length_f64(ra, ro, opts)
    });
    Ok(if total == 0.0 { 0.0 } else { total })
}

/// Pairwise `(M, N)` WGS84 rhumb distance matrix between `(M, 2)` and `(N, 2)` point arrays.
#[pyfunction]
#[pyo3(signature = (pts1, pts2, out=None, parallel=true, parallel_threshold=2048, threads=None))]
pub fn rhumb_cdist<'py>(
    py: Python<'py>,
    pts1: &Bound<'py, PyAny>,
    pts2: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    // Extract copies BEFORE acquiring mutable ref to `out` (100% alias-safe)
    let (la1, lo1) = extract_coords_2d(py, pts1, "pts1")?;
    let (la2, lo2) = extract_coords_2d(py, pts2, "pts2")?;
    let m = la1.len();
    let n = la2.len();
    let expected_shape = [m, n];
    let out_arr = match out {
        Some(o) => validate_out1(py, o, &expected_shape)?,
        None => alloc_f64_dyn(py, &expected_shape),
    };
    let total = m.saturating_mul(n);
    if total == 0 {
        return Ok(out_arr);
    }
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    {
        let mut out_buf = unsafe { OutBuf::from_dyn(&out_arr, total) };
        let out_s = out_buf.as_mut_slice();
        maybe_detach(py, total, opts.parallel, opts.parallel_threshold, || {
            rhumb_cdist_f64(&la1, &lo1, &la2, &lo2, out_s, opts);
        });
    }
    Ok(out_arr)
}

/// Symmetric pairwise WGS84 rhumb distances within `(M, 2)` point array (`condensed` or square).
#[pyfunction]
#[pyo3(signature = (pts, condensed=false, out=None, parallel=true, parallel_threshold=2048, threads=None))]
pub fn rhumb_pdist<'py>(
    py: Python<'py>,
    pts: &Bound<'py, PyAny>,
    condensed: bool,
    out: Option<&Bound<'py, PyAny>>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (la, lo) = extract_coords_2d(py, pts, "pts")?;
    let m = la.len();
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
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    {
        let mut out_buf = unsafe { OutBuf::from_dyn(&out_arr, out_len) };
        let out_s = out_buf.as_mut_slice();
        maybe_detach(py, k_pairs, opts.parallel, opts.parallel_threshold, || {
            if condensed {
                rhumb_pdist_condensed_f64(&la, &lo, out_s, opts);
            } else {
                rhumb_pdist_square_f64(&la, &lo, out_s, opts);
            }
        });
    }
    Ok(out_arr)
}

/// WGS84 rhumb polygon signed `(area_m2, perimeter_m)` using Karney (2024b).
#[pyfunction]
#[pyo3(signature = (lats, lons, polyline=false))]
pub fn rhumb_polygon_area_perimeter(
    py: Python<'_>,
    lats: &Bound<'_, PyAny>,
    lons: &Bound<'_, PyAny>,
    polyline: bool,
) -> PyResult<(f64, f64)> {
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
        || core_rhumb_polygon_wgs84(ra, ro, polyline),
    ))
}
