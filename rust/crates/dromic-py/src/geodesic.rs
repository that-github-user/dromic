//! PyO3 bindings for native Karney (2013) WGS84 & arbitrary-ellipsoid geodesic scalars
//! (`METH_FASTCALL`), SIMD + Rayon batches, broadcast-hoisted `1 -> K` / `K -> 1`,
//! `GeodesicLine`, `geodesic_intermediate`, `geodesic_polygon_area_perimeter`,
//! polylines (`leg_lengths`, `path_length`), `geodesic_cdist`, and symmetric `geodesic_pdist`.

#![allow(unsafe_code)]

use std::cell::RefCell;

use dromic_core::constants::{WGS84_A, WGS84_F};
use dromic_core::geodesic::batch::{
    geodesic_azimuth_1tok_ellipsoid_f32, geodesic_azimuth_1tok_ellipsoid_f64,
    geodesic_azimuth_1tok_f32, geodesic_azimuth_1tok_f64, geodesic_azimuth_batch_f32,
    geodesic_azimuth_batch_f64, geodesic_azimuth_ellipsoid_batch_f32,
    geodesic_azimuth_ellipsoid_batch_f64, geodesic_azimuth_kto1_ellipsoid_f32,
    geodesic_azimuth_kto1_ellipsoid_f64, geodesic_azimuth_kto1_f32, geodesic_azimuth_kto1_f64,
    geodesic_direct_1tok_ellipsoid_f32, geodesic_direct_1tok_ellipsoid_f64,
    geodesic_direct_1tok_f32, geodesic_direct_1tok_f64, geodesic_direct_batch_f32,
    geodesic_direct_batch_f64, geodesic_direct_ellipsoid_batch_f32,
    geodesic_direct_ellipsoid_batch_f64, geodesic_distance_1tok_ellipsoid_f32,
    geodesic_distance_1tok_ellipsoid_f64, geodesic_distance_1tok_f32, geodesic_distance_1tok_f64,
    geodesic_distance_batch_f32, geodesic_distance_batch_f64,
    geodesic_distance_ellipsoid_batch_f32, geodesic_distance_ellipsoid_batch_f64,
    geodesic_distance_kto1_ellipsoid_f32, geodesic_distance_kto1_ellipsoid_f64,
    geodesic_distance_kto1_f32, geodesic_distance_kto1_f64, geodesic_inverse_1tok_ellipsoid_f32,
    geodesic_inverse_1tok_ellipsoid_f64, geodesic_inverse_1tok_f32, geodesic_inverse_1tok_f64,
    geodesic_inverse_batch_f32, geodesic_inverse_batch_f64, geodesic_inverse_ellipsoid_batch_f32,
    geodesic_inverse_ellipsoid_batch_f64, geodesic_inverse_full_ellipsoid_f64,
    geodesic_inverse_full_wgs84_f64, geodesic_inverse_kto1_ellipsoid_f32,
    geodesic_inverse_kto1_ellipsoid_f64, geodesic_inverse_kto1_f32, geodesic_inverse_kto1_f64,
};
use dromic_core::geodesic::line::{
    GEOD_LINE_LEN, GeodLineState, geodesic_intermediate as core_geodesic_intermediate,
    geodesic_intermediate_ellipsoid as core_geodesic_intermediate_ellipsoid,
    geodesic_line_pos_packed_scalar as core_geod_line_pos_scalar,
    pack_geodesic_line as core_pack_geodesic_line,
    pack_geodesic_line_ellipsoid as core_pack_geodesic_line_ellipsoid,
    pack_geodesic_line_from_inverse as core_pack_geodesic_line_from_inverse,
    pack_geodesic_line_from_inverse_ellipsoid as core_pack_geodesic_line_from_inverse_ellipsoid,
};
use dromic_core::geodesic::matrix::{
    geodesic_cdist as core_geodesic_cdist,
    geodesic_cdist_ellipsoid_f64 as core_geodesic_cdist_ellipsoid,
    geodesic_leg_lengths_ellipsoid_f64, geodesic_leg_lengths_f32, geodesic_leg_lengths_f64,
    geodesic_path_length_ellipsoid_f64, geodesic_path_length_f32, geodesic_path_length_f64,
    geodesic_pdist_condensed as core_geodesic_pdist_condensed,
    geodesic_pdist_condensed_ellipsoid_f64 as core_geodesic_pdist_condensed_ellipsoid,
    geodesic_pdist_square as core_geodesic_pdist_square,
    geodesic_pdist_square_ellipsoid_f64 as core_geodesic_pdist_square_ellipsoid,
};
use dromic_core::geodesic::polygon::{
    geodesic_polygon_area_perimeter as core_polygon_wgs84,
    geodesic_polygon_area_perimeter_ellipsoid as core_polygon_ellipsoid,
};
use dromic_core::geodesic::scalar::{
    GeodesicEllipsoid, WGS84_GEOD, geodesic_azimuth_ellipsoid_scalar as core_azi_ell_scalar,
    geodesic_azimuth_scalar as core_azi_scalar,
    geodesic_direct_ellipsoid_scalar as core_dir_ell_scalar,
    geodesic_direct_scalar as core_dir_scalar,
    geodesic_distance_ellipsoid_scalar as core_dist_ell_scalar,
    geodesic_distance_scalar as core_dist_scalar,
    geodesic_inverse_ellipsoid_scalar as core_inv_ell_scalar,
    geodesic_inverse_full_ellipsoid_scalar as core_inv_full_ell_scalar,
    geodesic_inverse_full_scalar as core_inv_full_scalar,
    geodesic_inverse_scalar as core_inv_scalar,
};
use numpy::{PyArray1, PyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::array::{
    F64ArrayOctet, F64ArrayTriple, FloatInput, Matched4, OutBuf, alloc_f64_1d, alloc_f64_dyn,
    broadcast_shape4, default_geod_exec_opts, extract_coords_2d, extract_fixed_f64, format_shape,
    inspect_4_fast, make_exec_opts, maybe_detach, out_1d_as_slice_mut, out_as_slice_mut,
    set_array_readonly, slice_byte_range, try_out1_1d_disjoint, try_out3_1d_disjoint,
    typed_byte_bounds, validate_out1_geod, validate_out3, with_fixed_f64,
};

const ELLIPSOID_BUF_LEN: usize = 29;
type F64Array1Pair<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);
/// Full Karney (2013) differential inverse scalar tuple `(azi1, azi2, s12, a12, m12, M12, M21, S12)`.
pub type GeodInvFullScalar = (f64, f64, f64, f64, f64, f64, f64, f64);
/// Return tuple `(state_buf, s12, azi1, azi2)` from `pack_geodesic_line_from_inverse*`.
pub type GeodLineInvResult<'py> = (Bound<'py, PyArray1<f64>>, f64, f64, f64);

thread_local! {
    /// Tiny 2-slot thread-local cache avoiding `A3x`/`C3x`/`C4x` recomputation in custom-ellipsoid
    /// scalar loops (`~2 ns` hit cost, 100% free-threaded `Py_GIL_DISABLED` safe).
    static GEOD_ELL_CACHE: RefCell<[Option<(u64, u64, GeodesicEllipsoid)>; 2]> =
        const { RefCell::new([None, None]) };
}

#[inline]
fn get_or_build_geod_ell(a: f64, f: f64) -> PyResult<GeodesicEllipsoid> {
    if a == WGS84_A && f == WGS84_F {
        return Ok(WGS84_GEOD);
    }
    let ka = a.to_bits();
    let kf = f.to_bits();
    if let Some(hit) = GEOD_ELL_CACHE.with(|cell| {
        let slots = cell.borrow();
        if let Some((a0, f0, e0)) = slots[0]
            && a0 == ka
            && f0 == kf
        {
            return Some(e0);
        }
        if let Some((a1, f1, e1)) = slots[1]
            && a1 == ka
            && f1 == kf
        {
            return Some(e1);
        }
        None
    }) {
        return Ok(hit);
    }
    let built = GeodesicEllipsoid::new(a, f).map_err(PyValueError::new_err)?;
    GEOD_ELL_CACHE.with(|cell| {
        let mut slots = cell.borrow_mut();
        slots[1] = slots[0];
        slots[0] = Some((ka, kf, built));
    });
    Ok(built)
}

#[inline]
fn extract_geod_ellipsoid(ell_buf: &Bound<'_, PyAny>) -> PyResult<GeodesicEllipsoid> {
    let (a, f) = with_fixed_f64::<ELLIPSOID_BUF_LEN, _>(ell_buf, "ell_buf", |s| (s[0], s[1]))?;
    get_or_build_geod_ell(a, f)
}

// ---------------------------------------------------------------------------
// Direct METH_FASTCALL WGS84 & Custom-Ellipsoid Geodesic Scalars
// ---------------------------------------------------------------------------

/// Direct WGS84 scalar inverse geodesic `(azi1, azi2, s12)`.
#[pyfunction]
#[inline]
pub fn geodesic_inverse_scalar(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> (f64, f64, f64) {
    core_inv_scalar(lat1, lon1, lat2, lon2)
}

/// Direct WGS84 scalar direct geodesic `(lat2, lon2, azi2)`.
#[pyfunction]
#[inline]
pub fn geodesic_direct_scalar(lat1: f64, lon1: f64, azi1: f64, s12: f64) -> (f64, f64, f64) {
    core_dir_scalar(lat1, lon1, azi1, s12)
}

/// Direct WGS84 scalar distance-only geodesic `s12` (meters).
#[pyfunction]
#[inline]
pub fn geodesic_distance_scalar(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    core_dist_scalar(lat1, lon1, lat2, lon2)
}

/// Direct WGS84 scalar initial forward geodesic azimuth `azi1` (`[0, 360)`).
#[pyfunction]
#[inline]
pub fn geodesic_azimuth_scalar(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    core_azi_scalar(lat1, lon1, lat2, lon2)
}

/// Direct custom-ellipsoid scalar inverse geodesic `(azi1, azi2, s12)` over packed 29-f64 buffer.
#[pyfunction]
pub fn geodesic_inverse_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    ell_buf: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64)> {
    let ell = extract_geod_ellipsoid(ell_buf)?;
    Ok(core_inv_ell_scalar(lat1, lon1, lat2, lon2, &ell))
}

/// Direct custom-ellipsoid scalar direct geodesic `(lat2, lon2, azi2)` over packed 29-f64 buffer.
#[pyfunction]
pub fn geodesic_direct_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    azi1: f64,
    s12: f64,
    ell_buf: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64)> {
    let ell = extract_geod_ellipsoid(ell_buf)?;
    Ok(core_dir_ell_scalar(lat1, lon1, azi1, s12, &ell))
}

/// Direct custom-ellipsoid scalar distance-only geodesic `s12` (m) over packed 29-f64 buffer.
#[pyfunction]
pub fn geodesic_distance_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    ell_buf: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let ell = extract_geod_ellipsoid(ell_buf)?;
    Ok(core_dist_ell_scalar(lat1, lon1, lat2, lon2, &ell))
}

/// Direct custom-ellipsoid scalar initial azimuth `azi1` (`[0, 360)`) over packed 29-f64 buffer.
#[pyfunction]
pub fn geodesic_azimuth_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    ell_buf: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let ell = extract_geod_ellipsoid(ell_buf)?;
    Ok(core_azi_ell_scalar(lat1, lon1, lat2, lon2, &ell))
}

/// Direct WGS84 scalar full Karney differential inverse `(azi1, azi2, s12, a12, m12, M12, M21, S12)`.
#[pyfunction]
#[inline]
pub fn geodesic_inverse_full_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
) -> GeodInvFullScalar {
    core_inv_full_scalar(lat1, lon1, lat2, lon2)
}

/// Direct custom-ellipsoid scalar full Karney differential inverse
/// `(azi1, azi2, s12, a12, m12, M12, M21, S12)` over packed 29-f64 buffer.
#[pyfunction]
pub fn geodesic_inverse_full_ellipsoid_scalar(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    ell_buf: &Bound<'_, PyAny>,
) -> PyResult<GeodInvFullScalar> {
    let ell = extract_geod_ellipsoid(ell_buf)?;
    Ok(core_inv_full_ell_scalar(lat1, lon1, lat2, lon2, &ell))
}

// ---------------------------------------------------------------------------
// WGS84 Geodesic Batch / Broadcast-Hoisted / f32-Widening / Alias-Safe out=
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
) -> PyResult<F64ArrayTriple<'py>> {
    let ia = FloatInput::from_py(py, lat1)?;
    let ib = FloatInput::from_py(py, lon1)?;
    let ic = FloatInput::from_py(py, lat2)?;
    let id = FloatInput::from_py(py, lon2)?;
    let (out_shape, n) = broadcast_shape4(ia.shape(), ib.shape(), ic.shape(), id.shape())?;

    let (o0, o1, o2, user_out) = match out {
        Some(o) => {
            let (u0, u1, u2) = validate_out3(py, o, &out_shape)?;
            (u0, u1, u2, true)
        }
        None => (
            alloc_f64_dyn(py, &out_shape),
            alloc_f64_dyn(py, &out_shape),
            alloc_f64_dyn(py, &out_shape),
            false,
        ),
    };
    if n == 0 {
        return Ok((o0, o1, o2));
    }

    let out_bounds = if user_out {
        vec![
            typed_byte_bounds(&o0),
            typed_byte_bounds(&o1),
            typed_byte_bounds(&o2),
        ]
    } else {
        Vec::new()
    };

    // Broadcast-hoisted 1 -> K
    if ia.is_constant() && ib.is_constant() {
        let s_la1 = ia.first_f64();
        let s_lo1 = ib.first_f64();
        if ic.is_f32()
            && id.is_f32()
            && ic.shape() == out_shape.as_slice()
            && id.shape() == out_shape.as_slice()
            && ic.is_c_contiguous()
            && id.is_c_contiguous()
        {
            let sc = ic.borrow_or_copy_f32(n, &out_bounds);
            let sd = id.borrow_or_copy_f32(n, &out_bounds);
            {
                let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
                let mut ob2 = unsafe { OutBuf::from_dyn(&o2, n) };
                let (so0, so1, so2) = (ob0.as_mut_slice(), ob1.as_mut_slice(), ob2.as_mut_slice());
                let (rc, rd) = (sc.as_slice(), sd.as_slice());
                maybe_detach(
                    py,
                    n.saturating_mul(4),
                    opts.parallel,
                    opts.parallel_threshold,
                    || {
                        geodesic_inverse_1tok_f32(s_la1, s_lo1, rc, rd, so0, so1, so2, opts);
                    },
                );
            }
            return Ok((o0, o1, o2));
        }
        let sc = ic.materialize_f64(&out_shape, n, &out_bounds);
        let sd = id.materialize_f64(&out_shape, n, &out_bounds);
        {
            let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
            let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
            let mut ob2 = unsafe { OutBuf::from_dyn(&o2, n) };
            let (so0, so1, so2) = (ob0.as_mut_slice(), ob1.as_mut_slice(), ob2.as_mut_slice());
            let (rc, rd) = (sc.as_slice(), sd.as_slice());
            maybe_detach(
                py,
                n.saturating_mul(4),
                opts.parallel,
                opts.parallel_threshold,
                || {
                    geodesic_inverse_1tok_f64(s_la1, s_lo1, rc, rd, so0, so1, so2, opts);
                },
            );
        }
        return Ok((o0, o1, o2));
    }

    // Broadcast-hoisted K -> 1
    if ic.is_constant() && id.is_constant() {
        let s_la2 = ic.first_f64();
        let s_lo2 = id.first_f64();
        if ia.is_f32()
            && ib.is_f32()
            && ia.shape() == out_shape.as_slice()
            && ib.shape() == out_shape.as_slice()
            && ia.is_c_contiguous()
            && ib.is_c_contiguous()
        {
            let sa = ia.borrow_or_copy_f32(n, &out_bounds);
            let sb = ib.borrow_or_copy_f32(n, &out_bounds);
            {
                let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
                let mut ob2 = unsafe { OutBuf::from_dyn(&o2, n) };
                let (so0, so1, so2) = (ob0.as_mut_slice(), ob1.as_mut_slice(), ob2.as_mut_slice());
                let (ra, rb) = (sa.as_slice(), sb.as_slice());
                maybe_detach(
                    py,
                    n.saturating_mul(4),
                    opts.parallel,
                    opts.parallel_threshold,
                    || {
                        geodesic_inverse_kto1_f32(ra, rb, s_la2, s_lo2, so0, so1, so2, opts);
                    },
                );
            }
            return Ok((o0, o1, o2));
        }
        let sa = ia.materialize_f64(&out_shape, n, &out_bounds);
        let sb = ib.materialize_f64(&out_shape, n, &out_bounds);
        {
            let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
            let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
            let mut ob2 = unsafe { OutBuf::from_dyn(&o2, n) };
            let (so0, so1, so2) = (ob0.as_mut_slice(), ob1.as_mut_slice(), ob2.as_mut_slice());
            let (ra, rb) = (sa.as_slice(), sb.as_slice());
            maybe_detach(
                py,
                n.saturating_mul(4),
                opts.parallel,
                opts.parallel_threshold,
                || {
                    geodesic_inverse_kto1_f64(ra, rb, s_la2, s_lo2, so0, so1, so2, opts);
                },
            );
        }
        return Ok((o0, o1, o2));
    }

    if out_shape.len() == 2 {
        let m = out_shape[0];
        let k = out_shape[1];
        if let (Some(la_m), Some(lo_m), Some(la_k), Some(lo_k)) = (
            ia.extract_axis0_f64(m, &out_bounds),
            ib.extract_axis0_f64(m, &out_bounds),
            ic.extract_axis1_f64(k, &out_bounds),
            id.extract_axis1_f64(k, &out_bounds),
        ) {
            {
                let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
                let mut ob2 = unsafe { OutBuf::from_dyn(&o2, n) };
                let (so0, so1, so2) = (ob0.as_mut_slice(), ob1.as_mut_slice(), ob2.as_mut_slice());
                let (rla_m, rlo_m, rla_k, rlo_k) = (
                    la_m.as_slice(),
                    lo_m.as_slice(),
                    la_k.as_slice(),
                    lo_k.as_slice(),
                );
                maybe_detach(
                    py,
                    n.saturating_mul(4),
                    opts.parallel,
                    opts.parallel_threshold,
                    || {
                        for i in 0..m {
                            let lo = i * k;
                            let hi = lo + k;
                            geodesic_inverse_1tok_f64(
                                rla_m[i],
                                rlo_m[i],
                                rla_k,
                                rlo_k,
                                &mut so0[lo..hi],
                                &mut so1[lo..hi],
                                &mut so2[lo..hi],
                                opts,
                            );
                        }
                    },
                );
            }
            return Ok((o0, o1, o2));
        }
    }

    // Matched N-D C-contiguous f32 fast path
    if ia.is_f32()
        && ib.is_f32()
        && ic.is_f32()
        && id.is_f32()
        && ia.shape() == out_shape.as_slice()
        && ib.shape() == out_shape.as_slice()
        && ic.shape() == out_shape.as_slice()
        && id.shape() == out_shape.as_slice()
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
            let mut ob2 = unsafe { OutBuf::from_dyn(&o2, n) };
            let (so0, so1, so2) = (ob0.as_mut_slice(), ob1.as_mut_slice(), ob2.as_mut_slice());
            let (ra, rb, rc, rd) = (sa.as_slice(), sb.as_slice(), sc.as_slice(), sd.as_slice());
            maybe_detach(
                py,
                n.saturating_mul(4),
                opts.parallel,
                opts.parallel_threshold,
                || {
                    geodesic_inverse_batch_f32(ra, rb, rc, rd, so0, so1, so2, opts);
                },
            );
        }
        return Ok((o0, o1, o2));
    }

    let sa = ia.materialize_f64(&out_shape, n, &out_bounds);
    let sb = ib.materialize_f64(&out_shape, n, &out_bounds);
    let sc = ic.materialize_f64(&out_shape, n, &out_bounds);
    let sd = id.materialize_f64(&out_shape, n, &out_bounds);
    {
        let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
        let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
        let mut ob2 = unsafe { OutBuf::from_dyn(&o2, n) };
        let (so0, so1, so2) = (ob0.as_mut_slice(), ob1.as_mut_slice(), ob2.as_mut_slice());
        let (ra, rb, rc, rd) = (sa.as_slice(), sb.as_slice(), sc.as_slice(), sd.as_slice());
        maybe_detach(
            py,
            n.saturating_mul(4),
            opts.parallel,
            opts.parallel_threshold,
            || {
                geodesic_inverse_batch_f64(ra, rb, rc, rd, so0, so1, so2, opts);
            },
        );
    }
    Ok((o0, o1, o2))
}

/// Zero-overhead 4-arg METH_FASTCALL WGS84 inverse geodesic ndarray fast path.
/// Handles 1-D `f64`/`f32`, 0-D ndarrays (returning Python `(float, float, float)`), and N-D broadcast.
#[pyfunction]
pub fn _geodesic_inverse_fast<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let opts = default_geod_exec_opts();
    match inspect_4_fast(py, lat1, lon1, lat2, lon2) {
        Matched4::F64(sa, sb, sc, sd) => {
            let n = sa.len();
            let o0 = alloc_f64_1d(py, n);
            let o1 = alloc_f64_1d(py, n);
            let o2 = alloc_f64_1d(py, n);
            if n > 0 {
                let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                let so1 = unsafe { out_1d_as_slice_mut(&o1, n) };
                let so2 = unsafe { out_1d_as_slice_mut(&o2, n) };
                maybe_detach(
                    py,
                    n.saturating_mul(4),
                    opts.parallel,
                    opts.parallel_threshold,
                    || {
                        geodesic_inverse_batch_f64(sa, sb, sc, sd, so0, so1, so2, opts);
                    },
                );
            }
            Ok((o0, o1, o2).into_pyobject(py)?.into_any())
        }
        Matched4::F32(sa, sb, sc, sd) => {
            let n = sa.len();
            let o0 = alloc_f64_1d(py, n);
            let o1 = alloc_f64_1d(py, n);
            let o2 = alloc_f64_1d(py, n);
            if n > 0 {
                let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                let so1 = unsafe { out_1d_as_slice_mut(&o1, n) };
                let so2 = unsafe { out_1d_as_slice_mut(&o2, n) };
                maybe_detach(
                    py,
                    n.saturating_mul(4),
                    opts.parallel,
                    opts.parallel_threshold,
                    || {
                        geodesic_inverse_batch_f32(sa, sb, sc, sd, so0, so1, so2, opts);
                    },
                );
            }
            Ok((o0, o1, o2).into_pyobject(py)?.into_any())
        }
        Matched4::AllZeroD(a, b, c, d) => {
            let (az1, az2, s) = core_inv_scalar(a, b, c, d);
            Ok((az1, az2, s).into_pyobject(py)?.into_any())
        }
        Matched4::Fallback => {
            let (o0, o1, o2) = run_wgs84_inv_general(py, lat1, lon1, lat2, lon2, None, opts)?;
            if numpy::PyUntypedArrayMethods::ndim(&o0) == 0 {
                let az1 = unsafe { numpy::PyArrayMethods::data(&o0).read_unaligned() };
                let az2 = unsafe { numpy::PyArrayMethods::data(&o1).read_unaligned() };
                let s = unsafe { numpy::PyArrayMethods::data(&o2).read_unaligned() };
                return Ok((az1, az2, s).into_pyobject(py)?.into_any());
            }
            Ok((o0, o1, o2).into_pyobject(py)?.into_any())
        }
    }
}

/// General WGS84 inverse geodesic batch `(azi1, azi2, s12)` supporting `f32`, N-D broadcast, `out=`.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, out=None, threads=None, parallel=true, parallel_threshold=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_inverse_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayTriple<'py>> {
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    match inspect_4_fast(py, lat1, lon1, lat2, lon2) {
        Matched4::F64(sa, sb, sc, sd) => {
            let n = sa.len();
            match out {
                None => {
                    let o0 = alloc_f64_1d(py, n);
                    let o1 = alloc_f64_1d(py, n);
                    let o2 = alloc_f64_1d(py, n);
                    if n > 0 {
                        let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                        let so1 = unsafe { out_1d_as_slice_mut(&o1, n) };
                        let so2 = unsafe { out_1d_as_slice_mut(&o2, n) };
                        maybe_detach(
                            py,
                            n.saturating_mul(4),
                            opts.parallel,
                            opts.parallel_threshold,
                            || {
                                geodesic_inverse_batch_f64(sa, sb, sc, sd, so0, so1, so2, opts);
                            },
                        );
                    }
                    return Ok(unsafe {
                        (
                            o0.into_any().cast_into_unchecked(),
                            o1.into_any().cast_into_unchecked(),
                            o2.into_any().cast_into_unchecked(),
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
                    if let Some((o0, p0, o1, p1, o2, p2)) =
                        try_out3_1d_disjoint(py, out_obj, n, ranges)
                    {
                        if n > 0 {
                            let so0 = unsafe { std::slice::from_raw_parts_mut(p0, n) };
                            let so1 = unsafe { std::slice::from_raw_parts_mut(p1, n) };
                            let so2 = unsafe { std::slice::from_raw_parts_mut(p2, n) };
                            maybe_detach(
                                py,
                                n.saturating_mul(4),
                                opts.parallel,
                                opts.parallel_threshold,
                                || {
                                    geodesic_inverse_batch_f64(sa, sb, sc, sd, so0, so1, so2, opts);
                                },
                            );
                        }
                        return Ok((o0, o1, o2));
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
                    let o2 = alloc_f64_1d(py, n);
                    if n > 0 {
                        let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                        let so1 = unsafe { out_1d_as_slice_mut(&o1, n) };
                        let so2 = unsafe { out_1d_as_slice_mut(&o2, n) };
                        maybe_detach(
                            py,
                            n.saturating_mul(4),
                            opts.parallel,
                            opts.parallel_threshold,
                            || {
                                geodesic_inverse_batch_f32(sa, sb, sc, sd, so0, so1, so2, opts);
                            },
                        );
                    }
                    return Ok(unsafe {
                        (
                            o0.into_any().cast_into_unchecked(),
                            o1.into_any().cast_into_unchecked(),
                            o2.into_any().cast_into_unchecked(),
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
                    if let Some((o0, p0, o1, p1, o2, p2)) =
                        try_out3_1d_disjoint(py, out_obj, n, ranges)
                    {
                        if n > 0 {
                            let so0 = unsafe { std::slice::from_raw_parts_mut(p0, n) };
                            let so1 = unsafe { std::slice::from_raw_parts_mut(p1, n) };
                            let so2 = unsafe { std::slice::from_raw_parts_mut(p2, n) };
                            maybe_detach(
                                py,
                                n.saturating_mul(4),
                                opts.parallel,
                                opts.parallel_threshold,
                                || {
                                    geodesic_inverse_batch_f32(sa, sb, sc, sd, so0, so1, so2, opts);
                                },
                            );
                        }
                        return Ok((o0, o1, o2));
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
    azi1: &Bound<'py, PyAny>,
    s12: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    opts: dromic_core::pool::ExecOpts,
) -> PyResult<F64ArrayTriple<'py>> {
    let ia = FloatInput::from_py(py, lat1)?;
    let ib = FloatInput::from_py(py, lon1)?;
    let ic = FloatInput::from_py(py, azi1)?;
    let id = FloatInput::from_py(py, s12)?;
    let (out_shape, n) = broadcast_shape4(ia.shape(), ib.shape(), ic.shape(), id.shape())?;

    let (o0, o1, o2, user_out) = match out {
        Some(o) => {
            let (u0, u1, u2) = validate_out3(py, o, &out_shape)?;
            (u0, u1, u2, true)
        }
        None => (
            alloc_f64_dyn(py, &out_shape),
            alloc_f64_dyn(py, &out_shape),
            alloc_f64_dyn(py, &out_shape),
            false,
        ),
    };
    if n == 0 {
        return Ok((o0, o1, o2));
    }

    let out_bounds = if user_out {
        vec![
            typed_byte_bounds(&o0),
            typed_byte_bounds(&o1),
            typed_byte_bounds(&o2),
        ]
    } else {
        Vec::new()
    };

    // Broadcast-hoisted 1 -> K direct (constant origin, varying azi1/s12)
    if ia.is_constant() && ib.is_constant() {
        let s_la1 = ia.first_f64();
        let s_lo1 = ib.first_f64();
        if ic.is_f32()
            && id.is_f32()
            && ic.shape() == out_shape.as_slice()
            && id.shape() == out_shape.as_slice()
            && ic.is_c_contiguous()
            && id.is_c_contiguous()
        {
            let sc = ic.borrow_or_copy_f32(n, &out_bounds);
            let sd = id.borrow_or_copy_f32(n, &out_bounds);
            {
                let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
                let mut ob2 = unsafe { OutBuf::from_dyn(&o2, n) };
                let (so0, so1, so2) = (ob0.as_mut_slice(), ob1.as_mut_slice(), ob2.as_mut_slice());
                let (rc, rd) = (sc.as_slice(), sd.as_slice());
                maybe_detach(
                    py,
                    n.saturating_mul(4),
                    opts.parallel,
                    opts.parallel_threshold,
                    || {
                        geodesic_direct_1tok_f32(s_la1, s_lo1, rc, rd, so0, so1, so2, opts);
                    },
                );
            }
            return Ok((o0, o1, o2));
        }
        let sc = ic.materialize_f64(&out_shape, n, &out_bounds);
        let sd = id.materialize_f64(&out_shape, n, &out_bounds);
        {
            let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
            let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
            let mut ob2 = unsafe { OutBuf::from_dyn(&o2, n) };
            let (so0, so1, so2) = (ob0.as_mut_slice(), ob1.as_mut_slice(), ob2.as_mut_slice());
            let (rc, rd) = (sc.as_slice(), sd.as_slice());
            maybe_detach(
                py,
                n.saturating_mul(4),
                opts.parallel,
                opts.parallel_threshold,
                || {
                    geodesic_direct_1tok_f64(s_la1, s_lo1, rc, rd, so0, so1, so2, opts);
                },
            );
        }
        return Ok((o0, o1, o2));
    }

    if ia.is_f32()
        && ib.is_f32()
        && ic.is_f32()
        && id.is_f32()
        && ia.shape() == out_shape.as_slice()
        && ib.shape() == out_shape.as_slice()
        && ic.shape() == out_shape.as_slice()
        && id.shape() == out_shape.as_slice()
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
            let mut ob2 = unsafe { OutBuf::from_dyn(&o2, n) };
            let (so0, so1, so2) = (ob0.as_mut_slice(), ob1.as_mut_slice(), ob2.as_mut_slice());
            let (ra, rb, rc, rd) = (sa.as_slice(), sb.as_slice(), sc.as_slice(), sd.as_slice());
            maybe_detach(
                py,
                n.saturating_mul(4),
                opts.parallel,
                opts.parallel_threshold,
                || {
                    geodesic_direct_batch_f32(ra, rb, rc, rd, so0, so1, so2, opts);
                },
            );
        }
        return Ok((o0, o1, o2));
    }

    let sa = ia.materialize_f64(&out_shape, n, &out_bounds);
    let sb = ib.materialize_f64(&out_shape, n, &out_bounds);
    let sc = ic.materialize_f64(&out_shape, n, &out_bounds);
    let sd = id.materialize_f64(&out_shape, n, &out_bounds);
    {
        let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
        let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
        let mut ob2 = unsafe { OutBuf::from_dyn(&o2, n) };
        let (so0, so1, so2) = (ob0.as_mut_slice(), ob1.as_mut_slice(), ob2.as_mut_slice());
        let (ra, rb, rc, rd) = (sa.as_slice(), sb.as_slice(), sc.as_slice(), sd.as_slice());
        maybe_detach(
            py,
            n.saturating_mul(4),
            opts.parallel,
            opts.parallel_threshold,
            || {
                geodesic_direct_batch_f64(ra, rb, rc, rd, so0, so1, so2, opts);
            },
        );
    }
    Ok((o0, o1, o2))
}

/// Zero-overhead 4-arg METH_FASTCALL WGS84 direct geodesic ndarray fast path.
/// Handles 1-D `f64`/`f32`, 0-D ndarrays (returning Python `(float, float, float)`), and N-D broadcast.
#[pyfunction]
pub fn _geodesic_direct_fast<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    azi1: &Bound<'py, PyAny>,
    s12: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let opts = default_geod_exec_opts();
    match inspect_4_fast(py, lat1, lon1, azi1, s12) {
        Matched4::F64(sa, sb, sc, sd) => {
            let n = sa.len();
            let o0 = alloc_f64_1d(py, n);
            let o1 = alloc_f64_1d(py, n);
            let o2 = alloc_f64_1d(py, n);
            if n > 0 {
                let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                let so1 = unsafe { out_1d_as_slice_mut(&o1, n) };
                let so2 = unsafe { out_1d_as_slice_mut(&o2, n) };
                maybe_detach(
                    py,
                    n.saturating_mul(4),
                    opts.parallel,
                    opts.parallel_threshold,
                    || {
                        geodesic_direct_batch_f64(sa, sb, sc, sd, so0, so1, so2, opts);
                    },
                );
            }
            Ok((o0, o1, o2).into_pyobject(py)?.into_any())
        }
        Matched4::F32(sa, sb, sc, sd) => {
            let n = sa.len();
            let o0 = alloc_f64_1d(py, n);
            let o1 = alloc_f64_1d(py, n);
            let o2 = alloc_f64_1d(py, n);
            if n > 0 {
                let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                let so1 = unsafe { out_1d_as_slice_mut(&o1, n) };
                let so2 = unsafe { out_1d_as_slice_mut(&o2, n) };
                maybe_detach(
                    py,
                    n.saturating_mul(4),
                    opts.parallel,
                    opts.parallel_threshold,
                    || {
                        geodesic_direct_batch_f32(sa, sb, sc, sd, so0, so1, so2, opts);
                    },
                );
            }
            Ok((o0, o1, o2).into_pyobject(py)?.into_any())
        }
        Matched4::AllZeroD(a, b, c, d) => {
            let (la2, lo2, az2) = core_dir_scalar(a, b, c, d);
            Ok((la2, lo2, az2).into_pyobject(py)?.into_any())
        }
        Matched4::Fallback => {
            let (o0, o1, o2) = run_wgs84_dir_general(py, lat1, lon1, azi1, s12, None, opts)?;
            if numpy::PyUntypedArrayMethods::ndim(&o0) == 0 {
                let la2 = unsafe { numpy::PyArrayMethods::data(&o0).read_unaligned() };
                let lo2 = unsafe { numpy::PyArrayMethods::data(&o1).read_unaligned() };
                let az2 = unsafe { numpy::PyArrayMethods::data(&o2).read_unaligned() };
                return Ok((la2, lo2, az2).into_pyobject(py)?.into_any());
            }
            Ok((o0, o1, o2).into_pyobject(py)?.into_any())
        }
    }
}

/// General WGS84 direct geodesic batch `(lat2, lon2, azi2)` supporting `f32`, N-D broadcast, `out=`.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, azi1, s12, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_direct_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    azi1: &Bound<'py, PyAny>,
    s12: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayTriple<'py>> {
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    match inspect_4_fast(py, lat1, lon1, azi1, s12) {
        Matched4::F64(sa, sb, sc, sd) => {
            let n = sa.len();
            match out {
                None => {
                    let o0 = alloc_f64_1d(py, n);
                    let o1 = alloc_f64_1d(py, n);
                    let o2 = alloc_f64_1d(py, n);
                    if n > 0 {
                        let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                        let so1 = unsafe { out_1d_as_slice_mut(&o1, n) };
                        let so2 = unsafe { out_1d_as_slice_mut(&o2, n) };
                        maybe_detach(
                            py,
                            n.saturating_mul(4),
                            opts.parallel,
                            opts.parallel_threshold,
                            || {
                                geodesic_direct_batch_f64(sa, sb, sc, sd, so0, so1, so2, opts);
                            },
                        );
                    }
                    return Ok(unsafe {
                        (
                            o0.into_any().cast_into_unchecked(),
                            o1.into_any().cast_into_unchecked(),
                            o2.into_any().cast_into_unchecked(),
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
                    if let Some((o0, p0, o1, p1, o2, p2)) =
                        try_out3_1d_disjoint(py, out_obj, n, ranges)
                    {
                        if n > 0 {
                            let so0 = unsafe { std::slice::from_raw_parts_mut(p0, n) };
                            let so1 = unsafe { std::slice::from_raw_parts_mut(p1, n) };
                            let so2 = unsafe { std::slice::from_raw_parts_mut(p2, n) };
                            maybe_detach(
                                py,
                                n.saturating_mul(4),
                                opts.parallel,
                                opts.parallel_threshold,
                                || {
                                    geodesic_direct_batch_f64(sa, sb, sc, sd, so0, so1, so2, opts);
                                },
                            );
                        }
                        return Ok((o0, o1, o2));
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
                    let o2 = alloc_f64_1d(py, n);
                    if n > 0 {
                        let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                        let so1 = unsafe { out_1d_as_slice_mut(&o1, n) };
                        let so2 = unsafe { out_1d_as_slice_mut(&o2, n) };
                        maybe_detach(
                            py,
                            n.saturating_mul(4),
                            opts.parallel,
                            opts.parallel_threshold,
                            || {
                                geodesic_direct_batch_f32(sa, sb, sc, sd, so0, so1, so2, opts);
                            },
                        );
                    }
                    return Ok(unsafe {
                        (
                            o0.into_any().cast_into_unchecked(),
                            o1.into_any().cast_into_unchecked(),
                            o2.into_any().cast_into_unchecked(),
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
                    if let Some((o0, p0, o1, p1, o2, p2)) =
                        try_out3_1d_disjoint(py, out_obj, n, ranges)
                    {
                        if n > 0 {
                            let so0 = unsafe { std::slice::from_raw_parts_mut(p0, n) };
                            let so1 = unsafe { std::slice::from_raw_parts_mut(p1, n) };
                            let so2 = unsafe { std::slice::from_raw_parts_mut(p2, n) };
                            maybe_detach(
                                py,
                                n.saturating_mul(4),
                                opts.parallel,
                                opts.parallel_threshold,
                                || {
                                    geodesic_direct_batch_f32(sa, sb, sc, sd, so0, so1, so2, opts);
                                },
                            );
                        }
                        return Ok((o0, o1, o2));
                    }
                }
            }
        }
        Matched4::AllZeroD(_, _, _, _) | Matched4::Fallback => {}
    }
    run_wgs84_dir_general(py, lat1, lon1, azi1, s12, out, opts)
}

#[inline]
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
        Some(o) => (validate_out1_geod(py, o, &out_shape)?, true),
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

    if ia.is_constant() && ib.is_constant() {
        let s_la1 = ia.first_f64();
        let s_lo1 = ib.first_f64();
        if ic.is_f32()
            && id.is_f32()
            && ic.shape() == out_shape.as_slice()
            && id.shape() == out_shape.as_slice()
            && ic.is_c_contiguous()
            && id.is_c_contiguous()
        {
            let sc = ic.borrow_or_copy_f32(n, &out_bounds);
            let sd = id.borrow_or_copy_f32(n, &out_bounds);
            {
                let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                let so0 = ob0.as_mut_slice();
                let (rc, rd) = (sc.as_slice(), sd.as_slice());
                maybe_detach(
                    py,
                    n.saturating_mul(4),
                    opts.parallel,
                    opts.parallel_threshold,
                    || {
                        if is_azimuth {
                            geodesic_azimuth_1tok_f32(s_la1, s_lo1, rc, rd, so0, opts);
                        } else {
                            geodesic_distance_1tok_f32(s_la1, s_lo1, rc, rd, so0, opts);
                        }
                    },
                );
            }
            return Ok(o0);
        }
        let sc = ic.materialize_f64(&out_shape, n, &out_bounds);
        let sd = id.materialize_f64(&out_shape, n, &out_bounds);
        {
            let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
            let so0 = ob0.as_mut_slice();
            let (rc, rd) = (sc.as_slice(), sd.as_slice());
            maybe_detach(
                py,
                n.saturating_mul(4),
                opts.parallel,
                opts.parallel_threshold,
                || {
                    if is_azimuth {
                        geodesic_azimuth_1tok_f64(s_la1, s_lo1, rc, rd, so0, opts);
                    } else {
                        geodesic_distance_1tok_f64(s_la1, s_lo1, rc, rd, so0, opts);
                    }
                },
            );
        }
        return Ok(o0);
    }

    if ic.is_constant() && id.is_constant() {
        let s_la2 = ic.first_f64();
        let s_lo2 = id.first_f64();
        if ia.is_f32()
            && ib.is_f32()
            && ia.shape() == out_shape.as_slice()
            && ib.shape() == out_shape.as_slice()
            && ia.is_c_contiguous()
            && ib.is_c_contiguous()
        {
            let sa = ia.borrow_or_copy_f32(n, &out_bounds);
            let sb = ib.borrow_or_copy_f32(n, &out_bounds);
            {
                let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                let so0 = ob0.as_mut_slice();
                let (ra, rb) = (sa.as_slice(), sb.as_slice());
                maybe_detach(
                    py,
                    n.saturating_mul(4),
                    opts.parallel,
                    opts.parallel_threshold,
                    || {
                        if is_azimuth {
                            geodesic_azimuth_kto1_f32(ra, rb, s_la2, s_lo2, so0, opts);
                        } else {
                            geodesic_distance_kto1_f32(ra, rb, s_la2, s_lo2, so0, opts);
                        }
                    },
                );
            }
            return Ok(o0);
        }
        let sa = ia.materialize_f64(&out_shape, n, &out_bounds);
        let sb = ib.materialize_f64(&out_shape, n, &out_bounds);
        {
            let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
            let so0 = ob0.as_mut_slice();
            let (ra, rb) = (sa.as_slice(), sb.as_slice());
            maybe_detach(
                py,
                n.saturating_mul(4),
                opts.parallel,
                opts.parallel_threshold,
                || {
                    if is_azimuth {
                        geodesic_azimuth_kto1_f64(ra, rb, s_la2, s_lo2, so0, opts);
                    } else {
                        geodesic_distance_kto1_f64(ra, rb, s_la2, s_lo2, so0, opts);
                    }
                },
            );
        }
        return Ok(o0);
    }

    if out_shape.len() == 2 {
        let m = out_shape[0];
        let k = out_shape[1];
        if let (Some(la_m), Some(lo_m), Some(la_k), Some(lo_k)) = (
            ia.extract_axis0_f64(m, &out_bounds),
            ib.extract_axis0_f64(m, &out_bounds),
            ic.extract_axis1_f64(k, &out_bounds),
            id.extract_axis1_f64(k, &out_bounds),
        ) {
            {
                let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                let so0 = ob0.as_mut_slice();
                let (rla_m, rlo_m, rla_k, rlo_k) = (
                    la_m.as_slice(),
                    lo_m.as_slice(),
                    la_k.as_slice(),
                    lo_k.as_slice(),
                );
                maybe_detach(
                    py,
                    n.saturating_mul(4),
                    opts.parallel,
                    opts.parallel_threshold,
                    || {
                        if is_azimuth {
                            for i in 0..m {
                                let lo = i * k;
                                let hi = lo + k;
                                geodesic_azimuth_1tok_f64(
                                    rla_m[i],
                                    rlo_m[i],
                                    rla_k,
                                    rlo_k,
                                    &mut so0[lo..hi],
                                    opts,
                                );
                            }
                        } else {
                            core_geodesic_cdist(rla_m, rlo_m, rla_k, rlo_k, so0, opts);
                        }
                    },
                );
            }
            return Ok(o0);
        }
    }

    if ia.is_f32()
        && ib.is_f32()
        && ic.is_f32()
        && id.is_f32()
        && ia.shape() == out_shape.as_slice()
        && ib.shape() == out_shape.as_slice()
        && ic.shape() == out_shape.as_slice()
        && id.shape() == out_shape.as_slice()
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
            maybe_detach(
                py,
                n.saturating_mul(4),
                opts.parallel,
                opts.parallel_threshold,
                || {
                    if is_azimuth {
                        geodesic_azimuth_batch_f32(ra, rb, rc, rd, so0, opts);
                    } else {
                        geodesic_distance_batch_f32(ra, rb, rc, rd, so0, opts);
                    }
                },
            );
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
        maybe_detach(
            py,
            n.saturating_mul(4),
            opts.parallel,
            opts.parallel_threshold,
            || {
                if is_azimuth {
                    geodesic_azimuth_batch_f64(ra, rb, rc, rd, so0, opts);
                } else {
                    geodesic_distance_batch_f64(ra, rb, rc, rd, so0, opts);
                }
            },
        );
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
    let opts = default_geod_exec_opts();
    match inspect_4_fast(py, lat1, lon1, lat2, lon2) {
        Matched4::F64(sa, sb, sc, sd) => {
            let n = sa.len();
            let o0 = alloc_f64_1d(py, n);
            if n > 0 {
                let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                maybe_detach(
                    py,
                    n.saturating_mul(4),
                    opts.parallel,
                    opts.parallel_threshold,
                    || {
                        if is_azimuth {
                            geodesic_azimuth_batch_f64(sa, sb, sc, sd, so0, opts);
                        } else {
                            geodesic_distance_batch_f64(sa, sb, sc, sd, so0, opts);
                        }
                    },
                );
            }
            Ok(o0.into_any())
        }
        Matched4::F32(sa, sb, sc, sd) => {
            let n = sa.len();
            let o0 = alloc_f64_1d(py, n);
            if n > 0 {
                let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                maybe_detach(
                    py,
                    n.saturating_mul(4),
                    opts.parallel,
                    opts.parallel_threshold,
                    || {
                        if is_azimuth {
                            geodesic_azimuth_batch_f32(sa, sb, sc, sd, so0, opts);
                        } else {
                            geodesic_distance_batch_f32(sa, sb, sc, sd, so0, opts);
                        }
                    },
                );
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

#[inline]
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
                        maybe_detach(
                            py,
                            n.saturating_mul(4),
                            opts.parallel,
                            opts.parallel_threshold,
                            || {
                                if is_azimuth {
                                    geodesic_azimuth_batch_f64(sa, sb, sc, sd, so0, opts);
                                } else {
                                    geodesic_distance_batch_f64(sa, sb, sc, sd, so0, opts);
                                }
                            },
                        );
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
                            maybe_detach(
                                py,
                                n.saturating_mul(4),
                                opts.parallel,
                                opts.parallel_threshold,
                                || {
                                    if is_azimuth {
                                        geodesic_azimuth_batch_f64(sa, sb, sc, sd, so0, opts);
                                    } else {
                                        geodesic_distance_batch_f64(sa, sb, sc, sd, so0, opts);
                                    }
                                },
                            );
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
                        maybe_detach(
                            py,
                            n.saturating_mul(4),
                            opts.parallel,
                            opts.parallel_threshold,
                            || {
                                if is_azimuth {
                                    geodesic_azimuth_batch_f32(sa, sb, sc, sd, so0, opts);
                                } else {
                                    geodesic_distance_batch_f32(sa, sb, sc, sd, so0, opts);
                                }
                            },
                        );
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
                            maybe_detach(
                                py,
                                n.saturating_mul(4),
                                opts.parallel,
                                opts.parallel_threshold,
                                || {
                                    if is_azimuth {
                                        geodesic_azimuth_batch_f32(sa, sb, sc, sd, so0, opts);
                                    } else {
                                        geodesic_distance_batch_f32(sa, sb, sc, sd, so0, opts);
                                    }
                                },
                            );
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

/// Zero-overhead 4-arg METH_FASTCALL WGS84 distance-only geodesic ndarray fast path.
#[pyfunction]
pub fn _geodesic_distance_fast<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    run_wgs84_single_fast(py, lat1, lon1, lat2, lon2, false)
}

/// Zero-overhead 4-arg METH_FASTCALL WGS84 azimuth-only geodesic ndarray fast path.
#[pyfunction]
pub fn _geodesic_azimuth_fast<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    run_wgs84_single_fast(py, lat1, lon1, lat2, lon2, true)
}

/// General WGS84 distance-only geodesic batch supporting `f32`, N-D broadcast, `out=`.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, out=None, threads=None, parallel=true, parallel_threshold=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_distance_batch<'py>(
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

/// General WGS84 azimuth-only geodesic batch supporting `f32`, N-D broadcast, `out=`.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, out=None, threads=None, parallel=true, parallel_threshold=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_azimuth_batch<'py>(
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
// Custom-Ellipsoid Geodesic Batches (29-f64 ABI -> cached GeodesicEllipsoid)
// ---------------------------------------------------------------------------

/// Custom-ellipsoid inverse geodesic batch `(azi1, azi2, s12)` over packed 29-f64 buffer.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, ell_buf, out=None, threads=None, parallel=true, parallel_threshold=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_inverse_ellipsoid_batch<'py>(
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
) -> PyResult<F64ArrayTriple<'py>> {
    let ell = extract_geod_ellipsoid(ell_buf)?;
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    match inspect_4_fast(py, lat1, lon1, lat2, lon2) {
        Matched4::F64(sa, sb, sc, sd) => {
            let n = sa.len();
            match out {
                None => {
                    let o0 = alloc_f64_1d(py, n);
                    let o1 = alloc_f64_1d(py, n);
                    let o2 = alloc_f64_1d(py, n);
                    if n > 0 {
                        let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                        let so1 = unsafe { out_1d_as_slice_mut(&o1, n) };
                        let so2 = unsafe { out_1d_as_slice_mut(&o2, n) };
                        maybe_detach(
                            py,
                            n.saturating_mul(4),
                            opts.parallel,
                            opts.parallel_threshold,
                            || {
                                geodesic_inverse_ellipsoid_batch_f64(
                                    sa, sb, sc, sd, &ell, so0, so1, so2, opts,
                                );
                            },
                        );
                    }
                    return Ok(unsafe {
                        (
                            o0.into_any().cast_into_unchecked(),
                            o1.into_any().cast_into_unchecked(),
                            o2.into_any().cast_into_unchecked(),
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
                    if let Some((o0, p0, o1, p1, o2, p2)) =
                        try_out3_1d_disjoint(py, out_obj, n, ranges)
                    {
                        if n > 0 {
                            let so0 = unsafe { std::slice::from_raw_parts_mut(p0, n) };
                            let so1 = unsafe { std::slice::from_raw_parts_mut(p1, n) };
                            let so2 = unsafe { std::slice::from_raw_parts_mut(p2, n) };
                            maybe_detach(
                                py,
                                n.saturating_mul(4),
                                opts.parallel,
                                opts.parallel_threshold,
                                || {
                                    geodesic_inverse_ellipsoid_batch_f64(
                                        sa, sb, sc, sd, &ell, so0, so1, so2, opts,
                                    );
                                },
                            );
                        }
                        return Ok((o0, o1, o2));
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
                    let o2 = alloc_f64_1d(py, n);
                    if n > 0 {
                        let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                        let so1 = unsafe { out_1d_as_slice_mut(&o1, n) };
                        let so2 = unsafe { out_1d_as_slice_mut(&o2, n) };
                        maybe_detach(
                            py,
                            n.saturating_mul(4),
                            opts.parallel,
                            opts.parallel_threshold,
                            || {
                                geodesic_inverse_ellipsoid_batch_f32(
                                    sa, sb, sc, sd, &ell, so0, so1, so2, opts,
                                );
                            },
                        );
                    }
                    return Ok(unsafe {
                        (
                            o0.into_any().cast_into_unchecked(),
                            o1.into_any().cast_into_unchecked(),
                            o2.into_any().cast_into_unchecked(),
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
                    if let Some((o0, p0, o1, p1, o2, p2)) =
                        try_out3_1d_disjoint(py, out_obj, n, ranges)
                    {
                        if n > 0 {
                            let so0 = unsafe { std::slice::from_raw_parts_mut(p0, n) };
                            let so1 = unsafe { std::slice::from_raw_parts_mut(p1, n) };
                            let so2 = unsafe { std::slice::from_raw_parts_mut(p2, n) };
                            maybe_detach(
                                py,
                                n.saturating_mul(4),
                                opts.parallel,
                                opts.parallel_threshold,
                                || {
                                    geodesic_inverse_ellipsoid_batch_f32(
                                        sa, sb, sc, sd, &ell, so0, so1, so2, opts,
                                    );
                                },
                            );
                        }
                        return Ok((o0, o1, o2));
                    }
                }
            }
        }
        Matched4::AllZeroD(_, _, _, _) | Matched4::Fallback => {}
    }

    let ia = FloatInput::from_py(py, lat1)?;
    let ib = FloatInput::from_py(py, lon1)?;
    let ic = FloatInput::from_py(py, lat2)?;
    let id = FloatInput::from_py(py, lon2)?;
    let (out_shape, n) = broadcast_shape4(ia.shape(), ib.shape(), ic.shape(), id.shape())?;

    let (o0, o1, o2, user_out) = match out {
        Some(o) => {
            let (u0, u1, u2) = validate_out3(py, o, &out_shape)?;
            (u0, u1, u2, true)
        }
        None => (
            alloc_f64_dyn(py, &out_shape),
            alloc_f64_dyn(py, &out_shape),
            alloc_f64_dyn(py, &out_shape),
            false,
        ),
    };
    if n == 0 {
        return Ok((o0, o1, o2));
    }
    let out_bounds = if user_out {
        vec![
            typed_byte_bounds(&o0),
            typed_byte_bounds(&o1),
            typed_byte_bounds(&o2),
        ]
    } else {
        Vec::new()
    };

    if ia.is_constant() && ib.is_constant() {
        let s_la1 = ia.first_f64();
        let s_lo1 = ib.first_f64();
        if ic.is_f32()
            && id.is_f32()
            && ic.shape() == out_shape.as_slice()
            && id.shape() == out_shape.as_slice()
            && ic.is_c_contiguous()
            && id.is_c_contiguous()
        {
            let sc = ic.borrow_or_copy_f32(n, &out_bounds);
            let sd = id.borrow_or_copy_f32(n, &out_bounds);
            {
                let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
                let mut ob2 = unsafe { OutBuf::from_dyn(&o2, n) };
                let (so0, so1, so2) = (ob0.as_mut_slice(), ob1.as_mut_slice(), ob2.as_mut_slice());
                let (rc, rd) = (sc.as_slice(), sd.as_slice());
                maybe_detach(
                    py,
                    n.saturating_mul(4),
                    opts.parallel,
                    opts.parallel_threshold,
                    || {
                        geodesic_inverse_1tok_ellipsoid_f32(
                            s_la1, s_lo1, rc, rd, &ell, so0, so1, so2, opts,
                        );
                    },
                );
            }
            return Ok((o0, o1, o2));
        }
        let sc = ic.materialize_f64(&out_shape, n, &out_bounds);
        let sd = id.materialize_f64(&out_shape, n, &out_bounds);
        {
            let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
            let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
            let mut ob2 = unsafe { OutBuf::from_dyn(&o2, n) };
            let (so0, so1, so2) = (ob0.as_mut_slice(), ob1.as_mut_slice(), ob2.as_mut_slice());
            let (rc, rd) = (sc.as_slice(), sd.as_slice());
            maybe_detach(
                py,
                n.saturating_mul(4),
                opts.parallel,
                opts.parallel_threshold,
                || {
                    geodesic_inverse_1tok_ellipsoid_f64(
                        s_la1, s_lo1, rc, rd, &ell, so0, so1, so2, opts,
                    );
                },
            );
        }
        return Ok((o0, o1, o2));
    }

    if ic.is_constant() && id.is_constant() {
        let s_la2 = ic.first_f64();
        let s_lo2 = id.first_f64();
        if ia.is_f32()
            && ib.is_f32()
            && ia.shape() == out_shape.as_slice()
            && ib.shape() == out_shape.as_slice()
            && ia.is_c_contiguous()
            && ib.is_c_contiguous()
        {
            let sa = ia.borrow_or_copy_f32(n, &out_bounds);
            let sb = ib.borrow_or_copy_f32(n, &out_bounds);
            {
                let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
                let mut ob2 = unsafe { OutBuf::from_dyn(&o2, n) };
                let (so0, so1, so2) = (ob0.as_mut_slice(), ob1.as_mut_slice(), ob2.as_mut_slice());
                let (ra, rb) = (sa.as_slice(), sb.as_slice());
                maybe_detach(
                    py,
                    n.saturating_mul(4),
                    opts.parallel,
                    opts.parallel_threshold,
                    || {
                        geodesic_inverse_kto1_ellipsoid_f32(
                            ra, rb, s_la2, s_lo2, &ell, so0, so1, so2, opts,
                        );
                    },
                );
            }
            return Ok((o0, o1, o2));
        }
        let sa = ia.materialize_f64(&out_shape, n, &out_bounds);
        let sb = ib.materialize_f64(&out_shape, n, &out_bounds);
        {
            let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
            let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
            let mut ob2 = unsafe { OutBuf::from_dyn(&o2, n) };
            let (so0, so1, so2) = (ob0.as_mut_slice(), ob1.as_mut_slice(), ob2.as_mut_slice());
            let (ra, rb) = (sa.as_slice(), sb.as_slice());
            maybe_detach(
                py,
                n.saturating_mul(4),
                opts.parallel,
                opts.parallel_threshold,
                || {
                    geodesic_inverse_kto1_ellipsoid_f64(
                        ra, rb, s_la2, s_lo2, &ell, so0, so1, so2, opts,
                    );
                },
            );
        }
        return Ok((o0, o1, o2));
    }

    if out_shape.len() == 2 {
        let m = out_shape[0];
        let k = out_shape[1];
        if let (Some(la_m), Some(lo_m), Some(la_k), Some(lo_k)) = (
            ia.extract_axis0_f64(m, &out_bounds),
            ib.extract_axis0_f64(m, &out_bounds),
            ic.extract_axis1_f64(k, &out_bounds),
            id.extract_axis1_f64(k, &out_bounds),
        ) {
            {
                let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
                let mut ob2 = unsafe { OutBuf::from_dyn(&o2, n) };
                let (so0, so1, so2) = (ob0.as_mut_slice(), ob1.as_mut_slice(), ob2.as_mut_slice());
                let (rla_m, rlo_m, rla_k, rlo_k) = (
                    la_m.as_slice(),
                    lo_m.as_slice(),
                    la_k.as_slice(),
                    lo_k.as_slice(),
                );
                maybe_detach(
                    py,
                    n.saturating_mul(4),
                    opts.parallel,
                    opts.parallel_threshold,
                    || {
                        for i in 0..m {
                            let lo = i * k;
                            let hi = lo + k;
                            geodesic_inverse_1tok_ellipsoid_f64(
                                rla_m[i],
                                rlo_m[i],
                                rla_k,
                                rlo_k,
                                &ell,
                                &mut so0[lo..hi],
                                &mut so1[lo..hi],
                                &mut so2[lo..hi],
                                opts,
                            );
                        }
                    },
                );
            }
            return Ok((o0, o1, o2));
        }
    }

    if ia.is_f32()
        && ib.is_f32()
        && ic.is_f32()
        && id.is_f32()
        && ia.shape() == out_shape.as_slice()
        && ib.shape() == out_shape.as_slice()
        && ic.shape() == out_shape.as_slice()
        && id.shape() == out_shape.as_slice()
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
            let mut ob2 = unsafe { OutBuf::from_dyn(&o2, n) };
            let (so0, so1, so2) = (ob0.as_mut_slice(), ob1.as_mut_slice(), ob2.as_mut_slice());
            let (ra, rb, rc, rd) = (sa.as_slice(), sb.as_slice(), sc.as_slice(), sd.as_slice());
            maybe_detach(
                py,
                n.saturating_mul(4),
                opts.parallel,
                opts.parallel_threshold,
                || {
                    geodesic_inverse_ellipsoid_batch_f32(ra, rb, rc, rd, &ell, so0, so1, so2, opts);
                },
            );
        }
        return Ok((o0, o1, o2));
    }

    let sa = ia.materialize_f64(&out_shape, n, &out_bounds);
    let sb = ib.materialize_f64(&out_shape, n, &out_bounds);
    let sc = ic.materialize_f64(&out_shape, n, &out_bounds);
    let sd = id.materialize_f64(&out_shape, n, &out_bounds);
    {
        let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
        let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
        let mut ob2 = unsafe { OutBuf::from_dyn(&o2, n) };
        let (so0, so1, so2) = (ob0.as_mut_slice(), ob1.as_mut_slice(), ob2.as_mut_slice());
        let (ra, rb, rc, rd) = (sa.as_slice(), sb.as_slice(), sc.as_slice(), sd.as_slice());
        maybe_detach(
            py,
            n.saturating_mul(4),
            opts.parallel,
            opts.parallel_threshold,
            || {
                geodesic_inverse_ellipsoid_batch_f64(ra, rb, rc, rd, &ell, so0, so1, so2, opts);
            },
        );
    }
    Ok((o0, o1, o2))
}

/// Custom-ellipsoid direct geodesic batch `(lat2, lon2, azi2)` over packed 29-f64 buffer.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, azi1, s12, ell_buf, out=None, threads=None, parallel=true, parallel_threshold=2048))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_direct_ellipsoid_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    azi1: &Bound<'py, PyAny>,
    s12: &Bound<'py, PyAny>,
    ell_buf: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayTriple<'py>> {
    let ell = extract_geod_ellipsoid(ell_buf)?;
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    match inspect_4_fast(py, lat1, lon1, azi1, s12) {
        Matched4::F64(sa, sb, sc, sd) => {
            let n = sa.len();
            match out {
                None => {
                    let o0 = alloc_f64_1d(py, n);
                    let o1 = alloc_f64_1d(py, n);
                    let o2 = alloc_f64_1d(py, n);
                    if n > 0 {
                        let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                        let so1 = unsafe { out_1d_as_slice_mut(&o1, n) };
                        let so2 = unsafe { out_1d_as_slice_mut(&o2, n) };
                        maybe_detach(
                            py,
                            n.saturating_mul(4),
                            opts.parallel,
                            opts.parallel_threshold,
                            || {
                                geodesic_direct_ellipsoid_batch_f64(
                                    sa, sb, sc, sd, &ell, so0, so1, so2, opts,
                                );
                            },
                        );
                    }
                    return Ok(unsafe {
                        (
                            o0.into_any().cast_into_unchecked(),
                            o1.into_any().cast_into_unchecked(),
                            o2.into_any().cast_into_unchecked(),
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
                    if let Some((o0, p0, o1, p1, o2, p2)) =
                        try_out3_1d_disjoint(py, out_obj, n, ranges)
                    {
                        if n > 0 {
                            let so0 = unsafe { std::slice::from_raw_parts_mut(p0, n) };
                            let so1 = unsafe { std::slice::from_raw_parts_mut(p1, n) };
                            let so2 = unsafe { std::slice::from_raw_parts_mut(p2, n) };
                            maybe_detach(
                                py,
                                n.saturating_mul(4),
                                opts.parallel,
                                opts.parallel_threshold,
                                || {
                                    geodesic_direct_ellipsoid_batch_f64(
                                        sa, sb, sc, sd, &ell, so0, so1, so2, opts,
                                    );
                                },
                            );
                        }
                        return Ok((o0, o1, o2));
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
                    let o2 = alloc_f64_1d(py, n);
                    if n > 0 {
                        let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                        let so1 = unsafe { out_1d_as_slice_mut(&o1, n) };
                        let so2 = unsafe { out_1d_as_slice_mut(&o2, n) };
                        maybe_detach(
                            py,
                            n.saturating_mul(4),
                            opts.parallel,
                            opts.parallel_threshold,
                            || {
                                geodesic_direct_ellipsoid_batch_f32(
                                    sa, sb, sc, sd, &ell, so0, so1, so2, opts,
                                );
                            },
                        );
                    }
                    return Ok(unsafe {
                        (
                            o0.into_any().cast_into_unchecked(),
                            o1.into_any().cast_into_unchecked(),
                            o2.into_any().cast_into_unchecked(),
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
                    if let Some((o0, p0, o1, p1, o2, p2)) =
                        try_out3_1d_disjoint(py, out_obj, n, ranges)
                    {
                        if n > 0 {
                            let so0 = unsafe { std::slice::from_raw_parts_mut(p0, n) };
                            let so1 = unsafe { std::slice::from_raw_parts_mut(p1, n) };
                            let so2 = unsafe { std::slice::from_raw_parts_mut(p2, n) };
                            maybe_detach(
                                py,
                                n.saturating_mul(4),
                                opts.parallel,
                                opts.parallel_threshold,
                                || {
                                    geodesic_direct_ellipsoid_batch_f32(
                                        sa, sb, sc, sd, &ell, so0, so1, so2, opts,
                                    );
                                },
                            );
                        }
                        return Ok((o0, o1, o2));
                    }
                }
            }
        }
        Matched4::AllZeroD(_, _, _, _) | Matched4::Fallback => {}
    }

    let ia = FloatInput::from_py(py, lat1)?;
    let ib = FloatInput::from_py(py, lon1)?;
    let ic = FloatInput::from_py(py, azi1)?;
    let id = FloatInput::from_py(py, s12)?;
    let (out_shape, n) = broadcast_shape4(ia.shape(), ib.shape(), ic.shape(), id.shape())?;

    let (o0, o1, o2, user_out) = match out {
        Some(o) => {
            let (u0, u1, u2) = validate_out3(py, o, &out_shape)?;
            (u0, u1, u2, true)
        }
        None => (
            alloc_f64_dyn(py, &out_shape),
            alloc_f64_dyn(py, &out_shape),
            alloc_f64_dyn(py, &out_shape),
            false,
        ),
    };
    if n == 0 {
        return Ok((o0, o1, o2));
    }
    let out_bounds = if user_out {
        vec![
            typed_byte_bounds(&o0),
            typed_byte_bounds(&o1),
            typed_byte_bounds(&o2),
        ]
    } else {
        Vec::new()
    };

    if ia.is_constant() && ib.is_constant() {
        let s_la1 = ia.first_f64();
        let s_lo1 = ib.first_f64();
        if ic.is_f32()
            && id.is_f32()
            && ic.shape() == out_shape.as_slice()
            && id.shape() == out_shape.as_slice()
            && ic.is_c_contiguous()
            && id.is_c_contiguous()
        {
            let sc = ic.borrow_or_copy_f32(n, &out_bounds);
            let sd = id.borrow_or_copy_f32(n, &out_bounds);
            {
                let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
                let mut ob2 = unsafe { OutBuf::from_dyn(&o2, n) };
                let (so0, so1, so2) = (ob0.as_mut_slice(), ob1.as_mut_slice(), ob2.as_mut_slice());
                let (rc, rd) = (sc.as_slice(), sd.as_slice());
                maybe_detach(
                    py,
                    n.saturating_mul(4),
                    opts.parallel,
                    opts.parallel_threshold,
                    || {
                        geodesic_direct_1tok_ellipsoid_f32(
                            s_la1, s_lo1, rc, rd, &ell, so0, so1, so2, opts,
                        );
                    },
                );
            }
            return Ok((o0, o1, o2));
        }
        let sc = ic.materialize_f64(&out_shape, n, &out_bounds);
        let sd = id.materialize_f64(&out_shape, n, &out_bounds);
        {
            let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
            let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
            let mut ob2 = unsafe { OutBuf::from_dyn(&o2, n) };
            let (so0, so1, so2) = (ob0.as_mut_slice(), ob1.as_mut_slice(), ob2.as_mut_slice());
            let (rc, rd) = (sc.as_slice(), sd.as_slice());
            maybe_detach(
                py,
                n.saturating_mul(4),
                opts.parallel,
                opts.parallel_threshold,
                || {
                    geodesic_direct_1tok_ellipsoid_f64(
                        s_la1, s_lo1, rc, rd, &ell, so0, so1, so2, opts,
                    );
                },
            );
        }
        return Ok((o0, o1, o2));
    }

    if ia.is_f32()
        && ib.is_f32()
        && ic.is_f32()
        && id.is_f32()
        && ia.shape() == out_shape.as_slice()
        && ib.shape() == out_shape.as_slice()
        && ic.shape() == out_shape.as_slice()
        && id.shape() == out_shape.as_slice()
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
            let mut ob2 = unsafe { OutBuf::from_dyn(&o2, n) };
            let (so0, so1, so2) = (ob0.as_mut_slice(), ob1.as_mut_slice(), ob2.as_mut_slice());
            let (ra, rb, rc, rd) = (sa.as_slice(), sb.as_slice(), sc.as_slice(), sd.as_slice());
            maybe_detach(
                py,
                n.saturating_mul(4),
                opts.parallel,
                opts.parallel_threshold,
                || {
                    geodesic_direct_ellipsoid_batch_f32(ra, rb, rc, rd, &ell, so0, so1, so2, opts);
                },
            );
        }
        return Ok((o0, o1, o2));
    }

    let sa = ia.materialize_f64(&out_shape, n, &out_bounds);
    let sb = ib.materialize_f64(&out_shape, n, &out_bounds);
    let sc = ic.materialize_f64(&out_shape, n, &out_bounds);
    let sd = id.materialize_f64(&out_shape, n, &out_bounds);
    {
        let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
        let mut ob1 = unsafe { OutBuf::from_dyn(&o1, n) };
        let mut ob2 = unsafe { OutBuf::from_dyn(&o2, n) };
        let (so0, so1, so2) = (ob0.as_mut_slice(), ob1.as_mut_slice(), ob2.as_mut_slice());
        let (ra, rb, rc, rd) = (sa.as_slice(), sb.as_slice(), sc.as_slice(), sd.as_slice());
        maybe_detach(
            py,
            n.saturating_mul(4),
            opts.parallel,
            opts.parallel_threshold,
            || {
                geodesic_direct_ellipsoid_batch_f64(ra, rb, rc, rd, &ell, so0, so1, so2, opts);
            },
        );
    }
    Ok((o0, o1, o2))
}

#[allow(clippy::too_many_arguments)]
fn run_ell_single_batch<'py>(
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
    is_azimuth: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let ell = extract_geod_ellipsoid(ell_buf)?;
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    match inspect_4_fast(py, lat1, lon1, lat2, lon2) {
        Matched4::F64(sa, sb, sc, sd) => {
            let n = sa.len();
            match out {
                None => {
                    let o0 = alloc_f64_1d(py, n);
                    if n > 0 {
                        let so0 = unsafe { out_1d_as_slice_mut(&o0, n) };
                        maybe_detach(
                            py,
                            n.saturating_mul(4),
                            opts.parallel,
                            opts.parallel_threshold,
                            || {
                                if is_azimuth {
                                    geodesic_azimuth_ellipsoid_batch_f64(
                                        sa, sb, sc, sd, &ell, so0, opts,
                                    );
                                } else {
                                    geodesic_distance_ellipsoid_batch_f64(
                                        sa, sb, sc, sd, &ell, so0, opts,
                                    );
                                }
                            },
                        );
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
                            maybe_detach(
                                py,
                                n.saturating_mul(4),
                                opts.parallel,
                                opts.parallel_threshold,
                                || {
                                    if is_azimuth {
                                        geodesic_azimuth_ellipsoid_batch_f64(
                                            sa, sb, sc, sd, &ell, so0, opts,
                                        );
                                    } else {
                                        geodesic_distance_ellipsoid_batch_f64(
                                            sa, sb, sc, sd, &ell, so0, opts,
                                        );
                                    }
                                },
                            );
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
                        maybe_detach(
                            py,
                            n.saturating_mul(4),
                            opts.parallel,
                            opts.parallel_threshold,
                            || {
                                if is_azimuth {
                                    geodesic_azimuth_ellipsoid_batch_f32(
                                        sa, sb, sc, sd, &ell, so0, opts,
                                    );
                                } else {
                                    geodesic_distance_ellipsoid_batch_f32(
                                        sa, sb, sc, sd, &ell, so0, opts,
                                    );
                                }
                            },
                        );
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
                            maybe_detach(
                                py,
                                n.saturating_mul(4),
                                opts.parallel,
                                opts.parallel_threshold,
                                || {
                                    if is_azimuth {
                                        geodesic_azimuth_ellipsoid_batch_f32(
                                            sa, sb, sc, sd, &ell, so0, opts,
                                        );
                                    } else {
                                        geodesic_distance_ellipsoid_batch_f32(
                                            sa, sb, sc, sd, &ell, so0, opts,
                                        );
                                    }
                                },
                            );
                        }
                        return Ok(o0);
                    }
                }
            }
        }
        Matched4::AllZeroD(_, _, _, _) | Matched4::Fallback => {}
    }

    let ia = FloatInput::from_py(py, lat1)?;
    let ib = FloatInput::from_py(py, lon1)?;
    let ic = FloatInput::from_py(py, lat2)?;
    let id = FloatInput::from_py(py, lon2)?;
    let (out_shape, n) = broadcast_shape4(ia.shape(), ib.shape(), ic.shape(), id.shape())?;

    let (o0, user_out) = match out {
        Some(o) => (validate_out1_geod(py, o, &out_shape)?, true),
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

    if ia.is_constant() && ib.is_constant() {
        let s_la1 = ia.first_f64();
        let s_lo1 = ib.first_f64();
        if ic.is_f32()
            && id.is_f32()
            && ic.shape() == out_shape.as_slice()
            && id.shape() == out_shape.as_slice()
            && ic.is_c_contiguous()
            && id.is_c_contiguous()
        {
            let sc = ic.borrow_or_copy_f32(n, &out_bounds);
            let sd = id.borrow_or_copy_f32(n, &out_bounds);
            {
                let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                let so0 = ob0.as_mut_slice();
                let (rc, rd) = (sc.as_slice(), sd.as_slice());
                maybe_detach(
                    py,
                    n.saturating_mul(4),
                    opts.parallel,
                    opts.parallel_threshold,
                    || {
                        if is_azimuth {
                            geodesic_azimuth_1tok_ellipsoid_f32(
                                s_la1, s_lo1, rc, rd, &ell, so0, opts,
                            );
                        } else {
                            geodesic_distance_1tok_ellipsoid_f32(
                                s_la1, s_lo1, rc, rd, &ell, so0, opts,
                            );
                        }
                    },
                );
            }
            return Ok(o0);
        }
        let sc = ic.materialize_f64(&out_shape, n, &out_bounds);
        let sd = id.materialize_f64(&out_shape, n, &out_bounds);
        {
            let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
            let so0 = ob0.as_mut_slice();
            let (rc, rd) = (sc.as_slice(), sd.as_slice());
            maybe_detach(
                py,
                n.saturating_mul(4),
                opts.parallel,
                opts.parallel_threshold,
                || {
                    if is_azimuth {
                        geodesic_azimuth_1tok_ellipsoid_f64(s_la1, s_lo1, rc, rd, &ell, so0, opts);
                    } else {
                        geodesic_distance_1tok_ellipsoid_f64(s_la1, s_lo1, rc, rd, &ell, so0, opts);
                    }
                },
            );
        }
        return Ok(o0);
    }

    if ic.is_constant() && id.is_constant() {
        let s_la2 = ic.first_f64();
        let s_lo2 = id.first_f64();
        if ia.is_f32()
            && ib.is_f32()
            && ia.shape() == out_shape.as_slice()
            && ib.shape() == out_shape.as_slice()
            && ia.is_c_contiguous()
            && ib.is_c_contiguous()
        {
            let sa = ia.borrow_or_copy_f32(n, &out_bounds);
            let sb = ib.borrow_or_copy_f32(n, &out_bounds);
            {
                let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                let so0 = ob0.as_mut_slice();
                let (ra, rb) = (sa.as_slice(), sb.as_slice());
                maybe_detach(
                    py,
                    n.saturating_mul(4),
                    opts.parallel,
                    opts.parallel_threshold,
                    || {
                        if is_azimuth {
                            geodesic_azimuth_kto1_ellipsoid_f32(
                                ra, rb, s_la2, s_lo2, &ell, so0, opts,
                            );
                        } else {
                            geodesic_distance_kto1_ellipsoid_f32(
                                ra, rb, s_la2, s_lo2, &ell, so0, opts,
                            );
                        }
                    },
                );
            }
            return Ok(o0);
        }
        let sa = ia.materialize_f64(&out_shape, n, &out_bounds);
        let sb = ib.materialize_f64(&out_shape, n, &out_bounds);
        {
            let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
            let so0 = ob0.as_mut_slice();
            let (ra, rb) = (sa.as_slice(), sb.as_slice());
            maybe_detach(
                py,
                n.saturating_mul(4),
                opts.parallel,
                opts.parallel_threshold,
                || {
                    if is_azimuth {
                        geodesic_azimuth_kto1_ellipsoid_f64(ra, rb, s_la2, s_lo2, &ell, so0, opts);
                    } else {
                        geodesic_distance_kto1_ellipsoid_f64(ra, rb, s_la2, s_lo2, &ell, so0, opts);
                    }
                },
            );
        }
        return Ok(o0);
    }

    if out_shape.len() == 2 {
        let m = out_shape[0];
        let k = out_shape[1];
        if let (Some(la_m), Some(lo_m), Some(la_k), Some(lo_k)) = (
            ia.extract_axis0_f64(m, &out_bounds),
            ib.extract_axis0_f64(m, &out_bounds),
            ic.extract_axis1_f64(k, &out_bounds),
            id.extract_axis1_f64(k, &out_bounds),
        ) {
            {
                let mut ob0 = unsafe { OutBuf::from_dyn(&o0, n) };
                let so0 = ob0.as_mut_slice();
                let (rla_m, rlo_m, rla_k, rlo_k) = (
                    la_m.as_slice(),
                    lo_m.as_slice(),
                    la_k.as_slice(),
                    lo_k.as_slice(),
                );
                maybe_detach(
                    py,
                    n.saturating_mul(4),
                    opts.parallel,
                    opts.parallel_threshold,
                    || {
                        for i in 0..m {
                            let lo = i * k;
                            let hi = lo + k;
                            if is_azimuth {
                                geodesic_azimuth_1tok_ellipsoid_f64(
                                    rla_m[i],
                                    rlo_m[i],
                                    rla_k,
                                    rlo_k,
                                    &ell,
                                    &mut so0[lo..hi],
                                    opts,
                                );
                            } else {
                                geodesic_distance_1tok_ellipsoid_f64(
                                    rla_m[i],
                                    rlo_m[i],
                                    rla_k,
                                    rlo_k,
                                    &ell,
                                    &mut so0[lo..hi],
                                    opts,
                                );
                            }
                        }
                    },
                );
            }
            return Ok(o0);
        }
    }

    if ia.is_f32()
        && ib.is_f32()
        && ic.is_f32()
        && id.is_f32()
        && ia.shape() == out_shape.as_slice()
        && ib.shape() == out_shape.as_slice()
        && ic.shape() == out_shape.as_slice()
        && id.shape() == out_shape.as_slice()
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
            maybe_detach(
                py,
                n.saturating_mul(4),
                opts.parallel,
                opts.parallel_threshold,
                || {
                    if is_azimuth {
                        geodesic_azimuth_ellipsoid_batch_f32(ra, rb, rc, rd, &ell, so0, opts);
                    } else {
                        geodesic_distance_ellipsoid_batch_f32(ra, rb, rc, rd, &ell, so0, opts);
                    }
                },
            );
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
        maybe_detach(
            py,
            n.saturating_mul(4),
            opts.parallel,
            opts.parallel_threshold,
            || {
                if is_azimuth {
                    geodesic_azimuth_ellipsoid_batch_f64(ra, rb, rc, rd, &ell, so0, opts);
                } else {
                    geodesic_distance_ellipsoid_batch_f64(ra, rb, rc, rd, &ell, so0, opts);
                }
            },
        );
    }
    Ok(o0)
}

/// Custom-ellipsoid distance-only geodesic batch over packed 29-f64 buffer.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, ell_buf, out=None, threads=None, parallel=true, parallel_threshold=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_distance_ellipsoid_batch<'py>(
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

/// Custom-ellipsoid azimuth-only geodesic batch over packed 29-f64 buffer.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, ell_buf, out=None, threads=None, parallel=true, parallel_threshold=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_azimuth_ellipsoid_batch<'py>(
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

// ---------------------------------------------------------------------------
// Full Karney (2013) Differential Inverse Batches (WGS84 & Custom-Ellipsoid)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn run_inverse_full_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    ell: Option<&GeodesicEllipsoid>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayOctet<'py>> {
    let ia = FloatInput::from_py(py, lat1)?;
    let ib = FloatInput::from_py(py, lon1)?;
    let ic = FloatInput::from_py(py, lat2)?;
    let id = FloatInput::from_py(py, lon2)?;
    let (out_shape, n) = broadcast_shape4(ia.shape(), ib.shape(), ic.shape(), id.shape())?;

    let o_az1 = alloc_f64_dyn(py, &out_shape);
    let o_az2 = alloc_f64_dyn(py, &out_shape);
    let o_s12 = alloc_f64_dyn(py, &out_shape);
    let o_a12 = alloc_f64_dyn(py, &out_shape);
    let o_m12 = alloc_f64_dyn(py, &out_shape);
    let o_bm12 = alloc_f64_dyn(py, &out_shape);
    let o_bm21 = alloc_f64_dyn(py, &out_shape);
    let o_bs12 = alloc_f64_dyn(py, &out_shape);
    if n == 0 {
        return Ok((o_az1, o_az2, o_s12, o_a12, o_m12, o_bm12, o_bm21, o_bs12));
    }

    let sa = ia.materialize_f64(&out_shape, n, &[]);
    let sb = ib.materialize_f64(&out_shape, n, &[]);
    let sc = ic.materialize_f64(&out_shape, n, &[]);
    let sd = id.materialize_f64(&out_shape, n, &[]);
    let opts = make_exec_opts(threads, parallel, parallel_threshold);

    let s_az1 = unsafe { out_as_slice_mut(&o_az1, n) };
    let s_az2 = unsafe { out_as_slice_mut(&o_az2, n) };
    let s_s12 = unsafe { out_as_slice_mut(&o_s12, n) };
    let s_a12 = unsafe { out_as_slice_mut(&o_a12, n) };
    let s_m12 = unsafe { out_as_slice_mut(&o_m12, n) };
    let s_bm12 = unsafe { out_as_slice_mut(&o_bm12, n) };
    let s_bm21 = unsafe { out_as_slice_mut(&o_bm21, n) };
    let s_bs12 = unsafe { out_as_slice_mut(&o_bs12, n) };
    let (ra, rb, rc, rd) = (sa.as_slice(), sb.as_slice(), sc.as_slice(), sd.as_slice());
    let ell_copy = ell.copied();
    maybe_detach(
        py,
        n.saturating_mul(6),
        opts.parallel,
        opts.parallel_threshold,
        || match ell_copy {
            None => geodesic_inverse_full_wgs84_f64(
                ra, rb, rc, rd, s_az1, s_az2, s_s12, s_a12, s_m12, s_bm12, s_bm21, s_bs12, opts,
            ),
            Some(e) => geodesic_inverse_full_ellipsoid_f64(
                ra, rb, rc, rd, &e, s_az1, s_az2, s_s12, s_a12, s_m12, s_bm12, s_bm21, s_bs12, opts,
            ),
        },
    );
    Ok((o_az1, o_az2, o_s12, o_a12, o_m12, o_bm12, o_bm21, o_bs12))
}

/// Vectorized WGS84 full Karney differential inverse
/// `(azi1, azi2, s12, a12, m12, M12, M21, S12)`.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, threads=None, parallel=true, parallel_threshold=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_inverse_full_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayOctet<'py>> {
    run_inverse_full_batch(
        py,
        lat1,
        lon1,
        lat2,
        lon2,
        None,
        threads,
        parallel,
        parallel_threshold,
    )
}

/// Vectorized custom-ellipsoid full Karney differential inverse
/// `(azi1, azi2, s12, a12, m12, M12, M21, S12)` over packed 29-f64 buffer.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, ell_buf, threads=None, parallel=true, parallel_threshold=1024))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_inverse_full_ellipsoid_batch<'py>(
    py: Python<'py>,
    lat1: &Bound<'py, PyAny>,
    lon1: &Bound<'py, PyAny>,
    lat2: &Bound<'py, PyAny>,
    lon2: &Bound<'py, PyAny>,
    ell_buf: &Bound<'py, PyAny>,
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> PyResult<F64ArrayOctet<'py>> {
    let ell = extract_geod_ellipsoid(ell_buf)?;
    run_inverse_full_batch(
        py,
        lat1,
        lon1,
        lat2,
        lon2,
        Some(&ell),
        threads,
        parallel,
        parallel_threshold,
    )
}

// ---------------------------------------------------------------------------
// GeodesicLine & geodesic_intermediate
// ---------------------------------------------------------------------------

/// Pack a WGS84 `(lat1, lon1, azi1)` into the read-only 36-float64 `GeodesicLine` state vector.
#[pyfunction]
pub fn pack_geodesic_line<'py>(
    py: Python<'py>,
    lat1: f64,
    lon1: f64,
    azi1: f64,
) -> Bound<'py, PyArray1<f64>> {
    let st = core_pack_geodesic_line(lat1, lon1, azi1);
    let arr = PyArray1::from_slice(py, &st);
    set_array_readonly(&arr);
    arr
}

/// Pack a custom-ellipsoid `(lat1, lon1, azi1)` into the read-only 36-float64 `GeodesicLine` state vector.
#[pyfunction]
pub fn pack_geodesic_line_ellipsoid<'py>(
    py: Python<'py>,
    lat1: f64,
    lon1: f64,
    azi1: f64,
    ell_buf: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let ell = extract_geod_ellipsoid(ell_buf)?;
    let st = core_pack_geodesic_line_ellipsoid(lat1, lon1, azi1, &ell);
    let arr = PyArray1::from_slice(py, &st);
    set_array_readonly(&arr);
    Ok(arr)
}

/// Construct a packed read-only 36-f64 WGS84 `GeodesicLine` from `(lat1, lon1) -> (lat2, lon2)`,
/// returning `(state_buf, s12, azi1, azi2)`.
#[pyfunction]
pub fn pack_geodesic_line_from_inverse<'py>(
    py: Python<'py>,
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
) -> GeodLineInvResult<'py> {
    let (st, s12, azi1, azi2) = core_pack_geodesic_line_from_inverse(lat1, lon1, lat2, lon2);
    let arr = PyArray1::from_slice(py, &st);
    set_array_readonly(&arr);
    (arr, s12, azi1, azi2)
}

/// Construct a packed read-only 36-f64 custom-ellipsoid `GeodesicLine` from `(lat1, lon1) -> (lat2, lon2)`,
/// returning `(state_buf, s12, azi1, azi2)`.
#[pyfunction]
pub fn pack_geodesic_line_from_inverse_ellipsoid<'py>(
    py: Python<'py>,
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    ell_buf: &Bound<'py, PyAny>,
) -> PyResult<GeodLineInvResult<'py>> {
    let ell = extract_geod_ellipsoid(ell_buf)?;
    let (st, s12, azi1, azi2) =
        core_pack_geodesic_line_from_inverse_ellipsoid(lat1, lon1, lat2, lon2, &ell);
    let arr = PyArray1::from_slice(py, &st);
    set_array_readonly(&arr);
    Ok((arr, s12, azi1, azi2))
}

/// Direct scalar `GeodesicLine.position_scalar` over packed 36-float64 state (`s12` first).
#[pyfunction]
pub fn geodesic_line_pos_scalar(s12: f64, state: &Bound<'_, PyAny>) -> PyResult<(f64, f64, f64)> {
    with_fixed_f64::<GEOD_LINE_LEN, _>(state, "state", |st| core_geod_line_pos_scalar(s12, st))
}

/// Vectorized `GeodesicLine.position` over packed 36-float64 state (`f64`, `f32`, N-D, strided).
#[pyfunction]
#[pyo3(signature = (s12_arr, state, parallel=true, parallel_threshold=2048, threads=None))]
pub fn geodesic_line_pos_array<'py>(
    py: Python<'py>,
    s12_arr: &Bound<'py, PyAny>,
    state: &Bound<'py, PyAny>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<F64ArrayTriple<'py>> {
    let st_buf = extract_fixed_f64::<GEOD_LINE_LEN>(state, "state")?;
    let line = GeodLineState::from_packed(&st_buf)
        .ok_or_else(|| PyValueError::new_err("Invalid packed GeodesicLine state."))?;
    let inp = FloatInput::from_py(py, s12_arr)?;
    let orig_shape = inp.shape().to_vec();
    let n = inp.size();
    let o_lat = alloc_f64_dyn(py, &orig_shape);
    let o_lon = alloc_f64_dyn(py, &orig_shape);
    let o_az2 = alloc_f64_dyn(py, &orig_shape);
    if n == 0 {
        return Ok((o_lat, o_lon, o_az2));
    }
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    if inp.is_f32() && inp.is_c_contiguous() {
        let s32 = inp.borrow_or_copy_f32(n, &[]);
        let sl = unsafe { out_as_slice_mut(&o_lat, n) };
        let so = unsafe { out_as_slice_mut(&o_lon, n) };
        let sa = unsafe { out_as_slice_mut(&o_az2, n) };
        let s32_ref = s32.as_slice();
        maybe_detach(
            py,
            n.saturating_mul(4),
            opts.parallel,
            opts.parallel_threshold,
            || {
                line.position_batch_f32(s32_ref, sl, so, sa, opts);
            },
        );
    } else {
        let s64 = inp.materialize_f64(&orig_shape, n, &[]);
        let sl = unsafe { out_as_slice_mut(&o_lat, n) };
        let so = unsafe { out_as_slice_mut(&o_lon, n) };
        let sa = unsafe { out_as_slice_mut(&o_az2, n) };
        let s64_ref = s64.as_slice();
        maybe_detach(
            py,
            n.saturating_mul(4),
            opts.parallel,
            opts.parallel_threshold,
            || {
                line.position_batch(s64_ref, sl, so, sa, opts);
            },
        );
    }
    Ok((o_lat, o_lon, o_az2))
}

/// Uniformly sample `n_points` along a packed 36-float64 `GeodesicLine`, returning `(lats, lons)`.
#[pyfunction]
#[pyo3(signature = (state, n_points, del_s, include_start=false, parallel=true, parallel_threshold=2048, threads=None))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_line_sample_uniform<'py>(
    py: Python<'py>,
    state: &Bound<'py, PyAny>,
    n_points: usize,
    del_s: f64,
    include_start: bool,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<F64Array1Pair<'py>> {
    let st_buf = extract_fixed_f64::<GEOD_LINE_LEN>(state, "state")?;
    let line = GeodLineState::from_packed(&st_buf)
        .ok_or_else(|| PyValueError::new_err("Invalid packed GeodesicLine state."))?;
    let o_lat = alloc_f64_1d(py, n_points);
    let o_lon = alloc_f64_1d(py, n_points);
    if n_points == 0 {
        return Ok((o_lat, o_lon));
    }
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    let sl = unsafe { out_1d_as_slice_mut(&o_lat, n_points) };
    let so = unsafe { out_1d_as_slice_mut(&o_lon, n_points) };
    maybe_detach(
        py,
        n_points.saturating_mul(4),
        opts.parallel,
        opts.parallel_threshold,
        || {
            line.sample_uniform(n_points, del_s, include_start, sl, so, opts);
        },
    );
    Ok((o_lat, o_lon))
}

/// Sample equally spaced points along the WGS84 geodesic between `(lat1, lon1)` and `(lat2, lon2)`.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, n_points=None, max_del_s=None, include_start=true, include_end=true))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_intermediate<'py>(
    py: Python<'py>,
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    n_points: Option<usize>,
    max_del_s: Option<f64>,
    include_start: bool,
    include_end: bool,
) -> PyResult<F64Array1Pair<'py>> {
    let opts = default_geod_exec_opts();
    let work_est = n_points.unwrap_or(usize::MAX).saturating_mul(4);
    let (lats, lons) = maybe_detach(py, work_est, opts.parallel, opts.parallel_threshold, || {
        core_geodesic_intermediate(
            lat1,
            lon1,
            lat2,
            lon2,
            n_points,
            max_del_s,
            include_start,
            include_end,
            opts,
        )
    })
    .map_err(PyValueError::new_err)?;
    Ok((PyArray1::from_vec(py, lats), PyArray1::from_vec(py, lons)))
}

/// Sample equally spaced points along a custom-ellipsoid geodesic between `(lat1, lon1)` and `(lat2, lon2)`.
#[pyfunction]
#[pyo3(signature = (lat1, lon1, lat2, lon2, ell_buf, n_points=None, max_del_s=None, include_start=true, include_end=true))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_intermediate_ellipsoid<'py>(
    py: Python<'py>,
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    ell_buf: &Bound<'py, PyAny>,
    n_points: Option<usize>,
    max_del_s: Option<f64>,
    include_start: bool,
    include_end: bool,
) -> PyResult<F64Array1Pair<'py>> {
    let ell = extract_geod_ellipsoid(ell_buf)?;
    let opts = default_geod_exec_opts();
    let work_est = n_points.unwrap_or(usize::MAX).saturating_mul(4);
    let (lats, lons) = maybe_detach(py, work_est, opts.parallel, opts.parallel_threshold, || {
        core_geodesic_intermediate_ellipsoid(
            lat1,
            lon1,
            lat2,
            lon2,
            n_points,
            max_del_s,
            include_start,
            include_end,
            &ell,
            opts,
        )
    })
    .map_err(PyValueError::new_err)?;
    Ok((PyArray1::from_vec(py, lats), PyArray1::from_vec(py, lons)))
}

// ---------------------------------------------------------------------------
// Pairwise Matrices (`cdist`, `pdist`), Polylines & Polygon Area/Perimeter
// ---------------------------------------------------------------------------

/// Streaming `(M, N)` WGS84 geodesic pairwise distance matrix.
#[pyfunction]
#[pyo3(signature = (pts1, pts2, out=None, parallel=true, parallel_threshold=1024, threads=None))]
pub fn geodesic_cdist<'py>(
    py: Python<'py>,
    pts1: &Bound<'py, PyAny>,
    pts2: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (la1, lo1) = extract_coords_2d(py, pts1, "pts1")?;
    let (la2, lo2) = extract_coords_2d(py, pts2, "pts2")?;
    let m = la1.len();
    let n = la2.len();
    let out_shape = [m, n];
    let o0 = match out {
        Some(o) => validate_out1_geod(py, o, &out_shape)?,
        None => alloc_f64_dyn(py, &out_shape),
    };
    let total = m.saturating_mul(n);
    if total == 0 {
        return Ok(o0);
    }
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    {
        let mut ob0 = unsafe { OutBuf::from_dyn(&o0, total) };
        let so0 = ob0.as_mut_slice();
        maybe_detach(
            py,
            total.saturating_mul(4),
            opts.parallel,
            opts.parallel_threshold,
            || {
                core_geodesic_cdist(&la1, &lo1, &la2, &lo2, so0, opts);
            },
        );
    }
    Ok(o0)
}

/// Streaming `(M, N)` custom-ellipsoid geodesic pairwise distance matrix over packed 29-f64 buffer.
#[pyfunction]
#[pyo3(signature = (pts1, pts2, ell_buf, out=None, parallel=true, parallel_threshold=1024, threads=None))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_cdist_ellipsoid<'py>(
    py: Python<'py>,
    pts1: &Bound<'py, PyAny>,
    pts2: &Bound<'py, PyAny>,
    ell_buf: &Bound<'py, PyAny>,
    out: Option<&Bound<'py, PyAny>>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let ell = extract_geod_ellipsoid(ell_buf)?;
    let (la1, lo1) = extract_coords_2d(py, pts1, "pts1")?;
    let (la2, lo2) = extract_coords_2d(py, pts2, "pts2")?;
    let m = la1.len();
    let n = la2.len();
    let out_shape = [m, n];
    let o0 = match out {
        Some(o) => validate_out1_geod(py, o, &out_shape)?,
        None => alloc_f64_dyn(py, &out_shape),
    };
    let total = m.saturating_mul(n);
    if total == 0 {
        return Ok(o0);
    }
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    {
        let mut ob0 = unsafe { OutBuf::from_dyn(&o0, total) };
        let so0 = ob0.as_mut_slice();
        maybe_detach(
            py,
            total.saturating_mul(4),
            opts.parallel,
            opts.parallel_threshold,
            || {
                core_geodesic_cdist_ellipsoid(&la1, &lo1, &la2, &lo2, &ell, so0, opts);
            },
        );
    }
    Ok(o0)
}

/// Symmetric pairwise WGS84 geodesic distances (`(M, M)` square or `(M*(M-1)//2,)` condensed).
#[pyfunction]
#[pyo3(signature = (pts, condensed=false, out=None, parallel=true, parallel_threshold=1024, threads=None))]
pub fn geodesic_pdist<'py>(
    py: Python<'py>,
    pts: &Bound<'py, PyAny>,
    condensed: bool,
    out: Option<&Bound<'py, PyAny>>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (lats, lons) = extract_coords_2d(py, pts, "pts")?;
    let m = lats.len();
    let k_pairs = (m * m.saturating_sub(1)) / 2;
    let out_shape: Vec<usize> = if condensed { vec![k_pairs] } else { vec![m, m] };
    let o0 = match out {
        Some(o) => validate_out1_geod(py, o, &out_shape)?,
        None => alloc_f64_dyn(py, &out_shape),
    };
    let out_len = if condensed { k_pairs } else { m * m };
    if out_len == 0 {
        return Ok(o0);
    }
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    {
        let mut ob0 = unsafe { OutBuf::from_dyn(&o0, out_len) };
        let so0 = ob0.as_mut_slice();
        maybe_detach(
            py,
            k_pairs.saturating_mul(4),
            opts.parallel,
            opts.parallel_threshold,
            || {
                if condensed {
                    core_geodesic_pdist_condensed(&lats, &lons, so0, opts);
                } else {
                    core_geodesic_pdist_square(&lats, &lons, so0, opts);
                }
            },
        );
    }
    Ok(o0)
}

/// Symmetric pairwise custom-ellipsoid geodesic distances (`(M, M)` square or condensed).
#[pyfunction]
#[pyo3(signature = (pts, ell_buf, condensed=false, out=None, parallel=true, parallel_threshold=1024, threads=None))]
#[allow(clippy::too_many_arguments)]
pub fn geodesic_pdist_ellipsoid<'py>(
    py: Python<'py>,
    pts: &Bound<'py, PyAny>,
    ell_buf: &Bound<'py, PyAny>,
    condensed: bool,
    out: Option<&Bound<'py, PyAny>>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let ell = extract_geod_ellipsoid(ell_buf)?;
    let (lats, lons) = extract_coords_2d(py, pts, "pts")?;
    let m = lats.len();
    let k_pairs = (m * m.saturating_sub(1)) / 2;
    let out_shape: Vec<usize> = if condensed { vec![k_pairs] } else { vec![m, m] };
    let o0 = match out {
        Some(o) => validate_out1_geod(py, o, &out_shape)?,
        None => alloc_f64_dyn(py, &out_shape),
    };
    let out_len = if condensed { k_pairs } else { m * m };
    if out_len == 0 {
        return Ok(o0);
    }
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    {
        let mut ob0 = unsafe { OutBuf::from_dyn(&o0, out_len) };
        let so0 = ob0.as_mut_slice();
        maybe_detach(
            py,
            k_pairs.saturating_mul(4),
            opts.parallel,
            opts.parallel_threshold,
            || {
                if condensed {
                    core_geodesic_pdist_condensed_ellipsoid(&lats, &lons, &ell, so0, opts);
                } else {
                    core_geodesic_pdist_square_ellipsoid(&lats, &lons, &ell, so0, opts);
                }
            },
        );
    }
    Ok(o0)
}

/// Polyline WGS84 geodesic leg lengths `(max(0, M - 1),)`.
#[pyfunction]
#[pyo3(signature = (lats, lons, parallel=true, parallel_threshold=1024, threads=None))]
pub fn geodesic_leg_lengths<'py>(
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
        maybe_detach(
            py,
            n_legs.saturating_mul(4),
            opts.parallel,
            opts.parallel_threshold,
            || {
                geodesic_leg_lengths_f32(ra, ro, out_s, opts);
            },
        );
        return Ok(out);
    }
    let la = la_inp.materialize_f64(&[m], m, &[]);
    let lo = lo_inp.materialize_f64(&[m], m, &[]);
    let out_s = unsafe { out_1d_as_slice_mut(&out, n_legs) };
    let (ra, ro) = (la.as_slice(), lo.as_slice());
    maybe_detach(
        py,
        n_legs.saturating_mul(4),
        opts.parallel,
        opts.parallel_threshold,
        || {
            geodesic_leg_lengths_f64(ra, ro, out_s, opts);
        },
    );
    Ok(out)
}

/// Polyline custom-ellipsoid geodesic leg lengths `(max(0, M - 1),)` over packed 29-f64 buffer.
#[pyfunction]
#[pyo3(signature = (lats, lons, ell_buf, parallel=true, parallel_threshold=1024, threads=None))]
pub fn geodesic_leg_lengths_ellipsoid<'py>(
    py: Python<'py>,
    lats: &Bound<'py, PyAny>,
    lons: &Bound<'py, PyAny>,
    ell_buf: &Bound<'py, PyAny>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let ell = extract_geod_ellipsoid(ell_buf)?;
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
    let la = la_inp.materialize_f64(&[m], m, &[]);
    let lo = lo_inp.materialize_f64(&[m], m, &[]);
    let out_s = unsafe { out_1d_as_slice_mut(&out, n_legs) };
    let (ra, ro) = (la.as_slice(), lo.as_slice());
    maybe_detach(
        py,
        n_legs.saturating_mul(4),
        opts.parallel,
        opts.parallel_threshold,
        || {
            geodesic_leg_lengths_ellipsoid_f64(ra, ro, &ell, out_s, opts);
        },
    );
    Ok(out)
}

/// Deterministic Neumaier-compensated WGS84 geodesic total polyline length (meters).
#[pyfunction]
#[pyo3(signature = (lats, lons, parallel=true, parallel_threshold=1024, threads=None))]
pub fn geodesic_path_length(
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
    let n_legs = m - 1;
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    if la_inp.is_f32() && lo_inp.is_f32() && la_inp.is_c_contiguous() && lo_inp.is_c_contiguous() {
        let la32 = la_inp.borrow_or_copy_f32(m, &[]);
        let lo32 = lo_inp.borrow_or_copy_f32(m, &[]);
        let (ra, ro) = (la32.as_slice(), lo32.as_slice());
        return Ok(maybe_detach(
            py,
            n_legs.saturating_mul(4),
            opts.parallel,
            opts.parallel_threshold,
            || geodesic_path_length_f32(ra, ro, opts),
        ));
    }
    let la = la_inp.materialize_f64(&[m], m, &[]);
    let lo = lo_inp.materialize_f64(&[m], m, &[]);
    let (ra, ro) = (la.as_slice(), lo.as_slice());
    Ok(maybe_detach(
        py,
        n_legs.saturating_mul(4),
        opts.parallel,
        opts.parallel_threshold,
        || geodesic_path_length_f64(ra, ro, opts),
    ))
}

/// Deterministic Neumaier-compensated custom-ellipsoid geodesic total polyline length (meters).
#[pyfunction]
#[pyo3(signature = (lats, lons, ell_buf, parallel=true, parallel_threshold=1024, threads=None))]
pub fn geodesic_path_length_ellipsoid(
    py: Python<'_>,
    lats: &Bound<'_, PyAny>,
    lons: &Bound<'_, PyAny>,
    ell_buf: &Bound<'_, PyAny>,
    parallel: bool,
    parallel_threshold: usize,
    threads: Option<usize>,
) -> PyResult<f64> {
    let ell = extract_geod_ellipsoid(ell_buf)?;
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
    let n_legs = m - 1;
    let opts = make_exec_opts(threads, parallel, parallel_threshold);
    let la = la_inp.materialize_f64(&[m], m, &[]);
    let lo = lo_inp.materialize_f64(&[m], m, &[]);
    let (ra, ro) = (la.as_slice(), lo.as_slice());
    Ok(maybe_detach(
        py,
        n_legs.saturating_mul(4),
        opts.parallel,
        opts.parallel_threshold,
        || geodesic_path_length_ellipsoid_f64(ra, ro, &ell, opts),
    ))
}

/// WGS84 geodesic polygon signed `(area_m2, perimeter_m)` using Karney's 106-bit accumulator.
#[pyfunction]
#[pyo3(signature = (lats, lons, polyline=false))]
pub fn geodesic_polygon_area_perimeter(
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
        m.saturating_mul(4),
        false,
        usize::MAX,
        || core_polygon_wgs84(ra, ro, polyline),
    ))
}

/// Custom-ellipsoid geodesic polygon signed `(area_m2, perimeter_m)` over packed 29-f64 buffer.
#[pyfunction]
#[pyo3(signature = (lats, lons, ell_buf, polyline=false))]
pub fn geodesic_polygon_area_perimeter_ellipsoid(
    py: Python<'_>,
    lats: &Bound<'_, PyAny>,
    lons: &Bound<'_, PyAny>,
    ell_buf: &Bound<'_, PyAny>,
    polyline: bool,
) -> PyResult<(f64, f64)> {
    let ell = extract_geod_ellipsoid(ell_buf)?;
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
        m.saturating_mul(4),
        false,
        usize::MAX,
        || core_polygon_ellipsoid(ra, ro, &ell, polyline),
    ))
}
