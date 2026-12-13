//! Zero-copy NumPy array extraction, N-D broadcasting, broadcast-hoisting detection,
//! strict `out=` validation, and alias-safe buffer management for `dromic-py`.

#![allow(unsafe_code)]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use numpy::ndarray::IxDyn;
use numpy::npyffi::{
    self, _PyArray_GET_ITEM_DATA, _PyDataType_GET_ITEM_DATA, NPY_ARRAY_ALIGNED,
    NPY_ARRAY_C_CONTIGUOUS, NPY_ARRAY_WRITEABLE, NPY_TYPES, PyArrayObject,
};
use numpy::{
    Element, PyArray, PyArray1, PyArray2, PyArrayDescrMethods, PyArrayDyn, PyArrayMethods,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

static DEFAULT_RHUMB_PARALLEL: AtomicBool = AtomicBool::new(true);
static DEFAULT_RHUMB_PARALLEL_THRESHOLD: AtomicUsize = AtomicUsize::new(512);
static DEFAULT_GEOD_PARALLEL: AtomicBool = AtomicBool::new(true);
static DEFAULT_GEOD_PARALLEL_THRESHOLD: AtomicUsize = AtomicUsize::new(512);
static PYARRAY_TYPE: OnceLock<usize> = OnceLock::new();
static F64_DESCR: OnceLock<usize> = OnceLock::new();

/// Update process-wide default rhumb parallel config used by zero-overhead 4-arg
/// `_rhumb_*_fast` entry points (called from Python whenever global rhumb settings change).
#[inline]
pub fn set_default_parallel_opts(parallel: bool, parallel_threshold: usize) {
    DEFAULT_RHUMB_PARALLEL_THRESHOLD.store(parallel_threshold.max(1), Ordering::Release);
    DEFAULT_RHUMB_PARALLEL.store(parallel, Ordering::Release);
}

/// Update process-wide default geodesic parallel config used by zero-overhead 4-arg
/// `_geodesic_*_fast` entry points (called from Python whenever global geodesic settings change).
#[inline]
pub fn set_default_geod_parallel_opts(parallel: bool, parallel_threshold: usize) {
    DEFAULT_GEOD_PARALLEL_THRESHOLD.store(parallel_threshold.max(1), Ordering::Release);
    DEFAULT_GEOD_PARALLEL.store(parallel, Ordering::Release);
}

/// Read process-wide default rhumb `ExecOpts` with two atomic loads (~1 ns).
#[inline(always)]
pub fn default_exec_opts() -> dromic_core::pool::ExecOpts {
    let parallel = DEFAULT_RHUMB_PARALLEL.load(Ordering::Acquire);
    let parallel_threshold = DEFAULT_RHUMB_PARALLEL_THRESHOLD.load(Ordering::Acquire);
    dromic_core::pool::ExecOpts {
        parallel,
        parallel_threshold,
        threads: None,
    }
}

/// Read process-wide default geodesic `ExecOpts` with two atomic loads (~1 ns).
#[inline(always)]
pub fn default_geod_exec_opts() -> dromic_core::pool::ExecOpts {
    let parallel = DEFAULT_GEOD_PARALLEL.load(Ordering::Acquire);
    let parallel_threshold = DEFAULT_GEOD_PARALLEL_THRESHOLD.load(Ordering::Acquire);
    dromic_core::pool::ExecOpts {
        parallel,
        parallel_threshold,
        threads: None,
    }
}

#[inline(always)]
fn pyarray_type_ptr(py: Python<'_>) -> *mut pyo3::ffi::PyTypeObject {
    *PYARRAY_TYPE.get_or_init(|| {
        // SAFETY: `PyArray_Type` is a static NumPy C type object valid for the process lifetime.
        unsafe { npyffi::get_type_object(py, npyffi::NpyTypes::PyArray_Type) as usize }
    }) as *mut pyo3::ffi::PyTypeObject
}

#[inline(always)]
fn f64_descr_ptr(py: Python<'_>) -> *mut npyffi::PyArray_Descr {
    *F64_DESCR.get_or_init(|| {
        // SAFETY: Built-in `NPY_DOUBLE` descriptor is a process-lifetime singleton; holding one
        // owned reference keeps it alive forever, and callers `Py_INCREF` before passing it to
        // ref-stealing NumPy C-API functions (`PyArray_NewFromDescr`).
        unsafe {
            npyffi::PY_ARRAY_API.PyArray_DescrFromType(py, NPY_TYPES::NPY_DOUBLE as std::ffi::c_int)
                as usize
        }
    }) as *mut npyffi::PyArray_Descr
}

#[inline(always)]
fn is_native_byteorder(bo: u8) -> bool {
    #[cfg(target_endian = "little")]
    {
        bo == b'=' || bo == b'|' || bo == b'<'
    }
    #[cfg(target_endian = "big")]
    {
        bo == b'=' || bo == b'|' || bo == b'>'
    }
}

/// Ultra-fast raw `PyArrayObject` classification for 4 inputs without NumPy C-API dtype calls.
pub enum Matched4<'a> {
    F64(&'a [f64], &'a [f64], &'a [f64], &'a [f64]),
    F32(&'a [f32], &'a [f32], &'a [f32], &'a [f32]),
    AllZeroD(f64, f64, f64, f64),
    Fallback,
}

/// Classify 4 Python objects via direct `PyArrayObject` struct inspection (~15 CPU cycles).
///
/// Matches exact `numpy.ndarray` (excluding subclasses like `MaskedArray`) that are either:
/// - All 1-D, equal length `n`, C-contiguous, aligned, native-endian `f64` or `f32`, or
/// - All 0-D, aligned, native-endian `f64` or `f32`.
#[inline]
pub fn inspect_4_fast<'a>(
    py: Python<'a>,
    a: &'a Bound<'a, PyAny>,
    b: &'a Bound<'a, PyAny>,
    c: &'a Bound<'a, PyAny>,
    d: &'a Bound<'a, PyAny>,
) -> Matched4<'a> {
    let arr_ty = pyarray_type_ptr(py);
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let pc = c.as_ptr();
    let pd = d.as_ptr();
    // SAFETY: `pa..pd` are valid live `PyObject*` borrowed for lifetime `'a`.
    unsafe {
        if pyo3::ffi::Py_TYPE(pa) != arr_ty
            || pyo3::ffi::Py_TYPE(pb) != arr_ty
            || pyo3::ffi::Py_TYPE(pc) != arr_ty
            || pyo3::ffi::Py_TYPE(pd) != arr_ty
        {
            return Matched4::Fallback;
        }
        let fa = _PyArray_GET_ITEM_DATA(pa.cast::<PyArrayObject>());
        let fb = _PyArray_GET_ITEM_DATA(pb.cast::<PyArrayObject>());
        let fc = _PyArray_GET_ITEM_DATA(pc.cast::<PyArrayObject>());
        let fd = _PyArray_GET_ITEM_DATA(pd.cast::<PyArrayObject>());
        let nd_a = (*fa).nd;
        if nd_a == 1 && (*fb).nd == 1 && (*fc).nd == 1 && (*fd).nd == 1 {
            let n = *(*fa).dimensions as usize;
            if *(*fb).dimensions as usize != n
                || *(*fc).dimensions as usize != n
                || *(*fd).dimensions as usize != n
            {
                return Matched4::Fallback;
            }
            let req = NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED;
            if ((*fa).flags & (*fb).flags & (*fc).flags & (*fd).flags & req) != req {
                return Matched4::Fallback;
            }
            let da_ptr = (*fa).descr;
            let da = _PyDataType_GET_ITEM_DATA(da_ptr);
            let tn = (*da).type_num;
            if !is_native_byteorder((*da).byteorder as u8) {
                return Matched4::Fallback;
            }
            if (*fb).descr != da_ptr || (*fc).descr != da_ptr || (*fd).descr != da_ptr {
                let db = _PyDataType_GET_ITEM_DATA((*fb).descr);
                let dc = _PyDataType_GET_ITEM_DATA((*fc).descr);
                let dd = _PyDataType_GET_ITEM_DATA((*fd).descr);
                if (*db).type_num != tn
                    || (*dc).type_num != tn
                    || (*dd).type_num != tn
                    || !is_native_byteorder((*db).byteorder as u8)
                    || !is_native_byteorder((*dc).byteorder as u8)
                    || !is_native_byteorder((*dd).byteorder as u8)
                {
                    return Matched4::Fallback;
                }
            }
            if tn == NPY_TYPES::NPY_DOUBLE as std::ffi::c_int {
                if n == 0 {
                    return Matched4::F64(&[], &[], &[], &[]);
                }
                return Matched4::F64(
                    std::slice::from_raw_parts((*fa).data.cast::<f64>(), n),
                    std::slice::from_raw_parts((*fb).data.cast::<f64>(), n),
                    std::slice::from_raw_parts((*fc).data.cast::<f64>(), n),
                    std::slice::from_raw_parts((*fd).data.cast::<f64>(), n),
                );
            }
            if tn == NPY_TYPES::NPY_FLOAT as std::ffi::c_int {
                if n == 0 {
                    return Matched4::F32(&[], &[], &[], &[]);
                }
                return Matched4::F32(
                    std::slice::from_raw_parts((*fa).data.cast::<f32>(), n),
                    std::slice::from_raw_parts((*fb).data.cast::<f32>(), n),
                    std::slice::from_raw_parts((*fc).data.cast::<f32>(), n),
                    std::slice::from_raw_parts((*fd).data.cast::<f32>(), n),
                );
            }
            return Matched4::Fallback;
        }
        if nd_a == 0 && (*fb).nd == 0 && (*fc).nd == 0 && (*fd).nd == 0 {
            let req = NPY_ARRAY_ALIGNED;
            if ((*fa).flags & (*fb).flags & (*fc).flags & (*fd).flags & req) != req {
                return Matched4::Fallback;
            }
            let read0 = |f: *mut npyffi::PyArrayObject_fields| -> Option<f64> {
                let d = _PyDataType_GET_ITEM_DATA((*f).descr);
                if !is_native_byteorder((*d).byteorder as u8) {
                    return None;
                }
                let tn = (*d).type_num;
                if tn == NPY_TYPES::NPY_DOUBLE as std::ffi::c_int {
                    Some(*(*f).data.cast::<f64>())
                } else if tn == NPY_TYPES::NPY_FLOAT as std::ffi::c_int {
                    Some(f64::from(*(*f).data.cast::<f32>()))
                } else {
                    None
                }
            };
            if let (Some(va), Some(vb), Some(vc), Some(vd)) =
                (read0(fa), read0(fb), read0(fc), read0(fd))
            {
                return Matched4::AllZeroD(va, vb, vc, vd);
            }
        }
        Matched4::Fallback
    }
}

/// Fast non-aliasing 1-D `out=` check for a single `f64` output array of length `n`.
/// Returns `Some((arr, data_ptr))` iff `out_obj` is an exact 1-D C-contiguous aligned writeable
/// native `f64` ndarray of length `n` whose byte range is disjoint from all `in_ranges`.
/// Returns `None` on any mismatch or overlap so callers fall back to full `validate_out1`.
#[inline]
pub fn try_out1_1d_disjoint<'py>(
    py: Python<'py>,
    out_obj: &Bound<'py, PyAny>,
    n: usize,
    in_ranges: [(usize, usize); 4],
) -> Option<(Bound<'py, PyArrayDyn<f64>>, *mut f64)> {
    let arr_ty = pyarray_type_ptr(py);
    let po = out_obj.as_ptr();
    unsafe {
        if pyo3::ffi::Py_TYPE(po) != arr_ty {
            return None;
        }
        let fo = _PyArray_GET_ITEM_DATA(po.cast::<PyArrayObject>());
        if (*fo).nd != 1 || *(*fo).dimensions as usize != n {
            return None;
        }
        let req = NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED | NPY_ARRAY_WRITEABLE;
        if ((*fo).flags & req) != req {
            return None;
        }
        let d = _PyDataType_GET_ITEM_DATA((*fo).descr);
        if (*d).type_num != NPY_TYPES::NPY_DOUBLE as std::ffi::c_int
            || !is_native_byteorder((*d).byteorder as u8)
        {
            return None;
        }
        let ptr = (*fo).data.cast::<f64>();
        if n > 0 {
            let o0 = ptr as usize;
            let o1 = o0.saturating_add(n.saturating_mul(8));
            for (a0, a1) in in_ranges {
                if o0 < a1 && a0 < o1 {
                    return None;
                }
            }
        }
        let arr = out_obj.clone().cast_into_unchecked::<PyArrayDyn<f64>>();
        Some((arr, ptr))
    }
}

/// Pair of validated non-aliasing 1-D `f64` output arrays with raw write pointers.
pub type Out2Disjoint<'py> = (
    Bound<'py, PyArrayDyn<f64>>,
    *mut f64,
    Bound<'py, PyArrayDyn<f64>>,
    *mut f64,
);

/// Fast non-aliasing 1-D `out=(o0, o1)` check for two `f64` output arrays of length `n`.
/// Returns `None` on any mismatch, overlap between `o0`/`o1`, or overlap with `in_ranges`
/// so callers fall back to full `validate_out2` + alias-copy handling.
#[inline]
pub fn try_out2_1d_disjoint<'py>(
    py: Python<'py>,
    out_obj: &Bound<'py, PyAny>,
    n: usize,
    in_ranges: [(usize, usize); 4],
) -> Option<Out2Disjoint<'py>> {
    let tup = out_obj.cast::<PyTuple>().ok()?;
    if tup.len() != 2 {
        return None;
    }
    let item0 = tup.get_item(0).ok()?;
    let item1 = tup.get_item(1).ok()?;
    if item0.as_ptr() == item1.as_ptr() {
        return None;
    }
    let (a0, p0) = try_out1_1d_disjoint(py, &item0, n, in_ranges)?;
    let (a1, p1) = try_out1_1d_disjoint(py, &item1, n, in_ranges)?;
    if n > 0 {
        let s0 = p0 as usize;
        let e0 = s0.saturating_add(n.saturating_mul(8));
        let s1 = p1 as usize;
        let e1 = s1.saturating_add(n.saturating_mul(8));
        if s0 < e1 && s1 < e0 {
            return None;
        }
    }
    Some((a0, p0, a1, p1))
}

/// Triple of validated non-aliasing 1-D `f64` output arrays with raw write pointers.
pub type Out3Disjoint<'py> = (
    Bound<'py, PyArrayDyn<f64>>,
    *mut f64,
    Bound<'py, PyArrayDyn<f64>>,
    *mut f64,
    Bound<'py, PyArrayDyn<f64>>,
    *mut f64,
);

/// Fast non-aliasing 1-D `out=(o0, o1, o2)` check for three `f64` output arrays of length `n`.
/// Returns `None` on any mismatch, pairwise overlap, or overlap with `in_ranges`
/// so callers fall back to full `validate_out3` + alias-copy handling.
#[inline]
pub fn try_out3_1d_disjoint<'py>(
    py: Python<'py>,
    out_obj: &Bound<'py, PyAny>,
    n: usize,
    in_ranges: [(usize, usize); 4],
) -> Option<Out3Disjoint<'py>> {
    let tup = out_obj.cast::<PyTuple>().ok()?;
    if tup.len() != 3 {
        return None;
    }
    let item0 = tup.get_item(0).ok()?;
    let item1 = tup.get_item(1).ok()?;
    let item2 = tup.get_item(2).ok()?;
    let p0_obj = item0.as_ptr();
    let p1_obj = item1.as_ptr();
    let p2_obj = item2.as_ptr();
    if p0_obj == p1_obj || p0_obj == p2_obj || p1_obj == p2_obj {
        return None;
    }
    let (a0, p0) = try_out1_1d_disjoint(py, &item0, n, in_ranges)?;
    let (a1, p1) = try_out1_1d_disjoint(py, &item1, n, in_ranges)?;
    let (a2, p2) = try_out1_1d_disjoint(py, &item2, n, in_ranges)?;
    if n > 0 {
        let bytes = n.saturating_mul(8);
        let r = [
            (p0 as usize, (p0 as usize).saturating_add(bytes)),
            (p1 as usize, (p1 as usize).saturating_add(bytes)),
            (p2 as usize, (p2 as usize).saturating_add(bytes)),
        ];
        if (r[0].0 < r[1].1 && r[1].0 < r[0].1)
            || (r[0].0 < r[2].1 && r[2].0 < r[0].1)
            || (r[1].0 < r[2].1 && r[2].0 < r[1].1)
        {
            return None;
        }
    }
    Some((a0, p0, a1, p1, a2, p2))
}

/// Compute contiguous byte range `[start, end)` for a typed slice.
#[inline(always)]
pub fn slice_byte_range<T>(s: &[T]) -> (usize, usize) {
    let start = s.as_ptr() as usize;
    let end = start.saturating_add(std::mem::size_of_val(s));
    (start, end)
}

/// Threshold above which single-threaded batches release the GIL via `py.detach`.
/// Below this (when running single-threaded), skipping `py.detach` avoids
/// acquire/release overhead on tiny `N = 10..1024` calls.
pub const DETACH_SERIAL_MIN_N: usize = 4096;

/// Release the GIL when executing in parallel or on large batches; run inline for tiny
/// single-threaded calls to minimize `N = 10, 100` latency.
#[inline]
pub fn maybe_detach<R: Send>(
    py: Python<'_>,
    n: usize,
    parallel: bool,
    parallel_threshold: usize,
    f: impl FnOnce() -> R + Send,
) -> R {
    let will_parallel = parallel && n >= parallel_threshold;
    if will_parallel || n >= DETACH_SERIAL_MIN_N {
        py.detach(f)
    } else {
        f()
    }
}

/// Resolve effective parallel flag from `(threads, parallel)` matching `dromic` semantics:
/// `threads == Some(1)` forces serial; `threads == Some(k > 1)` enables parallel;
/// `threads == None` honors `parallel`.
#[inline]
pub fn resolve_parallel(threads: Option<usize>, parallel: bool) -> bool {
    match threads {
        Some(1) => false,
        Some(_) => true,
        None => parallel,
    }
}

/// Mark a NumPy array read-only (`arr.flags.writeable = False`).
#[inline]
pub fn set_array_readonly<T: Element, D: numpy::ndarray::Dimension>(
    arr: &Bound<'_, PyArray<T, D>>,
) {
    // SAFETY: Clearing the WRITEABLE flag on a freshly created NumPy array we own
    // is the standard NumPy C-API operation (`PyArray_CLEARFLAGS`).
    unsafe {
        let fields = _PyArray_GET_ITEM_DATA(arr.as_array_ptr());
        (*fields).flags &= !NPY_ARRAY_WRITEABLE;
    }
}

/// Check whether a NumPy array has the `NPY_ARRAY_WRITEABLE` flag set.
#[inline]
pub fn is_array_writeable<T: Element, D: numpy::ndarray::Dimension>(
    arr: &Bound<'_, PyArray<T, D>>,
) -> bool {
    // SAFETY: `arr.as_array_ptr()` is a valid non-null `PyArrayObject*` while `arr` is alive.
    unsafe { ((*_PyArray_GET_ITEM_DATA(arr.as_array_ptr())).flags & NPY_ARRAY_WRITEABLE) != 0 }
}

/// Format a Rust slice of dimensions as a Python tuple string, e.g. `(3,)` or `(3, 4)`.
pub fn format_shape(shape: &[usize]) -> String {
    match shape.len() {
        0 => "()".to_owned(),
        1 => format!("({},)", shape[0]),
        _ => {
            let mut s = String::from("(");
            for (i, &d) in shape.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                s.push_str(&d.to_string());
            }
            s.push(')');
            s
        }
    }
}

/// Compute the exact half-open byte interval `[start, end)` covered by a NumPy array
/// (identical to `numpy.lib.array_utils.byte_bounds`), handling negative and zero strides.
/// Returns `None` if the array has zero elements.
#[inline]
pub fn compute_byte_bounds(
    data: *const u8,
    shape: &[usize],
    strides: &[isize],
    itemsize: usize,
) -> Option<(usize, usize)> {
    if itemsize == 0 || shape.contains(&0) {
        return None;
    }
    let mut lo: isize = 0;
    let mut hi: isize = 0;
    for (&dim, &stride) in shape.iter().zip(strides.iter()) {
        if dim > 1 {
            let span = (dim as isize - 1).saturating_mul(stride);
            if span < 0 {
                lo = lo.saturating_add(span);
            } else {
                hi = hi.saturating_add(span);
            }
        }
    }
    let base = data as usize;
    let start = base.wrapping_add_signed(lo);
    let end = base.wrapping_add_signed(hi).saturating_add(itemsize);
    Some((start, end))
}

/// Compute the half-open byte range `[start, end)` for a typed `PyArray`.
#[inline]
pub fn typed_byte_bounds<T: Element, D: numpy::ndarray::Dimension>(
    arr: &Bound<'_, PyArray<T, D>>,
) -> Option<(usize, usize)> {
    let data = arr.data() as *const u8;
    compute_byte_bounds(data, arr.shape(), arr.strides(), std::mem::size_of::<T>())
}

/// Return `true` iff two optional half-open byte intervals overlap.
#[inline]
pub fn bounds_overlap(a: Option<(usize, usize)>, b: Option<(usize, usize)>) -> bool {
    match (a, b) {
        (Some((a0, a1)), Some((b0, b1))) => a0 < b1 && b0 < a1,
        _ => false,
    }
}

/// Return `true` iff `a` overlaps any interval in `outs`.
#[inline]
pub fn overlaps_any(a: Option<(usize, usize)>, outs: &[Option<(usize, usize)>]) -> bool {
    outs.iter().any(|&ob| bounds_overlap(a, ob))
}

/// Allocate an uninitialized C-contiguous `f64` NumPy array of `shape`.
#[inline]
pub fn alloc_f64_dyn<'py>(py: Python<'py>, shape: &[usize]) -> Bound<'py, PyArrayDyn<f64>> {
    // SAFETY: Caller populates every element before exposing the array to Python.
    unsafe { PyArrayDyn::<f64>::new(py, IxDyn(shape), false) }
}

/// Allocate an uninitialized C-contiguous 1-D `f64` NumPy array of length `n`.
/// Uses cached `PyArray_Type` and `NPY_DOUBLE` descriptor pointers to eliminate
/// per-call `PyArray_DescrFromType` and `PyOnceLock` C-API lookup overhead.
#[inline]
pub fn alloc_f64_1d<'py>(py: Python<'py>, n: usize) -> Bound<'py, PyArray1<f64>> {
    let mut dim: npyffi::npy_intp = n as npyffi::npy_intp;
    let arr_ty = pyarray_type_ptr(py);
    let descr = f64_descr_ptr(py);
    // SAFETY: `PyArray_NewFromDescr` steals one reference to `descr`; we increment the refcount
    // first. Caller populates all `n` elements before exposing the array to Python.
    unsafe {
        pyo3::ffi::Py_INCREF(descr.cast());
        let ptr = npyffi::PY_ARRAY_API.PyArray_NewFromDescr(
            py,
            arr_ty,
            descr,
            1,
            &raw mut dim,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
            std::ptr::null_mut(),
        );
        Bound::from_owned_ptr(py, ptr).cast_into_unchecked()
    }
}

/// Pair of dynamic `f64` NumPy arrays returned by 2-output kernels.
pub type F64ArrayPair<'py> = (Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<f64>>);

/// Triple of dynamic `f64` NumPy arrays returned by 3-output geodesic kernels.
pub type F64ArrayTriple<'py> = (
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
);

/// Quadruple of dynamic `f64` NumPy arrays returned by 4-output intersection kernels.
pub type F64ArrayQuad<'py> = (
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
);

/// Triple `(leg_idx, xtd, atd)` returned by native `*_nearest_on_path` batch kernels.
pub type NearestPathTriple<'py> = (
    Bound<'py, PyArray1<isize>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// Pair of 1-D `isize` (`intp`) and `f64` NumPy arrays returned by spatial queries.
pub type IdxDistPair<'py> = (Bound<'py, PyArray1<isize>>, Bound<'py, PyArray1<f64>>);

/// Pair of 1-D `isize` (`intp`) NumPy arrays returned by candidate prefilters.
pub type IdxPair<'py> = (Bound<'py, PyArray1<isize>>, Bound<'py, PyArray1<isize>>);

/// Allocate an uninitialized C-contiguous 1-D `isize` (`np.intp`) NumPy array of length `n`.
#[inline]
pub fn alloc_isize_1d<'py>(py: Python<'py>, n: usize) -> Bound<'py, PyArray1<isize>> {
    // SAFETY: Caller populates all `n` elements before exposing the array to Python.
    unsafe { PyArray1::<isize>::new(py, [n], false) }
}

/// Obtain a mutable `&mut [isize]` slice to a newly allocated 1-D `PyArray1<isize>`.
///
/// # Safety
/// Caller MUST ensure `arr` is C-contiguous, writeable, and disjoint from all active slices.
#[inline]
#[allow(clippy::mut_from_ref)]
pub unsafe fn out_isize_1d_as_slice_mut<'a>(
    arr: &'a Bound<'_, PyArray1<isize>>,
    len: usize,
) -> &'a mut [isize] {
    if len == 0 {
        return &mut [];
    }
    unsafe { std::slice::from_raw_parts_mut(arr.data(), len) }
}

/// Allocate an uninitialized C-contiguous 2-D `f64` NumPy array of shape `(rows, cols)`.
#[inline]
pub fn alloc_f64_2d<'py>(py: Python<'py>, rows: usize, cols: usize) -> Bound<'py, PyArray2<f64>> {
    // SAFETY: Caller populates every element before exposing the array to Python.
    unsafe { PyArray2::<f64>::new(py, [rows, cols], false) }
}

/// Validate a single `out=` buffer; `dtype_type_error` selects `TypeError` (geodesic /
/// cross-track convention) vs `ValueError` (rhumb convention) on non-`float64` dtypes.
fn validate_out1_impl<'py>(
    py: Python<'py>,
    out_obj: &Bound<'py, PyAny>,
    expected_shape: &[usize],
    dtype_type_error: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let untyped = out_obj.cast::<PyUntypedArray>().map_err(|_| {
        let ty_name = out_obj
            .get_type()
            .name()
            .map(|n| n.to_string())
            .unwrap_or_else(|_| "unknown".to_owned());
        PyTypeError::new_err(format!("out must be a numpy.ndarray, got {ty_name}."))
    })?;
    let f64_dt = f64::get_dtype(py);
    if !untyped.dtype().is_equiv_to(&f64_dt) {
        let msg = format!("out must have dtype float64, got {}.", untyped.dtype());
        return Err(if dtype_type_error {
            PyTypeError::new_err(msg)
        } else {
            PyValueError::new_err(msg)
        });
    }
    let arr = out_obj.cast::<PyArrayDyn<f64>>().map_err(|_| {
        let msg = "out must have native float64 dtype.";
        if dtype_type_error {
            PyTypeError::new_err(msg)
        } else {
            PyValueError::new_err(msg)
        }
    })?;
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err("out must be C-contiguous."));
    }
    if !is_array_writeable(arr) {
        return Err(PyValueError::new_err("out must be writeable."));
    }
    if arr.shape() != expected_shape {
        return Err(PyValueError::new_err(format!(
            "out shape {} does not match expected shape {}.",
            format_shape(arr.shape()),
            format_shape(expected_shape)
        )));
    }
    Ok(arr.clone())
}

/// Validate a single `out=` buffer matching `dromic._rhumb_numpy._validate_out1`.
pub fn validate_out1<'py>(
    py: Python<'py>,
    out_obj: &Bound<'py, PyAny>,
    expected_shape: &[usize],
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    validate_out1_impl(py, out_obj, expected_shape, false)
}

/// Validate a single `out=` buffer matching `dromic._geodesic._check_out_array` (`TypeError` on dtype).
pub fn validate_out1_geod<'py>(
    py: Python<'py>,
    out_obj: &Bound<'py, PyAny>,
    expected_shape: &[usize],
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    validate_out1_impl(py, out_obj, expected_shape, true)
}

fn validate_out2_impl<'py>(
    py: Python<'py>,
    out_obj: &Bound<'py, PyAny>,
    expected_shape: &[usize],
    dtype_type_error: bool,
) -> PyResult<F64ArrayPair<'py>> {
    let (item0, item1) = if let Ok(tup) = out_obj.cast::<PyTuple>() {
        if tup.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "out must contain exactly 2 arrays, got {}.",
                tup.len()
            )));
        }
        (tup.get_item(0)?, tup.get_item(1)?)
    } else if let Ok(lst) = out_obj.cast::<PyList>() {
        if lst.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "out must contain exactly 2 arrays, got {}.",
                lst.len()
            )));
        }
        (lst.get_item(0)?, lst.get_item(1)?)
    } else {
        return Err(PyTypeError::new_err(
            "out must be a 2-tuple of float64 ndarrays.",
        ));
    };
    let out0 = validate_out1_impl(py, &item0, expected_shape, dtype_type_error)?;
    let out1 = validate_out1_impl(py, &item1, expected_shape, dtype_type_error)?;
    if out0.as_ptr() == out1.as_ptr()
        || bounds_overlap(typed_byte_bounds(&out0), typed_byte_bounds(&out1))
    {
        return Err(PyValueError::new_err(
            "out buffers must not share memory with each other.",
        ));
    }
    Ok((out0, out1))
}

/// Validate a 2-tuple (or 2-list) `out=(out0, out1)` matching `dromic._rhumb_numpy._validate_out2`.
pub fn validate_out2<'py>(
    py: Python<'py>,
    out_obj: &Bound<'py, PyAny>,
    expected_shape: &[usize],
) -> PyResult<F64ArrayPair<'py>> {
    validate_out2_impl(py, out_obj, expected_shape, false)
}

/// Validate a 2-tuple (or 2-list) `out=(out0, out1)` matching `dromic._geodesic._check_out_tuple`.
pub fn validate_out2_geod<'py>(
    py: Python<'py>,
    out_obj: &Bound<'py, PyAny>,
    expected_shape: &[usize],
) -> PyResult<F64ArrayPair<'py>> {
    validate_out2_impl(py, out_obj, expected_shape, true)
}

/// Validate a 3-tuple (or 3-list) `out=(out0, out1, out2)` matching `_geodesic._check_out_tuple`.
pub fn validate_out3<'py>(
    py: Python<'py>,
    out_obj: &Bound<'py, PyAny>,
    expected_shape: &[usize],
) -> PyResult<F64ArrayTriple<'py>> {
    let (item0, item1, item2) = if let Ok(tup) = out_obj.cast::<PyTuple>() {
        if tup.len() != 3 {
            return Err(PyValueError::new_err(format!(
                "out must contain exactly 3 arrays, got {}.",
                tup.len()
            )));
        }
        (tup.get_item(0)?, tup.get_item(1)?, tup.get_item(2)?)
    } else if let Ok(lst) = out_obj.cast::<PyList>() {
        if lst.len() != 3 {
            return Err(PyValueError::new_err(format!(
                "out must contain exactly 3 arrays, got {}.",
                lst.len()
            )));
        }
        (lst.get_item(0)?, lst.get_item(1)?, lst.get_item(2)?)
    } else {
        return Err(PyTypeError::new_err(
            "out must be a 3-tuple of float64 ndarrays.",
        ));
    };
    let out0 = validate_out1_impl(py, &item0, expected_shape, true)?;
    let out1 = validate_out1_impl(py, &item1, expected_shape, true)?;
    let out2 = validate_out1_impl(py, &item2, expected_shape, true)?;
    let b0 = typed_byte_bounds(&out0);
    let b1 = typed_byte_bounds(&out1);
    let b2 = typed_byte_bounds(&out2);
    if out0.as_ptr() == out1.as_ptr()
        || out0.as_ptr() == out2.as_ptr()
        || out1.as_ptr() == out2.as_ptr()
        || bounds_overlap(b0, b1)
        || bounds_overlap(b0, b2)
        || bounds_overlap(b1, b2)
    {
        return Err(PyValueError::new_err(
            "out buffers must not share memory with each other.",
        ));
    }
    Ok((out0, out1, out2))
}

/// Compute NumPy broadcast shape of an arbitrary slice of shapes and total element count.
pub fn broadcast_shape_many(shapes: &[&[usize]]) -> PyResult<(Vec<usize>, usize)> {
    if shapes.is_empty() {
        return Ok((Vec::new(), 1));
    }
    let first = shapes[0];
    if shapes[1..].iter().all(|&s| s == first) {
        let mut n: usize = 1;
        for &d in first {
            n = n
                .checked_mul(d)
                .ok_or_else(|| PyValueError::new_err("Broadcast output size overflows usize."))?;
        }
        return Ok((first.to_vec(), n));
    }
    let ndim = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut out = vec![1usize; ndim];
    for &s in shapes {
        let off = ndim - s.len();
        for (i, &d) in s.iter().enumerate() {
            let cur = out[off + i];
            if cur == 1 {
                out[off + i] = d;
            } else if d != 1 && d != cur {
                return Err(PyValueError::new_err(
                    "shape mismatch: objects cannot be broadcast to a single shape.",
                ));
            }
        }
    }
    let mut n: usize = 1;
    for &d in &out {
        n = n
            .checked_mul(d)
            .ok_or_else(|| PyValueError::new_err("Broadcast output size overflows usize."))?;
    }
    Ok((out, n))
}

/// Obtain a mutable `&mut [f64]` slice to a validated, C-contiguous, writeable `PyArrayDyn<f64>`.
///
/// # Safety
/// Caller MUST ensure:
/// 1. `arr` is C-contiguous and writeable (verified by `validate_out1` or newly allocated).
/// 2. No active shared or mutable Rust references alias `arr`'s backing memory (all aliased
///    inputs must already have been copied into owned `Vec`s, and `out0`/`out1` proven disjoint).
#[inline]
#[allow(clippy::mut_from_ref)]
pub unsafe fn out_as_slice_mut<'a>(
    arr: &'a Bound<'_, PyArrayDyn<f64>>,
    len: usize,
) -> &'a mut [f64] {
    if len == 0 {
        return &mut [];
    }
    // SAFETY: Checked by caller invariants above.
    unsafe { std::slice::from_raw_parts_mut(arr.data(), len) }
}

/// Zero-copy `f64` or `f32` NumPy input array handle.
pub enum FloatInput<'py> {
    F64(Bound<'py, PyArrayDyn<f64>>),
    F32(Bound<'py, PyArrayDyn<f32>>),
}

impl<'py> FloatInput<'py> {
    /// Extract a `FloatInput` with zero copies for native `float64`/`float32` ndarrays,
    /// falling back to `numpy.asarray(obj, dtype=float64)` for other dtypes or array-likes.
    #[inline]
    pub fn from_py(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        if let Ok(a) = obj.cast::<PyArrayDyn<f64>>() {
            return Ok(Self::F64(a.clone()));
        }
        if let Ok(a) = obj.cast::<PyArrayDyn<f32>>() {
            return Ok(Self::F32(a.clone()));
        }
        let np = py.import("numpy")?;
        let coerced = np.call_method1("asarray", (obj, f64::get_dtype(py)))?;
        let arr = coerced
            .cast::<PyArrayDyn<f64>>()
            .map_err(|_| PyTypeError::new_err("Failed to coerce input to float64 ndarray."))?;
        Ok(Self::F64(arr.clone()))
    }

    #[inline]
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::F64(a) => a.shape(),
            Self::F32(a) => a.shape(),
        }
    }

    #[inline]
    pub fn strides(&self) -> &[isize] {
        match self {
            Self::F64(a) => a.strides(),
            Self::F32(a) => a.strides(),
        }
    }

    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape().len()
    }

    #[inline]
    pub fn size(&self) -> usize {
        match self {
            Self::F64(a) => a.len(),
            Self::F32(a) => a.len(),
        }
    }

    #[inline]
    pub fn is_f32(&self) -> bool {
        matches!(self, Self::F32(_))
    }

    #[inline]
    pub fn is_c_contiguous(&self) -> bool {
        match self {
            Self::F64(a) => a.is_c_contiguous(),
            Self::F32(a) => a.is_c_contiguous(),
        }
    }

    #[inline]
    pub fn byte_bounds(&self) -> Option<(usize, usize)> {
        match self {
            Self::F64(a) => typed_byte_bounds(a),
            Self::F32(a) => typed_byte_bounds(a),
        }
    }

    /// True if this input is a scalar / 0-D / size-1 / stride-0 broadcast constant.
    #[inline]
    pub fn is_constant(&self) -> bool {
        let sz = self.size();
        sz == 1 || (sz > 0 && self.strides().iter().all(|&s| s == 0))
    }

    /// Read element `[0, 0, ...]` as `f64` (caller guarantees `size() > 0`).
    #[inline]
    pub fn first_f64(&self) -> f64 {
        match self {
            Self::F64(a) => unsafe { *a.data() },
            Self::F32(a) => unsafe { (*a.data()) as f64 },
        }
    }

    /// Borrow `&[f64]` directly if C-contiguous `f64` and disjoint from `out_bounds`,
    /// otherwise copy into an owned `Vec<f64>`. Requires `self.shape() == out_shape` or
    /// broadcasts `self` to `out_shape`.
    pub fn materialize_f64<'a>(
        &'a self,
        out_shape: &[usize],
        out_len: usize,
        out_bounds: &[Option<(usize, usize)>],
    ) -> CowSlice<'a, f64> {
        let same_shape = self.shape() == out_shape;
        let aliased = overlaps_any(self.byte_bounds(), out_bounds);
        if same_shape
            && self.is_c_contiguous()
            && !aliased
            && let Self::F64(a) = self
        {
            if out_len == 0 {
                return CowSlice::Borrowed(&[]);
            }
            // SAFETY: `a` is C-contiguous `f64` of length `out_len` and proven disjoint from outputs.
            let slice = unsafe { std::slice::from_raw_parts(a.data(), out_len) };
            return CowSlice::Borrowed(slice);
        }
        let mut buf = Vec::with_capacity(out_len);
        if out_len == 0 {
            return CowSlice::Owned(buf);
        }
        if same_shape && self.is_c_contiguous() {
            match self {
                Self::F64(a) => {
                    // SAFETY: `a` is C-contiguous of length `out_len`; reading BEFORE outputs are borrowed mutably.
                    let s = unsafe { std::slice::from_raw_parts(a.data(), out_len) };
                    buf.extend_from_slice(s);
                }
                Self::F32(a) => {
                    let s = unsafe { std::slice::from_raw_parts(a.data(), out_len) };
                    buf.extend(s.iter().map(|&v| v as f64));
                }
            }
            return CowSlice::Owned(buf);
        }
        if self.is_constant() {
            buf.resize(out_len, self.first_f64());
            return CowSlice::Owned(buf);
        }
        broadcast_copy_to_f64(self, out_shape, out_len, &mut buf);
        CowSlice::Owned(buf)
    }

    /// Borrow `&[f32]` directly if C-contiguous `f32`, same shape, and disjoint from `out_bounds`,
    /// otherwise copy into an owned `Vec<f32>`. Caller guarantees `self.is_f32()` and
    /// `self.shape() == out_shape` and `self.is_c_contiguous()`.
    #[inline]
    pub fn borrow_or_copy_f32<'a>(
        &'a self,
        out_len: usize,
        out_bounds: &[Option<(usize, usize)>],
    ) -> CowSlice<'a, f32> {
        let Self::F32(a) = self else {
            unreachable!("borrow_or_copy_f32 called on F64 input");
        };
        if out_len == 0 {
            return CowSlice::Borrowed(&[]);
        }
        // SAFETY: `a` is C-contiguous `f32` of length `out_len`.
        let s = unsafe { std::slice::from_raw_parts(a.data(), out_len) };
        if overlaps_any(typed_byte_bounds(a), out_bounds) {
            CowSlice::Owned(s.to_vec())
        } else {
            CowSlice::Borrowed(s)
        }
    }

    /// Extract a length-`m` vector if this input varies ONLY along axis 0 of `(m, k)`
    /// (i.e. shape `(m, 1)` or `(m, k)` with `strides[1] == 0`, or a constant).
    pub fn extract_axis0_f64(
        &self,
        m: usize,
        out_bounds: &[Option<(usize, usize)>],
    ) -> Option<CowSlice<'_, f64>> {
        let sh = self.shape();
        let st = self.strides();
        if self.is_constant() {
            return Some(CowSlice::Owned(vec![self.first_f64(); m]));
        }
        if sh.len() == 2 && sh[0] == m && (sh[1] == 1 || st[1] == 0) {
            let stride0 = st[0];
            if let Self::F64(a) = self
                && stride0 == 8
                && !overlaps_any(typed_byte_bounds(a), out_bounds)
            {
                // SAFETY: stride along axis 0 is 8 bytes, length m, disjoint from outputs.
                let s = unsafe { std::slice::from_raw_parts(a.data(), m) };
                return Some(CowSlice::Borrowed(s));
            }
            let mut buf = Vec::with_capacity(m);
            match self {
                Self::F64(a) => {
                    let base = a.data() as *const u8;
                    for i in 0..m {
                        let ptr = unsafe { base.offset((i as isize) * stride0) as *const f64 };
                        buf.push(unsafe { *ptr });
                    }
                }
                Self::F32(a) => {
                    let base = a.data() as *const u8;
                    for i in 0..m {
                        let ptr = unsafe { base.offset((i as isize) * stride0) as *const f32 };
                        buf.push(unsafe { *ptr } as f64);
                    }
                }
            }
            return Some(CowSlice::Owned(buf));
        }
        None
    }

    /// Extract a length-`k` vector if this input varies ONLY along axis 1 of `(m, k)`
    /// (i.e. shape `(k,)`, `(1, k)`, `(m, k)` with `strides[0] == 0`, or a constant).
    pub fn extract_axis1_f64(
        &self,
        k: usize,
        out_bounds: &[Option<(usize, usize)>],
    ) -> Option<CowSlice<'_, f64>> {
        let sh = self.shape();
        let st = self.strides();
        if self.is_constant() {
            return Some(CowSlice::Owned(vec![self.first_f64(); k]));
        }
        let stride_k = if sh.len() == 1 && sh[0] == k {
            st[0]
        } else if sh.len() == 2 && sh[1] == k && (sh[0] == 1 || st[0] == 0) {
            st[1]
        } else {
            return None;
        };
        if let Self::F64(a) = self
            && stride_k == 8
            && !overlaps_any(typed_byte_bounds(a), out_bounds)
        {
            let s = unsafe { std::slice::from_raw_parts(a.data(), k) };
            return Some(CowSlice::Borrowed(s));
        }
        let mut buf = Vec::with_capacity(k);
        match self {
            Self::F64(a) => {
                let base = a.data() as *const u8;
                for j in 0..k {
                    let ptr = unsafe { base.offset((j as isize) * stride_k) as *const f64 };
                    buf.push(unsafe { *ptr });
                }
            }
            Self::F32(a) => {
                let base = a.data() as *const u8;
                for j in 0..k {
                    let ptr = unsafe { base.offset((j as isize) * stride_k) as *const f32 };
                    buf.push(unsafe { *ptr } as f64);
                }
            }
        }
        Some(CowSlice::Owned(buf))
    }
}

/// Borrowed-or-owned contiguous slice (Send + Sync for `py.detach`).
pub enum CowSlice<'a, T> {
    Borrowed(&'a [T]),
    Owned(Vec<T>),
}

impl<'a, T> CowSlice<'a, T> {
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v.as_slice(),
        }
    }
}

/// Compute NumPy broadcast shape of 4 shapes and total element count.
pub fn broadcast_shape4(
    s0: &[usize],
    s1: &[usize],
    s2: &[usize],
    s3: &[usize],
) -> PyResult<(Vec<usize>, usize)> {
    // Fast path: identical shapes (99% case)
    if s0 == s1 && s0 == s2 && s0 == s3 {
        let mut n: usize = 1;
        for &d in s0 {
            n = n
                .checked_mul(d)
                .ok_or_else(|| PyValueError::new_err("Broadcast output size overflows usize."))?;
        }
        return Ok((s0.to_vec(), n));
    }
    let ndim = s0.len().max(s1.len()).max(s2.len()).max(s3.len());
    let mut out = vec![1usize; ndim];
    for s in [s0, s1, s2, s3] {
        let off = ndim - s.len();
        for (i, &d) in s.iter().enumerate() {
            let cur = out[off + i];
            if cur == 1 {
                out[off + i] = d;
            } else if d != 1 && d != cur {
                return Err(PyValueError::new_err(format!(
                    "shape mismatch: objects cannot be broadcast to a single shape ({}, {}, {}, {}).",
                    format_shape(s0),
                    format_shape(s1),
                    format_shape(s2),
                    format_shape(s3),
                )));
            }
        }
    }
    let mut n: usize = 1;
    for &d in &out {
        n = n
            .checked_mul(d)
            .ok_or_else(|| PyValueError::new_err("Broadcast output size overflows usize."))?;
    }
    Ok((out, n))
}

/// Materialize an arbitrary strided / negative-strided / broadcast `FloatInput` into `dst`
/// in C-contiguous order matching `out_shape`.
fn broadcast_copy_to_f64(
    inp: &FloatInput<'_>,
    out_shape: &[usize],
    out_len: usize,
    dst: &mut Vec<f64>,
) {
    debug_assert!(out_len > 0);
    let ndim = out_shape.len();
    let in_sh = inp.shape();
    let in_st = inp.strides();
    let off = ndim - in_sh.len();

    let mut eff_strides = vec![0isize; ndim];
    for i in 0..in_sh.len() {
        eff_strides[off + i] = if in_sh[i] == 1 && out_shape[off + i] > 1 {
            0
        } else {
            in_st[i]
        };
    }

    // Fast 1-D strided loop (e.g., arr[::-1], arr[::2])
    if ndim == 1 {
        let st0 = eff_strides[0];
        match inp {
            FloatInput::F64(a) => {
                let base = a.data() as *const u8;
                for i in 0..out_len {
                    let p = unsafe { base.offset((i as isize) * st0) as *const f64 };
                    dst.push(unsafe { *p });
                }
            }
            FloatInput::F32(a) => {
                let base = a.data() as *const u8;
                for i in 0..out_len {
                    let p = unsafe { base.offset((i as isize) * st0) as *const f32 };
                    dst.push(unsafe { *p } as f64);
                }
            }
        }
        return;
    }

    // General N-D odometer with tight inner loop over the last dimension
    let inner_len = out_shape[ndim - 1];
    let inner_stride = eff_strides[ndim - 1];
    let outer_dims = &out_shape[..ndim - 1];
    let outer_strides = &eff_strides[..ndim - 1];
    let outer_count = out_len / inner_len;
    let mut idx = vec![0usize; outer_dims.len()];

    match inp {
        FloatInput::F64(a) => {
            let base = a.data() as *const u8;
            let mut outer_byte_off: isize = 0;
            for _ in 0..outer_count {
                let row_ptr = unsafe { base.offset(outer_byte_off) };
                if inner_stride == 8 {
                    let s = unsafe { std::slice::from_raw_parts(row_ptr as *const f64, inner_len) };
                    dst.extend_from_slice(s);
                } else if inner_stride == 0 {
                    let v = unsafe { *(row_ptr as *const f64) };
                    dst.resize(dst.len() + inner_len, v);
                } else {
                    for j in 0..inner_len {
                        let p =
                            unsafe { row_ptr.offset((j as isize) * inner_stride) as *const f64 };
                        dst.push(unsafe { *p });
                    }
                }
                // Advance odometer
                for d in (0..outer_dims.len()).rev() {
                    idx[d] += 1;
                    outer_byte_off += outer_strides[d];
                    if idx[d] < outer_dims[d] {
                        break;
                    }
                    outer_byte_off -= (idx[d] as isize) * outer_strides[d];
                    idx[d] = 0;
                }
            }
        }
        FloatInput::F32(a) => {
            let base = a.data() as *const u8;
            let mut outer_byte_off: isize = 0;
            for _ in 0..outer_count {
                let row_ptr = unsafe { base.offset(outer_byte_off) };
                if inner_stride == 4 {
                    let s = unsafe { std::slice::from_raw_parts(row_ptr as *const f32, inner_len) };
                    dst.extend(s.iter().map(|&v| v as f64));
                } else if inner_stride == 0 {
                    let v = unsafe { *(row_ptr as *const f32) } as f64;
                    dst.resize(dst.len() + inner_len, v);
                } else {
                    for j in 0..inner_len {
                        let p =
                            unsafe { row_ptr.offset((j as isize) * inner_stride) as *const f32 };
                        dst.push(unsafe { *p } as f64);
                    }
                }
                for d in (0..outer_dims.len()).rev() {
                    idx[d] += 1;
                    outer_byte_off += outer_strides[d];
                    if idx[d] < outer_dims[d] {
                        break;
                    }
                    outer_byte_off -= (idx[d] as isize) * outer_strides[d];
                    idx[d] = 0;
                }
            }
        }
    }
}

/// Extract a fixed-length `[f64; N]` buffer from a 1-D NumPy array (e.g., 11-f64 `RhumbPoint`,
/// 17-f64 `RhumbLine`, 29-f64 `Ellipsoid`), zero-copy when C-contiguous `f64`.
#[inline]
pub fn extract_fixed_f64<const N: usize>(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<[f64; N]> {
    let arr = obj.cast::<PyArray1<f64>>().map_err(|_| {
        PyTypeError::new_err(format!("{name} must be a 1-D float64 numpy.ndarray."))
    })?;
    if arr.len() != N {
        return Err(PyValueError::new_err(format!(
            "{name} must have length {N}, got {}.",
            arr.len()
        )));
    }
    let mut out = [0.0f64; N];
    if arr.is_c_contiguous() {
        // SAFETY: C-contiguous `f64` of length `N`.
        let s = unsafe { std::slice::from_raw_parts(arr.data(), N) };
        out.copy_from_slice(s);
    } else {
        let base = arr.data() as *const u8;
        let stride = arr.strides()[0];
        for (i, slot) in out.iter_mut().enumerate() {
            let p = unsafe { base.offset((i as isize) * stride) as *const f64 };
            *slot = unsafe { *p };
        }
    }
    Ok(out)
}

/// Extract a contiguous `(M, 2)` coordinate pair into `(lats, lons)` `Vec<f64>`s,
/// validating shape and safely copying before any aliased `out=` write.
pub fn extract_coords_2d(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    let inp = FloatInput::from_py(py, obj)?;
    let sh = inp.shape();
    if sh.len() != 2 || sh[1] != 2 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (N, 2) of (lat, lon) pairs, got {}.",
            format_shape(sh)
        )));
    }
    let m = sh[0];
    let mut lats = Vec::with_capacity(m);
    let mut lons = Vec::with_capacity(m);
    if m == 0 {
        return Ok((lats, lons));
    }
    let st = inp.strides();
    let s0 = st[0];
    let s1 = st[1];
    match &inp {
        FloatInput::F64(a) => {
            if a.is_c_contiguous() {
                let raw = unsafe { std::slice::from_raw_parts(a.data(), m * 2) };
                for &[la, lo] in raw.as_chunks::<2>().0 {
                    lats.push(la);
                    lons.push(lo);
                }
            } else {
                let base = a.data() as *const u8;
                for i in 0..m {
                    let row = unsafe { base.offset((i as isize) * s0) };
                    lats.push(unsafe { *(row as *const f64) });
                    lons.push(unsafe { *(row.offset(s1) as *const f64) });
                }
            }
        }
        FloatInput::F32(a) => {
            let base = a.data() as *const u8;
            for i in 0..m {
                let row = unsafe { base.offset((i as isize) * s0) };
                lats.push(unsafe { *(row as *const f32) } as f64);
                lons.push(unsafe { *(row.offset(s1) as *const f32) } as f64);
            }
        }
    }
    Ok((lats, lons))
}

/// Extract a 2-D C-contiguous `f64` array of shape `(V, COLS)` (e.g. `(V, 11)` table state or
/// `(V, 3)` ECEF), borrowing zero-copy when C-contiguous or copying if strided.
pub fn extract_table_2d<'py, const COLS: usize>(
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<(Bound<'py, PyArray2<f64>>, usize, bool)> {
    let arr = obj.cast::<PyArray2<f64>>().map_err(|_| {
        PyTypeError::new_err(format!("{name} must be a 2-D float64 numpy.ndarray."))
    })?;
    let sh = arr.shape();
    if sh[1] != COLS {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (V, {COLS}), got {}.",
            format_shape(sh)
        )));
    }
    Ok((arr.clone(), sh[0], arr.is_c_contiguous()))
}

/// Borrow or materialize a `(V, COLS)` `PyArray2<f64>` as a flat `CowSlice<f64>` of length `V * COLS`.
pub fn borrow_or_copy_2d<'a, const COLS: usize>(
    arr: &'a Bound<'_, PyArray2<f64>>,
    v: usize,
    is_c: bool,
) -> CowSlice<'a, f64> {
    if v == 0 {
        return CowSlice::Borrowed(&[]);
    }
    if is_c {
        let s = unsafe { std::slice::from_raw_parts(arr.data(), v * COLS) };
        return CowSlice::Borrowed(s);
    }
    let mut out = Vec::with_capacity(v * COLS);
    let base = arr.data() as *const u8;
    let st = arr.strides();
    let s0 = st[0];
    let s1 = st[1];
    for i in 0..v {
        let row = unsafe { base.offset((i as isize) * s0) };
        for c in 0..COLS {
            let p = unsafe { row.offset((c as isize) * s1) as *const f64 };
            out.push(unsafe { *p });
        }
    }
    CowSlice::Owned(out)
}

/// Validate an existing 1-D C-contiguous writeable `f64` output slice of exact length `n`
/// (used by in-place `table_*_edges` / `table_*_1tok` calls).
pub fn validate_out_1d_f64<'py>(
    py: Python<'py>,
    out_obj: &Bound<'py, PyAny>,
    n: usize,
    name: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let untyped = out_obj
        .cast::<PyUntypedArray>()
        .map_err(|_| PyTypeError::new_err(format!("{name} must be a numpy.ndarray.")))?;
    let f64_dt = f64::get_dtype(py);
    if !untyped.dtype().is_equiv_to(&f64_dt) {
        return Err(PyValueError::new_err(format!(
            "{name} must have dtype float64, got {}.",
            untyped.dtype()
        )));
    }
    let arr = out_obj
        .cast::<PyArray1<f64>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 1-D float64 ndarray.")))?;
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be C-contiguous."
        )));
    }
    if !is_array_writeable(arr) {
        return Err(PyValueError::new_err(format!("{name} must be writeable.")));
    }
    if arr.len() != n {
        return Err(PyValueError::new_err(format!(
            "{name} length {} does not match expected length {n}.",
            arr.len()
        )));
    }
    Ok(arr.clone())
}

/// Construct `dromic_core::pool::ExecOpts` with consistent `threads` precedence.
#[inline]
pub fn make_exec_opts(
    threads: Option<usize>,
    parallel: bool,
    parallel_threshold: usize,
) -> dromic_core::pool::ExecOpts {
    dromic_core::pool::ExecOpts {
        parallel: resolve_parallel(threads, parallel),
        parallel_threshold: parallel_threshold.max(1),
        threads,
    }
}

/// Zero-copy read of a fixed-length `N`-element 1-D `f64` buffer when C-contiguous,
/// with stack-allocated strided fallback (zero heap allocation).
#[inline]
pub fn with_fixed_f64<const N: usize, R>(
    obj: &Bound<'_, PyAny>,
    name: &str,
    f: impl FnOnce(&[f64]) -> R,
) -> PyResult<R> {
    let py = obj.py();
    let p = obj.as_ptr();
    // Ultra-fast raw `PyArrayObject` path (~5 CPU cycles, 0 NumPy C-API calls) for exact 1-D
    // C-contiguous native `float64` state buffers (`RhumbPoint`, `RhumbLine`, `EllipsoidParams`).
    unsafe {
        if pyo3::ffi::Py_TYPE(p) == pyarray_type_ptr(py) {
            let fa = _PyArray_GET_ITEM_DATA(p.cast::<PyArrayObject>());
            let req = NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED;
            if (*fa).nd == 1 && *(*fa).dimensions as usize == N && ((*fa).flags & req) == req {
                let d = _PyDataType_GET_ITEM_DATA((*fa).descr);
                if (*d).type_num == NPY_TYPES::NPY_DOUBLE as std::ffi::c_int
                    && is_native_byteorder((*d).byteorder as u8)
                {
                    let s = std::slice::from_raw_parts((*fa).data.cast::<f64>(), N);
                    return Ok(f(s));
                }
            }
        }
    }
    let arr = obj.cast::<PyArray1<f64>>().map_err(|_| {
        PyTypeError::new_err(format!("{name} must be a 1-D float64 numpy.ndarray."))
    })?;
    if arr.len() != N {
        return Err(PyValueError::new_err(format!(
            "{name} must have length {N}, got {}.",
            arr.len()
        )));
    }
    if arr.is_c_contiguous() {
        // SAFETY: C-contiguous `f64` of exact length `N`.
        let s = unsafe { std::slice::from_raw_parts(arr.data(), N) };
        return Ok(f(s));
    }
    let mut tmp = [0.0f64; N];
    let base = arr.data() as *const u8;
    let stride = arr.strides()[0];
    for (i, slot) in tmp.iter_mut().enumerate() {
        let p = unsafe { base.offset((i as isize) * stride) as *const f64 };
        *slot = unsafe { *p };
    }
    Ok(f(&tmp))
}

/// Extract a 1-D `isize` (`np.intp`) array handle (zero-copy when already `np.intp`).
#[inline]
pub fn extract_isize_1d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Bound<'py, PyArray1<isize>>> {
    if let Ok(a) = obj.cast::<PyArray1<isize>>() {
        return Ok(a.clone());
    }
    let np = py.import("numpy")?;
    let coerced = np.call_method1("ascontiguousarray", (obj, isize::get_dtype(py)))?;
    let arr = coerced
        .cast::<PyArray1<isize>>()
        .map_err(|_| PyTypeError::new_err(format!("{name} must be a 1-D intp index array.")))?;
    Ok(arr.clone())
}

/// Borrow `&[isize]` zero-copy if C-contiguous and disjoint from `out_bounds`, else copy.
#[inline]
pub fn borrow_or_copy_isize_1d<'a>(
    arr: &'a Bound<'_, PyArray1<isize>>,
    out_bounds: &[Option<(usize, usize)>],
) -> CowSlice<'a, isize> {
    let n = arr.len();
    if n == 0 {
        return CowSlice::Borrowed(&[]);
    }
    if arr.is_c_contiguous() && !overlaps_any(typed_byte_bounds(arr), out_bounds) {
        let s = unsafe { std::slice::from_raw_parts(arr.data(), n) };
        return CowSlice::Borrowed(s);
    }
    let mut out = Vec::with_capacity(n);
    if arr.is_c_contiguous() {
        let s = unsafe { std::slice::from_raw_parts(arr.data(), n) };
        out.extend_from_slice(s);
    } else {
        let base = arr.data() as *const u8;
        let stride = arr.strides()[0];
        for i in 0..n {
            let p = unsafe { base.offset((i as isize) * stride) as *const isize };
            out.push(unsafe { *p });
        }
    }
    CowSlice::Owned(out)
}

/// Obtain a mutable `&mut [f64]` slice to a validated, C-contiguous, writeable 1-D `PyArray1<f64>`.
///
/// # Safety
/// Caller MUST ensure `arr` is C-contiguous, writeable, and disjoint from all active slices.
#[inline]
#[allow(clippy::mut_from_ref)]
pub unsafe fn out_1d_as_slice_mut<'a>(
    arr: &'a Bound<'_, PyArray1<f64>>,
    len: usize,
) -> &'a mut [f64] {
    if len == 0 {
        return &mut [];
    }
    unsafe { std::slice::from_raw_parts_mut(arr.data(), len) }
}

/// Silence unused import lint if `npyffi` is accessed via constants only.
#[allow(dead_code)]
fn _check_npyffi_available() {
    let _ = npyffi::NPY_ARRAY_WRITEABLE;
}
