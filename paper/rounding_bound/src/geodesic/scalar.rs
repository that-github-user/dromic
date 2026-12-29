//! Names that the inverse problem refers to. The distance never gets here.

#[derive(Copy, Clone, Debug)]
pub struct GeodesicEllipsoid;

pub(crate) const OUT_ALL: u32 = 0;
pub(crate) const OUT_AZIMUTH: u32 = 0;
pub(crate) const OUT_DISTANCE: u32 = 0;

#[derive(Copy, Clone, Debug)]
pub struct GenInverseResult {
    pub s12: f64,
}

impl GenInverseResult {
    pub(crate) fn columns(&self) -> [f64; 8] {
        unreachable!()
    }
}

pub(crate) fn ang_diff_geod(_: f64, _: f64) -> (f64, f64) {
    unreachable!()
}

pub(crate) fn gen_inverse_ellipsoid(
    _: &GeodesicEllipsoid,
    _: f64,
    _: f64,
    _: f64,
    _: f64,
    _: u32,
) -> GenInverseResult {
    unreachable!()
}

pub(crate) fn gen_inverse_karney(
    _: &GeodesicEllipsoid,
    _: f64,
    _: f64,
    _: f64,
    _: f64,
    _: u32,
) -> GenInverseResult {
    unreachable!()
}
