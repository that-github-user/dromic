//! Names that the inverse problem refers to. The distance never gets here.
use super::scalar::GeodesicEllipsoid;
use crate::simd::SimdF64;

pub const MODE_BOTH: u8 = 0;
pub const MODE_DIST: u8 = 1;
pub const MODE_AZI: u8 = 2;
pub const MODE_DIST_AREA: u8 = 3;
pub(crate) const MODE_START: u8 = 4;
pub(crate) const MODE_ALL: u8 = 5;
pub(crate) const MODE_DIST_SLOPES: u8 = 6;
pub(crate) const MODE_SLOPES: u8 = 7;

pub(crate) struct AreaSeries;

impl AreaSeries {
    pub(crate) fn new(_: &GeodesicEllipsoid) -> Self {
        unreachable!()
    }
}

pub(crate) fn area_simd<S: SimdF64>(_: [S; 2], _: [S; 4], _: [S; 2], _: &AreaSeries) -> S {
    unreachable!()
}
