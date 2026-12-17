//! Optional [`geo_types`] interoperability (`feature = "geo-types"`).
//!
//! # Coordinate Order Convention
//!
//! `geo-types` uses Cartesian `(x, y) = (longitude, latitude)` order, whereas `dromic-core`
//! uses geographic `(lat, lon)` order. All conversions and helpers in this module translate
//! between `geo_types::Coord { x: lon, y: lat }` / `geo_types::Point::new(lon, lat)` and
//! `(lat, lon)` automatically.

use alloc::vec::Vec;

use geo_types::{Coord, LineString, MultiPoint, Point, Polygon};

use crate::ellipsoid::Ellipsoid;
use crate::error::DromicError;
use crate::geometry::rhumb_geodesic::GeodRhumbHit;
use crate::pool::ExecOpts;
use crate::rhumb::matrix::rhumb_path_length_f64;
use crate::rhumb_types::{RhumbPoint, RhumbPointTable};

/// Geographic `(lat, lon)` coordinate in degrees with bidirectional `From`/`Into` conversions
/// for [`geo_types::Point`] and [`geo_types::Coord`] (`x = lon`, `y = lat`).
#[derive(Copy, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LatLon {
    /// Geodetic latitude in degrees (`[-90, 90]`).
    pub lat: f64,
    /// Geodetic longitude in degrees.
    pub lon: f64,
}

impl LatLon {
    /// Create a new `(lat, lon)` coordinate in degrees.
    #[inline]
    pub const fn new(lat: f64, lon: f64) -> Self {
        Self { lat, lon }
    }
}

impl From<(f64, f64)> for LatLon {
    #[inline]
    fn from((lat, lon): (f64, f64)) -> Self {
        Self { lat, lon }
    }
}

impl From<LatLon> for (f64, f64) {
    #[inline]
    fn from(p: LatLon) -> Self {
        (p.lat, p.lon)
    }
}

impl From<Coord<f64>> for LatLon {
    #[inline]
    fn from(c: Coord<f64>) -> Self {
        Self { lat: c.y, lon: c.x }
    }
}

impl From<LatLon> for Coord<f64> {
    #[inline]
    fn from(p: LatLon) -> Self {
        Coord { x: p.lon, y: p.lat }
    }
}

impl From<Point<f64>> for LatLon {
    #[inline]
    fn from(p: Point<f64>) -> Self {
        Self {
            lat: p.y(),
            lon: p.x(),
        }
    }
}

impl From<LatLon> for Point<f64> {
    #[inline]
    fn from(p: LatLon) -> Self {
        Point::new(p.lon, p.lat)
    }
}

impl From<GeodRhumbHit> for Coord<f64> {
    #[inline]
    fn from(hit: GeodRhumbHit) -> Self {
        Coord {
            x: hit.lon,
            y: hit.lat,
        }
    }
}

impl From<GeodRhumbHit> for Point<f64> {
    #[inline]
    fn from(hit: GeodRhumbHit) -> Self {
        Point::new(hit.lon, hit.lat)
    }
}

impl From<RhumbPoint> for Coord<f64> {
    #[inline]
    fn from(pt: RhumbPoint) -> Self {
        Coord {
            x: pt.lon(),
            y: pt.lat(),
        }
    }
}

impl From<RhumbPoint> for Point<f64> {
    #[inline]
    fn from(pt: RhumbPoint) -> Self {
        Point::new(pt.lon(), pt.lat())
    }
}

impl From<Coord<f64>> for RhumbPoint {
    #[inline]
    fn from(c: Coord<f64>) -> Self {
        RhumbPoint::new(c.y, c.x)
    }
}

impl From<Point<f64>> for RhumbPoint {
    #[inline]
    fn from(p: Point<f64>) -> Self {
        RhumbPoint::new(p.y(), p.x())
    }
}

impl From<&LineString<f64>> for RhumbPointTable {
    fn from(line: &LineString<f64>) -> Self {
        let (lats, lons) = linestring_to_lat_lon(line);
        RhumbPointTable::new(&lats, &lons, ExecOpts::SERIAL)
            .expect("linestring_to_lat_lon returns equal-length vectors")
    }
}

impl From<&MultiPoint<f64>> for RhumbPointTable {
    fn from(mp: &MultiPoint<f64>) -> Self {
        let mut lats = Vec::with_capacity(mp.0.len());
        let mut lons = Vec::with_capacity(mp.0.len());
        for pt in &mp.0 {
            lats.push(pt.y());
            lons.push(pt.x());
        }
        RhumbPointTable::new(&lats, &lons, ExecOpts::SERIAL)
            .expect("MultiPoint extraction produces equal-length vectors")
    }
}

impl From<&RhumbPointTable> for LineString<f64> {
    fn from(table: &RhumbPointTable) -> Self {
        let mut coords = Vec::with_capacity(table.len());
        for i in 0..table.len() {
            if let Some(pt) = table.point(i) {
                coords.push(Coord {
                    x: pt.lon(),
                    y: pt.lat(),
                });
            }
        }
        LineString::new(coords)
    }
}

/// Extract parallel `(lats, lons)` degree vectors from a [`geo_types::LineString`] (`x = lon, y = lat`).
pub fn linestring_to_lat_lon(line: &LineString<f64>) -> (Vec<f64>, Vec<f64>) {
    let mut lats = Vec::with_capacity(line.0.len());
    let mut lons = Vec::with_capacity(line.0.len());
    for c in &line.0 {
        lats.push(c.y);
        lons.push(c.x);
    }
    (lats, lons)
}

/// Build a [`geo_types::LineString`] (`x = lon, y = lat`) from equal-length `(lats, lons)` slices.
pub fn lat_lon_to_linestring(lats: &[f64], lons: &[f64]) -> Result<LineString<f64>, DromicError> {
    if lats.len() != lons.len() {
        return Err(DromicError::LengthMismatch {
            expected: lats.len(),
            actual: lons.len(),
        });
    }
    let coords = lats
        .iter()
        .zip(lons.iter())
        .map(|(&lat, &lon)| Coord { x: lon, y: lat })
        .collect();
    Ok(LineString::new(coords))
}

/// Extract a closed ring's vertices for polygon area computation, stripping a duplicated closing
/// vertex if present so Karney's closed-polygon accumulator does not double-count a zero-length edge.
fn ring_to_open_lat_lon(ring: &LineString<f64>) -> (Vec<f64>, Vec<f64>) {
    let coords = &ring.0;
    let n = if coords.len() >= 2 && coords.first() == coords.last() {
        coords.len() - 1
    } else {
        coords.len()
    };
    let mut lats = Vec::with_capacity(n);
    let mut lons = Vec::with_capacity(n);
    for c in &coords[..n] {
        lats.push(c.y);
        lons.push(c.x);
    }
    (lats, lons)
}

/// Compute hole-aware geodesic `(area_m2, perimeter_m)` of a [`geo_types::Polygon`] on `ell`.
///
/// The returned `area_m2` is `|exterior_area| - sum(|hole_area|)` (unsigned net surface area in
/// square meters, invariant to exterior/interior ring winding direction) and `perimeter_m` is the
/// sum of the exterior and interior ring geodesic perimeters in meters.
pub fn geodesic_polygon_area_perimeter_geo(poly: &Polygon<f64>, ell: &Ellipsoid) -> (f64, f64) {
    let (ext_lats, ext_lons) = ring_to_open_lat_lon(poly.exterior());
    if ext_lats.is_empty() {
        return (0.0, 0.0);
    }
    let (ext_area, mut perim) = ell.geodesic_polygon_area_perimeter(&ext_lats, &ext_lons, false);
    if !ext_area.is_finite() || !perim.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let mut area = ext_area.abs();
    for hole in poly.interiors() {
        let (h_lats, h_lons) = ring_to_open_lat_lon(hole);
        if h_lats.is_empty() {
            continue;
        }
        let (h_area, h_perim) = ell.geodesic_polygon_area_perimeter(&h_lats, &h_lons, false);
        if !h_area.is_finite() || !h_perim.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        area -= h_area.abs();
        perim += h_perim;
    }
    (area, perim)
}

/// Compute hole-aware rhumb `(area_m2, perimeter_m)` of a [`geo_types::Polygon`] on `ell`.
///
/// The returned `area_m2` is `|exterior_area| - sum(|hole_area|)` (unsigned net surface area in
/// square meters) and `perimeter_m` is the sum of the exterior and interior ring rhumb perimeters.
pub fn rhumb_polygon_area_perimeter_geo(poly: &Polygon<f64>, ell: &Ellipsoid) -> (f64, f64) {
    let (ext_lats, ext_lons) = ring_to_open_lat_lon(poly.exterior());
    if ext_lats.is_empty() {
        return (0.0, 0.0);
    }
    let (ext_area, mut perim) = ell.rhumb_polygon_area_perimeter(&ext_lats, &ext_lons, false);
    if !ext_area.is_finite() || !perim.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let mut area = ext_area.abs();
    for hole in poly.interiors() {
        let (h_lats, h_lons) = ring_to_open_lat_lon(hole);
        if h_lats.is_empty() {
            continue;
        }
        let (h_area, h_perim) = ell.rhumb_polygon_area_perimeter(&h_lats, &h_lons, false);
        if !h_area.is_finite() || !h_perim.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        area -= h_area.abs();
        perim += h_perim;
    }
    (area, perim)
}

/// Compute total geodesic length in meters of a [`geo_types::LineString`] on `ell`.
pub fn geodesic_linestring_length(line: &LineString<f64>, ell: &Ellipsoid, opts: ExecOpts) -> f64 {
    let (lats, lons) = linestring_to_lat_lon(line);
    ell.geodesic_path_length(&lats, &lons, opts)
}

/// Compute total WGS84 rhumb length in meters of a [`geo_types::LineString`].
pub fn rhumb_linestring_length_wgs84(line: &LineString<f64>, opts: ExecOpts) -> f64 {
    let (lats, lons) = linestring_to_lat_lon(line);
    rhumb_path_length_f64(&lats, &lons, opts)
}

/// Compute geodesic distance in meters between two [`geo_types::Point`] values (`x = lon, y = lat`).
#[inline]
pub fn geodesic_point_distance(p1: Point<f64>, p2: Point<f64>, ell: &Ellipsoid) -> f64 {
    ell.geodesic_distance(p1.y(), p1.x(), p2.y(), p2.x())
}

/// Compute rhumb distance in meters between two [`geo_types::Point`] values (`x = lon, y = lat`).
#[inline]
pub fn rhumb_point_distance(p1: Point<f64>, p2: Point<f64>, ell: &Ellipsoid) -> f64 {
    ell.rhumb_distance(p1.y(), p1.x(), p2.y(), p2.x())
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    #[test]
    fn point_coord_linestring_conversions() {
        let p = Point::new(-76.29, 36.85);
        let ll: LatLon = p.into();
        assert_eq!(ll, LatLon::new(36.85, -76.29));
        let p2: Point<f64> = ll.into();
        assert_eq!(p2, p);

        let c: Coord<f64> = ll.into();
        assert_eq!(
            c,
            Coord {
                x: -76.29,
                y: 36.85
            }
        );
        let ll2: LatLon = c.into();
        assert_eq!(ll2, ll);

        let rp: RhumbPoint = p.into();
        assert_eq!(rp.lat(), 36.85);
        assert_eq!(rp.lon(), -76.29);
        let p_back: Point<f64> = rp.into();
        assert_eq!(p_back, p);

        let ls = lat_lon_to_linestring(&[36.85, 50.80], &[-76.29, -1.09]).unwrap();
        let table = RhumbPointTable::from(&ls);
        assert_eq!(table.len(), 2);
        let ls_back = LineString::from(&table);
        assert_eq!(ls_back, ls);

        let d_g = geodesic_point_distance(
            Point::new(-76.29, 36.85),
            Point::new(-1.09, 50.80),
            &Ellipsoid::WGS84,
        );
        assert_eq!(
            d_g.to_bits(),
            Ellipsoid::WGS84
                .geodesic_distance(36.85, -76.29, 50.80, -1.09)
                .to_bits()
        );
        assert_eq!(
            geodesic_linestring_length(&ls, &Ellipsoid::WGS84, ExecOpts::SERIAL).to_bits(),
            d_g.to_bits()
        );
    }

    #[test]
    fn polygon_with_hole_area_and_perimeter() {
        let ext = LineString::from(vec![
            (0.0, 0.0),
            (2.0, 0.0),
            (2.0, 2.0),
            (0.0, 2.0),
            (0.0, 0.0),
        ]);
        let hole = LineString::from(vec![
            (0.5, 0.5),
            (0.5, 1.5),
            (1.5, 1.5),
            (1.5, 0.5),
            (0.5, 0.5),
        ]);
        let outer_only = Polygon::new(ext.clone(), vec![]);
        let with_hole = Polygon::new(ext, vec![hole.clone()]);
        let hole_poly = Polygon::new(hole, vec![]);

        let (g_outer, gp_outer) =
            geodesic_polygon_area_perimeter_geo(&outer_only, &Ellipsoid::WGS84);
        let (g_hole, gp_hole) = geodesic_polygon_area_perimeter_geo(&hole_poly, &Ellipsoid::WGS84);
        let (g_net, gp_net) = geodesic_polygon_area_perimeter_geo(&with_hole, &Ellipsoid::WGS84);
        assert!((g_net - (g_outer - g_hole)).abs() < 1e-3);
        assert!((gp_net - (gp_outer + gp_hole)).abs() < 1e-6);

        let (r_outer, rp_outer) = rhumb_polygon_area_perimeter_geo(&outer_only, &Ellipsoid::WGS84);
        let (r_hole, rp_hole) = rhumb_polygon_area_perimeter_geo(&hole_poly, &Ellipsoid::WGS84);
        let (r_net, rp_net) = rhumb_polygon_area_perimeter_geo(&with_hole, &Ellipsoid::WGS84);
        assert!((r_net - (r_outer - r_hole)).abs() < 1e-3);
        assert!((rp_net - (rp_outer + rp_hole)).abs() < 1e-6);
    }
}
