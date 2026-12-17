//! Scalar WGS84 geodesy, rhumb lines, precomputed lines, and polygon area.
//!
//! Run with: `cargo run -p dromic-core --example scalar_geodesy`

use dromic_core::{Ellipsoid, RhumbLine};

fn main() {
    let wgs84 = Ellipsoid::WGS84;

    // Norfolk, VA -> Portsmouth, UK (latitude first, degrees, meters)
    let (lat1, lon1) = (36.85, -76.29);
    let (lat2, lon2) = (50.80, -1.09);

    let (g_azi1, g_azi2, g_s12) = wgs84.geodesic_inverse(lat1, lon1, lat2, lon2);
    let (r_azi, r_s12) = wgs84.rhumb_inverse(lat1, lon1, lat2, lon2);

    println!("Norfolk -> Portsmouth (WGS84):");
    println!("  Geodesic: distance = {g_s12:.3} m, azi1 = {g_azi1:.4} deg, azi2 = {g_azi2:.4} deg");
    println!("  Rhumb:    distance = {r_s12:.3} m, azi  = {r_azi:.4} deg");
    println!("  Rhumb excess: {:.3} m", r_s12 - g_s12);

    // Precomputed geodesic and rhumb lines for repeated sampling
    let (g_line, g_len) = wgs84.geodesic_line_between(lat1, lon1, lat2, lon2);
    let (r_line, r_len) = RhumbLine::from_inverse(lat1, lon1, lat2, lon2);

    let (g_mid_lat, g_mid_lon, g_mid_azi) = g_line.position_scalar(0.5 * g_len);
    let (r_mid_lat, r_mid_lon) = r_line.position(0.5 * r_len);
    println!("  Geodesic midpoint: ({g_mid_lat:.6}, {g_mid_lon:.6}), azi = {g_mid_azi:.4} deg");
    println!("  Rhumb midpoint:    ({r_mid_lat:.6}, {r_mid_lon:.6})");

    // 1x1 degree equatorial cell polygon area & perimeter
    let lats = [0.0, 0.0, 1.0, 1.0];
    let lons = [0.0, 1.0, 1.0, 0.0];
    let (g_area, g_perim) = wgs84.geodesic_polygon_area_perimeter(&lats, &lons, false);
    let (r_area, r_perim) = wgs84.rhumb_polygon_area_perimeter(&lats, &lons, false);
    println!("1x1 deg equatorial cell:");
    println!("  Geodesic: area = {g_area:.2} m^2, perimeter = {g_perim:.2} m");
    println!("  Rhumb:    area = {r_area:.2} m^2, perimeter = {r_perim:.2} m");
}
