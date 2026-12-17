//! Loxodrome-orthodrome (rhumb-geodesic) ray, segment, and range intersections.
//!
//! Run with: `cargo run -p dromic-core --example loxodrome_orthodrome`

use dromic_core::Ellipsoid;

fn main() {
    let wgs84 = Ellipsoid::WGS84;

    // 1. Closest intersection of a geodesic ray and a rhumb line
    let (lat, lon, s_geod, s_rhumb) =
        wgs84.geodesic_rhumb_intersect(0.0, 0.0, 45.0, 0.0, 2.0, 315.0);
    println!("Ray intersection (WGS84):");
    println!("  point   = ({lat:.8}, {lon:.8})");
    println!("  s_geod  = {s_geod:.3} m, s_rhumb = {s_rhumb:.3} m");

    // 2. Finite segment intersections with ergonomic slice/iterator access
    // A trans-equatorial S-curve geodesic crossed by an oblique rhumb segment can hit 2+ times
    let hits = wgs84
        .geodesic_rhumb_segment_intersections(-40.0, 0.0, 40.0, 120.0, -35.0, 5.0, 35.0, 115.0);
    println!("Segment intersections found: {}", hits.len());
    for (i, hit) in hits.iter().enumerate() {
        println!(
            "  hit[{i}]: ({:.6}, {:.6}), s_geod = {:.2} m, s_rhumb = {:.2} m",
            hit.lat, hit.lon, hit.s_geod, hit.s_rhumb
        );
    }

    // 3. Enumerate multiple crossings along a 20,000 km geodesic arc
    let within = wgs84.geodesic_rhumb_intersections_within(
        0.0,
        0.0,
        45.0,
        10.0,
        0.0,
        90.0,
        0.0,
        20_000_000.0,
        None,
        16,
    );
    println!(
        "Crossings of parallel lat=10 deg within 20,000 km: {}",
        within.len()
    );
    for hit in &within {
        println!(
            "  ({:.6}, {:.6}) at s_geod = {:.2} m",
            hit.lat, hit.lon, hit.s_geod
        );
    }
}
