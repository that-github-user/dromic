//! Multi-ISA SIMD batch solvers and `RhumbPointTable` graph / spatial queries.
//!
//! Run with: `cargo run -p dromic-core --example batch_simd`

use dromic_core::pool::ExecOpts;
use dromic_core::simd::active_isa;
use dromic_core::{Ellipsoid, RhumbPointTable};

fn main() {
    println!("Active SIMD ISA: {}", active_isa().as_str());

    let lat1 = [
        36.85, 37.7749, -33.8688, 51.5074, 35.6762, 40.7128, -22.9068, 1.3521,
    ];
    let lon1 = [
        -76.29, -122.4194, 151.2093, -0.1278, 139.6503, -74.0060, -43.1729, 103.8198,
    ];
    let lat2 = [
        50.80, 40.7128, 35.6762, 48.8566, 37.5665, 51.5074, 38.7223, -33.8688,
    ];
    let lon2 = [
        -1.09, -74.0060, 139.6503, 2.3522, 126.9780, -0.1278, -9.1393, 151.2093,
    ];

    let mut g_azi1 = [0.0; 8];
    let mut g_azi2 = [0.0; 8];
    let mut g_s12 = [0.0; 8];
    let mut r_s12 = [0.0; 8];

    Ellipsoid::WGS84.geodesic_inverse_batch(
        &lat1,
        &lon1,
        &lat2,
        &lon2,
        &mut g_azi1,
        &mut g_azi2,
        &mut g_s12,
        ExecOpts::SERIAL,
    );
    Ellipsoid::WGS84.rhumb_distance_batch(
        &lat1,
        &lon1,
        &lat2,
        &lon2,
        &mut r_s12,
        ExecOpts::default(),
    );

    for i in 0..lat1.len() {
        println!(
            "  Leg {i}: geodesic = {:11.3} m (azi1 = {:7.3} deg), rhumb = {:11.3} m",
            g_s12[i], g_azi1[i], r_s12[i]
        );
    }

    // Build a precomputed WGS84 vertex table for indexed edge and k-NN queries
    let mut table = RhumbPointTable::new(&lat1, &lon1, ExecOpts::SERIAL).unwrap();
    table.ensure_ecef(ExecOpts::SERIAL);

    let mut edge_dists = [0.0; 3];
    table.distance_edges(&[0, 1, 3], &[5, 4, 2], &mut edge_dists, ExecOpts::SERIAL);
    println!("Indexed edge rhumb distances (m): {edge_dists:.2?}");

    let (nearest_idx, nearest_dists) =
        table.nearest_k_geodesic(48.8566, 2.3522, 3, ExecOpts::SERIAL);
    println!("3 nearest origins to Paris (geodesic):");
    for (idx, d) in nearest_idx.iter().zip(nearest_dists.iter()) {
        println!("  vertex {idx}: {d:.2} m");
    }
}
