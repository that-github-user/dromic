//! Standard geodetic/planetary presets, custom ellipsoids, and typed `DromicError` handling.
//!
//! Run with: `cargo run -p dromic-core --example custom_ellipsoid`

use dromic_core::{DromicError, Ellipsoid};

fn main() -> Result<(), DromicError> {
    let presets = [
        ("WGS84", Ellipsoid::WGS84),
        ("GRS80", Ellipsoid::GRS80),
        ("NAD83", Ellipsoid::NAD83),
        ("CLARKE1866", Ellipsoid::CLARKE1866),
        ("FAI_SPHERE", Ellipsoid::FAI_SPHERE),
        ("MARS", Ellipsoid::MARS),
        ("MOON", Ellipsoid::MOON),
    ];

    println!("10 deg x 10 deg diagonal distance across standard presets:");
    for (name, ell) in presets {
        let g = ell.geodesic_distance(0.0, 0.0, 10.0, 10.0);
        let r = ell.rhumb_distance(0.0, 0.0, 10.0, 10.0);
        println!(
            "  {name:<11} a={:10.1} m  f={:.9}  geod={:11.3} m  rhumb={:11.3} m",
            ell.a(),
            ell.f(),
            g,
            r
        );
    }

    // Construct a custom prolate ellipsoid (f < 0) and a custom oblate body via inverse flattening
    let prolate = Ellipsoid::new(5_000_000.0, -0.005)?;
    let bessel_like = Ellipsoid::from_inv_f(6_377_397.155, 299.152_812_8)?;
    println!(
        "Custom prolate distance: {:.3} m; Bessel-like distance: {:.3} m",
        prolate.geodesic_distance(10.0, 20.0, 30.0, 40.0),
        bessel_like.geodesic_distance(10.0, 20.0, 30.0, 40.0),
    );

    // Typed error handling for invalid ellipsoid parameters
    match Ellipsoid::new(6_378_137.0, 0.05) {
        Ok(_) => unreachable!(),
        Err(DromicError::InvalidFlattening { f }) => {
            println!(
                "Rejected excessive flattening f={f}: {}",
                DromicError::InvalidFlattening { f }
            );
        }
        Err(other) => println!("Unexpected error: {other}"),
    }

    Ok(())
}
