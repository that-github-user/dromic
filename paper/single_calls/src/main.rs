//! Single calls of the compiled solver for lists of problems on WGS84.
//!
//! The counterpart of `geographiclib_batch.cpp`, with the same arguments and the same files.
//! Usage: `single-calls PROBLEM INPUT OUTPUT PASSES`.

use std::process::ExitCode;
use std::time::Instant;
use std::{env, fs, io};

use dromic_core::geodesic::scalar::{geodesic_direct_scalar, geodesic_inverse_scalar};
use dromic_core::geometry::{
    GeodesicHit, geodesic_intersect_scalar, geodesic_intersections_within_into,
    geodesic_segment_intersect_scalar,
};
use dromic_core::rhumb::scalar::{rhumb_direct_scalar, rhumb_inverse_scalar};

/// The results of all problems, and the time per problem in nanoseconds for the best pass.
fn run<const INPUTS: usize, const RESULTS: usize>(
    given: &[f64],
    passes: usize,
    mut solve: impl FnMut(&[f64; INPUTS]) -> [f64; RESULTS],
) -> (Vec<f64>, f64) {
    let (problems, _) = given.as_chunks::<INPUTS>();
    let mut found = vec![0.0; problems.len() * RESULTS];
    let mut best = f64::INFINITY;
    for _ in 0..passes {
        let start = Instant::now();
        for (x, y) in problems.iter().zip(found.as_chunks_mut::<RESULTS>().0) {
            *y = solve(x);
        }
        best = best.min(start.elapsed().as_secs_f64() * 1e9 / problems.len() as f64);
    }
    (found, best)
}

fn main() -> io::Result<ExitCode> {
    let arguments: Vec<String> = env::args().skip(1).collect();
    let [problem, input, output, passes] = arguments.as_slice() else {
        return Ok(ExitCode::FAILURE);
    };
    let bytes = fs::read(input)?;
    let given: Vec<f64> = bytes.as_chunks().0.iter().map(|x| f64::from_ne_bytes(*x)).collect();
    let passes = passes.parse().unwrap_or(1);
    let (found, time) = match problem.as_str() {
        "geodesic_inverse" => run(&given, passes, |&[lat1, lon1, lat2, lon2]| {
            geodesic_inverse_scalar(lat1, lon1, lat2, lon2).into()
        }),
        "geodesic_direct" => run(&given, passes, |&[lat, lon, azi, s12]| {
            geodesic_direct_scalar(lat, lon, azi, s12).into()
        }),
        "geodesic_intersect" => run(&given, passes, |&[lat1, lon1, azi1, lat2, lon2, azi2]| {
            geodesic_intersect_scalar(lat1, lon1, azi1, lat2, lon2, azi2).into()
        }),
        "geodesic_segment_intersect" => {
            run(&given, passes, |&[lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4]| {
                geodesic_segment_intersect_scalar(lat1, lon1, lat2, lon2, lat3, lon3, lat4, lon4)
                    .into()
            })
        }
        // The number of crossings with |s1| + |s2| up to `limit`, and both lengths and the place of each
        "geodesic_intersections_within" => {
            let mut hits = vec![GeodesicHit::NAN; 1024];
            run(&given, passes, |&[lat1, lon1, azi1, lat2, lon2, azi2, limit]| {
                let range = [-limit, limit];
                let count = geodesic_intersections_within_into(
                    lat1, lon1, azi1, lat2, lon2, azi2, range, range, limit, &mut hits,
                );
                [count as f64]
            })
        }
        "rhumb_inverse" => run(&given, passes, |&[lat1, lon1, lat2, lon2]| {
            rhumb_inverse_scalar(lat1, lon1, lat2, lon2).into()
        }),
        "rhumb_direct" => run(&given, passes, |&[lat, lon, azi, s12]| {
            rhumb_direct_scalar(lat, lon, azi, s12).into()
        }),
        _ => return Ok(ExitCode::FAILURE),
    };
    fs::write(output, found.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<_>>())?;
    println!("{} {time}", env!("CARGO_PKG_VERSION"));
    Ok(ExitCode::SUCCESS)
}
