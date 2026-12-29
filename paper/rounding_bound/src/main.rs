//! Proves a bound for the rounding errors of the compiled distance, for all pairs of points.
//!
//! The kernels of `dromic-core` are generic over the type of their numbers. This program compiles the
//! same source files with a type that stands for a whole interval of numbers and that records every
//! operation (`tape.rs`). A box of pairs of points (`cells.rs`) then needs one run for each course that
//! the program can take in it, and the mean value theorem bounds the sum of the effects of all rounding
//! errors (`bounds.rs`). Boxes for which the bound is too large are divided. All boxes together cover
//! all pairs of points with coordinates in double precision, latitudes of up to 90 degrees, and
//! longitudes of up to 360 degrees.
//!
//! ```text
//! rounding-bound CONSTANTS cover               covers all pairs of points
//! rounding-bound CONSTANTS audit COUNT SEED FILE   compares single pairs with their intervals
//! rounding-bound CONSTANTS point KIND P Q L    contributions of the operations at one point
//! rounding-bound - constants                   lists the constants of the program
//! ```
//!
//! `CONSTANTS` is a file with the error of each constant (`paper/rounding_bound.py`).

#[path = "../../../rust/crates/dromic-core/src/constants.rs"]
mod constants;
#[path = "../../../rust/crates/dromic-core/src/simd/mod.rs"]
mod simd;
mod geodesic {
    #[path = "../../../../rust/crates/dromic-core/src/geodesic/inverse_samples.rs"]
    pub(crate) mod inverse_samples;
    pub(crate) mod scalar;
    pub(crate) mod simd;
}
mod audit;
mod bounds;
mod cells;
mod interval;
mod tape;

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use bounds::{Outcome, bound};
use cells::{Cell, Kind, Part, cells};
use geodesic::inverse_samples::InverseSeries;
use interval::I;
use tape::TAPE;

/// Limits that every box has to meet: an error in meters, and one relative to the length.
const LARGEST: f64 = 8.29e-9;
const RELATIVE: f64 = 2.48e-15;
/// Evaluations after which the work on one of the first boxes ends. None comes close to it.
const PATIENCE: usize = 100_000_000;

fn enough(o: &Outcome) -> bool {
    o.runs == 0 || (o.error <= LARGEST && o.error <= RELATIVE * o.shortest)
}

#[derive(Default, Debug, Clone, Copy)]
struct Count {
    boxes: usize,
    runs: usize,
    evaluations: usize,
    largest: f64,
    relative: f64,
    open: usize,
    seconds: f64,
}

/// Divides a box until the bounds of all parts meet the limits.
fn cover(first: Cell, part: Part, series: &InverseSeries) -> Count {
    let mut stack = vec![first];
    let mut n = Count::default();
    let start = Instant::now();
    while let Some(c) = stack.pop() {
        if c.empty() {
            continue;
        }
        n.evaluations += 1;
        if n.evaluations > PATIENCE {
            n.open += stack.len() + 1;
            break;
        }
        match bound(&c, part, series) {
            Some(o) if enough(&o) => {
                n.boxes += 1;
                n.runs += o.runs;
                n.largest = n.largest.max(o.error);
                n.relative = n.relative.max(o.error / o.shortest);
            }
            _ if c.point() => {
                n.open += 1;
                eprintln!("open: {part:?} {c:?}");
            }
            _ => stack.extend(c.split(part)),
        }
    }
    n.seconds = start.elapsed().as_secs_f64();
    n
}

/// Reads the errors of the constants.
fn load(file: &str) {
    let lines = std::fs::read_to_string(file).expect("the file of the constants");
    TAPE.with_borrow_mut(|t| {
        t.known = lines
            .lines()
            .map(|line| {
                let mut words = line.split(' ');
                let bits = u64::from_str_radix(words.next().unwrap(), 16).unwrap();
                (bits, words.next().unwrap().parse().unwrap())
            })
            .collect();
    });
}

fn cover_all(file: &str, series: &InverseSeries) -> bool {
    let parts = [Part::Regular, Part::Antipodal, Part::Cusp];
    let work: Vec<_> =
        parts.iter().flat_map(|&p| cells(p).into_iter().map(move |c| (p, c))).collect();
    let (total, next, start) =
        (Mutex::new([Count::default(); 3]), AtomicUsize::new(0), Instant::now());
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                load(file);
                while let Some(&(part, cell)) = work.get(next.fetch_add(1, Relaxed)) {
                    let n = cover(cell, part, series);
                    if n.seconds > 20.0 {
                        eprintln!("{part:?} {cell:?}: {n:?}");
                    }
                    let all = &mut total.lock().unwrap()[part as usize];
                    all.boxes += n.boxes;
                    all.runs += n.runs;
                    all.evaluations += n.evaluations;
                    all.open += n.open;
                    all.seconds += n.seconds;
                    all.largest = all.largest.max(n.largest);
                    all.relative = all.relative.max(n.relative);
                }
            });
        }
    });
    let total = total.into_inner().unwrap();
    println!("{{\"limits\": [{LARGEST:e}, {RELATIVE:e}], \"first_boxes\": {},", work.len());
    for (part, n) in ["regular", "antipodal", "cusps"].iter().zip(&total) {
        println!(
            " \"{part}\": {{\"boxes\": {}, \"runs\": {}, \"evaluations\": {}, \"largest\": {:e}, \
             \"relative\": {:e}, \"open\": {}, \"cpu_seconds\": {:.1}}},",
            n.boxes, n.runs, n.evaluations, n.largest, n.relative, n.open, n.seconds
        );
    }
    println!(" \"threads\": {threads}, \"seconds\": {:.1}}}", start.elapsed().as_secs_f64());
    total.iter().all(|n| n.open == 0)
}

/// Bound and largest contributions at a single point.
fn show(kind: Kind, x: [f64; 3], series: &InverseSeries) {
    let [p, q, l] = x.map(I::point);
    let cell = Cell { kind, p, q, l };
    println!("{:?}", bound(&cell, Part::Regular, series));
    TAPE.with_borrow(|t| {
        for (name, e) in t.parts().iter().take(40) {
            println!("{:8.3} nm  {name}", e * 1e9);
        }
    });
}

fn main() {
    let series = &InverseSeries::WGS84;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    let number = |x: &str| x.parse::<f64>().expect("a number");
    let kind = |name: &str| match name {
        "same" => Kind::Same,
        "other" => Kind::Other,
        "samelow" => Kind::SameLow,
        "otherlow" => Kind::OtherLow,
        _ => panic!("same, other, samelow, or otherlow"),
    };
    let good = match words[..] {
        ["-", "constants"] => {
            // One pair for each way through the program
            let cell =
                |kind, p, q, l| Cell { kind, p: I::point(p), q: I::point(q), l: I::point(l) };
            TAPE.with_borrow_mut(|t| t.lenient = true);
            for (part, cell) in [
                (Part::Regular, cell(Kind::Other, 15.87, 0.2, 90.0001)),
                (Part::Regular, cell(Kind::Same, 15.87, 0.2, 1.0)),
                (Part::Regular, cell(Kind::Same, 50.0, 1.0, 170.0)),
                (Part::Antipodal, cell(Kind::Other, 85.0, 5.0, 10.0)),
            ] {
                let _ = bound(&cell, part, series);
            }
            TAPE.with_borrow(|t| t.constants().iter().for_each(|c| println!("{:016x}", c.0)));
            true
        }
        [file, "cover"] => cover_all(file, series),
        [file, "audit", count, seed, out] => {
            load(file);
            audit::audit(number(count) as usize, number(seed) as u64, out, enough, series)
        }
        [file, "point", name, p, q, l] => {
            load(file);
            show(kind(name), [p, q, l].map(number), series);
            true
        }
        _ => panic!("see the comment in src/main.rs"),
    };
    std::process::exit(i32::from(!good));
}
