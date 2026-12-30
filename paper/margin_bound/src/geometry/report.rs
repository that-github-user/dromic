//! Runs all covers and prints their results.

use super::guess::Rough;
use super::{ends, levels, samples, spots};
use crate::near;

/// The largest flattening that the kernels accept.
const FLATTEST: f64 = 1.0 / 290.0;

fn print(name: &str, numbers: &[(&str, f64)]) {
    let list: Vec<String> = numbers.iter().map(|(name, x)| format!("\"{name}\": {x:e}")).collect();
    println!("\"{name}\": {{{}}},", list.join(", "));
}

pub(crate) fn main() {
    if let Some(count) = std::env::args().nth(1) {
        let count = count.parse().expect("a number of lines");
        println!("{{");
        print("samples_wgs84", &samples::run(count, 1.0 / 298.257_223_563));
        print("samples_flattest", &samples::run(count, FLATTEST));
        println!("\"lines\": {count}\n}}");
        return;
    }
    let rough = Rough::new(FLATTEST, [0.0; 3]);
    near::ELLIPSOIDS
        .set(samples::constants(FLATTEST).map(|(x, round)| (x as f32, round)).to_vec())
        .unwrap();
    println!("{{");
    // Both limits only decide how far the boxes are divided
    let (found, boxes) = ends::cover(&rough, 2.0, [1.25e-6, 5e-6]);
    let s = found.starts;
    print(
        "ends",
        &[
            ("turns", found.turns),
            ("sheet", found.sheet),
            ("other", found.other),
            ("costs", found.costs),
            ("x_1", s.x_1),
            ("s_1", s.s_1),
            ("m_r", s.m_r),
            ("vertex", s.vertex),
            ("node", s.turns),
            ("boxes", boxes as f64),
        ],
    );
    let limit = spots::Values { value: 6.4e-6, polynomial: 1.5e-5, steep: 5e-5, there: 5e-5 };
    let (v, boxes) = spots::values(&s, &rough, 0.5, limit);
    print(
        "values",
        &[
            ("value", v.value),
            ("polynomial", v.polynomial),
            ("steep", v.steep),
            ("there", v.there),
            ("boxes", boxes as f64),
        ],
    );
    let (c, boxes) = spots::costs(&s, &rough, 0.5, spots::Costs { arc: 3.9e-6, cost: 6e-6 });
    print("costs", &[("arc", c.arc), ("cost", c.cost), ("boxes", boxes as f64)]);
    let limit = spots::Given { place: 8e-7, sheet: 1.8e-6, certain: 0.05 };
    let (most, boxes) = spots::given(&s, &rough, 0.5, limit);
    print(
        "given",
        &[
            ("place", limit.place),
            ("sheet", limit.sheet),
            ("certain", limit.certain),
            ("part", most),
            ("boxes", boxes as f64),
        ],
    );
    let (s, boxes) = levels::starts(&rough, 0.05);
    print(
        "vertices",
        &[
            ("c0", s.c0),
            ("k", s.k),
            ("open", s.open),
            ("arc", s.arc),
            ("lon", s.lon),
            ("wave", s.wave),
            ("revolution", s.revolution),
            ("shift", s.shift),
            ("boxes", boxes as f64),
        ],
    );
    let (p, boxes) = levels::places(&s, &rough, 0.05);
    print(
        "levels",
        &[
            ("arc", p.arc),
            ("lon", p.lon),
            ("cos_sq", p.cos_sq),
            ("sin", p.sin),
            ("rest", p.rest),
            ("length", p.length),
            ("boxes", boxes as f64),
        ],
    );
    println!("\"flattening\": {FLATTEST:e}\n}}");
}
