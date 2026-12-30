//! Bounds the errors of the single precision that finds crossings of geodesics and loxodromes.
//!
//! Without arguments the program covers all lines with boxes and prints the bounds. With a number it
//! compares single and double precision for as many random lines.

#[path = "../../rounding_bound/src/interval.rs"]
mod interval;
mod near;
mod plain;
mod simd;
mod geometry {
    pub(crate) mod ahead;
    pub(crate) mod ends;
    #[allow(unused_imports)]
    #[path = "../../../../rust/crates/dromic-core/src/geometry/guess.rs"]
    pub(crate) mod guess;
    pub(crate) mod levels;
    #[path = "../../../../rust/crates/dromic-core/src/geometry/parallel_guess.rs"]
    pub(crate) mod parallel_guess;
    pub(crate) mod report;
    pub(crate) mod samples;
    pub(crate) mod spots;
}

fn main() {
    geometry::report::main();
}
