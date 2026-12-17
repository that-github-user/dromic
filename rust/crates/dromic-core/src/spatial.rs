//! Compact 3-D ECEF Axis-Aligned Bounding Volume Hierarchies (BVHs) for `O(log N)`
//! spatial pruning with provable zero false eliminations and bit-identical tie-breaking.
//!
//! Provides two flat-array, cache-friendly BVHs:
//! - [`EcefPointBvh`]: indexes valid 3-D WGS84 ECEF vertices for multi-query
//!   `RhumbPointTable` `within_radius` and `nearest_k` (rhumb and geodesic metrics).
//! - `SegmentBvh` (internal): indexes 3-D ECEF polyline legs inflated by their exact Prolate-Spheroid
//!   / Schur-Bow sagitta bounds `delta[k]` for `O(log M)` per-query `nearest_on_path`.
//!
//! ## Exactness Guarantee
//!
//! Because Euclidean 3-D chord length never exceeds geodesic or rhumb surface distance on a
//! convex ellipsoid (`d_box(Q, AABB) <= ||P - Q||_ECEF <= d_geodesic(P, Q) <= d_rhumb(P, Q)`),
//! and every pruning threshold includes conservative multiplicative + additive slack
//! (`r * (1 + eps) + PREFILTER_SLACK_M`), no true optimum or equal-distance tie-break winner
//! can ever be pruned. Final distances are always evaluated by the exact scalar kernel,
//! guaranteeing `0-ULP` bit-identical results (including deterministic ascending-index
//! tie-breaks) versus an exhaustive linear scan.
//!
//! 100% safe Rust (`#![deny(unsafe_code)]`), `#![no_std]` + `alloc` compatible.

#[cfg(any(feature = "std", feature = "alloc"))]
use alloc::{collections::BinaryHeap, vec::Vec};
#[cfg(any(feature = "std", feature = "alloc"))]
use core::cmp::Ordering;

#[cfg(any(feature = "std", feature = "alloc"))]
use crate::nearest_rhumb::PREFILTER_SLACK_M;

/// Maximum number of vertices per [`EcefPointBvh`] leaf node.
#[cfg(any(feature = "std", feature = "alloc"))]
const POINT_LEAF_MAX: usize = 16;

/// Maximum number of legs per [`SegmentBvh`] leaf node.
#[cfg(any(feature = "std", feature = "alloc"))]
const SEG_LEAF_MAX: usize = 8;

/// Maximum BVH recursion depth (safely fits inside fixed 64-entry DFS traversal stacks).
#[cfg(any(feature = "std", feature = "alloc"))]
const MAX_BVH_DEPTH: usize = 56;

/// Axis-aligned 3-D bounding box in WGS84 ECEF meters.
#[cfg(any(feature = "std", feature = "alloc"))]
#[derive(Copy, Clone, Debug)]
struct Aabb3 {
    min: [f64; 3],
    max: [f64; 3],
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl Aabb3 {
    #[inline(always)]
    const fn empty() -> Self {
        Self {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
        }
    }

    #[inline(always)]
    fn expand_point(&mut self, p: [f64; 3]) {
        if p[0] < self.min[0] {
            self.min[0] = p[0];
        }
        if p[1] < self.min[1] {
            self.min[1] = p[1];
        }
        if p[2] < self.min[2] {
            self.min[2] = p[2];
        }
        if p[0] > self.max[0] {
            self.max[0] = p[0];
        }
        if p[1] > self.max[1] {
            self.max[1] = p[1];
        }
        if p[2] > self.max[2] {
            self.max[2] = p[2];
        }
    }

    #[inline(always)]
    fn expand_box(&mut self, other: &Self) {
        if other.min[0] < self.min[0] {
            self.min[0] = other.min[0];
        }
        if other.min[1] < self.min[1] {
            self.min[1] = other.min[1];
        }
        if other.min[2] < self.min[2] {
            self.min[2] = other.min[2];
        }
        if other.max[0] > self.max[0] {
            self.max[0] = other.max[0];
        }
        if other.max[1] > self.max[1] {
            self.max[1] = other.max[1];
        }
        if other.max[2] > self.max[2] {
            self.max[2] = other.max[2];
        }
    }

    #[inline(always)]
    fn longest_axis(&self) -> (usize, f64) {
        let ex = self.max[0] - self.min[0];
        let ey = self.max[1] - self.min[1];
        let ez = self.max[2] - self.min[2];
        if ex >= ey && ex >= ez {
            (0, ex)
        } else if ey >= ez {
            (1, ey)
        } else {
            (2, ez)
        }
    }

    /// Exact IEEE-monotonic lower bound on squared Euclidean distance from `q` to any point in `self`.
    #[inline(always)]
    fn dist_sq(&self, qx: f64, qy: f64, qz: f64) -> f64 {
        let dx = (self.min[0] - qx).max(0.0).max(qx - self.max[0]);
        let dy = (self.min[1] - qy).max(0.0).max(qy - self.max[1]);
        let dz = (self.min[2] - qz).max(0.0).max(qz - self.max[2]);
        dx * dx + dy * dy + dz * dz
    }
}

/// Flat 64-byte pre-order BVH node.
///
/// - If `count > 0`: leaf covering `first..first + count` in the reordered primitive array.
/// - If `count == 0`: internal node with `left = node_idx + 1` and `right = first`.
#[cfg(any(feature = "std", feature = "alloc"))]
#[derive(Copy, Clone, Debug)]
struct BvhNode {
    bbox: Aabb3,
    first: usize,
    count: usize,
}

/// Max-heap entry ordered by ascending `(dist, idx)` so popping removes the worst candidate.
#[cfg(any(feature = "std", feature = "alloc"))]
#[derive(Copy, Clone, Debug)]
struct ExactHeapItem {
    dist: f64,
    idx: usize,
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl PartialEq for ExactHeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.idx == other.idx
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl Eq for ExactHeapItem {}

#[cfg(any(feature = "std", feature = "alloc"))]
impl PartialOrd for ExactHeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl Ord for ExactHeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

/// Compact 3-D ECEF Bounding Volume Hierarchy over valid table vertices.
///
/// Built lazily once for repeated `within_radius` / `nearest_k` queries on a `RhumbPointTable`.
/// Every query is read-only (`&self`) and `Send + Sync`, safe for concurrent multi-threaded use.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
#[derive(Clone, Debug)]
pub struct EcefPointBvh {
    n_total: usize,
    nodes: Vec<BvhNode>,
    coords: Vec<[f64; 3]>,
    indices: Vec<usize>,
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl EcefPointBvh {
    /// Build a 3-D ECEF BVH from flat `(V * 3)` WGS84 ECEF coordinates.
    ///
    /// Vertices with non-finite coordinates (`NaN` / `±Inf`) are omitted automatically.
    pub fn build(ecef: &[f64]) -> Self {
        let v = ecef.len() / 3;
        let pts = ecef[..v * 3].as_chunks::<3>().0;

        let mut items: Vec<([f64; 3], usize)> = Vec::with_capacity(v);
        for (i, &p) in pts.iter().enumerate() {
            if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
                items.push((p, i));
            }
        }

        let n_valid = items.len();
        if n_valid == 0 {
            return Self {
                n_total: v,
                nodes: Vec::new(),
                coords: Vec::new(),
                indices: Vec::new(),
            };
        }

        let mut nodes = Vec::with_capacity((n_valid / (POINT_LEAF_MAX / 2)).max(1) * 2);
        Self::build_recursive(&mut items, 0, n_valid, 0, &mut nodes);

        let mut coords = Vec::with_capacity(n_valid);
        let mut indices = Vec::with_capacity(n_valid);
        for (p, idx) in items {
            coords.push(p);
            indices.push(idx);
        }

        Self {
            n_total: v,
            nodes,
            coords,
            indices,
        }
    }

    fn build_recursive(
        items: &mut [([f64; 3], usize)],
        lo: usize,
        hi: usize,
        depth: usize,
        nodes: &mut Vec<BvhNode>,
    ) {
        let mut bbox = Aabb3::empty();
        for &(p, _) in &items[lo..hi] {
            bbox.expand_point(p);
        }
        let count = hi - lo;
        let (axis, extent) = bbox.longest_axis();

        if count <= POINT_LEAF_MAX || depth >= MAX_BVH_DEPTH || extent == 0.0 {
            nodes.push(BvhNode {
                bbox,
                first: lo,
                count,
            });
            return;
        }

        let mid = lo + count / 2;
        items[lo..hi].select_nth_unstable_by(mid - lo, |a, b| {
            a.0[axis].total_cmp(&b.0[axis]).then_with(|| a.1.cmp(&b.1))
        });

        let node_idx = nodes.len();
        nodes.push(BvhNode {
            bbox,
            first: 0,
            count: 0,
        });

        Self::build_recursive(items, lo, mid, depth + 1, nodes);
        let right_idx = nodes.len();
        nodes[node_idx].first = right_idx;
        Self::build_recursive(items, mid, hi, depth + 1, nodes);
    }

    /// Total number of rows in the source ECEF buffer (including invalid rows).
    #[inline]
    pub const fn n_total(&self) -> usize {
        self.n_total
    }

    /// Number of valid finite vertices indexed by this BVH.
    #[inline]
    pub fn n_valid(&self) -> usize {
        self.indices.len()
    }

    /// Returns `true` if no valid vertices are indexed.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Return ascending `isize` indices of all valid vertices with squared ECEF chord distance
    /// `<= r_guard_sq` from `(qx, qy, qz)`.
    pub fn within_radius_candidates(
        &self,
        qx: f64,
        qy: f64,
        qz: f64,
        r_guard_sq: f64,
    ) -> Vec<isize> {
        if self.nodes.is_empty()
            || r_guard_sq.is_nan()
            || r_guard_sq < 0.0
            || !(qx.is_finite() && qy.is_finite() && qz.is_finite())
        {
            return Vec::new();
        }

        let mut out = Vec::new();
        if self.nodes[0].bbox.dist_sq(qx, qy, qz) > r_guard_sq {
            return out;
        }

        let mut stack = [0usize; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let ni = stack[sp];
            let node = self.nodes[ni];
            if node.count > 0 {
                let end = node.first + node.count;
                for i in node.first..end {
                    let p = self.coords[i];
                    let dx = p[0] - qx;
                    let dy = p[1] - qy;
                    let dz = p[2] - qz;
                    if dx * dx + dy * dy + dz * dz <= r_guard_sq {
                        out.push(self.indices[i] as isize);
                    }
                }
            } else {
                let left = ni + 1;
                let right = node.first;
                if self.nodes[right].bbox.dist_sq(qx, qy, qz) <= r_guard_sq {
                    stack[sp] = right;
                    sp += 1;
                }
                if self.nodes[left].bbox.dist_sq(qx, qy, qz) <= r_guard_sq {
                    stack[sp] = left;
                    sp += 1;
                }
            }
        }

        out.sort_unstable();
        out
    }

    /// Single-pass exact branch-and-bound `k`-nearest query over any surface metric bounded below
    /// by Euclidean 3-D ECEF chord distance (`||P - Q||_ECEF <= eval_exact(idx)`).
    ///
    /// Guarantees zero false eliminations and bit-identical ascending `(dist, idx)` tie-breaking.
    pub fn nearest_k_exact<F>(
        &self,
        qx: f64,
        qy: f64,
        qz: f64,
        k: usize,
        eval_exact: F,
    ) -> (Vec<isize>, Vec<f64>)
    where
        F: Fn(usize) -> f64,
    {
        if k == 0 || self.nodes.is_empty() || !(qx.is_finite() && qy.is_finite() && qz.is_finite())
        {
            return (Vec::new(), Vec::new());
        }

        let k_cap = k.min(self.indices.len());
        let mut heap: BinaryHeap<ExactHeapItem> = BinaryHeap::with_capacity(k_cap + 1);
        let mut r_guard_sq = f64::INFINITY;

        let mut stack = [(0usize, 0.0_f64); 64];
        let mut sp = 1usize;
        stack[0] = (0, self.nodes[0].bbox.dist_sq(qx, qy, qz));

        while sp > 0 {
            sp -= 1;
            let (ni, box_d2) = stack[sp];
            if box_d2 > r_guard_sq {
                continue;
            }
            let node = self.nodes[ni];
            if node.count > 0 {
                let end = node.first + node.count;
                for i in node.first..end {
                    let p = self.coords[i];
                    let dx = p[0] - qx;
                    let dy = p[1] - qy;
                    let dz = p[2] - qz;
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 <= r_guard_sq {
                        let orig = self.indices[i];
                        let d = eval_exact(orig);
                        if !d.is_finite() {
                            continue;
                        }
                        let item = ExactHeapItem { dist: d, idx: orig };
                        if heap.len() < k_cap {
                            heap.push(item);
                            if heap.len() == k_cap
                                && let Some(&worst) = heap.peek()
                            {
                                let rg = worst.dist * (1.0 + 1e-11) + PREFILTER_SLACK_M;
                                r_guard_sq = rg * rg;
                            }
                        } else if let Some(&worst) = heap.peek()
                            && item < worst
                        {
                            heap.pop();
                            heap.push(item);
                            if let Some(&new_worst) = heap.peek() {
                                let rg = new_worst.dist * (1.0 + 1e-11) + PREFILTER_SLACK_M;
                                r_guard_sq = rg * rg;
                            }
                        }
                    }
                }
            } else {
                let left = ni + 1;
                let right = node.first;
                let d2_l = self.nodes[left].bbox.dist_sq(qx, qy, qz);
                let d2_r = self.nodes[right].bbox.dist_sq(qx, qy, qz);

                // Push farther child first so the closer child is popped and explored first.
                if d2_l <= d2_r {
                    if d2_r <= r_guard_sq {
                        stack[sp] = (right, d2_r);
                        sp += 1;
                    }
                    if d2_l <= r_guard_sq {
                        stack[sp] = (left, d2_l);
                        sp += 1;
                    }
                } else {
                    if d2_l <= r_guard_sq {
                        stack[sp] = (left, d2_l);
                        sp += 1;
                    }
                    if d2_r <= r_guard_sq {
                        stack[sp] = (right, d2_r);
                        sp += 1;
                    }
                }
            }
        }

        let sorted = heap.into_sorted_vec();
        let mut out_idx = Vec::with_capacity(sorted.len());
        let mut out_d = Vec::with_capacity(sorted.len());
        for item in sorted {
            out_idx.push(item.idx as isize);
            out_d.push(item.dist);
        }
        (out_idx, out_d)
    }
}

/// Compact 3-D ECEF Bounding Volume Hierarchy over polyline legs inflated by their
/// exact Prolate-Spheroid / Schur-Bow sagitta bounds `delta[k]`.
#[cfg(any(feature = "std", feature = "alloc"))]
#[derive(Clone, Debug)]
pub(crate) struct SegmentBvh {
    nodes: Vec<BvhNode>,
    leg_indices: Vec<usize>,
    /// Valid legs whose sagitta bound `delta[k]` is non-finite (e.g. trans-hemispheric > 12.5 Mm);
    /// these are never pruned and are always checked directly.
    unbounded_legs: Vec<usize>,
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[derive(Copy, Clone)]
struct SegBuildItem {
    bbox: Aabb3,
    centroid: [f64; 3],
    leg_idx: usize,
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl SegmentBvh {
    /// Build a segment BVH over polyline legs in ECEF SoA form.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        leg_valid: &[bool],
        ax: &[f64],
        ay: &[f64],
        az: &[f64],
        ux: &[f64],
        uy: &[f64],
        uz: &[f64],
        delta: &[f64],
    ) -> Self {
        let m_legs = leg_valid.len();
        let mut items: Vec<SegBuildItem> = Vec::with_capacity(m_legs);
        let mut unbounded_legs: Vec<usize> = Vec::new();

        for k in 0..m_legs {
            if !leg_valid[k] {
                continue;
            }
            let dk = delta[k];
            if !dk.is_finite() {
                unbounded_legs.push(k);
                continue;
            }
            let x0 = ax[k];
            let y0 = ay[k];
            let z0 = az[k];
            let x1 = x0 + ux[k];
            let y1 = y0 + uy[k];
            let z1 = z0 + uz[k];
            // Inflate segment AABB by conservative sagitta bound so every point on the curve
            // is strictly enclosed inside the AABB.
            let pad = dk * (1.0 + 1e-12) + PREFILTER_SLACK_M;
            let bbox = Aabb3 {
                min: [x0.min(x1) - pad, y0.min(y1) - pad, z0.min(z1) - pad],
                max: [x0.max(x1) + pad, y0.max(y1) + pad, z0.max(z1) + pad],
            };
            let centroid = [0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)];
            items.push(SegBuildItem {
                bbox,
                centroid,
                leg_idx: k,
            });
        }

        let n_bounded = items.len();
        if n_bounded == 0 {
            return Self {
                nodes: Vec::new(),
                leg_indices: Vec::new(),
                unbounded_legs,
            };
        }

        let mut nodes = Vec::with_capacity((n_bounded / (SEG_LEAF_MAX / 2)).max(1) * 2);
        Self::build_recursive(&mut items, 0, n_bounded, 0, &mut nodes);
        let leg_indices = items.into_iter().map(|it| it.leg_idx).collect();

        Self {
            nodes,
            leg_indices,
            unbounded_legs,
        }
    }

    fn build_recursive(
        items: &mut [SegBuildItem],
        lo: usize,
        hi: usize,
        depth: usize,
        nodes: &mut Vec<BvhNode>,
    ) {
        let mut bbox = Aabb3::empty();
        let mut cbbox = Aabb3::empty();
        for it in &items[lo..hi] {
            bbox.expand_box(&it.bbox);
            cbbox.expand_point(it.centroid);
        }
        let count = hi - lo;
        let (axis, extent) = cbbox.longest_axis();

        if count <= SEG_LEAF_MAX || depth >= MAX_BVH_DEPTH || extent == 0.0 {
            nodes.push(BvhNode {
                bbox,
                first: lo,
                count,
            });
            return;
        }

        let mid = lo + count / 2;
        items[lo..hi].select_nth_unstable_by(mid - lo, |a, b| {
            a.centroid[axis]
                .total_cmp(&b.centroid[axis])
                .then_with(|| a.leg_idx.cmp(&b.leg_idx))
        });

        let node_idx = nodes.len();
        nodes.push(BvhNode {
            bbox,
            first: 0,
            count: 0,
        });

        Self::build_recursive(items, lo, mid, depth + 1, nodes);
        let right_idx = nodes.len();
        nodes[node_idx].first = right_idx;
        Self::build_recursive(items, mid, hi, depth + 1, nodes);
    }

    /// Exact branch-and-bound nearest-leg query returning `(leg_idx, xtd_m, atd_m)` bit-identical
    /// (including smaller-leg-index tie-breaking) to an exhaustive linear scan.
    #[inline]
    pub(crate) fn query_nearest<FL, FE>(
        &self,
        qx: f64,
        qy: f64,
        qz: f64,
        leg_lower_bound: FL,
        eval_leg: FE,
    ) -> (isize, f64, f64)
    where
        FL: Fn(usize) -> f64,
        FE: Fn(usize) -> (f64, f64),
    {
        let mut best_idx = usize::MAX;
        let mut best_xtd = f64::NAN;
        let mut best_atd = f64::NAN;
        let mut best_d = f64::INFINITY;
        let mut d_thresh = f64::INFINITY;
        let mut d_thresh_sq = f64::INFINITY;

        // Always check any unbounded (infinite-sagitta) legs first.
        for &k in &self.unbounded_legs {
            let (xk, ak) = eval_leg(k);
            let dk = xk.abs();
            if !dk.is_finite() {
                continue;
            }
            if !best_d.is_finite() || dk < best_d || (dk == best_d && k < best_idx) {
                best_idx = k;
                best_xtd = xk;
                best_atd = ak;
                if dk < best_d || !best_d.is_finite() {
                    best_d = dk;
                    d_thresh = best_d * (1.0 + 1e-9) + PREFILTER_SLACK_M;
                    d_thresh_sq = d_thresh * d_thresh;
                }
            }
        }

        if !self.nodes.is_empty() {
            let mut stack = [(0usize, 0.0_f64); 64];
            let mut sp = 1usize;
            stack[0] = (0, self.nodes[0].bbox.dist_sq(qx, qy, qz));
            let mut leaf_cands = [(0usize, 0.0_f64); SEG_LEAF_MAX];

            while sp > 0 {
                sp -= 1;
                let (ni, box_d2) = stack[sp];
                if box_d2 > d_thresh_sq {
                    continue;
                }
                let node = self.nodes[ni];
                if node.count > 0 {
                    let end = node.first + node.count;
                    if node.count <= SEG_LEAF_MAX {
                        // Compute cheap chord lower bounds for the leaf and sort ascending so the
                        // tightest candidate shrinks `d_thresh` before evaluating neighbors.
                        let mut nc = 0usize;
                        for &k in &self.leg_indices[node.first..end] {
                            let dl = leg_lower_bound(k);
                            if dl <= d_thresh {
                                leaf_cands[nc] = (k, dl);
                                nc += 1;
                            }
                        }
                        // Insertion sort on <= 8 items.
                        for i in 1..nc {
                            let cur = leaf_cands[i];
                            let mut j = i;
                            while j > 0 && leaf_cands[j - 1].1 > cur.1 {
                                leaf_cands[j] = leaf_cands[j - 1];
                                j -= 1;
                            }
                            leaf_cands[j] = cur;
                        }
                        for &(k, dl) in &leaf_cands[..nc] {
                            if dl > d_thresh {
                                break;
                            }
                            let (xk, ak) = eval_leg(k);
                            let dk = xk.abs();
                            if !dk.is_finite() {
                                continue;
                            }
                            if !best_d.is_finite() || dk < best_d || (dk == best_d && k < best_idx)
                            {
                                best_idx = k;
                                best_xtd = xk;
                                best_atd = ak;
                                if dk < best_d || !best_d.is_finite() {
                                    best_d = dk;
                                    d_thresh = best_d * (1.0 + 1e-9) + PREFILTER_SLACK_M;
                                    d_thresh_sq = d_thresh * d_thresh;
                                }
                            }
                        }
                    } else {
                        // Degenerate deep leaf with > SEG_LEAF_MAX coincident segments.
                        for &k in &self.leg_indices[node.first..end] {
                            let dl = leg_lower_bound(k);
                            if dl > d_thresh {
                                continue;
                            }
                            let (xk, ak) = eval_leg(k);
                            let dk = xk.abs();
                            if !dk.is_finite() {
                                continue;
                            }
                            if !best_d.is_finite() || dk < best_d || (dk == best_d && k < best_idx)
                            {
                                best_idx = k;
                                best_xtd = xk;
                                best_atd = ak;
                                if dk < best_d || !best_d.is_finite() {
                                    best_d = dk;
                                    d_thresh = best_d * (1.0 + 1e-9) + PREFILTER_SLACK_M;
                                    d_thresh_sq = d_thresh * d_thresh;
                                }
                            }
                        }
                    }
                } else {
                    let left = ni + 1;
                    let right = node.first;
                    let d2_l = self.nodes[left].bbox.dist_sq(qx, qy, qz);
                    let d2_r = self.nodes[right].bbox.dist_sq(qx, qy, qz);

                    if d2_l <= d2_r {
                        if d2_r <= d_thresh_sq {
                            stack[sp] = (right, d2_r);
                            sp += 1;
                        }
                        if d2_l <= d_thresh_sq {
                            stack[sp] = (left, d2_l);
                            sp += 1;
                        }
                    } else {
                        if d2_l <= d_thresh_sq {
                            stack[sp] = (left, d2_l);
                            sp += 1;
                        }
                        if d2_r <= d_thresh_sq {
                            stack[sp] = (right, d2_r);
                            sp += 1;
                        }
                    }
                }
            }
        }

        if best_idx == usize::MAX || !best_d.is_finite() {
            (-1, f64::NAN, f64::NAN)
        } else {
            (best_idx as isize, best_xtd, best_atd)
        }
    }

    /// Find the leg with minimum ECEF chord distance `(best_k0, best_t)` in `O(log M)` time.
    #[inline]
    pub(crate) fn query_nearest_chord<FC>(
        &self,
        qx: f64,
        qy: f64,
        qz: f64,
        leg_chord_and_t: FC,
    ) -> (usize, f64)
    where
        FC: Fn(usize) -> (f64, f64),
    {
        let mut best_k0 = usize::MAX;
        let mut best_chord = f64::INFINITY;
        let mut best_chord_sq = f64::INFINITY;
        let mut best_t = 0.0_f64;

        for &k in &self.unbounded_legs {
            let (dc, t) = leg_chord_and_t(k);
            if dc < best_chord || (dc == best_chord && k < best_k0) {
                best_chord = dc;
                best_chord_sq = dc * dc;
                best_k0 = k;
                best_t = t;
            }
        }

        if !self.nodes.is_empty() {
            let mut stack = [(0usize, 0.0_f64); 64];
            let mut sp = 1usize;
            stack[0] = (0, self.nodes[0].bbox.dist_sq(qx, qy, qz));

            while sp > 0 {
                sp -= 1;
                let (ni, box_d2) = stack[sp];
                // Because inflated AABB contains the segment, d_box <= d_chord strictly holds.
                if box_d2 > best_chord_sq {
                    continue;
                }
                let node = self.nodes[ni];
                if node.count > 0 {
                    let end = node.first + node.count;
                    for &k in &self.leg_indices[node.first..end] {
                        let (dc, t) = leg_chord_and_t(k);
                        if dc < best_chord || (dc == best_chord && k < best_k0) {
                            best_chord = dc;
                            best_chord_sq = dc * dc;
                            best_k0 = k;
                            best_t = t;
                        }
                    }
                } else {
                    let left = ni + 1;
                    let right = node.first;
                    let d2_l = self.nodes[left].bbox.dist_sq(qx, qy, qz);
                    let d2_r = self.nodes[right].bbox.dist_sq(qx, qy, qz);
                    if d2_l <= d2_r {
                        if d2_r <= best_chord_sq {
                            stack[sp] = (right, d2_r);
                            sp += 1;
                        }
                        if d2_l <= best_chord_sq {
                            stack[sp] = (left, d2_l);
                            sp += 1;
                        }
                    } else {
                        if d2_l <= best_chord_sq {
                            stack[sp] = (left, d2_l);
                            sp += 1;
                        }
                        if d2_r <= best_chord_sq {
                            stack[sp] = (right, d2_r);
                            sp += 1;
                        }
                    }
                }
            }
        }

        (best_k0, best_t)
    }

    /// Collect all valid legs with `leg_lower_bound(k) <= d_thresh` (plus `must_keep` and all
    /// `unbounded_legs`), sorted ascending and deduplicated.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn collect_within_lower_bound<FL>(
        &self,
        qx: f64,
        qy: f64,
        qz: f64,
        d_thresh: f64,
        must_keep: usize,
        leg_lower_bound: FL,
        out: &mut Vec<isize>,
    ) where
        FL: Fn(usize) -> f64,
    {
        let start_len = out.len();
        out.push(must_keep as isize);
        for &k in &self.unbounded_legs {
            if k != must_keep {
                out.push(k as isize);
            }
        }

        if !self.nodes.is_empty() {
            let d_thresh_sq = if d_thresh.is_finite() {
                d_thresh * d_thresh
            } else {
                f64::INFINITY
            };
            if self.nodes[0].bbox.dist_sq(qx, qy, qz) <= d_thresh_sq {
                let mut stack = [0usize; 64];
                let mut sp = 1usize;
                stack[0] = 0;

                while sp > 0 {
                    sp -= 1;
                    let ni = stack[sp];
                    let node = self.nodes[ni];
                    if node.count > 0 {
                        let end = node.first + node.count;
                        for &k in &self.leg_indices[node.first..end] {
                            if k != must_keep && leg_lower_bound(k) <= d_thresh {
                                out.push(k as isize);
                            }
                        }
                    } else {
                        let left = ni + 1;
                        let right = node.first;
                        if self.nodes[right].bbox.dist_sq(qx, qy, qz) <= d_thresh_sq {
                            stack[sp] = right;
                            sp += 1;
                        }
                        if self.nodes[left].bbox.dist_sq(qx, qy, qz) <= d_thresh_sq {
                            stack[sp] = left;
                            sp += 1;
                        }
                    }
                }
            }
        }

        out[start_len..].sort_unstable();
    }
}

#[cfg(all(test, any(feature = "std", feature = "alloc")))]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::pool::ExecOpts;
    use crate::table::{
        RHUMB_POINT_LEN, build_point_table, table_build_ecef, table_nearest_k_geodesic,
        table_nearest_k_geodesic_indexed, table_nearest_k_rhumb, table_nearest_k_rhumb_indexed,
        table_within_radius_ecef_candidates, table_within_radius_geodesic,
        table_within_radius_geodesic_indexed, table_within_radius_rhumb,
        table_within_radius_rhumb_indexed,
    };

    #[test]
    fn ecef_point_bvh_bit_identical_to_linear_scan_with_ties_and_extremes() {
        let mut lats = Vec::new();
        let mut lons = Vec::new();
        let mut rng: u64 = 0xfeed_face_cafe_beef;
        let mut next_f64 = || -> f64 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };
        for _ in 0..4_000 {
            lats.push(-85.0 + 170.0 * next_f64());
            lons.push(-180.0 + 360.0 * next_f64());
        }
        // Inject exact duplicates, wrap-equivalent 3.6e18, poles, and invalid NaN/>90 rows.
        lats.extend_from_slice(&[
            0.0,
            0.0,
            0.0,
            90.0,
            -90.0,
            95.0,
            f64::NAN,
            36.85,
            36.85,
            36.85,
        ]);
        lons.extend_from_slice(&[
            0.0, 360.0, 3.6e18, 0.0, 12.0, 0.0, 0.0, -76.29, -76.29, 283.71,
        ]);
        let v = lats.len();
        let mut state = vec![0.0; v * RHUMB_POINT_LEN];
        let mut ecef = vec![0.0; v * 3];
        build_point_table(&lats, &lons, &mut state, ExecOpts::SERIAL);
        table_build_ecef(&state, &mut ecef, ExecOpts::SERIAL);

        let bvh = EcefPointBvh::build(&ecef);
        assert_eq!(bvh.n_total(), v);
        assert_eq!(bvh.n_valid(), v - 2);

        let queries = [
            (0.0, 0.0),
            (36.85, -76.29),
            (89.9, 179.9),
            (-90.0, 0.0),
            (12.34, -179.95),
            (-45.0, 100.0),
        ];
        for &(qla, qlo) in &queries {
            for &rad in &[0.0, 10_000.0, 250_000.0, 2_000_000.0] {
                let (li, ld) =
                    table_within_radius_rhumb(&state, &ecef, qla, qlo, rad, ExecOpts::SERIAL);
                let (bi, bd) = table_within_radius_rhumb_indexed(&state, &bvh, qla, qlo, rad);
                assert_eq!(
                    li, bi,
                    "rhumb within_radius idx mismatch at ({qla},{qlo}) r={rad}"
                );
                assert_eq!(ld.len(), bd.len());
                for (a, b) in ld.iter().zip(bd.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }

                let (gli, gld) =
                    table_within_radius_geodesic(&state, &ecef, qla, qlo, rad, ExecOpts::SERIAL);
                let (gbi, gbd) = table_within_radius_geodesic_indexed(&state, &bvh, qla, qlo, rad);
                assert_eq!(
                    gli, gbi,
                    "geod within_radius idx mismatch at ({qla},{qlo}) r={rad}"
                );
                for (a, b) in gld.iter().zip(gbd.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }

            for &k in &[1usize, 3, 10, 50, v + 5] {
                let (li, ld) = table_nearest_k_rhumb(&state, &ecef, qla, qlo, k, ExecOpts::SERIAL);
                let (bi, bd) = table_nearest_k_rhumb_indexed(&state, &bvh, qla, qlo, k);
                assert_eq!(
                    li, bi,
                    "rhumb nearest_k idx mismatch at ({qla},{qlo}) k={k}"
                );
                for (a, b) in ld.iter().zip(bd.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }

                let (gli, gld) =
                    table_nearest_k_geodesic(&state, &ecef, qla, qlo, k, ExecOpts::SERIAL);
                let (gbi, gbd) = table_nearest_k_geodesic_indexed(&state, &bvh, qla, qlo, k);
                assert_eq!(
                    gli, gbi,
                    "geod nearest_k idx mismatch at ({qla},{qlo}) k={k}"
                );
                for (a, b) in gld.iter().zip(gbd.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }

        // Direct candidate parity vs SIMD ECEF scan
        let c_lin = table_within_radius_ecef_candidates(
            &ecef,
            ecef[0],
            ecef[1],
            ecef[2],
            500_000.0 * 500_000.0,
            ExecOpts::SERIAL,
        );
        let c_bvh = bvh.within_radius_candidates(ecef[0], ecef[1], ecef[2], 500_000.0 * 500_000.0);
        assert_eq!(c_lin, c_bvh);
    }
}
