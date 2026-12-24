//! k-means, with k-means++ seeding and Hamerly-accelerated Lloyd iterations.
//!
//! # Why k-means++ instead of modulo seeding
//!
//! Taking the first `k` vectors verbatim collapses on corpora with runs of
//! near-duplicates, leaving most cells empty and destroying IVF recall.
//! k-means++ samples each next centre with probability proportional to its
//! squared distance from the nearest existing centre.
//!
//! # Why Hamerly's algorithm
//!
//! Standard Lloyd computes all `n × k` point-centroid distances on every
//! iteration. Hamerly's algorithm maintains one upper bound `u[i]` on
//! `d(x_i, c_{a[i]})`, one lower bound `l[i]` on `min_{j != a[i]} d(x_i, c_j)`,
//! and inter-centroid half-distances `s[j] = 0.5 · min_{j' != j} d(c_j, c_{j'})`.
//! Whenever `u[i] <= max(l[i], s[a[i]])` — true for 70–85% of points after the
//! first iteration — point `i` provably cannot switch clusters and all `k`
//! distance evaluations are skipped, while producing the exact same cluster
//! assignments as brute-force Lloyd.

use crate::engine::simd;
use crate::engine::types::{Embedding, EngineError, EngineResult};

/// Relative slack applied to triangle-inequality bounds so f32 rounding can
/// only make Hamerly verify a point, never falsely prune a cluster change.
const BOUND_EPS: f32 = 1e-5;

/// k-means configuration.
#[derive(Debug, Clone, Copy)]
pub struct KMeansConfig {
    /// Number of clusters to produce.
    pub k: usize,
    /// Maximum Lloyd iterations.
    pub max_iter: usize,
    /// Stop early when the fraction of points changing cluster falls below
    /// this. `0.0` disables the check and always runs `max_iter`.
    pub tolerance: f32,
    /// Seed for the k-means++ sampler, so training is reproducible across runs
    /// and across native/wasm builds.
    pub seed: u64,
}

impl Default for KMeansConfig {
    fn default() -> Self {
        Self {
            k: 256,
            max_iter: 12,
            tolerance: 0.001,
            seed: 0x5EED_5EED_5EED_5EED,
        }
    }
}

/// Deterministic xorshift64*. Same stream on every platform, which matters
/// because k-means++ is randomised and we want a snapshot built on x86 to be
/// byte-identical to one built on wasm.
#[derive(Debug, Clone)]
struct Rng(u64);

impl Rng {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[0, 1)`.
    #[inline]
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Result of a training run.
#[derive(Debug, Clone)]
pub struct KMeansResult {
    /// `k` centroids, each `dim` long.
    pub centroids: Vec<Embedding>,
    /// How many points landed in each cluster.
    pub counts: Vec<usize>,
}

/// Train `k` centroids over `points` (row-major flat, `count × dim`).
pub fn train(
    points: &[f32],
    count: usize,
    dim: usize,
    config: KMeansConfig,
) -> EngineResult<KMeansResult> {
    let (flat, counts) = train_flat(points, count, dim, config)?;
    let k = counts.len();
    let mut centroids = Vec::with_capacity(k);
    for c in 0..k {
        centroids.push(flat[c * dim..c * dim + dim].to_vec());
    }
    Ok(KMeansResult { centroids, counts })
}

/// Flat-buffer variant of [`train`] returning `(centroids_flat, counts)` where
/// `centroids_flat` is `k × dim` row-major, avoiding per-centroid `Vec`
/// allocations for internal callers.
pub(crate) fn train_flat(
    points: &[f32],
    count: usize,
    dim: usize,
    config: KMeansConfig,
) -> EngineResult<(Vec<f32>, Vec<usize>)> {
    if dim == 0 {
        return Err(EngineError::new("k-means: dimension must be non-zero"));
    }
    if points.len() < count.saturating_mul(dim) {
        return Err(EngineError::new(
            "k-means: point buffer is shorter than count × dim",
        ));
    }
    if count == 0 || config.k == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    // Cannot have more clusters than points; asking for more produces empty
    // clusters that only waste time in the inner loop.
    let k = config.k.min(count);
    let mut rng = Rng(config.seed | 1);

    let mut centroids = seed_plus_plus(points, count, dim, k, &mut rng);

    // Single-cluster fast path: one mean pass, no distance evaluations needed.
    if k == 1 {
        if config.max_iter > 0 {
            let mut mean = vec![0.0f32; dim];
            for row in 0..count {
                let point = &points[row * dim..row * dim + dim];
                for (slot, &v) in mean.iter_mut().zip(point) {
                    *slot += v;
                }
            }
            let scale = 1.0 / count as f32;
            for v in &mut mean {
                *v *= scale;
            }
            centroids = mean;
        }
        return Ok((centroids, vec![count]));
    }

    let mut counts = vec![0usize; k];
    let mut assignment = vec![0u32; count];
    let mut upper = vec![0.0f32; count];
    let mut lower = vec![0.0f32; count];
    let mut half_dist = vec![0.0f32; k];
    let mut drift = vec![0.0f32; k];
    let mut next_centroids = vec![0.0f32; k * dim];

    // Iteration 0: full assignment establishes exact `upper` and `lower` bounds.
    for row in 0..count {
        let point = &points[row * dim..row * dim + dim];
        let (best, best_d, second_d) = nearest_two(point, &centroids, k, dim);
        assignment[row] = best as u32;
        upper[row] = best_d;
        lower[row] = second_d;
        counts[best] += 1;
    }

    if config.max_iter == 0 {
        return Ok((centroids, counts));
    }

    recompute_centroids(
        points,
        count,
        dim,
        &assignment,
        &counts,
        &centroids,
        &mut next_centroids,
        &mut drift,
    );
    std::mem::swap(&mut centroids, &mut next_centroids);

    // Iterations 1..max_iter: Hamerly triangle-inequality pruning.
    for _ in 1..config.max_iter {
        update_bounds(&mut upper, &mut lower, &assignment, &drift);
        compute_half_dists(&centroids, k, dim, &mut half_dist);

        let mut changed = 0usize;

        for row in 0..count {
            let c = assignment[row] as usize;
            let bound = lower[row].max(half_dist[c]);
            if upper[row].is_finite() && upper[row] <= bound {
                continue;
            }

            let point = &points[row * dim..row * dim + dim];
            let c_slice = &centroids[c * dim..c * dim + dim];
            let exact_sq = simd::l2_sq(point, c_slice);
            let exact_d = if exact_sq.is_nan() {
                f32::INFINITY
            } else {
                exact_sq.sqrt()
            };
            upper[row] = exact_d;

            if exact_d.is_finite() && exact_d <= bound {
                continue;
            }

            let (best, best_d, second_d) = nearest_two(point, &centroids, k, dim);
            upper[row] = best_d;
            lower[row] = second_d;
            if best != c {
                counts[c] = counts[c].saturating_sub(1);
                counts[best] += 1;
                assignment[row] = best as u32;
                changed += 1;
            }
        }

        if changed == 0 {
            break;
        }

        recompute_centroids(
            points,
            count,
            dim,
            &assignment,
            &counts,
            &centroids,
            &mut next_centroids,
            &mut drift,
        );
        std::mem::swap(&mut centroids, &mut next_centroids);

        if changed as f32 <= config.tolerance * count as f32 {
            break;
        }
    }

    Ok((centroids, counts))
}

/// Find the closest and second-closest centroid to `point` (by exact L2),
/// batching 4 centroids at a time via `simd::l2_sq_1x4`.
///
/// Returns `(best_cluster, best_l2, second_l2)`.
#[inline]
fn nearest_two(point: &[f32], centroids: &[f32], k: usize, dim: usize) -> (usize, f32, f32) {
    let mut best = 0usize;
    let mut best_sq = f32::INFINITY;
    let mut second_sq = f32::INFINITY;

    let mut c = 0usize;
    while c + 4 <= k {
        let base = c * dim;
        let d4 = simd::l2_sq_1x4(
            point,
            &centroids[base..base + dim],
            &centroids[base + dim..base + 2 * dim],
            &centroids[base + 2 * dim..base + 3 * dim],
            &centroids[base + 3 * dim..base + 4 * dim],
        );
        for (lane, &raw) in d4.iter().enumerate() {
            let d = if raw.is_nan() { f32::INFINITY } else { raw };
            if d < best_sq {
                second_sq = best_sq;
                best_sq = d;
                best = c + lane;
            } else if d < second_sq {
                second_sq = d;
            }
        }
        c += 4;
    }

    while c < k {
        let base = c * dim;
        let raw = simd::l2_sq(point, &centroids[base..base + dim]);
        let d = if raw.is_nan() { f32::INFINITY } else { raw };
        if d < best_sq {
            second_sq = best_sq;
            best_sq = d;
            best = c;
        } else if d < second_sq {
            second_sq = d;
        }
        c += 1;
    }

    (best, best_sq.sqrt(), second_sq.sqrt())
}

/// Tighten/loosen Hamerly's per-point `upper` and `lower` bounds using the
/// centroid drifts `drift[j] = d(c_j^{old}, c_j^{new})`.
fn update_bounds(upper: &mut [f32], lower: &mut [f32], assignment: &[u32], drift: &[f32]) {
    let mut max_idx = 0usize;
    let mut max_drift = -1.0f32;
    let mut second_drift = 0.0f32;

    for (c, &d) in drift.iter().enumerate() {
        let d = if d.is_nan() { f32::INFINITY } else { d };
        if d > max_drift {
            second_drift = max_drift.max(0.0);
            max_drift = d;
            max_idx = c;
        } else if d > second_drift {
            second_drift = d;
        }
    }
    let max_drift = max_drift.max(0.0);

    for row in 0..assignment.len() {
        let c = assignment[row] as usize;
        let d_c = drift.get(c).copied().unwrap_or(f32::INFINITY);
        upper[row] = if d_c.is_finite() {
            (upper[row] + d_c) * (1.0 + BOUND_EPS)
        } else {
            f32::INFINITY
        };

        let max_other = if c == max_idx {
            second_drift
        } else {
            max_drift
        };
        lower[row] = if max_other.is_finite() {
            ((lower[row] - max_other) * (1.0 - BOUND_EPS)).max(0.0)
        } else {
            0.0
        };
    }
}

/// For each centroid `j`, compute `0.5 * min_{j' != j} d(c_j, c_{j'})`,
/// slightly tightened by `BOUND_EPS` for rounding safety.
fn compute_half_dists(centroids: &[f32], k: usize, dim: usize, half_dist: &mut [f32]) {
    half_dist.fill(f32::INFINITY);

    for i in 0..k {
        let ci = &centroids[i * dim..i * dim + dim];
        let mut min_i = half_dist[i];
        for j in (i + 1)..k {
            let cj = &centroids[j * dim..j * dim + dim];
            let raw = simd::l2_sq(ci, cj).sqrt();
            let h = if raw.is_finite() {
                0.5 * raw * (1.0 - BOUND_EPS)
            } else {
                0.0
            };
            if h < min_i {
                min_i = h;
            }
            if h < half_dist[j] {
                half_dist[j] = h;
            }
        }
        half_dist[i] = min_i;
    }
}

/// Recompute flat centroids in `out` and record each centroid's L2 drift from
/// `previous` into `drift`.
#[allow(clippy::too_many_arguments)]
fn recompute_centroids(
    points: &[f32],
    count: usize,
    dim: usize,
    assignment: &[u32],
    counts: &[usize],
    previous: &[f32],
    out: &mut [f32],
    drift: &mut [f32],
) {
    let k = counts.len();
    out.fill(0.0);

    for row in 0..count {
        let cluster = assignment[row] as usize;
        if cluster >= k {
            continue;
        }
        let point = &points[row * dim..row * dim + dim];
        let target = &mut out[cluster * dim..cluster * dim + dim];
        for (slot, &value) in target.iter_mut().zip(point.iter()) {
            *slot += value;
        }
    }

    for cluster in 0..k {
        let base = cluster * dim;
        let cluster_count = counts[cluster];
        let target = &mut out[base..base + dim];
        let prev = &previous[base..base + dim];

        if cluster_count == 0 {
            // An empty cluster keeps its previous position.
            target.copy_from_slice(prev);
            drift[cluster] = 0.0;
        } else {
            let scale = 1.0 / cluster_count as f32;
            for value in target.iter_mut() {
                *value *= scale;
            }
            let d = simd::l2_sq(prev, target).sqrt();
            drift[cluster] = if d.is_nan() { f32::INFINITY } else { d };
        }
    }
}

/// k-means++ seeding into a flat `k × dim` buffer: first centre uniform, each
/// next one sampled with probability proportional to its squared distance from
/// the closest existing centre.
fn seed_plus_plus(points: &[f32], count: usize, dim: usize, k: usize, rng: &mut Rng) -> Vec<f32> {
    let mut centroids = Vec::with_capacity(k * dim);
    let mut nearest = vec![f32::MAX; count];

    let first = ((rng.next_f32() * count as f32) as usize).min(count - 1);
    centroids.extend_from_slice(&points[first * dim..first * dim + dim]);

    let mut total = update_nearest(points, count, dim, &centroids[0..dim], &mut nearest);
    let mut seeded = 1usize;

    while seeded < k {
        let chosen = if total.is_nan() || total <= f32::MIN_POSITIVE {
            let fallback = ((rng.next_f32() * count as f32) as usize).min(count - 1);
            (fallback + seeded) % count
        } else {
            let threshold = rng.next_f32() * total;
            let mut picked = None;
            let mut cumulative = 0.0f32;

            for row in 0..count {
                cumulative += nearest[row];
                if cumulative >= threshold {
                    picked = Some(row);
                    break;
                }
            }

            picked.unwrap_or_else(|| {
                let mut best_row = 0usize;
                let mut best = -1.0f32;
                for row in 0..count {
                    if nearest[row] > best {
                        best = nearest[row];
                        best_row = row;
                    }
                }
                best_row
            })
        };

        let start = centroids.len();
        centroids.extend_from_slice(&points[chosen * dim..chosen * dim + dim]);
        total = update_nearest(
            points,
            count,
            dim,
            &centroids[start..start + dim],
            &mut nearest,
        );
        seeded += 1;
    }

    centroids
}

/// Update `nearest[row]` with distance to the newly seeded centroid, batching
/// 4 points at a time with `simd::l2_sq_1x4`, and return the new total.
fn update_nearest(
    points: &[f32],
    count: usize,
    dim: usize,
    centroid: &[f32],
    nearest: &mut [f32],
) -> f32 {
    let mut total = 0.0f32;
    let mut row = 0usize;

    while row + 4 <= count {
        let base = row * dim;
        let d4 = simd::l2_sq_1x4(
            centroid,
            &points[base..base + dim],
            &points[base + dim..base + 2 * dim],
            &points[base + 2 * dim..base + 3 * dim],
            &points[base + 3 * dim..base + 4 * dim],
        );
        for lane in 0..4 {
            let idx = row + lane;
            if d4[lane] < nearest[idx] {
                nearest[idx] = d4[lane];
            }
            total += nearest[idx];
        }
        row += 4;
    }

    while row < count {
        let point = &points[row * dim..row * dim + dim];
        let dist = simd::l2_sq(point, centroid);
        if dist < nearest[row] {
            nearest[row] = dist;
        }
        total += nearest[row];
        row += 1;
    }

    total
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo(seed: u64) -> Rng {
        Rng(seed | 1)
    }

    /// Three well-separated blobs in 2D, flattened row-major.
    fn blobs() -> (Vec<f32>, usize, usize) {
        let mut rng = pseudo(0xDEAD_BEEF);
        let mut points = Vec::new();
        let centres = [(0.0f32, 0.0f32), (10.0, 0.0), (0.0, 10.0)];

        for _ in 0..3 {
            for &(cx, cy) in &centres {
                for _ in 0..200 {
                    points.push(cx + (rng.next_f32() - 0.5) * 0.5);
                    points.push(cy + (rng.next_f32() - 0.5) * 0.5);
                }
            }
        }

        (points, 600, 2)
    }

    #[test]
    fn finds_separated_clusters() {
        let (points, count, dim) = blobs();
        let result = train(
            &points,
            count,
            dim,
            KMeansConfig {
                k: 3,
                ..Default::default()
            },
        )
        .expect("train");

        assert_eq!(result.centroids.len(), 3);
        assert_eq!(result.counts.iter().sum::<usize>(), count);

        for (i, &c) in result.counts.iter().enumerate() {
            assert!(c > 50, "cluster {i} only got {c} points: {result:?}");
        }
    }

    #[test]
    fn is_deterministic() {
        let (points, count, dim) = blobs();
        let config = KMeansConfig {
            k: 4,
            ..Default::default()
        };

        let a = train(&points, count, dim, config).expect("train a");
        let b = train(&points, count, dim, config).expect("train b");
        assert_eq!(a.centroids, b.centroids);
        assert_eq!(a.counts, b.counts);
    }

    #[test]
    fn handles_degenerate_inputs() {
        // k > n: cannot produce more real clusters than points.
        let points = vec![1.0f32, 0.0, 0.0, 1.0];
        let result = train(
            &points,
            2,
            2,
            KMeansConfig {
                k: 16,
                ..Default::default()
            },
        )
        .expect("train");
        assert_eq!(result.centroids.len(), 2);
        assert_eq!(result.counts.iter().sum::<usize>(), 2);

        // k = 1 fast path.
        let result = train(
            &points,
            2,
            2,
            KMeansConfig {
                k: 1,
                ..Default::default()
            },
        )
        .expect("train k=1");
        assert_eq!(result.centroids.len(), 1);
        assert_eq!(result.counts, vec![2]);
        assert!((result.centroids[0][0] - 0.5).abs() < 1e-6);
        assert!((result.centroids[0][1] - 0.5).abs() < 1e-6);

        // All-identical points must not divide by zero or loop forever.
        let same = vec![5.0f32; 200];
        let result = train(
            &same,
            100,
            2,
            KMeansConfig {
                k: 8,
                ..Default::default()
            },
        )
        .expect("train");
        assert_eq!(result.centroids.len(), 8);
        assert!(
            result
                .centroids
                .iter()
                .all(|c| c.iter().all(|v| v.is_finite()))
        );

        // Empty input.
        let result = train(&[], 0, 2, KMeansConfig::default()).expect("train");
        assert!(result.centroids.is_empty());
    }

    #[test]
    fn rejects_bad_arguments() {
        assert!(train(&[1.0, 2.0], 1, 0, KMeansConfig::default()).is_err());
        assert!(train(&[1.0], 10, 2, KMeansConfig::default()).is_err());
    }

    #[test]
    fn converges_monotonically() {
        let (points, count, dim) = blobs();

        let run = |max_iter: usize| {
            train(
                &points,
                count,
                dim,
                KMeansConfig {
                    k: 3,
                    max_iter,
                    tolerance: 0.0,
                    seed: 42,
                },
            )
            .expect("train")
        };

        let one = run(1);
        let many = run(20);

        let inertia = |centroids: &[Embedding]| -> f32 {
            (0..count)
                .map(|row| {
                    let point = &points[row * dim..row * dim + dim];
                    centroids
                        .iter()
                        .map(|c| simd::l2_sq(point, c))
                        .fold(f32::MAX, f32::min)
                })
                .sum()
        };

        assert!(
            inertia(&many.centroids) <= inertia(&one.centroids) * 1.001 + 1e-3,
            "inertia regressed: {} -> {}",
            inertia(&one.centroids),
            inertia(&many.centroids)
        );
    }

    #[test]
    fn hamerly_matches_brute_force_lloyd_exactly() {
        // Generate 400 points in 16-d across 8 clusters + noise.
        let count = 400usize;
        let dim = 16usize;
        let k = 12usize;
        let mut rng = pseudo(0x1234_ABCD);
        let mut points = Vec::with_capacity(count * dim);
        let centres: Vec<Vec<f32>> = (0..8)
            .map(|_| (0..dim).map(|_| (rng.next_f32() - 0.5) * 8.0).collect())
            .collect();
        for i in 0..count {
            let c = &centres[i % 8];
            for d in 0..dim {
                points.push(c[d] + (rng.next_f32() - 0.5) * 1.5);
            }
        }

        let config = KMeansConfig {
            k,
            max_iter: 12,
            tolerance: 0.0,
            seed: 0xFACE_B00C,
        };

        // Run Hamerly.
        let (hamerly_centroids, hamerly_counts) =
            train_flat(&points, count, dim, config).expect("hamerly");

        // Run exact brute-force Lloyd from the identical k-means++ seeds.
        let mut seed_rng = Rng(config.seed | 1);
        let mut bf_centroids = seed_plus_plus(&points, count, dim, k, &mut seed_rng);
        let mut bf_assignment = vec![0u32; count];
        let mut bf_counts = vec![0usize; k];
        let mut bf_next = vec![0.0f32; k * dim];
        let mut bf_drift = vec![0.0f32; k];

        for iter in 0..config.max_iter {
            let mut changed = 0usize;
            bf_counts.fill(0);
            for row in 0..count {
                let point = &points[row * dim..row * dim + dim];
                let (best, _, _) = nearest_two(point, &bf_centroids, k, dim);
                if iter == 0 || bf_assignment[row] as usize != best {
                    bf_assignment[row] = best as u32;
                    changed += 1;
                }
                bf_counts[best] += 1;
            }
            if iter > 0 && changed == 0 {
                break;
            }
            recompute_centroids(
                &points,
                count,
                dim,
                &bf_assignment,
                &bf_counts,
                &bf_centroids,
                &mut bf_next,
                &mut bf_drift,
            );
            std::mem::swap(&mut bf_centroids, &mut bf_next);
        }

        assert_eq!(hamerly_counts, bf_counts);
        for (a, b) in hamerly_centroids.iter().zip(&bf_centroids) {
            assert!(
                (a - b).abs() <= 1e-5,
                "centroid mismatch: hamerly={a} vs brute_force={b}"
            );
        }
    }
}
