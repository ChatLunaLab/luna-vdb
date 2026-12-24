//! Integration tests and benchmarks for Iteration 2:
//! - RaBitQ4 (1+3 bit Dual-Plane FastScan)
//! - SQ8 vector store + SQ8 centroids
//! - Adaptive nprobe (distance-ratio + patience) + joint calibration
//! - Streaming LVD3 codec + backward compatibility with LVD2

use std::collections::HashSet;
use std::time::Instant;

use luna_vdb::engine::{Distance, Engine, IndexOptions, Quantization, load, load_with_options};

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic Box-Muller standard normal sample.
fn next_normal(state: &mut u64) -> f32 {
    *state = splitmix(*state);
    let u1 = (((*state >> 40) as f32) + 0.5) / ((1u64 << 24) as f32);
    *state = splitmix(*state);
    let u2 = ((*state >> 40) as f32) / ((1u64 << 24) as f32);
    let r = (-2.0 * u1.ln()).sqrt();
    r * (2.0 * std::f32::consts::PI * u2).cos()
}

/// Synthetic realistic clustered embeddings with sub-topic hierarchy and
/// heavy coordinate outliers (modeling transformer/OpenAI/BGE embeddings where
/// documents cluster by topic + sub-topic and specific channels have 6× larger
/// magnitude).
fn clustered_with_outliers(
    count: usize,
    queries: usize,
    dim: usize,
    clusters: usize,
    seed: u64,
) -> (Vec<f32>, Vec<Vec<f32>>, Vec<String>) {
    let mut state = splitmix(seed);
    let mut centres = Vec::with_capacity(clusters * dim);
    for c in 0..clusters {
        for d in 0..dim {
            let mut v = next_normal(&mut state);
            // Inject persistent heavy outlier channels like real LLM embeddings.
            if d == (c * 7) % dim || d == 0 || d == dim / 3 {
                v *= 6.0;
            }
            centres.push(v);
        }
    }

    // 4 sub-topics per coarse cluster give realistic neighbor shells instead of
    // a degenerate hollow sphere where all neighbors are equidistant.
    let sub_per_cluster = 4usize;
    let total_subs = clusters * sub_per_cluster;
    let mut sub_offsets = Vec::with_capacity(total_subs * dim);
    for _ in 0..total_subs {
        for _ in 0..dim {
            sub_offsets.push(0.45 * next_normal(&mut state));
        }
    }

    let mut flat = Vec::with_capacity(count * dim);
    let mut ids = Vec::with_capacity(count);
    for i in 0..count {
        let c = i % clusters;
        let sub = c * sub_per_cluster + ((i / clusters) % sub_per_cluster);
        let c_base = c * dim;
        let s_base = sub * dim;
        let rank_in_sub = i / total_subs;
        let max_in_sub = (count / total_subs).max(1);
        let spread = 0.12 + 0.38 * (rank_in_sub as f32 / max_in_sub as f32);
        for d in 0..dim {
            let noise = next_normal(&mut state);
            flat.push(centres[c_base + d] + sub_offsets[s_base + d] + spread * noise);
        }
        ids.push(format!("doc-{i}"));
    }

    let mut q_vecs = Vec::with_capacity(queries);
    for q in 0..queries {
        let c = (q * 13) % clusters;
        let sub = c * sub_per_cluster + (q % sub_per_cluster);
        let c_base = c * dim;
        let s_base = sub * dim;
        let mut qv = Vec::with_capacity(dim);
        for d in 0..dim {
            qv.push(centres[c_base + d] + sub_offsets[s_base + d] + 0.16 * next_normal(&mut state));
        }
        q_vecs.push(qv);
    }

    (flat, q_vecs, ids)
}

fn measure_recall_and_latency(
    engine: &Engine,
    truth: &[HashSet<String>],
    queries: &[Vec<f32>],
    k: usize,
) -> (f32, f64, f64) {
    let start = Instant::now();
    let mut hits = 0usize;
    let mut total = 0usize;
    let mut total_cells = 0usize;

    for (q, expected) in queries.iter().zip(truth.iter()) {
        let outcome = engine.search(q, k).expect("search");
        total_cells += outcome.cells_probed;
        hits += outcome
            .neighbors
            .iter()
            .filter(|n| expected.contains(&n.id))
            .count();
        total += expected.len();
    }

    let elapsed_us = start.elapsed().as_secs_f64() * 1e6 / queries.len().max(1) as f64;
    let avg_cells = total_cells as f64 / queries.len().max(1) as f64;
    (hits as f32 / total.max(1) as f32, elapsed_us, avg_cells)
}

#[test]
fn quantized_mutation_compaction_retrain_and_lvd3_roundtrip() {
    let dim = 128usize;
    let count = 600usize;
    let (flat, queries, ids) = clustered_with_outliers(count, 10, dim, 16, 0xCAFE_1234);

    for distance in [Distance::Euclidean, Distance::Cosine, Distance::DotProduct] {
        for quant in [Quantization::Sq8, Quantization::RaBitQ4] {
            let opts = IndexOptions {
                distance,
                ivf_threshold: 256,
                quantization: quant,
                ..Default::default()
            };
            let mut engine = Engine::build_flat(&ids, &flat, dim, opts).expect("build_flat");
            assert_eq!(engine.quantization(), quant);
            assert!(engine.is_indexed());

            // Incremental adds (below retrain threshold).
            for i in 0..40 {
                let mut v = queries[i % queries.len()].clone();
                v[0] += (i as f32) * 0.01;
                engine.add(format!("inc-{i}"), &v).expect("add");
            }
            assert_eq!(engine.len(), count + 40);

            // Upsert replace.
            engine
                .upsert("inc-0".to_string(), &queries[0])
                .expect("upsert");
            assert_eq!(engine.len(), count + 40);

            // Remove enough to trigger automatic compaction.
            let to_remove: Vec<String> = (0..220).map(|i| format!("doc-{i}")).collect();
            engine.remove(&to_remove).expect("remove");
            assert_eq!(engine.dead_rows(), 0, "compaction should sweep tombstones");
            assert_eq!(engine.len(), count + 40 - 220);

            // Trigger growth-based retrain on quantized storage (reconstructs f32 internally).
            for i in 0..260 {
                let mut v = queries[i % queries.len()].clone();
                v[1] -= (i as f32) * 0.02;
                engine.add(format!("grow-{i}"), &v).expect("add grow");
            }
            assert_eq!(engine.quantization(), quant);

            // LVD3 serialize & reload must preserve exact results.
            let bytes = engine.serialize(true).expect("serialize");
            assert!(luna_vdb::is_snapshot(&bytes));
            assert_eq!(luna_vdb::snapshot_version(&bytes), 3);

            let restored = load(&bytes).expect("load LVD3");
            assert_eq!(restored.len(), engine.len());
            assert_eq!(restored.dim(), engine.dim());
            assert_eq!(restored.distance(), engine.distance());
            assert_eq!(restored.quantization(), quant);

            for q in queries.iter().take(5) {
                let a = engine.search(q, 10).expect("search orig");
                let b = restored.search(q, 10).expect("search restored");
                assert_eq!(
                    a.neighbors, b.neighbors,
                    "roundtrip mismatch for {distance:?}/{quant:?}"
                );
            }
        }
    }
}

#[test]
fn auto_quantization_switches_to_rabitq4_above_threshold() {
    let dim = 128usize;
    let (flat_small, _, ids_small) = clustered_with_outliers(100, 4, dim, 4, 0x101);
    let small = Engine::build_flat(
        &ids_small,
        &flat_small,
        dim,
        IndexOptions {
            ivf_threshold: 256,
            quantization: Quantization::Auto,
            ..Default::default()
        },
    )
    .expect("build small");
    assert_eq!(small.quantization(), Quantization::None);
    assert!(!small.is_indexed());

    // Exact mode with Auto must stay f32 even above ivf_threshold.
    let (flat_large, _, ids_large) = clustered_with_outliers(400, 4, dim, 8, 0x202);
    let exact = Engine::build_flat(
        &ids_large,
        &flat_large,
        dim,
        IndexOptions {
            ivf_threshold: 256,
            approximate: false,
            quantization: Quantization::Auto,
            ..Default::default()
        },
    )
    .expect("build exact");
    assert_eq!(exact.quantization(), Quantization::None);

    // Approximate mode with Auto above ivf_threshold switches to RaBitQ4 and drops f32!
    let auto_ivf = Engine::build_flat(
        &ids_large,
        &flat_large,
        dim,
        IndexOptions {
            ivf_threshold: 256,
            approximate: true,
            quantization: Quantization::Auto,
            ..Default::default()
        },
    )
    .expect("build auto_ivf");
    assert_eq!(auto_ivf.quantization(), Quantization::RaBitQ4);
    assert!(auto_ivf.is_indexed());
    assert!(
        auto_ivf.memory_bytes() < exact.memory_bytes() / 2,
        "Auto RaBitQ4 ({}) should be much smaller than f32 ({})",
        auto_ivf.memory_bytes(),
        exact.memory_bytes()
    );
}

#[test]
fn lvd3_f32_byte_shuffle_and_lvd2_backward_compat() {
    let dim = 128usize;
    let (flat, queries, ids) = clustered_with_outliers(500, 5, dim, 10, 0x555);
    let engine = Engine::build_flat(
        &ids,
        &flat,
        dim,
        IndexOptions {
            distance: Distance::Cosine,
            ivf_threshold: 256,
            quantization: Quantization::None,
            ..Default::default()
        },
    )
    .expect("build");

    // Default serialize for f32 writes LVD2 (v2); serialize_v3 writes LVD3 (v3).
    let v2_bytes = engine.serialize(true).expect("v2");
    let v3_bytes = engine.serialize_v3(true).expect("v3");
    assert_eq!(luna_vdb::snapshot_version(&v2_bytes), 2);
    assert_eq!(luna_vdb::snapshot_version(&v3_bytes), 3);
    assert!(
        v3_bytes.len() < v2_bytes.len(),
        "LVD3 ({}) should be smaller than LVD2 ({}) due to no cache/lists + shuffle",
        v3_bytes.len(),
        v2_bytes.len()
    );

    let from_v2 = load(&v2_bytes).expect("load v2");
    let from_v3 = load(&v3_bytes).expect("load v3");
    for q in &queries {
        assert_eq!(
            from_v2.search(q, 10).expect("v2").neighbors,
            from_v3.search(q, 10).expect("v3").neighbors
        );
    }

    // Loading a v2 snapshot with `quantization: RaBitQ4` upgrades cleanly.
    let upgraded = load_with_options(
        &v2_bytes,
        IndexOptions {
            quantization: Quantization::RaBitQ4,
            ..Default::default()
        },
    )
    .expect("upgrade");
    assert_eq!(upgraded.quantization(), Quantization::RaBitQ4);
}

/// Core Recall@10, RAM, Disk, and Speed verification across 384d, 768d, 1536d.
///
/// Run with `cargo test --release --test quantization -- --nocapture` to see
/// exact release-mode measurements.
#[test]
fn recall_storage_and_speed_across_384d_768d_1536d() {
    // Use 10k in release mode (for full benchmark) and 2.5k in debug mode so
    // `cargo test` stays snappy while still exercising IVF + RaBitQ4 + SQ8.
    let count = if cfg!(debug_assertions) {
        2_500usize
    } else {
        10_000usize
    };
    let num_queries = if cfg!(debug_assertions) { 30 } else { 100 };
    let clusters = if cfg!(debug_assertions) { 32 } else { 64 };
    let ivf_threshold = 512usize;

    for &dim in &[384usize, 768, 1536] {
        let (flat, queries, ids) =
            clustered_with_outliers(count, num_queries, dim, clusters, 0xA000 + dim as u64);

        let base_f32 = Engine::build_flat(
            &ids,
            &flat,
            dim,
            IndexOptions {
                distance: Distance::Cosine,
                ivf_threshold,
                quantization: Quantization::None,
                ..Default::default()
            },
        )
        .expect("build f32");

        // Exact ground truth from brute-force f32 scan.
        let exact_start = Instant::now();
        let truth: Vec<HashSet<String>> = queries
            .iter()
            .map(|q| {
                base_f32
                    .search_exact(q, 10)
                    .expect("exact")
                    .neighbors
                    .into_iter()
                    .map(|n| n.id)
                    .collect()
            })
            .collect();
        let exact_us = exact_start.elapsed().as_secs_f64() * 1e6 / num_queries as f64;

        let (f32_recall, f32_us, f32_cells) =
            measure_recall_and_latency(&base_f32, &truth, &queries, 10);
        let f32_disk = base_f32.serialize(true).expect("ser f32").len();
        let f32_ram = base_f32.memory_bytes();

        let eng_sq8 = Engine::build_flat(
            &ids,
            &flat,
            dim,
            IndexOptions {
                distance: Distance::Cosine,
                ivf_threshold,
                quantization: Quantization::Sq8,
                ..Default::default()
            },
        )
        .expect("build sq8");
        let (sq8_recall, sq8_us, sq8_cells) =
            measure_recall_and_latency(&eng_sq8, &truth, &queries, 10);
        let sq8_disk = eng_sq8.serialize(true).expect("ser sq8").len();
        let sq8_ram = eng_sq8.memory_bytes();

        let eng_rq4 = Engine::build_flat(
            &ids,
            &flat,
            dim,
            IndexOptions {
                distance: Distance::Cosine,
                ivf_threshold,
                quantization: Quantization::RaBitQ4,
                ..Default::default()
            },
        )
        .expect("build rq4");
        let (rq4_recall, rq4_us, rq4_cells) =
            measure_recall_and_latency(&eng_rq4, &truth, &queries, 10);
        let rq4_disk = eng_rq4.serialize(true).expect("ser rq4").len();
        let rq4_ram = eng_rq4.memory_bytes();

        println!(
            "\n=== {dim}d x {count} (Cosine, {num_queries} queries, SIMD={}) ===",
            luna_vdb::simd_backend()
        );
        println!("  Exact f32 flat : Recall@10=1.0000 | {exact_us:7.1} us/q");
        println!(
            "  IVF f32 (LVD2) : Recall@10={f32_recall:.4} | {f32_us:7.1} us/q ({:5.1}x vs exact) | cells={f32_cells:4.1}/{} | RAM={:6.1} B/v | Disk={:6.1} B/v",
            exact_us / f32_us.max(0.01),
            base_f32.nlist(),
            f32_ram as f64 / count as f64,
            f32_disk as f64 / count as f64,
        );
        println!(
            "  IVF SQ8 (LVD3) : Recall@10={sq8_recall:.4} | {sq8_us:7.1} us/q ({:5.1}x vs exact, {:4.1}x vs f32) | cells={sq8_cells:4.1}/{} | RAM={:6.1} B/v ({:.2}x smaller) | Disk={:6.1} B/v ({:.2}x smaller)",
            exact_us / sq8_us.max(0.01),
            f32_us / sq8_us.max(0.01),
            eng_sq8.nlist(),
            sq8_ram as f64 / count as f64,
            f32_ram as f64 / sq8_ram.max(1) as f64,
            sq8_disk as f64 / count as f64,
            f32_disk as f64 / sq8_disk.max(1) as f64,
        );
        println!(
            "  IVF RQ4 (LVD3) : Recall@10={rq4_recall:.4} | {rq4_us:7.1} us/q ({:5.1}x vs exact, {:4.1}x vs f32) | cells={rq4_cells:4.1}/{} | RAM={:6.1} B/v ({:.2}x smaller) | Disk={:6.1} B/v ({:.2}x smaller)",
            exact_us / rq4_us.max(0.01),
            f32_us / rq4_us.max(0.01),
            eng_rq4.nlist(),
            rq4_ram as f64 / count as f64,
            f32_ram as f64 / rq4_ram.max(1) as f64,
            rq4_disk as f64 / count as f64,
            f32_disk as f64 / rq4_disk.max(1) as f64,
        );

        assert!(
            sq8_recall >= 0.96,
            "{dim}d SQ8 Recall@10 was {sq8_recall:.4} (< 0.96)"
        );
        assert!(
            rq4_recall >= 0.96,
            "{dim}d RaBitQ4 Recall@10 was {rq4_recall:.4} (< 0.96)"
        );
        assert!(
            sq8_ram < f32_ram / 3,
            "{dim}d SQ8 RAM ({sq8_ram}) not >3x smaller than f32 ({f32_ram})"
        );
        assert!(
            rq4_ram < f32_ram / 5,
            "{dim}d RaBitQ4 RAM ({rq4_ram}) not >5x smaller than f32 ({f32_ram})"
        );
        assert!(
            rq4_disk < f32_disk / 5,
            "{dim}d RaBitQ4 Disk ({rq4_disk}) not >5x smaller than f32 ({f32_disk})"
        );
    }
}

/// High-candidate-count FastScan test (harder query probing ~20% of corpus):
/// demonstrates RaBitQ4's 32-wide SIMD FastScan speedup over IVF f32 when
/// thousands of candidates are scanned per query.
#[test]
fn rabitq4_fastscan_beats_f32_on_high_candidate_probe() {
    if cfg!(debug_assertions) {
        return;
    }
    let count = 10_000usize;
    let dim = 1536usize;
    let num_queries = 50usize;
    let (flat, queries, ids) = clustered_with_outliers(count, num_queries, dim, 32, 0xFACE_B00C);

    let f32_eng = Engine::build_flat(
        &ids,
        &flat,
        dim,
        IndexOptions {
            distance: Distance::Cosine,
            ivf_threshold: 512,
            nlist: Some(32),
            nprobe: Some(8),
            quantization: Quantization::None,
            ..Default::default()
        },
    )
    .expect("f32");

    let sq8_eng = Engine::build_flat(
        &ids,
        &flat,
        dim,
        IndexOptions {
            distance: Distance::Cosine,
            ivf_threshold: 512,
            nlist: Some(32),
            nprobe: Some(8),
            quantization: Quantization::Sq8,
            ..Default::default()
        },
    )
    .expect("sq8");

    let rq4_eng = Engine::build_flat(
        &ids,
        &flat,
        dim,
        IndexOptions {
            distance: Distance::Cosine,
            ivf_threshold: 512,
            nlist: Some(32),
            nprobe: Some(8),
            quantization: Quantization::RaBitQ4,
            ..Default::default()
        },
    )
    .expect("rq4");

    let truth: Vec<HashSet<String>> = queries
        .iter()
        .map(|q| {
            f32_eng
                .search_exact(q, 10)
                .expect("exact")
                .neighbors
                .into_iter()
                .map(|n| n.id)
                .collect()
        })
        .collect();

    let (f32_r, f32_us, _) = measure_recall_and_latency(&f32_eng, &truth, &queries, 10);
    let (sq8_r, sq8_us, _) = measure_recall_and_latency(&sq8_eng, &truth, &queries, 10);
    let (rq4_r, rq4_us, _) = measure_recall_and_latency(&rq4_eng, &truth, &queries, 10);

    println!("\n=== 1536d x 10000 High-Probe (nlist=32, nprobe=8, ~2500 candidates/query) ===");
    println!("  IVF f32 : Recall@10={f32_r:.4} | {f32_us:7.1} us/q");
    println!(
        "  IVF SQ8 : Recall@10={sq8_r:.4} | {sq8_us:7.1} us/q ({:.2}x faster than IVF f32)",
        f32_us / sq8_us.max(0.01)
    );
    println!(
        "  IVF RQ4 : Recall@10={rq4_r:.4} | {rq4_us:7.1} us/q ({:.2}x faster than IVF f32)",
        f32_us / rq4_us.max(0.01)
    );

    assert!(sq8_r >= 0.96, "SQ8 Recall@10 was {sq8_r:.4}");
    assert!(rq4_r >= 0.96, "RQ4 Recall@10 was {rq4_r:.4}");
    assert!(
        rq4_us < f32_us,
        "Expected RaBitQ4 ({rq4_us:.1} us) faster than IVF f32 ({f32_us:.1} us) on 2500 candidates"
    );
}
