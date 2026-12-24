//! Integration tests for Iteration 3:
//! - Structured metadata storage (`MetaStore`) & TLV binary arena
//! - Minato-aligned filter DSL (`CompiledFilter`) & lazy field indexes
//! - Three-regime cost-based filtered ANN search (`F32`, `Sq8`, `RaBitQ4`)
//! - Cluster-correlated filter Recall Guard
//! - `compact()` / `train()` / retrain metadata alignment
//! - `LVD3` metadata persistence & `LVD2` backward compatibility

use std::collections::HashSet;

use luna_vdb::engine::{
    CompiledFilter, Distance, Engine, IndexOptions, MetaValue, Quantization, codec, load,
};

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn next_normal(state: &mut u64) -> f32 {
    *state = splitmix(*state);
    let u1 = (((*state >> 40) as f32) + 0.5) / ((1u64 << 24) as f32);
    *state = splitmix(*state);
    let u2 = ((*state >> 40) as f32) / ((1u64 << 24) as f32);
    let r = (-2.0 * u1.ln()).sqrt();
    r * (2.0 * std::f32::consts::PI * u2).cos()
}

fn clustered_corpus(
    count: usize,
    dim: usize,
    clusters: usize,
    seed: u64,
) -> (Vec<f32>, Vec<String>, Vec<Vec<f32>>) {
    let mut state = splitmix(seed);
    let mut centres = Vec::with_capacity(clusters);
    for _ in 0..clusters {
        let mut c = Vec::with_capacity(dim);
        for _ in 0..dim {
            c.push(3.0 * next_normal(&mut state));
        }
        centres.push(c);
    }

    let mut flat = Vec::with_capacity(count * dim);
    let mut ids = Vec::with_capacity(count);
    for i in 0..count {
        let c = &centres[i % clusters];
        for &cv in c {
            flat.push(cv + 0.3 * next_normal(&mut state));
        }
        ids.push(format!("doc-{i}"));
    }
    (flat, ids, centres)
}

fn obj(pairs: Vec<(&str, MetaValue)>) -> MetaValue {
    MetaValue::object(pairs)
}

#[test]
fn comprehensive_filter_operators_and_edge_semantics() {
    let dim = 8usize;
    let count = 6usize;
    let mut flat = Vec::with_capacity(count * dim);
    let mut ids = Vec::new();
    for i in 0..count {
        for d in 0..dim {
            flat.push(if d == 0 { i as f32 } else { 0.0 });
        }
        ids.push(format!("d{i}"));
    }

    let long_str = "x".repeat(400);
    let payloads = vec![
        // d0: normal object with nested path, array, ints, long string
        Some(obj(vec![
            ("kbId", MetaValue::Str("kb-1".into())),
            ("status", MetaValue::Str("active".into())),
            ("score", MetaValue::Int(10)),
            ("name", MetaValue::Str("alpha".into())),
            ("body", MetaValue::Str(long_str.clone())),
            (
                "tags",
                MetaValue::Array(vec![
                    MetaValue::Str("rust".into()),
                    MetaValue::Str("wasm".into()),
                    MetaValue::Int(7),
                ]),
            ),
            (
                "meta",
                obj(vec![("folder", MetaValue::Str("docs/api".into()))]),
            ),
            ("a.b", MetaValue::Str("literal".into())),
        ])),
        // d1: explicit null status, float score equal to int 20, array with null
        Some(obj(vec![
            ("kbId", MetaValue::Str("kb-1".into())),
            ("status", MetaValue::Null),
            ("score", MetaValue::Float(20.0)),
            ("name", MetaValue::Str("beta".into())),
            (
                "tags",
                MetaValue::Array(vec![MetaValue::Str("js".into()), MetaValue::Null]),
            ),
            (
                "meta",
                obj(vec![("folder", MetaValue::Str("notes".into()))]),
            ),
        ])),
        // d2: archived, missing meta.folder, score 20.5
        Some(obj(vec![
            ("kbId", MetaValue::Str("kb-2".into())),
            ("status", MetaValue::Str("archived".into())),
            ("score", MetaValue::Float(20.5)),
            ("name", MetaValue::Str("gamma".into())),
            ("tags", MetaValue::Array(vec![])),
        ])),
        // d3: missing status, string score (cross-type range check), exact array
        Some(obj(vec![
            ("kbId", MetaValue::Str("kb-2".into())),
            ("score", MetaValue::Str("999".into())),
            ("name", MetaValue::Str("delta".into())),
            (
                "tags",
                MetaValue::Array(vec![
                    MetaValue::Str("rust".into()),
                    MetaValue::Str("simd".into()),
                ]),
            ),
        ])),
        // d4: explicit null payload root
        Some(MetaValue::Null),
        // d5: completely missing payload
        None,
    ];

    let engine = Engine::build_flat_with_meta(&ids, &flat, dim, &payloads, IndexOptions::default())
        .expect("build");
    assert_eq!(engine.payload_count(), 5);
    assert!(engine.is_exact_effective());

    let query = vec![0.0f32; dim];
    let run = |f: MetaValue| -> Vec<String> {
        let cf = CompiledFilter::compile(&f).expect("compile");
        let out = engine.search_filtered(&query, 10, &cf).expect("search");
        assert_eq!(out.total_matched, Some(out.neighbors.len()));
        out.neighbors.into_iter().map(|n| n.id).collect()
    };

    // Empty filter & $and: [] -> all 6; $or: [] -> 0
    assert_eq!(run(obj(vec![])).len(), 6);
    assert_eq!(run(obj(vec![("$and", MetaValue::Array(vec![]))])).len(), 6);
    assert_eq!(run(obj(vec![("$or", MetaValue::Array(vec![]))])).len(), 0);

    // Shorthand $eq, $ne, $in, $nin
    assert_eq!(
        run(obj(vec![("kbId", MetaValue::Str("kb-1".into()))])),
        vec!["d0", "d1"]
    );
    assert_eq!(
        run(obj(vec![(
            "status",
            obj(vec![("$ne", MetaValue::Str("archived".into()))])
        )])),
        vec!["d0", "d1", "d3", "d4", "d5"]
    );
    assert_eq!(
        run(obj(vec![(
            "kbId",
            obj(vec![(
                "$in",
                MetaValue::Array(vec![
                    MetaValue::Str("kb-1".into()),
                    MetaValue::Str("kb-2".into()),
                ])
            )])
        )])),
        vec!["d0", "d1", "d2", "d3"]
    );
    assert_eq!(
        run(obj(vec![(
            "kbId",
            obj(vec![(
                "$nin",
                MetaValue::Array(vec![MetaValue::Str("kb-1".into())])
            )])
        )])),
        vec!["d2", "d3", "d4", "d5"]
    );

    // Missing vs explicit null
    assert_eq!(
        run(obj(vec![(
            "status",
            obj(vec![("$exists", MetaValue::Bool(true))])
        )])),
        vec!["d0", "d1", "d2"]
    );
    assert_eq!(
        run(obj(vec![(
            "status",
            obj(vec![("$exists", MetaValue::Bool(false))])
        )])),
        vec!["d3", "d4", "d5"]
    );
    assert_eq!(run(obj(vec![("status", MetaValue::Null)])), vec!["d1"]);

    // Numeric Int/Float cross-compare & cross-type exclusion (d3 has string "999")
    assert_eq!(run(obj(vec![("score", MetaValue::Int(20))])), vec!["d1"]);
    assert_eq!(
        run(obj(vec![(
            "score",
            obj(vec![
                ("$gte", MetaValue::Int(10)),
                ("$lt", MetaValue::Float(20.5)),
            ])
        )])),
        vec!["d0", "d1"]
    );
    assert_eq!(
        run(obj(vec![("score", obj(vec![("$gt", MetaValue::Int(20))]))])),
        vec!["d2"]
    );

    // String lexicographical range
    assert_eq!(
        run(obj(vec![(
            "name",
            obj(vec![
                ("$gte", MetaValue::Str("beta".into())),
                ("$lte", MetaValue::Str("delta".into())),
            ])
        )])),
        vec!["d1", "d3"]
    );

    // Array operators: $contains, $containsAny, $containsAll, scalar $eq, array $eq
    assert_eq!(
        run(obj(vec![(
            "tags",
            obj(vec![("$contains", MetaValue::Str("rust".into()))])
        )])),
        vec!["d0", "d3"]
    );
    assert_eq!(
        run(obj(vec![(
            "tags",
            obj(vec![("$contains", MetaValue::Null)])
        )])),
        vec!["d1"]
    );
    assert_eq!(
        run(obj(vec![(
            "tags",
            obj(vec![(
                "$containsAny",
                MetaValue::Array(vec![
                    MetaValue::Str("js".into()),
                    MetaValue::Str("simd".into()),
                ])
            )])
        )])),
        vec!["d1", "d3"]
    );
    assert_eq!(
        run(obj(vec![(
            "tags",
            obj(vec![(
                "$containsAll",
                MetaValue::Array(vec![MetaValue::Str("rust".into()), MetaValue::Int(7),])
            )])
        )])),
        vec!["d0"]
    );
    assert_eq!(
        run(obj(vec![(
            "tags",
            obj(vec![("$containsAll", MetaValue::Array(vec![]))])
        )])),
        vec!["d0", "d1", "d2", "d3"]
    );
    assert_eq!(
        run(obj(vec![(
            "tags",
            MetaValue::Array(vec![
                MetaValue::Str("rust".into()),
                MetaValue::Str("simd".into()),
            ])
        )])),
        vec!["d3"]
    );

    // Dot path & literal dotted key
    assert_eq!(
        run(obj(vec![(
            "meta.folder",
            MetaValue::Str("docs/api".into())
        )])),
        vec!["d0"]
    );
    assert_eq!(
        run(obj(vec![("a.b", MetaValue::Str("literal".into()))])),
        vec!["d0"]
    );

    // Long string (>256B) still matches exactly
    assert_eq!(
        run(obj(vec![("body", MetaValue::Str(long_str))])),
        vec!["d0"]
    );

    // Logical $and, $or, $not, and field-level $not
    assert_eq!(
        run(obj(vec![
            (
                "$or",
                MetaValue::Array(vec![
                    obj(vec![("kbId", MetaValue::Str("kb-1".into()))]),
                    obj(vec![("score", obj(vec![("$gt", MetaValue::Int(20))]))]),
                ])
            ),
            ("$not", obj(vec![("status", MetaValue::Null)])),
        ])),
        vec!["d0", "d2"]
    );
    assert_eq!(
        run(obj(vec![(
            "score",
            obj(vec![("$not", obj(vec![("$gte", MetaValue::Int(20))]))])
        )])),
        vec!["d0", "d3", "d4", "d5"]
    );

    // Lazy field indexes were built automatically!
    assert!(engine.indexed_fields_count() >= 5);
    assert!(engine.metadata_bytes() > 0);
}

#[test]
fn rejects_invalid_filter_dsl_and_limits() {
    // Unknown operator
    assert!(CompiledFilter::compile(&obj(vec![("$regex", MetaValue::Str("a.*".into()))])).is_err());
    assert!(
        CompiledFilter::compile(&obj(vec![(
            "k",
            obj(vec![("$elemMatch", obj(vec![("x", MetaValue::Int(1))]))])
        )]))
        .is_err()
    );
    // Mixing $ op and normal key
    assert!(
        CompiledFilter::compile(&obj(vec![(
            "k",
            obj(vec![
                ("$eq", MetaValue::Int(1)),
                ("nested", MetaValue::Int(2))
            ])
        )]))
        .is_err()
    );
    // NaN / Infinity
    assert!(CompiledFilter::compile(&obj(vec![("k", MetaValue::Float(f64::INFINITY))])).is_err());
    // Exceeds max nodes (1024)
    let many: Vec<MetaValue> = (0..1100)
        .map(|i| obj(vec![("k", MetaValue::Int(i))]))
        .collect();
    assert!(CompiledFilter::compile(&obj(vec![("$or", MetaValue::Array(many))])).is_err());
}

#[test]
fn selectivity_regimes_recall_and_cluster_correlated_recall_guard() {
    let count = 3_000usize;
    let dim = 32usize;
    let clusters = 24usize;
    let (flat, ids, centres) = clustered_corpus(count, dim, clusters, 0xBEEF_4242);

    // Tag rows with multiple selectivities + a cluster-correlated rare tag that
    // lives ONLY in the last cluster (cluster 23).
    let mut payloads = Vec::with_capacity(count);
    for i in 0..count {
        let cluster_id = i % clusters;
        payloads.push(Some(obj(vec![
            ("pct1", MetaValue::Bool(i % 100 == 0)), // 1% (30 rows)
            ("pct2", MetaValue::Bool(i % 50 == 0)),  // 2% (60 rows)
            ("pct5", MetaValue::Bool(i % 20 == 0)),  // 5% (150 rows)
            ("pct50", MetaValue::Bool(i % 2 == 0)),  // 50% (1500 rows -> Regime C!)
            ("cluster", MetaValue::Int(cluster_id as i64)),
        ])));
    }

    let opts = IndexOptions {
        distance: Distance::Cosine,
        ivf_threshold: 256,
        nlist: Some(32),
        nprobe: Some(4), // deliberately tight nprobe to stress Regime C & Recall Guard!
        approximate: true,
        quantization: Quantization::None,
        ..Default::default()
    };
    let engine = Engine::build_flat_with_meta(&ids, &flat, dim, &payloads, opts).expect("build");
    assert!(engine.is_indexed());
    assert!(!engine.is_exact_effective());

    // 1. 1%, 2%, 5% selectivity -> Regime A exact bitset scan -> 100% recall!
    for field in ["pct1", "pct2", "pct5"] {
        let f = CompiledFilter::compile(&obj(vec![(field, MetaValue::Bool(true))])).expect("f");
        for (q_idx, query) in centres.iter().enumerate().take(8) {
            let truth = engine.search_exact_filtered(query, 10, &f).expect("exact");
            let got = engine.search_filtered(query, 10, &f).expect("filtered");
            assert!(got.exact, "{field} must trigger Regime A exact bitset scan");
            assert_eq!(
                got.neighbors.iter().map(|n| &n.id).collect::<Vec<_>>(),
                truth.neighbors.iter().map(|n| &n.id).collect::<Vec<_>>(),
                "100% recall required for {field} query {q_idx}"
            );
        }
    }

    // 2. 50% selectivity with large corpus -> Regime C pre-filtered IVF -> >=96% recall!
    let f50 = CompiledFilter::compile(&obj(vec![("pct50", MetaValue::Bool(true))])).expect("f50");
    // Use calibrated nprobe (not deliberately tiny 4) for 50% recall check.
    let opts_cal = IndexOptions {
        distance: Distance::Cosine,
        ivf_threshold: 256,
        approximate: true,
        quantization: Quantization::None,
        ..Default::default()
    };
    let engine_cal =
        Engine::build_flat_with_meta(&ids, &flat, dim, &payloads, opts_cal).expect("build cal");
    let mut hits = 0usize;
    let mut total = 0usize;
    for query in centres.iter().take(clusters) {
        let truth = engine_cal
            .search_exact_filtered(query, 10, &f50)
            .expect("exact");
        let got = engine_cal
            .search_filtered(query, 10, &f50)
            .expect("filtered");
        let truth_ids: HashSet<&str> = truth.neighbors.iter().map(|n| n.id.as_str()).collect();
        hits += got
            .neighbors
            .iter()
            .filter(|n| truth_ids.contains(n.id.as_str()))
            .count();
        total += truth.neighbors.len();
    }
    let recall50 = hits as f64 / total as f64;
    assert!(
        recall50 >= 0.96,
        "50% selectivity filtered recall should be >= 0.96, got {recall50:.3}"
    );

    // 3. Cluster-correlated Recall Guard: query is at cluster 0, filter restricts
    //    to ONLY cluster 23 (which is NOT in the top-4 probed cells!).
    //    Use a larger corpus so cluster 23 still exceeds exact_scan_limit? Even if
    //    it hits Regime C with tight nprobe=2, Recall Guard MUST recover all 10!
    let opts_guard = IndexOptions {
        distance: Distance::Euclidean,
        ivf_threshold: 64, // exact_scan_limit = max(64, 32*4) = 128
        nlist: Some(32),
        nprobe: Some(2),
        approximate: true,
        quantization: Quantization::None,
        ..Default::default()
    };
    let mut guard_payloads = Vec::with_capacity(count);
    for i in 0..count {
        // Put 250 matching items ONLY in clusters 22 & 23 (distant from cluster 0),
        // exceeding exact_scan_limit (128) and >5% selectivity (8.3%) so Regime C runs!
        let c = i % clusters;
        guard_payloads.push(Some(obj(vec![(
            "far_only",
            MetaValue::Bool(c == 22 || c == 23),
        )])));
    }
    let guard_engine = Engine::build_flat_with_meta(&ids, &flat, dim, &guard_payloads, opts_guard)
        .expect("build guard");
    let f_far =
        CompiledFilter::compile(&obj(vec![("far_only", MetaValue::Bool(true))])).expect("f_far");
    let truth_far = guard_engine
        .search_exact_filtered(&centres[0], 10, &f_far)
        .expect("exact far");
    let got_far = guard_engine
        .search_filtered(&centres[0], 10, &f_far)
        .expect("guard far");
    assert_eq!(got_far.neighbors.len(), 10);
    assert_eq!(got_far.total_matched, truth_far.total_matched);
    // Recall guard fell back to Regime A exact scan over mask -> 100% recall!
    let got_ids: Vec<&str> = got_far.neighbors.iter().map(|n| n.id.as_str()).collect();
    let truth_ids: Vec<&str> = truth_far.neighbors.iter().map(|n| n.id.as_str()).collect();
    assert_eq!(got_ids, truth_ids);
}

#[test]
fn filtered_search_mutation_compaction_and_lvd3_across_all_quantizations() {
    let count = 600usize;
    let dim = 64usize;
    let (flat, ids, centres) = clustered_corpus(count, dim, 12, 0xFACE_0123);

    let payloads: Vec<Option<MetaValue>> = (0..count)
        .map(|i| {
            Some(obj(vec![
                ("group", MetaValue::Str(format!("g{}", i % 10))),
                ("idx", MetaValue::Int(i as i64)),
            ]))
        })
        .collect();

    for distance in [Distance::Euclidean, Distance::Cosine, Distance::DotProduct] {
        for quant in [Quantization::None, Quantization::Sq8, Quantization::RaBitQ4] {
            let opts = IndexOptions {
                distance,
                ivf_threshold: 256,
                quantization: quant,
                approximate: true,
                ..Default::default()
            };
            let mut engine =
                Engine::build_flat_with_meta(&ids, &flat, dim, &payloads, opts).expect("build");
            assert_eq!(engine.quantization(), quant);
            assert_eq!(engine.payload_count(), count);
            assert!(!engine.is_exact_effective());

            // Verify metadata survived IVF build + cell reordering.
            assert_eq!(
                engine.get_meta("doc-42"),
                Some(obj(vec![
                    ("group", MetaValue::Str("g2".into())),
                    ("idx", MetaValue::Int(42)),
                ]))
            );

            // Upsert replace + incremental add + remove + compact!
            let extra_vec = centres[0].clone();
            engine
                .upsert_with_meta(
                    "doc-42".into(),
                    &extra_vec,
                    Some(&obj(vec![
                        ("group", MetaValue::Str("special".into())),
                        ("idx", MetaValue::Int(4242)),
                    ])),
                )
                .expect("upsert");
            engine
                .add_with_meta(
                    "new-1".into(),
                    &extra_vec,
                    Some(&obj(vec![
                        ("group", MetaValue::Str("special".into())),
                        ("idx", MetaValue::Int(9999)),
                    ])),
                )
                .expect("add");
            let to_remove: Vec<String> = (0..220)
                .map(|i| format!("doc-{i}"))
                .filter(|s| s != "doc-42")
                .collect();
            engine.remove(&to_remove).expect("remove");
            engine.compact();
            assert_eq!(engine.dead_rows(), 0);

            // Filtered search finds both "special" items cleanly after compaction!
            let f_special =
                CompiledFilter::compile(&obj(vec![("group", MetaValue::Str("special".into()))]))
                    .expect("f");
            let res = engine
                .search_filtered(&extra_vec, 5, &f_special)
                .expect("search special");
            assert_eq!(res.total_matched, Some(2));
            let found_ids: HashSet<String> = res.neighbors.iter().map(|n| n.id.clone()).collect();
            assert!(found_ids.contains("doc-42"));
            assert!(found_ids.contains("new-1"));

            // LVD3 roundtrip (compressed + uncompressed) preserves vectors AND metadata!
            for compressed in [true, false] {
                let bytes = engine.serialize(compressed).expect("serialize");
                assert_eq!(codec::snapshot_version(&bytes), 3);

                let restored = load(&bytes).expect("load");
                assert_eq!(restored.len(), engine.len());
                assert_eq!(restored.quantization(), quant);
                assert_eq!(restored.payload_count(), engine.payload_count());
                assert_eq!(restored.get_meta("doc-42"), engine.get_meta("doc-42"));
                assert_eq!(restored.get_meta("new-1"), engine.get_meta("new-1"));

                let res_after = restored
                    .search_filtered(&extra_vec, 5, &f_special)
                    .expect("search restored");
                assert_eq!(res_after.total_matched, Some(2));
                assert_eq!(res_after.neighbors.len(), 2);
            }
        }
    }

    // Confirm F32 engine with NO payloads still writes LVD2 v2 for backward compatibility!
    let plain = Engine::build_flat(&ids[..50], &flat[..50 * dim], dim, IndexOptions::default())
        .expect("build plain");
    let v2_bytes = plain.serialize(true).expect("serialize v2");
    assert_eq!(codec::snapshot_version(&v2_bytes), 2);
}
