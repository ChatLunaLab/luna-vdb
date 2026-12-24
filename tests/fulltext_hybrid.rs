//! Integration tests for Iteration 4: persistent fulltext engine (`LFS1`),
//! tokenizer parity, BP128 + Block-Max WAND exactness, multi-field BM25F,
//! loose query expansion, `#1135` structured filter pushdown, paged
//! `BlockSource`, K-way segment merger, and hybrid RRF/Linear score fusion.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use luna_vdb::engine::{
    BlockSource, CompiledFilter, Distance, FulltextDoc, FulltextEngine, FulltextSearchOptions,
    FusionMethod, GlobalQueryTerm, MetaValue, OwnedBlockSource, PagedFulltextIndex, RowBitset,
    ScoredId, SegmentReader, SliceBlockSource, TokenizerOptions, build_segment,
    fulltext::{
        DEFAULT_B, DEFAULT_K1, expand_segment_query_terms, extract_query_tokens, lucene_idf,
        search_segment, search_segment_with_global_terms, tokenize,
    },
    fuse_rankings, merge_segments,
};

struct CountingBlockSource<'a> {
    data: &'a [u8],
    reads: AtomicUsize,
    bytes_read: AtomicUsize,
}

impl<'a> CountingBlockSource<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            reads: AtomicUsize::new(0),
            bytes_read: AtomicUsize::new(0),
        }
    }

    fn reads(&self) -> usize {
        self.reads.load(Ordering::Relaxed)
    }

    fn bytes_read(&self) -> usize {
        self.bytes_read.load(Ordering::Relaxed)
    }
}

impl BlockSource for &CountingBlockSource<'_> {
    fn read_exact_at(
        &self,
        offset: u64,
        dst: &mut [u8],
    ) -> luna_vdb::engine::types::EngineResult<()> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.bytes_read.fetch_add(dst.len(), Ordering::Relaxed);
        SliceBlockSource(self.data).read_exact_at(offset, dst)
    }
}

/// Brute-force reference BM25F scorer over a `SegmentReader` (decodes every
/// posting without Block-Max skipping) to verify 100% mathematical parity!
fn brute_force_bm25f<S: BlockSource>(
    reader: &SegmentReader<S>,
    global_terms: &[GlobalQueryTerm],
    global_avgdl: &HashMap<String, f32>,
    options: &FulltextSearchOptions,
    live_bits: Option<&RowBitset>,
) -> Vec<(String, f32)> {
    let mut scores: HashMap<u32, f64> = HashMap::new();
    let nf = reader.num_fields();
    let k1 = options.k1 as f64;
    let b = options.b as f64;

    for gt in global_terms {
        let Some(entry) = reader.lookup_term(&gt.term).expect("lookup") else {
            continue;
        };
        let mut cursor = reader.open_posting_cursor(&entry).expect("cursor");
        while cursor.doc() != luna_vdb::engine::fulltext::NO_MORE_DOCS {
            let doc = cursor.doc();
            let live = live_bits.is_none_or(|bs| bs.contains(doc as usize));
            let passes = live
                && match options.filter {
                    Some(ref f) => reader.matches_filter(doc, f).expect("filter"),
                    None => true,
                };
            if passes {
                let tfs = cursor.current_tfs().expect("tfs");
                let mut tf_comb = 0.0f64;
                for &(fid, tf) in tfs {
                    let fi = fid as usize;
                    if fi >= nf {
                        continue;
                    }
                    let fname = &reader.field_names()[fi];
                    let w = options.boost.get(fname).copied().unwrap_or(1.0).max(0.0) as f64;
                    if w <= 0.0 {
                        continue;
                    }
                    let dl = reader.field_norm(doc, fid).max(1) as f64;
                    let avgdl = global_avgdl
                        .get(fname)
                        .copied()
                        .unwrap_or(reader.seg_avgdl()[fi])
                        .max(1.0) as f64;
                    let denom = (1.0 - b) + b * (dl / avgdl);
                    tf_comb += w * (tf as f64) / denom;
                }
                if tf_comb > 0.0 {
                    *scores.entry(doc).or_insert(0.0) += (gt.weight as f64)
                        * (gt.idf as f64)
                        * ((tf_comb * (k1 + 1.0)) / (tf_comb + k1));
                }
            }
            cursor.next_doc();
        }
    }

    let mut out: Vec<(String, f32)> = scores
        .into_iter()
        .map(|(d, s)| {
            let (id, _) = reader.get_doc_raw(d).expect("get_doc").expect("present");
            (id, s as f32)
        })
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let end = options.offset.saturating_add(options.top_k).min(out.len());
    if options.offset >= out.len() {
        Vec::new()
    } else {
        out[options.offset..end].to_vec()
    }
}

#[test]
fn tokenizer_parity_and_pretokenized_input() {
    let opts = TokenizerOptions::default();
    assert_eq!(
        tokenize("getUserById_v2 APIResponse", opts),
        vec!["get", "user", "by", "id", "v2", "api", "response"]
    );
    assert_eq!(tokenize("中", opts), vec!["中"]);
    assert_eq!(
        tokenize("人工智能向量数据库", opts),
        vec![
            "人工", "工智", "智能", "能向", "向量", "量数", "数据", "据库"
        ]
    );
    assert_eq!(
        tokenize("カタカナひらがな漢字", opts),
        vec![
            "カタ", "タカ", "カナ", "ナひ", "ひら", "らが", "がな", "な漢", "漢字"
        ]
    );

    let with_unigrams = TokenizerOptions { cjk_unigrams: true };
    let uni_toks = tokenize("検索", with_unigrams);
    assert_eq!(uni_toks, vec!["検索", "検", "索"]);

    // Pre-tokenized input bypasses built-in tokenizer completely.
    let mut engine = FulltextEngine::default();
    engine
        .upsert(&[FulltextDoc {
            id: "pre-1".into(),
            fields: vec![],
            tokens: Some(vec![(
                "content".into(),
                vec!["custom_token_A".into(), "intl_word".into()],
            )]),
            payload: None,
        }])
        .expect("upsert");

    let search_opts = FulltextSearchOptions {
        query_tokens: Some(vec!["custom_token_A".into()]),
        ..Default::default()
    };
    let hits = engine.search("", &search_opts).expect("search");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, "pre-1");
}

#[test]
fn bmw_matches_brute_force_bm25f_exactly_across_large_blocked_postings() {
    // 800 docs so common terms span > 6 full BP128 blocks (6 * 128 = 768 + tail)!
    let mut docs = Vec::with_capacity(800);
    let vocab = [
        "rust", "wasm", "search", "vector", "index", "segment", "block", "wand", "cache", "filter",
    ];
    for i in 0..800usize {
        let mut title = String::new();
        let mut body = String::new();
        // Common terms appear in > 500 docs; rarer terms appear selectively.
        if i % 2 == 0 {
            body.push_str("rust search ");
        }
        if i % 3 == 0 {
            body.push_str("wasm vector index ");
        }
        if i % 5 == 0 {
            title.push_str("rust segment ");
            body.push_str("segment block wand ");
        }
        if i % 7 == 0 {
            title.push_str("wasm search rust ");
            body.push_str("cache filter rust rust ");
        }
        // Add varying lengths and vocab terms so norms vary widely.
        for r in 0..(i % 15 + 1) {
            body.push_str(vocab[(i + r * 3) % vocab.len()]);
            body.push(' ');
        }
        docs.push(FulltextDoc {
            id: format!("doc-{i:04}"),
            fields: vec![("title".into(), title), ("body".into(), body)],
            tokens: None,
            payload: Some(MetaValue::object([
                ("group", MetaValue::Str(format!("g{}", i % 4))),
                ("rank", MetaValue::Int(i as i64)),
            ])),
        });
    }

    let seg_bytes = build_segment(&docs, TokenizerOptions::default()).expect("build");
    let reader =
        SegmentReader::open(SliceBlockSource(&seg_bytes), seg_bytes.len() as u64).expect("open");
    reader.verify_content_crc().expect("crc");

    // Tombstone every 11th doc to exercise tombstone handling inside BMW.
    let mut live = RowBitset::full(800);
    for i in (0..800).step_by(11) {
        live.clear(i);
    }

    let queries = [
        "rust search",
        "rust wasm vector segment",
        "cache filter wand block index",
        "search",
    ];

    for q in queries {
        for (boost_title, use_filter, offset, top_k) in [
            (1.0f32, false, 0usize, 10usize),
            (3.5f32, false, 0, 15),
            (2.0f32, true, 0, 10),
            (1.5f32, true, 5, 10),
        ] {
            let mut opts = FulltextSearchOptions {
                top_k,
                offset,
                k1: DEFAULT_K1,
                b: DEFAULT_B,
                ..Default::default()
            };
            opts.boost.insert("title".into(), boost_title);
            opts.boost.insert("body".into(), 1.0);
            if use_filter {
                opts.filter = Some(
                    CompiledFilter::compile(&MetaValue::object([
                        ("group", MetaValue::Str("g1".into())),
                        ("rank", MetaValue::object([("$gte", MetaValue::Int(100))])),
                    ]))
                    .expect("filter"),
                );
            }

            let q_tokens = extract_query_tokens(q, &opts);
            let total_docs = live.count_ones();
            let mut g_terms = Vec::new();
            for tok in q_tokens {
                if let Some(te) = reader.lookup_term(&tok).expect("lookup") {
                    g_terms.push(GlobalQueryTerm {
                        term: tok,
                        weight: 1.0,
                        idf: lucene_idf(total_docs, te.df as usize),
                    });
                }
            }
            let mut g_avgdl = HashMap::new();
            for (fi, name) in reader.field_names().iter().enumerate() {
                g_avgdl.insert(name.clone(), reader.seg_avgdl()[fi]);
            }

            let bmw_hits =
                search_segment_with_global_terms(&reader, &g_terms, &g_avgdl, &opts, Some(&live))
                    .expect("bmw");
            let ref_hits = brute_force_bm25f(&reader, &g_terms, &g_avgdl, &opts, Some(&live));

            assert_eq!(
                bmw_hits.len(),
                ref_hits.len(),
                "len mismatch for q={q:?} boost={boost_title} filter={use_filter}"
            );
            for (idx, (b_hit, (r_id, r_score))) in bmw_hits.iter().zip(ref_hits.iter()).enumerate()
            {
                assert_eq!(
                    b_hit.id, *r_id,
                    "rank {idx} id mismatch for q={q:?} boost={boost_title} filter={use_filter}"
                );
                assert!(
                    (b_hit.score - *r_score).abs() < 1e-4,
                    "rank {idx} score mismatch: bmw={} ref={}",
                    b_hit.score,
                    r_score
                );
            }
        }
    }
}

#[test]
fn dynamic_field_boost_and_loose_prefix_and_typo_expansion() {
    let docs = vec![
        FulltextDoc {
            id: "title-match".into(),
            fields: vec![
                ("title".into(), "typescript compiler architecture".into()),
                ("body".into(), "notes on web tooling and builds".into()),
            ],
            tokens: None,
            payload: None,
        },
        FulltextDoc {
            id: "body-match".into(),
            fields: vec![
                ("title".into(), "General web development notes".into()),
                (
                    "body".into(),
                    "typescript compiler compiler guide for engineers".into(),
                ),
            ],
            tokens: None,
            payload: None,
        },
        FulltextDoc {
            id: "prefix-match".into(),
            fields: vec![
                ("title".into(), "typescripting extensions".into()),
                ("body".into(), "supporting plugins".into()),
            ],
            tokens: None,
            payload: None,
        },
        FulltextDoc {
            id: "typo-match".into(),
            fields: vec![
                ("title".into(), "Database indexing".into()),
                ("body".into(), "compaction and segment merge".into()),
            ],
            tokens: None,
            payload: None,
        },
    ];

    let bytes = build_segment(&docs, TokenizerOptions::default()).expect("build");
    let reader = SegmentReader::open(SliceBlockSource(&bytes), bytes.len() as u64).expect("open");

    // Heavy title boost puts title-match above body-match.
    let mut title_boost = FulltextSearchOptions::default();
    title_boost.boost.insert("title".into(), 5.0);
    title_boost.boost.insert("body".into(), 1.0);
    let hits = search_segment(&reader, "typescript", &title_boost, None).expect("search");
    assert_eq!(hits[0].id, "title-match");

    // Heavy body boost flips ranking to body-match.
    let mut body_boost = FulltextSearchOptions::default();
    body_boost.boost.insert("title".into(), 0.2);
    body_boost.boost.insert("body".into(), 5.0);
    let hits_body = search_segment(&reader, "typescript", &body_boost, None).expect("search");
    assert_eq!(hits_body[0].id, "body-match");

    // Loose prefix expansion (`len >= 3`): "typescr" matches "typescript" & "typescripting".
    let loose_opts = FulltextSearchOptions {
        loose: true,
        ..Default::default()
    };
    let prefix_hits = search_segment(&reader, "typescr", &loose_opts, None).expect("prefix");
    let prefix_ids: Vec<&str> = prefix_hits.iter().map(|h| h.id.as_str()).collect();
    assert!(prefix_ids.contains(&"title-match"));
    assert!(prefix_ids.contains(&"prefix-match"));

    // Loose 1-edit typo expansion (`len >= 5`): "compation" (deleted 'c') matches "compaction",
    // and "databaze" (sub 's'->'z') matches "database", and "xatabase" (pos 0 sub) matches "database"!
    for typo_q in ["compation", "databaze", "xatabase", "dxtabase"] {
        let typo_hits = search_segment(&reader, typo_q, &loose_opts, None).expect("typo");
        assert!(
            typo_hits.iter().any(|h| h.id == "typo-match"),
            "expected typo query {typo_q:?} to match typo-match, got {typo_hits:?}"
        );
    }

    // Strict mode (`loose: false`) must NOT match typos.
    let strict_hits = search_segment(
        &reader,
        "compation",
        &FulltextSearchOptions::default(),
        None,
    )
    .expect("strict");
    assert!(strict_hits.is_empty());

    // Verify expansion weights (exact=1.0, expanded=0.5).
    let expanded =
        expand_segment_query_terms(&reader, &["typescript".to_string()], true).expect("expand");
    let map: HashMap<String, f32> = expanded.into_iter().collect();
    assert_eq!(map.get("typescript"), Some(&1.0));
    assert_eq!(map.get("typescripting"), Some(&0.5));
}

#[test]
fn paged_segment_reads_only_needed_blocks_and_bloom_skips_missing_ids() {
    let mut docs = Vec::with_capacity(2000);
    for i in 0..2000usize {
        docs.push(FulltextDoc {
            id: format!("chunk-{i:06}"),
            fields: vec![
                ("title".into(), format!("标题编号 {i} DocumentTitle{i}")),
                (
                    "body".into(),
                    format!("这是一段关于向量检索与全文搜索的测试内容 uniqueid{i} commonword"),
                ),
            ],
            tokens: None,
            payload: Some(MetaValue::object([
                ("kb", MetaValue::Str(format!("kb-{}", i % 5))),
                ("idx", MetaValue::Int(i as i64)),
            ])),
        });
    }
    let bytes = build_segment(&docs, TokenizerOptions::default()).expect("build");
    let source = CountingBlockSource::new(&bytes);

    let reader = SegmentReader::open(&source, bytes.len() as u64).expect("open");
    let open_bytes = source.bytes_read();
    // Open must read only footer + sparse index + fields/norms + docstore index + bloom —
    // well under half of total segment bytes!
    assert!(
        open_bytes < bytes.len() / 2,
        "open read too much: {open_bytes} / {} bytes",
        bytes.len()
    );
    assert!(
        reader.resident_bytes() < bytes.len() / 2,
        "resident RAM too high: {} vs segment {}",
        reader.resident_bytes(),
        bytes.len()
    );

    // Bloom filter should reject almost all missing IDs with ZERO extra disk reads!
    let reads_before = source.reads();
    for miss in 0..200 {
        assert_eq!(
            reader
                .find_doc_id(&format!("nonexistent-id-{miss}"))
                .expect("find"),
            None
        );
    }
    let reads_after_misses = source.reads() - reads_before;
    // 200 misses at ~0.8% FP rate -> ~1-2 false positives (< 40 reads total even with binsearch).
    assert!(
        reads_after_misses < 50,
        "expected Bloom filter to skip negative lookups, did {reads_after_misses} reads"
    );

    // Existing IDs resolve accurately!
    for check in [0usize, 1, 513, 1999] {
        let id = format!("chunk-{check:06}");
        let doc_id = reader.find_doc_id(&id).expect("find").expect("present");
        assert_eq!(doc_id as usize, check);
        let (stored_id, payload) = reader.get_doc(doc_id).expect("get").expect("doc");
        assert_eq!(stored_id, id);
        assert!(payload.is_some());
    }

    // Rare term search should touch only a tiny fraction of the segment!
    let bytes_before_query = source.bytes_read();
    let hits = search_segment(
        &reader,
        "uniqueid1234",
        &FulltextSearchOptions::default(),
        None,
    )
    .expect("search");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, "chunk-001234");
    let query_bytes = source.bytes_read() - bytes_before_query;
    assert!(
        query_bytes < 64 * 1024,
        "rare term query read too many bytes: {query_bytes}"
    );
}

#[test]
fn multi_segment_bm25f_and_kway_merge_with_tombstones() {
    let seg1_docs = vec![
        FulltextDoc {
            id: "d1".into(),
            fields: vec![("body".into(), "rust fulltext engine".into())],
            tokens: None,
            payload: Some(MetaValue::object([("ver", MetaValue::Int(1))])),
        },
        FulltextDoc {
            id: "d2".into(),
            fields: vec![("body".into(), "deleted obsolete document".into())],
            tokens: None,
            payload: Some(MetaValue::object([("ver", MetaValue::Int(1))])),
        },
        FulltextDoc {
            id: "d3".into(),
            fields: vec![
                ("title".into(), "中文搜索".into()),
                ("body".into(), "混合检索系统".into()),
            ],
            tokens: None,
            payload: Some(MetaValue::object([("lang", MetaValue::Str("zh".into()))])),
        },
    ];
    let seg2_docs = vec![
        FulltextDoc {
            id: "d4".into(),
            fields: vec![
                ("title".into(), "Rust Engine".into()),
                ("body".into(), "paged segment store".into()),
            ],
            tokens: None,
            payload: Some(MetaValue::object([("lang", MetaValue::Str("en".into()))])),
        },
        FulltextDoc {
            id: "d5".into(),
            fields: vec![("body".into(), "hybrid fusion rrf linear".into())],
            tokens: None,
            payload: Some(MetaValue::object([("lang", MetaValue::Str("en".into()))])),
        },
    ];

    let b1 = build_segment(&seg1_docs, TokenizerOptions::default()).expect("seg1");
    let b2 = build_segment(&seg2_docs, TokenizerOptions::default()).expect("seg2");

    let mut index = PagedFulltextIndex::new(TokenizerOptions::default());
    index.add_segment(
        SegmentReader::open(OwnedBlockSource(b1), 0)
            .err()
            .map(|_| ())
            .map_or_else(
                || unreachable!(),
                |_| {
                    SegmentReader::open(
                        OwnedBlockSource(
                            build_segment(&seg1_docs, TokenizerOptions::default()).expect("b1"),
                        ),
                        build_segment(&seg1_docs, TokenizerOptions::default())
                            .expect("b1")
                            .len() as u64,
                    )
                    .expect("open1")
                },
            ),
        None,
    );
    let b2_len = b2.len() as u64;
    index.add_segment(
        SegmentReader::open(OwnedBlockSource(b2), b2_len).expect("open2"),
        None,
    );

    // Upsert an updated version of `d1` into MemSegment (tombstoning old `d1` in seg1)
    // and remove `d2`.
    index
        .upsert(&[FulltextDoc {
            id: "d1".into(),
            fields: vec![("body".into(), "rust fulltext updated v2".into())],
            tokens: None,
            payload: Some(MetaValue::object([("ver", MetaValue::Int(2))])),
        }])
        .expect("upsert");
    assert_eq!(index.remove(&["d2".into()]).expect("remove"), 1);
    assert_eq!(index.live_count(), 4);

    // Verify search finds updated d1 with ver=2, never sees deleted d2, and honors filter!
    let opts = FulltextSearchOptions {
        include_payload: true,
        ..Default::default()
    };
    let hits = index.search("rust", &opts).expect("search rust");
    let ids: Vec<&str> = hits.iter().map(|h| h.id.as_str()).collect();
    assert!(ids.contains(&"d1"));
    assert!(ids.contains(&"d4"));
    let d1_hit = hits.iter().find(|h| h.id == "d1").expect("d1");
    assert_eq!(
        d1_hit.payload,
        Some(MetaValue::object([("ver", MetaValue::Int(2))]))
    );
    assert!(
        index
            .search("obsolete", &opts)
            .expect("obsolete")
            .is_empty()
    );

    // Now run K-way merge across the two immutable segments + flushed MemSegment!
    let mem_bytes = index.mem_mut().to_lfs_segment().expect("flush mem");
    let mem_reader =
        SegmentReader::open(OwnedBlockSource(mem_bytes.clone()), mem_bytes.len() as u64)
            .expect("open mem");
    let inputs: Vec<(&SegmentReader<OwnedBlockSource>, Option<&RowBitset>)> = vec![
        (&index.segments()[0].0, Some(&index.segments()[0].1)),
        (&index.segments()[1].0, Some(&index.segments()[1].1)),
        (&mem_reader, None),
    ];
    let merged_bytes = merge_segments(&inputs).expect("merge");
    let merged_reader =
        SegmentReader::open(SliceBlockSource(&merged_bytes), merged_bytes.len() as u64)
            .expect("open merged");
    merged_reader.verify_content_crc().expect("merged crc");

    // Merged segment has exactly 4 live docs (d3, d4, d5, d1-v2), zero tombstones!
    assert_eq!(merged_reader.doc_count(), 4);
    assert_eq!(merged_reader.find_doc_id("d2").expect("find d2"), None);
    assert!(merged_reader.find_doc_id("d1").expect("find d1").is_some());
    assert!(merged_reader.find_doc_id("d3").expect("find d3").is_some());

    let merged_hits = search_segment(&merged_reader, "混合检索", &opts, None).expect("zh");
    assert_eq!(merged_hits.len(), 1);
    assert_eq!(merged_hits[0].id, "d3");

    // FulltextEngine::load roundtrip from LFS1!
    let restored =
        FulltextEngine::load(&merged_bytes, TokenizerOptions::default()).expect("load engine");
    assert_eq!(restored.len(), 4);
    let restored_hits = restored
        .search("hybrid rrf", &opts)
        .expect("restored search");
    assert_eq!(restored_hits.len(), 1);
    assert_eq!(restored_hits[0].id, "d5");
}

#[test]
fn hybrid_fusion_rrf_and_linear_all_metrics() {
    let vec_hits = vec![
        ScoredId::new("doc-a", 0.05),
        ScoredId::new("doc-b", 0.20),
        ScoredId::new("doc-c", 0.40),
    ];
    let text_hits = vec![
        ScoredId::new("doc-c", 12.0),
        ScoredId::new("doc-d", 10.0),
        ScoredId::new("doc-a", 6.0),
    ];

    let rrf = fuse_rankings(
        &vec_hits,
        &text_hits,
        FusionMethod::Rrf {
            k: 60.0,
            vector_weight: 1.0,
            text_weight: 1.0,
        },
        10,
        0,
    );
    // Both doc-a (ranks 1 & 3) and doc-c (ranks 3 & 1) have identical RRF scores!
    // Deterministic tie-breaker puts "doc-a" before "doc-c".
    assert_eq!(rrf[0].id, "doc-a");
    assert_eq!(rrf[1].id, "doc-c");
    assert!((rrf[0].score - rrf[1].score).abs() < 1e-7);

    // Weighted RRF favoring text puts doc-c first.
    let rrf_text_heavy = fuse_rankings(
        &vec_hits,
        &text_hits,
        FusionMethod::Rrf {
            k: 60.0,
            vector_weight: 0.5,
            text_weight: 2.0,
        },
        10,
        0,
    );
    assert_eq!(rrf_text_heavy[0].id, "doc-c");

    // Linear L2 and Dot metrics produce finite scores in [0, 1].
    for metric in [Distance::Cosine, Distance::Euclidean, Distance::DotProduct] {
        let lin = fuse_rankings(
            &vec_hits,
            &text_hits,
            FusionMethod::Linear { alpha: 0.6, metric },
            4,
            0,
        );
        assert_eq!(lin.len(), 4);
        for h in &lin {
            assert!(h.score.is_finite() && h.score >= 0.0 && h.score <= 1.0001);
        }
    }
}
