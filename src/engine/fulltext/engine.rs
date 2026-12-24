//! Multi-field BM25F fulltext engine, Block-Max WAND query executor, loose
//! query expansion (prefix + 1-edit), and multi-segment global IDF/avgdl
//! coordination.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap};

use crate::engine::bitset::RowBitset;
use crate::engine::filter::{self, CompiledFilter};
use crate::engine::fulltext::posting::{
    NO_MORE_DOCS, PostingCursor, PostingEntry, decode_impact, decode_small_float,
    encode_posting_list, encode_small_float,
};
use crate::engine::fulltext::segment::{
    BlockSource, DOCSTORE_BLOCK_SIZE, FulltextDoc, IMPACT_REF_B, SegmentReader, SliceBlockSource,
    compute_unit_impact,
};
use crate::engine::fulltext::tokenizer::{
    TokenizerOptions, is_cjk_token, is_edit_distance_le_1, tokenize,
};
use crate::engine::ids::IdMap;
use crate::engine::meta::{MetaStore, MetaValue};
use crate::engine::types::{EngineError, EngineResult};

/// Default BM25F `k1` saturation parameter.
pub const DEFAULT_K1: f32 = 1.2;

/// Default BM25F `b` length normalization parameter.
pub const DEFAULT_B: f32 = 0.75;

/// Cap on expanded prefix / 1-edit terms per query token when `loose == true`.
pub const MAX_LOOSE_EXPANSIONS: usize = 64;

/// Weight applied to `loose: true` expanded terms (prefix & 1-edit).
pub const LOOSE_TERM_WEIGHT: f32 = 0.5;

// ---------------------------------------------------------------------------
// Public Options, Hits, Stats
// ---------------------------------------------------------------------------

/// Search options for BM25F fulltext queries.
#[derive(Debug, Clone)]
pub struct FulltextSearchOptions {
    pub top_k: usize,
    pub offset: usize,
    /// Dynamic query-time per-field boost weights (defaults to `1.0`).
    pub boost: HashMap<String, f32>,
    /// Enable loose query expansion: prefix (`len >= 3`, cap 64, weight `0.5`)
    /// + 1-edit typo (`len >= 5`, cap 64, weight `0.5`).
    pub loose: bool,
    pub tokenizer: TokenizerOptions,
    /// Optional pre-tokenized query tokens (bypasses built-in tokenizer).
    pub query_tokens: Option<Vec<String>>,
    /// Optional `#1135` structured metadata filter pushed down into scoring.
    pub filter: Option<CompiledFilter>,
    /// Attach decoded metadata payload on returned hits.
    pub include_payload: bool,
    pub k1: f32,
    pub b: f32,
}

impl Default for FulltextSearchOptions {
    fn default() -> Self {
        Self {
            top_k: 10,
            offset: 0,
            boost: HashMap::new(),
            loose: false,
            tokenizer: TokenizerOptions::default(),
            query_tokens: None,
            filter: None,
            include_payload: false,
            k1: DEFAULT_K1,
            b: DEFAULT_B,
        }
    }
}

/// One fulltext BM25F search hit.
#[derive(Debug, Clone, PartialEq)]
pub struct FulltextHit {
    pub id: String,
    pub score: f32,
    pub payload: Option<MetaValue>,
}

/// Statistics for an in-memory [`FulltextEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FulltextStats {
    /// Number of live documents.
    pub count: usize,
    /// Total document slots (including tombstones).
    pub doc_count: usize,
    /// Number of tombstoned documents.
    pub deleted: usize,
    /// Distinct terms currently indexed.
    pub term_count: usize,
    /// Approximate heap memory usage in bytes.
    pub memory_bytes: usize,
}

/// Pre-weighted query term with globally aggregated Lucene IDF, used for exact
/// cross-segment BM25F scoring.
#[derive(Debug, Clone)]
pub struct GlobalQueryTerm {
    pub term: String,
    pub weight: f32,
    pub idf: f32,
}

/// Lucene non-negative BM25 IDF: `ln(1 + (N - df + 0.5) / (df + 0.5))`.
#[inline]
pub fn lucene_idf(total_docs: usize, df: usize) -> f32 {
    if total_docs == 0 {
        return 0.0;
    }
    let n = total_docs as f64;
    let d = df as f64;
    // Clamp numerator >= 0.5 so tombstoned df > N still yields a positive IDF.
    let num = (n - d + 0.5).max(0.5);
    let den = d + 0.5;
    (1.0 + num / den).ln() as f32
}

/// Prepare unique query tokens from `query` (or `options.query_tokens`).
pub fn extract_query_tokens(query: &str, options: &FulltextSearchOptions) -> Vec<String> {
    let raw = match options.query_tokens {
        Some(ref toks) => toks.clone(),
        None => tokenize(query, options.tokenizer),
    };
    let mut unique = Vec::with_capacity(raw.len());
    for tok in raw {
        if !tok.is_empty() && !unique.contains(&tok) {
            unique.push(tok);
        }
    }
    unique
}

// ---------------------------------------------------------------------------
// SegmentReader: loose expansion + Block-Max WAND BM25F scoring
// ---------------------------------------------------------------------------

/// Expand query tokens against a [`SegmentReader`]'s sorted Front-Coded term
/// dictionary (exact terms with weight `1.0`, plus prefix & 1-edit terms with
/// weight `0.5` when `loose == true`).
pub fn expand_segment_query_terms<S: BlockSource>(
    reader: &SegmentReader<S>,
    query_tokens: &[String],
    loose: bool,
) -> EngineResult<Vec<(String, f32)>> {
    let mut weights: HashMap<String, f32> = HashMap::with_capacity(query_tokens.len() * 2);

    for tok in query_tokens {
        weights.insert(tok.clone(), 1.0);
        if loose && !is_cjk_token(tok) {
            let char_len = tok.chars().count();
            if char_len >= 3 {
                let prefixes = reader.prefix_terms(tok, MAX_LOOSE_EXPANSIONS, true)?;
                for entry in prefixes {
                    weights
                        .entry(entry.term)
                        .and_modify(|w| *w = w.max(LOOSE_TERM_WEIGHT))
                        .or_insert(LOOSE_TERM_WEIGHT);
                }
            }
            if char_len >= 5 {
                let edits = reader.edit_distance_1_terms(tok, MAX_LOOSE_EXPANSIONS)?;
                for entry in edits {
                    weights
                        .entry(entry.term)
                        .and_modify(|w| *w = w.max(LOOSE_TERM_WEIGHT))
                        .or_insert(LOOSE_TERM_WEIGHT);
                }
            }
        }
    }

    let mut out: Vec<(String, f32)> = weights.into_iter().collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

struct BmwCursor {
    cursor: PostingCursor,
    weight: f32,
    idf: f32,
    term_max_score: f32,
}

#[derive(Debug, Clone)]
struct HeapCandidate {
    score: f32,
    doc_id: u32,
    id: String,
}

impl PartialEq for HeapCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.id == other.id
    }
}
impl Eq for HeapCandidate {}

impl Ord for HeapCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by score (worst score at top); on exact tie, lexicographically
        // larger `id` is worse and evicted first. Strictly total & transitive!
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.id.cmp(&other.id))
    }
}

impl PartialOrd for HeapCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Score a single [`SegmentReader`] using globally supplied `(term, weight, idf)`
/// and `global_avgdl` via **Block-Max WAND**, honoring `live_bits` tombstones
/// and optional `#1135` structured `filter`.
pub fn search_segment_with_global_terms<S: BlockSource>(
    reader: &SegmentReader<S>,
    global_terms: &[GlobalQueryTerm],
    global_avgdl: &HashMap<String, f32>,
    options: &FulltextSearchOptions,
    live_bits: Option<&RowBitset>,
) -> EngineResult<Vec<FulltextHit>> {
    let needed = options.offset.saturating_add(options.top_k);
    if needed == 0 || reader.doc_count() == 0 || global_terms.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(ref f) = options.filter
        && f.is_match_none()
    {
        return Ok(Vec::new());
    }

    let nf = reader.num_fields();
    let k1 = if options.k1.is_finite() && options.k1 >= 0.0 {
        options.k1
    } else {
        DEFAULT_K1
    };
    let b = if options.b.is_finite() && (0.0..=1.0).contains(&options.b) {
        options.b
    } else {
        DEFAULT_B
    };

    // Precompute per-field boost weights, effective avgdl, and BMW upper-bound scale.
    let mut field_boost = vec![1.0f32; nf];
    let mut field_avgdl = vec![1.0f32; nf];
    let mut max_impact_scale = 0.0f32;
    let standard_b = (b - IMPACT_REF_B).abs() < 1e-4;

    for fi in 0..nf {
        let fname = &reader.field_names()[fi];
        let w = options.boost.get(fname).copied().unwrap_or(1.0).max(0.0);
        let seg_avg = reader.seg_avgdl()[fi].max(1.0);
        let g_avg = global_avgdl.get(fname).copied().unwrap_or(seg_avg).max(1.0);
        field_boost[fi] = w;
        field_avgdl[fi] = g_avg;
        if w > 0.0 {
            if standard_b {
                let ratio = (g_avg / seg_avg).max(1.0);
                let scale = w * ratio;
                if scale > max_impact_scale {
                    max_impact_scale = scale;
                }
            } else {
                max_impact_scale = f32::INFINITY;
            }
        }
    }
    if max_impact_scale == 0.0 {
        return Ok(Vec::new());
    }
    if max_impact_scale.is_finite() {
        // Tiny safety margin for floating-point rounding.
        max_impact_scale *= 1.002;
    }

    let impact_to_upper_score = |impact_code: u8, weight: f32, idf: f32| -> f32 {
        let raw = decode_impact(impact_code);
        let tf_ub = if raw == 0.0 {
            0.0
        } else if !raw.is_finite() || !max_impact_scale.is_finite() {
            f32::INFINITY
        } else {
            raw * max_impact_scale
        };
        let bm = if !tf_ub.is_finite() {
            k1 + 1.0
        } else if tf_ub == 0.0 {
            0.0
        } else {
            (tf_ub * (k1 + 1.0)) / (tf_ub + k1)
        };
        weight * idf * bm
    };

    // Open posting cursors for all matching dictionary terms.
    let mut cursors: Vec<BmwCursor> = Vec::with_capacity(global_terms.len());
    for gt in global_terms {
        if gt.weight <= 0.0 || gt.idf <= 0.0 {
            continue;
        }
        let Some(entry) = reader.lookup_term(&gt.term)? else {
            continue;
        };
        let cur = reader.open_posting_cursor(&entry)?;
        if cur.doc() == NO_MORE_DOCS {
            continue;
        }
        let term_max_score = impact_to_upper_score(entry.term_max_impact, gt.weight, gt.idf);
        cursors.push(BmwCursor {
            cursor: cur,
            weight: gt.weight,
            idf: gt.idf,
            term_max_score,
        });
    }

    if cursors.is_empty() {
        return Ok(Vec::new());
    }

    let mut heap: BinaryHeap<HeapCandidate> = BinaryHeap::with_capacity(needed + 1);
    let mut threshold = 0.0f32;
    const TIE_EPS: f32 = 1e-5;

    // Block-Max WAND main loop.
    loop {
        // Drop exhausted cursors and keep remaining sorted by `doc()`.
        cursors.retain(|c| c.cursor.doc() != NO_MORE_DOCS);
        if cursors.is_empty() {
            break;
        }
        cursors.sort_unstable_by_key(|c| c.cursor.doc());

        // 1. Find WAND pivot using term-level upper bounds.
        let mut acc_ub = 0.0f32;
        let mut pivot_idx = None;
        for (i, c) in cursors.iter().enumerate() {
            acc_ub += c.term_max_score;
            if acc_ub + TIE_EPS >= threshold {
                pivot_idx = Some(i);
                break;
            }
        }
        let Some(mut p) = pivot_idx else {
            // Even summing ALL remaining cursors cannot reach `threshold`.
            break;
        };

        let pivot_doc = cursors[p].cursor.doc();
        while p + 1 < cursors.len() && cursors[p + 1].cursor.doc() == pivot_doc {
            p += 1;
        }

        // 2. Block-Max upper bound check at `pivot_doc` WITHOUT decoding doc/TF blocks!
        let mut block_ub = 0.0f32;
        let mut min_block_end = NO_MORE_DOCS;
        for c in cursors.iter_mut().take(p + 1) {
            c.cursor.advance_shallow(pivot_doc);
            let b_max_doc = c.cursor.shallow_block_max_doc();
            if b_max_doc < min_block_end {
                min_block_end = b_max_doc;
            }
            if b_max_doc >= pivot_doc {
                block_ub +=
                    impact_to_upper_score(c.cursor.shallow_block_max_impact(), c.weight, c.idf);
            }
        }

        if heap.len() >= needed && block_ub + TIE_EPS < threshold {
            // BLOCK SKIP! No document in `[pivot_doc..=min_block_end]` can beat `threshold`.
            let next_after_block = min_block_end.saturating_add(1);
            let next_target = if p + 1 < cursors.len() {
                next_after_block.min(cursors[p + 1].cursor.doc())
            } else {
                next_after_block
            };
            let target = next_target.max(pivot_doc.saturating_add(1));
            // Advance the cursor with longest posting list (highest df) in `0..=p` to `target`.
            let mut pick = 0usize;
            let mut max_df = 0usize;
            for (i, c) in cursors.iter().enumerate().take(p + 1) {
                if c.cursor.df() >= max_df {
                    max_df = c.cursor.df();
                    pick = i;
                }
            }
            cursors[pick].cursor.advance(target);
            continue;
        }

        // 3. If all cursors `0..=p` are aligned at `pivot_doc`, score it!
        if cursors[0].cursor.doc() == pivot_doc {
            let is_live = live_bits.is_none_or(|bs| bs.contains(pivot_doc as usize));
            let passes_filter = if is_live {
                match options.filter {
                    Some(ref compiled) => reader.matches_filter(pivot_doc, compiled)?,
                    None => true,
                }
            } else {
                false
            };

            if passes_filter {
                let mut total_score = 0.0f64;
                for c in cursors.iter_mut().take(p + 1) {
                    let tfs = c.cursor.current_tfs()?;
                    let mut tf_comb = 0.0f64;
                    for &(fid, tf) in tfs {
                        let fi = fid as usize;
                        if fi >= nf {
                            continue;
                        }
                        let w = field_boost[fi] as f64;
                        if w <= 0.0 {
                            continue;
                        }
                        let dl = reader.field_norm(pivot_doc, fid).max(1) as f64;
                        let avgdl = field_avgdl[fi] as f64;
                        let denom = (1.0 - b as f64) + (b as f64) * (dl / avgdl);
                        tf_comb += w * (tf as f64) / denom;
                    }
                    if tf_comb > 0.0 {
                        let k1_f64 = k1 as f64;
                        total_score += (c.weight as f64)
                            * (c.idf as f64)
                            * ((tf_comb * (k1_f64 + 1.0)) / (tf_comb + k1_f64));
                    }
                }
                let total_score = total_score as f32;

                if total_score > 0.0 {
                    if heap.len() < needed {
                        let cand_id = reader
                            .get_doc_raw(pivot_doc)?
                            .map(|(id, _)| id)
                            .unwrap_or_default();
                        heap.push(HeapCandidate {
                            score: total_score,
                            doc_id: pivot_doc,
                            id: cand_id,
                        });
                        if heap.len() == needed
                            && let Some(worst) = heap.peek()
                        {
                            threshold = worst.score;
                        }
                    } else if let Some(worst) = heap.peek()
                        && total_score + TIE_EPS >= worst.score
                    {
                        let cand_id = reader
                            .get_doc_raw(pivot_doc)?
                            .map(|(id, _)| id)
                            .unwrap_or_default();
                        let better = total_score.total_cmp(&worst.score) == Ordering::Greater
                            || (total_score.to_bits() == worst.score.to_bits()
                                && cand_id < worst.id);
                        if better {
                            heap.pop();
                            heap.push(HeapCandidate {
                                score: total_score,
                                doc_id: pivot_doc,
                                id: cand_id,
                            });
                            if let Some(new_worst) = heap.peek() {
                                threshold = new_worst.score;
                            }
                        }
                    }
                }
            }

            // Advance all cursors positioned at `pivot_doc`.
            for c in cursors.iter_mut().take(p + 1) {
                c.cursor.next_doc();
            }
        } else {
            // Advance a lagging cursor (`< pivot_doc`) directly to `pivot_doc`.
            // Pick the lagging cursor with highest df for fastest progress.
            let mut pick = 0usize;
            let mut max_df = 0usize;
            for (i, c) in cursors.iter().enumerate().take(p) {
                if c.cursor.doc() < pivot_doc && c.cursor.df() >= max_df {
                    max_df = c.cursor.df();
                    pick = i;
                }
            }
            cursors[pick].cursor.advance(pivot_doc);
        }
    }

    // Materialize final hits from DocStore (only `<= needed` docs touched!).
    let mut hits = Vec::with_capacity(heap.len());
    for cand in heap {
        if options.include_payload {
            if let Some((id, payload)) = reader.get_doc(cand.doc_id)? {
                hits.push(FulltextHit {
                    id,
                    score: cand.score,
                    payload,
                });
            }
        } else {
            hits.push(FulltextHit {
                id: cand.id,
                score: cand.score,
                payload: None,
            });
        }
    }

    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
    if options.offset >= hits.len() {
        return Ok(Vec::new());
    }
    let end = options.offset.saturating_add(options.top_k).min(hits.len());
    Ok(hits.drain(options.offset..end).collect())
}

/// Standalone search on a single [`SegmentReader`].
pub fn search_segment<S: BlockSource>(
    reader: &SegmentReader<S>,
    query: &str,
    options: &FulltextSearchOptions,
    live_bits: Option<&RowBitset>,
) -> EngineResult<Vec<FulltextHit>> {
    let q_tokens = extract_query_tokens(query, options);
    if q_tokens.is_empty() || reader.doc_count() == 0 {
        return Ok(Vec::new());
    }
    let expanded = expand_segment_query_terms(reader, &q_tokens, options.loose)?;
    let total_docs = match live_bits {
        Some(bs) => bs.count_ones(),
        None => reader.doc_count() as usize,
    };
    if total_docs == 0 {
        return Ok(Vec::new());
    }

    let mut global_terms = Vec::with_capacity(expanded.len());
    for (term, weight) in expanded {
        if let Some(entry) = reader.lookup_term(&term)? {
            let idf = lucene_idf(total_docs, entry.df as usize);
            global_terms.push(GlobalQueryTerm { term, weight, idf });
        }
    }

    let mut global_avgdl = HashMap::with_capacity(reader.num_fields());
    for (i, name) in reader.field_names().iter().enumerate() {
        global_avgdl.insert(name.clone(), reader.seg_avgdl()[i]);
    }

    search_segment_with_global_terms(reader, &global_terms, &global_avgdl, options, live_bits)
}

// ---------------------------------------------------------------------------
// In-Memory FulltextEngine (MemSegment + Browser Standalone Engine)
// ---------------------------------------------------------------------------

type MemPostingList = Vec<(u32, Vec<(u8, u32)>)>;

/// Mutable in-memory BM25F fulltext engine.
///
/// Serves both as the hot write buffer (`MemSegment`) in persistent Node
/// deployments and as a standalone browser/WASM fulltext index with
/// `serialize()` / `deserialize()` backed by the `LFS1` format.
#[derive(Debug, Clone)]
pub struct FulltextEngine {
    tokenizer: TokenizerOptions,
    ids: IdMap,
    meta: MetaStore,
    field_names: Vec<String>,
    field_name_to_id: HashMap<String, u8>,
    /// Per-field total token lengths across LIVE documents only.
    field_totals: Vec<u64>,
    /// Per-doc encoded SmallFloat norms: `doc_norms[doc_id]` stores `(field_id, norm_code)`.
    doc_norms: Vec<Vec<(u8, u8)>>,
    /// Sorted inverted index: `term -> ascending (doc_id, Vec<(field_id, tf)>)`.
    inverted: BTreeMap<String, MemPostingList>,
}

impl Default for FulltextEngine {
    fn default() -> Self {
        Self::new(TokenizerOptions::default())
    }
}

impl FulltextEngine {
    pub fn new(tokenizer: TokenizerOptions) -> Self {
        Self {
            tokenizer,
            ids: IdMap::new(),
            meta: MetaStore::new(),
            field_names: Vec::new(),
            field_name_to_id: HashMap::new(),
            field_totals: Vec::new(),
            doc_norms: Vec::new(),
            inverted: BTreeMap::new(),
        }
    }

    #[inline]
    pub fn tokenizer_options(&self) -> TokenizerOptions {
        self.tokenizer
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    #[inline]
    pub fn has(&self, id: &str) -> bool {
        self.ids.contains(id)
    }

    #[inline]
    pub fn field_names(&self) -> &[String] {
        &self.field_names
    }

    #[inline]
    pub fn field_totals(&self) -> &[u64] {
        &self.field_totals
    }

    pub fn field_totals_map(&self) -> HashMap<String, u64> {
        self.field_names
            .iter()
            .enumerate()
            .map(|(i, name)| (name.clone(), self.field_totals[i]))
            .collect()
    }

    pub fn get_payload(&self, id: &str) -> Option<MetaValue> {
        let row = self.ids.get(id)?;
        self.meta.get(row)
    }

    fn get_or_insert_field(&mut self, name: &str) -> EngineResult<u8> {
        if let Some(&fid) = self.field_name_to_id.get(name) {
            return Ok(fid);
        }
        if self.field_names.len() >= 255 {
            return Err(EngineError::new(
                "fulltext engine supports at most 255 distinct fields",
            ));
        }
        let fid = self.field_names.len() as u8;
        self.field_names.push(name.to_string());
        self.field_name_to_id.insert(name.to_string(), fid);
        self.field_totals.push(0);
        Ok(fid)
    }

    fn subtract_doc_norms(&mut self, row: usize) {
        if let Some(norms) = self.doc_norms.get_mut(row) {
            for &(fid, code) in norms.iter() {
                let fi = fid as usize;
                if let Some(tot) = self.field_totals.get_mut(fi) {
                    *tot = tot.saturating_sub(decode_small_float(code) as u64);
                }
            }
            norms.clear();
        }
    }

    /// Upsert a batch of documents (replacing any existing document with the
    /// same `id` via tombstone).
    pub fn upsert(&mut self, docs: &[FulltextDoc]) -> EngineResult<()> {
        // Validate payloads upfront for all-or-nothing error behavior.
        for doc in docs {
            if let Some(ref payload) = doc.payload {
                payload.validate()?;
            }
        }

        let mut doc_terms: HashMap<String, Vec<(u8, u32)>> = HashMap::new();
        let mut field_lens: HashMap<u8, u32> = HashMap::new();

        for doc in docs {
            // Tombstone previous version if ID already exists.
            if let Ok(old_row) = self.ids.remove(&doc.id) {
                let old_idx = old_row as usize;
                self.subtract_doc_norms(old_idx);
                self.meta.clear_row(old_idx);
            }

            let new_row = self.ids.insert_str(&doc.id)?;
            self.meta.push(doc.payload.as_ref());

            doc_terms.clear();
            field_lens.clear();

            if let Some(ref tok_fields) = doc.tokens {
                for (fname, toks) in tok_fields {
                    let fid = self.get_or_insert_field(fname)?;
                    for tok in toks {
                        if tok.is_empty() {
                            continue;
                        }
                        *field_lens.entry(fid).or_insert(0) += 1;
                        let entry = doc_terms.entry(tok.clone()).or_default();
                        if let Some(slot) = entry.iter_mut().find(|(f, _)| *f == fid) {
                            slot.1 = slot.1.saturating_add(1);
                        } else {
                            entry.push((fid, 1));
                        }
                    }
                }
            } else {
                for (fname, text) in &doc.fields {
                    let fid = self.get_or_insert_field(fname)?;
                    let toks = tokenize(text, self.tokenizer);
                    for tok in toks {
                        if tok.is_empty() {
                            continue;
                        }
                        *field_lens.entry(fid).or_insert(0) += 1;
                        let entry = doc_terms.entry(tok).or_default();
                        if let Some(slot) = entry.iter_mut().find(|(f, _)| *f == fid) {
                            slot.1 = slot.1.saturating_add(1);
                        } else {
                            entry.push((fid, 1));
                        }
                    }
                }
            }

            let mut norm_pairs = Vec::with_capacity(field_lens.len());
            for (fid, flen) in field_lens.drain() {
                let code = encode_small_float(flen);
                let est = decode_small_float(code) as u64;
                if let Some(tot) = self.field_totals.get_mut(fid as usize) {
                    *tot = tot.saturating_add(est);
                }
                norm_pairs.push((fid, code));
            }
            norm_pairs.sort_unstable_by_key(|&(fid, _)| fid);
            self.doc_norms.push(norm_pairs);

            for (term, mut fields) in doc_terms.drain() {
                fields.sort_unstable_by_key(|&(fid, _)| fid);
                self.inverted
                    .entry(term)
                    .or_default()
                    .push((new_row, fields));
            }
        }

        Ok(())
    }

    /// Remove documents by `id` idempotently. Returns number of docs removed.
    pub fn remove(&mut self, ids: &[String]) -> usize {
        let mut removed = 0usize;
        for id in ids {
            if let Ok(old_row) = self.ids.remove(id) {
                let idx = old_row as usize;
                self.subtract_doc_norms(idx);
                self.meta.clear_row(idx);
                removed += 1;
            }
        }
        removed
    }

    pub fn clear(&mut self) {
        self.ids.clear();
        self.meta.clear();
        self.field_names.clear();
        self.field_name_to_id.clear();
        self.field_totals.clear();
        self.doc_norms.clear();
        self.inverted.clear();
    }

    pub fn stats(&self) -> FulltextStats {
        let inv_bytes: usize = self
            .inverted
            .iter()
            .map(|(k, v)| {
                k.capacity()
                    + 48
                    + v.capacity() * std::mem::size_of::<(u32, Vec<(u8, u32)>)>()
                    + v.iter().map(|(_, f)| f.capacity() * 8).sum::<usize>()
            })
            .sum();
        let norm_bytes: usize = self
            .doc_norms
            .iter()
            .map(|v| v.capacity() * 2 + std::mem::size_of::<Vec<(u8, u8)>>())
            .sum();
        FulltextStats {
            count: self.ids.len(),
            doc_count: self.ids.slots(),
            deleted: self.ids.dead(),
            term_count: self.inverted.len(),
            memory_bytes: self.ids.memory_bytes()
                + self.meta.memory_bytes()
                + inv_bytes
                + norm_bytes,
        }
    }

    /// Live document frequency for `term`.
    pub fn term_df(&self, term: &str) -> u32 {
        let Some(list) = self.inverted.get(term) else {
            return 0;
        };
        list.iter()
            .filter(|&&(doc_id, _)| self.ids.is_live(doc_id))
            .count() as u32
    }

    /// Expand query tokens against this in-memory `BTreeMap` dictionary.
    pub fn expand_query_terms(&self, query_tokens: &[String], loose: bool) -> Vec<(String, f32)> {
        let mut weights: HashMap<String, f32> = HashMap::with_capacity(query_tokens.len() * 2);

        for tok in query_tokens {
            weights.insert(tok.clone(), 1.0);
            if loose && !is_cjk_token(tok) {
                let char_len = tok.chars().count();
                if char_len >= 3 {
                    let mut count = 0usize;
                    for (term, _) in self.inverted.range(tok.clone()..) {
                        if !term.starts_with(tok.as_str()) {
                            break;
                        }
                        if term == tok {
                            continue;
                        }
                        weights
                            .entry(term.clone())
                            .and_modify(|w| *w = w.max(LOOSE_TERM_WEIGHT))
                            .or_insert(LOOSE_TERM_WEIGHT);
                        count += 1;
                        if count >= MAX_LOOSE_EXPANSIONS {
                            break;
                        }
                    }
                }
                if char_len >= 5 {
                    let mut count = 0usize;
                    // For MemSegment (typically <= 2000 docs), scanning inverted keys
                    // with length diff <= 1 is instantaneous.
                    for term in self.inverted.keys() {
                        if term == tok {
                            continue;
                        }
                        let t_len = term.chars().count();
                        if t_len.abs_diff(char_len) <= 1 && is_edit_distance_le_1(term, tok) {
                            weights
                                .entry(term.clone())
                                .and_modify(|w| *w = w.max(LOOSE_TERM_WEIGHT))
                                .or_insert(LOOSE_TERM_WEIGHT);
                            count += 1;
                            if count >= MAX_LOOSE_EXPANSIONS {
                                break;
                            }
                        }
                    }
                }
            }
        }

        let mut out: Vec<(String, f32)> = weights.into_iter().collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    #[inline]
    fn norm_for(&self, doc_id: u32, fid: u8) -> u32 {
        let Some(pairs) = self.doc_norms.get(doc_id as usize) else {
            return 1;
        };
        match pairs.binary_search_by_key(&fid, |&(f, _)| f) {
            Ok(i) => decode_small_float(pairs[i].1).max(1),
            Err(_) => 1,
        }
    }

    /// Score this in-memory engine using globally aggregated terms and `avgdl`.
    pub fn search_with_global_terms(
        &self,
        global_terms: &[GlobalQueryTerm],
        global_avgdl: &HashMap<String, f32>,
        options: &FulltextSearchOptions,
    ) -> EngineResult<Vec<FulltextHit>> {
        let needed = options.offset.saturating_add(options.top_k);
        if needed == 0 || self.ids.is_empty() || global_terms.is_empty() {
            return Ok(Vec::new());
        }

        // Pre-filter live bitset using `#1135` MetaStore + lazy field indexes!
        let allowed_bits: Option<RowBitset> = match options.filter {
            Some(ref compiled) => {
                if compiled.is_match_none() {
                    return Ok(Vec::new());
                }
                if compiled.is_match_all() {
                    None
                } else {
                    let (mask, cnt) = filter::evaluate(compiled, &self.meta, self.ids.live_bits());
                    if cnt == 0 {
                        return Ok(Vec::new());
                    }
                    Some(mask)
                }
            }
            None => None,
        };

        let nf = self.field_names.len();
        let k1 = if options.k1.is_finite() && options.k1 >= 0.0 {
            options.k1
        } else {
            DEFAULT_K1
        };
        let b = if options.b.is_finite() && (0.0..=1.0).contains(&options.b) {
            options.b
        } else {
            DEFAULT_B
        };

        let mut field_boost = vec![1.0f32; nf];
        let mut field_avgdl = vec![1.0f32; nf];
        let n_live = self.ids.len().max(1) as f64;
        for fi in 0..nf {
            let fname = &self.field_names[fi];
            field_boost[fi] = options.boost.get(fname).copied().unwrap_or(1.0).max(0.0);
            let local_avg = (self.field_totals[fi] as f64 / n_live).max(1.0) as f32;
            field_avgdl[fi] = global_avgdl
                .get(fname)
                .copied()
                .unwrap_or(local_avg)
                .max(1.0);
        }

        let mut scores: HashMap<u32, f64> = HashMap::new();

        for gt in global_terms {
            if gt.weight <= 0.0 || gt.idf <= 0.0 {
                continue;
            }
            let Some(postings) = self.inverted.get(&gt.term) else {
                continue;
            };
            for (doc_id, fields) in postings {
                let doc = *doc_id;
                if !self.ids.is_live(doc) {
                    continue;
                }
                if let Some(ref mask) = allowed_bits
                    && !mask.contains(doc as usize)
                {
                    continue;
                }
                let mut tf_comb = 0.0f64;
                for &(fid, tf) in fields {
                    let fi = fid as usize;
                    if fi >= nf {
                        continue;
                    }
                    let w = field_boost[fi] as f64;
                    if w <= 0.0 {
                        continue;
                    }
                    let dl = self.norm_for(doc, fid) as f64;
                    let avgdl = field_avgdl[fi] as f64;
                    let denom = (1.0 - b as f64) + (b as f64) * (dl / avgdl);
                    tf_comb += w * (tf as f64) / denom;
                }
                if tf_comb > 0.0 {
                    let k1_f64 = k1 as f64;
                    let delta = (gt.weight as f64)
                        * (gt.idf as f64)
                        * ((tf_comb * (k1_f64 + 1.0)) / (tf_comb + k1_f64));
                    *scores.entry(doc).or_insert(0.0) += delta;
                }
            }
        }

        let mut hits: Vec<FulltextHit> = scores
            .into_iter()
            .filter_map(|(doc_id, score)| {
                let id = self.ids.id_of(doc_id as usize)?.to_string();
                let payload = if options.include_payload {
                    self.meta.get(doc_id as usize)
                } else {
                    None
                };
                Some(FulltextHit {
                    id,
                    score: score as f32,
                    payload,
                })
            })
            .collect();

        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
        if options.offset >= hits.len() {
            return Ok(Vec::new());
        }
        let end = options.offset.saturating_add(options.top_k).min(hits.len());
        Ok(hits.drain(options.offset..end).collect())
    }

    /// Standalone BM25F search over this in-memory engine.
    pub fn search(
        &self,
        query: &str,
        options: &FulltextSearchOptions,
    ) -> EngineResult<Vec<FulltextHit>> {
        let q_tokens = extract_query_tokens(query, options);
        if q_tokens.is_empty() || self.ids.is_empty() {
            return Ok(Vec::new());
        }
        let expanded = self.expand_query_terms(&q_tokens, options.loose);
        let total_docs = self.ids.len();

        let mut global_terms = Vec::with_capacity(expanded.len());
        for (term, weight) in expanded {
            let df = self.term_df(&term) as usize;
            if df > 0 {
                let idf = lucene_idf(total_docs, df);
                global_terms.push(GlobalQueryTerm { term, weight, idf });
            }
        }

        let mut global_avgdl = HashMap::with_capacity(self.field_names.len());
        let n_live = total_docs.max(1) as f64;
        for (i, name) in self.field_names.iter().enumerate() {
            global_avgdl.insert(
                name.clone(),
                (self.field_totals[i] as f64 / n_live).max(1.0) as f32,
            );
        }

        self.search_with_global_terms(&global_terms, &global_avgdl, options)
    }

    /// Serialize all live documents in this engine into a compact, dense `LFS1`
    /// immutable segment byte buffer!
    pub fn serialize(&self) -> EngineResult<Vec<u8>> {
        self.to_lfs_segment()
    }

    /// Flush all live documents in this engine into an immutable `LFS1` segment.
    pub fn to_lfs_segment(&self) -> EngineResult<Vec<u8>> {
        // Dense remapping from old row -> new doc_id (`0..live_count`).
        let slots = self.ids.slots();
        let mut remap: Vec<Option<u32>> = vec![None; slots];
        let mut live_rows: Vec<u32> = Vec::with_capacity(self.ids.len());
        for row in self.ids.live_bits().iter_ones() {
            let new_id = live_rows.len() as u32;
            remap[row as usize] = Some(new_id);
            live_rows.push(row);
        }
        let doc_count = live_rows.len();

        // Sort field names lexicographically for deterministic `LFS1` output.
        let mut sorted_fields: Vec<(String, u8)> = self
            .field_names
            .iter()
            .enumerate()
            .map(|(old_fi, name)| (name.clone(), old_fi as u8))
            .collect();
        sorted_fields.sort_by(|a, b| a.0.cmp(&b.0));

        let num_fields = sorted_fields.len();
        let mut old_to_new_fid = vec![0u8; num_fields];
        let mut new_field_names = Vec::with_capacity(num_fields);
        for (new_fi, (name, old_fi)) in sorted_fields.into_iter().enumerate() {
            old_to_new_fid[old_fi as usize] = new_fi as u8;
            new_field_names.push(name);
        }

        // Dense norms + field totals.
        let mut norms = vec![0u8; doc_count.saturating_mul(num_fields)];
        let mut field_totals = vec![0u64; num_fields];
        for (new_doc, &old_row) in live_rows.iter().enumerate() {
            let base = new_doc * num_fields;
            if let Some(pairs) = self.doc_norms.get(old_row as usize) {
                for &(old_fid, code) in pairs {
                    let new_fi = old_to_new_fid[old_fid as usize] as usize;
                    norms[base + new_fi] = code;
                    field_totals[new_fi] =
                        field_totals[new_fi].saturating_add(decode_small_float(code) as u64);
                }
            }
        }
        let seg_avgdl: Vec<f32> = field_totals
            .iter()
            .map(|&tot| {
                if doc_count == 0 {
                    1.0
                } else {
                    (tot as f64 / doc_count as f64).max(1.0) as f32
                }
            })
            .collect();

        // Build `LFS1` directly without re-tokenizing!
        // Collect docstore records (id + raw TLV).
        let mut has_any_payload = false;
        let mut docstore_ids: Vec<(&str, &[u8])> = Vec::with_capacity(doc_count);
        for &old_row in &live_rows {
            let id = self.ids.id_of(old_row as usize).unwrap_or("");
            let raw_meta = self.meta.raw_row(old_row as usize);
            if !raw_meta.is_empty() {
                has_any_payload = true;
            }
            docstore_ids.push((id, raw_meta));
        }

        // Emit postings + sections using exact LFS1 layout.
        use crate::engine::crc32::crc32;
        use crate::engine::fulltext::posting::{BloomFilter, write_varint_u32, write_varint_u64};
        use crate::engine::fulltext::segment::{LFS_MAGIC, LFS_VERSION, TERM_BLOCK_SIZE};
        use crate::engine::ids::hash_str;
        use crate::engine::lz4;

        let mut out = Vec::with_capacity(doc_count.saturating_mul(64) + 512);
        let flags: u16 = if has_any_payload { 1 } else { 0 };
        out.extend_from_slice(&LFS_MAGIC);
        out.extend_from_slice(&LFS_VERSION.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());

        // Section 1: Postings.
        let postings_offset = out.len() as u64;
        struct LocalTerm {
            term: String,
            df: u32,
            rel_off: u64,
            len: u32,
            max_impact: u8,
        }
        let mut term_entries: Vec<LocalTerm> = Vec::with_capacity(self.inverted.len());
        let mut tmp_postings: Vec<PostingEntry> = Vec::new();

        for (term, list) in &self.inverted {
            tmp_postings.clear();
            for (old_doc, fields) in list {
                let Some(new_doc) = remap.get(*old_doc as usize).copied().flatten() else {
                    continue;
                };
                let mut new_fields: Vec<(u8, u32)> = fields
                    .iter()
                    .map(|&(old_fid, tf)| (old_to_new_fid[old_fid as usize], tf))
                    .collect();
                new_fields.sort_unstable_by_key(|&(fid, _)| fid);
                let base = (new_doc as usize) * num_fields;
                let doc_norms = if num_fields > 0 {
                    &norms[base..base + num_fields]
                } else {
                    &[]
                };
                let impact = compute_unit_impact(&new_fields, doc_norms, &seg_avgdl);
                tmp_postings.push(PostingEntry {
                    doc_id: new_doc,
                    fields: new_fields,
                    impact,
                });
            }
            if tmp_postings.is_empty() {
                continue;
            }
            let rel_off = (out.len() as u64) - postings_offset;
            let start = out.len();
            let max_impact = encode_posting_list(&tmp_postings, &mut out)?;
            let len = u32::try_from(out.len() - start)
                .map_err(|_| EngineError::new("lfs1: posting exceeds 4 GiB"))?;
            term_entries.push(LocalTerm {
                term: term.clone(),
                df: tmp_postings.len() as u32,
                rel_off,
                len,
                max_impact,
            });
        }
        let postings_len = (out.len() as u64) - postings_offset;
        let term_count = term_entries.len() as u32;

        // Section 2: Front-Coded Term Dictionary blocks.
        let term_dict_offset = out.len() as u64;
        let mut sparse: Vec<(String, u64, u32)> =
            Vec::with_capacity(term_entries.len().div_ceil(TERM_BLOCK_SIZE));
        for chunk in term_entries.chunks(TERM_BLOCK_SIZE) {
            let block_rel = (out.len() as u64) - term_dict_offset;
            let start = out.len();
            out.push(chunk.len() as u8);
            let mut prev_bytes: &[u8] = &[];
            for te in chunk {
                let cur = te.term.as_bytes();
                let common = prev_bytes
                    .iter()
                    .zip(cur.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                let suffix = &cur[common..];
                write_varint_u32(common as u32, &mut out);
                write_varint_u32(suffix.len() as u32, &mut out);
                out.extend_from_slice(suffix);
                write_varint_u32(te.df, &mut out);
                write_varint_u64(te.rel_off, &mut out);
                write_varint_u32(te.len, &mut out);
                out.push(te.max_impact);
                prev_bytes = cur;
            }
            let blen = (out.len() - start) as u32;
            sparse.push((chunk[0].term.clone(), block_rel, blen));
        }
        let term_dict_len = (out.len() as u64) - term_dict_offset;

        // Section 3: Sparse Term Index.
        let term_index_offset = out.len() as u64;
        out.extend_from_slice(&(sparse.len() as u32).to_le_bytes());
        for (ft, rel, blen) in &sparse {
            write_varint_u32(ft.len() as u32, &mut out);
            out.extend_from_slice(ft.as_bytes());
            out.extend_from_slice(&rel.to_le_bytes());
            out.extend_from_slice(&blen.to_le_bytes());
        }
        let term_index_len = (out.len() as u64) - term_index_offset;

        // Section 4: Fields + Norms.
        let fields_offset = out.len() as u64;
        out.extend_from_slice(&(num_fields as u16).to_le_bytes());
        for (i, name) in new_field_names.iter().enumerate() {
            write_varint_u32(name.len() as u32, &mut out);
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&field_totals[i].to_le_bytes());
        }
        out.extend_from_slice(&norms);
        let fields_len = (out.len() as u64) - fields_offset;

        // Section 5: LZ4-blocked DocStore.
        let docstore_offset = out.len() as u64;
        let mut doc_spans: Vec<(u64, u32)> =
            Vec::with_capacity(docstore_ids.len().div_ceil(DOCSTORE_BLOCK_SIZE));
        for chunk in docstore_ids.chunks(DOCSTORE_BLOCK_SIZE) {
            let rel = (out.len() as u64) - docstore_offset;
            let start = out.len();
            let mut raw = Vec::with_capacity(chunk.len() * 32);
            write_varint_u32(chunk.len() as u32, &mut raw);
            for &(id, tlv) in chunk {
                write_varint_u32(id.len() as u32, &mut raw);
                raw.extend_from_slice(id.as_bytes());
                write_varint_u32(tlv.len() as u32, &mut raw);
                raw.extend_from_slice(tlv);
            }
            let comp = lz4::compress(&raw);
            out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            out.extend_from_slice(&comp);
            doc_spans.push((rel, (out.len() - start) as u32));
        }
        let docstore_len = (out.len() as u64) - docstore_offset;

        // Section 6: DocStore Index.
        let docstore_index_offset = out.len() as u64;
        out.extend_from_slice(&(doc_spans.len() as u32).to_le_bytes());
        for &(rel, blen) in &doc_spans {
            out.extend_from_slice(&rel.to_le_bytes());
            out.extend_from_slice(&blen.to_le_bytes());
        }
        let docstore_index_len = (out.len() as u64) - docstore_index_offset;

        // Section 7: Reverse ID Table.
        let id_table_offset = out.len() as u64;
        let mut hashes: Vec<(u64, u32)> = docstore_ids
            .iter()
            .enumerate()
            .map(|(doc_id, &(id, _))| (hash_str(id), doc_id as u32))
            .collect();
        hashes.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        out.reserve(hashes.len() * 12);
        for &(h, doc_id) in &hashes {
            out.extend_from_slice(&h.to_le_bytes());
            out.extend_from_slice(&doc_id.to_le_bytes());
        }
        let id_table_len = (out.len() as u64) - id_table_offset;

        // Section 8: Bloom Filter.
        let bloom_offset = out.len() as u64;
        let mut bloom = BloomFilter::with_capacity(doc_count);
        for &(id, _) in &docstore_ids {
            bloom.insert(id);
        }
        bloom.encode(&mut out);
        let bloom_len = (out.len() as u64) - bloom_offset;

        // Footer (160 bytes).
        let content_crc = crc32(&out);
        let fstart = out.len();
        out.extend_from_slice(&LFS_MAGIC);
        out.extend_from_slice(&LFS_VERSION.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&(doc_count as u32).to_le_bytes());
        out.extend_from_slice(&term_count.to_le_bytes());
        out.extend_from_slice(&(num_fields as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        for (off, len) in [
            (postings_offset, postings_len),
            (term_dict_offset, term_dict_len),
            (term_index_offset, term_index_len),
            (fields_offset, fields_len),
            (docstore_offset, docstore_len),
            (docstore_index_offset, docstore_index_len),
            (id_table_offset, id_table_len),
            (bloom_offset, bloom_len),
        ] {
            out.extend_from_slice(&off.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        let fcrc = crc32(&out[fstart..fstart + 152]);
        out.extend_from_slice(&fcrc.to_le_bytes());
        out.extend_from_slice(&content_crc.to_le_bytes());

        Ok(out)
    }

    /// Deserialize a [`FulltextEngine`] from an `LFS1` snapshot (verifying
    /// content CRC-32 and hydrating docs, norms, postings, and payloads).
    pub fn load(bytes: &[u8], tokenizer: TokenizerOptions) -> EngineResult<Self> {
        let reader = SegmentReader::open(SliceBlockSource(bytes), bytes.len() as u64)?;
        reader.verify_content_crc()?;

        let mut engine = Self::new(tokenizer);
        for name in reader.field_names() {
            let _ = engine.get_or_insert_field(name)?;
        }

        let dc = reader.doc_count();
        let nf = reader.num_fields();
        for doc_id in 0..dc {
            let Some((id, payload)) = reader.get_doc(doc_id)? else {
                return Err(EngineError::corrupt("lfs1: missing doc in docstore"));
            };
            let _ = engine.ids.insert_str(&id)?;
            engine.meta.push(payload.as_ref());

            let mut pairs = Vec::with_capacity(nf);
            for fi in 0..nf {
                let code = reader.norm_code(doc_id, fi as u8);
                if code != 0 {
                    pairs.push((fi as u8, code));
                    engine.field_totals[fi] =
                        engine.field_totals[fi].saturating_add(decode_small_float(code) as u64);
                }
            }
            engine.doc_norms.push(pairs);
        }

        // Hydrate all terms & postings via prefix scan over all blocks.
        // We scan every term block sequentially via `prefix_terms`? Even better:
        // expose a tiny internal helper or iterate terms cleanly.
        let all_terms = reader.all_terms()?;
        for entry in all_terms {
            let mut cursor = reader.open_posting_cursor(&entry)?;
            let mut list = Vec::with_capacity(entry.df as usize);
            while cursor.doc() != NO_MORE_DOCS {
                let doc = cursor.doc();
                let tfs = cursor.current_tfs()?.to_vec();
                list.push((doc, tfs));
                cursor.next_doc();
            }
            engine.inverted.insert(entry.term, list);
        }

        Ok(engine)
    }
}

// Helper on SegmentReader used by `FulltextEngine::load`.
impl<S: BlockSource> SegmentReader<S> {
    pub(crate) fn all_terms(
        &self,
    ) -> EngineResult<Vec<crate::engine::fulltext::segment::TermEntry>> {
        let mut all = Vec::with_capacity(self.term_count() as usize);
        let nblocks = self.num_term_blocks();
        for b in 0..nblocks {
            all.extend(self.read_term_block_uncached(b)?);
        }
        Ok(all)
    }
}

// ---------------------------------------------------------------------------
// PagedFulltextIndex (Multi-Segment Coordinator for Native Rust)
// ---------------------------------------------------------------------------

/// Multi-segment fulltext coordinator combining a mutable [`FulltextEngine`]
/// (`MemSegment`) with `N` immutable paged [`SegmentReader`]s and per-segment
/// live bitsets (`RowBitset`). Computes global cross-segment `df` & `avgdl`
/// for exact BM25F scoring across all segments.
pub struct PagedFulltextIndex<S: BlockSource> {
    mem: FulltextEngine,
    segments: Vec<(SegmentReader<S>, RowBitset)>,
}

impl<S: BlockSource> PagedFulltextIndex<S> {
    pub fn new(tokenizer: TokenizerOptions) -> Self {
        Self {
            mem: FulltextEngine::new(tokenizer),
            segments: Vec::new(),
        }
    }

    pub fn add_segment(&mut self, reader: SegmentReader<S>, live_bits: Option<RowBitset>) {
        let dc = reader.doc_count() as usize;
        let bits = live_bits.unwrap_or_else(|| RowBitset::full(dc));
        self.segments.push((reader, bits));
    }

    pub fn mem_mut(&mut self) -> &mut FulltextEngine {
        &mut self.mem
    }

    pub fn segments(&self) -> &[(SegmentReader<S>, RowBitset)] {
        &self.segments
    }

    /// Total live documents across `MemSegment` and all immutable segments.
    pub fn live_count(&self) -> usize {
        let seg_live: usize = self.segments.iter().map(|(_, bs)| bs.count_ones()).sum();
        self.mem.len() + seg_live
    }

    /// Upsert documents into `MemSegment`, tombstoning any overwritten IDs in
    /// immutable segments via Bloom-accelerated `find_doc_id`.
    pub fn upsert(&mut self, docs: &[FulltextDoc]) -> EngineResult<()> {
        for doc in docs {
            for (reader, live) in &mut self.segments {
                if let Some(doc_id) = reader.find_doc_id(&doc.id)? {
                    live.clear(doc_id as usize);
                }
            }
        }
        self.mem.upsert(docs)
    }

    /// Remove IDs across `MemSegment` and all immutable segments.
    pub fn remove(&mut self, ids: &[String]) -> EngineResult<usize> {
        let mut removed = self.mem.remove(ids);
        for id in ids {
            for (reader, live) in &mut self.segments {
                if let Some(doc_id) = reader.find_doc_id(id)?
                    && live.contains(doc_id as usize)
                {
                    live.clear(doc_id as usize);
                    removed += 1;
                }
            }
        }
        Ok(removed)
    }

    /// Execute cross-segment BM25F search with global `df` & `avgdl`.
    pub fn search(
        &self,
        query: &str,
        options: &FulltextSearchOptions,
    ) -> EngineResult<Vec<FulltextHit>> {
        let q_tokens = extract_query_tokens(query, options);
        let total_docs = self.live_count();
        if q_tokens.is_empty() || total_docs == 0 || options.top_k == 0 {
            return Ok(Vec::new());
        }

        // 1. Union loose expansions across MemSegment + all immutable segments.
        let mut expanded_map: HashMap<String, f32> = HashMap::new();
        for (term, w) in self.mem.expand_query_terms(&q_tokens, options.loose) {
            expanded_map
                .entry(term)
                .and_modify(|cur| *cur = cur.max(w))
                .or_insert(w);
        }
        for (reader, _) in &self.segments {
            for (term, w) in expand_segment_query_terms(reader, &q_tokens, options.loose)? {
                expanded_map
                    .entry(term)
                    .and_modify(|cur| *cur = cur.max(w))
                    .or_insert(w);
            }
        }

        // 2. Global field totals & global avgdl.
        let mut field_totals: HashMap<String, u64> = self.mem.field_totals_map();
        for (reader, _) in &self.segments {
            for (i, name) in reader.field_names().iter().enumerate() {
                *field_totals.entry(name.clone()).or_insert(0) += reader.field_totals()[i];
            }
        }
        let denom = total_docs.max(1) as f64;
        let global_avgdl: HashMap<String, f32> = field_totals
            .into_iter()
            .map(|(k, v)| (k, (v as f64 / denom).max(1.0) as f32))
            .collect();

        // 3. Global DF & IDF per term.
        let mut global_terms = Vec::with_capacity(expanded_map.len());
        for (term, weight) in expanded_map {
            let mut df = self.mem.term_df(&term) as usize;
            for (reader, _) in &self.segments {
                if let Some(entry) = reader.lookup_term(&term)? {
                    df += entry.df as usize;
                }
            }
            if df > 0 {
                let idf = lucene_idf(total_docs, df);
                global_terms.push(GlobalQueryTerm { term, weight, idf });
            }
        }
        if global_terms.is_empty() {
            return Ok(Vec::new());
        }

        // 4. Score MemSegment + each immutable segment with offset=0, top_k=needed.
        let needed = options.offset.saturating_add(options.top_k);
        let mut seg_opts = options.clone();
        seg_opts.offset = 0;
        seg_opts.top_k = needed;

        let mut merged: Vec<FulltextHit> = Vec::new();
        merged.extend(self.mem.search_with_global_terms(
            &global_terms,
            &global_avgdl,
            &seg_opts,
        )?);
        for (reader, live) in &self.segments {
            if live.count_ones() == 0 {
                continue;
            }
            merged.extend(search_segment_with_global_terms(
                reader,
                &global_terms,
                &global_avgdl,
                &seg_opts,
                Some(live),
            )?);
        }

        merged.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
        if options.offset >= merged.len() {
            return Ok(Vec::new());
        }
        let end = options
            .offset
            .saturating_add(options.top_k)
            .min(merged.len());
        Ok(merged.drain(options.offset..end).collect())
    }
}
