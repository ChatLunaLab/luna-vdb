//! Immutable `LFS1` paged fulltext segment format, `BlockSource` abstraction,
//! bounded LRU block cache, Front-Coded term dictionary, LZ4-blocked DocStore,
//! and streaming K-way segment merger.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};
use std::sync::Mutex;

use crate::engine::bitset::RowBitset;
use crate::engine::crc32::crc32;
use crate::engine::filter::{self, CompiledFilter};
use crate::engine::fulltext::posting::{
    BloomFilter, PostingCursor, PostingEntry, decode_small_float, encode_posting_list,
    encode_small_float, read_varint_u32, read_varint_u64, write_varint_u32, write_varint_u64,
};
use crate::engine::fulltext::tokenizer::{TokenizerOptions, is_edit_distance_le_1, tokenize};
use crate::engine::ids::hash_str;
use crate::engine::lz4;
use crate::engine::meta::MetaValue;
use crate::engine::types::{EngineError, EngineResult};

pub const LFS_MAGIC: [u8; 4] = *b"LFS1";
pub const LFS_VERSION: u16 = 1;
pub const FOOTER_LEN: usize = 160;
pub const HEADER_LEN: usize = 8;

/// Terms per Front-Coded dictionary block.
pub const TERM_BLOCK_SIZE: usize = 64;

/// Documents per LZ4-compressed DocStore block.
pub const DOCSTORE_BLOCK_SIZE: usize = 64;

/// Default bounded block cache budget per open `SegmentReader` (2 MiB).
pub const DEFAULT_CACHE_BYTES: usize = 2 * 1024 * 1024;

const FLAG_HAS_PAYLOADS: u16 = 1 << 0;

/// Default BM25F length normalization `b` used when precomputing per-block
/// impact bounds (matches standard BM25F `b = 0.75`).
pub const IMPACT_REF_B: f32 = 0.75;

// ---------------------------------------------------------------------------
// Document input type
// ---------------------------------------------------------------------------

/// Input document for indexing into `FulltextEngine` or `build_segment`.
#[derive(Debug, Clone, Default)]
pub struct FulltextDoc {
    pub id: String,
    /// Raw field texts `(field_name, text)`. Ignored when `tokens` is `Some`.
    pub fields: Vec<(String, String)>,
    /// Optional pre-tokenized fields `(field_name, tokens)`. When `Some`,
    /// skips built-in tokenization so callers (e.g. `@chatluna/search-text`)
    /// can pass `Intl.Segmenter` output directly.
    pub tokens: Option<Vec<(String, Vec<String>)>>,
    /// Optional JSON-compatible structured metadata payload (`#1135` filters).
    pub payload: Option<MetaValue>,
}

// ---------------------------------------------------------------------------
// BlockSource abstraction
// ---------------------------------------------------------------------------

/// Random-access byte source for paged segment reads.
///
/// Native / browser callers use [`SliceBlockSource`] or [`OwnedBlockSource`];
/// Node Worker uses a thin callback wrapper around `fs.readSync(fd, ...)`.
pub trait BlockSource {
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> EngineResult<()>;
}

/// Borrowed in-memory slice [`BlockSource`].
#[derive(Debug, Clone, Copy)]
pub struct SliceBlockSource<'a>(pub &'a [u8]);

impl BlockSource for SliceBlockSource<'_> {
    #[inline]
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> EngineResult<()> {
        let start = usize::try_from(offset)
            .map_err(|_| EngineError::corrupt("lfs1: read offset overflow"))?;
        let end = start
            .checked_add(dst.len())
            .ok_or_else(|| EngineError::corrupt("lfs1: read end overflow"))?;
        let slice = self
            .0
            .get(start..end)
            .ok_or_else(|| EngineError::corrupt("lfs1: read out of bounds"))?;
        dst.copy_from_slice(slice);
        Ok(())
    }
}

/// Owned in-memory byte buffer [`BlockSource`].
#[derive(Debug, Clone)]
pub struct OwnedBlockSource(pub Vec<u8>);

impl BlockSource for OwnedBlockSource {
    #[inline]
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> EngineResult<()> {
        SliceBlockSource(&self.0).read_exact_at(offset, dst)
    }
}

// ---------------------------------------------------------------------------
// Footer & Section layout
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default)]
struct SectionSpan {
    offset: u64,
    len: u64,
}

impl SectionSpan {
    fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.offset.to_le_bytes());
        out.extend_from_slice(&self.len.to_le_bytes());
    }

    fn read(src: &[u8]) -> Self {
        let offset = u64::from_le_bytes([
            src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7],
        ]);
        let len = u64::from_le_bytes([
            src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
        ]);
        Self { offset, len }
    }

    fn validate(&self, body_end: u64, name: &str) -> EngineResult<()> {
        let end = self
            .offset
            .checked_add(self.len)
            .ok_or_else(|| EngineError::corrupt(format!("lfs1: {name} span overflow")))?;
        if end > body_end {
            return Err(EngineError::corrupt(format!(
                "lfs1: {name} span out of bounds ({end} > {body_end})"
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct Footer {
    flags: u16,
    doc_count: u32,
    term_count: u32,
    num_fields: u16,
    postings: SectionSpan,
    term_dict: SectionSpan,
    term_index: SectionSpan,
    fields: SectionSpan,
    docstore: SectionSpan,
    docstore_index: SectionSpan,
    id_table: SectionSpan,
    bloom: SectionSpan,
    content_crc32: u32,
}

impl Footer {
    fn encode(&self, out: &mut Vec<u8>) {
        let start = out.len();
        out.extend_from_slice(&LFS_MAGIC);
        out.extend_from_slice(&LFS_VERSION.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&self.doc_count.to_le_bytes());
        out.extend_from_slice(&self.term_count.to_le_bytes());
        out.extend_from_slice(&self.num_fields.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // reserved

        self.postings.write(out);
        self.term_dict.write(out);
        self.term_index.write(out);
        self.fields.write(out);
        self.docstore.write(out);
        self.docstore_index.write(out);
        self.id_table.write(out);
        self.bloom.write(out);

        out.extend_from_slice(&0u32.to_le_bytes()); // reserved padding -> 152 bytes
        let fcrc = crc32(&out[start..start + 152]);
        out.extend_from_slice(&fcrc.to_le_bytes());
        out.extend_from_slice(&self.content_crc32.to_le_bytes());
    }

    fn decode(buf: &[u8; FOOTER_LEN], file_len: u64) -> EngineResult<Self> {
        if buf[0..4] != LFS_MAGIC {
            return Err(EngineError::corrupt("lfs1: invalid footer magic"));
        }
        let version = u16::from_le_bytes([buf[4], buf[5]]);
        if version != LFS_VERSION {
            return Err(EngineError::corrupt(format!(
                "lfs1: unsupported version {version}"
            )));
        }
        let stored_fcrc = u32::from_le_bytes([buf[152], buf[153], buf[154], buf[155]]);
        let actual_fcrc = crc32(&buf[0..152]);
        if stored_fcrc != actual_fcrc {
            return Err(EngineError::corrupt("lfs1: footer CRC-32 mismatch"));
        }

        let body_end = file_len
            .checked_sub(FOOTER_LEN as u64)
            .ok_or_else(|| EngineError::corrupt("lfs1: file shorter than footer"))?;

        let footer = Self {
            flags: u16::from_le_bytes([buf[6], buf[7]]),
            doc_count: u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
            term_count: u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
            num_fields: u16::from_le_bytes([buf[16], buf[17]]),
            postings: SectionSpan::read(&buf[20..36]),
            term_dict: SectionSpan::read(&buf[36..52]),
            term_index: SectionSpan::read(&buf[52..68]),
            fields: SectionSpan::read(&buf[68..84]),
            docstore: SectionSpan::read(&buf[84..100]),
            docstore_index: SectionSpan::read(&buf[100..116]),
            id_table: SectionSpan::read(&buf[116..132]),
            bloom: SectionSpan::read(&buf[132..148]),
            content_crc32: u32::from_le_bytes([buf[156], buf[157], buf[158], buf[159]]),
        };

        footer.postings.validate(body_end, "postings")?;
        footer.term_dict.validate(body_end, "term_dict")?;
        footer.term_index.validate(body_end, "term_index")?;
        footer.fields.validate(body_end, "fields")?;
        footer.docstore.validate(body_end, "docstore")?;
        footer.docstore_index.validate(body_end, "docstore_index")?;
        footer.id_table.validate(body_end, "id_table")?;
        footer.bloom.validate(body_end, "bloom")?;

        Ok(footer)
    }
}

// ---------------------------------------------------------------------------
// Term Dictionary & DocStore data structures
// ---------------------------------------------------------------------------

/// One decoded term entry from a Front-Coded term dictionary block.
#[derive(Debug, Clone)]
pub struct TermEntry {
    pub term: String,
    pub df: u32,
    pub posting_rel_offset: u64,
    pub posting_len: u32,
    pub term_max_impact: u8,
}

#[derive(Debug, Clone)]
struct SparseTermIndexEntry {
    first_term: String,
    block_rel_offset: u64,
    block_len: u32,
}

#[derive(Debug, Clone)]
struct DocStoreRecord {
    id: String,
    meta_tlv: Vec<u8>,
}

// ---------------------------------------------------------------------------
// Simple byte-budgeted LRU block cache
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct BlockCache {
    max_bytes: usize,
    used_bytes: usize,
    term_blocks: HashMap<usize, Vec<TermEntry>>,
    term_order: VecDeque<usize>,
    doc_blocks: HashMap<usize, Vec<DocStoreRecord>>,
    doc_order: VecDeque<usize>,
}

impl BlockCache {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            term_blocks: HashMap::new(),
            term_order: VecDeque::new(),
            doc_blocks: HashMap::new(),
            doc_order: VecDeque::new(),
        }
    }

    fn estimate_term_block(entries: &[TermEntry]) -> usize {
        entries
            .iter()
            .map(|e| e.term.len() + std::mem::size_of::<TermEntry>())
            .sum::<usize>()
            .max(64)
    }

    fn estimate_doc_block(records: &[DocStoreRecord]) -> usize {
        records
            .iter()
            .map(|r| r.id.len() + r.meta_tlv.len() + std::mem::size_of::<DocStoreRecord>())
            .sum::<usize>()
            .max(64)
    }

    fn evict_if_needed(&mut self) {
        while self.used_bytes > self.max_bytes {
            // Alternate evicting oldest doc block or term block.
            if let Some(key) = self.doc_order.pop_front()
                && let Some(removed) = self.doc_blocks.remove(&key)
            {
                self.used_bytes = self
                    .used_bytes
                    .saturating_sub(Self::estimate_doc_block(&removed));
                continue;
            }
            if let Some(key) = self.term_order.pop_front()
                && let Some(removed) = self.term_blocks.remove(&key)
            {
                self.used_bytes = self
                    .used_bytes
                    .saturating_sub(Self::estimate_term_block(&removed));
                continue;
            }
            break;
        }
    }

    fn insert_term_block(&mut self, block_idx: usize, entries: Vec<TermEntry>) {
        if self.max_bytes == 0 {
            return;
        }
        let est = Self::estimate_term_block(&entries);
        if let Some(prev) = self.term_blocks.insert(block_idx, entries) {
            self.used_bytes = self
                .used_bytes
                .saturating_sub(Self::estimate_term_block(&prev));
        } else {
            self.term_order.push_back(block_idx);
        }
        self.used_bytes = self.used_bytes.saturating_add(est);
        self.evict_if_needed();
    }

    fn insert_doc_block(&mut self, block_idx: usize, records: Vec<DocStoreRecord>) {
        if self.max_bytes == 0 {
            return;
        }
        let est = Self::estimate_doc_block(&records);
        if let Some(prev) = self.doc_blocks.insert(block_idx, records) {
            self.used_bytes = self
                .used_bytes
                .saturating_sub(Self::estimate_doc_block(&prev));
        } else {
            self.doc_order.push_back(block_idx);
        }
        self.used_bytes = self.used_bytes.saturating_add(est);
        self.evict_if_needed();
    }
}

// ---------------------------------------------------------------------------
// Front-Coded Term Dictionary encoding/decoding
// ---------------------------------------------------------------------------

fn encode_term_block(entries: &[TermEntry], out: &mut Vec<u8>) {
    out.push(entries.len() as u8);
    let mut prev_bytes: &[u8] = &[];
    for entry in entries {
        let cur = entry.term.as_bytes();
        let common = prev_bytes
            .iter()
            .zip(cur.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let suffix = &cur[common..];
        write_varint_u32(common as u32, out);
        write_varint_u32(suffix.len() as u32, out);
        out.extend_from_slice(suffix);
        write_varint_u32(entry.df, out);
        write_varint_u64(entry.posting_rel_offset, out);
        write_varint_u32(entry.posting_len, out);
        out.push(entry.term_max_impact);
        prev_bytes = cur;
    }
}

fn decode_term_block(buf: &[u8]) -> EngineResult<Vec<TermEntry>> {
    let &count_byte = buf
        .first()
        .ok_or_else(|| EngineError::corrupt("term block: empty"))?;
    let count = count_byte as usize;
    let mut cursor = 1usize;
    let mut entries = Vec::with_capacity(count);
    let mut prev = Vec::<u8>::with_capacity(32);

    for _ in 0..count {
        let shared = read_varint_u32(buf, &mut cursor)
            .ok_or_else(|| EngineError::corrupt("term block: truncated shared_prefix_len"))?
            as usize;
        let suffix_len = read_varint_u32(buf, &mut cursor)
            .ok_or_else(|| EngineError::corrupt("term block: truncated suffix_len"))?
            as usize;
        if shared > prev.len() {
            return Err(EngineError::corrupt(
                "term block: shared_prefix_len exceeds previous term",
            ));
        }
        let end = cursor
            .checked_add(suffix_len)
            .ok_or_else(|| EngineError::corrupt("term block: suffix overflow"))?;
        let suffix = buf
            .get(cursor..end)
            .ok_or_else(|| EngineError::corrupt("term block: truncated suffix"))?;
        cursor = end;

        prev.truncate(shared);
        prev.extend_from_slice(suffix);
        let term = std::str::from_utf8(&prev)
            .map_err(|_| EngineError::corrupt("term block: invalid UTF-8 term"))?
            .to_string();

        let df = read_varint_u32(buf, &mut cursor)
            .ok_or_else(|| EngineError::corrupt("term block: truncated df"))?;
        let posting_rel_offset = read_varint_u64(buf, &mut cursor)
            .ok_or_else(|| EngineError::corrupt("term block: truncated posting_offset"))?;
        let posting_len = read_varint_u32(buf, &mut cursor)
            .ok_or_else(|| EngineError::corrupt("term block: truncated posting_len"))?;
        let &term_max_impact = buf
            .get(cursor)
            .ok_or_else(|| EngineError::corrupt("term block: truncated max_impact"))?;
        cursor += 1;

        entries.push(TermEntry {
            term,
            df,
            posting_rel_offset,
            posting_len,
            term_max_impact,
        });
    }

    Ok(entries)
}

// ---------------------------------------------------------------------------
// DocStore block encoding/decoding (LZ4 compressed, 64 docs per block)
// ---------------------------------------------------------------------------

fn encode_docstore_block(records: &[DocStoreRecord], out: &mut Vec<u8>) {
    let mut raw = Vec::with_capacity(records.len() * 32);
    write_varint_u32(records.len() as u32, &mut raw);
    for rec in records {
        write_varint_u32(rec.id.len() as u32, &mut raw);
        raw.extend_from_slice(rec.id.as_bytes());
        write_varint_u32(rec.meta_tlv.len() as u32, &mut raw);
        raw.extend_from_slice(&rec.meta_tlv);
    }
    let compressed = lz4::compress(&raw);
    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
    out.extend_from_slice(&compressed);
}

fn decode_docstore_block(buf: &[u8]) -> EngineResult<Vec<DocStoreRecord>> {
    if buf.len() < 8 {
        return Err(EngineError::corrupt("docstore block: truncated header"));
    }
    let raw_len = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    let comp_len = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]) as usize;
    let comp = buf
        .get(8..8 + comp_len)
        .ok_or_else(|| EngineError::corrupt("docstore block: truncated payload"))?;
    let raw = lz4::decompress(comp, raw_len)?;

    let mut cursor = 0usize;
    let count = read_varint_u32(&raw, &mut cursor)
        .ok_or_else(|| EngineError::corrupt("docstore block: truncated count"))?
        as usize;
    let mut out = Vec::with_capacity(count.min(DOCSTORE_BLOCK_SIZE));

    for _ in 0..count {
        let id_len = read_varint_u32(&raw, &mut cursor)
            .ok_or_else(|| EngineError::corrupt("docstore block: truncated id_len"))?
            as usize;
        let id_end = cursor
            .checked_add(id_len)
            .ok_or_else(|| EngineError::corrupt("docstore block: id overflow"))?;
        let id_slice = raw
            .get(cursor..id_end)
            .ok_or_else(|| EngineError::corrupt("docstore block: truncated id"))?;
        cursor = id_end;
        let id = std::str::from_utf8(id_slice)
            .map_err(|_| EngineError::corrupt("docstore block: invalid UTF-8 id"))?
            .to_string();

        let meta_len = read_varint_u32(&raw, &mut cursor)
            .ok_or_else(|| EngineError::corrupt("docstore block: truncated meta_len"))?
            as usize;
        let meta_end = cursor
            .checked_add(meta_len)
            .ok_or_else(|| EngineError::corrupt("docstore block: meta overflow"))?;
        let meta_tlv = raw
            .get(cursor..meta_end)
            .ok_or_else(|| EngineError::corrupt("docstore block: truncated meta"))?
            .to_vec();
        cursor = meta_end;

        out.push(DocStoreRecord { id, meta_tlv });
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// Impact calculation helper
// ---------------------------------------------------------------------------

/// Compute a single doc's unit-weight (`w = 1.0`) normalized TF impact across
/// its matched fields, using quantized SmallFloat norms and segment `avgdl`.
#[inline]
pub(crate) fn compute_unit_impact(
    fields: &[(u8, u32)],
    doc_norms: &[u8],
    seg_avgdl: &[f32],
) -> f32 {
    let mut sum = 0.0f32;
    for &(fid, tf) in fields {
        let fi = fid as usize;
        let dl = decode_small_float(doc_norms.get(fi).copied().unwrap_or(1)).max(1) as f32;
        let avgdl = seg_avgdl.get(fi).copied().unwrap_or(1.0).max(1.0);
        let denom = (1.0 - IMPACT_REF_B) + IMPACT_REF_B * (dl / avgdl);
        sum += (tf as f32) / denom;
    }
    sum
}

// ---------------------------------------------------------------------------
// Segment Builder (`build_segment`)
// ---------------------------------------------------------------------------

/// Build an immutable `LFS1` segment byte buffer from a batch of documents.
///
/// Duplicate `id`s in `docs` follow last-write-wins semantics so every `id`
/// appears at most once in the resulting segment.
pub fn build_segment(
    docs: &[FulltextDoc],
    tokenizer_opts: TokenizerOptions,
) -> EngineResult<Vec<u8>> {
    // Deduplicate input docs by `id` (last-write-wins).
    let mut last_idx_by_id: HashMap<&str, usize> = HashMap::with_capacity(docs.len());
    for (idx, doc) in docs.iter().enumerate() {
        last_idx_by_id.insert(doc.id.as_str(), idx);
    }
    let live_indices: Vec<usize> = (0..docs.len())
        .filter(|&i| last_idx_by_id.get(docs[i].id.as_str()).copied() == Some(i))
        .collect();

    let doc_count = live_indices.len();

    // 1. Discover field names deterministically (sorted lexicographically).
    let mut field_name_map: BTreeMap<&str, u8> = BTreeMap::new();
    for &idx in &live_indices {
        let doc = &docs[idx];
        if let Some(ref tok_fields) = doc.tokens {
            for (fname, _) in tok_fields {
                field_name_map.entry(fname.as_str()).or_insert(0);
            }
        } else {
            for (fname, _) in &doc.fields {
                field_name_map.entry(fname.as_str()).or_insert(0);
            }
        }
    }
    if field_name_map.len() > 255 {
        return Err(EngineError::new(
            "fulltext segment supports at most 255 distinct fields",
        ));
    }
    let mut field_names: Vec<String> = Vec::with_capacity(field_name_map.len());
    for (name, id_slot) in field_name_map.iter_mut() {
        *id_slot = field_names.len() as u8;
        field_names.push((*name).to_string());
    }
    let num_fields = field_names.len();

    // 2. Tokenize all live docs, collect norms, field totals, and per-term raw postings.
    let mut norms = vec![0u8; doc_count.saturating_mul(num_fields)];
    let mut field_totals = vec![0u64; num_fields];
    type RawPostingList = Vec<(u32, Vec<(u8, u32)>)>;
    let mut inverted: BTreeMap<String, RawPostingList> = BTreeMap::new();
    let mut docstore_records: Vec<DocStoreRecord> = Vec::with_capacity(doc_count);
    let mut has_any_payload = false;

    // Temporary per-doc term -> field_id -> tf map.
    let mut doc_terms: HashMap<String, Vec<(u8, u32)>> = HashMap::new();

    for (new_doc_id, &orig_idx) in live_indices.iter().enumerate() {
        let doc = &docs[orig_idx];
        let doc_id_u32 = new_doc_id as u32;
        doc_terms.clear();

        let mut per_field_len = vec![0u32; num_fields];

        if let Some(ref tok_fields) = doc.tokens {
            for (fname, toks) in tok_fields {
                let Some(&fid) = field_name_map.get(fname.as_str()) else {
                    continue;
                };
                for tok in toks {
                    if tok.is_empty() {
                        continue;
                    }
                    per_field_len[fid as usize] = per_field_len[fid as usize].saturating_add(1);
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
                let Some(&fid) = field_name_map.get(fname.as_str()) else {
                    continue;
                };
                let toks = tokenize(text, tokenizer_opts);
                for tok in toks {
                    if tok.is_empty() {
                        continue;
                    }
                    per_field_len[fid as usize] = per_field_len[fid as usize].saturating_add(1);
                    let entry = doc_terms.entry(tok).or_default();
                    if let Some(slot) = entry.iter_mut().find(|(f, _)| *f == fid) {
                        slot.1 = slot.1.saturating_add(1);
                    } else {
                        entry.push((fid, 1));
                    }
                }
            }
        }

        let norm_base = new_doc_id * num_fields;
        for (fi, &flen) in per_field_len.iter().enumerate() {
            field_totals[fi] = field_totals[fi].saturating_add(flen as u64);
            norms[norm_base + fi] = encode_small_float(flen);
        }

        for (term, mut field_tfs) in doc_terms.drain() {
            field_tfs.sort_unstable_by_key(|&(fid, _)| fid);
            inverted
                .entry(term)
                .or_default()
                .push((doc_id_u32, field_tfs));
        }

        let mut meta_tlv = Vec::new();
        if let Some(ref payload) = doc.payload {
            payload.validate()?;
            payload.encode_tlv(&mut meta_tlv);
            if !meta_tlv.is_empty() {
                has_any_payload = true;
            }
        }
        docstore_records.push(DocStoreRecord {
            id: doc.id.clone(),
            meta_tlv,
        });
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

    // 3. Emit LFS1 binary sections.
    write_lfs1_sections(
        doc_count,
        &field_names,
        &field_totals,
        &norms,
        &seg_avgdl,
        has_any_payload,
        &docstore_records,
        inverted.into_iter().map(|(term, list)| {
            let entries: Vec<PostingEntry> = list
                .into_iter()
                .map(|(doc_id, fields)| {
                    let base = (doc_id as usize) * num_fields;
                    let doc_norms = if num_fields > 0 {
                        &norms[base..base + num_fields]
                    } else {
                        &[]
                    };
                    let impact = compute_unit_impact(&fields, doc_norms, &seg_avgdl);
                    PostingEntry {
                        doc_id,
                        fields,
                        impact,
                    }
                })
                .collect();
            (term, entries)
        }),
    )
}

#[allow(clippy::too_many_arguments)]
fn write_lfs1_sections<I>(
    doc_count: usize,
    field_names: &[String],
    field_totals: &[u64],
    norms: &[u8],
    _seg_avgdl: &[f32],
    has_any_payload: bool,
    docstore_records: &[DocStoreRecord],
    sorted_terms: I,
) -> EngineResult<Vec<u8>>
where
    I: Iterator<Item = (String, Vec<PostingEntry>)>,
{
    let num_fields = field_names.len();
    let mut out = Vec::with_capacity(doc_count.saturating_mul(64) + 512);

    // Header (8 bytes).
    out.extend_from_slice(&LFS_MAGIC);
    out.extend_from_slice(&LFS_VERSION.to_le_bytes());
    let flags = if has_any_payload {
        FLAG_HAS_PAYLOADS
    } else {
        0
    };
    out.extend_from_slice(&flags.to_le_bytes());

    // Section 1: Postings blob + collect TermEntry list for Front-Coded dictionary.
    let postings_offset = out.len() as u64;
    let mut term_entries: Vec<TermEntry> = Vec::new();
    for (term, postings) in sorted_terms {
        if postings.is_empty() {
            continue;
        }
        let rel_offset = (out.len() as u64) - postings_offset;
        let start = out.len();
        let term_max_impact = encode_posting_list(&postings, &mut out)?;
        let posting_len = u32::try_from(out.len() - start)
            .map_err(|_| EngineError::new("lfs1: single posting list exceeds 4 GiB"))?;
        term_entries.push(TermEntry {
            term,
            df: postings.len() as u32,
            posting_rel_offset: rel_offset,
            posting_len,
            term_max_impact,
        });
    }
    let postings_len = (out.len() as u64) - postings_offset;
    let term_count = term_entries.len() as u32;

    // Section 2: Front-Coded Term Dictionary blocks (64 terms/block).
    let term_dict_offset = out.len() as u64;
    let mut sparse_index: Vec<SparseTermIndexEntry> =
        Vec::with_capacity(term_entries.len().div_ceil(TERM_BLOCK_SIZE));

    for chunk in term_entries.chunks(TERM_BLOCK_SIZE) {
        let block_rel_offset = (out.len() as u64) - term_dict_offset;
        let start = out.len();
        encode_term_block(chunk, &mut out);
        let block_len = (out.len() - start) as u32;
        sparse_index.push(SparseTermIndexEntry {
            first_term: chunk[0].term.clone(),
            block_rel_offset,
            block_len,
        });
    }
    let term_dict_len = (out.len() as u64) - term_dict_offset;

    // Section 3: Sparse Term Index.
    let term_index_offset = out.len() as u64;
    out.extend_from_slice(&(sparse_index.len() as u32).to_le_bytes());
    for entry in &sparse_index {
        write_varint_u32(entry.first_term.len() as u32, &mut out);
        out.extend_from_slice(entry.first_term.as_bytes());
        out.extend_from_slice(&entry.block_rel_offset.to_le_bytes());
        out.extend_from_slice(&entry.block_len.to_le_bytes());
    }
    let term_index_len = (out.len() as u64) - term_index_offset;

    // Section 4: Field table + SmallFloat norms.
    let fields_offset = out.len() as u64;
    out.extend_from_slice(&(num_fields as u16).to_le_bytes());
    for (i, name) in field_names.iter().enumerate() {
        write_varint_u32(name.len() as u32, &mut out);
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&field_totals[i].to_le_bytes());
    }
    out.extend_from_slice(norms);
    let fields_len = (out.len() as u64) - fields_offset;

    // Section 5: LZ4-blocked DocStore (64 docs/block).
    let docstore_offset = out.len() as u64;
    let num_doc_blocks = docstore_records.len().div_ceil(DOCSTORE_BLOCK_SIZE);
    let mut doc_block_spans: Vec<(u64, u32)> = Vec::with_capacity(num_doc_blocks);
    for chunk in docstore_records.chunks(DOCSTORE_BLOCK_SIZE) {
        let rel_offset = (out.len() as u64) - docstore_offset;
        let start = out.len();
        encode_docstore_block(chunk, &mut out);
        let len = (out.len() - start) as u32;
        doc_block_spans.push((rel_offset, len));
    }
    let docstore_len = (out.len() as u64) - docstore_offset;

    // Section 6: DocStore Index (`num_blocks: u32` + `(rel_offset: u64, block_len: u32)`).
    let docstore_index_offset = out.len() as u64;
    out.extend_from_slice(&(doc_block_spans.len() as u32).to_le_bytes());
    for &(rel_off, blen) in &doc_block_spans {
        out.extend_from_slice(&rel_off.to_le_bytes());
        out.extend_from_slice(&blen.to_le_bytes());
    }
    let docstore_index_len = (out.len() as u64) - docstore_index_offset;

    // Section 7: Sorted Reverse ID Table (`(hash64: u64, doc_id: u32)` 12 bytes each).
    let id_table_offset = out.len() as u64;
    let mut id_hashes: Vec<(u64, u32)> = docstore_records
        .iter()
        .enumerate()
        .map(|(doc_id, rec)| (hash_str(&rec.id), doc_id as u32))
        .collect();
    id_hashes.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    out.reserve(id_hashes.len() * 12);
    for &(h, doc_id) in &id_hashes {
        out.extend_from_slice(&h.to_le_bytes());
        out.extend_from_slice(&doc_id.to_le_bytes());
    }
    let id_table_len = (out.len() as u64) - id_table_offset;

    // Section 8: 10-bit/doc Bloom Filter.
    let bloom_offset = out.len() as u64;
    let mut bloom = BloomFilter::with_capacity(doc_count);
    for rec in docstore_records {
        bloom.insert(&rec.id);
    }
    bloom.encode(&mut out);
    let bloom_len = (out.len() as u64) - bloom_offset;

    // Footer (160 bytes).
    let content_crc32 = crc32(&out);
    let footer = Footer {
        flags,
        doc_count: doc_count as u32,
        term_count,
        num_fields: num_fields as u16,
        postings: SectionSpan {
            offset: postings_offset,
            len: postings_len,
        },
        term_dict: SectionSpan {
            offset: term_dict_offset,
            len: term_dict_len,
        },
        term_index: SectionSpan {
            offset: term_index_offset,
            len: term_index_len,
        },
        fields: SectionSpan {
            offset: fields_offset,
            len: fields_len,
        },
        docstore: SectionSpan {
            offset: docstore_offset,
            len: docstore_len,
        },
        docstore_index: SectionSpan {
            offset: docstore_index_offset,
            len: docstore_index_len,
        },
        id_table: SectionSpan {
            offset: id_table_offset,
            len: id_table_len,
        },
        bloom: SectionSpan {
            offset: bloom_offset,
            len: bloom_len,
        },
        content_crc32,
    };
    footer.encode(&mut out);

    Ok(out)
}

// ---------------------------------------------------------------------------
// Segment Reader (`SegmentReader<S: BlockSource>`)
// ---------------------------------------------------------------------------

/// Paged immutable `LFS1` segment reader.
///
/// On [`SegmentReader::open`], only the 160-byte footer, sparse term index,
/// field table + SmallFloat norms, DocStore block offsets, and 10-bit/doc
/// Bloom filter are read into RAM. Term dictionary blocks, postings, DocStore
/// blocks, and the reverse ID table remain on disk and are fetched on demand
/// via [`BlockSource`] with a bounded LRU cache.
pub struct SegmentReader<S: BlockSource> {
    source: S,
    file_len: u64,
    footer: Footer,
    sparse_index: Vec<SparseTermIndexEntry>,
    field_names: Vec<String>,
    field_name_to_id: HashMap<String, u8>,
    field_totals: Vec<u64>,
    seg_avgdl: Vec<f32>,
    norms: Vec<u8>,
    docstore_index: Vec<(u64, u32)>,
    bloom: BloomFilter,
    cache: Mutex<BlockCache>,
}

impl<S: BlockSource> SegmentReader<S> {
    /// Open an `LFS1` segment with the default 2 MiB block cache budget.
    pub fn open(source: S, file_len: u64) -> EngineResult<Self> {
        Self::open_with_cache(source, file_len, DEFAULT_CACHE_BYTES)
    }

    /// Open an `LFS1` segment with a custom LRU block cache byte budget.
    pub fn open_with_cache(source: S, file_len: u64, max_cache_bytes: usize) -> EngineResult<Self> {
        if file_len < (HEADER_LEN + FOOTER_LEN) as u64 {
            return Err(EngineError::corrupt("lfs1: file too small"));
        }

        // Read header (8 bytes) & footer (160 bytes).
        let mut hdr = [0u8; HEADER_LEN];
        source.read_exact_at(0, &mut hdr)?;
        if hdr[0..4] != LFS_MAGIC {
            return Err(EngineError::corrupt("lfs1: invalid header magic"));
        }
        let hdr_ver = u16::from_le_bytes([hdr[4], hdr[5]]);
        if hdr_ver != LFS_VERSION {
            return Err(EngineError::corrupt(format!(
                "lfs1: unsupported header version {hdr_ver}"
            )));
        }

        let mut fbuf = [0u8; FOOTER_LEN];
        source.read_exact_at(file_len - FOOTER_LEN as u64, &mut fbuf)?;
        let footer = Footer::decode(&fbuf, file_len)?;

        // Read sparse term index.
        let ti_buf = read_section(&source, footer.term_index)?;
        let sparse_index = decode_sparse_term_index(&ti_buf)?;

        // Read field table + SmallFloat norms.
        let f_buf = read_section(&source, footer.fields)?;
        let (field_names, field_totals, norms) = decode_fields_section(
            &f_buf,
            footer.doc_count as usize,
            footer.num_fields as usize,
        )?;
        let mut field_name_to_id = HashMap::with_capacity(field_names.len());
        for (i, name) in field_names.iter().enumerate() {
            field_name_to_id.insert(name.clone(), i as u8);
        }
        let seg_avgdl: Vec<f32> = field_totals
            .iter()
            .map(|&tot| {
                if footer.doc_count == 0 {
                    1.0
                } else {
                    (tot as f64 / footer.doc_count as f64).max(1.0) as f32
                }
            })
            .collect();

        // Read DocStore block index.
        let ds_idx_buf = read_section(&source, footer.docstore_index)?;
        let docstore_index = decode_docstore_index(&ds_idx_buf)?;

        // Read Bloom filter.
        let bloom_buf = read_section(&source, footer.bloom)?;
        let bloom = BloomFilter::decode(&bloom_buf)?;

        Ok(Self {
            source,
            file_len,
            footer,
            sparse_index,
            field_names,
            field_name_to_id,
            field_totals,
            seg_avgdl,
            norms,
            docstore_index,
            bloom,
            cache: Mutex::new(BlockCache::new(max_cache_bytes)),
        })
    }

    #[inline]
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    #[inline]
    pub fn doc_count(&self) -> u32 {
        self.footer.doc_count
    }

    #[inline]
    pub fn term_count(&self) -> u32 {
        self.footer.term_count
    }

    #[inline]
    pub fn num_fields(&self) -> usize {
        self.field_names.len()
    }

    #[inline]
    pub fn field_names(&self) -> &[String] {
        &self.field_names
    }

    #[inline]
    pub fn field_totals(&self) -> &[u64] {
        &self.field_totals
    }

    #[inline]
    pub fn seg_avgdl(&self) -> &[f32] {
        &self.seg_avgdl
    }

    #[inline]
    pub fn field_id(&self, name: &str) -> Option<u8> {
        self.field_name_to_id.get(name).copied()
    }

    #[inline]
    pub fn has_any_payload(&self) -> bool {
        (self.footer.flags & FLAG_HAS_PAYLOADS) != 0
    }

    #[inline]
    pub fn norm_code(&self, doc_id: u32, field_id: u8) -> u8 {
        let nf = self.field_names.len();
        if nf == 0 {
            return 0;
        }
        let idx = (doc_id as usize) * nf + (field_id as usize);
        self.norms.get(idx).copied().unwrap_or(0)
    }

    #[inline]
    pub fn field_norm(&self, doc_id: u32, field_id: u8) -> u32 {
        decode_small_float(self.norm_code(doc_id, field_id))
    }

    /// Approximate resident RAM held by this reader (sparse index + norms +
    /// bloom + DocStore offsets + currently cached blocks).
    pub fn resident_bytes(&self) -> usize {
        let sparse_bytes: usize = self
            .sparse_index
            .iter()
            .map(|e| e.first_term.capacity() + std::mem::size_of::<SparseTermIndexEntry>())
            .sum();
        let field_bytes: usize = self
            .field_names
            .iter()
            .map(|s| s.capacity() + std::mem::size_of::<String>())
            .sum();
        let cache_bytes = self.cache.lock().map(|c| c.used_bytes).unwrap_or(0);
        sparse_bytes
            + field_bytes
            + self.field_totals.capacity() * std::mem::size_of::<u64>()
            + self.norms.capacity()
            + self.docstore_index.capacity() * std::mem::size_of::<(u64, u32)>()
            + self.bloom.memory_bytes()
            + cache_bytes
    }

    /// Full content CRC-32 verification (reads the entire segment body).
    pub fn verify_content_crc(&self) -> EngineResult<()> {
        let body_len = (self.file_len - FOOTER_LEN as u64) as usize;
        let mut buf = vec![0u8; body_len];
        self.source.read_exact_at(0, &mut buf)?;
        let actual = crc32(&buf);
        if actual != self.footer.content_crc32 {
            return Err(EngineError::corrupt("lfs1: content CRC-32 mismatch"));
        }
        Ok(())
    }

    /// Read and cache Front-Coded term dictionary block `block_idx`.
    fn load_term_block(&self, block_idx: usize) -> EngineResult<Vec<TermEntry>> {
        if let Ok(cache) = self.cache.lock()
            && let Some(entries) = cache.term_blocks.get(&block_idx)
        {
            return Ok(entries.clone());
        }
        let span = self
            .sparse_index
            .get(block_idx)
            .ok_or_else(|| EngineError::corrupt("lfs1: term block index out of range"))?;
        let offset = self
            .footer
            .term_dict
            .offset
            .checked_add(span.block_rel_offset)
            .ok_or_else(|| EngineError::corrupt("lfs1: term block offset overflow"))?;
        let mut raw = vec![0u8; span.block_len as usize];
        self.source.read_exact_at(offset, &mut raw)?;
        let decoded = decode_term_block(&raw)?;
        if let Ok(mut cache) = self.cache.lock() {
            cache.insert_term_block(block_idx, decoded.clone());
        }
        Ok(decoded)
    }

    /// Exact term lookup via sparse index binary search + 1 cached block read.
    pub fn lookup_term(&self, term: &str) -> EngineResult<Option<TermEntry>> {
        if self.sparse_index.is_empty() {
            return Ok(None);
        }
        let pos = self
            .sparse_index
            .partition_point(|e| e.first_term.as_str() <= term);
        if pos == 0 {
            return Ok(None);
        }
        let block_idx = pos - 1;
        let block = self.load_term_block(block_idx)?;
        match block.binary_search_by(|e| e.term.as_str().cmp(term)) {
            Ok(i) => Ok(Some(block[i].clone())),
            Err(_) => Ok(None),
        }
    }

    /// Prefix range scan over the sorted Front-Coded term dictionary.
    ///
    /// Returns up to `max_terms` terms starting with `prefix` (excluding exact
    /// match if `exclude_exact == true`).
    pub fn prefix_terms(
        &self,
        prefix: &str,
        max_terms: usize,
        exclude_exact: bool,
    ) -> EngineResult<Vec<TermEntry>> {
        if prefix.is_empty() || max_terms == 0 || self.sparse_index.is_empty() {
            return Ok(Vec::new());
        }

        // First block whose `first_term` could contain `prefix`:
        let pos = self
            .sparse_index
            .partition_point(|e| e.first_term.as_str() < prefix);
        let start_block = pos.saturating_sub(1);
        let mut results = Vec::new();

        for b in start_block..self.sparse_index.len() {
            // Once block's first term is strictly past all strings with `prefix`, stop.
            if b > start_block && !self.sparse_index[b].first_term.starts_with(prefix) {
                break;
            }
            let block = self.load_term_block(b)?;
            for entry in block {
                if entry.term.as_str() < prefix {
                    continue;
                }
                if !entry.term.starts_with(prefix) {
                    return Ok(results);
                }
                if exclude_exact && entry.term == prefix {
                    continue;
                }
                results.push(entry);
                if results.len() >= max_terms {
                    return Ok(results);
                }
            }
        }
        Ok(results)
    }

    /// Find up to `max_terms` dictionary terms at Levenshtein edit distance 1
    /// from `query_term` (ASCII fast path for `len >= 5`).
    pub fn edit_distance_1_terms(
        &self,
        query_term: &str,
        max_terms: usize,
    ) -> EngineResult<Vec<TermEntry>> {
        if max_terms == 0 || self.sparse_index.is_empty() || query_term.len() < 5 {
            return Ok(Vec::new());
        }
        let mut results = Vec::new();
        let mut seen = HashMap::<String, ()>::new();

        // 1. Edits at position >= 2 share the exact 2-char prefix!
        let mut char_indices = query_term.char_indices();
        let _ = char_indices.next();
        let _ = char_indices.next();
        let prefix2_end = char_indices
            .next()
            .map(|(i, _)| i)
            .unwrap_or(query_term.len());
        let prefix2 = &query_term[..prefix2_end];

        // Scan dictionary blocks matching `prefix2`.
        let pos = self
            .sparse_index
            .partition_point(|e| e.first_term.as_str() < prefix2);
        let start_block = pos.saturating_sub(1);
        let q_char_len = query_term.chars().count();

        'outer: for b in start_block..self.sparse_index.len() {
            if b > start_block && !self.sparse_index[b].first_term.starts_with(prefix2) {
                break;
            }
            let block = self.load_term_block(b)?;
            for entry in block {
                if entry.term.as_str() < prefix2 {
                    continue;
                }
                if !entry.term.starts_with(prefix2) {
                    break 'outer;
                }
                if entry.term == query_term {
                    continue;
                }
                let t_len = entry.term.chars().count();
                if t_len.abs_diff(q_char_len) <= 1 && is_edit_distance_le_1(&entry.term, query_term)
                {
                    seen.insert(entry.term.clone(), ());
                    results.push(entry);
                    if results.len() >= max_terms {
                        return Ok(results);
                    }
                }
            }
        }

        // 2. Edits at position 0 or 1 (ASCII lowercase a-z0-9 probes).
        if query_term.is_ascii() && results.len() < max_terms {
            let bytes = query_term.as_bytes();
            let mut probe_candidate = |cand: &str| -> EngineResult<bool> {
                if cand == query_term || seen.contains_key(cand) {
                    return Ok(false);
                }
                if let Some(entry) = self.lookup_term(cand)? {
                    seen.insert(entry.term.clone(), ());
                    results.push(entry);
                    if results.len() >= max_terms {
                        return Ok(true);
                    }
                }
                Ok(false)
            };

            // Deletion at pos 0 and pos 1.
            if probe_candidate(&query_term[1..])? {
                return Ok(results);
            }
            let mut del1 = String::with_capacity(query_term.len() - 1);
            del1.push(bytes[0] as char);
            del1.push_str(&query_term[2..]);
            if probe_candidate(&del1)? {
                return Ok(results);
            }

            // Substitution and insertion at pos 0 & pos 1.
            let mut buf = String::with_capacity(query_term.len() + 1);
            for ch in (b'a'..=b'z').chain(b'0'..=b'9') {
                let c = ch as char;
                // Sub pos 0
                buf.clear();
                buf.push(c);
                buf.push_str(&query_term[1..]);
                if probe_candidate(&buf)? {
                    return Ok(results);
                }
                // Ins pos 0
                buf.clear();
                buf.push(c);
                buf.push_str(query_term);
                if probe_candidate(&buf)? {
                    return Ok(results);
                }
                // Sub pos 1
                buf.clear();
                buf.push(bytes[0] as char);
                buf.push(c);
                buf.push_str(&query_term[2..]);
                if probe_candidate(&buf)? {
                    return Ok(results);
                }
                // Ins pos 1
                buf.clear();
                buf.push(bytes[0] as char);
                buf.push(c);
                buf.push_str(&query_term[1..]);
                if probe_candidate(&buf)? {
                    return Ok(results);
                }
            }
        }

        Ok(results)
    }

    /// Open a skip-capable [`PostingCursor`] for `entry` by reading its
    /// posting slice via [`BlockSource`].
    pub fn open_posting_cursor(&self, entry: &TermEntry) -> EngineResult<PostingCursor> {
        let offset = self
            .footer
            .postings
            .offset
            .checked_add(entry.posting_rel_offset)
            .ok_or_else(|| EngineError::corrupt("lfs1: posting offset overflow"))?;
        let mut raw = vec![0u8; entry.posting_len as usize];
        self.source.read_exact_at(offset, &mut raw)?;
        PostingCursor::open(raw, entry.df as usize, entry.term_max_impact)
    }

    /// Read and cache LZ4 DocStore block `block_idx`.
    fn load_doc_block(&self, block_idx: usize) -> EngineResult<Vec<DocStoreRecord>> {
        if let Ok(cache) = self.cache.lock()
            && let Some(recs) = cache.doc_blocks.get(&block_idx)
        {
            return Ok(recs.clone());
        }
        let &(rel_off, blen) = self
            .docstore_index
            .get(block_idx)
            .ok_or_else(|| EngineError::corrupt("lfs1: docstore block index out of range"))?;
        let offset = self
            .footer
            .docstore
            .offset
            .checked_add(rel_off)
            .ok_or_else(|| EngineError::corrupt("lfs1: docstore offset overflow"))?;
        let mut raw = vec![0u8; blen as usize];
        self.source.read_exact_at(offset, &mut raw)?;
        let decoded = decode_docstore_block(&raw)?;
        if let Ok(mut cache) = self.cache.lock() {
            cache.insert_doc_block(block_idx, decoded.clone());
        }
        Ok(decoded)
    }

    /// Fetch `(external_id, raw_meta_tlv)` for `doc_id` via cached DocStore block.
    pub fn get_doc_raw(&self, doc_id: u32) -> EngineResult<Option<(String, Vec<u8>)>> {
        if doc_id >= self.footer.doc_count {
            return Ok(None);
        }
        let block_idx = (doc_id as usize) / DOCSTORE_BLOCK_SIZE;
        let offset_in_block = (doc_id as usize) % DOCSTORE_BLOCK_SIZE;
        let block = self.load_doc_block(block_idx)?;
        Ok(block
            .get(offset_in_block)
            .map(|r| (r.id.clone(), r.meta_tlv.clone())))
    }

    /// Fetch `(external_id, decoded_payload)` for `doc_id`.
    pub fn get_doc(&self, doc_id: u32) -> EngineResult<Option<(String, Option<MetaValue>)>> {
        let Some((id, tlv)) = self.get_doc_raw(doc_id)? else {
            return Ok(None);
        };
        let payload = if tlv.is_empty() {
            None
        } else {
            Some(MetaValue::decode_tlv(&tlv)?)
        };
        Ok(Some((id, payload)))
    }

    /// Evaluate a compiled `#1135` structured filter directly on `doc_id`'s
    /// cached DocStore TLV bytes without deserializing the full object.
    pub fn matches_filter(&self, doc_id: u32, compiled: &CompiledFilter) -> EngineResult<bool> {
        if compiled.is_match_all() {
            return Ok(true);
        }
        if compiled.is_match_none() {
            return Ok(false);
        }
        if !self.has_any_payload() {
            return Ok(filter::matches_raw_tlv(compiled, &[]));
        }
        let block_idx = (doc_id as usize) / DOCSTORE_BLOCK_SIZE;
        let offset_in_block = (doc_id as usize) % DOCSTORE_BLOCK_SIZE;
        // Fast path: inspect directly under cache lock without cloning the whole block!
        if let Ok(cache) = self.cache.lock()
            && let Some(recs) = cache.doc_blocks.get(&block_idx)
        {
            let raw = recs
                .get(offset_in_block)
                .map(|r| r.meta_tlv.as_slice())
                .unwrap_or(&[]);
            return Ok(filter::matches_raw_tlv(compiled, raw));
        }
        let block = self.load_doc_block(block_idx)?;
        let raw = block
            .get(offset_in_block)
            .map(|r| r.meta_tlv.as_slice())
            .unwrap_or(&[]);
        Ok(filter::matches_raw_tlv(compiled, raw))
    }

    /// Fast `external_id -> doc_id` lookup:
    /// 1. Check in-RAM 10-bit/doc Bloom filter (eliminates ~99.2% of negative
    ///    lookups with ZERO disk I/O!).
    /// 2. Binary search the on-disk sorted `(hash64, doc_id)` reverse ID table
    ///    via `BlockSource`.
    /// 3. Confirm exact `external_id` equality via cached DocStore block.
    pub fn find_doc_id(&self, external_id: &str) -> EngineResult<Option<u32>> {
        if self.footer.doc_count == 0 || !self.bloom.may_contain(external_id) {
            return Ok(None);
        }
        let target_hash = hash_str(external_id);
        let n = self.footer.doc_count as usize;
        let base_offset = self.footer.id_table.offset;

        // Binary search for lower bound of `target_hash` in the 12-byte entries.
        let mut lo = 0usize;
        let mut hi = n;
        let mut entry_buf = [0u8; 12];

        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            self.source
                .read_exact_at(base_offset + (mid as u64) * 12, &mut entry_buf)?;
            let h = u64::from_le_bytes([
                entry_buf[0],
                entry_buf[1],
                entry_buf[2],
                entry_buf[3],
                entry_buf[4],
                entry_buf[5],
                entry_buf[6],
                entry_buf[7],
            ]);
            if h < target_hash {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        // Linear scan over any colliding hashes (typically 1 entry).
        let mut idx = lo;
        while idx < n {
            self.source
                .read_exact_at(base_offset + (idx as u64) * 12, &mut entry_buf)?;
            let h = u64::from_le_bytes([
                entry_buf[0],
                entry_buf[1],
                entry_buf[2],
                entry_buf[3],
                entry_buf[4],
                entry_buf[5],
                entry_buf[6],
                entry_buf[7],
            ]);
            if h != target_hash {
                break;
            }
            let doc_id =
                u32::from_le_bytes([entry_buf[8], entry_buf[9], entry_buf[10], entry_buf[11]]);
            if let Some((stored_id, _)) = self.get_doc_raw(doc_id)?
                && stored_id == external_id
            {
                return Ok(Some(doc_id));
            }
            idx += 1;
        }

        Ok(None)
    }

    /// Number of Front-Coded term blocks in this segment.
    #[inline]
    pub fn num_term_blocks(&self) -> usize {
        self.sparse_index.len()
    }

    /// Read Front-Coded term block `block_idx` directly without polluting LRU cache.
    pub(crate) fn read_term_block_uncached(
        &self,
        block_idx: usize,
    ) -> EngineResult<Vec<TermEntry>> {
        let span = self
            .sparse_index
            .get(block_idx)
            .ok_or_else(|| EngineError::corrupt("lfs1: term block index out of range"))?;
        let offset = self
            .footer
            .term_dict
            .offset
            .checked_add(span.block_rel_offset)
            .ok_or_else(|| EngineError::corrupt("lfs1: term block offset overflow"))?;
        let mut raw = vec![0u8; span.block_len as usize];
        self.source.read_exact_at(offset, &mut raw)?;
        decode_term_block(&raw)
    }
}

fn read_section<S: BlockSource>(source: &S, span: SectionSpan) -> EngineResult<Vec<u8>> {
    let len = usize::try_from(span.len)
        .map_err(|_| EngineError::corrupt("lfs1: section length overflow"))?;
    let mut buf = vec![0u8; len];
    if len > 0 {
        source.read_exact_at(span.offset, &mut buf)?;
    }
    Ok(buf)
}

fn decode_sparse_term_index(buf: &[u8]) -> EngineResult<Vec<SparseTermIndexEntry>> {
    if buf.len() < 4 {
        return Err(EngineError::corrupt("lfs1: truncated sparse term index"));
    }
    let count = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    let mut cursor = 4usize;
    let mut out = Vec::with_capacity(count.min(buf.len()));

    for _ in 0..count {
        let len = read_varint_u32(buf, &mut cursor)
            .ok_or_else(|| EngineError::corrupt("lfs1: truncated sparse term len"))?
            as usize;
        let end = cursor
            .checked_add(len)
            .ok_or_else(|| EngineError::corrupt("lfs1: sparse term overflow"))?;
        let slice = buf
            .get(cursor..end)
            .ok_or_else(|| EngineError::corrupt("lfs1: truncated sparse term bytes"))?;
        cursor = end;
        let first_term = std::str::from_utf8(slice)
            .map_err(|_| EngineError::corrupt("lfs1: invalid UTF-8 in sparse term index"))?
            .to_string();

        let off_slice = buf
            .get(cursor..cursor + 12)
            .ok_or_else(|| EngineError::corrupt("lfs1: truncated sparse block span"))?;
        cursor += 12;
        let block_rel_offset = u64::from_le_bytes([
            off_slice[0],
            off_slice[1],
            off_slice[2],
            off_slice[3],
            off_slice[4],
            off_slice[5],
            off_slice[6],
            off_slice[7],
        ]);
        let block_len =
            u32::from_le_bytes([off_slice[8], off_slice[9], off_slice[10], off_slice[11]]);

        out.push(SparseTermIndexEntry {
            first_term,
            block_rel_offset,
            block_len,
        });
    }

    Ok(out)
}

fn decode_fields_section(
    buf: &[u8],
    doc_count: usize,
    expected_num_fields: usize,
) -> EngineResult<(Vec<String>, Vec<u64>, Vec<u8>)> {
    if buf.len() < 2 {
        return Err(EngineError::corrupt("lfs1: truncated fields section"));
    }
    let num_fields = u16::from_le_bytes([buf[0], buf[1]]) as usize;
    if num_fields != expected_num_fields {
        return Err(EngineError::corrupt(
            "lfs1: field count disagrees with footer",
        ));
    }
    let mut cursor = 2usize;
    let mut names = Vec::with_capacity(num_fields);
    let mut totals = Vec::with_capacity(num_fields);

    for _ in 0..num_fields {
        let len = read_varint_u32(buf, &mut cursor)
            .ok_or_else(|| EngineError::corrupt("lfs1: truncated field name len"))?
            as usize;
        let end = cursor
            .checked_add(len)
            .ok_or_else(|| EngineError::corrupt("lfs1: field name overflow"))?;
        let slice = buf
            .get(cursor..end)
            .ok_or_else(|| EngineError::corrupt("lfs1: truncated field name"))?;
        cursor = end;
        let name = std::str::from_utf8(slice)
            .map_err(|_| EngineError::corrupt("lfs1: invalid UTF-8 field name"))?
            .to_string();

        let tot_slice = buf
            .get(cursor..cursor + 8)
            .ok_or_else(|| EngineError::corrupt("lfs1: truncated field total_len"))?;
        cursor += 8;
        let total = u64::from_le_bytes([
            tot_slice[0],
            tot_slice[1],
            tot_slice[2],
            tot_slice[3],
            tot_slice[4],
            tot_slice[5],
            tot_slice[6],
            tot_slice[7],
        ]);
        names.push(name);
        totals.push(total);
    }

    let expected_norms = doc_count.saturating_mul(num_fields);
    let norms = buf
        .get(cursor..cursor + expected_norms)
        .ok_or_else(|| EngineError::corrupt("lfs1: truncated field norms"))?
        .to_vec();

    Ok((names, totals, norms))
}

fn decode_docstore_index(buf: &[u8]) -> EngineResult<Vec<(u64, u32)>> {
    if buf.len() < 4 {
        return Err(EngineError::corrupt("lfs1: truncated docstore index"));
    }
    let count = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    let mut out = Vec::with_capacity(count);
    let mut cursor = 4usize;
    for _ in 0..count {
        let slice = buf
            .get(cursor..cursor + 12)
            .ok_or_else(|| EngineError::corrupt("lfs1: truncated docstore index entry"))?;
        cursor += 12;
        let rel_off = u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]);
        let blen = u32::from_le_bytes([slice[8], slice[9], slice[10], slice[11]]);
        out.push((rel_off, blen));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Streaming K-way Segment Merger (`merge_segments`)
// ---------------------------------------------------------------------------

struct TermStream<'a, S: BlockSource> {
    reader: &'a SegmentReader<S>,
    next_block: usize,
    entries: Vec<TermEntry>,
    pos: usize,
}

impl<'a, S: BlockSource> TermStream<'a, S> {
    fn new(reader: &'a SegmentReader<S>) -> EngineResult<Self> {
        let mut s = Self {
            reader,
            next_block: 0,
            entries: Vec::new(),
            pos: 0,
        };
        s.refill()?;
        Ok(s)
    }

    fn refill(&mut self) -> EngineResult<()> {
        if self.pos < self.entries.len() {
            return Ok(());
        }
        if self.next_block >= self.reader.num_term_blocks() {
            self.entries.clear();
            self.pos = 0;
            return Ok(());
        }
        self.entries = self.reader.load_term_block(self.next_block)?;
        self.next_block += 1;
        self.pos = 0;
        Ok(())
    }

    fn peek(&self) -> Option<&TermEntry> {
        self.entries.get(self.pos)
    }

    fn pop(&mut self) -> EngineResult<Option<TermEntry>> {
        if self.pos >= self.entries.len() {
            return Ok(None);
        }
        let item = self.entries[self.pos].clone();
        self.pos += 1;
        self.refill()?;
        Ok(Some(item))
    }
}

#[derive(Debug, Eq, PartialEq)]
struct HeapItem {
    term: String,
    seg_idx: usize,
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order for min-heap!
        other
            .term
            .cmp(&self.term)
            .then_with(|| other.seg_idx.cmp(&self.seg_idx))
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Streaming K-way segment merger.
///
/// Each input pair is `(reader, live_bits)`:
/// - `live_bits == None` means all docs in `reader` are live.
/// - `live_bits == Some(bs)` keeps only docs where `bs.contains(doc_id)` is `true`.
///
/// Drops tombstoned docs, re-densifies docIDs sequentially across segments,
/// merges sorted term dictionaries in streaming order via a min-heap, and emits
/// a single compact `LFS1` segment!
pub fn merge_segments<S: BlockSource>(
    inputs: &[(&SegmentReader<S>, Option<&RowBitset>)],
) -> EngineResult<Vec<u8>> {
    // 1. Build unified sorted field table + per-segment field_id remapping.
    let mut merged_field_map: BTreeMap<String, u8> = BTreeMap::new();
    for &(reader, _) in inputs {
        for name in reader.field_names() {
            merged_field_map.entry(name.clone()).or_insert(0);
        }
    }
    if merged_field_map.len() > 255 {
        return Err(EngineError::new(
            "merged fulltext segment exceeds 255 distinct fields",
        ));
    }
    let mut merged_field_names: Vec<String> = Vec::with_capacity(merged_field_map.len());
    for (name, slot) in merged_field_map.iter_mut() {
        *slot = merged_field_names.len() as u8;
        merged_field_names.push(name.clone());
    }
    let num_merged_fields = merged_field_names.len();

    let mut field_remaps: Vec<Vec<u8>> = Vec::with_capacity(inputs.len());
    for &(reader, _) in inputs {
        let mut map = Vec::with_capacity(reader.num_fields());
        for name in reader.field_names() {
            let new_fid = merged_field_map.get(name).copied().unwrap_or(0);
            map.push(new_fid);
        }
        field_remaps.push(map);
    }

    // 2. Build dense old_doc_id -> Option<new_doc_id> remapping, merged norms,
    //    field totals, and merged DocStore records.
    let mut doc_remaps: Vec<Vec<Option<u32>>> = Vec::with_capacity(inputs.len());
    let mut merged_doc_count = 0usize;

    for &(reader, live_opt) in inputs {
        let dc = reader.doc_count() as usize;
        let mut remap = vec![None; dc];
        for old_id in 0..dc {
            let is_live = match live_opt {
                None => true,
                Some(bs) => bs.contains(old_id),
            };
            if is_live {
                remap[old_id] = Some(merged_doc_count as u32);
                merged_doc_count += 1;
            }
        }
        doc_remaps.push(remap);
    }

    let mut merged_norms = vec![0u8; merged_doc_count.saturating_mul(num_merged_fields)];
    let mut merged_field_totals = vec![0u64; num_merged_fields];
    let mut merged_docstore: Vec<DocStoreRecord> = Vec::with_capacity(merged_doc_count);
    let mut has_any_payload = false;

    for (seg_idx, &(reader, _)) in inputs.iter().enumerate() {
        let remap = &doc_remaps[seg_idx];
        let fmap = &field_remaps[seg_idx];
        let seg_nf = reader.num_fields();

        // Stream DocStore block-by-block so we never decompress a block more than once.
        let num_blocks = (reader.doc_count() as usize).div_ceil(DOCSTORE_BLOCK_SIZE);
        for b in 0..num_blocks {
            let start_doc = b * DOCSTORE_BLOCK_SIZE;
            let end_doc = (start_doc + DOCSTORE_BLOCK_SIZE).min(reader.doc_count() as usize);
            let any_live = remap[start_doc..end_doc].iter().any(Option::is_some);
            if !any_live {
                continue;
            }
            let block = reader.load_doc_block(b)?;
            for (rel, rec) in block.into_iter().enumerate() {
                let old_id = start_doc + rel;
                let Some(new_id) = remap.get(old_id).copied().flatten() else {
                    continue;
                };
                if !rec.meta_tlv.is_empty() {
                    has_any_payload = true;
                }
                let norm_base = (new_id as usize) * num_merged_fields;
                for old_fi in 0..seg_nf {
                    let code = reader.norm_code(old_id as u32, old_fi as u8);
                    let new_fi = fmap[old_fi] as usize;
                    merged_norms[norm_base + new_fi] = code;
                    merged_field_totals[new_fi] =
                        merged_field_totals[new_fi].saturating_add(decode_small_float(code) as u64);
                }
                merged_docstore.push(rec);
            }
        }
    }

    let merged_avgdl: Vec<f32> = merged_field_totals
        .iter()
        .map(|&tot| {
            if merged_doc_count == 0 {
                1.0
            } else {
                (tot as f64 / merged_doc_count as f64).max(1.0) as f32
            }
        })
        .collect();

    // 3. Streaming K-way merge of Front-Coded Term Dictionaries + Postings!
    let mut streams: Vec<TermStream<'_, S>> = Vec::with_capacity(inputs.len());
    let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(inputs.len());

    for (seg_idx, &(reader, _)) in inputs.iter().enumerate() {
        let stream = TermStream::new(reader)?;
        if let Some(first) = stream.peek() {
            heap.push(HeapItem {
                term: first.term.clone(),
                seg_idx,
            });
        }
        streams.push(stream);
    }

    // Stream directly into `write_lfs1_sections` via a fallible iterator?
    // Even cleaner: write sections directly in a streaming loop to avoid holding all
    // decoded postings in RAM at once!
    let mut out = Vec::with_capacity(merged_doc_count.saturating_mul(64) + 512);
    out.extend_from_slice(&LFS_MAGIC);
    out.extend_from_slice(&LFS_VERSION.to_le_bytes());
    let flags = if has_any_payload {
        FLAG_HAS_PAYLOADS
    } else {
        0
    };
    out.extend_from_slice(&flags.to_le_bytes());

    let postings_offset = out.len() as u64;
    let mut term_entries: Vec<TermEntry> = Vec::new();
    let mut merged_postings: Vec<PostingEntry> = Vec::new();

    while let Some(top) = heap.pop() {
        let term = top.term;
        let mut active_segs = vec![top.seg_idx];
        while let Some(peek) = heap.peek() {
            if peek.term == term {
                if let Some(same) = heap.pop() {
                    active_segs.push(same.seg_idx);
                }
            } else {
                break;
            }
        }
        // Process segments in ascending seg_idx order so new_doc_ids are strictly ascending!
        active_segs.sort_unstable();
        merged_postings.clear();

        for seg_idx in active_segs {
            let Some(entry) = streams[seg_idx].pop()? else {
                continue;
            };
            if let Some(next_entry) = streams[seg_idx].peek() {
                heap.push(HeapItem {
                    term: next_entry.term.clone(),
                    seg_idx,
                });
            }

            let reader = inputs[seg_idx].0;
            let remap = &doc_remaps[seg_idx];
            let fmap = &field_remaps[seg_idx];

            let mut cursor = reader.open_posting_cursor(&entry)?;
            while cursor.doc() != crate::engine::fulltext::posting::NO_MORE_DOCS {
                let old_doc = cursor.doc();
                if let Some(new_doc) = remap.get(old_doc as usize).copied().flatten() {
                    let old_tfs = cursor.current_tfs()?;
                    let mut new_fields: Vec<(u8, u32)> = Vec::with_capacity(old_tfs.len());
                    for &(old_fid, tf) in old_tfs {
                        let new_fid = fmap.get(old_fid as usize).copied().unwrap_or(0);
                        new_fields.push((new_fid, tf));
                    }
                    new_fields.sort_unstable_by_key(|&(fid, _)| fid);
                    let base = (new_doc as usize) * num_merged_fields;
                    let doc_norms = if num_merged_fields > 0 {
                        &merged_norms[base..base + num_merged_fields]
                    } else {
                        &[]
                    };
                    let impact = compute_unit_impact(&new_fields, doc_norms, &merged_avgdl);
                    merged_postings.push(PostingEntry {
                        doc_id: new_doc,
                        fields: new_fields,
                        impact,
                    });
                }
                cursor.next_doc();
            }
        }

        if merged_postings.is_empty() {
            continue;
        }
        let rel_offset = (out.len() as u64) - postings_offset;
        let start = out.len();
        let term_max_impact = encode_posting_list(&merged_postings, &mut out)?;
        let posting_len = u32::try_from(out.len() - start)
            .map_err(|_| EngineError::new("lfs1: merged posting list exceeds 4 GiB"))?;
        term_entries.push(TermEntry {
            term,
            df: merged_postings.len() as u32,
            posting_rel_offset: rel_offset,
            posting_len,
            term_max_impact,
        });
    }

    let postings_len = (out.len() as u64) - postings_offset;
    let term_count = term_entries.len() as u32;

    // Emit remaining sections (Term Dict, Sparse Index, Fields, DocStore, ID Table, Bloom, Footer).
    let term_dict_offset = out.len() as u64;
    let mut sparse_index: Vec<SparseTermIndexEntry> =
        Vec::with_capacity(term_entries.len().div_ceil(TERM_BLOCK_SIZE));
    for chunk in term_entries.chunks(TERM_BLOCK_SIZE) {
        let block_rel_offset = (out.len() as u64) - term_dict_offset;
        let start = out.len();
        encode_term_block(chunk, &mut out);
        let block_len = (out.len() - start) as u32;
        sparse_index.push(SparseTermIndexEntry {
            first_term: chunk[0].term.clone(),
            block_rel_offset,
            block_len,
        });
    }
    let term_dict_len = (out.len() as u64) - term_dict_offset;

    let term_index_offset = out.len() as u64;
    out.extend_from_slice(&(sparse_index.len() as u32).to_le_bytes());
    for entry in &sparse_index {
        write_varint_u32(entry.first_term.len() as u32, &mut out);
        out.extend_from_slice(entry.first_term.as_bytes());
        out.extend_from_slice(&entry.block_rel_offset.to_le_bytes());
        out.extend_from_slice(&entry.block_len.to_le_bytes());
    }
    let term_index_len = (out.len() as u64) - term_index_offset;

    let fields_offset = out.len() as u64;
    out.extend_from_slice(&(num_merged_fields as u16).to_le_bytes());
    for (i, name) in merged_field_names.iter().enumerate() {
        write_varint_u32(name.len() as u32, &mut out);
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&merged_field_totals[i].to_le_bytes());
    }
    out.extend_from_slice(&merged_norms);
    let fields_len = (out.len() as u64) - fields_offset;

    let docstore_offset = out.len() as u64;
    let num_doc_blocks = merged_docstore.len().div_ceil(DOCSTORE_BLOCK_SIZE);
    let mut doc_block_spans: Vec<(u64, u32)> = Vec::with_capacity(num_doc_blocks);
    for chunk in merged_docstore.chunks(DOCSTORE_BLOCK_SIZE) {
        let rel_offset = (out.len() as u64) - docstore_offset;
        let start = out.len();
        encode_docstore_block(chunk, &mut out);
        let len = (out.len() - start) as u32;
        doc_block_spans.push((rel_offset, len));
    }
    let docstore_len = (out.len() as u64) - docstore_offset;

    let docstore_index_offset = out.len() as u64;
    out.extend_from_slice(&(doc_block_spans.len() as u32).to_le_bytes());
    for &(rel_off, blen) in &doc_block_spans {
        out.extend_from_slice(&rel_off.to_le_bytes());
        out.extend_from_slice(&blen.to_le_bytes());
    }
    let docstore_index_len = (out.len() as u64) - docstore_index_offset;

    let id_table_offset = out.len() as u64;
    let mut id_hashes: Vec<(u64, u32)> = merged_docstore
        .iter()
        .enumerate()
        .map(|(doc_id, rec)| (hash_str(&rec.id), doc_id as u32))
        .collect();
    id_hashes.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    out.reserve(id_hashes.len() * 12);
    for &(h, doc_id) in &id_hashes {
        out.extend_from_slice(&h.to_le_bytes());
        out.extend_from_slice(&doc_id.to_le_bytes());
    }
    let id_table_len = (out.len() as u64) - id_table_offset;

    let bloom_offset = out.len() as u64;
    let mut bloom = BloomFilter::with_capacity(merged_doc_count);
    for rec in &merged_docstore {
        bloom.insert(&rec.id);
    }
    bloom.encode(&mut out);
    let bloom_len = (out.len() as u64) - bloom_offset;

    let content_crc32 = crc32(&out);
    let footer = Footer {
        flags,
        doc_count: merged_doc_count as u32,
        term_count,
        num_fields: num_merged_fields as u16,
        postings: SectionSpan {
            offset: postings_offset,
            len: postings_len,
        },
        term_dict: SectionSpan {
            offset: term_dict_offset,
            len: term_dict_len,
        },
        term_index: SectionSpan {
            offset: term_index_offset,
            len: term_index_len,
        },
        fields: SectionSpan {
            offset: fields_offset,
            len: fields_len,
        },
        docstore: SectionSpan {
            offset: docstore_offset,
            len: docstore_len,
        },
        docstore_index: SectionSpan {
            offset: docstore_index_offset,
            len: docstore_index_len,
        },
        id_table: SectionSpan {
            offset: id_table_offset,
            len: id_table_len,
        },
        bloom: SectionSpan {
            offset: bloom_offset,
            len: bloom_len,
        },
        content_crc32,
    };
    footer.encode(&mut out);

    Ok(out)
}
