//! Pure-Rust, zero-dependency persistent fulltext search engine (`LFS1`).
//!
//! Architecture:
//! - [`tokenizer`]: `@chatluna/search-text`-compatible camelCase + CJK bigram
//!   tokenizer, plus support for pre-tokenized input.
//! - [`posting`]: BP128 docID delta bitpacking, separated TF/FieldMask stream,
//!   Block-Max WAND skip tables, SmallFloat 1-byte norms, and 10-bit/doc Bloom
//!   Filter.
//! - [`segment`]: Immutable `LFS1` paged segment format with `BlockSource`,
//!   Front-Coded term dictionary, LZ4-blocked DocStore, bounded LRU block
//!   cache, and streaming K-way segment merger.
//! - [`engine`]: Multi-field BM25F, Block-Max WAND executor, `loose: true`
//!   prefix + 1-edit expansion, `#1135` structured metadata filter pushdown,
//!   and multi-segment global IDF/avgdl coordination.

pub mod engine;
pub mod posting;
pub mod segment;
pub mod tokenizer;

pub use engine::{
    DEFAULT_B, DEFAULT_K1, FulltextEngine, FulltextHit, FulltextSearchOptions, FulltextStats,
    GlobalQueryTerm, PagedFulltextIndex, expand_segment_query_terms, extract_query_tokens,
    lucene_idf, search_segment, search_segment_with_global_terms,
};
pub use posting::{
    BLOCK_SIZE, BloomFilter, NO_MORE_DOCS, PostingCursor, PostingEntry, SkipEntry,
    decode_small_float, encode_small_float,
};
pub use segment::{
    BlockSource, DEFAULT_CACHE_BYTES, FulltextDoc, LFS_MAGIC, LFS_VERSION, OwnedBlockSource,
    SegmentReader, SliceBlockSource, TermEntry, build_segment, merge_segments,
};
pub use tokenizer::{TokenizerOptions, is_cjk, is_cjk_token, is_edit_distance_le_1, tokenize};
