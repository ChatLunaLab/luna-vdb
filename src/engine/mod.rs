//! Pure-Rust vector search engine.
//!
//! No `wasm-bindgen` types appear below this module boundary, which means the
//! whole engine is unit-testable with plain `cargo test`.

pub mod bitset;
pub mod codec;
pub mod crc32;
pub mod filter;
pub mod fulltext;
pub mod hybrid;
pub mod ids;
pub mod index;
pub mod kmeans;
pub mod lz4;
pub mod meta;
pub mod rabitq;
pub mod rotate;
pub mod simd;
pub mod sq8;
pub mod types;

pub use bitset::RowBitset;
pub use filter::{CompiledFilter, FilterExpr};
pub use fulltext::{
    BlockSource, FulltextDoc, FulltextEngine, FulltextHit, FulltextSearchOptions, FulltextStats,
    GlobalQueryTerm, OwnedBlockSource, PagedFulltextIndex, SegmentReader, SliceBlockSource,
    TokenizerOptions, build_segment, merge_segments,
};
pub use hybrid::{FusionMethod, HybridHit, ScoredId, fuse_rankings};
pub use ids::{IdMap, hash_bytes, hash_str};
pub use index::{
    Engine, IndexOptions, Neighbor, SearchOutcome, add, clear, dump, dump_compressed, index, load,
    load_with_options, remove, search, search_exact, size, upsert, upsert_many,
};
pub use meta::{MetaStore, MetaValue};
pub use types::{Distance, Embedding, EngineError, Quantization, VectorStore};
