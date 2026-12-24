//! Snapshot format (`LVD2` and streaming `LVD3`), plus legacy gzip/bincode import.
//!
//! # Format evolution
//!
//! * **v1 (legacy ≤ 0.0.12)**: `gzip(bincode(Index))` — read-only import.
//! * **v2 (`LVD2`)**: flat binary layout with optional whole-payload LZ4 and
//!   CRC-32 envelope. Written for exact `f32` engines via single-buffer
//!   streaming (zero `Snapshot` clone).
//! * **v3 (`LVD3`)**: streaming section-based format supporting `f32` (with
//!   optional byte-shuffle + LZ4), `SQ8` (raw codes, skipping LZ4), and
//!   `RaBitQ4` (raw 1+3 bit dual-plane blocks, skipping LZ4), varint ID
//!   lengths, CSR cell lengths (eliminating `4N` list indices), zero dead norm
//!   cache, and zero-copy slice reads on uncompressed payloads.

use std::sync::OnceLock;

use crate::engine::crc32::{crc32, crc32_update};
use crate::engine::ids::IdMap;
use crate::engine::index::{
    CellLists, Engine, IndexOptions, Ivf, RaBitQStorage, Sq8Storage, Storage,
};
use crate::engine::lz4;
use crate::engine::meta::MetaStore;
use crate::engine::rabitq::{FASTSCAN_BLOCK, RaBitQBlockList, RaBitQMeta};
use crate::engine::rotate::Rotator;
use crate::engine::simd;
use crate::engine::sq8::{Sq8Meta, Sq8Store};
use crate::engine::types::{Distance, EngineError, EngineResult, Quantization, VectorStore};

/// `LVD2`, little-endian on the wire.
pub const MAGIC: [u8; 4] = *b"LVD2";
/// `LVD3`, streaming quantized/CSR snapshot format.
pub const MAGIC_V3: [u8; 4] = *b"LVD3";
/// Legacy `LVD2` format version.
pub const FORMAT_VERSION: u16 = 2;
/// Streaming `LVD3` format version.
pub const FORMAT_VERSION_V3: u16 = 3;
/// Fixed header size: magic, version, flags, length, CRC-32.
pub const HEADER_LEN: usize = 16;

const FLAG_COMPRESSED: u16 = 1 << 0;
const FLAG_V3_META_LZ4: u16 = 1 << 0;
const FLAG_V3_F32_SHUFFLE_LZ4: u16 = 1 << 1;
const FLAG_V3_HAS_PAYLOADS: u16 = 1 << 2;
const FLAG_V3_PAYLOADS_LZ4: u16 = 1 << 3;

const MAX_RAW_LEN: u64 = u32::MAX as u64;

fn max_raw_len() -> usize {
    MAX_RAW_LEN.min(usize::MAX as u64) as usize
}

/// CRC of everything the header vouches for: version, flags, length, payload.
fn envelope_crc(header: &[u8], stored: &[u8]) -> u32 {
    crc32_update(crc32(header.get(4..12).unwrap_or(&[])), stored)
}

/// `true` if `bytes` starts like a snapshot this build can read: `LVD3`,
/// `LVD2`, or a gzip stream from luna-vdb ≤ 0.0.12.
pub fn is_snapshot(bytes: &[u8]) -> bool {
    bytes.starts_with(&MAGIC_V3) || bytes.starts_with(&MAGIC) || looks_like_gzip(bytes)
}

/// Format version of `bytes`: the `LVD2`/`LVD3` header's version field, `1`
/// for a legacy gzip snapshot, `0` if unrecognised.
pub fn snapshot_version(bytes: &[u8]) -> u16 {
    if bytes.len() >= 6 && (bytes.starts_with(&MAGIC_V3) || bytes.starts_with(&MAGIC)) {
        u16::from_le_bytes([bytes[4], bytes[5]])
    } else if looks_like_gzip(bytes) {
        1
    } else {
        0
    }
}

/// Everything needed to rebuild an [`crate::engine::Engine`] from a legacy v1/v2
/// snapshot.
#[derive(Debug, Clone, Default)]
pub struct Snapshot {
    pub distance: Distance,
    pub dim: u32,
    pub count: u32,
    /// `count × dim`, row-major.
    pub data: Vec<f32>,
    /// `count` cached squared norms.
    pub cache: Vec<f32>,
    /// `count` ids, in row order.
    pub ids: Vec<String>,
    pub nlist: u32,
    pub nprobe: u32,
    /// `nlist × dim`, row-major.
    pub centroids: Vec<f32>,
    /// `nlist` lists of row indices.
    pub lists: Vec<Vec<u32>>,
    pub pq: Option<PqSnapshot>,
    /// `count × pq.m` codes.
    pub codes: Vec<u8>,
}

#[derive(Debug, Clone, Default)]
pub struct PqSnapshot {
    pub m: u32,
    pub ksub: u32,
    pub subvector_dim: u32,
    /// `m × ksub × subvector_dim`, row-major.
    pub codebooks: Vec<f32>,
}

// ---------------------------------------------------------------------------
// Unified Engine load entry point (v1 + v2 + v3)
// ---------------------------------------------------------------------------

/// Restore an [`Engine`] from any supported snapshot format (`LVD3`, `LVD2`, or
/// legacy gzip/bincode v1).
pub(crate) fn load_engine(bytes: &[u8], options: IndexOptions) -> EngineResult<Engine> {
    if bytes.starts_with(&MAGIC_V3) {
        read_engine_v3(bytes, options)
    } else {
        let snapshot = read_without_cache(bytes)?;
        Engine::from_snapshot(snapshot, options)
    }
}

// ---------------------------------------------------------------------------
// Varint & byte-shuffle helpers (used by LVD3)
// ---------------------------------------------------------------------------

#[inline]
fn write_varint(mut val: u32, out: &mut Vec<u8>) {
    while val >= 0x80 {
        out.push((val as u8) | 0x80);
        val >>= 7;
    }
    out.push(val as u8);
}

#[inline]
fn read_varint(reader: &mut Reader<'_>) -> EngineResult<u32> {
    let mut result = 0u32;
    let mut shift = 0u32;
    for _ in 0..5 {
        let byte = reader.u8()?;
        let low = (byte & 0x7F) as u32;
        if shift == 28 && (byte & 0xF0) != 0 {
            return Err(EngineError::corrupt("varint overflow"));
        }
        result |= low << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
    }
    Err(EngineError::corrupt("malformed varint"))
}

/// Transpose 4-byte lanes of `count` little-endian f32 values so exponent bytes
/// sit together (giving LZ4 much higher compression on floating-point vectors).
fn byte_shuffle_f32(values: &[f32]) -> Vec<u8> {
    let n = values.len();
    let mut out = vec![0u8; n * 4];
    for (i, &val) in values.iter().enumerate() {
        let b = val.to_le_bytes();
        out[i] = b[0];
        out[n + i] = b[1];
        out[2 * n + i] = b[2];
        out[3 * n + i] = b[3];
    }
    out
}

fn byte_unshuffle_f32(shuffled: &[u8], count: usize) -> EngineResult<Vec<f32>> {
    let expected = count
        .checked_mul(4)
        .ok_or_else(|| EngineError::corrupt("float count overflow"))?;
    if shuffled.len() != expected {
        return Err(EngineError::corrupt(format!(
            "shuffled f32 buffer is {} bytes, expected {expected}",
            shuffled.len()
        )));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push(f32::from_le_bytes([
            shuffled[i],
            shuffled[count + i],
            shuffled[2 * count + i],
            shuffled[3 * count + i],
        ]));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Streaming LVD3 Writer
// ---------------------------------------------------------------------------

/// Stream an [`Engine`] directly into a single `LVD3` buffer with minimal peak
/// RAM (~1.1–1.3× output size):
///
/// * Low-entropy metadata (varint IDs + CSR cell counts) uses LZ4 when
///   `compressed == true` and smaller.
/// * High-entropy quantized planes (`Sq8` / `RaBitQ4`) skip LZ4 completely.
/// * Exact `f32` vectors use byte-shuffle + LZ4 when `compressed == true` and
///   smaller, or raw LE bytes otherwise.
pub(crate) fn write_engine_v3(engine: &Engine, compressed: bool) -> EngineResult<Vec<u8>> {
    let dim = engine.dim;
    let count = engine.ids.len();
    let nlist = engine.ivf.nlist();
    let quant = engine.quantization();

    let dim_u32 = u32::try_from(dim).map_err(|_| EngineError::new("dimension exceeds u32::MAX"))?;
    let count_u32 =
        u32::try_from(count).map_err(|_| EngineError::new("vector count exceeds u32::MAX"))?;
    let nlist_u32 = u32::try_from(nlist).map_err(|_| EngineError::new("nlist exceeds u32::MAX"))?;
    let nprobe_u32 =
        u32::try_from(engine.nprobe).map_err(|_| EngineError::new("nprobe exceeds u32::MAX"))?;
    let rerank_m_u32 = u32::try_from(engine.rerank_m).unwrap_or(u32::MAX);
    let patience_u32 = if engine.patience >= u32::MAX as usize {
        u32::MAX
    } else {
        engine.patience as u32
    };

    // Determine dense serialization order (cell-contiguous when indexed) and
    // build low-entropy metadata (varint IDs + CSR cell counts).
    let mut row_order: Vec<u32> = Vec::new();
    let mut cell_counts: Vec<u32> = Vec::new();
    let mut meta_raw = Vec::with_capacity(count * 12 + nlist * 2 + 16);

    if nlist == 0 {
        for (row, id) in engine.ids.entries() {
            row_order.push(row);
            write_varint(id.len() as u32, &mut meta_raw);
            meta_raw.extend_from_slice(id.as_bytes());
        }
    } else {
        cell_counts.reserve(nlist);
        match &engine.storage {
            Storage::RaBitQ4(rq) => {
                row_order.reserve(count);
                for cell_list in &rq.cells {
                    let mut live_in_cell = 0u32;
                    for local in 0..cell_list.len() {
                        let row = cell_list.row_at(local);
                        if let Some(id) = engine.ids.id_of(row as usize) {
                            row_order.push(row);
                            write_varint(id.len() as u32, &mut meta_raw);
                            meta_raw.extend_from_slice(id.as_bytes());
                            live_in_cell += 1;
                        }
                    }
                    cell_counts.push(live_in_cell);
                }
            }
            Storage::F32(_) | Storage::Sq8(_) => {
                row_order.reserve(count);
                for cell in 0..nlist {
                    let mut live_in_cell = 0u32;
                    engine.ivf.lists.for_each_row(cell, |row| {
                        if let Some(id) = engine.ids.id_of(row as usize) {
                            row_order.push(row);
                            write_varint(id.len() as u32, &mut meta_raw);
                            meta_raw.extend_from_slice(id.as_bytes());
                            live_in_cell += 1;
                        }
                    });
                    cell_counts.push(live_in_cell);
                }
            }
        }
        for &c_len in &cell_counts {
            write_varint(c_len, &mut meta_raw);
        }
    }

    // Selective LZ4 on low-entropy IDs + CSR lengths.
    let mut flags = 0u16;
    let meta_raw_len = meta_raw.len();
    let meta_stored: Vec<u8> = if compressed && meta_raw_len > 32 {
        let packed = lz4::compress(&meta_raw);
        if packed.len() < meta_raw_len {
            flags |= FLAG_V3_META_LZ4;
            packed
        } else {
            meta_raw
        }
    } else {
        meta_raw
    };

    // Estimate final output capacity to allocate ONE contiguous buffer.
    let centroids_bytes = engine.ivf.centroids.len() * 4;
    let vec_est = match &engine.storage {
        Storage::F32(_) => count.saturating_mul(dim).saturating_mul(4),
        Storage::Sq8(_) => count.saturating_mul(dim + 12),
        Storage::RaBitQ4(rq) => {
            rq.flat.memory_bytes()
                + rq.cells
                    .iter()
                    .map(RaBitQBlockList::memory_bytes)
                    .sum::<usize>()
        }
    };
    let mut out = Vec::with_capacity(
        HEADER_LEN + 48 + 8 + meta_stored.len() + centroids_bytes + vec_est + 64,
    );

    // Reserve 16-byte envelope header (patched in-place at the end).
    out.resize(HEADER_LEN, 0);

    // Fixed LVD3 body header (44 bytes).
    out.push(engine.distance.to_u8());
    out.push(quant.to_storage_u8());
    out.extend_from_slice(&0u16.to_le_bytes()); // reserved
    out.extend_from_slice(&dim_u32.to_le_bytes());
    out.extend_from_slice(&count_u32.to_le_bytes());
    out.extend_from_slice(&nlist_u32.to_le_bytes());
    out.extend_from_slice(&nprobe_u32.to_le_bytes());
    out.extend_from_slice(&rerank_m_u32.to_le_bytes());
    out.extend_from_slice(&patience_u32.to_le_bytes());
    out.extend_from_slice(&engine.distance_ratio_alpha.to_le_bytes());
    out.extend_from_slice(&engine.options.seed.to_le_bytes());

    // Section 1: Metadata (IDs + CSR cell counts).
    out.extend_from_slice(&(meta_raw_len as u32).to_le_bytes());
    out.extend_from_slice(&(meta_stored.len() as u32).to_le_bytes());
    out.extend_from_slice(&meta_stored);

    // Section 2: Centroids (`nlist * dim` f32 LE).
    write_floats(&engine.ivf.centroids, &mut out);

    // Section 3: Vector payload (quantization-specific).
    match &engine.storage {
        Storage::F32(store) => {
            if compressed && count > 0 && dim > 0 {
                let mut ordered = Vec::with_capacity(count * dim);
                for &row in &row_order {
                    ordered.extend_from_slice(store.row(row as usize));
                }
                let shuffled = byte_shuffle_f32(&ordered);
                let packed = lz4::compress(&shuffled);
                if packed.len() + 4 < shuffled.len() {
                    flags |= FLAG_V3_F32_SHUFFLE_LZ4;
                    out.extend_from_slice(&(packed.len() as u32).to_le_bytes());
                    out.extend_from_slice(&packed);
                } else {
                    write_floats(&ordered, &mut out);
                }
            } else {
                out.reserve(count.saturating_mul(dim).saturating_mul(4));
                for &row in &row_order {
                    write_floats(store.row(row as usize), &mut out);
                }
            }
        }
        Storage::Sq8(sq8) => {
            // Skip LZ4 on high-entropy i8 codes.
            let store = &sq8.store;
            out.reserve(count.saturating_mul(dim + 12));
            for &row in &row_order {
                let codes = store.row_codes(row as usize);
                // Safe reinterpretation of `&[i8]` as `&[u8]`: identical size/alignment.
                let bytes: &[u8] = bytemuck::cast_slice(codes);
                out.extend_from_slice(bytes);
            }
            for &row in &row_order {
                let m = store.row_meta(row as usize);
                out.extend_from_slice(&m.mid.to_le_bytes());
                out.extend_from_slice(&m.scale.to_le_bytes());
                out.extend_from_slice(&m.norm_sq.to_le_bytes());
            }
        }
        Storage::RaBitQ4(rq) => {
            // Skip LZ4 on high-entropy dual-plane RaBitQ4 codes.
            let write_block_list = |list: &RaBitQBlockList, out: &mut Vec<u8>| {
                out.extend_from_slice(list.plane0_slice());
                out.extend_from_slice(list.plane13_slice());
                out.reserve(list.len() * 12);
                for m in list.meta_slice() {
                    out.extend_from_slice(&m.f_add.to_le_bytes());
                    out.extend_from_slice(&m.scale_1bit.to_le_bytes());
                    out.extend_from_slice(&m.scale_4bit.to_le_bytes());
                }
            };

            if nlist == 0 {
                if engine.ids.dead() == 0 {
                    write_block_list(&rq.flat, &mut out);
                } else {
                    let mut next = 0u32;
                    let compacted = rq.flat.compact_with(|old| {
                        if engine.ids.is_live(old) {
                            let assigned = next;
                            next += 1;
                            Some(assigned)
                        } else {
                            None
                        }
                    });
                    write_block_list(&compacted, &mut out);
                }
            } else {
                let has_dead = engine.ids.dead() > 0;
                for cell_list in &rq.cells {
                    if !has_dead {
                        write_block_list(cell_list, &mut out);
                    } else {
                        let mut next = 0u32;
                        let compacted = cell_list.compact_with(|old| {
                            if engine.ids.is_live(old) {
                                let assigned = next;
                                next += 1;
                                Some(assigned)
                            } else {
                                None
                            }
                        });
                        write_block_list(&compacted, &mut out);
                    }
                }
            }
        }
    }

    // Section 4 (optional): Row-aligned TLV metadata payloads (LZ4 compressed).
    if !engine.meta.is_empty() {
        flags |= FLAG_V3_HAS_PAYLOADS;
        let payloads_raw = engine.meta.encode_rows_for_snapshot(&row_order);
        let payloads_raw_len = payloads_raw.len();
        let payloads_stored: Vec<u8> = if compressed && payloads_raw_len > 32 {
            let packed = lz4::compress(&payloads_raw);
            if packed.len() < payloads_raw_len {
                flags |= FLAG_V3_PAYLOADS_LZ4;
                packed
            } else {
                payloads_raw
            }
        } else {
            payloads_raw
        };
        out.extend_from_slice(&(payloads_raw_len as u32).to_le_bytes());
        out.extend_from_slice(&(payloads_stored.len() as u32).to_le_bytes());
        out.extend_from_slice(&payloads_stored);
    }

    let body_len = out.len() - HEADER_LEN;
    if body_len > max_raw_len() {
        return Err(EngineError::new(format!(
            "snapshot too large to serialise: {body_len} bytes (limit {})",
            max_raw_len()
        )));
    }

    // Patch 16-byte envelope header & CRC-32 in-place.
    out[0..4].copy_from_slice(&MAGIC_V3);
    out[4..6].copy_from_slice(&FORMAT_VERSION_V3.to_le_bytes());
    out[6..8].copy_from_slice(&flags.to_le_bytes());
    out[8..12].copy_from_slice(&(body_len as u32).to_le_bytes());
    let crc = envelope_crc(&out[0..12], &out[HEADER_LEN..]);
    out[12..16].copy_from_slice(&crc.to_le_bytes());

    Ok(out)
}

// ---------------------------------------------------------------------------
// Streaming LVD3 Reader
// ---------------------------------------------------------------------------

pub(crate) fn read_engine_v3(bytes: &[u8], options: IndexOptions) -> EngineResult<Engine> {
    let mut reader = Reader::new(bytes);

    let magic = reader.take(4)?;
    if magic != MAGIC_V3 {
        return Err(EngineError::corrupt(format!(
            "bad v3 magic: expected {MAGIC_V3:?}, found {magic:?}"
        )));
    }

    let version = reader.u16()?;
    if version != FORMAT_VERSION_V3 {
        return Err(EngineError::new(format!(
            "snapshot format version {version} is not supported by this build (expected {FORMAT_VERSION_V3})"
        )));
    }

    let flags = reader.u16()?;
    let body_len = reader.u32()? as u64;
    let expected_crc = reader.u32()?;

    if body_len > max_raw_len() as u64 {
        return Err(EngineError::corrupt(format!(
            "declared payload of {body_len} bytes exceeds the {} byte limit",
            max_raw_len()
        )));
    }

    // Zero-copy slice borrow of the body!
    let body = reader.take(reader.remaining())?;
    if body.len() as u64 != body_len {
        return Err(EngineError::corrupt(format!(
            "v3 payload is {} bytes but the header declares {body_len}",
            body.len()
        )));
    }

    let actual_crc = envelope_crc(bytes, body);
    if actual_crc != expected_crc {
        return Err(EngineError::corrupt(format!(
            "checksum mismatch: header says {expected_crc:#010x}, contents give {actual_crc:#010x}"
        )));
    }

    let mut r = Reader::new(body);
    let distance = Distance::from_u8(r.u8()?)
        .ok_or_else(|| EngineError::corrupt("unknown distance metric code"))?;
    let quant = Quantization::from_storage_u8(r.u8()?)
        .ok_or_else(|| EngineError::corrupt("unknown quantization code"))?;
    let _reserved = r.u16()?;
    let dim = r.u32()? as usize;
    let count = r.u32()? as usize;
    let nlist = r.u32()? as usize;
    let nprobe = r.u32()? as usize;
    let rerank_m = r.u32()? as usize;
    let patience_raw = r.u32()?;
    let patience = if patience_raw == u32::MAX {
        usize::MAX
    } else {
        patience_raw as usize
    };
    let alpha = r.f32()?;
    let seed = r.u64()?;

    if count > 0 && dim == 0 {
        return Err(EngineError::corrupt("vectors with zero dimension"));
    }

    // Section 1: Metadata (IDs + CSR cell counts).
    let meta_raw_len = r.u32()? as usize;
    let meta_stored_len = r.u32()? as usize;
    let meta_stored = r.take(meta_stored_len)?;
    let meta_owned: Vec<u8>;
    let meta_slice: &[u8] = if (flags & FLAG_V3_META_LZ4) != 0 {
        meta_owned = lz4::decompress(meta_stored, meta_raw_len)?;
        &meta_owned
    } else {
        if meta_stored_len != meta_raw_len {
            return Err(EngineError::corrupt(
                "uncompressed metadata length mismatch",
            ));
        }
        meta_stored
    };

    let mut mr = Reader::new(meta_slice);
    let mut ids = Vec::with_capacity(count.min(mr.remaining()));
    for _ in 0..count {
        let len = read_varint(&mut mr)? as usize;
        let str_bytes = mr.take(len)?;
        let s = std::str::from_utf8(str_bytes)
            .map_err(|_| EngineError::corrupt("id is not valid UTF-8"))?;
        ids.push(s.to_string());
    }

    let mut cell_counts: Vec<u32> = Vec::with_capacity(nlist.min(mr.remaining()));
    let mut ranges: Vec<(u32, u32)> = Vec::with_capacity(nlist.min(mr.remaining()));
    if nlist > 0 {
        let mut cursor = 0u64;
        for _ in 0..nlist {
            let c_len = read_varint(&mut mr)?;
            ranges.push((cursor as u32, c_len));
            cell_counts.push(c_len);
            cursor = cursor
                .checked_add(c_len as u64)
                .ok_or_else(|| EngineError::corrupt("CSR cell count overflow"))?;
        }
        if cursor != count as u64 {
            return Err(EngineError::corrupt(format!(
                "CSR cell counts sum to {cursor}, expected {count}"
            )));
        }
    }

    let id_map = IdMap::from_ids(ids);

    // Section 2: Centroids.
    let centroid_floats = (nlist as u64)
        .checked_mul(dim as u64)
        .ok_or_else(|| EngineError::corrupt("centroid count overflow"))?;
    if centroid_floats > MAX_RAW_LEN / 4 {
        return Err(EngineError::corrupt("centroid count exceeds limit"));
    }
    let centroids = r.floats(centroid_floats as usize)?;
    if centroids.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::corrupt("centroids contain NaN or infinity"));
    }

    // Section 3: Vector payload.
    let storage = match quant {
        Quantization::None | Quantization::Auto => {
            let elements = (count as u64)
                .checked_mul(dim as u64)
                .ok_or_else(|| EngineError::corrupt("count × dim overflow"))?;
            if elements > MAX_RAW_LEN / 4 {
                return Err(EngineError::corrupt("vector count × dim exceeds limit"));
            }
            let elements = elements as usize;
            let data = if (flags & FLAG_V3_F32_SHUFFLE_LZ4) != 0 {
                let packed_len = r.u32()? as usize;
                let packed = r.take(packed_len)?;
                let raw_bytes = elements
                    .checked_mul(4)
                    .ok_or_else(|| EngineError::corrupt("f32 byte length overflow"))?;
                let shuffled = lz4::decompress(packed, raw_bytes)?;
                byte_unshuffle_f32(&shuffled, elements)?
            } else {
                r.floats(elements)?
            };
            if data.iter().any(|v| !v.is_finite()) {
                return Err(EngineError::corrupt("vector data contains NaN or infinity"));
            }
            Storage::F32(VectorStore::from_flat(dim, data))
        }
        Quantization::Sq8 => {
            let code_len = (count as u64)
                .checked_mul(dim as u64)
                .ok_or_else(|| EngineError::corrupt("sq8 code size overflow"))?;
            if code_len > max_raw_len() as u64 {
                return Err(EngineError::corrupt("sq8 code size exceeds limit"));
            }
            let code_bytes = r.take(code_len as usize)?;
            let codes: Vec<i8> = bytemuck::cast_slice(code_bytes).to_vec();

            let mut meta = Vec::with_capacity(count);
            for _ in 0..count {
                let mid = r.f32()?;
                let scale = r.f32()?;
                let norm_sq = r.f32()?;
                if !mid.is_finite() || !scale.is_finite() || !norm_sq.is_finite() {
                    return Err(EngineError::corrupt(
                        "sq8 metadata contains NaN or infinity",
                    ));
                }
                meta.push(Sq8Meta {
                    mid,
                    scale,
                    norm_sq,
                });
            }
            Storage::Sq8(Sq8Storage::from_store(
                dim,
                seed,
                Sq8Store::from_raw(dim, codes, meta),
            ))
        }
        Quantization::RaBitQ4 => {
            let groups = dim.div_ceil(4);
            let low3_per_vec = dim.div_ceil(8) * 3;
            let read_block_list =
                |r: &mut Reader<'_>, len: usize, base_row: u32| -> EngineResult<RaBitQBlockList> {
                    let blocks = len.div_ceil(FASTSCAN_BLOCK);
                    let plane0_len = blocks
                        .checked_mul(groups)
                        .and_then(|v| v.checked_mul(16))
                        .ok_or_else(|| EngineError::corrupt("rabitq plane0 size overflow"))?;
                    let plane13_len = len
                        .checked_mul(low3_per_vec)
                        .ok_or_else(|| EngineError::corrupt("rabitq plane13 size overflow"))?;

                    let plane0 = r.take(plane0_len)?.to_vec();
                    let plane13 = r.take(plane13_len)?.to_vec();
                    let mut meta = Vec::with_capacity(len);
                    for _ in 0..len {
                        let f_add = r.f32()?;
                        let scale_1bit = r.f32()?;
                        let scale_4bit = r.f32()?;
                        if !f_add.is_finite() || !scale_1bit.is_finite() || !scale_4bit.is_finite()
                        {
                            return Err(EngineError::corrupt(
                                "rabitq metadata contains NaN or infinity",
                            ));
                        }
                        meta.push(RaBitQMeta {
                            f_add,
                            scale_1bit,
                            scale_4bit,
                        });
                    }
                    Ok(RaBitQBlockList::from_raw(
                        dim, len, base_row, plane0, plane13, meta,
                    ))
                };

            let rotator = Rotator::new(dim, seed);
            if nlist == 0 {
                let flat = read_block_list(&mut r, count, 0)?;
                Storage::RaBitQ4(RaBitQStorage {
                    rotator,
                    rot_centroids: Vec::new(),
                    flat,
                    cells: Vec::new(),
                    slots: count,
                })
            } else {
                let mut cells = Vec::with_capacity(nlist);
                for (cell, &c_len) in cell_counts.iter().enumerate() {
                    let base_row = ranges[cell].0;
                    cells.push(read_block_list(&mut r, c_len as usize, base_row)?);
                }
                Storage::RaBitQ4(RaBitQStorage {
                    rotator,
                    rot_centroids: Vec::new(),
                    flat: RaBitQBlockList::new(dim),
                    cells,
                    slots: count,
                })
            }
        }
    };

    // Section 4 (optional): Row-aligned TLV metadata payloads.
    let meta = if (flags & FLAG_V3_HAS_PAYLOADS) != 0 {
        let payloads_raw_len = r.u32()? as usize;
        let payloads_stored_len = r.u32()? as usize;
        let payloads_stored = r.take(payloads_stored_len)?;
        let payloads_owned: Vec<u8>;
        let payloads_slice: &[u8] = if (flags & FLAG_V3_PAYLOADS_LZ4) != 0 {
            payloads_owned = lz4::decompress(payloads_stored, payloads_raw_len)?;
            &payloads_owned
        } else {
            if payloads_stored_len != payloads_raw_len {
                return Err(EngineError::corrupt(
                    "uncompressed payload metadata length mismatch",
                ));
            }
            payloads_stored
        };
        MetaStore::decode_rows_from_snapshot(payloads_slice, count)?
    } else {
        MetaStore::with_slots(count)
    };

    let ivf = if nlist > 0 {
        Ivf {
            centroids,
            sq8_centroids: Sq8Store::default(),
            lists: CellLists::from_ranges(ranges),
            radii: OnceLock::new(),
        }
    } else {
        Ivf::default()
    };

    Ok(Engine::from_v3_parts(
        options, distance, dim, id_map, meta, storage, ivf, nprobe, rerank_m, alpha, patience, seed,
    ))
}

// ---------------------------------------------------------------------------
// Streaming LVD2 Writer (zero Snapshot clone for F32 Engine)
// ---------------------------------------------------------------------------

pub(crate) fn write_engine_v2(engine: &Engine, compressed: bool) -> EngineResult<Vec<u8>> {
    let Storage::F32(ref store) = engine.storage else {
        return write(&engine.to_snapshot(), compressed);
    };

    let dim = engine.dim;
    let count = engine.ids.len();
    let nlist = engine.ivf.nlist();

    // Estimate payload bytes accurately for single allocation.
    let id_bytes: usize = engine.ids.entries().map(|(_, id)| id.len() + 4).sum();
    let list_bytes = nlist * 4 + count * 4;
    let pq_bytes = if engine.pq.is_empty() {
        5
    } else {
        1 + 12 + engine.pq.codebooks.len() * 4 + 4 + count * engine.pq.m
    };
    let payload_est = 10
        + count * dim * 4
        + count * 4
        + id_bytes
        + 8
        + engine.ivf.centroids.len() * 4
        + list_bytes
        + pq_bytes;

    let write_body = |out: &mut Vec<u8>| {
        out.push(engine.distance.to_u8());
        out.push(0);
        out.extend_from_slice(&(dim as u32).to_le_bytes());
        out.extend_from_slice(&(count as u32).to_le_bytes());

        // Live f32 vectors directly from VectorStore.
        out.reserve(count * dim * 4);
        for (row, _) in engine.ids.entries() {
            write_floats(store.row(row as usize), out);
        }

        // Cached squared norms (computed on the fly, zero Vec<f32> allocation).
        out.reserve(count * 4);
        for (row, _) in engine.ids.entries() {
            let norm = simd::norm_sq(store.row(row as usize));
            out.extend_from_slice(&norm.to_le_bytes());
        }

        // Live IDs directly from IdMap.
        for (_, id) in engine.ids.entries() {
            out.extend_from_slice(&(id.len() as u32).to_le_bytes());
            out.extend_from_slice(id.as_bytes());
        }

        out.extend_from_slice(&(nlist as u32).to_le_bytes());
        out.extend_from_slice(&(engine.nprobe as u32).to_le_bytes());
        write_floats(&engine.ivf.centroids, out);

        // Lists: fast path when no tombstones exist (identity mapping!).
        if engine.ids.dead() == 0 {
            for cell in 0..nlist {
                let len = engine.ivf.lists.cell_len(cell);
                out.extend_from_slice(&(len as u32).to_le_bytes());
                engine.ivf.lists.for_each_row(cell, |row| {
                    out.extend_from_slice(&row.to_le_bytes());
                });
            }
        } else {
            let mut remap: Vec<Option<u32>> = vec![None; store.rows()];
            for (dense, (row, _)) in engine.ids.entries().enumerate() {
                if let Some(slot) = remap.get_mut(row as usize) {
                    *slot = Some(dense as u32);
                }
            }
            for cell in 0..nlist {
                let len_pos = out.len();
                out.extend_from_slice(&0u32.to_le_bytes());
                let mut written = 0u32;
                engine.ivf.lists.for_each_row(cell, |row| {
                    if let Some(mapped) = remap.get(row as usize).copied().flatten() {
                        out.extend_from_slice(&mapped.to_le_bytes());
                        written += 1;
                    }
                });
                out[len_pos..len_pos + 4].copy_from_slice(&written.to_le_bytes());
            }
        }

        if engine.pq.is_empty() {
            out.push(0);
            out.extend_from_slice(&0u32.to_le_bytes());
        } else {
            out.push(1);
            out.extend_from_slice(&(engine.pq.m as u32).to_le_bytes());
            out.extend_from_slice(&(engine.pq.ksub as u32).to_le_bytes());
            out.extend_from_slice(&(engine.pq.subvector_dim as u32).to_le_bytes());
            write_floats(&engine.pq.codebooks, out);
            let code_len = count * engine.pq.m;
            out.extend_from_slice(&(code_len as u32).to_le_bytes());
            for (row, _) in engine.ids.entries() {
                let start = row as usize * engine.pq.m;
                if let Some(slice) = engine.codes.get(start..start + engine.pq.m) {
                    out.extend_from_slice(slice);
                } else {
                    out.resize(out.len() + engine.pq.m, 0);
                }
            }
        }
    };

    if !compressed {
        // True single-buffer streaming write!
        let mut out = Vec::with_capacity(HEADER_LEN + payload_est);
        out.resize(HEADER_LEN, 0);
        write_body(&mut out);

        let raw_len = out.len() - HEADER_LEN;
        if raw_len > max_raw_len() {
            return Err(EngineError::new(format!(
                "snapshot too large to serialise: {raw_len} bytes (limit {})",
                max_raw_len()
            )));
        }

        out[0..4].copy_from_slice(&MAGIC);
        out[4..6].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        out[6..8].copy_from_slice(&0u16.to_le_bytes());
        out[8..12].copy_from_slice(&(raw_len as u32).to_le_bytes());
        let crc = envelope_crc(&out[0..12], &out[HEADER_LEN..]);
        out[12..16].copy_from_slice(&crc.to_le_bytes());
        return Ok(out);
    }

    let mut payload = Vec::with_capacity(payload_est);
    write_body(&mut payload);

    let raw_len = payload.len();
    if raw_len > max_raw_len() {
        return Err(EngineError::new(format!(
            "snapshot too large to serialise: {raw_len} bytes (limit {})",
            max_raw_len()
        )));
    }

    let packed = lz4::compress(&payload);
    let (flags, stored) = if packed.len() < raw_len {
        (FLAG_COMPRESSED, packed)
    } else {
        (0, payload)
    };

    let mut out = Vec::with_capacity(HEADER_LEN + stored.len());
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&(raw_len as u32).to_le_bytes());
    let crc = envelope_crc(&out, &stored);
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&stored);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Public LVD2 Snapshot Writer
// ---------------------------------------------------------------------------

/// Serialise a legacy `LVD2` [`Snapshot`].
pub fn write(snapshot: &Snapshot, compressed: bool) -> EngineResult<Vec<u8>> {
    let mut payload = Vec::with_capacity(estimate_payload_len(snapshot));
    write_payload(snapshot, &mut payload);

    let raw_len = payload.len();
    if raw_len > max_raw_len() {
        return Err(EngineError::new(format!(
            "snapshot too large to serialise: {raw_len} bytes (limit {})",
            max_raw_len()
        )));
    }

    let (flags, stored): (u16, Vec<u8>) = if compressed {
        let packed = lz4::compress(&payload);
        if packed.len() < raw_len {
            (FLAG_COMPRESSED, packed)
        } else {
            (0, payload)
        }
    } else {
        (0, payload)
    };

    let mut out = Vec::with_capacity(HEADER_LEN + stored.len());
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&(raw_len as u32).to_le_bytes());
    let crc = envelope_crc(&out, &stored);
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&stored);

    Ok(out)
}

fn write_payload(snapshot: &Snapshot, out: &mut Vec<u8>) {
    out.push(snapshot.distance.to_u8());
    out.push(0);
    out.extend_from_slice(&snapshot.dim.to_le_bytes());
    out.extend_from_slice(&snapshot.count.to_le_bytes());

    write_floats(&snapshot.data, out);
    let count = snapshot.count as usize;
    if snapshot.cache.len() == count {
        write_floats(&snapshot.cache, out);
    } else {
        let dim = snapshot.dim as usize;
        out.reserve(count * 4);
        for row in 0..count {
            let norm = snapshot
                .data
                .get(row * dim..row * dim + dim)
                .map_or(0.0, crate::engine::simd::norm_sq);
            out.extend_from_slice(&norm.to_le_bytes());
        }
    }

    for id in &snapshot.ids {
        out.extend_from_slice(&(id.len() as u32).to_le_bytes());
        out.extend_from_slice(id.as_bytes());
    }

    out.extend_from_slice(&snapshot.nlist.to_le_bytes());
    out.extend_from_slice(&snapshot.nprobe.to_le_bytes());
    write_floats(&snapshot.centroids, out);

    for list in &snapshot.lists {
        out.extend_from_slice(&(list.len() as u32).to_le_bytes());
        for &row in list {
            out.extend_from_slice(&row.to_le_bytes());
        }
    }

    match &snapshot.pq {
        Some(pq) => {
            out.push(1);
            out.extend_from_slice(&pq.m.to_le_bytes());
            out.extend_from_slice(&pq.ksub.to_le_bytes());
            out.extend_from_slice(&pq.subvector_dim.to_le_bytes());
            write_floats(&pq.codebooks, out);
            out.extend_from_slice(&(snapshot.codes.len() as u32).to_le_bytes());
            out.extend_from_slice(&snapshot.codes);
        }
        None => {
            out.push(0);
            out.extend_from_slice(&0u32.to_le_bytes());
        }
    }
}

#[inline]
fn write_floats(values: &[f32], out: &mut Vec<u8>) {
    out.reserve(values.len() * 4);
    for &value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

fn estimate_payload_len(snapshot: &Snapshot) -> usize {
    let floats = snapshot.data.len()
        + snapshot.count as usize
        + snapshot.centroids.len()
        + snapshot.pq.as_ref().map_or(0, |pq| pq.codebooks.len());

    let id_bytes: usize = snapshot.ids.iter().map(|id| id.len() + 4).sum();
    let list_bytes: usize = snapshot.lists.iter().map(|l| l.len() * 4 + 4).sum();

    floats * 4 + id_bytes + list_bytes + snapshot.codes.len() + 64
}

// ---------------------------------------------------------------------------
// Reading (LVD2 + Legacy)
// ---------------------------------------------------------------------------

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn take(&mut self, len: usize) -> EngineResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| EngineError::corrupt("offset overflow"))?;

        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| EngineError::corrupt("truncated payload"))?;

        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> EngineResult<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> EngineResult<u16> {
        let bytes = self.take(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn u32(&mut self) -> EngineResult<u32> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn u64(&mut self) -> EngineResult<u64> {
        let bytes = self.take(8)?;
        Ok(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    fn f32(&mut self) -> EngineResult<f32> {
        let bytes = self.take(4)?;
        Ok(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn floats(&mut self, count: usize) -> EngineResult<Vec<f32>> {
        let bytes = count
            .checked_mul(4)
            .ok_or_else(|| EngineError::corrupt("float count overflow"))?;

        let slice = self.take(bytes)?;
        let mut out = Vec::with_capacity(count);
        for chunk in slice.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    fn string(&mut self) -> EngineResult<String> {
        let len = self.u32()? as usize;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| EngineError::corrupt("id is not valid UTF-8"))
    }
}

/// Parse a snapshot in the `LVD2` (or legacy gzip) format.
pub fn read(bytes: &[u8]) -> EngineResult<Snapshot> {
    read_inner(bytes, true)
}

pub(crate) fn read_without_cache(bytes: &[u8]) -> EngineResult<Snapshot> {
    read_inner(bytes, false)
}

fn read_inner(bytes: &[u8], keep_cache: bool) -> EngineResult<Snapshot> {
    let mut reader = Reader::new(bytes);

    let magic = reader.take(4)?;
    if magic != MAGIC {
        if looks_like_gzip(bytes) {
            return read_legacy(bytes);
        }
        return Err(EngineError::corrupt(format!(
            "bad magic: expected {MAGIC:?}, found {magic:?}"
        )));
    }

    let version = reader.u16()?;
    if version != FORMAT_VERSION {
        return Err(EngineError::new(format!(
            "snapshot format version {version} is not supported by this build (expected {FORMAT_VERSION})"
        )));
    }

    let flags = reader.u16()?;
    let raw_len = reader.u32()? as u64;
    let expected_crc = reader.u32()?;

    if raw_len > max_raw_len() as u64 {
        return Err(EngineError::corrupt(format!(
            "declared payload of {raw_len} bytes exceeds the {} byte limit",
            max_raw_len()
        )));
    }
    let raw_len = raw_len as usize;

    let stored = reader.take(reader.remaining())?;

    let actual_crc = envelope_crc(bytes, stored);
    if actual_crc != expected_crc {
        return Err(EngineError::corrupt(format!(
            "checksum mismatch: header says {expected_crc:#010x}, contents give {actual_crc:#010x}"
        )));
    }

    let decompressed: Vec<u8>;
    let payload: &[u8] = if flags & FLAG_COMPRESSED != 0 {
        decompressed = lz4::decompress(stored, raw_len)?;
        &decompressed
    } else {
        if stored.len() != raw_len {
            return Err(EngineError::corrupt(format!(
                "uncompressed payload is {} bytes but the header declares {raw_len}",
                stored.len()
            )));
        }
        // Zero-copy slice borrow when uncompressed!
        stored
    };

    read_payload(payload, keep_cache)
}

fn read_payload(payload: &[u8], keep_cache: bool) -> EngineResult<Snapshot> {
    let mut reader = Reader::new(payload);

    let distance = Distance::from_u8(reader.u8()?)
        .ok_or_else(|| EngineError::corrupt("unknown distance metric code"))?;
    let _padding = reader.u8()?;
    let dim = reader.u32()?;
    let count = reader.u32()?;

    let elements = (count as u64)
        .checked_mul(dim as u64)
        .ok_or_else(|| EngineError::corrupt("count × dim overflow"))?;

    if elements > MAX_RAW_LEN / 4 || elements > max_raw_len() as u64 / 4 {
        return Err(EngineError::corrupt(
            "vector count × dimension is implausible",
        ));
    }
    let elements = elements as usize;

    let data = reader.floats(elements)?;
    let cache = if keep_cache {
        reader.floats(count as usize)?
    } else {
        let skip = (count as usize)
            .checked_mul(4)
            .ok_or_else(|| EngineError::corrupt("cache count overflow"))?;
        let _ = reader.take(skip)?;
        Vec::new()
    };

    let mut ids = Vec::with_capacity((count as usize).min(reader.remaining() / 4));
    for _ in 0..count {
        ids.push(reader.string()?);
    }

    let nlist = reader.u32()?;
    let nprobe = reader.u32()?;

    let centroids = reader.floats(
        (nlist as usize)
            .checked_mul(dim as usize)
            .ok_or_else(|| EngineError::corrupt("centroid count overflow"))?,
    )?;

    let mut lists = Vec::with_capacity((nlist as usize).min(reader.remaining() / 4));
    for _ in 0..nlist {
        let len = reader.u32()? as usize;
        if len > count as usize {
            return Err(EngineError::corrupt(format!(
                "list length {len} exceeds the vector count {count}"
            )));
        }

        let mut list = Vec::with_capacity(len);
        for _ in 0..len {
            let row = reader.u32()?;
            if row >= count {
                return Err(EngineError::corrupt(format!(
                    "list references row {row}, but only {count} exist"
                )));
            }
            list.push(row);
        }
        lists.push(list);
    }

    let has_pq = reader.u8()? != 0;
    let pq = if has_pq {
        let m = reader.u32()?;
        let ksub = reader.u32()?;
        let subvector_dim = reader.u32()?;

        if m as usize > dim.max(1) as usize {
            return Err(EngineError::corrupt(
                "PQ subquantizer count exceeds the dimension",
            ));
        }
        if !(1..=256).contains(&ksub) || subvector_dim == 0 {
            return Err(EngineError::corrupt(format!(
                "PQ shape ksub={ksub} subvector_dim={subvector_dim} is invalid"
            )));
        }

        let codebook_len = (m as usize)
            .checked_mul(ksub as usize)
            .and_then(|v| v.checked_mul(subvector_dim as usize))
            .ok_or_else(|| EngineError::corrupt("codebook size overflow"))?;

        let codebooks = reader.floats(codebook_len)?;
        let code_len = reader.u32()? as usize;

        let expected_codes = (count as u64) * (m as u64);
        if code_len as u64 != expected_codes {
            return Err(EngineError::corrupt(format!(
                "code buffer is {code_len} bytes, expected {expected_codes}"
            )));
        }

        let codes = reader.take(code_len)?.to_vec();

        Some(PqSnapshot {
            m,
            ksub,
            subvector_dim,
            codebooks,
        })
        .map(|pq| (pq, codes))
    } else {
        let _reserved = reader.u32()?;
        None
    };

    let (pq, codes) = match pq {
        Some((pq, codes)) => (Some(pq), codes),
        None => (None, Vec::new()),
    };

    Ok(Snapshot {
        distance,
        dim,
        count,
        data,
        cache,
        ids,
        nlist,
        nprobe,
        centroids,
        lists,
        pq,
        codes,
    })
}

fn looks_like_gzip(bytes: &[u8]) -> bool {
    bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b
}

// ---------------------------------------------------------------------------
// Legacy (≤ 0.0.12) import
// ---------------------------------------------------------------------------

#[allow(dead_code)]
mod legacy {
    use serde::Deserialize;
    use std::collections::HashMap;

    #[derive(Debug, Deserialize)]
    pub enum LegacyDistance {
        Euclidean,
        Cosine,
        DotProduct,
    }

    #[derive(Debug, Deserialize)]
    pub struct LegacyVectorData {
        pub vector: Vec<f32>,
        pub cache_attr: f32,
    }

    #[derive(Debug, Deserialize)]
    pub struct LegacyProductQuantizer {
        pub m: usize,
        pub ksub: usize,
        pub subvector_dim: usize,
        pub codebooks: Vec<Vec<Vec<f32>>>,
    }

    #[derive(Debug, Deserialize)]
    pub struct LegacyIndex {
        pub embeddings: Vec<LegacyVectorData>,
        pub hash: HashMap<u64, usize>,
        pub ids: Vec<String>,
        pub distance: LegacyDistance,
        pub dimension: usize,
        pub nlist: usize,
        pub nprobe: usize,
        pub coarse_centroids: Vec<Vec<f32>>,
        pub coarse_assignments: Vec<usize>,
        pub lists: Vec<Vec<usize>>,
        pub pq: LegacyProductQuantizer,
        pub codes: Vec<Vec<u8>>,
    }

    #[derive(Debug, Deserialize)]
    pub struct LegacyIndexPreIvf {
        pub embeddings: Vec<LegacyVectorData>,
        pub hash: HashMap<u64, usize>,
        pub ids: Vec<String>,
        pub distance: LegacyDistance,
        pub dimension: usize,
    }
}

pub fn read_legacy(bytes: &[u8]) -> EngineResult<Snapshot> {
    let raw = inflate_capped(bytes, LEGACY_LIMIT)?;

    if let Ok(index) = bincode::deserialize::<legacy::LegacyIndex>(&raw) {
        return convert_legacy(
            index.embeddings,
            index.ids,
            &index.distance,
            index.dimension,
        );
    }

    if let Ok(index) = bincode::deserialize::<legacy::LegacyIndexPreIvf>(&raw) {
        return convert_legacy(
            index.embeddings,
            index.ids,
            &index.distance,
            index.dimension,
        );
    }

    Err(EngineError::corrupt(
        "legacy snapshot did not match any known pre-0.1 layout",
    ))
}

const LEGACY_LIMIT: u64 = 1 << 30;

fn inflate_capped(bytes: &[u8], limit: u64) -> EngineResult<Vec<u8>> {
    use std::io::Read;

    let mut decoder = flate2::read::GzDecoder::new(bytes).take(limit.saturating_add(1));
    let mut raw = Vec::new();
    decoder
        .read_to_end(&mut raw)
        .map_err(|error| EngineError::corrupt(format!("legacy gzip: {error}")))?;

    if raw.len() as u64 > limit {
        return Err(EngineError::corrupt(format!(
            "legacy snapshot inflates past {limit} bytes; refusing to import"
        )));
    }
    Ok(raw)
}

fn legacy_distance(distance: &legacy::LegacyDistance) -> Distance {
    match distance {
        legacy::LegacyDistance::Euclidean => Distance::Euclidean,
        legacy::LegacyDistance::Cosine => Distance::Cosine,
        legacy::LegacyDistance::DotProduct => Distance::DotProduct,
    }
}

fn convert_legacy(
    embeddings: Vec<legacy::LegacyVectorData>,
    ids: Vec<String>,
    distance: &legacy::LegacyDistance,
    dimension: usize,
) -> EngineResult<Snapshot> {
    let count = embeddings.len();

    if ids.len() != count {
        return Err(EngineError::corrupt(format!(
            "legacy snapshot has {} ids for {count} vectors",
            ids.len()
        )));
    }
    if let Some(bad) = embeddings.iter().find(|e| e.vector.len() != dimension) {
        return Err(EngineError::corrupt(format!(
            "legacy snapshot declares dimension {dimension} but holds a vector of length {}",
            bad.vector.len()
        )));
    }
    let dim = u32::try_from(dimension)
        .map_err(|_| EngineError::corrupt("legacy dimension does not fit in 32 bits"))?;
    let count_u32 = u32::try_from(count)
        .map_err(|_| EngineError::corrupt("legacy vector count does not fit in 32 bits"))?;

    let total: usize = embeddings.iter().map(|e| e.vector.len()).sum();
    let mut data = Vec::with_capacity(total);
    let mut cache = Vec::with_capacity(count);
    for embedding in &embeddings {
        data.extend_from_slice(&embedding.vector);
        cache.push(embedding.cache_attr);
    }

    Ok(Snapshot {
        distance: legacy_distance(distance),
        dim,
        count: count_u32,
        data,
        cache,
        ids,
        nlist: 0,
        nprobe: 0,
        centroids: Vec::new(),
        lists: Vec::new(),
        pq: None,
        codes: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Snapshot {
        Snapshot {
            distance: Distance::Cosine,
            dim: 3,
            count: 2,
            data: vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            cache: vec![0.14, 0.77],
            ids: vec!["cat".to_string(), "dog".to_string()],
            nlist: 1,
            nprobe: 1,
            centroids: vec![0.25, 0.35, 0.45],
            lists: vec![vec![0, 1]],
            pq: None,
            codes: Vec::new(),
        }
    }

    fn sample_with_pq() -> Snapshot {
        Snapshot {
            pq: Some(PqSnapshot {
                m: 3,
                ksub: 2,
                subvector_dim: 1,
                codebooks: vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            }),
            codes: vec![0, 1, 0, 1, 1, 0],
            ..sample()
        }
    }

    #[test]
    fn round_trips_both_modes() {
        for compressed in [false, true] {
            for snapshot in [sample(), sample_with_pq()] {
                let bytes = write(&snapshot, compressed).expect("write");
                let restored = read(&bytes).expect("read");

                assert_eq!(restored.distance, snapshot.distance);
                assert_eq!(restored.dim, snapshot.dim);
                assert_eq!(restored.count, snapshot.count);
                assert_eq!(restored.data, snapshot.data);
                assert_eq!(restored.cache, snapshot.cache);
                assert_eq!(restored.ids, snapshot.ids);
                assert_eq!(restored.lists, snapshot.lists);
                assert_eq!(restored.codes, snapshot.codes);
                assert_eq!(
                    restored.pq.as_ref().map(|p| p.codebooks.clone()),
                    snapshot.pq.as_ref().map(|p| p.codebooks.clone())
                );
            }
        }
    }

    #[test]
    fn empty_snapshot_round_trips() {
        let snapshot = Snapshot::default();
        let bytes = write(&snapshot, true).expect("write");
        let restored = read(&bytes).expect("read");
        assert_eq!(restored.count, 0);
        assert!(restored.ids.is_empty());
        assert!(restored.data.is_empty());
    }

    #[test]
    fn detects_corruption() {
        let bytes = write(&sample(), true).expect("write");

        let mut corrupted = bytes.clone();
        let last = corrupted.len() - 1;
        corrupted[last] ^= 0xFF;
        assert!(read(&corrupted).is_err());

        for cut in [0usize, 1, 7, 15, 17, bytes.len() / 2] {
            assert!(read(&bytes[..cut]).is_err());
        }

        assert!(read(b"not a snapshot at all, definitely").is_err());
        assert!(read(&[]).is_err());
    }

    #[test]
    fn rejects_wrong_version() {
        let mut bytes = write(&sample(), false).expect("write");
        bytes[4] = 99;
        bytes[5] = 0;
        let error = read(&bytes).expect_err("version check");
        assert!(error.message.contains("not supported"));
    }

    fn envelope(flags: u16, raw_len: u32, stored: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&MAGIC);
        bytes.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        bytes.extend_from_slice(&flags.to_le_bytes());
        bytes.extend_from_slice(&raw_len.to_le_bytes());
        let crc = envelope_crc(&bytes, stored);
        bytes.extend_from_slice(&crc.to_le_bytes());
        bytes.extend_from_slice(stored);
        bytes
    }

    #[test]
    fn rejects_implausible_lengths() {
        for stored in [&[][..], &[0x10, b'x'][..], &[0u8; 16][..]] {
            for raw_len in [u32::MAX, 1 << 31, 1 << 30] {
                let bytes = envelope(FLAG_COMPRESSED, raw_len, stored);
                assert!(read(&bytes).is_err());
                let bytes = envelope(0, raw_len, stored);
                assert!(read(&bytes).is_err());
            }
        }
    }

    #[test]
    fn header_fields_are_checksummed() {
        let good = write(&sample(), true).expect("write");
        for offset in 4..16 {
            let mut bad = good.clone();
            bad[offset] ^= 0x01;
            assert!(read(&bad).is_err());
        }
    }

    #[test]
    fn hostile_counts_do_not_allocate() {
        let mut payload = vec![0u8, 0];
        payload.extend_from_slice(&0u32.to_le_bytes());
        payload.extend_from_slice(&0u32.to_le_bytes());
        payload.extend_from_slice(&u32::MAX.to_le_bytes());
        payload.extend_from_slice(&0u32.to_le_bytes());
        let bytes = envelope(0, payload.len() as u32, &payload);
        assert!(read(&bytes).is_err());

        let mut snapshot = sample_with_pq();
        snapshot.pq = Some(PqSnapshot {
            m: 1,
            ksub: u32::MAX,
            subvector_dim: 0,
            codebooks: Vec::new(),
        });
        snapshot.codes = vec![0, 0];
        let bytes = write(&snapshot, false).expect("write");
        assert!(read(&bytes).is_err());
    }

    #[test]
    fn more_cells_than_rows_round_trips() {
        let snapshot = Snapshot {
            nlist: 4,
            centroids: vec![0.0; 12],
            lists: vec![vec![0, 1], Vec::new(), Vec::new(), Vec::new()],
            ..sample()
        };
        let restored = read(&write(&snapshot, true).expect("write")).expect("read");
        assert_eq!(restored.nlist, 4);
        assert_eq!(restored.lists, snapshot.lists);
    }

    #[test]
    fn sniffing_helpers() {
        let bytes = write(&sample(), true).expect("write");
        assert!(is_snapshot(&bytes));
        assert_eq!(snapshot_version(&bytes), FORMAT_VERSION);
        assert!(is_snapshot(&[0x1f, 0x8b, 0x08]));
        assert_eq!(snapshot_version(&[0x1f, 0x8b, 0x08]), 1);
        assert!(!is_snapshot(b"nope"));
        assert_eq!(snapshot_version(&[]), 0);
    }

    #[test]
    fn lvd3_round_trips_all_quantization_modes() {
        let dim = 64usize;
        let count = 400usize;
        let mut s = 0x1234_5678u64;
        let data: Vec<Vec<f32>> = (0..count)
            .map(|_| {
                (0..dim)
                    .map(|_| {
                        s ^= s << 13;
                        s ^= s >> 7;
                        s ^= s << 17;
                        ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
                    })
                    .collect()
            })
            .collect();
        let ids: Vec<String> = (0..count).map(|i| format!("doc-{i}")).collect();

        for quant in [Quantization::None, Quantization::Sq8, Quantization::RaBitQ4] {
            let engine = Engine::build(
                &data,
                &ids,
                IndexOptions {
                    distance: Distance::Cosine,
                    ivf_threshold: 128,
                    quantization: quant,
                    ..Default::default()
                },
            )
            .expect("build");

            for compressed in [false, true] {
                let bytes = engine.serialize_v3(compressed).expect("serialize_v3");
                assert!(is_snapshot(&bytes));
                assert_eq!(snapshot_version(&bytes), 3);

                let restored = load_engine(&bytes, IndexOptions::default()).expect("load v3");
                assert_eq!(restored.len(), engine.len());
                assert_eq!(restored.dim(), engine.dim());
                assert_eq!(restored.distance(), engine.distance());
                assert_eq!(restored.quantization(), engine.quantization());

                for q_idx in [0usize, 17, 250, 399] {
                    assert_eq!(
                        engine.search(&data[q_idx], 10).expect("search").neighbors,
                        restored.search(&data[q_idx], 10).expect("search").neighbors,
                        "quant={quant:?} compressed={compressed} q={q_idx}"
                    );
                }

                // Corruption detection on LVD3.
                let mut flipped = bytes.clone();
                let mid = flipped.len() / 2;
                flipped[mid] ^= 0xFF;
                assert!(load_engine(&flipped, IndexOptions::default()).is_err());
                assert!(load_engine(&bytes[..bytes.len() - 1], IndexOptions::default()).is_err());
            }
        }
    }

    mod old {
        use serde::Serialize;
        use std::collections::HashMap;

        #[derive(Serialize)]
        #[allow(dead_code)]
        pub enum Distance {
            Euclidean,
            Cosine,
            DotProduct,
        }

        #[derive(Serialize)]
        pub struct VectorData {
            pub vector: Vec<f32>,
            pub cache_attr: f32,
        }

        #[derive(Serialize, Default)]
        pub struct ProductQuantizer {
            pub m: usize,
            pub ksub: usize,
            pub subvector_dim: usize,
            pub codebooks: Vec<Vec<Vec<f32>>>,
        }

        #[derive(Serialize)]
        pub struct Index {
            pub embeddings: Vec<VectorData>,
            pub hash: HashMap<u64, usize>,
            pub ids: Vec<String>,
            pub distance: Distance,
            pub dimension: usize,
            pub nlist: usize,
            pub nprobe: usize,
            pub coarse_centroids: Vec<Vec<f32>>,
            pub coarse_assignments: Vec<usize>,
            pub lists: Vec<Vec<usize>>,
            pub pq: ProductQuantizer,
            pub codes: Vec<Vec<u8>>,
        }
    }

    fn gzip(raw: &[u8]) -> Vec<u8> {
        use std::io::Write;
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(raw).expect("gzip write");
        encoder.finish().expect("gzip finish")
    }

    fn old_index(vectors: Vec<Vec<f32>>, ids: Vec<&str>, dimension: usize) -> old::Index {
        let centroid = vec![0.0; vectors.first().map_or(0, Vec::len)];
        old::Index {
            embeddings: vectors
                .into_iter()
                .map(|vector| old::VectorData {
                    cache_attr: vector.iter().map(|x| x * x).sum(),
                    vector,
                })
                .collect(),
            hash: std::collections::HashMap::new(),
            ids: ids.into_iter().map(String::from).collect(),
            distance: old::Distance::Cosine,
            dimension,
            nlist: 1,
            nprobe: 1,
            coarse_centroids: vec![centroid],
            coarse_assignments: vec![0, 0],
            lists: vec![vec![0, 1]],
            pq: old::ProductQuantizer::default(),
            codes: Vec::new(),
        }
    }

    #[test]
    fn imports_a_legacy_snapshot() {
        let index = old_index(
            vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]],
            vec!["a", "b"],
            3,
        );
        let bytes = gzip(&bincode::serialize(&index).expect("bincode"));

        assert!(is_snapshot(&bytes));
        let snapshot = read(&bytes).expect("legacy import");
        assert_eq!(snapshot.distance, Distance::Cosine);
        assert_eq!(snapshot.dim, 3);
        assert_eq!(snapshot.count, 2);
        assert_eq!(snapshot.ids, vec!["a", "b"]);
        assert_eq!(snapshot.data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(snapshot.nlist, 0);
    }

    #[test]
    fn legacy_dimension_is_checked_not_trusted() {
        for dimension in [usize::MAX, usize::MAX >> 2, 1 << 30, 2, 0] {
            let index = old_index(
                vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]],
                vec!["a", "b"],
                dimension,
            );
            let bytes = gzip(&bincode::serialize(&index).expect("bincode"));
            assert!(read(&bytes).is_err());
        }
    }

    #[test]
    fn legacy_inflate_is_capped() {
        let bytes = gzip(&vec![0u8; 1 << 20]);
        assert!(inflate_capped(&bytes, 1 << 10).is_err());
        assert_eq!(
            inflate_capped(&bytes, 1 << 20).expect("within cap").len(),
            1 << 20
        );
    }

    #[test]
    fn imports_legacy_duplicate_ids_without_shifting() {
        let index = old_index(
            vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![-1.0, 0.0]],
            vec!["a", "a", "b"],
            2,
        );
        let bytes = gzip(&bincode::serialize(&index).expect("bincode"));
        let snapshot = read(&bytes).expect("legacy import");
        assert_eq!(snapshot.ids, vec!["a", "a", "b"]);

        let engine =
            crate::engine::Engine::from_snapshot(snapshot, Default::default()).expect("load");
        assert_eq!(engine.len(), 2);
        let outcome = engine.search(&[-1.0, 0.0], 1).expect("search");
        let hit = &outcome.neighbors[0];
        assert_eq!(hit.id, "b");
        assert!(hit.distance.abs() < 1e-6);
    }
}
