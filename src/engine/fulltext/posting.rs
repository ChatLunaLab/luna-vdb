//! Compact posting list encoding (BP128 docID delta bitpacking, separated
//! TF/FieldMask stream, Block-Max WAND skip tables), SmallFloat 1-byte field
//! length norms, impact quantization, and 10-bit/doc Bloom Filter.

use crate::engine::ids::hash_bytes;
use crate::engine::types::{EngineError, EngineResult};

/// Documents per compressed posting block.
pub const BLOCK_SIZE: usize = 128;

/// Sentinel docID returned by [`PostingCursor`] once exhausted.
pub const NO_MORE_DOCS: u32 = u32::MAX;

const FLAG_INLINE: u8 = 0x00;
const FLAG_BLOCKED: u8 = 0x01;

/// Packed byte size of one [`SkipEntry`]: `last_doc_id (4) + doc_block_len (2) +
/// tf_block_len (2) + max_tf_impact (1)`.
pub const SKIP_ENTRY_BYTES: usize = 9;

// ---------------------------------------------------------------------------
// Varint helpers (unsigned LEB128)
// ---------------------------------------------------------------------------

#[inline]
pub fn write_varint_u32(mut val: u32, out: &mut Vec<u8>) {
    while val >= 0x80 {
        out.push((val as u8) | 0x80);
        val >>= 7;
    }
    out.push(val as u8);
}

#[inline]
pub fn read_varint_u32(bytes: &[u8], cursor: &mut usize) -> Option<u32> {
    let mut result = 0u32;
    let mut shift = 0u32;
    for _ in 0..5 {
        let &b = bytes.get(*cursor)?;
        *cursor += 1;
        if shift == 28 && (b & 0xF0) != 0 {
            return None;
        }
        result |= ((b & 0x7F) as u32) << shift;
        if (b & 0x80) == 0 {
            return Some(result);
        }
        shift += 7;
    }
    None
}

#[inline]
pub fn write_varint_u64(mut val: u64, out: &mut Vec<u8>) {
    while val >= 0x80 {
        out.push((val as u8) | 0x80);
        val >>= 7;
    }
    out.push(val as u8);
}

#[inline]
pub fn read_varint_u64(bytes: &[u8], cursor: &mut usize) -> Option<u64> {
    let mut result = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        let &b = bytes.get(*cursor)?;
        *cursor += 1;
        if shift == 63 && (b & 0xFE) != 0 {
            return None;
        }
        result |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Some(result);
        }
        shift += 7;
    }
    None
}

// ---------------------------------------------------------------------------
// SmallFloat 1-byte field length norms
// ---------------------------------------------------------------------------

/// Precomputed decode table for [`encode_small_float`].
///
/// - Codes `0..=39` map identically to `0..=39` (exact for short titles/tags).
/// - Codes `40..=255` use a 3-bit mantissa + 5-bit exponent representation
///   `((8 + mant) << exp) + 24` monotonic up to `> 2^31`, keeping quantization
///   error under ~6% while fitting every field length in 1 byte.
const SMALL_FLOAT_TABLE: [u32; 256] = build_small_float_table();

const fn build_small_float_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 40 {
        table[i] = i as u32;
        i += 1;
    }
    while i < 256 {
        let code = (i - 40) as u32;
        let exp = (code >> 3) + 1; // 1..=27
        let mant = code & 7; // 0..=7
        let base = (8 + mant) as u64;
        let val = (base << exp) + 24;
        table[i] = if val > u32::MAX as u64 {
            u32::MAX
        } else {
            val as u32
        };
        i += 1;
    }
    table
}

/// Encode a field token length into 1 byte (monotonically increasing, rounded
/// to nearest representable value; `0` stays `0`, `1..=39` are exact).
#[inline]
pub fn encode_small_float(len: u32) -> u8 {
    if len < 40 {
        return len as u8;
    }
    // Binary search the monotonic 216-entry tail (8 iterations max, branchless-friendly).
    let mut lo = 40usize;
    let mut hi = 255usize;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if SMALL_FLOAT_TABLE[mid] < len {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    // Pick closer of `lo` and `lo - 1`.
    if lo > 40 {
        let prev = SMALL_FLOAT_TABLE[lo - 1];
        let curr = SMALL_FLOAT_TABLE[lo];
        if len.saturating_sub(prev) <= curr.saturating_sub(len) {
            return (lo - 1) as u8;
        }
    }
    lo as u8
}

/// Decode a 1-byte SmallFloat norm back to an approximate field length.
#[inline]
pub fn decode_small_float(code: u8) -> u32 {
    SMALL_FLOAT_TABLE[code as usize]
}

// ---------------------------------------------------------------------------
// Impact quantization (ceiling, 1 byte) for mathematically sound BMW bounds
// ---------------------------------------------------------------------------

/// Ceiling-quantize a non-negative BM25F normalized TF impact `x >= 0.0` into
/// `u8` such that `decode_impact(encode_impact_ceil(x)) >= x` ALWAYS holds.
///
/// Uses a smooth log scale `1.045^code * 0.02` covering `[0, ~1480.0]` with
/// ~4.5% step precision, clamping extreme outliers to `255` (`f32::INFINITY`
/// upper bound so BMW never misses an outlier doc).
#[inline]
pub fn encode_impact_ceil(val: f32) -> u8 {
    if !val.is_finite() || val < 0.0 {
        return 255;
    }
    if val == 0.0 {
        return 0;
    }
    // Inverse of `0.02 * 1.045^(code - 1)`:
    // code - 1 = ceil(ln(val / 0.02) / ln(1.045))
    const BASE: f64 = 0.02;
    const LN_STEP: f64 = 0.044_016_885_436_145_02; // ln(1.045)
    let v = val as f64;
    if v <= BASE {
        return 1;
    }
    let raw = ((v / BASE).ln() / LN_STEP).ceil() + 1.0;
    if raw >= 255.0 {
        return 255;
    }
    let mut code = raw.max(1.0) as u8;
    // Guarantee ceiling invariant against floating-point rounding.
    while code < 255 && decode_impact(code) < val {
        code += 1;
    }
    code
}

/// Decode a 1-byte quantized impact upper bound.
#[inline]
pub fn decode_impact(code: u8) -> f32 {
    match code {
        0 => 0.0,
        255 => f32::INFINITY,
        c => (0.02f64 * 1.045f64.powi((c - 1) as i32)) as f32,
    }
}

// ---------------------------------------------------------------------------
// BP128 bitpacking (128 u32 deltas at dynamic bit width 0..=32)
// ---------------------------------------------------------------------------

/// Pack 128 `u32` deltas into `out` as `1 byte bit_width + 16 * bit_width` bytes.
pub fn pack_bp128(deltas: &[u32; BLOCK_SIZE], out: &mut Vec<u8>) {
    let mut or_all = 0u32;
    for &d in deltas {
        or_all |= d;
    }
    let bit_width = (32 - or_all.leading_zeros()) as u8;
    out.push(bit_width);
    if bit_width == 0 {
        return;
    }
    if bit_width == 32 {
        out.reserve(BLOCK_SIZE * 4);
        for &d in deltas {
            out.extend_from_slice(&d.to_le_bytes());
        }
        return;
    }

    let bw = bit_width as u32;
    let payload_bytes = (BLOCK_SIZE * bit_width as usize) / 8;
    out.reserve(payload_bytes);

    let mut acc = 0u64;
    let mut bits = 0u32;
    for &d in deltas {
        acc |= (d as u64) << bits;
        bits += bw;
        while bits >= 8 {
            out.push((acc & 0xFF) as u8);
            acc >>= 8;
            bits -= 8;
        }
    }
    if bits > 0 {
        out.push((acc & 0xFF) as u8);
    }
}

/// Unpack 128 `u32` deltas from `src` into `out`, returning bytes consumed.
pub fn unpack_bp128(src: &[u8], out: &mut [u32; BLOCK_SIZE]) -> EngineResult<usize> {
    let &bit_width = src
        .first()
        .ok_or_else(|| EngineError::corrupt("bp128: truncated header"))?;
    if bit_width > 32 {
        return Err(EngineError::corrupt(format!(
            "bp128: invalid bit width {bit_width}"
        )));
    }
    if bit_width == 0 {
        out.fill(0);
        return Ok(1);
    }
    let payload_bytes = (BLOCK_SIZE * bit_width as usize) / 8;
    let total = 1 + payload_bytes;
    let payload = src
        .get(1..total)
        .ok_or_else(|| EngineError::corrupt("bp128: truncated payload"))?;

    if bit_width == 32 {
        for (i, chunk) in payload.chunks_exact(4).enumerate() {
            out[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        return Ok(total);
    }

    let bw = bit_width as u32;
    let mask = (1u64 << bw) - 1;
    let mut acc = 0u64;
    let mut bits = 0u32;
    let mut pos = 0usize;

    for slot in out.iter_mut() {
        while bits < bw {
            let byte = *payload
                .get(pos)
                .ok_or_else(|| EngineError::corrupt("bp128: unexpected end of bitstream"))?;
            acc |= (byte as u64) << bits;
            bits += 8;
            pos += 1;
        }
        *slot = (acc & mask) as u32;
        acc >>= bw;
        bits -= bw;
    }

    Ok(total)
}

// ---------------------------------------------------------------------------
// Separated TF / FieldMask encoding
// ---------------------------------------------------------------------------

/// Encode one document's `(field_id, tf)` pairs (sorted by `field_id` ascending,
/// all `tf >= 1`) into compact separated TF stream bytes:
///
/// - Fast path (`bit7 == 0`): 1 field with `field_id < 8`:
///   - `1 <= tf <= 15`: single byte `(field_id << 4) | (tf as u8)`.
///   - `tf >= 16`: single byte `(field_id << 4) | 0` + `varint(tf)`.
/// - Multi-field fast path (`bit7 == 1`, `mask != 0`): all `field_id < 7`:
///   - byte `0x80 | bitmask` + one `varint(tf)` per set bit in ascending order.
/// - Extended escape (`0x80`): `varint(count)` + `(varint(field_id), varint(tf))` pairs.
pub fn encode_tf_entry(fields: &[(u8, u32)], out: &mut Vec<u8>) {
    if fields.len() == 1 {
        let (fid, tf) = fields[0];
        if fid < 8 {
            if (1..=15).contains(&tf) {
                out.push((fid << 4) | (tf as u8));
            } else {
                out.push(fid << 4);
                write_varint_u32(tf, out);
            }
            return;
        }
    }

    let all_small = !fields.is_empty() && fields.iter().all(|&(fid, _)| fid < 7);
    if all_small {
        let mut mask = 0u8;
        for &(fid, _) in fields {
            mask |= 1u8 << fid;
        }
        out.push(0x80 | mask);
        // Emit in ascending field_id order matching bit positions.
        for bit in 0..7u8 {
            if (mask & (1u8 << bit)) != 0 {
                let tf = fields
                    .iter()
                    .find(|&&(fid, _)| fid == bit)
                    .map(|&(_, tf)| tf)
                    .unwrap_or(1);
                write_varint_u32(tf, out);
            }
        }
        return;
    }

    // Extended escape for `field_id >= 7` or >7 fields.
    out.push(0x80);
    write_varint_u32(fields.len() as u32, out);
    for &(fid, tf) in fields {
        write_varint_u32(fid as u32, out);
        write_varint_u32(tf, out);
    }
}

/// Decode one document's `(field_id, tf)` pairs from `src` starting at `cursor`.
pub fn decode_tf_entry(
    src: &[u8],
    cursor: &mut usize,
    out: &mut Vec<(u8, u32)>,
) -> EngineResult<()> {
    out.clear();
    let &first = src
        .get(*cursor)
        .ok_or_else(|| EngineError::corrupt("tf stream: unexpected EOF"))?;
    *cursor += 1;

    if (first & 0x80) == 0 {
        let fid = (first >> 4) & 0x07;
        let low = first & 0x0F;
        let tf = if low != 0 {
            low as u32
        } else {
            read_varint_u32(src, cursor)
                .ok_or_else(|| EngineError::corrupt("tf stream: truncated varint tf"))?
        };
        out.push((fid, tf));
        return Ok(());
    }

    let mask = first & 0x7F;
    if mask != 0 {
        for bit in 0..7u8 {
            if (mask & (1u8 << bit)) != 0 {
                let tf = read_varint_u32(src, cursor)
                    .ok_or_else(|| EngineError::corrupt("tf stream: truncated multi-field tf"))?;
                out.push((bit, tf));
            }
        }
        return Ok(());
    }

    let count = read_varint_u32(src, cursor)
        .ok_or_else(|| EngineError::corrupt("tf stream: truncated extended count"))?
        as usize;
    for _ in 0..count {
        let fid = read_varint_u32(src, cursor)
            .ok_or_else(|| EngineError::corrupt("tf stream: truncated extended field_id"))?;
        let tf = read_varint_u32(src, cursor)
            .ok_or_else(|| EngineError::corrupt("tf stream: truncated extended tf"))?;
        out.push((fid as u8, tf));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Posting list encoder & Block-Max WAND skip-capable cursor
// ---------------------------------------------------------------------------

/// Input posting for building a segment posting list.
#[derive(Debug, Clone)]
pub struct PostingEntry {
    pub doc_id: u32,
    pub fields: Vec<(u8, u32)>,
    /// Precomputed normalized TF impact for this doc in the segment (with w=1).
    pub impact: f32,
}

/// One Block-Max WAND skip entry per posting block (up to 128 docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkipEntry {
    pub last_doc_id: u32,
    pub doc_block_len: u16,
    pub tf_block_len: u16,
    pub max_tf_impact: u8,
}

impl SkipEntry {
    #[inline]
    fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.last_doc_id.to_le_bytes());
        out.extend_from_slice(&self.doc_block_len.to_le_bytes());
        out.extend_from_slice(&self.tf_block_len.to_le_bytes());
        out.push(self.max_tf_impact);
    }

    #[inline]
    fn read(src: &[u8]) -> EngineResult<Self> {
        if src.len() < SKIP_ENTRY_BYTES {
            return Err(EngineError::corrupt("skip entry: truncated"));
        }
        Ok(Self {
            last_doc_id: u32::from_le_bytes([src[0], src[1], src[2], src[3]]),
            doc_block_len: u16::from_le_bytes([src[4], src[5]]),
            tf_block_len: u16::from_le_bytes([src[6], src[7]]),
            max_tf_impact: src[8],
        })
    }
}

/// Encode a posting list (strictly ascending `doc_id`) into `out`.
/// Returns the overall `term_max_impact: u8` upper bound for the term dictionary.
pub fn encode_posting_list(postings: &[PostingEntry], out: &mut Vec<u8>) -> EngineResult<u8> {
    if postings.is_empty() {
        out.push(FLAG_INLINE);
        return Ok(0);
    }

    let mut overall_max = 0.0f32;
    for p in postings {
        if p.impact > overall_max {
            overall_max = p.impact;
        }
    }
    let term_max_impact = encode_impact_ceil(overall_max);

    if postings.len() < BLOCK_SIZE {
        out.push(FLAG_INLINE);
        // Doc deltas.
        let mut prev: Option<u32> = None;
        for p in postings {
            let delta = match prev {
                None => p.doc_id,
                Some(prev_id) => p.doc_id.checked_sub(prev_id + 1).ok_or_else(|| {
                    EngineError::new("postings doc_ids must be strictly ascending")
                })?,
            };
            write_varint_u32(delta, out);
            prev = Some(p.doc_id);
        }
        // Separated TF stream.
        for p in postings {
            encode_tf_entry(&p.fields, out);
        }
        return Ok(term_max_impact);
    }

    // Blocked format: BP128 full blocks + VByte tail + BMW skip table.
    let num_full = postings.len() / BLOCK_SIZE;
    let tail_count = postings.len() % BLOCK_SIZE;
    let num_blocks = num_full + usize::from(tail_count > 0);

    let mut skips = Vec::with_capacity(num_blocks);
    let mut blocks_buf = Vec::with_capacity(postings.len() * 3);
    let mut doc_tmp = Vec::with_capacity(512);
    let mut tf_tmp = Vec::with_capacity(512);
    let mut prev_block_last: Option<u32> = None;

    for b in 0..num_full {
        let slice = &postings[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
        let mut deltas = [0u32; BLOCK_SIZE];
        let mut block_max = 0.0f32;
        let mut prev = prev_block_last;

        doc_tmp.clear();
        tf_tmp.clear();

        for (i, p) in slice.iter().enumerate() {
            let delta = match prev {
                None => p.doc_id,
                Some(prev_id) => p.doc_id.checked_sub(prev_id + 1).ok_or_else(|| {
                    EngineError::new("postings doc_ids must be strictly ascending")
                })?,
            };
            deltas[i] = delta;
            prev = Some(p.doc_id);
            if p.impact > block_max {
                block_max = p.impact;
            }
            encode_tf_entry(&p.fields, &mut tf_tmp);
        }

        pack_bp128(&deltas, &mut doc_tmp);

        let doc_block_len = u16::try_from(doc_tmp.len())
            .map_err(|_| EngineError::new("posting doc block exceeds u16::MAX"))?;
        let tf_block_len = u16::try_from(tf_tmp.len())
            .map_err(|_| EngineError::new("posting tf block exceeds u16::MAX"))?;

        let last_doc_id = slice[BLOCK_SIZE - 1].doc_id;
        prev_block_last = Some(last_doc_id);
        skips.push(SkipEntry {
            last_doc_id,
            doc_block_len,
            tf_block_len,
            max_tf_impact: encode_impact_ceil(block_max),
        });
        blocks_buf.extend_from_slice(&doc_tmp);
        blocks_buf.extend_from_slice(&tf_tmp);
    }

    if tail_count > 0 {
        let slice = &postings[num_full * BLOCK_SIZE..];
        let mut block_max = 0.0f32;
        let mut prev = prev_block_last;

        doc_tmp.clear();
        tf_tmp.clear();

        for p in slice {
            let delta = match prev {
                None => p.doc_id,
                Some(prev_id) => p.doc_id.checked_sub(prev_id + 1).ok_or_else(|| {
                    EngineError::new("postings doc_ids must be strictly ascending")
                })?,
            };
            write_varint_u32(delta, &mut doc_tmp);
            prev = Some(p.doc_id);
            if p.impact > block_max {
                block_max = p.impact;
            }
            encode_tf_entry(&p.fields, &mut tf_tmp);
        }

        let doc_block_len = u16::try_from(doc_tmp.len())
            .map_err(|_| EngineError::new("posting tail doc block exceeds u16::MAX"))?;
        let tf_block_len = u16::try_from(tf_tmp.len())
            .map_err(|_| EngineError::new("posting tail tf block exceeds u16::MAX"))?;

        let last_doc_id = slice[slice.len() - 1].doc_id;
        skips.push(SkipEntry {
            last_doc_id,
            doc_block_len,
            tf_block_len,
            max_tf_impact: encode_impact_ceil(block_max),
        });
        blocks_buf.extend_from_slice(&doc_tmp);
        blocks_buf.extend_from_slice(&tf_tmp);
    }

    out.push(FLAG_BLOCKED);
    write_varint_u32(num_full as u32, out);
    out.push(tail_count as u8);
    for skip in &skips {
        skip.write(out);
    }
    out.extend_from_slice(&blocks_buf);

    Ok(term_max_impact)
}

/// Skip-capable, lazy-TF-decoding posting list cursor for Block-Max WAND.
///
/// Owns a compact `Vec<u8>` buffer of the term's posting bytes (fetched via
/// `BlockSource`), keeping zero lifetime ties to the LRU cache.
#[derive(Debug, Clone)]
pub struct PostingCursor {
    data: Vec<u8>,
    df: usize,
    term_max_impact: u8,
    blocked: bool,

    // Blocked layout metadata:
    num_full_blocks: usize,
    tail_count: usize,
    skips: Vec<SkipEntry>,
    block_offsets: Vec<usize>, // start byte offset in `data` of each block's doc_block

    // Current decoded doc block state:
    current_block: usize,
    block_decoded: bool,
    doc_buf: [u32; BLOCK_SIZE],
    doc_buf_len: usize,
    pos_in_block: usize,

    // Current lazily decoded TF block state:
    tf_decoded_block: Option<usize>,
    tf_offsets: Vec<usize>, // per-doc start offset into `tf_entries`
    tf_entries: Vec<(u8, u32)>,

    // Shallow skip pointer for Block-Max WAND upper-bound queries:
    shallow_block: usize,

    // Inline layout fields:
    inline_tf_offset: usize,
    exhausted: bool,
}

impl PostingCursor {
    /// Open a posting cursor over raw encoded posting bytes with known `df` and
    /// `term_max_impact`.
    pub fn open(data: Vec<u8>, df: usize, term_max_impact: u8) -> EngineResult<Self> {
        if df == 0 {
            return Ok(Self::empty(term_max_impact));
        }
        let &flag = data
            .first()
            .ok_or_else(|| EngineError::corrupt("posting list: empty buffer"))?;

        match flag {
            FLAG_INLINE => {
                if df >= BLOCK_SIZE {
                    return Err(EngineError::corrupt("posting list: inline df >= 128"));
                }
                let mut cursor = 1usize;
                let mut doc_buf = [0u32; BLOCK_SIZE];
                let mut prev: Option<u32> = None;
                for slot in doc_buf.iter_mut().take(df) {
                    let delta = read_varint_u32(&data, &mut cursor).ok_or_else(|| {
                        EngineError::corrupt("posting list: truncated inline doc")
                    })?;
                    let doc_id = match prev {
                        None => delta,
                        Some(p) => p
                            .checked_add(1)
                            .and_then(|v| v.checked_add(delta))
                            .ok_or_else(|| EngineError::corrupt("posting list: doc_id overflow"))?,
                    };
                    *slot = doc_id;
                    prev = Some(doc_id);
                }
                let last_doc = doc_buf[df - 1];
                let inline_tf_offset = cursor;
                Ok(Self {
                    data,
                    df,
                    term_max_impact,
                    blocked: false,
                    num_full_blocks: 0,
                    tail_count: df,
                    skips: vec![SkipEntry {
                        last_doc_id: last_doc,
                        doc_block_len: 0,
                        tf_block_len: 0,
                        max_tf_impact: term_max_impact,
                    }],
                    block_offsets: vec![0],
                    current_block: 0,
                    block_decoded: true,
                    doc_buf,
                    doc_buf_len: df,
                    pos_in_block: 0,
                    tf_decoded_block: None,
                    tf_offsets: Vec::new(),
                    tf_entries: Vec::new(),
                    shallow_block: 0,
                    inline_tf_offset,
                    exhausted: false,
                })
            }
            FLAG_BLOCKED => {
                let mut cursor = 1usize;
                let num_full_blocks = read_varint_u32(&data, &mut cursor).ok_or_else(|| {
                    EngineError::corrupt("posting list: truncated num_full_blocks")
                })? as usize;
                let &tail_byte = data
                    .get(cursor)
                    .ok_or_else(|| EngineError::corrupt("posting list: truncated tail_count"))?;
                cursor += 1;
                let tail_count = tail_byte as usize;
                let num_blocks = num_full_blocks + usize::from(tail_count > 0);
                let expected_df = num_full_blocks
                    .saturating_mul(BLOCK_SIZE)
                    .saturating_add(tail_count);
                if expected_df != df || num_blocks == 0 {
                    return Err(EngineError::corrupt(
                        "posting list: block count disagrees with df",
                    ));
                }

                let skip_bytes = num_blocks
                    .checked_mul(SKIP_ENTRY_BYTES)
                    .ok_or_else(|| EngineError::corrupt("posting list: skip table overflow"))?;
                let blocks_start = cursor
                    .checked_add(skip_bytes)
                    .ok_or_else(|| EngineError::corrupt("posting list: skip offset overflow"))?;
                if blocks_start > data.len() {
                    return Err(EngineError::corrupt("posting list: truncated skip table"));
                }

                let mut skips = Vec::with_capacity(num_blocks);
                let mut block_offsets = Vec::with_capacity(num_blocks);
                let mut off = blocks_start;

                for b in 0..num_blocks {
                    let s = cursor + b * SKIP_ENTRY_BYTES;
                    let entry = SkipEntry::read(&data[s..s + SKIP_ENTRY_BYTES])?;
                    block_offsets.push(off);
                    off = off
                        .checked_add(entry.doc_block_len as usize)
                        .and_then(|v| v.checked_add(entry.tf_block_len as usize))
                        .ok_or_else(|| {
                            EngineError::corrupt("posting list: block offset overflow")
                        })?;
                    skips.push(entry);
                }
                if off > data.len() {
                    return Err(EngineError::corrupt(
                        "posting list: truncated block payload",
                    ));
                }

                let mut cur = Self {
                    data,
                    df,
                    term_max_impact,
                    blocked: true,
                    num_full_blocks,
                    tail_count,
                    skips,
                    block_offsets,
                    current_block: 0,
                    block_decoded: false,
                    doc_buf: [0u32; BLOCK_SIZE],
                    doc_buf_len: 0,
                    pos_in_block: 0,
                    tf_decoded_block: None,
                    tf_offsets: Vec::new(),
                    tf_entries: Vec::new(),
                    shallow_block: 0,
                    inline_tf_offset: 0,
                    exhausted: false,
                };
                cur.decode_doc_block(0)?;
                Ok(cur)
            }
            other => Err(EngineError::corrupt(format!(
                "posting list: unknown flag byte {other:#04x}"
            ))),
        }
    }

    fn empty(term_max_impact: u8) -> Self {
        Self {
            data: Vec::new(),
            df: 0,
            term_max_impact,
            blocked: false,
            num_full_blocks: 0,
            tail_count: 0,
            skips: Vec::new(),
            block_offsets: Vec::new(),
            current_block: 0,
            block_decoded: false,
            doc_buf: [0u32; BLOCK_SIZE],
            doc_buf_len: 0,
            pos_in_block: 0,
            tf_decoded_block: None,
            tf_offsets: Vec::new(),
            tf_entries: Vec::new(),
            shallow_block: 0,
            inline_tf_offset: 0,
            exhausted: true,
        }
    }

    #[inline]
    pub fn df(&self) -> usize {
        self.df
    }

    #[inline]
    pub fn term_max_impact(&self) -> u8 {
        self.term_max_impact
    }

    /// Current docID, or [`NO_MORE_DOCS`] when exhausted.
    #[inline]
    pub fn doc(&self) -> u32 {
        if self.exhausted {
            NO_MORE_DOCS
        } else {
            self.doc_buf[self.pos_in_block]
        }
    }

    /// Move to the next posting and return its docID (or [`NO_MORE_DOCS`]).
    #[inline]
    pub fn next_doc(&mut self) -> u32 {
        if self.exhausted {
            return NO_MORE_DOCS;
        }
        self.pos_in_block += 1;
        if self.pos_in_block < self.doc_buf_len {
            return self.doc_buf[self.pos_in_block];
        }
        if !self.blocked || self.current_block + 1 >= self.skips.len() {
            self.exhausted = true;
            return NO_MORE_DOCS;
        }
        let next_block = self.current_block + 1;
        if self.decode_doc_block(next_block).is_err() {
            self.exhausted = true;
            return NO_MORE_DOCS;
        }
        self.doc_buf[0]
    }

    /// Advance to the first docID `>= target` without decoding skipped blocks.
    pub fn advance(&mut self, target: u32) -> u32 {
        if self.exhausted {
            return NO_MORE_DOCS;
        }
        if self.doc_buf[self.pos_in_block] >= target {
            return self.doc_buf[self.pos_in_block];
        }

        if self.blocked && self.skips[self.current_block].last_doc_id < target {
            // Binary/linear search skip table starting from `max(current_block + 1, shallow_block)`.
            let mut b = (self.current_block + 1).max(self.shallow_block);
            if b < self.skips.len() && self.skips[b].last_doc_id < target {
                // Gallop / binary search remaining blocks.
                let slice = &self.skips[b..];
                let rel = slice.partition_point(|s| s.last_doc_id < target);
                b += rel;
            } else {
                // In case `shallow_block` was ahead of `target`, rewind safely.
                let slice = &self.skips[self.current_block + 1..];
                let rel = slice.partition_point(|s| s.last_doc_id < target);
                b = self.current_block + 1 + rel;
            }

            if b >= self.skips.len() {
                self.exhausted = true;
                return NO_MORE_DOCS;
            }
            if self.decode_doc_block(b).is_err() {
                self.exhausted = true;
                return NO_MORE_DOCS;
            }
        }

        // Binary search inside the decoded block (`<= 128` elements).
        let remaining = &self.doc_buf[self.pos_in_block..self.doc_buf_len];
        let rel = remaining.partition_point(|&d| d < target);
        self.pos_in_block += rel;
        if self.pos_in_block >= self.doc_buf_len {
            self.exhausted = true;
            return NO_MORE_DOCS;
        }
        self.doc_buf[self.pos_in_block]
    }

    /// Shallow-advance the Block-Max skip pointer to the exact block that may
    /// contain `target` (`target >= self.doc()`), without decoding any doc or
    /// TF block bytes!
    pub fn advance_shallow(&mut self, target: u32) {
        if self.exhausted || self.skips.is_empty() {
            return;
        }
        // Fast path: check if `shallow_block` already covers `target` exactly.
        if self.shallow_block >= self.current_block
            && self.shallow_block < self.skips.len()
            && self.skips[self.shallow_block].last_doc_id >= target
            && (self.shallow_block == self.current_block
                || self.skips[self.shallow_block - 1].last_doc_id < target)
        {
            return;
        }
        let slice = &self.skips[self.current_block..];
        let rel = slice.partition_point(|s| s.last_doc_id < target);
        self.shallow_block = (self.current_block + rel).min(self.skips.len());
    }

    /// Last docID of the shallow-positioned block (or `NO_MORE_DOCS` if past end).
    #[inline]
    pub fn shallow_block_max_doc(&self) -> u32 {
        if self.exhausted {
            return NO_MORE_DOCS;
        }
        let b = self.shallow_block.max(self.current_block);
        self.skips.get(b).map_or(NO_MORE_DOCS, |s| s.last_doc_id)
    }

    /// Quantized max normalized TF impact of the shallow-positioned block (`0` if past end).
    #[inline]
    pub fn shallow_block_max_impact(&self) -> u8 {
        if self.exhausted {
            return 0;
        }
        let b = self.shallow_block.max(self.current_block);
        self.skips.get(b).map_or(0, |s| s.max_tf_impact)
    }

    /// Lazily decode the TF block for `current_block` (at most once per block)
    /// and return the `(field_id, tf)` pairs for the current document.
    pub fn current_tfs(&mut self) -> EngineResult<&[(u8, u32)]> {
        if self.exhausted {
            return Ok(&[]);
        }
        if self.tf_decoded_block != Some(self.current_block) {
            self.decode_tf_block(self.current_block)?;
        }
        let start = self.tf_offsets[self.pos_in_block];
        let end = self.tf_offsets[self.pos_in_block + 1];
        Ok(&self.tf_entries[start..end])
    }

    fn decode_doc_block(&mut self, block_idx: usize) -> EngineResult<()> {
        let start = self.block_offsets[block_idx];
        let doc_len = self.skips[block_idx].doc_block_len as usize;
        let doc_slice = self
            .data
            .get(start..start + doc_len)
            .ok_or_else(|| EngineError::corrupt("posting list: truncated doc block"))?;

        let prev_last = if block_idx == 0 {
            None
        } else {
            Some(self.skips[block_idx - 1].last_doc_id)
        };

        if block_idx < self.num_full_blocks {
            let mut deltas = [0u32; BLOCK_SIZE];
            let _ = unpack_bp128(doc_slice, &mut deltas)?;
            let mut prev = prev_last;
            for i in 0..BLOCK_SIZE {
                let doc_id = match prev {
                    None => deltas[i],
                    Some(p) => p
                        .checked_add(1)
                        .and_then(|v| v.checked_add(deltas[i]))
                        .ok_or_else(|| EngineError::corrupt("posting list: doc_id overflow"))?,
                };
                self.doc_buf[i] = doc_id;
                prev = Some(doc_id);
            }
            self.doc_buf_len = BLOCK_SIZE;
        } else {
            let mut cursor = 0usize;
            let mut prev = prev_last;
            for i in 0..self.tail_count {
                let delta = read_varint_u32(doc_slice, &mut cursor)
                    .ok_or_else(|| EngineError::corrupt("posting list: truncated tail delta"))?;
                let doc_id = match prev {
                    None => delta,
                    Some(p) => p
                        .checked_add(1)
                        .and_then(|v| v.checked_add(delta))
                        .ok_or_else(|| EngineError::corrupt("posting list: doc_id overflow"))?,
                };
                self.doc_buf[i] = doc_id;
                prev = Some(doc_id);
            }
            self.doc_buf_len = self.tail_count;
        }

        self.current_block = block_idx;
        if self.shallow_block < block_idx {
            self.shallow_block = block_idx;
        }
        self.block_decoded = true;
        self.pos_in_block = 0;
        Ok(())
    }

    fn decode_tf_block(&mut self, block_idx: usize) -> EngineResult<()> {
        let (tf_slice, count) = if self.blocked {
            let start =
                self.block_offsets[block_idx] + self.skips[block_idx].doc_block_len as usize;
            let tf_len = self.skips[block_idx].tf_block_len as usize;
            let slice = self
                .data
                .get(start..start + tf_len)
                .ok_or_else(|| EngineError::corrupt("posting list: truncated tf block"))?;
            let cnt = if block_idx < self.num_full_blocks {
                BLOCK_SIZE
            } else {
                self.tail_count
            };
            (slice, cnt)
        } else {
            let slice = self
                .data
                .get(self.inline_tf_offset..)
                .ok_or_else(|| EngineError::corrupt("posting list: truncated inline tf"))?;
            (slice, self.df)
        };

        self.tf_offsets.clear();
        self.tf_offsets.reserve(count + 1);
        self.tf_entries.clear();
        let mut cursor = 0usize;
        let mut tmp = Vec::with_capacity(4);

        for _ in 0..count {
            self.tf_offsets.push(self.tf_entries.len());
            decode_tf_entry(tf_slice, &mut cursor, &mut tmp)?;
            self.tf_entries.extend_from_slice(&tmp);
        }
        self.tf_offsets.push(self.tf_entries.len());
        self.tf_decoded_block = Some(block_idx);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 10-bit/doc Bloom Filter (double hashing with FNV-1a)
// ---------------------------------------------------------------------------

const BLOOM_BITS_PER_KEY: usize = 10;
const BLOOM_NUM_HASHES: u64 = 7;

/// Compact 10-bit/doc Bloom filter (~0.8% false positive rate) for avoiding
/// disk reads on `external_id -> doc_id` lookups in immutable segments.
#[derive(Debug, Clone, Default)]
pub struct BloomFilter {
    num_bits: u32,
    bytes: Vec<u8>,
}

impl BloomFilter {
    pub fn with_capacity(num_keys: usize) -> Self {
        let raw_bits = num_keys.saturating_mul(BLOOM_BITS_PER_KEY).max(64);
        let num_bytes = raw_bits.div_ceil(8);
        let num_bits = (num_bytes * 8).min(u32::MAX as usize) as u32;
        Self {
            num_bits,
            bytes: vec![0u8; (num_bits as usize) / 8],
        }
    }

    #[inline]
    fn hashes(key: &[u8]) -> (u64, u64) {
        let h1 = hash_bytes(key);
        let h2 = h1.rotate_right(33).wrapping_mul(0xff51_afd7_ed55_8ccd) | 1;
        (h1, h2)
    }

    #[inline]
    pub fn insert(&mut self, key: &str) {
        if self.num_bits == 0 {
            return;
        }
        let m = self.num_bits as u64;
        let (h1, h2) = Self::hashes(key.as_bytes());
        for i in 0..BLOOM_NUM_HASHES {
            let bit = (h1.wrapping_add(i.wrapping_mul(h2)) % m) as usize;
            if let Some(byte) = self.bytes.get_mut(bit >> 3) {
                *byte |= 1u8 << (bit & 7);
            }
        }
    }

    #[inline]
    pub fn may_contain(&self, key: &str) -> bool {
        if self.num_bits == 0 {
            return false;
        }
        let m = self.num_bits as u64;
        let (h1, h2) = Self::hashes(key.as_bytes());
        for i in 0..BLOOM_NUM_HASHES {
            let bit = (h1.wrapping_add(i.wrapping_mul(h2)) % m) as usize;
            let byte = self.bytes.get(bit >> 3).copied().unwrap_or(0);
            if (byte & (1u8 << (bit & 7))) == 0 {
                return false;
            }
        }
        true
    }

    pub fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.num_bits.to_le_bytes());
        out.extend_from_slice(&self.bytes);
    }

    pub fn decode(bytes: &[u8]) -> EngineResult<Self> {
        if bytes.len() < 4 {
            return Err(EngineError::corrupt("bloom filter: truncated header"));
        }
        let num_bits = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let expected_bytes = (num_bits as usize).div_ceil(8);
        let payload = bytes
            .get(4..4 + expected_bytes)
            .ok_or_else(|| EngineError::corrupt("bloom filter: truncated payload"))?;
        Ok(Self {
            num_bits,
            bytes: payload.to_vec(),
        })
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.bytes.capacity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_float_monotonic_and_exact_small() {
        for i in 0..40u32 {
            assert_eq!(decode_small_float(encode_small_float(i)), i);
        }
        let mut prev = 0u32;
        for c in 0..=255u8 {
            let val = decode_small_float(c);
            assert!(val >= prev, "non-monotonic at {c}");
            prev = val;
        }
        for len in [40u32, 100, 500, 4096, 100_000, 10_000_000] {
            let dec = decode_small_float(encode_small_float(len));
            let err = (dec as f64 - len as f64).abs() / (len as f64);
            assert!(err < 0.08, "len={len} dec={dec} err={err}");
        }
    }

    #[test]
    fn impact_quantization_is_always_upper_bound() {
        for &v in &[
            0.0f32, 0.001, 0.05, 0.5, 1.0, 2.34, 15.7, 100.0, 999.0, 5000.0,
        ] {
            let q = encode_impact_ceil(v);
            let dec = decode_impact(q);
            assert!(dec >= v, "val={v} q={q} dec={dec}");
        }
    }

    #[test]
    fn bp128_roundtrips_all_bit_widths() {
        for bw in 0..=32u32 {
            let max_val: u32 = if bw == 0 {
                0
            } else if bw == 32 {
                u32::MAX
            } else {
                (1u32 << bw) - 1
            };
            let mut deltas = [0u32; BLOCK_SIZE];
            for (i, d) in deltas.iter_mut().enumerate() {
                *d = if bw == 0 {
                    0
                } else if i == 0 {
                    max_val
                } else {
                    ((i as u32).wrapping_mul(2654435761)) & max_val
                };
            }
            let mut buf = Vec::new();
            pack_bp128(&deltas, &mut buf);
            assert_eq!(buf[0] as u32, bw);
            let mut decoded = [0u32; BLOCK_SIZE];
            let consumed = unpack_bp128(&buf, &mut decoded).expect("unpack");
            assert_eq!(consumed, buf.len());
            assert_eq!(decoded, deltas);
        }
    }

    #[test]
    fn posting_list_inline_and_blocked_advance_and_tfs() {
        // Test both inline (50 docs) and blocked (310 docs = 2 full blocks + 54 tail).
        for count in [1usize, 50, 128, 310] {
            let mut entries = Vec::with_capacity(count);
            let mut doc = 3u32;
            for i in 0..count {
                doc += (i as u32 % 7) + 1;
                let fields = match i % 4 {
                    0 => vec![(0u8, 1u32)],
                    1 => vec![(2u8, 25u32)],
                    2 => vec![(0u8, 3u32), (1u8, 2u32)],
                    _ => vec![(8u8, 4u32), (12u8, 1u32)],
                };
                entries.push(PostingEntry {
                    doc_id: doc,
                    fields,
                    impact: 0.5 + (i % 10) as f32 * 0.25,
                });
            }

            let mut encoded = Vec::new();
            let tmax = encode_posting_list(&entries, &mut encoded).expect("encode");

            // Full sequential iteration.
            let mut cur = PostingCursor::open(encoded.clone(), count, tmax).expect("open");
            for e in &entries {
                assert_eq!(cur.doc(), e.doc_id);
                assert_eq!(cur.current_tfs().expect("tfs"), e.fields.as_slice());
                cur.next_doc();
            }
            assert_eq!(cur.doc(), NO_MORE_DOCS);

            // Random skipping via advance().
            let mut cur2 = PostingCursor::open(encoded, count, tmax).expect("open2");
            for idx in (0..count).step_by(17) {
                let target = entries[idx].doc_id;
                assert_eq!(cur2.advance(target), target);
                assert_eq!(
                    cur2.current_tfs().expect("tfs"),
                    entries[idx].fields.as_slice()
                );
            }
            assert_eq!(cur2.advance(u32::MAX - 1), NO_MORE_DOCS);
        }
    }

    #[test]
    fn bloom_filter_zero_false_negatives() {
        let n = 5_000usize;
        let mut bf = BloomFilter::with_capacity(n);
        for i in 0..n {
            bf.insert(&format!("doc-{i}"));
        }
        let mut raw = Vec::new();
        bf.encode(&mut raw);
        let decoded = BloomFilter::decode(&raw).expect("decode");
        for i in 0..n {
            assert!(decoded.may_contain(&format!("doc-{i}")));
        }
        let mut fp = 0usize;
        for i in n..n + 2000 {
            if decoded.may_contain(&format!("doc-{i}")) {
                fp += 1;
            }
        }
        // 10 bits/key -> ~0.8% FP rate (< 3% generous bound).
        assert!(fp < 60, "too many false positives: {fp}/2000");
    }
}
