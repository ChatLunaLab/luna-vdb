//! Compact metadata value representation, flat binary TLV arena, and lazy
//! per-field inverted / numeric range indexes.
//!
//! # Storage layout
//!
//! Each row's optional JSON-like metadata payload is encoded into a single
//! contiguous byte arena (`blob`) indexed by `(offset, len)` spans in `spans`.
//! A span with `len == 0` represents a row with no payload (`Missing`).
//!
//! TLV wire format (little-endian, deterministic sorted object keys):
//! - `0x00`: `Null`
//! - `0x01`: `Bool(false)`
//! - `0x02`: `Bool(true)`
//! - `0x03`: `Int(i64)` — zigzag-encoded unsigned varint (1–10 bytes)
//! - `0x04`: `Float(f64)` — 8-byte IEEE-754 LE
//! - `0x05`: `Str` — `varint(len)` + UTF-8 bytes
//! - `0x06`: `Array` — `varint(body_len)` + `varint(count)` + elements
//! - `0x07`: `Object` — `varint(body_len)` + `varint(count)` + sorted `(varint(klen), key, val)`
//!
//! Prefixing `Array` and `Object` payloads with `body_len` lets path queries
//! skip non-matching subtrees in O(1) with zero heap allocations.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt;
use std::sync::Mutex;

use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::ser::{SerializeMap, SerializeSeq};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::engine::bitset::RowBitset;
use crate::engine::types::{EngineError, EngineResult};

const TAG_NULL: u8 = 0x00;
const TAG_FALSE: u8 = 0x01;
const TAG_TRUE: u8 = 0x02;
const TAG_INT: u8 = 0x03;
const TAG_FLOAT: u8 = 0x04;
const TAG_STR: u8 = 0x05;
const TAG_ARRAY: u8 = 0x06;
const TAG_OBJECT: u8 = 0x07;

/// Maximum nesting depth allowed in metadata values.
pub const MAX_META_DEPTH: usize = 64;

/// Maximum number of distinct field paths cached in [`MetaStore`]'s lazy index.
pub const MAX_INDEXED_FIELDS: usize = 32;

/// Strings longer than this are not inserted into inverted hash maps so large
/// document body text never balloons index memory.
pub const MAX_INDEXED_STR_LEN: usize = 256;

/// Largest integer exactly representable in IEEE-754 `f64` (JS `Number.MAX_SAFE_INTEGER`).
const MAX_SAFE_JS_INT: i64 = (1i64 << 53) - 1;
const MIN_SAFE_JS_INT: i64 = -MAX_SAFE_JS_INT;

// ---------------------------------------------------------------------------
// MetaValue
// ---------------------------------------------------------------------------

/// JSON-compatible metadata value stored per vector row.
///
/// Object entries are kept sorted by key ascending for deterministic TLV
/// encoding and early-exit path lookup. Non-finite floats (`NaN`, `±Infinity`)
/// are rejected.
#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<MetaValue>),
    Object(Vec<(String, MetaValue)>),
}

impl MetaValue {
    /// Construct a normalized `MetaValue::Object` with keys sorted ascending
    /// (last-write-wins on duplicate keys).
    pub fn object<I, K>(entries: I) -> Self
    where
        I: IntoIterator<Item = (K, MetaValue)>,
        K: Into<String>,
    {
        let mut pairs: Vec<(String, MetaValue)> =
            entries.into_iter().map(|(k, v)| (k.into(), v)).collect();
        normalize_object_entries(&mut pairs);
        MetaValue::Object(pairs)
    }

    /// Validate that all floats are finite and nesting depth is within bounds.
    pub fn validate(&self) -> EngineResult<()> {
        self.validate_depth(0)
    }

    fn validate_depth(&self, depth: usize) -> EngineResult<()> {
        if depth > MAX_META_DEPTH {
            return Err(EngineError::new(format!(
                "metadata exceeds maximum nesting depth of {MAX_META_DEPTH}"
            )));
        }
        match self {
            MetaValue::Float(f) if !f.is_finite() => Err(EngineError::new(
                "metadata contains a non-finite number (NaN or infinity)",
            )),
            MetaValue::Array(items) => {
                for item in items {
                    item.validate_depth(depth + 1)?;
                }
                Ok(())
            }
            MetaValue::Object(entries) => {
                for (_, val) in entries {
                    val.validate_depth(depth + 1)?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Ensure object keys are recursively sorted and deduplicated.
    pub fn normalize(&mut self) {
        match self {
            MetaValue::Float(f) => {
                if *f == 0.0 {
                    *f = 0.0;
                }
            }
            MetaValue::Array(items) => {
                for item in items {
                    item.normalize();
                }
            }
            MetaValue::Object(entries) => {
                for (_, val) in entries.iter_mut() {
                    val.normalize();
                }
                normalize_object_entries(entries);
            }
            _ => {}
        }
    }

    /// Encode this value into TLV bytes.
    pub fn encode_tlv(&self, out: &mut Vec<u8>) {
        encode_value(self, out);
    }

    /// Decode a `MetaValue` from TLV bytes.
    pub fn decode_tlv(bytes: &[u8]) -> EngineResult<Self> {
        let mut cursor = 0usize;
        let val = decode_value(bytes, &mut cursor, 0)?;
        if cursor != bytes.len() {
            return Err(EngineError::corrupt(
                "trailing bytes in metadata TLV payload",
            ));
        }
        Ok(val)
    }
}

fn normalize_object_entries(entries: &mut Vec<(String, MetaValue)>) {
    if entries.len() <= 1 {
        return;
    }
    // Preserve last-write-wins for duplicate keys by tagging original position.
    let mut indexed: Vec<(usize, String, MetaValue)> = entries
        .drain(..)
        .enumerate()
        .map(|(i, (k, v))| (i, k, v))
        .collect();
    indexed.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    for (_, k, v) in indexed {
        if let Some(last) = entries.last_mut()
            && last.0 == k
        {
            last.1 = v;
            continue;
        }
        entries.push((k, v));
    }
}

impl Serialize for MetaValue {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            MetaValue::Null => serializer.serialize_unit(),
            MetaValue::Bool(b) => serializer.serialize_bool(*b),
            MetaValue::Int(i) => {
                if let Ok(v) = i32::try_from(*i) {
                    serializer.serialize_i32(v)
                } else if (*i >= MIN_SAFE_JS_INT) && (*i <= MAX_SAFE_JS_INT) {
                    serializer.serialize_f64(*i as f64)
                } else {
                    serializer.serialize_i64(*i)
                }
            }
            MetaValue::Float(f) => serializer.serialize_f64(*f),
            MetaValue::Str(s) => serializer.serialize_str(s),
            MetaValue::Array(items) => {
                let mut seq = serializer.serialize_seq(Some(items.len()))?;
                for item in items {
                    seq.serialize_element(item)?;
                }
                seq.end()
            }
            MetaValue::Object(entries) => {
                let mut map = serializer.serialize_map(Some(entries.len()))?;
                for (k, v) in entries {
                    map.serialize_entry(k, v)?;
                }
                map.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for MetaValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct MetaVisitor;

        impl<'de> Visitor<'de> for MetaVisitor {
            type Value = MetaValue;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON-compatible metadata value")
            }

            fn visit_unit<E: de::Error>(self) -> Result<MetaValue, E> {
                Ok(MetaValue::Null)
            }

            fn visit_none<E: de::Error>(self) -> Result<MetaValue, E> {
                Ok(MetaValue::Null)
            }

            fn visit_some<D: Deserializer<'de>>(
                self,
                deserializer: D,
            ) -> Result<MetaValue, D::Error> {
                deserializer.deserialize_any(self)
            }

            fn visit_bool<E: de::Error>(self, v: bool) -> Result<MetaValue, E> {
                Ok(MetaValue::Bool(v))
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<MetaValue, E> {
                Ok(MetaValue::Int(v))
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<MetaValue, E> {
                if let Ok(i) = i64::try_from(v) {
                    Ok(MetaValue::Int(i))
                } else {
                    Ok(MetaValue::Float(v as f64))
                }
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> Result<MetaValue, E> {
                if !v.is_finite() {
                    return Err(de::Error::custom(
                        "metadata contains a non-finite number (NaN or infinity)",
                    ));
                }
                if v == 0.0 {
                    return Ok(MetaValue::Int(0));
                }
                if v.fract() == 0.0
                    && v >= (MIN_SAFE_JS_INT as f64)
                    && v <= (MAX_SAFE_JS_INT as f64)
                {
                    return Ok(MetaValue::Int(v as i64));
                }
                Ok(MetaValue::Float(v))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<MetaValue, E> {
                Ok(MetaValue::Str(v.to_string()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> Result<MetaValue, E> {
                Ok(MetaValue::Str(v))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<MetaValue, A::Error> {
                let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(64));
                while let Some(item) = seq.next_element::<MetaValue>()? {
                    items.push(item);
                }
                Ok(MetaValue::Array(items))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<MetaValue, A::Error> {
                let mut entries = Vec::with_capacity(map.size_hint().unwrap_or(0).min(64));
                while let Some((k, v)) = map.next_entry::<String, MetaValue>()? {
                    entries.push((k, v));
                }
                normalize_object_entries(&mut entries);
                Ok(MetaValue::Object(entries))
            }
        }

        deserializer.deserialize_any(MetaVisitor)
    }
}

// ---------------------------------------------------------------------------
// Exact numeric comparison & keys
// ---------------------------------------------------------------------------

/// Mathematically exact comparison between an `i64` and a finite `f64`.
#[inline]
pub fn cmp_int_float(i: i64, f: f64) -> Ordering {
    // `i64::MIN` is exactly `-2^63` (`-9223372036854775808.0`).
    // `i64::MAX` is `2^63 - 1`, strictly less than `2^63` (`9223372036854775808.0`).
    const MIN_I64_F64: f64 = -9223372036854775808.0;
    const MAX_I64_EXCLUSIVE_F64: f64 = 9223372036854775808.0;

    if f < MIN_I64_F64 {
        return Ordering::Greater;
    }
    if f >= MAX_I64_EXCLUSIVE_F64 {
        return Ordering::Less;
    }
    let trunc = f.trunc() as i64;
    match i.cmp(&trunc) {
        Ordering::Less => Ordering::Less,
        Ordering::Greater => Ordering::Greater,
        Ordering::Equal => {
            let frac = f.fract();
            if frac > 0.0 {
                Ordering::Less
            } else if frac < 0.0 {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
    }
}

/// Exact comparison between two finite `f64` values where `-0.0 == +0.0`.
#[inline]
pub fn cmp_finite_f64(a: f64, b: f64) -> Ordering {
    let a = if a == 0.0 { 0.0 } else { a };
    let b = if b == 0.0 { 0.0 } else { b };
    a.total_cmp(&b)
}

/// Exact numeric key for sorted range indexes.
#[derive(Debug, Clone, Copy)]
pub enum NumKey {
    Int(i64),
    Float(f64),
}

impl NumKey {
    #[inline]
    pub fn from_f64(f: f64) -> Self {
        let f = if f == 0.0 { 0.0 } else { f };
        NumKey::Float(f)
    }

    #[inline]
    pub fn cmp_exact(self, other: Self) -> Ordering {
        match (self, other) {
            (NumKey::Int(a), NumKey::Int(b)) => a.cmp(&b),
            (NumKey::Int(a), NumKey::Float(b)) => cmp_int_float(a, b),
            (NumKey::Float(a), NumKey::Int(b)) => cmp_int_float(b, a).reverse(),
            (NumKey::Float(a), NumKey::Float(b)) => cmp_finite_f64(a, b),
        }
    }
}

impl PartialEq for NumKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.cmp_exact(*other) == Ordering::Equal
    }
}

impl Eq for NumKey {}

impl PartialOrd for NumKey {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for NumKey {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.cmp_exact(*other)
    }
}

/// Hashable scalar key for inverted field indexes.
///
/// Integers and integral floats within `i64` range normalize to the same
/// `ScalarKey::Int(i64)` so `3` and `3.0` map to identical buckets.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ScalarKey {
    Null,
    Bool(bool),
    Int(i64),
    FloatBits(u64),
    Str(String),
}

impl ScalarKey {
    #[inline]
    pub fn from_f64(f: f64) -> Option<Self> {
        if !f.is_finite() {
            return None;
        }
        if f == 0.0 {
            return Some(ScalarKey::Int(0));
        }
        const MIN_I64_F64: f64 = -9223372036854775808.0;
        const MAX_I64_EXCLUSIVE_F64: f64 = 9223372036854775808.0;
        if f.fract() == 0.0 && (MIN_I64_F64..MAX_I64_EXCLUSIVE_F64).contains(&f) {
            let i = f as i64;
            if cmp_int_float(i, f) == Ordering::Equal {
                return Some(ScalarKey::Int(i));
            }
        }
        Some(ScalarKey::FloatBits(f.to_bits()))
    }

    pub fn from_meta_value(val: &MetaValue) -> Option<Self> {
        match val {
            MetaValue::Null => Some(ScalarKey::Null),
            MetaValue::Bool(b) => Some(ScalarKey::Bool(*b)),
            MetaValue::Int(i) => Some(ScalarKey::Int(*i)),
            MetaValue::Float(f) => Self::from_f64(*f),
            MetaValue::Str(s) if s.len() <= MAX_INDEXED_STR_LEN => Some(ScalarKey::Str(s.clone())),
            _ => None,
        }
    }

    pub fn from_meta_ref(val: MetaRef<'_>) -> Option<Self> {
        match val {
            MetaRef::Null => Some(ScalarKey::Null),
            MetaRef::Bool(b) => Some(ScalarKey::Bool(b)),
            MetaRef::Int(i) => Some(ScalarKey::Int(i)),
            MetaRef::Float(f) => Self::from_f64(f),
            MetaRef::Str(s) if s.len() <= MAX_INDEXED_STR_LEN => {
                Some(ScalarKey::Str(s.to_string()))
            }
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Binary TLV Encoding & Zero-Alloc Reader
// ---------------------------------------------------------------------------

#[inline]
fn write_varint_u64(mut val: u64, out: &mut Vec<u8>) {
    while val >= 0x80 {
        out.push((val as u8) | 0x80);
        val >>= 7;
    }
    out.push(val as u8);
}

#[inline]
fn read_varint_u64(bytes: &[u8], cursor: &mut usize) -> Option<u64> {
    let mut result = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        let &byte = bytes.get(*cursor)?;
        *cursor += 1;
        let low = (byte & 0x7F) as u64;
        if shift == 63 && (byte & 0xFE) != 0 {
            return None;
        }
        result |= low << shift;
        if (byte & 0x80) == 0 {
            return Some(result);
        }
        shift += 7;
    }
    None
}

#[inline]
fn zigzag_encode(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[inline]
fn zigzag_decode(v: u64) -> i64 {
    ((v >> 1) as i64) ^ (-((v & 1) as i64))
}

fn encode_value(val: &MetaValue, out: &mut Vec<u8>) {
    match val {
        MetaValue::Null => out.push(TAG_NULL),
        MetaValue::Bool(false) => out.push(TAG_FALSE),
        MetaValue::Bool(true) => out.push(TAG_TRUE),
        MetaValue::Int(i) => {
            out.push(TAG_INT);
            write_varint_u64(zigzag_encode(*i), out);
        }
        MetaValue::Float(f) => {
            let f = if *f == 0.0 { 0.0 } else { *f };
            out.push(TAG_FLOAT);
            out.extend_from_slice(&f.to_le_bytes());
        }
        MetaValue::Str(s) => {
            out.push(TAG_STR);
            write_varint_u64(s.len() as u64, out);
            out.extend_from_slice(s.as_bytes());
        }
        MetaValue::Array(items) => {
            let mut body = Vec::new();
            write_varint_u64(items.len() as u64, &mut body);
            for item in items {
                encode_value(item, &mut body);
            }
            out.push(TAG_ARRAY);
            write_varint_u64(body.len() as u64, out);
            out.extend_from_slice(&body);
        }
        MetaValue::Object(entries) => {
            // Ensure sorted even if caller constructed `MetaValue::Object` directly.
            let is_sorted = entries.windows(2).all(|w| w[0].0 < w[1].0);
            let mut body = Vec::new();
            if is_sorted {
                write_varint_u64(entries.len() as u64, &mut body);
                for (k, v) in entries {
                    write_varint_u64(k.len() as u64, &mut body);
                    body.extend_from_slice(k.as_bytes());
                    encode_value(v, &mut body);
                }
            } else {
                let mut cloned = entries.clone();
                normalize_object_entries(&mut cloned);
                write_varint_u64(cloned.len() as u64, &mut body);
                for (k, v) in &cloned {
                    write_varint_u64(k.len() as u64, &mut body);
                    body.extend_from_slice(k.as_bytes());
                    encode_value(v, &mut body);
                }
            }
            out.push(TAG_OBJECT);
            write_varint_u64(body.len() as u64, out);
            out.extend_from_slice(&body);
        }
    }
}

fn decode_value(bytes: &[u8], cursor: &mut usize, depth: usize) -> EngineResult<MetaValue> {
    if depth > MAX_META_DEPTH {
        return Err(EngineError::corrupt("metadata nesting exceeds max depth"));
    }
    let &tag = bytes
        .get(*cursor)
        .ok_or_else(|| EngineError::corrupt("unexpected end of metadata TLV"))?;
    *cursor += 1;

    match tag {
        TAG_NULL => Ok(MetaValue::Null),
        TAG_FALSE => Ok(MetaValue::Bool(false)),
        TAG_TRUE => Ok(MetaValue::Bool(true)),
        TAG_INT => {
            let zz = read_varint_u64(bytes, cursor)
                .ok_or_else(|| EngineError::corrupt("invalid int varint in metadata"))?;
            Ok(MetaValue::Int(zigzag_decode(zz)))
        }
        TAG_FLOAT => {
            let slice = bytes
                .get(*cursor..*cursor + 8)
                .ok_or_else(|| EngineError::corrupt("truncated float in metadata"))?;
            *cursor += 8;
            let mut arr = [0u8; 8];
            arr.copy_from_slice(slice);
            let f = f64::from_le_bytes(arr);
            if !f.is_finite() {
                return Err(EngineError::corrupt("non-finite float in metadata"));
            }
            Ok(MetaValue::Float(f))
        }
        TAG_STR => {
            let len = read_varint_u64(bytes, cursor)
                .ok_or_else(|| EngineError::corrupt("invalid string length in metadata"))?
                as usize;
            let end = cursor
                .checked_add(len)
                .ok_or_else(|| EngineError::corrupt("string length overflow in metadata"))?;
            let slice = bytes
                .get(*cursor..end)
                .ok_or_else(|| EngineError::corrupt("truncated string in metadata"))?;
            *cursor = end;
            let s = std::str::from_utf8(slice)
                .map_err(|_| EngineError::corrupt("invalid UTF-8 string in metadata"))?;
            Ok(MetaValue::Str(s.to_string()))
        }
        TAG_ARRAY => {
            let body_len = read_varint_u64(bytes, cursor)
                .ok_or_else(|| EngineError::corrupt("invalid array length in metadata"))?
                as usize;
            let body_end = cursor
                .checked_add(body_len)
                .ok_or_else(|| EngineError::corrupt("array length overflow in metadata"))?;
            let body = bytes
                .get(*cursor..body_end)
                .ok_or_else(|| EngineError::corrupt("truncated array in metadata"))?;
            *cursor = body_end;

            let mut bc = 0usize;
            let count = read_varint_u64(body, &mut bc)
                .ok_or_else(|| EngineError::corrupt("invalid array count in metadata"))?
                as usize;
            let mut items = Vec::with_capacity(count.min(body.len()));
            for _ in 0..count {
                items.push(decode_value(body, &mut bc, depth + 1)?);
            }
            if bc != body.len() {
                return Err(EngineError::corrupt("trailing bytes inside metadata array"));
            }
            Ok(MetaValue::Array(items))
        }
        TAG_OBJECT => {
            let body_len = read_varint_u64(bytes, cursor)
                .ok_or_else(|| EngineError::corrupt("invalid object length in metadata"))?
                as usize;
            let body_end = cursor
                .checked_add(body_len)
                .ok_or_else(|| EngineError::corrupt("object length overflow in metadata"))?;
            let body = bytes
                .get(*cursor..body_end)
                .ok_or_else(|| EngineError::corrupt("truncated object in metadata"))?;
            *cursor = body_end;

            let mut bc = 0usize;
            let count = read_varint_u64(body, &mut bc)
                .ok_or_else(|| EngineError::corrupt("invalid object count in metadata"))?
                as usize;
            let mut entries = Vec::with_capacity(count.min(body.len()));
            for _ in 0..count {
                let klen = read_varint_u64(body, &mut bc)
                    .ok_or_else(|| EngineError::corrupt("invalid key length in metadata"))?
                    as usize;
                let kend = bc
                    .checked_add(klen)
                    .ok_or_else(|| EngineError::corrupt("key length overflow in metadata"))?;
                let kslice = body
                    .get(bc..kend)
                    .ok_or_else(|| EngineError::corrupt("truncated key in metadata"))?;
                bc = kend;
                let key = std::str::from_utf8(kslice)
                    .map_err(|_| EngineError::corrupt("invalid UTF-8 key in metadata"))?;
                let val = decode_value(body, &mut bc, depth + 1)?;
                entries.push((key.to_string(), val));
            }
            if bc != body.len() {
                return Err(EngineError::corrupt(
                    "trailing bytes inside metadata object",
                ));
            }
            Ok(MetaValue::Object(entries))
        }
        _ => Err(EngineError::corrupt(format!(
            "unknown metadata TLV tag {tag:#04x}"
        ))),
    }
}

/// Zero-allocation borrowed reference into a TLV-encoded metadata value.
#[derive(Debug, Clone, Copy)]
pub enum MetaRef<'a> {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(&'a str),
    /// Body bytes of an encoded array (starts with `varint(count)` + elements).
    Array(&'a [u8]),
    /// Body bytes of an encoded object (starts with `varint(count)` + sorted entries).
    Object(&'a [u8]),
}

/// Iterator over elements of a `MetaRef::Array`.
pub struct ArrayRefIter<'a> {
    body: &'a [u8],
    cursor: usize,
    remaining: usize,
}

impl<'a> Iterator for ArrayRefIter<'a> {
    type Item = MetaRef<'a>;

    #[inline]
    fn next(&mut self) -> Option<MetaRef<'a>> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        read_meta_ref_at(self.body, &mut self.cursor)
    }
}

impl<'a> MetaRef<'a> {
    /// Iterate elements if this is an `Array`.
    #[inline]
    pub fn array_iter(self) -> Option<ArrayRefIter<'a>> {
        let MetaRef::Array(body) = self else {
            return None;
        };
        let mut cursor = 0usize;
        let count = read_varint_u64(body, &mut cursor)? as usize;
        Some(ArrayRefIter {
            body,
            cursor,
            remaining: count,
        })
    }

    /// Look up a direct key inside a `MetaRef::Object` (keys are sorted ascending).
    #[inline]
    pub fn object_get(self, target_key: &str) -> Option<MetaRef<'a>> {
        let MetaRef::Object(body) = self else {
            return None;
        };
        let mut cursor = 0usize;
        let count = read_varint_u64(body, &mut cursor)? as usize;
        for _ in 0..count {
            let klen = read_varint_u64(body, &mut cursor)? as usize;
            let kend = cursor.checked_add(klen)?;
            let kbytes = body.get(cursor..kend)?;
            cursor = kend;
            let key = std::str::from_utf8(kbytes).ok()?;
            match key.cmp(target_key) {
                Ordering::Equal => return read_meta_ref_at(body, &mut cursor),
                Ordering::Greater => return None, // sorted ascending: early exit!
                Ordering::Less => skip_value(body, &mut cursor)?,
            }
        }
        None
    }

    /// Strict structural equality against a [`MetaValue`] (numeric cross-type
    /// `Int`/`Float` equality is mathematically exact).
    pub fn equals_value(self, target: &MetaValue) -> bool {
        match (self, target) {
            (MetaRef::Null, MetaValue::Null) => true,
            (MetaRef::Bool(a), MetaValue::Bool(b)) => a == *b,
            (MetaRef::Int(a), MetaValue::Int(b)) => a == *b,
            (MetaRef::Int(a), MetaValue::Float(b)) => cmp_int_float(a, *b) == Ordering::Equal,
            (MetaRef::Float(a), MetaValue::Int(b)) => cmp_int_float(*b, a) == Ordering::Equal,
            (MetaRef::Float(a), MetaValue::Float(b)) => cmp_finite_f64(a, *b) == Ordering::Equal,
            (MetaRef::Str(a), MetaValue::Str(b)) => a == b.as_str(),
            (MetaRef::Array(body), MetaValue::Array(target_items)) => {
                let mut cursor = 0usize;
                let Some(count) = read_varint_u64(body, &mut cursor) else {
                    return false;
                };
                if count as usize != target_items.len() {
                    return false;
                }
                for item in target_items {
                    let Some(elem) = read_meta_ref_at(body, &mut cursor) else {
                        return false;
                    };
                    if !elem.equals_value(item) {
                        return false;
                    }
                }
                true
            }
            (MetaRef::Object(body), MetaValue::Object(target_entries)) => {
                let mut cursor = 0usize;
                let Some(count) = read_varint_u64(body, &mut cursor) else {
                    return false;
                };
                if count as usize != target_entries.len() {
                    return false;
                }
                for (tk, tv) in target_entries {
                    let Some(klen) = read_varint_u64(body, &mut cursor) else {
                        return false;
                    };
                    let Some(kend) = cursor.checked_add(klen as usize) else {
                        return false;
                    };
                    let Some(kbytes) = body.get(cursor..kend) else {
                        return false;
                    };
                    cursor = kend;
                    if kbytes != tk.as_bytes() {
                        return false;
                    }
                    let Some(val) = read_meta_ref_at(body, &mut cursor) else {
                        return false;
                    };
                    if !val.equals_value(tv) {
                        return false;
                    }
                }
                true
            }
            _ => false,
        }
    }
}

#[inline]
fn read_meta_ref_at<'a>(bytes: &'a [u8], cursor: &mut usize) -> Option<MetaRef<'a>> {
    let &tag = bytes.get(*cursor)?;
    *cursor += 1;
    match tag {
        TAG_NULL => Some(MetaRef::Null),
        TAG_FALSE => Some(MetaRef::Bool(false)),
        TAG_TRUE => Some(MetaRef::Bool(true)),
        TAG_INT => {
            let zz = read_varint_u64(bytes, cursor)?;
            Some(MetaRef::Int(zigzag_decode(zz)))
        }
        TAG_FLOAT => {
            let slice = bytes.get(*cursor..*cursor + 8)?;
            *cursor += 8;
            let mut arr = [0u8; 8];
            arr.copy_from_slice(slice);
            Some(MetaRef::Float(f64::from_le_bytes(arr)))
        }
        TAG_STR => {
            let len = read_varint_u64(bytes, cursor)? as usize;
            let end = cursor.checked_add(len)?;
            let slice = bytes.get(*cursor..end)?;
            *cursor = end;
            let s = std::str::from_utf8(slice).ok()?;
            Some(MetaRef::Str(s))
        }
        TAG_ARRAY => {
            let body_len = read_varint_u64(bytes, cursor)? as usize;
            let end = cursor.checked_add(body_len)?;
            let body = bytes.get(*cursor..end)?;
            *cursor = end;
            Some(MetaRef::Array(body))
        }
        TAG_OBJECT => {
            let body_len = read_varint_u64(bytes, cursor)? as usize;
            let end = cursor.checked_add(body_len)?;
            let body = bytes.get(*cursor..end)?;
            *cursor = end;
            Some(MetaRef::Object(body))
        }
        _ => None,
    }
}

#[inline]
fn skip_value(bytes: &[u8], cursor: &mut usize) -> Option<()> {
    let &tag = bytes.get(*cursor)?;
    *cursor += 1;
    match tag {
        TAG_NULL | TAG_FALSE | TAG_TRUE => Some(()),
        TAG_INT => {
            read_varint_u64(bytes, cursor)?;
            Some(())
        }
        TAG_FLOAT => {
            let end = cursor.checked_add(8)?;
            if end > bytes.len() {
                return None;
            }
            *cursor = end;
            Some(())
        }
        TAG_STR | TAG_ARRAY | TAG_OBJECT => {
            let len = read_varint_u64(bytes, cursor)? as usize;
            let end = cursor.checked_add(len)?;
            if end > bytes.len() {
                return None;
            }
            *cursor = end;
            Some(())
        }
        _ => None,
    }
}

/// Zero-allocation field path reader over TLV bytes.
///
/// If `segments.len() > 1`, checks the literal dotted key (`full_path`) on the
/// root object first so keys containing literal `.` characters are resolved
/// accurately, then falls back to traversing nested objects segment-by-segment.
pub fn read_path_ref<'a>(
    bytes: &'a [u8],
    full_path: &str,
    segments: &[&str],
) -> Option<MetaRef<'a>> {
    if bytes.is_empty() {
        return None;
    }
    let mut cursor = 0usize;
    let root = read_meta_ref_at(bytes, &mut cursor)?;
    if segments.is_empty() {
        return Some(root);
    }
    if segments.len() > 1
        && let Some(literal) = root.object_get(full_path)
    {
        return Some(literal);
    }
    let mut cur = root;
    for &seg in segments {
        cur = cur.object_get(seg)?;
    }
    Some(cur)
}

// ---------------------------------------------------------------------------
// Lazy FieldIndex
// ---------------------------------------------------------------------------

/// Lazy per-field index supporting O(1) `$exists`, `$eq`, `$in`, `$contains*`,
/// and O(log N) binary-search `$gt/$gte/$lt/$lte` range evaluation.
#[derive(Debug, Clone)]
pub struct FieldIndex {
    /// Cached dot-path segments for incremental updates on `push`.
    segments: Vec<String>,
    /// Rows where this field path is present (including explicit `null`).
    pub present: RowBitset,
    /// Rows where this field path is present and NOT `null`.
    pub non_null: RowBitset,
    /// Rows where this field value is an `Array`.
    pub is_array: RowBitset,
    /// Inverted posting lists for scalar field values (strings > 256B skipped).
    pub inverted: HashMap<ScalarKey, Vec<u32>>,
    /// Inverted posting lists for scalar elements inside `Array` field values.
    pub array_elem_inverted: HashMap<ScalarKey, Vec<u32>>,
    /// Sorted `(numeric_value, row)` entries for binary-search range queries.
    numeric: Vec<(NumKey, u32)>,
    numeric_sorted: bool,
    /// `true` if any row had a string > `MAX_INDEXED_STR_LEN` or non-scalar array item.
    pub has_unindexed_long_strings: bool,
}

impl FieldIndex {
    fn new(path: &str, slots: usize) -> Self {
        Self {
            segments: path.split('.').map(str::to_string).collect(),
            present: RowBitset::new(slots),
            non_null: RowBitset::new(slots),
            is_array: RowBitset::new(slots),
            inverted: HashMap::new(),
            array_elem_inverted: HashMap::new(),
            numeric: Vec::new(),
            numeric_sorted: true,
            has_unindexed_long_strings: false,
        }
    }

    fn push_slot(&mut self, path: &str, row: u32, raw: &[u8]) {
        self.present.push(false);
        self.non_null.push(false);
        self.is_array.push(false);
        if !raw.is_empty() {
            self.index_row(path, row, raw);
        }
    }

    fn ensure_slots(&mut self, slots: usize) {
        if self.present.len() < slots {
            self.present.resize(slots, false);
            self.non_null.resize(slots, false);
            self.is_array.resize(slots, false);
        }
    }

    fn index_row(&mut self, path: &str, row: u32, raw: &[u8]) {
        let seg_refs: Vec<&str> = self.segments.iter().map(String::as_str).collect();
        let Some(val) = read_path_ref(raw, path, &seg_refs) else {
            return;
        };
        let row_idx = row as usize;
        self.present.set(row_idx);

        match val {
            MetaRef::Null => {}
            MetaRef::Bool(b) => {
                self.non_null.set(row_idx);
                self.inverted
                    .entry(ScalarKey::Bool(b))
                    .or_default()
                    .push(row);
            }
            MetaRef::Int(i) => {
                self.non_null.set(row_idx);
                self.inverted
                    .entry(ScalarKey::Int(i))
                    .or_default()
                    .push(row);
                self.push_numeric(NumKey::Int(i), row);
            }
            MetaRef::Float(f) => {
                self.non_null.set(row_idx);
                if let Some(key) = ScalarKey::from_f64(f) {
                    self.inverted.entry(key).or_default().push(row);
                }
                if f.is_finite() {
                    self.push_numeric(NumKey::from_f64(f), row);
                }
            }
            MetaRef::Str(s) => {
                self.non_null.set(row_idx);
                if s.len() <= MAX_INDEXED_STR_LEN {
                    self.inverted
                        .entry(ScalarKey::Str(s.to_string()))
                        .or_default()
                        .push(row);
                } else {
                    self.has_unindexed_long_strings = true;
                }
            }
            MetaRef::Array(_) => {
                self.non_null.set(row_idx);
                self.is_array.set(row_idx);
                if let Some(iter) = val.array_iter() {
                    for elem in iter {
                        match elem {
                            MetaRef::Str(s) if s.len() > MAX_INDEXED_STR_LEN => {
                                self.has_unindexed_long_strings = true;
                            }
                            _ => {
                                if let Some(key) = ScalarKey::from_meta_ref(elem) {
                                    let list = self.array_elem_inverted.entry(key).or_default();
                                    if list.last().copied() != Some(row) {
                                        list.push(row);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            MetaRef::Object(_) => {
                self.non_null.set(row_idx);
            }
        }
    }

    #[inline]
    fn push_numeric(&mut self, key: NumKey, row: u32) {
        if self.numeric_sorted
            && let Some(&(last_k, _)) = self.numeric.last()
            && key < last_k
        {
            self.numeric_sorted = false;
        }
        self.numeric.push((key, row));
    }

    /// Return the sorted numeric slice, sorting lazily if needed.
    pub fn numeric_sorted(&mut self) -> &[(NumKey, u32)] {
        if !self.numeric_sorted {
            self.numeric
                .sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            self.numeric_sorted = true;
        }
        &self.numeric
    }

    fn memory_bytes(&self) -> usize {
        let inv_bytes: usize = self
            .inverted
            .iter()
            .map(|(k, v)| scalar_key_bytes(k) + v.capacity() * std::mem::size_of::<u32>() + 32)
            .sum();
        let arr_bytes: usize = self
            .array_elem_inverted
            .iter()
            .map(|(k, v)| scalar_key_bytes(k) + v.capacity() * std::mem::size_of::<u32>() + 32)
            .sum();
        self.present.memory_bytes()
            + self.non_null.memory_bytes()
            + self.is_array.memory_bytes()
            + inv_bytes
            + arr_bytes
            + self.numeric.capacity() * std::mem::size_of::<(NumKey, u32)>()
    }
}

fn scalar_key_bytes(key: &ScalarKey) -> usize {
    std::mem::size_of::<ScalarKey>()
        + match key {
            ScalarKey::Str(s) => s.capacity(),
            _ => 0,
        }
}

// ---------------------------------------------------------------------------
// Interior-mutable index cache (keeps Engine::search(&self) Send + Sync)
// ---------------------------------------------------------------------------

#[derive(Default)]
struct IndexCache(Mutex<HashMap<String, FieldIndex>>);

impl fmt::Debug for IndexCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.0.lock().map(|m| m.len()).unwrap_or(0);
        f.debug_struct("IndexCache")
            .field("fields", &count)
            .finish()
    }
}

impl Clone for IndexCache {
    fn clone(&self) -> Self {
        let cloned = self.0.lock().map(|m| m.clone()).unwrap_or_default();
        Self(Mutex::new(cloned))
    }
}

// ---------------------------------------------------------------------------
// MetaStore
// ---------------------------------------------------------------------------

/// Row-aligned compact metadata arena with lazy per-field indexes.
#[derive(Debug, Clone, Default)]
pub struct MetaStore {
    blob: Vec<u8>,
    spans: Vec<(u32, u32)>,
    present_count: usize,
    indexes: IndexCache,
}

impl MetaStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an empty `MetaStore` pre-aligned to `slots` rows (all `Missing`).
    pub fn with_slots(slots: usize) -> Self {
        Self {
            blob: Vec::new(),
            spans: vec![(0, 0); slots],
            present_count: 0,
            indexes: IndexCache::default(),
        }
    }

    /// Total row slots tracked (aligned with `Engine`'s storage slots).
    #[inline]
    pub fn len_slots(&self) -> usize {
        self.spans.len()
    }

    /// Number of rows with a present payload.
    #[inline]
    pub fn present_count(&self) -> usize {
        self.present_count
    }

    /// `true` when zero rows have metadata payloads.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.present_count == 0
    }

    /// Number of lazily indexed field paths currently cached.
    pub fn indexed_fields_count(&self) -> usize {
        self.indexes.0.lock().map(|m| m.len()).unwrap_or(0)
    }

    /// Approximate heap usage in bytes (TLV arena + spans + lazy field indexes).
    pub fn memory_bytes(&self) -> usize {
        let index_bytes = self
            .indexes
            .0
            .lock()
            .map(|m| {
                m.iter()
                    .map(|(k, v)| k.capacity() + v.memory_bytes() + 32)
                    .sum::<usize>()
            })
            .unwrap_or(0);
        self.blob.capacity()
            + self.spans.capacity() * std::mem::size_of::<(u32, u32)>()
            + index_bytes
    }

    /// Raw TLV bytes for `row`, or empty slice `&[]` if missing / out of range.
    #[inline]
    pub fn raw_row(&self, row: usize) -> &[u8] {
        let Some(&(offset, len)) = self.spans.get(row) else {
            return &[];
        };
        if len == 0 {
            return &[];
        }
        let start = offset as usize;
        let Some(end) = start.checked_add(len as usize) else {
            return &[];
        };
        self.blob.get(start..end).unwrap_or(&[])
    }

    /// Decode a row's metadata payload on demand.
    pub fn get(&self, row: usize) -> Option<MetaValue> {
        let raw = self.raw_row(row);
        if raw.is_empty() {
            return None;
        }
        MetaValue::decode_tlv(raw).ok()
    }

    /// Append a new row slot (synchronised with vector push).
    pub fn push(&mut self, value: Option<&MetaValue>) {
        let row = self.spans.len() as u32;
        let span = match value {
            Some(val) => {
                let start = self.blob.len();
                encode_value(val, &mut self.blob);
                let len = self.blob.len().saturating_sub(start);
                if let (Ok(off), Ok(l)) = (u32::try_from(start), u32::try_from(len))
                    && l > 0
                {
                    self.present_count += 1;
                    (off, l)
                } else {
                    self.blob.truncate(start);
                    (0, 0)
                }
            }
            None => (0, 0),
        };
        self.spans.push(span);

        let raw = if span.1 > 0 {
            let s = span.0 as usize;
            self.blob.get(s..s + span.1 as usize).unwrap_or(&[])
        } else {
            &[]
        };

        if let Ok(map) = self.indexes.0.get_mut() {
            for (path, idx) in map.iter_mut() {
                idx.push_slot(path, row, raw);
            }
        }
    }

    /// Pad `spans` with empty slots up to `slots`.
    pub fn ensure_slots(&mut self, slots: usize) {
        if self.spans.len() < slots {
            self.spans.resize(slots, (0, 0));
            if let Ok(map) = self.indexes.0.get_mut() {
                for idx in map.values_mut() {
                    idx.ensure_slots(slots);
                }
            }
        }
    }

    /// Set or replace metadata for an existing row slot.
    pub fn set(&mut self, row: usize, value: Option<&MetaValue>) {
        if row >= self.spans.len() {
            self.ensure_slots(row + 1);
        }

        let old_had_payload = self.spans.get(row).is_some_and(|&(_, len)| len > 0);
        if old_had_payload {
            self.present_count = self.present_count.saturating_sub(1);
            // Overwriting or clearing a previously populated live row invalidates
            // cached inverted/range indexes so no stale entries can survive.
            if let Ok(map) = self.indexes.0.get_mut() {
                map.clear();
            }
        }

        let new_span = match value {
            Some(val) => {
                let start = self.blob.len();
                encode_value(val, &mut self.blob);
                let len = self.blob.len().saturating_sub(start);
                if let (Ok(off), Ok(l)) = (u32::try_from(start), u32::try_from(len))
                    && l > 0
                {
                    self.present_count += 1;
                    (off, l)
                } else {
                    self.blob.truncate(start);
                    (0, 0)
                }
            }
            None => (0, 0),
        };

        if let Some(slot) = self.spans.get_mut(row) {
            *slot = new_span;
        }

        // If row was previously empty and indexes are still active, update incrementally.
        if !old_had_payload && new_span.1 > 0 {
            let s = new_span.0 as usize;
            let raw = self.blob.get(s..s + new_span.1 as usize).unwrap_or(&[]);
            if let Ok(map) = self.indexes.0.get_mut() {
                for (path, idx) in map.iter_mut() {
                    idx.ensure_slots(self.spans.len());
                    idx.index_row(path, row as u32, raw);
                }
            }
        }
    }

    /// Clear a tombstoned row's span (called when a row is removed or replaced
    /// via tombstone). Live bitset masking already excludes tombstoned rows
    /// from filter results, so cached indexes stay valid.
    pub fn clear_row(&mut self, row: usize) {
        if let Some(slot) = self.spans.get_mut(row)
            && slot.1 > 0
        {
            *slot = (0, 0);
            self.present_count = self.present_count.saturating_sub(1);
            if let Ok(map) = self.indexes.0.get_mut() {
                for idx in map.values_mut() {
                    idx.present.clear(row);
                    idx.non_null.clear(row);
                    idx.is_array.clear(row);
                }
            }
        }
    }

    /// Rebuild `blob` and `spans` densely in the new row order (`keep[new_row] == old_row`),
    /// reclaiming all dead payload bytes and clearing lazy field indexes.
    pub fn retain_rows(&mut self, keep: &[u32]) {
        if self.present_count == 0 {
            self.blob.clear();
            self.spans.clear();
            self.spans.resize(keep.len(), (0, 0));
            if let Ok(map) = self.indexes.0.get_mut() {
                map.clear();
            }
            return;
        }

        let mut total_bytes = 0usize;
        for &old in keep {
            if let Some(&(_, len)) = self.spans.get(old as usize) {
                total_bytes = total_bytes.saturating_add(len as usize);
            }
        }

        let mut new_blob = Vec::with_capacity(total_bytes);
        let mut new_spans = Vec::with_capacity(keep.len());
        let mut new_present = 0usize;

        for &old in keep {
            let raw = self.raw_row(old as usize);
            if raw.is_empty() {
                new_spans.push((0, 0));
            } else {
                let off = new_blob.len() as u32;
                let len = raw.len() as u32;
                new_blob.extend_from_slice(raw);
                new_spans.push((off, len));
                new_present += 1;
            }
        }

        self.blob = new_blob;
        self.spans = new_spans;
        self.present_count = new_present;
        if let Ok(map) = self.indexes.0.get_mut() {
            map.clear();
        }
    }

    /// Drop all stored metadata and cached indexes.
    pub fn clear(&mut self) {
        self.blob.clear();
        self.spans.clear();
        self.present_count = 0;
        if let Ok(map) = self.indexes.0.get_mut() {
            map.clear();
        }
    }

    /// Access or lazily build a [`FieldIndex`] for `path` (if within the
    /// `MAX_INDEXED_FIELDS` cap), invoking `f` with a mutable reference to the
    /// index while holding the cache lock. Returns `None` if the index cap is
    /// already full for another set of fields (caller falls back to direct TLV scan).
    pub(crate) fn with_field_index<R>(
        &self,
        path: &str,
        f: impl FnOnce(&mut FieldIndex) -> R,
    ) -> Option<R> {
        let mut map = self.indexes.0.lock().ok()?;
        if !map.contains_key(path) {
            if map.len() >= MAX_INDEXED_FIELDS {
                return None;
            }
            let slots = self.spans.len();
            let mut idx = FieldIndex::new(path, slots);
            for row in 0..slots {
                let raw = self.raw_row(row);
                if !raw.is_empty() {
                    idx.index_row(path, row as u32, raw);
                }
            }
            map.insert(path.to_string(), idx);
        }
        let idx = map.get_mut(path)?;
        Some(f(idx))
    }

    // -- LVD3 snapshot helpers --------------------------------------------

    /// Encode rows in `row_order` as length-prefixed raw TLV spans for `LVD3`.
    pub(crate) fn encode_rows_for_snapshot(&self, row_order: &[u32]) -> Vec<u8> {
        let mut est = row_order.len() * 2;
        for &row in row_order {
            est = est.saturating_add(self.raw_row(row as usize).len());
        }
        let mut out = Vec::with_capacity(est);
        for &row in row_order {
            let raw = self.raw_row(row as usize);
            write_varint_u64(raw.len() as u64, &mut out);
            out.extend_from_slice(raw);
        }
        out
    }

    /// Decode `count` length-prefixed TLV rows from an `LVD3` metadata section.
    pub(crate) fn decode_rows_from_snapshot(bytes: &[u8], count: usize) -> EngineResult<Self> {
        let mut cursor = 0usize;
        let mut blob = Vec::with_capacity(bytes.len());
        let mut spans = Vec::with_capacity(count.min(bytes.len().saturating_add(1)));
        let mut present_count = 0usize;

        for _ in 0..count {
            let len = read_varint_u64(bytes, &mut cursor)
                .ok_or_else(|| EngineError::corrupt("invalid payload length varint in LVD3"))?
                as usize;
            if len == 0 {
                spans.push((0, 0));
                continue;
            }
            let end = cursor
                .checked_add(len)
                .ok_or_else(|| EngineError::corrupt("payload length overflow in LVD3"))?;
            let slice = bytes
                .get(cursor..end)
                .ok_or_else(|| EngineError::corrupt("truncated payload TLV in LVD3"))?;
            cursor = end;

            // Validate TLV structure on load so corrupt snapshots are rejected cleanly.
            let mut vc = 0usize;
            let _ = decode_value(slice, &mut vc, 0)?;
            if vc != slice.len() {
                return Err(EngineError::corrupt(
                    "trailing bytes inside LVD3 payload TLV",
                ));
            }

            let off = u32::try_from(blob.len())
                .map_err(|_| EngineError::corrupt("metadata arena exceeds 4 GiB"))?;
            let len_u32 = u32::try_from(slice.len())
                .map_err(|_| EngineError::corrupt("single metadata payload exceeds 4 GiB"))?;
            blob.extend_from_slice(slice);
            spans.push((off, len_u32));
            present_count += 1;
        }

        if cursor != bytes.len() {
            return Err(EngineError::corrupt(
                "trailing bytes in LVD3 metadata section",
            ));
        }

        Ok(Self {
            blob,
            spans,
            present_count,
            indexes: IndexCache::default(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tlv_roundtrip_all_types_and_dot_paths() {
        let val = MetaValue::object([
            ("z", MetaValue::Int(-42)),
            ("a", MetaValue::Bool(true)),
            ("b", MetaValue::Bool(false)),
            ("n", MetaValue::Null),
            ("f", MetaValue::Float(3.5)),
            ("s", MetaValue::Str("hello world".into())),
            (
                "arr",
                MetaValue::Array(vec![
                    MetaValue::Int(1),
                    MetaValue::Str("two".into()),
                    MetaValue::Null,
                ]),
            ),
            (
                "meta",
                MetaValue::object([("folder", MetaValue::Str("docs/rust".into()))]),
            ),
            ("a.b", MetaValue::Str("literal-dot".into())),
        ]);

        let mut buf = Vec::new();
        val.encode_tlv(&mut buf);
        let decoded = MetaValue::decode_tlv(&buf).expect("decode");
        assert_eq!(decoded, val);

        // Zero-alloc path lookups.
        assert!(matches!(
            read_path_ref(&buf, "z", &["z"]),
            Some(MetaRef::Int(-42))
        ));
        assert!(matches!(
            read_path_ref(&buf, "meta.folder", &["meta", "folder"]),
            Some(MetaRef::Str("docs/rust"))
        ));
        // Literal dotted key checked before nested walk.
        assert!(matches!(
            read_path_ref(&buf, "a.b", &["a", "b"]),
            Some(MetaRef::Str("literal-dot"))
        ));
        assert!(read_path_ref(&buf, "missing", &["missing"]).is_none());
    }

    #[test]
    fn exact_int_float_comparison_edges() {
        assert_eq!(cmp_int_float(0, -0.0), Ordering::Equal);
        assert_eq!(cmp_int_float(3, 3.0), Ordering::Equal);
        assert_eq!(cmp_int_float(3, 3.5), Ordering::Less);
        assert_eq!(cmp_int_float(-2, -2.5), Ordering::Greater);
        assert_eq!(cmp_int_float(-3, -2.5), Ordering::Less);
        assert_eq!(
            cmp_int_float(9_007_199_254_740_993, 9_007_199_254_740_992.0),
            Ordering::Greater
        );
        assert_eq!(
            cmp_int_float(i64::MAX, 9_223_372_036_854_775_808.0),
            Ordering::Less
        );
        assert_eq!(
            cmp_int_float(i64::MIN, -9_223_372_036_854_775_808.0),
            Ordering::Equal
        );
    }

    #[test]
    fn meta_store_lifecycle_and_snapshot_roundtrip() {
        let mut store = MetaStore::new();
        let v0 = MetaValue::object([("kb", MetaValue::Str("kb-1".into()))]);
        let v2 = MetaValue::object([("kb", MetaValue::Str("kb-2".into()))]);
        store.push(Some(&v0));
        store.push(None);
        store.push(Some(&v2));
        assert_eq!(store.len_slots(), 3);
        assert_eq!(store.present_count(), 2);
        assert_eq!(store.get(0), Some(v0.clone()));
        assert_eq!(store.get(1), None);
        assert_eq!(store.get(2), Some(v2.clone()));

        let encoded = store.encode_rows_for_snapshot(&[2, 1, 0]);
        let restored = MetaStore::decode_rows_from_snapshot(&encoded, 3).expect("decode snapshot");
        assert_eq!(restored.present_count(), 2);
        assert_eq!(restored.get(0), Some(v2.clone()));
        assert_eq!(restored.get(1), None);
        assert_eq!(restored.get(2), Some(v0.clone()));

        store.retain_rows(&[2, 0]);
        assert_eq!(store.len_slots(), 2);
        assert_eq!(store.present_count(), 2);
        assert_eq!(store.get(0), Some(v2));
        assert_eq!(store.get(1), Some(v0));
    }
}
