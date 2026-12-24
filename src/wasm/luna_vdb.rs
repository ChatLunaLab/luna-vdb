//! wasm-bindgen surface.
//!
//! # The contract
//!
//! **Nothing in this module panics on user input, and no bad argument can
//! leave a handle unusable.** Every fallible operation returns
//! `Result<_, JsValue>`, which `wasm-bindgen` turns into a normal throwable JS
//! `Error`.
//!
//! # Why the structured arguments are `JsValue`
//!
//! `index`, `add`, `upsert`, `remove`, and `search` options take their
//! structured arguments as raw `JsValue` and decode them inside the method
//! body so a malformed argument turns into a normal catchable JS `TypeError`
//! without ever poisoning or locking the `&mut self` handle borrow.

use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;

use crate::engine::{
    self, CompiledFilter, Engine, IndexOptions, MetaValue,
    meta::MAX_META_DEPTH,
    types::{Distance, EngineError, Quantization},
};
use crate::utils::set_panic_hook;

// ---------------------------------------------------------------------------
// Transfer types (for TypeScript definitions via tsify)
// ---------------------------------------------------------------------------

/// A single `(id, vector, payload?)` entry, as consumed by `index`/`add`/`upsert`.
#[derive(serde::Serialize, serde::Deserialize, tsify::Tsify, Debug, Clone, PartialEq, Default)]
#[tsify(from_wasm_abi, into_wasm_abi)]
pub struct EmbeddedResource {
    pub id: String,
    pub embeddings: Vec<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[tsify(optional, type = "unknown")]
    pub payload: Option<MetaValue>,
}

/// A batch of [`EmbeddedResource`].
#[derive(serde::Serialize, serde::Deserialize, tsify::Tsify, Debug, Clone, PartialEq)]
#[tsify(from_wasm_abi, into_wasm_abi)]
pub struct Resource {
    pub embeddings: Vec<EmbeddedResource>,
}

/// One search hit.
#[derive(serde::Serialize, serde::Deserialize, tsify::Tsify, PartialEq, Debug)]
#[tsify(from_wasm_abi, into_wasm_abi)]
pub struct Neighbor {
    pub id: String,
    pub distance: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[tsify(optional, type = "unknown")]
    pub payload: Option<MetaValue>,
}

/// Search options for `search`, `searchExact`, and `searchWithOptions`.
#[derive(serde::Serialize, serde::Deserialize, tsify::Tsify, Debug, Clone, Default)]
#[tsify(from_wasm_abi)]
#[serde(default, rename_all = "camelCase")]
pub struct SearchOptions {
    /// Minato-aligned structured metadata filter pushed down into Rust.
    #[tsify(optional, type = "Record<string, unknown>")]
    pub filter: Option<MetaValue>,
    /// Leading matching results to skip (pagination). Default `0`.
    pub offset: Option<usize>,
    /// Attach decoded metadata `payload` on each returned neighbor. Default `false`.
    pub include_payload: Option<bool>,
}

/// Search results plus diagnostics.
#[derive(serde::Serialize, serde::Deserialize, tsify::Tsify, PartialEq, Debug, Default)]
#[tsify(from_wasm_abi, into_wasm_abi)]
#[serde(rename_all = "camelCase")]
pub struct SearchResult {
    pub neighbors: Vec<Neighbor>,
    /// Rows examined.
    pub scanned: usize,
    /// Candidates that received an exact / 4-bit rescore.
    pub rescored: usize,
    /// Coarse cells probed.
    pub cells_probed: usize,
    /// `true` when the answer is mathematically exact.
    pub exact: bool,
    /// Exact count of live rows matching `filter`, when a filter was supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[tsify(optional)]
    pub total_matched: Option<usize>,
}

impl From<engine::SearchOutcome> for SearchResult {
    fn from(outcome: engine::SearchOutcome) -> Self {
        Self {
            neighbors: outcome
                .neighbors
                .into_iter()
                .map(|neighbor| Neighbor {
                    id: neighbor.id,
                    distance: neighbor.distance,
                    payload: None,
                })
                .collect(),
            scanned: outcome.candidates_scored,
            rescored: outcome.rescored,
            cells_probed: outcome.cells_probed,
            exact: outcome.exact,
            total_matched: outcome.total_matched,
        }
    }
}

/// Index statistics.
#[derive(serde::Serialize, serde::Deserialize, tsify::Tsify, PartialEq, Debug)]
#[tsify(into_wasm_abi)]
#[serde(rename_all = "camelCase")]
pub struct Stats {
    pub size: usize,
    pub dimension: usize,
    /// `"euclidean" | "cosine" | "dot"`.
    pub distance: String,
    /// Cells in the coarse quantiser; `0` when there is no index.
    pub nlist: usize,
    /// Cells probed per query in approximate mode.
    pub nprobe: usize,
    /// `true` once IVF is in use.
    pub indexed: bool,
    /// `true` when searches are configured as approximate (`approximate: true`).
    pub approximate: bool,
    /// `true` when default searches are effectively exact (unquantized `f32`
    /// and either unindexed, `approximate: false`, or `nprobe >= nlist`).
    pub exact: bool,
    /// `true` once PQ codes are in use.
    pub pq: bool,
    /// Active vector storage quantization: `"none" | "sq8" | "rabitq4"`.
    pub quantization: String,
    /// Rows awaiting compaction.
    pub pending_deletes: usize,
    /// Approximate heap footprint in bytes (vectors + ids + index + metadata).
    pub memory_bytes: usize,
    /// Number of live rows carrying metadata payloads.
    pub payload_count: usize,
    /// Approximate heap footprint of metadata TLV arena + lazy field indexes.
    pub metadata_bytes: usize,
    /// Number of lazily indexed metadata field paths currently cached.
    pub indexed_fields: usize,
    /// Active SIMD backend: `"wasm-simd128" | "scalar"`.
    pub simd: String,
}

/// Construction options, all optional on the JS side.
#[derive(serde::Serialize, serde::Deserialize, tsify::Tsify, Debug, Clone, Default)]
#[tsify(from_wasm_abi)]
#[serde(default, rename_all = "camelCase")]
pub struct LunaOptions {
    /// `"euclidean" | "cosine" | "dot"`.
    pub distance: Option<String>,
    /// Coarse cells. `null` picks `sqrt(size)`.
    pub nlist: Option<usize>,
    /// Cells probed per query in approximate mode.
    pub nprobe: Option<usize>,
    /// PQ subquantisers.
    pub pq_m: Option<usize>,
    /// PQ centroids per subquantiser, max 256.
    pub pq_ksub: Option<usize>,
    /// Corpus size at which the IVF index is built. Default 4096.
    pub ivf_threshold: Option<usize>,
    /// `true` (default) skips product quantisation.
    pub exact_rescore_only: Option<bool>,
    /// `true` (default): approximate search. `false`: exact search.
    pub approximate: Option<bool>,
    /// Vector storage quantization: `"auto" | "none" | "sq8" | "rabitq4"`.
    pub quantization: Option<String>,
}

impl LunaOptions {
    fn into_engine(self) -> Result<IndexOptions, EngineError> {
        let mut options = IndexOptions::default();

        if let Some(distance) = &self.distance {
            options.distance = Distance::parse(distance).ok_or_else(|| {
                EngineError::new(format!(
                    "unknown distance {distance:?}; expected \"euclidean\", \"cosine\" or \"dot\""
                ))
            })?;
        }

        if let Some(nlist) = self.nlist {
            options.nlist = Some(nlist);
        }
        if let Some(nprobe) = self.nprobe {
            options.nprobe = Some(nprobe);
        }
        if let Some(pq_m) = self.pq_m {
            options.pq_m = Some(pq_m);
        }
        if let Some(pq_ksub) = self.pq_ksub {
            options.pq_ksub = Some(pq_ksub);
        }
        if let Some(ivf_threshold) = self.ivf_threshold {
            options.ivf_threshold = ivf_threshold;
        }
        if let Some(exact) = self.exact_rescore_only {
            options.exact_rescore_only = exact;
        }
        if let Some(approximate) = self.approximate {
            options.approximate = approximate;
        }
        if let Some(quantization) = &self.quantization {
            options.quantization = Quantization::parse(quantization).ok_or_else(|| {
                EngineError::new(format!(
                    "unknown quantization {quantization:?}; expected \"auto\", \"none\", \"sq8\" or \"rabitq4\""
                ))
            })?;
        }

        Ok(options)
    }
}

// ---------------------------------------------------------------------------
// Argument decoding & JS <-> MetaValue conversion
// ---------------------------------------------------------------------------

pub(crate) fn to_js(error: EngineError) -> JsValue {
    js_sys::Error::new(&error.message).into()
}

pub(crate) fn type_error(message: &str) -> JsValue {
    js_sys::TypeError::new(message).into()
}

pub(crate) fn decode<T: serde::de::DeserializeOwned>(
    value: JsValue,
    what: &str,
) -> Result<T, JsValue> {
    serde_wasm_bindgen::from_value(value)
        .map_err(|error| type_error(&format!("invalid {what}: {error}")))
}

fn decode_options(value: JsValue) -> Result<IndexOptions, JsValue> {
    if value.is_undefined() || value.is_null() {
        return Ok(IndexOptions::default());
    }
    decode::<LunaOptions>(value, "options")?
        .into_engine()
        .map_err(to_js)
}

pub(crate) fn bytes_from_js(value: &JsValue) -> Result<Vec<u8>, JsValue> {
    if let Some(array) = value.dyn_ref::<js_sys::Uint8Array>() {
        return Ok(array.to_vec());
    }
    if let Some(buffer) = value.dyn_ref::<js_sys::ArrayBuffer>() {
        return Ok(js_sys::Uint8Array::new(buffer).to_vec());
    }
    Err(type_error(
        "snapshot must be a Uint8Array or an ArrayBuffer",
    ))
}

fn header_from_js(value: &JsValue) -> Vec<u8> {
    let view = if let Some(array) = value.dyn_ref::<js_sys::Uint8Array>() {
        array.clone()
    } else if let Some(buffer) = value.dyn_ref::<js_sys::ArrayBuffer>() {
        js_sys::Uint8Array::new(buffer)
    } else {
        return Vec::new();
    };
    view.subarray(0, engine::codec::HEADER_LEN as u32).to_vec()
}

fn is_resource(value: &JsValue) -> bool {
    value.is_object()
        && js_sys::Reflect::has(value, &JsValue::from_str("embeddings")).unwrap_or(false)
}

fn check_query(query: &[f32]) -> Result<(), JsValue> {
    if query.is_empty() {
        return Err(type_error("query vector is empty"));
    }
    match query.iter().position(|value| !value.is_finite()) {
        Some(index) => Err(type_error(&format!(
            "query has a non-finite value (NaN or infinity) at index {index}"
        ))),
        None => Ok(()),
    }
}

fn decode_options_with_explicit_distance(
    value: JsValue,
) -> Result<(IndexOptions, Option<Distance>), JsValue> {
    if value.is_undefined() || value.is_null() {
        return Ok((IndexOptions::default(), None));
    }
    let raw: LunaOptions = decode(value, "options")?;
    let explicit_distance = match &raw.distance {
        Some(distance) => Some(Distance::parse(distance).ok_or_else(|| {
            to_js(EngineError::new(format!(
                "unknown distance {distance:?}; expected \"euclidean\", \"cosine\" or \"dot\""
            )))
        })?),
        None => None,
    };
    let options = raw.into_engine().map_err(to_js)?;
    Ok((options, explicit_distance))
}

/// Convert a JS value directly to `Option<MetaValue>` without JSON-string
/// roundtrips, preserving the strict distinction between JS `undefined`
/// (`None` / Missing) and JS `null` (`Some(MetaValue::Null)`).
pub(crate) fn js_value_to_meta(
    value: &JsValue,
    depth: usize,
) -> Result<Option<MetaValue>, JsValue> {
    if value.is_undefined() {
        return Ok(None);
    }
    if depth > MAX_META_DEPTH {
        return Err(type_error(&format!(
            "metadata exceeds maximum nesting depth of {MAX_META_DEPTH}"
        )));
    }
    if value.is_null() {
        return Ok(Some(MetaValue::Null));
    }
    if let Some(b) = value.as_bool() {
        return Ok(Some(MetaValue::Bool(b)));
    }
    if let Some(n) = value.as_f64() {
        if !n.is_finite() {
            return Err(type_error(
                "metadata contains a non-finite number (NaN or infinity)",
            ));
        }
        if n == 0.0 {
            return Ok(Some(MetaValue::Int(0)));
        }
        const MAX_SAFE: f64 = 9_007_199_254_740_991.0;
        if n.fract() == 0.0 && (-MAX_SAFE..=MAX_SAFE).contains(&n) {
            return Ok(Some(MetaValue::Int(n as i64)));
        }
        return Ok(Some(MetaValue::Float(n)));
    }
    if let Some(s) = value.as_string() {
        return Ok(Some(MetaValue::Str(s)));
    }
    if js_sys::Array::is_array(value) {
        let arr: &js_sys::Array = value.unchecked_ref();
        let len = arr.length() as usize;
        let mut items = Vec::with_capacity(len);
        for i in 0..arr.length() {
            let elem = arr.get(i);
            // Match JSON.stringify semantics: `undefined` inside an array becomes `null`.
            match js_value_to_meta(&elem, depth + 1)? {
                Some(meta) => items.push(meta),
                None => items.push(MetaValue::Null),
            }
        }
        return Ok(Some(MetaValue::Array(items)));
    }
    if value.is_object() && !value.is_function() {
        let obj: &js_sys::Object = value.unchecked_ref();
        let entries = js_sys::Object::entries(obj);
        let mut pairs = Vec::with_capacity(entries.length() as usize);
        for i in 0..entries.length() {
            let pair = entries.get(i);
            let pair_arr: &js_sys::Array = pair.unchecked_ref();
            let Some(key) = pair_arr.get(0).as_string() else {
                continue;
            };
            let val = pair_arr.get(1);
            // Match JSON.stringify semantics: `undefined` object properties are omitted.
            if let Some(meta) = js_value_to_meta(&val, depth + 1)? {
                pairs.push((key, meta));
            }
        }
        return Ok(Some(MetaValue::object(pairs)));
    }
    Err(type_error(
        "metadata value must be JSON-compatible (null, boolean, finite number, string, array, or plain object)",
    ))
}

/// Convert a [`MetaValue`] directly into a plain JS value (`null`, `boolean`,
/// `number`, `string`, `Array`, or plain `{}` object — never `BigInt` for safe
/// integers and never ES6 `Map`).
pub(crate) fn meta_to_js(value: &MetaValue) -> JsValue {
    match value {
        MetaValue::Null => JsValue::NULL,
        MetaValue::Bool(b) => JsValue::from_bool(*b),
        MetaValue::Int(i) => JsValue::from_f64(*i as f64),
        MetaValue::Float(f) => JsValue::from_f64(*f),
        MetaValue::Str(s) => JsValue::from_str(s),
        MetaValue::Array(items) => {
            let arr = js_sys::Array::new_with_length(items.len() as u32);
            for (i, item) in items.iter().enumerate() {
                arr.set(i as u32, meta_to_js(item));
            }
            arr.into()
        }
        MetaValue::Object(entries) => {
            let obj = js_sys::Object::new();
            for (k, v) in entries {
                let _ = js_sys::Reflect::set(&obj, &JsValue::from_str(k), &meta_to_js(v));
            }
            obj.into()
        }
    }
}

fn decode_payloads_array(
    value: JsValue,
    expected_len: usize,
) -> Result<Vec<Option<MetaValue>>, JsValue> {
    if !js_sys::Array::is_array(&value) {
        return Err(type_error("payloads must be an array"));
    }
    let arr: &js_sys::Array = value.unchecked_ref();
    let len = arr.length() as usize;
    if len != expected_len {
        return Err(type_error(&format!(
            "payloads length mismatch: expected {expected_len}, got {len}"
        )));
    }
    let mut out = Vec::with_capacity(len);
    for i in 0..arr.length() {
        out.push(js_value_to_meta(&arr.get(i), 0)?);
    }
    Ok(out)
}

type DecodedResourceItem = (String, Vec<f32>, Option<MetaValue>);

fn decode_resource(value: JsValue) -> Result<Vec<DecodedResourceItem>, JsValue> {
    if !value.is_object() || value.is_null() || js_sys::Array::is_array(&value) {
        return Err(type_error(
            "invalid resource: expected an object with an embeddings array",
        ));
    }
    let emb_prop = js_sys::Reflect::get(&value, &JsValue::from_str("embeddings"))
        .map_err(|_| type_error("invalid resource: failed to read embeddings"))?;
    if !js_sys::Array::is_array(&emb_prop) {
        return Err(type_error("invalid resource: embeddings must be an array"));
    }
    let arr: &js_sys::Array = emb_prop.unchecked_ref();
    let len = arr.length() as usize;
    let mut items = Vec::with_capacity(len);

    let key_id = JsValue::from_str("id");
    let key_emb = JsValue::from_str("embeddings");
    let key_payload = JsValue::from_str("payload");

    for i in 0..arr.length() {
        let entry = arr.get(i);
        if !entry.is_object() || entry.is_null() || js_sys::Array::is_array(&entry) {
            return Err(type_error(&format!(
                "invalid resource: item at index {i} must be an object"
            )));
        }
        let id_val = js_sys::Reflect::get(&entry, &key_id)
            .map_err(|_| type_error(&format!("invalid resource: missing id at index {i}")))?;
        let Some(id) = id_val.as_string() else {
            return Err(type_error(&format!(
                "invalid resource: id at index {i} must be a string"
            )));
        };

        let vec_val = js_sys::Reflect::get(&entry, &key_emb).map_err(|_| {
            type_error(&format!(
                "invalid resource: missing embeddings at index {i}"
            ))
        })?;
        let vector: Vec<f32> = if let Some(typed) = vec_val.dyn_ref::<js_sys::Float32Array>() {
            typed.to_vec()
        } else if js_sys::Array::is_array(&vec_val) {
            let va: &js_sys::Array = vec_val.unchecked_ref();
            let mut v = Vec::with_capacity(va.length() as usize);
            for j in 0..va.length() {
                let Some(num) = va.get(j).as_f64() else {
                    return Err(type_error(&format!(
                        "invalid resource: embedding value at item {i}[{j}] must be a number"
                    )));
                };
                v.push(num as f32);
            }
            v
        } else {
            return Err(type_error(&format!(
                "invalid resource: embeddings at index {i} must be a number[] or Float32Array"
            )));
        };

        let payload_val = js_sys::Reflect::get(&entry, &key_payload).unwrap_or(JsValue::UNDEFINED);
        let payload = js_value_to_meta(&payload_val, 0)?;

        items.push((id, vector, payload));
    }

    Ok(items)
}

struct ParsedSearchOptions {
    filter: Option<CompiledFilter>,
    offset: usize,
    include_payload: bool,
}

fn decode_search_options(value: JsValue) -> Result<ParsedSearchOptions, JsValue> {
    if value.is_undefined() || value.is_null() {
        return Ok(ParsedSearchOptions {
            filter: None,
            offset: 0,
            include_payload: false,
        });
    }
    if !value.is_object() || js_sys::Array::is_array(&value) {
        return Err(type_error("search options must be an object"));
    }

    let offset_val =
        js_sys::Reflect::get(&value, &JsValue::from_str("offset")).unwrap_or(JsValue::UNDEFINED);
    let offset = if offset_val.is_undefined() || offset_val.is_null() {
        0usize
    } else if let Some(n) = offset_val.as_f64() {
        if !n.is_finite() || n < 0.0 || n.fract() != 0.0 || n > (usize::MAX as f64) {
            return Err(type_error(
                "search options.offset must be a non-negative integer",
            ));
        }
        n as usize
    } else {
        return Err(type_error(
            "search options.offset must be a non-negative integer",
        ));
    };

    let inc_val = js_sys::Reflect::get(&value, &JsValue::from_str("includePayload"))
        .unwrap_or(JsValue::UNDEFINED);
    let include_payload = if inc_val.is_undefined() || inc_val.is_null() {
        false
    } else if let Some(b) = inc_val.as_bool() {
        b
    } else {
        return Err(type_error(
            "search options.includePayload must be a boolean",
        ));
    };

    let filter_val =
        js_sys::Reflect::get(&value, &JsValue::from_str("filter")).unwrap_or(JsValue::UNDEFINED);
    let filter = if filter_val.is_undefined() || filter_val.is_null() {
        None
    } else {
        let Some(meta) = js_value_to_meta(&filter_val, 0)? else {
            return Err(type_error("search options.filter must be an object"));
        };
        let compiled = CompiledFilter::compile(&meta).map_err(|e| type_error(&e.message))?;
        Some(compiled)
    };

    Ok(ParsedSearchOptions {
        filter,
        offset,
        include_payload,
    })
}

fn search_outcome_to_js(
    engine: &Engine,
    outcome: engine::SearchOutcome,
    offset: usize,
    k: usize,
    include_payload: bool,
) -> JsValue {
    let slice = if offset >= outcome.neighbors.len() {
        &[][..]
    } else {
        let end = offset.saturating_add(k).min(outcome.neighbors.len());
        &outcome.neighbors[offset..end]
    };

    let neighbors = js_sys::Array::new_with_length(slice.len() as u32);
    let key_id = JsValue::from_str("id");
    let key_dist = JsValue::from_str("distance");
    let key_payload = JsValue::from_str("payload");

    for (idx, neighbor) in slice.iter().enumerate() {
        let item = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&item, &key_id, &JsValue::from_str(&neighbor.id));
        let _ = js_sys::Reflect::set(
            &item,
            &key_dist,
            &JsValue::from_f64(neighbor.distance as f64),
        );
        if include_payload && let Some(meta) = engine.get_meta(&neighbor.id) {
            let _ = js_sys::Reflect::set(&item, &key_payload, &meta_to_js(&meta));
        }
        neighbors.set(idx as u32, item.into());
    }

    let obj = js_sys::Object::new();
    let _ = js_sys::Reflect::set(&obj, &JsValue::from_str("neighbors"), &neighbors);
    let _ = js_sys::Reflect::set(
        &obj,
        &JsValue::from_str("scanned"),
        &JsValue::from_f64(outcome.candidates_scored as f64),
    );
    let _ = js_sys::Reflect::set(
        &obj,
        &JsValue::from_str("rescored"),
        &JsValue::from_f64(outcome.rescored as f64),
    );
    let _ = js_sys::Reflect::set(
        &obj,
        &JsValue::from_str("cellsProbed"),
        &JsValue::from_f64(outcome.cells_probed as f64),
    );
    let _ = js_sys::Reflect::set(
        &obj,
        &JsValue::from_str("exact"),
        &JsValue::from_bool(outcome.exact),
    );
    if let Some(total) = outcome.total_matched {
        let _ = js_sys::Reflect::set(
            &obj,
            &JsValue::from_str("totalMatched"),
            &JsValue::from_f64(total as f64),
        );
    }

    obj.into()
}

// ---------------------------------------------------------------------------
// LunaVDB
// ---------------------------------------------------------------------------

/// The database handle.
#[wasm_bindgen]
#[derive(Debug)]
pub struct LunaVDB {
    engine: Engine,
    options: IndexOptions,
}

#[wasm_bindgen]
impl LunaVDB {
    /// Create a database.
    #[wasm_bindgen(constructor)]
    pub fn new(
        #[wasm_bindgen(unchecked_optional_param_type = "LunaOptions | Resource")] options: JsValue,
    ) -> Result<LunaVDB, JsValue> {
        set_panic_hook();

        if is_resource(&options) {
            let mut db = LunaVDB {
                engine: Engine::new(IndexOptions::default()),
                options: IndexOptions::default(),
            };
            db.index(options)?;
            return Ok(db);
        }

        let options = decode_options(options)?;
        Ok(LunaVDB {
            engine: Engine::new(options),
            options,
        })
    }

    /// Build from a batch (with optional per-item `payload`), replacing any
    /// existing contents.
    pub fn index(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "Resource")] resource: JsValue,
    ) -> Result<(), JsValue> {
        let items = decode_resource(resource)?;
        let mut data = Vec::with_capacity(items.len());
        let mut ids = Vec::with_capacity(items.len());
        let mut payloads = Vec::with_capacity(items.len());
        let mut has_any_payload = false;

        for (id, vector, payload) in items {
            if payload.is_some() {
                has_any_payload = true;
            }
            ids.push(id);
            data.push(vector);
            payloads.push(payload);
        }

        self.engine = if has_any_payload {
            Engine::build_with_meta(&data, &ids, &payloads, self.options).map_err(to_js)?
        } else {
            Engine::build(&data, &ids, self.options).map_err(to_js)?
        };
        Ok(())
    }

    /// Build from a flat row-major Float32Array (`ids.length * dim === data.length`),
    /// replacing any existing contents.
    #[wasm_bindgen(js_name = indexFlat)]
    pub fn index_flat(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "string[]")] ids: JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] data: JsValue,
        dim: usize,
    ) -> Result<(), JsValue> {
        let ids: Vec<String> = decode(ids, "ids")?;
        let array = data
            .dyn_ref::<js_sys::Float32Array>()
            .ok_or_else(|| type_error("data must be a Float32Array"))?;
        let values = array.to_vec();
        self.engine = Engine::build_flat(&ids, &values, dim, self.options).map_err(to_js)?;
        Ok(())
    }

    /// Add a batch (with optional per-item `payload`). All-or-nothing.
    pub fn add(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "Resource")] resource: JsValue,
    ) -> Result<(), JsValue> {
        let items = decode_resource(resource)?;
        let has_any_payload = items.iter().any(|(_, _, p)| p.is_some());
        if has_any_payload {
            self.engine.add_many_with_meta(&items).map_err(to_js)
        } else {
            let plain: Vec<(String, Vec<f32>)> =
                items.into_iter().map(|(id, v, _)| (id, v)).collect();
            self.engine.add_many(&plain).map_err(to_js)
        }
    }

    /// Add a flat row-major Float32Array batch (`ids.length * dim === data.length`).
    #[wasm_bindgen(js_name = addFlat)]
    pub fn add_flat(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "string[]")] ids: JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] data: JsValue,
        dim: usize,
    ) -> Result<(), JsValue> {
        let ids: Vec<String> = decode(ids, "ids")?;
        let array = data
            .dyn_ref::<js_sys::Float32Array>()
            .ok_or_else(|| type_error("data must be a Float32Array"))?;
        let values = array.to_vec();
        self.engine.add_flat(&ids, &values, dim).map_err(to_js)
    }

    /// Upsert a batch (replacing existing ids cleanly, last-write-wins, with
    /// optional per-item `payload`). All-or-nothing.
    pub fn upsert(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "Resource")] resource: JsValue,
    ) -> Result<(), JsValue> {
        let items = decode_resource(resource)?;
        self.engine.upsert_many_with_meta(&items).map_err(to_js)
    }

    /// Upsert a flat row-major Float32Array batch (`ids.length * dim === data.length`).
    #[wasm_bindgen(js_name = upsertFlat)]
    pub fn upsert_flat(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "string[]")] ids: JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] data: JsValue,
        dim: usize,
    ) -> Result<(), JsValue> {
        let ids: Vec<String> = decode(ids, "ids")?;
        let array = data
            .dyn_ref::<js_sys::Float32Array>()
            .ok_or_else(|| type_error("data must be a Float32Array"))?;
        let values = array.to_vec();
        self.engine.upsert_flat(&ids, &values, dim).map_err(to_js)
    }

    /// Upsert a flat row-major Float32Array batch together with per-item
    /// JSON-compatible metadata payloads (`payloads.length === ids.length`).
    #[wasm_bindgen(js_name = upsertFlatWithPayloads)]
    pub fn upsert_flat_with_payloads(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "string[]")] ids: JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] data: JsValue,
        dim: usize,
        #[wasm_bindgen(unchecked_param_type = "unknown[]")] payloads: JsValue,
    ) -> Result<(), JsValue> {
        let ids: Vec<String> = decode(ids, "ids")?;
        let array = data
            .dyn_ref::<js_sys::Float32Array>()
            .ok_or_else(|| type_error("data must be a Float32Array"))?;
        let values = array.to_vec();
        let metas = decode_payloads_array(payloads, ids.len())?;
        self.engine
            .upsert_flat_with_meta(&ids, &values, dim, &metas)
            .map_err(to_js)
    }

    /// Set or replace metadata payloads for existing live IDs (unknown IDs are
    /// ignored idempotently; `undefined` clears an existing payload).
    #[wasm_bindgen(js_name = setPayloads)]
    pub fn set_payloads(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "string[]")] ids: JsValue,
        #[wasm_bindgen(unchecked_param_type = "unknown[]")] payloads: JsValue,
    ) -> Result<(), JsValue> {
        let ids: Vec<String> = decode(ids, "ids")?;
        let metas = decode_payloads_array(payloads, ids.len())?;
        self.engine.set_meta_many(&ids, &metas).map_err(to_js)
    }

    /// Retrieve the metadata payload stored for `id`, or `undefined` if absent.
    #[wasm_bindgen(js_name = getPayload)]
    pub fn get_payload(&self, id: &str) -> JsValue {
        match self.engine.get_meta(id) {
            Some(meta) => meta_to_js(&meta),
            None => JsValue::UNDEFINED,
        }
    }

    /// Remove ids idempotently: missing or repeated ids are ignored cleanly.
    pub fn remove(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "string[]")] ids: JsValue,
    ) -> Result<(), JsValue> {
        let ids: Vec<String> = decode(ids, "ids")?;
        self.engine.remove(&ids).map_err(to_js)
    }

    /// Drop everything.
    pub fn clear(&mut self) {
        self.engine.clear();
    }

    /// `k` nearest neighbours of `query`, with optional pushdown `filter`,
    /// `offset`, and `includePayload`.
    #[wasm_bindgen(js_name = search, unchecked_return_type = "SearchResult")]
    pub fn search_js(
        &self,
        mut query: Vec<f32>,
        k: usize,
        #[wasm_bindgen(unchecked_optional_param_type = "SearchOptions")] options: JsValue,
    ) -> Result<JsValue, JsValue> {
        check_query(&query)?;
        let parsed = decode_search_options(options)?;
        let fetch_k = k.saturating_add(parsed.offset);
        let outcome = match parsed.filter {
            Some(ref filter) => self
                .engine
                .search_filtered_in_place(&mut query, fetch_k, filter)
                .map_err(to_js)?,
            None => self
                .engine
                .search_in_place(&mut query, fetch_k)
                .map_err(to_js)?,
        };
        Ok(search_outcome_to_js(
            &self.engine,
            outcome,
            parsed.offset,
            k,
            parsed.include_payload,
        ))
    }

    /// Named alias of `search(query, k, options)`.
    #[wasm_bindgen(js_name = searchWithOptions, unchecked_return_type = "SearchResult")]
    pub fn search_with_options(
        &self,
        query: Vec<f32>,
        k: usize,
        #[wasm_bindgen(unchecked_optional_param_type = "SearchOptions")] options: JsValue,
    ) -> Result<JsValue, JsValue> {
        self.search_js(query, k, options)
    }

    /// Exact search (ignoring IVF approximation), with optional pushdown
    /// `filter`, `offset`, and `includePayload`.
    #[wasm_bindgen(js_name = searchExact, unchecked_return_type = "SearchResult")]
    pub fn search_exact_js(
        &self,
        mut query: Vec<f32>,
        k: usize,
        #[wasm_bindgen(unchecked_optional_param_type = "SearchOptions")] options: JsValue,
    ) -> Result<JsValue, JsValue> {
        check_query(&query)?;
        let parsed = decode_search_options(options)?;
        let fetch_k = k.saturating_add(parsed.offset);
        let outcome = match parsed.filter {
            Some(ref filter) => self
                .engine
                .search_exact_filtered_in_place(&mut query, fetch_k, filter)
                .map_err(to_js)?,
            None => self
                .engine
                .search_exact_in_place(&mut query, fetch_k)
                .map_err(to_js)?,
        };
        Ok(search_outcome_to_js(
            &self.engine,
            outcome,
            parsed.offset,
            k,
            parsed.include_payload,
        ))
    }

    /// Switch between approximate (default) and exact search.
    #[wasm_bindgen(js_name = setApproximate)]
    pub fn set_approximate(&mut self, approximate: bool) {
        self.options.approximate = approximate;
        self.engine.set_approximate(approximate);
    }

    /// Change how many cells approximate search probes without rebuilding.
    #[wasm_bindgen(js_name = setNprobe)]
    pub fn set_nprobe(&mut self, nprobe: usize) {
        self.options.nprobe = Some(nprobe);
        self.engine.set_nprobe(nprobe);
    }

    /// Number of stored vectors.
    pub fn size(&self) -> usize {
        self.engine.len()
    }

    /// Vector dimension, or `0` before anything is stored.
    pub fn dimension(&self) -> usize {
        self.engine.dim()
    }

    /// Effective distance metric.
    pub fn distance(&self) -> String {
        self.engine.distance().as_str().to_string()
    }

    /// `true` if `id` is present.
    pub fn has(&self, id: &str) -> bool {
        self.engine.contains(id)
    }

    /// Index and runtime statistics. See [`Stats`].
    pub fn stats(&self) -> Stats {
        Stats {
            size: self.engine.len(),
            dimension: self.engine.dim(),
            distance: self.engine.distance().as_str().to_string(),
            nlist: self.engine.nlist(),
            nprobe: self.engine.nprobe(),
            indexed: self.engine.is_indexed(),
            approximate: self.engine.options().approximate,
            exact: self.engine.is_exact_effective(),
            pq: self.engine.has_pq(),
            quantization: self.engine.quantization().as_str().to_string(),
            pending_deletes: self.engine.dead_rows(),
            memory_bytes: self.engine.memory_bytes(),
            payload_count: self.engine.payload_count(),
            metadata_bytes: self.engine.metadata_bytes(),
            indexed_fields: self.engine.indexed_fields_count(),
            simd: crate::simd_backend().to_string(),
        }
    }

    /// Force compaction of tombstones. Normally automatic.
    pub fn compact(&mut self) {
        self.engine.compact();
    }

    /// Serialise to a `Uint8Array`.
    #[wasm_bindgen(js_name = serialize)]
    pub fn serialize(&self, compressed: Option<bool>) -> Result<Vec<u8>, JsValue> {
        self.engine
            .serialize(compressed.unwrap_or(true))
            .map_err(to_js)
    }

    /// Restore from `serialize()` output (a `Uint8Array` or `ArrayBuffer`).
    pub fn deserialize(
        #[wasm_bindgen(unchecked_param_type = "Uint8Array | ArrayBuffer")] bytes: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "LunaOptions")] options: JsValue,
    ) -> Result<LunaVDB, JsValue> {
        set_panic_hook();

        let (options, explicit_distance) = decode_options_with_explicit_distance(options)?;
        let bytes = bytes_from_js(&bytes)?;
        let engine = engine::load_with_options(&bytes, options).map_err(to_js)?;

        if let Some(expected) = explicit_distance
            && engine.distance() != expected
        {
            return Err(to_js(EngineError::new(format!(
                "distance mismatch: snapshot uses {}, requested {}",
                engine.distance().as_str(),
                expected.as_str()
            ))));
        }

        Ok(LunaVDB {
            options: engine.options(),
            engine,
        })
    }

    /// Restore *in place*, reusing this handle and its options.
    #[wasm_bindgen(js_name = restoreInto)]
    pub fn restore_into(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array | ArrayBuffer")] bytes: JsValue,
    ) -> Result<(), JsValue> {
        let bytes = bytes_from_js(&bytes)?;
        let engine = engine::load_with_options(&bytes, self.options).map_err(to_js)?;
        self.options = engine.options();
        self.engine = engine;
        Ok(())
    }

    /// `true` when this build was compiled with wasm SIMD128.
    #[wasm_bindgen(js_name = hasSimd)]
    pub fn has_simd(&self) -> bool {
        crate::has_simd()
    }
}

/// Rust-side convenience helpers preserving 2-argument typed `SearchResult`
/// signatures for wasm-bindgen-test suites and Rust callers.
impl LunaVDB {
    pub fn search(&self, mut query: Vec<f32>, k: usize) -> Result<SearchResult, JsValue> {
        check_query(&query)?;
        self.engine
            .search_in_place(&mut query, k)
            .map(Into::into)
            .map_err(to_js)
    }

    pub fn search_exact(&self, mut query: Vec<f32>, k: usize) -> Result<SearchResult, JsValue> {
        check_query(&query)?;
        self.engine
            .search_exact_in_place(&mut query, k)
            .map(Into::into)
            .map_err(to_js)
    }
}

// ---------------------------------------------------------------------------
// Free functions
// ---------------------------------------------------------------------------

#[wasm_bindgen(js_name = simdBackend)]
pub fn simd_backend() -> String {
    crate::simd_backend().to_string()
}

#[wasm_bindgen(js_name = version)]
pub fn version() -> String {
    crate::version().to_string()
}

#[wasm_bindgen(js_name = isSnapshot)]
pub fn is_snapshot(
    #[wasm_bindgen(unchecked_param_type = "Uint8Array | ArrayBuffer")] bytes: JsValue,
) -> bool {
    engine::codec::is_snapshot(&header_from_js(&bytes))
}

#[wasm_bindgen(js_name = snapshotVersion)]
pub fn snapshot_version(
    #[wasm_bindgen(unchecked_param_type = "Uint8Array | ArrayBuffer")] bytes: JsValue,
) -> u16 {
    engine::codec::snapshot_version(&header_from_js(&bytes))
}
