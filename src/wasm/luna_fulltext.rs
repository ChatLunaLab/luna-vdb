//! wasm-bindgen bindings for the persistent fulltext engine (`LunaFulltext`,
//! `LunaPagedSegment`) and hybrid score fusion (`fuseRankings`).
//!
//! Same contract as `luna_vdb.rs`: zero panics on user input; every fallible
//! operation surfaces a catchable JS `Error` or `TypeError`.

use std::collections::HashMap;

use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;

use crate::engine::fulltext::{
    BlockSource, DEFAULT_B, DEFAULT_CACHE_BYTES, DEFAULT_K1, FulltextDoc, FulltextEngine,
    FulltextHit, FulltextSearchOptions, GlobalQueryTerm, OwnedBlockSource, SegmentReader,
    TokenizerOptions, build_segment, expand_segment_query_terms, extract_query_tokens,
    merge_segments, search_segment, search_segment_with_global_terms, tokenize,
};
use crate::engine::hybrid::{FusionMethod, HybridHit, ScoredId, fuse_rankings};
use crate::engine::types::{Distance, EngineError, EngineResult};
use crate::engine::{CompiledFilter, RowBitset};
use crate::utils::set_panic_hook;
use crate::wasm::luna_vdb::{
    bytes_from_js, decode, js_value_to_meta, meta_to_js, to_js, type_error,
};

// ---------------------------------------------------------------------------
// JS <-> Rust helpers for Fulltext & Hybrid
// ---------------------------------------------------------------------------

fn decode_tokenizer_options(value: &JsValue) -> Result<TokenizerOptions, JsValue> {
    if value.is_undefined() || value.is_null() {
        return Ok(TokenizerOptions::default());
    }
    if !value.is_object() || js_sys::Array::is_array(value) {
        return Err(type_error("fulltext options must be an object"));
    }
    let val = js_sys::Reflect::get(value, &JsValue::from_str("cjkUnigrams"))
        .unwrap_or(JsValue::UNDEFINED);
    let cjk_unigrams = if val.is_undefined() || val.is_null() {
        false
    } else if let Some(b) = val.as_bool() {
        b
    } else {
        return Err(type_error("options.cjkUnigrams must be a boolean"));
    };
    Ok(TokenizerOptions { cjk_unigrams })
}

fn decode_fulltext_docs(value: JsValue) -> Result<Vec<FulltextDoc>, JsValue> {
    if !js_sys::Array::is_array(&value) {
        return Err(type_error("items must be an array"));
    }
    let arr: &js_sys::Array = value.unchecked_ref();
    let len = arr.length() as usize;
    let mut docs = Vec::with_capacity(len);

    let key_id = JsValue::from_str("id");
    let key_fields = JsValue::from_str("fields");
    let key_text = JsValue::from_str("text");
    let key_tokens = JsValue::from_str("tokens");
    let key_payload = JsValue::from_str("payload");

    for i in 0..arr.length() {
        let item = arr.get(i);
        if !item.is_object() || item.is_null() || js_sys::Array::is_array(&item) {
            return Err(type_error(&format!(
                "fulltext item at index {i} must be an object"
            )));
        }
        let id_val = js_sys::Reflect::get(&item, &key_id).unwrap_or(JsValue::UNDEFINED);
        let Some(id) = id_val.as_string() else {
            return Err(type_error(&format!(
                "fulltext item at index {i} must have a string id"
            )));
        };

        let tokens_val = js_sys::Reflect::get(&item, &key_tokens).unwrap_or(JsValue::UNDEFINED);
        let tokens = if !tokens_val.is_undefined() && !tokens_val.is_null() {
            if !tokens_val.is_object() || js_sys::Array::is_array(&tokens_val) {
                return Err(type_error(&format!(
                    "fulltext item at index {i}: tokens must be an object mapping field -> string[]"
                )));
            }
            let obj: &js_sys::Object = tokens_val.unchecked_ref();
            let entries = js_sys::Object::entries(obj);
            let mut out = Vec::with_capacity(entries.length() as usize);
            for j in 0..entries.length() {
                let pair = entries.get(j);
                let pair_arr: &js_sys::Array = pair.unchecked_ref();
                let Some(fname) = pair_arr.get(0).as_string() else {
                    continue;
                };
                let tval = pair_arr.get(1);
                if !js_sys::Array::is_array(&tval) {
                    return Err(type_error(&format!(
                        "fulltext item at index {i}: tokens[{fname:?}] must be a string[]"
                    )));
                }
                let tarr: &js_sys::Array = tval.unchecked_ref();
                let mut toks = Vec::with_capacity(tarr.length() as usize);
                for k in 0..tarr.length() {
                    let Some(s) = tarr.get(k).as_string() else {
                        return Err(type_error(&format!(
                            "fulltext item at index {i}: tokens[{fname:?}][{k}] must be a string"
                        )));
                    };
                    toks.push(s);
                }
                out.push((fname, toks));
            }
            Some(out)
        } else {
            None
        };

        let mut fields = Vec::new();
        if tokens.is_none() {
            let fields_val = js_sys::Reflect::get(&item, &key_fields).unwrap_or(JsValue::UNDEFINED);
            if !fields_val.is_undefined() && !fields_val.is_null() {
                if !fields_val.is_object() || js_sys::Array::is_array(&fields_val) {
                    return Err(type_error(&format!(
                        "fulltext item at index {i}: fields must be an object mapping field -> string"
                    )));
                }
                let obj: &js_sys::Object = fields_val.unchecked_ref();
                let entries = js_sys::Object::entries(obj);
                fields.reserve(entries.length() as usize);
                for j in 0..entries.length() {
                    let pair = entries.get(j);
                    let pair_arr: &js_sys::Array = pair.unchecked_ref();
                    let Some(fname) = pair_arr.get(0).as_string() else {
                        continue;
                    };
                    let fval = pair_arr.get(1);
                    if fval.is_undefined() || fval.is_null() {
                        continue;
                    }
                    let Some(text) = fval.as_string() else {
                        return Err(type_error(&format!(
                            "fulltext item at index {i}: fields[{fname:?}] must be a string"
                        )));
                    };
                    fields.push((fname, text));
                }
            } else {
                let text_val = js_sys::Reflect::get(&item, &key_text).unwrap_or(JsValue::UNDEFINED);
                if let Some(text) = text_val.as_string() {
                    fields.push(("content".to_string(), text));
                }
            }
        }

        let payload_val = js_sys::Reflect::get(&item, &key_payload).unwrap_or(JsValue::UNDEFINED);
        let payload = js_value_to_meta(&payload_val, 0)?;

        docs.push(FulltextDoc {
            id,
            fields,
            tokens,
            payload,
        });
    }

    Ok(docs)
}

fn decode_search_options(
    value: &JsValue,
    default_tokenizer: TokenizerOptions,
) -> Result<FulltextSearchOptions, JsValue> {
    let mut opts = FulltextSearchOptions {
        tokenizer: default_tokenizer,
        ..Default::default()
    };
    if value.is_undefined() || value.is_null() {
        return Ok(opts);
    }
    if !value.is_object() || js_sys::Array::is_array(value) {
        return Err(type_error("fulltext search options must be an object"));
    }

    let read_prop = |name: &str| {
        js_sys::Reflect::get(value, &JsValue::from_str(name)).unwrap_or(JsValue::UNDEFINED)
    };

    let top_k_val = read_prop("topK");
    if !top_k_val.is_undefined() && !top_k_val.is_null() {
        let Some(n) = top_k_val.as_f64() else {
            return Err(type_error("options.topK must be a non-negative integer"));
        };
        if !n.is_finite() || n < 0.0 || n.fract() != 0.0 || n > (usize::MAX as f64) {
            return Err(type_error("options.topK must be a non-negative integer"));
        }
        opts.top_k = n as usize;
    }

    let offset_val = read_prop("offset");
    if !offset_val.is_undefined() && !offset_val.is_null() {
        let Some(n) = offset_val.as_f64() else {
            return Err(type_error("options.offset must be a non-negative integer"));
        };
        if !n.is_finite() || n < 0.0 || n.fract() != 0.0 || n > (usize::MAX as f64) {
            return Err(type_error("options.offset must be a non-negative integer"));
        }
        opts.offset = n as usize;
    }

    let loose_val = read_prop("loose");
    if !loose_val.is_undefined() && !loose_val.is_null() {
        opts.loose = loose_val
            .as_bool()
            .ok_or_else(|| type_error("options.loose must be a boolean"))?;
    }

    let cjk_val = read_prop("cjkUnigrams");
    if !cjk_val.is_undefined() && !cjk_val.is_null() {
        opts.tokenizer.cjk_unigrams = cjk_val
            .as_bool()
            .ok_or_else(|| type_error("options.cjkUnigrams must be a boolean"))?;
    }

    let inc_val = read_prop("includePayload");
    if !inc_val.is_undefined() && !inc_val.is_null() {
        opts.include_payload = inc_val
            .as_bool()
            .ok_or_else(|| type_error("options.includePayload must be a boolean"))?;
    }

    let k1_val = read_prop("k1");
    if !k1_val.is_undefined() && !k1_val.is_null() {
        let Some(v) = k1_val.as_f64() else {
            return Err(type_error("options.k1 must be a finite number"));
        };
        if !v.is_finite() || v < 0.0 {
            return Err(type_error("options.k1 must be a non-negative number"));
        }
        opts.k1 = v as f32;
    }

    let b_val = read_prop("b");
    if !b_val.is_undefined() && !b_val.is_null() {
        let Some(v) = b_val.as_f64() else {
            return Err(type_error("options.b must be a finite number"));
        };
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            return Err(type_error("options.b must be in [0, 1]"));
        }
        opts.b = v as f32;
    }

    let boost_val = read_prop("boost");
    if !boost_val.is_undefined() && !boost_val.is_null() {
        if !boost_val.is_object() || js_sys::Array::is_array(&boost_val) {
            return Err(type_error("options.boost must be an object"));
        }
        let obj: &js_sys::Object = boost_val.unchecked_ref();
        let entries = js_sys::Object::entries(obj);
        for i in 0..entries.length() {
            let pair = entries.get(i);
            let pair_arr: &js_sys::Array = pair.unchecked_ref();
            let Some(k) = pair_arr.get(0).as_string() else {
                continue;
            };
            let v = pair_arr.get(1);
            if v.is_undefined() || v.is_null() {
                continue;
            }
            let Some(num) = v.as_f64() else {
                return Err(type_error(&format!(
                    "options.boost[{k:?}] must be a finite number"
                )));
            };
            if !num.is_finite() || num < 0.0 {
                return Err(type_error(&format!(
                    "options.boost[{k:?}] must be a non-negative finite number"
                )));
            }
            opts.boost.insert(k, num as f32);
        }
    }

    let qt_val = read_prop("queryTokens");
    if !qt_val.is_undefined() && !qt_val.is_null() {
        if !js_sys::Array::is_array(&qt_val) {
            return Err(type_error("options.queryTokens must be a string[]"));
        }
        let arr: &js_sys::Array = qt_val.unchecked_ref();
        let mut toks = Vec::with_capacity(arr.length() as usize);
        for i in 0..arr.length() {
            let Some(s) = arr.get(i).as_string() else {
                return Err(type_error("options.queryTokens items must be strings"));
            };
            toks.push(s);
        }
        opts.query_tokens = Some(toks);
    }

    let filter_val = read_prop("filter");
    if !filter_val.is_undefined() && !filter_val.is_null() {
        let Some(meta) = js_value_to_meta(&filter_val, 0)? else {
            return Err(type_error("options.filter must be an object"));
        };
        let compiled = CompiledFilter::compile(&meta).map_err(|e| type_error(&e.message))?;
        opts.filter = Some(compiled);
    }

    Ok(opts)
}

fn hits_to_js(hits: Vec<FulltextHit>) -> JsValue {
    let arr = js_sys::Array::new_with_length(hits.len() as u32);
    let key_id = JsValue::from_str("id");
    let key_score = JsValue::from_str("score");
    let key_payload = JsValue::from_str("payload");

    for (i, hit) in hits.into_iter().enumerate() {
        let obj = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&obj, &key_id, &JsValue::from_str(&hit.id));
        let _ = js_sys::Reflect::set(&obj, &key_score, &JsValue::from_f64(hit.score as f64));
        if let Some(ref payload) = hit.payload {
            let _ = js_sys::Reflect::set(&obj, &key_payload, &meta_to_js(payload));
        }
        arr.set(i as u32, obj.into());
    }
    arr.into()
}

fn decode_global_terms(value: &JsValue) -> Result<Vec<GlobalQueryTerm>, JsValue> {
    if !js_sys::Array::is_array(value) {
        return Err(type_error("globalTerms must be an array"));
    }
    let arr: &js_sys::Array = value.unchecked_ref();
    let mut out = Vec::with_capacity(arr.length() as usize);
    let k_term = JsValue::from_str("term");
    let k_weight = JsValue::from_str("weight");
    let k_idf = JsValue::from_str("idf");

    for i in 0..arr.length() {
        let item = arr.get(i);
        let term = js_sys::Reflect::get(&item, &k_term)
            .ok()
            .and_then(|v| v.as_string())
            .ok_or_else(|| type_error("globalTerms[i].term must be a string"))?;
        let weight = js_sys::Reflect::get(&item, &k_weight)
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32;
        let idf = js_sys::Reflect::get(&item, &k_idf)
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32;
        out.push(GlobalQueryTerm { term, weight, idf });
    }
    Ok(out)
}

fn decode_global_avgdl(value: &JsValue) -> Result<HashMap<String, f32>, JsValue> {
    let mut map = HashMap::new();
    if value.is_undefined() || value.is_null() {
        return Ok(map);
    }
    if !value.is_object() || js_sys::Array::is_array(value) {
        return Err(type_error("globalAvgdl must be an object"));
    }
    let obj: &js_sys::Object = value.unchecked_ref();
    let entries = js_sys::Object::entries(obj);
    for i in 0..entries.length() {
        let pair = entries.get(i);
        let pair_arr: &js_sys::Array = pair.unchecked_ref();
        if let (Some(k), Some(v)) = (pair_arr.get(0).as_string(), pair_arr.get(1).as_f64())
            && v.is_finite()
            && v > 0.0
        {
            map.insert(k, v as f32);
        }
    }
    Ok(map)
}

fn expanded_to_js(expanded: Vec<(String, f32)>) -> JsValue {
    let arr = js_sys::Array::new_with_length(expanded.len() as u32);
    let k_term = JsValue::from_str("term");
    let k_weight = JsValue::from_str("weight");
    for (i, (term, weight)) in expanded.into_iter().enumerate() {
        let obj = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&obj, &k_term, &JsValue::from_str(&term));
        let _ = js_sys::Reflect::set(&obj, &k_weight, &JsValue::from_f64(weight as f64));
        arr.set(i as u32, obj.into());
    }
    arr.into()
}

fn field_totals_to_js(names: &[String], totals: &[u64]) -> JsValue {
    let obj = js_sys::Object::new();
    for (name, &tot) in names.iter().zip(totals.iter()) {
        let _ = js_sys::Reflect::set(
            &obj,
            &JsValue::from_str(name),
            &JsValue::from_f64(tot as f64),
        );
    }
    obj.into()
}

/// Convert a compact `.del` deleted bitset byte array (`bit i == 1` means
/// deleted) into a `RowBitset` of live docs (`bit i == 1` means live).
fn deleted_bytes_to_live_bitset(
    doc_count: usize,
    deleted_val: &JsValue,
) -> Result<Option<RowBitset>, JsValue> {
    if deleted_val.is_undefined() || deleted_val.is_null() {
        return Ok(None);
    }
    let bytes = if let Some(arr) = deleted_val.dyn_ref::<js_sys::Uint8Array>() {
        arr.to_vec()
    } else if let Some(buf) = deleted_val.dyn_ref::<js_sys::ArrayBuffer>() {
        js_sys::Uint8Array::new(buf).to_vec()
    } else {
        return Err(type_error(
            "deletedBits must be a Uint8Array or ArrayBuffer",
        ));
    };
    let mut live = RowBitset::full(doc_count);
    for (byte_idx, &b) in bytes.iter().enumerate() {
        if b == 0 {
            continue;
        }
        let base = byte_idx * 8;
        if base >= doc_count {
            break;
        }
        for bit in 0..8 {
            if (b & (1u8 << bit)) != 0 {
                let doc_id = base + bit;
                if doc_id < doc_count {
                    live.clear(doc_id);
                }
            }
        }
    }
    Ok(Some(live))
}

// ---------------------------------------------------------------------------
// JsCallbackBlockSource (zero-copy fs.readSync callback for Node Worker)
// ---------------------------------------------------------------------------

struct JsCallbackBlockSource {
    read_fn: js_sys::Function,
}

impl BlockSource for JsCallbackBlockSource {
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> EngineResult<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let js_buf = js_sys::Uint8Array::new_with_length(dst.len() as u32);
        let ret = self
            .read_fn
            .call2(&JsValue::NULL, &JsValue::from_f64(offset as f64), &js_buf)
            .map_err(|e| EngineError::new(format!("readFn threw error: {:?}", e.as_string())))?;
        let read_len = ret.as_f64().unwrap_or(-1.0);
        if read_len as usize != dst.len() {
            return Err(EngineError::corrupt(format!(
                "lfs1: short read at offset {offset} (expected {}, got {read_len})",
                dst.len()
            )));
        }
        js_buf.copy_to(dst);
        Ok(())
    }
}

enum WasmSegmentSource {
    Owned(OwnedBlockSource),
    Callback(JsCallbackBlockSource),
}

impl BlockSource for WasmSegmentSource {
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> EngineResult<()> {
        match self {
            WasmSegmentSource::Owned(s) => s.read_exact_at(offset, dst),
            WasmSegmentSource::Callback(c) => c.read_exact_at(offset, dst),
        }
    }
}

// ---------------------------------------------------------------------------
// LunaFulltext (In-Memory MemSegment + Standalone Browser Engine)
// ---------------------------------------------------------------------------

/// Mutable BM25F fulltext engine for Node `MemSegment` and browser standalone use.
#[wasm_bindgen]
pub struct LunaFulltext {
    engine: FulltextEngine,
}

#[wasm_bindgen]
impl LunaFulltext {
    #[wasm_bindgen(constructor)]
    pub fn new(options: JsValue) -> Result<LunaFulltext, JsValue> {
        set_panic_hook();
        let tok_opts = decode_tokenizer_options(&options)?;
        Ok(LunaFulltext {
            engine: FulltextEngine::new(tok_opts),
        })
    }

    pub fn upsert(&mut self, items: JsValue) -> Result<(), JsValue> {
        let docs = decode_fulltext_docs(items)?;
        self.engine.upsert(&docs).map_err(to_js)
    }

    pub fn remove(&mut self, ids: JsValue) -> Result<usize, JsValue> {
        let ids: Vec<String> = decode(ids, "ids")?;
        Ok(self.engine.remove(&ids))
    }

    pub fn clear(&mut self) {
        self.engine.clear();
    }

    pub fn has(&self, id: &str) -> bool {
        self.engine.has(id)
    }

    pub fn len(&self) -> usize {
        self.engine.len()
    }

    #[wasm_bindgen(js_name = isEmpty)]
    pub fn is_empty(&self) -> bool {
        self.engine.is_empty()
    }

    pub fn stats(&self) -> JsValue {
        let s = self.engine.stats();
        let obj = js_sys::Object::new();
        let _ = js_sys::Reflect::set(
            &obj,
            &JsValue::from_str("count"),
            &JsValue::from_f64(s.count as f64),
        );
        let _ = js_sys::Reflect::set(
            &obj,
            &JsValue::from_str("docCount"),
            &JsValue::from_f64(s.doc_count as f64),
        );
        let _ = js_sys::Reflect::set(
            &obj,
            &JsValue::from_str("deleted"),
            &JsValue::from_f64(s.deleted as f64),
        );
        let _ = js_sys::Reflect::set(
            &obj,
            &JsValue::from_str("termCount"),
            &JsValue::from_f64(s.term_count as f64),
        );
        let _ = js_sys::Reflect::set(
            &obj,
            &JsValue::from_str("memoryBytes"),
            &JsValue::from_f64(s.memory_bytes as f64),
        );
        obj.into()
    }

    #[wasm_bindgen(js_name = fieldTotals)]
    pub fn field_totals(&self) -> JsValue {
        field_totals_to_js(self.engine.field_names(), self.engine.field_totals())
    }

    #[wasm_bindgen(js_name = termDf)]
    pub fn term_df(&self, terms: JsValue) -> Result<Vec<u32>, JsValue> {
        let terms: Vec<String> = decode(terms, "terms")?;
        Ok(terms.iter().map(|t| self.engine.term_df(t)).collect())
    }

    #[wasm_bindgen(js_name = expandTerms)]
    pub fn expand_terms(&self, query: &str, options: JsValue) -> Result<JsValue, JsValue> {
        let opts = decode_search_options(&options, self.engine.tokenizer_options())?;
        let q_tokens = extract_query_tokens(query, &opts);
        let expanded = self.engine.expand_query_terms(&q_tokens, opts.loose);
        Ok(expanded_to_js(expanded))
    }

    pub fn search(&self, query: &str, options: JsValue) -> Result<JsValue, JsValue> {
        let opts = decode_search_options(&options, self.engine.tokenizer_options())?;
        let hits = self.engine.search(query, &opts).map_err(to_js)?;
        Ok(hits_to_js(hits))
    }

    #[wasm_bindgen(js_name = searchWithGlobalStats)]
    pub fn search_with_global_stats(
        &self,
        global_terms: JsValue,
        global_avgdl: JsValue,
        options: JsValue,
    ) -> Result<JsValue, JsValue> {
        let terms = decode_global_terms(&global_terms)?;
        let avgdl = decode_global_avgdl(&global_avgdl)?;
        let opts = decode_search_options(&options, self.engine.tokenizer_options())?;
        let hits = self
            .engine
            .search_with_global_terms(&terms, &avgdl, &opts)
            .map_err(to_js)?;
        Ok(hits_to_js(hits))
    }

    pub fn serialize(&self) -> Result<Vec<u8>, JsValue> {
        self.engine.serialize().map_err(to_js)
    }

    pub fn deserialize(bytes: JsValue, options: JsValue) -> Result<LunaFulltext, JsValue> {
        set_panic_hook();
        let raw = bytes_from_js(&bytes)?;
        let tok_opts = decode_tokenizer_options(&options)?;
        let engine = FulltextEngine::load(&raw, tok_opts).map_err(to_js)?;
        Ok(LunaFulltext { engine })
    }

    #[wasm_bindgen(js_name = buildLfsSegment)]
    pub fn build_lfs_segment(items: JsValue, options: JsValue) -> Result<Vec<u8>, JsValue> {
        set_panic_hook();
        let docs = decode_fulltext_docs(items)?;
        let tok_opts = decode_tokenizer_options(&options)?;
        build_segment(&docs, tok_opts).map_err(to_js)
    }
}

// ---------------------------------------------------------------------------
// LunaPagedSegment (Paged LFS1 Reader via BlockSource / fs.readSync)
// ---------------------------------------------------------------------------

/// Paged immutable `LFS1` segment reader backed by a JS `readFn(offset, dst)`
/// callback (for Node `fs.readSync`) or an in-memory buffer (`fromBytes`).
#[wasm_bindgen]
pub struct LunaPagedSegment {
    reader: SegmentReader<WasmSegmentSource>,
}

#[wasm_bindgen]
impl LunaPagedSegment {
    /// Open an `LFS1` segment from a JS paged read callback
    /// `readFn(offset: number, dst: Uint8Array) => number`.
    #[wasm_bindgen(constructor)]
    pub fn new(
        file_len: f64,
        read_fn: js_sys::Function,
        cache_bytes: Option<usize>,
    ) -> Result<LunaPagedSegment, JsValue> {
        set_panic_hook();
        if !file_len.is_finite() || file_len < 0.0 {
            return Err(type_error("fileLen must be a non-negative finite number"));
        }
        let source = WasmSegmentSource::Callback(JsCallbackBlockSource { read_fn });
        let reader = SegmentReader::open_with_cache(
            source,
            file_len as u64,
            cache_bytes.unwrap_or(DEFAULT_CACHE_BYTES),
        )
        .map_err(to_js)?;
        Ok(LunaPagedSegment { reader })
    }

    /// Open an `LFS1` segment directly from an in-memory `Uint8Array` or `ArrayBuffer`.
    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(
        bytes: JsValue,
        cache_bytes: Option<usize>,
    ) -> Result<LunaPagedSegment, JsValue> {
        set_panic_hook();
        let raw = bytes_from_js(&bytes)?;
        let len = raw.len() as u64;
        let source = WasmSegmentSource::Owned(OwnedBlockSource(raw));
        let reader =
            SegmentReader::open_with_cache(source, len, cache_bytes.unwrap_or(DEFAULT_CACHE_BYTES))
                .map_err(to_js)?;
        Ok(LunaPagedSegment { reader })
    }

    #[wasm_bindgen(js_name = docCount)]
    pub fn doc_count(&self) -> u32 {
        self.reader.doc_count()
    }

    #[wasm_bindgen(js_name = termCount)]
    pub fn term_count(&self) -> u32 {
        self.reader.term_count()
    }

    #[wasm_bindgen(js_name = fieldTotals)]
    pub fn field_totals(&self) -> JsValue {
        field_totals_to_js(self.reader.field_names(), self.reader.field_totals())
    }

    #[wasm_bindgen(js_name = termDf)]
    pub fn term_df(&self, terms: JsValue) -> Result<Vec<u32>, JsValue> {
        let terms: Vec<String> = decode(terms, "terms")?;
        let mut out = Vec::with_capacity(terms.len());
        for t in &terms {
            let df = match self.reader.lookup_term(t).map_err(to_js)? {
                Some(entry) => entry.df,
                None => 0,
            };
            out.push(df);
        }
        Ok(out)
    }

    #[wasm_bindgen(js_name = expandTerms)]
    pub fn expand_terms(&self, query: &str, options: JsValue) -> Result<JsValue, JsValue> {
        let opts = decode_search_options(&options, TokenizerOptions::default())?;
        let q_tokens = extract_query_tokens(query, &opts);
        let expanded =
            expand_segment_query_terms(&self.reader, &q_tokens, opts.loose).map_err(to_js)?;
        Ok(expanded_to_js(expanded))
    }

    #[wasm_bindgen(js_name = findDocId)]
    pub fn find_doc_id(&self, external_id: &str) -> Result<Option<u32>, JsValue> {
        self.reader.find_doc_id(external_id).map_err(to_js)
    }

    #[wasm_bindgen(js_name = getDoc)]
    pub fn get_doc(&self, doc_id: u32) -> Result<JsValue, JsValue> {
        let Some((id, payload)) = self.reader.get_doc(doc_id).map_err(to_js)? else {
            return Ok(JsValue::UNDEFINED);
        };
        let obj = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&obj, &JsValue::from_str("id"), &JsValue::from_str(&id));
        if let Some(ref p) = payload {
            let _ = js_sys::Reflect::set(&obj, &JsValue::from_str("payload"), &meta_to_js(p));
        }
        Ok(obj.into())
    }

    pub fn search(
        &self,
        query: &str,
        options: JsValue,
        deleted_bits: JsValue,
    ) -> Result<JsValue, JsValue> {
        let opts = decode_search_options(&options, TokenizerOptions::default())?;
        let live = deleted_bytes_to_live_bitset(self.reader.doc_count() as usize, &deleted_bits)?;
        let hits = search_segment(&self.reader, query, &opts, live.as_ref()).map_err(to_js)?;
        Ok(hits_to_js(hits))
    }

    #[wasm_bindgen(js_name = searchWithGlobalStats)]
    pub fn search_with_global_stats(
        &self,
        global_terms: JsValue,
        global_avgdl: JsValue,
        options: JsValue,
        deleted_bits: JsValue,
    ) -> Result<JsValue, JsValue> {
        let terms = decode_global_terms(&global_terms)?;
        let avgdl = decode_global_avgdl(&global_avgdl)?;
        let opts = decode_search_options(&options, TokenizerOptions::default())?;
        let live = deleted_bytes_to_live_bitset(self.reader.doc_count() as usize, &deleted_bits)?;
        let hits =
            search_segment_with_global_terms(&self.reader, &terms, &avgdl, &opts, live.as_ref())
                .map_err(to_js)?;
        Ok(hits_to_js(hits))
    }

    pub fn stats(&self) -> JsValue {
        let obj = js_sys::Object::new();
        let _ = js_sys::Reflect::set(
            &obj,
            &JsValue::from_str("docCount"),
            &JsValue::from_f64(self.reader.doc_count() as f64),
        );
        let _ = js_sys::Reflect::set(
            &obj,
            &JsValue::from_str("termCount"),
            &JsValue::from_f64(self.reader.term_count() as f64),
        );
        let _ = js_sys::Reflect::set(
            &obj,
            &JsValue::from_str("numFields"),
            &JsValue::from_f64(self.reader.num_fields() as f64),
        );
        let _ = js_sys::Reflect::set(
            &obj,
            &JsValue::from_str("residentBytes"),
            &JsValue::from_f64(self.reader.resident_bytes() as f64),
        );
        let _ = js_sys::Reflect::set(
            &obj,
            &JsValue::from_str("fileLen"),
            &JsValue::from_f64(self.reader.file_len() as f64),
        );
        obj.into()
    }

    /// Streaming K-way merge over multiple `LFS1` segments opened via
    /// `(fileLens, readFns, deletedBitsets)`, dropping tombstoned docs and
    /// returning a single compacted `LFS1` `Uint8Array`!
    #[wasm_bindgen(js_name = mergeLfsSegments)]
    pub fn merge_lfs_segments(
        file_lens: Vec<f64>,
        read_fns: js_sys::Array,
        deleted_bitsets: js_sys::Array,
    ) -> Result<Vec<u8>, JsValue> {
        set_panic_hook();
        let n = file_lens.len();
        if read_fns.length() as usize != n {
            return Err(type_error("readFns length must match fileLens length"));
        }
        let mut opened: Vec<(SegmentReader<JsCallbackBlockSource>, Option<RowBitset>)> =
            Vec::with_capacity(n);

        for i in 0..n {
            let flen = file_lens[i];
            if !flen.is_finite() || flen < 0.0 {
                return Err(type_error("fileLens must contain non-negative numbers"));
            }
            let fn_val = read_fns.get(i as u32);
            let read_fn = fn_val
                .dyn_into::<js_sys::Function>()
                .map_err(|_| type_error("readFns entries must be functions"))?;
            let reader = SegmentReader::open_with_cache(
                JsCallbackBlockSource { read_fn },
                flen as u64,
                256 * 1024,
            )
            .map_err(to_js)?;
            let del_val = if (i as u32) < deleted_bitsets.length() {
                deleted_bitsets.get(i as u32)
            } else {
                JsValue::UNDEFINED
            };
            let live = deleted_bytes_to_live_bitset(reader.doc_count() as usize, &del_val)?;
            opened.push((reader, live));
        }

        let refs: Vec<(&SegmentReader<JsCallbackBlockSource>, Option<&RowBitset>)> =
            opened.iter().map(|(r, l)| (r, l.as_ref())).collect();

        merge_segments(&refs).map_err(to_js)
    }
}

// ---------------------------------------------------------------------------
// Free functions: fuseRankings & tokenizeText
// ---------------------------------------------------------------------------

fn decode_scored_ids(value: &JsValue, label: &str) -> Result<Vec<ScoredId>, JsValue> {
    if value.is_undefined() || value.is_null() {
        return Ok(Vec::new());
    }
    if !js_sys::Array::is_array(value) {
        return Err(type_error(&format!("{label} must be an array")));
    }
    let arr: &js_sys::Array = value.unchecked_ref();
    let mut out = Vec::with_capacity(arr.length() as usize);
    let k_id = JsValue::from_str("id");
    let k_score = JsValue::from_str("score");
    let k_dist = JsValue::from_str("distance");

    for i in 0..arr.length() {
        let item = arr.get(i);
        let id = js_sys::Reflect::get(&item, &k_id)
            .ok()
            .and_then(|v| v.as_string())
            .ok_or_else(|| type_error(&format!("{label}[{i}].id must be a string")))?;
        let score_val = js_sys::Reflect::get(&item, &k_score).unwrap_or(JsValue::UNDEFINED);
        let score = if let Some(s) = score_val.as_f64() {
            s as f32
        } else {
            let dist_val = js_sys::Reflect::get(&item, &k_dist).unwrap_or(JsValue::UNDEFINED);
            dist_val
                .as_f64()
                .ok_or_else(|| type_error(&format!("{label}[{i}].score must be a number")))?
                as f32
        };
        out.push(ScoredId { id, score });
    }
    Ok(out)
}

fn hybrid_hits_to_js(hits: Vec<HybridHit>) -> JsValue {
    let arr = js_sys::Array::new_with_length(hits.len() as u32);
    let k_id = JsValue::from_str("id");
    let k_score = JsValue::from_str("score");
    let k_vec = JsValue::from_str("vectorScore");
    let k_txt = JsValue::from_str("textScore");

    for (i, h) in hits.into_iter().enumerate() {
        let obj = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&obj, &k_id, &JsValue::from_str(&h.id));
        let _ = js_sys::Reflect::set(&obj, &k_score, &JsValue::from_f64(h.score as f64));
        if let Some(vs) = h.vector_score {
            let _ = js_sys::Reflect::set(&obj, &k_vec, &JsValue::from_f64(vs as f64));
        }
        if let Some(ts) = h.text_score {
            let _ = js_sys::Reflect::set(&obj, &k_txt, &JsValue::from_f64(ts as f64));
        }
        arr.set(i as u32, obj.into());
    }
    arr.into()
}

/// Fuse dense vector hits and sparse fulltext hits using RRF (default `k = 60`)
/// or Linear normalization.
#[wasm_bindgen(js_name = fuseRankings)]
pub fn fuse_rankings_js(
    vector_hits: JsValue,
    text_hits: JsValue,
    options: JsValue,
) -> Result<JsValue, JsValue> {
    let v_hits = decode_scored_ids(&vector_hits, "vectorHits")?;
    let t_hits = decode_scored_ids(&text_hits, "textHits")?;

    let mut method_name = "rrf".to_string();
    let mut k = 60.0f32;
    let mut vector_weight = 1.0f32;
    let mut text_weight = 1.0f32;
    let mut alpha = 0.5f32;
    let mut metric = Distance::Cosine;
    let mut top_k = v_hits.len().saturating_add(t_hits.len()).max(10);
    let mut offset = 0usize;

    if !options.is_undefined() && !options.is_null() {
        if !options.is_object() || js_sys::Array::is_array(&options) {
            return Err(type_error("fuseRankings options must be an object"));
        }
        let read_prop = |name: &str| {
            js_sys::Reflect::get(&options, &JsValue::from_str(name)).unwrap_or(JsValue::UNDEFINED)
        };
        if let Some(m) = read_prop("method")
            .as_string()
            .or_else(|| read_prop("fusion").as_string())
        {
            method_name = m.to_ascii_lowercase();
        }
        if let Some(v) = read_prop("k")
            .as_f64()
            .or_else(|| read_prop("rrfK").as_f64())
        {
            k = v as f32;
        }
        if let Some(v) = read_prop("vectorWeight").as_f64() {
            vector_weight = v as f32;
        }
        if let Some(v) = read_prop("textWeight").as_f64() {
            text_weight = v as f32;
        }
        if let Some(v) = read_prop("alpha").as_f64() {
            alpha = v as f32;
        }
        if let Some(m) = read_prop("metric").as_string() {
            metric =
                Distance::parse(&m).ok_or_else(|| type_error(&format!("unknown metric {m:?}")))?;
        }
        if let Some(v) = read_prop("topK").as_f64() {
            if !v.is_finite() || v < 0.0 || v.fract() != 0.0 {
                return Err(type_error("options.topK must be a non-negative integer"));
            }
            top_k = v as usize;
        }
        if let Some(v) = read_prop("offset").as_f64() {
            if !v.is_finite() || v < 0.0 || v.fract() != 0.0 {
                return Err(type_error("options.offset must be a non-negative integer"));
            }
            offset = v as usize;
        }
    }

    let fusion = match method_name.as_str() {
        "rrf" => FusionMethod::Rrf {
            k,
            vector_weight,
            text_weight,
        },
        "linear" => FusionMethod::Linear { alpha, metric },
        other => {
            return Err(type_error(&format!(
                "unknown fusion method {other:?}; expected \"rrf\" or \"linear\""
            )));
        }
    };

    let _ = (DEFAULT_K1, DEFAULT_B);
    let fused = fuse_rankings(&v_hits, &t_hits, fusion, top_k, offset);
    Ok(hybrid_hits_to_js(fused))
}

/// Tokenize text using the built-in `@chatluna/search-text`-compatible tokenizer.
#[wasm_bindgen(js_name = tokenizeText)]
pub fn tokenize_text(text: &str, cjk_unigrams: Option<bool>) -> Vec<String> {
    tokenize(
        text,
        TokenizerOptions {
            cjk_unigrams: cjk_unigrams.unwrap_or(false),
        },
    )
}
