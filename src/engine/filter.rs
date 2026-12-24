//! Minato-aligned structured metadata filter DSL, compiler, and bitset
//! evaluator.
//!
//! Supported operators:
//! - Logical: `$and`, `$or`, `$not` (top-level multi-key object is implicit
//!   `$and`; `{}` -> `MatchAll`; `$and: []` -> `MatchAll`; `$or: []` -> `MatchNone`).
//! - Comparison & membership: `$eq`, `$ne`, `$in`, `$nin`, `$gt`, `$gte`,
//!   `$lt`, `$lte`, `$exists`, `$contains`, `$containsAny`, `$containsAll`,
//!   plus field-level `$not`.
//! - Shorthand scalar / array / object field equality: `{ "kbId": "kb-1" }`.
//! - Dot-path nested fields: `"meta.folder"` (checking literal dotted root key
//!   first).

use std::cmp::Ordering;

use crate::engine::bitset::RowBitset;
use crate::engine::meta::{
    FieldIndex, MetaRef, MetaStore, MetaValue, NumKey, ScalarKey, cmp_finite_f64, cmp_int_float,
    read_path_ref,
};
use crate::engine::types::{EngineError, EngineResult};

/// Maximum AST nesting depth accepted by [`CompiledFilter::compile`].
pub const MAX_FILTER_DEPTH: usize = 32;

/// Maximum AST node count accepted by [`CompiledFilter::compile`].
pub const MAX_FILTER_NODES: usize = 1024;

// ---------------------------------------------------------------------------
// AST types
// ---------------------------------------------------------------------------

/// Dot-separated field path pre-split at compile time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldPath {
    pub full: String,
    pub segments: Vec<String>,
}

impl FieldPath {
    pub fn new(path: impl Into<String>) -> Self {
        let full = path.into();
        let segments = full.split('.').map(str::to_string).collect();
        Self { full, segments }
    }

    #[inline]
    fn read_ref<'a>(&self, raw: &'a [u8]) -> Option<MetaRef<'a>> {
        if self.segments.len() == 1 {
            let seg = self.segments.first().map(String::as_str).unwrap_or("");
            read_path_ref(raw, &self.full, &[seg])
        } else {
            let refs: Vec<&str> = self.segments.iter().map(String::as_str).collect();
            read_path_ref(raw, &self.full, &refs)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RangeOp {
    Gt,
    Gte,
    Lt,
    Lte,
}

#[derive(Debug, Clone, PartialEq)]
pub enum RangeBound {
    Num(NumKey),
    Str(String),
}

#[derive(Debug, Clone, PartialEq)]
pub enum FieldOp {
    Eq(MetaValue),
    Ne(MetaValue),
    In(Vec<MetaValue>),
    Nin(Vec<MetaValue>),
    Range(RangeOp, RangeBound),
    Exists(bool),
    Contains(MetaValue),
    ContainsAny(Vec<MetaValue>),
    ContainsAll(Vec<MetaValue>),
}

/// Compiled, validated filter AST ready for bitset pushdown evaluation.
#[derive(Debug, Clone, PartialEq)]
pub enum FilterExpr {
    MatchAll,
    MatchNone,
    And(Vec<FilterExpr>),
    Or(Vec<FilterExpr>),
    Not(Box<FilterExpr>),
    Field { path: FieldPath, op: FieldOp },
}

/// Wrapper around a validated [`FilterExpr`].
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledFilter {
    expr: FilterExpr,
}

impl CompiledFilter {
    /// Compile a filter from a [`MetaValue`] (e.g. deserialized directly from
    /// JS via `serde-wasm-bindgen`).
    pub fn compile(value: &MetaValue) -> EngineResult<Self> {
        value.validate()?;
        let mut nodes = 0usize;
        let expr = compile_top(value, 0, &mut nodes)?;
        Ok(Self { expr })
    }

    /// Borrow the underlying compiled expression.
    #[inline]
    pub fn expr(&self) -> &FilterExpr {
        &self.expr
    }

    /// `true` if this filter statically matches every live row (`{}` / `$and: []`).
    #[inline]
    pub fn is_match_all(&self) -> bool {
        matches!(self.expr, FilterExpr::MatchAll)
    }

    /// `true` if this filter statically matches zero rows (`$or: []`).
    #[inline]
    pub fn is_match_none(&self) -> bool {
        matches!(self.expr, FilterExpr::MatchNone)
    }
}

// ---------------------------------------------------------------------------
// Compiler
// ---------------------------------------------------------------------------

fn bump_node(nodes: &mut usize) -> EngineResult<()> {
    *nodes += 1;
    if *nodes > MAX_FILTER_NODES {
        return Err(EngineError::new(format!(
            "filter exceeds maximum AST node limit of {MAX_FILTER_NODES}"
        )));
    }
    Ok(())
}

fn check_depth(depth: usize) -> EngineResult<()> {
    if depth > MAX_FILTER_DEPTH {
        return Err(EngineError::new(format!(
            "filter exceeds maximum nesting depth of {MAX_FILTER_DEPTH}"
        )));
    }
    Ok(())
}

fn compile_top(value: &MetaValue, depth: usize, nodes: &mut usize) -> EngineResult<FilterExpr> {
    check_depth(depth)?;
    bump_node(nodes)?;

    let MetaValue::Object(entries) = value else {
        return Err(EngineError::new("filter must be a JSON object"));
    };

    if entries.is_empty() {
        return Ok(FilterExpr::MatchAll);
    }

    let mut clauses = Vec::with_capacity(entries.len());

    for (key, val) in entries {
        if key.starts_with('$') {
            match key.as_str() {
                "$and" => {
                    let MetaValue::Array(items) = val else {
                        return Err(EngineError::new("$and operand must be an array of objects"));
                    };
                    if items.is_empty() {
                        clauses.push(FilterExpr::MatchAll);
                    } else {
                        let mut subs = Vec::with_capacity(items.len());
                        for item in items {
                            subs.push(compile_top(item, depth + 1, nodes)?);
                        }
                        clauses.push(simplify_and(subs));
                    }
                }
                "$or" => {
                    let MetaValue::Array(items) = val else {
                        return Err(EngineError::new("$or operand must be an array of objects"));
                    };
                    if items.is_empty() {
                        clauses.push(FilterExpr::MatchNone);
                    } else {
                        let mut subs = Vec::with_capacity(items.len());
                        for item in items {
                            subs.push(compile_top(item, depth + 1, nodes)?);
                        }
                        clauses.push(simplify_or(subs));
                    }
                }
                "$not" => {
                    let MetaValue::Object(_) = val else {
                        return Err(EngineError::new("$not operand must be a filter object"));
                    };
                    let inner = compile_top(val, depth + 1, nodes)?;
                    clauses.push(simplify_not(inner));
                }
                other => {
                    return Err(EngineError::new(format!(
                        "unknown top-level filter operator {other:?}"
                    )));
                }
            }
        } else {
            if key.is_empty() {
                return Err(EngineError::new("filter field path must not be empty"));
            }
            let path = FieldPath::new(key.as_str());
            clauses.push(compile_field_condition(&path, val, depth + 1, nodes)?);
        }
    }

    Ok(simplify_and(clauses))
}

fn compile_field_condition(
    path: &FieldPath,
    value: &MetaValue,
    depth: usize,
    nodes: &mut usize,
) -> EngineResult<FilterExpr> {
    check_depth(depth)?;

    if let MetaValue::Object(entries) = value {
        let has_dollar = entries.iter().any(|(k, _)| k.starts_with('$'));
        let has_plain = entries.iter().any(|(k, _)| !k.starts_with('$'));

        if has_dollar && has_plain {
            return Err(EngineError::new(format!(
                "filter condition for field {:?} cannot mix '$' operators with plain keys",
                path.full
            )));
        }

        if has_dollar {
            let mut ops = Vec::with_capacity(entries.len());
            for (op_name, operand) in entries {
                bump_node(nodes)?;
                let expr = match op_name.as_str() {
                    "$eq" => FilterExpr::Field {
                        path: path.clone(),
                        op: FieldOp::Eq(normalized_clone(operand)),
                    },
                    "$ne" => FilterExpr::Field {
                        path: path.clone(),
                        op: FieldOp::Ne(normalized_clone(operand)),
                    },
                    "$in" => {
                        let MetaValue::Array(items) = operand else {
                            return Err(EngineError::new(format!(
                                "$in operand for field {:?} must be an array",
                                path.full
                            )));
                        };
                        FilterExpr::Field {
                            path: path.clone(),
                            op: FieldOp::In(items.iter().map(normalized_clone).collect()),
                        }
                    }
                    "$nin" => {
                        let MetaValue::Array(items) = operand else {
                            return Err(EngineError::new(format!(
                                "$nin operand for field {:?} must be an array",
                                path.full
                            )));
                        };
                        FilterExpr::Field {
                            path: path.clone(),
                            op: FieldOp::Nin(items.iter().map(normalized_clone).collect()),
                        }
                    }
                    "$gt" => FilterExpr::Field {
                        path: path.clone(),
                        op: FieldOp::Range(
                            RangeOp::Gt,
                            parse_range_bound("$gt", &path.full, operand)?,
                        ),
                    },
                    "$gte" => FilterExpr::Field {
                        path: path.clone(),
                        op: FieldOp::Range(
                            RangeOp::Gte,
                            parse_range_bound("$gte", &path.full, operand)?,
                        ),
                    },
                    "$lt" => FilterExpr::Field {
                        path: path.clone(),
                        op: FieldOp::Range(
                            RangeOp::Lt,
                            parse_range_bound("$lt", &path.full, operand)?,
                        ),
                    },
                    "$lte" => FilterExpr::Field {
                        path: path.clone(),
                        op: FieldOp::Range(
                            RangeOp::Lte,
                            parse_range_bound("$lte", &path.full, operand)?,
                        ),
                    },
                    "$exists" => {
                        let MetaValue::Bool(b) = operand else {
                            return Err(EngineError::new(format!(
                                "$exists operand for field {:?} must be a boolean",
                                path.full
                            )));
                        };
                        FilterExpr::Field {
                            path: path.clone(),
                            op: FieldOp::Exists(*b),
                        }
                    }
                    "$contains" => FilterExpr::Field {
                        path: path.clone(),
                        op: FieldOp::Contains(normalized_clone(operand)),
                    },
                    "$containsAny" => {
                        let MetaValue::Array(items) = operand else {
                            return Err(EngineError::new(format!(
                                "$containsAny operand for field {:?} must be an array",
                                path.full
                            )));
                        };
                        FilterExpr::Field {
                            path: path.clone(),
                            op: FieldOp::ContainsAny(items.iter().map(normalized_clone).collect()),
                        }
                    }
                    "$containsAll" => {
                        let MetaValue::Array(items) = operand else {
                            return Err(EngineError::new(format!(
                                "$containsAll operand for field {:?} must be an array",
                                path.full
                            )));
                        };
                        FilterExpr::Field {
                            path: path.clone(),
                            op: FieldOp::ContainsAll(items.iter().map(normalized_clone).collect()),
                        }
                    }
                    "$not" => {
                        let inner = compile_field_condition(path, operand, depth + 1, nodes)?;
                        simplify_not(inner)
                    }
                    other => {
                        return Err(EngineError::new(format!(
                            "unknown filter operator {other:?} on field {:?}",
                            path.full
                        )));
                    }
                };
                ops.push(expr);
            }
            return Ok(simplify_and(ops));
        }
    }

    bump_node(nodes)?;
    Ok(FilterExpr::Field {
        path: path.clone(),
        op: FieldOp::Eq(normalized_clone(value)),
    })
}

fn normalized_clone(v: &MetaValue) -> MetaValue {
    let mut c = v.clone();
    c.normalize();
    c
}

fn parse_range_bound(op: &str, field: &str, operand: &MetaValue) -> EngineResult<RangeBound> {
    match operand {
        MetaValue::Int(i) => Ok(RangeBound::Num(NumKey::Int(*i))),
        MetaValue::Float(f) => {
            if !f.is_finite() {
                return Err(EngineError::new(format!(
                    "{op} operand for field {field:?} must be finite"
                )));
            }
            Ok(RangeBound::Num(NumKey::from_f64(*f)))
        }
        MetaValue::Str(s) => Ok(RangeBound::Str(s.clone())),
        _ => Err(EngineError::new(format!(
            "{op} operand for field {field:?} must be a number or string"
        ))),
    }
}

fn expr_cost_rank(expr: &FilterExpr) -> u8 {
    match expr {
        FilterExpr::MatchNone => 0,
        FilterExpr::Field {
            op: FieldOp::Eq(_) | FieldOp::Contains(_) | FieldOp::ContainsAll(_),
            ..
        } => 1,
        FilterExpr::Field {
            op:
                FieldOp::In(_) | FieldOp::ContainsAny(_) | FieldOp::Range(_, _) | FieldOp::Exists(true),
            ..
        } => 2,
        FilterExpr::Field {
            op: FieldOp::Exists(false) | FieldOp::Ne(_) | FieldOp::Nin(_),
            ..
        } => 3,
        FilterExpr::And(_) => 4,
        FilterExpr::Or(_) | FilterExpr::Not(_) => 5,
        FilterExpr::MatchAll => 6,
    }
}

fn simplify_and(clauses: Vec<FilterExpr>) -> FilterExpr {
    let mut flat = Vec::with_capacity(clauses.len());
    for clause in clauses {
        match clause {
            FilterExpr::MatchNone => return FilterExpr::MatchNone,
            FilterExpr::MatchAll => {}
            FilterExpr::And(nested) => flat.extend(nested),
            other => flat.push(other),
        }
    }
    if flat.is_empty() {
        return FilterExpr::MatchAll;
    }
    if flat.len() == 1 {
        return flat.into_iter().next().unwrap_or(FilterExpr::MatchAll);
    }
    flat.sort_by_key(expr_cost_rank);
    FilterExpr::And(flat)
}

fn simplify_or(clauses: Vec<FilterExpr>) -> FilterExpr {
    let mut flat = Vec::with_capacity(clauses.len());
    for clause in clauses {
        match clause {
            FilterExpr::MatchAll => return FilterExpr::MatchAll,
            FilterExpr::MatchNone => {}
            FilterExpr::Or(nested) => flat.extend(nested),
            other => flat.push(other),
        }
    }
    if flat.is_empty() {
        return FilterExpr::MatchNone;
    }
    if flat.len() == 1 {
        return flat.into_iter().next().unwrap_or(FilterExpr::MatchNone);
    }
    FilterExpr::Or(flat)
}

fn simplify_not(inner: FilterExpr) -> FilterExpr {
    match inner {
        FilterExpr::MatchAll => FilterExpr::MatchNone,
        FilterExpr::MatchNone => FilterExpr::MatchAll,
        FilterExpr::Not(double) => *double,
        other => FilterExpr::Not(Box::new(other)),
    }
}

// ---------------------------------------------------------------------------
// Evaluator
// ---------------------------------------------------------------------------

/// Evaluate `filter` against `meta` over all `live_bits`, returning the
/// matching live [`RowBitset`] and exact `matched_count`.
pub fn evaluate(
    filter: &CompiledFilter,
    meta: &MetaStore,
    live_bits: &RowBitset,
) -> (RowBitset, usize) {
    let mask = eval_expr(&filter.expr, meta, live_bits);
    let count = mask.count_ones();
    (mask, count)
}

/// Evaluate `filter` directly against a single row's raw TLV bytes (empty slice
/// means no metadata payload). Used for zero-allocation on-demand filtering in
/// paged fulltext segments without loading a full [`MetaStore`] into RAM.
pub fn matches_raw_tlv(filter: &CompiledFilter, raw: &[u8]) -> bool {
    eval_expr_raw(&filter.expr, raw)
}

fn eval_expr_raw(expr: &FilterExpr, raw: &[u8]) -> bool {
    match expr {
        FilterExpr::MatchAll => true,
        FilterExpr::MatchNone => false,
        FilterExpr::And(children) => children.iter().all(|c| eval_expr_raw(c, raw)),
        FilterExpr::Or(children) => children.iter().any(|c| eval_expr_raw(c, raw)),
        FilterExpr::Not(inner) => !eval_expr_raw(inner, raw),
        FilterExpr::Field { path, op } => {
            let field = path.read_ref(raw);
            match_field_ref(field, op)
        }
    }
}

fn eval_expr(expr: &FilterExpr, meta: &MetaStore, live_bits: &RowBitset) -> RowBitset {
    let slots = live_bits.len();
    match expr {
        FilterExpr::MatchAll => live_bits.clone(),
        FilterExpr::MatchNone => RowBitset::new(slots),
        FilterExpr::And(children) => {
            let mut acc = live_bits.clone();
            for child in children {
                let sub = eval_expr(child, meta, &acc);
                acc = sub;
                if acc.count_ones() == 0 {
                    break;
                }
            }
            acc
        }
        FilterExpr::Or(children) => {
            let mut acc = RowBitset::new(slots);
            let live_count = live_bits.count_ones();
            for child in children {
                let sub = eval_expr(child, meta, live_bits);
                acc.or_with(&sub);
                if acc.count_ones() == live_count {
                    break;
                }
            }
            acc
        }
        FilterExpr::Not(inner) => {
            let mut sub = eval_expr(inner, meta, live_bits);
            sub.invert_masked(live_bits);
            sub
        }
        FilterExpr::Field { path, op } => eval_field(path, op, meta, live_bits),
    }
}

fn eval_field(
    path: &FieldPath,
    op: &FieldOp,
    meta: &MetaStore,
    live_bits: &RowBitset,
) -> RowBitset {
    // Try lazy FieldIndex first (automatically built on first query up to cap).
    if let Some(Some(indexed_mask)) = meta.with_field_index(&path.full, |idx| {
        eval_field_with_index(path, op, idx, meta, live_bits)
    }) {
        return indexed_mask;
    }

    // Fallback: direct zero-alloc TLV scan over `live_bits`.
    eval_field_scan(path, op, meta, live_bits)
}

/// Evaluate using a cached [`FieldIndex`]. Returns `Some(mask)` when handled
/// (using index or index-pruned candidate scan), or `None` to fall back to full
/// `live_bits` scan.
fn eval_field_with_index(
    path: &FieldPath,
    op: &FieldOp,
    idx: &mut FieldIndex,
    meta: &MetaStore,
    live_bits: &RowBitset,
) -> Option<RowBitset> {
    let slots = live_bits.len();

    match op {
        FieldOp::Exists(true) => {
            let mut out = live_bits.clone();
            out.and_with(&idx.present);
            Some(out)
        }
        FieldOp::Exists(false) => {
            let mut out = idx.present.clone();
            out.resize(slots, false);
            out.invert_masked(live_bits);
            Some(out)
        }
        FieldOp::Eq(target) => eval_eq_indexed(path, target, idx, meta, live_bits),
        FieldOp::Ne(target) => {
            let mut eq = eval_eq_indexed(path, target, idx, meta, live_bits)?;
            eq.invert_masked(live_bits);
            Some(eq)
        }
        FieldOp::In(targets) => eval_in_indexed(path, targets, idx, meta, live_bits),
        FieldOp::Nin(targets) => {
            let mut in_mask = eval_in_indexed(path, targets, idx, meta, live_bits)?;
            in_mask.invert_masked(live_bits);
            Some(in_mask)
        }
        FieldOp::Range(rop, RangeBound::Num(bound)) => {
            let sorted = idx.numeric_sorted();
            let slice = match rop {
                RangeOp::Gt => {
                    let start = sorted.partition_point(|&(k, _)| k <= *bound);
                    &sorted[start..]
                }
                RangeOp::Gte => {
                    let start = sorted.partition_point(|&(k, _)| k < *bound);
                    &sorted[start..]
                }
                RangeOp::Lt => {
                    let end = sorted.partition_point(|&(k, _)| k < *bound);
                    &sorted[..end]
                }
                RangeOp::Lte => {
                    let end = sorted.partition_point(|&(k, _)| k <= *bound);
                    &sorted[..end]
                }
            };
            let mut out = RowBitset::new(slots);
            for &(_, row) in slice {
                if live_bits.contains(row as usize) {
                    out.set(row as usize);
                }
            }
            Some(out)
        }
        FieldOp::Range(rop, RangeBound::Str(bound)) => {
            // Only scan rows that are live AND non-null on this field.
            let mut candidates = live_bits.clone();
            candidates.and_with(&idx.non_null);
            let mut out = RowBitset::new(slots);
            for row in candidates.iter_ones() {
                if let Some(MetaRef::Str(s)) = path.read_ref(meta.raw_row(row as usize))
                    && cmp_range_ord(s.cmp(bound.as_str()), *rop)
                {
                    out.set(row as usize);
                }
            }
            Some(out)
        }
        FieldOp::Contains(target) => eval_contains_indexed(path, target, idx, meta, live_bits),
        FieldOp::ContainsAny(targets) => {
            if targets.is_empty() {
                return Some(RowBitset::new(slots));
            }
            let keys: Option<Vec<ScalarKey>> =
                targets.iter().map(ScalarKey::from_meta_value).collect();
            if let Some(keys) = keys {
                let mut out = RowBitset::new(slots);
                for key in &keys {
                    if let Some(rows) = idx.array_elem_inverted.get(key) {
                        for &r in rows {
                            if live_bits.contains(r as usize) {
                                out.set(r as usize);
                            }
                        }
                    }
                }
                return Some(out);
            }
            // Fall back to scanning only array-valued live rows.
            let mut candidates = live_bits.clone();
            candidates.and_with(&idx.is_array);
            Some(eval_field_scan(path, op, meta, &candidates))
        }
        FieldOp::ContainsAll(targets) => {
            if targets.is_empty() {
                let mut out = live_bits.clone();
                out.and_with(&idx.is_array);
                return Some(out);
            }
            let keys: Option<Vec<ScalarKey>> =
                targets.iter().map(ScalarKey::from_meta_value).collect();
            if let Some(keys) = keys {
                let mut lists: Vec<&[u32]> = Vec::with_capacity(keys.len());
                for key in &keys {
                    let Some(rows) = idx.array_elem_inverted.get(key) else {
                        return Some(RowBitset::new(slots));
                    };
                    lists.push(rows.as_slice());
                }
                lists.sort_unstable_by_key(|l| l.len());
                let mut acc = RowBitset::new(slots);
                if let Some(first) = lists.first() {
                    for &r in *first {
                        if live_bits.contains(r as usize) {
                            acc.set(r as usize);
                        }
                    }
                }
                for list in lists.iter().skip(1) {
                    if acc.count_ones() == 0 {
                        break;
                    }
                    let mut next = RowBitset::new(slots);
                    for &r in *list {
                        if acc.contains(r as usize) {
                            next.set(r as usize);
                        }
                    }
                    acc = next;
                }
                return Some(acc);
            }
            let mut candidates = live_bits.clone();
            candidates.and_with(&idx.is_array);
            Some(eval_field_scan(path, op, meta, &candidates))
        }
    }
}

fn eval_eq_indexed(
    path: &FieldPath,
    target: &MetaValue,
    idx: &FieldIndex,
    meta: &MetaStore,
    live_bits: &RowBitset,
) -> Option<RowBitset> {
    let slots = live_bits.len();

    match target {
        MetaValue::Null => {
            // Explicit `null` rows: `present & !non_null`, plus arrays containing `null`.
            let mut out = idx.non_null.clone();
            out.resize(slots, false);
            out.invert_masked(live_bits);
            out.and_with(&idx.present);
            if let Some(arr_rows) = idx.array_elem_inverted.get(&ScalarKey::Null) {
                for &r in arr_rows {
                    if live_bits.contains(r as usize) {
                        out.set(r as usize);
                    }
                }
            }
            Some(out)
        }
        MetaValue::Array(_) => {
            // Full array equality: only need to scan array-valued live rows.
            let mut candidates = live_bits.clone();
            candidates.and_with(&idx.is_array);
            Some(eval_field_scan(
                path,
                &FieldOp::Eq(target.clone()),
                meta,
                &candidates,
            ))
        }
        _ => {
            if let Some(key) = ScalarKey::from_meta_value(target) {
                let mut out = RowBitset::new(slots);
                if let Some(rows) = idx.inverted.get(&key) {
                    for &r in rows {
                        if live_bits.contains(r as usize) {
                            out.set(r as usize);
                        }
                    }
                }
                if let Some(rows) = idx.array_elem_inverted.get(&key) {
                    for &r in rows {
                        if live_bits.contains(r as usize) {
                            out.set(r as usize);
                        }
                    }
                }
                return Some(out);
            }
            // Long string (>256B) or Object equality: scan only live non-null rows.
            let mut candidates = live_bits.clone();
            candidates.and_with(&idx.non_null);
            Some(eval_field_scan(
                path,
                &FieldOp::Eq(target.clone()),
                meta,
                &candidates,
            ))
        }
    }
}

fn eval_in_indexed(
    path: &FieldPath,
    targets: &[MetaValue],
    idx: &FieldIndex,
    meta: &MetaStore,
    live_bits: &RowBitset,
) -> Option<RowBitset> {
    let slots = live_bits.len();
    if targets.is_empty() {
        return Some(RowBitset::new(slots));
    }

    // Fast path when every item in `$in` is indexable (Null or short scalar).
    let all_indexable = targets
        .iter()
        .all(|v| ScalarKey::from_meta_value(v).is_some());

    if all_indexable {
        let mut out = RowBitset::new(slots);
        for target in targets {
            if let Some(sub) = eval_eq_indexed(path, target, idx, meta, live_bits) {
                out.or_with(&sub);
            }
        }
        return Some(out);
    }

    // Mixed or non-scalar `$in`: prune to rows where the field is present.
    let mut candidates = live_bits.clone();
    candidates.and_with(&idx.present);
    Some(eval_field_scan(
        path,
        &FieldOp::In(targets.to_vec()),
        meta,
        &candidates,
    ))
}

fn eval_contains_indexed(
    path: &FieldPath,
    target: &MetaValue,
    idx: &FieldIndex,
    meta: &MetaStore,
    live_bits: &RowBitset,
) -> Option<RowBitset> {
    let slots = live_bits.len();
    if let Some(key) = ScalarKey::from_meta_value(target) {
        let mut out = RowBitset::new(slots);
        if let Some(rows) = idx.array_elem_inverted.get(&key) {
            for &r in rows {
                if live_bits.contains(r as usize) {
                    out.set(r as usize);
                }
            }
        }
        return Some(out);
    }
    let mut candidates = live_bits.clone();
    candidates.and_with(&idx.is_array);
    Some(eval_field_scan(
        path,
        &FieldOp::Contains(target.clone()),
        meta,
        &candidates,
    ))
}

/// Direct zero-alloc TLV scan over `candidates` (a subset of live rows).
fn eval_field_scan(
    path: &FieldPath,
    op: &FieldOp,
    meta: &MetaStore,
    candidates: &RowBitset,
) -> RowBitset {
    let mut out = RowBitset::new(candidates.len());
    for row in candidates.iter_ones() {
        let field = path.read_ref(meta.raw_row(row as usize));
        if match_field_ref(field, op) {
            out.set(row as usize);
        }
    }
    out
}

#[inline]
fn cmp_range_ord(ord: Ordering, op: RangeOp) -> bool {
    match op {
        RangeOp::Gt => ord == Ordering::Greater,
        RangeOp::Gte => ord != Ordering::Less,
        RangeOp::Lt => ord == Ordering::Less,
        RangeOp::Lte => ord != Ordering::Greater,
    }
}

fn match_eq_ref(field: Option<MetaRef<'_>>, target: &MetaValue) -> bool {
    let Some(val) = field else {
        return false;
    };
    if matches!(target, MetaValue::Array(_)) {
        return val.equals_value(target);
    }
    if let MetaRef::Array(_) = val {
        return val
            .array_iter()
            .is_some_and(|mut iter| iter.any(|elem| elem.equals_value(target)));
    }
    val.equals_value(target)
}

fn match_field_ref(field: Option<MetaRef<'_>>, op: &FieldOp) -> bool {
    match op {
        FieldOp::Exists(expected) => field.is_some() == *expected,
        FieldOp::Eq(target) => match_eq_ref(field, target),
        FieldOp::Ne(target) => !match_eq_ref(field, target),
        FieldOp::In(targets) => targets.iter().any(|t| match_eq_ref(field, t)),
        FieldOp::Nin(targets) => !targets.iter().any(|t| match_eq_ref(field, t)),
        FieldOp::Range(rop, bound) => {
            let Some(val) = field else {
                return false;
            };
            match (val, bound) {
                (MetaRef::Int(a), RangeBound::Num(NumKey::Int(b))) => cmp_range_ord(a.cmp(b), *rop),
                (MetaRef::Int(a), RangeBound::Num(NumKey::Float(b))) => {
                    cmp_range_ord(cmp_int_float(a, *b), *rop)
                }
                (MetaRef::Float(a), RangeBound::Num(NumKey::Int(b))) => {
                    cmp_range_ord(cmp_int_float(*b, a).reverse(), *rop)
                }
                (MetaRef::Float(a), RangeBound::Num(NumKey::Float(b))) => {
                    cmp_range_ord(cmp_finite_f64(a, *b), *rop)
                }
                (MetaRef::Str(a), RangeBound::Str(b)) => cmp_range_ord(a.cmp(b.as_str()), *rop),
                _ => false,
            }
        }
        FieldOp::Contains(target) => {
            let Some(val) = field else {
                return false;
            };
            val.array_iter()
                .is_some_and(|mut iter| iter.any(|elem| elem.equals_value(target)))
        }
        FieldOp::ContainsAny(targets) => {
            if targets.is_empty() {
                return false;
            }
            let Some(val) = field else {
                return false;
            };
            val.array_iter().is_some_and(|mut iter| {
                iter.any(|elem| targets.iter().any(|t| elem.equals_value(t)))
            })
        }
        FieldOp::ContainsAll(targets) => {
            let Some(val) = field else {
                return false;
            };
            let Some(_) = val.array_iter() else {
                return false;
            };
            targets.iter().all(|t| {
                val.array_iter()
                    .is_some_and(|mut iter| iter.any(|elem| elem.equals_value(t)))
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_store() -> (MetaStore, RowBitset) {
        let mut store = MetaStore::new();
        // Row 0: active doc in kb-1, score 10, tags ["rust", "wasm"], nested folder "docs"
        store.push(Some(&MetaValue::object([
            ("kbId", MetaValue::Str("kb-1".into())),
            ("status", MetaValue::Str("active".into())),
            ("score", MetaValue::Int(10)),
            (
                "tags",
                MetaValue::Array(vec![
                    MetaValue::Str("rust".into()),
                    MetaValue::Str("wasm".into()),
                ]),
            ),
            (
                "meta",
                MetaValue::object([("folder", MetaValue::Str("docs".into()))]),
            ),
        ])));
        // Row 1: archived doc in kb-1, score 20.5, status null, tags ["js"]
        store.push(Some(&MetaValue::object([
            ("kbId", MetaValue::Str("kb-1".into())),
            ("status", MetaValue::Null),
            ("score", MetaValue::Float(20.5)),
            ("tags", MetaValue::Array(vec![MetaValue::Str("js".into())])),
        ])));
        // Row 2: kb-2, missing status, score 30
        store.push(Some(&MetaValue::object([
            ("kbId", MetaValue::Str("kb-2".into())),
            ("score", MetaValue::Int(30)),
        ])));
        // Row 3: no metadata at all (Missing)
        store.push(None);
        // Row 4: dead/tombstoned row matching kb-1
        store.push(Some(&MetaValue::object([(
            "kbId",
            MetaValue::Str("kb-1".into()),
        )])));

        let mut live = RowBitset::full(5);
        live.clear(4);
        (store, live)
    }

    fn run(store: &MetaStore, live: &RowBitset, q: MetaValue) -> Vec<u32> {
        let compiled = CompiledFilter::compile(&q).expect("compile");
        let (mask, count) = evaluate(&compiled, store, live);
        assert_eq!(count, mask.count_ones());
        mask.iter_ones().collect()
    }

    #[test]
    fn operators_and_missing_vs_null() {
        let (store, live) = sample_store();

        // Empty filter matches all live rows (0, 1, 2, 3), excluding dead row 4.
        assert_eq!(
            run(
                &store,
                &live,
                MetaValue::object(Vec::<(&str, MetaValue)>::new())
            ),
            vec![0, 1, 2, 3]
        );
        assert_eq!(
            run(
                &store,
                &live,
                MetaValue::object([("$and", MetaValue::Array(vec![]))])
            ),
            vec![0, 1, 2, 3]
        );
        assert_eq!(
            run(
                &store,
                &live,
                MetaValue::object([("$or", MetaValue::Array(vec![]))])
            ),
            Vec::<u32>::new()
        );

        // Shorthand eq & dot path.
        assert_eq!(
            run(
                &store,
                &live,
                MetaValue::object([("kbId", MetaValue::Str("kb-1".into()))])
            ),
            vec![0, 1]
        );
        assert_eq!(
            run(
                &store,
                &live,
                MetaValue::object([("meta.folder", MetaValue::Str("docs".into()))])
            ),
            vec![0]
        );

        // Missing vs explicit null!
        assert_eq!(
            run(
                &store,
                &live,
                MetaValue::object([(
                    "status",
                    MetaValue::object([("$exists", MetaValue::Bool(true))])
                )])
            ),
            vec![0, 1]
        );
        assert_eq!(
            run(
                &store,
                &live,
                MetaValue::object([(
                    "status",
                    MetaValue::object([("$exists", MetaValue::Bool(false))])
                )])
            ),
            vec![2, 3]
        );
        assert_eq!(
            run(
                &store,
                &live,
                MetaValue::object([("status", MetaValue::Null)])
            ),
            vec![1]
        );
        // $ne includes Missing (rows 2, 3) and explicit null (row 1).
        assert_eq!(
            run(
                &store,
                &live,
                MetaValue::object([(
                    "status",
                    MetaValue::object([("$ne", MetaValue::Str("active".into()))])
                )])
            ),
            vec![1, 2, 3]
        );

        // Numeric cross-type Int / Float ranges.
        assert_eq!(
            run(
                &store,
                &live,
                MetaValue::object([(
                    "score",
                    MetaValue::object([
                        ("$gt", MetaValue::Float(10.0)),
                        ("$lte", MetaValue::Int(30)),
                    ])
                )])
            ),
            vec![1, 2]
        );

        // Array membership ($contains, $containsAny, $containsAll, scalar $eq, full array $eq).
        assert_eq!(
            run(
                &store,
                &live,
                MetaValue::object([(
                    "tags",
                    MetaValue::object([("$contains", MetaValue::Str("wasm".into()))])
                )])
            ),
            vec![0]
        );
        assert_eq!(
            run(
                &store,
                &live,
                MetaValue::object([(
                    "tags",
                    MetaValue::object([(
                        "$containsAll",
                        MetaValue::Array(vec![
                            MetaValue::Str("wasm".into()),
                            MetaValue::Str("rust".into()),
                        ])
                    )])
                )])
            ),
            vec![0]
        );
        assert_eq!(
            run(
                &store,
                &live,
                MetaValue::object([("tags", MetaValue::Str("js".into()))])
            ),
            vec![1]
        );
        assert_eq!(
            run(
                &store,
                &live,
                MetaValue::object([(
                    "tags",
                    MetaValue::Array(vec![
                        MetaValue::Str("rust".into()),
                        MetaValue::Str("wasm".into()),
                    ])
                )])
            ),
            vec![0]
        );
        assert_eq!(
            run(
                &store,
                &live,
                MetaValue::object([(
                    "tags",
                    MetaValue::Array(vec![MetaValue::Str("rust".into())])
                )])
            ),
            Vec::<u32>::new()
        );
    }

    #[test]
    fn rejects_invalid_filters() {
        // Unknown operator.
        assert!(
            CompiledFilter::compile(&MetaValue::object([(
                "$regex",
                MetaValue::Str(".*".into())
            )]))
            .is_err()
        );
        assert!(
            CompiledFilter::compile(&MetaValue::object([(
                "a",
                MetaValue::object([("$foo", MetaValue::Int(1))])
            )]))
            .is_err()
        );
        // Mixing $ operator and plain key.
        assert!(
            CompiledFilter::compile(&MetaValue::object([(
                "a",
                MetaValue::object([("$eq", MetaValue::Int(1)), ("b", MetaValue::Int(2))])
            )]))
            .is_err()
        );
        // Non-finite float.
        assert!(
            CompiledFilter::compile(&MetaValue::object([(
                "a",
                MetaValue::object([("$gt", MetaValue::Float(f64::NAN))])
            )]))
            .is_err()
        );
        // Wrong operand type for $exists.
        assert!(
            CompiledFilter::compile(&MetaValue::object([(
                "a",
                MetaValue::object([("$exists", MetaValue::Int(1))])
            )]))
            .is_err()
        );
        // Depth > 32 rejected.
        let mut deep = MetaValue::object([("a", MetaValue::Int(1))]);
        for _ in 0..35 {
            deep = MetaValue::object([("$not", deep)]);
        }
        assert!(CompiledFilter::compile(&deep).is_err());
    }
}
