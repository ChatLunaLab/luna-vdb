//! Per-vector affine 8-bit scalar quantization (SQ8).
//!
//! Compresses each `dim`-dimensional `f32` vector into `dim` signed `i8` codes
//! plus 12 bytes of metadata `(mid, scale, norm_sq)`:
//!
//! ```text
//! v[i] ≈ mid + scale * q[i],   q[i] ∈ [-127, +127]
//! ```
//!
//! Used in two places:
//! 1. **SQ8 vector store** (`Quantization::Sq8`): drops the `f32` arena for ~4×
//!    smaller RAM & disk at ~99%+ Recall@10, scoring 4 rows at a time via
//!    [`crate::engine::simd::sq8_dot_1x4`].
//! 2. **SQ8 coarse centroids** inside IVF: accelerates `cell_scores()` by 4–6×
//!    while preserving exact `f32` centroids for distance bounds and residual
//!    encoding.

use crate::engine::simd;
use crate::engine::types::Distance;

/// Per-vector SQ8 affine metadata (12 bytes).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Sq8Meta {
    pub mid: f32,
    pub scale: f32,
    pub norm_sq: f32,
}

/// Pre-quantized query vector for fast integer dot products against an [`Sq8Store`].
#[derive(Debug, Clone)]
pub struct Sq8Query {
    pub q_i16: Vec<i16>,
    pub q_scale: f32,
    pub sum_q: f32,
    pub norm_sq_q: f32,
}

impl Sq8Query {
    /// Quantize a prepared `f32` query vector into `i16` so `sum(q_i16[i] * v_i8[i])`
    /// stays strictly within `i32` without overflow for any dimension.
    pub fn from_f32(query: &[f32]) -> Self {
        let dim = query.len();
        let max_abs = query.iter().fold(0.0f32, |acc, &x| acc.max(x.abs()));
        let sum_q: f32 = query.iter().copied().sum();
        let norm_sq_q = simd::norm_sq(query);

        if dim == 0 || max_abs == 0.0 || !max_abs.is_finite() {
            return Self {
                q_i16: vec![0i16; dim],
                q_scale: 0.0,
                sum_q,
                norm_sq_q,
            };
        }

        // Max product sum: `dim * 127 * q_max_int <= 2^31 - 1`.
        // Keeping `dim * q_max_int <= 16_000_000` guarantees `|dot| <= 2.03e9 < i32::MAX`.
        let max_int = if dim <= 4096 {
            2047.0f32
        } else {
            (16_000_000.0f32 / dim as f32).clamp(127.0, 2047.0)
        };

        let q_scale = max_abs / max_int;
        let inv = 1.0 / q_scale;
        let mut q_i16 = Vec::with_capacity(dim);
        for &v in query {
            let scaled = (v * inv).round().clamp(-max_int, max_int) as i16;
            q_i16.push(scaled);
        }

        Self {
            q_i16,
            q_scale,
            sum_q,
            norm_sq_q,
        }
    }
}

/// Flat row-major SQ8 vector arena.
#[derive(Debug, Clone, Default)]
pub struct Sq8Store {
    dim: usize,
    codes: Vec<i8>,
    meta: Vec<Sq8Meta>,
}

impl Sq8Store {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            codes: Vec::new(),
            meta: Vec::new(),
        }
    }

    pub fn with_capacity(dim: usize, rows: usize) -> Self {
        Self {
            dim,
            codes: Vec::with_capacity(dim.saturating_mul(rows)),
            meta: Vec::with_capacity(rows),
        }
    }

    /// Adopt pre-validated raw buffers (used by `LVD3` loader).
    pub fn from_raw(dim: usize, codes: Vec<i8>, meta: Vec<Sq8Meta>) -> Self {
        Self { dim, codes, meta }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.meta.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.meta.is_empty()
    }

    #[inline]
    pub fn codes_slice(&self) -> &[i8] {
        &self.codes
    }

    #[inline]
    pub fn meta_slice(&self) -> &[Sq8Meta] {
        &self.meta
    }

    #[inline]
    pub fn row_codes(&self, row: usize) -> &[i8] {
        let start = row * self.dim;
        self.codes.get(start..start + self.dim).unwrap_or(&[])
    }

    #[inline]
    pub fn row_meta(&self, row: usize) -> Sq8Meta {
        self.meta.get(row).copied().unwrap_or_default()
    }

    /// Quantize and append one `f32` vector. Returns its row index.
    pub fn push(&mut self, vector: &[f32]) -> usize {
        let row = self.meta.len();
        let dim = self.dim;
        if dim == 0 {
            self.meta.push(Sq8Meta::default());
            return row;
        }

        let copy = vector.len().min(dim);
        let slice = &vector[..copy];

        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &v in slice {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        if copy < dim {
            min_v = min_v.min(0.0);
            max_v = max_v.max(0.0);
        }

        let norm_sq = simd::norm_sq(slice);
        let start = self.codes.len();
        self.codes.resize(start + dim, 0);

        if !min_v.is_finite() || !max_v.is_finite() {
            self.meta.push(Sq8Meta {
                mid: 0.0,
                scale: 0.0,
                norm_sq,
            });
            return row;
        }

        let mid = 0.5 * (min_v + max_v);
        let half = 0.5 * (max_v - min_v);
        let scale = if half > f32::MIN_POSITIVE {
            half / 127.0
        } else {
            0.0
        };

        if scale > 0.0 {
            let inv = 1.0 / scale;
            let dst = &mut self.codes[start..start + dim];
            for (i, &v) in slice.iter().enumerate() {
                dst[i] = ((v - mid) * inv).round().clamp(-127.0, 127.0) as i8;
            }
            if copy < dim {
                let zero_code = (-mid * inv).round().clamp(-127.0, 127.0) as i8;
                for slot in &mut dst[copy..] {
                    *slot = zero_code;
                }
            }
        }

        self.meta.push(Sq8Meta {
            mid,
            scale,
            norm_sq,
        });
        row
    }

    /// Build an `Sq8Store` from a flat row-major `f32` buffer (`rows * dim`).
    pub fn from_f32_flat(data: &[f32], rows: usize, dim: usize) -> Self {
        let mut store = Self::with_capacity(dim, rows);
        for row in 0..rows {
            let start = row * dim;
            if let Some(slice) = data.get(start..start + dim) {
                store.push(slice);
            }
        }
        store
    }

    /// Reconstruct an approximate `f32` vector for `row` into `out`.
    pub fn reconstruct_into(&self, row: usize, out: &mut [f32]) {
        let codes = self.row_codes(row);
        let meta = self.row_meta(row);
        let len = out.len().min(codes.len());
        for i in 0..len {
            out[i] = meta.mid + meta.scale * (codes[i] as f32);
        }
    }

    /// Approximate dot product `dot(query, row)`.
    #[inline]
    pub fn dot_row(&self, row: usize, query: &Sq8Query) -> f32 {
        let m = self.row_meta(row);
        let raw = simd::sq8_dot(&query.q_i16, self.row_codes(row));
        m.mid * query.sum_q + (m.scale * query.q_scale) * (raw as f32)
    }

    /// Batched 1×4 approximate dot products for four rows.
    #[inline]
    pub fn dot_rows_4(
        &self,
        r0: usize,
        r1: usize,
        r2: usize,
        r3: usize,
        query: &Sq8Query,
    ) -> [f32; 4] {
        let raw = simd::sq8_dot_1x4(
            &query.q_i16,
            self.row_codes(r0),
            self.row_codes(r1),
            self.row_codes(r2),
            self.row_codes(r3),
        );
        let m0 = self.row_meta(r0);
        let m1 = self.row_meta(r1);
        let m2 = self.row_meta(r2);
        let m3 = self.row_meta(r3);
        let qs = query.q_scale;
        let sq = query.sum_q;
        [
            m0.mid * sq + (m0.scale * qs) * (raw[0] as f32),
            m1.mid * sq + (m1.scale * qs) * (raw[1] as f32),
            m2.mid * sq + (m2.scale * qs) * (raw[2] as f32),
            m3.mid * sq + (m3.scale * qs) * (raw[3] as f32),
        ]
    }

    /// Convert an estimated dot product into the engine's raw minimisable score.
    #[inline]
    fn finish_score(distance: Distance, dot: f32, row_norm_sq: f32, query_norm_sq: f32) -> f32 {
        match distance {
            Distance::Euclidean => {
                let s = (query_norm_sq + row_norm_sq - 2.0 * dot).max(0.0);
                if s.is_nan() { f32::INFINITY } else { s }
            }
            Distance::DotProduct => {
                let s = -dot;
                if s.is_nan() { f32::INFINITY } else { s }
            }
            Distance::Cosine => {
                let s = 1.0 - dot;
                if s.is_nan() { 1.0 } else { s.clamp(0.0, 2.0) }
            }
        }
    }

    /// Raw ranking score (smaller = closer) for one row.
    #[inline]
    pub fn score_row(&self, row: usize, query: &Sq8Query, distance: Distance) -> f32 {
        let dot = self.dot_row(row, query);
        let m = self.row_meta(row);
        Self::finish_score(distance, dot, m.norm_sq, query.norm_sq_q)
    }

    /// Batched 1×4 raw ranking scores (smaller = closer).
    #[inline]
    pub fn score_rows_4(
        &self,
        r0: usize,
        r1: usize,
        r2: usize,
        r3: usize,
        query: &Sq8Query,
        distance: Distance,
    ) -> [f32; 4] {
        let d4 = self.dot_rows_4(r0, r1, r2, r3, query);
        let qn = query.norm_sq_q;
        [
            Self::finish_score(distance, d4[0], self.row_meta(r0).norm_sq, qn),
            Self::finish_score(distance, d4[1], self.row_meta(r1).norm_sq, qn),
            Self::finish_score(distance, d4[2], self.row_meta(r2).norm_sq, qn),
            Self::finish_score(distance, d4[3], self.row_meta(r3).norm_sq, qn),
        ]
    }

    /// Quantize and append a residual vector `r` with an explicit metric additive
    /// term `f_add` (`||r||^2` for Euclidean, `-dot(r, c)` for Cosine/DotProduct).
    pub fn push_with_f_add(&mut self, vector: &[f32], f_add: f32) -> usize {
        let row = self.push(vector);
        if let Some(m) = self.meta.get_mut(row) {
            m.norm_sq = f_add;
        }
        row
    }

    /// Raw ranking score for a residual-encoded row (`meta.norm_sq` holds `f_add`),
    /// given cell-level `g_add` and `dot_coeff` (`-2.0` Euclidean, `-1.0` Cosine/Dot).
    #[inline]
    pub fn score_residual_row(
        &self,
        row: usize,
        query: &Sq8Query,
        g_add: f32,
        dot_coeff: f32,
        distance: Distance,
    ) -> f32 {
        let dot = self.dot_row(row, query);
        let f_add = self.row_meta(row).norm_sq;
        Self::finish_residual_score(distance, g_add + f_add + dot_coeff * dot)
    }

    /// Batched 1×4 raw ranking scores for residual-encoded rows.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn score_residual_rows_4(
        &self,
        r0: usize,
        r1: usize,
        r2: usize,
        r3: usize,
        query: &Sq8Query,
        g_add: f32,
        dot_coeff: f32,
        distance: Distance,
    ) -> [f32; 4] {
        let d4 = self.dot_rows_4(r0, r1, r2, r3, query);
        [
            Self::finish_residual_score(
                distance,
                g_add + self.row_meta(r0).norm_sq + dot_coeff * d4[0],
            ),
            Self::finish_residual_score(
                distance,
                g_add + self.row_meta(r1).norm_sq + dot_coeff * d4[1],
            ),
            Self::finish_residual_score(
                distance,
                g_add + self.row_meta(r2).norm_sq + dot_coeff * d4[2],
            ),
            Self::finish_residual_score(
                distance,
                g_add + self.row_meta(r3).norm_sq + dot_coeff * d4[3],
            ),
        ]
    }

    #[inline]
    fn finish_residual_score(distance: Distance, raw: f32) -> f32 {
        match distance {
            Distance::Euclidean => {
                if raw.is_nan() {
                    f32::INFINITY
                } else {
                    raw.max(0.0)
                }
            }
            Distance::Cosine => {
                if raw.is_nan() {
                    1.0
                } else {
                    raw.clamp(0.0, 2.0)
                }
            }
            Distance::DotProduct => {
                if raw.is_nan() {
                    f32::INFINITY
                } else {
                    raw
                }
            }
        }
    }

    /// Approximate squared L2 distance to four rows (used for fast SQ8 centroid scan).
    #[inline]
    pub fn l2_sq_rows_4(
        &self,
        r0: usize,
        r1: usize,
        r2: usize,
        r3: usize,
        query: &Sq8Query,
    ) -> [f32; 4] {
        self.score_rows_4(r0, r1, r2, r3, query, Distance::Euclidean)
    }

    /// Retain and reorder rows according to `keep` (`keep[new_row] = old_row`).
    pub fn retain_rows(&mut self, keep: &[u32]) {
        let identity = keep.len() == self.rows()
            && keep
                .iter()
                .enumerate()
                .all(|(new, &old)| old as usize == new);
        if identity {
            return;
        }

        let dim = self.dim;
        let mut codes = Vec::with_capacity(keep.len().saturating_mul(dim));
        let mut meta = Vec::with_capacity(keep.len());

        for &old_row in keep {
            let old = old_row as usize;
            let start = old * dim;
            if let Some(slice) = self.codes.get(start..start + dim) {
                codes.extend_from_slice(slice);
            } else {
                codes.resize(codes.len() + dim, 0);
            }
            meta.push(self.row_meta(old));
        }

        self.codes = codes;
        self.meta = meta;
    }

    pub fn clear(&mut self) {
        self.codes.clear();
        self.meta.clear();
    }

    pub fn memory_bytes(&self) -> usize {
        self.codes.len() + self.meta.len() * std::mem::size_of::<Sq8Meta>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo(seed: u64, dim: usize) -> Vec<f32> {
        let mut s = seed | 1;
        (0..dim)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    }

    #[test]
    fn sq8_dot_and_l2_match_f32_closely() {
        for &dim in &[16usize, 128, 384, 768] {
            let mut store = Sq8Store::new(dim);
            let vecs: Vec<Vec<f32>> = (0..16)
                .map(|i| {
                    let mut v = pseudo(0x100 + i as u64, dim);
                    // Add an offset to test affine mid handling.
                    for x in &mut v {
                        *x += 0.35;
                    }
                    v
                })
                .collect();
            for v in &vecs {
                store.push(v);
            }

            let query = pseudo(0x9999, dim);
            let sq = Sq8Query::from_f32(&query);

            for (row, v) in vecs.iter().enumerate() {
                let exact_dot = simd::dot(&query, v);
                let est_dot = store.dot_row(row, &sq);
                let tol = 0.03 * (simd::norm_sq(&query).sqrt() * simd::norm_sq(v).sqrt()).max(1.0);
                assert!(
                    (exact_dot - est_dot).abs() <= tol,
                    "dim={dim} row={row}: exact={exact_dot} est={est_dot}"
                );

                let exact_l2 = simd::l2_sq(&query, v);
                let est_l2 = store.score_row(row, &sq, Distance::Euclidean);
                let l2_tol = 0.05 * exact_l2.max(1.0);
                assert!(
                    (exact_l2 - est_l2).abs() <= l2_tol,
                    "dim={dim} row={row}: exact_l2={exact_l2} est_l2={est_l2}"
                );
            }

            // 1x4 matches single-row exactly.
            let d4 = store.score_rows_4(0, 1, 2, 3, &sq, Distance::Euclidean);
            for lane in 0..4 {
                assert_eq!(d4[lane], store.score_row(lane, &sq, Distance::Euclidean));
            }
        }
    }

    #[test]
    fn sq8_handles_zero_and_constant_vectors() {
        let mut store = Sq8Store::new(8);
        store.push(&[0.0; 8]);
        store.push(&[2.5; 8]);
        let sq = Sq8Query::from_f32(&[1.0; 8]);
        assert!((store.dot_row(0, &sq) - 0.0).abs() < 1e-6);
        assert!((store.dot_row(1, &sq) - 20.0).abs() < 1e-4);
    }
}
