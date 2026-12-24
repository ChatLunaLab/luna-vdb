//! 4-bit Extended RaBitQ quantization with 1+3 bit Dual-Plane FastScan.
//!
//! # Layout (zero redundancy — exactly 4 bits/dim + 12 bytes/vector)
//!
//! Each residual vector `r = x - c` (or raw `x` in flat mode where `c = 0`) is
//! rotated via [`crate::engine::rotate::Rotator`] to `y = Q * r`, then
//! quantized to 4-bit symmetric odd-grid codes `c_i ∈ 0..16`:
//!
//! ```text
//! z_i = 2 * c_i - 15 ∈ {-15, -13, ..., -1, +1, ..., +13, +15}
//! ```
//!
//! Because `z_i > 0` iff `c_i >= 8` iff `(c_i >> 3) == 1`, the MSB bit
//! `b_i = c_i >> 3` is the exact 1-bit RaBitQ sign (`s_i = 2 * b_i - 1 = sign(y_i)`),
//! and the remaining 3 bits `lo_i = c_i & 0x7` refine the magnitude:
//!
//! * **Plane 0 (1-bit MSB)**: stored in 32-vector transposed FastScan blocks.
//!   Each 4-dim group occupies 16 bytes (byte `j` holds vector `j`'s 4-bit
//!   nibble in the low nibble and vector `j+16`'s in the high nibble), enabling
//!   32-wide SIMD LUT lookups (`i8x16_swizzle` / `_mm256_shuffle_epi8` /
//!   `vqtbl1q_u8`).
//! * **Plane 1–3 (3-bit low bits)**: tightly packed 8 dimensions into 3 bytes
//!   (`ceil(dim / 8) * 3` bytes/vector) for fast random-access Stage B
//!   refinement of the top `M` Stage A survivors.
//! * **Metadata (12 bytes/vector)**: `(f_add, scale_1bit, scale_4bit)` giving
//!   mathematically unbiased, minimum-variance inner-product, L2, and Cosine
//!   estimators for both Stage A (1-bit) and Stage B (4-bit).

use crate::engine::rotate::Rotator;
use crate::engine::simd;
use crate::engine::types::Distance;

/// Number of vectors packed per FastScan block.
pub const FASTSCAN_BLOCK: usize = 32;

/// Number of 4-dim groups accumulated in `u16` lanes before widening to `u32`.
/// `128 * 255 = 32_640 <= i16::MAX`, guaranteeing zero overflow for arbitrary
/// dimensions.
#[allow(dead_code)]
const U16_FLUSH_GROUPS: usize = 128;

/// Per-vector RaBitQ metadata (12 bytes).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RaBitQMeta {
    /// Metric-specific additive constant:
    /// - `Euclidean`: `||r||^2`
    /// - `Cosine` / `DotProduct`: `-dot(r, c)`
    pub f_add: f32,
    /// Unbiased 1-bit RaBitQ scale (Gao & Long SIGMOD 2024): `||y||^2 / dot(y, s)`.
    pub scale_1bit: f32,
    /// Unbiased 4-bit Extended RaBitQ scale: `||y||^2 / dot(y, z)`.
    pub scale_4bit: f32,
}

/// Precomputed query state for one rotated query residual `q_rot = Q * (q - c)`.
#[derive(Debug, Clone)]
pub struct RaBitQQuery {
    /// `groups * 16` quantized `u8` LUT entries for Stage A 1-bit FastScan.
    pub luts: Vec<u8>,
    /// Multiplier converting FastScan `u32` sum to `2 * dot(b, q_rot)` offset.
    pub two_lut_scale: f32,
    /// `sum_i |q_rot[i]|` (`dot(s, q_rot) = two_lut_scale * acc - l1_norm`).
    pub l1_norm: f32,
    /// Quantized `i16` rotated query for Stage B 4-bit dot products.
    pub q_i16: Vec<i16>,
    /// Scale mapping `q_i16` back to `q_rot`.
    pub q_scale: f32,
    /// Cell-level additive metric term:
    /// - `Euclidean`: `||q - c||^2`
    /// - `Cosine`: `1.0 - dot(c, q)`
    /// - `DotProduct`: `-dot(c, q)`
    pub g_add: f32,
    /// Multiplier on estimated `dot(y, q_rot)`: `-2.0` for Euclidean, `-1.0` otherwise.
    pub dot_coeff: f32,
}

impl RaBitQQuery {
    /// Prepare Stage A LUTs and Stage B `i16` query from a rotated residual `q_rot`.
    pub fn from_rotated_residual(q_rot: &[f32], g_add: f32, distance: Distance) -> Self {
        let dim = q_rot.len();
        let groups = dim.div_ceil(4);
        let dot_coeff = match distance {
            Distance::Euclidean => -2.0f32,
            Distance::Cosine | Distance::DotProduct => -1.0f32,
        };

        // 1. Build Stage A 4-dim LUTs (`u8` quantized per global max group span).
        let mut luts = vec![0u8; groups * 16];
        let mut l1_norm = 0.0f32;
        let mut max_span = 0.0f32;

        for g in 0..groups {
            let base = g * 4;
            let q0 = q_rot.get(base).copied().unwrap_or(0.0);
            let q1 = q_rot.get(base + 1).copied().unwrap_or(0.0);
            let q2 = q_rot.get(base + 2).copied().unwrap_or(0.0);
            let q3 = q_rot.get(base + 3).copied().unwrap_or(0.0);
            let span = q0.abs() + q1.abs() + q2.abs() + q3.abs();
            l1_norm += span;
            if span > max_span {
                max_span = span;
            }
        }

        let two_lut_scale = if max_span > f32::MIN_POSITIVE && max_span.is_finite() {
            let lut_scale = max_span / 255.0;
            let inv_lut_scale = 1.0 / lut_scale;
            for g in 0..groups {
                let base = g * 4;
                let q0 = q_rot.get(base).copied().unwrap_or(0.0);
                let q1 = q_rot.get(base + 1).copied().unwrap_or(0.0);
                let q2 = q_rot.get(base + 2).copied().unwrap_or(0.0);
                let q3 = q_rot.get(base + 3).copied().unwrap_or(0.0);

                let min_g = q0.min(0.0) + q1.min(0.0) + q2.min(0.0) + q3.min(0.0);
                let b0 = -min_g * inv_lut_scale + 0.5;
                let a0 = q0 * inv_lut_scale;
                let a1 = q1 * inv_lut_scale;
                let a2 = q2 * inv_lut_scale;
                let a3 = q3 * inv_lut_scale;

                let s0 = b0;
                let s1 = s0 + a0;
                let s2 = s0 + a1;
                let s3 = s1 + a1;
                let s4 = s0 + a2;
                let s5 = s1 + a2;
                let s6 = s2 + a2;
                let s7 = s3 + a2;

                let dst = &mut luts[g * 16..g * 16 + 16];
                dst[0] = s0.clamp(0.0, 255.0) as u8;
                dst[1] = s1.clamp(0.0, 255.0) as u8;
                dst[2] = s2.clamp(0.0, 255.0) as u8;
                dst[3] = s3.clamp(0.0, 255.0) as u8;
                dst[4] = s4.clamp(0.0, 255.0) as u8;
                dst[5] = s5.clamp(0.0, 255.0) as u8;
                dst[6] = s6.clamp(0.0, 255.0) as u8;
                dst[7] = s7.clamp(0.0, 255.0) as u8;
                dst[8] = (s0 + a3).clamp(0.0, 255.0) as u8;
                dst[9] = (s1 + a3).clamp(0.0, 255.0) as u8;
                dst[10] = (s2 + a3).clamp(0.0, 255.0) as u8;
                dst[11] = (s3 + a3).clamp(0.0, 255.0) as u8;
                dst[12] = (s4 + a3).clamp(0.0, 255.0) as u8;
                dst[13] = (s5 + a3).clamp(0.0, 255.0) as u8;
                dst[14] = (s6 + a3).clamp(0.0, 255.0) as u8;
                dst[15] = (s7 + a3).clamp(0.0, 255.0) as u8;
            }
            2.0 * lut_scale
        } else {
            0.0
        };

        // 2. Build Stage B `i16` quantized query (`max_abs * 15 * dim <= i32::MAX`).
        let max_abs = q_rot.iter().fold(0.0f32, |acc, &x| acc.max(x.abs()));
        let mut q_i16 = vec![0i16; dim];
        let q_scale = if dim > 0 && max_abs > f32::MIN_POSITIVE && max_abs.is_finite() {
            // `z_i ∈ [-15, +15]`, so `dim * 15 * max_int <= 2^31 - 1`.
            // With `max_int <= 4095`, `dim <= 34_000` never overflows `i32`.
            let max_int = if dim <= 32_768 {
                4095.0f32
            } else {
                (130_000_000.0f32 / dim as f32).clamp(127.0, 4095.0)
            };
            let scale = max_abs / max_int;
            let inv = 1.0 / scale;
            for (dst, &v) in q_i16.iter_mut().zip(q_rot.iter()) {
                *dst = (v * inv).round().clamp(-max_int, max_int) as i16;
            }
            scale
        } else {
            0.0
        };

        Self {
            luts,
            two_lut_scale,
            l1_norm,
            q_i16,
            q_scale,
            g_add,
            dot_coeff,
        }
    }

    /// Build a Stage-B-only query (skips Stage A LUT generation when the probed
    /// candidate count is small enough to score directly with 4-bit).
    pub fn build_stage_b_from_rotated(
        q_rot: &[f32],
        rot_centroid: &[f32],
        distance: Distance,
        scratch: &mut Vec<f32>,
    ) -> Self {
        let dim = q_rot.len();
        scratch.clear();
        scratch.reserve(dim);

        let g_add = if rot_centroid.is_empty() {
            scratch.extend_from_slice(q_rot);
            match distance {
                Distance::Euclidean => simd::norm_sq(q_rot),
                Distance::Cosine => 1.0,
                Distance::DotProduct => 0.0,
            }
        } else {
            for (&q, &c) in q_rot.iter().zip(rot_centroid.iter()) {
                scratch.push(q - c);
            }
            match distance {
                Distance::Euclidean => simd::norm_sq(scratch),
                Distance::Cosine => 1.0 - simd::dot(rot_centroid, q_rot),
                Distance::DotProduct => -simd::dot(rot_centroid, q_rot),
            }
        };

        let dot_coeff = match distance {
            Distance::Euclidean => -2.0f32,
            Distance::Cosine | Distance::DotProduct => -1.0f32,
        };
        let max_abs = scratch.iter().fold(0.0f32, |acc, &x| acc.max(x.abs()));
        let mut q_i16 = vec![0i16; dim];
        let q_scale = if dim > 0 && max_abs > f32::MIN_POSITIVE && max_abs.is_finite() {
            let max_int = if dim <= 32_768 {
                4095.0f32
            } else {
                (130_000_000.0f32 / dim as f32).clamp(127.0, 4095.0)
            };
            let scale = max_abs / max_int;
            let inv = 1.0 / scale;
            for (dst, &v) in q_i16.iter_mut().zip(scratch.iter()) {
                *dst = (v * inv).round().clamp(-max_int, max_int) as i16;
            }
            scale
        } else {
            0.0
        };

        Self {
            luts: Vec::new(),
            two_lut_scale: 0.0,
            l1_norm: 0.0,
            q_i16,
            q_scale,
            g_add,
            dot_coeff,
        }
    }

    /// Build a query from a **pre-rotated** query `q_rot = Q * q` and
    /// **pre-rotated** cell centroid `rot_centroid = Q * c` (empty slice for
    /// flat mode where `c = 0`), avoiding per-cell FWHT rotations.
    pub fn build_from_rotated(
        q_rot: &[f32],
        rot_centroid: &[f32],
        distance: Distance,
        scratch: &mut Vec<f32>,
    ) -> Self {
        let dim = q_rot.len();
        scratch.clear();
        scratch.reserve(dim);

        // Because `Q` is strictly orthogonal:
        //   `||q - c||^2 == ||Qq - Qc||^2` and `dot(c, q) == dot(Qc, Qq)`.
        let g_add = if rot_centroid.is_empty() {
            scratch.extend_from_slice(q_rot);
            match distance {
                Distance::Euclidean => simd::norm_sq(q_rot),
                Distance::Cosine => 1.0,
                Distance::DotProduct => 0.0,
            }
        } else {
            for (&q, &c) in q_rot.iter().zip(rot_centroid.iter()) {
                scratch.push(q - c);
            }
            match distance {
                Distance::Euclidean => simd::norm_sq(scratch),
                Distance::Cosine => 1.0 - simd::dot(rot_centroid, q_rot),
                Distance::DotProduct => -simd::dot(rot_centroid, q_rot),
            }
        };

        Self::from_rotated_residual(scratch, g_add, distance)
    }

    /// Build a query directly from `query`, optional cell `centroid` (empty slice
    /// means `c = 0` for flat mode), `rotator`, and `distance`.
    pub fn build(
        query: &[f32],
        centroid: &[f32],
        rotator: &Rotator,
        distance: Distance,
        scratch: &mut Vec<f32>,
    ) -> Self {
        let dim = query.len();
        scratch.clear();
        scratch.reserve(dim);

        let g_add = if centroid.is_empty() {
            scratch.extend_from_slice(query);
            match distance {
                Distance::Euclidean => simd::norm_sq(query),
                Distance::Cosine => 1.0,
                Distance::DotProduct => 0.0,
            }
        } else {
            for (&q, &c) in query.iter().zip(centroid.iter()) {
                scratch.push(q - c);
            }
            match distance {
                Distance::Euclidean => simd::norm_sq(scratch),
                Distance::Cosine => 1.0 - simd::dot(centroid, query),
                Distance::DotProduct => -simd::dot(centroid, query),
            }
        };

        rotator.rotate_in_place(scratch);
        Self::from_rotated_residual(scratch, g_add, distance)
    }
}

/// Encoded dual-plane 4-bit RaBitQ storage for a single cell (or the entire
/// corpus in flat mode).
///
/// Row IDs are stored in compact CSR form: the first `contig_len` vectors own
/// rows `base_row .. base_row + contig_len`, and only post-train incremental
/// additions are appended to `extra_rows`.
#[derive(Debug, Clone, Default)]
pub struct RaBitQBlockList {
    dim: usize,
    groups: usize,
    low3_bytes_per_vec: usize,
    len: usize,
    pub base_row: u32,
    pub contig_len: u32,
    pub extra_rows: Vec<u32>,
    /// Plane 0: `ceil(len / 32) * groups * 16` bytes (transposed 32-vec FastScan blocks).
    plane0: Vec<u8>,
    /// Plane 1–3: `len * low3_bytes_per_vec` bytes (3 bits/dim packed 8 dims → 3 bytes).
    plane13: Vec<u8>,
    /// 12 bytes/vector metadata.
    meta: Vec<RaBitQMeta>,
}

impl RaBitQBlockList {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            groups: dim.div_ceil(4),
            low3_bytes_per_vec: dim.div_ceil(8) * 3,
            len: 0,
            base_row: 0,
            contig_len: 0,
            extra_rows: Vec::new(),
            plane0: Vec::new(),
            plane13: Vec::new(),
            meta: Vec::new(),
        }
    }

    pub fn with_capacity(dim: usize, capacity: usize, base_row: u32) -> Self {
        let groups = dim.div_ceil(4);
        let low3_bytes_per_vec = dim.div_ceil(8) * 3;
        let blocks = capacity.div_ceil(FASTSCAN_BLOCK);
        Self {
            dim,
            groups,
            low3_bytes_per_vec,
            len: 0,
            base_row,
            contig_len: 0,
            extra_rows: Vec::new(),
            plane0: Vec::with_capacity(blocks.saturating_mul(groups).saturating_mul(16)),
            plane13: Vec::with_capacity(capacity.saturating_mul(low3_bytes_per_vec)),
            meta: Vec::with_capacity(capacity),
        }
    }

    /// Construct directly from validated raw sections (used by `LVD3` loader).
    pub fn from_raw(
        dim: usize,
        len: usize,
        base_row: u32,
        plane0: Vec<u8>,
        plane13: Vec<u8>,
        meta: Vec<RaBitQMeta>,
    ) -> Self {
        Self {
            dim,
            groups: dim.div_ceil(4),
            low3_bytes_per_vec: dim.div_ceil(8) * 3,
            len,
            base_row,
            contig_len: len as u32,
            extra_rows: Vec::new(),
            plane0,
            plane13,
            meta,
        }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn groups(&self) -> usize {
        self.groups
    }

    #[inline]
    pub fn low3_bytes_per_vec(&self) -> usize {
        self.low3_bytes_per_vec
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn plane0_slice(&self) -> &[u8] {
        &self.plane0
    }

    #[inline]
    pub fn plane13_slice(&self) -> &[u8] {
        &self.plane13
    }

    #[inline]
    pub fn meta_slice(&self) -> &[RaBitQMeta] {
        &self.meta
    }

    #[inline]
    pub fn row_at(&self, local_idx: usize) -> u32 {
        let contig = self.contig_len as usize;
        if local_idx < contig {
            self.base_row + local_idx as u32
        } else {
            self.extra_rows
                .get(local_idx - contig)
                .copied()
                .unwrap_or(0)
        }
    }

    /// Encode and append a vector `x` (relative to `centroid`, or raw if
    /// `centroid` is empty) at global row index `row`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_vector(
        &mut self,
        row: u32,
        vector: &[f32],
        centroid: &[f32],
        rotator: &Rotator,
        distance: Distance,
        scratch_rot: &mut Vec<f32>,
        scratch_codes: &mut Vec<u8>,
    ) {
        let dim = self.dim;
        scratch_rot.clear();
        scratch_rot.reserve(dim);

        let f_add = if centroid.is_empty() {
            let copy = vector.len().min(dim);
            scratch_rot.extend_from_slice(&vector[..copy]);
            scratch_rot.resize(dim, 0.0);
            match distance {
                Distance::Euclidean => simd::norm_sq(scratch_rot),
                Distance::Cosine | Distance::DotProduct => 0.0,
            }
        } else {
            let mut dot_rc = 0.0f32;
            for i in 0..dim {
                let v = vector.get(i).copied().unwrap_or(0.0);
                let c = centroid.get(i).copied().unwrap_or(0.0);
                let r = v - c;
                scratch_rot.push(r);
                dot_rc += r * c;
            }
            match distance {
                Distance::Euclidean => simd::norm_sq(scratch_rot),
                Distance::Cosine | Distance::DotProduct => -dot_rc,
            }
        };

        rotator.rotate_in_place(scratch_rot);
        let meta = encode_rotated_residual(scratch_rot, f_add, scratch_codes);
        self.push_encoded_codes(row, scratch_codes, meta);
    }

    /// Append pre-encoded 4-bit codes (`0..16` per dim) and metadata at `row`.
    pub fn push_encoded_codes(&mut self, row: u32, codes: &[u8], meta: RaBitQMeta) {
        let local_idx = self.len;
        let groups = self.groups;
        let block_idx = local_idx / FASTSCAN_BLOCK;
        let lane = local_idx % FASTSCAN_BLOCK;

        // Track row ID in CSR contiguous form when sequential, else extra_rows.
        if self.extra_rows.is_empty() {
            if self.len == 0 {
                self.base_row = row;
                self.contig_len = 1;
            } else if row == self.base_row + self.contig_len {
                self.contig_len += 1;
            } else {
                self.extra_rows.push(row);
            }
        } else {
            self.extra_rows.push(row);
        }

        // Grow Plane 0 by one 32-vector block when starting a new block.
        let block_bytes = groups * 16;
        let required_plane0 = (block_idx + 1) * block_bytes;
        if self.plane0.len() < required_plane0 {
            self.plane0.resize(required_plane0, 0);
        }

        let block_base = block_idx * block_bytes;
        let byte_in_group = lane & 15;
        let shift = (lane >> 4) << 2; // 0 for lanes 0..15, 4 for lanes 16..31

        for g in 0..groups {
            let d0 = g * 4;
            let b0 = (codes.get(d0).copied().unwrap_or(0) >> 3) & 1;
            let b1 = (codes.get(d0 + 1).copied().unwrap_or(0) >> 3) & 1;
            let b2 = (codes.get(d0 + 2).copied().unwrap_or(0) >> 3) & 1;
            let b3 = (codes.get(d0 + 3).copied().unwrap_or(0) >> 3) & 1;
            let nibble = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3);
            let pos = block_base + g * 16 + byte_in_group;
            self.plane0[pos] |= nibble << shift;
        }

        // Append Plane 1–3 (8 dims -> 3 bytes).
        let low3_start = self.plane13.len();
        self.plane13.resize(low3_start + self.low3_bytes_per_vec, 0);
        let dst = &mut self.plane13[low3_start..low3_start + self.low3_bytes_per_vec];
        let mut out_pos = 0usize;
        let mut d = 0usize;
        while d < self.dim {
            let mut w = 0u32;
            for j in 0..8 {
                let lo3 = (codes.get(d + j).copied().unwrap_or(0) & 0x07) as u32;
                w |= lo3 << (j * 3);
            }
            dst[out_pos] = w as u8;
            dst[out_pos + 1] = (w >> 8) as u8;
            dst[out_pos + 2] = (w >> 16) as u8;
            out_pos += 3;
            d += 8;
        }

        self.meta.push(meta);
        self.len += 1;
    }

    /// Stage A: run 32-wide SIMD FastScan across every block in this list,
    /// invoking `emit(score_1bit, local_idx, row_u32)` for each live entry.
    pub fn fastscan_scores<F>(&self, query: &RaBitQQuery, distance: Distance, mut emit: F)
    where
        F: FnMut(f32, u32, u32),
    {
        if self.len == 0 {
            return;
        }
        let groups = self.groups;
        let block_bytes = groups * 16;
        let num_blocks = self.len.div_ceil(FASTSCAN_BLOCK);
        let g_add = query.g_add;
        let dot_coeff = query.dot_coeff;
        let two_lut_scale = query.two_lut_scale;
        let l1_norm = query.l1_norm;

        for b in 0..num_blocks {
            let start_local = b * FASTSCAN_BLOCK;
            let count = (self.len - start_local).min(FASTSCAN_BLOCK);
            let block_slice = &self.plane0[b * block_bytes..(b + 1) * block_bytes];
            let accs = fastscan_block_32(block_slice, &query.luts, groups);

            for lane in 0..count {
                let local = start_local + lane;
                let meta = self.meta[local];
                let dot_s = two_lut_scale * (accs[lane] as f32) - l1_norm;
                let est_dot = meta.scale_1bit * dot_s;
                let score = finish_score(distance, g_add + meta.f_add + dot_coeff * est_dot);
                emit(score, local as u32, self.row_at(local));
            }
        }
    }

    /// Stage B: compute the full 4-bit RaBitQ score for a single `local_idx`
    /// using Plane 0 MSB + Plane 1–3 low bits and `simd::sq8_dot`.
    #[inline]
    pub fn score_4bit(&self, local_idx: usize, query: &RaBitQQuery, distance: Distance) -> f32 {
        let Some(&meta) = self.meta.get(local_idx) else {
            return f32::INFINITY;
        };
        if meta.scale_4bit == 0.0 || query.q_scale == 0.0 {
            return finish_score(distance, query.g_add + meta.f_add);
        }

        let dot_i32 = self.dot_4bit_i32(local_idx, &query.q_i16);
        let est_dot = (meta.scale_4bit * query.q_scale) * (dot_i32 as f32);
        finish_score(
            distance,
            query.g_add + meta.f_add + query.dot_coeff * est_dot,
        )
    }

    /// Exact integer dot product `sum_i z_i * q_i16[i]` where `z_i = 2 * c_i - 15 ∈ [-15, +15]`.
    fn dot_4bit_i32(&self, local_idx: usize, q_i16: &[i16]) -> i32 {
        let dim = self.dim.min(q_i16.len());
        if dim == 0 {
            return 0;
        }
        let groups = self.groups;
        let block_idx = local_idx / FASTSCAN_BLOCK;
        let lane = local_idx % FASTSCAN_BLOCK;
        let block_base = block_idx * groups * 16;
        let byte_in_group = lane & 15;
        let shift = (lane >> 4) << 2;

        let low3_base = local_idx * self.low3_bytes_per_vec;
        let low3 = &self.plane13[low3_base..low3_base + self.low3_bytes_per_vec];
        let plane0 = &self.plane0[block_base..block_base + groups * 16];

        let mut total = 0i32;
        let mut z_buf = [0i8; 64];
        let mut d = 0usize;
        let mut low_pos = 0usize;
        let mut g = 0usize;

        // Unrolled full 64-dim blocks (zero inner branch or bounds checks).
        while d + 64 <= dim {
            for blk in 0..8 {
                let m0 = (plane0[g * 16 + byte_in_group] >> shift) & 0x0F;
                let m1 = (plane0[(g + 1) * 16 + byte_in_group] >> shift) & 0x0F;
                let w = (low3[low_pos] as u32)
                    | ((low3[low_pos + 1] as u32) << 8)
                    | ((low3[low_pos + 2] as u32) << 16);

                let o = blk * 8;
                z_buf[o] = ((((m0 & 1) << 3) | (w & 7) as u8) as i8) * 2 - 15;
                z_buf[o + 1] = (((((m0 >> 1) & 1) << 3) | ((w >> 3) & 7) as u8) as i8) * 2 - 15;
                z_buf[o + 2] = (((((m0 >> 2) & 1) << 3) | ((w >> 6) & 7) as u8) as i8) * 2 - 15;
                z_buf[o + 3] = (((((m0 >> 3) & 1) << 3) | ((w >> 9) & 7) as u8) as i8) * 2 - 15;
                z_buf[o + 4] = ((((m1 & 1) << 3) | ((w >> 12) & 7) as u8) as i8) * 2 - 15;
                z_buf[o + 5] = (((((m1 >> 1) & 1) << 3) | ((w >> 15) & 7) as u8) as i8) * 2 - 15;
                z_buf[o + 6] = (((((m1 >> 2) & 1) << 3) | ((w >> 18) & 7) as u8) as i8) * 2 - 15;
                z_buf[o + 7] = (((((m1 >> 3) & 1) << 3) | ((w >> 21) & 7) as u8) as i8) * 2 - 15;

                low_pos += 3;
                g += 2;
            }
            total = total.wrapping_add(simd::sq8_dot(&q_i16[d..d + 64], &z_buf));
            d += 64;
        }

        // Tail (< 64 dims).
        let tail = dim - d;
        if tail > 0 {
            let mut offset = 0usize;
            while offset < tail {
                let m0 = (plane0[g * 16 + byte_in_group] >> shift) & 0x0F;
                let m1 = if g + 1 < groups {
                    (plane0[(g + 1) * 16 + byte_in_group] >> shift) & 0x0F
                } else {
                    0
                };
                let b0 = low3.get(low_pos).copied().unwrap_or(0) as u32;
                let b1 = low3.get(low_pos + 1).copied().unwrap_or(0) as u32;
                let b2 = low3.get(low_pos + 2).copied().unwrap_or(0) as u32;
                let w = b0 | (b1 << 8) | (b2 << 16);

                let rem = (tail - offset).min(8);
                for j in 0..rem {
                    let msb = if j < 4 {
                        (m0 >> j) & 1
                    } else {
                        (m1 >> (j - 4)) & 1
                    };
                    let lo3 = ((w >> (j * 3)) & 0x07) as u8;
                    let code = (msb << 3) | lo3;
                    z_buf[offset + j] = (code as i8) * 2 - 15;
                }

                offset += 8;
                low_pos += 3;
                g += 2;
            }
            total = total.wrapping_add(simd::sq8_dot(&q_i16[d..dim], &z_buf[..tail]));
        }

        total
    }

    /// Unpack a vector's 4-bit codes (`0..16`) into `out` (length `self.dim`).
    pub fn unpack_codes(&self, local_idx: usize, out: &mut Vec<u8>) {
        out.clear();
        out.resize(self.dim, 0);
        if local_idx >= self.len || self.dim == 0 {
            return;
        }
        let groups = self.groups;
        let block_idx = local_idx / FASTSCAN_BLOCK;
        let lane = local_idx % FASTSCAN_BLOCK;
        let block_base = block_idx * groups * 16;
        let byte_in_group = lane & 15;
        let shift = (lane >> 4) << 2;

        let low3_base = local_idx * self.low3_bytes_per_vec;
        let low3 = &self.plane13[low3_base..low3_base + self.low3_bytes_per_vec];

        let mut d = 0usize;
        let mut low_pos = 0usize;
        let mut g = 0usize;
        while d < self.dim {
            let m0 = (self.plane0[block_base + g * 16 + byte_in_group] >> shift) & 0x0F;
            let m1 = if g + 1 < groups {
                (self.plane0[block_base + (g + 1) * 16 + byte_in_group] >> shift) & 0x0F
            } else {
                0
            };
            let b0 = low3.get(low_pos).copied().unwrap_or(0) as u32;
            let b1 = low3.get(low_pos + 1).copied().unwrap_or(0) as u32;
            let b2 = low3.get(low_pos + 2).copied().unwrap_or(0) as u32;
            let w = b0 | (b1 << 8) | (b2 << 16);

            let rem = (self.dim - d).min(8);
            for j in 0..rem {
                let msb = if j < 4 {
                    (m0 >> j) & 1
                } else {
                    (m1 >> (j - 4)) & 1
                };
                let lo3 = ((w >> (j * 3)) & 0x07) as u8;
                out[d + j] = (msb << 3) | lo3;
            }
            d += 8;
            low_pos += 3;
            g += 2;
        }
    }

    /// Reconstruct an approximate `f32` vector `x_hat ≈ c + Q^T (scale_4bit * z)`
    /// into `out` (used when retraining a quantized index after corpus growth).
    pub fn reconstruct_vector_into(
        &self,
        local_idx: usize,
        centroid: &[f32],
        rotator: &Rotator,
        out: &mut [f32],
        scratch_codes: &mut Vec<u8>,
    ) {
        let dim = self.dim.min(out.len());
        let Some(&meta) = self.meta.get(local_idx) else {
            out[..dim].fill(0.0);
            return;
        };
        self.unpack_codes(local_idx, scratch_codes);
        let scale = meta.scale_4bit;
        for i in 0..dim {
            let z = (scratch_codes[i] as f32) * 2.0 - 15.0;
            out[i] = scale * z;
        }
        rotator.inverse_rotate_in_place(&mut out[..dim]);
        if !centroid.is_empty() {
            for i in 0..dim.min(centroid.len()) {
                out[i] += centroid[i];
            }
        }
    }

    /// Rebuild this block list keeping only entries where `remap(old_row)` returns
    /// `Some(new_row)`, packing all survivors densely into contiguous FastScan blocks.
    pub fn compact_with<F>(&self, mut remap: F) -> Self
    where
        F: FnMut(u32) -> Option<u32>,
    {
        let mut out = Self::with_capacity(self.dim, self.len, 0);
        let mut scratch = Vec::with_capacity(self.dim);
        for local in 0..self.len {
            let old_row = self.row_at(local);
            if let Some(new_row) = remap(old_row) {
                self.unpack_codes(local, &mut scratch);
                out.push_encoded_codes(new_row, &scratch, self.meta[local]);
            }
        }
        out
    }

    pub fn memory_bytes(&self) -> usize {
        self.plane0.len()
            + self.plane13.len()
            + self.meta.len() * std::mem::size_of::<RaBitQMeta>()
            + self.extra_rows.len() * std::mem::size_of::<u32>()
    }
}

/// Optimal per-vector 4-bit symmetric odd-grid quantization for rotated residual `y`.
///
/// Writes `dim` codes (`0..16`) into `out_codes` and returns [`RaBitQMeta`].
pub fn encode_rotated_residual(y: &[f32], f_add: f32, out_codes: &mut Vec<u8>) -> RaBitQMeta {
    let dim = y.len();
    out_codes.clear();
    out_codes.resize(dim, 0);

    let norm_sq = simd::norm_sq(y);
    if dim == 0 || norm_sq <= f32::MIN_POSITIVE || !norm_sq.is_finite() {
        return RaBitQMeta {
            f_add,
            scale_1bit: 0.0,
            scale_4bit: 0.0,
        };
    }

    let norm = norm_sq.sqrt();
    let inv_norm = 1.0 / norm;

    // 1-bit unbiased RaBitQ scale: `s_i = sign(y_i)` => `dot(y, s) = sum |y_i|`,
    // so `||y||^2 / dot(y, s) = norm_sq / l1`.
    let mut l1 = 0.0f32;
    let mut max_abs_y = 0.0f32;
    for &v in y {
        let a = v.abs();
        l1 += a;
        if a > max_abs_y {
            max_abs_y = a;
        }
    }
    let scale_1bit = if l1 > f32::MIN_POSITIVE {
        norm_sq / l1
    } else {
        0.0
    };

    // Search a compact grid of positive scale parameters `t` maximizing
    // `cos^2(y, z(t)) = dot(y, z)^2 / ||z||^2`.
    let sqrt_d = (dim as f32).sqrt();
    let max_u = max_abs_y * inv_norm;
    let t_peak_lo = if max_u > f32::MIN_POSITIVE {
        (14.5 / max_u).clamp(1.0, 1e6)
    } else {
        5.8 * sqrt_d
    };
    let t_peak_hi = if max_u > f32::MIN_POSITIVE {
        (16.0 / max_u).clamp(1.0, 1e6)
    } else {
        6.4 * sqrt_d
    };

    let candidates = [
        4.2 * sqrt_d,
        4.9 * sqrt_d,
        5.5 * sqrt_d,
        6.0 * sqrt_d,
        6.6 * sqrt_d,
        7.4 * sqrt_d,
        t_peak_lo,
        t_peak_hi,
    ];

    let eval_t = |t: f32| -> f32 {
        let half_t = 0.5 * t * inv_norm;
        let mut dot_yz = 0.0f32;
        let mut norm_z_sq = 0.0f32;
        for &v in y {
            let c = (v * half_t + 8.0).floor().clamp(0.0, 15.0);
            let z = 2.0 * c - 15.0;
            dot_yz += v * z;
            norm_z_sq += z * z;
        }
        if norm_z_sq > 0.0 {
            (dot_yz * dot_yz) / norm_z_sq
        } else {
            -1.0
        }
    };

    let mut best_t = candidates[3];
    let mut best_obj = -1.0f32;
    for &t in &candidates {
        let obj = eval_t(t);
        if obj > best_obj {
            best_obj = obj;
            best_t = t;
        }
    }
    // Fine local refinement around `best_t`.
    for factor in [0.93f32, 0.97, 1.03, 1.07] {
        let t = best_t * factor;
        let obj = eval_t(t);
        if obj > best_obj {
            best_obj = obj;
            best_t = t;
        }
    }

    let half_t = 0.5 * best_t * inv_norm;
    let mut dot_yz = 0.0f32;
    for (dst, &v) in out_codes.iter_mut().zip(y.iter()) {
        let c = (v * half_t + 8.0).floor().clamp(0.0, 15.0) as u8;
        *dst = c;
        let z = (c as f32) * 2.0 - 15.0;
        dot_yz += v * z;
    }

    // Exact unbiased Extended RaBitQ scale: `||y||^2 / dot(y, z)`.
    let scale_4bit = if dot_yz > f32::MIN_POSITIVE {
        norm_sq / dot_yz
    } else {
        0.0
    };

    RaBitQMeta {
        f_add,
        scale_1bit,
        scale_4bit,
    }
}

#[inline]
fn finish_score(distance: Distance, raw: f32) -> f32 {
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

// ---------------------------------------------------------------------------
// Stage A 1-bit FastScan SIMD kernels (32 candidates in parallel)
// ---------------------------------------------------------------------------

/// Scalar reference FastScan kernel for one 32-vector block (`groups * 16` bytes).
pub fn scalar_fastscan_block_32(block: &[u8], luts: &[u8], groups: usize) -> [u32; 32] {
    let mut out = [0u32; 32];
    for g in 0..groups {
        let base = g * 16;
        let lut = &luts[base..base + 16];
        let packed = &block[base..base + 16];
        for j in 0..16 {
            let b = packed[j];
            let lo = (b & 0x0F) as usize;
            let hi = (b >> 4) as usize;
            out[j] += lut[lo] as u32;
            out[j + 16] += lut[hi] as u32;
        }
    }
    out
}

/// Dispatch to the active architecture's 32-wide FastScan SIMD kernel.
#[inline]
pub fn fastscan_block_32(block: &[u8], luts: &[u8], groups: usize) -> [u32; 32] {
    fastscan_imp::block_32(block, luts, groups)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod fastscan_imp {
    use core::arch::wasm32::{
        i8x16_swizzle, u8x16_shr, u8x16_splat, u16x8_add, u16x8_extend_high_u8x16,
        u16x8_extend_low_u8x16, u16x8_extract_lane, u16x8_splat, v128, v128_and, v128_load,
    };

    use super::U16_FLUSH_GROUPS;

    #[inline]
    fn flush_u16(acc: v128, dst: &mut [u32; 8]) {
        dst[0] += u16x8_extract_lane::<0>(acc) as u32;
        dst[1] += u16x8_extract_lane::<1>(acc) as u32;
        dst[2] += u16x8_extract_lane::<2>(acc) as u32;
        dst[3] += u16x8_extract_lane::<3>(acc) as u32;
        dst[4] += u16x8_extract_lane::<4>(acc) as u32;
        dst[5] += u16x8_extract_lane::<5>(acc) as u32;
        dst[6] += u16x8_extract_lane::<6>(acc) as u32;
        dst[7] += u16x8_extract_lane::<7>(acc) as u32;
    }

    pub fn block_32(block: &[u8], luts: &[u8], groups: usize) -> [u32; 32] {
        let mut out = [0u32; 32];
        if groups == 0 || block.len() < groups * 16 || luts.len() < groups * 16 {
            return out;
        }

        let mask_0f = u8x16_splat(0x0F);
        let mut g = 0usize;

        while g < groups {
            let end = (g + U16_FLUSH_GROUPS).min(groups);
            let mut acc0 = u16x8_splat(0);
            let mut acc1 = u16x8_splat(0);
            let mut acc2 = u16x8_splat(0);
            let mut acc3 = u16x8_splat(0);

            for idx in g..end {
                let offset = idx * 16;
                // SAFETY: `offset + 16 <= groups * 16 <= slice.len()` checked above.
                let (lut, packed) = unsafe {
                    (
                        v128_load(luts.as_ptr().add(offset) as *const v128),
                        v128_load(block.as_ptr().add(offset) as *const v128),
                    )
                };

                let lo_idx = v128_and(packed, mask_0f);
                let hi_idx = v128_and(u8x16_shr(packed, 4), mask_0f);

                let lo_val = i8x16_swizzle(lut, lo_idx);
                let hi_val = i8x16_swizzle(lut, hi_idx);

                acc0 = u16x8_add(acc0, u16x8_extend_low_u8x16(lo_val));
                acc1 = u16x8_add(acc1, u16x8_extend_high_u8x16(lo_val));
                acc2 = u16x8_add(acc2, u16x8_extend_low_u8x16(hi_val));
                acc3 = u16x8_add(acc3, u16x8_extend_high_u8x16(hi_val));
            }

            let mut t0 = [0u32; 8];
            let mut t1 = [0u32; 8];
            let mut t2 = [0u32; 8];
            let mut t3 = [0u32; 8];
            flush_u16(acc0, &mut t0);
            flush_u16(acc1, &mut t1);
            flush_u16(acc2, &mut t2);
            flush_u16(acc3, &mut t3);
            for i in 0..8 {
                out[i] += t0[i];
                out[i + 8] += t1[i];
                out[i + 16] += t2[i];
                out[i + 24] += t3[i];
            }
            g = end;
        }

        out
    }
}

#[cfg(all(target_arch = "aarch64", not(target_arch = "wasm32")))]
mod fastscan_imp {
    use core::arch::aarch64::*;

    use super::U16_FLUSH_GROUPS;

    pub fn block_32(block: &[u8], luts: &[u8], groups: usize) -> [u32; 32] {
        let mut out = [0u32; 32];
        if groups == 0 || block.len() < groups * 16 || luts.len() < groups * 16 {
            return out;
        }

        // SAFETY: NEON is mandatory on aarch64, and `offset + 16 <= slice.len()`
        // is guaranteed by the bounds check above.
        unsafe {
            let mask_0f = vdupq_n_u8(0x0F);
            let mut g = 0usize;

            while g < groups {
                let end = (g + U16_FLUSH_GROUPS).min(groups);
                let mut acc0 = vdupq_n_u16(0);
                let mut acc1 = vdupq_n_u16(0);
                let mut acc2 = vdupq_n_u16(0);
                let mut acc3 = vdupq_n_u16(0);

                for idx in g..end {
                    let offset = idx * 16;
                    let lut = vld1q_u8(luts.as_ptr().add(offset));
                    let packed = vld1q_u8(block.as_ptr().add(offset));

                    let lo_idx = vandq_u8(packed, mask_0f);
                    let hi_idx = vshrq_n_u8::<4>(packed);

                    let lo_val = vqtbl1q_u8(lut, lo_idx);
                    let hi_val = vqtbl1q_u8(lut, hi_idx);

                    acc0 = vaddw_u8(acc0, vget_low_u8(lo_val));
                    acc1 = vaddw_high_u8(acc1, lo_val);
                    acc2 = vaddw_u8(acc2, vget_low_u8(hi_val));
                    acc3 = vaddw_high_u8(acc3, hi_val);
                }

                let mut buf = [0u16; 32];
                vst1q_u16(buf.as_mut_ptr(), acc0);
                vst1q_u16(buf.as_mut_ptr().add(8), acc1);
                vst1q_u16(buf.as_mut_ptr().add(16), acc2);
                vst1q_u16(buf.as_mut_ptr().add(24), acc3);
                for i in 0..32 {
                    out[i] += buf[i] as u32;
                }
                g = end;
            }
        }

        out
    }
}

#[cfg(all(target_arch = "x86_64", not(target_arch = "wasm32")))]
mod fastscan_imp {
    use std::sync::atomic::{AtomicU8, Ordering};

    use super::U16_FLUSH_GROUPS;

    const UNKNOWN: u8 = 0;
    const SCALAR: u8 = 1;
    const AVX2: u8 = 2;

    static LEVEL: AtomicU8 = AtomicU8::new(UNKNOWN);

    #[inline]
    fn has_avx2() -> bool {
        let cached = LEVEL.load(Ordering::Relaxed);
        if cached != UNKNOWN {
            return cached == AVX2;
        }
        let detected = if is_x86_feature_detected!("avx2") {
            AVX2
        } else {
            SCALAR
        };
        LEVEL.store(detected, Ordering::Relaxed);
        detected == AVX2
    }

    pub fn block_32(block: &[u8], luts: &[u8], groups: usize) -> [u32; 32] {
        if has_avx2() {
            // SAFETY: guarded by runtime AVX2 feature detection.
            unsafe { avx2_block_32(block, luts, groups) }
        } else {
            super::scalar_fastscan_block_32(block, luts, groups)
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn avx2_block_32(block: &[u8], luts: &[u8], groups: usize) -> [u32; 32] {
        use std::arch::x86_64::*;

        let mut out = [0u32; 32];
        if groups == 0 || block.len() < groups * 16 || luts.len() < groups * 16 {
            return out;
        }

        // SAFETY: AVX2 is enabled via `#[target_feature]`, and `offset + 16 <= slice.len()`
        // is guaranteed by the bounds check above.
        unsafe {
            let mask_0f = _mm_set1_epi8(0x0F);
            let mut g = 0usize;

            while g < groups {
                let end = (g + U16_FLUSH_GROUPS).min(groups);
                let mut acc_lo = _mm256_setzero_si256(); // lanes 0..15 (16 x u16)
                let mut acc_hi = _mm256_setzero_si256(); // lanes 16..31 (16 x u16)

                for idx in g..end {
                    let offset = idx * 16;
                    let lut128 = _mm_loadu_si128(luts.as_ptr().add(offset) as *const __m128i);
                    let lut256 = _mm256_broadcastsi128_si256(lut128);

                    let packed = _mm_loadu_si128(block.as_ptr().add(offset) as *const __m128i);
                    let lo_idx = _mm_and_si128(packed, mask_0f);
                    let hi_idx = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_0f);

                    // Pack lo_idx (vecs 0..15) in low 128-bit lane and hi_idx (vecs 16..31)
                    // in high 128-bit lane -> ONE 256-bit shuffle scores all 32 vectors!
                    let idx256 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo_idx), hi_idx, 1);
                    let val256 = _mm256_shuffle_epi8(lut256, idx256);

                    let lo_val = _mm256_castsi256_si128(val256);
                    let hi_val = _mm256_extracti128_si256(val256, 1);

                    acc_lo = _mm256_add_epi16(acc_lo, _mm256_cvtepu8_epi16(lo_val));
                    acc_hi = _mm256_add_epi16(acc_hi, _mm256_cvtepu8_epi16(hi_val));
                }

                let mut buf = [0u16; 32];
                _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, acc_lo);
                _mm256_storeu_si256(buf.as_mut_ptr().add(16) as *mut __m256i, acc_hi);
                for i in 0..32 {
                    out[i] += buf[i] as u32;
                }
                g = end;
            }
        }

        out
    }
}

#[cfg(not(any(
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(target_arch = "aarch64", not(target_arch = "wasm32")),
    all(target_arch = "x86_64", not(target_arch = "wasm32")),
)))]
mod fastscan_imp {
    pub fn block_32(block: &[u8], luts: &[u8], groups: usize) -> [u32; 32] {
        super::scalar_fastscan_block_32(block, luts, groups)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo(seed: u64, dim: usize) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15) | 1;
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
    fn fastscan_simd_matches_scalar_exactly_across_dims_and_counts() {
        for &dim in &[1usize, 3, 4, 7, 15, 16, 17, 31, 32, 64, 127, 384, 768, 1536] {
            let rot = Rotator::new(dim, 0x1234_5678);
            for &count in &[1usize, 15, 16, 31, 32, 33, 100] {
                let mut list = RaBitQBlockList::with_capacity(dim, count, 0);
                let mut scratch_rot = Vec::new();
                let mut scratch_codes = Vec::new();
                for i in 0..count {
                    let v = pseudo(0x100 + i as u64, dim);
                    list.push_vector(
                        i as u32,
                        &v,
                        &[],
                        &rot,
                        Distance::Euclidean,
                        &mut scratch_rot,
                        &mut scratch_codes,
                    );
                }

                let q = pseudo(0x9999, dim);
                let rq = RaBitQQuery::build(&q, &[], &rot, Distance::Euclidean, &mut scratch_rot);

                let groups = list.groups();
                let block_bytes = groups * 16;
                let blocks = count.div_ceil(FASTSCAN_BLOCK);
                for b in 0..blocks {
                    let block = &list.plane0_slice()[b * block_bytes..(b + 1) * block_bytes];
                    let got = fastscan_block_32(block, &rq.luts, groups);
                    let want = scalar_fastscan_block_32(block, &rq.luts, groups);
                    assert_eq!(got, want, "dim={dim} count={count} block={b}");
                }
            }
        }
    }

    #[test]
    fn pack_unpack_roundtrips_4bit_codes_losslessly() {
        for &dim in &[1usize, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 384, 768] {
            let rot = Rotator::new(dim, 0xABCD);
            let mut list = RaBitQBlockList::with_capacity(dim, 65, 0);
            let mut expected = Vec::new();
            let mut scratch_rot = Vec::new();
            let mut scratch_codes = Vec::new();

            for i in 0..65usize {
                let v = pseudo(0x500 + i as u64, dim);
                scratch_rot.clear();
                scratch_rot.extend_from_slice(&v);
                rot.rotate_in_place(&mut scratch_rot);
                let meta = encode_rotated_residual(&scratch_rot, 0.0, &mut scratch_codes);
                expected.push(scratch_codes.clone());
                list.push_encoded_codes(i as u32, &scratch_codes, meta);
            }

            let mut unpacked = Vec::new();
            for (i, want) in expected.iter().enumerate() {
                list.unpack_codes(i, &mut unpacked);
                assert_eq!(&unpacked, want, "dim={dim} idx={i}");
            }
        }
    }

    #[test]
    fn rabitq4_achieves_high_accuracy_and_recall_across_metrics() {
        let dim = 384usize;
        let count = 1000usize;
        let num_clusters = 20usize;
        let rot = Rotator::new(dim, 0x5EED_CAFE);

        for distance in [Distance::Euclidean, Distance::Cosine, Distance::DotProduct] {
            let centres: Vec<Vec<f32>> = (0..num_clusters)
                .map(|c| {
                    let mut v = pseudo(0x1000 + c as u64, dim);
                    v[c % dim] *= 8.0; // Inject outliers to test rotation.
                    v
                })
                .collect();

            let mut vecs: Vec<Vec<f32>> = (0..count)
                .map(|i| {
                    let c = &centres[i % num_clusters];
                    let noise = pseudo(0x2000 + i as u64, dim);
                    // Varying distances within clusters (realistic embedding spread).
                    let spread = 0.15 + 0.01 * ((i / num_clusters) as f32);
                    let mut v: Vec<f32> = c
                        .iter()
                        .zip(noise)
                        .map(|(&cm, n)| cm + spread * n)
                        .collect();
                    if distance == Distance::Cosine {
                        simd::normalize_in_place(&mut v);
                    }
                    v
                })
                .collect();

            // Compute cluster mean centroid for residual encoding (as IVF does).
            let mut mean = vec![0.0f32; dim];
            for v in &vecs {
                for (m, &x) in mean.iter_mut().zip(v.iter()) {
                    *m += x;
                }
            }
            for m in &mut mean {
                *m /= count as f32;
            }

            let mut list = RaBitQBlockList::with_capacity(dim, count, 0);
            let mut scratch_rot = Vec::new();
            let mut scratch_codes = Vec::new();
            for (i, v) in vecs.iter().enumerate() {
                list.push_vector(
                    i as u32,
                    v,
                    &mean,
                    &rot,
                    distance,
                    &mut scratch_rot,
                    &mut scratch_codes,
                );
            }

            let queries = 20usize;
            let mut hits = 0usize;
            for q_idx in 0..queries {
                let c = &centres[q_idx % num_clusters];
                let noise = pseudo(0x7777 + q_idx as u64, dim);
                let mut query: Vec<f32> =
                    c.iter().zip(noise).map(|(&cm, n)| cm + 0.12 * n).collect();
                if distance == Distance::Cosine {
                    simd::normalize_in_place(&mut query);
                }

                let rq = RaBitQQuery::build(&query, &mean, &rot, distance, &mut scratch_rot);

                let mut truth: Vec<(f32, usize)> = vecs
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        let s = match distance {
                            Distance::Euclidean => simd::l2_sq(&query, v),
                            Distance::Cosine => (1.0 - simd::dot(&query, v)).clamp(0.0, 2.0),
                            Distance::DotProduct => -simd::dot(&query, v),
                        };
                        (s, i)
                    })
                    .collect();
                truth.sort_by(|a, b| a.0.total_cmp(&b.0));
                let truth_top10: std::collections::HashSet<usize> =
                    truth.iter().take(10).map(|&(_, i)| i).collect();

                // Stage A: FastScan top-192.
                let mut stage_a = Vec::with_capacity(count);
                list.fastscan_scores(&rq, distance, |score, local, _| {
                    stage_a.push((score, local as usize));
                });
                stage_a.sort_by(|a, b| a.0.total_cmp(&b.0));
                stage_a.truncate(192);

                // Stage B: 4-bit refine top-10.
                let mut stage_b: Vec<(f32, usize)> = stage_a
                    .iter()
                    .map(|&(_, local)| (list.score_4bit(local, &rq, distance), local))
                    .collect();
                stage_b.sort_by(|a, b| a.0.total_cmp(&b.0));

                hits += stage_b
                    .iter()
                    .take(10)
                    .filter(|&&(_, i)| truth_top10.contains(&i))
                    .count();
            }

            // Also verify zero-bias on an exact self-query.
            let rq_self = RaBitQQuery::build(&vecs[0], &mean, &rot, distance, &mut scratch_rot);
            let self_score = list.score_4bit(0, &rq_self, distance);
            let true_self = match distance {
                Distance::Euclidean => 0.0,
                Distance::Cosine => (1.0 - simd::norm_sq(&vecs[0])).clamp(0.0, 2.0),
                Distance::DotProduct => -simd::norm_sq(&vecs[0]),
            };
            assert!(
                (self_score - true_self).abs() < 1e-2 * (1.0 + true_self.abs()),
                "distance={distance:?}: self_score={self_score} true_self={true_self}"
            );

            let recall = hits as f32 / (queries * 10) as f32;
            let min_recall = if distance == Distance::DotProduct {
                0.93
            } else {
                0.96
            };
            assert!(
                recall >= min_recall,
                "distance={distance:?}: Stage A+B Recall@10 was {recall:.4}"
            );
            // Keep vecs mutable only if needed.
            let _ = &mut vecs;
        }
    }
}
