//! The vector index: an IVF partition over a flat arena (`f32`, `SQ8`, or
//! 4-bit Extended `RaBitQ4` with 1+3 bit Dual-Plane FastScan). Searched
//! approximately by default, at a recall target the index calibrates for
//! itself, or exactly on request.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::OnceLock;

use crate::engine::bitset::RowBitset;
use crate::engine::codec::{self, PqSnapshot, Snapshot};
use crate::engine::filter::{self, CompiledFilter};
use crate::engine::ids::IdMap;
use crate::engine::kmeans::{self, KMeansConfig};
use crate::engine::meta::{MetaStore, MetaValue};
use crate::engine::rabitq::{RaBitQBlockList, RaBitQQuery};
use crate::engine::rotate::Rotator;
use crate::engine::simd;
use crate::engine::sq8::{Sq8Query, Sq8Store};
use crate::engine::types::{
    Distance, Embedding, EngineError, EngineResult, Quantization, VectorStore,
};

// ---------------------------------------------------------------------------
// Tuning constants
// ---------------------------------------------------------------------------

/// Build an IVF index once the corpus reaches this many vectors.
pub const DEFAULT_IVF_THRESHOLD: usize = 4_096;

/// Recall@[`CALIBRATION_K`] the automatic `nprobe` targets for exact `f32`
/// approximate search.
const TARGET_RECALL: f32 = 0.96;

/// Slightly higher internal calibration target for quantized search (`Sq8` /
/// `RaBitQ4`) so out-of-sample queries stay comfortably above 96% Recall@10.
const TARGET_RECALL_QUANTIZED: f32 = 0.965;

/// Neighbours per calibration query — the `k` the calibrated parameters target.
const CALIBRATION_K: usize = 10;

/// Stored rows used as leave-one-out calibration queries.
const CALIBRATION_QUERIES: usize = 32;

/// Minimum cells probed by calibrated approximate search.
const MIN_CALIBRATED_NPROBE: usize = 2;

/// If an exact-`f32` calibrated probe would still scan this fraction of rows,
/// probe every cell instead (exact pruned search).
const EXACT_FALLBACK_FRACTION: f32 = 0.5;

/// Fallback `nprobe` when nothing was calibrated, as a fraction of `nlist`.
const DEFAULT_NPROBE_RATIO: f32 = 0.05;

/// Fallback `nprobe` floor.
const MIN_DEFAULT_NPROBE: usize = 8;

/// Default Stage B candidate budget for `RaBitQ4` before calibration.
const DEFAULT_RABITQ_RERANK_M: usize = 160;

/// Minimum Stage B candidates per requested neighbour for `RaBitQ4`.
const RABITQ_RERANK_PER_K: usize = 12;

/// Approximate mode with legacy PQ: candidates to rescore per requested neighbour.
const RESCORE_FACTOR: usize = 8;

/// Minimum candidates to rescore for legacy PQ.
const MIN_RESCORE_CANDIDATES: usize = 64;

/// Retrain once this fraction of the corpus has been added since the last
/// training run.
const RETRAIN_GROWTH_RATIO: f32 = 0.25;

/// Never retrain for fewer additions than this.
const MIN_RETRAIN_GROWTH: usize = 256;

/// Compact once this fraction of rows are tombstones.
const DEFAULT_COMPACT_RATIO: f32 = 0.3;

/// Only build legacy PQ codes when there are enough vectors.
const PQ_MIN_VECTORS: usize = 2_048;

/// Coarse k-means training samples per centroid.
const SAMPLES_PER_CENTROID: usize = 48;

/// Legacy PQ codebook training samples per codeword.
const PQ_SAMPLES_PER_CODEWORD: usize = 64;

/// Hard cap on any training sample.
const MAX_TRAINING_SAMPLES: usize = 65_536;

/// Lloyd iterations for k-means.
const KMEANS_ITERATIONS: usize = 10;

/// Relative slack subtracted from every exact pruning bound.
const BOUND_SLACK: f32 = 1e-3;

/// Minimum vector dimension for `Quantization::Auto` to switch to `RaBitQ4`.
const AUTO_RABITQ_MIN_DIM: usize = 32;

/// Minimum centroid count and dimension before switching `cell_scores` to SQ8 1×4.
const SQ8_CENTROID_MIN_NLIST: usize = 16;
const SQ8_CENTROID_MIN_DIM: usize = 32;

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

/// Build-time and runtime tuning.
#[derive(Debug, Clone, Copy)]
pub struct IndexOptions {
    pub distance: Distance,
    /// Coarse cells. `None` picks `round(sqrt(n))` for `f32` or
    /// `round(2 * sqrt(n))` for quantized storage.
    pub nlist: Option<usize>,
    /// Approximate mode only: cells probed per query, for `k` up to 10. `None`
    /// calibrates it after each training run (together with adaptive early-stop).
    pub nprobe: Option<usize>,
    /// Legacy PQ subquantisers.
    pub pq_m: Option<usize>,
    /// Legacy PQ centroids per subquantiser, max 256.
    pub pq_ksub: Option<usize>,
    /// Corpus size at which IVF is built.
    pub ivf_threshold: usize,
    /// Additions since training, as a fraction of the corpus, before retraining.
    pub retrain_growth_ratio: f32,
    /// Tombstone fraction before compaction.
    pub compact_ratio: f32,
    /// `false` trains legacy PQ codes when `quantization == Quantization::None`.
    pub exact_rescore_only: bool,
    /// `true` (default): approximate search. `false`: exact pruned search.
    pub approximate: bool,
    /// Vector storage quantization mode (`None`, `Sq8`, `RaBitQ4`, `Auto`).
    pub quantization: Quantization,
    /// Seed for k-means and RaBitQ orthogonal rotation, so snapshots are
    /// reproducible.
    pub seed: u64,
}

impl Default for IndexOptions {
    fn default() -> Self {
        Self {
            distance: Distance::Euclidean,
            nlist: None,
            nprobe: None,
            pq_m: None,
            pq_ksub: None,
            ivf_threshold: DEFAULT_IVF_THRESHOLD,
            retrain_growth_ratio: RETRAIN_GROWTH_RATIO,
            compact_ratio: DEFAULT_COMPACT_RATIO,
            exact_rescore_only: true,
            approximate: true,
            quantization: Quantization::None,
            seed: 0x5EED_5EED_5EED_5EED,
        }
    }
}

impl IndexOptions {
    pub fn with_distance(mut self, distance: Distance) -> Self {
        self.distance = distance;
        self
    }

    pub fn with_quantization(mut self, quantization: Quantization) -> Self {
        self.quantization = quantization;
        self
    }
}

// ---------------------------------------------------------------------------
// CSR Cell Lists & IVF state
// ---------------------------------------------------------------------------

/// Compact CSR inverted lists: contiguous `(start, len)` ranges after training
/// or compaction, plus a tiny per-cell overflow buffer for incremental inserts.
#[derive(Debug, Clone, Default)]
pub(crate) struct CellLists {
    /// Per cell: `(start_row, contig_len)` into the contiguous row arena.
    ranges: Vec<(u32, u32)>,
    /// Post-train incremental inserts (empty after `train()`, `compact()`, or
    /// `LVD3` load).
    overflow: Vec<Vec<u32>>,
}

impl CellLists {
    pub(crate) fn with_nlist(nlist: usize) -> Self {
        Self {
            ranges: vec![(0, 0); nlist],
            overflow: vec![Vec::new(); nlist],
        }
    }

    pub(crate) fn from_ranges(ranges: Vec<(u32, u32)>) -> Self {
        let nlist = ranges.len();
        Self {
            ranges,
            overflow: vec![Vec::new(); nlist],
        }
    }

    /// Adopt legacy `Vec<Vec<u32>>` lists, converting to zero-overhead CSR
    /// ranges whenever rows are already laid out contiguously by cell.
    pub(crate) fn from_vecs(lists: Vec<Vec<u32>>) -> Self {
        let nlist = lists.len();
        if nlist == 0 {
            return Self::default();
        }
        let mut expected = 0u32;
        let mut contiguous = true;
        let mut ranges = Vec::with_capacity(nlist);

        'check: for list in &lists {
            let start = expected;
            for &row in list {
                if row != expected {
                    contiguous = false;
                    break 'check;
                }
                expected += 1;
            }
            ranges.push((start, list.len() as u32));
        }

        if contiguous {
            Self {
                ranges,
                overflow: vec![Vec::new(); nlist],
            }
        } else {
            Self {
                ranges: vec![(0, 0); nlist],
                overflow: lists,
            }
        }
    }

    #[inline]
    pub(crate) fn nlist(&self) -> usize {
        self.ranges.len()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    #[inline]
    pub(crate) fn range(&self, cell: usize) -> (u32, u32) {
        self.ranges.get(cell).copied().unwrap_or((0, 0))
    }

    #[inline]
    pub(crate) fn overflow(&self, cell: usize) -> &[u32] {
        self.overflow.get(cell).map_or(&[], Vec::as_slice)
    }

    #[inline]
    pub(crate) fn cell_len(&self, cell: usize) -> usize {
        let contig = self.ranges.get(cell).map_or(0, |&(_, l)| l as usize);
        let extra = self.overflow.get(cell).map_or(0, Vec::len);
        contig + extra
    }

    pub(crate) fn total_entries(&self) -> usize {
        (0..self.nlist()).map(|c| self.cell_len(c)).sum()
    }

    #[inline]
    pub(crate) fn push_overflow(&mut self, cell: usize, row: u32) {
        if let Some(list) = self.overflow.get_mut(cell) {
            list.push(row);
        }
    }

    #[inline]
    pub(crate) fn for_each_row(&self, cell: usize, mut f: impl FnMut(u32)) {
        let (start, len) = self.range(cell);
        let end = start.saturating_add(len);
        let mut r = start;
        while r < end {
            f(r);
            r += 1;
        }
        for &row in self.overflow(cell) {
            f(row);
        }
    }

    /// Remap all cells in place using monotonic `mapping` (`old_row -> Option<new_row>`).
    pub(crate) fn compact(&mut self, mapping: &[Option<u32>]) {
        for cell in 0..self.ranges.len() {
            let (start, len) = self.ranges[cell];
            let mut new_start = 0u32;
            let mut new_len = 0u32;
            let mut contiguous = true;
            let mut spilled: Vec<u32> = Vec::new();

            for old in start..start.saturating_add(len) {
                if let Some(mapped) = mapping.get(old as usize).copied().flatten() {
                    if new_len == 0 {
                        new_start = mapped;
                        new_len = 1;
                    } else if contiguous && mapped == new_start + new_len {
                        new_len += 1;
                    } else {
                        if contiguous {
                            // Rarely happens unless mapping was non-monotonic.
                            contiguous = false;
                        }
                        spilled.push(mapped);
                    }
                }
            }
            self.ranges[cell] = (new_start, new_len);

            if let Some(ov) = self.overflow.get_mut(cell) {
                ov.retain_mut(|row| match mapping.get(*row as usize).copied().flatten() {
                    Some(new_row) => {
                        *row = new_row;
                        true
                    }
                    None => false,
                });
                if !spilled.is_empty() {
                    ov.extend_from_slice(&spilled);
                }
            }
        }
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        self.ranges.capacity() * std::mem::size_of::<(u32, u32)>()
            + self
                .overflow
                .iter()
                .map(|v| v.capacity() * std::mem::size_of::<u32>())
                .sum::<usize>()
    }
}

/// Coarse quantiser plus inverted lists.
#[derive(Debug, Clone, Default)]
pub(crate) struct Ivf {
    /// `nlist × dim`, row-major exact `f32` centroids.
    pub(crate) centroids: Vec<f32>,
    /// SQ8 copy of `centroids` for 4–6× faster approximate `cell_scores`.
    pub(crate) sq8_centroids: Sq8Store,
    /// Compact CSR inverted lists + incremental overflow.
    pub(crate) lists: CellLists,
    /// Per cell upper bound on L2 distance from centroid to any filed row.
    pub(crate) radii: OnceLock<Vec<f32>>,
}

impl Ivf {
    pub(crate) fn nlist(&self) -> usize {
        self.lists.nlist()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.lists.is_empty()
    }

    pub(crate) fn centroid(&self, cell: usize, dim: usize) -> &[f32] {
        self.centroids
            .get(cell * dim..cell * dim + dim)
            .unwrap_or(&[])
    }

    fn rebuild_sq8_centroids(&mut self, dim: usize) {
        let nlist = self.nlist();
        if nlist >= SQ8_CENTROID_MIN_NLIST && dim >= SQ8_CENTROID_MIN_DIM {
            self.sq8_centroids = Sq8Store::from_f32_flat(&self.centroids, nlist, dim);
        } else {
            self.sq8_centroids = Sq8Store::default();
        }
    }

    /// Nearest centroid to `vector` by exact L2, and the squared distance to it.
    fn nearest_centroid(&self, vector: &[f32], dim: usize) -> (usize, f32) {
        let nlist = self.nlist();
        let mut best = 0usize;
        let mut best_dist = f32::INFINITY;

        let mut cell = 0usize;
        while cell + 4 <= nlist {
            let d4 = simd::l2_sq_1x4(
                vector,
                self.centroid(cell, dim),
                self.centroid(cell + 1, dim),
                self.centroid(cell + 2, dim),
                self.centroid(cell + 3, dim),
            );
            for (lane, &dist) in d4.iter().enumerate() {
                if dist < best_dist {
                    best_dist = dist;
                    best = cell + lane;
                }
            }
            cell += 4;
        }

        while cell < nlist {
            let dist = simd::l2_sq(vector, self.centroid(cell, dim));
            if dist < best_dist {
                best_dist = dist;
                best = cell;
            }
            cell += 1;
        }

        (best, best_dist)
    }

    fn widen(&mut self, cell: usize, dist_sq: f32) {
        if let Some(radii) = self.radii.get_mut()
            && let Some(radius) = radii.get_mut(cell)
        {
            let dist = dist_sq.sqrt();
            *radius = if dist.is_finite() {
                radius.max(dist)
            } else {
                f32::INFINITY
            };
        }
    }
}

/// Legacy product quantiser (`m` subquantisers, each with its own codebook).
#[derive(Debug, Clone, Default)]
pub(crate) struct Pq {
    pub(crate) m: usize,
    pub(crate) ksub: usize,
    pub(crate) subvector_dim: usize,
    pub(crate) codebooks: Vec<f32>,
}

impl Pq {
    pub(crate) fn is_empty(&self) -> bool {
        self.m == 0 || self.ksub == 0
    }

    fn encode(&self, residual: &[f32]) -> Vec<u8> {
        let mut code = Vec::with_capacity(self.m);

        for sub in 0..self.m {
            let start = sub * self.subvector_dim;
            let end = start + self.subvector_dim;
            let target = match residual.get(start..end) {
                Some(slice) => slice,
                None => {
                    code.push(0);
                    continue;
                }
            };

            let mut best = 0usize;
            let mut best_dist = f32::MAX;
            let base = sub * self.ksub * self.subvector_dim;

            for centroid in 0..self.ksub {
                let offset = base + centroid * self.subvector_dim;
                let candidate = &self.codebooks[offset..offset + self.subvector_dim];
                let dist = simd::l2_sq(target, candidate);
                if dist < best_dist {
                    best_dist = dist;
                    best = centroid;
                }
            }

            code.push(best as u8);
        }

        code
    }

    fn distance_tables(&self, residual: &[f32]) -> Vec<f32> {
        let mut tables = vec![0.0f32; self.m * self.ksub];

        for sub in 0..self.m {
            let start = sub * self.subvector_dim;
            let end = start + self.subvector_dim;
            let target = match residual.get(start..end) {
                Some(slice) => slice,
                None => continue,
            };

            let codebook_base = sub * self.ksub * self.subvector_dim;
            let table_base = sub * self.ksub;

            for centroid in 0..self.ksub {
                let offset = codebook_base + centroid * self.subvector_dim;
                let candidate = &self.codebooks[offset..offset + self.subvector_dim];
                tables[table_base + centroid] = simd::l2_sq(target, candidate);
            }
        }

        tables
    }

    #[inline]
    fn score_code(&self, code: &[u8], tables: &[f32]) -> f32 {
        let mut total = 0.0f32;
        for sub in 0..self.m.min(code.len()) {
            let centroid = code[sub] as usize;
            let index = sub * self.ksub + centroid;
            if let Some(&value) = tables.get(index) {
                total += value;
            }
        }
        total
    }
}

// ---------------------------------------------------------------------------
// Storage backends
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct RaBitQStorage {
    pub(crate) rotator: Rotator,
    /// Pre-rotated IVF centroids (`nlist × dim`), so each query rotates `q`
    /// only ONCE instead of once per probed cell.
    pub(crate) rot_centroids: Vec<f32>,
    /// Flat block list (populated when `ivf.is_empty()`).
    pub(crate) flat: RaBitQBlockList,
    /// Per-cell block lists (populated when `!ivf.is_empty()`).
    pub(crate) cells: Vec<RaBitQBlockList>,
    /// Total allocated row slots (including tombstones).
    pub(crate) slots: usize,
}

impl RaBitQStorage {
    pub(crate) fn new(dim: usize, seed: u64) -> Self {
        Self {
            rotator: Rotator::new(dim, seed),
            rot_centroids: Vec::new(),
            flat: RaBitQBlockList::new(dim),
            cells: Vec::new(),
            slots: 0,
        }
    }

    pub(crate) fn rebuild_rot_centroids(&mut self, centroids: &[f32], nlist: usize, dim: usize) {
        self.rot_centroids = rotate_centroids_flat(&self.rotator, centroids, nlist, dim);
    }

    #[inline]
    fn rot_centroid(&self, cell: usize, dim: usize) -> &[f32] {
        self.rot_centroids
            .get(cell * dim..cell * dim + dim)
            .unwrap_or(&[])
    }

    fn memory_bytes(&self) -> usize {
        self.flat.memory_bytes()
            + self
                .cells
                .iter()
                .map(RaBitQBlockList::memory_bytes)
                .sum::<usize>()
            + self.rot_centroids.len() * std::mem::size_of::<f32>()
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Sq8Storage {
    pub(crate) rotator: Rotator,
    /// Pre-rotated IVF centroids (`nlist × dim`) for residual SQ8 scoring.
    pub(crate) rot_centroids: Vec<f32>,
    pub(crate) store: Sq8Store,
}

impl Sq8Storage {
    pub(crate) fn new(dim: usize, seed: u64) -> Self {
        Self {
            rotator: Rotator::new(dim, seed),
            rot_centroids: Vec::new(),
            store: Sq8Store::new(dim),
        }
    }

    pub(crate) fn from_store(dim: usize, seed: u64, store: Sq8Store) -> Self {
        Self {
            rotator: Rotator::new(dim, seed),
            rot_centroids: Vec::new(),
            store,
        }
    }

    pub(crate) fn rebuild_rot_centroids(&mut self, centroids: &[f32], nlist: usize, dim: usize) {
        self.rot_centroids = rotate_centroids_flat(&self.rotator, centroids, nlist, dim);
    }

    #[inline]
    fn rot_centroid(&self, cell: usize, dim: usize) -> &[f32] {
        self.rot_centroids
            .get(cell * dim..cell * dim + dim)
            .unwrap_or(&[])
    }

    fn memory_bytes(&self) -> usize {
        self.store.memory_bytes() + self.rot_centroids.len() * std::mem::size_of::<f32>()
    }
}

fn rotate_centroids_flat(
    rotator: &Rotator,
    centroids: &[f32],
    nlist: usize,
    dim: usize,
) -> Vec<f32> {
    if nlist == 0 || dim == 0 || centroids.len() < nlist * dim {
        return Vec::new();
    }
    let mut out = centroids[..nlist * dim].to_vec();
    for c in 0..nlist {
        rotator.rotate_in_place(&mut out[c * dim..c * dim + dim]);
    }
    out
}

#[derive(Debug, Clone)]
pub(crate) enum Storage {
    F32(VectorStore),
    Sq8(Sq8Storage),
    RaBitQ4(RaBitQStorage),
}

impl Storage {
    fn rows(&self) -> usize {
        match self {
            Storage::F32(s) => s.rows(),
            Storage::Sq8(s) => s.store.rows(),
            Storage::RaBitQ4(r) => r.slots,
        }
    }

    fn memory_bytes(&self) -> usize {
        match self {
            Storage::F32(s) => s.memory_bytes(),
            Storage::Sq8(s) => s.memory_bytes(),
            Storage::RaBitQ4(r) => r.memory_bytes(),
        }
    }

    fn quantization(&self) -> Quantization {
        match self {
            Storage::F32(_) => Quantization::None,
            Storage::Sq8(_) => Quantization::Sq8,
            Storage::RaBitQ4(_) => Quantization::RaBitQ4,
        }
    }
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

/// The index. Owns all state; every operation is a method so the borrow checker
/// enforces that a search cannot observe a half-applied insert.
#[derive(Debug, Clone)]
pub struct Engine {
    pub(crate) options: IndexOptions,
    pub(crate) storage: Storage,
    pub(crate) ids: IdMap,
    pub(crate) meta: MetaStore,
    pub(crate) dim: usize,
    pub(crate) distance: Distance,
    pub(crate) ivf: Ivf,
    pub(crate) pq: Pq,
    pub(crate) codes: Vec<u8>,
    pub(crate) nprobe: usize,
    pub(crate) rerank_m: usize,
    pub(crate) distance_ratio_alpha: f32,
    pub(crate) patience: usize,
    rows_at_last_train: usize,
}

impl Default for Engine {
    fn default() -> Self {
        Self::new(IndexOptions::default())
    }
}

impl Engine {
    pub fn new(options: IndexOptions) -> Self {
        let storage = match options.quantization {
            Quantization::None | Quantization::Auto => Storage::F32(VectorStore::new(0)),
            Quantization::Sq8 => Storage::Sq8(Sq8Storage::new(0, options.seed)),
            Quantization::RaBitQ4 => Storage::RaBitQ4(RaBitQStorage::new(0, options.seed)),
        };
        Self {
            distance: options.distance,
            options,
            storage,
            ids: IdMap::new(),
            meta: MetaStore::new(),
            dim: 0,
            ivf: Ivf::default(),
            pq: Pq::default(),
            codes: Vec::new(),
            nprobe: 0,
            rerank_m: DEFAULT_RABITQ_RERANK_M,
            distance_ratio_alpha: f32::INFINITY,
            patience: usize::MAX,
            rows_at_last_train: 0,
        }
    }

    /// Construct an engine directly from validated `LVD3` sections.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_v3_parts(
        options: IndexOptions,
        distance: Distance,
        dim: usize,
        ids: IdMap,
        meta: MetaStore,
        storage: Storage,
        mut ivf: Ivf,
        nprobe: usize,
        rerank_m: usize,
        distance_ratio_alpha: f32,
        patience: usize,
        seed: u64,
    ) -> Self {
        let count = ids.len();
        let mut effective_opts = options;
        effective_opts.distance = distance;
        effective_opts.seed = seed;
        effective_opts.quantization = storage.quantization();

        let nlist = ivf.nlist();
        let mut storage = storage;
        if nlist > 0 {
            ivf.rebuild_sq8_centroids(dim);
            match &mut storage {
                Storage::Sq8(sq8) => sq8.rebuild_rot_centroids(&ivf.centroids, nlist, dim),
                Storage::RaBitQ4(rq) => rq.rebuild_rot_centroids(&ivf.centroids, nlist, dim),
                Storage::F32(_) => {}
            }
        }

        let effective_nprobe = if nlist > 0 {
            options.nprobe.unwrap_or(nprobe).clamp(1, nlist)
        } else {
            0
        };
        let (alpha, pat) = if options.nprobe.is_some() {
            (f32::INFINITY, usize::MAX)
        } else {
            (distance_ratio_alpha, patience)
        };

        let mut engine = Self {
            options: effective_opts,
            storage,
            ids,
            meta,
            dim,
            distance,
            ivf,
            pq: Pq::default(),
            codes: Vec::new(),
            nprobe: effective_nprobe,
            rerank_m: if rerank_m > 0 {
                rerank_m
            } else {
                DEFAULT_RABITQ_RERANK_M
            },
            distance_ratio_alpha: alpha,
            patience: pat,
            rows_at_last_train: count,
        };

        if engine.ids.dead() > 0 {
            engine.compact();
        }
        engine
    }

    /// Build an engine from a column of vectors and ids.
    pub fn build(data: &[Embedding], ids: &[String], options: IndexOptions) -> EngineResult<Self> {
        if data.len() != ids.len() {
            return Err(EngineError::new(format!(
                "embeddings and ids length mismatch: {} vs {}",
                data.len(),
                ids.len()
            )));
        }

        let mut dim: Option<usize> = None;
        let mut seen: HashSet<&str> = HashSet::with_capacity(ids.len());
        for (vector, id) in data.iter().zip(ids) {
            validate_vector(id, vector)?;
            if !seen.insert(id.as_str()) {
                return Err(EngineError::duplicate_id(id));
            }
            match dim {
                None => dim = Some(vector.len()),
                Some(expected) if expected != vector.len() => {
                    return Err(EngineError::dimension_mismatch(expected, vector.len()));
                }
                Some(_) => {}
            }
        }

        if data.is_empty() {
            return Ok(Engine::new(options));
        }

        let dim = dim.unwrap_or(0);
        let mut flat = Vec::with_capacity(data.len().saturating_mul(dim));
        for vector in data {
            flat.extend_from_slice(vector);
        }
        Self::build_from_validated_flat(ids, flat, dim, None, options)
    }

    /// Build an engine from vectors, ids, and optional per-row metadata payloads.
    pub fn build_with_meta(
        data: &[Embedding],
        ids: &[String],
        payloads: &[Option<MetaValue>],
        options: IndexOptions,
    ) -> EngineResult<Self> {
        if data.len() != ids.len() {
            return Err(EngineError::new(format!(
                "embeddings and ids length mismatch: {} vs {}",
                data.len(),
                ids.len()
            )));
        }
        if payloads.len() != ids.len() {
            return Err(EngineError::new(format!(
                "payloads and ids length mismatch: {} vs {}",
                payloads.len(),
                ids.len()
            )));
        }

        let mut dim: Option<usize> = None;
        let mut seen: HashSet<&str> = HashSet::with_capacity(ids.len());
        for ((vector, id), payload) in data.iter().zip(ids).zip(payloads) {
            validate_vector(id, vector)?;
            if let Some(meta) = payload {
                meta.validate()?;
            }
            if !seen.insert(id.as_str()) {
                return Err(EngineError::duplicate_id(id));
            }
            match dim {
                None => dim = Some(vector.len()),
                Some(expected) if expected != vector.len() => {
                    return Err(EngineError::dimension_mismatch(expected, vector.len()));
                }
                Some(_) => {}
            }
        }

        if data.is_empty() {
            return Ok(Engine::new(options));
        }

        let dim = dim.unwrap_or(0);
        let mut flat = Vec::with_capacity(data.len().saturating_mul(dim));
        for vector in data {
            flat.extend_from_slice(vector);
        }
        Self::build_from_validated_flat(ids, flat, dim, Some(payloads), options)
    }

    /// Build an engine from a flat row-major float buffer (`ids.len() * dim == data.len()`).
    pub fn build_flat(
        ids: &[String],
        data: &[f32],
        dim: usize,
        options: IndexOptions,
    ) -> EngineResult<Self> {
        Self::build_flat_inner(ids, data, dim, None, options)
    }

    /// Build an engine from a flat row-major float buffer plus optional per-row
    /// metadata payloads (`payloads.len() == ids.len()`).
    pub fn build_flat_with_meta(
        ids: &[String],
        data: &[f32],
        dim: usize,
        payloads: &[Option<MetaValue>],
        options: IndexOptions,
    ) -> EngineResult<Self> {
        if payloads.len() != ids.len() {
            return Err(EngineError::new(format!(
                "payloads and ids length mismatch: {} vs {}",
                payloads.len(),
                ids.len()
            )));
        }
        for payload in payloads.iter().flatten() {
            payload.validate()?;
        }
        Self::build_flat_inner(ids, data, dim, Some(payloads), options)
    }

    fn build_flat_inner(
        ids: &[String],
        data: &[f32],
        dim: usize,
        payloads: Option<&[Option<MetaValue>]>,
        options: IndexOptions,
    ) -> EngineResult<Self> {
        if ids.is_empty() && data.is_empty() {
            return Ok(Engine::new(options));
        }
        if dim == 0 {
            return Err(EngineError::new("vector dimension must be greater than 0"));
        }
        let expected_len = ids
            .len()
            .checked_mul(dim)
            .ok_or_else(|| EngineError::new("batch size overflow"))?;
        if data.len() != expected_len {
            return Err(EngineError::new(format!(
                "flat embedding buffer length mismatch: expected {expected_len}, got {}",
                data.len()
            )));
        }
        if let Some(position) = data.iter().position(|value| !value.is_finite()) {
            let item = position / dim;
            let offset = position % dim;
            let id = ids.get(item).map(String::as_str).unwrap_or("");
            return Err(EngineError::new(format!(
                "vector for id {id:?} has a non-finite value (NaN or infinity) at index {offset}"
            )));
        }
        let mut seen: HashSet<&str> = HashSet::with_capacity(ids.len());
        for id in ids {
            if !seen.insert(id.as_str()) {
                return Err(EngineError::duplicate_id(id));
            }
        }

        Self::build_from_validated_flat(ids, data.to_vec(), dim, payloads, options)
    }

    fn build_from_validated_flat(
        ids: &[String],
        mut flat: Vec<f32>,
        dim: usize,
        payloads: Option<&[Option<MetaValue>]>,
        options: IndexOptions,
    ) -> EngineResult<Self> {
        if options.distance == Distance::Cosine {
            for row in 0..ids.len() {
                simd::normalize_in_place(&mut flat[row * dim..row * dim + dim]);
            }
        }

        let mut id_map = IdMap::with_capacity(ids.len());
        for id in ids {
            id_map.insert_str(id)?;
        }

        let mut meta = MetaStore::new();
        if let Some(metas) = payloads {
            for p in metas {
                meta.push(p.as_ref());
            }
        } else {
            meta.ensure_slots(ids.len());
        }

        let mut engine = Engine::new(options);
        engine.dim = dim;
        engine.ids = id_map;
        engine.meta = meta;
        // Hold `f32` transiently during `train()` so k-means and joint
        // calibration use exact `f32` ground truth before dropping `f32`.
        engine.storage = Storage::F32(VectorStore::from_flat(dim, flat));
        engine.train();
        Ok(engine)
    }

    /// Rebuild from a parsed legacy (`LVD2` / v1) snapshot.
    pub fn from_snapshot(snapshot: Snapshot, options: IndexOptions) -> EngineResult<Self> {
        let dim = snapshot.dim as usize;
        let count = snapshot.count as usize;

        let expected = (count as u64)
            .checked_mul(dim as u64)
            .ok_or_else(|| EngineError::corrupt("count × dim overflow"))?;
        if snapshot.data.len() as u64 != expected {
            return Err(EngineError::corrupt(format!(
                "vector buffer holds {} floats, expected {expected}",
                snapshot.data.len()
            )));
        }
        if snapshot.ids.len() != count {
            return Err(EngineError::corrupt(format!(
                "{} ids for {count} vectors",
                snapshot.ids.len()
            )));
        }
        if count > 0 && dim == 0 {
            return Err(EngineError::corrupt("vectors with zero dimension"));
        }
        if snapshot.data.iter().any(|value| !value.is_finite()) {
            return Err(EngineError::corrupt("vector data contains NaN or infinity"));
        }

        let store = VectorStore::from_flat(dim, snapshot.data);

        let mut engine = Engine::new(options);
        engine.distance = snapshot.distance;
        engine.options.distance = snapshot.distance;
        engine.dim = dim;
        engine.storage = Storage::F32(store);
        engine.ids = IdMap::from_ids(snapshot.ids);
        engine.meta = MetaStore::with_slots(count);
        engine.rows_at_last_train = count;

        let nlist = snapshot.nlist as usize;
        let has_index = nlist > 0 && count > 0 && !snapshot.centroids.is_empty();

        if has_index {
            let centroid_floats = (nlist as u64)
                .checked_mul(dim as u64)
                .ok_or_else(|| EngineError::corrupt("centroid count overflow"))?;
            if snapshot.centroids.len() as u64 != centroid_floats {
                return Err(EngineError::corrupt(format!(
                    "centroid buffer holds {} floats, expected {centroid_floats}",
                    snapshot.centroids.len()
                )));
            }
            if snapshot.centroids.iter().any(|value| !value.is_finite()) {
                return Err(EngineError::corrupt("centroids contain NaN or infinity"));
            }
            if snapshot.lists.len() != nlist {
                return Err(EngineError::corrupt(format!(
                    "{} inverted lists for {nlist} cells",
                    snapshot.lists.len()
                )));
            }

            let lists_valid = lists_cover_rows_once(&snapshot.lists, count);
            let mut ivf = Ivf {
                centroids: snapshot.centroids,
                sq8_centroids: Sq8Store::default(),
                lists: CellLists::from_vecs(snapshot.lists),
                radii: OnceLock::new(),
            };
            ivf.rebuild_sq8_centroids(dim);
            engine.ivf = ivf;

            if !lists_valid {
                engine.assign_all_rows_f32();
            }

            let stored = snapshot.nprobe as usize;
            engine.nprobe = options.nprobe.unwrap_or(stored).clamp(1, nlist);

            match snapshot.pq {
                Some(pq) => {
                    engine.install_pq(pq, snapshot.codes, count)?;
                }
                None => {
                    engine.train_pq();
                    if engine.has_pq() && options.nprobe.is_none() {
                        engine.nprobe = engine.calibrate_f32_nprobe();
                    }
                }
            }

            // If caller requested quantization on a legacy `f32` import,
            // quantize now after adopting the index.
            if matches!(
                options.quantization,
                Quantization::Sq8 | Quantization::RaBitQ4
            ) {
                engine.train();
            }
        } else {
            engine.train();
        }

        if engine.ids.dead() > 0 {
            engine.compact();
        }

        Ok(engine)
    }

    fn install_pq(&mut self, pq: PqSnapshot, codes: Vec<u8>, count: usize) -> EngineResult<()> {
        let m = pq.m as usize;
        let ksub = pq.ksub as usize;
        let subvector_dim = pq.subvector_dim as usize;

        if m == 0 || subvector_dim == 0 || !(1..=256).contains(&ksub) {
            return Err(EngineError::corrupt(format!(
                "PQ shape m={m} ksub={ksub} subvector_dim={subvector_dim} is invalid"
            )));
        }
        if m.checked_mul(subvector_dim) != Some(self.dim) {
            return Err(EngineError::corrupt(format!(
                "PQ covers {m} × {subvector_dim} dimensions, the index has {}",
                self.dim
            )));
        }
        let codebook_len = (m as u64) * (ksub as u64) * (subvector_dim as u64);
        if pq.codebooks.len() as u64 != codebook_len {
            return Err(EngineError::corrupt(format!(
                "PQ codebooks hold {} floats, expected {codebook_len}",
                pq.codebooks.len()
            )));
        }
        if (codes.len() as u64) != (count as u64) * (m as u64) {
            return Err(EngineError::corrupt(format!(
                "PQ code buffer is {} bytes, expected {}",
                codes.len(),
                (count as u64) * (m as u64)
            )));
        }
        if let Some(&code) = codes.iter().find(|&&code| code as usize >= ksub) {
            return Err(EngineError::corrupt(format!(
                "PQ code {code} is outside the {ksub}-entry codebook"
            )));
        }

        self.pq = Pq {
            m,
            ksub,
            subvector_dim,
            codebooks: pq.codebooks,
        };
        self.codes = codes;
        Ok(())
    }

    // -- simple accessors -------------------------------------------------

    #[inline]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn distance(&self) -> Distance {
        self.distance
    }

    #[inline]
    pub fn options(&self) -> IndexOptions {
        self.options
    }

    /// Active storage quantization (`None`, `Sq8`, or `RaBitQ4`).
    #[inline]
    pub fn quantization(&self) -> Quantization {
        self.storage.quantization()
    }

    /// `true` if vector storage is quantized (`Sq8` or `RaBitQ4`).
    #[inline]
    pub fn is_quantized(&self) -> bool {
        !matches!(self.storage, Storage::F32(_))
    }

    /// `true` when default `search()` returns mathematically exact results
    /// (unquantized `f32` storage and either unindexed, `approximate == false`,
    /// or full-cell probe `nprobe >= nlist`).
    #[inline]
    pub fn is_exact_effective(&self) -> bool {
        !self.is_quantized()
            && (!self.options.approximate || self.ivf.is_empty() || self.nprobe >= self.ivf.nlist())
    }

    /// Number of live rows carrying a metadata payload.
    #[inline]
    pub fn payload_count(&self) -> usize {
        self.meta.present_count()
    }

    /// Approximate heap footprint of metadata payloads + lazy field indexes.
    pub fn metadata_bytes(&self) -> usize {
        self.meta.memory_bytes()
    }

    /// Number of lazily indexed metadata field paths currently cached.
    pub fn indexed_fields_count(&self) -> usize {
        self.meta.indexed_fields_count()
    }

    #[inline]
    pub fn dead_rows(&self) -> usize {
        self.ids.dead()
    }

    #[inline]
    pub fn nprobe(&self) -> usize {
        self.nprobe
    }

    pub fn set_nprobe(&mut self, nprobe: usize) {
        let nlist = self.ivf.nlist();
        if nlist == 0 {
            return;
        }
        let nprobe = nprobe.clamp(1, nlist);
        self.nprobe = nprobe;
        self.options.nprobe = Some(nprobe);
        // Explicit nprobe disables adaptive early-stop so the exact cell count
        // requested by the caller is probed.
        self.distance_ratio_alpha = f32::INFINITY;
        self.patience = usize::MAX;
    }

    pub fn set_approximate(&mut self, approximate: bool) {
        self.options.approximate = approximate;
    }

    #[inline]
    pub fn nlist(&self) -> usize {
        self.ivf.nlist()
    }

    #[inline]
    pub fn is_indexed(&self) -> bool {
        !self.ivf.is_empty()
    }

    #[inline]
    pub fn has_pq(&self) -> bool {
        !self.pq.is_empty() && !self.codes.is_empty()
    }

    pub fn contains(&self, id: &str) -> bool {
        self.ids.contains(id)
    }

    /// Rough heap footprint in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.storage.memory_bytes()
            + self.ids.memory_bytes()
            + self.meta.memory_bytes()
            + self.ivf.centroids.len() * 4
            + self.ivf.sq8_centroids.memory_bytes()
            + self.ivf.radii.get().map_or(0, Vec::len) * 4
            + self.ivf.lists.memory_bytes()
            + self.pq.codebooks.len() * 4
            + self.codes.capacity()
    }

    /// Retrieve decoded metadata payload for `id`, if present.
    pub fn get_meta(&self, id: &str) -> Option<MetaValue> {
        let row = self.ids.get(id)?;
        self.meta.get(row)
    }

    /// Set or clear metadata payload for an existing live `id`.
    pub fn set_meta(&mut self, id: &str, value: Option<&MetaValue>) -> EngineResult<()> {
        if let Some(meta) = value {
            meta.validate()?;
        }
        let row = self
            .ids
            .get(id)
            .ok_or_else(|| EngineError::missing_id(id))?;
        self.meta.set(row, value);
        Ok(())
    }

    /// Batch-update metadata payloads for existing live IDs (unknown IDs are
    /// ignored idempotently; all payloads are validated before mutating).
    pub fn set_meta_many(
        &mut self,
        ids: &[String],
        payloads: &[Option<MetaValue>],
    ) -> EngineResult<()> {
        if ids.len() != payloads.len() {
            return Err(EngineError::new(format!(
                "ids and payloads length mismatch: {} vs {}",
                ids.len(),
                payloads.len()
            )));
        }
        for payload in payloads.iter().flatten() {
            payload.validate()?;
        }
        for (id, payload) in ids.iter().zip(payloads.iter()) {
            if let Some(row) = self.ids.get(id) {
                self.meta.set(row, payload.as_ref());
            }
        }
        Ok(())
    }

    // -- mutation ---------------------------------------------------------

    pub fn add(&mut self, id: String, vector: &[f32]) -> EngineResult<()> {
        self.add_with_meta(id, vector, None)
    }

    pub fn add_with_meta(
        &mut self,
        id: String,
        vector: &[f32],
        payload: Option<&MetaValue>,
    ) -> EngineResult<()> {
        validate_vector(&id, vector)?;
        if let Some(meta) = payload {
            meta.validate()?;
        }

        if self.ids.contains(&id) {
            return Err(EngineError::duplicate_id(&id));
        }

        self.init_or_check_dim(vector.len())?;

        self.ids.insert(id)?;
        let prepared = self.prepare_vector_owned(vector);
        self.append_prepared_vector_with_meta(&prepared, payload);

        if self.ivf.is_empty() {
            self.maybe_train();
        } else {
            self.maybe_retrain();
        }

        Ok(())
    }

    pub fn add_many(&mut self, items: &[(String, Embedding)]) -> EngineResult<()> {
        let mut dim = if self.dim == 0 && self.storage.rows() == 0 {
            None
        } else {
            Some(self.dim)
        };
        let mut seen: HashSet<&str> = HashSet::with_capacity(items.len());

        for (id, vector) in items {
            validate_vector(id, vector)?;
            if self.ids.contains(id) || !seen.insert(id.as_str()) {
                return Err(EngineError::duplicate_id(id));
            }
            match dim {
                None => dim = Some(vector.len()),
                Some(expected) if expected != vector.len() => {
                    return Err(EngineError::dimension_mismatch(expected, vector.len()));
                }
                Some(_) => {}
            }
        }

        for (id, vector) in items {
            self.add_with_meta(id.clone(), vector, None)?;
        }
        Ok(())
    }

    pub fn add_many_with_meta(
        &mut self,
        items: &[(String, Embedding, Option<MetaValue>)],
    ) -> EngineResult<()> {
        let mut dim = if self.dim == 0 && self.storage.rows() == 0 {
            None
        } else {
            Some(self.dim)
        };
        let mut seen: HashSet<&str> = HashSet::with_capacity(items.len());

        for (id, vector, payload) in items {
            validate_vector(id, vector)?;
            if let Some(meta) = payload {
                meta.validate()?;
            }
            if self.ids.contains(id) || !seen.insert(id.as_str()) {
                return Err(EngineError::duplicate_id(id));
            }
            match dim {
                None => dim = Some(vector.len()),
                Some(expected) if expected != vector.len() => {
                    return Err(EngineError::dimension_mismatch(expected, vector.len()));
                }
                Some(_) => {}
            }
        }

        for (id, vector, payload) in items {
            self.add_with_meta(id.clone(), vector, payload.as_ref())?;
        }
        Ok(())
    }

    pub fn add_flat(&mut self, ids: &[String], data: &[f32], dim: usize) -> EngineResult<()> {
        if ids.is_empty() && data.is_empty() {
            return Ok(());
        }
        if dim == 0 {
            return Err(EngineError::new("vector dimension must be greater than 0"));
        }
        let expected_len = ids
            .len()
            .checked_mul(dim)
            .ok_or_else(|| EngineError::new("batch size overflow"))?;
        if data.len() != expected_len {
            return Err(EngineError::new(format!(
                "flat embedding buffer length mismatch: expected {expected_len}, got {}",
                data.len()
            )));
        }
        if (self.dim > 0 || self.storage.rows() > 0) && dim != self.dim {
            return Err(EngineError::dimension_mismatch(self.dim, dim));
        }
        if let Some(position) = data.iter().position(|value| !value.is_finite()) {
            let item = position / dim;
            let offset = position % dim;
            let id = ids.get(item).map(String::as_str).unwrap_or("");
            return Err(EngineError::new(format!(
                "vector for id {id:?} has a non-finite value (NaN or infinity) at index {offset}"
            )));
        }

        let mut seen: HashSet<&str> = HashSet::with_capacity(ids.len());
        for id in ids {
            if self.ids.contains(id) || !seen.insert(id.as_str()) {
                return Err(EngineError::duplicate_id(id));
            }
        }

        self.init_or_check_dim(dim)?;

        for (idx, id) in ids.iter().enumerate() {
            let start = idx * dim;
            let Some(vector) = data.get(start..start + dim) else {
                return Err(EngineError::new("flat embedding buffer out of bounds"));
            };
            self.ids.insert_str(id)?;
            let prepared = self.prepare_vector_owned(vector);
            self.append_prepared_vector(&prepared);
        }

        if self.ivf.is_empty() {
            self.maybe_train();
        } else {
            self.maybe_retrain();
        }

        Ok(())
    }

    pub fn upsert(&mut self, id: String, vector: &[f32]) -> EngineResult<()> {
        self.upsert_with_meta(id, vector, None)
    }

    pub fn upsert_with_meta(
        &mut self,
        id: String,
        vector: &[f32],
        payload: Option<&MetaValue>,
    ) -> EngineResult<()> {
        validate_vector(&id, vector)?;
        if let Some(meta) = payload {
            meta.validate()?;
        }
        self.init_or_check_dim(vector.len())?;

        let replaced = if let Ok(old_row) = self.ids.remove(&id) {
            self.meta.clear_row(old_row as usize);
            true
        } else {
            false
        };
        self.ids.insert(id)?;
        let prepared = self.prepare_vector_owned(vector);
        self.append_prepared_vector_with_meta(&prepared, payload);

        if self.ivf.is_empty() {
            self.maybe_train();
        } else {
            self.maybe_retrain();
        }

        if replaced {
            self.maybe_compact();
        }

        Ok(())
    }

    pub fn upsert_many(&mut self, items: &[(String, Embedding)]) -> EngineResult<()> {
        if items.is_empty() {
            return Ok(());
        }

        let mut dim = if self.dim == 0 && self.storage.rows() == 0 {
            None
        } else {
            Some(self.dim)
        };
        let mut last_index: HashMap<&str, usize> = HashMap::with_capacity(items.len());

        for (idx, (id, vector)) in items.iter().enumerate() {
            validate_vector(id, vector)?;
            match dim {
                None => dim = Some(vector.len()),
                Some(expected) if expected != vector.len() => {
                    return Err(EngineError::dimension_mismatch(expected, vector.len()));
                }
                Some(_) => {}
            }
            last_index.insert(id.as_str(), idx);
        }

        if let Some(expected_dim) = dim {
            self.init_or_check_dim(expected_dim)?;
        }

        let mut replaced_any = false;
        for (idx, (id, vector)) in items.iter().enumerate() {
            if last_index.get(id.as_str()).copied() != Some(idx) {
                continue;
            }
            if let Ok(old_row) = self.ids.remove(id) {
                self.meta.clear_row(old_row as usize);
                replaced_any = true;
            }
            self.ids.insert(id.clone())?;
            let prepared = self.prepare_vector_owned(vector);
            self.append_prepared_vector(&prepared);
        }

        if replaced_any {
            self.maybe_compact();
        }
        if self.ivf.is_empty() {
            self.maybe_train();
        } else {
            self.maybe_retrain();
        }

        Ok(())
    }

    pub fn upsert_many_with_meta(
        &mut self,
        items: &[(String, Embedding, Option<MetaValue>)],
    ) -> EngineResult<()> {
        if items.is_empty() {
            return Ok(());
        }

        let mut dim = if self.dim == 0 && self.storage.rows() == 0 {
            None
        } else {
            Some(self.dim)
        };
        let mut last_index: HashMap<&str, usize> = HashMap::with_capacity(items.len());

        for (idx, (id, vector, payload)) in items.iter().enumerate() {
            validate_vector(id, vector)?;
            if let Some(meta) = payload {
                meta.validate()?;
            }
            match dim {
                None => dim = Some(vector.len()),
                Some(expected) if expected != vector.len() => {
                    return Err(EngineError::dimension_mismatch(expected, vector.len()));
                }
                Some(_) => {}
            }
            last_index.insert(id.as_str(), idx);
        }

        if let Some(expected_dim) = dim {
            self.init_or_check_dim(expected_dim)?;
        }

        let mut replaced_any = false;
        for (idx, (id, vector, payload)) in items.iter().enumerate() {
            if last_index.get(id.as_str()).copied() != Some(idx) {
                continue;
            }
            if let Ok(old_row) = self.ids.remove(id) {
                self.meta.clear_row(old_row as usize);
                replaced_any = true;
            }
            self.ids.insert(id.clone())?;
            let prepared = self.prepare_vector_owned(vector);
            self.append_prepared_vector_with_meta(&prepared, payload.as_ref());
        }

        if replaced_any {
            self.maybe_compact();
        }
        if self.ivf.is_empty() {
            self.maybe_train();
        } else {
            self.maybe_retrain();
        }

        Ok(())
    }

    pub fn upsert_flat(&mut self, ids: &[String], data: &[f32], dim: usize) -> EngineResult<()> {
        self.upsert_flat_inner(ids, data, dim, None)
    }

    pub fn upsert_flat_with_meta(
        &mut self,
        ids: &[String],
        data: &[f32],
        dim: usize,
        payloads: &[Option<MetaValue>],
    ) -> EngineResult<()> {
        if payloads.len() != ids.len() {
            return Err(EngineError::new(format!(
                "payloads and ids length mismatch: {} vs {}",
                payloads.len(),
                ids.len()
            )));
        }
        for payload in payloads.iter().flatten() {
            payload.validate()?;
        }
        self.upsert_flat_inner(ids, data, dim, Some(payloads))
    }

    fn upsert_flat_inner(
        &mut self,
        ids: &[String],
        data: &[f32],
        dim: usize,
        payloads: Option<&[Option<MetaValue>]>,
    ) -> EngineResult<()> {
        if ids.is_empty() && data.is_empty() {
            return Ok(());
        }
        if dim == 0 {
            return Err(EngineError::new("vector dimension must be greater than 0"));
        }
        let expected_len = ids
            .len()
            .checked_mul(dim)
            .ok_or_else(|| EngineError::new("batch size overflow"))?;
        if data.len() != expected_len {
            return Err(EngineError::new(format!(
                "flat embedding buffer length mismatch: expected {expected_len}, got {}",
                data.len()
            )));
        }
        if (self.dim > 0 || self.storage.rows() > 0) && dim != self.dim {
            return Err(EngineError::dimension_mismatch(self.dim, dim));
        }
        if let Some(position) = data.iter().position(|value| !value.is_finite()) {
            let item = position / dim;
            let offset = position % dim;
            let id = ids.get(item).map(String::as_str).unwrap_or("");
            return Err(EngineError::new(format!(
                "vector for id {id:?} has a non-finite value (NaN or infinity) at index {offset}"
            )));
        }

        let mut last_index: HashMap<&str, usize> = HashMap::with_capacity(ids.len());
        for (idx, id) in ids.iter().enumerate() {
            last_index.insert(id.as_str(), idx);
        }

        self.init_or_check_dim(dim)?;

        let mut replaced_any = false;
        for (idx, id) in ids.iter().enumerate() {
            if last_index.get(id.as_str()).copied() != Some(idx) {
                continue;
            }
            let start = idx * dim;
            let Some(vector) = data.get(start..start + dim) else {
                return Err(EngineError::new("flat embedding buffer out of bounds"));
            };
            if let Ok(old_row) = self.ids.remove(id) {
                self.meta.clear_row(old_row as usize);
                replaced_any = true;
            }
            self.ids.insert(id.clone())?;
            let prepared = self.prepare_vector_owned(vector);
            let meta = payloads.and_then(|p| p.get(idx)).and_then(Option::as_ref);
            self.append_prepared_vector_with_meta(&prepared, meta);
        }

        if replaced_any {
            self.maybe_compact();
        }
        if self.ivf.is_empty() {
            self.maybe_train();
        } else {
            self.maybe_retrain();
        }

        Ok(())
    }

    pub fn remove(&mut self, ids: &[String]) -> EngineResult<()> {
        let mut removed_any = false;
        for id in ids {
            if let Ok(old_row) = self.ids.remove(id) {
                self.meta.clear_row(old_row as usize);
                removed_any = true;
            }
        }

        if !removed_any {
            return Ok(());
        }

        if self.ids.is_empty() {
            self.reset();
            return Ok(());
        }

        self.maybe_compact();
        Ok(())
    }

    pub fn clear(&mut self) {
        self.reset();
    }

    fn reset(&mut self) {
        self.storage = match self.options.quantization {
            Quantization::None | Quantization::Auto => Storage::F32(VectorStore::new(0)),
            Quantization::Sq8 => Storage::Sq8(Sq8Storage::new(0, self.options.seed)),
            Quantization::RaBitQ4 => Storage::RaBitQ4(RaBitQStorage::new(0, self.options.seed)),
        };
        self.ids.clear();
        self.meta.clear();
        self.ivf = Ivf::default();
        self.pq = Pq::default();
        self.codes.clear();
        self.dim = 0;
        self.nprobe = 0;
        self.rerank_m = DEFAULT_RABITQ_RERANK_M;
        self.distance_ratio_alpha = f32::INFINITY;
        self.patience = usize::MAX;
        self.rows_at_last_train = 0;
    }

    fn init_or_check_dim(&mut self, dim: usize) -> EngineResult<()> {
        if self.dim == 0 && self.storage.rows() == 0 {
            self.dim = dim;
            self.storage = match self.options.quantization {
                Quantization::None | Quantization::Auto => Storage::F32(VectorStore::new(dim)),
                Quantization::Sq8 => Storage::Sq8(Sq8Storage::new(dim, self.options.seed)),
                Quantization::RaBitQ4 => {
                    Storage::RaBitQ4(RaBitQStorage::new(dim, self.options.seed))
                }
            };
            Ok(())
        } else if dim != self.dim {
            Err(EngineError::dimension_mismatch(self.dim, dim))
        } else {
            Ok(())
        }
    }

    fn prepare_vector_owned(&self, vector: &[f32]) -> Vec<f32> {
        let mut prepared = vector.to_vec();
        if self.distance == Distance::Cosine {
            simd::normalize_in_place(&mut prepared);
        }
        prepared
    }

    /// Append one already-prepared vector into the active storage and (if
    /// indexed) into its nearest IVF cell.
    fn append_prepared_vector(&mut self, prepared: &[f32]) {
        self.append_prepared_vector_with_meta(prepared, None);
    }

    fn append_prepared_vector_with_meta(&mut self, prepared: &[f32], payload: Option<&MetaValue>) {
        self.meta.push(payload);
        let dim = self.dim;
        let has_ivf = !self.ivf.is_empty();

        match &mut self.storage {
            Storage::F32(store) => {
                let row = store.push(prepared);
                if has_ivf {
                    let (cell, dist_sq) = self.ivf.nearest_centroid(prepared, dim);
                    self.ivf.lists.push_overflow(cell, row as u32);
                    self.ivf.widen(cell, dist_sq);
                    self.encode_pq_row(row, cell, prepared);
                }
            }
            Storage::Sq8(sq8) => {
                if !has_ivf {
                    let mut rot = prepared.to_vec();
                    sq8.rotator.rotate_in_place(&mut rot);
                    sq8.store.push(&rot);
                } else {
                    let (cell, dist_sq) = self.ivf.nearest_centroid(prepared, dim);
                    let centroid = self.ivf.centroid(cell, dim);
                    let mut res = Vec::with_capacity(dim);
                    let mut dot_rc = 0.0f32;
                    for i in 0..dim {
                        let r = prepared[i] - centroid.get(i).copied().unwrap_or(0.0);
                        res.push(r);
                        dot_rc += r * centroid.get(i).copied().unwrap_or(0.0);
                    }
                    let f_add = match self.distance {
                        Distance::Euclidean => simd::norm_sq(&res),
                        Distance::Cosine | Distance::DotProduct => -dot_rc,
                    };
                    sq8.rotator.rotate_in_place(&mut res);
                    let row = sq8.store.push_with_f_add(&res, f_add);
                    self.ivf.lists.push_overflow(cell, row as u32);
                    self.ivf.widen(cell, dist_sq);
                }
            }
            Storage::RaBitQ4(rq) => {
                let row = rq.slots as u32;
                rq.slots += 1;
                let mut scratch_rot = Vec::with_capacity(dim);
                let mut scratch_codes = Vec::with_capacity(dim);

                if !has_ivf {
                    rq.flat.push_vector(
                        row,
                        prepared,
                        &[],
                        &rq.rotator,
                        self.distance,
                        &mut scratch_rot,
                        &mut scratch_codes,
                    );
                } else {
                    let (cell, dist_sq) = self.ivf.nearest_centroid(prepared, dim);
                    let centroid = self.ivf.centroid(cell, dim);
                    if let Some(cell_list) = rq.cells.get_mut(cell) {
                        cell_list.push_vector(
                            row,
                            prepared,
                            centroid,
                            &rq.rotator,
                            self.distance,
                            &mut scratch_rot,
                            &mut scratch_codes,
                        );
                    }
                    self.ivf.lists.push_overflow(cell, row);
                    self.ivf.widen(cell, dist_sq);
                }
            }
        }
    }

    /// Force compaction, regardless of the tombstone ratio.
    pub fn compact(&mut self) {
        if self.ids.dead() == 0 {
            return;
        }

        let slots = self.storage.rows();

        // Special cell-contiguous compaction for indexed RaBitQ4 so every cell
        // returns to 100% contiguous `(base_row, contig_len)` with zero overflow.
        if let Storage::RaBitQ4(rq) = &mut self.storage
            && !self.ivf.is_empty()
        {
            let mut mapping: Vec<Option<u32>> = vec![None; slots];
            let mut keep: Vec<u32> = Vec::with_capacity(self.ids.len());
            let mut next = 0u32;
            let mut new_ranges = Vec::with_capacity(rq.cells.len());

            for cell_list in &rq.cells {
                let start = next;
                for local in 0..cell_list.len() {
                    let old = cell_list.row_at(local);
                    if self.ids.is_live(old)
                        && let Some(slot) = mapping.get_mut(old as usize)
                    {
                        *slot = Some(next);
                        keep.push(old);
                        next += 1;
                    }
                }
                new_ranges.push((start, next - start));
            }

            self.ids.compact(&mapping);
            self.meta.retain_rows(&keep);
            for cell_list in &mut rq.cells {
                *cell_list =
                    cell_list.compact_with(|old| mapping.get(old as usize).copied().flatten());
            }
            rq.slots = next as usize;
            self.ivf.lists = CellLists::from_ranges(new_ranges);

            let removed = slots.saturating_sub(next as usize);
            self.rows_at_last_train = self.rows_at_last_train.saturating_sub(removed);
            return;
        }

        let mut mapping: Vec<Option<u32>> = vec![None; slots];
        let mut next = 0u32;
        for (row, slot) in mapping.iter_mut().enumerate() {
            if self.ids.is_live(row as u32) {
                *slot = Some(next);
                next += 1;
            }
        }

        self.ids.compact(&mapping);

        let keep: Vec<u32> = (0..slots as u32)
            .filter(|row| mapping[*row as usize].is_some())
            .collect();

        self.meta.retain_rows(&keep);

        match &mut self.storage {
            Storage::F32(store) => store.retain_rows(&keep),
            Storage::Sq8(sq8) => sq8.store.retain_rows(&keep),
            Storage::RaBitQ4(rq) => {
                rq.flat = rq
                    .flat
                    .compact_with(|old| mapping.get(old as usize).copied().flatten());
                rq.slots = keep.len();
            }
        }

        if !self.pq.is_empty() {
            let m = self.pq.m;
            let mut codes = Vec::with_capacity(keep.len() * m);
            for &old_row in &keep {
                let start = old_row as usize * m;
                if let Some(slice) = self.codes.get(start..start + m) {
                    codes.extend_from_slice(slice);
                } else {
                    codes.resize(codes.len() + m, 0);
                }
            }
            self.codes = codes;
        }

        self.ivf.lists.compact(&mapping);

        let removed = slots.saturating_sub(keep.len());
        self.rows_at_last_train = self.rows_at_last_train.saturating_sub(removed);
    }

    // -- search -----------------------------------------------------------

    pub fn search(&self, query: &[f32], k: usize) -> EngineResult<SearchOutcome> {
        self.validate_query(query)?;

        let k = k.min(self.len());
        if k == 0 || self.dim == 0 {
            return Ok(SearchOutcome {
                exact: true,
                ..SearchOutcome::default()
            });
        }

        let prepared = self.prepare_query(query);
        Ok(self.search_prepared(&prepared, k))
    }

    pub fn search_in_place(&self, query: &mut [f32], k: usize) -> EngineResult<SearchOutcome> {
        self.validate_query(query)?;

        let k = k.min(self.len());
        if k == 0 || self.dim == 0 {
            return Ok(SearchOutcome {
                exact: true,
                ..SearchOutcome::default()
            });
        }

        if self.distance == Distance::Cosine {
            simd::normalize_in_place(query);
        }
        Ok(self.search_prepared(query, k))
    }

    fn search_prepared(&self, prepared: &[f32], k: usize) -> SearchOutcome {
        if self.ivf.is_empty() {
            return self.search_flat(prepared, k);
        }
        if self.options.approximate {
            let nprobe = self.effective_nprobe(k);
            // For exact f32 with full probe, the pruned search is both exact and
            // at least as fast. For quantized storage, keep the quantized path.
            if matches!(self.storage, Storage::F32(_)) && nprobe >= self.ivf.nlist() {
                return self.search_pruned_f32(prepared, k);
            }
            return self.search_approximate(prepared, k);
        }
        match &self.storage {
            Storage::F32(_) => self.search_pruned_f32(prepared, k),
            Storage::Sq8(_) => self.search_sq8_full(prepared, k),
            Storage::RaBitQ4(_) => self.search_rabitq4_full(prepared, k),
        }
    }

    pub fn search_exact(&self, query: &[f32], k: usize) -> EngineResult<SearchOutcome> {
        self.validate_query(query)?;

        let k = k.min(self.len());
        if k == 0 || self.dim == 0 {
            return Ok(SearchOutcome {
                exact: true,
                ..SearchOutcome::default()
            });
        }

        let prepared = self.prepare_query(query);
        Ok(self.search_exact_prepared(&prepared, k))
    }

    pub fn search_exact_in_place(
        &self,
        query: &mut [f32],
        k: usize,
    ) -> EngineResult<SearchOutcome> {
        self.validate_query(query)?;

        let k = k.min(self.len());
        if k == 0 || self.dim == 0 {
            return Ok(SearchOutcome {
                exact: true,
                ..SearchOutcome::default()
            });
        }

        if self.distance == Distance::Cosine {
            simd::normalize_in_place(query);
        }
        Ok(self.search_exact_prepared(query, k))
    }

    fn search_exact_prepared(&self, prepared: &[f32], k: usize) -> SearchOutcome {
        match &self.storage {
            Storage::F32(_) => self.search_flat(prepared, k),
            Storage::Sq8(_) => self.search_sq8_full(prepared, k),
            Storage::RaBitQ4(_) => self.search_rabitq4_full(prepared, k),
        }
    }

    // -- filtered search (Three-Regime Cost-Based Pushdown) ---------------

    pub fn search_filtered(
        &self,
        query: &[f32],
        k: usize,
        filter: &CompiledFilter,
    ) -> EngineResult<SearchOutcome> {
        self.validate_query(query)?;
        let prepared = self.prepare_query(query);
        Ok(self.search_filtered_prepared(&prepared, k, filter, false))
    }

    pub fn search_filtered_in_place(
        &self,
        query: &mut [f32],
        k: usize,
        filter: &CompiledFilter,
    ) -> EngineResult<SearchOutcome> {
        self.validate_query(query)?;
        if self.distance == Distance::Cosine {
            simd::normalize_in_place(query);
        }
        Ok(self.search_filtered_prepared(query, k, filter, false))
    }

    pub fn search_exact_filtered(
        &self,
        query: &[f32],
        k: usize,
        filter: &CompiledFilter,
    ) -> EngineResult<SearchOutcome> {
        self.validate_query(query)?;
        let prepared = self.prepare_query(query);
        Ok(self.search_filtered_prepared(&prepared, k, filter, true))
    }

    pub fn search_exact_filtered_in_place(
        &self,
        query: &mut [f32],
        k: usize,
        filter: &CompiledFilter,
    ) -> EngineResult<SearchOutcome> {
        self.validate_query(query)?;
        if self.distance == Distance::Cosine {
            simd::normalize_in_place(query);
        }
        Ok(self.search_filtered_prepared(query, k, filter, true))
    }

    fn search_filtered_prepared(
        &self,
        prepared: &[f32],
        k: usize,
        filter: &CompiledFilter,
        force_exact: bool,
    ) -> SearchOutcome {
        let live = self.len();
        if live == 0 || self.dim == 0 || filter.is_match_none() {
            return SearchOutcome {
                exact: true,
                total_matched: Some(0),
                ..SearchOutcome::default()
            };
        }

        // Fast-path unfiltered `{}` / `$and: []` directly into normal search.
        if filter.is_match_all() {
            let k_clamped = k.min(live);
            if k_clamped == 0 {
                return SearchOutcome {
                    exact: true,
                    total_matched: Some(live),
                    ..SearchOutcome::default()
                };
            }
            let mut out = if force_exact {
                self.search_exact_prepared(prepared, k_clamped)
            } else {
                self.search_prepared(prepared, k_clamped)
            };
            out.total_matched = Some(live);
            return out;
        }

        let (mask, matched) = filter::evaluate(filter, &self.meta, self.ids.live_bits());
        if matched == 0 || k == 0 {
            return SearchOutcome {
                exact: true,
                total_matched: Some(matched),
                ..SearchOutcome::default()
            };
        }

        let k = k.min(matched);
        let selectivity = matched as f64 / live.max(1) as f64;
        let nlist = self.ivf.nlist();
        let exact_scan_limit = self.options.ivf_threshold.max(nlist.saturating_mul(4));

        // Force-exact path: Regime A (direct masked scan) or Regime B (pruned F32).
        if force_exact {
            if !self.ivf.is_empty()
                && matches!(self.storage, Storage::F32(_))
                && matched > exact_scan_limit
            {
                return self.search_pruned_f32_masked(prepared, k, &mask, matched);
            }
            return self.search_masked_scan(prepared, k, &mask, matched);
        }

        // Regime A: Exact Bitset Scan when unindexed, below scan threshold, or
        // high selectivity (<= 5% and <= 16,384 matching rows) — eliminates recall
        // collapse at low selectivity.
        if self.ivf.is_empty()
            || matched <= exact_scan_limit
            || (selectivity <= 0.05 && matched <= 16_384)
        {
            return self.search_masked_scan(prepared, k, &mask, matched);
        }

        // Regime B: Exact Pruned Filtered Scan when approximate == false.
        if !self.options.approximate {
            if matches!(self.storage, Storage::F32(_)) {
                return self.search_pruned_f32_masked(prepared, k, &mask, matched);
            }
            return self.search_masked_scan(prepared, k, &mask, matched);
        }

        // Regime C: Selectivity-Compensated Pre-Filtered IVF.
        let k_eff = ((k as f64) / selectivity).ceil() as usize;
        let nprobe_f = self.effective_nprobe(k_eff);
        if nlist <= 2 || nprobe_f >= nlist / 2 {
            if matches!(self.storage, Storage::F32(_)) {
                return self.search_pruned_f32_masked(prepared, k, &mask, matched);
            }
            return self.search_masked_scan(prepared, k, &mask, matched);
        }

        let mut cell_scores = self.cell_scores(prepared);
        let nprobe = nprobe_f.clamp(1, nlist);
        if nprobe < cell_scores.len() {
            cell_scores.select_nth_unstable_by(nprobe - 1, cmp_cell);
            cell_scores.truncate(nprobe);
        }
        cell_scores.sort_unstable_by(cmp_cell);

        let rerank_m = self.effective_rerank_m(k);
        let probe = self.probe_ranked_cells_masked(prepared, k, &cell_scores, rerank_m, &mask);

        // Recall Guard: if probed cells yielded fewer than `min(k, matched)`
        // matching rows (e.g. filter correlated with distant clusters), fall
        // back immediately to Regime A exact bitset scan over `mask`.
        if probe.top.len() < k {
            let mut fallback = self.search_masked_scan(prepared, k, &mask, matched);
            fallback.candidates_scored += probe.scored;
            return fallback;
        }

        SearchOutcome {
            neighbors: self.collect(&probe.top),
            candidates_scored: probe.scored,
            rescored: probe.rescored,
            cells_probed: probe.cells,
            exact: false,
            total_matched: Some(matched),
        }
    }

    /// Regime A: scan only rows present in `mask` across `F32`, `Sq8`, or `RaBitQ4`.
    fn search_masked_scan(
        &self,
        query: &[f32],
        k: usize,
        mask: &RowBitset,
        matched: usize,
    ) -> SearchOutcome {
        match &self.storage {
            Storage::F32(store) => {
                let mut top = TopCollector::new(k);
                let mut scored = 0usize;
                let mut batch = [0u32; 4];
                let mut batch_len = 0usize;

                for row in mask.iter_ones() {
                    batch[batch_len] = row;
                    batch_len += 1;
                    if batch_len == 4 {
                        let s4 = score_f32_rows_4(
                            store,
                            self.distance,
                            batch[0] as usize,
                            batch[1] as usize,
                            batch[2] as usize,
                            batch[3] as usize,
                            query,
                        );
                        top.push(s4[0], batch[0]);
                        top.push(s4[1], batch[1]);
                        top.push(s4[2], batch[2]);
                        top.push(s4[3], batch[3]);
                        scored += 4;
                        batch_len = 0;
                    }
                }
                for &row in &batch[..batch_len] {
                    top.push(
                        score_f32_row(store, self.distance, row as usize, query),
                        row,
                    );
                    scored += 1;
                }

                let sorted = top.into_sorted_vec();
                SearchOutcome {
                    neighbors: self.collect(&sorted),
                    candidates_scored: scored,
                    rescored: 0,
                    cells_probed: 0,
                    exact: true,
                    total_matched: Some(matched),
                }
            }
            Storage::Sq8(sq8) => {
                let mut q_rot = query.to_vec();
                sq8.rotator.rotate_in_place(&mut q_rot);
                let mut top = TopCollector::new(k);
                let mut scored = 0usize;

                if self.ivf.is_empty() {
                    let sq = Sq8Query::from_f32(&q_rot);
                    let store = &sq8.store;
                    let mut batch = [0u32; 4];
                    let mut batch_len = 0usize;
                    for row in mask.iter_ones() {
                        batch[batch_len] = row;
                        batch_len += 1;
                        if batch_len == 4 {
                            let s4 = store.score_rows_4(
                                batch[0] as usize,
                                batch[1] as usize,
                                batch[2] as usize,
                                batch[3] as usize,
                                &sq,
                                self.distance,
                            );
                            top.push(s4[0], batch[0]);
                            top.push(s4[1], batch[1]);
                            top.push(s4[2], batch[2]);
                            top.push(s4[3], batch[3]);
                            scored += 4;
                            batch_len = 0;
                        }
                    }
                    for &row in &batch[..batch_len] {
                        top.push(store.score_row(row as usize, &sq, self.distance), row);
                        scored += 1;
                    }
                    let sorted = top.into_sorted_vec();
                    return SearchOutcome {
                        neighbors: self.collect(&sorted),
                        candidates_scored: scored,
                        rescored: 0,
                        cells_probed: 0,
                        exact: false,
                        total_matched: Some(matched),
                    };
                }

                // Indexed residual SQ8: only build cell query for cells containing >=1 masked row.
                let nlist = self.ivf.nlist();
                let mut scratch = Vec::with_capacity(self.dim);
                let mut cell_rows: Vec<u32> = Vec::new();
                let mut cells_touched = 0usize;
                for cell in 0..nlist {
                    if self.ivf.lists.cell_len(cell) == 0 {
                        continue;
                    }
                    cell_rows.clear();
                    self.ivf.lists.for_each_row(cell, |row| {
                        if mask.contains(row as usize) {
                            cell_rows.push(row);
                        }
                    });
                    if cell_rows.is_empty() {
                        continue;
                    }
                    cells_touched += 1;
                    scored += self.score_rows_sq8_residual(
                        sq8,
                        cell,
                        &q_rot,
                        &cell_rows,
                        &mut scratch,
                        &mut top,
                    );
                }
                let sorted = top.into_sorted_vec();
                SearchOutcome {
                    neighbors: self.collect(&sorted),
                    candidates_scored: scored,
                    rescored: 0,
                    cells_probed: cells_touched,
                    exact: false,
                    total_matched: Some(matched),
                }
            }
            Storage::RaBitQ4(rq) => {
                let mut q_rot = query.to_vec();
                rq.rotator.rotate_in_place(&mut q_rot);
                let mut scratch = Vec::with_capacity(self.dim);
                let mut top = TopCollector::new(k);
                let mut scored = 0usize;

                if self.ivf.is_empty() {
                    let q = RaBitQQuery::build_stage_b_from_rotated(
                        &q_rot,
                        &[],
                        self.distance,
                        &mut scratch,
                    );
                    for local in 0..rq.flat.len() {
                        let row = rq.flat.row_at(local);
                        if !mask.contains(row as usize) {
                            continue;
                        }
                        scored += 1;
                        top.push(rq.flat.score_4bit(local, &q, self.distance), row);
                    }
                    let sorted = top.into_sorted_vec();
                    return SearchOutcome {
                        neighbors: self.collect(&sorted),
                        candidates_scored: scored,
                        rescored: scored,
                        cells_probed: 0,
                        exact: false,
                        total_matched: Some(matched),
                    };
                }

                let mut cells_touched = 0usize;
                for (cell, cell_list) in rq.cells.iter().enumerate() {
                    if cell_list.is_empty() {
                        continue;
                    }
                    let mut cell_q: Option<RaBitQQuery> = None;
                    for local in 0..cell_list.len() {
                        let row = cell_list.row_at(local);
                        if !mask.contains(row as usize) {
                            continue;
                        }
                        let q = cell_q.get_or_insert_with(|| {
                            cells_touched += 1;
                            let rot_c = rq.rot_centroid(cell, self.dim);
                            RaBitQQuery::build_stage_b_from_rotated(
                                &q_rot,
                                rot_c,
                                self.distance,
                                &mut scratch,
                            )
                        });
                        scored += 1;
                        top.push(cell_list.score_4bit(local, q, self.distance), row);
                    }
                }
                let sorted = top.into_sorted_vec();
                SearchOutcome {
                    neighbors: self.collect(&sorted),
                    candidates_scored: scored,
                    rescored: scored,
                    cells_probed: cells_touched,
                    exact: false,
                    total_matched: Some(matched),
                }
            }
        }
    }

    /// Regime B: exact triangle-inequality pruned search over `F32` skipping
    /// rows not in `mask`.
    fn search_pruned_f32_masked(
        &self,
        query: &[f32],
        k: usize,
        mask: &RowBitset,
        matched: usize,
    ) -> SearchOutcome {
        let Storage::F32(store) = &self.storage else {
            return self.search_masked_scan(query, k, mask, matched);
        };
        let query_norm = if self.distance == Distance::DotProduct {
            simd::norm_sq(query).sqrt()
        } else {
            0.0
        };
        let radii = self.ensure_radii();

        let mut order: Vec<(f32, f32, u32)> = (0..self.ivf.nlist())
            .map(|cell| {
                let (bound, closeness) = self.cell_bound(query, query_norm, radii, cell);
                (bound, closeness, cell as u32)
            })
            .collect();
        order.sort_unstable_by(|a, b| cmp_score(a.0, b.0).then(cmp_score(a.1, b.1)));

        let mut top = TopCollector::new(k);
        let mut scored = 0usize;
        let mut probed = 0usize;
        let is_euclidean = self.distance == Distance::Euclidean;

        for &(bound, _, cell) in &order {
            if let Some(worst) = top.worst_score() {
                let worst_bound = if is_euclidean { worst.sqrt() } else { worst };
                if bound > worst_bound {
                    break;
                }
            }

            probed += 1;
            scored += self.score_cell_f32_masked(store, cell as usize, query, mask, &mut top);
        }

        let sorted = top.into_sorted_vec();
        SearchOutcome {
            neighbors: self.collect(&sorted),
            candidates_scored: scored,
            rescored: 0,
            cells_probed: probed,
            exact: true,
            total_matched: Some(matched),
        }
    }

    fn score_cell_f32_masked(
        &self,
        store: &VectorStore,
        cell: usize,
        query: &[f32],
        mask: &RowBitset,
        top: &mut TopCollector,
    ) -> usize {
        let mut scored = 0usize;
        let mut batch = [0u32; 4];
        let mut batch_len = 0usize;

        self.ivf.lists.for_each_row(cell, |row| {
            if !mask.contains(row as usize) {
                return;
            }
            batch[batch_len] = row;
            batch_len += 1;
            if batch_len == 4 {
                let s4 = score_f32_rows_4(
                    store,
                    self.distance,
                    batch[0] as usize,
                    batch[1] as usize,
                    batch[2] as usize,
                    batch[3] as usize,
                    query,
                );
                top.push(s4[0], batch[0]);
                top.push(s4[1], batch[1]);
                top.push(s4[2], batch[2]);
                top.push(s4[3], batch[3]);
                scored += 4;
                batch_len = 0;
            }
        });

        for &row in &batch[..batch_len] {
            top.push(
                score_f32_row(store, self.distance, row as usize, query),
                row,
            );
            scored += 1;
        }
        scored
    }

    fn score_rows_sq8_residual(
        &self,
        sq8: &Sq8Storage,
        cell: usize,
        q_rot: &[f32],
        rows: &[u32],
        scratch: &mut Vec<f32>,
        top: &mut TopCollector,
    ) -> usize {
        let store = &sq8.store;
        let rot_c = sq8.rot_centroid(cell, self.dim);
        scratch.clear();
        scratch.reserve(self.dim);
        for (&qv, &cv) in q_rot.iter().zip(rot_c.iter()) {
            scratch.push(qv - cv);
        }
        let (g_add, dot_coeff) = match self.distance {
            Distance::Euclidean => (simd::norm_sq(scratch), -2.0f32),
            Distance::Cosine => (1.0 - simd::dot(rot_c, q_rot), -1.0f32),
            Distance::DotProduct => (-simd::dot(rot_c, q_rot), -1.0f32),
        };
        let sq = Sq8Query::from_f32(scratch);

        let (chunks, rest) = rows.as_chunks::<4>();
        for &[r0, r1, r2, r3] in chunks {
            let s4 = store.score_residual_rows_4(
                r0 as usize,
                r1 as usize,
                r2 as usize,
                r3 as usize,
                &sq,
                g_add,
                dot_coeff,
                self.distance,
            );
            top.push(s4[0], r0);
            top.push(s4[1], r1);
            top.push(s4[2], r2);
            top.push(s4[3], r3);
        }
        for &row in rest {
            top.push(
                store.score_residual_row(row as usize, &sq, g_add, dot_coeff, self.distance),
                row,
            );
        }
        rows.len()
    }

    /// Regime C probe: pre-filtered IVF over `ranked_cells`, checking
    /// `mask.contains(row)` BEFORE distance computation and collector insertion.
    fn probe_ranked_cells_masked(
        &self,
        query: &[f32],
        k: usize,
        ranked_cells: &[(f32, u32)],
        rerank_m: usize,
        mask: &RowBitset,
    ) -> Probe {
        match &self.storage {
            Storage::RaBitQ4(rq) => {
                let budget = rerank_m.max(k.saturating_mul(RABITQ_RERANK_PER_K)).max(64);
                let mut q_rot = query.to_vec();
                rq.rotator.rotate_in_place(&mut q_rot);
                let mut scratch = Vec::with_capacity(self.dim);

                // Count matching candidates across probed cells; if they fit
                // within Stage B's budget, skip Stage A LUT/FastScan entirely.
                let mut matching_candidates = 0usize;
                for &(_, cell_u32) in ranked_cells {
                    if let Some(cell_list) = rq.cells.get(cell_u32 as usize) {
                        for local in 0..cell_list.len() {
                            if mask.contains(cell_list.row_at(local) as usize) {
                                matching_candidates += 1;
                            }
                        }
                    }
                }

                if matching_candidates <= budget {
                    let mut top = TopCollector::new(k);
                    let mut scored = 0usize;
                    let mut probed = 0usize;
                    for &(_, cell_u32) in ranked_cells {
                        let cell = cell_u32 as usize;
                        let Some(cell_list) = rq.cells.get(cell) else {
                            continue;
                        };
                        probed += 1;
                        if cell_list.is_empty() {
                            continue;
                        }
                        let mut cell_q: Option<RaBitQQuery> = None;
                        for local in 0..cell_list.len() {
                            let row = cell_list.row_at(local);
                            if !mask.contains(row as usize) {
                                continue;
                            }
                            let q = cell_q.get_or_insert_with(|| {
                                let rot_c = rq.rot_centroid(cell, self.dim);
                                RaBitQQuery::build_stage_b_from_rotated(
                                    &q_rot,
                                    rot_c,
                                    self.distance,
                                    &mut scratch,
                                )
                            });
                            scored += 1;
                            top.push(cell_list.score_4bit(local, q, self.distance), row);
                        }
                    }
                    return Probe {
                        top: top.into_sorted_vec(),
                        scored,
                        rescored: scored,
                        cells: probed,
                    };
                }

                // Stage A FastScan with pre-filter mask: 100% of Stage B budget
                // goes exclusively to rows passing `mask`!
                let mut stage_a = StageACollector::new(budget);
                let mut cell_queries: Vec<(usize, RaBitQQuery)> =
                    Vec::with_capacity(ranked_cells.len());
                let mut scored = 0usize;
                let mut probed = 0usize;

                for &(_, cell_u32) in ranked_cells {
                    let cell = cell_u32 as usize;
                    let Some(cell_list) = rq.cells.get(cell) else {
                        continue;
                    };
                    probed += 1;
                    if cell_list.is_empty() {
                        continue;
                    }
                    let rot_c = rq.rot_centroid(cell, self.dim);
                    let q =
                        RaBitQQuery::build_from_rotated(&q_rot, rot_c, self.distance, &mut scratch);
                    let q_slot = cell_queries.len() as u32;

                    cell_list.fastscan_scores(&q, self.distance, |score_1bit, local, row| {
                        if !mask.contains(row as usize) {
                            return;
                        }
                        scored += 1;
                        stage_a.push(score_1bit, q_slot, local, row);
                    });

                    cell_queries.push((cell, q));
                }

                let survivors = stage_a.into_vec();
                let mut top = TopCollector::new(k);
                for &(_, q_slot, local, row) in &survivors {
                    let (cell, ref q) = cell_queries[q_slot as usize];
                    let score_4bit = rq.cells[cell].score_4bit(local as usize, q, self.distance);
                    top.push(score_4bit, row);
                }

                Probe {
                    top: top.into_sorted_vec(),
                    scored,
                    rescored: survivors.len(),
                    cells: probed,
                }
            }
            Storage::Sq8(sq8) => {
                let mut q_rot = query.to_vec();
                sq8.rotator.rotate_in_place(&mut q_rot);
                let mut scratch = Vec::with_capacity(self.dim);
                let mut cell_rows: Vec<u32> = Vec::new();
                let mut top = TopCollector::new(k);
                let mut scored = 0usize;
                let mut probed = 0usize;

                for &(_, cell_u32) in ranked_cells {
                    let cell = cell_u32 as usize;
                    probed += 1;
                    cell_rows.clear();
                    self.ivf.lists.for_each_row(cell, |row| {
                        if mask.contains(row as usize) {
                            cell_rows.push(row);
                        }
                    });
                    if cell_rows.is_empty() {
                        continue;
                    }
                    scored += self.score_rows_sq8_residual(
                        sq8,
                        cell,
                        &q_rot,
                        &cell_rows,
                        &mut scratch,
                        &mut top,
                    );
                }

                Probe {
                    top: top.into_sorted_vec(),
                    scored,
                    rescored: 0,
                    cells: probed,
                }
            }
            Storage::F32(store) => {
                if !self.uses_pq() {
                    let mut top = TopCollector::new(k);
                    let mut scored = 0usize;
                    let mut probed = 0usize;
                    for &(_, cell) in ranked_cells {
                        probed += 1;
                        scored +=
                            self.score_cell_f32_masked(store, cell as usize, query, mask, &mut top);
                    }
                    return Probe {
                        top: top.into_sorted_vec(),
                        scored,
                        rescored: 0,
                        cells: probed,
                    };
                }

                // Legacy PQ prefilter path with mask check before scoring.
                let dim = self.dim;
                let budget = k.saturating_mul(RESCORE_FACTOR).max(MIN_RESCORE_CANDIDATES);
                let mut candidates: Vec<(f32, u32)> = Vec::new();

                for &(_, cell_u32) in ranked_cells {
                    let cell = cell_u32 as usize;
                    let centroid = self.ivf.centroid(cell, dim);
                    let residual: Vec<f32> = query
                        .iter()
                        .zip(centroid.iter())
                        .map(|(q, c)| q - c)
                        .collect();
                    let tables = self.pq.distance_tables(&residual);

                    self.ivf.lists.for_each_row(cell, |row_u32| {
                        if !mask.contains(row_u32 as usize) {
                            return;
                        }
                        let row = row_u32 as usize;
                        let start = row * self.pq.m;
                        match self.codes.get(start..start + self.pq.m) {
                            Some(code) => {
                                let approx = self.pq.score_code(code, &tables);
                                let approx = if approx.is_nan() {
                                    f32::INFINITY
                                } else {
                                    approx
                                };
                                candidates.push((approx, row_u32));
                            }
                            None => candidates
                                .push((score_f32_row(store, self.distance, row, query), row_u32)),
                        }
                    });
                }

                let scored = candidates.len();
                if candidates.len() > budget {
                    candidates.select_nth_unstable_by(budget - 1, |a, b| cmp_score(a.0, b.0));
                    candidates.truncate(budget);
                }

                let mut top = TopCollector::new(k);
                let mut rescored = 0usize;
                for &(_, row) in &candidates {
                    rescored += 1;
                    top.push(
                        score_f32_row(store, self.distance, row as usize, query),
                        row,
                    );
                }

                Probe {
                    top: top.into_sorted_vec(),
                    scored,
                    rescored,
                    cells: ranked_cells.len(),
                }
            }
        }
    }

    fn validate_query(&self, query: &[f32]) -> EngineResult<()> {
        if query.is_empty() {
            return Err(EngineError::new("query vector is empty"));
        }
        if let Some(position) = query.iter().position(|value| !value.is_finite()) {
            return Err(EngineError::new(format!(
                "query has a non-finite value (NaN or infinity) at index {position}"
            )));
        }
        if self.dim > 0 && query.len() != self.dim {
            return Err(EngineError::dimension_mismatch(self.dim, query.len()));
        }
        Ok(())
    }

    fn prepare_query<'a>(&self, query: &'a [f32]) -> Cow<'a, [f32]> {
        if self.distance == Distance::Cosine {
            Cow::Owned(simd::normalize(query))
        } else {
            Cow::Borrowed(query)
        }
    }

    /// Flat scan across all live rows (supports `F32`, `Sq8`, and flat `RaBitQ4`).
    fn search_flat(&self, query: &[f32], k: usize) -> SearchOutcome {
        match &self.storage {
            Storage::F32(store) => self.search_flat_f32(store, query, k),
            Storage::Sq8(sq8) => self.search_flat_sq8(sq8, query, k),
            Storage::RaBitQ4(rq) => self.search_flat_rabitq4(rq, query, k),
        }
    }

    fn search_flat_f32(&self, store: &VectorStore, query: &[f32], k: usize) -> SearchOutcome {
        let mut top = TopCollector::new(k);
        let rows = store.rows();
        let scored;

        if self.ids.dead() == 0 {
            scored = rows;
            let mut row = 0usize;
            while row + 4 <= rows {
                let s4 =
                    score_f32_rows_4(store, self.distance, row, row + 1, row + 2, row + 3, query);
                top.push(s4[0], row as u32);
                top.push(s4[1], (row + 1) as u32);
                top.push(s4[2], (row + 2) as u32);
                top.push(s4[3], (row + 3) as u32);
                row += 4;
            }
            while row < rows {
                top.push(score_f32_row(store, self.distance, row, query), row as u32);
                row += 1;
            }
        } else {
            let mut count = 0usize;
            let mut batch = [0u32; 4];
            let mut batch_len = 0usize;

            for row in self.ids.live_bits().iter_ones() {
                batch[batch_len] = row;
                batch_len += 1;
                if batch_len == 4 {
                    let s4 = score_f32_rows_4(
                        store,
                        self.distance,
                        batch[0] as usize,
                        batch[1] as usize,
                        batch[2] as usize,
                        batch[3] as usize,
                        query,
                    );
                    top.push(s4[0], batch[0]);
                    top.push(s4[1], batch[1]);
                    top.push(s4[2], batch[2]);
                    top.push(s4[3], batch[3]);
                    count += 4;
                    batch_len = 0;
                }
            }
            for &row in &batch[..batch_len] {
                top.push(
                    score_f32_row(store, self.distance, row as usize, query),
                    row,
                );
                count += 1;
            }
            scored = count;
        }

        let sorted = top.into_sorted_vec();
        SearchOutcome {
            neighbors: self.collect(&sorted),
            candidates_scored: scored,
            exact: true,
            ..SearchOutcome::default()
        }
    }

    fn search_flat_sq8(&self, sq8: &Sq8Storage, query: &[f32], k: usize) -> SearchOutcome {
        let mut q_rot = query.to_vec();
        sq8.rotator.rotate_in_place(&mut q_rot);
        let sq = Sq8Query::from_f32(&q_rot);
        let store = &sq8.store;
        let mut top = TopCollector::new(k);
        let rows = store.rows();
        let scored;

        if self.ids.dead() == 0 {
            scored = rows;
            let mut row = 0usize;
            while row + 4 <= rows {
                let s4 = store.score_rows_4(row, row + 1, row + 2, row + 3, &sq, self.distance);
                top.push(s4[0], row as u32);
                top.push(s4[1], (row + 1) as u32);
                top.push(s4[2], (row + 2) as u32);
                top.push(s4[3], (row + 3) as u32);
                row += 4;
            }
            while row < rows {
                top.push(store.score_row(row, &sq, self.distance), row as u32);
                row += 1;
            }
        } else {
            let mut count = 0usize;
            let mut batch = [0u32; 4];
            let mut batch_len = 0usize;

            for row in self.ids.live_bits().iter_ones() {
                batch[batch_len] = row;
                batch_len += 1;
                if batch_len == 4 {
                    let s4 = store.score_rows_4(
                        batch[0] as usize,
                        batch[1] as usize,
                        batch[2] as usize,
                        batch[3] as usize,
                        &sq,
                        self.distance,
                    );
                    top.push(s4[0], batch[0]);
                    top.push(s4[1], batch[1]);
                    top.push(s4[2], batch[2]);
                    top.push(s4[3], batch[3]);
                    count += 4;
                    batch_len = 0;
                }
            }
            for &row in &batch[..batch_len] {
                top.push(store.score_row(row as usize, &sq, self.distance), row);
                count += 1;
            }
            scored = count;
        }

        let sorted = top.into_sorted_vec();
        SearchOutcome {
            neighbors: self.collect(&sorted),
            candidates_scored: scored,
            exact: false,
            ..SearchOutcome::default()
        }
    }

    fn search_flat_rabitq4(&self, rq: &RaBitQStorage, query: &[f32], k: usize) -> SearchOutcome {
        let mut scratch = Vec::with_capacity(self.dim);
        let q = RaBitQQuery::build(query, &[], &rq.rotator, self.distance, &mut scratch);
        let has_dead = self.ids.dead() > 0;
        let budget = self
            .rerank_m
            .max(k.saturating_mul(RABITQ_RERANK_PER_K))
            .max(128);

        let mut scored = 0usize;
        if rq.flat.len() <= budget {
            // Corpus is smaller than Stage B budget: score every live row with 4-bit directly.
            let mut top = TopCollector::new(k);
            for local in 0..rq.flat.len() {
                let row = rq.flat.row_at(local);
                if has_dead && !self.ids.is_live(row) {
                    continue;
                }
                scored += 1;
                top.push(rq.flat.score_4bit(local, &q, self.distance), row);
            }
            let sorted = top.into_sorted_vec();
            return SearchOutcome {
                neighbors: self.collect(&sorted),
                candidates_scored: scored,
                rescored: scored,
                cells_probed: 0,
                exact: false,
                total_matched: None,
            };
        }

        let mut stage_a = StageACollector::new(budget);
        rq.flat
            .fastscan_scores(&q, self.distance, |score, local, row| {
                if has_dead && !self.ids.is_live(row) {
                    return;
                }
                scored += 1;
                stage_a.push(score, 0, local, row);
            });

        let survivors = stage_a.into_vec();
        let mut top = TopCollector::new(k);
        for &(_, _, local, row) in &survivors {
            top.push(rq.flat.score_4bit(local as usize, &q, self.distance), row);
        }
        let sorted = top.into_sorted_vec();
        SearchOutcome {
            neighbors: self.collect(&sorted),
            candidates_scored: scored,
            rescored: survivors.len(),
            cells_probed: 0,
            exact: false,
            total_matched: None,
        }
    }

    /// Full-corpus SQ8 scan (flat when unindexed, per-cell residual when indexed).
    fn search_sq8_full(&self, query: &[f32], k: usize) -> SearchOutcome {
        let Storage::Sq8(sq8) = &self.storage else {
            return self.search_flat(query, k);
        };
        if self.ivf.is_empty() {
            let mut out = self.search_flat_sq8(sq8, query, k);
            out.exact = true;
            return out;
        }
        let nlist = self.ivf.nlist();
        let has_dead = self.ids.dead() > 0;
        let mut q_rot = query.to_vec();
        sq8.rotator.rotate_in_place(&mut q_rot);
        let mut scratch = Vec::with_capacity(self.dim);
        let mut top = TopCollector::new(k);
        let mut scored = 0usize;

        for cell in 0..nlist {
            if self.ivf.lists.cell_len(cell) == 0 {
                continue;
            }
            scored +=
                self.score_cell_sq8_residual(sq8, cell, &q_rot, has_dead, &mut scratch, &mut top);
        }

        let sorted = top.into_sorted_vec();
        SearchOutcome {
            neighbors: self.collect(&sorted),
            candidates_scored: scored,
            rescored: 0,
            cells_probed: nlist,
            exact: true,
            total_matched: None,
        }
    }

    /// Full-corpus 4-bit RaBitQ scan (used by `search_exact` or `approximate: false`
    /// when `f32` has been dropped).
    fn search_rabitq4_full(&self, query: &[f32], k: usize) -> SearchOutcome {
        let Storage::RaBitQ4(rq) = &self.storage else {
            return self.search_flat(query, k);
        };
        let has_dead = self.ids.dead() > 0;
        let mut q_rot = query.to_vec();
        rq.rotator.rotate_in_place(&mut q_rot);
        let mut scratch = Vec::with_capacity(self.dim);
        let mut top = TopCollector::new(k);
        let mut scored = 0usize;

        if self.ivf.is_empty() {
            let q = RaBitQQuery::build_from_rotated(&q_rot, &[], self.distance, &mut scratch);
            for local in 0..rq.flat.len() {
                let row = rq.flat.row_at(local);
                if has_dead && !self.ids.is_live(row) {
                    continue;
                }
                scored += 1;
                top.push(rq.flat.score_4bit(local, &q, self.distance), row);
            }
            let sorted = top.into_sorted_vec();
            return SearchOutcome {
                neighbors: self.collect(&sorted),
                candidates_scored: scored,
                rescored: scored,
                cells_probed: 0,
                exact: true,
                total_matched: None,
            };
        }

        let nlist = self.ivf.nlist();
        for cell in 0..nlist {
            let Some(cell_list) = rq.cells.get(cell) else {
                continue;
            };
            if cell_list.is_empty() {
                continue;
            }
            let rot_c = rq.rot_centroid(cell, self.dim);
            let q = RaBitQQuery::build_from_rotated(&q_rot, rot_c, self.distance, &mut scratch);
            for local in 0..cell_list.len() {
                let row = cell_list.row_at(local);
                if has_dead && !self.ids.is_live(row) {
                    continue;
                }
                scored += 1;
                top.push(cell_list.score_4bit(local, &q, self.distance), row);
            }
        }
        let sorted = top.into_sorted_vec();
        SearchOutcome {
            neighbors: self.collect(&sorted),
            candidates_scored: scored,
            rescored: scored,
            cells_probed: nlist,
            exact: true,
            total_matched: None,
        }
    }

    fn search_pruned_f32(&self, query: &[f32], k: usize) -> SearchOutcome {
        let (top, scored, probed) = self.pruned_top_f32(query, k);
        SearchOutcome {
            neighbors: self.collect(&top),
            candidates_scored: scored,
            rescored: 0,
            cells_probed: probed,
            exact: true,
            total_matched: None,
        }
    }

    #[inline]
    fn ensure_radii(&self) -> &[f32] {
        self.ivf.radii.get_or_init(|| self.compute_radii())
    }

    fn pruned_top_f32(&self, query: &[f32], k: usize) -> (Vec<(f32, u32)>, usize, usize) {
        let Storage::F32(store) = &self.storage else {
            return (Vec::new(), 0, 0);
        };
        let query_norm = if self.distance == Distance::DotProduct {
            simd::norm_sq(query).sqrt()
        } else {
            0.0
        };
        let radii = self.ensure_radii();

        let mut order: Vec<(f32, f32, u32)> = (0..self.ivf.nlist())
            .map(|cell| {
                let (bound, closeness) = self.cell_bound(query, query_norm, radii, cell);
                (bound, closeness, cell as u32)
            })
            .collect();
        order.sort_unstable_by(|a, b| cmp_score(a.0, b.0).then(cmp_score(a.1, b.1)));

        let mut top = TopCollector::new(k);
        let mut scored = 0usize;
        let mut probed = 0usize;
        let has_dead = self.ids.dead() > 0;
        let is_euclidean = self.distance == Distance::Euclidean;

        for &(bound, _, cell) in &order {
            if let Some(worst) = top.worst_score() {
                let worst_bound = if is_euclidean { worst.sqrt() } else { worst };
                if bound > worst_bound {
                    break;
                }
            }

            probed += 1;
            scored += self.score_cell_f32(store, cell as usize, query, has_dead, &mut top);
        }

        (top.into_sorted_vec(), scored, probed)
    }

    fn score_cell_f32(
        &self,
        store: &VectorStore,
        cell: usize,
        query: &[f32],
        has_dead: bool,
        top: &mut TopCollector,
    ) -> usize {
        let (start, len) = self.ivf.lists.range(cell);
        let overflow = self.ivf.lists.overflow(cell);
        let mut scored = 0usize;

        if !has_dead {
            // Contiguous CSR range: zero index-array loads!
            let mut row = start as usize;
            let end = row + len as usize;
            while row + 4 <= end {
                let s4 =
                    score_f32_rows_4(store, self.distance, row, row + 1, row + 2, row + 3, query);
                top.push(s4[0], row as u32);
                top.push(s4[1], (row + 1) as u32);
                top.push(s4[2], (row + 2) as u32);
                top.push(s4[3], (row + 3) as u32);
                row += 4;
            }
            while row < end {
                top.push(score_f32_row(store, self.distance, row, query), row as u32);
                row += 1;
            }
            scored += len as usize;

            // Overflow rows.
            let (chunks, rest) = overflow.as_chunks::<4>();
            for &[r0, r1, r2, r3] in chunks {
                let s4 = score_f32_rows_4(
                    store,
                    self.distance,
                    r0 as usize,
                    r1 as usize,
                    r2 as usize,
                    r3 as usize,
                    query,
                );
                top.push(s4[0], r0);
                top.push(s4[1], r1);
                top.push(s4[2], r2);
                top.push(s4[3], r3);
            }
            for &row in rest {
                top.push(
                    score_f32_row(store, self.distance, row as usize, query),
                    row,
                );
            }
            scored += overflow.len();
            return scored;
        }

        let mut batch = [0u32; 4];
        let mut batch_len = 0usize;
        self.ivf.lists.for_each_row(cell, |row| {
            if !self.ids.is_live(row) {
                return;
            }
            batch[batch_len] = row;
            batch_len += 1;
            if batch_len == 4 {
                let s4 = score_f32_rows_4(
                    store,
                    self.distance,
                    batch[0] as usize,
                    batch[1] as usize,
                    batch[2] as usize,
                    batch[3] as usize,
                    query,
                );
                top.push(s4[0], batch[0]);
                top.push(s4[1], batch[1]);
                top.push(s4[2], batch[2]);
                top.push(s4[3], batch[3]);
                scored += 4;
                batch_len = 0;
            }
        });
        for &row in &batch[..batch_len] {
            top.push(
                score_f32_row(store, self.distance, row as usize, query),
                row,
            );
            scored += 1;
        }
        scored
    }

    fn score_cell_sq8_residual(
        &self,
        sq8: &Sq8Storage,
        cell: usize,
        q_rot: &[f32],
        has_dead: bool,
        scratch: &mut Vec<f32>,
        top: &mut TopCollector,
    ) -> usize {
        let store = &sq8.store;
        let rot_c = sq8.rot_centroid(cell, self.dim);
        scratch.clear();
        scratch.reserve(self.dim);
        for (&qv, &cv) in q_rot.iter().zip(rot_c.iter()) {
            scratch.push(qv - cv);
        }
        let (g_add, dot_coeff) = match self.distance {
            Distance::Euclidean => (simd::norm_sq(scratch), -2.0f32),
            Distance::Cosine => (1.0 - simd::dot(rot_c, q_rot), -1.0f32),
            Distance::DotProduct => (-simd::dot(rot_c, q_rot), -1.0f32),
        };
        let sq = Sq8Query::from_f32(scratch);

        let (start, len) = self.ivf.lists.range(cell);
        let overflow = self.ivf.lists.overflow(cell);
        let mut scored = 0usize;

        if !has_dead {
            let mut row = start as usize;
            let end = row + len as usize;
            while row + 4 <= end {
                let s4 = store.score_residual_rows_4(
                    row,
                    row + 1,
                    row + 2,
                    row + 3,
                    &sq,
                    g_add,
                    dot_coeff,
                    self.distance,
                );
                top.push(s4[0], row as u32);
                top.push(s4[1], (row + 1) as u32);
                top.push(s4[2], (row + 2) as u32);
                top.push(s4[3], (row + 3) as u32);
                row += 4;
            }
            while row < end {
                top.push(
                    store.score_residual_row(row, &sq, g_add, dot_coeff, self.distance),
                    row as u32,
                );
                row += 1;
            }
            scored += len as usize;

            let (chunks, rest) = overflow.as_chunks::<4>();
            for &[r0, r1, r2, r3] in chunks {
                let s4 = store.score_residual_rows_4(
                    r0 as usize,
                    r1 as usize,
                    r2 as usize,
                    r3 as usize,
                    &sq,
                    g_add,
                    dot_coeff,
                    self.distance,
                );
                top.push(s4[0], r0);
                top.push(s4[1], r1);
                top.push(s4[2], r2);
                top.push(s4[3], r3);
            }
            for &row in rest {
                top.push(
                    store.score_residual_row(row as usize, &sq, g_add, dot_coeff, self.distance),
                    row,
                );
            }
            scored += overflow.len();
            return scored;
        }

        let mut batch = [0u32; 4];
        let mut batch_len = 0usize;
        self.ivf.lists.for_each_row(cell, |row| {
            if !self.ids.is_live(row) {
                return;
            }
            batch[batch_len] = row;
            batch_len += 1;
            if batch_len == 4 {
                let s4 = store.score_residual_rows_4(
                    batch[0] as usize,
                    batch[1] as usize,
                    batch[2] as usize,
                    batch[3] as usize,
                    &sq,
                    g_add,
                    dot_coeff,
                    self.distance,
                );
                top.push(s4[0], batch[0]);
                top.push(s4[1], batch[1]);
                top.push(s4[2], batch[2]);
                top.push(s4[3], batch[3]);
                scored += 4;
                batch_len = 0;
            }
        });
        for &row in &batch[..batch_len] {
            top.push(
                store.score_residual_row(row as usize, &sq, g_add, dot_coeff, self.distance),
                row,
            );
            scored += 1;
        }
        scored
    }

    fn cell_bound(&self, query: &[f32], query_norm: f32, radii: &[f32], cell: usize) -> (f32, f32) {
        let centroid = self.ivf.centroid(cell, self.dim);
        let radius = radii.get(cell).copied().unwrap_or(f32::INFINITY);
        let dot_rounding = 4.0 * self.dim as f32 * f32::EPSILON;

        let (bound, closeness) = match self.distance {
            Distance::Euclidean | Distance::Cosine => {
                let to_centroid = simd::l2_sq(query, centroid).sqrt();
                let slack = BOUND_SLACK * (to_centroid + radius);
                let gap = (to_centroid - radius - slack).max(0.0);
                let bound = if self.distance == Distance::Euclidean {
                    gap
                } else {
                    0.5 * gap * gap - dot_rounding
                };
                (bound, to_centroid)
            }
            Distance::DotProduct => {
                let along = simd::dot(query, centroid);
                let centroid_norm = simd::norm_sq(centroid).sqrt();
                let spread = query_norm * radius;
                let scale = query_norm * (centroid_norm + radius);
                let slack = (BOUND_SLACK + dot_rounding) * scale;
                (-(along + spread + slack), -along)
            }
        };

        let bound = if bound.is_nan() {
            f32::NEG_INFINITY
        } else {
            bound
        };
        let closeness = if closeness.is_nan() {
            f32::INFINITY
        } else {
            closeness
        };
        (bound, closeness)
    }

    fn search_approximate(&self, query: &[f32], k: usize) -> SearchOutcome {
        let nprobe = self.effective_nprobe(k);
        let use_adaptive = self.options.nprobe.is_none()
            && k <= CALIBRATION_K
            && self.distance != Distance::DotProduct;
        let alpha = if use_adaptive {
            self.distance_ratio_alpha
        } else {
            f32::INFINITY
        };
        let patience = if use_adaptive {
            self.patience
        } else {
            usize::MAX
        };
        let rerank_m = self.effective_rerank_m(k);

        let probe = self.probe_top_with_params(query, k, nprobe, rerank_m, alpha, patience);

        if probe.top.len() < k {
            let mut outcome = match &self.storage {
                Storage::F32(_) => self.search_pruned_f32(query, k),
                Storage::Sq8(_) => self.search_sq8_full(query, k),
                Storage::RaBitQ4(_) => self.search_rabitq4_full(query, k),
            };
            outcome.candidates_scored += probe.scored;
            return outcome;
        }

        SearchOutcome {
            neighbors: self.collect(&probe.top),
            candidates_scored: probe.scored,
            rescored: probe.rescored,
            cells_probed: probe.cells,
            exact: false,
            total_matched: None,
        }
    }

    /// Score every coarse cell (smaller = more promising).
    ///
    /// Uses SQ8 1×4 batched centroid scoring when `nlist >= 16 && dim >= 32`
    /// and the query norm is finite (4–6× faster than `f32`), falling back to
    /// exact `f32` `l2_sq_1x4` for small dims/lists or extreme-magnitude queries.
    fn cell_scores(&self, query: &[f32]) -> Vec<(f32, u32)> {
        let nlist = self.ivf.nlist();
        let mut out = Vec::with_capacity(nlist);

        if self.distance == Distance::DotProduct {
            let query_norm = simd::norm_sq(query).sqrt();
            let radii = self.ensure_radii();
            for cell in 0..nlist {
                let score = self.cell_bound(query, query_norm, radii, cell).0;
                let score = if score.is_nan() { f32::INFINITY } else { score };
                out.push((score, cell as u32));
            }
            return out;
        }

        // Fast SQ8 1×4 centroid scan when available and well-scaled.
        if self.ivf.sq8_centroids.rows() == nlist && nlist >= SQ8_CENTROID_MIN_NLIST {
            let sq = Sq8Query::from_f32(query);
            if sq.norm_sq_q.is_finite() && sq.q_scale.is_finite() {
                let mut cell = 0usize;
                while cell + 4 <= nlist {
                    let d4 = self.ivf.sq8_centroids.l2_sq_rows_4(
                        cell,
                        cell + 1,
                        cell + 2,
                        cell + 3,
                        &sq,
                    );
                    for (lane, &s) in d4.iter().enumerate() {
                        out.push((s, (cell + lane) as u32));
                    }
                    cell += 4;
                }
                while cell < nlist {
                    let s = self
                        .ivf
                        .sq8_centroids
                        .score_row(cell, &sq, Distance::Euclidean);
                    out.push((s, cell as u32));
                    cell += 1;
                }
                return out;
            }
        }

        let dim = self.dim;
        let mut cell = 0usize;
        while cell + 4 <= nlist {
            let d4 = simd::l2_sq_1x4(
                query,
                self.ivf.centroid(cell, dim),
                self.ivf.centroid(cell + 1, dim),
                self.ivf.centroid(cell + 2, dim),
                self.ivf.centroid(cell + 3, dim),
            );
            for (lane, &raw) in d4.iter().enumerate() {
                let score = if raw.is_nan() { f32::INFINITY } else { raw };
                out.push((score, (cell + lane) as u32));
            }
            cell += 4;
        }
        while cell < nlist {
            let raw = simd::l2_sq(query, self.ivf.centroid(cell, dim));
            let score = if raw.is_nan() { f32::INFINITY } else { raw };
            out.push((score, cell as u32));
            cell += 1;
        }
        out
    }

    fn uses_pq(&self) -> bool {
        matches!(self.storage, Storage::F32(_))
            && !self.pq.is_empty()
            && !self.options.exact_rescore_only
            && self.distance != Distance::DotProduct
    }

    fn probe_top_with_params(
        &self,
        query: &[f32],
        k: usize,
        nprobe: usize,
        rerank_m: usize,
        alpha: f32,
        patience: usize,
    ) -> Probe {
        let nlist = self.ivf.nlist();
        let mut cell_scores = self.cell_scores(query);
        let nprobe = nprobe.clamp(1, nlist.max(1));
        if nprobe < cell_scores.len() {
            cell_scores.select_nth_unstable_by(nprobe - 1, cmp_cell);
            cell_scores.truncate(nprobe);
        }
        cell_scores.sort_unstable_by(cmp_cell);

        self.probe_ranked_cells(query, k, &cell_scores, rerank_m, alpha, patience)
    }

    /// Execute a probe over already-ranked `(cell_dist, cell_id)` pairs.
    fn probe_ranked_cells(
        &self,
        query: &[f32],
        k: usize,
        ranked_cells: &[(f32, u32)],
        rerank_m: usize,
        alpha: f32,
        patience: usize,
    ) -> Probe {
        let has_dead = self.ids.dead() > 0;
        let min_probe = MIN_CALIBRATED_NPROBE.min(ranked_cells.len());
        let best_cell_dist = ranked_cells.first().map_or(0.0, |&(d, _)| d.max(1e-12));
        let alpha_limit = if alpha.is_finite() {
            best_cell_dist * alpha
        } else {
            f32::INFINITY
        };

        match &self.storage {
            Storage::RaBitQ4(rq) => {
                let budget = rerank_m.max(k.saturating_mul(RABITQ_RERANK_PER_K)).max(64);
                // Rotate query ONCE for all probed cells!
                let mut q_rot = query.to_vec();
                rq.rotator.rotate_in_place(&mut q_rot);
                let mut scratch = Vec::with_capacity(self.dim);

                // Fast path: when total candidates across the probed cells fit
                // within Stage B's budget, skip Stage A LUT build & FastScan
                // and score directly with 4-bit (faster AND zero Stage A loss).
                let total_candidates: usize = ranked_cells
                    .iter()
                    .map(|&(_, c)| rq.cells.get(c as usize).map_or(0, RaBitQBlockList::len))
                    .sum();
                if total_candidates <= budget {
                    let mut top = TopCollector::new(k);
                    let mut scored = 0usize;
                    let mut probed = 0usize;
                    let mut stalled = 0usize;
                    for (idx, &(cell_dist, cell_u32)) in ranked_cells.iter().enumerate() {
                        let prev_worst = top.worst_score();
                        if idx >= min_probe && prev_worst.is_some() {
                            if cell_dist > alpha_limit {
                                break;
                            }
                            if stalled >= patience {
                                break;
                            }
                        }
                        let cell = cell_u32 as usize;
                        let Some(cell_list) = rq.cells.get(cell) else {
                            continue;
                        };
                        probed += 1;
                        if cell_list.is_empty() {
                            stalled += 1;
                            continue;
                        }
                        let rot_c = rq.rot_centroid(cell, self.dim);
                        let q = RaBitQQuery::build_stage_b_from_rotated(
                            &q_rot,
                            rot_c,
                            self.distance,
                            &mut scratch,
                        );
                        for local in 0..cell_list.len() {
                            let row = cell_list.row_at(local);
                            if has_dead && !self.ids.is_live(row) {
                                continue;
                            }
                            scored += 1;
                            top.push(cell_list.score_4bit(local, &q, self.distance), row);
                        }
                        let new_worst = top.worst_score();
                        if prev_worst.is_none() || new_worst != prev_worst {
                            stalled = 0;
                        } else {
                            stalled += 1;
                        }
                    }
                    return Probe {
                        top: top.into_sorted_vec(),
                        scored,
                        rescored: scored,
                        cells: probed,
                    };
                }

                let mut stage_a = StageACollector::new(budget);
                let mut cell_queries: Vec<(usize, RaBitQQuery)> =
                    Vec::with_capacity(ranked_cells.len());

                let mut scored = 0usize;
                let mut probed = 0usize;
                let mut stalled = 0usize;
                let track_patience = patience < usize::MAX;

                for (idx, &(cell_dist, cell_u32)) in ranked_cells.iter().enumerate() {
                    if idx >= min_probe && stage_a.len() >= k {
                        if cell_dist > alpha_limit {
                            break;
                        }
                        if stalled >= patience {
                            break;
                        }
                    }

                    let cell = cell_u32 as usize;
                    let Some(cell_list) = rq.cells.get(cell) else {
                        continue;
                    };
                    probed += 1;
                    if cell_list.is_empty() {
                        stalled += 1;
                        continue;
                    }

                    let rot_c = rq.rot_centroid(cell, self.dim);
                    let q =
                        RaBitQQuery::build_from_rotated(&q_rot, rot_c, self.distance, &mut scratch);
                    let q_slot = cell_queries.len() as u32;
                    let prev_worst = if track_patience {
                        stage_a.worst_score()
                    } else {
                        None
                    };
                    let mut improved = prev_worst.is_none();

                    cell_list.fastscan_scores(&q, self.distance, |score_1bit, local, row| {
                        if has_dead && !self.ids.is_live(row) {
                            return;
                        }
                        scored += 1;
                        if track_patience
                            && let Some(w) = prev_worst
                            && score_1bit < w
                        {
                            improved = true;
                        }
                        stage_a.push(score_1bit, q_slot, local, row);
                    });

                    cell_queries.push((cell, q));
                    if improved {
                        stalled = 0;
                    } else {
                        stalled += 1;
                    }
                }

                // Stage B: 4-bit refine only the top-M Stage A survivors.
                let survivors = stage_a.into_vec();
                let mut top = TopCollector::new(k);
                for &(_, q_slot, local, row) in &survivors {
                    let (cell, ref q) = cell_queries[q_slot as usize];
                    let score_4bit = rq.cells[cell].score_4bit(local as usize, q, self.distance);
                    top.push(score_4bit, row);
                }

                Probe {
                    top: top.into_sorted_vec(),
                    scored,
                    rescored: survivors.len(),
                    cells: probed,
                }
            }
            Storage::Sq8(sq8) => {
                // Rotate query ONCE for all probed cells!
                let mut q_rot = query.to_vec();
                sq8.rotator.rotate_in_place(&mut q_rot);
                let mut scratch = Vec::with_capacity(self.dim);
                let mut top = TopCollector::new(k);
                let mut scored = 0usize;
                let mut probed = 0usize;
                let mut stalled = 0usize;

                for (idx, &(cell_dist, cell)) in ranked_cells.iter().enumerate() {
                    let prev_worst = top.worst_score();
                    if idx >= min_probe && prev_worst.is_some() {
                        if cell_dist > alpha_limit {
                            break;
                        }
                        if stalled >= patience {
                            break;
                        }
                    }
                    probed += 1;
                    scored += self.score_cell_sq8_residual(
                        sq8,
                        cell as usize,
                        &q_rot,
                        has_dead,
                        &mut scratch,
                        &mut top,
                    );
                    let new_worst = top.worst_score();
                    if prev_worst.is_none() || new_worst != prev_worst {
                        stalled = 0;
                    } else {
                        stalled += 1;
                    }
                }

                Probe {
                    top: top.into_sorted_vec(),
                    scored,
                    rescored: 0,
                    cells: probed,
                }
            }
            Storage::F32(store) => {
                if !self.uses_pq() {
                    let mut top = TopCollector::new(k);
                    let mut scored = 0usize;
                    let mut probed = 0usize;
                    let mut stalled = 0usize;

                    for (idx, &(cell_dist, cell)) in ranked_cells.iter().enumerate() {
                        let prev_worst = top.worst_score();
                        if idx >= min_probe && prev_worst.is_some() {
                            if cell_dist > alpha_limit {
                                break;
                            }
                            if stalled >= patience {
                                break;
                            }
                        }
                        probed += 1;
                        scored +=
                            self.score_cell_f32(store, cell as usize, query, has_dead, &mut top);
                        let new_worst = top.worst_score();
                        if prev_worst.is_none() || new_worst != prev_worst {
                            stalled = 0;
                        } else {
                            stalled += 1;
                        }
                    }

                    return Probe {
                        top: top.into_sorted_vec(),
                        scored,
                        rescored: 0,
                        cells: probed,
                    };
                }

                // Legacy PQ prefilter path.
                let dim = self.dim;
                let budget = k.saturating_mul(RESCORE_FACTOR).max(MIN_RESCORE_CANDIDATES);
                let estimated: usize = ranked_cells
                    .iter()
                    .map(|&(_, cell)| self.ivf.lists.cell_len(cell as usize))
                    .sum();
                let mut candidates: Vec<(f32, u32)> = Vec::with_capacity(estimated);

                for &(_, cell_u32) in ranked_cells {
                    let cell = cell_u32 as usize;
                    let centroid = self.ivf.centroid(cell, dim);
                    let residual: Vec<f32> = query
                        .iter()
                        .zip(centroid.iter())
                        .map(|(q, c)| q - c)
                        .collect();
                    let tables = self.pq.distance_tables(&residual);

                    self.ivf.lists.for_each_row(cell, |row_u32| {
                        if has_dead && !self.ids.is_live(row_u32) {
                            return;
                        }
                        let row = row_u32 as usize;
                        let start = row * self.pq.m;
                        match self.codes.get(start..start + self.pq.m) {
                            Some(code) => {
                                let approx = self.pq.score_code(code, &tables);
                                let approx = if approx.is_nan() {
                                    f32::INFINITY
                                } else {
                                    approx
                                };
                                candidates.push((approx, row_u32));
                            }
                            None => candidates
                                .push((score_f32_row(store, self.distance, row, query), row_u32)),
                        }
                    });
                }

                let scored = candidates.len();
                if candidates.len() > budget {
                    candidates.select_nth_unstable_by(budget - 1, |a, b| cmp_score(a.0, b.0));
                    candidates.truncate(budget);
                }

                let mut top = TopCollector::new(k);
                let mut rescored = 0usize;
                for &(_, row) in &candidates {
                    rescored += 1;
                    top.push(
                        score_f32_row(store, self.distance, row as usize, query),
                        row,
                    );
                }

                Probe {
                    top: top.into_sorted_vec(),
                    scored,
                    rescored,
                    cells: ranked_cells.len(),
                }
            }
        }
    }

    fn collect(&self, top: &[(f32, u32)]) -> Vec<Neighbor> {
        top.iter()
            .filter_map(|&(score, row)| {
                let id = self.ids.id_of(row as usize)?;
                let distance = match self.distance {
                    Distance::Euclidean => score.sqrt(),
                    Distance::DotProduct => -score,
                    Distance::Cosine => score,
                };
                Some(Neighbor {
                    id: id.to_string(),
                    distance,
                })
            })
            .collect()
    }

    fn effective_nprobe(&self, k: usize) -> usize {
        let base = if self.nprobe > 0 {
            self.nprobe
        } else {
            self.default_nprobe()
        };
        let nlist = self.ivf.nlist().max(1);
        if k <= CALIBRATION_K {
            return base.clamp(1, nlist);
        }
        let scale = (k as f64 / CALIBRATION_K as f64).sqrt();
        ((base as f64 * scale).ceil() as usize).clamp(1, nlist)
    }

    fn effective_rerank_m(&self, k: usize) -> usize {
        let base = self.rerank_m.max(64);
        if k <= CALIBRATION_K {
            base
        } else {
            base.max(k.saturating_mul(RABITQ_RERANK_PER_K))
        }
    }

    fn default_nprobe(&self) -> usize {
        let nlist = self.ivf.nlist().max(1);
        ((nlist as f32 * DEFAULT_NPROBE_RATIO).round() as usize)
            .max(MIN_DEFAULT_NPROBE)
            .clamp(1, nlist)
    }

    // -- index construction & joint calibration ---------------------------

    fn maybe_train(&mut self) {
        if self.ids.len() >= self.options.ivf_threshold {
            self.train();
        }
    }

    fn maybe_retrain(&mut self) {
        let rows = self.storage.rows();
        let growth = rows.saturating_sub(self.rows_at_last_train);
        let threshold = ((rows as f32) * self.options.retrain_growth_ratio) as usize;

        if growth >= threshold.max(MIN_RETRAIN_GROWTH) {
            self.train();
        }
    }

    fn maybe_compact(&mut self) {
        let slots = self.storage.rows();
        if slots == 0 {
            return;
        }

        let dead = self.ids.dead();
        let ratio = dead as f32 / slots as f32;
        if ratio >= self.options.compact_ratio {
            self.compact();
        }
    }

    /// Reconstruct a dense `f32` `VectorStore` of all live rows (updating `ids`
    /// to match `0..live`), used when retraining an already-quantized index.
    fn materialize_f32_for_training(&mut self) -> VectorStore {
        let dim = self.dim;
        let slots = self.storage.rows();
        let live = self.ids.len();

        match &mut self.storage {
            Storage::F32(store) => {
                // Take ownership temporarily; caller restores or converts.
                std::mem::replace(store, VectorStore::new(dim))
            }
            Storage::Sq8(sq8) => {
                let mut mapping: Vec<Option<u32>> = vec![None; slots];
                let mut keep: Vec<u32> = Vec::with_capacity(live);
                let mut flat = Vec::with_capacity(live.saturating_mul(dim));
                let mut buf = vec![0.0f32; dim];
                let mut next = 0u32;
                if self.ivf.is_empty() {
                    for row in self.ids.live_bits().iter_ones() {
                        sq8.store.reconstruct_into(row as usize, &mut buf);
                        sq8.rotator.inverse_rotate_in_place(&mut buf);
                        if self.distance == Distance::Cosine {
                            simd::normalize_in_place(&mut buf);
                        }
                        flat.extend_from_slice(&buf);
                        if let Some(slot) = mapping.get_mut(row as usize) {
                            *slot = Some(next);
                        }
                        keep.push(row);
                        next += 1;
                    }
                } else {
                    for cell in 0..self.ivf.nlist() {
                        let centroid = self.ivf.centroid(cell, dim);
                        self.ivf.lists.for_each_row(cell, |row| {
                            if !self.ids.is_live(row) {
                                return;
                            }
                            sq8.store.reconstruct_into(row as usize, &mut buf);
                            sq8.rotator.inverse_rotate_in_place(&mut buf);
                            for (b, &c) in buf.iter_mut().zip(centroid.iter()) {
                                *b += c;
                            }
                            if self.distance == Distance::Cosine {
                                simd::normalize_in_place(&mut buf);
                            }
                            flat.extend_from_slice(&buf);
                            if let Some(slot) = mapping.get_mut(row as usize) {
                                *slot = Some(next);
                            }
                            keep.push(row);
                            next += 1;
                        });
                    }
                }
                self.ids.compact(&mapping);
                self.meta.retain_rows(&keep);
                VectorStore::from_flat(dim, flat)
            }
            Storage::RaBitQ4(rq) => {
                let mut mapping: Vec<Option<u32>> = vec![None; slots];
                let mut keep: Vec<u32> = Vec::with_capacity(live);
                let mut flat = Vec::with_capacity(live.saturating_mul(dim));
                let mut buf = vec![0.0f32; dim];
                let mut scratch_codes = Vec::with_capacity(dim);
                let mut next = 0u32;

                if self.ivf.is_empty() {
                    for local in 0..rq.flat.len() {
                        let old = rq.flat.row_at(local);
                        if !self.ids.is_live(old) {
                            continue;
                        }
                        rq.flat.reconstruct_vector_into(
                            local,
                            &[],
                            &rq.rotator,
                            &mut buf,
                            &mut scratch_codes,
                        );
                        if self.distance == Distance::Cosine {
                            simd::normalize_in_place(&mut buf);
                        }
                        flat.extend_from_slice(&buf);
                        if let Some(slot) = mapping.get_mut(old as usize) {
                            *slot = Some(next);
                        }
                        keep.push(old);
                        next += 1;
                    }
                } else {
                    for (cell, cell_list) in rq.cells.iter().enumerate() {
                        let centroid = self.ivf.centroid(cell, dim);
                        for local in 0..cell_list.len() {
                            let old = cell_list.row_at(local);
                            if !self.ids.is_live(old) {
                                continue;
                            }
                            cell_list.reconstruct_vector_into(
                                local,
                                centroid,
                                &rq.rotator,
                                &mut buf,
                                &mut scratch_codes,
                            );
                            if self.distance == Distance::Cosine {
                                simd::normalize_in_place(&mut buf);
                            }
                            flat.extend_from_slice(&buf);
                            if let Some(slot) = mapping.get_mut(old as usize) {
                                *slot = Some(next);
                            }
                            keep.push(old);
                            next += 1;
                        }
                    }
                }
                self.ids.compact(&mapping);
                self.meta.retain_rows(&keep);
                VectorStore::from_flat(dim, flat)
            }
        }
    }

    /// Resolve which concrete storage format should be active after `train()`.
    fn target_storage_quantization(&self, has_ivf: bool) -> Quantization {
        match self.options.quantization {
            Quantization::None => Quantization::None,
            Quantization::Sq8 => Quantization::Sq8,
            Quantization::RaBitQ4 => Quantization::RaBitQ4,
            Quantization::Auto => {
                if has_ivf && self.options.approximate && self.dim >= AUTO_RABITQ_MIN_DIM {
                    Quantization::RaBitQ4
                } else {
                    Quantization::None
                }
            }
        }
    }

    /// Train IVF, quantize storage according to `options.quantization`, and
    /// jointly calibrate `(nprobe, rerank_m, distance_ratio_alpha, patience)`.
    fn train(&mut self) {
        let live = self.ids.len();
        let dim = self.dim;

        if live == 0 || dim == 0 {
            self.ivf = Ivf::default();
            self.pq = Pq::default();
            self.codes.clear();
            self.nprobe = 0;
            self.rows_at_last_train = 0;
            return;
        }

        let f32_store = self.materialize_f32_for_training();
        self.storage = Storage::F32(f32_store);

        let build_ivf = live >= self.options.ivf_threshold;
        let target_quant = self.target_storage_quantization(build_ivf);

        if !build_ivf {
            self.ivf = Ivf::default();
            self.pq = Pq::default();
            self.codes.clear();
            self.nprobe = 0;
            self.distance_ratio_alpha = f32::INFINITY;
            self.patience = usize::MAX;
            self.finalize_flat_storage(target_quant);
            self.rows_at_last_train = self.storage.rows();
            return;
        }

        let wanted = self
            .options
            .nlist
            .unwrap_or_else(|| default_nlist_for(live, target_quant))
            .clamp(1, live);
        let sample_cap = wanted
            .saturating_mul(SAMPLES_PER_CENTROID)
            .clamp(wanted, MAX_TRAINING_SAMPLES.max(wanted));
        let sample = self.training_sample_f32(sample_cap);
        let sample_rows = sample.len() / dim;

        if sample_rows == 0 {
            self.ivf = Ivf::default();
            self.finalize_flat_storage(target_quant);
            self.rows_at_last_train = self.storage.rows();
            return;
        }

        let config = KMeansConfig {
            k: wanted.min(sample_rows),
            max_iter: KMEANS_ITERATIONS,
            tolerance: 0.001,
            seed: self.options.seed,
        };

        let (centroids, counts) = match kmeans::train_flat(&sample, sample_rows, dim, config) {
            Ok((centroids, counts)) if !counts.is_empty() => (centroids, counts),
            _ => {
                self.ivf = Ivf::default();
                self.finalize_flat_storage(target_quant);
                self.rows_at_last_train = self.storage.rows();
                return;
            }
        };

        let nlist = counts.len();
        self.ivf = Ivf {
            centroids,
            sq8_centroids: Sq8Store::default(),
            lists: CellLists::with_nlist(nlist),
            radii: OnceLock::new(),
        };

        // Assign all live f32 rows and lay them out contiguously cell-by-cell.
        self.assign_and_reorder_f32();
        self.ivf.rebuild_sq8_centroids(dim);
        self.rows_at_last_train = self.storage.rows();

        // Collect exact f32 holdout ground truth BEFORE dropping f32!
        let holdout = if self.options.nprobe.is_none() || target_quant == Quantization::RaBitQ4 {
            self.build_calibration_holdout_f32()
        } else {
            None
        };

        match target_quant {
            Quantization::None | Quantization::Auto => {
                self.train_pq();
                if let Some(nprobe) = self.options.nprobe {
                    self.nprobe = nprobe.clamp(1, nlist);
                    self.distance_ratio_alpha = f32::INFINITY;
                    self.patience = usize::MAX;
                } else if let Some(ref h) = holdout {
                    self.calibrate_f32_from_holdout(h);
                } else {
                    self.nprobe = self.default_nprobe();
                }
            }
            Quantization::Sq8 => {
                // Encode rotated cell residuals into SQ8, then drop f32!
                let sq8 = {
                    let Storage::F32(ref store) = self.storage else {
                        return;
                    };
                    let rotator = Rotator::new(dim, self.options.seed);
                    let rot_centroids =
                        rotate_centroids_flat(&rotator, &self.ivf.centroids, nlist, dim);
                    let mut sq_store = Sq8Store::with_capacity(dim, store.rows());
                    let mut res = vec![0.0f32; dim];
                    for cell in 0..nlist {
                        let (start, len) = self.ivf.lists.range(cell);
                        let centroid = self.ivf.centroid(cell, dim);
                        for offset in 0..len {
                            let row = (start + offset) as usize;
                            let vec = store.row(row);
                            let mut dot_rc = 0.0f32;
                            for i in 0..dim {
                                let r = vec[i] - centroid[i];
                                res[i] = r;
                                dot_rc += r * centroid[i];
                            }
                            let f_add = match self.distance {
                                Distance::Euclidean => simd::norm_sq(&res),
                                Distance::Cosine | Distance::DotProduct => -dot_rc,
                            };
                            rotator.rotate_in_place(&mut res);
                            sq_store.push_with_f_add(&res, f_add);
                        }
                    }
                    Sq8Storage {
                        rotator,
                        rot_centroids,
                        store: sq_store,
                    }
                };
                self.storage = Storage::Sq8(sq8);
                self.pq = Pq::default();
                self.codes.clear();

                if let Some(nprobe) = self.options.nprobe {
                    self.nprobe = nprobe.clamp(1, nlist);
                    self.distance_ratio_alpha = f32::INFINITY;
                    self.patience = usize::MAX;
                } else if let Some(ref h) = holdout {
                    self.calibrate_sq8_from_holdout(h);
                } else {
                    self.nprobe = self.default_nprobe();
                }
            }
            Quantization::RaBitQ4 => {
                // Encode per-cell residual 4-bit RaBitQ blocks, then drop f32!
                let rq_storage = self.build_rabitq4_cells_from_f32();
                self.storage = Storage::RaBitQ4(rq_storage);
                self.pq = Pq::default();
                self.codes.clear();

                if let Some(ref h) = holdout {
                    self.calibrate_rabitq4_from_holdout(h);
                } else {
                    self.nprobe = self
                        .options
                        .nprobe
                        .unwrap_or_else(|| self.default_nprobe())
                        .clamp(1, nlist);
                    self.rerank_m = DEFAULT_RABITQ_RERANK_M;
                    self.distance_ratio_alpha = f32::INFINITY;
                    self.patience = usize::MAX;
                }
            }
        }
    }

    fn finalize_flat_storage(&mut self, target_quant: Quantization) {
        let dim = self.dim;
        match target_quant {
            Quantization::None | Quantization::Auto => {}
            Quantization::Sq8 => {
                let sq8 = match &self.storage {
                    Storage::F32(store) => {
                        let rotator = Rotator::new(dim, self.options.seed);
                        let mut sq_store = Sq8Store::with_capacity(dim, store.rows());
                        let mut rot = vec![0.0f32; dim];
                        for row in 0..store.rows() {
                            rotator.rotate_into(store.row(row), &mut rot);
                            sq_store.push(&rot);
                        }
                        Sq8Storage {
                            rotator,
                            rot_centroids: Vec::new(),
                            store: sq_store,
                        }
                    }
                    _ => return,
                };
                self.storage = Storage::Sq8(sq8);
            }
            Quantization::RaBitQ4 => {
                let rq = match &self.storage {
                    Storage::F32(store) => {
                        let rows = store.rows();
                        let rotator = Rotator::new(dim, self.options.seed);
                        let mut flat = RaBitQBlockList::with_capacity(dim, rows, 0);
                        let mut scratch_rot = Vec::with_capacity(dim);
                        let mut scratch_codes = Vec::with_capacity(dim);
                        for row in 0..rows {
                            flat.push_vector(
                                row as u32,
                                store.row(row),
                                &[],
                                &rotator,
                                self.distance,
                                &mut scratch_rot,
                                &mut scratch_codes,
                            );
                        }
                        RaBitQStorage {
                            rotator,
                            rot_centroids: Vec::new(),
                            flat,
                            cells: Vec::new(),
                            slots: rows,
                        }
                    }
                    _ => return,
                };
                self.storage = Storage::RaBitQ4(rq);
            }
        }
    }

    fn build_rabitq4_cells_from_f32(&self) -> RaBitQStorage {
        let dim = self.dim;
        let nlist = self.ivf.nlist();
        let rotator = Rotator::new(dim, self.options.seed);
        let mut cells = Vec::with_capacity(nlist);
        let mut scratch_rot = Vec::with_capacity(dim);
        let mut scratch_codes = Vec::with_capacity(dim);
        let mut total_slots = 0usize;

        if let Storage::F32(store) = &self.storage {
            total_slots = store.rows();
            for cell in 0..nlist {
                let (start, len) = self.ivf.lists.range(cell);
                let centroid = self.ivf.centroid(cell, dim);
                let mut list = RaBitQBlockList::with_capacity(dim, len as usize, start);
                for offset in 0..len {
                    let row = start + offset;
                    list.push_vector(
                        row,
                        store.row(row as usize),
                        centroid,
                        &rotator,
                        self.distance,
                        &mut scratch_rot,
                        &mut scratch_codes,
                    );
                }
                cells.push(list);
            }
        }

        let rot_centroids = rotate_centroids_flat(&rotator, &self.ivf.centroids, nlist, dim);
        RaBitQStorage {
            rotator,
            rot_centroids,
            flat: RaBitQBlockList::new(dim),
            cells,
            slots: total_slots,
        }
    }

    fn assign_all_rows_f32(&mut self) {
        let Storage::F32(ref store) = self.storage else {
            return;
        };
        let dim = self.dim;
        let nlist = self.ivf.centroids.len() / dim.max(1);
        let mut raw_lists: Vec<Vec<u32>> = vec![Vec::new(); nlist];
        let mut radii = vec![0.0f32; nlist];

        if nlist > 0 {
            self.ivf.lists = CellLists::with_nlist(nlist);
            for row in 0..store.rows() {
                if !self.ids.is_live(row as u32) {
                    continue;
                }
                let (cell, dist_sq) = self.ivf.nearest_centroid(store.row(row), dim);
                raw_lists[cell].push(row as u32);
                let dist = dist_sq.sqrt();
                radii[cell] = if dist.is_finite() {
                    radii[cell].max(dist)
                } else {
                    f32::INFINITY
                };
            }
        }

        self.ivf.lists = CellLists::from_vecs(raw_lists);
        self.ivf.radii = OnceLock::from(radii);
    }

    /// Assign every live `f32` row to its nearest cell AND reorder the `f32`
    /// arena cell-by-cell so `ivf.lists` is 100% contiguous CSR ranges.
    fn assign_and_reorder_f32(&mut self) {
        let dim = self.dim;
        let nlist = self.ivf.centroids.len() / dim.max(1);
        let mut raw_lists: Vec<Vec<u32>> = vec![Vec::new(); nlist];
        let mut radii = vec![0.0f32; nlist];

        let slots = match &self.storage {
            Storage::F32(store) => {
                if nlist > 0 {
                    self.ivf.lists = CellLists::with_nlist(nlist);
                    for row in 0..store.rows() {
                        if !self.ids.is_live(row as u32) {
                            continue;
                        }
                        let (cell, dist_sq) = self.ivf.nearest_centroid(store.row(row), dim);
                        raw_lists[cell].push(row as u32);
                        let dist = dist_sq.sqrt();
                        radii[cell] = if dist.is_finite() {
                            radii[cell].max(dist)
                        } else {
                            f32::INFINITY
                        };
                    }
                }
                store.rows()
            }
            _ => return,
        };

        let mut mapping: Vec<Option<u32>> = vec![None; slots];
        let mut keep: Vec<u32> = Vec::with_capacity(self.ids.len());
        let mut ranges: Vec<(u32, u32)> = Vec::with_capacity(nlist);

        for list in &raw_lists {
            let start = keep.len() as u32;
            for &old_row in list {
                let new_row = keep.len() as u32;
                if let Some(slot) = mapping.get_mut(old_row as usize) {
                    *slot = Some(new_row);
                    keep.push(old_row);
                }
            }
            ranges.push((start, keep.len() as u32 - start));
        }

        self.ids.compact(&mapping);
        self.meta.retain_rows(&keep);
        if let Storage::F32(store) = &mut self.storage {
            store.retain_rows(&keep);
        }
        self.codes.clear();
        self.ivf.lists = CellLists::from_ranges(ranges);
        self.ivf.radii = OnceLock::from(radii);
    }

    fn compute_radii(&self) -> Vec<f32> {
        let dim = self.dim;
        let nlist = self.ivf.nlist();
        let mut radii = vec![0.0f32; nlist];

        match &self.storage {
            Storage::F32(store) => {
                for cell in 0..nlist {
                    let centroid = self.ivf.centroid(cell, dim);
                    let mut radius = 0.0f32;
                    self.ivf.lists.for_each_row(cell, |row| {
                        let dist = simd::l2_sq(store.row(row as usize), centroid).sqrt();
                        radius = if dist.is_finite() {
                            radius.max(dist)
                        } else {
                            f32::INFINITY
                        };
                    });
                    radii[cell] = radius;
                }
            }
            Storage::Sq8(sq8) => {
                let mut buf = vec![0.0f32; dim];
                for cell in 0..nlist {
                    let mut radius = 0.0f32;
                    self.ivf.lists.for_each_row(cell, |row| {
                        sq8.store.reconstruct_into(row as usize, &mut buf);
                        sq8.rotator.inverse_rotate_in_place(&mut buf);
                        // Residual `r = x - c`, so L2 distance from centroid is `||r||`.
                        let dist = simd::norm_sq(&buf).sqrt();
                        radius = if dist.is_finite() {
                            radius.max(dist)
                        } else {
                            f32::INFINITY
                        };
                    });
                    radii[cell] = radius;
                }
            }
            Storage::RaBitQ4(rq) => {
                let mut buf = vec![0.0f32; dim];
                let mut scratch = Vec::with_capacity(dim);
                for cell in 0..nlist {
                    let Some(cell_list) = rq.cells.get(cell) else {
                        continue;
                    };
                    let centroid = self.ivf.centroid(cell, dim);
                    let mut radius = 0.0f32;
                    for local in 0..cell_list.len() {
                        cell_list.reconstruct_vector_into(
                            local,
                            centroid,
                            &rq.rotator,
                            &mut buf,
                            &mut scratch,
                        );
                        let dist = simd::l2_sq(&buf, centroid).sqrt();
                        radius = if dist.is_finite() {
                            radius.max(dist)
                        } else {
                            f32::INFINITY
                        };
                    }
                    radii[cell] = radius;
                }
            }
        }

        radii
    }

    // -- Calibration helpers ----------------------------------------------

    fn build_calibration_holdout_f32(&self) -> Option<CalibrationHoldout> {
        let Storage::F32(store) = &self.storage else {
            return None;
        };
        let nlist = self.ivf.nlist();
        let live = self.ids.len();
        if nlist <= 1 || live < 2 {
            return None;
        }

        let k = CALIBRATION_K.min(live - 1);
        let step = live.div_ceil(CALIBRATION_QUERIES).max(1);
        let queries: Vec<u32> = self
            .ids
            .entries()
            .map(|(row, _)| row)
            .step_by(step)
            .collect();

        let mut cell_of = vec![u32::MAX; store.rows()];
        for cell in 0..nlist {
            self.ivf.lists.for_each_row(cell, |row| {
                if let Some(slot) = cell_of.get_mut(row as usize) {
                    *slot = cell as u32;
                }
            });
        }

        let mut found_at = vec![0usize; nlist];
        let mut rank_of = vec![0usize; nlist];
        let mut cases = Vec::with_capacity(queries.len());
        let mut ranked_orders = Vec::with_capacity(queries.len());

        for &row in &queries {
            let query = store.row(row as usize).to_vec();
            let (top, _, _) = self.pruned_top_f32(&query, k + 1);
            let truth: Vec<u32> = top
                .iter()
                .map(|&(_, r)| r)
                .filter(|&r| r != row)
                .take(k)
                .collect();

            let mut ranking = self.cell_scores(&query);
            ranking.sort_unstable_by(cmp_cell);
            for (rank, &(_, cell)) in ranking.iter().enumerate() {
                rank_of[cell as usize] = rank;
            }
            for &neighbour in &truth {
                if let Some(&rank) = cell_of
                    .get(neighbour as usize)
                    .and_then(|&cell| rank_of.get(cell as usize))
                {
                    found_at[rank] += 1;
                }
            }

            cases.push((query, row, truth));
            ranked_orders.push(ranking);
        }

        let total_truth: usize = cases.iter().map(|(_, _, t)| t.len()).sum();
        if total_truth == 0 {
            return None;
        }

        Some(CalibrationHoldout {
            k,
            nlist,
            total_truth,
            found_at,
            cases,
            ranked_orders,
        })
    }

    fn base_nprobe_from_holdout(&self, holdout: &CalibrationHoldout, target_recall: f32) -> usize {
        let needed = (target_recall * holdout.total_truth as f32).ceil() as usize;
        let mut nprobe = holdout.nlist;
        let mut covered = 0usize;
        for (rank, &count) in holdout.found_at.iter().enumerate() {
            covered += count;
            if covered >= needed {
                nprobe = rank + 1;
                break;
            }
        }
        nprobe.max(MIN_CALIBRATED_NPROBE).min(holdout.nlist)
    }

    fn scanned_fraction(&self, holdout: &CalibrationHoldout, nprobe: usize) -> f32 {
        let filed = self.ivf.lists.total_entries().max(1);
        let scanned: usize = holdout
            .ranked_orders
            .iter()
            .map(|order| {
                order
                    .iter()
                    .take(nprobe)
                    .map(|&(_, cell)| self.ivf.lists.cell_len(cell as usize))
                    .sum::<usize>()
            })
            .sum();
        scanned as f32 / (holdout.ranked_orders.len().max(1) * filed) as f32
    }

    fn measure_holdout_recall(
        &self,
        holdout: &CalibrationHoldout,
        nprobe: usize,
        rerank_m: usize,
        alpha: f32,
        patience: usize,
    ) -> usize {
        holdout
            .cases
            .iter()
            .zip(holdout.ranked_orders.iter())
            .map(|((query, row, truth), ranking)| {
                let slice = &ranking[..nprobe.min(ranking.len())];
                self.probe_ranked_cells(query, holdout.k + 1, slice, rerank_m, alpha, patience)
                    .top
                    .iter()
                    .map(|&(_, r)| r)
                    .filter(|r| r != row)
                    .take(holdout.k)
                    .filter(|r| truth.contains(r))
                    .count()
            })
            .sum()
    }

    fn calibrate_adaptive_early_stop(
        &mut self,
        holdout: &CalibrationHoldout,
        nprobe: usize,
        rerank_m: usize,
        needed: usize,
    ) {
        self.distance_ratio_alpha = f32::INFINITY;
        self.patience = usize::MAX;

        if self.distance == Distance::DotProduct || nprobe <= 4 || nprobe >= holdout.nlist {
            return;
        }

        // Adaptive early-stop must preserve a strict recall margin on the
        // leave-one-out calibration queries so unseen queries stay >= 0.96.
        let strict_needed = ((0.98 * holdout.total_truth as f32).ceil() as usize).min(needed.max(
            self.measure_holdout_recall(holdout, nprobe, rerank_m, f32::INFINITY, usize::MAX),
        ));
        let candidates: [(f32, usize); 3] = [(1.60, 4), (1.95, 6), (2.40, 8)];
        for &(alpha, patience) in &candidates {
            let hits = self.measure_holdout_recall(holdout, nprobe, rerank_m, alpha, patience);
            if hits >= strict_needed {
                self.distance_ratio_alpha = alpha;
                self.patience = patience;
                return;
            }
        }
    }

    fn calibrate_f32_nprobe(&mut self) -> usize {
        if let Some(h) = self.build_calibration_holdout_f32() {
            self.calibrate_f32_from_holdout(&h);
            self.nprobe
        } else {
            self.ivf.nlist().max(1)
        }
    }

    fn calibrate_f32_from_holdout(&mut self, holdout: &CalibrationHoldout) {
        let base = self.base_nprobe_from_holdout(holdout, TARGET_RECALL);
        let needed = (TARGET_RECALL * holdout.total_truth as f32).ceil() as usize;

        let flat = if self.scanned_fraction(holdout, base) >= EXACT_FALLBACK_FRACTION {
            holdout.nlist
        } else {
            base
        };

        if !self.uses_pq() {
            self.nprobe = flat;
            self.calibrate_adaptive_early_stop(holdout, flat, 0, needed);
            return;
        }

        let mut candidate = base;
        loop {
            if self.measure_holdout_recall(holdout, candidate, 0, f32::INFINITY, usize::MAX)
                >= needed
            {
                self.nprobe = candidate;
                self.distance_ratio_alpha = f32::INFINITY;
                self.patience = usize::MAX;
                return;
            }
            if candidate >= holdout.nlist {
                break;
            }
            candidate = (candidate * 2).min(holdout.nlist);
        }

        self.pq = Pq::default();
        self.codes.clear();
        self.nprobe = flat;
        self.calibrate_adaptive_early_stop(holdout, flat, 0, needed);
    }

    fn calibrate_sq8_from_holdout(&mut self, holdout: &CalibrationHoldout) {
        let needed = (TARGET_RECALL_QUANTIZED * holdout.total_truth as f32).ceil() as usize;
        // Cap probe growth at the cell count covering 99.5% of true neighbors:
        // probing empty/irrelevant cells beyond that cannot improve recall.
        let nprobe_cap = self.base_nprobe_from_holdout(holdout, 0.995);
        let ceiling_hits =
            self.measure_holdout_recall(holdout, nprobe_cap, 0, f32::INFINITY, usize::MAX);
        let goal = needed.min(ceiling_hits);

        let mut candidate = self
            .base_nprobe_from_holdout(holdout, TARGET_RECALL_QUANTIZED)
            .min(nprobe_cap);

        while candidate < nprobe_cap {
            if self.measure_holdout_recall(holdout, candidate, 0, f32::INFINITY, usize::MAX) >= goal
            {
                break;
            }
            candidate = ((candidate * 3) / 2).max(candidate + 2).min(nprobe_cap);
        }

        self.nprobe = candidate;
        self.calibrate_adaptive_early_stop(holdout, candidate, 0, goal);
    }

    fn calibrate_rabitq4_from_holdout(&mut self, holdout: &CalibrationHoldout) {
        let needed = (TARGET_RECALL_QUANTIZED * holdout.total_truth as f32).ceil() as usize;
        let m_grid = [128usize, 192, 256, 384];

        if let Some(fixed_nprobe) = self.options.nprobe {
            let nprobe = fixed_nprobe.clamp(1, holdout.nlist);
            self.nprobe = nprobe;
            self.distance_ratio_alpha = f32::INFINITY;
            self.patience = usize::MAX;
            let mut best_m = DEFAULT_RABITQ_RERANK_M;
            let mut best_hits = 0usize;
            for &m in &m_grid {
                let hits =
                    self.measure_holdout_recall(holdout, nprobe, m, f32::INFINITY, usize::MAX);
                if hits > best_hits {
                    best_hits = hits;
                    best_m = m;
                }
                if hits >= needed {
                    best_m = m;
                    break;
                }
            }
            self.rerank_m = best_m;
            return;
        }

        // Never probe past the cell count that already contains 99.5% of true
        // neighbors — extra cells only dilute Stage A and waste latency.
        let nprobe_cap = self.base_nprobe_from_holdout(holdout, 0.995);
        let ceiling_hits =
            self.measure_holdout_recall(holdout, nprobe_cap, 256, f32::INFINITY, usize::MAX);
        let goal = needed.min(ceiling_hits);

        let mut candidate = self
            .base_nprobe_from_holdout(holdout, TARGET_RECALL_QUANTIZED)
            .min(nprobe_cap);
        let mut chosen_nprobe = nprobe_cap;
        let mut chosen_m = 256usize;
        let mut found = false;

        loop {
            for &m in &m_grid {
                let hits =
                    self.measure_holdout_recall(holdout, candidate, m, f32::INFINITY, usize::MAX);
                if hits >= goal {
                    chosen_nprobe = candidate;
                    chosen_m = m;
                    found = true;
                    break;
                }
            }
            if found || candidate >= nprobe_cap {
                break;
            }
            candidate = ((candidate * 3) / 2).max(candidate + 2).min(nprobe_cap);
        }

        self.nprobe = chosen_nprobe;
        self.rerank_m = chosen_m;
        if found {
            self.calibrate_adaptive_early_stop(holdout, chosen_nprobe, chosen_m, goal);
        } else {
            self.distance_ratio_alpha = f32::INFINITY;
            self.patience = usize::MAX;
        }
    }

    fn encode_pq_row(&mut self, row: usize, cell: usize, vector: &[f32]) {
        let m = self.pq.m;
        if m == 0 {
            return;
        }
        let dim = self.dim;
        let centroid = self.ivf.centroid(cell, dim);
        if centroid.is_empty() {
            return;
        }

        let residual: Vec<f32> = vector
            .iter()
            .zip(centroid.iter())
            .map(|(v, c)| v - c)
            .collect();
        let code = self.pq.encode(&residual);

        let needed = (row + 1) * m;
        if self.codes.len() < needed {
            self.codes.resize(needed, 0);
        }
        self.codes[row * m..row * m + m].copy_from_slice(&code);
    }

    fn train_pq(&mut self) {
        let Storage::F32(ref store) = self.storage else {
            self.pq = Pq::default();
            self.codes.clear();
            return;
        };
        let rows = store.rows();
        let dim = self.dim;

        if rows < PQ_MIN_VECTORS
            || dim == 0
            || self.options.exact_rescore_only
            || self.distance == Distance::DotProduct
        {
            self.pq = Pq::default();
            self.codes.clear();
            return;
        }

        let m = self.options.pq_m.unwrap_or_else(|| default_pq_m(dim));
        if m == 0 || !dim.is_multiple_of(m) {
            self.pq = Pq::default();
            self.codes.clear();
            return;
        }

        let subvector_dim = dim / m;
        let ksub = self.options.pq_ksub.unwrap_or(64).clamp(2, 256).min(rows);

        let cap = ksub
            .saturating_mul(PQ_SAMPLES_PER_CODEWORD)
            .min(MAX_TRAINING_SAMPLES);
        let sample = self.residual_sample_f32(cap);
        let sample_rows = sample.len() / dim;

        if sample_rows < ksub {
            self.pq = Pq::default();
            self.codes.clear();
            return;
        }

        let mut codebooks = Vec::with_capacity(m * ksub * subvector_dim);

        for sub in 0..m {
            let start = sub * subvector_dim;
            let mut subvectors = Vec::with_capacity(sample_rows * subvector_dim);
            for index in 0..sample_rows {
                let base = index * dim + start;
                subvectors.extend_from_slice(&sample[base..base + subvector_dim]);
            }

            let config = KMeansConfig {
                k: ksub,
                max_iter: KMEANS_ITERATIONS,
                tolerance: 0.001,
                seed: self.options.seed ^ (sub as u64).wrapping_mul(0x9E37_79B9),
            };

            match kmeans::train_flat(&subvectors, sample_rows, subvector_dim, config) {
                Ok((flat, counts)) if counts.len() == ksub => {
                    codebooks.extend_from_slice(&flat);
                }
                _ => {
                    self.pq = Pq::default();
                    self.codes.clear();
                    return;
                }
            }
        }

        self.pq = Pq {
            m,
            ksub,
            subvector_dim,
            codebooks,
        };

        self.encode_all_pq();
    }

    fn encode_all_pq(&mut self) {
        let Storage::F32(ref store) = self.storage else {
            return;
        };
        let rows = store.rows();
        let m = self.pq.m;
        if m == 0 {
            self.codes.clear();
            return;
        }

        let dim = self.dim;
        let mut codes = vec![0u8; rows * m];

        for cell in 0..self.ivf.nlist() {
            let centroid = self.ivf.centroid(cell, dim);
            self.ivf.lists.for_each_row(cell, |row| {
                if !self.ids.is_live(row) || row as usize >= rows {
                    return;
                }
                let row = row as usize;
                let residual: Vec<f32> = store
                    .row(row)
                    .iter()
                    .zip(centroid.iter())
                    .map(|(v, c)| v - c)
                    .collect();
                let code = self.pq.encode(&residual);
                codes[row * m..row * m + m].copy_from_slice(&code);
            });
        }

        self.codes = codes;
    }

    fn training_sample_f32(&self, max_samples: usize) -> Vec<f32> {
        let Storage::F32(ref store) = self.storage else {
            return Vec::new();
        };
        let dim = self.dim;
        let live = self.ids.len();
        if live == 0 || dim == 0 || max_samples == 0 {
            return Vec::new();
        }

        let step = live.div_ceil(max_samples).max(1);
        let mut out = Vec::with_capacity(live.min(max_samples) * dim);

        for (taken, row) in self.ids.live_bits().iter_ones().enumerate() {
            if !taken.is_multiple_of(step) {
                continue;
            }
            out.extend_from_slice(store.row(row as usize));
            if out.len() / dim >= max_samples {
                break;
            }
        }
        out
    }

    fn residual_sample_f32(&self, max_samples: usize) -> Vec<f32> {
        let Storage::F32(ref store) = self.storage else {
            return Vec::new();
        };
        let dim = self.dim;
        let live = self.ids.len();
        if live == 0 || dim == 0 || self.ivf.is_empty() || max_samples == 0 {
            return Vec::new();
        }

        let step = live.div_ceil(max_samples).max(1);
        let mut out = Vec::with_capacity(live.min(max_samples) * dim);
        let mut taken = 0usize;

        for cell in 0..self.ivf.nlist() {
            let centroid = self.ivf.centroid(cell, dim);
            let mut stop = false;
            self.ivf.lists.for_each_row(cell, |row| {
                if stop || !self.ids.is_live(row) {
                    return;
                }
                let pick = taken.is_multiple_of(step);
                taken += 1;
                if !pick {
                    return;
                }
                for (v, c) in store.row(row as usize).iter().zip(centroid.iter()) {
                    out.push(v - c);
                }
                if out.len() / dim >= max_samples {
                    stop = true;
                }
            });
            if stop {
                break;
            }
        }

        out
    }

    // -- snapshot ---------------------------------------------------------

    /// Build a legacy `LVD2` [`Snapshot`] struct. Only live rows are written,
    /// renumbered densely.
    pub fn to_snapshot(&self) -> Snapshot {
        let dim = self.dim;
        let count = self.ids.len();
        let mut data = Vec::with_capacity(count * dim);
        let mut cache = Vec::with_capacity(count);
        let mut ids = Vec::with_capacity(count);

        match &self.storage {
            Storage::F32(store) => {
                for (row, id) in self.ids.entries() {
                    let vec = store.row(row as usize);
                    data.extend_from_slice(vec);
                    cache.push(simd::norm_sq(vec));
                    ids.push(id.to_string());
                }
            }
            Storage::Sq8(sq8) => {
                let mut buf = vec![0.0f32; dim];
                if self.ivf.is_empty() {
                    for (row, id) in self.ids.entries() {
                        sq8.store.reconstruct_into(row as usize, &mut buf);
                        sq8.rotator.inverse_rotate_in_place(&mut buf);
                        data.extend_from_slice(&buf);
                        cache.push(simd::norm_sq(&buf));
                        ids.push(id.to_string());
                    }
                } else {
                    for cell in 0..self.ivf.nlist() {
                        let centroid = self.ivf.centroid(cell, dim);
                        self.ivf.lists.for_each_row(cell, |row| {
                            let Some(id) = self.ids.id_of(row as usize) else {
                                return;
                            };
                            sq8.store.reconstruct_into(row as usize, &mut buf);
                            sq8.rotator.inverse_rotate_in_place(&mut buf);
                            for (b, &c) in buf.iter_mut().zip(centroid.iter()) {
                                *b += c;
                            }
                            data.extend_from_slice(&buf);
                            cache.push(simd::norm_sq(&buf));
                            ids.push(id.to_string());
                        });
                    }
                }
            }
            Storage::RaBitQ4(rq) => {
                let mut buf = vec![0.0f32; dim];
                let mut scratch = Vec::with_capacity(dim);
                if self.ivf.is_empty() {
                    for local in 0..rq.flat.len() {
                        let row = rq.flat.row_at(local);
                        let Some(id) = self.ids.id_of(row as usize) else {
                            continue;
                        };
                        rq.flat.reconstruct_vector_into(
                            local,
                            &[],
                            &rq.rotator,
                            &mut buf,
                            &mut scratch,
                        );
                        data.extend_from_slice(&buf);
                        cache.push(simd::norm_sq(&buf));
                        ids.push(id.to_string());
                    }
                } else {
                    for (cell, cell_list) in rq.cells.iter().enumerate() {
                        let centroid = self.ivf.centroid(cell, dim);
                        for local in 0..cell_list.len() {
                            let row = cell_list.row_at(local);
                            let Some(id) = self.ids.id_of(row as usize) else {
                                continue;
                            };
                            cell_list.reconstruct_vector_into(
                                local,
                                centroid,
                                &rq.rotator,
                                &mut buf,
                                &mut scratch,
                            );
                            data.extend_from_slice(&buf);
                            cache.push(simd::norm_sq(&buf));
                            ids.push(id.to_string());
                        }
                    }
                }
            }
        }

        let mut remap: Vec<Option<u32>> = vec![None; self.storage.rows()];
        for (dense, (row, _)) in self.ids.entries().enumerate() {
            if let Some(slot) = remap.get_mut(row as usize) {
                *slot = Some(dense as u32);
            }
        }

        let mut lists: Vec<Vec<u32>> = Vec::with_capacity(self.ivf.nlist());
        for cell in 0..self.ivf.nlist() {
            let mut list = Vec::new();
            self.ivf.lists.for_each_row(cell, |row| {
                if let Some(mapped) = remap.get(row as usize).copied().flatten() {
                    list.push(mapped);
                }
            });
            lists.push(list);
        }

        let mut codes = Vec::new();
        if !self.pq.is_empty() {
            codes.reserve(count * self.pq.m);
            for (row, _) in self.ids.entries() {
                let start = row as usize * self.pq.m;
                if let Some(slice) = self.codes.get(start..start + self.pq.m) {
                    codes.extend_from_slice(slice);
                } else {
                    codes.resize(codes.len() + self.pq.m, 0);
                }
            }
        }

        let pq = if self.pq.is_empty() {
            None
        } else {
            Some(PqSnapshot {
                m: self.pq.m as u32,
                ksub: self.pq.ksub as u32,
                subvector_dim: self.pq.subvector_dim as u32,
                codebooks: self.pq.codebooks.clone(),
            })
        };

        Snapshot {
            distance: self.distance,
            dim: dim as u32,
            count: count as u32,
            data,
            cache,
            ids,
            nlist: self.ivf.nlist() as u32,
            nprobe: self.nprobe as u32,
            centroids: self.ivf.centroids.clone(),
            lists,
            pq,
            codes,
        }
    }

    /// Serialise. Writes streaming `LVD3` for quantized engines (`Sq8` /
    /// `RaBitQ4`) or engines carrying metadata payloads, and streaming `LVD2`
    /// for exact `f32` engines without metadata (keeping full compatibility
    /// with v2 readers).
    pub fn serialize(&self, compressed: bool) -> EngineResult<Vec<u8>> {
        match self.storage {
            Storage::F32(_) if self.meta.is_empty() => codec::write_engine_v2(self, compressed),
            _ => codec::write_engine_v3(self, compressed),
        }
    }

    /// Explicitly serialise in the streaming `LVD3` format for any storage mode
    /// (`None`/`f32`, `Sq8`, or `RaBitQ4`).
    pub fn serialize_v3(&self, compressed: bool) -> EngineResult<Vec<u8>> {
        codec::write_engine_v3(self, compressed)
    }
}

// ---------------------------------------------------------------------------
// Scoring helpers
// ---------------------------------------------------------------------------

#[inline]
fn score_f32_row(store: &VectorStore, distance: Distance, row: usize, query: &[f32]) -> f32 {
    let vector = store.row(row);
    match distance {
        Distance::Euclidean => {
            let score = simd::l2_sq(vector, query);
            if score.is_nan() { f32::INFINITY } else { score }
        }
        Distance::DotProduct => {
            let score = -simd::dot(vector, query);
            if score.is_nan() { f32::INFINITY } else { score }
        }
        Distance::Cosine => {
            let value = 1.0 - simd::dot(vector, query);
            if value.is_nan() {
                1.0
            } else {
                value.clamp(0.0, 2.0)
            }
        }
    }
}

#[inline]
fn score_f32_rows_4(
    store: &VectorStore,
    distance: Distance,
    r0: usize,
    r1: usize,
    r2: usize,
    r3: usize,
    query: &[f32],
) -> [f32; 4] {
    let v0 = store.row(r0);
    let v1 = store.row(r1);
    let v2 = store.row(r2);
    let v3 = store.row(r3);
    match distance {
        Distance::Euclidean => {
            let d = simd::l2_sq_1x4(query, v0, v1, v2, v3);
            [
                if d[0].is_nan() { f32::INFINITY } else { d[0] },
                if d[1].is_nan() { f32::INFINITY } else { d[1] },
                if d[2].is_nan() { f32::INFINITY } else { d[2] },
                if d[3].is_nan() { f32::INFINITY } else { d[3] },
            ]
        }
        Distance::DotProduct => {
            let d = simd::dot_1x4(query, v0, v1, v2, v3);
            [
                if d[0].is_nan() { f32::INFINITY } else { -d[0] },
                if d[1].is_nan() { f32::INFINITY } else { -d[1] },
                if d[2].is_nan() { f32::INFINITY } else { -d[2] },
                if d[3].is_nan() { f32::INFINITY } else { -d[3] },
            ]
        }
        Distance::Cosine => {
            let d = simd::dot_1x4(query, v0, v1, v2, v3);
            let fin = |val: f32| {
                let s = 1.0 - val;
                if s.is_nan() { 1.0 } else { s.clamp(0.0, 2.0) }
            };
            [fin(d[0]), fin(d[1]), fin(d[2]), fin(d[3])]
        }
    }
}

fn validate_vector(id: &str, vector: &[f32]) -> EngineResult<()> {
    if vector.is_empty() {
        return Err(EngineError::new(format!("vector for id {id:?} is empty")));
    }
    if let Some(position) = vector.iter().position(|value| !value.is_finite()) {
        return Err(EngineError::new(format!(
            "vector for id {id:?} has a non-finite value (NaN or infinity) at index {position}"
        )));
    }
    Ok(())
}

fn lists_cover_rows_once(lists: &[Vec<u32>], count: usize) -> bool {
    let mut seen = vec![false; count];
    for list in lists {
        for &row in list {
            match seen.get_mut(row as usize) {
                Some(slot) if !*slot => *slot = true,
                _ => return false,
            }
        }
    }
    seen.iter().all(|&covered| covered)
}

// ---------------------------------------------------------------------------
// Calibration & Outcome types
// ---------------------------------------------------------------------------

struct CalibrationHoldout {
    k: usize,
    nlist: usize,
    total_truth: usize,
    found_at: Vec<usize>,
    cases: Vec<(Vec<f32>, u32, Vec<u32>)>,
    ranked_orders: Vec<Vec<(f32, u32)>>,
}

/// One search hit.
#[derive(Debug, Clone, PartialEq)]
pub struct Neighbor {
    pub id: String,
    pub distance: f32,
}

/// Result of a search, with diagnostics.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SearchOutcome {
    pub neighbors: Vec<Neighbor>,
    pub candidates_scored: usize,
    pub rescored: usize,
    pub cells_probed: usize,
    pub exact: bool,
    pub total_matched: Option<usize>,
}

struct Probe {
    top: Vec<(f32, u32)>,
    scored: usize,
    rescored: usize,
    cells: usize,
}

#[inline]
fn cmp_cell(a: &(f32, u32), b: &(f32, u32)) -> Ordering {
    cmp_score(a.0, b.0).then(a.1.cmp(&b.1))
}

#[inline]
fn cmp_score(a: f32, b: f32) -> Ordering {
    a.total_cmp(&b)
}

// ---------------------------------------------------------------------------
// Collectors
// ---------------------------------------------------------------------------

const SMALL_K_THRESHOLD: usize = 64;

#[inline]
fn cmp_entry(a: (f32, u32), b: (f32, u32)) -> Ordering {
    cmp_score(a.0, b.0).then_with(|| b.1.cmp(&a.1))
}

#[derive(Clone, Copy, Debug)]
struct HeapEntry {
    score: f32,
    row: u32,
}

impl PartialEq for HeapEntry {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.row == other.row
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        cmp_entry((self.score, self.row), (other.score, other.row))
    }
}

enum TopCollector {
    Small {
        buf: Vec<(f32, u32)>,
        k: usize,
    },
    Heap {
        heap: BinaryHeap<HeapEntry>,
        k: usize,
    },
}

impl TopCollector {
    fn new(k: usize) -> Self {
        if k <= SMALL_K_THRESHOLD {
            Self::Small {
                buf: Vec::with_capacity(k.saturating_add(1)),
                k,
            }
        } else {
            Self::Heap {
                heap: BinaryHeap::with_capacity(k.saturating_add(1)),
                k,
            }
        }
    }

    #[inline]
    fn push(&mut self, score: f32, row: u32) {
        match self {
            Self::Small { buf, k } => {
                let k = *k;
                if k == 0 {
                    return;
                }
                let entry = (score, row);
                if buf.len() < k {
                    let pos = buf.partition_point(|&e| cmp_entry(e, entry) == Ordering::Less);
                    buf.insert(pos, entry);
                    return;
                }
                let Some(&worst) = buf.last() else {
                    return;
                };
                if score > worst.0 {
                    return;
                }
                if cmp_entry(entry, worst) == Ordering::Less {
                    let pos = buf.partition_point(|&e| cmp_entry(e, entry) == Ordering::Less);
                    buf.insert(pos, entry);
                    buf.pop();
                }
            }
            Self::Heap { heap, k } => {
                let k = *k;
                if k == 0 {
                    return;
                }
                let entry = HeapEntry { score, row };
                if heap.len() < k {
                    heap.push(entry);
                    return;
                }
                if let Some(mut top) = heap.peek_mut() {
                    if score > top.score {
                        return;
                    }
                    if entry < *top {
                        *top = entry;
                    }
                }
            }
        }
    }

    #[inline]
    fn worst_score(&self) -> Option<f32> {
        match self {
            Self::Small { buf, k } if buf.len() >= *k => buf.last().map(|&(s, _)| s),
            Self::Heap { heap, k } if heap.len() >= *k => heap.peek().map(|e| e.score),
            _ => None,
        }
    }

    fn into_sorted_vec(self) -> Vec<(f32, u32)> {
        match self {
            Self::Small { buf, .. } => buf,
            Self::Heap { heap, .. } => heap
                .into_sorted_vec()
                .into_iter()
                .map(|e| (e.score, e.row))
                .collect(),
        }
    }
}

/// Bounded max-heap collecting top-`M` Stage A 1-bit FastScan survivors.
#[derive(Clone, Copy, Debug)]
struct StageAEntry {
    score: f32,
    q_slot: u32,
    local: u32,
    row: u32,
}

impl PartialEq for StageAEntry {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.row == other.row
    }
}

impl Eq for StageAEntry {}

impl PartialOrd for StageAEntry {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for StageAEntry {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        cmp_entry((self.score, self.row), (other.score, other.row))
    }
}

struct StageACollector {
    heap: BinaryHeap<StageAEntry>,
    limit: usize,
}

impl StageACollector {
    fn new(limit: usize) -> Self {
        Self {
            heap: BinaryHeap::with_capacity(limit.saturating_add(1)),
            limit,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.heap.len()
    }

    #[inline]
    fn worst_score(&self) -> Option<f32> {
        if self.heap.len() >= self.limit {
            self.heap.peek().map(|e| e.score)
        } else {
            None
        }
    }

    #[inline]
    fn push(&mut self, score: f32, q_slot: u32, local: u32, row: u32) {
        if self.limit == 0 {
            return;
        }
        let entry = StageAEntry {
            score,
            q_slot,
            local,
            row,
        };
        if self.heap.len() < self.limit {
            self.heap.push(entry);
            return;
        }
        if let Some(mut worst) = self.heap.peek_mut() {
            if score > worst.score {
                return;
            }
            if entry < *worst {
                *worst = entry;
            }
        }
    }

    fn into_vec(self) -> Vec<(f32, u32, u32, u32)> {
        self.heap
            .into_vec()
            .into_iter()
            .map(|e| (e.score, e.q_slot, e.local, e.row))
            .collect()
    }
}

fn default_nlist(rows: usize) -> usize {
    if rows == 0 {
        return 0;
    }
    ((rows as f64).sqrt().round() as usize).clamp(1, rows)
}

fn default_nlist_for(rows: usize, _quantization: Quantization) -> usize {
    default_nlist(rows)
}

fn default_pq_m(dim: usize) -> usize {
    if dim == 0 {
        return 0;
    }
    let mut m = (dim / 8).clamp(1, 16);
    while m > 1 && !dim.is_multiple_of(m) {
        m -= 1;
    }
    m
}

// ---------------------------------------------------------------------------
// Free-function API
// ---------------------------------------------------------------------------

pub fn index(data: &[Embedding], ids: &[String]) -> EngineResult<Engine> {
    Engine::build(data, ids, IndexOptions::default())
}

pub fn search(engine: &Engine, query: &[f32], k: usize) -> EngineResult<SearchOutcome> {
    engine.search(query, k)
}

pub fn search_exact(engine: &Engine, query: &[f32], k: usize) -> EngineResult<SearchOutcome> {
    engine.search_exact(query, k)
}

pub fn add(engine: &mut Engine, id: String, vector: &[f32]) -> EngineResult<()> {
    engine.add(id, vector)
}

pub fn upsert(engine: &mut Engine, id: String, vector: &[f32]) -> EngineResult<()> {
    engine.upsert(id, vector)
}

pub fn upsert_many(engine: &mut Engine, items: &[(String, Embedding)]) -> EngineResult<()> {
    engine.upsert_many(items)
}

pub fn remove(engine: &mut Engine, ids: &[String]) -> EngineResult<()> {
    engine.remove(ids)
}

pub fn size(engine: &Engine) -> usize {
    engine.len()
}

pub fn clear(engine: &mut Engine) {
    engine.clear()
}

pub fn dump(engine: &Engine) -> EngineResult<Vec<u8>> {
    engine.serialize(true)
}

pub fn dump_compressed(engine: &Engine, compressed: bool) -> EngineResult<Vec<u8>> {
    engine.serialize(compressed)
}

pub fn load(bytes: &[u8]) -> EngineResult<Engine> {
    load_with_options(bytes, IndexOptions::default())
}

pub fn load_with_options(bytes: &[u8], options: IndexOptions) -> EngineResult<Engine> {
    codec::load_engine(bytes, options)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn splitmix(mut z: u64) -> u64 {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn pseudo(seed: u64, len: usize) -> Vec<f32> {
        let mut state = splitmix(seed) | 1;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    }

    fn corpus(count: usize, dim: usize) -> Vec<Embedding> {
        (0..count).map(|i| pseudo(0x1000 + i as u64, dim)).collect()
    }

    fn ids_of(count: usize) -> Vec<String> {
        (0..count).map(|i| format!("id-{i}")).collect()
    }

    fn options() -> IndexOptions {
        IndexOptions {
            ivf_threshold: 256,
            ..Default::default()
        }
    }

    fn exact_options() -> IndexOptions {
        IndexOptions {
            approximate: false,
            ..options()
        }
    }

    #[test]
    fn build_and_search() {
        let data = corpus(500, 16);
        let ids = ids_of(500);
        let engine = Engine::build(&data, &ids, options()).expect("build");

        assert_eq!(engine.len(), 500);
        assert!(engine.is_indexed());

        let outcome = engine.search(&data[42], 5).expect("search");
        assert_eq!(outcome.neighbors.len(), 5);
        assert_eq!(outcome.neighbors[0].id, "id-42");
        assert!(outcome.neighbors[0].distance < 1e-5);

        for pair in outcome.neighbors.windows(2) {
            assert!(pair[0].distance <= pair[1].distance + 1e-6);
        }
    }

    #[test]
    fn incremental_add_matches_exact() {
        let data = corpus(300, 32);
        let ids = ids_of(300);
        let mut engine = Engine::build(&data, &ids, options()).expect("build");

        let extra = corpus(50, 32);
        for (i, vector) in extra.iter().enumerate() {
            engine.add(format!("extra-{i}"), vector).expect("add");
        }
        assert_eq!(engine.len(), 350);

        let query = &extra[7];
        let outcome = engine.search(query, 3).expect("search");
        assert_eq!(outcome.neighbors[0].id, "extra-7");

        let exact = engine.search_exact(query, 3).expect("search_exact");
        assert_eq!(exact.neighbors[0].id, "extra-7");
    }

    #[test]
    fn add_is_cheap() {
        let data = corpus(2000, 32);
        let engine = Engine::build(&data, &ids_of(2000), options()).expect("build");
        let before = engine.rows_at_last_train;

        let mut engine = engine;
        for i in 0..200 {
            engine
                .add(format!("new-{i}"), &pseudo(0x9999 + i, 32))
                .expect("add");
        }

        assert_eq!(
            engine.rows_at_last_train, before,
            "inserting 200 of 2000 vectors should not trigger a retrain"
        );
    }

    #[test]
    fn duplicate_and_dimension_errors() {
        let mut engine =
            Engine::build(&corpus(10, 8), &ids_of(10), IndexOptions::default()).expect("build");

        assert!(engine.add("id-0".to_string(), &[0.0; 8]).is_err());
        assert!(engine.add("fresh".to_string(), &[0.0; 5]).is_err());
        assert!(engine.add_many(&[("a".to_string(), vec![0.0; 8])]).is_ok());
        assert!(engine.add_many(&[("a".to_string(), vec![0.0; 8])]).is_err());
    }

    #[test]
    fn remove_tombstones_then_compacts() {
        let mut engine = Engine::build(&corpus(100, 16), &ids_of(100), options()).expect("build");

        engine
            .remove(&(0..20).map(|i| format!("id-{i}")).collect::<Vec<_>>())
            .expect("remove");
        assert_eq!(engine.len(), 80);
        assert_eq!(engine.dead_rows(), 20);

        engine
            .remove(&(20..45).map(|i| format!("id-{i}")).collect::<Vec<_>>())
            .expect("remove");
        assert_eq!(engine.len(), 55);
        assert_eq!(engine.dead_rows(), 0);

        assert!(!engine.contains("id-0"));
        assert!(engine.contains("id-99"));

        let outcome = engine.search(&pseudo(0x1000 + 99, 16), 5).expect("search");
        assert!(!outcome.neighbors.is_empty());
        for neighbor in &outcome.neighbors {
            assert!(engine.contains(&neighbor.id));
        }
    }

    #[test]
    fn remove_unknown_id_is_idempotent() {
        let mut engine =
            Engine::build(&corpus(10, 8), &ids_of(10), IndexOptions::default()).expect("build");
        engine
            .remove(&["nope".to_string(), "id-0".to_string(), "nope".to_string()])
            .expect("idempotent remove");
        assert_eq!(engine.len(), 9);
        assert!(!engine.contains("id-0"));
        engine.remove(&["nope".to_string()]).expect("missing only");
        assert_eq!(engine.len(), 9);
    }

    #[test]
    fn removing_everything_resets() {
        let mut engine = Engine::build(&corpus(10, 8), &ids_of(10), options()).expect("build");
        let all: Vec<String> = ids_of(10);
        engine.remove(&all).expect("remove all");

        assert!(engine.is_empty());
        assert_eq!(engine.dim(), 0);
        assert_eq!(
            engine.search(&[0.0; 8], 5).expect("search").neighbors.len(),
            0
        );
    }

    #[test]
    fn empty_and_degenerate_inputs() {
        let engine = Engine::build(&[], &[], options()).expect("build");
        assert!(engine.is_empty());
        assert_eq!(
            engine
                .search(&[1.0, 2.0], 3)
                .expect("search")
                .neighbors
                .len(),
            0
        );
        assert!(Engine::build(&[vec![]], &["empty".to_string()], options()).is_err());
        assert!(
            Engine::build(
                &[vec![1.0, 2.0], vec![1.0, 2.0, 3.0]],
                &["a".to_string(), "b".to_string()],
                options()
            )
            .is_err()
        );
        assert!(Engine::build(&corpus(3, 4), &ids_of(2), options()).is_err());

        let engine = Engine::build(&corpus(10, 4), &ids_of(10), options()).expect("build");
        assert_eq!(
            engine.search(&[0.0; 4], 0).expect("search").neighbors.len(),
            0
        );
        assert_eq!(
            engine
                .search(&[0.0; 4], 100)
                .expect("search")
                .neighbors
                .len(),
            10
        );
    }

    #[test]
    fn zero_and_extreme_queries_do_not_produce_nan() {
        let mut data = corpus(50, 8);
        data.push(vec![f32::MAX; 8]);
        data.push(vec![f32::MIN; 8]);
        data.push(vec![0.0; 8]);

        let mut ids = ids_of(50);
        ids.push("max".into());
        ids.push("min".into());
        ids.push("zero".into());

        let engine = Engine::build(&data, &ids, options()).expect("build");

        for query in [
            vec![0.0f32; 8],
            vec![1.0f32; 8],
            vec![-1.0f32; 8],
            vec![f32::MAX; 8],
            vec![f32::MIN; 8],
        ] {
            let outcome = engine.search(&query, 5).expect("search");
            assert!(!outcome.neighbors.is_empty());
            for neighbor in &outcome.neighbors {
                assert!(!neighbor.distance.is_nan());
            }
        }
    }

    #[test]
    fn cosine_is_scale_invariant() {
        let data = vec![
            vec![1.0f32, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
        ];
        let ids = vec!["x".to_string(), "y".to_string(), "z".to_string()];
        let engine = Engine::build(
            &data,
            &ids,
            IndexOptions {
                distance: Distance::Cosine,
                ..options()
            },
        )
        .expect("build");

        let outcome = engine.search(&[100.0, 0.0, 0.0, 0.0], 1).expect("search");
        assert_eq!(outcome.neighbors[0].id, "x");
        assert!(outcome.neighbors[0].distance.abs() < 1e-5);

        let outcome = engine.search(&[0.0; 4], 2).expect("search");
        assert_eq!(outcome.neighbors.len(), 2);
        assert!(
            outcome
                .neighbors
                .iter()
                .all(|n| (n.distance - 1.0).abs() < 1e-6)
        );
    }

    #[test]
    fn dot_product_ranks_by_magnitude() {
        let data = vec![vec![1.0f32, 0.0], vec![5.0, 0.0], vec![0.0, 9.0]];
        let ids = vec!["small".to_string(), "big".to_string(), "orth".to_string()];
        let engine = Engine::build(
            &data,
            &ids,
            IndexOptions {
                distance: Distance::DotProduct,
                ..options()
            },
        )
        .expect("build");

        let outcome = engine.search(&[1.0, 0.0], 3).expect("search");
        assert_eq!(outcome.neighbors[0].id, "big");
        assert!((outcome.neighbors[0].distance - 5.0).abs() < 1e-5);
    }

    #[test]
    fn snapshot_round_trip_preserves_answers() {
        let data = corpus(800, 24);
        let ids = ids_of(800);
        let engine = Engine::build(&data, &ids, options()).expect("build");

        for compressed in [false, true] {
            let bytes = engine.serialize(compressed).expect("serialize");
            let restored = load(&bytes).expect("load");

            assert_eq!(restored.len(), engine.len());
            assert_eq!(restored.dim(), engine.dim());
            assert_eq!(restored.distance(), engine.distance());
            assert_eq!(restored.is_indexed(), engine.is_indexed());

            for query_index in [0usize, 7, 400, 799] {
                let original = engine.search(&data[query_index], 10).expect("search");
                let loaded = restored.search(&data[query_index], 10).expect("search");
                assert_eq!(original.neighbors, loaded.neighbors, "query {query_index}");
            }
        }
    }

    #[test]
    fn snapshot_after_mutation_round_trips() {
        let data = corpus(600, 16);
        let mut engine = Engine::build(&data, &ids_of(600), options()).expect("build");

        for i in 0..50 {
            engine
                .add(format!("late-{i}"), &pseudo(0x2000 + i, 16))
                .expect("add");
        }
        engine
            .remove(&(0..30).map(|i| format!("id-{i}")).collect::<Vec<_>>())
            .expect("remove");

        let bytes = engine.serialize(true).expect("serialize");
        let restored = load(&bytes).expect("load");

        assert_eq!(restored.len(), engine.len());
        for query_index in [0usize, 100, 550] {
            let original = engine.search(&data[query_index], 5).expect("search");
            let loaded = restored.search(&data[query_index], 5).expect("search");
            assert_eq!(original.neighbors, loaded.neighbors);
        }
    }

    #[test]
    fn rejects_corrupt_snapshot_without_panicking() {
        let engine = Engine::build(&corpus(100, 8), &ids_of(100), options()).expect("build");
        let bytes = engine.serialize(true).expect("serialize");

        for cut in [0usize, 1, 8, 15, bytes.len() / 3, bytes.len() - 1] {
            assert!(load(&bytes[..cut]).is_err());
        }

        let mut flipped = bytes.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 0x5A;
        assert!(load(&flipped).is_err());
    }

    #[test]
    fn recall_is_high_against_ground_truth() {
        let data = corpus(4000, 32);
        let ids = ids_of(4000);
        let engine = Engine::build(
            &data,
            &ids,
            IndexOptions {
                ivf_threshold: 256,
                exact_rescore_only: true,
                nprobe: Some(16),
                ..Default::default()
            },
        )
        .expect("build");

        let mut hits = 0usize;
        let queries = 50usize;

        for query_index in (0..4000).step_by(4000 / queries) {
            let truth = engine
                .search_exact(&data[query_index], 10)
                .expect("search_exact");
            let approx = engine.search(&data[query_index], 10).expect("search");

            let truth_ids: HashSet<&str> = truth.neighbors.iter().map(|n| n.id.as_str()).collect();
            hits += approx
                .neighbors
                .iter()
                .filter(|n| truth_ids.contains(n.id.as_str()))
                .count();
        }

        let recall = hits as f32 / (queries * 10) as f32;
        assert!(recall > 0.8, "recall@{queries} was {recall}");
    }

    #[test]
    fn pq_index_recall_is_acceptable() {
        let data = corpus(6000, 32);
        let ids = ids_of(6000);
        let engine = Engine::build(
            &data,
            &ids,
            IndexOptions {
                ivf_threshold: 256,
                nlist: Some(46),
                nprobe: Some(24),
                exact_rescore_only: false,
                approximate: true,
                ..Default::default()
            },
        )
        .expect("build");

        assert!(engine.has_pq());

        let mut hits = 0usize;
        let queries = 50usize;

        for query_index in (0..6000).step_by(6000 / queries) {
            let truth = engine
                .search_exact(&data[query_index], 10)
                .expect("search_exact");
            let approx = engine.search(&data[query_index], 10).expect("search");

            let truth_ids: HashSet<&str> = truth.neighbors.iter().map(|n| n.id.as_str()).collect();
            hits += approx
                .neighbors
                .iter()
                .filter(|n| truth_ids.contains(n.id.as_str()))
                .count();
        }

        let recall = hits as f32 / (queries * 10) as f32;
        assert!(recall > 0.5, "PQ recall@{queries} was {recall}");
    }

    #[test]
    fn clear_resets_everything() {
        let mut engine = Engine::build(&corpus(500, 16), &ids_of(500), options()).expect("build");
        assert!(engine.is_indexed());

        engine.clear();
        assert!(engine.is_empty());
        assert!(!engine.is_indexed());
        assert_eq!(engine.dim(), 0);
        assert_eq!(
            engine
                .search(&[0.0; 16], 5)
                .expect("search")
                .neighbors
                .len(),
            0
        );

        engine
            .add("fresh".to_string(), &[1.0; 16])
            .expect("add after clear");
        assert_eq!(engine.len(), 1);
    }

    #[test]
    fn query_dimension_mismatch_and_empty_are_rejected() {
        let engine = Engine::build(&corpus(50, 8), &ids_of(50), options()).expect("build");

        assert!(engine.search(&[1.0; 4], 3).is_err());
        assert!(engine.search(&[1.0; 64], 3).is_err());
        assert!(engine.search(&[], 3).is_err());
        assert!(engine.search_exact(&[1.0; 4], 3).is_err());
        assert!(engine.search_exact(&[1.0; 64], 3).is_err());
        assert!(engine.search_exact(&[], 3).is_err());
    }

    #[test]
    fn below_threshold_stays_exact() {
        let data = corpus(100, 16);
        let engine = Engine::build(
            &data,
            &ids_of(100),
            IndexOptions {
                ivf_threshold: 4096,
                ..Default::default()
            },
        )
        .expect("build");

        assert!(!engine.is_indexed());
        let outcome = engine.search(&data[3], 5).expect("search");
        assert!(outcome.exact);
        assert_eq!(outcome.neighbors[0].id, "id-3");
    }

    #[test]
    fn default_nlist_is_sane() {
        assert_eq!(default_nlist(0), 0);
        assert!(default_nlist(100) >= 1);
        assert!(default_nlist(10_000) <= 10_000);
        assert!(default_nlist(1_000_000) <= 4000);
    }

    #[test]
    fn default_pq_m_divides_the_dimension() {
        for dim in [8usize, 12, 16, 32, 100, 384, 768, 1024, 1536] {
            let m = default_pq_m(dim);
            assert!(m > 0);
            assert_eq!(dim % m, 0);
            assert!(m <= 16);
        }
        assert_eq!(default_pq_m(0), 0);
    }

    #[test]
    fn cmp_score_orders_nan_last() {
        assert_eq!(cmp_score(1.0, 2.0), Ordering::Less);
        assert_eq!(cmp_score(f32::NAN, 1.0), Ordering::Greater);
        assert_eq!(cmp_score(1.0, f32::NAN), Ordering::Less);
    }

    fn clustered(
        count: usize,
        dim: usize,
        centres: usize,
        spread: f32,
        seed: u64,
    ) -> Vec<Embedding> {
        let middles: Vec<Embedding> = (0..centres)
            .map(|c| pseudo(seed ^ ((c as u64) << 20), dim))
            .collect();
        (0..count)
            .map(|i| {
                let noise = pseudo(seed.wrapping_add(0x51_0000 + i as u64), dim);
                middles[i % centres]
                    .iter()
                    .zip(noise)
                    .map(|(m, n)| m + spread * n)
                    .collect()
            })
            .collect()
    }

    fn assert_matches_exact(engine: &Engine, queries: &[Embedding], k: usize, label: &str) {
        for (q, query) in queries.iter().enumerate() {
            let fast = engine.search(query, k).expect("search");
            let slow = engine.search_exact(query, k).expect("search_exact");
            assert!(fast.exact, "{label}: exact mode must report exact");
            assert_eq!(fast.neighbors.len(), slow.neighbors.len(), "{label} q{q}");
            for (a, b) in fast.neighbors.iter().zip(&slow.neighbors) {
                assert!(
                    (a.distance - b.distance).abs() <= 1e-5 * (1.0 + b.distance.abs()),
                    "{label} q{q}: pruned search returned {} at {}, exact had {} at {}",
                    a.id,
                    a.distance,
                    b.id,
                    b.distance
                );
            }
        }
    }

    #[test]
    fn pruned_search_is_exact_for_every_metric() {
        for distance in [Distance::Euclidean, Distance::Cosine, Distance::DotProduct] {
            for (label, data) in [
                ("clustered", clustered(3000, 24, 20, 0.15, 0xC1)),
                ("uniform", corpus(3000, 24)),
            ] {
                let ids = ids_of(data.len());
                let engine = Engine::build(
                    &data,
                    &ids,
                    IndexOptions {
                        distance,
                        ..exact_options()
                    },
                )
                .expect("build");
                assert!(engine.is_indexed());

                let mut queries: Vec<Embedding> = (0..20).map(|i| pseudo(0xAB00 + i, 24)).collect();
                queries.extend(data.iter().step_by(311).cloned());
                assert_matches_exact(&engine, &queries, 10, &format!("{distance:?}/{label}"));
            }
        }
    }

    #[test]
    fn pruned_search_stays_exact_through_mutation_and_reload() {
        let data = clustered(2500, 16, 12, 0.2, 0x77);
        let mut engine = Engine::build(&data, &ids_of(2500), exact_options()).expect("build");

        for i in 0..400 {
            engine
                .add(format!("late-{i}"), &pseudo(0xD00D + i, 16))
                .expect("add");
        }
        engine
            .remove(&(0..500).map(|i| format!("id-{i}")).collect::<Vec<_>>())
            .expect("remove");

        let queries: Vec<Embedding> = (0..25).map(|i| pseudo(0xE00 + i, 16)).collect();
        assert_matches_exact(&engine, &queries, 7, "mutated");

        let restored =
            load_with_options(&engine.serialize(true).expect("serialize"), exact_options())
                .expect("load");
        assert_matches_exact(&restored, &queries, 7, "restored");
        for query in &queries {
            assert_eq!(
                engine.search(query, 7).expect("search").neighbors,
                restored.search(query, 7).expect("search").neighbors
            );
        }
    }

    #[test]
    fn pruned_search_skips_cells_on_clustered_data() {
        let data = clustered(8000, 32, 64, 0.05, 0x99);
        let engine = Engine::build(&data, &ids_of(8000), exact_options()).expect("build");

        let outcome = engine.search(&data[123], 10).expect("search");
        assert!(outcome.exact);
        assert!(outcome.candidates_scored < 8000 / 4);
    }

    #[test]
    fn training_lays_cells_out_contiguously() {
        let engine = Engine::build(&corpus(1000, 8), &ids_of(1000), options()).expect("build");
        let mut next = 0u32;
        for cell in 0..engine.ivf.nlist() {
            assert!(engine.ivf.lists.overflow(cell).is_empty());
            let (start, len) = engine.ivf.lists.range(cell);
            assert_eq!(start, next);
            next += len;
        }
        assert_eq!(next as usize, engine.len());

        let data = corpus(1000, 8);
        for i in [0usize, 17, 999] {
            assert_eq!(
                engine.search(&data[i], 1).expect("search").neighbors[0].id,
                format!("id-{i}")
            );
        }
    }

    #[test]
    fn rejects_empty_and_non_finite_vectors() {
        let mut engine = Engine::new(IndexOptions::default());

        assert!(engine.add("a".into(), &[]).is_err());
        assert!(engine.add("nan".into(), &[0.0, f32::NAN]).is_err());
        assert!(engine.add("inf".into(), &[f32::INFINITY, 0.0]).is_err());
        assert_eq!(engine.len(), 0);
        assert_eq!(engine.dim(), 0);

        engine.add("b".into(), &[1.0, 2.0]).expect("add");
        assert_eq!(
            engine.search(&[1.0, 2.0], 1).expect("search").neighbors[0].id,
            "b"
        );
        let restored = load(&engine.serialize(true).expect("serialize")).expect("load");
        assert_eq!(restored.len(), 1);

        assert!(engine.search(&[f32::NAN, 0.0], 1).is_err());
        assert!(engine.search_exact(&[0.0, f32::INFINITY], 1).is_err());
    }

    #[test]
    fn remove_is_idempotent_and_add_many_is_atomic() {
        let mut engine = Engine::build(&corpus(10, 4), &ids_of(10), options()).expect("build");

        engine
            .remove(&["id-1".to_string(), "missing".to_string()])
            .expect("idempotent remove");
        assert_eq!(engine.len(), 9);
        assert!(!engine.contains("id-1"));

        engine
            .remove(&["id-2".to_string(), "id-2".to_string()])
            .expect("remove");
        assert_eq!(engine.len(), 8);

        let batch = vec![
            ("new-1".to_string(), vec![0.0; 4]),
            ("new-2".to_string(), vec![0.0; 3]),
        ];
        assert!(engine.add_many(&batch).is_err());
        assert!(!engine.contains("new-1"));
        let batch = vec![
            ("dup".to_string(), vec![0.0; 4]),
            ("dup".to_string(), vec![1.0; 4]),
        ];
        assert!(engine.add_many(&batch).is_err());
        assert!(!engine.contains("dup"));
        assert_eq!(engine.len(), 8);
    }

    #[test]
    fn upsert_replaces_and_validates_atomically() {
        let mut engine = Engine::new(IndexOptions {
            distance: Distance::Cosine,
            ..Default::default()
        });

        engine
            .upsert_many(&[
                ("a".to_string(), vec![1.0, 0.0, 0.0]),
                ("b".to_string(), vec![0.0, 1.0, 0.0]),
                ("a".to_string(), vec![0.0, 0.0, 2.0]),
            ])
            .expect("upsert_many");
        assert_eq!(engine.len(), 2);
        let hit = engine.search(&[0.0, 0.0, 5.0], 1).expect("search");
        assert_eq!(hit.neighbors[0].id, "a");
        assert!(hit.neighbors[0].distance < 1e-5);

        engine
            .upsert("b".to_string(), &[3.0, 0.0, 0.0])
            .expect("upsert replace");
        assert_eq!(engine.len(), 2);
        let hit = engine.search(&[1.0, 0.0, 0.0], 1).expect("search");
        assert_eq!(hit.neighbors[0].id, "b");
        assert!(hit.neighbors[0].distance < 1e-5);

        assert!(
            engine
                .upsert_many(&[
                    ("c".to_string(), vec![1.0, 1.0, 0.0]),
                    ("bad".to_string(), vec![1.0, 2.0]),
                ])
                .is_err()
        );
        assert!(!engine.contains("c"));
        assert!(
            engine
                .upsert_many(&[
                    ("c".to_string(), vec![1.0, 1.0, 0.0]),
                    ("bad".to_string(), vec![f32::NAN, 0.0, 0.0]),
                ])
                .is_err()
        );
        assert!(!engine.contains("c"));
        assert_eq!(engine.len(), 2);

        engine
            .upsert_flat(
                &["a".to_string(), "c".to_string()],
                &[0.0, 4.0, 0.0, 0.0, 0.0, 1.0],
                3,
            )
            .expect("upsert_flat");
        assert_eq!(engine.len(), 3);
        assert_eq!(
            engine
                .search(&[0.0, 1.0, 0.0], 1)
                .expect("search")
                .neighbors[0]
                .id,
            "a"
        );
        assert!(
            engine
                .upsert_flat(&["d".to_string()], &[f32::INFINITY, 0.0, 0.0], 3)
                .is_err()
        );
        assert!(!engine.contains("d"));
    }

    #[test]
    fn cosine_distance_contract() {
        let mut engine = Engine::new(IndexOptions {
            distance: Distance::Cosine,
            ..Default::default()
        });
        engine
            .upsert_many(&[
                ("same".to_string(), vec![3.0, 4.0]),
                ("orth".to_string(), vec![-4.0, 3.0]),
                ("opp".to_string(), vec![-6.0, -8.0]),
                ("zero".to_string(), vec![0.0, 0.0]),
            ])
            .expect("upsert");

        let res = engine.search(&[30.0, 40.0], 4).expect("search");
        assert_eq!(res.neighbors[0].id, "same");
        assert!((res.neighbors[0].distance - 0.0).abs() < 1e-5);
        assert!(res.neighbors[0].distance >= 0.0);

        let by_id: HashMap<&str, f32> = res
            .neighbors
            .iter()
            .map(|n| (n.id.as_str(), n.distance))
            .collect();
        assert!((by_id["orth"] - 1.0).abs() < 1e-5);
        assert!((by_id["zero"] - 1.0).abs() < 1e-5);
        assert!((by_id["opp"] - 2.0).abs() < 1e-5);
        for &d in by_id.values() {
            assert!((0.0..=2.0).contains(&d));
        }
    }

    #[test]
    fn huge_k_is_clamped() {
        for threshold in [256usize, usize::MAX] {
            let engine = Engine::build(
                &corpus(300, 8),
                &ids_of(300),
                IndexOptions {
                    ivf_threshold: threshold,
                    ..Default::default()
                },
            )
            .expect("build");
            for k in [301usize, usize::MAX >> 2, usize::MAX] {
                assert_eq!(
                    engine.search(&[0.0; 8], k).expect("search").neighbors.len(),
                    300
                );
                assert_eq!(
                    engine
                        .search_exact(&[0.0; 8], k)
                        .expect("search_exact")
                        .neighbors
                        .len(),
                    300
                );
            }
        }
    }

    #[test]
    fn duplicate_ids_in_a_snapshot_keep_ids_on_their_vectors() {
        let snapshot = Snapshot {
            distance: Distance::Euclidean,
            dim: 2,
            count: 3,
            data: vec![0.0, 0.0, 5.0, 5.0, 9.0, 9.0],
            cache: vec![0.0; 3],
            ids: vec!["a".into(), "a".into(), "b".into()],
            ..Snapshot::default()
        };
        let engine = Engine::from_snapshot(snapshot, IndexOptions::default()).expect("load");

        assert_eq!(engine.len(), 2);
        assert_eq!(engine.dead_rows(), 0);
        assert_eq!(
            engine.search(&[9.0, 9.0], 1).expect("search").neighbors[0].id,
            "b"
        );
        assert_eq!(
            engine.search(&[0.0, 0.0], 1).expect("search").neighbors[0].id,
            "a"
        );
    }

    #[test]
    fn inconsistent_snapshots_are_errors_not_panics() {
        let base = || {
            let engine = Engine::build(&corpus(400, 8), &ids_of(400), options()).expect("build");
            engine.to_snapshot()
        };

        let mut wrong_lists = base();
        wrong_lists.lists.push(Vec::new());
        assert!(Engine::from_snapshot(wrong_lists, IndexOptions::default()).is_err());

        let mut zero_dim = base();
        zero_dim.dim = 0;
        zero_dim.data.clear();
        assert!(Engine::from_snapshot(zero_dim, IndexOptions::default()).is_err());

        let mut bad_pq = base();
        bad_pq.pq = Some(PqSnapshot {
            m: 1,
            ksub: u32::MAX,
            subvector_dim: 0,
            codebooks: Vec::new(),
        });
        bad_pq.codes = vec![0; 400];
        assert!(Engine::from_snapshot(bad_pq, IndexOptions::default()).is_err());

        let mut nan = base();
        nan.data[3] = f32::NAN;
        assert!(Engine::from_snapshot(nan, IndexOptions::default()).is_err());

        let mut missing_row = base();
        let victim = missing_row
            .lists
            .iter()
            .position(|l| !l.is_empty())
            .expect("a non-empty list");
        let dropped = missing_row.lists[victim].remove(0);
        let engine = Engine::from_snapshot(missing_row, IndexOptions::default()).expect("load");
        let data = corpus(400, 8);
        let id = engine
            .ids
            .id_of(dropped as usize)
            .expect("live")
            .to_string();
        let row = id
            .trim_start_matches("id-")
            .parse::<usize>()
            .expect("index");
        assert_eq!(
            engine.search(&data[row], 1).expect("search").neighbors[0].id,
            id
        );
    }

    #[test]
    fn load_honours_the_callers_nprobe() {
        let engine = Engine::build(&corpus(2000, 8), &ids_of(2000), options()).expect("build");
        let bytes = engine.serialize(false).expect("serialize");

        let tuned = load_with_options(
            &bytes,
            IndexOptions {
                nprobe: Some(3),
                ..Default::default()
            },
        )
        .expect("load");
        assert_eq!(tuned.nprobe(), 3);

        let default = load(&bytes).expect("load");
        assert_eq!(default.nprobe(), engine.nprobe());
    }

    #[test]
    fn approximate_dot_product_finds_large_norm_winners() {
        let mut data = corpus(3000, 8);
        let mut ids = ids_of(3000);
        data.push(vec![50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        ids.push("giant".into());

        let engine = Engine::build(
            &data,
            &ids,
            IndexOptions {
                distance: Distance::DotProduct,
                ivf_threshold: 256,
                approximate: true,
                nprobe: Some(1),
                ..Default::default()
            },
        )
        .expect("build");

        let outcome = engine
            .search(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 1)
            .expect("search");
        assert_eq!(outcome.neighbors[0].id, "giant");
    }

    #[test]
    fn compaction_rebases_the_retrain_baseline() {
        let mut engine = Engine::build(&corpus(1000, 8), &ids_of(1000), options()).expect("build");
        assert_eq!(engine.rows_at_last_train, 1000);

        engine
            .remove(&(0..400).map(|i| format!("id-{i}")).collect::<Vec<_>>())
            .expect("remove");
        assert_eq!(engine.dead_rows(), 0);
        assert_eq!(engine.rows_at_last_train, 600);
    }
}
