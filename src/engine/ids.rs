//! String → row-index map.
//!
//! Compact representation designed for low RAM and cache-friendly hot-path
//! liveness checks:
//!
//! * **Flat UTF-8 arena (`arena` + `spans`)** — one contiguous byte buffer for
//!   all id strings instead of one heap `String` per row.
//! * **Bitset liveness (`live: RowBitset`)** — 1 bit per row instead of an
//!   `Option<String>` pointer chase during search scans.
//! * **Open-addressing hash table (`table` + `tags`)** — power-of-two linear
//!   probing with 1-byte hash tags and load factor ≤ 0.65, eliminating the
//!   per-bucket `Vec<(u64, u32)>` allocations of `HashMap<u64, Bucket>`.
//!
//! Lookups always confirm equality against the stored UTF-8 string bytes, so
//! hash collisions are harmless.

use crate::engine::bitset::RowBitset;
use crate::engine::types::{EngineError, EngineResult};

const EMPTY_SLOT: u32 = 0;
const TOMBSTONE_SLOT: u32 = u32::MAX;

const TAG_EMPTY: u8 = 0;
const TAG_TOMBSTONE: u8 = 1;

/// Maximum load factor (numerator / 100) for the open-addressing table.
const MAX_LOAD_NUM: usize = 65;
const MAX_LOAD_DEN: usize = 100;

/// FNV-1a, 64-bit. Chosen over `SipHash` purely for throughput on short
/// strings — these are user-supplied document ids, not attacker-controlled
/// secrets where HashDoS applies, and a collision is harmless anyway because
/// lookups always verify the string bytes.
#[inline]
pub fn hash_bytes(bytes: &[u8]) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    let mut hash = OFFSET;
    for &byte in bytes {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

/// FNV-1a over a string's bytes.
#[inline]
pub fn hash_str(value: &str) -> u64 {
    hash_bytes(value.as_bytes())
}

/// 7-bit fingerprint stored in `tags` with the high bit set (`128..=255`),
/// keeping `0` (`TAG_EMPTY`) and `1` (`TAG_TOMBSTONE`) disjoint without a
/// branch.
#[inline]
const fn hash_tag(hash: u64) -> u8 {
    ((hash >> 57) as u8) | 0x80
}

/// Power-of-two table length large enough to hold `entries` at load <= 0.65.
#[inline]
fn table_len_for(entries: usize) -> usize {
    if entries == 0 {
        return 0;
    }
    let min_cap = entries.saturating_mul(MAX_LOAD_DEN).div_ceil(MAX_LOAD_NUM);
    min_cap.max(8).next_power_of_two()
}

/// Maps ids to row indices.
///
/// Deletion is a tombstone: [`IdMap::remove`] marks the row dead in the live
/// bitset and tombstones its hash slot, while [`IdMap::compact`] rebuilds the
/// string arena and hash table densely in one pass.
#[derive(Debug, Clone, Default)]
pub struct IdMap {
    /// Concatenated UTF-8 bytes of all inserted ids.
    arena: Vec<u8>,
    /// Per row: `(byte_offset, byte_len)` into `arena`.
    spans: Vec<(u32, u32)>,
    /// 1 bit per row slot: `1` = live, `0` = dead/tombstone.
    live: RowBitset,
    /// Cached number of live entries.
    live_count: usize,
    /// Open-addressing table: `0` = empty, `u32::MAX` = tombstone, `row + 1` = live row.
    table: Vec<u32>,
    /// Parallel 1-byte fingerprints (`0` = empty, `1` = tombstone, `128..=255` = tag).
    tags: Vec<u8>,
    /// Live entries plus tombstones currently occupying slots in `table`.
    occupied: usize,
}

impl IdMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_capacity_and_bytes(capacity, capacity.saturating_mul(16))
    }

    fn with_capacity_and_bytes(capacity: usize, arena_bytes: usize) -> Self {
        let table_len = table_len_for(capacity);
        Self {
            arena: Vec::with_capacity(arena_bytes),
            spans: Vec::with_capacity(capacity),
            live: RowBitset::with_capacity(capacity),
            live_count: 0,
            table: vec![EMPTY_SLOT; table_len],
            tags: vec![TAG_EMPTY; table_len],
            occupied: 0,
        }
    }

    /// Number of live (non-tombstoned) entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.live_count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    /// Total row slots, including tombstones.
    #[inline]
    pub fn slots(&self) -> usize {
        self.spans.len()
    }

    /// Number of tombstoned rows.
    #[inline]
    pub fn dead(&self) -> usize {
        self.spans.len().saturating_sub(self.live_count)
    }

    /// Fast 1-bit liveness check for a row index.
    #[inline]
    pub fn is_live(&self, row: u32) -> bool {
        self.live.contains(row as usize)
    }

    /// Bitset of live rows (`1` = live, `0` = dead).
    #[inline]
    pub fn live_bits(&self) -> &RowBitset {
        &self.live
    }

    /// Borrow the raw UTF-8 slice for `row` without checking liveness.
    #[inline]
    fn raw_id(&self, row: usize) -> Option<&str> {
        let &(offset, len) = self.spans.get(row)?;
        let start = offset as usize;
        let end = start.checked_add(len as usize)?;
        let bytes = self.arena.get(start..end)?;
        std::str::from_utf8(bytes).ok()
    }

    /// Id for a row, or `None` if the row is a tombstone / out of range.
    #[inline]
    pub fn id_of(&self, row: usize) -> Option<&str> {
        if !self.live.contains(row) {
            return None;
        }
        self.raw_id(row)
    }

    /// Find the hash-table slot holding `id`, if present.
    #[inline]
    fn find_slot(&self, id: &str, hash: u64) -> Option<(usize, usize)> {
        let cap = self.table.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let tag = hash_tag(hash);
        let mut slot = (hash as usize) & mask;

        for _ in 0..cap {
            let t = self.tags[slot];
            if t == TAG_EMPTY {
                return None;
            }
            if t == tag {
                let entry = self.table[slot];
                if entry != EMPTY_SLOT && entry != TOMBSTONE_SLOT {
                    let row = (entry - 1) as usize;
                    if self.raw_id(row) == Some(id) {
                        return Some((slot, row));
                    }
                }
            }
            slot = (slot + 1) & mask;
        }
        None
    }

    /// Look up a row by id.
    pub fn get(&self, id: &str) -> Option<usize> {
        let hash = hash_str(id);
        self.find_slot(id, hash).map(|(_, row)| row)
    }

    /// `true` if the id is present and live.
    #[inline]
    pub fn contains(&self, id: &str) -> bool {
        self.get(id).is_some()
    }

    /// Ensure the table can absorb one more insertion without exceeding the
    /// load factor threshold.
    fn ensure_table_capacity(&mut self) {
        let cap = self.table.len();
        if cap == 0 || (self.occupied + 1).saturating_mul(MAX_LOAD_DEN) > cap * MAX_LOAD_NUM {
            // If tombstones dominate, rehashing at the same size reclaims them
            // without growing the allocation.
            let target = table_len_for(self.live_count + 1);
            self.rehash(target);
        }
    }

    fn rehash(&mut self, new_cap: usize) {
        if new_cap == 0 {
            self.table.clear();
            self.tags.clear();
            self.occupied = 0;
            return;
        }

        let mut table = vec![EMPTY_SLOT; new_cap];
        let mut tags = vec![TAG_EMPTY; new_cap];
        let mask = new_cap - 1;
        let mut placed = 0usize;

        for row in self.live.iter_ones() {
            let Some(id) = self.raw_id(row as usize) else {
                continue;
            };
            let hash = hash_str(id);
            let tag = hash_tag(hash);
            let mut slot = (hash as usize) & mask;
            for _ in 0..new_cap {
                if tags[slot] == TAG_EMPTY {
                    tags[slot] = tag;
                    table[slot] = row + 1;
                    placed += 1;
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }

        self.table = table;
        self.tags = tags;
        self.occupied = placed;
    }

    /// Insert `id` at the next free row. Returns the row index.
    ///
    /// Errors on a duplicate id — checked with an exact string comparison.
    pub fn insert(&mut self, id: String) -> EngineResult<u32> {
        self.insert_str(&id)
    }

    /// Insert a borrowed `&str` at the next free row.
    pub fn insert_str(&mut self, id: &str) -> EngineResult<u32> {
        let hash = hash_str(id);
        if self.find_slot(id, hash).is_some() {
            return Err(EngineError::duplicate_id(id));
        }

        let row_usize = self.spans.len();
        let row = u32::try_from(row_usize)
            .ok()
            .filter(|&r| r < u32::MAX - 1)
            .ok_or_else(|| EngineError::new("id map row count overflow"))?;
        let offset = u32::try_from(self.arena.len())
            .map_err(|_| EngineError::new("id arena size exceeds 4 GiB"))?;
        let len =
            u32::try_from(id.len()).map_err(|_| EngineError::new("id length exceeds 4 GiB"))?;

        self.ensure_table_capacity();

        self.arena.extend_from_slice(id.as_bytes());
        self.spans.push((offset, len));
        self.live.push(true);
        self.live_count += 1;

        self.insert_table_entry(hash, row);
        Ok(row)
    }

    /// Place `(hash, row)` into `table` (caller guarantees `id` is not already
    /// present and `table` has spare capacity).
    fn insert_table_entry(&mut self, hash: u64, row: u32) {
        let cap = self.table.len();
        if cap == 0 {
            return;
        }
        let mask = cap - 1;
        let tag = hash_tag(hash);
        let mut slot = (hash as usize) & mask;

        for _ in 0..cap {
            let t = self.tags[slot];
            if t == TAG_EMPTY {
                self.tags[slot] = tag;
                self.table[slot] = row + 1;
                self.occupied += 1;
                return;
            }
            if t == TAG_TOMBSTONE {
                self.tags[slot] = tag;
                self.table[slot] = row + 1;
                return;
            }
            slot = (slot + 1) & mask;
        }
    }

    /// Insert without the duplicate check, returning the existing row if `id`
    /// is already present.
    pub fn upsert(&mut self, id: String) -> u32 {
        match self.get(&id) {
            Some(row) => row as u32,
            None => match self.insert(id) {
                Ok(row) => row,
                Err(_) => {
                    let row = self.spans.len() as u32;
                    self.spans.push((0, 0));
                    self.live.push(false);
                    row
                }
            },
        }
    }

    /// Mark the row for `id` as dead. Returns the freed row index.
    pub fn remove(&mut self, id: &str) -> EngineResult<u32> {
        let hash = hash_str(id);
        let (slot, row) = self
            .find_slot(id, hash)
            .ok_or_else(|| EngineError::missing_id(id))?;

        self.tags[slot] = TAG_TOMBSTONE;
        self.table[slot] = TOMBSTONE_SLOT;
        self.live.clear(row);
        self.live_count = self.live_count.saturating_sub(1);
        Ok(row as u32)
    }

    /// All live ids in row order, paired with their row index.
    pub fn entries(&self) -> impl Iterator<Item = (u32, &str)> {
        self.live
            .iter_ones()
            .filter_map(|row| self.raw_id(row as usize).map(|id| (row, id)))
    }

    /// Renumber rows. `mapping[old_row]` is the new row, or `None` to drop it.
    ///
    /// Rebuilds the flat string arena (reclaiming dead string bytes) and the
    /// open-addressing hash table cleanly. The new row numbers must be `0..n`
    /// for the `n` rows kept.
    pub fn compact(&mut self, mapping: &[Option<u32>]) {
        let kept = mapping.iter().flatten().count();
        let mut order: Vec<Option<u32>> = vec![None; kept];

        for (old_row, &target) in mapping.iter().enumerate() {
            if let Some(new_row) = target
                && let Some(slot) = order.get_mut(new_row as usize)
            {
                *slot = Some(old_row as u32);
            }
        }

        let mut arena_bytes = 0usize;
        for &old in &order {
            if let Some(old_row) = old
                && self.live.contains(old_row as usize)
                && let Some(&(_, len)) = self.spans.get(old_row as usize)
            {
                arena_bytes = arena_bytes.saturating_add(len as usize);
            }
        }

        let mut new_arena = Vec::with_capacity(arena_bytes);
        let mut new_spans = Vec::with_capacity(kept);
        let mut new_live = RowBitset::new(kept);
        let mut new_live_count = 0usize;

        for (new_row, &old) in order.iter().enumerate() {
            if let Some(old_row) = old
                && let Some(id) = self.id_of(old_row as usize)
            {
                let offset = new_arena.len() as u32;
                let len = id.len() as u32;
                new_arena.extend_from_slice(id.as_bytes());
                new_spans.push((offset, len));
                new_live.set(new_row);
                new_live_count += 1;
                continue;
            }
            new_spans.push((0, 0));
        }

        self.arena = new_arena;
        self.spans = new_spans;
        self.live = new_live;
        self.live_count = new_live_count;
        self.rehash(table_len_for(new_live_count));
    }

    pub fn clear(&mut self) {
        self.arena.clear();
        self.spans.clear();
        self.live.reset();
        self.live_count = 0;
        self.table.clear();
        self.tags.clear();
        self.occupied = 0;
    }

    /// Replace the entire contents. Used by the snapshot loader.
    ///
    /// Produces exactly one row slot per input id, so row `i` here is always
    /// vector `i` in the snapshot. A repeated id keeps its first occurrence and
    /// turns the later ones into tombstones.
    pub fn from_ids(ids: Vec<String>) -> Self {
        let total_bytes: usize = ids.iter().map(String::len).sum();
        let mut map = Self::with_capacity_and_bytes(ids.len(), total_bytes);
        for id in ids {
            if map.contains(&id) {
                map.spans.push((0, 0));
                map.live.push(false);
                continue;
            }
            if map.insert_str(&id).is_err() {
                map.spans.push((0, 0));
                map.live.push(false);
            }
        }
        map
    }

    /// Approximate heap usage, for `stats()`.
    pub fn memory_bytes(&self) -> usize {
        self.arena.capacity()
            + self.spans.capacity() * std::mem::size_of::<(u32, u32)>()
            + self.live.memory_bytes()
            + self.table.capacity() * std::mem::size_of::<u32>()
            + self.tags.capacity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_get_remove() {
        let mut map = IdMap::new();
        let row = map.insert("a".to_string()).expect("insert a");
        assert_eq!(row, 0);
        assert_eq!(map.get("a"), Some(0));
        assert!(map.is_live(0));
        assert_eq!(map.len(), 1);

        assert!(map.insert("a".to_string()).is_err());
        assert_eq!(map.len(), 1);

        assert_eq!(map.remove("a").expect("remove a"), 0);
        assert_eq!(map.get("a"), None);
        assert!(!map.is_live(0));
        assert_eq!(map.len(), 0);
        assert_eq!(map.dead(), 1);
        assert!(map.remove("a").is_err());
    }

    #[test]
    fn empty_string_id_is_distinct_from_tombstone() {
        let mut map = IdMap::new();
        let row = map.insert(String::new()).expect("insert empty");
        assert_eq!(row, 0);
        assert!(map.is_live(0));
        assert_eq!(map.id_of(0), Some(""));
        assert_eq!(map.get(""), Some(0));

        assert_eq!(map.remove("").expect("remove empty"), 0);
        assert!(!map.is_live(0));
        assert_eq!(map.id_of(0), None);
        assert_eq!(map.get(""), None);
    }

    #[test]
    fn compaction_renumbers_and_reclaims_arena() {
        let mut map = IdMap::new();
        for id in ["alpha", "beta-long-dead-string", "gamma", "delta"] {
            map.insert(id.to_string()).expect("insert");
        }
        let arena_before = map.arena.len();
        map.remove("beta-long-dead-string").expect("remove beta");

        // Old rows: alpha=0, beta=1(dead), gamma=2, delta=3 → new: alpha=0, gamma=1, delta=2
        let mapping = vec![Some(0u32), None, Some(1), Some(2)];
        map.compact(&mapping);

        assert_eq!(map.len(), 3);
        assert_eq!(map.dead(), 0);
        assert_eq!(map.get("alpha"), Some(0));
        assert_eq!(map.get("gamma"), Some(1));
        assert_eq!(map.get("delta"), Some(2));
        assert_eq!(map.get("beta-long-dead-string"), None);
        assert!(map.arena.len() < arena_before);
        assert_eq!(
            map.arena.len(),
            "alpha".len() + "gamma".len() + "delta".len()
        );
    }

    #[test]
    fn colliding_hashes_are_disambiguated_by_string() {
        // Synthesise a probe-chain collision where a foreign entry with the
        // exact same tag sits ahead of `second` in the linear probe chain.
        let mut map = IdMap::with_capacity(8);
        assert_eq!(map.insert("first".to_string()).expect("insert"), 0);
        assert_eq!(map.insert("second".to_string()).expect("insert"), 1);

        let second_hash = hash_str("second");
        let second_tag = hash_tag(second_hash);
        let mask = map.table.len() - 1;
        let start_slot = (second_hash as usize) & mask;

        // Place a poisoned foreign entry pointing at row 0 ("first") at the
        // head of `second`'s probe chain, shifting `second` to the next slot.
        let next_slot = (start_slot + 1) & mask;
        // Clear old slots for both rows and lay down a controlled chain.
        map.table.fill(EMPTY_SLOT);
        map.tags.fill(TAG_EMPTY);
        map.tags[start_slot] = second_tag;
        map.table[start_slot] = 1; // row 0 ("first")
        map.tags[next_slot] = second_tag;
        map.table[next_slot] = 2; // row 1 ("second")
        // Also place "first" at its own home slot so `get("first")` finds it.
        let first_hash = hash_str("first");
        let first_slot = (first_hash as usize) & mask;
        if first_slot != start_slot && first_slot != next_slot {
            map.tags[first_slot] = hash_tag(first_hash);
            map.table[first_slot] = 1;
        }

        assert_eq!(map.get("second"), Some(1), "must skip the foreign entry");
        assert_eq!(map.get("first"), Some(0));

        // Removing `second` must leave `first` intact.
        assert_eq!(map.remove("second").expect("remove"), 1);
        assert_eq!(map.get("second"), None);
        assert_eq!(map.get("first"), Some(0));
        assert_eq!(map.len(), 1);
    }

    #[test]
    fn distinct_ids_hash_differently_in_practice() {
        let mut seen = std::collections::HashSet::new();
        for i in 0..1000 {
            assert!(
                seen.insert(hash_str(&format!("document-{i}"))),
                "collision at {i}"
            );
        }
    }

    #[test]
    fn compaction_can_reorder() {
        let mut map = IdMap::new();
        for id in ["a", "b", "c"] {
            map.insert(id.to_string()).expect("insert");
        }

        // A permutation, not just a squeeze: c=0, a=1, b=2.
        map.compact(&[Some(1), Some(2), Some(0)]);

        assert_eq!(map.get("c"), Some(0));
        assert_eq!(map.get("a"), Some(1));
        assert_eq!(map.get("b"), Some(2));
        assert_eq!(map.id_of(0), Some("c"));
        assert_eq!(map.dead(), 0);
        assert_eq!(map.live_bits().count_ones(), 3);
    }

    #[test]
    fn from_ids_tombstones_duplicates_in_place() {
        let map = IdMap::from_ids(vec!["x".into(), "x".into(), "y".into()]);
        assert_eq!(map.len(), 2);
        assert_eq!(map.slots(), 3);
        assert_eq!(map.dead(), 1);
        assert_eq!(map.get("x"), Some(0));
        assert_eq!(map.get("y"), Some(2));
        assert_eq!(map.id_of(1), None);
        assert!(map.is_live(0));
        assert!(!map.is_live(1));
        assert!(map.is_live(2));
    }

    #[test]
    fn large_scale_insert_remove_reinsert_compact() {
        let n = 10_000usize;
        let mut map = IdMap::new();
        for i in 0..n {
            let row = map.insert(format!("doc-{i:06}")).expect("insert");
            assert_eq!(row as usize, i);
        }
        assert_eq!(map.len(), n);
        // Compact footprint check: 10-byte ids + 8B span + ~10B table/tags << 50B/row.
        assert!(
            map.memory_bytes() < n * 48,
            "memory_bytes too large: {} for {n} rows",
            map.memory_bytes()
        );

        // Remove every even id to stress tombstone chains.
        for i in (0..n).step_by(2) {
            let row = map.remove(&format!("doc-{i:06}")).expect("remove");
            assert_eq!(row as usize, i);
        }
        assert_eq!(map.len(), n / 2);
        assert_eq!(map.dead(), n / 2);

        // Verify all odd ids still resolve cleanly through tombstones.
        for i in 0..n {
            let id = format!("doc-{i:06}");
            if i % 2 == 0 {
                assert_eq!(map.get(&id), None);
                assert!(!map.is_live(i as u32));
            } else {
                assert_eq!(map.get(&id), Some(i));
                assert!(map.is_live(i as u32));
            }
        }

        // Re-insert half the removed ids (triggers tombstone-reclaim rehash).
        for i in (0..n / 2).step_by(2) {
            let id = format!("doc-{i:06}");
            let row = map.insert(id.clone()).expect("reinsert");
            assert_eq!(map.get(&id), Some(row as usize));
        }

        // Compact all live rows.
        let mut next = 0u32;
        let mapping: Vec<Option<u32>> = (0..map.slots())
            .map(|r| {
                if map.is_live(r as u32) {
                    let assigned = next;
                    next += 1;
                    Some(assigned)
                } else {
                    None
                }
            })
            .collect();
        map.compact(&mapping);
        assert_eq!(map.dead(), 0);
        assert_eq!(map.len(), next as usize);
        for (row, id) in map.entries() {
            assert_eq!(map.get(id), Some(row as usize));
        }
    }
}
