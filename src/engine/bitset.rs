//! Compact row bitset backed by `Vec<u64>`.
//!
//! Used for row liveness tracking (`IdMap`) and metadata filter bitmasks.
//! Every mutating operation keeps unused trailing bits in the final `u64` word
//! masked to zero, so `count_ones()`, `iter_ones()`, and word-level bitwise
//! operations are always exact without extra range checks.

/// Compact bitset over `0..len` row indices.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RowBitset {
    words: Vec<u64>,
    len: usize,
}

#[inline]
const fn word_count(bits: usize) -> usize {
    bits.div_ceil(64)
}

#[inline]
const fn tail_mask(len: usize) -> u64 {
    let rem = len & 63;
    if rem == 0 {
        u64::MAX
    } else {
        (1u64 << rem) - 1
    }
}

impl RowBitset {
    /// Create a zeroed bitset of `len` bits.
    pub fn new(len: usize) -> Self {
        Self {
            words: vec![0u64; word_count(len)],
            len,
        }
    }

    /// Create an empty bitset with pre-allocated capacity for `bits` bits.
    pub fn with_capacity(bits: usize) -> Self {
        Self {
            words: Vec::with_capacity(word_count(bits)),
            len: 0,
        }
    }

    /// Create a bitset of `len` bits with all `0..len` bits set to `1`.
    pub fn full(len: usize) -> Self {
        let mut bs = Self {
            words: vec![u64::MAX; word_count(len)],
            len,
        };
        bs.mask_tail();
        bs
    }

    /// Number of tracked row slots.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// `true` when `len() == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Underlying `u64` words (trailing bits past `len()` are guaranteed `0`).
    #[inline]
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    #[inline]
    fn mask_tail(&mut self) {
        if let Some(last) = self.words.last_mut() {
            *last &= tail_mask(self.len);
        }
    }

    /// Clear all words and reset length to `0`.
    pub fn reset(&mut self) {
        self.words.clear();
        self.len = 0;
    }

    /// Resize the bitset to `new_len` bits, initializing any newly added bits
    /// to `fill`.
    pub fn resize(&mut self, new_len: usize, fill: bool) {
        let old_len = self.len;
        let new_words = word_count(new_len);

        if new_len > old_len {
            if fill {
                let rem = old_len & 63;
                if rem != 0
                    && let Some(last) = self.words.last_mut()
                {
                    *last |= !((1u64 << rem) - 1);
                }
                self.words.resize(new_words, u64::MAX);
                self.len = new_len;
                self.mask_tail();
            } else {
                self.words.resize(new_words, 0);
                self.len = new_len;
            }
        } else {
            self.words.truncate(new_words);
            self.len = new_len;
            self.mask_tail();
        }
    }

    /// Append a single bit at index `self.len()`.
    #[inline]
    pub fn push(&mut self, bit: bool) {
        let idx = self.len;
        let word_idx = idx >> 6;
        let bit_idx = idx & 63;
        if word_idx >= self.words.len() {
            self.words.push(0);
        }
        if bit && let Some(word) = self.words.get_mut(word_idx) {
            *word |= 1u64 << bit_idx;
        }
        self.len = idx + 1;
    }

    /// Set bit `idx` to `1`. Out-of-bounds indices are ignored.
    #[inline]
    pub fn set(&mut self, idx: usize) {
        if idx >= self.len {
            return;
        }
        if let Some(word) = self.words.get_mut(idx >> 6) {
            *word |= 1u64 << (idx & 63);
        }
    }

    /// Clear bit `idx` to `0`. Out-of-bounds indices are ignored.
    #[inline]
    pub fn clear(&mut self, idx: usize) {
        if idx >= self.len {
            return;
        }
        if let Some(word) = self.words.get_mut(idx >> 6) {
            *word &= !(1u64 << (idx & 63));
        }
    }

    /// Returns `true` if `idx < self.len()` and bit `idx` is set.
    #[inline]
    pub fn contains(&self, idx: usize) -> bool {
        if idx >= self.len {
            return false;
        }
        match self.words.get(idx >> 6) {
            Some(&word) => ((word >> (idx & 63)) & 1) != 0,
            None => false,
        }
    }

    /// Number of bits set to `1`.
    #[inline]
    pub fn count_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// In-place bitwise AND with `other`. Bits past `other.len()` are cleared.
    pub fn and_with(&mut self, other: &RowBitset) {
        let common = self.words.len().min(other.words.len());
        for i in 0..common {
            self.words[i] &= other.words[i];
        }
        for w in &mut self.words[common..] {
            *w = 0;
        }
    }

    /// In-place bitwise OR with `other`, preserving `self.len()`.
    pub fn or_with(&mut self, other: &RowBitset) {
        let common = self.words.len().min(other.words.len());
        for i in 0..common {
            self.words[i] |= other.words[i];
        }
        self.mask_tail();
    }

    /// In-place bitwise NOT, masked by `live_bits` (so dead or out-of-range
    /// rows are always `0`).
    pub fn invert_masked(&mut self, live_bits: &RowBitset) {
        let common = self.words.len().min(live_bits.words.len());
        for i in 0..common {
            self.words[i] = (!self.words[i]) & live_bits.words[i];
        }
        for w in &mut self.words[common..] {
            *w = 0;
        }
        self.mask_tail();
    }

    /// Fast iterator over set bit indices in ascending order, using
    /// `trailing_zeros()` to skip zero bits.
    #[inline]
    pub fn iter_ones(&self) -> OnesIter<'_> {
        let first = self.words.first().copied().unwrap_or(0);
        OnesIter {
            words: &self.words,
            word_idx: 0,
            current: first,
        }
    }

    /// Re-index bits according to `keep` (`keep[new_row] == old_row`).
    /// Used when compacting or reordering rows by cell.
    pub fn retain_rows(&self, keep: &[u32]) -> RowBitset {
        let mut out = RowBitset::new(keep.len());
        for (new_row, &old_row) in keep.iter().enumerate() {
            if self.contains(old_row as usize) {
                out.set(new_row);
            }
        }
        out
    }

    /// Approximate heap usage in bytes.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.words.capacity() * std::mem::size_of::<u64>()
    }
}

/// Iterator over set bits in a [`RowBitset`], yielding `u32` row indices.
#[derive(Debug, Clone)]
pub struct OnesIter<'a> {
    words: &'a [u64],
    word_idx: usize,
    current: u64,
}

impl Iterator for OnesIter<'_> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<u32> {
        while self.current == 0 {
            self.word_idx += 1;
            self.current = *self.words.get(self.word_idx)?;
        }
        let tz = self.current.trailing_zeros();
        self.current &= self.current - 1;
        Some(((self.word_idx << 6) as u32) + tz)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_and_single_bit() {
        let mut bs = RowBitset::new(0);
        assert!(bs.is_empty());
        assert_eq!(bs.len(), 0);
        assert_eq!(bs.count_ones(), 0);
        assert!(!bs.contains(0));
        assert_eq!(bs.iter_ones().collect::<Vec<_>>(), Vec::<u32>::new());

        // Out-of-bounds set/clear are safe no-ops.
        bs.set(0);
        bs.set(100);
        bs.clear(0);
        assert_eq!(bs.count_ones(), 0);

        bs.push(true);
        assert_eq!(bs.len(), 1);
        assert!(!bs.is_empty());
        assert!(bs.contains(0));
        assert!(!bs.contains(1));
        assert_eq!(bs.count_ones(), 1);
        assert_eq!(bs.iter_ones().collect::<Vec<_>>(), vec![0]);
    }

    #[test]
    fn full_masks_trailing_bits() {
        for len in [0usize, 1, 2, 63, 64, 65, 127, 128, 129, 250] {
            let bs = RowBitset::full(len);
            assert_eq!(bs.len(), len);
            assert_eq!(bs.count_ones(), len);
            for i in 0..len {
                assert!(bs.contains(i), "len={len} idx={i}");
            }
            assert!(!bs.contains(len));
            assert!(!bs.contains(len + 1));
            let ones: Vec<u32> = bs.iter_ones().collect();
            let expected: Vec<u32> = (0..len as u32).collect();
            assert_eq!(ones, expected);
        }
    }

    #[test]
    fn set_clear_push_across_word_boundaries() {
        let mut bs = RowBitset::new(130);
        for idx in [0, 1, 63, 64, 65, 127, 128, 129] {
            bs.set(idx);
        }
        // Out of bounds ignored.
        bs.set(130);
        bs.set(500);
        assert_eq!(bs.count_ones(), 8);
        assert_eq!(
            bs.iter_ones().collect::<Vec<_>>(),
            vec![0, 1, 63, 64, 65, 127, 128, 129]
        );

        bs.clear(64);
        bs.clear(129);
        bs.clear(999);
        assert!(!bs.contains(64));
        assert!(!bs.contains(129));
        assert_eq!(bs.count_ones(), 6);

        bs.push(false);
        bs.push(true);
        assert_eq!(bs.len(), 132);
        assert!(!bs.contains(130));
        assert!(bs.contains(131));
    }

    #[test]
    fn resize_grow_and_shrink_masks_tail() {
        let mut bs = RowBitset::new(5);
        bs.set(1);
        bs.set(4);

        // Grow with fill=true across a word boundary.
        bs.resize(70, true);
        assert_eq!(bs.len(), 70);
        assert!(!bs.contains(0));
        assert!(bs.contains(1));
        assert!(!bs.contains(2));
        assert!(!bs.contains(3));
        assert!(bs.contains(4));
        for i in 5..70 {
            assert!(bs.contains(i), "bit {i} should be 1");
        }
        assert_eq!(bs.count_ones(), 2 + 65);

        // Shrink back across word boundary.
        bs.resize(10, false);
        assert_eq!(bs.len(), 10);
        assert_eq!(bs.count_ones(), 2 + 5);
        assert!(!bs.contains(10));

        // Grow with fill=false keeps new bits clear.
        bs.resize(130, false);
        assert_eq!(bs.len(), 130);
        assert_eq!(bs.count_ones(), 7);
        for i in 10..130 {
            assert!(!bs.contains(i));
        }

        // Grow from exact multiple of 64 with fill=true.
        let mut exact = RowBitset::new(64);
        exact.set(0);
        exact.resize(70, true);
        assert_eq!(exact.count_ones(), 1 + 6);
        assert!(!exact.contains(63));
        assert!(exact.contains(64));
        assert!(exact.contains(69));
        assert!(!exact.contains(70));
    }

    #[test]
    fn bitwise_and_or_invert_masked() {
        let mut a = RowBitset::new(130);
        let mut b = RowBitset::new(130);
        for i in (0..130).step_by(2) {
            a.set(i);
        }
        for i in (0..130).step_by(3) {
            b.set(i);
        }

        let mut and_res = a.clone();
        and_res.and_with(&b);
        for i in 0..130 {
            assert_eq!(and_res.contains(i), i % 6 == 0);
        }

        let mut or_res = a.clone();
        or_res.or_with(&b);
        for i in 0..130 {
            assert_eq!(or_res.contains(i), i % 2 == 0 || i % 3 == 0);
        }

        // Live mask drops dead rows 0, 1, 64, 129.
        let mut live = RowBitset::full(130);
        for dead in [0, 1, 64, 129] {
            live.clear(dead);
        }
        let mut inv = a.clone();
        inv.invert_masked(&live);
        for i in 0..130 {
            let expected = live.contains(i) && !a.contains(i);
            assert_eq!(inv.contains(i), expected, "idx={i}");
        }
        // Trailing bits in last word must still be zero.
        assert_eq!(inv.count_ones(), inv.iter_ones().count());
    }

    #[test]
    fn bitwise_mismatched_lengths() {
        let mut big = RowBitset::full(150);
        let small = RowBitset::full(70);

        big.and_with(&small);
        assert_eq!(big.len(), 150);
        assert_eq!(big.count_ones(), 70);
        assert!(big.contains(69));
        assert!(!big.contains(70));

        let mut small_or = RowBitset::new(70);
        small_or.or_with(&RowBitset::full(150));
        assert_eq!(small_or.len(), 70);
        assert_eq!(small_or.count_ones(), 70);
        assert!(!small_or.contains(70));
    }

    #[test]
    fn retain_rows_reindexes() {
        let mut bs = RowBitset::new(10);
        bs.set(1);
        bs.set(4);
        bs.set(9);

        let retained = bs.retain_rows(&[9, 0, 4, 2, 1]);
        assert_eq!(retained.len(), 5);
        assert_eq!(retained.iter_ones().collect::<Vec<_>>(), vec![0, 2, 4]);
    }
}
