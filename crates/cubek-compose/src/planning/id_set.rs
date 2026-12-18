//! Compact identifier set ([`IdSet`]) storing dense values inline without heap allocation.

const INLINE_BITS: usize = u64::BITS as usize;

/// Set of non-negative integer identifiers backed by an inline `u64` bitmask for values below 64
/// and a lazily allocated vector for larger values.
#[derive(Debug, Default, Clone)]
pub struct IdSet {
    /// Bitmask holding membership for identifiers strictly below 64. Membership Usage.
    bits: u64,
    /// Identifiers at or above 64, allocated only when inserted. Membership Usage.
    overflow: Vec<usize>,
}

impl IdSet {
    /// Creates an empty set with no heap allocation.
    pub const fn new() -> Self {
        Self {
            bits: 0,
            overflow: Vec::new(),
        }
    }

    /// Inserts `id` and returns `true` if it was not already present.
    pub fn insert(&mut self, id: usize) -> bool {
        if id < INLINE_BITS {
            let mask = 1u64 << id;
            let inserted = self.bits & mask == 0;
            self.bits |= mask;
            return inserted;
        }
        if self.overflow.contains(&id) {
            return false;
        }
        self.overflow.push(id);
        true
    }

    /// Returns `true` if `id` is currently in the set.
    pub fn contains(&self, id: usize) -> bool {
        if id < INLINE_BITS {
            return self.bits & (1u64 << id) != 0;
        }
        self.overflow.contains(&id)
    }

    /// Inserts every identifier from `other` into `self`.
    pub fn union_from(&mut self, other: &Self) {
        self.bits |= other.bits;
        self.extend(other.overflow.iter().copied());
    }
}

impl Extend<usize> for IdSet {
    fn extend<T: IntoIterator<Item = usize>>(&mut self, iter: T) {
        for id in iter {
            self.insert(id);
        }
    }
}

impl FromIterator<usize> for IdSet {
    fn from_iter<T: IntoIterator<Item = usize>>(iter: T) -> Self {
        let mut set = Self::new();
        set.extend(iter);
        set
    }
}

#[cfg(test)]
mod tests {
    use super::IdSet;

    #[test]
    fn tracks_inline_and_overflow_ids() {
        let mut set = IdSet::new();
        assert!(set.insert(0));
        assert!(!set.insert(0));
        assert!(set.insert(63));
        assert!(set.insert(64));
        assert!(!set.insert(64));
        assert!(set.insert(u16::MAX as usize));
        assert!(set.contains(0));
        assert!(set.contains(63));
        assert!(set.contains(64));
        assert!(set.contains(u16::MAX as usize));
        assert!(!set.contains(1));
        assert!(!set.contains(65));
    }

    #[test]
    fn unions_inline_and_overflow_entries() {
        let mut left = IdSet::new();
        left.insert(2);
        left.insert(100);
        let mut right = IdSet::new();
        right.insert(5);
        right.insert(100);
        right.insert(200);
        left.union_from(&right);
        for id in [2, 5, 100, 200] {
            assert!(left.contains(id));
        }
        assert!(!left.contains(3));
    }
}
