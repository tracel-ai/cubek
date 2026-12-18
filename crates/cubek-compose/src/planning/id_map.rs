//! Compact identifier map ([`IdMap`]) storing dense entries inline without heap allocation.

const INLINE_CAPACITY: usize = 32;

/// Map keyed by non-negative integer identifiers, backed by a fixed inline array for keys below 32
/// and a lazily allocated vector for larger keys.
#[derive(Debug)]
pub struct IdMap<V> {
    /// Direct-indexed slots for keys strictly below 32. Position Usage and Keyed Usage.
    inline: [Option<V>; INLINE_CAPACITY],
    /// Overflow `(key, value)` pairs for keys at or above 32, allocated lazily. Keyed Usage.
    overflow: Vec<(usize, V)>,
    /// Count of occupied entries across inline and overflow storage.
    len: usize,
}

impl<V> Default for IdMap<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> IdMap<V> {
    /// Creates an empty map with no heap allocation.
    pub const fn new() -> Self {
        Self {
            inline: [const { None }; INLINE_CAPACITY],
            overflow: Vec::new(),
            len: 0,
        }
    }

    /// Returns `true` when the map holds no entries.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns a shared reference to the value stored for `id`, if any.
    pub fn get(&self, id: usize) -> Option<&V> {
        if let Some(slot) = self.inline.get(id) {
            return slot.as_ref();
        }
        self.overflow
            .iter()
            .find_map(|(key, value)| (*key == id).then_some(value))
    }

    /// Returns `true` if `id` is present in the map.
    pub fn contains_key(&self, id: usize) -> bool {
        self.get(id).is_some()
    }

    /// Inserts `value` for `id`, returning the previous value when the key was already occupied.
    pub fn insert(&mut self, id: usize, value: V) -> Option<V> {
        if let Some(slot) = self.inline.get_mut(id) {
            let previous = slot.replace(value);
            if previous.is_none() {
                self.len += 1;
            }
            return previous;
        }
        if let Some((_, existing)) = self.overflow.iter_mut().find(|(key, _)| *key == id) {
            return Some(std::mem::replace(existing, value));
        }
        self.overflow.push((id, value));
        self.len += 1;
        None
    }
}

#[cfg(test)]
mod tests {
    use super::IdMap;

    #[test]
    fn stores_and_replaces_inline_and_overflow_keys() {
        let mut map = IdMap::new();
        assert!(map.is_empty());
        assert_eq!(map.insert(0, 10), None);
        assert_eq!(map.insert(31, 20), None);
        assert_eq!(map.insert(32, 30), None);
        assert_eq!(map.insert(u16::MAX as usize, 40), None);
        assert!(!map.is_empty());
        assert_eq!(map.get(0), Some(&10));
        assert_eq!(map.get(31), Some(&20));
        assert_eq!(map.get(32), Some(&30));
        assert_eq!(map.get(u16::MAX as usize), Some(&40));
        assert_eq!(map.insert(31, 25), Some(20));
        assert_eq!(map.insert(32, 35), Some(30));
        assert_eq!(map.get(31), Some(&25));
        assert_eq!(map.get(32), Some(&35));
        assert!(!map.contains_key(1));
        assert!(!map.contains_key(33));
    }
}
