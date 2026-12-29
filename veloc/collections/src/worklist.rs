use alloc::collections::VecDeque;
use cranelift_entity::{EntityRef, SecondaryMap};

/// FIFO for dense entity IDs. An entity can be queued again as soon as it is popped.
pub struct EntityWorklist<K: EntityRef> {
    pending: VecDeque<K>,
    queued: SecondaryMap<K, bool>,
}

impl<K: EntityRef> Default for EntityWorklist<K> {
    fn default() -> Self {
        Self {
            pending: VecDeque::new(),
            queued: SecondaryMap::new(),
        }
    }
}

impl<K: EntityRef> EntityWorklist<K> {
    /// Returns true if this call added the entity.
    pub fn push(&mut self, key: K) -> bool {
        if self.queued[key] {
            return false;
        }
        self.queued[key] = true;
        self.pending.push_back(key);
        true
    }

    pub fn pop(&mut self) -> Option<K> {
        let key = self.pending.pop_front()?;
        self.queued[key] = false;
        Some(key)
    }

    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    pub fn clear(&mut self) {
        for key in self.pending.drain(..) {
            self.queued[key] = false;
        }
    }
}

impl<K: EntityRef> Extend<K> for EntityWorklist<K> {
    fn extend<T: IntoIterator<Item = K>>(&mut self, keys: T) {
        for key in keys {
            self.push(key);
        }
    }
}

impl<K: EntityRef> FromIterator<K> for EntityWorklist<K> {
    fn from_iter<T: IntoIterator<Item = K>>(keys: T) -> Self {
        let mut work = Self::default();
        work.extend(keys);
        work
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LinkId;

    #[test]
    fn deduplicates_until_pop_or_clear() {
        let (a, b, c) = (LinkId(7), LinkId(0), LinkId(65));
        let mut work: EntityWorklist<_> = [a, b, a].into_iter().collect();
        assert_eq!(work.pop(), Some(a));
        assert!(work.push(a));
        assert!(!work.push(b));
        work.extend([b, c]);
        assert_eq!(work.pop(), Some(b));
        assert_eq!(work.pop(), Some(a));
        work.clear();
        assert!(work.is_empty());
        assert!(work.push(c));
        assert_eq!(work.pop(), Some(c));
        assert_eq!(work.pop(), None);
    }
}
