//! [`TranspositionTable`]: search results keyed by the stable state hash.

use tabletop_core::StateHash;

use crate::Score;

/// What a stored score says about the true score of a position.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Bound {
    /// The score is exact.
    Exact,
    /// The true score is at least the stored score (the search failed high).
    Lower,
    /// The true score is at most the stored score (the search failed low).
    Upper,
}

/// One stored search result.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct TtEntry<M> {
    /// The full hash of the position, to tell positions sharing a slot apart.
    pub(crate) key: StateHash,
    /// The best move found, if any. Only ever used as an ordering hint: the search checks it
    /// against the generated legal moves before trying it.
    pub(crate) best_move: Option<M>,
    /// The score, relative to the stored position (mate scores count plies from it).
    pub(crate) score: Score,
    /// The remaining depth the score was searched to.
    pub(crate) depth: u8,
    /// How `score` relates to the true score.
    pub(crate) bound: Bound,
    /// The search that wrote the entry; entries from older searches are replaced first.
    generation: u8,
}

/// A fixed-size hash table of search results.
///
/// The table never grows: its size is fixed in bytes when it is created, and it holds a power
/// of two of slots so that the slot of a hash is a mask. Keys are [`StateHash`] values, which
/// are identical on every machine and in every run.
#[derive(Clone, Debug)]
pub(crate) struct TranspositionTable<M> {
    slots: Vec<Option<TtEntry<M>>>,
    mask: usize,
    generation: u8,
}

impl<M: Clone> TranspositionTable<M> {
    /// Creates a table that uses at most `bytes` bytes of slot memory (and at least one slot).
    #[must_use]
    pub(crate) fn with_bytes(bytes: usize) -> Self {
        let slot = size_of::<Option<TtEntry<M>>>().max(1);
        let wanted = (bytes / slot).max(1);
        let len = 1usize << (usize::BITS - 1 - wanted.leading_zeros());
        TranspositionTable {
            slots: vec![None; len],
            mask: len - 1,
            generation: 0,
        }
    }

    /// The number of slots.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    /// The memory used by the slots, in bytes.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn bytes(&self) -> usize {
        self.slots.len() * size_of::<Option<TtEntry<M>>>()
    }

    /// Removes every entry.
    pub(crate) fn clear(&mut self) {
        self.slots.fill(None);
    }

    /// Marks the start of a new search: entries from earlier searches become replaceable.
    pub(crate) fn new_search(&mut self) {
        self.generation = self.generation.wrapping_add(1);
    }

    fn slot(&self, key: StateHash) -> usize {
        // Truncating the key on 32-bit targets is fine: only the low bits are used.
        (key.0 as usize) & self.mask
    }

    /// The entry stored for `key`, if any.
    #[must_use]
    pub(crate) fn probe(&self, key: StateHash) -> Option<&TtEntry<M>> {
        self.slots
            .get(self.slot(key))
            .and_then(Option::as_ref)
            .filter(|entry| entry.key == key)
    }

    /// Stores a result. An entry for another position is replaced if it comes from an older
    /// search or was searched no deeper. A missing `best_move` keeps the move already stored
    /// for the same position.
    pub(crate) fn store(
        &mut self,
        key: StateHash,
        best_move: Option<M>,
        score: Score,
        depth: u8,
        bound: Bound,
    ) {
        let generation = self.generation;
        let index = self.slot(key);
        let Some(slot) = self.slots.get_mut(index) else {
            return;
        };
        let best_move = match slot {
            Some(old) if old.key == key => best_move.or_else(|| old.best_move.take()),
            Some(old) if old.generation == generation && old.depth > depth => return,
            _ => best_move,
        };
        *slot = Some(TtEntry {
            key,
            best_move,
            score,
            depth,
            bound,
            generation,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_is_a_power_of_two_within_budget() {
        let table = TranspositionTable::<u32>::with_bytes(1 << 20);
        assert!(table.len().is_power_of_two());
        assert!(table.bytes() <= 1 << 20);
        assert!(table.bytes() > 1 << 19);
        assert_eq!(TranspositionTable::<u32>::with_bytes(0).len(), 1);
    }

    #[test]
    fn store_and_probe() {
        let mut table = TranspositionTable::with_bytes(4096);
        let key = StateHash(0xABCD);
        assert!(table.probe(key).is_none());
        table.store(key, Some(7u32), 42, 3, Bound::Exact);
        let entry = table.probe(key).unwrap();
        assert_eq!(
            (entry.best_move, entry.score, entry.depth, entry.bound),
            (Some(7), 42, 3, Bound::Exact)
        );
        // A different key in the same slot is not returned.
        let len = u64::try_from(table.len()).unwrap();
        assert!(table.probe(StateHash(0xABCD + len)).is_none());
        // Storing without a move keeps the old move.
        table.store(key, None, 10, 4, Bound::Upper);
        assert_eq!(table.probe(key).unwrap().best_move, Some(7));
        table.clear();
        assert!(table.probe(key).is_none());
    }

    #[test]
    fn replacement_prefers_depth_then_age() {
        let mut table = TranspositionTable::with_bytes(1);
        assert_eq!(table.len(), 1);
        table.store(StateHash(1), Some(1u32), 0, 5, Bound::Exact);
        // Shallower result for another position in the same search: kept out.
        table.store(StateHash(2), Some(2), 0, 2, Bound::Exact);
        assert!(table.probe(StateHash(1)).is_some());
        // In a new search the old entry is replaceable.
        table.new_search();
        table.store(StateHash(2), Some(2), 0, 2, Bound::Exact);
        assert!(table.probe(StateHash(2)).is_some());
    }
}
