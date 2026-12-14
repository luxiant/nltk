//! Lazy sequence combinators and a deterministic insertion-ordered map.
//!
//! Provides [`LazySequence`] combinators ([`LazySubsequence`], [`LazyConcatenation`],
//! [`LazyMap`], [`LazyZip`], [`LazyEnumerate`]) mirroring Python `nltk.collections`,
//! together with [`OrderedMap`] backed by a `BTreeMap` index for deterministic lookup.
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_infra::collections::{LazySequence, LazySubsequence, OrderedMap};
//!
//! let mut map = OrderedMap::new();
//! map.insert("first", 1);
//! map.insert("second", 2);
//! let pairs: Vec<_> = map.iter().map(|(&k, &v)| (k, v)).collect();
//! assert_eq!(pairs, vec![("first", 1), ("second", 2)]);
//!
//! let slice = LazySubsequence::new(vec![10, 20, 30, 40], 1, 3);
//! assert_eq!(slice.iter().collect::<Vec<_>>(), vec![20, 30]);
//! ```

use std::borrow::Borrow;
use std::collections::BTreeMap;
use std::iter::FusedIterator;
use std::marker::PhantomData;

// DD:DQ-9 — Define LazySequence for repeatable index-based lazy views.
/// Read-only sequence whose elements can be accessed by index and iterated repeatedly on demand.
pub trait LazySequence {
    /// Element type yielded by this sequence.
    type Item;

    /// Return the total number of elements in the sequence.
    fn len(&self) -> usize;

    /// Return `true` when the sequence contains no elements.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Retrieve the element at `index`, returning `None` when out of bounds.
    fn get(&self, index: usize) -> Option<Self::Item>;

    /// Return a reusable iterator over all elements of this sequence.
    fn iter(&self) -> LazySequenceIter<'_, Self> {
        LazySequenceIter::new(self)
    }
}

impl<T: Clone> LazySequence for Vec<T> {
    type Item = T;

    fn len(&self) -> usize {
        Vec::len(self)
    }

    fn get(&self, index: usize) -> Option<Self::Item> {
        self.as_slice().get(index).cloned()
    }
}

impl<T: Clone> LazySequence for [T] {
    type Item = T;

    fn len(&self) -> usize {
        <[T]>::len(self)
    }

    fn get(&self, index: usize) -> Option<Self::Item> {
        <[T]>::get(self, index).cloned()
    }
}

impl<S: LazySequence + ?Sized> LazySequence for &S {
    type Item = S::Item;

    fn len(&self) -> usize {
        (**self).len()
    }

    fn get(&self, index: usize) -> Option<Self::Item> {
        (**self).get(index)
    }
}

// DD:DQ-9 — Provide a lightweight index-based iterator over any LazySequence.
/// Index-based iterator over a [`LazySequence`].
#[derive(Debug)]
pub struct LazySequenceIter<'a, S: ?Sized> {
    seq: &'a S,
    front: usize,
    back: usize,
}

impl<'a, S: LazySequence + ?Sized> LazySequenceIter<'a, S> {
    /// Create a new iterator spanning the full range of `seq`.
    pub fn new(seq: &'a S) -> Self {
        Self {
            seq,
            front: 0,
            back: seq.len(),
        }
    }
}

impl<S: LazySequence + ?Sized> Iterator for LazySequenceIter<'_, S> {
    type Item = S::Item;

    fn next(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        let idx = self.front;
        self.front += 1;
        self.seq.get(idx)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.back.saturating_sub(self.front);
        (remaining, Some(remaining))
    }
}

impl<S: LazySequence + ?Sized> DoubleEndedIterator for LazySequenceIter<'_, S> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        self.back -= 1;
        self.seq.get(self.back)
    }
}

impl<S: LazySequence + ?Sized> ExactSizeIterator for LazySequenceIter<'_, S> {}
impl<S: LazySequence + ?Sized> FusedIterator for LazySequenceIter<'_, S> {}

// DD:DQ-9 — Implement LazySubsequence with safe [start..end) clamping.
/// Lazy view over a clamped half-open subrange of an underlying [`LazySequence`].
#[derive(Debug, Clone)]
pub struct LazySubsequence<S> {
    source: S,
    start: usize,
    end: usize,
}

impl<S: LazySequence> LazySubsequence<S> {
    /// Construct a subsequence over `start..end`, clamping both bounds to `0..=source.len()`.
    pub fn new(source: S, start: usize, end: usize) -> Self {
        let len = source.len();
        let clamped_end = end.min(len);
        let clamped_start = start.min(clamped_end);
        Self {
            source,
            start: clamped_start,
            end: clamped_end,
        }
    }

    /// Return the clamped inclusive start index within the source sequence.
    pub fn start(&self) -> usize {
        self.start
    }

    /// Return the clamped exclusive end index within the source sequence.
    pub fn end(&self) -> usize {
        self.end
    }

    /// Borrow the underlying source sequence.
    pub fn source(&self) -> &S {
        &self.source
    }
}

impl<S: LazySequence> LazySequence for LazySubsequence<S> {
    type Item = S::Item;

    fn len(&self) -> usize {
        self.end - self.start
    }

    fn get(&self, index: usize) -> Option<Self::Item> {
        if index >= self.len() {
            return None;
        }
        self.source.get(self.start + index)
    }
}

// DD:DQ-9 — Implement LazyConcatenation using binary search over cumulative lengths.
/// Lazy concatenation of multiple [`LazySequence`] values with O(log m) indexed lookup.
#[derive(Debug, Clone)]
pub struct LazyConcatenation<S> {
    sequences: Vec<S>,
    cumulative_ends: Vec<usize>,
}

impl<S: LazySequence> LazyConcatenation<S> {
    /// Construct a concatenated view from `sequences`.
    pub fn new(sequences: Vec<S>) -> Self {
        let mut cumulative_ends = Vec::with_capacity(sequences.len());
        let mut total = 0usize;
        for seq in &sequences {
            total = total.saturating_add(seq.len());
            cumulative_ends.push(total);
        }
        Self {
            sequences,
            cumulative_ends,
        }
    }

    /// Borrow the underlying member sequences.
    pub fn sequences(&self) -> &[S] {
        &self.sequences
    }
}

impl<S: LazySequence> LazySequence for LazyConcatenation<S> {
    type Item = S::Item;

    fn len(&self) -> usize {
        self.cumulative_ends.last().copied().unwrap_or(0)
    }

    fn get(&self, index: usize) -> Option<Self::Item> {
        let seq_idx = self.cumulative_ends.partition_point(|&end| end <= index);
        let target = self.sequences.get(seq_idx)?;
        let prev_end = if seq_idx == 0 {
            0
        } else {
            self.cumulative_ends[seq_idx - 1]
        };
        target.get(index - prev_end)
    }
}

// DD:DQ-9 — Implement LazyMap for on-demand element transformation.
/// Lazy sequence that applies a transformation function to elements of `S` on demand.
#[derive(Debug, Clone)]
pub struct LazyMap<S, F, U> {
    source: S,
    mapper: F,
    _marker: PhantomData<fn() -> U>,
}

impl<S, F, U> LazyMap<S, F, U>
where
    S: LazySequence,
    F: Fn(S::Item) -> U,
{
    /// Wrap `source` with the lazy transformation function `mapper`.
    pub fn new(source: S, mapper: F) -> Self {
        Self {
            source,
            mapper,
            _marker: PhantomData,
        }
    }

    /// Borrow the underlying source sequence.
    pub fn source(&self) -> &S {
        &self.source
    }
}

impl<S, F, U> LazySequence for LazyMap<S, F, U>
where
    S: LazySequence,
    F: Fn(S::Item) -> U,
{
    type Item = U;

    fn len(&self) -> usize {
        self.source.len()
    }

    fn get(&self, index: usize) -> Option<Self::Item> {
        self.source.get(index).map(&self.mapper)
    }
}

// DD:DQ-9 — Implement LazyZip truncated to the shorter sequence length.
/// Lazy sequence pairing elements from two sequences up to the shorter sequence length.
#[derive(Debug, Clone)]
pub struct LazyZip<A, B> {
    left: A,
    right: B,
}

impl<A: LazySequence, B: LazySequence> LazyZip<A, B> {
    /// Pair `left` and `right` element-by-element up to `left.len().min(right.len())`.
    pub fn new(left: A, right: B) -> Self {
        Self { left, right }
    }
}

impl<A: LazySequence, B: LazySequence> LazySequence for LazyZip<A, B> {
    type Item = (A::Item, B::Item);

    fn len(&self) -> usize {
        self.left.len().min(self.right.len())
    }

    fn get(&self, index: usize) -> Option<Self::Item> {
        if index >= self.len() {
            return None;
        }
        Some((self.left.get(index)?, self.right.get(index)?))
    }
}

// DD:DQ-9 — Implement LazyEnumerate yielding (index, item) pairs lazily.
/// Lazy sequence yielding `(index, item)` tuples for an underlying sequence.
#[derive(Debug, Clone)]
pub struct LazyEnumerate<S> {
    source: S,
}

impl<S: LazySequence> LazyEnumerate<S> {
    /// Wrap `source` to yield zero-based index pairs.
    pub fn new(source: S) -> Self {
        Self { source }
    }

    /// Borrow the underlying source sequence.
    pub fn source(&self) -> &S {
        &self.source
    }
}

impl<S: LazySequence> LazySequence for LazyEnumerate<S> {
    type Item = (usize, S::Item);

    fn len(&self) -> usize {
        self.source.len()
    }

    fn get(&self, index: usize) -> Option<Self::Item> {
        self.source.get(index).map(|item| (index, item))
    }
}

// DD:F-3 — Avoid RandomState hashing in OrderedMap to guarantee deterministic iteration.
// DD:DQ-9 — Implement OrderedMap using Vec and BTreeMap with insertion-order preservation.
/// Deterministic map preserving insertion order with O(log n) lookup via `BTreeMap`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrderedMap<K, V> {
    entries: Vec<(K, V)>,
    index: BTreeMap<K, usize>,
}

impl<K, V> Default for OrderedMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V> OrderedMap<K, V> {
    /// Create an empty [`OrderedMap`].
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            index: BTreeMap::new(),
        }
    }

    /// Return the number of stored key-value pairs.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` when the map contains no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterate over keys in insertion order.
    pub fn keys(&self) -> impl Iterator<Item = &K> {
        self.entries.iter().map(|(k, _)| k)
    }

    /// Iterate over values in insertion order.
    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.entries.iter().map(|(_, v)| v)
    }

    /// Iterate over `(&K, &V)` pairs in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.entries.iter().map(|(k, v)| (k, v))
    }
}

impl<K: Eq + Ord + Clone, V> OrderedMap<K, V> {
    /// Insert or update `key`. Updating an existing key preserves its original insertion slot.
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        if let Some(&pos) = self.index.get(&key) {
            return Some(std::mem::replace(&mut self.entries[pos].1, value));
        }
        let pos = self.entries.len();
        self.entries.push((key.clone(), value));
        self.index.insert(key, pos);
        None
    }

    /// Borrow the value associated with `key`, if present.
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        let &pos = self.index.get(key)?;
        self.entries.get(pos).map(|(_, v)| v)
    }

    /// Mutably borrow the value associated with `key`, if present.
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        let &pos = self.index.get(key)?;
        self.entries.get_mut(pos).map(|(_, v)| v)
    }

    /// Return `true` if `key` exists in the map.
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.index.contains_key(key)
    }

    /// Remove `key` and return its value while preserving the insertion order of remaining entries.
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        let pos = self.index.remove(key)?;
        let (_, removed) = self.entries.remove(pos);
        for (offset, (remaining_key, _)) in self.entries[pos..].iter().enumerate() {
            if let Some(slot) = self.index.get_mut::<K>(remaining_key) {
                *slot = pos + offset;
            }
        }
        Some(removed)
    }
}

impl<K: Eq + Ord + Clone, V> FromIterator<(K, V)> for OrderedMap<K, V> {
    fn from_iter<T: IntoIterator<Item = (K, V)>>(iter: T) -> Self {
        let mut map = Self::new();
        for (k, v) in iter {
            map.insert(k, v);
        }
        map
    }
}

impl<K, V> IntoIterator for OrderedMap<K, V> {
    type Item = (K, V);
    type IntoIter = std::vec::IntoIter<(K, V)>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

impl<'a, K, V> IntoIterator for &'a OrderedMap<K, V> {
    type Item = (&'a K, &'a V);
    type IntoIter = std::iter::Map<std::slice::Iter<'a, (K, V)>, fn(&'a (K, V)) -> (&'a K, &'a V)>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter().map(|(k, v)| (k, v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lazy_subsequence_clamps_bounds_and_supports_repeated_iteration() {
        let base = vec![10, 20, 30, 40, 50];
        let sub = LazySubsequence::new(base.clone(), 1, 4);
        assert_eq!(sub.len(), 3);
        assert!(!sub.is_empty());
        assert_eq!(sub.get(0), Some(20));
        assert_eq!(sub.get(2), Some(40));
        assert_eq!(sub.get(3), None);
        assert_eq!(sub.iter().collect::<Vec<_>>(), vec![20, 30, 40]);
        assert_eq!(sub.iter().rev().collect::<Vec<_>>(), vec![40, 30, 20]);

        let clamped = LazySubsequence::new(base.clone(), 10, 20);
        assert!(clamped.is_empty());
        assert_eq!(clamped.iter().collect::<Vec<_>>(), Vec::<i32>::new());

        let inverted = LazySubsequence::new(base, 4, 2);
        assert!(inverted.is_empty());
        assert_eq!(inverted.start(), 2);
        assert_eq!(inverted.end(), 2);
    }

    #[test]
    fn lazy_concatenation_handles_empty_segments_with_binary_search() {
        let concat = LazyConcatenation::new(vec![
            Vec::<i32>::new(),
            vec![1, 2],
            vec![],
            vec![3],
            vec![],
            vec![4, 5],
        ]);
        assert_eq!(concat.len(), 5);
        assert_eq!(concat.get(0), Some(1));
        assert_eq!(concat.get(2), Some(3));
        assert_eq!(concat.get(4), Some(5));
        assert_eq!(concat.get(5), None);
        assert_eq!(concat.iter().collect::<Vec<_>>(), vec![1, 2, 3, 4, 5]);

        let all_empty = LazyConcatenation::new(vec![Vec::<i32>::new(), Vec::new()]);
        assert!(all_empty.is_empty());
        assert_eq!(all_empty.get(0), None);
    }

    #[test]
    fn lazy_map_zip_and_enumerate_compose_deterministically() {
        let mapped = LazyMap::new(vec![1, 2, 3], |x| x * 10);
        let zipped = LazyZip::new(mapped, vec!["a", "b"]);
        let enumerated = LazyEnumerate::new(zipped);

        assert_eq!(enumerated.len(), 2);
        assert_eq!(enumerated.get(0), Some((0, (10, "a"))));
        assert_eq!(enumerated.get(1), Some((1, (20, "b"))));
        assert_eq!(enumerated.get(2), None);
        assert_eq!(
            enumerated.iter().collect::<Vec<_>>(),
            vec![(0, (10, "a")), (1, (20, "b"))]
        );
    }

    #[test]
    fn ordered_map_preserves_insertion_order_across_updates_and_removals() {
        let mut map = OrderedMap::new();
        assert!(map.is_empty());

        assert_eq!(map.insert("beta".to_string(), 2), None);
        assert_eq!(map.insert("alpha".to_string(), 1), None);
        assert_eq!(map.insert("gamma".to_string(), 3), None);
        assert_eq!(map.insert("beta".to_string(), 20), Some(2));

        assert_eq!(map.len(), 3);
        assert_eq!(map.get("beta"), Some(&20));
        assert!(map.contains_key("alpha"));
        assert_eq!(
            map.keys().map(String::as_str).collect::<Vec<_>>(),
            vec!["beta", "alpha", "gamma"]
        );

        if let Some(val) = map.get_mut("gamma") {
            *val = 30;
        }
        assert_eq!(map.remove("alpha"), Some(1));
        assert_eq!(map.remove("missing"), None);
        assert_eq!(map.get("gamma"), Some(&30));
        assert_eq!(
            map.iter()
                .map(|(k, v)| (k.as_str(), *v))
                .collect::<Vec<_>>(),
            vec![("beta", 20), ("gamma", 30)]
        );
        assert_eq!(
            map.into_iter().collect::<Vec<_>>(),
            vec![("beta".to_string(), 20), ("gamma".to_string(), 30)]
        );
    }
}
