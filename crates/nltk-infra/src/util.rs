//! Pure infrastructure sequence, n-gram, combinatorics, and deterministic graph utilities.
//!
//! Mirrors Python `nltk.util` sequence combinators ([`pad_sequence`], [`ngrams`], [`bigrams`],
//! [`trigrams`], [`everygrams`], [`skipgrams`], [`choose`]) and graph utilities
//! ([`breadth_first`], [`transitive_closure`], [`invert_dict`], [`invert_graph`]), using
//! `BTreeMap` and `BTreeSet` for deterministic iteration and rejecting degenerate or unbounded
//! parameters with [`NltkError::InvalidArgument`].
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_infra::util::{bigrams, choose, everygrams, ngrams};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let grams: Vec<_> = ngrams(["a", "b", "c"], 2)?.collect();
//! assert_eq!(grams, vec![vec!["a", "b"], vec!["b", "c"]]);
//! assert_eq!(bigrams([1, 2, 3]).collect::<Vec<_>>(), vec![(1, 2), (2, 3)]);
//! assert_eq!(everygrams(["x", "y"], 1, Some(2))?.count(), 3);
//! assert_eq!(choose(5, 2)?, 10);
//! # Ok(())
//! # }
//! ```

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::error::{NltkError, Result};

// DD:DQ-11 — Bound default everygrams expansion to guard against O(n^3) memory exhaustion.
/// Maximum sequence length allowed when calling [`everygrams`] with `max_len = None`.
pub const MAX_EVERYGRAMS_DEFAULT_LEN: usize = 256;

// DD:DQ-11 — Bound per-window skipgram combinations to guard against combinatorial blow-up.
/// Maximum number of skipgram combinations allowed per sliding window.
pub const MAX_SKIPGRAMS_COMBINATIONS_PER_WINDOW: usize = 1_000_000;

// DD:DQ-11 — Separate optional padding settings into a dedicated PadOptions builder.
/// Configuration for optional left and right sequence padding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PadOptions<T> {
    /// Whether to prepend `n - 1` left padding elements.
    pub pad_left: bool,
    /// Whether to append `n - 1` right padding elements.
    pub pad_right: bool,
    /// Optional symbol inserted for left padding (`None` pads with `Option::None`).
    pub left_pad_symbol: Option<T>,
    /// Optional symbol inserted for right padding (`None` pads with `Option::None`).
    pub right_pad_symbol: Option<T>,
}

impl<T> Default for PadOptions<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> PadOptions<T> {
    /// Create default padding options with both sides disabled.
    pub fn new() -> Self {
        Self {
            pad_left: false,
            pad_right: false,
            left_pad_symbol: None,
            right_pad_symbol: None,
        }
    }

    /// Enable or disable left padding.
    pub fn with_pad_left(mut self, enabled: bool) -> Self {
        self.pad_left = enabled;
        self
    }

    /// Enable or disable right padding.
    pub fn with_pad_right(mut self, enabled: bool) -> Self {
        self.pad_right = enabled;
        self
    }

    /// Set the symbol used when `pad_left` is enabled.
    pub fn with_left_symbol(mut self, symbol: T) -> Self {
        self.left_pad_symbol = Some(symbol);
        self
    }

    /// Set the symbol used when `pad_right` is enabled.
    pub fn with_right_symbol(mut self, symbol: T) -> Self {
        self.right_pad_symbol = Some(symbol);
        self
    }
}

// DD:DQ-10 — Provide pure sequence padding in layer-0 nltk-infra.
// DD:DQ-11 — Reject n == 0 with InvalidArgument and preserve None padding semantics via Option<T>.
/// Pad an iterator for `n`-gram extraction using [`PadOptions`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when `n == 0`.
pub fn pad_sequence<I, T>(
    iter: I,
    n: usize,
    options: PadOptions<T>,
) -> Result<impl Iterator<Item = Option<T>>>
where
    I: IntoIterator<Item = T>,
    T: Clone,
{
    if n == 0 {
        return Err(NltkError::invalid_argument(
            "n",
            "ngram order must be greater than zero",
        ));
    }
    Ok(pad_sequence_unchecked(iter, n, options))
}

fn pad_sequence_unchecked<I, T>(
    iter: I,
    n: usize,
    options: PadOptions<T>,
) -> impl Iterator<Item = Option<T>>
where
    I: IntoIterator<Item = T>,
    T: Clone,
{
    let pad_count = n - 1;
    let left_count = if options.pad_left { pad_count } else { 0 };
    let right_count = if options.pad_right { pad_count } else { 0 };

    std::iter::repeat_n(options.left_pad_symbol, left_count)
        .chain(iter.into_iter().map(Some))
        .chain(std::iter::repeat_n(options.right_pad_symbol, right_count))
}

// DD:DQ-11 — Provide concrete-typed padding when explicit padding symbols are supplied.
/// Pad an iterator with concrete left and/or right symbols without wrapping elements in `Option`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when `n == 0`.
pub fn pad_sequence_with<I>(
    iter: I,
    n: usize,
    left: Option<I::Item>,
    right: Option<I::Item>,
) -> Result<impl Iterator<Item = I::Item>>
where
    I: IntoIterator,
    I::Item: Clone,
{
    if n == 0 {
        return Err(NltkError::invalid_argument(
            "n",
            "ngram order must be greater than zero",
        ));
    }
    let pad_count = n - 1;
    let left_iter = left
        .into_iter()
        .flat_map(move |sym| std::iter::repeat_n(sym, pad_count));
    let right_iter = right
        .into_iter()
        .flat_map(move |sym| std::iter::repeat_n(sym, pad_count));
    Ok(left_iter.chain(iter).chain(right_iter))
}

struct NgramsIter<I: Iterator> {
    iter: I,
    n: usize,
    window: VecDeque<I::Item>,
    initialized: bool,
    done: bool,
}

impl<I> NgramsIter<I>
where
    I: Iterator,
{
    fn new(iter: I, n: usize) -> Self {
        Self {
            iter,
            n,
            window: VecDeque::with_capacity(n),
            initialized: false,
            done: false,
        }
    }
}

impl<I> Iterator for NgramsIter<I>
where
    I: Iterator,
    I::Item: Clone,
{
    type Item = Vec<I::Item>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        if !self.initialized {
            self.initialized = true;
            for _ in 0..self.n {
                match self.iter.next() {
                    Some(item) => self.window.push_back(item),
                    None => {
                        self.done = true;
                        return None;
                    }
                }
            }
            return Some(self.window.iter().cloned().collect());
        }

        match self.iter.next() {
            Some(item) => {
                self.window.pop_front();
                self.window.push_back(item);
                Some(self.window.iter().cloned().collect())
            }
            None => {
                self.done = true;
                None
            }
        }
    }
}

// DD:DQ-10 — Provide pure n-gram generation in layer-0 nltk-infra.
// DD:DQ-11 — Reject n == 0 with InvalidArgument instead of yielding empty tuples.
/// Generate contiguous `n`-grams from `iter` as `Vec` windows.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when `n == 0`.
pub fn ngrams<I>(iter: I, n: usize) -> Result<impl Iterator<Item = Vec<I::Item>>>
where
    I: IntoIterator,
    I::Item: Clone,
{
    if n == 0 {
        return Err(NltkError::invalid_argument(
            "n",
            "ngram order must be greater than zero",
        ));
    }
    Ok(NgramsIter::new(iter.into_iter(), n))
}

// DD:DQ-11 — Expose PadOptions-based ngrams variant while keeping base ngrams unboxed.
/// Generate contiguous `n`-grams after applying [`PadOptions`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when `n == 0`.
pub fn ngrams_with_options<I>(
    iter: I,
    n: usize,
    options: PadOptions<I::Item>,
) -> Result<impl Iterator<Item = Vec<Option<I::Item>>>>
where
    I: IntoIterator,
    I::Item: Clone,
{
    let padded = pad_sequence(iter, n, options)?;
    ngrams(padded, n)
}

struct PairwiseIter<I: Iterator> {
    iter: I,
    prev: Option<I::Item>,
}

impl<I: Iterator> PairwiseIter<I> {
    fn new(mut iter: I) -> Self {
        let prev = iter.next();
        Self { iter, prev }
    }
}

impl<I> Iterator for PairwiseIter<I>
where
    I: Iterator,
    I::Item: Clone,
{
    type Item = (I::Item, I::Item);

    fn next(&mut self) -> Option<Self::Item> {
        let next_item = self.iter.next()?;
        let prev_item = self.prev.replace(next_item.clone())?;
        Some((prev_item, next_item))
    }
}

// DD:DQ-10 — Provide pairwise adjacent iteration utility.
/// Yield overlapping adjacent pairs `(s0, s1), (s1, s2), ...`.
pub fn pairwise<I>(iter: I) -> impl Iterator<Item = (I::Item, I::Item)>
where
    I: IntoIterator,
    I::Item: Clone,
{
    PairwiseIter::new(iter.into_iter())
}

// DD:DQ-11 — Provide zero-wrapping bigrams convenience iterator.
/// Generate contiguous 2-grams as `(first, second)` pairs.
pub fn bigrams<I>(iter: I) -> impl Iterator<Item = (I::Item, I::Item)>
where
    I: IntoIterator,
    I::Item: Clone,
{
    pairwise(iter)
}

// DD:DQ-11 — Provide padded bigrams variant accepting PadOptions.
/// Generate contiguous 2-grams after applying [`PadOptions`].
pub fn bigrams_with_options<I>(
    iter: I,
    options: PadOptions<I::Item>,
) -> impl Iterator<Item = (Option<I::Item>, Option<I::Item>)>
where
    I: IntoIterator,
    I::Item: Clone,
{
    pairwise(pad_sequence_unchecked(iter, 2, options))
}

struct TrigramsIter<I: Iterator> {
    iter: I,
    first: Option<I::Item>,
    second: Option<I::Item>,
}

impl<I: Iterator> TrigramsIter<I> {
    fn new(mut iter: I) -> Self {
        let first = iter.next();
        let second = if first.is_some() { iter.next() } else { None };
        Self {
            iter,
            first,
            second,
        }
    }
}

impl<I> Iterator for TrigramsIter<I>
where
    I: Iterator,
    I::Item: Clone,
{
    type Item = (I::Item, I::Item, I::Item);

    fn next(&mut self) -> Option<Self::Item> {
        let third = self.iter.next()?;
        let second = self.second.replace(third.clone())?;
        let first = self.first.replace(second.clone())?;
        Some((first, second, third))
    }
}

// DD:DQ-11 — Provide zero-wrapping trigrams convenience iterator.
/// Generate contiguous 3-grams as `(first, second, third)` triples.
pub fn trigrams<I>(iter: I) -> impl Iterator<Item = (I::Item, I::Item, I::Item)>
where
    I: IntoIterator,
    I::Item: Clone,
{
    TrigramsIter::new(iter.into_iter())
}

// DD:DQ-11 — Provide padded trigrams variant accepting PadOptions.
/// Generate contiguous 3-grams after applying [`PadOptions`].
// Keep the explicit 3-tuple return type mandated by the public util API specification.
#[allow(clippy::type_complexity)]
pub fn trigrams_with_options<I>(
    iter: I,
    options: PadOptions<I::Item>,
) -> impl Iterator<Item = (Option<I::Item>, Option<I::Item>, Option<I::Item>)>
where
    I: IntoIterator,
    I::Item: Clone,
{
    trigrams(pad_sequence_unchecked(iter, 3, options))
}

struct EverygramsIter<T> {
    items: Vec<T>,
    min_len: usize,
    max_len: usize,
    start: usize,
    cur_len: usize,
}

impl<T: Clone> Iterator for EverygramsIter<T> {
    type Item = Vec<T>;

    fn next(&mut self) -> Option<Self::Item> {
        while self.start < self.items.len() {
            let remaining = self.items.len() - self.start;
            let upper = remaining.min(self.max_len);
            if self.cur_len <= upper {
                let len = self.cur_len;
                self.cur_len += 1;
                return Some(self.items[self.start..self.start + len].to_vec());
            }
            self.start += 1;
            self.cur_len = self.min_len;
        }
        None
    }
}

// DD:DQ-11 — Generate everygrams in start-position order with CWE-770 default length guard.
/// Generate all contiguous `n`-grams with lengths in `min_len..=max_len` in start-position order.
///
/// When `max_len` is `None`, the maximum length defaults to the input length, bounded by
/// [`MAX_EVERYGRAMS_DEFAULT_LEN`] to guard against cubic allocation blow-up.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when `min_len == 0`,
/// when `max_len < Some(min_len)`, or when `max_len` is `None` and the sequence exceeds
/// [`MAX_EVERYGRAMS_DEFAULT_LEN`].
pub fn everygrams<I>(
    iter: I,
    min_len: usize,
    max_len: Option<usize>,
) -> Result<impl Iterator<Item = Vec<I::Item>>>
where
    I: IntoIterator,
    I::Item: Clone,
{
    if min_len == 0 {
        return Err(NltkError::invalid_argument(
            "min_len",
            "min_len must be greater than zero",
        ));
    }
    if let Some(max) = max_len
        && max < min_len
    {
        return Err(NltkError::invalid_argument(
            "max_len",
            "max_len must be greater than or equal to min_len",
        ));
    }

    let items: Vec<I::Item> = iter.into_iter().collect();
    let effective_max = match max_len {
        Some(max) => max,
        None => {
            if items.len() > MAX_EVERYGRAMS_DEFAULT_LEN {
                return Err(NltkError::invalid_argument(
                    "max_len",
                    format!(
                        "default max_len is limited to sequences of at most {MAX_EVERYGRAMS_DEFAULT_LEN} items (got {}); pass an explicit max_len",
                        items.len()
                    ),
                ));
            }
            items.len()
        }
    };

    Ok(EverygramsIter {
        items,
        min_len,
        max_len: effective_max,
        start: 0,
        cur_len: min_len,
    })
}

/// Advance lexicographical index combination `indices` of length `r` within `0..pool_len`.
fn next_combination(indices: &mut [usize], pool_len: usize) -> bool {
    let r = indices.len();
    let mut pivot = None;
    for i in (0..r).rev() {
        if indices[i] != i + pool_len - r {
            pivot = Some(i);
            break;
        }
    }
    let Some(i) = pivot else {
        return false;
    };
    indices[i] += 1;
    for j in (i + 1)..r {
        indices[j] = indices[j - 1] + 1;
    }
    true
}

// DD:DQ-11 — Generate k-skip-n-grams with combinatorial window limit validation.
/// Generate all `k`-skip-`n`-grams from `iter`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when `n == 0` or
/// when `n > 1` exceeds [`MAX_SKIPGRAMS_COMBINATIONS_PER_WINDOW`].
pub fn skipgrams<I>(iter: I, n: usize, k: usize) -> Result<impl Iterator<Item = Vec<I::Item>>>
where
    I: IntoIterator,
    I::Item: Clone,
{
    if n == 0 {
        return Err(NltkError::invalid_argument(
            "n",
            "ngram order must be greater than zero",
        ));
    }

    if n > 1 {
        if n > MAX_SKIPGRAMS_COMBINATIONS_PER_WINDOW || k > MAX_SKIPGRAMS_COMBINATIONS_PER_WINDOW {
            return Err(NltkError::invalid_argument(
                "n, k",
                format!(
                    "skipgram parameters n={n} and k={k} exceed maximum allowed limit ({MAX_SKIPGRAMS_COMBINATIONS_PER_WINDOW})"
                ),
            ));
        }
        let Some(window_tail) = n.checked_add(k).and_then(|sum| sum.checked_sub(1)) else {
            return Err(NltkError::invalid_argument(
                "n, k",
                "skipgram window size overflows usize",
            ));
        };
        let comb_count = choose(window_tail, n - 1).map_err(|_| {
            NltkError::invalid_argument(
                "n, k",
                format!(
                    "skipgram combinations per window exceed maximum allowed ({MAX_SKIPGRAMS_COMBINATIONS_PER_WINDOW})"
                ),
            )
        })?;
        if comb_count > MAX_SKIPGRAMS_COMBINATIONS_PER_WINDOW as u128 {
            return Err(NltkError::invalid_argument(
                "n, k",
                format!(
                    "skipgram parameters n={n} and k={k} require {comb_count} combinations per window (max {MAX_SKIPGRAMS_COMBINATIONS_PER_WINDOW})"
                ),
            ));
        }
    }

    let items: Vec<I::Item> = iter.into_iter().collect();
    let mut output = Vec::new();

    if n == 1 {
        for item in items {
            output.push(vec![item]);
        }
        return Ok(output.into_iter());
    }

    let tail_pick = n - 1;
    let window_span = n.saturating_add(k);
    for head_idx in 0..items.len() {
        let tail_start = head_idx + 1;
        let tail_end = head_idx.saturating_add(window_span).min(items.len());
        if tail_end <= tail_start {
            break;
        }
        let pool_len = tail_end - tail_start;
        if pool_len < tail_pick {
            continue;
        }

        let mut comb: Vec<usize> = (0..tail_pick).collect();
        loop {
            let mut gram = Vec::with_capacity(n);
            gram.push(items[head_idx].clone());
            for &rel_idx in &comb {
                gram.push(items[tail_start + rel_idx].clone());
            }
            output.push(gram);
            if !next_combination(&mut comb, pool_len) {
                break;
            }
        }
    }

    Ok(output.into_iter())
}

// DD:DQ-10 — Provide pure breadth-first traversal in layer-0 nltk-infra.
// DD:DQ-11 — Preserve deterministic child emission order during breadth-first traversal.
/// Traverse a tree or acyclic relation in breadth-first order starting at `root`.
///
/// `max_depth = Some(0)` visits only `root`; `max_depth = None` traverses without a depth bound.
pub fn breadth_first<T, F, I>(root: T, mut children: F, max_depth: Option<usize>) -> Vec<T>
where
    F: FnMut(&T) -> I,
    I: IntoIterator<Item = T>,
{
    let mut visited = Vec::new();
    let mut queue = VecDeque::new();
    queue.push_back((root, 0usize));

    while let Some((node, depth)) = queue.pop_front() {
        let can_expand = max_depth.is_none_or(|limit| depth < limit);
        if can_expand {
            for child in children(&node) {
                queue.push_back((child, depth + 1));
            }
        }
        visited.push(node);
    }

    visited
}

// DD:F-3 — Use BTreeMap and BTreeSet for deterministic transitive closure ordering.
// DD:DQ-11 — Compute directed graph transitive closure (optionally reflexive).
/// Compute the transitive closure of a directed graph represented as adjacency sets.
///
/// When `reflexive` is `true`, every vertex includes itself in its closure set.
pub fn transitive_closure<T: Ord + Clone>(
    edges: &BTreeMap<T, BTreeSet<T>>,
    reflexive: bool,
) -> BTreeMap<T, BTreeSet<T>> {
    let mut closure: BTreeMap<T, BTreeSet<T>> = BTreeMap::new();
    for node in edges.keys() {
        let mut init = BTreeSet::new();
        if reflexive {
            init.insert(node.clone());
        }
        closure.insert(node.clone(), init);
    }

    for start in edges.keys() {
        let mut reachable = closure.get(start).cloned().unwrap_or_default();
        let mut queue: VecDeque<T> = edges
            .get(start)
            .into_iter()
            .flat_map(|neighbors| neighbors.iter().cloned())
            .collect();

        while let Some(target) = queue.pop_front() {
            closure.entry(target.clone()).or_insert_with(|| {
                let mut base = BTreeSet::new();
                if reflexive {
                    base.insert(target.clone());
                }
                base
            });

            if reachable.insert(target.clone())
                && let Some(next_neighbors) = edges.get(&target)
            {
                for next in next_neighbors {
                    if !reachable.contains(next) {
                        queue.push_back(next.clone());
                    }
                }
            }
        }

        closure.insert(start.clone(), reachable);
    }

    closure
}

// DD:F-3 — Use BTreeMap to guarantee deterministic inverted dictionary order.
// DD:DQ-11 — Invert a multi-valued mapping deterministically.
/// Invert a mapping from keys to value lists into a mapping from values to sorted key lists.
pub fn invert_dict<K: Ord + Clone, V: Ord + Clone>(
    mapping: &BTreeMap<K, Vec<V>>,
) -> BTreeMap<V, Vec<K>> {
    let mut inverted: BTreeMap<V, Vec<K>> = BTreeMap::new();
    for (key, values) in mapping {
        for value in values {
            inverted.entry(value.clone()).or_default().push(key.clone());
        }
    }
    inverted
}

// DD:F-3 — Use BTreeMap and BTreeSet to guarantee deterministic inverted graph order.
// DD:DQ-11 — Invert directed graph edges deterministically.
/// Reverse all directed edges in an adjacency-set graph.
pub fn invert_graph<K: Ord + Clone, V: Ord + Clone>(
    graph: &BTreeMap<K, BTreeSet<V>>,
) -> BTreeMap<V, BTreeSet<K>> {
    let mut inverted: BTreeMap<V, BTreeSet<K>> = BTreeMap::new();
    for (source, targets) in graph {
        for target in targets {
            inverted
                .entry(target.clone())
                .or_default()
                .insert(source.clone());
        }
    }
    inverted
}

// DD:DQ-10 — Provide one-level nested sequence flattening.
/// Flatten one level of nested iterables into a single `Vec`.
pub fn flatten<I, Inner>(nested: I) -> Vec<Inner::Item>
where
    I: IntoIterator<Item = Inner>,
    Inner: IntoIterator,
{
    nested.into_iter().flatten().collect()
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let rem = a % b;
        a = b;
        b = rem;
    }
    a
}

// DD:DQ-10 — Maintain Python nltk.util.choose(n, k) binomial coefficient parity.
// DD:DQ-11 — Cancel common factors per step and report u128 overflow as InvalidArgument.
/// Compute the binomial coefficient `C(n, k)` ("`n` choose `k`").
///
/// Returns `Ok(0)` when `k > n` and `Ok(1)` when `k == 0 || k == n`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] if the exact
/// binomial coefficient overflows `u128`.
pub fn choose(n: usize, k: usize) -> Result<u128> {
    if k > n {
        return Ok(0);
    }
    let r = k.min(n - k);
    if r == 0 {
        return Ok(1);
    }

    let mut acc: u128 = 1;
    for step in 1..=r {
        let num = (n - r + step) as u128;
        let den = step as u128;

        let g1 = gcd(num, den);
        let num_reduced = num / g1;
        let den_reduced = den / g1;

        let g2 = gcd(acc, den_reduced);
        let acc_reduced = acc / g2;
        let den_rem = den_reduced / g2;
        let num_final = num_reduced / den_rem;

        acc = acc_reduced.checked_mul(num_final).ok_or_else(|| {
            NltkError::invalid_argument(
                "n, k",
                format!("binomial coefficient choose({n}, {k}) overflows u128"),
            )
        })?;
    }

    Ok(acc)
}

// DD:F-3 — Deduplicate elements deterministically with BTreeSet while preserving first appearance order.
// DD:DQ-10 — Provide unique_list order-preserving deduplication.
/// Return a `Vec` containing the first occurrence of each distinct item in original order.
pub fn unique_list<T: Ord + Clone, I: IntoIterator<Item = T>>(iter: I) -> Vec<T> {
    let mut seen = BTreeSet::new();
    let mut unique = Vec::new();
    for item in iter {
        if seen.insert(item.clone()) {
            unique.push(item);
        }
    }
    unique
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pad_sequence_and_ngrams_match_nltk_semantics() {
        let opts = PadOptions::new()
            .with_pad_left(true)
            .with_pad_right(true)
            .with_left_symbol("<s>")
            .with_right_symbol("</s>");
        let padded: Vec<_> = pad_sequence(["a", "b", "c"], 2, opts.clone())
            .unwrap()
            .collect();
        assert_eq!(
            padded,
            vec![Some("<s>"), Some("a"), Some("b"), Some("c"), Some("</s>")]
        );

        let concrete: Vec<_> = pad_sequence_with(["a", "b"], 3, Some("<s>"), Some("</s>"))
            .unwrap()
            .collect();
        assert_eq!(concrete, vec!["<s>", "<s>", "a", "b", "</s>", "</s>"]);

        let padded_ngrams: Vec<_> = ngrams_with_options(["a", "b"], 2, opts).unwrap().collect();
        assert_eq!(
            padded_ngrams,
            vec![
                vec![Some("<s>"), Some("a")],
                vec![Some("a"), Some("b")],
                vec![Some("b"), Some("</s>")],
            ]
        );

        let default_none_pad: Vec<_> =
            bigrams_with_options([1, 2], PadOptions::new().with_pad_right(true)).collect();
        assert_eq!(default_none_pad, vec![(Some(1), Some(2)), (Some(2), None)]);

        assert!(matches!(
            pad_sequence([1, 2], 0, PadOptions::new()),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(matches!(
            pad_sequence_with([1, 2], 0, Some(0), None),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(matches!(
            ngrams([1, 2], 0),
            Err(NltkError::InvalidArgument { .. })
        ));
    }

    #[test]
    fn ngrams_bigrams_trigrams_and_pairwise_handle_short_and_empty_inputs() {
        assert_eq!(
            ngrams([1, 2, 3, 4, 5], 3).unwrap().collect::<Vec<_>>(),
            vec![vec![1, 2, 3], vec![2, 3, 4], vec![3, 4, 5]]
        );
        assert!(ngrams([1, 2], 3).unwrap().next().is_none());
        assert!(ngrams(Vec::<i32>::new(), 2).unwrap().next().is_none());

        assert_eq!(bigrams([1, 2, 3]).collect::<Vec<_>>(), vec![(1, 2), (2, 3)]);
        assert_eq!(
            trigrams([1, 2, 3, 4]).collect::<Vec<_>>(),
            vec![(1, 2, 3), (2, 3, 4)]
        );
        assert_eq!(
            trigrams_with_options(
                [1, 2],
                PadOptions::new().with_pad_left(true).with_left_symbol(0)
            )
            .collect::<Vec<_>>(),
            vec![(Some(0), Some(0), Some(1)), (Some(0), Some(1), Some(2))]
        );
        assert_eq!(
            pairwise([10, 20, 30]).collect::<Vec<_>>(),
            vec![(10, 20), (20, 30)]
        );
        assert!(pairwise([10]).next().is_none());
    }

    #[test]
    fn everygrams_matches_start_position_order_and_enforces_cwe770_guard() {
        let grams: Vec<_> = everygrams(["a", "b", "c"], 1, None).unwrap().collect();
        assert_eq!(
            grams,
            vec![
                vec!["a"],
                vec!["a", "b"],
                vec!["a", "b", "c"],
                vec!["b"],
                vec!["b", "c"],
                vec!["c"],
            ]
        );

        let bounded: Vec<_> = everygrams(["a", "b", "c"], 1, Some(2)).unwrap().collect();
        assert_eq!(
            bounded,
            vec![
                vec!["a"],
                vec!["a", "b"],
                vec!["b"],
                vec!["b", "c"],
                vec!["c"],
            ]
        );

        assert!(
            everygrams(Vec::<i32>::new(), 1, None)
                .unwrap()
                .next()
                .is_none()
        );
        assert!(matches!(
            everygrams(["a"], 0, None),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(matches!(
            everygrams(["a", "b"], 3, Some(2)),
            Err(NltkError::InvalidArgument { .. })
        ));

        let too_long: Vec<usize> = (0..=MAX_EVERYGRAMS_DEFAULT_LEN).collect();
        assert!(matches!(
            everygrams(too_long.clone(), 1, None),
            Err(NltkError::InvalidArgument { .. })
        ));
        // Explicit max_len is allowed even when sequence exceeds default guard.
        assert_eq!(
            everygrams(too_long, 1, Some(1)).unwrap().count(),
            MAX_EVERYGRAMS_DEFAULT_LEN + 1
        );
    }

    #[test]
    fn skipgrams_matches_nltk_doctest_and_enforces_limits() {
        let sent = ["Insurgents", "killed", "in", "ongoing", "fighting"];
        let s22: Vec<_> = skipgrams(sent, 2, 2).unwrap().collect();
        assert_eq!(
            s22,
            vec![
                vec!["Insurgents", "killed"],
                vec!["Insurgents", "in"],
                vec!["Insurgents", "ongoing"],
                vec!["killed", "in"],
                vec!["killed", "ongoing"],
                vec!["killed", "fighting"],
                vec!["in", "ongoing"],
                vec!["in", "fighting"],
                vec!["ongoing", "fighting"],
            ]
        );

        let s32: Vec<_> = skipgrams(sent, 3, 2).unwrap().collect();
        assert_eq!(s32.len(), 10);
        assert_eq!(s32[0], vec!["Insurgents", "killed", "in"]);
        assert_eq!(s32[9], vec!["in", "ongoing", "fighting"]);

        // k == 0 matches regular ngrams.
        assert_eq!(
            skipgrams([1, 2, 3, 4], 2, 0).unwrap().collect::<Vec<_>>(),
            ngrams([1, 2, 3, 4], 2).unwrap().collect::<Vec<_>>()
        );

        assert!(matches!(
            skipgrams([1, 2], 0, 1),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(matches!(
            skipgrams([1, 2], 12, 15),
            Err(NltkError::InvalidArgument { .. })
        ));
    }

    #[test]
    fn choose_matches_binomial_coefficients_and_detects_overflow() {
        assert_eq!(choose(4, 2).unwrap(), 6);
        assert_eq!(choose(6, 2).unwrap(), 15);
        assert_eq!(choose(5, 0).unwrap(), 1);
        assert_eq!(choose(5, 5).unwrap(), 1);
        assert_eq!(choose(5, 6).unwrap(), 0);
        assert_eq!(choose(0, 0).unwrap(), 1);
        assert_eq!(
            choose(100, 50).unwrap(),
            100_891_344_545_564_193_334_812_497_256
        );
        assert!(matches!(
            choose(140, 70),
            Err(NltkError::InvalidArgument { .. })
        ));
    }

    #[test]
    fn graph_and_collection_utilities_are_deterministic() {
        let tree = BTreeMap::from([("A", vec!["B", "C"]), ("B", vec!["D"]), ("C", vec!["E"])]);
        let bfs_all = breadth_first("A", |n| tree.get(n).cloned().unwrap_or_default(), None);
        assert_eq!(bfs_all, vec!["A", "B", "C", "D", "E"]);
        let bfs_d1 = breadth_first("A", |n| tree.get(n).cloned().unwrap_or_default(), Some(1));
        assert_eq!(bfs_d1, vec!["A", "B", "C"]);
        let bfs_d0 = breadth_first("A", |n| tree.get(n).cloned().unwrap_or_default(), Some(0));
        assert_eq!(bfs_d0, vec!["A"]);

        let edges = BTreeMap::from([("A", BTreeSet::from(["B"])), ("B", BTreeSet::from(["C"]))]);
        let tc = transitive_closure(&edges, false);
        assert_eq!(tc["A"], BTreeSet::from(["B", "C"]));
        assert_eq!(tc["B"], BTreeSet::from(["C"]));
        assert!(tc["C"].is_empty());

        let tc_ref = transitive_closure(&edges, true);
        assert_eq!(tc_ref["A"], BTreeSet::from(["A", "B", "C"]));
        assert_eq!(tc_ref["C"], BTreeSet::from(["C"]));

        let inv_dict = invert_dict(&BTreeMap::from([("b", vec![1, 2]), ("a", vec![2, 3])]));
        assert_eq!(inv_dict[&1], vec!["b"]);
        assert_eq!(inv_dict[&2], vec!["a", "b"]);
        assert_eq!(inv_dict[&3], vec!["a"]);

        let inv_graph = invert_graph(&edges);
        assert_eq!(inv_graph["B"], BTreeSet::from(["A"]));
        assert_eq!(inv_graph["C"], BTreeSet::from(["B"]));
        assert!(!inv_graph.contains_key("A"));

        assert_eq!(flatten(vec![vec![1, 2], vec![], vec![3]]), vec![1, 2, 3]);
        assert_eq!(unique_list(["b", "a", "b", "c", "a"]), vec!["b", "a", "c"]);
    }
}
