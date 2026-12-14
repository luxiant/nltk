//! Deterministic multi-order [`NgramCounter`] reusing `nltk_resf_core::probability` distributions
//! with CWE-770 distinct-ngram capping.

use std::collections::BTreeMap;
use std::fmt;

use nltk_resf_core::probability::{ConditionalFreqDist, FreqDist};
use nltk_resf_infra::{NltkError, Result};

use crate::limits::DEFAULT_MAX_DISTINCT_NGRAMS;

// DD:F-1 — Reuse layer-1 FreqDist and ConditionalFreqDist in NgramCounter without duplication.
// DD:DQ-98 — Implement deterministic multi-order NgramCounter with CWE-770 distinct-ngram guard.
/// Multi-order n-gram counter storing 1-grams in [`FreqDist`] and higher orders in
/// [`ConditionalFreqDist`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramCounter {
    unigrams: FreqDist<String>,
    higher_orders: BTreeMap<usize, ConditionalFreqDist<Vec<String>, String>>,
    distinct_count: usize,
    max_distinct_ngrams: usize,
    version: u64,
}

impl Default for NgramCounter {
    fn default() -> Self {
        Self::new()
    }
}

impl NgramCounter {
    /// Create an empty [`NgramCounter`] with [`DEFAULT_MAX_DISTINCT_NGRAMS`] (`10_000_000`).
    pub fn new() -> Self {
        Self {
            unigrams: FreqDist::new(),
            higher_orders: BTreeMap::new(),
            distinct_count: 0,
            max_distinct_ngrams: DEFAULT_MAX_DISTINCT_NGRAMS,
            version: 0,
        }
    }

    /// Create an empty [`NgramCounter`] enforcing a custom `max_distinct_ngrams` cap.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn with_max_distinct_ngrams(max_distinct_ngrams: usize) -> Result<Self> {
        if max_distinct_ngrams == 0 {
            return Err(NltkError::invalid_argument(
                "max_distinct_ngrams",
                "max_distinct_ngrams must be greater than zero",
            ));
        }
        Ok(Self {
            unigrams: FreqDist::new(),
            higher_orders: BTreeMap::new(),
            distinct_count: 0,
            max_distinct_ngrams,
            version: 0,
        })
    }

    /// Build an [`NgramCounter`] populated from sentences of n-gram tuples.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_sentences(ngram_sentences: &[Vec<Vec<String>>]) -> Result<Self> {
        let mut counter = Self::new();
        counter.update(ngram_sentences)?;
        Ok(counter)
    }

    /// Update n-gram counts from a slice of sentences, each containing n-gram token sequences.
    ///
    /// Enforces `max_distinct_ngrams` before inserting any new distinct n-gram so rejected inputs
    /// never inflate stored entries or exhaust memory (CWE-770).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn update(&mut self, ngram_sentences: &[Vec<Vec<String>>]) -> Result<()> {
        for sent in ngram_sentences {
            for ngram in sent {
                let order = ngram.len();
                if order == 0 {
                    return Err(NltkError::invalid_argument(
                        "ngram_sentences",
                        "n-gram tuple must contain at least one token",
                    ));
                }
                if order == 1 {
                    let word = &ngram[0];
                    if self.unigrams.count(word) == 0 {
                        self.note_new_ngram()?;
                    }
                    self.unigrams.increment(word.clone())?;
                    self.version = self.version.wrapping_add(1);
                } else {
                    let context = &ngram[..order - 1];
                    let word = &ngram[order - 1];
                    let is_new = match self.higher_orders.get(&order) {
                        Some(cfd) => match cfd.get(&context.to_vec()) {
                            Some(fd) => fd.count(word) == 0,
                            None => true,
                        },
                        None => true,
                    };
                    if is_new {
                        self.note_new_ngram()?;
                    }
                    self.higher_orders
                        .entry(order)
                        .or_default()
                        .increment(context.to_vec(), word.clone())?;
                    self.version = self.version.wrapping_add(1);
                }
            }
        }
        Ok(())
    }

    fn note_new_ngram(&mut self) -> Result<()> {
        if self.distinct_count >= self.max_distinct_ngrams {
            return Err(NltkError::invalid_argument(
                "ngram_sentences",
                format!(
                    "NgramCounter exceeded limit of {} distinct n-grams",
                    self.max_distinct_ngrams
                ),
            ));
        }
        self.distinct_count += 1;
        Ok(())
    }

    /// Borrow the unigram [`FreqDist`].
    pub fn unigrams(&self) -> &FreqDist<String> {
        &self.unigrams
    }

    /// Return the observed unigram count for `word`.
    pub fn unigram_count(&self, word: &str) -> u64 {
        self.unigrams.count(&word.to_owned())
    }

    /// Borrow the [`ConditionalFreqDist`] for n-grams of `order >= 2`, if populated.
    pub fn order(&self, order: usize) -> Option<&ConditionalFreqDist<Vec<String>, String>> {
        self.higher_orders.get(&order)
    }

    /// Retrieve the continuation [`FreqDist`] for `context` (or `unigrams` when `context` is empty).
    pub fn context_counts(&self, context: &[String]) -> Option<&FreqDist<String>> {
        if context.is_empty() {
            Some(&self.unigrams)
        } else {
            let order = context.len() + 1;
            self.higher_orders
                .get(&order)
                .and_then(|cfd| cfd.get(&context.to_vec()))
        }
    }

    /// Return the grand total number of n-gram occurrences stored across all orders.
    pub fn n(&self) -> u64 {
        let mut total = self.unigrams.n();
        for cfd in self.higher_orders.values() {
            for cond in cfd.conditions() {
                if let Some(fd) = cfd.get(cond) {
                    total = total.saturating_add(fd.n());
                }
            }
        }
        total
    }

    /// NLTK-compatible uppercase alias for [`Self::n`].
    // Preserve NLTK `NgramCounter.N()` surface compatibility (F-1).
    #[allow(non_snake_case)]
    pub fn N(&self) -> u64 {
        self.n()
    }

    /// Return the number of distinct n-gram types stored across all orders.
    pub fn distinct_count(&self) -> usize {
        self.distinct_count
    }

    /// Return the maximum allowed distinct n-grams for this counter.
    pub fn max_distinct_ngrams(&self) -> usize {
        self.max_distinct_ngrams
    }

    /// Return the number of tracked n-gram orders (always at least `1` for unigrams).
    pub fn orders_len(&self) -> usize {
        1 + self.higher_orders.len()
    }

    /// Monotonic counter incremented on every mutation, used to invalidate smoothing caches.
    pub(crate) fn version(&self) -> u64 {
        self.version
    }
}

impl fmt::Display for NgramCounter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<NgramCounter with {} ngram orders and {} ngrams>",
            self.orders_len(),
            self.n()
        )
    }
}
