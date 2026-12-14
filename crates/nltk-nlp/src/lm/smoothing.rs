//! N-gram smoothing algorithms (`Smoothing`, `WittenBell`, `AbsoluteDiscounting`, `KneserNey`).

use std::collections::BTreeMap;
use std::sync::RwLock;

use nltk_resf_core::probability::FreqDist;
use nltk_resf_infra::{NltkError, Result};

use super::counter::NgramCounter;
use super::vocabulary::Vocabulary;

/// Default discount parameter (`0.75`) for [`AbsoluteDiscounting`].
pub const DEFAULT_ABSOLUTE_DISCOUNT: f64 = 0.75;

/// Default discount parameter (`0.1`) for [`KneserNey`].
pub const DEFAULT_KNESER_NEY_DISCOUNT: f64 = 0.1;

// DD:DQ-99 — Define thread-safe Smoothing trait matching Chen & Goodman / NLTK alpha_gamma split.
/// Interface for n-gram smoothing estimators consumed by [`super::InterpolatedLanguageModel`].
pub trait Smoothing: Send + Sync {
    /// Compute the base unigram probability estimate for `word`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn unigram_score(&self, word: &str, vocab: &Vocabulary, counts: &NgramCounter) -> Result<f64>;

    /// Return `(alpha, gamma)` interpolation components for `word` given non-empty `context`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn alpha_gamma(
        &self,
        word: &str,
        context: &[String],
        vocab: &Vocabulary,
        counts: &NgramCounter,
    ) -> Result<(f64, f64)>;
}

fn count_positive_types(fd: &FreqDist<String>) -> f64 {
    fd.iter().filter(|(_, count)| *count > 0).count() as f64
}

// DD:DQ-99 — Implement WittenBell smoothing matching upstream nltk.lm.smoothing.WittenBell.
/// Witten-Bell n-gram smoothing estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct WittenBell;

impl WittenBell {
    /// Create a [`WittenBell`] smoothing estimator.
    pub fn new() -> Self {
        Self
    }
}

impl Smoothing for WittenBell {
    fn unigram_score(&self, word: &str, _vocab: &Vocabulary, counts: &NgramCounter) -> Result<f64> {
        Ok(counts.unigrams().freq(&word.to_owned()))
    }

    fn alpha_gamma(
        &self,
        word: &str,
        context: &[String],
        _vocab: &Vocabulary,
        counts: &NgramCounter,
    ) -> Result<(f64, f64)> {
        let Some(ctx_fd) = counts.context_counts(context) else {
            return Ok((0.0, 1.0));
        };
        let n = ctx_fd.n() as f64;
        if n == 0.0 {
            return Ok((0.0, 1.0));
        }
        let n_plus = count_positive_types(ctx_fd);
        let gamma = n_plus / (n_plus + n);
        let mle = ctx_fd.freq(&word.to_owned());
        Ok(((1.0 - gamma) * mle, gamma))
    }
}

// DD:DQ-99 — Implement AbsoluteDiscounting smoothing with default discount 0.75.
/// Absolute discounting n-gram smoothing estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbsoluteDiscounting {
    discount: f64,
}

impl Default for AbsoluteDiscounting {
    fn default() -> Self {
        Self {
            discount: DEFAULT_ABSOLUTE_DISCOUNT,
        }
    }
}

impl AbsoluteDiscounting {
    /// Construct an [`AbsoluteDiscounting`] estimator with explicit `discount` (`>= 0.0`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(discount: f64) -> Result<Self> {
        if !discount.is_finite() || discount < 0.0 {
            return Err(NltkError::invalid_argument(
                "discount",
                "AbsoluteDiscounting discount must be finite and non-negative",
            ));
        }
        Ok(Self { discount })
    }

    /// Return the configured absolute discount parameter.
    pub fn discount(&self) -> f64 {
        self.discount
    }
}

impl Smoothing for AbsoluteDiscounting {
    fn unigram_score(&self, word: &str, _vocab: &Vocabulary, counts: &NgramCounter) -> Result<f64> {
        Ok(counts.unigrams().freq(&word.to_owned()))
    }

    fn alpha_gamma(
        &self,
        word: &str,
        context: &[String],
        _vocab: &Vocabulary,
        counts: &NgramCounter,
    ) -> Result<(f64, f64)> {
        let Some(ctx_fd) = counts.context_counts(context) else {
            return Ok((0.0, 1.0));
        };
        let n = ctx_fd.n() as f64;
        if n == 0.0 {
            return Ok((0.0, 1.0));
        }
        let word_count = ctx_fd.count(&word.to_owned()) as f64;
        let n_plus = count_positive_types(ctx_fd);
        let alpha = (word_count - self.discount).max(0.0) / n;
        let gamma = (self.discount * n_plus) / n;
        Ok((alpha, gamma))
    }
}

#[derive(Debug, Clone, Default)]
struct ContinuationIndex {
    word_counts: BTreeMap<(Vec<String>, String), u64>,
    totals: BTreeMap<Vec<String>, u64>,
}

#[derive(Debug, Clone, Default)]
struct KneserNeyCache {
    version: u64,
    by_order: BTreeMap<usize, ContinuationIndex>,
}

// DD:DQ-99 — Implement KneserNey smoothing with version-keyed continuation count caching.
/// Kneser-Ney smoothing estimator with thread-safe versioned continuation caching.
#[derive(Debug)]
pub struct KneserNey {
    order: usize,
    discount: f64,
    cache: RwLock<KneserNeyCache>,
}

impl Clone for KneserNey {
    fn clone(&self) -> Self {
        Self {
            order: self.order,
            discount: self.discount,
            cache: RwLock::new(KneserNeyCache::default()),
        }
    }
}

impl KneserNey {
    /// Create a [`KneserNey`] estimator for `order >= 1` and `discount` in `[0.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(order: usize, discount: f64) -> Result<Self> {
        if order == 0 {
            return Err(NltkError::invalid_argument(
                "order",
                "KneserNey order must be at least 1",
            ));
        }
        if !discount.is_finite() || !(0.0..=1.0).contains(&discount) {
            return Err(NltkError::invalid_argument(
                "discount",
                "Discount must be between 0 and 1 for probabilities to sum to unity.",
            ));
        }
        Ok(Self {
            order,
            discount,
            cache: RwLock::new(KneserNeyCache::default()),
        })
    }

    /// Return the configured discount parameter.
    pub fn discount(&self) -> f64 {
        self.discount
    }

    /// Return the highest n-gram order configured for this estimator.
    pub fn order(&self) -> usize {
        self.order
    }

    fn continuation_counts(
        &self,
        word: &str,
        context: &[String],
        counts: &NgramCounter,
    ) -> Result<(u64, u64)> {
        let target_order = context.len() + 2;
        let current_version = counts.version();

        if let Ok(guard) = self.cache.read()
            && guard.version == current_version
            && let Some(index) = guard.by_order.get(&target_order)
        {
            let ctx_vec = context.to_vec();
            let wc = index
                .word_counts
                .get(&(ctx_vec.clone(), word.to_owned()))
                .copied()
                .unwrap_or(0);
            let tot = index.totals.get(&ctx_vec).copied().unwrap_or(0);
            return Ok((wc, tot));
        }

        let built = build_continuation_index(target_order, counts);
        let ctx_vec = context.to_vec();
        let wc = built
            .word_counts
            .get(&(ctx_vec.clone(), word.to_owned()))
            .copied()
            .unwrap_or(0);
        let tot = built.totals.get(&ctx_vec).copied().unwrap_or(0);

        if let Ok(mut guard) = self.cache.write() {
            if guard.version != current_version {
                guard.by_order.clear();
                guard.version = current_version;
            }
            guard.by_order.insert(target_order, built);
        }

        Ok((wc, tot))
    }
}

fn build_continuation_index(order: usize, counts: &NgramCounter) -> ContinuationIndex {
    let mut index = ContinuationIndex::default();
    let Some(cfd) = counts.order(order) else {
        return index;
    };
    for prefix_ngram in cfd.conditions() {
        if let Some(fd) = cfd.get(prefix_ngram) {
            let suffix_ctx = if prefix_ngram.len() > 1 {
                prefix_ngram[1..].to_vec()
            } else {
                Vec::new()
            };
            for (word, count) in fd.iter() {
                if count > 0 {
                    let entry = index
                        .word_counts
                        .entry((suffix_ctx.clone(), word.clone()))
                        .or_insert(0);
                    *entry += 1;
                    let tot = index.totals.entry(suffix_ctx.clone()).or_insert(0);
                    *tot += 1;
                }
            }
        }
    }
    index
}

impl Smoothing for KneserNey {
    fn unigram_score(&self, word: &str, _vocab: &Vocabulary, counts: &NgramCounter) -> Result<f64> {
        let (wc, total) = self.continuation_counts(word, &[], counts)?;
        if total == 0 {
            return Ok(0.0);
        }
        Ok(wc as f64 / total as f64)
    }

    fn alpha_gamma(
        &self,
        word: &str,
        context: &[String],
        _vocab: &Vocabulary,
        counts: &NgramCounter,
    ) -> Result<(f64, f64)> {
        let Some(prefix_fd) = counts.context_counts(context) else {
            return Ok((0.0, 1.0));
        };
        let (word_cont, total_cont) = if context.len() + 1 == self.order {
            (
                prefix_fd.count(&word.to_owned()) as f64,
                prefix_fd.n() as f64,
            )
        } else {
            let (wc, tot) = self.continuation_counts(word, context, counts)?;
            (wc as f64, tot as f64)
        };
        if total_cont == 0.0 {
            return Ok((0.0, 0.0));
        }
        let n_plus = count_positive_types(prefix_fd);
        let alpha = (word_cont - self.discount).max(0.0) / total_cont;
        let gamma = (self.discount * n_plus) / total_cont;
        Ok((alpha, gamma))
    }
}
