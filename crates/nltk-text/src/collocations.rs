//! Deterministic bigram, trigram, and quadgram collocation finders combining
//! `nltk_resf_core::probability::FreqDist` with `nltk_resf_text::metrics::association`.
//!
//! Mirrors Python `nltk.collocations` ([`BigramCollocationFinder`],
//! [`TrigramCollocationFinder`], [`QuadgramCollocationFinder`]) with bounded window sizes
//! ([`MAX_COLLOCATION_WINDOW_SIZE`]) and deterministic `(score desc, ngram asc)` ranking.
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_text::collocations::BigramCollocationFinder;
//! use nltk_resf_text::metrics::association::BigramMeasure;
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let words = ["new", "york", "is", "in", "new", "york", "city"];
//! let finder = BigramCollocationFinder::from_words(&words)?;
//! let top = finder.nbest(BigramMeasure::Pmi, 1)?;
//! assert_eq!(top.len(), 1);
//! # Ok(())
//! # }
//! ```

use std::cmp::Ordering;

use nltk_resf_core::probability::FreqDist;
use nltk_resf_infra::{NltkError, Result};

use crate::metrics::association::{
    BigramAssocMeasures, BigramMeasure, QuadgramAssocMeasures, QuadgramMeasure,
    TrigramAssocMeasures, TrigramMeasure,
};

/// Maximum window size accepted by collocation finders to bound combinatorial blow-up.
// DD:DQ-60 — Named upper bound for collocation window sizes.
// DD:DQ-67 — Bound window_size across Bigram/Trigram/Quadgram collocation finders.
pub const MAX_COLLOCATION_WINDOW_SIZE: usize = 1024;

fn validate_window_size(window_size: usize, min_ws: usize) -> Result<()> {
    if window_size < min_ws || window_size > MAX_COLLOCATION_WINDOW_SIZE {
        return Err(NltkError::invalid_argument(
            "window_size",
            format!(
                "window_size must be within {min_ws}..={MAX_COLLOCATION_WINDOW_SIZE}, got {window_size}"
            ),
        ));
    }
    Ok(())
}

fn validate_score(score: f64) -> Result<f64> {
    if !score.is_finite() {
        return Err(NltkError::domain(
            "collocations",
            format!("collocation scoring function returned a non-finite score ({score})"),
        ));
    }
    Ok(score)
}

fn sort_scored_deterministic<G: Ord>(scored: &mut [(G, f64)]) {
    // DD:F-3 — Deterministic descending score sort with ascending N-gram tuple tie-breaker.
    // DD:DQ-67 — Guarantee identical collocation rankings across runs via Ord tie-breaking.
    scored.sort_by(|(ga, sa), (gb, sb)| sb.total_cmp(sa).then_with(|| ga.cmp(gb)));
}

fn filter_freqdist<K: Ord + Clone, F>(fd: &FreqDist<K>, mut drop_predicate: F) -> FreqDist<K>
where
    F: FnMut(&K, u64) -> bool,
{
    let mut kept = fd.clone();
    let to_drop: Vec<K> = fd
        .iter()
        .filter_map(|(k, freq)| {
            if drop_predicate(k, freq) {
                Some(k.clone())
            } else {
                None
            }
        })
        .collect();
    for k in &to_drop {
        kept.remove(k);
    }
    kept
}

/// Bigram collocation finder supporting contiguous and windowed bigrams (Church & Hanks, 1990).
// DD:DQ-67 — Implement BigramCollocationFinder over FreqDist and BigramAssocMeasures.
#[derive(Debug, Clone)]
pub struct BigramCollocationFinder<T: Ord + Clone> {
    word_fd: FreqDist<T>,
    ngram_fd: FreqDist<(T, T)>,
    total_words: u64,
    window_size: usize,
}

impl<T: Ord + Clone> BigramCollocationFinder<T> {
    /// Construct from precomputed word and bigram frequency distributions with `window_size`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn new(
        word_fd: FreqDist<T>,
        bigram_fd: FreqDist<(T, T)>,
        window_size: usize,
    ) -> Result<Self> {
        validate_window_size(window_size, 2)?;
        let total_words = word_fd.n();
        Ok(Self {
            word_fd,
            ngram_fd: bigram_fd,
            total_words,
            window_size,
        })
    }

    /// Construct from a slice of words using the default contiguous `window_size = 2`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn from_words(words: &[T]) -> Result<Self> {
        Self::from_words_with_window(words, 2)
    }

    /// Construct from a slice of words with a custom `window_size >= 2`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_words_with_window(words: &[T], window_size: usize) -> Result<Self> {
        validate_window_size(window_size, 2)?;
        let mut word_fd = FreqDist::new();
        let mut bigram_fd = FreqDist::new();
        for i in 0..words.len() {
            let w1 = &words[i];
            word_fd.increment(w1.clone())?;
            let end = (i + window_size).min(words.len());
            for w2 in &words[(i + 1)..end] {
                bigram_fd.increment((w1.clone(), w2.clone()))?;
            }
        }
        Self::new(word_fd, bigram_fd, window_size)
    }

    /// Construct from multiple documents without crossing document boundaries (`window_size = 2`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn from_documents<D: AsRef<[T]>>(documents: &[D]) -> Result<Self> {
        Self::from_documents_with_window(documents, 2)
    }

    /// Construct from multiple documents with a custom `window_size >= 2` without crossing boundaries.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_documents_with_window<D: AsRef<[T]>>(
        documents: &[D],
        window_size: usize,
    ) -> Result<Self> {
        validate_window_size(window_size, 2)?;
        let mut word_fd = FreqDist::new();
        let mut bigram_fd = FreqDist::new();
        for doc in documents {
            let words = doc.as_ref();
            for i in 0..words.len() {
                let w1 = &words[i];
                word_fd.increment(w1.clone())?;
                let end = (i + window_size).min(words.len());
                for w2 in &words[(i + 1)..end] {
                    bigram_fd.increment((w1.clone(), w2.clone()))?;
                }
            }
        }
        Self::new(word_fd, bigram_fd, window_size)
    }

    /// Return the underlying unigram frequency distribution.
    #[must_use]
    pub fn word_fd(&self) -> &FreqDist<T> {
        &self.word_fd
    }

    /// Return the candidate bigram frequency distribution.
    #[must_use]
    pub fn ngram_fd(&self) -> &FreqDist<(T, T)> {
        &self.ngram_fd
    }

    /// Return the total word count `N` captured at construction.
    #[must_use]
    pub fn total_words(&self) -> u64 {
        self.total_words
    }

    /// Return the configured window size.
    #[must_use]
    pub fn window_size(&self) -> usize {
        self.window_size
    }

    /// Remove candidate bigrams with frequency `< min_freq`.
    pub fn apply_freq_filter(&mut self, min_freq: u64) {
        self.ngram_fd = filter_freqdist(&self.ngram_fd, |_, freq| freq < min_freq);
    }

    /// Remove candidate bigrams `(w1, w2)` for which `predicate(w1, w2)` returns `true`.
    pub fn apply_ngram_filter<F>(&mut self, mut predicate: F)
    where
        F: FnMut(&T, &T) -> bool,
    {
        self.ngram_fd = filter_freqdist(&self.ngram_fd, |(w1, w2), _| predicate(w1, w2));
    }

    /// Remove candidate bigrams containing any word for which `predicate(w)` returns `true`.
    pub fn apply_word_filter<F>(&mut self, mut predicate: F)
    where
        F: FnMut(&T) -> bool,
    {
        self.ngram_fd =
            filter_freqdist(&self.ngram_fd, |(w1, w2), _| predicate(w1) || predicate(w2));
    }

    /// Score a single bigram `(w1, w2)` with a built-in [`BigramMeasure`], returning `Ok(None)`
    /// if the bigram is absent from `ngram_fd`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn score_ngram(&self, measure: BigramMeasure, w1: &T, w2: &T) -> Result<Option<f64>> {
        self.score_ngram_with(w1, w2, |n_ii, marginals, n_xx| {
            BigramAssocMeasures::score(measure, n_ii, marginals, n_xx)
        })
    }

    /// Score a single bigram `(w1, w2)` with a custom scoring closure.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn score_ngram_with<F>(&self, w1: &T, w2: &T, mut score_fn: F) -> Result<Option<f64>>
    where
        F: FnMut(f64, (f64, f64), f64) -> Result<f64>,
    {
        let key = (w1.clone(), w2.clone());
        let raw_count = self.ngram_fd.count(&key);
        if raw_count == 0 {
            return Ok(None);
        }
        let n_ii = raw_count as f64 / (self.window_size as f64 - 1.0);
        let n_ix = self.word_fd.count(w1) as f64;
        let n_xi = self.word_fd.count(w2) as f64;
        let n_all = self.total_words as f64;
        let score = validate_score(score_fn(n_ii, (n_ix, n_xi), n_all)?)?;
        Ok(Some(score))
    }

    /// Score all candidate bigrams using a built-in [`BigramMeasure`] in deterministic order.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn score_ngrams(&self, measure: BigramMeasure) -> Result<Vec<((T, T), f64)>> {
        self.score_ngrams_with(|n_ii, marginals, n_xx| {
            BigramAssocMeasures::score(measure, n_ii, marginals, n_xx)
        })
    }

    /// Score all candidate bigrams using a custom closure in deterministic order.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn score_ngrams_with<F>(&self, mut score_fn: F) -> Result<Vec<((T, T), f64)>>
    where
        F: FnMut(f64, (f64, f64), f64) -> Result<f64>,
    {
        let mut scored = Vec::with_capacity(self.ngram_fd.b());
        for ((w1, w2), _) in self.ngram_fd.iter() {
            if let Some(score) = self.score_ngram_with(w1, w2, &mut score_fn)? {
                scored.push(((w1.clone(), w2.clone()), score));
            }
        }
        sort_scored_deterministic(&mut scored);
        Ok(scored)
    }

    /// Return the top `n` bigrams under a built-in [`BigramMeasure`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn nbest(&self, measure: BigramMeasure, n: usize) -> Result<Vec<(T, T)>> {
        let mut scored = self.score_ngrams(measure)?;
        scored.truncate(n);
        Ok(scored.into_iter().map(|(ng, _)| ng).collect())
    }

    /// Return the top `n` bigrams under a custom scoring closure.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn nbest_with<F>(&self, n: usize, score_fn: F) -> Result<Vec<(T, T)>>
    where
        F: FnMut(f64, (f64, f64), f64) -> Result<f64>,
    {
        let mut scored = self.score_ngrams_with(score_fn)?;
        scored.truncate(n);
        Ok(scored.into_iter().map(|(ng, _)| ng).collect())
    }

    /// Return bigrams whose score strictly exceeds `min_score`, ordered by decreasing score.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn above_score(&self, measure: BigramMeasure, min_score: f64) -> Result<Vec<(T, T)>> {
        self.above_score_with(min_score, |n_ii, marginals, n_xx| {
            BigramAssocMeasures::score(measure, n_ii, marginals, n_xx)
        })
    }

    /// Return bigrams whose custom closure score strictly exceeds `min_score`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn above_score_with<F>(&self, min_score: f64, score_fn: F) -> Result<Vec<(T, T)>>
    where
        F: FnMut(f64, (f64, f64), f64) -> Result<f64>,
    {
        if !min_score.is_finite() {
            return Err(NltkError::invalid_argument(
                "min_score",
                "above_score requires a finite min_score",
            ));
        }
        let scored = self.score_ngrams_with(score_fn)?;
        Ok(scored
            .into_iter()
            .take_while(|(_, s)| s.total_cmp(&min_score) == Ordering::Greater)
            .map(|(ng, _)| ng)
            .collect())
    }
}

/// Trigram collocation finder mirroring `nltk.collocations.TrigramCollocationFinder`.
// DD:DQ-67 — Implement TrigramCollocationFinder with bigram_finder() and deterministic ranking.
#[derive(Debug, Clone)]
pub struct TrigramCollocationFinder<T: Ord + Clone> {
    word_fd: FreqDist<T>,
    bigram_fd: FreqDist<(T, T)>,
    wildcard_fd: FreqDist<(T, T)>,
    ngram_fd: FreqDist<(T, T, T)>,
    total_words: u64,
}

impl<T: Ord + Clone> TrigramCollocationFinder<T> {
    /// Construct from precomputed unigram, bigram, wildcard `(w1, w3)`, and trigram distributions.
    #[must_use]
    pub fn new(
        word_fd: FreqDist<T>,
        bigram_fd: FreqDist<(T, T)>,
        wildcard_fd: FreqDist<(T, T)>,
        trigram_fd: FreqDist<(T, T, T)>,
    ) -> Self {
        let total_words = word_fd.n();
        Self {
            word_fd,
            bigram_fd,
            wildcard_fd,
            ngram_fd: trigram_fd,
            total_words,
        }
    }

    fn accumulate_doc(
        words: &[T],
        window_size: usize,
        wfd: &mut FreqDist<T>,
        bfd: &mut FreqDist<(T, T)>,
        wildfd: &mut FreqDist<(T, T)>,
        tfd: &mut FreqDist<(T, T, T)>,
    ) -> Result<()> {
        let n = words.len();
        for i in 0..n {
            let w1 = &words[i];
            // Enumerate all pairs (a, b) with 1 <= a < b < window_size, treating indices >= n as None.
            for a in 1..window_size {
                for b in (a + 1)..window_size {
                    wfd.increment(w1.clone())?;
                    let idx2 = i + a;
                    if idx2 >= n {
                        continue;
                    }
                    let w2 = &words[idx2];
                    bfd.increment((w1.clone(), w2.clone()))?;
                    let idx3 = i + b;
                    if idx3 >= n {
                        continue;
                    }
                    let w3 = &words[idx3];
                    wildfd.increment((w1.clone(), w3.clone()))?;
                    tfd.increment((w1.clone(), w2.clone(), w3.clone()))?;
                }
            }
        }
        Ok(())
    }

    /// Construct from a slice of words using default `window_size = 3`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn from_words(words: &[T]) -> Result<Self> {
        Self::from_words_with_window(words, 3)
    }

    /// Construct from a slice of words with a custom `window_size >= 3`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_words_with_window(words: &[T], window_size: usize) -> Result<Self> {
        validate_window_size(window_size, 3)?;
        let mut wfd = FreqDist::new();
        let mut bfd = FreqDist::new();
        let mut wildfd = FreqDist::new();
        let mut tfd = FreqDist::new();
        Self::accumulate_doc(
            words,
            window_size,
            &mut wfd,
            &mut bfd,
            &mut wildfd,
            &mut tfd,
        )?;
        Ok(Self::new(wfd, bfd, wildfd, tfd))
    }

    /// Construct from multiple documents without crossing document boundaries (`window_size = 3`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn from_documents<D: AsRef<[T]>>(documents: &[D]) -> Result<Self> {
        Self::from_documents_with_window(documents, 3)
    }

    /// Construct from multiple documents with a custom `window_size >= 3`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_documents_with_window<D: AsRef<[T]>>(
        documents: &[D],
        window_size: usize,
    ) -> Result<Self> {
        validate_window_size(window_size, 3)?;
        let mut wfd = FreqDist::new();
        let mut bfd = FreqDist::new();
        let mut wildfd = FreqDist::new();
        let mut tfd = FreqDist::new();
        for doc in documents {
            Self::accumulate_doc(
                doc.as_ref(),
                window_size,
                &mut wfd,
                &mut bfd,
                &mut wildfd,
                &mut tfd,
            )?;
        }
        Ok(Self::new(wfd, bfd, wildfd, tfd))
    }

    /// Build a [`BigramCollocationFinder`] from this finder's unigram and bigram counts.
    #[must_use]
    pub fn bigram_finder(&self) -> BigramCollocationFinder<T> {
        BigramCollocationFinder {
            word_fd: self.word_fd.clone(),
            ngram_fd: self.bigram_fd.clone(),
            total_words: self.total_words,
            window_size: 2,
        }
    }

    /// Return the unigram frequency distribution.
    #[must_use]
    pub fn word_fd(&self) -> &FreqDist<T> {
        &self.word_fd
    }

    /// Return the adjacent bigram frequency distribution.
    #[must_use]
    pub fn bigram_fd(&self) -> &FreqDist<(T, T)> {
        &self.bigram_fd
    }

    /// Return the skip-1 wildcard `(w1, w3)` frequency distribution.
    #[must_use]
    pub fn wildcard_fd(&self) -> &FreqDist<(T, T)> {
        &self.wildcard_fd
    }

    /// Return the candidate trigram frequency distribution.
    #[must_use]
    pub fn ngram_fd(&self) -> &FreqDist<(T, T, T)> {
        &self.ngram_fd
    }

    /// Return the total word count `N`.
    #[must_use]
    pub fn total_words(&self) -> u64 {
        self.total_words
    }

    /// Remove candidate trigrams with frequency `< min_freq`.
    pub fn apply_freq_filter(&mut self, min_freq: u64) {
        self.ngram_fd = filter_freqdist(&self.ngram_fd, |_, freq| freq < min_freq);
    }

    /// Remove candidate trigrams `(w1, w2, w3)` for which `predicate` returns `true`.
    pub fn apply_ngram_filter<F>(&mut self, mut predicate: F)
    where
        F: FnMut(&T, &T, &T) -> bool,
    {
        self.ngram_fd = filter_freqdist(&self.ngram_fd, |(w1, w2, w3), _| predicate(w1, w2, w3));
    }

    /// Remove candidate trigrams containing any word for which `predicate` returns `true`.
    pub fn apply_word_filter<F>(&mut self, mut predicate: F)
    where
        F: FnMut(&T) -> bool,
    {
        self.ngram_fd = filter_freqdist(&self.ngram_fd, |(w1, w2, w3), _| {
            predicate(w1) || predicate(w2) || predicate(w3)
        });
    }

    /// Score a single trigram using a built-in [`TrigramMeasure`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn score_ngram(
        &self,
        measure: TrigramMeasure,
        w1: &T,
        w2: &T,
        w3: &T,
    ) -> Result<Option<f64>> {
        self.score_ngram_with(w1, w2, w3, |n_iii, pairs, unis, n_all| {
            TrigramAssocMeasures::score(measure, n_iii, pairs, unis, n_all)
        })
    }

    /// Score a single trigram using a custom scoring closure.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn score_ngram_with<F>(
        &self,
        w1: &T,
        w2: &T,
        w3: &T,
        mut score_fn: F,
    ) -> Result<Option<f64>>
    where
        F: FnMut(f64, (f64, f64, f64), (f64, f64, f64), f64) -> Result<f64>,
    {
        let key = (w1.clone(), w2.clone(), w3.clone());
        let raw = self.ngram_fd.count(&key);
        if raw == 0 {
            return Ok(None);
        }
        let n_iii = raw as f64;
        let n_iix = self.bigram_fd.count(&(w1.clone(), w2.clone())) as f64;
        let n_ixi = self.wildcard_fd.count(&(w1.clone(), w3.clone())) as f64;
        let n_xii = self.bigram_fd.count(&(w2.clone(), w3.clone())) as f64;
        let n_ixx = self.word_fd.count(w1) as f64;
        let n_xix = self.word_fd.count(w2) as f64;
        let n_xxi = self.word_fd.count(w3) as f64;
        let n_all = self.total_words as f64;
        let score = validate_score(score_fn(
            n_iii,
            (n_iix, n_ixi, n_xii),
            (n_ixx, n_xix, n_xxi),
            n_all,
        )?)?;
        Ok(Some(score))
    }

    /// Score all candidate trigrams under a built-in [`TrigramMeasure`] in deterministic order.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    #[allow(clippy::type_complexity)]
    pub fn score_ngrams(&self, measure: TrigramMeasure) -> Result<Vec<((T, T, T), f64)>> {
        self.score_ngrams_with(|n_iii, pairs, unis, n_all| {
            TrigramAssocMeasures::score(measure, n_iii, pairs, unis, n_all)
        })
    }

    /// Score all candidate trigrams under a custom closure in deterministic order.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    #[allow(clippy::type_complexity)]
    pub fn score_ngrams_with<F>(&self, mut score_fn: F) -> Result<Vec<((T, T, T), f64)>>
    where
        F: FnMut(f64, (f64, f64, f64), (f64, f64, f64), f64) -> Result<f64>,
    {
        let mut scored = Vec::with_capacity(self.ngram_fd.b());
        for ((w1, w2, w3), _) in self.ngram_fd.iter() {
            if let Some(score) = self.score_ngram_with(w1, w2, w3, &mut score_fn)? {
                scored.push(((w1.clone(), w2.clone(), w3.clone()), score));
            }
        }
        sort_scored_deterministic(&mut scored);
        Ok(scored)
    }

    /// Return the top `n` trigrams under a built-in [`TrigramMeasure`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn nbest(&self, measure: TrigramMeasure, n: usize) -> Result<Vec<(T, T, T)>> {
        let mut scored = self.score_ngrams(measure)?;
        scored.truncate(n);
        Ok(scored.into_iter().map(|(ng, _)| ng).collect())
    }

    /// Return the top `n` trigrams under a custom scoring closure.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn nbest_with<F>(&self, n: usize, score_fn: F) -> Result<Vec<(T, T, T)>>
    where
        F: FnMut(f64, (f64, f64, f64), (f64, f64, f64), f64) -> Result<f64>,
    {
        let mut scored = self.score_ngrams_with(score_fn)?;
        scored.truncate(n);
        Ok(scored.into_iter().map(|(ng, _)| ng).collect())
    }

    /// Return trigrams whose score strictly exceeds `min_score`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn above_score(&self, measure: TrigramMeasure, min_score: f64) -> Result<Vec<(T, T, T)>> {
        self.above_score_with(min_score, |n_iii, pairs, unis, n_all| {
            TrigramAssocMeasures::score(measure, n_iii, pairs, unis, n_all)
        })
    }

    /// Return trigrams whose custom closure score strictly exceeds `min_score`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn above_score_with<F>(&self, min_score: f64, score_fn: F) -> Result<Vec<(T, T, T)>>
    where
        F: FnMut(f64, (f64, f64, f64), (f64, f64, f64), f64) -> Result<f64>,
    {
        if !min_score.is_finite() {
            return Err(NltkError::invalid_argument(
                "min_score",
                "above_score requires a finite min_score",
            ));
        }
        let scored = self.score_ngrams_with(score_fn)?;
        Ok(scored
            .into_iter()
            .take_while(|(_, s)| s.total_cmp(&min_score) == Ordering::Greater)
            .map(|(ng, _)| ng)
            .collect())
    }
}

/// Quadgram collocation finder mirroring `nltk.collocations.QuadgramCollocationFinder`.
// DD:DQ-67 — Implement QuadgramCollocationFinder with deterministic ranking.
#[derive(Debug, Clone)]
pub struct QuadgramCollocationFinder<T: Ord + Clone> {
    word_fd: FreqDist<T>,
    ngram_fd: FreqDist<(T, T, T, T)>,
    ii: FreqDist<(T, T)>,
    iii: FreqDist<(T, T, T)>,
    ixi: FreqDist<(T, T)>,
    ixxi: FreqDist<(T, T)>,
    iixi: FreqDist<(T, T, T)>,
    ixii: FreqDist<(T, T, T)>,
    total_words: u64,
}

impl<T: Ord + Clone> QuadgramCollocationFinder<T> {
    /// Construct from precomputed quadgram marginal frequency distributions.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        word_fd: FreqDist<T>,
        quadgram_fd: FreqDist<(T, T, T, T)>,
        ii: FreqDist<(T, T)>,
        iii: FreqDist<(T, T, T)>,
        ixi: FreqDist<(T, T)>,
        ixxi: FreqDist<(T, T)>,
        iixi: FreqDist<(T, T, T)>,
        ixii: FreqDist<(T, T, T)>,
    ) -> Self {
        let total_words = word_fd.n();
        Self {
            word_fd,
            ngram_fd: quadgram_fd,
            ii,
            iii,
            ixi,
            ixxi,
            iixi,
            ixii,
            total_words,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_doc(
        words: &[T],
        window_size: usize,
        ixxx: &mut FreqDist<T>,
        iiii: &mut FreqDist<(T, T, T, T)>,
        ii: &mut FreqDist<(T, T)>,
        iii: &mut FreqDist<(T, T, T)>,
        ixi: &mut FreqDist<(T, T)>,
        ixxi: &mut FreqDist<(T, T)>,
        iixi: &mut FreqDist<(T, T, T)>,
        ixii: &mut FreqDist<(T, T, T)>,
    ) -> Result<()> {
        let n = words.len();
        for i in 0..n {
            let w1 = &words[i];
            for a in 1..window_size {
                for b in (a + 1)..window_size {
                    for c in (b + 1)..window_size {
                        ixxx.increment(w1.clone())?;
                        let idx2 = i + a;
                        if idx2 >= n {
                            continue;
                        }
                        let w2 = &words[idx2];
                        ii.increment((w1.clone(), w2.clone()))?;
                        let idx3 = i + b;
                        if idx3 >= n {
                            continue;
                        }
                        let w3 = &words[idx3];
                        iii.increment((w1.clone(), w2.clone(), w3.clone()))?;
                        ixi.increment((w1.clone(), w3.clone()))?;
                        let idx4 = i + c;
                        if idx4 >= n {
                            continue;
                        }
                        let w4 = &words[idx4];
                        iiii.increment((w1.clone(), w2.clone(), w3.clone(), w4.clone()))?;
                        ixxi.increment((w1.clone(), w4.clone()))?;
                        ixii.increment((w1.clone(), w3.clone(), w4.clone()))?;
                        iixi.increment((w1.clone(), w2.clone(), w4.clone()))?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Construct from a slice of words using default `window_size = 4`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn from_words(words: &[T]) -> Result<Self> {
        Self::from_words_with_window(words, 4)
    }

    /// Construct from a slice of words with a custom `window_size >= 4`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_words_with_window(words: &[T], window_size: usize) -> Result<Self> {
        validate_window_size(window_size, 4)?;
        let mut ixxx = FreqDist::new();
        let mut iiii = FreqDist::new();
        let mut ii = FreqDist::new();
        let mut iii = FreqDist::new();
        let mut ixi = FreqDist::new();
        let mut ixxi = FreqDist::new();
        let mut iixi = FreqDist::new();
        let mut ixii = FreqDist::new();
        Self::accumulate_doc(
            words,
            window_size,
            &mut ixxx,
            &mut iiii,
            &mut ii,
            &mut iii,
            &mut ixi,
            &mut ixxi,
            &mut iixi,
            &mut ixii,
        )?;
        Ok(Self::new(ixxx, iiii, ii, iii, ixi, ixxi, iixi, ixii))
    }

    /// Construct from multiple documents without crossing document boundaries (`window_size = 4`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn from_documents<D: AsRef<[T]>>(documents: &[D]) -> Result<Self> {
        Self::from_documents_with_window(documents, 4)
    }

    /// Construct from multiple documents with a custom `window_size >= 4`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_documents_with_window<D: AsRef<[T]>>(
        documents: &[D],
        window_size: usize,
    ) -> Result<Self> {
        validate_window_size(window_size, 4)?;
        let mut ixxx = FreqDist::new();
        let mut iiii = FreqDist::new();
        let mut ii = FreqDist::new();
        let mut iii = FreqDist::new();
        let mut ixi = FreqDist::new();
        let mut ixxi = FreqDist::new();
        let mut iixi = FreqDist::new();
        let mut ixii = FreqDist::new();
        for doc in documents {
            Self::accumulate_doc(
                doc.as_ref(),
                window_size,
                &mut ixxx,
                &mut iiii,
                &mut ii,
                &mut iii,
                &mut ixi,
                &mut ixxi,
                &mut iixi,
                &mut ixii,
            )?;
        }
        Ok(Self::new(ixxx, iiii, ii, iii, ixi, ixxi, iixi, ixii))
    }

    /// Return the unigram frequency distribution.
    #[must_use]
    pub fn word_fd(&self) -> &FreqDist<T> {
        &self.word_fd
    }

    /// Return the candidate quadgram frequency distribution.
    #[must_use]
    pub fn ngram_fd(&self) -> &FreqDist<(T, T, T, T)> {
        &self.ngram_fd
    }

    /// Return the total word count `N`.
    #[must_use]
    pub fn total_words(&self) -> u64 {
        self.total_words
    }

    /// Remove candidate quadgrams with frequency `< min_freq`.
    pub fn apply_freq_filter(&mut self, min_freq: u64) {
        self.ngram_fd = filter_freqdist(&self.ngram_fd, |_, freq| freq < min_freq);
    }

    /// Remove candidate quadgrams `(w1, w2, w3, w4)` for which `predicate` returns `true`.
    pub fn apply_ngram_filter<F>(&mut self, mut predicate: F)
    where
        F: FnMut(&T, &T, &T, &T) -> bool,
    {
        self.ngram_fd = filter_freqdist(&self.ngram_fd, |(w1, w2, w3, w4), _| {
            predicate(w1, w2, w3, w4)
        });
    }

    /// Remove candidate quadgrams containing any word for which `predicate` returns `true`.
    pub fn apply_word_filter<F>(&mut self, mut predicate: F)
    where
        F: FnMut(&T) -> bool,
    {
        self.ngram_fd = filter_freqdist(&self.ngram_fd, |(w1, w2, w3, w4), _| {
            predicate(w1) || predicate(w2) || predicate(w3) || predicate(w4)
        });
    }

    /// Score a single quadgram using a built-in [`QuadgramMeasure`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn score_ngram(
        &self,
        measure: QuadgramMeasure,
        w1: &T,
        w2: &T,
        w3: &T,
        w4: &T,
    ) -> Result<Option<f64>> {
        self.score_ngram_with(w1, w2, w3, w4, |n_iiii, triplets, pairs, unis, n_all| {
            QuadgramAssocMeasures::score(measure, n_iiii, triplets, pairs, unis, n_all)
        })
    }

    /// Score a single quadgram using a custom scoring closure.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    #[allow(clippy::type_complexity)]
    pub fn score_ngram_with<F>(
        &self,
        w1: &T,
        w2: &T,
        w3: &T,
        w4: &T,
        mut score_fn: F,
    ) -> Result<Option<f64>>
    where
        F: FnMut(
            f64,
            (f64, f64, f64, f64),
            (f64, f64, f64, f64, f64, f64),
            (f64, f64, f64, f64),
            f64,
        ) -> Result<f64>,
    {
        let key = (w1.clone(), w2.clone(), w3.clone(), w4.clone());
        let raw = self.ngram_fd.count(&key);
        if raw == 0 {
            return Ok(None);
        }
        let n_iiii = raw as f64;
        let n_iiix = self.iii.count(&(w1.clone(), w2.clone(), w3.clone())) as f64;
        let n_xiii = self.iii.count(&(w2.clone(), w3.clone(), w4.clone())) as f64;
        let n_iixi = self.iixi.count(&(w1.clone(), w2.clone(), w4.clone())) as f64;
        let n_ixii = self.ixii.count(&(w1.clone(), w3.clone(), w4.clone())) as f64;

        let n_iixx = self.ii.count(&(w1.clone(), w2.clone())) as f64;
        let n_xxii = self.ii.count(&(w3.clone(), w4.clone())) as f64;
        let n_xiix = self.ii.count(&(w2.clone(), w3.clone())) as f64;
        let n_ixix = self.ixi.count(&(w1.clone(), w3.clone())) as f64;
        let n_ixxi = self.ixxi.count(&(w1.clone(), w4.clone())) as f64;
        let n_xixi = self.ixi.count(&(w2.clone(), w4.clone())) as f64;

        let n_ixxx = self.word_fd.count(w1) as f64;
        let n_xixx = self.word_fd.count(w2) as f64;
        let n_xxix = self.word_fd.count(w3) as f64;
        let n_xxxi = self.word_fd.count(w4) as f64;
        let n_all = self.total_words as f64;

        let score = validate_score(score_fn(
            n_iiii,
            (n_iiix, n_iixi, n_ixii, n_xiii),
            (n_iixx, n_ixix, n_ixxi, n_xixi, n_xxii, n_xiix),
            (n_ixxx, n_xixx, n_xxix, n_xxxi),
            n_all,
        )?)?;
        Ok(Some(score))
    }

    /// Score all candidate quadgrams under a built-in [`QuadgramMeasure`] in deterministic order.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    #[allow(clippy::type_complexity)]
    pub fn score_ngrams(&self, measure: QuadgramMeasure) -> Result<Vec<((T, T, T, T), f64)>> {
        self.score_ngrams_with(|n_iiii, triplets, pairs, unis, n_all| {
            QuadgramAssocMeasures::score(measure, n_iiii, triplets, pairs, unis, n_all)
        })
    }

    /// Score all candidate quadgrams under a custom closure in deterministic order.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    #[allow(clippy::type_complexity)]
    pub fn score_ngrams_with<F>(&self, mut score_fn: F) -> Result<Vec<((T, T, T, T), f64)>>
    where
        F: FnMut(
            f64,
            (f64, f64, f64, f64),
            (f64, f64, f64, f64, f64, f64),
            (f64, f64, f64, f64),
            f64,
        ) -> Result<f64>,
    {
        let mut scored = Vec::with_capacity(self.ngram_fd.b());
        for ((w1, w2, w3, w4), _) in self.ngram_fd.iter() {
            if let Some(score) = self.score_ngram_with(w1, w2, w3, w4, &mut score_fn)? {
                scored.push(((w1.clone(), w2.clone(), w3.clone(), w4.clone()), score));
            }
        }
        sort_scored_deterministic(&mut scored);
        Ok(scored)
    }

    /// Return the top `n` quadgrams under a built-in [`QuadgramMeasure`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn nbest(&self, measure: QuadgramMeasure, n: usize) -> Result<Vec<(T, T, T, T)>> {
        let mut scored = self.score_ngrams(measure)?;
        scored.truncate(n);
        Ok(scored.into_iter().map(|(ng, _)| ng).collect())
    }

    /// Return the top `n` quadgrams under a custom scoring closure.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    #[allow(clippy::type_complexity)]
    pub fn nbest_with<F>(&self, n: usize, score_fn: F) -> Result<Vec<(T, T, T, T)>>
    where
        F: FnMut(
            f64,
            (f64, f64, f64, f64),
            (f64, f64, f64, f64, f64, f64),
            (f64, f64, f64, f64),
            f64,
        ) -> Result<f64>,
    {
        let mut scored = self.score_ngrams_with(score_fn)?;
        scored.truncate(n);
        Ok(scored.into_iter().map(|(ng, _)| ng).collect())
    }

    /// Return quadgrams whose score strictly exceeds `min_score`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn above_score(
        &self,
        measure: QuadgramMeasure,
        min_score: f64,
    ) -> Result<Vec<(T, T, T, T)>> {
        self.above_score_with(min_score, |n_iiii, triplets, pairs, unis, n_all| {
            QuadgramAssocMeasures::score(measure, n_iiii, triplets, pairs, unis, n_all)
        })
    }

    /// Return quadgrams whose custom closure score strictly exceeds `min_score`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    #[allow(clippy::type_complexity)]
    pub fn above_score_with<F>(&self, min_score: f64, score_fn: F) -> Result<Vec<(T, T, T, T)>>
    where
        F: FnMut(
            f64,
            (f64, f64, f64, f64),
            (f64, f64, f64, f64, f64, f64),
            (f64, f64, f64, f64),
            f64,
        ) -> Result<f64>,
    {
        if !min_score.is_finite() {
            return Err(NltkError::invalid_argument(
                "min_score",
                "above_score requires a finite min_score",
            ));
        }
        let scored = self.score_ngrams_with(score_fn)?;
        Ok(scored
            .into_iter()
            .take_while(|(_, s)| s.total_cmp(&min_score) == Ordering::Greater)
            .map(|(ng, _)| ng)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenize::wordpunct_tokenize;

    fn close(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn bigram_window_sizes_and_pmi_golden_parity() {
        let sent: Vec<String> = "this this is is a a test test"
            .split_whitespace()
            .map(str::to_owned)
            .collect();

        // window_size = 2
        let b2 = BigramCollocationFinder::from_words(&sent).unwrap();
        assert_eq!(b2.total_words(), 8);
        assert_eq!(b2.ngram_fd().n(), 7);
        let scored2 = b2.score_ngrams(BigramMeasure::Pmi).unwrap();
        assert_eq!(scored2.len(), 7);
        for (_, score) in &scored2 {
            assert!(close(*score, 1.0, 1e-8));
        }

        // window_size = 3
        let b3 = BigramCollocationFinder::from_words_with_window(&sent, 3).unwrap();
        assert_eq!(b3.ngram_fd().count(&("a".to_owned(), "test".to_owned())), 3);
        let scored3 = b3.score_ngrams(BigramMeasure::Pmi).unwrap();
        assert!(close(scored3[0].1, 1.584_962_500_721_156, 1e-8));
        assert_eq!(scored3[0].0, ("a".to_owned(), "test".to_owned()));
        assert_eq!(scored3[1].0, ("is".to_owned(), "a".to_owned()));
        assert_eq!(scored3[2].0, ("this".to_owned(), "is".to_owned()));

        // window_size = 5
        let b5 = BigramCollocationFinder::from_words_with_window(&sent, 5).unwrap();
        let scored5 = b5.score_ngrams(BigramMeasure::Pmi).unwrap();
        assert_eq!(scored5.len(), 9);
        assert!(close(scored5[0].1, 1.0, 1e-8));
        assert!(close(scored5[3].1, 0.584_962_500_721_156_2, 1e-8));
        assert!(close(scored5[8].1, -1.0, 1e-8));
    }

    #[test]
    fn trigram_quadgram_filters_documents_and_nan_rejection() {
        let text = "I do not like green eggs and ham, I do not like them Sam I am!";
        let tokens = wordpunct_tokenize(text).unwrap();

        let mut tf = TrigramCollocationFinder::from_words(&tokens).unwrap();
        assert_eq!(tf.score_ngrams(TrigramMeasure::RawFreq).unwrap().len(), 14);

        let top2 = tf.nbest(TrigramMeasure::RawFreq, 2).unwrap();
        assert_eq!(
            top2,
            vec![
                ("I".to_owned(), "do".to_owned(), "not".to_owned()),
                ("do".to_owned(), "not".to_owned(), "like".to_owned()),
            ]
        );

        let bf_from_tf = tf.bigram_finder();
        assert_eq!(bf_from_tf.total_words(), tf.total_words());

        tf.apply_word_filter(|w| w == "I" || w == "me");
        assert_eq!(tf.score_ngrams(TrigramMeasure::RawFreq).unwrap().len(), 8);

        tf.apply_ngram_filter(|w1, _, w3| w1 == "and" || w3 == "and");
        assert_eq!(tf.score_ngrams(TrigramMeasure::RawFreq).unwrap().len(), 6);

        tf.apply_freq_filter(2);
        let remaining = tf.score_ngrams(TrigramMeasure::RawFreq).unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(
            remaining[0].0,
            ("do".to_owned(), "not".to_owned(), "like".to_owned())
        );

        // Windowed trigram parity from collocations.doctest
        let tf4 = TrigramCollocationFinder::from_words_with_window(&tokens, 4).unwrap();
        let top4 = tf4.nbest(TrigramMeasure::RawFreq, 4).unwrap();
        assert_eq!(
            top4,
            vec![
                ("I".to_owned(), "do".to_owned(), "like".to_owned()),
                ("I".to_owned(), "do".to_owned(), "not".to_owned()),
                ("I".to_owned(), "not".to_owned(), "like".to_owned()),
                ("do".to_owned(), "not".to_owned(), "like".to_owned()),
            ]
        );

        // Quadgram finder
        let qf = QuadgramCollocationFinder::from_words(&tokens).unwrap();
        assert_eq!(qf.ngram_fd().n(), tokens.len() as u64 - 3);
        let q_scored = qf.score_ngrams(QuadgramMeasure::RawFreq).unwrap();
        assert!(!q_scored.is_empty());

        // Document boundary preservation
        let docs = vec![vec!["a", "b"], vec!["c", "d"]];
        let df = BigramCollocationFinder::from_documents(&docs).unwrap();
        assert_eq!(df.ngram_fd().count(&("b", "c")), 0);
        assert_eq!(df.ngram_fd().count(&("a", "b")), 1);
        assert_eq!(df.ngram_fd().count(&("c", "d")), 1);

        // Invalid window sizes rejected
        assert!(matches!(
            BigramCollocationFinder::from_words_with_window(&tokens, 1),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(matches!(
            TrigramCollocationFinder::from_words_with_window(&tokens, 2),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(matches!(
            QuadgramCollocationFinder::from_words_with_window(&tokens, 3),
            Err(NltkError::InvalidArgument { .. })
        ));

        // Non-finite closure score rejected cleanly with Domain error
        let bf = BigramCollocationFinder::from_words(&tokens).unwrap();
        let nan_err = bf.score_ngrams_with(|_, _, _| Ok(f64::NAN)).unwrap_err();
        assert!(matches!(
            nan_err,
            NltkError::Domain {
                module: "collocations",
                ..
            }
        ));
    }
}
