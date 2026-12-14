//! Deterministic language-model vocabulary (`Vocabulary`, `VocabularyConfig`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use nltk_resf_infra::{NltkError, Result};

/// Default minimum frequency cutoff (`1`) for [`VocabularyConfig`].
pub const DEFAULT_UNK_CUTOFF: usize = 1;

/// Default unknown-token marker (`"<UNK>"`) for [`VocabularyConfig`].
pub const DEFAULT_UNK_LABEL: &str = "<UNK>";

// DD:DQ-16 — Provide Default + builder configuration struct for Vocabulary.
// DD:DQ-98 — Configure Vocabulary unk_cutoff and unk_label deterministically.
/// Configuration for constructing a [`Vocabulary`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VocabularyConfig {
    /// Minimum observed count required for a token to belong to the vocabulary (must be `>= 1`).
    pub unk_cutoff: usize,
    /// Label substituted for out-of-vocabulary tokens (default `"<UNK>"`).
    pub unk_label: String,
}

impl Default for VocabularyConfig {
    fn default() -> Self {
        Self {
            unk_cutoff: DEFAULT_UNK_CUTOFF,
            unk_label: DEFAULT_UNK_LABEL.to_owned(),
        }
    }
}

impl VocabularyConfig {
    /// Create a default [`VocabularyConfig`] (`unk_cutoff = 1`, `unk_label = "<UNK>"`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the minimum count threshold (must be at least `1`).
    pub fn with_unk_cutoff(mut self, unk_cutoff: usize) -> Self {
        self.unk_cutoff = unk_cutoff;
        self
    }

    /// Set the unknown-token replacement label.
    pub fn with_unk_label(mut self, unk_label: impl Into<String>) -> Self {
        self.unk_label = unk_label.into();
        self
    }

    fn validate(&self) -> Result<()> {
        if self.unk_cutoff < 1 {
            return Err(NltkError::invalid_argument(
                "unk_cutoff",
                format!(
                    "Cutoff value cannot be less than 1. Got: {}",
                    self.unk_cutoff
                ),
            ));
        }
        Ok(())
    }
}

// DD:F-3 — Back Vocabulary with BTreeMap for complete deterministic ordering.
// DD:DQ-98 — Implement Vocabulary with cutoff filtering, <UNK> membership, and O(1) len().
/// Stores token counts, filters membership by `unk_cutoff`, and maps unseen tokens to `unk_label`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vocabulary {
    counts: BTreeMap<String, u64>,
    unk_cutoff: usize,
    unk_label: String,
    cached_len: usize,
}

impl Default for Vocabulary {
    fn default() -> Self {
        Self {
            counts: BTreeMap::new(),
            unk_cutoff: DEFAULT_UNK_CUTOFF,
            unk_label: DEFAULT_UNK_LABEL.to_owned(),
            cached_len: 0,
        }
    }
}

impl Vocabulary {
    /// Create an empty [`Vocabulary`] with the given `config`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn new(config: VocabularyConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            counts: BTreeMap::new(),
            unk_cutoff: config.unk_cutoff,
            unk_label: config.unk_label,
            cached_len: 0,
        })
    }

    /// Create and populate a [`Vocabulary`] from an iterator of tokens.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn from_tokens<I, S>(tokens: I, config: VocabularyConfig) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut vocab = Self::new(config)?;
        vocab.update(tokens)?;
        Ok(vocab)
    }

    /// Update vocabulary frequency counts from `tokens` and refresh cached vocabulary size.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn update<I, S>(&mut self, tokens: I) -> Result<()>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        for token in tokens {
            let key = token.into();
            let entry = self.counts.entry(key).or_insert(0);
            *entry = entry
                .checked_add(1)
                .ok_or_else(|| NltkError::domain("lm", "Vocabulary token count overflowed u64"))?;
        }
        self.recompute_len();
        Ok(())
    }

    fn recompute_len(&mut self) {
        if self.counts.is_empty() {
            self.cached_len = 0;
            return;
        }
        let cutoff = self.unk_cutoff as u64;
        let known = self
            .counts
            .iter()
            .filter(|(word, count)| *word != &self.unk_label && **count >= cutoff)
            .count();
        // Always include unk_label exactly once when counts is non-empty.
        self.cached_len = known + 1;
    }

    /// Return the configured frequency cutoff.
    pub fn cutoff(&self) -> usize {
        self.unk_cutoff
    }

    /// Return the configured unknown-token label (default `"<UNK>"`).
    pub fn unk_label(&self) -> &str {
        &self.unk_label
    }

    /// Borrow the raw frequency map of all seen tokens (including tokens below cutoff).
    pub fn counts(&self) -> &BTreeMap<String, u64> {
        &self.counts
    }

    /// Return the effective count for `word` (`cutoff` for `unk_label`, raw count otherwise).
    pub fn count(&self, word: &str) -> u64 {
        if word == self.unk_label {
            self.unk_cutoff as u64
        } else {
            match self.counts.get(word) {
                Some(&c) => c,
                None => 0,
            }
        }
    }

    /// Return `true` when `word` is considered part of this vocabulary (`count >= cutoff`).
    pub fn contains(&self, word: &str) -> bool {
        self.count(word) >= self.unk_cutoff as u64
    }

    /// Return the vocabulary size (number of unique words with `count >= cutoff`, plus 1 for
    /// `unk_label` whenever at least one token has been observed).
    pub fn len(&self) -> usize {
        self.cached_len
    }

    /// Return `true` when the vocabulary contains no items (`len() == 0`).
    pub fn is_empty(&self) -> bool {
        self.cached_len == 0
    }

    /// Return all vocabulary items (including `unk_label` when non-empty) in deterministic sorted order.
    pub fn items(&self) -> Vec<String> {
        if self.counts.is_empty() {
            return Vec::new();
        }
        let cutoff = self.unk_cutoff as u64;
        let mut set: BTreeSet<String> = self
            .counts
            .iter()
            .filter_map(|(w, &c)| if c >= cutoff { Some(w.clone()) } else { None })
            .collect();
        set.insert(self.unk_label.clone());
        set.into_iter().collect()
    }

    /// Look up a single word, returning it unchanged if in vocabulary or `unk_label` otherwise.
    pub fn lookup<'a>(&'a self, word: &'a str) -> &'a str {
        if self.contains(word) {
            word
        } else {
            &self.unk_label
        }
    }

    /// Look up a sequence of words, mapping each out-of-vocabulary token to `unk_label`.
    pub fn lookup_seq<S: AsRef<str>>(&self, words: &[S]) -> Vec<String> {
        words
            .iter()
            .map(|w| self.lookup(w.as_ref()).to_owned())
            .collect()
    }
}

impl fmt::Display for Vocabulary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<Vocabulary with cutoff={} unk_label='{}' and {} items>",
            self.unk_cutoff, self.unk_label, self.cached_len
        )
    }
}
