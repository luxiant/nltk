//! Legality Principle and Onset Maximization syllable tokenizer.

use std::collections::{BTreeMap, BTreeSet};

use nltk_resf_infra::error::{NltkError, Result};

use super::sonority::DEFAULT_MAX_SYLLABLE_TOKEN_LEN;
use super::{TokenizeLimits, TokenizerI, align_tokens};

/// Default minimum relative onset frequency (`0.001`) for [`LegalitySyllableTokenizer`].
pub const DEFAULT_LEGAL_FREQUENCY_THRESHOLD: f64 = 0.001;

// DD:F-3 — Use deterministic BTreeMap/BTreeSet onset tables and bounded O(n * max_onset) scan.
// DD:DQ-54 — Provide LegalitySyllableTokenizer implementing Legality Principle + Onset Maximization.
/// Syllabifies words using legal word-initial consonant clusters and Onset Maximization.
#[derive(Debug, Clone)]
pub struct LegalitySyllableTokenizer {
    vowels: BTreeSet<char>,
    legal_onsets: BTreeSet<String>,
    max_onset_chars: usize,
    legal_frequency_threshold: f64,
    max_token_len: usize,
    limits: TokenizeLimits,
}

impl LegalitySyllableTokenizer {
    /// Construct a [`LegalitySyllableTokenizer`] trained on `source_words` with default English
    /// vowels (`"aeiouy"`) and threshold `0.001`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new<S: AsRef<str>>(source_words: &[S]) -> Result<Self> {
        Self::with_options(source_words, "aeiouy", DEFAULT_LEGAL_FREQUENCY_THRESHOLD)
    }

    /// Construct a [`LegalitySyllableTokenizer`] with custom `vowels` and
    /// `legal_frequency_threshold`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn with_options<S: AsRef<str>>(
        source_words: &[S],
        vowels: &str,
        legal_frequency_threshold: f64,
    ) -> Result<Self> {
        if !legal_frequency_threshold.is_finite() || legal_frequency_threshold < 0.0 {
            return Err(NltkError::invalid_argument(
                "legal_frequency_threshold",
                "threshold must be a finite non-negative number",
            ));
        }

        let vowel_set: BTreeSet<char> = vowels.chars().flat_map(char::to_lowercase).collect();
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for word in source_words {
            let onset = extract_onset(word.as_ref(), &vowel_set);
            *counts.entry(onset).or_insert(0) += 1;
        }

        let total = source_words.len();
        let mut legal_onsets = BTreeSet::new();
        if total > 0 {
            let total_f = total as f64;
            for (onset, count) in counts {
                if (count as f64 / total_f) > legal_frequency_threshold {
                    legal_onsets.insert(onset);
                }
            }
        }

        let max_onset_chars = legal_onsets
            .iter()
            .map(|o| o.chars().count())
            .max()
            .unwrap_or(0);

        Ok(Self {
            vowels: vowel_set,
            legal_onsets,
            max_onset_chars,
            legal_frequency_threshold,
            max_token_len: DEFAULT_MAX_SYLLABLE_TOKEN_LEN,
            limits: TokenizeLimits::default(),
        })
    }

    /// Override the maximum token character length (`DEFAULT_MAX_SYLLABLE_TOKEN_LEN`).
    pub fn with_max_token_len(mut self, max_token_len: usize) -> Self {
        self.max_token_len = max_token_len;
        self
    }

    /// Override the active [`TokenizeLimits`].
    pub fn with_limits(mut self, limits: TokenizeLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Borrow the discovered set of legal onsets.
    pub fn legal_onsets(&self) -> &BTreeSet<String> {
        &self.legal_onsets
    }

    /// Return the configured legal frequency threshold.
    pub fn legal_frequency_threshold(&self) -> f64 {
        self.legal_frequency_threshold
    }

    /// Extract the word-initial consonant cluster before the first vowel.
    pub fn onset(&self, word: &str) -> String {
        extract_onset(word, &self.vowels)
    }

    /// Return the configured maximum token character length.
    pub fn max_token_len(&self) -> usize {
        self.max_token_len
    }

    /// Borrow the active [`TokenizeLimits`].
    pub fn limits(&self) -> &TokenizeLimits {
        &self.limits
    }
}

fn extract_onset(word: &str, vowels: &BTreeSet<char>) -> String {
    let mut onset = String::new();
    for ch in word.chars().flat_map(char::to_lowercase) {
        if vowels.contains(&ch) {
            return onset;
        }
        onset.push(ch);
    }
    onset
}

impl TokenizerI for LegalitySyllableTokenizer {
    fn tokenize(&self, token: &str) -> Result<Vec<String>> {
        self.limits.check_input_bytes(token)?;
        let char_len = token.chars().count();
        if char_len > self.max_token_len {
            return Err(NltkError::invalid_argument(
                "token",
                format!(
                    "LegalitySyllableTokenizer token length {char_len} exceeds max_token_len ({})",
                    self.max_token_len
                ),
            ));
        }

        let mut syllables: Vec<String> = Vec::new();
        let mut syllable = String::new();
        let mut current_onset_rev: Vec<char> = Vec::new();
        let mut seen_vowel = false;
        let mut seen_onset = false;

        for ch in token.chars().rev() {
            let lower_str: String = ch.to_lowercase().collect();
            let is_vowel =
                lower_str.chars().all(|lc| self.vowels.contains(&lc)) && !lower_str.is_empty();

            if !seen_vowel {
                syllable.push(ch);
                seen_vowel = is_vowel;
            } else {
                let candidate_ok = if current_onset_rev.len() < self.max_onset_chars {
                    let mut candidate = lower_str.clone();
                    for &prev in current_onset_rev.iter().rev() {
                        candidate.push(prev);
                    }
                    self.legal_onsets.contains(&candidate)
                } else {
                    false
                };

                if candidate_ok {
                    syllable.push(ch);
                    for lc in lower_str.chars() {
                        current_onset_rev.push(lc);
                    }
                    seen_onset = true;
                } else if is_vowel && !seen_onset {
                    syllable.push(ch);
                    if current_onset_rev.len() < self.max_onset_chars {
                        for lc in lower_str.chars() {
                            current_onset_rev.push(lc);
                        }
                    }
                } else {
                    syllables.push(syllable);
                    syllable = String::new();
                    syllable.push(ch);
                    current_onset_rev.clear();
                    seen_vowel = is_vowel;
                    seen_onset = false;
                }
            }
        }

        syllables.push(syllable);
        let ordered: Vec<String> = syllables
            .into_iter()
            .rev()
            .map(|s| s.chars().rev().collect())
            .collect();
        Ok(ordered)
    }

    fn span_tokenize(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        let tokens = self.tokenize(text)?;
        align_tokens(&tokens, text).map_err(|_| {
            NltkError::domain(
                "tokenize",
                "LegalitySyllableTokenizer could not align syllables back to source text",
            )
        })
    }
}
