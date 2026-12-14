//! Sonority Sequencing Principle (SSP) syllable tokenizer.

use std::collections::{BTreeMap, BTreeSet};

use nltk_resf_infra::error::{NltkError, Result};

use super::{TokenizeLimits, TokenizerI, align_tokens};

// DD:DQ-52 — Bound per-token syllabification length to match upstream CWE-407 protection.
/// Default maximum multi-vowel token character length accepted by syllable tokenizers (`4096`).
pub const DEFAULT_MAX_SYLLABLE_TOKEN_LEN: usize = 4096;

const ASCII_PUNCTUATION: &str = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";

// DD:F-3 — Keep SyllableTokenizer immutable and Send + Sync by classifying unknown chars locally.
// DD:DQ-54 — Implement Sonority Sequencing Principle syllabification with CWE-407 guards.
/// Syllabifies words according to the Sonority Sequencing Principle (SSP).
#[derive(Debug, Clone)]
pub struct SyllableTokenizer {
    vowels: BTreeSet<char>,
    phoneme_map: BTreeMap<char, i32>,
    max_sonority: i32,
    max_token_len: usize,
    limits: TokenizeLimits,
}

impl Default for SyllableTokenizer {
    fn default() -> Self {
        let hierarchy = [
            "aeiouy",      // vowels
            "lmnrw",       // nasals / liquids
            "zvsf",        // fricatives
            "bcdgtkpqxhj", // stops
        ];
        // INVARIANT: The default English hierarchy is non-empty.
        Self::with_hierarchy(&hierarchy).expect("default English sonority hierarchy is valid")
    }
}

impl SyllableTokenizer {
    /// Create an English [`SyllableTokenizer`] with default sonority hierarchy and bounds.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a [`SyllableTokenizer`] with a custom descending sonority hierarchy.
    ///
    /// The first level (`hierarchy[0]`) defines the vowel inventory.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn with_hierarchy<S: AsRef<str>>(hierarchy: &[S]) -> Result<Self> {
        if hierarchy.is_empty() {
            return Err(NltkError::invalid_argument(
                "sonority_hierarchy",
                "sonority hierarchy must contain at least one level",
            ));
        }

        let mut vowels = BTreeSet::new();
        for ch in hierarchy[0].as_ref().chars() {
            vowels.insert(ch);
        }

        let mut phoneme_map = BTreeMap::new();
        let levels = hierarchy.len() as i32;
        for (idx, level) in hierarchy.iter().enumerate() {
            let score = levels - idx as i32;
            for ch in level.as_ref().chars() {
                phoneme_map.insert(ch, score);
                for upper in ch.to_uppercase() {
                    phoneme_map.insert(upper, score);
                }
            }
        }

        Ok(Self {
            vowels,
            phoneme_map,
            max_sonority: levels,
            max_token_len: DEFAULT_MAX_SYLLABLE_TOKEN_LEN,
            limits: TokenizeLimits::default(),
        })
    }

    /// Override the maximum multi-vowel token character length (`DEFAULT_MAX_SYLLABLE_TOKEN_LEN`).
    pub fn with_max_token_len(mut self, max_token_len: usize) -> Self {
        self.max_token_len = max_token_len;
        self
    }

    /// Override the active [`TokenizeLimits`].
    pub fn with_limits(mut self, limits: TokenizeLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Return the configured maximum multi-vowel token length.
    pub fn max_token_len(&self) -> usize {
        self.max_token_len
    }

    /// Borrow the active [`TokenizeLimits`].
    pub fn limits(&self) -> &TokenizeLimits {
        &self.limits
    }

    fn is_fallback_vowel(&self, ch: char) -> bool {
        !self.phoneme_map.contains_key(&ch)
            && !ch.is_ascii_digit()
            && !ASCII_PUNCTUATION.contains(ch)
    }

    fn is_effective_vowel(&self, ch: char) -> bool {
        self.vowels.contains(&ch) || self.is_fallback_vowel(ch)
    }

    fn assign_values(&self, token: &str) -> Vec<(char, i32)> {
        let mut values = Vec::with_capacity(token.len());
        for ch in token.chars() {
            if let Some(&score) = self.phoneme_map.get(&ch) {
                values.push((ch, score));
            } else if !ch.is_ascii_digit() && !ASCII_PUNCTUATION.contains(ch) {
                values.push((ch, self.max_sonority));
            } else {
                values.push((ch, -1));
            }
        }
        values
    }

    fn validate_syllables(&self, syllable_list: Vec<String>) -> Vec<String> {
        let mut valid: Vec<String> = Vec::with_capacity(syllable_list.len());
        let mut front = String::new();

        for syllable in syllable_list {
            if syllable.len() == 1
                && let Some(ch) = syllable.chars().next()
                && ASCII_PUNCTUATION.contains(ch)
            {
                valid.push(syllable);
                continue;
            }

            let has_vowel = syllable.chars().any(|c| self.is_effective_vowel(c));
            if !has_vowel {
                if let Some(last) = valid.last_mut() {
                    last.push_str(&syllable);
                } else {
                    front.push_str(&syllable);
                }
            } else if valid.is_empty() && !front.is_empty() {
                let mut combined = String::with_capacity(front.len() + syllable.len());
                combined.push_str(&front);
                combined.push_str(&syllable);
                front.clear();
                valid.push(combined);
            } else {
                valid.push(syllable);
            }
        }

        if !front.is_empty() {
            valid.push(front);
        }

        valid
    }
}

impl TokenizerI for SyllableTokenizer {
    fn tokenize(&self, token: &str) -> Result<Vec<String>> {
        self.limits.check_input_bytes(token)?;

        // Match upstream guard placement: tokens with <= 1 known vowel return immediately in O(n),
        // allowing long low-vowel tokens (such as digit runs) without triggering max_token_len.
        let mut vowel_count = 0usize;
        for ch in token.chars() {
            if self.vowels.contains(&ch) {
                vowel_count += 1;
                if vowel_count > 1 {
                    break;
                }
            }
        }
        if vowel_count <= 1 {
            return Ok(vec![token.to_owned()]);
        }

        let char_len = token.chars().count();
        if char_len > self.max_token_len {
            return Err(NltkError::invalid_argument(
                "token",
                format!(
                    "SyllableTokenizer token length {char_len} exceeds max_token_len ({})",
                    self.max_token_len
                ),
            ));
        }

        let syllables_values = self.assign_values(token);
        if syllables_values.len() < 3 {
            return Ok(vec![token.to_owned()]);
        }

        let mut syllable_list = Vec::new();
        let mut syllable = String::new();
        syllable.push(syllables_values[0].0);

        for window in syllables_values.windows(3) {
            let prev_value = window[0].1;
            let (focal_phoneme, focal_value) = window[1];
            let next_value = window[2].1;

            if focal_value == -1 {
                syllable_list.push(syllable);
                syllable_list.push(focal_phoneme.to_string());
                syllable = String::new();
            } else if prev_value >= focal_value && focal_value == next_value {
                syllable.push(focal_phoneme);
                syllable_list.push(syllable);
                syllable = String::new();
            } else if prev_value > focal_value && focal_value < next_value {
                syllable_list.push(syllable);
                syllable = String::new();
                syllable.push(focal_phoneme);
            } else {
                syllable.push(focal_phoneme);
            }
        }

        // INVARIANT: `syllables_values.len() >= 3` was checked above.
        syllable.push(syllables_values[syllables_values.len() - 1].0);
        syllable_list.push(syllable);

        Ok(self.validate_syllables(syllable_list))
    }

    fn span_tokenize(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        let tokens = self.tokenize(text)?;
        align_tokens(&tokens, text).map_err(|_| {
            NltkError::domain(
                "tokenize",
                "SyllableTokenizer could not align syllables back to source text",
            )
        })
    }
}
