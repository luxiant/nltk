//! Snowball stemmers for all 16 languages supported by upstream `nltk.stem.snowball`,
//! built in pure Rust with caller-injected stopwords and `Send + Sync` immutability.

mod germanic;
mod other;
mod romance;

use std::collections::BTreeSet;
use std::fmt;
use std::str::FromStr;

use nltk_resf_infra::{NltkError, Result};

use super::porter::PorterStemmer;
use super::{DEFAULT_MAX_STEM_TOKEN_LEN, StemmerI, check_stem_token_len};

/// All 16 languages supported by `SnowballStemmer`.
// DD:DQ-16 — Mark extensible public enums #[non_exhaustive] for forward compatibility.
// DD:DQ-62 — Support all 16 upstream SnowballStemmer languages in pure Rust.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum SnowballLanguage {
    /// Arabic light stemmer.
    Arabic,
    /// Danish stemmer.
    Danish,
    /// Dutch stemmer.
    Dutch,
    /// English (Porter2) stemmer.
    English,
    /// Finnish stemmer.
    Finnish,
    /// French stemmer.
    French,
    /// German stemmer.
    German,
    /// Hungarian stemmer.
    Hungarian,
    /// Italian stemmer.
    Italian,
    /// Norwegian stemmer.
    Norwegian,
    /// Classic Porter stemmer wrapper.
    Porter,
    /// Portuguese stemmer.
    Portuguese,
    /// Romanian stemmer.
    Romanian,
    /// Russian stemmer.
    Russian,
    /// Spanish stemmer.
    Spanish,
    /// Swedish stemmer.
    Swedish,
}

const ALL_LANGUAGES: [SnowballLanguage; 16] = [
    SnowballLanguage::Arabic,
    SnowballLanguage::Danish,
    SnowballLanguage::Dutch,
    SnowballLanguage::English,
    SnowballLanguage::Finnish,
    SnowballLanguage::French,
    SnowballLanguage::German,
    SnowballLanguage::Hungarian,
    SnowballLanguage::Italian,
    SnowballLanguage::Norwegian,
    SnowballLanguage::Porter,
    SnowballLanguage::Portuguese,
    SnowballLanguage::Romanian,
    SnowballLanguage::Russian,
    SnowballLanguage::Spanish,
    SnowballLanguage::Swedish,
];

impl SnowballLanguage {
    /// Return the canonical lowercase language identifier matching `SnowballStemmer.languages`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Arabic => "arabic",
            Self::Danish => "danish",
            Self::Dutch => "dutch",
            Self::English => "english",
            Self::Finnish => "finnish",
            Self::French => "french",
            Self::German => "german",
            Self::Hungarian => "hungarian",
            Self::Italian => "italian",
            Self::Norwegian => "norwegian",
            Self::Porter => "porter",
            Self::Portuguese => "portuguese",
            Self::Romanian => "romanian",
            Self::Russian => "russian",
            Self::Spanish => "spanish",
            Self::Swedish => "swedish",
        }
    }
}

impl fmt::Display for SnowballLanguage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SnowballLanguage {
    type Err = NltkError;

    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "arabic" => Ok(Self::Arabic),
            "danish" => Ok(Self::Danish),
            "dutch" => Ok(Self::Dutch),
            "english" => Ok(Self::English),
            "finnish" => Ok(Self::Finnish),
            "french" => Ok(Self::French),
            "german" => Ok(Self::German),
            "hungarian" => Ok(Self::Hungarian),
            "italian" => Ok(Self::Italian),
            "norwegian" => Ok(Self::Norwegian),
            "porter" => Ok(Self::Porter),
            "portuguese" => Ok(Self::Portuguese),
            "romanian" => Ok(Self::Romanian),
            "russian" => Ok(Self::Russian),
            "spanish" => Ok(Self::Spanish),
            "swedish" => Ok(Self::Swedish),
            _ => Err(NltkError::invalid_argument(
                "language",
                format!("unsupported Snowball language '{s}'"),
            )),
        }
    }
}

/// Pure-Rust Snowball multilingual stemmer with caller-injected stopwords.
// DD:F-1 — Preserve SnowballStemmer API while eliminating implicit nltk.corpus.stopwords coupling.
// DD:F-3 — Deterministic BTreeSet stopword storage and Send + Sync immutability.
// DD:DQ-62 — Implement SnowballStemmer across all 16 upstream languages with injected stopwords.
#[derive(Debug, Clone)]
pub struct SnowballStemmer {
    language: SnowballLanguage,
    stopwords: BTreeSet<String>,
    porter: PorterStemmer,
    max_token_len: usize,
}

impl SnowballStemmer {
    /// Return the static slice of all 16 supported Snowball languages in alphabetical order.
    #[must_use]
    pub const fn languages() -> &'static [SnowballLanguage] {
        &ALL_LANGUAGES
    }

    /// Construct a `SnowballStemmer` for `language` with no ignored stopwords.
    #[must_use]
    pub fn new(language: SnowballLanguage) -> Self {
        Self {
            language,
            stopwords: BTreeSet::new(),
            porter: PorterStemmer::new(),
            max_token_len: DEFAULT_MAX_STEM_TOKEN_LEN,
        }
    }

    /// Construct a `SnowballStemmer` from a language name string (e.g., `"english"`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_language_name(language: &str) -> Result<Self> {
        Ok(Self::new(SnowballLanguage::from_str(language)?))
    }

    /// Construct a `SnowballStemmer` with caller-supplied stopwords that are returned unstemmed.
    #[must_use]
    pub fn with_stopwords(language: SnowballLanguage, stopwords: BTreeSet<String>) -> Self {
        Self {
            language,
            stopwords,
            porter: PorterStemmer::new(),
            max_token_len: DEFAULT_MAX_STEM_TOKEN_LEN,
        }
    }

    /// Override the maximum accepted token length in Unicode scalar values.
    #[must_use]
    pub fn with_max_token_len(mut self, max_token_len: usize) -> Self {
        self.max_token_len = max_token_len;
        self.porter = self.porter.with_max_token_len(max_token_len);
        self
    }

    /// Return the selected Snowball language.
    #[must_use]
    pub fn language(&self) -> SnowballLanguage {
        self.language
    }

    /// Return the injected stopword set.
    #[must_use]
    pub fn stopwords(&self) -> &BTreeSet<String> {
        &self.stopwords
    }
}

impl StemmerI for SnowballStemmer {
    // DD:DQ-61 — Implement thread-safe StemmerI::stem returning Result<String>.
    fn stem(&self, word: &str) -> Result<String> {
        check_stem_token_len(word, self.max_token_len, "SnowballStemmer")?;
        if word.is_empty() {
            return Ok(String::new());
        }

        let stemmed = match self.language {
            SnowballLanguage::Arabic => other::stem_arabic(word, &self.stopwords),
            SnowballLanguage::Danish => germanic::stem_danish(word, &self.stopwords),
            SnowballLanguage::Dutch => germanic::stem_dutch(word, &self.stopwords),
            SnowballLanguage::English => germanic::stem_english(word, &self.stopwords),
            SnowballLanguage::Finnish => other::stem_finnish(word, &self.stopwords),
            SnowballLanguage::French => romance::stem_french(word, &self.stopwords),
            SnowballLanguage::German => germanic::stem_german(word, &self.stopwords),
            SnowballLanguage::Hungarian => other::stem_hungarian(word, &self.stopwords),
            SnowballLanguage::Italian => romance::stem_italian(word, &self.stopwords),
            SnowballLanguage::Norwegian => germanic::stem_norwegian(word, &self.stopwords),
            SnowballLanguage::Porter => return self.porter.stem(word),
            SnowballLanguage::Portuguese => romance::stem_portuguese(word, &self.stopwords),
            SnowballLanguage::Romanian => romance::stem_romanian(word, &self.stopwords),
            SnowballLanguage::Russian => other::stem_russian(word, &self.stopwords),
            SnowballLanguage::Spanish => romance::stem_spanish(word, &self.stopwords),
            SnowballLanguage::Swedish => germanic::stem_swedish(word, &self.stopwords),
        };
        Ok(stemmed)
    }
}

pub(crate) fn char_len(s: &str) -> usize {
    s.chars().count()
}

pub(crate) fn drop_suffix(s: &str, count: usize) -> String {
    let total = s.chars().count();
    if count >= total {
        return String::new();
    }
    s.chars().take(total - count).collect()
}

pub(crate) fn drop_prefix(s: &str, count: usize) -> String {
    s.chars().skip(count).collect()
}

pub(crate) fn suffix_replace(s: &str, old: &str, new: &str) -> String {
    match s.strip_suffix(old) {
        Some(prefix) => format!("{prefix}{new}"),
        None => s.to_owned(),
    }
}

pub(crate) fn prefix_replace(s: &str, old: &str, new: &str) -> String {
    match s.strip_prefix(old) {
        Some(rest) => format!("{new}{rest}"),
        None => s.to_owned(),
    }
}

/// Return the `k`-th character from the end (1-indexed: `k == 1` is Python `s[-1]`).
pub(crate) fn nth_from_end(s: &str, k: usize) -> Option<char> {
    if k == 0 {
        return None;
    }
    s.chars().rev().nth(k - 1)
}

/// Python-equivalent negative slice `s[-start_from_end : -end_from_end]`.
pub(crate) fn slice_from_end(s: &str, start_from_end: usize, end_from_end: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    let start = n.saturating_sub(start_from_end);
    let end = n.saturating_sub(end_from_end);
    if start >= end {
        String::new()
    } else {
        chars[start..end].iter().collect()
    }
}

/// Python-equivalent trailing slice `s[-k:]`.
pub(crate) fn tail_chars(s: &str, k: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    let start = chars.len().saturating_sub(k);
    chars[start..].iter().collect()
}

pub(crate) fn ends_with_any(s: &str, suffixes: &[&str]) -> bool {
    suffixes.iter().any(|suf| s.ends_with(suf))
}

pub(crate) fn is_vowel(ch: char, vowels: &str) -> bool {
    vowels.contains(ch)
}

pub(crate) fn r1_scandinavian(word: &str, vowels: &str) -> String {
    let chars: Vec<char> = word.chars().collect();
    for i in 1..chars.len() {
        if !is_vowel(chars[i], vowels) && is_vowel(chars[i - 1], vowels) {
            if i + 1 < 3 {
                return chars.iter().skip(3).collect();
            }
            return chars[i + 1..].iter().collect();
        }
    }
    String::new()
}

pub(crate) fn r1r2_standard(word: &str, vowels: &str) -> (String, String) {
    let chars: Vec<char> = word.chars().collect();
    let mut r1_chars: &[char] = &[];
    for i in 1..chars.len() {
        if !is_vowel(chars[i], vowels) && is_vowel(chars[i - 1], vowels) {
            r1_chars = &chars[i + 1..];
            break;
        }
    }
    let mut r2_chars: &[char] = &[];
    for i in 1..r1_chars.len() {
        if !is_vowel(r1_chars[i], vowels) && is_vowel(r1_chars[i - 1], vowels) {
            r2_chars = &r1_chars[i + 1..];
            break;
        }
    }
    (r1_chars.iter().collect(), r2_chars.iter().collect())
}

pub(crate) fn rv_standard(word: &str, vowels: &str) -> String {
    let chars: Vec<char> = word.chars().collect();
    if chars.len() < 2 {
        return String::new();
    }
    if !is_vowel(chars[1], vowels) {
        for i in 2..chars.len() {
            if is_vowel(chars[i], vowels) {
                return chars[i + 1..].iter().collect();
            }
        }
        String::new()
    } else if is_vowel(chars[0], vowels) && is_vowel(chars[1], vowels) {
        for i in 2..chars.len() {
            if !is_vowel(chars[i], vowels) {
                return chars[i + 1..].iter().collect();
            }
        }
        String::new()
    } else {
        chars.iter().skip(3).collect()
    }
}
