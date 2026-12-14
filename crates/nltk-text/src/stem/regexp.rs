//! Regular-expression affix stemmer built on `nltk_resf_infra::redos::BoundedRegex`.

use nltk_resf_infra::Result;
use nltk_resf_infra::redos::{BoundedRegex, RedosLimits};

use super::StemmerI;

/// Pure-Rust regular-expression stemmer bounded by `RedosLimits`.
// DD:DQ-60 — Route regex stemming through BoundedRegex to prevent CWE-1333 ReDoS.
// DD:DQ-62 — Implement RegexpStemmer with minimum token length and RedosLimits propagation.
#[derive(Debug, Clone)]
pub struct RegexpStemmer {
    regex: BoundedRegex,
    min_len: usize,
}

impl RegexpStemmer {
    /// Compile `pattern` with default `RedosLimits` and minimum length `0`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured
    /// limits, or delegated operations fail.
    pub fn new(pattern: &str) -> Result<Self> {
        Self::with_limits(pattern, 0, RedosLimits::default())
    }

    /// Compile `pattern` with a minimum token length (in Unicode scalar values) and default `RedosLimits`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured
    /// limits, or delegated operations fail.
    pub fn with_min(pattern: &str, min_len: usize) -> Result<Self> {
        Self::with_limits(pattern, min_len, RedosLimits::default())
    }

    /// Compile `pattern` with explicit minimum token length and `RedosLimits`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured
    /// limits, or delegated operations fail.
    pub fn with_limits(pattern: &str, min_len: usize, limits: RedosLimits) -> Result<Self> {
        let regex = BoundedRegex::new(pattern, limits)?;
        Ok(Self { regex, min_len })
    }

    /// Return the configured minimum token length.
    #[must_use]
    pub fn min_len(&self) -> usize {
        self.min_len
    }

    /// Return the underlying regular expression pattern string.
    #[must_use]
    pub fn pattern(&self) -> &str {
        self.regex.pattern()
    }
}

impl StemmerI for RegexpStemmer {
    // DD:DQ-61 — Implement thread-safe StemmerI::stem returning Result<String>.
    fn stem(&self, word: &str) -> Result<String> {
        if word.chars().count() < self.min_len {
            return Ok(word.to_owned());
        }
        let spans = self.regex.find_all(word)?;
        let mut out = String::with_capacity(word.len());
        let mut cursor = 0usize;
        for (start, end) in spans {
            if start > cursor {
                out.push_str(&word[cursor..start]);
            }
            cursor = end;
        }
        if cursor < word.len() {
            out.push_str(&word[cursor..]);
        }
        Ok(out)
    }
}
