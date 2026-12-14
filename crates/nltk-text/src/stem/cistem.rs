//! CISTEM German stemmer (Weissweiler & Fraser, 2017) with O(n) suffix stripping.

use nltk_resf_infra::Result;

use super::{DEFAULT_MAX_STEM_TOKEN_LEN, StemmerI, check_stem_token_len};

/// Pure-Rust CISTEM German stemmer and morphological segmenter.
// DD:DQ-62 — Pure-Rust Cistem stemmer with linear-time suffix stripping (CVE-2026-12868).
#[derive(Debug, Clone)]
pub struct Cistem {
    case_insensitive: bool,
    max_token_len: usize,
}

impl Default for Cistem {
    fn default() -> Self {
        Self::new()
    }
}

impl Cistem {
    /// Construct a case-sensitive `Cistem` stemmer (upstream default).
    #[must_use]
    pub fn new() -> Self {
        Self {
            case_insensitive: false,
            max_token_len: DEFAULT_MAX_STEM_TOKEN_LEN,
        }
    }

    /// Configure whether stemming ignores initial capitalization (`case_insensitive`).
    #[must_use]
    pub fn with_case_insensitive(mut self, case_insensitive: bool) -> Self {
        self.case_insensitive = case_insensitive;
        self
    }

    /// Override the maximum accepted token length in Unicode scalar values.
    #[must_use]
    pub fn with_max_token_len(mut self, max_token_len: usize) -> Self {
        self.max_token_len = max_token_len;
        self
    }

    /// Segment `word` into `(stem, removed_suffix)` without umlaut/prefix normalization.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured
    /// limits, or delegated operations fail.
    pub fn segment(&self, word: &str) -> Result<(String, String)> {
        check_stem_token_len(word, self.max_token_len, "Cistem")?;
        if word.is_empty() {
            return Ok((String::new(), String::new()));
        }
        let upper = word.chars().next().is_some_and(char::is_uppercase);
        let lowered = word.to_lowercase();
        Ok(self.segment_inner(&lowered, upper))
    }

    /// Encode German digraphs and doubled characters prior to suffix stripping.
    #[must_use]
    pub fn replace_to(word: &str) -> String {
        let s = word
            .replace("sch", "$")
            .replace("ei", "%")
            .replace("ie", "&");
        // Equivalent of regex `(.)\1` -> `\1*` (non-overlapping pairs, excluding '\n').
        let chars: Vec<char> = s.chars().collect();
        let mut out = String::with_capacity(s.len());
        let mut i = 0;
        while i < chars.len() {
            if i + 1 < chars.len() && chars[i] != '\n' && chars[i] == chars[i + 1] {
                out.push(chars[i]);
                out.push('*');
                i += 2;
            } else {
                out.push(chars[i]);
                i += 1;
            }
        }
        out
    }

    /// Restore German digraphs and doubled characters after suffix stripping.
    #[must_use]
    pub fn replace_back(word: &str) -> String {
        // Equivalent of regex `(.)\*` -> `\1\1` (excluding '\n').
        let chars: Vec<char> = word.chars().collect();
        let mut undoubled = String::with_capacity(word.len());
        let mut i = 0;
        while i < chars.len() {
            if i + 1 < chars.len() && chars[i] != '\n' && chars[i + 1] == '*' {
                undoubled.push(chars[i]);
                undoubled.push(chars[i]);
                i += 2;
            } else {
                undoubled.push(chars[i]);
                i += 1;
            }
        }
        undoubled
            .replace('%', "ei")
            .replace('&', "ie")
            .replace('$', "sch")
    }

    fn strip_ge_prefix(word: &str) -> String {
        if let Some(rest) = word.strip_prefix("ge")
            && rest.chars().count() >= 4
            && !rest.starts_with('\n')
        {
            // Upstream regex `^ge(.{4,})` matches only when at least 4 non-newline chars follow.
            let leading_non_nl = rest.chars().take_while(|&c| c != '\n').count();
            if leading_non_nl >= 4 {
                return rest.to_owned();
            }
        }
        word.to_owned()
    }

    fn segment_inner(&self, word: &str, upper: bool) -> (String, String) {
        let word_copy: Vec<char> = word.chars().collect();
        let mut chars: Vec<char> = Self::replace_to(word).chars().collect();
        let mut rest_length = 0usize;

        let strip_tail = |buf: &mut Vec<char>, count: usize| {
            if buf.last() == Some(&'\n') {
                let nl = buf.pop();
                let new_len = buf.len().saturating_sub(count);
                buf.truncate(new_len);
                if let Some(c) = nl {
                    buf.push(c);
                }
            } else {
                let new_len = buf.len().saturating_sub(count);
                buf.truncate(new_len);
            }
        };

        // O(n) direct end-of-vector stripping (CWE-770 / CVE-2026-12868 parity).
        while chars.len() > 3 {
            let has_trailing_nl = chars.last() == Some(&'\n');
            let j = if has_trailing_nl {
                chars.len() - 2
            } else {
                chars.len() - 1
            };

            if chars.len() > 5 && j >= 1 {
                if matches!(chars[j], 'm' | 'r') && chars[j - 1] == 'e' {
                    strip_tail(&mut chars, 2);
                    rest_length += 2;
                    continue;
                }
                if chars[j] == 'd' && chars[j - 1] == 'n' {
                    strip_tail(&mut chars, 2);
                    rest_length += 2;
                    continue;
                }
            }

            if (!upper || self.case_insensitive) && chars[j] == 't' {
                strip_tail(&mut chars, 1);
                rest_length += 1;
                continue;
            }

            if matches!(chars[j], 'e' | 's' | 'n') {
                strip_tail(&mut chars, 1);
                rest_length += 1;
                continue;
            }
            break;
        }

        let joined: String = chars.into_iter().collect();
        let stemmed = Self::replace_back(&joined);
        let rest = if rest_length > 0 && rest_length <= word_copy.len() {
            word_copy[word_copy.len() - rest_length..].iter().collect()
        } else {
            String::new()
        };
        (stemmed, rest)
    }
}

impl StemmerI for Cistem {
    // DD:DQ-61 — Implement thread-safe StemmerI::stem returning Result<String>.
    fn stem(&self, word: &str) -> Result<String> {
        check_stem_token_len(word, self.max_token_len, "Cistem")?;
        if word.is_empty() {
            return Ok(String::new());
        }
        let upper = word.chars().next().is_some_and(char::is_uppercase);
        let normalized = word
            .to_lowercase()
            .replace('ü', "u")
            .replace('ö', "o")
            .replace('ä', "a")
            .replace('ß', "ss");
        let stripped = Self::strip_ge_prefix(&normalized);
        Ok(self.segment_inner(&stripped, upper).0)
    }
}
