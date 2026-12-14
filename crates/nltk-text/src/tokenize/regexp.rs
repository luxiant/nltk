//! Regular-expression and whitespace tokenizers guarded by [`BoundedRegex`] and [`TokenizeLimits`].

use std::sync::OnceLock;

use nltk_resf_infra::error::Result;
use nltk_resf_infra::redos::{BoundedRegex, RedosLimits};

use super::{TokenizeLimits, TokenizerI, regexp_span_tokenize_with_regex};

// DD:F-2 — Keep external regex types encapsulated behind nltk_infra::redos::BoundedRegex.
// DD:DQ-51 — Enforce linear-time regex matching and RedosLimits in RegexpTokenizer.
// DD:DQ-54 — Provide RegexpTokenizer with gaps and discard_empty options.
/// Tokenizer that splits text using a caller-supplied [`BoundedRegex`].
#[derive(Debug, Clone)]
pub struct RegexpTokenizer {
    regex: BoundedRegex,
    gaps: bool,
    discard_empty: bool,
}

impl RegexpTokenizer {
    /// Compile `pattern` with default [`RedosLimits`], `gaps = false`, and `discard_empty = true`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured
    /// limits, or delegated operations fail.
    pub fn new(pattern: &str) -> Result<Self> {
        Self::with_options(pattern, false, true, RedosLimits::default())
    }

    /// Compile `pattern` with explicit `gaps`, `discard_empty`, and [`RedosLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured
    /// limits, or delegated operations fail.
    pub fn with_options(
        pattern: &str,
        gaps: bool,
        discard_empty: bool,
        limits: RedosLimits,
    ) -> Result<Self> {
        let regex = BoundedRegex::new(pattern, limits)?;
        Ok(Self {
            regex,
            gaps,
            discard_empty,
        })
    }

    /// Return a new tokenizer with `gaps` updated.
    pub fn with_gaps(mut self, gaps: bool) -> Self {
        self.gaps = gaps;
        self
    }

    /// Return a new tokenizer with `discard_empty` updated.
    pub fn with_discard_empty(mut self, discard_empty: bool) -> Self {
        self.discard_empty = discard_empty;
        self
    }

    /// Return the pattern source string.
    pub fn pattern(&self) -> &str {
        self.regex.pattern()
    }

    /// Return whether the pattern matches token separators (`true`) or tokens (`false`).
    pub fn is_gaps(&self) -> bool {
        self.gaps
    }

    /// Return whether empty gap-split tokens are discarded.
    pub fn is_discard_empty(&self) -> bool {
        self.discard_empty
    }

    /// Borrow the active [`RedosLimits`].
    pub fn limits(&self) -> &RedosLimits {
        self.regex.limits()
    }
}

impl TokenizerI for RegexpTokenizer {
    fn tokenize(&self, text: &str) -> Result<Vec<String>> {
        if self.gaps {
            let parts = self.regex.split(text)?;
            if self.discard_empty {
                Ok(parts
                    .into_iter()
                    .filter(|part| !part.is_empty())
                    .map(ToOwned::to_owned)
                    .collect())
            } else {
                Ok(parts.into_iter().map(ToOwned::to_owned).collect())
            }
        } else {
            let spans = self.regex.find_all(text)?;
            Ok(spans
                .into_iter()
                .map(|(start, end)| text[start..end].to_owned())
                .collect())
        }
    }

    fn span_tokenize(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        if self.gaps {
            let spans = regexp_span_tokenize_with_regex(text, &self.regex)?;
            if self.discard_empty {
                Ok(spans
                    .into_iter()
                    .filter(|(left, right)| left != right)
                    .collect())
            } else {
                Ok(spans)
            }
        } else {
            self.regex.find_all(text)
        }
    }
}

// DD:DQ-52 — Enforce TokenizeLimits on pure-Rust whitespace tokenization.
// DD:DQ-54 — Provide WhitespaceTokenizer splitting on Unicode whitespace runs.
/// Tokenizer that splits text on contiguous Unicode whitespace sequences.
#[derive(Debug, Clone, Default)]
pub struct WhitespaceTokenizer {
    limits: TokenizeLimits,
}

impl WhitespaceTokenizer {
    /// Create a [`WhitespaceTokenizer`] with default [`TokenizeLimits`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the active [`TokenizeLimits`].
    pub fn with_limits(mut self, limits: TokenizeLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Borrow the active [`TokenizeLimits`].
    pub fn limits(&self) -> &TokenizeLimits {
        &self.limits
    }
}

impl TokenizerI for WhitespaceTokenizer {
    fn tokenize(&self, text: &str) -> Result<Vec<String>> {
        let spans = self.span_tokenize(text)?;
        Ok(spans
            .into_iter()
            .map(|(start, end)| text[start..end].to_owned())
            .collect())
    }

    fn span_tokenize(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        self.limits.check_input_bytes(text)?;
        let mut spans = Vec::new();
        let mut token_start: Option<usize> = None;

        for (idx, ch) in text.char_indices() {
            if ch.is_whitespace() {
                if let Some(start) = token_start.take() {
                    spans.push((start, idx));
                }
            } else if token_start.is_none() {
                token_start = Some(idx);
            }
        }
        if let Some(start) = token_start {
            spans.push((start, text.len()));
        }
        Ok(spans)
    }
}

// DD:DQ-51 — Replace lookbehind blankline regex with a linear-time pure-Rust scanner (CWE-407).
// DD:DQ-54 — Provide BlanklineTokenizer splitting on sequences containing blank lines.
/// Tokenizer that splits text on any sequence of blank lines.
#[derive(Debug, Clone, Default)]
pub struct BlanklineTokenizer {
    limits: TokenizeLimits,
}

impl BlanklineTokenizer {
    /// Create a [`BlanklineTokenizer`] with default [`TokenizeLimits`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the active [`TokenizeLimits`].
    pub fn with_limits(mut self, limits: TokenizeLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Borrow the active [`TokenizeLimits`].
    pub fn limits(&self) -> &TokenizeLimits {
        &self.limits
    }
}

impl TokenizerI for BlanklineTokenizer {
    fn tokenize(&self, text: &str) -> Result<Vec<String>> {
        let spans = self.span_tokenize(text)?;
        Ok(spans
            .into_iter()
            .map(|(start, end)| text[start..end].to_owned())
            .collect())
    }

    fn span_tokenize(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        self.limits.check_input_bytes(text)?;
        let mut spans = Vec::new();
        let mut token_start = 0usize;
        let mut iter = text.char_indices().peekable();

        while let Some(&(idx, ch)) = iter.peek() {
            if !ch.is_whitespace() {
                iter.next();
                continue;
            }

            let ws_start = idx;
            let mut newline_count = 0usize;
            let mut ws_end = ws_start;
            while let Some(&(w_idx, w_ch)) = iter.peek() {
                if !w_ch.is_whitespace() {
                    break;
                }
                if w_ch == '\n' {
                    newline_count += 1;
                }
                ws_end = w_idx + w_ch.len_utf8();
                iter.next();
            }

            // A maximal whitespace run containing at least two `\n` characters is identical
            // to the leftmost-longest match of `\s*\n\s*\n\s*`, evaluated in strict O(n) time.
            if newline_count >= 2 {
                if ws_start > token_start {
                    spans.push((token_start, ws_start));
                }
                token_start = ws_end;
            }
        }

        if token_start < text.len() {
            spans.push((token_start, text.len()));
        }
        Ok(spans)
    }
}

// DD:DQ-51 — Use linear-time BoundedRegex for Unicode word/punctuation segmentation.
// DD:DQ-54 — Provide WordPunctTokenizer matching `\w+|[^\w\s]+`.
/// Tokenizer that splits text into alternating word (`\w+`) and non-whitespace punctuation tokens.
#[derive(Debug, Clone, Default)]
pub struct WordPunctTokenizer {
    limits: TokenizeLimits,
}

fn default_wordpunct_regex() -> &'static BoundedRegex {
    static REGEX: OnceLock<BoundedRegex> = OnceLock::new();
    REGEX.get_or_init(|| {
        let compiled = BoundedRegex::new(r"\w+|[^\w\s]+", RedosLimits::default());
        // INVARIANT: Static literal pattern `\w+|[^\w\s]+` is valid and fits default RedosLimits.
        compiled.expect("static WordPunctTokenizer pattern must compile")
    })
}

impl WordPunctTokenizer {
    /// Create a [`WordPunctTokenizer`] with default [`TokenizeLimits`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the active [`TokenizeLimits`].
    pub fn with_limits(mut self, limits: TokenizeLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Borrow the active [`TokenizeLimits`].
    pub fn limits(&self) -> &TokenizeLimits {
        &self.limits
    }
}

impl TokenizerI for WordPunctTokenizer {
    fn tokenize(&self, text: &str) -> Result<Vec<String>> {
        let spans = self.span_tokenize(text)?;
        Ok(spans
            .into_iter()
            .map(|(start, end)| text[start..end].to_owned())
            .collect())
    }

    fn span_tokenize(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        self.limits.check_input_bytes(text)?;
        if self.limits.max_input_bytes <= RedosLimits::default().max_input_len {
            default_wordpunct_regex().find_all(text)
        } else {
            let custom = BoundedRegex::new(
                r"\w+|[^\w\s]+",
                RedosLimits {
                    max_input_len: self.limits.max_input_bytes,
                    ..RedosLimits::default()
                },
            )?;
            custom.find_all(text)
        }
    }
}

// DD:DQ-54 — Provide regexp_tokenize convenience wrapper mirroring nltk.tokenize.regexp_tokenize.
/// Convenience function that tokenizes `text` using [`RegexpTokenizer`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured limits,
/// or delegated operations fail.
pub fn regexp_tokenize(
    text: &str,
    pattern: &str,
    gaps: bool,
    discard_empty: bool,
) -> Result<Vec<String>> {
    RegexpTokenizer::with_options(pattern, gaps, discard_empty, RedosLimits::default())?
        .tokenize(text)
}

// DD:DQ-54 — Provide blankline_tokenize convenience wrapper.
/// Convenience function that tokenizes `text` using [`BlanklineTokenizer`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured limits,
/// or delegated operations fail.
pub fn blankline_tokenize(text: &str) -> Result<Vec<String>> {
    BlanklineTokenizer::new().tokenize(text)
}

// DD:DQ-54 — Provide wordpunct_tokenize convenience wrapper.
/// Convenience function that tokenizes `text` using [`WordPunctTokenizer`].
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured limits,
/// or delegated operations fail.
pub fn wordpunct_tokenize(text: &str) -> Result<Vec<String>> {
    WordPunctTokenizer::new().tokenize(text)
}
