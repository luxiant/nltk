//! Simple delimiter-, character-, and line-based tokenizers.

use nltk_resf_infra::error::Result;

use super::{TokenizeLimits, TokenizerI, string_span_tokenize};

// DD:DQ-16 — Mark extensible public enums as #[non_exhaustive].
// DD:DQ-54 — Represent LineTokenizer blank-line handling as a type-safe enum.
/// Policy controlling how [`LineTokenizer`] handles blank lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum Blanklines {
    /// Remove lines containing only whitespace characters.
    #[default]
    Discard,
    /// Retain all blank lines in the output.
    Keep,
    /// Retain interior blank lines but drop a trailing blank line at EOF.
    DiscardEof,
}

// DD:DQ-54 — Provide SpaceTokenizer splitting on ASCII space (`' '`).
/// Tokenizer that splits text on single ASCII space characters (`' '`).
#[derive(Debug, Clone, Default)]
pub struct SpaceTokenizer {
    limits: TokenizeLimits,
}

impl SpaceTokenizer {
    /// Create a [`SpaceTokenizer`] with default [`TokenizeLimits`].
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

impl TokenizerI for SpaceTokenizer {
    fn tokenize(&self, text: &str) -> Result<Vec<String>> {
        self.limits.check_input_bytes(text)?;
        Ok(text.split(' ').map(ToOwned::to_owned).collect())
    }

    fn span_tokenize(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        self.limits.check_input_bytes(text)?;
        string_span_tokenize(text, " ")
    }
}

// DD:DQ-54 — Provide TabTokenizer splitting on ASCII tab (`'\t'`).
/// Tokenizer that splits text on single ASCII tab characters (`'\t'`).
#[derive(Debug, Clone, Default)]
pub struct TabTokenizer {
    limits: TokenizeLimits,
}

impl TabTokenizer {
    /// Create a [`TabTokenizer`] with default [`TokenizeLimits`].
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

impl TokenizerI for TabTokenizer {
    fn tokenize(&self, text: &str) -> Result<Vec<String>> {
        self.limits.check_input_bytes(text)?;
        Ok(text.split('\t').map(ToOwned::to_owned).collect())
    }

    fn span_tokenize(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        self.limits.check_input_bytes(text)?;
        string_span_tokenize(text, "\t")
    }
}

// DD:DQ-53 — Return valid UTF-8 byte spans for every Unicode scalar value in CharTokenizer.
// DD:DQ-54 — Provide CharTokenizer splitting text into individual Unicode scalar values.
/// Tokenizer that splits text into individual Unicode characters.
#[derive(Debug, Clone, Default)]
pub struct CharTokenizer {
    limits: TokenizeLimits,
}

impl CharTokenizer {
    /// Create a [`CharTokenizer`] with default [`TokenizeLimits`].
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

impl TokenizerI for CharTokenizer {
    fn tokenize(&self, text: &str) -> Result<Vec<String>> {
        self.limits.check_input_bytes(text)?;
        Ok(text.chars().map(|c| c.to_string()).collect())
    }

    fn span_tokenize(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        self.limits.check_input_bytes(text)?;
        Ok(text
            .char_indices()
            .map(|(start, ch)| (start, start + ch.len_utf8()))
            .collect())
    }
}

// DD:DQ-54 — Provide LineTokenizer with Discard, Keep, and DiscardEof blank-line policies.
/// Tokenizer that splits text into lines with configurable blank-line handling.
#[derive(Debug, Clone, Default)]
pub struct LineTokenizer {
    blanklines: Blanklines,
    limits: TokenizeLimits,
}

impl LineTokenizer {
    /// Create a [`LineTokenizer`] with [`Blanklines::Discard`] and default [`TokenizeLimits`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a [`LineTokenizer`] with an explicit [`Blanklines`] policy.
    pub fn with_blanklines(mut self, blanklines: Blanklines) -> Self {
        self.blanklines = blanklines;
        self
    }

    /// Override the active [`TokenizeLimits`].
    pub fn with_limits(mut self, limits: TokenizeLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Return the active [`Blanklines`] policy.
    pub fn blanklines(&self) -> Blanklines {
        self.blanklines
    }

    /// Borrow the active [`TokenizeLimits`].
    pub fn limits(&self) -> &TokenizeLimits {
        &self.limits
    }
}

fn split_line_spans(text: &str) -> Vec<(usize, usize)> {
    if text.is_empty() {
        return Vec::new();
    }

    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let mut line_start = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        match bytes[i] {
            b'\n' => {
                spans.push((line_start, i));
                i += 1;
                line_start = i;
            }
            b'\r' => {
                spans.push((line_start, i));
                if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                    i += 2;
                } else {
                    i += 1;
                }
                line_start = i;
            }
            _ => {
                i += 1;
            }
        }
    }

    if line_start < bytes.len() {
        spans.push((line_start, bytes.len()));
    }
    spans
}

impl TokenizerI for LineTokenizer {
    fn tokenize(&self, text: &str) -> Result<Vec<String>> {
        let spans = self.span_tokenize(text)?;
        Ok(spans
            .into_iter()
            .map(|(start, end)| text[start..end].to_owned())
            .collect())
    }

    fn span_tokenize(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        self.limits.check_input_bytes(text)?;
        let mut spans = split_line_spans(text);

        match self.blanklines {
            Blanklines::Discard => {
                spans.retain(|&(start, end)| !text[start..end].trim_end().is_empty());
            }
            Blanklines::Keep => {}
            Blanklines::DiscardEof => {
                if let Some(&(start, end)) = spans.last()
                    && text[start..end].trim().is_empty()
                {
                    spans.pop();
                }
            }
        }

        Ok(spans)
    }
}

// DD:DQ-54 — Provide line_tokenize convenience wrapper mirroring nltk.tokenize.line_tokenize.
/// Convenience function that tokenizes `text` into lines under `blanklines`.
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured limits,
/// or delegated operations fail.
pub fn line_tokenize(text: &str, blanklines: Blanklines) -> Result<Vec<String>> {
    LineTokenizer::new()
        .with_blanklines(blanklines)
        .tokenize(text)
}
