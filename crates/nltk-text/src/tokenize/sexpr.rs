//! S-expression tokenizer with explicit nesting-depth and strict-matching guards.

use nltk_resf_infra::error::{NltkError, Result};

use super::{TokenizeLimits, TokenizerI};

// DD:DQ-52 — Enforce TokenizeLimits::max_sexpr_depth and Domain errors on malformed S-expressions.
// DD:DQ-54 — Provide SExprTokenizer supporting multi-character parenthesis strings and strict mode.
/// Tokenizer that extracts top-level parenthesized S-expressions and whitespace-separated atoms.
#[derive(Debug, Clone)]
pub struct SExprTokenizer {
    open_paren: String,
    close_paren: String,
    strict: bool,
    limits: TokenizeLimits,
}

impl Default for SExprTokenizer {
    fn default() -> Self {
        Self {
            open_paren: "(".to_owned(),
            close_paren: ")".to_owned(),
            strict: true,
            limits: TokenizeLimits::default(),
        }
    }
}

impl SExprTokenizer {
    /// Create an [`SExprTokenizer`] using `"("` / `")"` with `strict = true`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an [`SExprTokenizer`] using custom non-empty open and close delimiter strings.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn with_parens(
        open_paren: impl Into<String>,
        close_paren: impl Into<String>,
    ) -> Result<Self> {
        let open_paren = open_paren.into();
        let close_paren = close_paren.into();
        if open_paren.is_empty() || close_paren.is_empty() {
            return Err(NltkError::invalid_argument(
                "parens",
                "open and close parenthesis delimiters must not be empty",
            ));
        }
        Ok(Self {
            open_paren,
            close_paren,
            strict: true,
            limits: TokenizeLimits::default(),
        })
    }

    /// Configure whether unmatched parentheses return an error (`true`) or are emitted (`false`).
    pub fn with_strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    /// Override the active [`TokenizeLimits`] (including `max_sexpr_depth`).
    pub fn with_limits(mut self, limits: TokenizeLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Borrow the open parenthesis delimiter string.
    pub fn open_paren(&self) -> &str {
        &self.open_paren
    }

    /// Borrow the close parenthesis delimiter string.
    pub fn close_paren(&self) -> &str {
        &self.close_paren
    }

    /// Return whether strict parenthesis matching is enabled.
    pub fn is_strict(&self) -> bool {
        self.strict
    }

    /// Borrow the active [`TokenizeLimits`].
    pub fn limits(&self) -> &TokenizeLimits {
        &self.limits
    }
}

fn push_whitespace_token_spans(slice: &str, base_offset: usize, out: &mut Vec<(usize, usize)>) {
    let mut start: Option<usize> = None;
    for (idx, ch) in slice.char_indices() {
        if ch.is_whitespace() {
            if let Some(s) = start.take() {
                out.push((base_offset + s, base_offset + idx));
            }
        } else if start.is_none() {
            start = Some(idx);
        }
    }
    if let Some(s) = start {
        out.push((base_offset + s, base_offset + slice.len()));
    }
}

impl TokenizerI for SExprTokenizer {
    fn tokenize(&self, text: &str) -> Result<Vec<String>> {
        let spans = self.span_tokenize(text)?;
        Ok(spans
            .into_iter()
            .map(|(start, end)| text[start..end].to_owned())
            .collect())
    }

    fn span_tokenize(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        self.limits.check_input_bytes(text)?;
        let open = self.open_paren.as_str();
        let close = self.close_paren.as_str();
        let same_delim = open == close;

        let mut spans = Vec::new();
        let mut pos = 0usize;
        let mut cursor = 0usize;
        let mut depth = 0usize;

        while cursor < text.len() {
            let rest = &text[cursor..];
            let matched_open = rest.starts_with(open);
            let matched_close = rest.starts_with(close);

            let is_open = if same_delim {
                matched_open && depth == 0
            } else if matched_open && matched_close {
                open.len() >= close.len()
            } else {
                matched_open
            };

            let is_close = if same_delim {
                matched_close && depth > 0
            } else if matched_open && matched_close {
                close.len() > open.len()
            } else {
                matched_close
            };

            if is_open {
                if depth == 0 {
                    push_whitespace_token_spans(&text[pos..cursor], pos, &mut spans);
                    pos = cursor;
                }
                depth += 1;
                if depth > self.limits.max_sexpr_depth {
                    return Err(NltkError::domain(
                        "tokenize",
                        format!(
                            "S-expression nesting depth {depth} exceeds max_sexpr_depth ({})",
                            self.limits.max_sexpr_depth
                        ),
                    ));
                }
                cursor += open.len();
            } else if is_close {
                if depth == 0 {
                    push_whitespace_token_spans(&text[pos..cursor], pos, &mut spans);
                    pos = cursor;
                    if self.strict {
                        return Err(NltkError::domain(
                            "tokenize",
                            format!("unmatched close parenthesis at byte {cursor}"),
                        ));
                    }
                    let end = cursor + close.len();
                    spans.push((pos, end));
                    pos = end;
                    cursor = end;
                } else {
                    depth -= 1;
                    let end = cursor + close.len();
                    if depth == 0 {
                        spans.push((pos, end));
                        pos = end;
                    }
                    cursor = end;
                }
            } else {
                // INVARIANT: `cursor < text.len()` guarantees at least one char remains.
                let ch = rest.chars().next().expect("non-empty remainder has a char");
                cursor += ch.len_utf8();
            }
        }

        if self.strict && depth > 0 {
            return Err(NltkError::domain(
                "tokenize",
                format!("unmatched open parenthesis starting at byte {pos}"),
            ));
        }

        if pos < text.len() {
            if depth > 0 {
                spans.push((pos, text.len()));
            } else {
                push_whitespace_token_spans(&text[pos..], pos, &mut spans);
            }
        }

        Ok(spans)
    }
}

// DD:DQ-54 — Provide sexpr_tokenize convenience wrapper mirroring nltk.tokenize.sexpr_tokenize.
/// Convenience function that tokenizes `text` into S-expressions using default settings.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
pub fn sexpr_tokenize(text: &str) -> Result<Vec<String>> {
    SExprTokenizer::new().tokenize(text)
}
