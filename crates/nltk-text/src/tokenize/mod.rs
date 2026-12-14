//! Tokenizers, UTF-8 span alignment, Punkt sentence boundary detection, and stateless
//! top-level `sent_tokenize` / `word_tokenize` entry points.
//!
//! Mirrors Python `nltk.tokenize` ([`TokenizerI`], [`NLTKWordTokenizer`],
//! [`TreebankWordTokenizer`], [`RegexpTokenizer`], [`TweetTokenizer`],
//! [`PunktSentenceTokenizer`]) while enforcing bounded input sizes ([`TokenizeLimits`]) and
//! eliminating implicit global caches and pickle model loading. Corpus-dependent tokenizers
//! (`TextTilingTokenizer` and `NISTTokenizer`) reside in `nltk_resf_nlp::tokenize`.
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_text::tokenize::{TreebankWordDetokenizer, TreebankWordTokenizer, TokenizerI};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let tokens = TreebankWordTokenizer::new().tokenize("Don't stop!")?;
//! assert_eq!(tokens, vec!["Do", "n't", "stop", "!"]);
//! let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
//! let detokenized = TreebankWordDetokenizer::new().detokenize(&refs)?;
//! assert_eq!(detokenized, "Don't stop!");
//! # Ok(())
//! # }
//! ```

pub mod casual;
pub mod legality;
pub mod mwe;
pub mod punkt;
pub mod regexp;
pub mod sexpr;
pub mod simple;
pub mod sonority;
pub mod toktok;
pub mod treebank;

#[cfg(test)]
mod tests;

use nltk_resf_infra::data::DataFinder;
use nltk_resf_infra::error::{NltkError, Result};
use nltk_resf_infra::redos::{BoundedRegex, RedosLimits};

pub use casual::{
    TweetTokenizer, TweetTokenizerConfig, casual_tokenize, reduce_lengthening, remove_handles,
};
pub use legality::{DEFAULT_LEGAL_FREQUENCY_THRESHOLD, LegalitySyllableTokenizer};
pub use mwe::MWETokenizer;
pub use punkt::{
    DEFAULT_PUNKT_ABBREV, DEFAULT_PUNKT_ABBREV_BACKOFF, DEFAULT_PUNKT_COLLOCATION,
    DEFAULT_PUNKT_IGNORE_ABBREV_PENALTY, DEFAULT_PUNKT_INCLUDE_ABBREV_COLLOCS,
    DEFAULT_PUNKT_INCLUDE_ALL_COLLOCS, DEFAULT_PUNKT_MIN_COLLOC_FREQ, DEFAULT_PUNKT_SENT_STARTER,
    MAX_PUNKT_LANGUAGE_LEN, ORTHO_BEG_LC, ORTHO_BEG_UC, ORTHO_LC, ORTHO_MID_LC, ORTHO_MID_UC,
    ORTHO_UC, ORTHO_UNK_LC, ORTHO_UNK_UC, PunktDecision, PunktDecoder, PunktLanguageVars,
    PunktParameters, PunktSentenceTokenizer, PunktTabFiles, PunktTrainConfig, PunktTrainer,
    format_debug_decision,
};
pub use regexp::{
    BlanklineTokenizer, RegexpTokenizer, WhitespaceTokenizer, WordPunctTokenizer,
    blankline_tokenize, regexp_tokenize, wordpunct_tokenize,
};
pub use sexpr::{SExprTokenizer, sexpr_tokenize};
pub use simple::{
    Blanklines, CharTokenizer, LineTokenizer, SpaceTokenizer, TabTokenizer, line_tokenize,
};
pub use sonority::{DEFAULT_MAX_SYLLABLE_TOKEN_LEN, SyllableTokenizer};
pub use toktok::ToktokTokenizer;
pub use treebank::{NLTKWordTokenizer, TreebankWordDetokenizer, TreebankWordTokenizer};

// DD:DQ-52 — Provide explicit default input byte and S-expression nesting limits.
/// Default maximum input byte length accepted by pure-Rust tokenizers (`1 MiB`).
pub const DEFAULT_MAX_TOKENIZE_INPUT_BYTES: usize = 1_048_576;
/// Default maximum S-expression nesting depth accepted by [`SExprTokenizer`] (`256`).
pub const DEFAULT_MAX_SEXPR_DEPTH: usize = 256;

// DD:DQ-16 — Provide Default and builder methods on TokenizeLimits.
// DD:DQ-52 — Guard pure-Rust tokenizers against oversized inputs and deep S-expression nesting.
/// Resource limits applied by pure-Rust tokenizers in `nltk_resf_text::tokenize`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenizeLimits {
    /// Maximum allowed UTF-8 input length in bytes.
    pub max_input_bytes: usize,
    /// Maximum allowed parenthesis nesting depth for [`SExprTokenizer`].
    pub max_sexpr_depth: usize,
}

impl Default for TokenizeLimits {
    fn default() -> Self {
        Self {
            max_input_bytes: DEFAULT_MAX_TOKENIZE_INPUT_BYTES,
            max_sexpr_depth: DEFAULT_MAX_SEXPR_DEPTH,
        }
    }
}

impl TokenizeLimits {
    /// Override the maximum input byte length.
    pub fn with_max_input_bytes(mut self, max_input_bytes: usize) -> Self {
        self.max_input_bytes = max_input_bytes;
        self
    }

    /// Override the maximum S-expression nesting depth.
    pub fn with_max_sexpr_depth(mut self, max_sexpr_depth: usize) -> Self {
        self.max_sexpr_depth = max_sexpr_depth;
        self
    }

    pub(crate) fn check_input_bytes(&self, text: &str) -> Result<()> {
        if text.len() > self.max_input_bytes {
            return Err(NltkError::invalid_argument(
                "text",
                format!(
                    "input byte length {} exceeds max_input_bytes ({})",
                    text.len(),
                    self.max_input_bytes
                ),
            ));
        }
        Ok(())
    }
}

// DD:F-1 — Preserve Python NLTK TokenizerI interface naming while enforcing Send + Sync.
// DD:DQ-53 — Define TokenizerI with UTF-8 byte spans and Unicode char-span conversion defaults.
/// Thread-safe processing interface for tokenizing a string into tokens and UTF-8 byte spans.
pub trait TokenizerI: Send + Sync {
    /// Return a tokenized vector of strings for `text`.
    fn tokenize(&self, text: &str) -> Result<Vec<String>>;

    /// Return UTF-8 byte-offset spans `(start, end)` for each token in `text`.
    ///
    /// Every returned `(start, end)` satisfies `start <= end <= text.len()` and lies on valid
    /// UTF-8 character boundaries so `&text[start..end]` never panics.
    fn span_tokenize(&self, text: &str) -> Result<Vec<(usize, usize)>>;

    /// Apply [`TokenizerI::tokenize`] to each sentence in `sentences`.
    fn tokenize_sents(&self, sentences: &[&str]) -> Result<Vec<Vec<String>>> {
        let mut out = Vec::with_capacity(sentences.len());
        for sent in sentences {
            out.push(self.tokenize(sent)?);
        }
        Ok(out)
    }

    /// Apply [`TokenizerI::span_tokenize`] to each sentence in `sentences`.
    fn span_tokenize_sents(&self, sentences: &[&str]) -> Result<Vec<Vec<(usize, usize)>>> {
        let mut out = Vec::with_capacity(sentences.len());
        for sent in sentences {
            out.push(self.span_tokenize(sent)?);
        }
        Ok(out)
    }

    /// Return Unicode scalar-value (codepoint) spans `(start_char, end_char)` for `text`.
    fn span_tokenize_chars(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        let byte_spans = self.span_tokenize(text)?;
        byte_spans_to_char_spans(text, &byte_spans)
    }
}

// DD:DQ-53 — Convert UTF-8 byte spans to Unicode scalar-value spans in O(n) with strict validation.
/// Convert UTF-8 byte-offset spans `(start, end)` into Unicode codepoint-offset spans.
///
/// Returns [`NltkError::InvalidArgument`] if any span has `start > end`, exceeds `text.len()`,
/// or falls inside a multi-byte UTF-8 character.
pub fn byte_spans_to_char_spans(
    text: &str,
    spans: &[(usize, usize)],
) -> Result<Vec<(usize, usize)>> {
    if spans.is_empty() {
        return Ok(Vec::new());
    }

    // Validate all spans upfront and check whether they are monotonically ordered.
    let mut is_monotonic = true;
    let mut prev_start = 0usize;
    for &(start, end) in spans {
        if start > end || end > text.len() {
            return Err(NltkError::invalid_argument(
                "spans",
                format!(
                    "span ({start}, {end}) is out of bounds for text of length {}",
                    text.len()
                ),
            ));
        }
        if !text.is_char_boundary(start) || !text.is_char_boundary(end) {
            return Err(NltkError::invalid_argument(
                "spans",
                format!("span ({start}, {end}) does not lie on valid UTF-8 character boundaries"),
            ));
        }
        if start < prev_start {
            is_monotonic = false;
        }
        prev_start = start;
    }

    // Build byte-offset -> char-index lookup table in a single O(n) pass.
    let mut char_byte_offsets: Vec<usize> = Vec::with_capacity(text.len() + 1);
    for (byte_idx, _) in text.char_indices() {
        char_byte_offsets.push(byte_idx);
    }
    char_byte_offsets.push(text.len());

    let mut out = Vec::with_capacity(spans.len());
    if is_monotonic {
        let mut cursor = 0usize;
        for &(start, end) in spans {
            while cursor < char_byte_offsets.len() && char_byte_offsets[cursor] < start {
                cursor += 1;
            }
            let start_char = cursor;
            let mut end_cursor = start_char;
            while end_cursor < char_byte_offsets.len() && char_byte_offsets[end_cursor] < end {
                end_cursor += 1;
            }
            out.push((start_char, end_cursor));
        }
    } else {
        for &(start, end) in spans {
            let start_char = char_byte_offsets.binary_search(&start).map_err(|_| {
                NltkError::invalid_argument(
                    "spans",
                    format!("byte offset {start} is not a valid UTF-8 character boundary"),
                )
            })?;
            let end_char = char_byte_offsets.binary_search(&end).map_err(|_| {
                NltkError::invalid_argument(
                    "spans",
                    format!("byte offset {end} is not a valid UTF-8 character boundary"),
                )
            })?;
            out.push((start_char, end_char));
        }
    }

    Ok(out)
}

// DD:DQ-53 — Align token strings sequentially to UTF-8 byte offsets in sentence.
/// Find sequential UTF-8 byte-offset spans `(start, end)` for `tokens` inside `sentence`.
///
/// Returns [`NltkError::InvalidArgument`] if any token cannot be found at or after the previous
/// token's end offset.
pub fn align_tokens(tokens: &[String], sentence: &str) -> Result<Vec<(usize, usize)>> {
    let mut point = 0usize;
    let mut offsets = Vec::with_capacity(tokens.len());

    for token in tokens {
        let rel = sentence[point..].find(token.as_str()).ok_or_else(|| {
            NltkError::invalid_argument(
                "tokens",
                format!(
                    "substring {:?} not found in source text at byte offset {point}",
                    token
                ),
            )
        })?;
        let start = point + rel;
        let end = start + token.len();
        point = end;
        offsets.push((start, end));
    }

    Ok(offsets)
}

// DD:DQ-53 — Provide string_span_tokenize mirroring nltk.tokenize.util.string_span_tokenize.
/// Return UTF-8 byte-offset spans by splitting `text` on every occurrence of non-empty `sep`.
pub fn string_span_tokenize(text: &str, sep: &str) -> Result<Vec<(usize, usize)>> {
    if sep.is_empty() {
        return Err(NltkError::invalid_argument(
            "sep",
            "token delimiter must not be empty",
        ));
    }

    let mut spans = Vec::new();
    let mut left = 0usize;
    loop {
        if let Some(rel) = text[left..].find(sep) {
            let right = left + rel;
            if right != 0 {
                spans.push((left, right));
            }
            left = right + sep.len();
        } else {
            if left != text.len() {
                spans.push((left, text.len()));
            }
            break;
        }
    }

    Ok(spans)
}

pub(crate) fn regexp_span_tokenize_with_regex(
    text: &str,
    regex: &BoundedRegex,
) -> Result<Vec<(usize, usize)>> {
    let matches = regex.find_all(text)?;
    let mut spans = Vec::with_capacity(matches.len() + 1);
    let mut left = 0usize;

    for (right, next) in matches {
        if right != left {
            spans.push((left, right));
        }
        left = next;
    }
    spans.push((left, text.len()));
    Ok(spans)
}

// DD:DQ-51 — Compile caller-supplied separator regex through BoundedRegex in regexp_span_tokenize.
// DD:DQ-53 — Provide regexp_span_tokenize mirroring nltk.tokenize.util.regexp_span_tokenize.
/// Return UTF-8 byte-offset spans by splitting `text` on matches of `pattern`.
pub fn regexp_span_tokenize(text: &str, pattern: &str) -> Result<Vec<(usize, usize)>> {
    let regex = BoundedRegex::new(pattern, RedosLimits::default())?;
    regexp_span_tokenize_with_regex(text, &regex)
}

// DD:DQ-53 — Provide spans_to_relative mirroring nltk.tokenize.util.spans_to_relative.
/// Convert monotonically ordered `(start, end)` spans into `(gap_from_prev_end, length)` tuples.
pub fn spans_to_relative(spans: &[(usize, usize)]) -> Result<Vec<(usize, usize)>> {
    let mut prev = 0usize;
    let mut out = Vec::with_capacity(spans.len());

    for &(left, right) in spans {
        if left > right {
            return Err(NltkError::invalid_argument(
                "spans",
                format!("invalid span ({left}, {right}): start exceeds end"),
            ));
        }
        if left < prev {
            return Err(NltkError::invalid_argument(
                "spans",
                format!("spans must be non-overlapping and sorted: {left} < {prev}"),
            ));
        }
        out.push((left - prev, right - left));
        prev = right;
    }

    Ok(out)
}

// ============================================================================
// Three-tier stateless sent_tokenize / word_tokenize / punkt_model_available
// ============================================================================

// DD:DQ-57 — Tier 1: reuse a preloaded PunktSentenceTokenizer without global caches.
/// Split `text` into sentences using a preloaded [`PunktSentenceTokenizer`].
pub fn sent_tokenize_with(text: &str, tokenizer: &PunktSentenceTokenizer) -> Result<Vec<String>> {
    tokenizer.tokenize(text)
}

// DD:DQ-57 — Tier 2: load a punkt_tab model from an explicit DataFinder and split sentences.
/// Split `text` into sentences by loading `punkt_tab` for `language` through `finder`.
pub fn sent_tokenize_with_finder(
    text: &str,
    language: &str,
    finder: &DataFinder,
) -> Result<Vec<String>> {
    let tokenizer = PunktSentenceTokenizer::load(finder, language)?;
    tokenizer.tokenize(text)
}

// DD:F-1 — Provide Python NLTK top-level sent_tokenize convenience signature without global cache.
// DD:DQ-57 — Tier 3: stateless DataFinder::from_env() convenience entry point for sent_tokenize.
/// Split `text` into sentences using `punkt_tab` for `language` discovered via
/// [`DataFinder::from_env`].
pub fn sent_tokenize(text: &str, language: &str) -> Result<Vec<String>> {
    let finder = DataFinder::from_env();
    sent_tokenize_with_finder(text, language, &finder)
}

// DD:DQ-57 — Tier 1: word-tokenize using a preloaded PunktSentenceTokenizer and NLTKWordTokenizer.
/// Tokenize `text` into words using [`NLTKWordTokenizer`], optionally segmenting sentences first
/// with `sent_tokenizer` when `preserve_line` is `false`.
pub fn word_tokenize_with(
    text: &str,
    sent_tokenizer: &PunktSentenceTokenizer,
    preserve_line: bool,
) -> Result<Vec<String>> {
    let word_tokenizer = NLTKWordTokenizer::new();
    if preserve_line {
        return word_tokenizer.tokenize(text);
    }

    let sentences = sent_tokenizer.tokenize(text)?;
    let mut tokens = Vec::new();
    for sent in sentences {
        tokens.extend(word_tokenizer.tokenize(&sent)?);
    }
    Ok(tokens)
}

// DD:DQ-57 — Tier 2: word-tokenize using an explicit DataFinder (skipping punkt_tab if preserve_line).
/// Tokenize `text` into words, loading `punkt_tab` for `language` through `finder` unless
/// `preserve_line` is `true`.
pub fn word_tokenize_with_finder(
    text: &str,
    language: &str,
    preserve_line: bool,
    finder: &DataFinder,
) -> Result<Vec<String>> {
    let word_tokenizer = NLTKWordTokenizer::new();
    if preserve_line {
        return word_tokenizer.tokenize(text);
    }

    let sentences = sent_tokenize_with_finder(text, language, finder)?;
    let mut tokens = Vec::new();
    for sent in sentences {
        tokens.extend(word_tokenizer.tokenize(&sent)?);
    }
    Ok(tokens)
}

// DD:F-1 — Provide Python NLTK top-level word_tokenize convenience signature without global cache.
// DD:DQ-57 — Tier 3: stateless word_tokenize supporting preserve_line without requiring punkt_tab.
/// Tokenize `text` into words using [`NLTKWordTokenizer`], loading `punkt_tab` for `language`
/// via [`DataFinder::from_env`] unless `preserve_line` is `true`.
pub fn word_tokenize(text: &str, language: &str, preserve_line: bool) -> Result<Vec<String>> {
    if preserve_line {
        return NLTKWordTokenizer::new().tokenize(text);
    }
    let finder = DataFinder::from_env();
    word_tokenize_with_finder(text, language, false, &finder)
}

// DD:DQ-56 — Report punkt_tab model availability via explicit DataFinder while propagating security errors.
/// Return whether the `punkt_tab` model for `language` is installed and valid under `finder`.
///
/// Missing models or missing model files return `Ok(false)`. Invalid language names, path
/// traversal attempts, archive violations, and malformed model files are propagated as `Err`.
pub fn punkt_model_available_with_finder(finder: &DataFinder, language: &str) -> Result<bool> {
    match PunktSentenceTokenizer::load(finder, language) {
        Ok(_) => Ok(true),
        Err(NltkError::Lookup { .. }) => Ok(false),
        Err(err) => Err(err),
    }
}

// DD:DQ-56 — Provide stateless punkt_model_available convenience wrapper using DataFinder::from_env().
/// Return whether the `punkt_tab` model for `language` is installed under [`DataFinder::from_env`].
pub fn punkt_model_available(language: &str) -> Result<bool> {
    let finder = DataFinder::from_env();
    punkt_model_available_with_finder(&finder, language)
}
