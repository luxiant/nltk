//! Text exploration, concordancing, distributional context indexing, token regex search,
//! trigram text generation, and TF-IDF collection scoring.
//!
//! Mirrors Python `nltk.text` ([`Text`], [`TextCollection`], [`ConcordanceIndex`],
//! [`ContextIndex`], [`TokenSearcher`]) using `Send + Sync` types, deterministic
//! `BTreeMap`/`BTreeSet` structures, and explicit `SplitMix64` seeding. Methods return values
//! directly without stdout or GUI plotting side effects (`dispersion_plot` and `plot` are omitted).
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_nlp::text::Text;
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let tokens: Vec<String> = ["the", "cat", "sat", "on", "the", "mat"].iter().map(|s| (*s).to_owned()).collect();
//! let text = Text::new(tokens)?;
//! assert_eq!(text.count("the"), 2);
//! let lines = text.concordance_list(&["cat"], 40, 10)?;
//! assert_eq!(lines.len(), 1);
//! # Ok(())
//! # }
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use nltk_resf_core::probability::{ConditionalFreqDist, FreqDist};
use nltk_resf_corpus::loaders::stopwords_with_finder;
use nltk_resf_infra::data::DataFinder;
use nltk_resf_infra::redos::{BoundedRegex, RedosLimits};
use nltk_resf_infra::{NltkError, Result};
use nltk_resf_text::collocations::BigramCollocationFinder;
use nltk_resf_text::metrics::association::BigramMeasure;
use nltk_resf_text::metrics::scores::f_measure;

use crate::limits::NlpLimits;
use crate::lm::{LanguageModel, MLE, padded_everygram_pipeline};

/// Default concordance line display width for [`ConcordanceIndex`].
pub const DEFAULT_CONCORDANCE_WIDTH: usize = 80;

/// Default concordance line display width for [`Text`].
pub const DEFAULT_TEXT_CONCORDANCE_WIDTH: usize = 79;

/// Default maximum concordance lines formatted by `format_concordance`.
pub const DEFAULT_CONCORDANCE_LINES: usize = 25;

/// Default number of similar words, common contexts, or collocations returned.
pub const DEFAULT_TEXT_TOP_N: usize = 20;

/// Default collocation window size for [`Text::collocation_list`].
pub const DEFAULT_TEXT_COLLOCATION_WINDOW: usize = 2;

/// Default generation length for [`Text::generate`].
pub const DEFAULT_TEXT_GENERATE_LENGTH: usize = 100;

/// Default deterministic seed for [`Text::generate`].
pub const DEFAULT_TEXT_GENERATE_SEED: u64 = 42;

/// Default line-wrap width for `tokenwrap`.
pub const DEFAULT_TOKENWRAP_WIDTH: usize = 70;

fn tokenwrap(tokens: &[String], separator: &str, width: usize) -> String {
    let joined = tokens.join(separator);
    if joined.is_empty() {
        return String::new();
    }
    let mut lines = Vec::new();
    let mut current = String::new();
    for word in joined.split_whitespace() {
        if current.is_empty() {
            current.push_str(word);
        } else if current.chars().count() + 1 + word.chars().count() <= width {
            current.push(' ');
            current.push_str(word);
        } else {
            lines.push(current);
            current = word.to_owned();
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }
    lines.join("\n")
}

fn cut_string_left(s: &str, width: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    let start = chars.len().saturating_sub(width);
    chars[start..].iter().collect()
}

fn cut_string_right(s: &str, width: usize) -> String {
    s.chars().take(width).collect()
}

// DD:DQ-117 — Expose 7-field ConcordanceLine matching Python nltk.text.ConcordanceLine.
/// Single concordance match with surrounding context tokens and formatted display strings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConcordanceLine {
    /// Tokens appearing immediately to the left of the query.
    pub left: Vec<String>,
    /// Matched surface query string.
    pub query: String,
    /// Tokens appearing immediately to the right of the query.
    pub right: Vec<String>,
    /// Zero-based token offset of the query start in the source text.
    pub offset: usize,
    /// Right-justified left context snippet for aligned concordance display.
    pub left_print: String,
    /// Left-aligned right context snippet for aligned concordance display.
    pub right_print: String,
    /// Full formatted WYSIWYG concordance line (`"{left_print} {query} {right_print}"`).
    pub line: String,
}

// DD:DQ-112 — Enforce NlpLimits::max_concordance_tokens on ConcordanceIndex construction.
// DD:DQ-117 — Deterministic BTreeMap-backed ConcordanceIndex without stdout printing.
/// Inverted offset index mapping normalized tokens to their occurrence positions in a document.
#[derive(Debug, Clone)]
pub struct ConcordanceIndex {
    tokens: Vec<String>,
    case_insensitive: bool,
    offsets: BTreeMap<String, Vec<usize>>,
}

impl ConcordanceIndex {
    /// Construct a case-sensitive [`ConcordanceIndex`] with default [`NlpLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(tokens: Vec<String>) -> Result<Self> {
        Self::with_options(tokens, false, &NlpLimits::default())
    }

    /// Construct a case-insensitive [`ConcordanceIndex`] with default [`NlpLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new_case_insensitive(tokens: Vec<String>) -> Result<Self> {
        Self::with_options(tokens, true, &NlpLimits::default())
    }

    /// Construct a [`ConcordanceIndex`] with explicit case folding and [`NlpLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_options(
        tokens: Vec<String>,
        case_insensitive: bool,
        limits: &NlpLimits,
    ) -> Result<Self> {
        limits.validate()?;
        if tokens.len() > limits.max_concordance_tokens {
            return Err(NltkError::invalid_argument(
                "tokens",
                format!(
                    "token count {} exceeds max_concordance_tokens limit {}",
                    tokens.len(),
                    limits.max_concordance_tokens
                ),
            ));
        }
        let mut offsets: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (idx, word) in tokens.iter().enumerate() {
            let key = if case_insensitive {
                word.to_lowercase()
            } else {
                word.clone()
            };
            offsets.entry(key).or_default().push(idx);
        }
        Ok(Self {
            tokens,
            case_insensitive,
            offsets,
        })
    }

    /// Return the indexed token sequence.
    #[must_use]
    pub fn tokens(&self) -> &[String] {
        &self.tokens
    }

    /// Return the sorted offsets where `word` appears in the indexed document.
    #[must_use]
    pub fn offsets(&self, word: &str) -> &[usize] {
        if self.case_insensitive {
            let key = word.to_lowercase();
            self.offsets.get(&key).map_or(&[], Vec::as_slice)
        } else {
            self.offsets.get(word).map_or(&[], Vec::as_slice)
        }
    }

    /// Find all concordance matches for a single word or multi-word `phrase` with line `width`.
    #[must_use]
    pub fn find_concordance(&self, phrase: &[&str], width: usize) -> Vec<ConcordanceLine> {
        if phrase.is_empty() {
            return Vec::new();
        }
        let phrase_str = phrase.join(" ");
        let phrase_len = phrase_str.chars().count();
        let half_width = width.saturating_sub(phrase_len).saturating_sub(2) / 2;
        let context = width / 4;

        let mut matched_offsets: Vec<usize> = self.offsets(phrase[0]).to_vec();
        for (idx, &w) in phrase[1..].iter().enumerate() {
            let shift = idx + 1;
            let next_set: BTreeSet<usize> = self
                .offsets(w)
                .iter()
                .filter_map(|&off| off.checked_sub(shift))
                .collect();
            matched_offsets.retain(|off| next_set.contains(off));
        }

        let mut results = Vec::with_capacity(matched_offsets.len());
        for i in matched_offsets {
            let end_query = (i + phrase.len()).min(self.tokens.len());
            let query_word = self.tokens[i..end_query].join(" ");
            let left_start = i.saturating_sub(context);
            let left_context = self.tokens[left_start..i].to_vec();
            let right_end = (i + context).min(self.tokens.len());
            let right_context = if end_query <= right_end {
                self.tokens[end_query..right_end].to_vec()
            } else {
                Vec::new()
            };

            let left_cut = cut_string_left(&left_context.join(" "), half_width);
            let pad = half_width.saturating_sub(left_cut.chars().count());
            let left_print = format!("{}{left_cut}", " ".repeat(pad));
            let right_print = cut_string_right(&right_context.join(" "), half_width);
            let line = format!("{left_print} {query_word} {right_print}");

            results.push(ConcordanceLine {
                left: left_context,
                query: query_word,
                right: right_context,
                offset: i,
                left_print,
                right_print,
                line,
            });
        }
        results
    }

    /// Format up to `lines` concordance matches into a pure string without console printing.
    #[must_use]
    pub fn format_concordance(&self, phrase: &[&str], width: usize, lines: usize) -> String {
        let matches = self.find_concordance(phrase, width);
        if matches.is_empty() {
            return "no matches".to_owned();
        }
        let shown = lines.min(matches.len());
        let mut out = Vec::with_capacity(shown + 1);
        out.push(format!("Displaying {shown} of {} matches:", matches.len()));
        for item in &matches[..shown] {
            out.push(item.line.clone());
        }
        out.join("\n")
    }
}

impl fmt::Display for ConcordanceIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<ConcordanceIndex for {} tokens ({} types)>",
            self.tokens.len(),
            self.offsets.len()
        )
    }
}

// DD:DQ-117 — Bidirectional deterministic ContextIndex with descending score / ascending word tie-breaking.
/// Bidirectional index between words and their `(left, right)` surrounding contexts.
#[derive(Debug, Clone)]
pub struct ContextIndex {
    tokens: Vec<String>,
    case_insensitive: bool,
    word_to_contexts: ConditionalFreqDist<String, (String, String)>,
    context_to_words: ConditionalFreqDist<(String, String), String>,
}

impl ContextIndex {
    /// Construct a [`ContextIndex`] using default `(left.lower(), right.lower())` contexts.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(tokens: Vec<String>) -> Result<Self> {
        Self::with_options(tokens, false, false, &NlpLimits::default())
    }

    /// Construct a [`ContextIndex`] with optional alphabetic filtering, case folding, and [`NlpLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_options(
        tokens: Vec<String>,
        alpha_only: bool,
        case_insensitive: bool,
        limits: &NlpLimits,
    ) -> Result<Self> {
        limits.validate()?;
        if tokens.len() > limits.max_concordance_tokens {
            return Err(NltkError::invalid_argument(
                "tokens",
                format!(
                    "token count {} exceeds max_concordance_tokens limit {}",
                    tokens.len(),
                    limits.max_concordance_tokens
                ),
            ));
        }
        let filtered: Vec<&str> = if alpha_only {
            tokens
                .iter()
                .map(String::as_str)
                .filter(|t| !t.is_empty() && t.chars().all(char::is_alphabetic))
                .collect()
        } else {
            tokens.iter().map(String::as_str).collect()
        };

        let mut word_to_contexts: ConditionalFreqDist<String, (String, String)> =
            ConditionalFreqDist::new();
        let mut context_to_words: ConditionalFreqDist<(String, String), String> =
            ConditionalFreqDist::new();

        for (i, &w) in filtered.iter().enumerate() {
            let left = if i == 0 {
                "*START*".to_owned()
            } else {
                filtered[i - 1].to_lowercase()
            };
            let right = if i + 1 == filtered.len() {
                "*END*".to_owned()
            } else {
                filtered[i + 1].to_lowercase()
            };
            let ctx = (left, right);
            let key = if case_insensitive {
                w.to_lowercase()
            } else {
                w.to_owned()
            };
            word_to_contexts.increment(key.clone(), ctx.clone())?;
            context_to_words.increment(ctx, key)?;
        }

        Ok(Self {
            tokens,
            case_insensitive,
            word_to_contexts,
            context_to_words,
        })
    }

    /// Return the original token sequence.
    #[must_use]
    pub fn tokens(&self) -> &[String] {
        &self.tokens
    }

    fn normalize_key(&self, word: &str) -> String {
        if self.case_insensitive {
            word.to_lowercase()
        } else {
            word.to_owned()
        }
    }

    /// Compute context F-measure similarity between `word` and every indexed word.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn word_similarity_dict(&self, word: &str) -> Result<BTreeMap<String, f64>> {
        let key = self.normalize_key(word);
        let word_contexts: BTreeSet<(String, String)> = self
            .word_to_contexts
            .get(&key)
            .map(|fd| fd.iter().map(|(c, _)| c.clone()).collect())
            .unwrap_or_default();

        let mut scores = BTreeMap::new();
        for w in self.word_to_contexts.conditions() {
            if let Some(w_fd) = self.word_to_contexts.get(w) {
                let w_contexts: BTreeSet<(String, String)> =
                    w_fd.iter().map(|(c, _)| c.clone()).collect();
                if let Some(score) = f_measure(&word_contexts, &w_contexts, 0.5)? {
                    scores.insert(w.clone(), score);
                }
            }
        }
        Ok(scores)
    }

    /// Return up to `n` distributionally similar words ranked by descending co-context score
    /// with ascending lexicographic tie-breaking.
    #[must_use]
    pub fn similar_words(&self, word: &str, n: usize) -> Vec<String> {
        let key = self.normalize_key(word);
        let Some(word_ctxs) = self.word_to_contexts.get(&key) else {
            return Vec::new();
        };
        let mut scores: BTreeMap<String, u64> = BTreeMap::new();
        for (ctx, _) in word_ctxs.iter() {
            if let Some(words_in_ctx) = self.context_to_words.get(ctx) {
                let target_count = words_in_ctx.count(&key);
                for (w, w_count) in words_in_ctx.iter() {
                    if w != &key {
                        *scores.entry(w.clone()).or_insert(0) += target_count * w_count;
                    }
                }
            }
        }
        let mut ranked: Vec<(String, u64)> = scores.into_iter().collect();
        ranked.sort_by(|(wa, sa), (wb, sb)| sb.cmp(sa).then_with(|| wa.cmp(wb)));
        ranked.into_iter().take(n).map(|(w, _)| w).collect()
    }

    /// Return a frequency distribution of contexts shared by all `words`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn common_contexts(
        &self,
        words: &[&str],
        fail_on_unknown: bool,
    ) -> Result<FreqDist<(String, String)>> {
        if words.is_empty() {
            return Ok(FreqDist::new());
        }
        let keys: Vec<String> = words.iter().map(|w| self.normalize_key(w)).collect();
        let mut context_sets: Vec<BTreeSet<(String, String)>> = Vec::with_capacity(keys.len());
        let mut missing = Vec::new();
        for k in &keys {
            let set: BTreeSet<(String, String)> = self
                .word_to_contexts
                .get(k)
                .map(|fd| fd.iter().map(|(c, _)| c.clone()).collect())
                .unwrap_or_default();
            if set.is_empty() {
                missing.push(k.as_str());
            }
            context_sets.push(set);
        }
        if !missing.is_empty() && fail_on_unknown {
            return Err(NltkError::domain(
                "text",
                format!("word(s) not found in context index: {}", missing.join(" ")),
            ));
        }

        let mut common = context_sets[0].clone();
        for set in &context_sets[1..] {
            common = common.intersection(set).cloned().collect();
        }
        if common.is_empty() {
            return Ok(FreqDist::new());
        }

        let mut fd = FreqDist::new();
        for k in &keys {
            if let Some(w_fd) = self.word_to_contexts.get(k) {
                for (ctx, _) in w_fd.iter() {
                    if common.contains(ctx) {
                        fd.increment(ctx.clone())?;
                    }
                }
            }
        }
        Ok(fd)
    }

    pub(crate) fn similar_by_shared_context_count(&self, word: &str, num: usize) -> Vec<String> {
        let key = self.normalize_key(word);
        let Some(target_fd) = self.word_to_contexts.get(&key) else {
            return Vec::new();
        };
        let target_ctxs: BTreeSet<&(String, String)> = target_fd.iter().map(|(c, _)| c).collect();
        let mut counts: Vec<(String, usize)> = Vec::new();
        for w in self.word_to_contexts.conditions() {
            if w == &key {
                continue;
            }
            if let Some(w_fd) = self.word_to_contexts.get(w) {
                let shared = w_fd.iter().filter(|(c, _)| target_ctxs.contains(c)).count();
                if shared > 0 {
                    counts.push((w.clone(), shared));
                }
            }
        }
        counts.sort_by(|(wa, ca), (wb, cb)| cb.cmp(ca).then_with(|| wa.cmp(wb)));
        counts.into_iter().take(num).map(|(w, _)| w).collect()
    }
}

fn preprocess_token_search_regex(regexp: &str) -> String {
    let mut out = String::with_capacity(regexp.len() * 2);
    let mut chars = regexp.chars().peekable();
    let mut escaped = false;
    while let Some(ch) = chars.next() {
        if ch.is_whitespace() && !escaped {
            continue;
        }
        if escaped {
            out.push('\\');
            out.push(ch);
            escaped = false;
            continue;
        }
        match ch {
            '\\' => {
                if chars.peek().is_none() {
                    out.push('\\');
                } else {
                    escaped = true;
                }
            }
            '<' => out.push_str("(?:<(?:"),
            '>' => out.push_str(")>)"),
            '.' => out.push_str("[^>]"),
            other => out.push(other),
        }
    }
    out
}

// DD:DQ-117 — ReDoS-safe BoundedRegex TokenSearcher supporting `<token>` regex syntax (CWE-1333).
/// Regular expression searcher over tokenized text using angle-bracket token syntax (`<.*><man>`).
#[derive(Debug, Clone)]
pub struct TokenSearcher {
    raw: String,
    redos_limits: RedosLimits,
}

impl TokenSearcher {
    /// Build a [`TokenSearcher`] from `tokens` using default [`RedosLimits`].
    #[must_use]
    pub fn new(tokens: &[String]) -> Self {
        Self::with_limits(tokens, RedosLimits::default())
    }

    /// Build a [`TokenSearcher`] from `tokens` with explicit [`RedosLimits`].
    #[must_use]
    pub fn with_limits(tokens: &[String], redos_limits: RedosLimits) -> Self {
        let mut raw = String::new();
        for tok in tokens {
            raw.push('<');
            raw.push_str(tok);
            raw.push('>');
        }
        Self { raw, redos_limits }
    }

    /// Find all non-overlapping token matches for `regexp` (for example `"<a>(<.*>)<man>"` or `"<.*><bro>"`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn findall(&self, regexp: &str) -> Result<Vec<Vec<String>>> {
        let compiled_src = preprocess_token_search_regex(regexp);
        let rx = BoundedRegex::new(&compiled_src, self.redos_limits)?;
        let spans = rx.find_all(&self.raw)?;

        let mut hits = Vec::with_capacity(spans.len());
        for (start, end) in spans {
            let full = &self.raw[start..end];
            let matched = match rx.capture_group(full, 1)? {
                Some(cap) => cap,
                None => full,
            };
            if !(matched.starts_with('<') && matched.ends_with('>')) {
                return Err(NltkError::invalid_argument(
                    "regexp",
                    "bad regexp for TokenSearcher::findall: match must align to `<...>` token boundaries",
                ));
            }
            let inner = &matched[1..matched.len() - 1];
            let tokens: Vec<String> = inner.split("><").map(str::to_owned).collect();
            hits.push(tokens);
        }
        Ok(hits)
    }
}

// DD:DQ-117 — Stateless Text wrapper with deterministic trigram generate and no GUI plotting.
// DD:rej:gui-and-plotting — Exclude Text::dispersion_plot and Text::plot.
/// High-level exploratory wrapper around a token sequence supporting concordance,
/// distributional similarity, collocations, regex search, and seeded trigram generation.
#[derive(Debug, Clone)]
pub struct Text {
    tokens: Vec<String>,
    name: String,
    limits: NlpLimits,
}

impl Text {
    /// Create a [`Text`] from `tokens`, inferring a display name matching Python NLTK's convention.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(tokens: Vec<String>) -> Result<Self> {
        Self::with_options(tokens, None, NlpLimits::default())
    }

    /// Create a [`Text`] with an explicit display `name`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn with_name(tokens: Vec<String>, name: impl Into<String>) -> Result<Self> {
        Self::with_options(tokens, Some(name.into()), NlpLimits::default())
    }

    /// Create a [`Text`] with optional `name` and explicit [`NlpLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_options(
        tokens: Vec<String>,
        name: Option<String>,
        limits: NlpLimits,
    ) -> Result<Self> {
        limits.validate()?;
        if tokens.len() > limits.max_concordance_tokens {
            return Err(NltkError::invalid_argument(
                "tokens",
                format!(
                    "token count {} exceeds max_concordance_tokens limit {}",
                    tokens.len(),
                    limits.max_concordance_tokens
                ),
            ));
        }
        let inferred_name = match name {
            Some(n) if !n.is_empty() => n,
            _ => {
                let head = &tokens[..tokens.len().min(20)];
                if let Some(end_idx) = head.iter().position(|t| t == "]") {
                    if end_idx > 1 {
                        head[1..end_idx].join(" ")
                    } else {
                        String::new()
                    }
                } else {
                    let preview = &tokens[..tokens.len().min(8)];
                    format!("{}...", preview.join(" "))
                }
            }
        };
        Ok(Self {
            tokens,
            name: inferred_name,
            limits,
        })
    }

    /// Return the text name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Return the underlying token slice.
    #[must_use]
    pub fn tokens(&self) -> &[String] {
        &self.tokens
    }

    /// Return the number of tokens.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Return `true` if the text contains no tokens.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Count exact occurrences of `word` in the text.
    #[must_use]
    pub fn count(&self, word: &str) -> usize {
        self.tokens.iter().filter(|t| t.as_str() == word).count()
    }

    /// Return the zero-based index of the first occurrence of `word`, if any.
    #[must_use]
    pub fn index(&self, word: &str) -> Option<usize> {
        self.tokens.iter().position(|t| t.as_str() == word)
    }

    /// Compute the token frequency distribution (`FreqDist<String>`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn vocab(&self) -> Result<FreqDist<String>> {
        let mut fd = FreqDist::new();
        for tok in &self.tokens {
            fd.increment(tok.clone())?;
        }
        Ok(fd)
    }

    /// Return up to `lines` case-insensitive [`ConcordanceLine`] matches for `phrase`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn concordance_list(
        &self,
        phrase: &[&str],
        width: usize,
        lines: usize,
    ) -> Result<Vec<ConcordanceLine>> {
        let idx = ConcordanceIndex::with_options(self.tokens.clone(), true, &self.limits)?;
        let mut list = idx.find_concordance(phrase, width);
        list.truncate(lines);
        Ok(list)
    }

    /// Format concordance lines for `phrase` into a string without console printing.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn format_concordance(
        &self,
        phrase: &[&str],
        width: usize,
        lines: usize,
    ) -> Result<String> {
        let idx = ConcordanceIndex::with_options(self.tokens.clone(), true, &self.limits)?;
        Ok(idx.format_concordance(phrase, width, lines))
    }

    /// Find up to `num` distributionally similar alphabetic words sharing contexts with `word`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn similar(&self, word: &str, num: usize) -> Result<Vec<String>> {
        let ci = ContextIndex::with_options(self.tokens.clone(), true, true, &self.limits)?;
        Ok(ci.similar_by_shared_context_count(word, num))
    }

    /// Find up to `num` most frequent contexts shared by all `words` (`fail_on_unknown = true`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn common_contexts(&self, words: &[&str], num: usize) -> Result<Vec<(String, String)>> {
        let ci = ContextIndex::with_options(self.tokens.clone(), false, true, &self.limits)?;
        let fd = ci.common_contexts(words, true)?;
        Ok(fd
            .most_common(Some(num))
            .into_iter()
            .map(|(ctx, _)| ctx.clone())
            .collect())
    }

    /// Discover top `num` bigram collocations scored by likelihood ratio, filtering out words
    /// shorter than 3 characters and optional lowercase `stopwords`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn collocation_list(
        &self,
        num: usize,
        window_size: usize,
        stopwords: Option<&BTreeSet<String>>,
    ) -> Result<Vec<(String, String)>> {
        let mut finder =
            BigramCollocationFinder::from_words_with_window(&self.tokens, window_size)?;
        finder.apply_freq_filter(2);
        finder.apply_word_filter(|w| {
            w.chars().count() < 3 || stopwords.is_some_and(|sw| sw.contains(&w.to_lowercase()))
        });
        finder.nbest(BigramMeasure::LikelihoodRatio, num)
    }

    /// Discover top `num` bigram collocations loading English stopwords through `finder`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn collocation_list_with_finder(
        &self,
        finder: &DataFinder,
        num: usize,
        window_size: usize,
    ) -> Result<Vec<(String, String)>> {
        let sw_reader = stopwords_with_finder(finder)?;
        let sw_set: BTreeSet<String> = sw_reader
            .words(Some(&["english"]))?
            .into_iter()
            .map(|w| w.to_lowercase())
            .collect();
        self.collocation_list(num, window_size, Some(&sw_set))
    }

    /// Format collocations separated by `"; "` and wrapped to 70 columns without console printing.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn format_collocations(
        &self,
        num: usize,
        window_size: usize,
        stopwords: Option<&BTreeSet<String>>,
    ) -> Result<String> {
        let pairs = self.collocation_list(num, window_size, stopwords)?;
        let strings: Vec<String> = pairs
            .into_iter()
            .map(|(w1, w2)| format!("{w1} {w2}"))
            .collect();
        Ok(tokenwrap(&strings, "; ", DEFAULT_TOKENWRAP_WIDTH))
    }

    /// Search tokens using [`TokenSearcher`] angle-bracket regular expression syntax.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn findall(&self, regexp: &str) -> Result<Vec<Vec<String>>> {
        let searcher = TokenSearcher::new(&self.tokens);
        searcher.findall(regexp)
    }

    /// Format [`Self::findall`] matches separated by `"; "` without console printing.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn format_findall(&self, regexp: &str) -> Result<String> {
        let hits = self.findall(regexp)?;
        let joined: Vec<String> = hits.into_iter().map(|h| h.join(" ")).collect();
        Ok(tokenwrap(&joined, "; ", DEFAULT_TOKENWRAP_WIDTH))
    }

    /// Generate `length` tokens from an offline trigram [`MLE`] language model trained on this text,
    /// seeded deterministically via `random_seed` (`SplitMix64`) with no stdout side effects.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn generate(
        &self,
        length: usize,
        text_seed: Option<&[&str]>,
        random_seed: u64,
    ) -> Result<String> {
        if length == 0 {
            return Err(NltkError::invalid_argument(
                "length",
                "generated text length must be greater than zero",
            ));
        }
        if length > self.limits.max_generate_tokens {
            return Err(NltkError::invalid_argument(
                "length",
                format!(
                    "requested generation length {length} exceeds max_generate_tokens limit {}",
                    self.limits.max_generate_tokens
                ),
            ));
        }
        if self.tokens.is_empty() {
            return Err(NltkError::domain(
                "text",
                "cannot generate text from an empty token sequence",
            ));
        }

        // Split into sentences offline on sentence-ending punctuation without requiring punkt_tab.
        let mut sents: Vec<Vec<&str>> = Vec::new();
        let mut cur: Vec<&str> = Vec::new();
        for tok in &self.tokens {
            cur.push(tok.as_str());
            if matches!(tok.as_str(), "." | "!" | "?") {
                sents.push(std::mem::take(&mut cur));
            }
        }
        if !cur.is_empty() {
            sents.push(cur);
        }

        let (train_data, vocab_tokens) = padded_everygram_pipeline(3, &sents)?;
        let mut model = MLE::with_options(3, None, None, self.limits)?;
        model.fit(&train_data, Some(&vocab_tokens))?;

        let mut generated = Vec::with_capacity(length);
        let mut seed = random_seed;
        let max_rounds = length.saturating_mul(16).max(32);
        for _ in 0..max_rounds {
            if generated.len() >= length {
                break;
            }
            let chunk = model.generate(length, text_seed, seed)?;
            for token in chunk {
                if token == "<s>" {
                    continue;
                }
                if token == "</s>" {
                    break;
                }
                generated.push(token);
                if generated.len() >= length {
                    break;
                }
            }
            seed = seed.wrapping_add(1);
        }

        let prefix = match text_seed {
            Some(ts) if !ts.is_empty() => format!("{} ", ts.join(" ")),
            _ => String::new(),
        };
        Ok(format!(
            "{prefix}{}",
            tokenwrap(&generated, " ", DEFAULT_TOKENWRAP_WIDTH)
        ))
    }
}

impl fmt::Display for Text {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<Text: {}>", self.name)
    }
}

// DD:DQ-117 — Collection of texts supporting TF, IDF, and TF-IDF with explicit zero-division validation.
/// A collection of tokenized texts supporting `tf`, `idf`, `tf_idf`, and concatenated [`Text`] analysis.
#[derive(Debug, Clone)]
pub struct TextCollection {
    texts: Vec<Vec<String>>,
    combined: Text,
}

impl TextCollection {
    /// Construct a [`TextCollection`] from a list of tokenized documents using default [`NlpLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(texts: Vec<Vec<String>>) -> Result<Self> {
        Self::with_limits(texts, NlpLimits::default())
    }

    /// Construct a [`TextCollection`] enforcing [`NlpLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_limits(texts: Vec<Vec<String>>, limits: NlpLimits) -> Result<Self> {
        let mut all_tokens = Vec::new();
        for doc in &texts {
            all_tokens.extend(doc.iter().cloned());
        }
        let combined = Text::with_options(all_tokens, None, limits)?;
        Ok(Self { texts, combined })
    }

    /// Return the component documents.
    #[must_use]
    pub fn texts(&self) -> &[Vec<String>] {
        &self.texts
    }

    /// Borrow the concatenated [`Text`] view across all documents.
    #[must_use]
    pub fn as_text(&self) -> &Text {
        &self.combined
    }

    /// Term frequency of `term` in `document` (`count(term) / document.len()`).
    ///
    /// Rejects empty `document` with [`NltkError::InvalidArgument`] to avoid division by zero.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn tf(&self, term: &str, document: &[String]) -> Result<f64> {
        if document.is_empty() {
            return Err(NltkError::invalid_argument(
                "document",
                "term frequency is undefined for an empty document",
            ));
        }
        let count = document.iter().filter(|w| w.as_str() == term).count();
        Ok((count as f64) / (document.len() as f64))
    }

    /// Inverse document frequency `ln(N / df(term))` (`0.0` if `term` never occurs).
    ///
    /// Rejects an empty document collection with [`NltkError::InvalidArgument`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn idf(&self, term: &str) -> Result<f64> {
        if self.texts.is_empty() {
            return Err(NltkError::invalid_argument(
                "texts",
                "IDF is undefined for an empty document collection",
            ));
        }
        let matches = self
            .texts
            .iter()
            .filter(|doc| doc.iter().any(|w| w.as_str() == term))
            .count();
        if matches == 0 {
            Ok(0.0)
        } else {
            Ok(((self.texts.len() as f64) / (matches as f64)).ln())
        }
    }

    /// Product `tf(term, document) * idf(term)`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn tf_idf(&self, term: &str, document: &[String]) -> Result<f64> {
        Ok(self.tf(term, document)? * self.idf(term)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn concordance_context_token_searcher_text_and_collection() {
        let tokens =
            toks("the cat sat on the mat . the dog sat on the rug . a brave man saw a wise man .");
        let text = Text::with_name(tokens.clone(), "sample").unwrap();
        assert_eq!(text.count("sat"), 2);
        assert_eq!(text.index("cat"), Some(1));
        assert_eq!(text.vocab().unwrap().count(&"the".to_owned()), 4);

        // ConcordanceIndex & Text::concordance_list / format_concordance.
        let conc = text.concordance_list(&["sat"], 60, 10).unwrap();
        assert_eq!(conc.len(), 2);
        assert_eq!(conc[0].offset, 2);
        let formatted = text.format_concordance(&["sat"], 60, 10).unwrap();
        assert!(formatted.starts_with("Displaying 2 of 2 matches:"));

        // ContextIndex similarity and common_contexts.
        let ci = ContextIndex::new(tokens.clone()).unwrap();
        let sim = ci.similar_words("cat", 5);
        assert_eq!(sim.first().map(String::as_str), Some("dog"));
        let common = ci.common_contexts(&["cat", "dog"], true).unwrap();
        assert!(common.count(&("the".to_owned(), "sat".to_owned())) > 0);
        assert!(ci.common_contexts(&["cat", "absent"], true).is_err());

        // TokenSearcher with capturing group and full match.
        let hits = text.findall("<a>(<.*>)<man>").unwrap();
        assert_eq!(
            hits,
            vec![vec!["brave".to_owned()], vec!["wise".to_owned()]]
        );
        let full_hits = text.findall("<the><.*><sat>").unwrap();
        assert_eq!(full_hits.len(), 2);

        // Deterministic seeded trigram generate.
        let g1 = text.generate(8, None, 42).unwrap();
        let g2 = text.generate(8, None, 42).unwrap();
        assert_eq!(g1, g2);
        assert!(!g1.is_empty());

        // TextCollection TF / IDF / TF-IDF and empty-document guard.
        let d1 = toks("apple banana apple");
        let d2 = toks("banana cherry");
        let coll = TextCollection::new(vec![d1.clone(), d2]).unwrap();
        assert!((coll.tf("apple", &d1).unwrap() - (2.0 / 3.0)).abs() < 1e-12);
        assert!((coll.idf("apple").unwrap() - 2.0_f64.ln()).abs() < 1e-12);
        assert_eq!(coll.idf("banana").unwrap(), 0.0);
        assert_eq!(coll.idf("unseen").unwrap(), 0.0);
        assert!(coll.tf("apple", &[]).is_err());
    }
}
