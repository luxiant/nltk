//! Unsupervised Punkt sentence boundary tokenizer (`PunktSentenceTokenizer`), parameters,
//! trainer, and non-pickle `punkt_tab` codec.

pub mod codec;
pub mod trainer;

use std::collections::{BTreeMap, BTreeSet};

use nltk_resf_infra::data::DataFinder;
use nltk_resf_infra::error::{NltkError, Result, SecurityErrorKind};

pub use codec::{PunktDecoder, PunktTabFiles};
pub use trainer::{
    DEFAULT_PUNKT_ABBREV, DEFAULT_PUNKT_ABBREV_BACKOFF, DEFAULT_PUNKT_COLLOCATION,
    DEFAULT_PUNKT_IGNORE_ABBREV_PENALTY, DEFAULT_PUNKT_INCLUDE_ABBREV_COLLOCS,
    DEFAULT_PUNKT_INCLUDE_ALL_COLLOCS, DEFAULT_PUNKT_MIN_COLLOC_FREQ, DEFAULT_PUNKT_SENT_STARTER,
    PunktTrainConfig, PunktTrainer,
};

use super::{TokenizeLimits, TokenizerI};

// DD:DQ-55 — Expose orthographic context bitflags matching upstream PunktParameters.
/// Orthographic context: beginning of a sentence with upper case (`1 << 1`).
pub const ORTHO_BEG_UC: u32 = 1 << 1;
/// Orthographic context: middle of a sentence with upper case (`1 << 2`).
pub const ORTHO_MID_UC: u32 = 1 << 2;
/// Orthographic context: unknown position in a sentence with upper case (`1 << 3`).
pub const ORTHO_UNK_UC: u32 = 1 << 3;
/// Orthographic context: beginning of a sentence with lower case (`1 << 4`).
pub const ORTHO_BEG_LC: u32 = 1 << 4;
/// Orthographic context: middle of a sentence with lower case (`1 << 5`).
pub const ORTHO_MID_LC: u32 = 1 << 5;
/// Orthographic context: unknown position in a sentence with lower case (`1 << 6`).
pub const ORTHO_UNK_LC: u32 = 1 << 6;
/// Combined uppercase orthographic mask (`ORTHO_BEG_UC | ORTHO_MID_UC | ORTHO_UNK_UC`).
pub const ORTHO_UC: u32 = ORTHO_BEG_UC | ORTHO_MID_UC | ORTHO_UNK_UC;
/// Combined lowercase orthographic mask (`ORTHO_BEG_LC | ORTHO_MID_LC | ORTHO_UNK_LC`).
pub const ORTHO_LC: u32 = ORTHO_BEG_LC | ORTHO_MID_LC | ORTHO_UNK_LC;

// DD:DQ-56 — Cap Punkt language identifier length prior to DataFinder path resolution.
/// Maximum allowed length in bytes for a `punkt_tab` language name (`64`).
pub const MAX_PUNKT_LANGUAGE_LEN: usize = 64;

const REASON_DEFAULT_DECISION: &str = "default decision";
const REASON_KNOWN_COLLOCATION: &str = "known collocation (both words)";
const REASON_ABBR_WITH_ORTHOGRAPHIC_HEURISTIC: &str = "abbreviation + orthographic heuristic";
const REASON_ABBR_WITH_SENTENCE_STARTER: &str = "abbreviation + frequent sentence starter";
const REASON_INITIAL_WITH_ORTHOGRAPHIC_HEURISTIC: &str = "initial + orthographic heuristic";
const REASON_NUMBER_WITH_ORTHOGRAPHIC_HEURISTIC: &str = "initial + orthographic heuristic";
const REASON_INITIAL_WITH_SPECIAL_ORTHOGRAPHIC_HEURISTIC: &str =
    "initial + special orthographic heuristic";

pub(crate) fn ortho_flag(context: &str, first_case: &str) -> u32 {
    match (context, first_case) {
        ("initial", "upper") => ORTHO_BEG_UC,
        ("internal", "upper") => ORTHO_MID_UC,
        ("unknown", "upper") => ORTHO_UNK_UC,
        ("initial", "lower") => ORTHO_BEG_LC,
        ("internal", "lower") => ORTHO_MID_LC,
        ("unknown", "lower") => ORTHO_UNK_LC,
        _ => 0,
    }
}

fn is_combining_or_decomposed_mark(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x0300..=0x036F // Combining Diacritical Marks
            | 0x1AB0..=0x1AFF // Combining Diacritical Marks Extended
            | 0x1DC0..=0x1DFF // Combining Diacritical Marks Supplement
            | 0x20D0..=0x20FF // Combining Diacritical Marks for Symbols
            | 0xFE20..=0xFE2F // Combining Half Marks
            | 0x1100..=0x11FF // Hangul Jamo (NFD decomposed Korean)
    )
}

fn is_bidi_or_zero_width(c: char) -> bool {
    matches!(
        c as u32,
        0x200B..=0x200F // ZWSP, ZWNJ, ZWJ, LRM, RLM
            | 0x202A..=0x202E // Bidi embeddings/overrides (including RLO)
            | 0x2066..=0x2069 // Bidi isolates
            | 0xFEFF // BOM / ZWNBSP
    )
}

fn is_windows_reserved_device_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    if matches!(
        upper.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) {
        return true;
    }
    if let Some(rest) = upper
        .strip_prefix("COM")
        .or_else(|| upper.strip_prefix("LPT"))
    {
        let mut chars = rest.chars();
        if let (Some(ch), None) = (chars.next(), chars.next()) {
            return matches!(ch, '1'..='9' | '\u{00B9}' | '\u{00B2}' | '\u{00B3}');
        }
    }
    false
}

// DD:DQ-56 — Pre-validate Punkt language names before any DataFinder lookup (CWE-22/59).
/// Validate that `language` is a single safe `punkt_tab` model directory name.
pub(crate) fn validate_punkt_language(language: &str) -> Result<()> {
    if language.is_empty() {
        return Err(NltkError::invalid_argument(
            "language",
            "Punkt language name must not be empty",
        ));
    }

    if language.len() > MAX_PUNKT_LANGUAGE_LEN {
        return Err(NltkError::security_violation(
            SecurityErrorKind::PathTraversal,
            format!(
                "Punkt language name length {} exceeds MAX_PUNKT_LANGUAGE_LEN ({MAX_PUNKT_LANGUAGE_LEN})",
                language.len()
            ),
        ));
    }

    if language.contains('/')
        || language.contains('\\')
        || language.contains("..")
        || language.contains('%')
        || language.chars().any(|c| {
            c.is_control() || is_bidi_or_zero_width(c) || is_combining_or_decomposed_mark(c)
        })
        || is_windows_reserved_device_name(language)
    {
        return Err(NltkError::security_violation(
            SecurityErrorKind::PathTraversal,
            "Punkt language name contains forbidden path traversal, control, or device sequence",
        ));
    }

    if !language
        .chars()
        .all(|c| c.is_alphanumeric() || c == '-' || c == '_')
    {
        return Err(NltkError::invalid_argument(
            "language",
            "Punkt language name may contain only alphanumeric characters, '-', or '_'",
        ));
    }

    Ok(())
}

// DD:F-3 — Store Punkt parameters in deterministic BTreeSet/BTreeMap collections.
// DD:DQ-55 — Provide Send + Sync PunktParameters for thread-safe sentence boundary detection.
/// Trained or loaded parameters used by [`PunktSentenceTokenizer`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PunktParameters {
    /// Known lowercase abbreviation types (without trailing period).
    pub abbrev_types: BTreeSet<String>,
    /// Known collocation bigrams `(word_before_period, next_word)` indicating non-breaks.
    pub collocations: BTreeSet<(String, String)>,
    /// Word types that frequently start sentences.
    pub sent_starters: BTreeSet<String>,
    /// Orthographic context bitmask (`ORTHO_*`) per normalized word type.
    pub ortho_context: BTreeMap<String, u32>,
}

impl PunktParameters {
    /// Create empty [`PunktParameters`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear all recorded abbreviations.
    pub fn clear_abbrevs(&mut self) {
        self.abbrev_types.clear();
    }

    /// Clear all recorded collocations.
    pub fn clear_collocations(&mut self) {
        self.collocations.clear();
    }

    /// Clear all recorded frequent sentence starters.
    pub fn clear_sent_starters(&mut self) {
        self.sent_starters.clear();
    }

    /// Clear all recorded orthographic contexts.
    pub fn clear_ortho_context(&mut self) {
        self.ortho_context.clear();
    }

    /// Bitwise-OR `flag` into the orthographic context entry for `typ`.
    pub fn add_ortho_context(&mut self, typ: &str, flag: u32) {
        *self.ortho_context.entry(typ.to_owned()).or_insert(0) |= flag;
    }

    /// Return deterministic debug labels describing the orthographic flags of `typ`.
    pub fn debug_ortho_context(&self, typ: &str) -> BTreeSet<&'static str> {
        let context = self.ortho_context.get(typ).copied().unwrap_or(0);
        let mut labels = BTreeSet::new();
        if (context & ORTHO_BEG_UC) != 0 {
            labels.insert("BEG-UC");
        }
        if (context & ORTHO_MID_UC) != 0 {
            labels.insert("MID-UC");
        }
        if (context & ORTHO_UNK_UC) != 0 {
            labels.insert("UNK-UC");
        }
        if (context & ORTHO_BEG_LC) != 0 {
            labels.insert("BEG-LC");
        }
        if (context & ORTHO_MID_LC) != 0 {
            labels.insert("MID-LC");
        }
        if (context & ORTHO_UNK_LC) != 0 {
            labels.insert("UNK-LC");
        }
        labels
    }
}

// DD:DQ-51 — Implement PunktLanguageVars scanning in pure Rust without lookahead regexes.
// DD:DQ-55 — Provide customizable sentence-ending and internal punctuation configuration.
/// Language-dependent punctuation rules for [`PunktSentenceTokenizer`] and [`PunktTrainer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PunktLanguageVars {
    /// Candidate sentence-ending characters (default: `['.', '?', '!']`).
    pub sent_end_chars: Vec<char>,
    /// Sentence-internal punctuation characters indicating an abbreviation (default: `",:;"`).
    pub internal_punctuation: String,
}

impl Default for PunktLanguageVars {
    fn default() -> Self {
        Self {
            sent_end_chars: vec!['.', '?', '!'],
            internal_punctuation: ",:;".to_owned(),
        }
    }
}

impl PunktLanguageVars {
    /// Create default [`PunktLanguageVars`] (`'.'`, `'?'`, `'!'` and `",:;"`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Override candidate sentence-ending characters.
    pub fn with_sent_end_chars(mut self, chars: Vec<char>) -> Self {
        self.sent_end_chars = chars;
        self
    }

    /// Override sentence-internal punctuation characters.
    pub fn with_internal_punctuation(mut self, internal_punctuation: impl Into<String>) -> Self {
        self.internal_punctuation = internal_punctuation.into();
        self
    }

    pub(crate) fn is_sent_end_char(&self, c: char) -> bool {
        self.sent_end_chars.contains(&c)
    }

    pub(crate) fn is_non_word_char(&self, c: char) -> bool {
        matches!(
            c,
            ')' | '"'
                | ';'
                | '}'
                | ']'
                | '*'
                | ':'
                | '@'
                | '\''
                | '('
                | '{'
                | '['
                | '\u{2018}'
                | '\u{2019}'
                | '\u{201C}'
                | '\u{201D}'
                | '\u{00AB}'
                | '\u{00BB}'
        ) || (c != '.' && self.is_sent_end_char(c))
    }

    fn is_word_start(c: char) -> bool {
        !matches!(
            c,
            '(' | '"'
                | '`'
                | '{'
                | '['
                | ':'
                | ';'
                | '&'
                | '#'
                | '*'
                | '@'
                | ')'
                | '}'
                | ']'
                | '-'
                | ','
        )
    }

    /// Match `(?:\-{2,}|\.{2,}|(?:\.\s){2,}\.)` at the start of `s`, returning matched byte length.
    fn match_multi_char_punct(s: &str) -> Option<usize> {
        let bytes = s.as_bytes();
        if bytes.len() >= 2 && bytes[0] == b'-' && bytes[1] == b'-' {
            let mut end = 2;
            while end < bytes.len() && bytes[end] == b'-' {
                end += 1;
            }
            return Some(end);
        }
        if bytes.len() >= 2 && bytes[0] == b'.' && bytes[1] == b'.' {
            let mut end = 2;
            while end < bytes.len() && bytes[end] == b'.' {
                end += 1;
            }
            return Some(end);
        }
        if bytes.first() == Some(&b'.') {
            // Match `(?:\.\s){2,}\.` (greedy count of `. <single ws>` >= 2 followed by `.`).
            let mut cursor = 0usize;
            let mut pairs = 0usize;
            let mut best: Option<usize> = None;
            while cursor < s.len() && s.as_bytes()[cursor] == b'.' {
                let after_dot = cursor + 1;
                if pairs >= 2 {
                    best = Some(after_dot);
                }
                if after_dot < s.len()
                    && let Some(ws_ch) = s[after_dot..].chars().next()
                    && ws_ch.is_whitespace()
                {
                    cursor = after_dot + ws_ch.len_utf8();
                    pairs += 1;
                    continue;
                }
                break;
            }
            if best.is_some() {
                return best;
            }
        }
        None
    }

    /// Tokenize a string splitting off punctuation other than periods (mirrors upstream
    /// `PunktLanguageVars.word_tokenize`).
    pub fn word_tokenize(&self, s: &str) -> Vec<String> {
        let mut tokens = Vec::new();
        let mut pos = 0usize;

        while pos < s.len() {
            let rest = &s[pos..];
            let Some(ch) = rest.chars().next() else {
                break;
            };
            if ch.is_whitespace() {
                pos += ch.len_utf8();
                continue;
            }

            if let Some(len) = Self::match_multi_char_punct(rest) {
                tokens.push(rest[..len].to_owned());
                pos += len;
                continue;
            }

            if Self::is_word_start(ch) {
                let mut end = pos + ch.len_utf8();
                while end < s.len() {
                    let tail = &s[end..];
                    let Some(next_ch) = tail.chars().next() else {
                        break;
                    };
                    if next_ch.is_whitespace()
                        || self.is_non_word_char(next_ch)
                        || Self::match_multi_char_punct(tail).is_some()
                    {
                        break;
                    }
                    if next_ch == ',' {
                        let after_comma = &tail[1..];
                        let comma_ends_word = match after_comma.chars().next() {
                            None => true,
                            Some(ac) => {
                                ac.is_whitespace()
                                    || self.is_non_word_char(ac)
                                    || Self::match_multi_char_punct(after_comma).is_some()
                            }
                        };
                        if comma_ends_word {
                            break;
                        }
                    }
                    end += next_ch.len_utf8();
                }
                tokens.push(s[pos..end].to_owned());
                pos = end;
            } else {
                let end = pos + ch.len_utf8();
                tokens.push(s[pos..end].to_owned());
                pos = end;
            }
        }

        tokens
    }

    /// Match `["')\]}\u2018\u2019\u201c\u201d\xab\xbb]+?(?:\s+|(?=--)|$)` at the start of `s`.
    ///
    /// Returns `Some((trimmed_end, full_end))` where `trimmed_end` excludes trailing whitespace
    /// and `full_end` includes trailing whitespace.
    fn match_boundary_realignment(s: &str) -> Option<(usize, usize)> {
        let mut cursor = 0usize;
        let mut saw_closing = false;

        while cursor < s.len() {
            let rest = &s[cursor..];
            let ch = rest.chars().next()?;
            if !is_realignment_closing_char(ch) {
                return None;
            }
            saw_closing = true;
            cursor += ch.len_utf8();

            let after = &s[cursor..];
            if after.is_empty() || after.starts_with("--") {
                return Some((cursor, cursor));
            }
            if let Some(next_ch) = after.chars().next()
                && next_ch.is_whitespace()
            {
                let mut ws_end = cursor;
                for w in after.chars() {
                    if w.is_whitespace() {
                        ws_end += w.len_utf8();
                    } else {
                        break;
                    }
                }
                return Some((cursor, ws_end));
            }
        }

        if saw_closing {
            Some((cursor, cursor))
        } else {
            None
        }
    }
}

fn is_realignment_closing_char(c: char) -> bool {
    matches!(
        c,
        '"' | '\''
            | ')'
            | ']'
            | '}'
            | '\u{2018}'
            | '\u{2019}'
            | '\u{201C}'
            | '\u{201D}'
            | '\u{00AB}'
            | '\u{00BB}'
    )
}

pub(crate) fn is_non_punct_type(typ: &str) -> bool {
    typ.chars()
        .any(|c| (c.is_alphanumeric() || c == '_') && !c.is_numeric())
}

fn is_numeric_token(lower_tok: &str) -> bool {
    let bytes = lower_tok.as_bytes();
    let mut i = 0usize;
    if i < bytes.len() && bytes[i] == b'-' {
        i += 1;
    }
    if i < bytes.len() && (bytes[i] == b'.' || bytes[i] == b',') {
        i += 1;
    }
    if i >= bytes.len() {
        return false;
    }
    let rest = &lower_tok[i..];
    let mut chars = rest.chars();
    let Some(first_digit) = chars.next() else {
        return false;
    };
    if !first_digit.is_numeric() {
        return false;
    }
    for ch in chars {
        if !(ch.is_numeric() || matches!(ch, ',' | '.' | '-')) {
            return false;
        }
    }
    true
}

#[derive(Debug, Clone)]
pub(crate) struct PunktToken {
    pub(crate) tok: String,
    pub(crate) typ: String,
    pub(crate) period_final: bool,
    pub(crate) parastart: bool,
    pub(crate) linestart: bool,
    pub(crate) sentbreak: bool,
    pub(crate) abbr: bool,
    pub(crate) ellipsis: bool,
}

impl PunktToken {
    pub(crate) fn new(tok: String, parastart: bool, linestart: bool) -> Self {
        let period_final = tok.ends_with('.');
        let lower = tok.to_lowercase();
        let typ = if is_numeric_token(&lower) {
            "##number##".to_owned()
        } else {
            lower
        };
        Self {
            tok,
            typ,
            period_final,
            parastart,
            linestart,
            sentbreak: false,
            abbr: false,
            ellipsis: false,
        }
    }

    pub(crate) fn type_no_period(&self) -> &str {
        if self.typ.len() > 1 && self.typ.ends_with('.') {
            &self.typ[..self.typ.len() - 1]
        } else {
            &self.typ
        }
    }

    pub(crate) fn type_no_sentperiod(&self) -> &str {
        if self.sentbreak {
            self.type_no_period()
        } else {
            &self.typ
        }
    }

    pub(crate) fn first_upper(&self) -> bool {
        self.tok.chars().next().is_some_and(char::is_uppercase)
    }

    pub(crate) fn first_lower(&self) -> bool {
        self.tok.chars().next().is_some_and(char::is_lowercase)
    }

    pub(crate) fn first_case(&self) -> &'static str {
        if self.first_lower() {
            "lower"
        } else if self.first_upper() {
            "upper"
        } else {
            "none"
        }
    }

    pub(crate) fn is_ellipsis_tok(&self) -> bool {
        self.tok.len() >= 2 && self.tok.bytes().all(|b| b == b'.')
    }

    pub(crate) fn is_number(&self) -> bool {
        self.typ.starts_with("##number##")
    }

    pub(crate) fn is_initial(&self) -> bool {
        let mut chars = self.tok.chars();
        match (chars.next(), chars.next(), chars.next()) {
            (Some(c), Some('.'), None) => (c.is_alphanumeric() || c == '_') && !c.is_numeric(),
            _ => false,
        }
    }

    pub(crate) fn is_alpha(&self) -> bool {
        !self.tok.is_empty()
            && self
                .tok
                .chars()
                .all(|c| (c.is_alphanumeric() || c == '_') && !c.is_numeric())
    }

    pub(crate) fn is_non_punct(&self) -> bool {
        is_non_punct_type(&self.typ)
    }
}

pub(crate) fn tokenize_words_for_punkt(
    lang_vars: &PunktLanguageVars,
    plaintext: &str,
) -> Vec<PunktToken> {
    let mut out = Vec::new();
    let mut parastart = false;

    for line in plaintext.split('\n') {
        if !line.trim().is_empty() {
            let line_toks = lang_vars.word_tokenize(line);
            let mut iter = line_toks.into_iter();
            if let Some(first) = iter.next() {
                out.push(PunktToken::new(first, parastart, true));
                parastart = false;
                for tok in iter {
                    out.push(PunktToken::new(tok, false, false));
                }
            }
        } else {
            parastart = true;
        }
    }

    out
}

pub(crate) fn annotate_first_pass(
    tokens: &mut [PunktToken],
    lang_vars: &PunktLanguageVars,
    params: &PunktParameters,
) {
    for tok in tokens {
        let single_sent_end = {
            let mut chars = tok.tok.chars();
            matches!((chars.next(), chars.next()), (Some(c), None) if lang_vars.is_sent_end_char(c))
        };

        if single_sent_end {
            tok.sentbreak = true;
        } else if tok.is_ellipsis_tok() {
            tok.ellipsis = true;
        } else if tok.period_final && !tok.tok.ends_with("..") {
            let stem_lower = tok.tok[..tok.tok.len() - 1].to_lowercase();
            let hyphen_tail = stem_lower.rsplit('-').next().unwrap_or(&stem_lower);
            if params.abbrev_types.contains(&stem_lower)
                || params.abbrev_types.contains(hyphen_tail)
            {
                tok.abbr = true;
            } else {
                tok.sentbreak = true;
            }
        }
    }
}

#[derive(Debug, Clone)]
struct PeriodMatch {
    start: usize,
    end: usize,
    after_tok_end: usize,
    next_tok_start: Option<usize>,
}

/// Diagnostic record produced by [`PunktSentenceTokenizer::debug_decisions`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PunktDecision {
    /// Byte offset of the candidate period/sentence-end character.
    pub period_index: usize,
    /// Local decision context snippet.
    pub text: String,
    /// Normalized first token type.
    pub type1: String,
    /// Normalized following token type.
    pub type2: String,
    /// Whether `type1` was marked as an abbreviation.
    pub type1_in_abbrs: bool,
    /// Whether `type1` matched the initial heuristic.
    pub type1_is_initial: bool,
    /// Whether `type2` is in `sent_starters`.
    pub type2_is_sent_starter: bool,
    /// Result of orthographic heuristic on `type2` (`Some(true)`, `Some(false)`, or `None` for unknown).
    pub type2_ortho_heuristic: Option<bool>,
    /// Recorded orthographic context labels for `type2`.
    pub type2_ortho_contexts: BTreeSet<&'static str>,
    /// Whether `(type1, type2)` is a known collocation.
    pub collocation: bool,
    /// Explanation string for the classification decision.
    pub reason: &'static str,
    /// Final sentence-break decision.
    pub break_decision: bool,
}

/// Format a [`PunktDecision`] into a readable multi-line diagnostic report.
pub fn format_debug_decision(d: &PunktDecision) -> String {
    let ortho_str = match d.type2_ortho_heuristic {
        Some(true) => "True",
        Some(false) => "False",
        None => "unknown",
    };
    format!(
        "Text: {:?} (at offset {})\nSentence break? {} ({})\nCollocation? {}\n{:?}:\n    known abbreviation: {}\n    is initial: {}\n{:?}:\n    known sentence starter: {}\n    orthographic heuristic suggests is a sentence starter? {}\n    orthographic contexts in training: {:?}\n",
        d.text,
        d.period_index,
        d.break_decision,
        d.reason,
        d.collocation,
        d.type1,
        d.type1_in_abbrs,
        d.type1_is_initial,
        d.type2,
        d.type2_is_sent_starter,
        ortho_str,
        d.type2_ortho_contexts
    )
}

// DD:DQ-51 — Implement PunktSentenceTokenizer without backtracking regular expressions.
// DD:DQ-55 — Implement Kiss & Strunk (2006) Punkt sentence boundary detection with Send + Sync.
// DD:DQ-56 — Support loading punkt_tab models via DataFinder and PunktDecoder without pickle.
/// Unsupervised multilingual sentence tokenizer using the Punkt algorithm (Kiss & Strunk, 2006).
#[derive(Debug, Clone, Default)]
pub struct PunktSentenceTokenizer {
    params: PunktParameters,
    lang_vars: PunktLanguageVars,
    limits: TokenizeLimits,
}

impl PunktSentenceTokenizer {
    /// Create a [`PunktSentenceTokenizer`] with empty parameters and default [`PunktLanguageVars`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a [`PunktSentenceTokenizer`] from pre-trained or decoded [`PunktParameters`].
    pub fn from_parameters(params: PunktParameters) -> Self {
        Self {
            params,
            lang_vars: PunktLanguageVars::default(),
            limits: TokenizeLimits::default(),
        }
    }

    /// Train a [`PunktSentenceTokenizer`] directly on `train_text` using default training settings.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn train(train_text: &str) -> Result<Self> {
        let mut trainer = PunktTrainer::new();
        trainer.train(train_text, true)?;
        Ok(Self::from_parameters(trainer.get_params()))
    }

    /// Load a non-pickle `punkt_tab` model for `language` through `finder`.
    ///
    /// Pre-validates `language` before invoking `finder` to block path traversal, control
    /// characters, combining marks, and Windows device names.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn load(finder: &DataFinder, language: &str) -> Result<Self> {
        let params = codec::load_punkt_params_from_finder(finder, language)?;
        Ok(Self::from_parameters(params))
    }

    /// Override the active [`PunktLanguageVars`].
    pub fn with_lang_vars(mut self, lang_vars: PunktLanguageVars) -> Self {
        self.lang_vars = lang_vars;
        self
    }

    /// Override the active [`TokenizeLimits`].
    pub fn with_limits(mut self, limits: TokenizeLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Borrow the active [`PunktParameters`].
    pub fn params(&self) -> &PunktParameters {
        &self.params
    }

    /// Borrow the active [`PunktLanguageVars`].
    pub fn lang_vars(&self) -> &PunktLanguageVars {
        &self.lang_vars
    }

    /// Borrow the active [`TokenizeLimits`].
    pub fn limits(&self) -> &TokenizeLimits {
        &self.limits
    }

    /// Split `text` into sentences with configurable `realign_boundaries`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn sentences_from_text(&self, text: &str, realign_boundaries: bool) -> Result<Vec<String>> {
        let spans = self.span_sentences_from_text(text, realign_boundaries)?;
        Ok(spans
            .into_iter()
            .map(|(s, e)| text[s..e].to_owned())
            .collect())
    }

    /// Return UTF-8 byte spans `(start, end)` of sentences in `text`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn span_sentences_from_text(
        &self,
        text: &str,
        realign_boundaries: bool,
    ) -> Result<Vec<(usize, usize)>> {
        self.limits.check_input_bytes(text)?;
        let slices = self.slices_from_text(text);
        if realign_boundaries {
            Ok(self.realign_boundaries(text, &slices))
        } else {
            Ok(slices)
        }
    }

    /// Return `true` if `text` contains at least one internal sentence break.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn text_contains_sentbreak(&self, text: &str) -> Result<bool> {
        self.limits.check_input_bytes(text)?;
        Ok(self.text_contains_sentbreak_unchecked(text))
    }

    /// Return diagnostic decision records for every candidate sentence boundary in `text`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn debug_decisions(&self, text: &str) -> Result<Vec<PunktDecision>> {
        self.limits.check_input_bytes(text)?;
        let mut out = Vec::new();
        for (m, context) in self.match_potential_end_contexts(text) {
            let mut tokens = tokenize_words_for_punkt(&self.lang_vars, &context);
            annotate_first_pass(&mut tokens, &self.lang_vars, &self.params);
            let mut start_idx = 0usize;
            while start_idx < tokens.len()
                && !tokens[start_idx]
                    .tok
                    .chars()
                    .last()
                    .is_some_and(|c| self.lang_vars.is_sent_end_char(c))
            {
                start_idx += 1;
            }
            if start_idx + 1 >= tokens.len() {
                continue;
            }

            let mut tok1 = tokens[start_idx].clone();
            let tok2 = tokens[start_idx + 1].clone();
            let reason = self
                .second_pass_annotation(&mut tok1, &tok2)
                .unwrap_or(REASON_DEFAULT_DECISION);

            let t1_no_sent = tok1.type_no_sentperiod().to_owned();
            let t2_no_sent = tok2.type_no_sentperiod().to_owned();

            out.push(PunktDecision {
                period_index: m.start,
                text: context,
                type1: tok1.typ.clone(),
                type2: tok2.typ.clone(),
                type1_in_abbrs: tok1.abbr,
                type1_is_initial: tok1.is_initial(),
                type2_is_sent_starter: self.params.sent_starters.contains(&t2_no_sent),
                type2_ortho_heuristic: self.ortho_heuristic(&tok2),
                type2_ortho_contexts: self.params.debug_ortho_context(&t2_no_sent),
                collocation: self.params.collocations.contains(&(t1_no_sent, t2_no_sent)),
                reason,
                break_decision: tok1.sentbreak,
            });
        }
        Ok(out)
    }

    fn text_contains_sentbreak_unchecked(&self, text: &str) -> bool {
        let tokens = self.annotate_tokens(tokenize_words_for_punkt(&self.lang_vars, text));
        let mut found = false;
        for tok in tokens {
            if found {
                return true;
            }
            if tok.sentbreak {
                found = true;
            }
        }
        false
    }

    fn annotate_tokens(&self, mut tokens: Vec<PunktToken>) -> Vec<PunktToken> {
        annotate_first_pass(&mut tokens, &self.lang_vars, &self.params);
        for i in 0..tokens.len().saturating_sub(1) {
            let next_tok = tokens[i + 1].clone();
            self.second_pass_annotation(&mut tokens[i], &next_tok);
        }
        tokens
    }

    fn find_period_matches(&self, text: &str) -> Vec<PeriodMatch> {
        let mut matches = Vec::new();
        for (start, ch) in text.char_indices() {
            if !self.lang_vars.is_sent_end_char(ch) {
                continue;
            }
            let end = start + ch.len_utf8();
            let rest = &text[end..];
            let Some(next_ch) = rest.chars().next() else {
                continue;
            };

            if self.lang_vars.is_non_word_char(next_ch) {
                matches.push(PeriodMatch {
                    start,
                    end,
                    after_tok_end: end + next_ch.len_utf8(),
                    next_tok_start: None,
                });
            } else if next_ch.is_whitespace() {
                let mut ws_len = 0usize;
                for wc in rest.chars() {
                    if wc.is_whitespace() {
                        ws_len += wc.len_utf8();
                    } else {
                        break;
                    }
                }
                let after_ws = &rest[ws_len..];
                if !after_ws.is_empty() {
                    let mut tok_len = 0usize;
                    for tc in after_ws.chars() {
                        if tc.is_whitespace() {
                            break;
                        }
                        tok_len += tc.len_utf8();
                    }
                    matches.push(PeriodMatch {
                        start,
                        end,
                        after_tok_end: end + ws_len + tok_len,
                        next_tok_start: Some(end + ws_len),
                    });
                }
            }
        }
        matches
    }

    fn last_whitespace_offset(slice: &str) -> usize {
        for (idx, ch) in slice.char_indices().rev() {
            if matches!(ch, ' ' | '\t' | '\n' | '\r' | '\x0B' | '\x0C') {
                return idx;
            }
        }
        0
    }

    fn match_potential_end_contexts(&self, text: &str) -> Vec<(PeriodMatch, String)> {
        let period_matches = self.find_period_matches(text);
        let mut out = Vec::new();
        let mut prev_slice_start = 0usize;
        let mut prev_slice_stop = 0usize;
        let mut prev_match: Option<PeriodMatch> = None;

        for m in period_matches {
            let before_text = &text[prev_slice_stop..m.start];
            let last_ws = Self::last_whitespace_offset(before_text);
            let word_start = if last_ws > 0 {
                // `last_ws` points at an ASCII whitespace byte (len 1).
                prev_slice_stop + last_ws + 1
            } else {
                prev_slice_start
            };
            let cur_slice_start = word_start;
            let cur_slice_stop = m.start;

            if let Some(pm) = prev_match.take()
                && prev_slice_stop <= cur_slice_start
            {
                let mut ctx = String::with_capacity(
                    (prev_slice_stop - prev_slice_start) + (pm.after_tok_end - pm.start),
                );
                ctx.push_str(&text[prev_slice_start..prev_slice_stop]);
                ctx.push_str(&text[pm.start..pm.after_tok_end]);
                out.push((pm, ctx));
            }

            prev_match = Some(m);
            prev_slice_start = cur_slice_start;
            prev_slice_stop = cur_slice_stop;
        }

        if let Some(pm) = prev_match {
            let mut ctx = String::with_capacity(
                (prev_slice_stop - prev_slice_start) + (pm.after_tok_end - pm.start),
            );
            ctx.push_str(&text[prev_slice_start..prev_slice_stop]);
            ctx.push_str(&text[pm.start..pm.after_tok_end]);
            out.push((pm, ctx));
        }

        out
    }

    fn slices_from_text(&self, text: &str) -> Vec<(usize, usize)> {
        let mut slices = Vec::new();
        let mut last_break = 0usize;

        for (m, context) in self.match_potential_end_contexts(text) {
            if self.text_contains_sentbreak_unchecked(&context) {
                slices.push((last_break, m.end));
                last_break = m.next_tok_start.unwrap_or(m.end);
            }
        }

        let trimmed_end = text.trim_end().len();
        if last_break <= trimmed_end {
            slices.push((last_break, trimmed_end));
        }
        slices
    }

    fn realign_boundaries(&self, text: &str, slices: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut realign = 0usize;

        for i in 0..slices.len() {
            let (raw_s1, raw_e1) = slices[i];
            let s1 = raw_s1.saturating_add(realign).min(raw_e1);
            let e1 = raw_e1;

            if i + 1 >= slices.len() {
                if s1 < e1 {
                    out.push((s1, e1));
                }
                continue;
            }

            let (s2, e2) = slices[i + 1];
            let slice2 = &text[s2..e2];
            if let Some((trimmed_len, full_len)) =
                PunktLanguageVars::match_boundary_realignment(slice2)
            {
                out.push((s1, s2 + trimmed_len));
                realign = full_len;
            } else {
                realign = 0;
                if s1 < e1 {
                    out.push((s1, e1));
                }
            }
        }

        out
    }

    fn second_pass_annotation(
        &self,
        tok1: &mut PunktToken,
        tok2: &PunktToken,
    ) -> Option<&'static str> {
        if !tok1.period_final {
            return None;
        }

        let typ = tok1.type_no_period().to_owned();
        let next_typ = tok2.type_no_sentperiod().to_owned();
        let tok_is_initial = tok1.is_initial();

        // [4.1.2] Collocation heuristic.
        if self
            .params
            .collocations
            .contains(&(typ.clone(), next_typ.clone()))
        {
            tok1.sentbreak = false;
            tok1.abbr = true;
            return Some(REASON_KNOWN_COLLOCATION);
        }

        // [4.2] Token-based reclassification of abbreviations and ellipses.
        if (tok1.abbr || tok1.ellipsis) && !tok_is_initial {
            if self.ortho_heuristic(tok2) == Some(true) {
                tok1.sentbreak = true;
                return Some(REASON_ABBR_WITH_ORTHOGRAPHIC_HEURISTIC);
            }
            if tok2.first_upper() && self.params.sent_starters.contains(&next_typ) {
                tok1.sentbreak = true;
                return Some(REASON_ABBR_WITH_SENTENCE_STARTER);
            }
        }

        // [4.3] Token-based detection of initials and ordinals.
        if tok_is_initial || typ == "##number##" {
            let is_sent_starter = self.ortho_heuristic(tok2);
            if is_sent_starter == Some(false) {
                tok1.sentbreak = false;
                tok1.abbr = true;
                return if tok_is_initial {
                    Some(REASON_INITIAL_WITH_ORTHOGRAPHIC_HEURISTIC)
                } else {
                    Some(REASON_NUMBER_WITH_ORTHOGRAPHIC_HEURISTIC)
                };
            }

            let next_ortho = self
                .params
                .ortho_context
                .get(&next_typ)
                .copied()
                .unwrap_or(0);
            if is_sent_starter.is_none()
                && tok_is_initial
                && tok2.first_upper()
                && (next_ortho & ORTHO_LC) == 0
            {
                tok1.sentbreak = false;
                tok1.abbr = true;
                return Some(REASON_INITIAL_WITH_SPECIAL_ORTHOGRAPHIC_HEURISTIC);
            }
        }

        None
    }

    fn ortho_heuristic(&self, tok: &PunktToken) -> Option<bool> {
        if tok.tok.len() == 1
            && let Some(ch) = tok.tok.chars().next()
            && matches!(ch, ';' | ':' | ',' | '.' | '!' | '?')
        {
            return Some(false);
        }

        let ortho_context = self
            .params
            .ortho_context
            .get(tok.type_no_sentperiod())
            .copied()
            .unwrap_or(0);

        if tok.first_upper()
            && (ortho_context & ORTHO_LC) != 0
            && (ortho_context & ORTHO_MID_UC) == 0
        {
            return Some(true);
        }

        if tok.first_lower()
            && ((ortho_context & ORTHO_UC) != 0 || (ortho_context & ORTHO_BEG_LC) == 0)
        {
            return Some(false);
        }

        None
    }
}

impl TokenizerI for PunktSentenceTokenizer {
    fn tokenize(&self, text: &str) -> Result<Vec<String>> {
        self.sentences_from_text(text, true)
    }

    fn span_tokenize(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        self.span_sentences_from_text(text, true)
    }
}
