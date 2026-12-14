//! Penn Treebank and NLTK word tokenizers and detokenizer.
//!
//! All upstream lookahead/lookbehind regular expressions are re-expressed as linear-time
//! pure-Rust context scanners to prevent catastrophic backtracking without external crates.

use nltk_resf_infra::error::{NltkError, Result};

use super::{TokenizeLimits, TokenizerI, align_tokens};

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn is_closing_punct_treebank(c: char) -> bool {
    matches!(c, ']' | ')' | '}' | '>' | '"' | '\'')
}

fn is_closing_punct_nltk(c: char) -> bool {
    matches!(
        c,
        ']' | ')' | '}' | '>' | '"' | '\'' | '\u{00BB}' | '\u{201D}' | '\u{2019}' | ' '
    )
}

/// Replace `([«“‘„]|[`]+)` with ` \1 `.
fn pad_unicode_open_quotes_and_backticks(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '`' {
            out.push(' ');
            out.push('`');
            while chars.peek() == Some(&'`') {
                if let Some(bt) = chars.next() {
                    out.push(bt);
                }
            }
            out.push(' ');
        } else if matches!(c, '\u{00AB}' | '\u{201C}' | '\u{2018}' | '\u{201E}') {
            out.push(' ');
            out.push(c);
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    out
}

/// Replace leading `"` with `` `` ``.
fn sub_leading_double_quote(text: &str) -> String {
    if let Some(rest) = text.strip_prefix('"') {
        let mut out = String::with_capacity(text.len() + 1);
        out.push_str("``");
        out.push_str(rest);
        out
    } else {
        text.to_owned()
    }
}

/// Replace `([ \(\[{<])("|'{2})` with `\1 `` `.
fn sub_opening_quotes_after_delim(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    let mut i = 0usize;
    let bytes = text.as_bytes();
    while i < text.len() {
        let rest = &text[i..];
        let Some(c) = rest.chars().next() else {
            break;
        };
        if matches!(c, ' ' | '(' | '[' | '{' | '<') {
            let after_c = i + c.len_utf8();
            if after_c < bytes.len() && bytes[after_c] == b'"' {
                out.push(c);
                out.push_str(" `` ");
                i = after_c + 1;
                continue;
            }
            if after_c + 1 < bytes.len() && bytes[after_c] == b'\'' && bytes[after_c + 1] == b'\'' {
                out.push(c);
                out.push_str(" `` ");
                i = after_c + 2;
                continue;
            }
        }
        out.push(c);
        i += c.len_utf8();
    }
    out
}

/// Pad opening single quote before non-clitic words:
/// `(?i)(?<!\w)(')(?!(?:re|ve|ll|m|t|s|d|n)\b)(?=\w)` -> `\1 `.
fn pad_opening_single_quote_nltk(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    for idx in 0..chars.len() {
        let (byte_pos, c) = chars[idx];
        out.push(c);
        if c != '\'' {
            continue;
        }
        let prev_is_word = idx > 0 && is_word_char(chars[idx - 1].1);
        if prev_is_word {
            continue;
        }
        let next_is_word = idx + 1 < chars.len() && is_word_char(chars[idx + 1].1);
        if !next_is_word {
            continue;
        }

        // Extract the contiguous word token immediately following `'`.
        let word_start = byte_pos + 1;
        let mut end_idx = idx + 1;
        while end_idx < chars.len() && is_word_char(chars[end_idx].1) {
            end_idx += 1;
        }
        let word_end = if end_idx < chars.len() {
            chars[end_idx].0
        } else {
            text.len()
        };
        let word_lower = text[word_start..word_end].to_ascii_lowercase();
        let is_clitic = matches!(
            word_lower.as_str(),
            "re" | "ve" | "ll" | "m" | "t" | "s" | "d" | "n"
        );
        if !is_clitic {
            out.push(' ');
        }
    }
    out
}

/// Replace `([^\.])(\.)([\]\)}>"'»”’ ]*)\s*$` with `\1 \2 \3 ` (NLTKWordTokenizer)
/// or `([^\.])(\.)([\]\)}>"']*)\s*$` with `\1 \2\3 ` (TreebankWordTokenizer) in O(n).
fn sub_final_period(text: &str, unicode_and_space_after_period: bool) -> String {
    // Strip trailing whitespace to find where the optional closing punctuation ends.
    let trimmed_end = text.trim_end().len();
    let prefix = &text[..trimmed_end];
    let chars: Vec<(usize, char)> = prefix.char_indices().collect();
    if chars.len() < 2 {
        return text.to_owned();
    }

    let mut pos = chars.len();
    if unicode_and_space_after_period {
        while pos > 0 && is_closing_punct_nltk(chars[pos - 1].1) {
            pos -= 1;
        }
    } else {
        while pos > 0 && is_closing_punct_treebank(chars[pos - 1].1) {
            pos -= 1;
        }
    }

    if pos >= 2 && chars[pos - 1].1 == '.' && chars[pos - 2].1 != '.' {
        let g1_start = chars[pos - 2].0;
        let g2_start = chars[pos - 1].0;
        let g3_start = g2_start + 1;
        let g3_end = if unicode_and_space_after_period {
            // Original regex allows spaces inside group 3 right before `\s*$`.
            // Trailing spaces are absorbed by `\s*$` in the possessive/trim sense,
            // and we re-emit a single trailing space.
            trimmed_end
        } else {
            trimmed_end
        };

        let mut out = String::with_capacity(text.len() + 4);
        out.push_str(&text[..g1_start]);
        out.push(chars[pos - 2].1);
        out.push(' ');
        out.push('.');
        if unicode_and_space_after_period {
            out.push(' ');
            out.push_str(&text[g3_start..g3_end]);
            out.push(' ');
        } else {
            out.push_str(&text[g3_start..g3_end]);
            out.push(' ');
        }
        return out;
    }

    text.to_owned()
}

/// Replace `([:,])([^\d])` with ` \1 \2`, then `([:,])$` with ` \1 `.
fn sub_colons_and_commas(text: &str) -> String {
    let mut pass1 = String::with_capacity(text.len() + 16);
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if (c == ':' || c == ',') && i + 1 < chars.len() && !chars[i + 1].is_numeric() {
            pass1.push(' ');
            pass1.push(c);
            pass1.push(' ');
            pass1.push(chars[i + 1]);
            i += 2;
        } else {
            pass1.push(c);
            i += 1;
        }
    }

    if let Some(last) = pass1.chars().last()
        && (last == ':' || last == ',')
    {
        pass1.pop();
        pass1.push(' ');
        pass1.push(last);
        pass1.push(' ');
    }
    pass1
}

/// Replace runs of two or more dots (`\.{2,}`) with ` <dots> `.
fn pad_multi_dots(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '.' && chars.peek() == Some(&'.') {
            out.push(' ');
            out.push('.');
            while chars.peek() == Some(&'.') {
                if let Some(dot) = chars.next() {
                    out.push(dot);
                }
            }
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    out
}

/// Pad every character matching `pred` with surrounding spaces.
fn pad_matching_chars(text: &str, pred: impl Fn(char) -> bool) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    for c in text.chars() {
        if pred(c) {
            out.push(' ');
            out.push(c);
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    out
}

/// Replace `([^'])' ` with `\1 ' ` (non-overlapping).
fn sub_trailing_single_quote_before_space(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 8);
    let mut i = 0usize;
    while i < chars.len() {
        if i + 2 < chars.len() && chars[i] != '\'' && chars[i + 1] == '\'' && chars[i + 2] == ' ' {
            out.push(chars[i]);
            out.push_str(" ' ");
            i += 3;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

/// Collapse runs of whitespace (`\s+`) to a single ASCII space `" "`.
fn collapse_whitespace_to_single_space(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_ws = false;
    for c in text.chars() {
        if c.is_whitespace() {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
        } else {
            in_ws = false;
            out.push(c);
        }
    }
    out
}

/// Replace `([^' ])('[sS]|'[mM]|'[dD]|') ` with `\1 \2 `.
fn sub_ending_single_quote_clitics_1(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 16);
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c != '\'' && c != ' ' && i + 1 < chars.len() && chars[i + 1] == '\'' {
            if i + 3 < chars.len()
                && matches!(chars[i + 2], 's' | 'S' | 'm' | 'M' | 'd' | 'D')
                && chars[i + 3] == ' '
            {
                out.push(c);
                out.push(' ');
                out.push('\'');
                out.push(chars[i + 2]);
                out.push(' ');
                i += 4;
                continue;
            }
            if i + 2 < chars.len() && chars[i + 2] == ' ' {
                out.push(c);
                out.push_str(" ' ");
                i += 3;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

/// Replace `([^' ])('ll|'LL|'re|'RE|'ve|'VE|n't|N'T) ` with `\1 \2 `.
fn sub_ending_single_quote_clitics_2(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 16);
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c != '\'' && c != ' ' && i + 4 < chars.len() && chars[i + 4] == ' ' {
            let tri = [chars[i + 1], chars[i + 2], chars[i + 3]];
            let is_match = matches!(
                tri,
                ['\'', 'l', 'l']
                    | ['\'', 'L', 'L']
                    | ['\'', 'r', 'e']
                    | ['\'', 'R', 'E']
                    | ['\'', 'v', 'e']
                    | ['\'', 'V', 'E']
                    | ['n', '\'', 't']
                    | ['N', '\'', 'T']
            );
            if is_match {
                out.push(c);
                out.push(' ');
                out.push(tri[0]);
                out.push(tri[1]);
                out.push(tri[2]);
                out.push(' ');
                i += 5;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

/// Apply MacIntyre CONTRACTIONS2 & CONTRACTIONS3 splitting rules.
fn split_macintyre_contractions(text: &str) -> String {
    const C2_WORD_BOUNDARY: &[(&str, &str, bool)] = &[
        ("can", "not", false),
        ("d", "'ye", false),
        ("gim", "me", false),
        ("gon", "na", false),
        ("got", "ta", false),
        ("lem", "me", false),
        ("more", "'n", false),
        ("wan", "na", true), // requires following whitespace `(?=\s)`
    ];
    const C3_SPACE_PREFIX: &[(&str, &str)] = &[("'t", "is"), ("'t", "was")];

    let mut current = text.to_owned();

    for &(left, right, require_space) in C2_WORD_BOUNDARY {
        current = apply_word_contraction_split(&current, left, right, require_space);
    }
    for &(left, right) in C3_SPACE_PREFIX {
        current = apply_space_prefix_contraction_split(&current, left, right);
    }
    current
}

fn apply_word_contraction_split(
    text: &str,
    left: &str,
    right: &str,
    require_space: bool,
) -> String {
    let total_len = left.len() + right.len();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut out = String::with_capacity(text.len() + 8);
    let mut idx = 0usize;

    while idx < chars.len() {
        let (byte_pos, c) = chars[idx];
        let prev_is_word = idx > 0 && is_word_char(chars[idx - 1].1);
        if !prev_is_word && byte_pos + total_len <= text.len() {
            let candidate = &text[byte_pos..];
            if candidate.is_char_boundary(total_len) {
                let seg = &candidate[..total_len];
                if seg.is_ascii()
                    && seg[..left.len()].eq_ignore_ascii_case(left)
                    && seg[left.len()..].eq_ignore_ascii_case(right)
                {
                    let after_byte = byte_pos + total_len;
                    let after_char = text[after_byte..].chars().next();
                    let boundary_ok = if require_space {
                        after_char.is_some_and(char::is_whitespace)
                    } else {
                        !after_char.is_some_and(is_word_char)
                    };
                    if boundary_ok {
                        out.push(' ');
                        out.push_str(&seg[..left.len()]);
                        out.push(' ');
                        out.push_str(&seg[left.len()..]);
                        out.push(' ');
                        while idx < chars.len() && chars[idx].0 < after_byte {
                            idx += 1;
                        }
                        continue;
                    }
                }
            }
        }
        out.push(c);
        idx += 1;
    }
    out
}

fn apply_space_prefix_contraction_split(text: &str, left: &str, right: &str) -> String {
    let total_len = 1 + left.len() + right.len();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut out = String::with_capacity(text.len() + 8);
    let mut idx = 0usize;

    while idx < chars.len() {
        let (byte_pos, c) = chars[idx];
        if c == ' ' && byte_pos + total_len <= text.len() {
            let candidate = &text[byte_pos..];
            if candidate.is_char_boundary(total_len) {
                let seg = &candidate[..total_len];
                if seg.is_ascii()
                    && seg[1..1 + left.len()].eq_ignore_ascii_case(left)
                    && seg[1 + left.len()..].eq_ignore_ascii_case(right)
                {
                    let after_byte = byte_pos + total_len;
                    let after_char = text[after_byte..].chars().next();
                    if !after_char.is_some_and(is_word_char) {
                        out.push(' ');
                        out.push_str(&seg[1..1 + left.len()]);
                        out.push(' ');
                        out.push_str(&seg[1 + left.len()..]);
                        out.push(' ');
                        while idx < chars.len() && chars[idx].0 < after_byte {
                            idx += 1;
                        }
                        continue;
                    }
                }
            }
        }
        out.push(c);
        idx += 1;
    }
    out
}

fn convert_ptb_parentheses(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    for c in text.chars() {
        match c {
            '(' => out.push_str("-LRB-"),
            ')' => out.push_str("-RRB-"),
            '[' => out.push_str("-LSB-"),
            ']' => out.push_str("-RSB-"),
            '{' => out.push_str("-LCB-"),
            '}' => out.push_str("-RCB-"),
            _ => out.push(c),
        }
    }
    out
}

/// Linear-time extraction of `r"``|'{2}|\""` occurrences for span alignment (CWE-407).
fn find_original_quote_tokens(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut matches = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            matches.push(&text[i..i + 1]);
            i += 1;
        } else if i + 1 < bytes.len()
            && ((bytes[i] == b'`' && bytes[i + 1] == b'`')
                || (bytes[i] == b'\'' && bytes[i + 1] == b'\''))
        {
            matches.push(&text[i..i + 2]);
            i += 2;
        } else {
            i += 1;
        }
    }
    matches
}

fn align_quoted_word_tokens(raw_tokens: Vec<String>, text: &str) -> Result<Vec<(usize, usize)>> {
    let tokens = if text.contains('"') || text.contains("''") {
        let matched = find_original_quote_tokens(text);
        let mut mit = matched.into_iter();
        let mut restored = Vec::with_capacity(raw_tokens.len());
        for tok in raw_tokens {
            if matches!(tok.as_str(), "\"" | "``" | "''") {
                let original = mit.next().ok_or_else(|| {
                    NltkError::domain(
                        "tokenize",
                        "converted quote token could not be mapped back to source text",
                    )
                })?;
                restored.push(original.to_owned());
            } else {
                restored.push(tok);
            }
        }
        restored
    } else {
        raw_tokens
    };

    align_tokens(&tokens, text)
}

// DD:DQ-51 — Implement TreebankWordTokenizer with pure-Rust linear-time rules and zero extra crates.
// DD:DQ-53 — Provide span_tokenize with linear-time quote restoration and align_tokens.
// DD:DQ-54 — Provide Penn Treebank word tokenizer with optional convert_parentheses mode.
/// Penn Treebank word tokenizer implementing Robert MacIntyre's contraction and punctuation rules.
#[derive(Debug, Clone, Default)]
pub struct TreebankWordTokenizer {
    convert_parentheses: bool,
    limits: TokenizeLimits,
}

impl TreebankWordTokenizer {
    /// Create a [`TreebankWordTokenizer`] with `convert_parentheses = false` and default limits.
    pub fn new() -> Self {
        Self::default()
    }

    /// Configure whether parentheses and brackets are converted to PTB tokens (`-LRB-`, etc.).
    pub fn with_convert_parentheses(mut self, convert_parentheses: bool) -> Self {
        self.convert_parentheses = convert_parentheses;
        self
    }

    /// Override the active [`TokenizeLimits`].
    pub fn with_limits(mut self, limits: TokenizeLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Return whether PTB parenthesis conversion is enabled by default.
    pub fn is_convert_parentheses(&self) -> bool {
        self.convert_parentheses
    }

    /// Borrow the active [`TokenizeLimits`].
    pub fn limits(&self) -> &TokenizeLimits {
        &self.limits
    }

    /// Tokenize `text` with an explicit `convert_parentheses` override.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn tokenize_with_options(
        &self,
        text: &str,
        convert_parentheses: bool,
    ) -> Result<Vec<String>> {
        self.limits.check_input_bytes(text)?;

        // Starting quotes.
        let mut s = sub_leading_double_quote(text);
        s = s.replace("``", " `` ");
        s = sub_opening_quotes_after_delim(&s);

        // Punctuation.
        s = sub_colons_and_commas(&s);
        s = s.replace("...", " ... ");
        s = pad_matching_chars(&s, |c| matches!(c, ';' | '@' | '#' | '$' | '%' | '&'));
        s = sub_final_period(&s, false);
        s = pad_matching_chars(&s, |c| matches!(c, '?' | '!'));
        s = sub_trailing_single_quote_before_space(&s);

        // Parentheses and brackets.
        s = pad_matching_chars(&s, |c| {
            matches!(c, ']' | '[' | '(' | ')' | '{' | '}' | '<' | '>')
        });
        if convert_parentheses {
            s = convert_ptb_parentheses(&s);
        }

        // Double dashes.
        s = s.replace("--", " -- ");

        // Pad with outer spaces.
        let mut padded = String::with_capacity(s.len() + 2);
        padded.push(' ');
        padded.push_str(&s);
        padded.push(' ');
        s = padded;

        // Ending quotes.
        s = s.replace("''", " '' ");
        s = s.replace('"', " '' ");
        s = sub_ending_single_quote_clitics_1(&s);
        s = sub_ending_single_quote_clitics_2(&s);

        // Contractions.
        s = split_macintyre_contractions(&s);

        Ok(s.split_whitespace().map(ToOwned::to_owned).collect())
    }
}

impl TokenizerI for TreebankWordTokenizer {
    fn tokenize(&self, text: &str) -> Result<Vec<String>> {
        self.tokenize_with_options(text, self.convert_parentheses)
    }

    fn span_tokenize(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        let raw_tokens = self.tokenize_with_options(text, false)?;
        align_quoted_word_tokens(raw_tokens, text)
    }
}

// DD:DQ-51 — Implement NLTKWordTokenizer with pure-Rust linear-time context scanners.
// DD:DQ-53 — Provide span_tokenize with linear-time quote restoration and align_tokens.
// DD:DQ-54 — Provide NLTK's improved word tokenizer used by word_tokenize().
/// Improved Penn Treebank word tokenizer used by [`super::word_tokenize`].
///
/// Extends [`TreebankWordTokenizer`] with Unicode quotation mark splitting, Stanford CoreNLP
/// opening single-quote clitic rules, multi-dot ellipsis splitting, Unicode dash splitting, and
/// asterisk padding.
#[derive(Debug, Clone, Default)]
pub struct NLTKWordTokenizer {
    convert_parentheses: bool,
    limits: TokenizeLimits,
}

impl NLTKWordTokenizer {
    /// Create an [`NLTKWordTokenizer`] with `convert_parentheses = false` and default limits.
    pub fn new() -> Self {
        Self::default()
    }

    /// Configure whether parentheses and brackets are converted to PTB tokens (`-LRB-`, etc.).
    pub fn with_convert_parentheses(mut self, convert_parentheses: bool) -> Self {
        self.convert_parentheses = convert_parentheses;
        self
    }

    /// Override the active [`TokenizeLimits`].
    pub fn with_limits(mut self, limits: TokenizeLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Return whether PTB parenthesis conversion is enabled by default.
    pub fn is_convert_parentheses(&self) -> bool {
        self.convert_parentheses
    }

    /// Borrow the active [`TokenizeLimits`].
    pub fn limits(&self) -> &TokenizeLimits {
        &self.limits
    }

    /// Tokenize `text` with an explicit `convert_parentheses` override.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn tokenize_with_options(
        &self,
        text: &str,
        convert_parentheses: bool,
    ) -> Result<Vec<String>> {
        self.limits.check_input_bytes(text)?;

        // Starting quotes.
        let mut s = pad_unicode_open_quotes_and_backticks(text);
        s = sub_leading_double_quote(&s);
        s = s.replace("``", " `` ");
        s = sub_opening_quotes_after_delim(&s);
        s = pad_opening_single_quote_nltk(&s);

        // Punctuation.
        s = sub_final_period(&s, true);
        s = sub_colons_and_commas(&s);
        s = pad_multi_dots(&s);
        s = pad_matching_chars(&s, |c| matches!(c, ';' | '@' | '#' | '$' | '%' | '&'));
        s = pad_matching_chars(&s, |c| matches!(c, '\u{2012}'..='\u{2015}'));
        s = sub_final_period(&s, false);
        s = pad_matching_chars(&s, |c| matches!(c, '?' | '!'));
        s = sub_trailing_single_quote_before_space(&s);
        s = pad_matching_chars(&s, |c| c == '*');

        // Parentheses and brackets.
        s = pad_matching_chars(&s, |c| {
            matches!(c, ']' | '[' | '(' | ')' | '{' | '}' | '<' | '>')
        });
        if convert_parentheses {
            s = convert_ptb_parentheses(&s);
        }

        // Double dashes.
        s = s.replace("--", " -- ");

        // Pad with outer spaces.
        let mut padded = String::with_capacity(s.len() + 2);
        padded.push(' ');
        padded.push_str(&s);
        padded.push(' ');
        s = padded;

        // Ending quotes.
        s = pad_matching_chars(&s, |c| matches!(c, '\u{00BB}' | '\u{201D}' | '\u{2019}'));
        s = s.replace("''", " '' ");
        s = s.replace('"', " '' ");
        s = collapse_whitespace_to_single_space(&s);
        s = sub_ending_single_quote_clitics_1(&s);
        s = sub_ending_single_quote_clitics_2(&s);

        // Contractions.
        s = split_macintyre_contractions(&s);

        Ok(s.split_whitespace().map(ToOwned::to_owned).collect())
    }
}

impl TokenizerI for NLTKWordTokenizer {
    fn tokenize(&self, text: &str) -> Result<Vec<String>> {
        self.tokenize_with_options(text, self.convert_parentheses)
    }

    fn span_tokenize(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        let raw_tokens = self.tokenize_with_options(text, false)?;
        align_quoted_word_tokens(raw_tokens, text)
    }
}

// ============================================================================
// TreebankWordDetokenizer
// ============================================================================

fn unsplit_word_contraction(text: &str, left: &str, right: &str, require_space: bool) -> String {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut out = String::with_capacity(text.len());
    let mut idx = 0usize;

    while idx < chars.len() {
        let (byte_pos, c) = chars[idx];
        let prev_is_word = idx > 0 && is_word_char(chars[idx - 1].1);
        if !prev_is_word && byte_pos + left.len() < text.len() {
            let after_left = byte_pos + left.len();
            if text.is_char_boundary(after_left)
                && text[byte_pos..after_left].is_ascii()
                && text[byte_pos..after_left].eq_ignore_ascii_case(left)
                && let Some(ws) = text[after_left..].chars().next()
                && ws.is_whitespace()
            {
                let right_start = after_left + ws.len_utf8();
                let right_end = right_start + right.len();
                if right_end <= text.len()
                    && text.is_char_boundary(right_end)
                    && text[right_start..right_end].is_ascii()
                    && text[right_start..right_end].eq_ignore_ascii_case(right)
                {
                    let after_char = text[right_end..].chars().next();
                    let boundary_ok = if require_space {
                        after_char.is_some_and(char::is_whitespace)
                    } else {
                        !after_char.is_some_and(is_word_char)
                    };
                    if boundary_ok {
                        out.push_str(&text[byte_pos..after_left]);
                        out.push_str(&text[right_start..right_end]);
                        while idx < chars.len() && chars[idx].0 < right_end {
                            idx += 1;
                        }
                        continue;
                    }
                }
            }
        }
        out.push(c);
        idx += 1;
    }
    out
}

fn unsplit_space_prefix_contraction(text: &str, left: &str, right: &str) -> String {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut out = String::with_capacity(text.len());
    let mut idx = 0usize;

    while idx < chars.len() {
        let (byte_pos, c) = chars[idx];
        if c == ' ' {
            let left_start = byte_pos + 1;
            let after_left = left_start + left.len();
            if after_left < text.len()
                && text.is_char_boundary(after_left)
                && text[left_start..after_left].is_ascii()
                && text[left_start..after_left].eq_ignore_ascii_case(left)
                && let Some(ws) = text[after_left..].chars().next()
                && ws.is_whitespace()
            {
                let right_start = after_left + ws.len_utf8();
                let right_end = right_start + right.len();
                if right_end <= text.len()
                    && text.is_char_boundary(right_end)
                    && text[right_start..right_end].is_ascii()
                    && text[right_start..right_end].eq_ignore_ascii_case(right)
                {
                    let after_char = text[right_end..].chars().next();
                    if !after_char.is_some_and(is_word_char) {
                        out.push_str(&text[left_start..after_left]);
                        out.push_str(&text[right_start..right_end]);
                        while idx < chars.len() && chars[idx].0 < right_end {
                            idx += 1;
                        }
                        continue;
                    }
                }
            }
        }
        out.push(c);
        idx += 1;
    }
    out
}

fn detok_ending_quotes(text: &str) -> String {
    // 1. `([^' ])\s('ll|'LL|'re|'RE|'ve|'VE|n't|N'T) ` -> `\1\2 `
    let mut s = {
        let chars: Vec<char> = text.chars().collect();
        let mut out = String::with_capacity(text.len());
        let mut i = 0usize;
        while i < chars.len() {
            if chars[i] != '\''
                && chars[i] != ' '
                && i + 5 < chars.len()
                && chars[i + 1].is_whitespace()
                && chars[i + 5] == ' '
            {
                let tri = [chars[i + 2], chars[i + 3], chars[i + 4]];
                let ok = matches!(
                    tri,
                    ['\'', 'l', 'l']
                        | ['\'', 'L', 'L']
                        | ['\'', 'r', 'e']
                        | ['\'', 'R', 'E']
                        | ['\'', 'v', 'e']
                        | ['\'', 'V', 'E']
                        | ['n', '\'', 't']
                        | ['N', '\'', 'T']
                );
                if ok {
                    out.push(chars[i]);
                    out.push(tri[0]);
                    out.push(tri[1]);
                    out.push(tri[2]);
                    out.push(' ');
                    i += 6;
                    continue;
                }
            }
            out.push(chars[i]);
            i += 1;
        }
        out
    };

    // 2. `([^' ])\s('[sS]|'[mM]|'[dD]|') ` -> `\1\2 `
    s = {
        let chars: Vec<char> = s.chars().collect();
        let mut out = String::with_capacity(s.len());
        let mut i = 0usize;
        while i < chars.len() {
            if chars[i] != '\''
                && chars[i] != ' '
                && i + 2 < chars.len()
                && chars[i + 1].is_whitespace()
                && chars[i + 2] == '\''
            {
                if i + 4 < chars.len()
                    && matches!(chars[i + 3], 's' | 'S' | 'm' | 'M' | 'd' | 'D')
                    && chars[i + 4] == ' '
                {
                    out.push(chars[i]);
                    out.push('\'');
                    out.push(chars[i + 3]);
                    out.push(' ');
                    i += 5;
                    continue;
                }
                if i + 3 < chars.len() && chars[i + 3] == ' ' {
                    out.push(chars[i]);
                    out.push('\'');
                    out.push(' ');
                    i += 4;
                    continue;
                }
            }
            out.push(chars[i]);
            i += 1;
        }
        out
    };

    // 3. `([^'\s])\s('')` -> `\1\2`
    s = {
        let chars: Vec<char> = s.chars().collect();
        let mut out = String::with_capacity(s.len());
        let mut i = 0usize;
        while i < chars.len() {
            if chars[i] != '\''
                && !chars[i].is_whitespace()
                && i + 3 < chars.len()
                && chars[i + 1].is_whitespace()
                && chars[i + 2] == '\''
                && chars[i + 3] == '\''
            {
                out.push(chars[i]);
                out.push_str("''");
                i += 4;
                continue;
            }
            out.push(chars[i]);
            i += 1;
        }
        out
    };

    // 4. `([,.;:!?'])\s+("|'')` -> `\1\2`
    s = {
        let chars: Vec<char> = s.chars().collect();
        let mut out = String::with_capacity(s.len());
        let mut i = 0usize;
        while i < chars.len() {
            if matches!(chars[i], ',' | '.' | ';' | ':' | '!' | '?' | '\'')
                && i + 1 < chars.len()
                && chars[i + 1].is_whitespace()
            {
                let mut j = i + 1;
                while j < chars.len() && chars[j].is_whitespace() {
                    j += 1;
                }
                if j < chars.len() && chars[j] == '"' {
                    out.push(chars[i]);
                    out.push('"');
                    i = j + 1;
                    continue;
                }
                if j + 1 < chars.len() && chars[j] == '\'' && chars[j + 1] == '\'' {
                    out.push(chars[i]);
                    out.push_str("''");
                    i = j + 2;
                    continue;
                }
            }
            out.push(chars[i]);
            i += 1;
        }
        out
    };

    // 5. `('')\s([.,:)\]>};%])` -> `\1\2`
    s = {
        let chars: Vec<char> = s.chars().collect();
        let mut out = String::with_capacity(s.len());
        let mut i = 0usize;
        while i < chars.len() {
            if i + 3 < chars.len()
                && chars[i] == '\''
                && chars[i + 1] == '\''
                && chars[i + 2].is_whitespace()
                && matches!(
                    chars[i + 3],
                    '.' | ',' | ':' | ')' | ']' | '>' | '}' | ';' | '%'
                )
            {
                out.push_str("''");
                out.push(chars[i + 3]);
                i += 4;
                continue;
            }
            out.push(chars[i]);
            i += 1;
        }
        out
    };

    // 6. `''` -> `"`
    s = s.replace("''", "\"");

    // 7. `([,.;:!?])"(')` -> `\1\2"` (inside-out closing order)
    {
        let chars: Vec<char> = s.chars().collect();
        let mut out = String::with_capacity(s.len());
        let mut i = 0usize;
        while i < chars.len() {
            if i + 2 < chars.len()
                && matches!(chars[i], ',' | '.' | ';' | ':' | '!' | '?')
                && chars[i + 1] == '"'
                && chars[i + 2] == '\''
            {
                out.push(chars[i]);
                out.push('\'');
                out.push('"');
                i += 3;
                continue;
            }
            out.push(chars[i]);
            i += 1;
        }
        out
    }
}

fn detok_parens_and_brackets(text: &str) -> String {
    // 1. `([\[\(\{\<])\s` -> `\1`
    let mut s = {
        let chars: Vec<char> = text.chars().collect();
        let mut out = String::with_capacity(text.len());
        let mut i = 0usize;
        while i < chars.len() {
            if matches!(chars[i], '[' | '(' | '{' | '<')
                && i + 1 < chars.len()
                && chars[i + 1].is_whitespace()
            {
                out.push(chars[i]);
                i += 2;
                continue;
            }
            out.push(chars[i]);
            i += 1;
        }
        out
    };

    // 2. `\s([\]\)\}\>])` -> `\1`
    s = {
        let chars: Vec<char> = s.chars().collect();
        let mut out = String::with_capacity(s.len());
        let mut i = 0usize;
        while i < chars.len() {
            if chars[i].is_whitespace()
                && i + 1 < chars.len()
                && matches!(chars[i + 1], ']' | ')' | '}' | '>')
            {
                out.push(chars[i + 1]);
                i += 2;
                continue;
            }
            out.push(chars[i]);
            i += 1;
        }
        out
    };

    // 3. `([\]\)\}\>])\s([:;,.])` -> `\1\2`
    {
        let chars: Vec<char> = s.chars().collect();
        let mut out = String::with_capacity(s.len());
        let mut i = 0usize;
        while i < chars.len() {
            if matches!(chars[i], ']' | ')' | '}' | '>')
                && i + 2 < chars.len()
                && chars[i + 1].is_whitespace()
                && matches!(chars[i + 2], ':' | ';' | ',' | '.')
            {
                out.push(chars[i]);
                out.push(chars[i + 2]);
                i += 3;
                continue;
            }
            out.push(chars[i]);
            i += 1;
        }
        out
    }
}

fn detok_punctuation(text: &str) -> String {
    // 1. `([^'])\s'\s` -> `\1' `
    let mut s = {
        let chars: Vec<char> = text.chars().collect();
        let mut out = String::with_capacity(text.len());
        let mut i = 0usize;
        while i < chars.len() {
            if i + 3 < chars.len()
                && chars[i] != '\''
                && chars[i + 1].is_whitespace()
                && chars[i + 2] == '\''
                && chars[i + 3].is_whitespace()
            {
                out.push(chars[i]);
                out.push('\'');
                out.push(' ');
                i += 4;
                continue;
            }
            out.push(chars[i]);
            i += 1;
        }
        out
    };

    // 2. `\s([?!])` -> `\1`
    s = {
        let chars: Vec<char> = s.chars().collect();
        let mut out = String::with_capacity(s.len());
        let mut i = 0usize;
        while i < chars.len() {
            if chars[i].is_whitespace() && i + 1 < chars.len() && matches!(chars[i + 1], '?' | '!')
            {
                out.push(chars[i + 1]);
                i += 2;
                continue;
            }
            out.push(chars[i]);
            i += 1;
        }
        out
    };

    // 3. `([^\.])\s(\.)(?!\.)([\]\)}>"']*)` -> `\1\2\3`
    s = {
        let chars: Vec<char> = s.chars().collect();
        let mut out = String::with_capacity(s.len());
        let mut i = 0usize;
        while i < chars.len() {
            if i + 2 < chars.len()
                && chars[i] != '.'
                && chars[i + 1].is_whitespace()
                && chars[i + 2] == '.'
                && !(i + 3 < chars.len() && chars[i + 3] == '.')
            {
                out.push(chars[i]);
                out.push('.');
                let mut j = i + 3;
                while j < chars.len() && is_closing_punct_treebank(chars[j]) {
                    out.push(chars[j]);
                    j += 1;
                }
                i = j;
                continue;
            }
            out.push(chars[i]);
            i += 1;
        }
        out
    };

    // 4. `([#$])\s` -> `\1`
    s = {
        let chars: Vec<char> = s.chars().collect();
        let mut out = String::with_capacity(s.len());
        let mut i = 0usize;
        while i < chars.len() {
            if matches!(chars[i], '#' | '$') && i + 1 < chars.len() && chars[i + 1].is_whitespace()
            {
                out.push(chars[i]);
                i += 2;
                continue;
            }
            out.push(chars[i]);
            i += 1;
        }
        out
    };

    // 5. `\s([;%])` -> `\1`
    s = {
        let chars: Vec<char> = s.chars().collect();
        let mut out = String::with_capacity(s.len());
        let mut i = 0usize;
        while i < chars.len() {
            if chars[i].is_whitespace() && i + 1 < chars.len() && matches!(chars[i + 1], ';' | '%')
            {
                out.push(chars[i + 1]);
                i += 2;
                continue;
            }
            out.push(chars[i]);
            i += 1;
        }
        out
    };

    // 6. `\s\.\.\.\s` -> `...`
    s = {
        let chars: Vec<char> = s.chars().collect();
        let mut out = String::with_capacity(s.len());
        let mut i = 0usize;
        while i < chars.len() {
            if i + 4 < chars.len()
                && chars[i].is_whitespace()
                && chars[i + 1] == '.'
                && chars[i + 2] == '.'
                && chars[i + 3] == '.'
                && chars[i + 4].is_whitespace()
            {
                out.push_str("...");
                i += 5;
                continue;
            }
            out.push(chars[i]);
            i += 1;
        }
        out
    };

    // 7. `\s([:,])` -> `\1`
    {
        let chars: Vec<char> = s.chars().collect();
        let mut out = String::with_capacity(s.len());
        let mut i = 0usize;
        while i < chars.len() {
            if chars[i].is_whitespace() && i + 1 < chars.len() && matches!(chars[i + 1], ':' | ',')
            {
                out.push(chars[i + 1]);
                i += 2;
                continue;
            }
            out.push(chars[i]);
            i += 1;
        }
        out
    }
}

fn detok_starting_quotes(text: &str) -> String {
    // 1. `([ (\[{<])\s`` ` -> `\1`` `
    let mut s = {
        let chars: Vec<char> = text.chars().collect();
        let mut out = String::with_capacity(text.len());
        let mut i = 0usize;
        while i < chars.len() {
            if i + 3 < chars.len()
                && matches!(chars[i], ' ' | '(' | '[' | '{' | '<')
                && chars[i + 1].is_whitespace()
                && chars[i + 2] == '`'
                && chars[i + 3] == '`'
            {
                out.push(chars[i]);
                out.push_str("``");
                i += 4;
                continue;
            }
            out.push(chars[i]);
            i += 1;
        }
        out
    };

    // 2. `(``)\s` -> `\1`
    s = {
        let chars: Vec<char> = s.chars().collect();
        let mut out = String::with_capacity(s.len());
        let mut i = 0usize;
        while i < chars.len() {
            if i + 2 < chars.len()
                && chars[i] == '`'
                && chars[i + 1] == '`'
                && chars[i + 2].is_whitespace()
            {
                out.push_str("``");
                i += 3;
                continue;
            }
            out.push(chars[i]);
            i += 1;
        }
        out
    };

    // 3. ` `` ` -> `"`
    s.replace("``", "\"")
}

// DD:DQ-51 — Implement TreebankWordDetokenizer with pure-Rust linear-time rules.
// DD:DQ-54 — Provide TreebankWordDetokenizer with dedicated slice-based detokenize API.
/// Penn Treebank detokenizer reversing [`TreebankWordTokenizer`] spacing and contraction splits.
#[derive(Debug, Clone, Default)]
pub struct TreebankWordDetokenizer {
    convert_parentheses: bool,
    limits: TokenizeLimits,
}

impl TreebankWordDetokenizer {
    /// Create a [`TreebankWordDetokenizer`] with `convert_parentheses = false` and default limits.
    pub fn new() -> Self {
        Self::default()
    }

    /// Configure whether PTB parenthesis symbols (`-LRB-`, etc.) are converted back to brackets.
    pub fn with_convert_parentheses(mut self, convert_parentheses: bool) -> Self {
        self.convert_parentheses = convert_parentheses;
        self
    }

    /// Override the active [`TokenizeLimits`].
    pub fn with_limits(mut self, limits: TokenizeLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Return whether PTB parenthesis restoration is enabled by default.
    pub fn is_convert_parentheses(&self) -> bool {
        self.convert_parentheses
    }

    /// Borrow the active [`TokenizeLimits`].
    pub fn limits(&self) -> &TokenizeLimits {
        &self.limits
    }

    /// Detokenize `tokens` using this instance's configured `convert_parentheses` setting.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn detokenize(&self, tokens: &[&str]) -> Result<String> {
        self.detokenize_with_options(tokens, self.convert_parentheses)
    }

    /// Detokenize `tokens` with an explicit `convert_parentheses` override.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn detokenize_with_options(
        &self,
        tokens: &[&str],
        convert_parentheses: bool,
    ) -> Result<String> {
        let joined_len: usize = tokens
            .iter()
            .map(|t| t.len())
            .sum::<usize>()
            .saturating_add(tokens.len().saturating_sub(1));
        if joined_len > self.limits.max_input_bytes {
            return Err(NltkError::invalid_argument(
                "tokens",
                format!(
                    "joined token length {joined_len} exceeds max_input_bytes ({})",
                    self.limits.max_input_bytes
                ),
            ));
        }

        let mut text = String::with_capacity(joined_len + 2);
        text.push(' ');
        for (i, tok) in tokens.iter().enumerate() {
            if i > 0 {
                text.push(' ');
            }
            text.push_str(tok);
        }
        text.push(' ');

        // Reverse CONTRACTIONS3 then CONTRACTIONS2.
        const C3_SPACE_PREFIX: &[(&str, &str)] = &[("'t", "is"), ("'t", "was")];
        const C2_WORD_BOUNDARY: &[(&str, &str, bool)] = &[
            ("can", "not", false),
            ("d", "'ye", false),
            ("gim", "me", false),
            ("gon", "na", false),
            ("got", "ta", false),
            ("lem", "me", false),
            ("more", "'n", false),
            ("wan", "na", true),
        ];

        for &(left, right) in C3_SPACE_PREFIX {
            text = unsplit_space_prefix_contraction(&text, left, right);
        }
        for &(left, right, require_space) in C2_WORD_BOUNDARY {
            text = unsplit_word_contraction(&text, left, right, require_space);
        }

        text = detok_ending_quotes(&text);
        text = text.trim().to_owned();
        text = text.replace(" -- ", "--");

        if convert_parentheses {
            text = text
                .replace("-LRB-", "(")
                .replace("-RRB-", ")")
                .replace("-LSB-", "[")
                .replace("-RSB-", "]")
                .replace("-LCB-", "{")
                .replace("-RCB-", "}");
        }

        text = detok_parens_and_brackets(&text);
        text = detok_punctuation(&text);
        text = detok_starting_quotes(&text);

        Ok(text.trim().to_owned())
    }
}
