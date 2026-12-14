//! Twitter-aware casual tokenizer (`TweetTokenizer`) and normalization helpers.
//!
//! Preserves upstream priority ordering (URLs, optional phone numbers, emoticons, HTML tags,
//! arrows, handles, hashtags, emails, ZWJ/flag emoji, words, numbers, ellipsis) using linear-time
//! [`BoundedRegex`] and pure-Rust context guards with zero extra external crates.

use std::sync::OnceLock;

use nltk_resf_infra::error::{NltkError, Result};
use nltk_resf_infra::redos::{BoundedRegex, RedosLimits};

use super::{TokenizeLimits, TokenizerI, align_tokens};

const EMOTICONS_PATTERN: &str = r"(?xi)(?:
    [<>]?
    [:;=8]
    [\-o*']?
    [\)\]\(\[dDpP/:\}\{@|\\]
    |
    [\)\]\(\[dDpP/:\}\{@|\\]
    [\-o*']?
    [:;=8]
    [<>]?
    |
    </?3
)";

const URL_EXPLICIT_PATTERN: &str = concat!(
    r"\A(?i)(?:",
    r"https?://?/?",
    r"|https?:[a-z0-9%]",
    r"|[a-z0-9.\-]{1,255}\.[a-z]{2,13}/",
    r")",
    r"(?:[^\s()<>{}\[\]]+",
    r"|\([^\s()]{0,255}?\([^\s()]{1,255}\)[^\s()]{0,255}?\)",
    r"|\([^\s]{1,255}?\)",
    r")+",
    r"(?:\([^\s()]{0,255}?\([^\s()]{1,255}\)[^\s()]{0,255}?\)",
    r"|\([^\s]{1,255}?\)",
    r"|[^\s`!()\[\]{};:'\x22.,<>?\u{00AB}\u{00BB}\u{201C}\u{201D}\u{2018}\u{2019}])",
);

const NAKED_DOMAIN_PATTERN: &str = r"\A(?i)[a-z0-9]+(?:[.\-][a-z0-9]+){0,126}\.[a-z]{2,13}\b/?";

const PHONE_PATTERN: &str =
    r"(?:(?:\+?[01][\x20*\-.\)]*)?(?:\(?\d{3}[\x20*\-.\)]*)?\d{3}[\x20*\-.\)]*\d{4})";

const REST_CORE_PATTERN: &str = concat!(
    // ASCII Emoticons
    r"(?:[<>]?[:;=8][\-o*']?[\)\]\(\[dDpP/:\}\{@|\\]|[\)\]\(\[dDpP/:\}\{@|\\][\-o*']?[:;=8][<>]?|</?3)",
    // HTML tags
    r"|<[^>\s]+>",
    // ASCII Arrows
    r"|[\-]+>|<[\-]+",
    // Twitter username
    r"|(?:@[\w_]+)",
    // Twitter hashtags
    r"|(?:#+[\w_]+[\w'_\-]*[\w_]+)",
    // Email addresses
    r"|[\w.+-]{1,64}@[\w-]{1,63}\.(?:[\w-]\.?){1,251}[\w-]",
    // ZWJ and skin tone modifier emojis (whitespace excluded, #3913)
    r"|\S(?:[\u{1F3FB}-\u{1F3FF}]?(?:\u{200D}\S[\u{1F3FB}-\u{1F3FF}]?)+|[\u{1F3FB}-\u{1F3FF}])",
    // Regional indicator and subdivision flags
    r"|(?:[\u{1F1E6}-\u{1F1FF}]{2}",
    r"|\u{1F3F4}\u{E0067}\u{E0062}\u{E0065}\u{E006E}\u{E0067}\u{E007F}",
    r"|\u{1F3F4}\u{E0067}\u{E0062}\u{E0073}\u{E0063}\u{E0074}\u{E007F}",
    r"|\u{1F3F4}\u{E0067}\u{E0062}\u{E0077}\u{E006C}\u{E0073}\u{E007F})",
    // Words with apostrophes or dashes
    r"|(?:[^\W\d_](?:[^\W\d_]|['\-_])+[^\W\d_])",
    // Numbers, including fractions, decimals, dates
    r"|(?:[+\-]?\d+[,/.:-]\d+[+\-]?)",
    // Words without apostrophes or dashes
    r"|(?:[\w_]+)",
    // Ellipsis dots (no newlines between dots, #1954)
    r"|(?:\.(?:[^\S\r\n]*\.){1,})",
    // Fallback single non-whitespace character
    r"|\S",
);

struct TweetRegexSet {
    url_explicit: BoundedRegex,
    naked_domain: BoundedRegex,
    rest_phone: BoundedRegex,
    rest_word: BoundedRegex,
    emoticon: BoundedRegex,
}

fn tweet_regex_set() -> &'static TweetRegexSet {
    static SET: OnceLock<TweetRegexSet> = OnceLock::new();
    SET.get_or_init(|| {
        let limits = RedosLimits {
            compiled_size_limit: 32 * 1024 * 1024,
            dfa_size_limit: 8 * 1024 * 1024,
            ..RedosLimits::default()
        };
        let rest_phone_src = format!(r"\A(?i)(?:{PHONE_PATTERN}|{REST_CORE_PATTERN})");
        let rest_word_src = format!(r"\A(?i)(?:{REST_CORE_PATTERN})");

        let url_res = BoundedRegex::new(URL_EXPLICIT_PATTERN, limits);
        // INVARIANT: Static linear-time URL pattern is valid and fits configured limits.
        let url_explicit = url_res.expect("static TweetTokenizer URL pattern must compile");

        let naked_res = BoundedRegex::new(NAKED_DOMAIN_PATTERN, limits);
        // INVARIANT: Static linear-time naked-domain pattern is valid and fits configured limits.
        let naked_domain = naked_res.expect("static naked-domain pattern compiles");

        let phone_res = BoundedRegex::new(&rest_phone_src, limits);
        // INVARIANT: Static linear-time phone+word pattern is valid and fits configured limits.
        let rest_phone = phone_res.expect("static TweetTokenizer phone+word pattern must compile");

        let word_res = BoundedRegex::new(&rest_word_src, limits);
        // INVARIANT: Static linear-time word pattern is valid and fits configured limits.
        let rest_word = word_res.expect("static TweetTokenizer word pattern must compile");

        let emo_res = BoundedRegex::new(EMOTICONS_PATTERN, limits);
        // INVARIANT: Static linear-time emoticon pattern is valid and fits configured limits.
        let emoticon = emo_res.expect("static TweetTokenizer emoticon pattern must compile");

        TweetRegexSet {
            url_explicit,
            naked_domain,
            rest_phone,
            rest_word,
            emoticon,
        }
    })
}

fn decode_cp1252_c1(code: u32) -> Option<char> {
    const TABLE: [Option<char>; 32] = [
        Some('\u{20AC}'), // 0x80
        None,             // 0x81
        Some('\u{201A}'), // 0x82
        Some('\u{0192}'), // 0x83
        Some('\u{201E}'), // 0x84
        Some('\u{2026}'), // 0x85
        Some('\u{2020}'), // 0x86
        Some('\u{2021}'), // 0x87
        Some('\u{02C6}'), // 0x88
        Some('\u{2030}'), // 0x89
        Some('\u{0160}'), // 0x8A
        Some('\u{2039}'), // 0x8B
        Some('\u{0152}'), // 0x8C
        None,             // 0x8D
        Some('\u{017D}'), // 0x8E
        None,             // 0x8F
        None,             // 0x90
        Some('\u{2018}'), // 0x91
        Some('\u{2019}'), // 0x92
        Some('\u{201C}'), // 0x93
        Some('\u{201D}'), // 0x94
        Some('\u{2022}'), // 0x95
        Some('\u{2013}'), // 0x96
        Some('\u{2014}'), // 0x97
        Some('\u{02DC}'), // 0x98
        Some('\u{2122}'), // 0x99
        Some('\u{0161}'), // 0x9A
        Some('\u{203A}'), // 0x9B
        Some('\u{0153}'), // 0x9C
        None,             // 0x9D
        Some('\u{017E}'), // 0x9E
        Some('\u{0178}'), // 0x9F
    ];
    if (0x80..=0x9F).contains(&code) {
        TABLE[(code - 0x80) as usize]
    } else {
        None
    }
}

fn decode_named_html_entity(name: &str) -> Option<char> {
    match name {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        "nbsp" => Some('\u{00A0}'),
        "iexcl" => Some('\u{00A1}'),
        "cent" => Some('\u{00A2}'),
        "pound" => Some('\u{00A3}'),
        "curren" => Some('\u{00A4}'),
        "yen" => Some('\u{00A5}'),
        "brvbar" => Some('\u{00A6}'),
        "sect" => Some('\u{00A7}'),
        "copy" => Some('\u{00A9}'),
        "laquo" => Some('\u{00AB}'),
        "not" => Some('\u{00AC}'),
        "reg" => Some('\u{00AE}'),
        "deg" => Some('\u{00B0}'),
        "plusmn" => Some('\u{00B1}'),
        "middot" => Some('\u{00B7}'),
        "raquo" => Some('\u{00BB}'),
        "iquest" => Some('\u{00BF}'),
        "times" => Some('\u{00D7}'),
        "divide" => Some('\u{00F7}'),
        "ndash" => Some('\u{2013}'),
        "mdash" => Some('\u{2014}'),
        "lsquo" => Some('\u{2018}'),
        "rsquo" => Some('\u{2019}'),
        "sbquo" => Some('\u{201A}'),
        "ldquo" => Some('\u{201C}'),
        "rdquo" => Some('\u{201D}'),
        "bdquo" => Some('\u{201E}'),
        "dagger" => Some('\u{2020}'),
        "Dagger" => Some('\u{2021}'),
        "bull" => Some('\u{2022}'),
        "hellip" => Some('\u{2026}'),
        "permil" => Some('\u{2030}'),
        "lsaquo" => Some('\u{2039}'),
        "rsaquo" => Some('\u{203A}'),
        "euro" => Some('\u{20AC}'),
        "trade" => Some('\u{2122}'),
        "larr" => Some('\u{2190}'),
        "uarr" => Some('\u{2191}'),
        "rarr" => Some('\u{2192}'),
        "darr" => Some('\u{2193}'),
        "harr" => Some('\u{2194}'),
        "spades" => Some('\u{2660}'),
        "clubs" => Some('\u{2663}'),
        "hearts" => Some('\u{2665}'),
        "diams" => Some('\u{2666}'),
        _ => None,
    }
}

/// Decode HTML numeric and common named entities; unknown entities are removed (`remove_illegal=true`).
fn replace_html_entities(text: &str) -> String {
    if !text.contains('&') {
        return text.to_owned();
    }

    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] == b'&' {
            // Find the next `;` before any `&` or whitespace.
            let mut j = i + 1;
            let mut found_semi = false;
            while j < bytes.len() {
                let b = bytes[j];
                if b == b';' {
                    found_semi = true;
                    break;
                }
                if b == b'&' || b.is_ascii_whitespace() {
                    break;
                }
                // Check non-ASCII whitespace safely.
                if b >= 0x80 {
                    let rest = &text[j..];
                    if let Some(ch) = rest.chars().next() {
                        if ch.is_whitespace() {
                            break;
                        }
                        j += ch.len_utf8();
                        continue;
                    }
                }
                j += 1;
            }

            if found_semi && j > i + 1 {
                let body = &text[i + 1..j];
                let decoded = if let Some(num_str) = body.strip_prefix('#') {
                    let parsed = if let Some(hex) = num_str
                        .strip_prefix('x')
                        .or_else(|| num_str.strip_prefix('X'))
                    {
                        u32::from_str_radix(hex, 16).ok()
                    } else {
                        num_str.parse::<u32>().ok()
                    };
                    parsed.and_then(|n| {
                        if (0x80..=0x9F).contains(&n) {
                            decode_cp1252_c1(n)
                        } else {
                            char::from_u32(n)
                        }
                    })
                } else {
                    decode_named_html_entity(body)
                };

                if let Some(ch) = decoded {
                    out.push(ch);
                }
                // Illegal/unknown entities are dropped to match upstream `remove_illegal=True`.
                i = j + 1;
                continue;
            }
        }

        // INVARIANT: `i < text.len()` on a valid UTF-8 boundary.
        let ch = text[i..].chars().next().expect("non-empty slice has char");
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn is_handle_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_forbidden_before_handle(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '!' | '@' | '#' | '$' | '%' | '&' | '*')
}

// DD:DQ-51 — Implement remove_handles as a linear pure-Rust scanner without lookaround.
// DD:DQ-54 — Provide remove_handles mirroring nltk.tokenize.casual.remove_handles.
/// Remove Twitter username handles (`@username`) from `text`, replacing each removed handle
/// with a single space.
pub fn remove_handles(text: &str) -> String {
    if !text.contains('@') {
        return text.to_owned();
    }

    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    let mut prev_char: Option<char> = None;

    while i < bytes.len() {
        if bytes[i] == b'@' && !prev_char.is_some_and(is_forbidden_before_handle) {
            let start = i + 1;
            let mut run = 0usize;
            while start + run < bytes.len() && is_handle_char(bytes[start + run]) {
                run += 1;
            }

            let matched_len = if run >= 15 {
                let after = start + 15;
                if after < bytes.len() && bytes[after] == b'@' {
                    None
                } else {
                    Some(15)
                }
            } else if run >= 1 {
                let after = start + run;
                if after < bytes.len() && bytes[after] == b'@' {
                    None
                } else {
                    Some(run)
                }
            } else {
                None
            };

            if let Some(len) = matched_len {
                out.push(' ');
                prev_char = Some(bytes[start + len - 1] as char);
                i = start + len;
                continue;
            }
        }

        // INVARIANT: `i < text.len()` on a valid UTF-8 boundary.
        let ch = text[i..].chars().next().expect("non-empty slice has char");
        out.push(ch);
        prev_char = Some(ch);
        i += ch.len_utf8();
    }

    out
}

// DD:DQ-54 — Provide reduce_lengthening collapsing runs of 3+ identical characters to 3.
/// Replace repeated character sequences of length 3 or greater with sequences of length 3.
pub fn reduce_lengthening(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev: Option<char> = None;
    let mut run = 0usize;

    for ch in text.chars() {
        if Some(ch) == prev {
            run += 1;
            if run <= 3 {
                out.push(ch);
            }
        } else {
            prev = Some(ch);
            run = 1;
            out.push(ch);
        }
    }
    out
}

/// Collapse runs of 4 or more identical non-alphanumeric characters to 3 (`HANG_RE`).
fn shorten_non_alnum_hangs(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev: Option<char> = None;
    let mut run = 0usize;

    for ch in text.chars() {
        if !ch.is_alphanumeric() {
            if Some(ch) == prev {
                run += 1;
                if run <= 3 {
                    out.push(ch);
                }
            } else {
                prev = Some(ch);
                run = 1;
                out.push(ch);
            }
        } else {
            prev = None;
            run = 0;
            out.push(ch);
        }
    }
    out
}

// DD:DQ-16 — Provide Default and builder methods on TweetTokenizerConfig.
// DD:DQ-54 — Expose TweetTokenizer configuration options matching upstream casual.py.
/// Configuration options for [`TweetTokenizer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TweetTokenizerConfig {
    /// Preserve original casing when `true`; lowercase non-emoticon tokens when `false`.
    pub preserve_case: bool,
    /// Collapse repeated characters of length >= 3 to length 3 when `true`.
    pub reduce_len: bool,
    /// Strip Twitter username handles (`@user`) before tokenization when `true`.
    pub strip_handles: bool,
    /// Match phone-number patterns as single tokens when `true`.
    pub match_phone_numbers: bool,
    /// Input size limits enforced before scanning.
    pub limits: TokenizeLimits,
}

impl Default for TweetTokenizerConfig {
    fn default() -> Self {
        Self {
            preserve_case: true,
            reduce_len: false,
            strip_handles: false,
            match_phone_numbers: true,
            limits: TokenizeLimits::default(),
        }
    }
}

impl TweetTokenizerConfig {
    /// Configure `preserve_case`.
    pub fn with_preserve_case(mut self, preserve_case: bool) -> Self {
        self.preserve_case = preserve_case;
        self
    }

    /// Configure `reduce_len`.
    pub fn with_reduce_len(mut self, reduce_len: bool) -> Self {
        self.reduce_len = reduce_len;
        self
    }

    /// Configure `strip_handles`.
    pub fn with_strip_handles(mut self, strip_handles: bool) -> Self {
        self.strip_handles = strip_handles;
        self
    }

    /// Configure `match_phone_numbers`.
    pub fn with_match_phone_numbers(mut self, match_phone_numbers: bool) -> Self {
        self.match_phone_numbers = match_phone_numbers;
        self
    }

    /// Configure [`TokenizeLimits`].
    pub fn with_limits(mut self, limits: TokenizeLimits) -> Self {
        self.limits = limits;
        self
    }
}

// DD:DQ-51 — Implement TweetTokenizer via linear-time BoundedRegex and pure-Rust guards.
// DD:DQ-54 — Provide Twitter/social-media aware tokenization without external regex crates.
/// Twitter-aware tokenizer preserving emoticons, hashtags, handles, URLs, and emoji sequences.
#[derive(Debug, Clone, Default)]
pub struct TweetTokenizer {
    config: TweetTokenizerConfig,
}

impl TweetTokenizer {
    /// Create a [`TweetTokenizer`] with default settings (`preserve_case=true`, `reduce_len=false`,
    /// `strip_handles=false`, `match_phone_numbers=true`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a [`TweetTokenizer`] from an explicit [`TweetTokenizerConfig`].
    pub fn with_config(config: TweetTokenizerConfig) -> Self {
        Self { config }
    }

    /// Configure `preserve_case`.
    pub fn with_preserve_case(mut self, preserve_case: bool) -> Self {
        self.config.preserve_case = preserve_case;
        self
    }

    /// Configure `reduce_len`.
    pub fn with_reduce_len(mut self, reduce_len: bool) -> Self {
        self.config.reduce_len = reduce_len;
        self
    }

    /// Configure `strip_handles`.
    pub fn with_strip_handles(mut self, strip_handles: bool) -> Self {
        self.config.strip_handles = strip_handles;
        self
    }

    /// Configure `match_phone_numbers`.
    pub fn with_match_phone_numbers(mut self, match_phone_numbers: bool) -> Self {
        self.config.match_phone_numbers = match_phone_numbers;
        self
    }

    /// Override the active [`TokenizeLimits`].
    pub fn with_limits(mut self, limits: TokenizeLimits) -> Self {
        self.config.limits = limits;
        self
    }

    /// Borrow the active [`TweetTokenizerConfig`].
    pub fn config(&self) -> &TweetTokenizerConfig {
        &self.config
    }
}

impl TokenizerI for TweetTokenizer {
    fn tokenize(&self, text: &str) -> Result<Vec<String>> {
        self.config.limits.check_input_bytes(text)?;

        let mut working = replace_html_entities(text);
        if self.config.strip_handles {
            working = remove_handles(&working);
        }
        if self.config.reduce_len {
            working = reduce_lengthening(&working);
        }
        let safe_text = shorten_non_alnum_hangs(&working);

        let regexes = tweet_regex_set();
        let rest_re = if self.config.match_phone_numbers {
            &regexes.rest_phone
        } else {
            &regexes.rest_word
        };

        let mut words = Vec::new();
        let mut pos = 0usize;

        while pos < safe_text.len() {
            let rem = &safe_text[pos..];
            // Skip leading whitespace before matching the next token.
            let Some(first_ch) = rem.chars().next() else {
                break;
            };
            if first_ch.is_whitespace() {
                pos += first_ch.len_utf8();
                continue;
            }

            let prev_char = safe_text[..pos].chars().next_back();
            let mut matched_len: Option<usize> = None;

            if let Some((_, end)) = regexes.url_explicit.find(rem)?
                && end > 0
            {
                matched_len = Some(end);
            }

            if matched_len.is_none()
                && prev_char != Some('@')
                && let Some((_, end)) = regexes.naked_domain.find(rem)?
                && end > 0
            {
                let next_after = rem[end..].chars().next();
                if next_after != Some('@') {
                    matched_len = Some(end);
                }
            }

            let token_len = match matched_len {
                Some(len) => len,
                None => match rest_re.find(rem)? {
                    Some((_, end)) if end > 0 => end,
                    _ => first_ch.len_utf8(),
                },
            };

            words.push(rem[..token_len].to_owned());
            pos += token_len;
        }

        if !self.config.preserve_case {
            for word in &mut words {
                if !regexes.emoticon.is_match(word)? {
                    *word = word.to_lowercase();
                }
            }
        }

        Ok(words)
    }

    fn span_tokenize(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        let tokens = self.tokenize(text)?;
        align_tokens(&tokens, text).map_err(|_| {
            NltkError::domain(
                "tokenize",
                "TweetTokenizer transformed input tokens so source span alignment is unavailable",
            )
        })
    }
}

// DD:DQ-54 — Provide casual_tokenize convenience wrapper mirroring nltk.tokenize.casual_tokenize.
/// Convenience function that tokenizes `text` using [`TweetTokenizer`].
///
/// # Errors
///
/// Returns an [`NltkError`] if input validation, configured limits, or delegated operations fail.
pub fn casual_tokenize(
    text: &str,
    preserve_case: bool,
    reduce_len: bool,
    strip_handles: bool,
    match_phone_numbers: bool,
) -> Result<Vec<String>> {
    TweetTokenizer::new()
        .with_preserve_case(preserve_case)
        .with_reduce_len(reduce_len)
        .with_strip_handles(strip_handles)
        .with_match_phone_numbers(match_phone_numbers)
        .tokenize(text)
}
