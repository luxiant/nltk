//! Multilingual Toktok tokenizer ported from `tok-tok.pl` / `nltk.tokenize.toktok`.

use nltk_resf_infra::error::{NltkError, Result};

use super::{TokenizeLimits, TokenizerI, align_tokens};

const FUNKY_PUNCT_1: &str =
    "\u{060C};\u{061B}\u{00BF}!\"])}»›”\u{061F}\u{00A1}%\u{066A}°±©®\u{0964}\u{0965}\u{2026}";
const FUNKY_PUNCT_2: &str = "({[“‘„‚«‹「『";

const OPEN_PUNCT: &str = concat!(
    "([{\u{0f3a}\u{0f3c}\u{169b}\u{201a}\u{201e}\u{2045}\u{207d}",
    "\u{208d}\u{2329}\u{2768}\u{276a}\u{276c}\u{276e}\u{2770}\u{2772}",
    "\u{2774}\u{27c5}\u{27e6}\u{27e8}\u{27ea}\u{27ec}\u{27ee}\u{2983}",
    "\u{2985}\u{2987}\u{2989}\u{298b}\u{298d}\u{298f}\u{2991}\u{2993}",
    "\u{2995}\u{2997}\u{29d8}\u{29da}\u{29fc}\u{2e22}\u{2e24}\u{2e26}",
    "\u{2e28}\u{3008}\u{300a}\u{300c}\u{300e}\u{3010}\u{3014}\u{3016}",
    "\u{3018}\u{301a}\u{301d}\u{fd3e}\u{fe17}\u{fe35}\u{fe37}\u{fe39}",
    "\u{fe3b}\u{fe3d}\u{fe3f}\u{fe41}\u{fe43}\u{fe47}\u{fe59}\u{fe5b}",
    "\u{fe5d}\u{ff08}\u{ff3b}\u{ff5b}\u{ff5f}\u{ff62}",
);

const CLOSE_PUNCT: &str = concat!(
    ")]}\u{0f3b}\u{0f3d}\u{169c}\u{2046}\u{207e}\u{208e}\u{232a}",
    "\u{2769}\u{276b}\u{276d}\u{276f}\u{2771}\u{2773}\u{2775}\u{27c6}",
    "\u{27e7}\u{27e9}\u{27eb}\u{27ed}\u{27ef}\u{2984}\u{2986}\u{2988}",
    "\u{298a}\u{298c}\u{298e}\u{2990}\u{2992}\u{2994}\u{2996}\u{2998}",
    "\u{29d9}\u{29db}\u{29fd}\u{2e23}\u{2e25}\u{2e27}\u{2e29}\u{3009}",
    "\u{300b}\u{300d}\u{300f}\u{3011}\u{3015}\u{3017}\u{3019}\u{301b}",
    "\u{301e}\u{301f}\u{fd3f}\u{fe18}\u{fe36}\u{fe38}\u{fe3a}\u{fe3c}",
    "\u{fe3e}\u{fe40}\u{fe42}\u{fe44}\u{fe48}\u{fe5a}\u{fe5c}\u{fe5e}",
    "\u{ff09}\u{ff3d}\u{ff5d}\u{ff60}\u{ff63}",
);

const CURRENCY_SYM: &str = concat!(
    "$\u{00a2}\u{00a3}\u{00a4}\u{00a5}\u{058f}\u{060b}\u{09f2}\u{09f3}\u{09fb}",
    "\u{0af1}\u{0bf9}\u{0e3f}\u{17db}\u{20a0}\u{20a1}\u{20a2}\u{20a3}",
    "\u{20a4}\u{20a5}\u{20a6}\u{20a7}\u{20a8}\u{20a9}\u{20aa}\u{20ab}",
    "\u{20ac}\u{20ad}\u{20ae}\u{20af}\u{20b0}\u{20b1}\u{20b2}\u{20b3}",
    "\u{20b4}\u{20b5}\u{20b6}\u{20b7}\u{20b8}\u{20b9}\u{20ba}\u{a838}",
    "\u{fdfc}\u{fe69}\u{ff04}\u{ffe0}\u{ffe1}\u{ffe5}\u{ffe6}",
);

fn pad_both(text: &str, set: &str) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    for c in text.chars() {
        if set.contains(c) {
            out.push(' ');
            out.push(c);
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    out
}

fn pad_after(text: &str, set: &str) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    for c in text.chars() {
        out.push(c);
        if set.contains(c) {
            out.push(' ');
        }
    }
    out
}

fn pad_runs_of_char(text: &str, target: char) -> String {
    let mut out = String::with_capacity(text.len() + 8);
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == target && chars.peek() == Some(&target) {
            out.push(' ');
            out.push(target);
            while chars.peek() == Some(&target) {
                if let Some(next_c) = chars.next() {
                    out.push(next_c);
                }
            }
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    out
}

/// Replace `:(?!//)` with ` : `.
fn sub_url_foe_1(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 8);
    let mut i = 0usize;
    while i < text.len() {
        let rest = &text[i..];
        if rest.starts_with(':') && !rest.starts_with("://") {
            out.push_str(" : ");
            i += 1;
        } else {
            // INVARIANT: `i < text.len()` guarantees at least one scalar value.
            let c = rest.chars().next().expect("non-empty remainder");
            out.push(c);
            i += c.len_utf8();
        }
    }
    out
}

/// Replace `\?(?!\S)` with ` ? `.
fn sub_url_foe_2(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 8);
    for (idx, &c) in chars.iter().enumerate() {
        if c == '?' {
            let next_is_non_ws = idx + 1 < chars.len() && !chars[idx + 1].is_whitespace();
            if !next_is_non_ws {
                out.push_str(" ? ");
                continue;
            }
        }
        out.push(c);
    }
    out
}

/// Replace `(:\/\/)[\S+\.\S+\/\S+][\/]` with ` / ` (matches upstream `URL_FOE_3` character class).
fn sub_url_foe_3(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < text.len() {
        let rest = &text[i..];
        if let Some(after_scheme) = rest.strip_prefix("://")
            && let Some(mid) = after_scheme.chars().next()
            && (!mid.is_whitespace() || mid == '+' || mid == '.' || mid == '/')
        {
            let after_mid = &after_scheme[mid.len_utf8()..];
            if after_mid.starts_with('/') {
                out.push_str(" / ");
                i += 3 + mid.len_utf8() + 1;
                continue;
            }
        }
        // INVARIANT: `i < text.len()` guarantees at least one scalar value.
        let c = rest.chars().next().expect("non-empty remainder");
        out.push(c);
        i += c.len_utf8();
    }
    out
}

/// Replace `(?<!,)([,،])(?![,\d])` with ` \1 `.
fn sub_comma_in_num(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 8);
    for (idx, &c) in chars.iter().enumerate() {
        if c == ',' || c == '\u{060C}' {
            let prev_is_comma = idx > 0 && chars[idx - 1] == ',';
            let next_is_comma_or_digit =
                idx + 1 < chars.len() && (chars[idx + 1] == ',' || chars[idx + 1].is_numeric());
            if !prev_is_comma && !next_is_comma_or_digit {
                out.push(' ');
                out.push(c);
                out.push(' ');
                continue;
            }
        }
        out.push(c);
    }
    out
}

/// Replace `(?<!\.)\.$` with ` .`.
fn sub_final_period_1(text: &str) -> String {
    if text.ends_with('.') && !text.ends_with("..") {
        let mut out = String::with_capacity(text.len() + 1);
        out.push_str(&text[..text.len() - 1]);
        out.push_str(" .");
        out
    } else {
        text.to_owned()
    }
}

/// Replace `(?<!\.)\.\s*(["'’»›”]) *$` with ` . \1`.
fn sub_final_period_2(text: &str) -> String {
    let no_trailing_spaces = text.trim_end_matches(' ');
    let Some(quote) = no_trailing_spaces.chars().last() else {
        return text.to_owned();
    };
    if !matches!(
        quote,
        '"' | '\'' | '\u{2019}' | '\u{00BB}' | '\u{203A}' | '\u{201D}'
    ) {
        return text.to_owned();
    }

    let before_quote = &no_trailing_spaces[..no_trailing_spaces.len() - quote.len_utf8()];
    let before_ws = before_quote.trim_end();
    if before_ws.ends_with('.') && !before_ws.ends_with("..") {
        let dot_pos = before_ws.len() - 1;
        let mut out = String::with_capacity(dot_pos + 4 + quote.len_utf8());
        out.push_str(&text[..dot_pos]);
        out.push_str(" . ");
        out.push(quote);
        return out;
    }
    text.to_owned()
}

fn collapse_ascii_spaces(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = false;
    for c in text.chars() {
        if c == ' ' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            prev_space = false;
            out.push(c);
        }
    }
    out
}

// DD:DQ-51 — Implement ToktokTokenizer with pure-Rust linear-time rules without lookaround regex.
// DD:DQ-54 — Provide ToktokTokenizer supporting multilingual punctuation, currency, and URL preservation.
/// Multilingual Toktok word tokenizer assuming one sentence per line.
#[derive(Debug, Clone, Default)]
pub struct ToktokTokenizer {
    limits: TokenizeLimits,
}

impl ToktokTokenizer {
    /// Create a [`ToktokTokenizer`] with default [`TokenizeLimits`].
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

    /// Tokenize `text` and return the space-joined string form (matching `return_str=True`).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn tokenize_to_string(&self, text: &str) -> Result<String> {
        self.limits.check_input_bytes(text)?;

        let mut s = text.replace('\u{00A0}', " ");
        s = pad_both(&s, FUNKY_PUNCT_1);
        s = pad_both(&s, FUNKY_PUNCT_2);
        s = sub_url_foe_1(&s);
        s = sub_url_foe_2(&s);
        s = sub_url_foe_3(&s);
        s = s.replace(" /", " / ");
        s = s.replace("& ", "&amp; ");
        s = s.replace('\t', " &#9; ");
        s = s.replace('|', " &#124; ");
        s = pad_after(&s, OPEN_PUNCT);
        s = pad_after(&s, CLOSE_PUNCT);
        s = pad_runs_of_char(&s, ',');
        s = sub_comma_in_num(&s);
        s = pad_both(&s, "'’`");
        s = s.replace(" ` ` ", " `` ");
        s = s.replace(" ' ' ", " '' ");
        s = pad_after(&s, CURRENCY_SYM);
        s = pad_both(&s, "–—");
        s = pad_runs_of_char(&s, '-');
        s = pad_runs_of_char(&s, '.');
        s = sub_final_period_1(&s);
        s = sub_final_period_2(&s);
        s = collapse_ascii_spaces(&s);
        Ok(s.trim().to_owned())
    }
}

impl TokenizerI for ToktokTokenizer {
    fn tokenize(&self, text: &str) -> Result<Vec<String>> {
        let joined = self.tokenize_to_string(text)?;
        Ok(joined.split_whitespace().map(ToOwned::to_owned).collect())
    }

    fn span_tokenize(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        let tokens = self.tokenize(text)?;
        align_tokens(&tokens, text).map_err(|_| {
            NltkError::domain(
                "tokenize",
                "ToktokTokenizer transformed input tokens so source span alignment is unavailable",
            )
        })
    }
}
