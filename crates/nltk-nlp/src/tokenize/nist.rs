//! NIST mteval-v14 tokenizer (`NISTTokenizer`) with offline Unicode general-category defaults
//! and optional `misc/perluniprops` archive loading via [`DataFinder`].
//!
//! Placed in `nltk-resf-nlp` so corpus-backed resource loading stays strictly unidirectional.

use std::collections::BTreeSet;

use nltk_resf_infra::data::DataFinder;
use nltk_resf_infra::redos::{BoundedRegex, RedosLimits};
use nltk_resf_infra::{NltkError, Result};
use nltk_resf_text::tokenize::TokenizerI;

/// Canonical NLTK data directory for `perluniprops` (`misc/perluniprops`).
pub const PERLUNIPROPS_RESOURCE_DIR: &str = "misc/perluniprops";

/// Unescape XML and Moses-specific entities matching `nltk.tokenize.util.xml_unescape`.
///
/// Replaces `&lt;`, `&gt;`, `&apos;`, `&quot;`, `&#124;`, `&#91;`, `&#93;`, and finally `&amp;`.
#[must_use]
pub fn xml_unescape(text: &str) -> String {
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&apos;", "'")
        .replace("&quot;", "\"")
        .replace("&#124;", "|")
        .replace("&#91;", "[")
        .replace("&#93;", "]")
        .replace("&amp;", "&")
}

#[derive(Debug, Clone)]
enum InternationalCharSets {
    /// Offline Unicode general-category predicates (`\P{N}` without whitespace, `\p{P}`, `\p{S}`).
    UnicodeCategories {
        non_num_re: BoundedRegex,
        punct_re: BoundedRegex,
        symbol_re: BoundedRegex,
    },
    /// Loaded character sets from `misc/perluniprops/{Number,Punctuation,Symbol}.txt`.
    PerlUniProps {
        /// Characters in `perluniprops/Number.txt` (which represent non-number `\P{N}` chars).
        non_number: BTreeSet<char>,
        /// Characters in `perluniprops/Punctuation.txt` (`\p{P}`).
        punctuation: BTreeSet<char>,
        /// Characters in `perluniprops/Symbol.txt` (`\p{S}`).
        symbol: BTreeSet<char>,
    },
}

impl InternationalCharSets {
    fn is_non_number(&self, ch: char) -> Result<bool> {
        match self {
            Self::UnicodeCategories { non_num_re, .. } => {
                let mut buf = [0u8; 4];
                non_num_re.is_match(ch.encode_utf8(&mut buf))
            }
            Self::PerlUniProps { non_number, .. } => Ok(non_number.contains(&ch)),
        }
    }

    fn is_punct(&self, ch: char) -> Result<bool> {
        match self {
            Self::UnicodeCategories { punct_re, .. } => {
                let mut buf = [0u8; 4];
                punct_re.is_match(ch.encode_utf8(&mut buf))
            }
            Self::PerlUniProps { punctuation, .. } => Ok(punctuation.contains(&ch)),
        }
    }

    fn is_symbol(&self, ch: char) -> Result<bool> {
        match self {
            Self::UnicodeCategories { symbol_re, .. } => {
                let mut buf = [0u8; 4];
                symbol_re.is_match(ch.encode_utf8(&mut buf))
            }
            Self::PerlUniProps { symbol, .. } => Ok(symbol.contains(&ch)),
        }
    }
}

fn replace_all_non_overlapping(
    rx: &BoundedRegex,
    text: &str,
    mut replacer: impl FnMut(&str) -> String,
) -> Result<String> {
    let spans = rx.find_all(text)?;
    if spans.is_empty() {
        return Ok(text.to_owned());
    }
    let mut out = String::with_capacity(text.len() + spans.len() * 2);
    let mut last = 0usize;
    for (start, end) in spans {
        out.push_str(&text[last..start]);
        out.push_str(&replacer(&text[start..end]));
        last = end;
    }
    out.push_str(&text[last..]);
    Ok(out)
}

fn replace_char_pairs(
    text: &str,
    mut pred_first: impl FnMut(char) -> Result<bool>,
    mut pred_second: impl FnMut(char) -> Result<bool>,
    format_pair: impl Fn(char, char) -> String,
) -> Result<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 16);
    let mut i = 0usize;
    while i < chars.len() {
        if i + 1 < chars.len() && pred_first(chars[i])? && pred_second(chars[i + 1])? {
            out.push_str(&format_pair(chars[i], chars[i + 1]));
            i += 2;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    Ok(out)
}

// DD:DQ-118 — Implement NISTTokenizer with offline Unicode defaults and DataFinder misc/perluniprops loader.
/// Port of the NIST `mteval-v14.pl` sentence tokenizer supporting Western and international modes.
#[derive(Debug, Clone)]
pub struct NISTTokenizer {
    punct_re: BoundedRegex,
    period_comma_pre_re: BoundedRegex,
    period_comma_fol_re: BoundedRegex,
    dash_digit_re: BoundedRegex,
    nonascii_re: BoundedRegex,
    intl_sets: InternationalCharSets,
}

impl NISTTokenizer {
    /// Construct an offline [`NISTTokenizer`] backed by Unicode general categories
    /// (`[^\p{N}\s]`, `\p{P}`, `\p{S}`) without requiring `misc/perluniprops`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn new() -> Result<Self> {
        let limits = RedosLimits::default();
        let intl_sets = InternationalCharSets::UnicodeCategories {
            non_num_re: BoundedRegex::new(r"^[^\p{N}\s]$", limits)?,
            punct_re: BoundedRegex::new(r"^\p{P}$", limits)?,
            symbol_re: BoundedRegex::new(r"^\p{S}$", limits)?,
        };
        Self::build(intl_sets, limits)
    }

    /// Construct a [`NISTTokenizer`] from explicit `perluniprops` character tables
    /// (`Number.txt` [non-number chars], `Punctuation.txt`, `Symbol.txt`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn from_props(
        number_chars: &str,
        punctuation_chars: &str,
        symbol_chars: &str,
    ) -> Result<Self> {
        let non_number: BTreeSet<char> = number_chars.trim().chars().collect();
        let punctuation: BTreeSet<char> = punctuation_chars.trim().chars().collect();
        let symbol: BTreeSet<char> = symbol_chars.trim().chars().collect();
        if non_number.is_empty() || punctuation.is_empty() || symbol.is_empty() {
            return Err(NltkError::domain(
                "tokenize",
                "perluniprops Number, Punctuation, and Symbol tables must be non-empty",
            ));
        }
        Self::build(
            InternationalCharSets::PerlUniProps {
                non_number,
                punctuation,
                symbol,
            },
            RedosLimits::default(),
        )
    }

    /// Load `misc/perluniprops/{Number,Punctuation,Symbol}.txt` through an explicit [`DataFinder`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn load(finder: &DataFinder) -> Result<Self> {
        let num = finder.load_text(&format!("{PERLUNIPROPS_RESOURCE_DIR}/Number.txt"))?;
        let punct = finder.load_text(&format!("{PERLUNIPROPS_RESOURCE_DIR}/Punctuation.txt"))?;
        let sym = finder.load_text(&format!("{PERLUNIPROPS_RESOURCE_DIR}/Symbol.txt"))?;
        Self::from_props(&num, &punct, &sym)
    }

    fn build(intl_sets: InternationalCharSets, limits: RedosLimits) -> Result<Self> {
        Ok(Self {
            punct_re: BoundedRegex::new(r"[\{-\~\[-\` -\&\(-\+\:-\@\/]", limits)?,
            period_comma_pre_re: BoundedRegex::new(r"[^0-9][.,]", limits)?,
            period_comma_fol_re: BoundedRegex::new(r"[.,][^0-9]", limits)?,
            dash_digit_re: BoundedRegex::new(r"[0-9]-", limits)?,
            nonascii_re: BoundedRegex::new(r"[\x00-\x7f]+", limits)?,
            intl_sets,
        })
    }

    /// Perform language-independent substitutions (`<skipped>`, XML unescape, `\u{2028}`).
    #[must_use]
    pub fn lang_independent_sub(&self, text: &str) -> String {
        let stripped = text.replace("<skipped>", "");
        let unescaped = xml_unescape(&stripped);
        unescaped.replace('\u{2028}', " ")
    }

    /// Tokenize `text` with configurable `lowercase` and `western_lang` flags.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn tokenize_with_options(
        &self,
        text: &str,
        lowercase: bool,
        western_lang: bool,
    ) -> Result<Vec<String>> {
        let mut s = self.lang_independent_sub(text);
        if western_lang {
            s = format!(" {s} ");
            if lowercase {
                s = s.to_lowercase();
            }
            s = replace_all_non_overlapping(&self.punct_re, &s, |m| format!(" {m} "))?;
            s = replace_all_non_overlapping(&self.period_comma_pre_re, &s, |m| {
                let mut cs = m.chars();
                match (cs.next(), cs.next()) {
                    (Some(c1), Some(c2)) => format!("{c1} {c2} "),
                    _ => m.to_owned(),
                }
            })?;
            s = replace_all_non_overlapping(&self.period_comma_fol_re, &s, |m| {
                let mut cs = m.chars();
                match (cs.next(), cs.next()) {
                    (Some(c1), Some(c2)) => format!(" {c1} {c2}"),
                    _ => m.to_owned(),
                }
            })?;
            s = replace_all_non_overlapping(&self.dash_digit_re, &s, |m| {
                let mut cs = m.chars();
                match (cs.next(), cs.next()) {
                    (Some(c1), Some(c2)) => format!("{c1} {c2} "),
                    _ => m.to_owned(),
                }
            })?;
        }
        Ok(s.split_whitespace().map(str::to_owned).collect())
    }

    /// Tokenize non-European / international text using ASCII padding and Unicode punctuation/symbol rules.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn international_tokenize(&self, text: &str, lowercase: bool) -> Result<Vec<String>> {
        let mut s = text.replace("<skipped>", "").replace('\u{2028}', " ");
        s = xml_unescape(&s);
        if lowercase {
            s = s.to_lowercase();
        }

        // Step 1: NONASCII = ([\x00-\x7f]+) -> " \1 "
        s = replace_all_non_overlapping(&self.nonascii_re, &s, |m| format!(" {m} "))?;

        // Step 2: PUNCT_1 = ([non_number])([punct]) -> "\1 \2 "
        s = replace_char_pairs(
            &s,
            |c| self.intl_sets.is_non_number(c),
            |c| self.intl_sets.is_punct(c),
            |c1, c2| format!("{c1} {c2} "),
        )?;

        // Step 3: PUNCT_2 = ([punct])([non_number]) -> " \1 \2"
        s = replace_char_pairs(
            &s,
            |c| self.intl_sets.is_punct(c),
            |c| self.intl_sets.is_non_number(c),
            |c1, c2| format!(" {c1} {c2}"),
        )?;

        // Step 4: SYMBOLS = ([symbol]) -> " \1 "
        let mut sym_out = String::with_capacity(s.len() + 16);
        for ch in s.chars() {
            if self.intl_sets.is_symbol(ch)? {
                sym_out.push(' ');
                sym_out.push(ch);
                sym_out.push(' ');
            } else {
                sym_out.push(ch);
            }
        }

        Ok(sym_out.split_whitespace().map(str::to_owned).collect())
    }
}

impl TokenizerI for NISTTokenizer {
    fn tokenize(&self, text: &str) -> Result<Vec<String>> {
        self.tokenize_with_options(text, false, true)
    }

    fn span_tokenize(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        let tokens = self.tokenize(text)?;
        nltk_resf_text::tokenize::align_tokens(&tokens, text)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn assert_doctest_parity(nist: &NISTTokenizer) {
        let s = "Good muffins cost $3.88 in New York.";
        assert_eq!(
            nist.tokenize(s).unwrap(),
            vec![
                "Good", "muffins", "cost", "$", "3.88", "in", "New", "York", "."
            ]
        );
        assert_eq!(
            nist.tokenize_with_options(s, true, true).unwrap(),
            vec![
                "good", "muffins", "cost", "$", "3.88", "in", "new", "york", "."
            ]
        );

        let albb = "Alibaba Group Holding Limited (Chinese: 阿里巴巴集团控股 有限公司) is a Chinese e-commerce company...";
        assert_eq!(
            &nist.international_tokenize(albb, false).unwrap()[..10],
            &[
                "Alibaba",
                "Group",
                "Holding",
                "Limited",
                "(",
                "Chinese",
                ":",
                "阿里巴巴集团控股",
                "有限公司",
                ")"
            ]
        );

        let amz = "Amazon.com, Inc. (/ˈæməzɒn/) is an American electronic commerce...";
        assert_eq!(
            &nist.international_tokenize(amz, false).unwrap()[..10],
            &[
                "Amazon",
                ".",
                "com",
                ",",
                "Inc",
                ".",
                "(",
                "/",
                "\u{02c8}\u{00e6}",
                "m"
            ]
        );

        let rkt = "Rakuten, Inc. (楽天株式会社 Rakuten Kabushiki-gaisha) is a Japanese electronic commerce and Internet company based in Tokyo.";
        assert_eq!(
            &nist.international_tokenize(rkt, false).unwrap()[..10],
            &[
                "Rakuten",
                ",",
                "Inc",
                ".",
                "(",
                "楽天株式会社",
                "Rakuten",
                "Kabushiki",
                "-",
                "gaisha"
            ]
        );

        // Issue #1926 doctest.
        let sent = "this is a foo\u{2604}sentence.";
        assert_eq!(
            nist.international_tokenize(sent, false).unwrap(),
            vec!["this", "is", "a", "foo", "\u{2604}", "sentence", "."]
        );
    }

    #[test]
    fn nist_offline_unicode_matches_nltk_doctests() {
        assert_eq!(
            xml_unescape(")&#124; &amp; &lt; &gt; &apos; &quot; &#93; &#91;"),
            ")| & < > ' \" ] ["
        );
        let nist = NISTTokenizer::new().unwrap();
        assert_doctest_parity(&nist);
    }

    #[test]
    fn nist_live_perluniprops_matches_nltk_doctests_when_archive_present() {
        // DD:DQ-170 — Prefer NLTK_DATA (OS path-list) over sibling nltk-original checkout.
        let finder = {
            let env_dirs: Vec<PathBuf> = std::env::var_os("NLTK_DATA")
                .map(|val| {
                    std::env::split_paths(&val)
                        .filter(|p| !p.as_os_str().is_empty() && p.is_dir())
                        .collect()
                })
                .unwrap_or_default();
            if !env_dirs.is_empty() {
                DataFinder::new(env_dirs)
            } else {
                let packages = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../../../nltk-original/nltk_data/packages");
                if !packages.is_dir() {
                    return;
                }
                DataFinder::new(vec![packages])
            }
        };
        if finder.find("misc/perluniprops/Number.txt").is_err() {
            return;
        }
        let nist = NISTTokenizer::load(&finder).unwrap();
        assert_doctest_parity(&nist);
    }
}
