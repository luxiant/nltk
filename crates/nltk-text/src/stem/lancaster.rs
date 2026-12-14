//! Lancaster (Paice/Husk) stemming algorithm with rule validation,
//! prefix stripping, token length caps, and cycle iteration bounds.

use std::collections::BTreeMap;

use nltk_resf_infra::{NltkError, Result};

use super::{StemmerI, check_stem_token_len};

/// Default maximum word length accepted by `LancasterStemmer` (CWE-770 guard).
// DD:DQ-60 — Named upper-bound constant preventing quadratic rule rescans.
// DD:DQ-62 — Align LancasterStemmer word length bound with upstream CWE-770 cap.
pub const DEFAULT_LANCASTER_MAX_WORD_LEN: usize = 1000;

/// Default maximum rule application iterations per token to prevent custom-rule cycles.
// DD:DQ-60 — Named upper-bound constant preventing infinite loops in custom Lancaster rules.
// DD:DQ-62 — Bound LancasterStemmer rule loop iterations.
pub const DEFAULT_LANCASTER_MAX_ITERATIONS: usize = 256;

const DEFAULT_RULES: &[&str] = &[
    "ai*2.",
    "a*1.",
    "bb1.",
    "city3s.",
    "ci2>",
    "cn1t>",
    "dd1.",
    "dei3y>",
    "deec2ss.",
    "dee1.",
    "de2>",
    "dooh4>",
    "e1>",
    "feil1v.",
    "fi2>",
    "gni3>",
    "gai3y.",
    "ga2>",
    "gg1.",
    "ht*2.",
    "hsiug5ct.",
    "hsi3>",
    "i*1.",
    "i1y>",
    "ji1d.",
    "juf1s.",
    "ju1d.",
    "jo1d.",
    "jeh1r.",
    "jrev1t.",
    "jsim2t.",
    "jn1d.",
    "j1s.",
    "lbaifi6.",
    "lbai4y.",
    "lba3>",
    "lbi3.",
    "lib2l>",
    "lc1.",
    "lufi4y.",
    "luf3>",
    "lu2.",
    "lai3>",
    "lau3>",
    "la2>",
    "ll1.",
    "mui3.",
    "mu*2.",
    "msi3>",
    "mm1.",
    "nois4j>",
    "noix4ct.",
    "noi3>",
    "nai3>",
    "na2>",
    "nee0.",
    "ne2>",
    "nn1.",
    "pihs4>",
    "pp1.",
    "re2>",
    "rae0.",
    "ra2.",
    "ro2>",
    "ru2>",
    "rr1.",
    "rt1>",
    "rei3y>",
    "sei3y>",
    "sis2.",
    "si2>",
    "ssen4>",
    "ss0.",
    "suo3>",
    "su*2.",
    "s*1>",
    "s0.",
    "tacilp4y.",
    "ta2>",
    "tnem4>",
    "tne3>",
    "tna3>",
    "tpir2b.",
    "tpro2b.",
    "tcud1.",
    "tpmus2.",
    "tpec2iv.",
    "tulo2v.",
    "tsis0.",
    "tsi3>",
    "tt1.",
    "uqi3.",
    "ugo1.",
    "vis3j>",
    "vie0.",
    "vi2>",
    "ylb1>",
    "yli3y>",
    "ylp0.",
    "yl2>",
    "ygo1.",
    "yhp1.",
    "ymo1.",
    "ypo1.",
    "yti3>",
    "yte3>",
    "ytl2.",
    "yrtsi5.",
    "yra3>",
    "yro3>",
    "yfi3.",
    "ycn2t>",
    "yca3>",
    "zi2>",
    "zy1s.",
];

const PREFIXES: &[&str] = &[
    "kilo", "micro", "milli", "intra", "ultra", "mega", "nano", "pico", "pseudo",
];

#[derive(Debug, Clone)]
struct ParsedRule {
    ending: Vec<char>,
    intact_only: bool,
    remove_total: usize,
    append: Vec<char>,
    stop_after: bool,
}

/// Pure-Rust Lancaster (Paice/Husk) stemmer with compiled rules and cycle protection.
// DD:F-3 — Deterministic BTreeMap rule indexing and Send + Sync immutability.
// DD:DQ-62 — Implement LancasterStemmer with built-in/custom rules, prefix stripping, and cycle bounds.
#[derive(Debug, Clone)]
pub struct LancasterStemmer {
    rules_by_last_char: BTreeMap<char, Vec<ParsedRule>>,
    strip_prefix: bool,
    max_word_len: usize,
    max_iterations: usize,
}

impl Default for LancasterStemmer {
    fn default() -> Self {
        Self::new()
    }
}

impl LancasterStemmer {
    /// Construct a `LancasterStemmer` with the built-in 116-rule Paice/Husk table.
    #[must_use]
    pub fn new() -> Self {
        // INVARIANT: DEFAULT_RULES is a compile-time constant table of valid Paice/Husk rules.
        let rules = parse_rule_table(DEFAULT_RULES).expect("built-in Lancaster rules are valid");
        Self {
            rules_by_last_char: rules,
            strip_prefix: false,
            max_word_len: DEFAULT_LANCASTER_MAX_WORD_LEN,
            max_iterations: DEFAULT_LANCASTER_MAX_ITERATIONS,
        }
    }

    /// Construct a `LancasterStemmer` from custom Paice/Husk rule strings.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    // DD:DQ-60 — Report invalid custom Lancaster rules as NltkError::Domain { module: "stem", .. }.
    pub fn with_rules<S: AsRef<str>>(rules: &[S]) -> Result<Self> {
        let refs: Vec<&str> = rules.iter().map(AsRef::as_ref).collect();
        let parsed = parse_rule_table(&refs)?;
        Ok(Self {
            rules_by_last_char: parsed,
            strip_prefix: false,
            max_word_len: DEFAULT_LANCASTER_MAX_WORD_LEN,
            max_iterations: DEFAULT_LANCASTER_MAX_ITERATIONS,
        })
    }

    /// Enable or disable optional metric/scientific prefix stripping (`strip_prefix_flag`).
    #[must_use]
    pub fn with_strip_prefix(mut self, strip_prefix: bool) -> Self {
        self.strip_prefix = strip_prefix;
        self
    }

    /// Override the maximum accepted word length in Unicode scalar values.
    #[must_use]
    pub fn with_max_word_len(mut self, max_word_len: usize) -> Self {
        self.max_word_len = max_word_len;
        self
    }

    /// Override the maximum number of stemming iterations per token.
    #[must_use]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    fn strip_prefix_str(word: &str) -> &str {
        for prefix in PREFIXES {
            if let Some(rest) = word.strip_prefix(prefix) {
                return rest;
            }
        }
        word
    }

    fn last_letter_position(chars: &[char]) -> Option<usize> {
        let mut last = None;
        for (idx, &ch) in chars.iter().enumerate() {
            if ch.is_alphabetic() {
                last = Some(idx);
            } else {
                break;
            }
        }
        last
    }

    fn is_acceptable(chars: &[char], remove_total: usize) -> bool {
        if chars.is_empty() || remove_total > chars.len() {
            return false;
        }
        let remaining = chars.len() - remove_total;
        if is_lancaster_vowel(chars[0]) {
            remaining >= 2
        } else {
            remaining >= 3
                && (chars.get(1).is_some_and(|&c| is_lancaster_vowel(c))
                    || chars.get(2).is_some_and(|&c| is_lancaster_vowel(c)))
        }
    }
}

fn is_lancaster_vowel(ch: char) -> bool {
    matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u' | 'y')
}

fn parse_single_rule(rule: &str) -> Result<(char, ParsedRule)> {
    let bytes = rule.as_bytes();
    let mut pos = 0;
    while pos < bytes.len() && bytes[pos].is_ascii_lowercase() {
        pos += 1;
    }
    if pos == 0 {
        return Err(NltkError::domain(
            "stem",
            format!("invalid Lancaster rule '{rule}': missing ending letters"),
        ));
    }
    let ending_reversed = &rule[..pos];
    let first_letter = ending_reversed.chars().next().ok_or_else(|| {
        NltkError::domain(
            "stem",
            format!("invalid Lancaster rule '{rule}': empty ending"),
        )
    })?;

    let intact_only = if pos < bytes.len() && bytes[pos] == b'*' {
        pos += 1;
        true
    } else {
        false
    };

    if pos >= bytes.len() || !bytes[pos].is_ascii_digit() {
        return Err(NltkError::domain(
            "stem",
            format!("invalid Lancaster rule '{rule}': missing remove count digit"),
        ));
    }
    let remove_total = usize::from(bytes[pos] - b'0');
    pos += 1;

    let append_start = pos;
    while pos < bytes.len() && bytes[pos].is_ascii_lowercase() {
        pos += 1;
    }
    let append_str = &rule[append_start..pos];

    let stop_after = if pos == bytes.len() {
        false
    } else if pos + 1 == bytes.len() && matches!(bytes[pos], b'>' | b'.') {
        bytes[pos] == b'.'
    } else {
        return Err(NltkError::domain(
            "stem",
            format!("invalid Lancaster rule '{rule}': unexpected trailing characters"),
        ));
    };

    Ok((
        first_letter,
        ParsedRule {
            ending: ending_reversed.chars().rev().collect(),
            intact_only,
            remove_total,
            append: append_str.chars().collect(),
            stop_after,
        },
    ))
}

fn parse_rule_table(rules: &[&str]) -> Result<BTreeMap<char, Vec<ParsedRule>>> {
    let mut table: BTreeMap<char, Vec<ParsedRule>> = BTreeMap::new();
    for rule in rules {
        let (key, parsed) = parse_single_rule(rule)?;
        table.entry(key).or_default().push(parsed);
    }
    Ok(table)
}

impl StemmerI for LancasterStemmer {
    // DD:DQ-61 — Implement thread-safe StemmerI::stem returning Result<String>.
    fn stem(&self, word: &str) -> Result<String> {
        let lowered = word.to_lowercase();
        let prepared = if self.strip_prefix {
            Self::strip_prefix_str(&lowered)
        } else {
            lowered.as_str()
        };

        check_stem_token_len(prepared, self.max_word_len, "LancasterStemmer")?;
        if prepared.is_empty() {
            return Ok(String::new());
        }

        let intact: Vec<char> = prepared.chars().collect();
        let mut current = intact.clone();
        let mut iterations = 0usize;

        while let Some(last_pos) = Self::last_letter_position(&current) {
            let last_char = current[last_pos];
            let Some(rules) = self.rules_by_last_char.get(&last_char) else {
                break;
            };

            let mut applied = false;
            let mut stop_now = false;
            for rule in rules {
                if current.ends_with(&rule.ending) {
                    if rule.intact_only && current != intact {
                        continue;
                    }
                    if Self::is_acceptable(&current, rule.remove_total) {
                        let new_len = current.len() - rule.remove_total;
                        current.truncate(new_len);
                        current.extend_from_slice(&rule.append);
                        applied = true;
                        stop_now = rule.stop_after;
                        break;
                    }
                }
            }

            if !applied || stop_now {
                break;
            }

            iterations += 1;
            if iterations >= self.max_iterations {
                return Err(NltkError::domain(
                    "stem",
                    format!(
                        "LancasterStemmer exceeded maximum rule iterations ({})",
                        self.max_iterations
                    ),
                ));
            }
        }

        Ok(current.into_iter().collect())
    }
}
