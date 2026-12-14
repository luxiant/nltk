//! Porter stemming algorithm supporting `OriginalAlgorithm`, `MartinExtensions`,
//! and `NltkExtensions` modes with linear-time vowel/consonant classification.

use nltk_resf_infra::Result;

use super::{DEFAULT_MAX_STEM_TOKEN_LEN, StemmerI, check_stem_token_len};

/// Mode selecting which historical Porter algorithm rule set to apply.
// DD:DQ-16 — Mark extensible public enums #[non_exhaustive] for forward compatibility.
// DD:DQ-62 — Support PorterStemmer OriginalAlgorithm, MartinExtensions, and NltkExtensions modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum PorterMode {
    /// Faithful implementation of Porter (1980).
    OriginalAlgorithm,
    /// Martin Porter's frozen website extensions.
    MartinExtensions,
    /// NLTK default extensions including the irregular forms pool.
    #[default]
    NltkExtensions,
}

/// Pure-Rust Porter stemmer (Porter 1980) with O(n) consonant classification.
// DD:DQ-62 — Pure-Rust PorterStemmer with three modes and Send + Sync immutability.
#[derive(Debug, Clone)]
pub struct PorterStemmer {
    mode: PorterMode,
    max_token_len: usize,
}

impl Default for PorterStemmer {
    fn default() -> Self {
        Self::new()
    }
}

impl PorterStemmer {
    /// Construct a `PorterStemmer` using the default `PorterMode::NltkExtensions`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            mode: PorterMode::NltkExtensions,
            max_token_len: DEFAULT_MAX_STEM_TOKEN_LEN,
        }
    }

    /// Construct a `PorterStemmer` with the requested rule mode.
    #[must_use]
    pub fn with_mode(mode: PorterMode) -> Self {
        Self {
            mode,
            max_token_len: DEFAULT_MAX_STEM_TOKEN_LEN,
        }
    }

    /// Override the maximum accepted token length in Unicode scalar values.
    #[must_use]
    pub fn with_max_token_len(mut self, max_token_len: usize) -> Self {
        self.max_token_len = max_token_len;
        self
    }

    /// Return the active Porter algorithm mode.
    #[must_use]
    pub fn mode(&self) -> PorterMode {
        self.mode
    }

    /// Return the maximum accepted token length.
    #[must_use]
    pub fn max_token_len(&self) -> usize {
        self.max_token_len
    }

    /// Stem `word`, optionally preserving original letter case (`to_lowercase = false`).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured
    /// limits, or delegated operations fail.
    // DD:DQ-60 — Enforce token length upper bound via InvalidArgument.
    // DD:DQ-62 — Provide stem_with_case for upstream to_lowercase parity.
    pub fn stem_with_case(&self, word: &str, to_lowercase: bool) -> Result<String> {
        check_stem_token_len(word, self.max_token_len, "PorterStemmer")?;
        if word.is_empty() {
            return Ok(String::new());
        }

        let lower_or_raw: String = if to_lowercase {
            word.to_lowercase()
        } else {
            word.to_owned()
        };

        if self.mode == PorterMode::NltkExtensions
            && let Some(irregular) = irregular_pool_lookup(&lower_or_raw)
        {
            return Ok(irregular.to_owned());
        }

        if self.mode != PorterMode::OriginalAlgorithm && word.chars().count() <= 2 {
            return Ok(lower_or_raw);
        }

        let mut stem: Vec<char> = lower_or_raw.chars().collect();
        stem = self.step1a(stem);
        stem = self.step1b(stem);
        stem = self.step1c(stem);
        stem = self.step2(stem);
        stem = self.step3(stem);
        stem = self.step4(stem);
        stem = self.step5a(stem);
        stem = self.step5b(stem);
        Ok(stem.into_iter().collect())
    }

    fn is_vowel_literal(ch: char) -> bool {
        matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u')
    }

    /// Single-pass O(n) consonant classification preventing CWE-674/CWE-407 on long `'y'` runs.
    fn consonant_flags(chars: &[char]) -> Vec<bool> {
        let mut flags = Vec::with_capacity(chars.len());
        for (i, &ch) in chars.iter().enumerate() {
            if Self::is_vowel_literal(ch) {
                flags.push(false);
            } else if ch == 'y' {
                flags.push(if i == 0 { true } else { !flags[i - 1] });
            } else {
                flags.push(true);
            }
        }
        flags
    }

    fn is_consonant(chars: &[char], mut idx: usize) -> bool {
        let ch = chars[idx];
        if Self::is_vowel_literal(ch) {
            return false;
        }
        if ch == 'y' {
            let mut negate = false;
            while idx > 0 && chars[idx] == 'y' {
                negate = !negate;
                idx -= 1;
            }
            return Self::is_vowel_literal(chars[idx]) == negate;
        }
        true
    }

    fn measure(chars: &[char]) -> usize {
        let flags = Self::consonant_flags(chars);
        let mut count = 0;
        for pair in flags.windows(2) {
            if !pair[0] && pair[1] {
                count += 1;
            }
        }
        count
    }

    fn has_positive_measure(chars: &[char]) -> bool {
        Self::measure(chars) > 0
    }

    fn contains_vowel(chars: &[char]) -> bool {
        Self::consonant_flags(chars).into_iter().any(|c| !c)
    }

    fn ends_double_consonant(chars: &[char]) -> bool {
        let n = chars.len();
        n >= 2 && chars[n - 1] == chars[n - 2] && Self::is_consonant(chars, n - 1)
    }

    fn ends_cvc(&self, chars: &[char]) -> bool {
        let n = chars.len();
        let standard = n >= 3
            && Self::is_consonant(chars, n - 3)
            && !Self::is_consonant(chars, n - 2)
            && Self::is_consonant(chars, n - 1)
            && !matches!(chars[n - 1], 'w' | 'x' | 'y');
        let nltk_short = self.mode == PorterMode::NltkExtensions
            && n == 2
            && !Self::is_consonant(chars, 0)
            && Self::is_consonant(chars, 1);
        standard || nltk_short
    }

    fn ends_with(chars: &[char], suffix: &str) -> bool {
        let suf_len = suffix.chars().count();
        if chars.len() < suf_len {
            return false;
        }
        chars[chars.len() - suf_len..]
            .iter()
            .copied()
            .eq(suffix.chars())
    }

    fn replace_suffix(chars: &[char], suffix: &str, replacement: &str) -> Vec<char> {
        let suf_len = suffix.chars().count();
        let mut out = Vec::with_capacity(chars.len() - suf_len + replacement.len());
        out.extend_from_slice(&chars[..chars.len() - suf_len]);
        out.extend(replacement.chars());
        out
    }

    fn apply_rule_list<F>(&self, word: Vec<char>, rules: &[(&str, &str, Option<F>)]) -> Vec<char>
    where
        F: Fn(&[char]) -> bool,
    {
        for (suffix, replacement, cond) in rules {
            if *suffix == "*d" && Self::ends_double_consonant(&word) {
                let stem = &word[..word.len() - 2];
                let ok = match cond {
                    Some(f) => f(stem),
                    None => true,
                };
                if ok {
                    let mut out = stem.to_vec();
                    out.extend(replacement.chars());
                    return out;
                }
                return word;
            }
            if Self::ends_with(&word, suffix) {
                let stem_len = word.len() - suffix.chars().count();
                let stem = &word[..stem_len];
                let ok = match cond {
                    Some(f) => f(stem),
                    None => true,
                };
                if ok {
                    let mut out = stem.to_vec();
                    out.extend(replacement.chars());
                    return out;
                }
                return word;
            }
        }
        word
    }

    fn step1a(&self, word: Vec<char>) -> Vec<char> {
        if self.mode == PorterMode::NltkExtensions
            && Self::ends_with(&word, "ies")
            && word.len() == 4
        {
            return Self::replace_suffix(&word, "ies", "ie");
        }
        let none: Option<fn(&[char]) -> bool> = None;
        self.apply_rule_list(
            word,
            &[
                ("sses", "ss", none),
                ("ies", "i", none),
                ("ss", "ss", none),
                ("s", "", none),
            ],
        )
    }

    fn step1b(&self, word: Vec<char>) -> Vec<char> {
        if self.mode == PorterMode::NltkExtensions && Self::ends_with(&word, "ied") {
            return if word.len() == 4 {
                Self::replace_suffix(&word, "ied", "ie")
            } else {
                Self::replace_suffix(&word, "ied", "i")
            };
        }

        if Self::ends_with(&word, "eed") {
            let stem = &word[..word.len() - 3];
            if Self::measure(stem) > 0 {
                return Self::replace_suffix(&word, "eed", "ee");
            }
            return word;
        }

        let mut intermediate: Option<Vec<char>> = None;
        for suffix in ["ed", "ing"] {
            if Self::ends_with(&word, suffix) {
                let candidate = Self::replace_suffix(&word, suffix, "");
                if Self::contains_vowel(&candidate) {
                    intermediate = Some(candidate);
                    break;
                }
            }
        }

        let Some(inter) = intermediate else {
            return word;
        };

        if Self::ends_with(&inter, "at") {
            return Self::replace_suffix(&inter, "at", "ate");
        }
        if Self::ends_with(&inter, "bl") {
            return Self::replace_suffix(&inter, "bl", "ble");
        }
        if Self::ends_with(&inter, "iz") {
            return Self::replace_suffix(&inter, "iz", "ize");
        }
        if Self::ends_double_consonant(&inter) {
            let last = inter[inter.len() - 1];
            if !matches!(last, 'l' | 's' | 'z') {
                let mut out = inter[..inter.len() - 1].to_vec();
                out.shrink_to_fit();
                return out;
            }
            return inter;
        }
        if Self::measure(&inter) == 1 && self.ends_cvc(&inter) {
            let mut out = inter;
            out.push('e');
            return out;
        }
        inter
    }

    fn step1c(&self, word: Vec<char>) -> Vec<char> {
        if Self::ends_with(&word, "y") {
            let stem = &word[..word.len() - 1];
            let cond = if self.mode == PorterMode::NltkExtensions {
                stem.len() > 1 && Self::is_consonant(stem, stem.len() - 1)
            } else {
                Self::contains_vowel(stem)
            };
            if cond {
                return Self::replace_suffix(&word, "y", "i");
            }
        }
        word
    }

    fn step2(&self, mut word: Vec<char>) -> Vec<char> {
        if self.mode == PorterMode::NltkExtensions {
            // Iterative equivalent of upstream recursive `alli -> al` re-entry.
            while Self::ends_with(&word, "alli")
                && Self::has_positive_measure(&word[..word.len() - 4])
            {
                word = Self::replace_suffix(&word, "alli", "al");
            }
        }

        let bli_pair = if self.mode == PorterMode::OriginalAlgorithm {
            ("abli", "able")
        } else {
            ("bli", "ble")
        };

        let mut rules: Vec<(&str, &str)> = vec![
            ("ational", "ate"),
            ("tional", "tion"),
            ("enci", "ence"),
            ("anci", "ance"),
            ("izer", "ize"),
            bli_pair,
            ("alli", "al"),
            ("entli", "ent"),
            ("eli", "e"),
            ("ousli", "ous"),
            ("ization", "ize"),
            ("ation", "ate"),
            ("ator", "ate"),
            ("alism", "al"),
            ("iveness", "ive"),
            ("fulness", "ful"),
            ("ousness", "ous"),
            ("aliti", "al"),
            ("iviti", "ive"),
            ("biliti", "ble"),
        ];

        if self.mode == PorterMode::NltkExtensions {
            rules.push(("fulli", "ful"));
        }

        for (suffix, replacement) in rules {
            if Self::ends_with(&word, suffix) {
                let stem = &word[..word.len() - suffix.len()];
                if Self::has_positive_measure(stem) {
                    return Self::replace_suffix(&word, suffix, replacement);
                }
                return word;
            }
        }

        if Self::ends_with(&word, "logi") {
            match self.mode {
                PorterMode::NltkExtensions => {
                    if Self::has_positive_measure(&word[..word.len() - 3]) {
                        return Self::replace_suffix(&word, "logi", "log");
                    }
                }
                PorterMode::MartinExtensions => {
                    if Self::has_positive_measure(&word[..word.len() - 4]) {
                        return Self::replace_suffix(&word, "logi", "log");
                    }
                }
                PorterMode::OriginalAlgorithm => {}
            }
        }

        word
    }

    fn step3(&self, word: Vec<char>) -> Vec<char> {
        let cond: Option<fn(&[char]) -> bool> = Some(Self::has_positive_measure);
        self.apply_rule_list(
            word,
            &[
                ("icate", "ic", cond),
                ("ative", "", cond),
                ("alize", "al", cond),
                ("iciti", "ic", cond),
                ("ical", "ic", cond),
                ("ful", "", cond),
                ("ness", "", cond),
            ],
        )
    }

    fn step4(&self, word: Vec<char>) -> Vec<char> {
        let rules = [
            "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent", "ion",
            "ou", "ism", "ate", "iti", "ous", "ive", "ize",
        ];
        for suffix in rules {
            if Self::ends_with(&word, suffix) {
                let stem = &word[..word.len() - suffix.len()];
                let ok = if suffix == "ion" {
                    Self::measure(stem) > 1 && stem.last().is_some_and(|c| matches!(c, 's' | 't'))
                } else {
                    Self::measure(stem) > 1
                };
                if ok {
                    return stem.to_vec();
                }
                return word;
            }
        }
        word
    }

    fn step5a(&self, word: Vec<char>) -> Vec<char> {
        if Self::ends_with(&word, "e") {
            let stem = &word[..word.len() - 1];
            let m = Self::measure(stem);
            if m > 1 || (m == 1 && !self.ends_cvc(stem)) {
                return stem.to_vec();
            }
        }
        word
    }

    fn step5b(&self, word: Vec<char>) -> Vec<char> {
        if Self::ends_with(&word, "ll") && Self::measure(&word[..word.len() - 1]) > 1 {
            return Self::replace_suffix(&word, "ll", "l");
        }
        word
    }
}

fn irregular_pool_lookup(word: &str) -> Option<&'static str> {
    match word {
        "sky" | "skies" => Some("sky"),
        "dying" => Some("die"),
        "lying" => Some("lie"),
        "tying" => Some("tie"),
        "news" => Some("news"),
        "inning" | "innings" => Some("inning"),
        "outing" | "outings" => Some("outing"),
        "canning" | "cannings" => Some("canning"),
        "howe" => Some("howe"),
        "proceed" => Some("proceed"),
        "exceed" => Some("exceed"),
        "succeed" => Some("succeed"),
        _ => None,
    }
}

impl StemmerI for PorterStemmer {
    // DD:DQ-61 — Implement thread-safe StemmerI::stem returning Result<String>.
    fn stem(&self, word: &str) -> Result<String> {
        self.stem_with_case(word, true)
    }
}
