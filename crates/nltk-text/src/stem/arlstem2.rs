//! ARLSTem2 Arabic light stemmer v2 (Abainia & Rebbani, 2019).

use nltk_resf_infra::Result;

use super::{DEFAULT_MAX_STEM_TOKEN_LEN, StemmerI, check_stem_token_len};

const PR2: &[&str] = &[
    "\u{0627}\u{0644}",
    "\u{0644}\u{0644}",
    "\u{0641}\u{0644}",
    "\u{0641}\u{0628}",
];
const PR3: &[&str] = &[
    "\u{0628}\u{0627}\u{0644}",
    "\u{0643}\u{0627}\u{0644}",
    "\u{0648}\u{0627}\u{0644}",
];
const PR32: &[&str] = &["\u{0641}\u{0644}\u{0644}", "\u{0648}\u{0644}\u{0644}"];
const PR4: &[&str] = &[
    "\u{0641}\u{0628}\u{0627}\u{0644}",
    "\u{0648}\u{0628}\u{0627}\u{0644}",
    "\u{0641}\u{0643}\u{0627}\u{0644}",
];
const SU2: &[&str] = &["\u{0643}\u{064a}", "\u{0643}\u{0645}"];
const SU22: &[&str] = &["\u{0647}\u{0627}", "\u{0647}\u{0645}"];
const SU3: &[&str] = &["\u{0643}\u{0645}\u{0627}", "\u{0643}\u{0646}\u{0651}"];
const SU32: &[&str] = &["\u{0647}\u{0645}\u{0627}", "\u{0647}\u{0646}\u{0651}"];
const PL_SI2: &[&str] = &["\u{0627}\u{0646}", "\u{064a}\u{0646}", "\u{0648}\u{0646}"];
const PL_SI3: &[&str] = &["\u{062a}\u{0627}\u{0646}", "\u{062a}\u{064a}\u{0646}"];
const VERB_SU2: &[&str] = &["\u{0627}\u{0646}", "\u{0648}\u{0646}"];
const VERB_PR2: &[&str] = &["\u{0633}\u{062a}", "\u{0633}\u{064a}"];
const VERB_PR22: &[&str] = &["\u{0633}\u{0627}", "\u{0633}\u{0646}"];
const VERB_PR33: &[&str] = &[
    "\u{0644}\u{0646}",
    "\u{0644}\u{062a}",
    "\u{0644}\u{064a}",
    "\u{0644}\u{0623}",
];
const VERB_SUF3: &[&str] = &["\u{062a}\u{0645}\u{0627}", "\u{062a}\u{0646}\u{0651}"];
const VERB_SUF2: &[&str] = &[
    "\u{0646}\u{0627}",
    "\u{062a}\u{0645}",
    "\u{062a}\u{0627}",
    "\u{0648}\u{0627}",
];
const VERB_SUF1: &[char] = &['\u{062a}', '\u{0627}', '\u{0646}'];

/// Pure-Rust ARLSTem2 improved Arabic light stemmer.
// DD:DQ-62 — Pure-Rust ARLSTem2 auxiliary Arabic light stemmer.
#[derive(Debug, Clone)]
pub struct ARLSTem2 {
    max_token_len: usize,
}

impl Default for ARLSTem2 {
    fn default() -> Self {
        Self::new()
    }
}

impl ARLSTem2 {
    /// Construct an `ARLSTem2` stemmer with default token length limits.
    #[must_use]
    pub fn new() -> Self {
        Self {
            max_token_len: DEFAULT_MAX_STEM_TOKEN_LEN,
        }
    }

    /// Override the maximum accepted token length in Unicode scalar values.
    #[must_use]
    pub fn with_max_token_len(mut self, max_token_len: usize) -> Self {
        self.max_token_len = max_token_len;
        self
    }

    /// Run only the first stemming pass (`stem1`).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured
    /// limits, or delegated operations fail.
    pub fn stem1(&self, word: &str) -> Result<String> {
        check_stem_token_len(word, self.max_token_len, "ARLSTem2")?;
        if word.is_empty() {
            return Ok(String::new());
        }
        Ok(Self::stem1_chars(word).into_iter().collect())
    }

    fn stem1_chars(word: &str) -> Vec<char> {
        let mut chars = Self::norm(word);
        let pre = Self::pref(&chars);
        let had_prefix = pre.is_some();
        if let Some(stripped) = pre {
            chars = stripped;
        }
        if let Some(fm) = Self::fem2masc(&chars) {
            return fm;
        }
        if let Some(adj) = Self::adjective(&chars) {
            return adj;
        }
        chars = Self::suff(chars);
        if let Some(ps) = Self::plur2sing(&chars) {
            return ps;
        }
        if !had_prefix {
            return Self::verb(chars);
        }
        chars
    }

    fn norm(word: &str) -> Vec<char> {
        let mut chars: Vec<char> = word
            .chars()
            .filter(|&c| !('\u{064B}'..='\u{065F}').contains(&c))
            .map(|c| match c {
                '\u{0622}' | '\u{0623}' | '\u{0625}' => '\u{0627}',
                '\u{0649}' => '\u{064a}',
                other => other,
            })
            .collect();
        if chars.len() > 3 && chars[0] == '\u{0648}' {
            chars.remove(0);
        }
        chars
    }

    fn pref(chars: &[char]) -> Option<Vec<char>> {
        if chars.len() > 5 {
            for p in PR3 {
                if starts_with_str(chars, p) {
                    return Some(chars[3..].to_vec());
                }
            }
        }
        if chars.len() > 6 {
            for p in PR4 {
                if starts_with_str(chars, p) {
                    return Some(chars[4..].to_vec());
                }
            }
        }
        if chars.len() > 5 {
            for p in PR32 {
                if starts_with_str(chars, p) {
                    return Some(chars[3..].to_vec());
                }
            }
        }
        if chars.len() > 4 {
            for p in PR2 {
                if starts_with_str(chars, p) {
                    return Some(chars[2..].to_vec());
                }
            }
        }
        None
    }

    fn adjective(chars: &[char]) -> Option<Vec<char>> {
        if chars.len() > 5
            && chars[0] == '\u{0627}'
            && chars[chars.len() - 3] == '\u{0627}'
            && chars.last() == Some(&'\u{064a}')
        {
            let mut out = chars[..chars.len() - 3].to_vec();
            out.push(chars[chars.len() - 2]);
            return Some(out);
        }
        None
    }

    fn suff(chars: Vec<char>) -> Vec<char> {
        if chars.len() > 3 && chars.last() == Some(&'\u{0643}') {
            return chars[..chars.len() - 1].to_vec();
        }
        if chars.len() > 4 {
            for s in SU2 {
                if ends_with_str(&chars, s) {
                    return chars[..chars.len() - 2].to_vec();
                }
            }
        }
        if chars.len() > 5 {
            for s in SU3 {
                if ends_with_str(&chars, s) {
                    return chars[..chars.len() - 3].to_vec();
                }
            }
        }
        if chars.len() > 3 && chars.last() == Some(&'\u{0647}') {
            return chars[..chars.len() - 1].to_vec();
        }
        if chars.len() > 4 {
            for s in SU22 {
                if ends_with_str(&chars, s) {
                    return chars[..chars.len() - 2].to_vec();
                }
            }
        }
        if chars.len() > 5 {
            for s in SU32 {
                if ends_with_str(&chars, s) {
                    return chars[..chars.len() - 3].to_vec();
                }
            }
        }
        if chars.len() > 4 && ends_with_str(&chars, "\u{0646}\u{0627}") {
            return chars[..chars.len() - 2].to_vec();
        }
        chars
    }

    fn fem2masc(chars: &[char]) -> Option<Vec<char>> {
        if chars.len() > 6 {
            if chars[0] == '\u{062a}'
                && chars[chars.len() - 4] == '\u{064a}'
                && ends_with_str(chars, "\u{064a}\u{0629}")
            {
                let mut out = chars[1..chars.len() - 4].to_vec();
                out.push(chars[chars.len() - 3]);
                return Some(out);
            }
            if chars[0] == '\u{0627}'
                && chars[chars.len() - 4] == '\u{0627}'
                && ends_with_str(chars, "\u{064a}\u{0629}")
            {
                let mut out = chars[..chars.len() - 4].to_vec();
                out.push(chars[chars.len() - 3]);
                return Some(out);
            }
        }
        if chars.len() > 5 && ends_with_str(chars, "\u{0627}\u{064a}\u{0629}") {
            return Some(chars[..chars.len() - 2].to_vec());
        }
        if chars.len() > 4 {
            if chars[1] == '\u{0627}' && chars.last() == Some(&'\u{0629}') {
                let mut out = vec![chars[0]];
                out.extend_from_slice(&chars[2..chars.len() - 1]);
                return Some(out);
            }
            if ends_with_str(chars, "\u{064a}\u{0629}") {
                return Some(chars[..chars.len() - 2].to_vec());
            }
        }
        if chars.len() > 3 && chars.last() == Some(&'\u{0629}') {
            return Some(chars[..chars.len() - 1].to_vec());
        }
        None
    }

    fn plur2sing(chars: &[char]) -> Option<Vec<char>> {
        if chars.len() > 5 && chars[0] == '\u{0645}' && ends_with_str(chars, "\u{0648}\u{0646}") {
            return Some(chars[1..chars.len() - 2].to_vec());
        }
        if chars.len() > 4 {
            for ps in PL_SI2 {
                if ends_with_str(chars, ps) {
                    return Some(chars[..chars.len() - 2].to_vec());
                }
            }
        }
        if chars.len() > 5 {
            for ps in PL_SI3 {
                if ends_with_str(chars, ps) {
                    return Some(chars[..chars.len() - 3].to_vec());
                }
            }
        }
        if chars.len() > 4 {
            if ends_with_str(chars, "\u{0627}\u{062a}") {
                return Some(chars[..chars.len() - 2].to_vec());
            }
            if chars[0] == '\u{0627}' && chars[2] == '\u{0627}' {
                let mut out = chars[..2].to_vec();
                out.extend_from_slice(&chars[3..]);
                return Some(out);
            }
            if chars[0] == '\u{0627}' && chars[chars.len() - 2] == '\u{0627}' {
                let mut out = chars[1..chars.len() - 2].to_vec();
                out.push(chars[chars.len() - 1]);
                return Some(out);
            }
        }
        None
    }

    fn verb(chars: Vec<char>) -> Vec<char> {
        if let Some(v) = Self::verb_t1(&chars) {
            return v;
        }
        if let Some(v) = Self::verb_t2(&chars) {
            return v;
        }
        if let Some(v) = Self::verb_t3(&chars) {
            return v;
        }
        if let Some(v) = Self::verb_t4(&chars) {
            return v;
        }
        if let Some(v) = Self::verb_t5(&chars) {
            return v;
        }
        Self::verb_t6(chars)
    }

    fn verb_t1(chars: &[char]) -> Option<Vec<char>> {
        if chars.len() > 5 && chars[0] == '\u{062a}' {
            for s in PL_SI2 {
                if ends_with_str(chars, s) {
                    return Some(chars[1..chars.len() - 2].to_vec());
                }
            }
        }
        if chars.len() > 5 && chars[0] == '\u{064a}' {
            for s in VERB_SU2 {
                if ends_with_str(chars, s) {
                    return Some(chars[1..chars.len() - 2].to_vec());
                }
            }
        }
        if chars.len() > 4 && chars[0] == '\u{0627}' {
            if chars.len() > 5 && ends_with_str(chars, "\u{0648}\u{0627}") {
                return Some(chars[1..chars.len() - 2].to_vec());
            }
            if matches!(chars.last(), Some('\u{064a}' | '\u{0627}' | '\u{0646}')) {
                return Some(chars[1..chars.len() - 1].to_vec());
            }
        }
        if chars.len() > 4
            && matches!(chars[0], '\u{064a}' | '\u{062a}')
            && chars.last() == Some(&'\u{0646}')
        {
            return Some(chars[1..chars.len() - 1].to_vec());
        }
        None
    }

    fn verb_t2(chars: &[char]) -> Option<Vec<char>> {
        if chars.len() > 6 {
            for s in PL_SI2 {
                if starts_with_str(chars, VERB_PR2[0]) && ends_with_str(chars, s) {
                    return Some(chars[2..chars.len() - 2].to_vec());
                }
            }
            if starts_with_str(chars, VERB_PR2[1])
                && (ends_with_str(chars, PL_SI2[0]) || ends_with_str(chars, PL_SI2[2]))
            {
                return Some(chars[2..chars.len() - 2].to_vec());
            }
        }
        if chars.len() > 5
            && (starts_with_str(chars, VERB_PR2[0]) || starts_with_str(chars, VERB_PR2[1]))
            && chars.last() == Some(&'\u{0646}')
        {
            return Some(chars[2..chars.len() - 1].to_vec());
        }
        None
    }

    fn verb_t3(chars: &[char]) -> Option<Vec<char>> {
        if chars.len() > 5 {
            for s in VERB_SUF3 {
                if ends_with_str(chars, s) {
                    return Some(chars[..chars.len() - 3].to_vec());
                }
            }
        }
        if chars.len() > 4 {
            for s in VERB_SUF2 {
                if ends_with_str(chars, s) {
                    return Some(chars[..chars.len() - 2].to_vec());
                }
            }
        }
        if chars.len() > 3
            && let Some(&last) = chars.last()
            && VERB_SUF1.contains(&last)
        {
            return Some(chars[..chars.len() - 1].to_vec());
        }
        None
    }

    fn verb_t4(chars: &[char]) -> Option<Vec<char>> {
        if chars.len() > 3 && (VERB_SUF1.contains(&chars[0]) || chars[0] == '\u{064a}') {
            return Some(chars[1..].to_vec());
        }
        None
    }

    fn verb_t5(chars: &[char]) -> Option<Vec<char>> {
        if chars.len() > 4 {
            for p in VERB_PR22 {
                if starts_with_str(chars, p) {
                    return Some(chars[2..].to_vec());
                }
            }
            for p in VERB_PR2 {
                if starts_with_str(chars, p) {
                    return Some(chars[2..].to_vec());
                }
            }
        }
        None
    }

    fn verb_t6(chars: Vec<char>) -> Vec<char> {
        if chars.len() > 4 {
            for p in VERB_PR33 {
                if starts_with_str(&chars, p) {
                    return chars[2..].to_vec();
                }
            }
        }
        chars
    }
}

fn starts_with_str(chars: &[char], prefix: &str) -> bool {
    let n = prefix.chars().count();
    chars.len() >= n && chars[..n].iter().copied().eq(prefix.chars())
}

fn ends_with_str(chars: &[char], suffix: &str) -> bool {
    let n = suffix.chars().count();
    chars.len() >= n && chars[chars.len() - n..].iter().copied().eq(suffix.chars())
}

impl StemmerI for ARLSTem2 {
    // DD:DQ-61 — Implement thread-safe StemmerI::stem returning Result<String>.
    fn stem(&self, word: &str) -> Result<String> {
        check_stem_token_len(word, self.max_token_len, "ARLSTem2")?;
        if word.is_empty() {
            return Ok(String::new());
        }
        let chars = Self::stem1_chars(word);
        if chars.len() > 4 {
            if chars[0] == '\u{062a}' && chars[chars.len() - 2] == '\u{064a}' {
                let mut out = chars[1..chars.len() - 2].to_vec();
                out.push(chars[chars.len() - 1]);
                return Ok(out.into_iter().collect());
            }
            if chars[0] == '\u{0645}' && chars[chars.len() - 2] == '\u{0648}' {
                let mut out = chars[1..chars.len() - 2].to_vec();
                out.push(chars[chars.len() - 1]);
                return Ok(out.into_iter().collect());
            }
        }
        if chars.len() > 3 {
            if chars[0] != '\u{0627}' && chars.last() == Some(&'\u{064a}') {
                return Ok(chars[..chars.len() - 1].iter().collect());
            }
            if chars[0] == '\u{0644}' {
                return Ok(chars[1..].iter().collect());
            }
        }
        Ok(chars.into_iter().collect())
    }
}
