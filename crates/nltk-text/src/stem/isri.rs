//! ISRI Arabic root stemmer (Taghva, Elkhoury & Coombs, 2005).

use nltk_resf_infra::Result;

use super::{DEFAULT_MAX_STEM_TOKEN_LEN, StemmerI, check_stem_token_len};

const P3: &[&str] = &[
    "\u{0643}\u{0627}\u{0644}",
    "\u{0628}\u{0627}\u{0644}",
    "\u{0648}\u{0644}\u{0644}",
    "\u{0648}\u{0627}\u{0644}",
];
const P2: &[&str] = &["\u{0627}\u{0644}", "\u{0644}\u{0644}"];
const P1: &[char] = &[
    '\u{0644}', '\u{0628}', '\u{0641}', '\u{0633}', '\u{0648}', '\u{064a}', '\u{062a}', '\u{0646}',
    '\u{0627}',
];

const S3: &[&str] = &[
    "\u{062a}\u{0645}\u{0644}",
    "\u{0647}\u{0645}\u{0644}",
    "\u{062a}\u{0627}\u{0646}",
    "\u{062a}\u{064a}\u{0646}",
    "\u{0643}\u{0645}\u{0644}",
];
const S2: &[&str] = &[
    "\u{0648}\u{0646}",
    "\u{0627}\u{062a}",
    "\u{0627}\u{0646}",
    "\u{064a}\u{0646}",
    "\u{062a}\u{0646}",
    "\u{0643}\u{0645}",
    "\u{0647}\u{0646}",
    "\u{0646}\u{0627}",
    "\u{064a}\u{0627}",
    "\u{0647}\u{0627}",
    "\u{062a}\u{0645}",
    "\u{0643}\u{0646}",
    "\u{0646}\u{064a}",
    "\u{0648}\u{0627}",
    "\u{0645}\u{0627}",
    "\u{0647}\u{0645}",
];
const S1: &[char] = &[
    '\u{0629}', '\u{0647}', '\u{064a}', '\u{0643}', '\u{062a}', '\u{0627}', '\u{0646}',
];

const STOP_WORDS: &[&str] = &[
    "\u{064a}\u{0643}\u{0648}\u{0646}",
    "\u{0648}\u{0644}\u{064a}\u{0633}",
    "\u{0648}\u{0643}\u{0627}\u{0646}",
    "\u{0643}\u{0630}\u{0644}\u{0643}",
    "\u{0627}\u{0644}\u{062a}\u{064a}",
    "\u{0648}\u{0628}\u{064a}\u{0646}",
    "\u{0639}\u{0644}\u{064a}\u{0647}\u{0627}",
    "\u{0645}\u{0633}\u{0627}\u{0621}",
    "\u{0627}\u{0644}\u{0630}\u{064a}",
    "\u{0648}\u{0643}\u{0627}\u{0646}\u{062a}",
    "\u{0648}\u{0644}\u{0643}\u{0646}",
    "\u{0648}\u{0627}\u{0644}\u{062a}\u{064a}",
    "\u{062a}\u{0643}\u{0648}\u{0646}",
    "\u{0627}\u{0644}\u{064a}\u{0648}\u{0645}",
    "\u{0627}\u{0644}\u{0644}\u{0630}\u{064a}\u{0646}",
    "\u{0639}\u{0644}\u{064a}\u{0647}",
    "\u{0643}\u{0627}\u{0646}\u{062a}",
    "\u{0644}\u{0630}\u{0644}\u{0643}",
    "\u{0623}\u{0645}\u{0627}\u{0645}",
    "\u{0647}\u{0646}\u{0627}\u{0643}",
    "\u{0645}\u{0646}\u{0647}\u{0627}",
    "\u{0645}\u{0627}\u{0632}\u{0627}\u{0644}",
    "\u{0644}\u{0627}\u{0632}\u{0627}\u{0644}",
    "\u{0644}\u{0627}\u{064a}\u{0632}\u{0627}\u{0644}",
    "\u{0645}\u{0627}\u{064a}\u{0632}\u{0627}\u{0644}",
    "\u{0627}\u{0635}\u{0628}\u{062d}",
    "\u{0623}\u{0635}\u{0628}\u{062d}",
    "\u{0623}\u{0645}\u{0633}\u{0649}",
    "\u{0627}\u{0645}\u{0633}\u{0649}",
    "\u{0623}\u{0636}\u{062d}\u{0649}",
    "\u{0627}\u{0636}\u{062d}\u{0649}",
    "\u{0645}\u{0627}\u{0628}\u{0631}\u{062d}",
    "\u{0645}\u{0627}\u{0641}\u{062a}\u{0626}",
    "\u{0645}\u{0627}\u{0627}\u{0646}\u{0641}\u{0643}",
    "\u{0644}\u{0627}\u{0633}\u{064a}\u{0645}\u{0627}",
    "\u{0648}\u{0644}\u{0627}\u{064a}\u{0632}\u{0627}\u{0644}",
    "\u{0627}\u{0644}\u{062d}\u{0627}\u{0644}\u{064a}",
    "\u{0627}\u{0644}\u{064a}\u{0647}\u{0627}",
    "\u{0627}\u{0644}\u{0630}\u{064a}\u{0646}",
    "\u{0641}\u{0627}\u{0646}\u{0647}",
    "\u{0648}\u{0627}\u{0644}\u{0630}\u{064a}",
    "\u{0648}\u{0647}\u{0630}\u{0627}",
    "\u{0644}\u{0647}\u{0630}\u{0627}",
    "\u{0641}\u{0643}\u{0627}\u{0646}",
    "\u{0633}\u{062a}\u{0643}\u{0648}\u{0646}",
    "\u{0627}\u{0644}\u{064a}\u{0647}",
    "\u{064a}\u{0645}\u{0643}\u{0646}",
    "\u{0628}\u{0647}\u{0630}\u{0627}",
    "\u{0627}\u{0644}\u{0630}\u{0649}",
];

/// Pure-Rust ISRI Arabic stemmer without a root dictionary.
// DD:DQ-62 — Pure-Rust ISRIStemmer without external dependencies.
#[derive(Debug, Clone)]
pub struct ISRIStemmer {
    max_token_len: usize,
}

impl Default for ISRIStemmer {
    fn default() -> Self {
        Self::new()
    }
}

impl ISRIStemmer {
    /// Construct an `ISRIStemmer` with default token length limits.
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

    /// Normalize Arabic short-vowel diacritics (`mode == 1`), initial hamza (`mode == 2`),
    /// or both (`mode == 3`).
    #[must_use]
    pub fn norm(&self, word: &str, mode: u8) -> String {
        let mut chars: Vec<char> = word.chars().collect();
        if mode == 1 || mode == 3 {
            chars.retain(|&c| !('\u{064B}'..='\u{0652}').contains(&c));
        }
        if (mode == 2 || mode == 3)
            && let Some(first) = chars.first_mut()
            && matches!(*first, '\u{0622}' | '\u{0623}' | '\u{0625}')
        {
            *first = '\u{0627}';
        }
        chars.into_iter().collect()
    }

    fn pre32(chars: Vec<char>) -> Vec<char> {
        if chars.len() >= 6 {
            for pre in P3 {
                if starts_with_str(&chars, pre) {
                    return chars[3..].to_vec();
                }
            }
        }
        if chars.len() >= 5 {
            for pre in P2 {
                if starts_with_str(&chars, pre) {
                    return chars[2..].to_vec();
                }
            }
        }
        chars
    }

    fn suf32(chars: Vec<char>) -> Vec<char> {
        if chars.len() >= 6 {
            for suf in S3 {
                if ends_with_str(&chars, suf) {
                    return chars[..chars.len() - 3].to_vec();
                }
            }
        }
        if chars.len() >= 5 {
            for suf in S2 {
                if ends_with_str(&chars, suf) {
                    return chars[..chars.len() - 2].to_vec();
                }
            }
        }
        chars
    }

    fn waw(chars: Vec<char>) -> Vec<char> {
        if chars.len() >= 4 && chars[0] == '\u{0648}' && chars[1] == '\u{0648}' {
            return chars[1..].to_vec();
        }
        chars
    }

    fn suf1(chars: Vec<char>) -> Vec<char> {
        if let Some(&last) = chars.last()
            && S1.contains(&last)
        {
            return chars[..chars.len() - 1].to_vec();
        }
        chars
    }

    fn pre1(chars: Vec<char>) -> Vec<char> {
        if let Some(&first) = chars.first()
            && P1.contains(&first)
        {
            return chars[1..].to_vec();
        }
        chars
    }

    fn pro_w4(chars: Vec<char>) -> Vec<char> {
        if chars[0] == '\u{0645}' {
            chars[1..].to_vec()
        } else if chars[1] == '\u{0627}' {
            vec![chars[0], chars[2], chars[3]]
        } else if matches!(chars[2], '\u{0627}' | '\u{0648}' | '\u{064a}') {
            vec![chars[0], chars[1], chars[3]]
        } else if chars[3] == '\u{0629}' {
            chars[..3].to_vec()
        } else {
            let after_suf = Self::suf1(chars);
            if after_suf.len() == 4 {
                Self::pre1(after_suf)
            } else {
                after_suf
            }
        }
    }

    fn pro_w53(chars: Vec<char>) -> Vec<char> {
        if matches!(chars[2], '\u{0627}' | '\u{062a}') && chars[0] == '\u{0627}' {
            vec![chars[1], chars[3], chars[4]]
        } else if matches!(chars[3], '\u{0627}' | '\u{064a}' | '\u{0648}') && chars[0] == '\u{0645}'
        {
            vec![chars[1], chars[2], chars[4]]
        } else if matches!(chars[0], '\u{0627}' | '\u{062a}' | '\u{0645}') && chars[4] == '\u{0629}'
        {
            vec![chars[1], chars[2], chars[3]]
        } else if (matches!(chars[0], '\u{0645}' | '\u{064a}' | '\u{062a}')
            && chars[2] == '\u{062a}')
            || (matches!(chars[0], '\u{0645}' | '\u{062a}') && chars[2] == '\u{0627}')
        {
            vec![chars[1], chars[3], chars[4]]
        } else if matches!(chars[2], '\u{0627}' | '\u{0648}') && chars[4] == '\u{0629}' {
            vec![chars[0], chars[1], chars[3]]
        } else if matches!(chars[0], '\u{0627}' | '\u{0645}') && chars[1] == '\u{0646}' {
            chars[2..].to_vec()
        } else if chars[3] == '\u{0627}' && chars[0] == '\u{0627}' {
            vec![chars[1], chars[2], chars[4]]
        } else if chars[4] == '\u{0646}' && chars[3] == '\u{0627}' {
            chars[..3].to_vec()
        } else if chars[3] == '\u{064a}' && chars[0] == '\u{062a}' {
            vec![chars[1], chars[2], chars[4]]
        } else if chars[3] == '\u{0648}' && chars[1] == '\u{0627}' {
            vec![chars[0], chars[2], chars[4]]
        } else if chars[2] == '\u{0627}' && chars[1] == '\u{0648}' {
            vec![chars[0], chars[3], chars[4]]
        } else if chars[3] == '\u{0626}' && chars[2] == '\u{0627}' {
            vec![chars[0], chars[1], chars[4]]
        } else if chars[4] == '\u{0629}' && chars[1] == '\u{0627}' {
            vec![chars[0], chars[2], chars[3]]
        } else if chars[4] == '\u{064a}' && chars[2] == '\u{0627}' {
            vec![chars[0], chars[1], chars[3]]
        } else {
            let after_suf = Self::suf1(chars);
            if after_suf.len() == 5 {
                Self::pre1(after_suf)
            } else {
                after_suf
            }
        }
    }

    fn pro_w54(chars: Vec<char>) -> Vec<char> {
        if matches!(chars[0], '\u{0627}' | '\u{062a}' | '\u{0645}') {
            chars[1..].to_vec()
        } else if chars[4] == '\u{0629}' {
            chars[..4].to_vec()
        } else if chars[2] == '\u{0627}' {
            vec![chars[0], chars[1], chars[3], chars[4]]
        } else {
            chars
        }
    }

    fn end_w5(chars: Vec<char>) -> Vec<char> {
        if chars.len() == 4 {
            Self::pro_w4(chars)
        } else if chars.len() == 5 {
            Self::pro_w54(chars)
        } else {
            chars
        }
    }

    fn pro_w6(chars: Vec<char>) -> Vec<char> {
        if starts_with_str(&chars, "\u{0627}\u{0633}\u{062a}")
            || starts_with_str(&chars, "\u{0645}\u{0633}\u{062a}")
        {
            chars[3..].to_vec()
        } else if chars[0] == '\u{0645}' && chars[3] == '\u{0627}' && chars[5] == '\u{0629}' {
            vec![chars[1], chars[2], chars[4]]
        } else if chars[0] == '\u{0627}' && chars[2] == '\u{062a}' && chars[4] == '\u{0627}' {
            vec![chars[1], chars[3], chars[5]]
        } else if chars[0] == '\u{0627}' && chars[3] == '\u{0648}' && chars[2] == chars[4] {
            vec![chars[1], chars[4], chars[5]]
        } else if chars[0] == '\u{062a}' && chars[2] == '\u{0627}' && chars[4] == '\u{064a}' {
            vec![chars[1], chars[3], chars[5]]
        } else {
            let after_suf = Self::suf1(chars);
            if after_suf.len() == 6 {
                Self::pre1(after_suf)
            } else {
                after_suf
            }
        }
    }

    fn pro_w64(chars: Vec<char>) -> Vec<char> {
        if chars[0] == '\u{0627}' && chars[4] == '\u{0627}' {
            vec![chars[1], chars[2], chars[3], chars[5]]
        } else if starts_with_str(&chars, "\u{0645}\u{062a}") {
            chars[2..].to_vec()
        } else {
            chars
        }
    }

    fn end_w6(chars: Vec<char>) -> Vec<char> {
        if chars.len() == 5 {
            let after = Self::pro_w53(chars);
            Self::end_w5(after)
        } else if chars.len() == 6 {
            Self::pro_w64(chars)
        } else {
            chars
        }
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

impl StemmerI for ISRIStemmer {
    // DD:DQ-61 — Implement thread-safe StemmerI::stem returning Result<String>.
    fn stem(&self, word: &str) -> Result<String> {
        check_stem_token_len(word, self.max_token_len, "ISRIStemmer")?;
        let step1 = self.norm(word, 1);
        if STOP_WORDS.contains(&step1.as_str()) {
            return Ok(step1);
        }

        let mut chars: Vec<char> = step1.chars().collect();
        chars = Self::pre32(chars);
        chars = Self::suf32(chars);
        chars = Self::waw(chars);
        if let Some(first) = chars.first_mut()
            && matches!(*first, '\u{0622}' | '\u{0623}' | '\u{0625}')
        {
            *first = '\u{0627}';
        }

        chars = match chars.len() {
            4 => Self::pro_w4(chars),
            5 => {
                let mid = Self::pro_w53(chars);
                Self::end_w5(mid)
            }
            6 => {
                let mid = Self::pro_w6(chars);
                Self::end_w6(mid)
            }
            7 => {
                let mut tmp = Self::suf1(chars);
                if tmp.len() == 7 {
                    tmp = Self::pre1(tmp);
                }
                if tmp.len() == 6 {
                    tmp = Self::pro_w6(tmp);
                    tmp = Self::end_w6(tmp);
                }
                tmp
            }
            _ => chars,
        };

        Ok(chars.into_iter().collect())
    }
}
