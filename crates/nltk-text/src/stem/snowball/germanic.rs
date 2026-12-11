//! Germanic and Scandinavian Snowball stemmers: Danish, Dutch, English, German,
//! Norwegian, and Swedish.

use std::collections::BTreeSet;

use super::{
    char_len, drop_prefix, drop_suffix, ends_with_any, is_vowel, nth_from_end, r1_scandinavian,
    r1r2_standard, slice_from_end, suffix_replace,
};

pub(crate) fn stem_danish(input: &str, stopwords: &BTreeSet<String>) -> String {
    const VOWELS: &str = "aeiouyæåø";
    const S_ENDING: &str = "abcdfghjklmnoprtvyzå";
    const DOUBLE_CONS: &[&str] = &[
        "bb", "cc", "dd", "ff", "gg", "hh", "jj", "kk", "ll", "mm", "nn", "pp", "qq", "rr", "ss",
        "tt", "vv", "ww", "xx", "zz",
    ];
    const STEP1: &[&str] = &[
        "erendes", "erende", "hedens", "ethed", "erede", "heden", "heder", "endes", "ernes",
        "erens", "erets", "ered", "ende", "erne", "eren", "erer", "heds", "enes", "eres", "eret",
        "hed", "ene", "ere", "ens", "ers", "ets", "en", "er", "es", "et", "e", "s",
    ];
    const STEP2: &[&str] = &["gd", "dt", "gt", "kt"];
    const STEP3: &[&str] = &["elig", "løst", "lig", "els", "ig"];

    let mut word = input.to_lowercase();
    if stopwords.contains(&word) {
        return word;
    }
    let mut r1 = r1_scandinavian(&word, VOWELS);

    for &suf in STEP1 {
        if r1.ends_with(suf) {
            if suf == "s" {
                if nth_from_end(&word, 2).is_some_and(|c| S_ENDING.contains(c)) {
                    word = drop_suffix(&word, 1);
                    r1 = drop_suffix(&r1, 1);
                }
            } else {
                let n = char_len(suf);
                word = drop_suffix(&word, n);
                r1 = drop_suffix(&r1, n);
            }
            break;
        }
    }

    for &suf in STEP2 {
        if r1.ends_with(suf) {
            word = drop_suffix(&word, 1);
            r1 = drop_suffix(&r1, 1);
            break;
        }
    }

    if r1.ends_with("igst") {
        word = drop_suffix(&word, 2);
        r1 = drop_suffix(&r1, 2);
    }

    for &suf in STEP3 {
        if r1.ends_with(suf) {
            if suf == "løst" {
                word = drop_suffix(&word, 1);
            } else {
                let n = char_len(suf);
                word = drop_suffix(&word, n);
                r1 = drop_suffix(&r1, n);
                if ends_with_any(&r1, STEP2) {
                    word = drop_suffix(&word, 1);
                }
            }
            break;
        }
    }

    if char_len(&word) > 3 && ends_with_any(&word, DOUBLE_CONS) {
        word = drop_suffix(&word, 1);
    }
    word
}

pub(crate) fn stem_dutch(input: &str, stopwords: &BTreeSet<String>) -> String {
    const VOWELS: &str = "aeiouyè";
    const STEP1: &[&str] = &["heden", "ene", "en", "se", "s"];
    const STEP3B: &[&str] = &["baar", "lijk", "bar", "end", "ing", "ig"];

    let word_lc = input.to_lowercase();
    if stopwords.contains(&word_lc) {
        return word_lc;
    }

    let mut chars: Vec<char> = word_lc
        .chars()
        .map(|c| match c {
            'ä' | 'á' => 'a',
            'ë' | 'é' => 'e',
            'í' | 'ï' => 'i',
            'ö' | 'ó' => 'o',
            'ü' | 'ú' => 'u',
            other => other,
        })
        .collect();

    if chars.first() == Some(&'y') {
        chars[0] = 'Y';
    }
    for i in 1..chars.len() {
        if is_vowel(chars[i - 1], VOWELS) && chars[i] == 'y' {
            chars[i] = 'Y';
        }
    }
    for i in 1..chars.len().saturating_sub(1) {
        if is_vowel(chars[i - 1], VOWELS) && chars[i] == 'i' && is_vowel(chars[i + 1], VOWELS) {
            chars[i] = 'I';
        }
    }
    let mut word: String = chars.iter().collect();
    let (mut r1, mut r2) = r1r2_standard(&word, VOWELS);

    for i in 1..chars.len() {
        if !is_vowel(chars[i], VOWELS) && is_vowel(chars[i - 1], VOWELS) {
            if i + 1 < 3 {
                r1 = chars.iter().skip(3).collect();
            }
            break;
        }
    }

    let mut step2_success = false;

    for &suf in STEP1 {
        if r1.ends_with(suf) {
            let n = char_len(suf);
            if suf == "heden" {
                word = suffix_replace(&word, suf, "heid");
                r1 = suffix_replace(&r1, suf, "heid");
                if r2.ends_with("heden") {
                    r2 = suffix_replace(&r2, suf, "heid");
                }
            } else if matches!(suf, "ene" | "en")
                && !word.ends_with("heden")
                && nth_from_end(&word, n + 1).is_some_and(|c| !is_vowel(c, VOWELS))
                && slice_from_end(&word, n + 3, n) != "gem"
            {
                word = drop_suffix(&word, n);
                r1 = drop_suffix(&r1, n);
                r2 = drop_suffix(&r2, n);
                if ends_with_any(&word, &["kk", "dd", "tt"]) {
                    word = drop_suffix(&word, 1);
                    r1 = drop_suffix(&r1, 1);
                    r2 = drop_suffix(&r2, 1);
                }
            } else if matches!(suf, "se" | "s")
                && nth_from_end(&word, n + 1).is_some_and(|c| !is_vowel(c, VOWELS) && c != 'j')
            {
                word = drop_suffix(&word, n);
                r1 = drop_suffix(&r1, n);
                r2 = drop_suffix(&r2, n);
            }
            break;
        }
    }

    if r1.ends_with('e') && nth_from_end(&word, 2).is_some_and(|c| !is_vowel(c, VOWELS)) {
        step2_success = true;
        word = drop_suffix(&word, 1);
        r1 = drop_suffix(&r1, 1);
        r2 = drop_suffix(&r2, 1);
        if ends_with_any(&word, &["kk", "dd", "tt"]) {
            word = drop_suffix(&word, 1);
            r1 = drop_suffix(&r1, 1);
            r2 = drop_suffix(&r2, 1);
        }
    }

    if r2.ends_with("heid") && nth_from_end(&word, 5) != Some('c') {
        word = drop_suffix(&word, 4);
        r1 = drop_suffix(&r1, 4);
        r2 = drop_suffix(&r2, 4);

        if r1.ends_with("en")
            && nth_from_end(&word, 3).is_some_and(|c| !is_vowel(c, VOWELS))
            && slice_from_end(&word, 5, 2) != "gem"
        {
            word = drop_suffix(&word, 2);
            r1 = drop_suffix(&r1, 2);
            r2 = drop_suffix(&r2, 2);
            if ends_with_any(&word, &["kk", "dd", "tt"]) {
                word = drop_suffix(&word, 1);
                r1 = drop_suffix(&r1, 1);
                r2 = drop_suffix(&r2, 1);
            }
        }
    }

    for &suf in STEP3B {
        if r2.ends_with(suf) {
            match suf {
                "end" | "ing" => {
                    word = drop_suffix(&word, 3);
                    r2 = drop_suffix(&r2, 3);
                    if r2.ends_with("ig") && nth_from_end(&word, 3) != Some('e') {
                        word = drop_suffix(&word, 2);
                    } else if ends_with_any(&word, &["kk", "dd", "tt"]) {
                        word = drop_suffix(&word, 1);
                    }
                }
                "ig" if nth_from_end(&word, 3) != Some('e') => {
                    word = drop_suffix(&word, 2);
                }
                "lijk" => {
                    word = drop_suffix(&word, 4);
                    r1 = drop_suffix(&r1, 4);
                    if r1.ends_with('e')
                        && nth_from_end(&word, 2).is_some_and(|c| !is_vowel(c, VOWELS))
                    {
                        word = drop_suffix(&word, 1);
                        if ends_with_any(&word, &["kk", "dd", "tt"]) {
                            word = drop_suffix(&word, 1);
                        }
                    }
                }
                "baar" => word = drop_suffix(&word, 4),
                "bar" if step2_success => word = drop_suffix(&word, 3),
                _ => {}
            }
            break;
        }
    }

    let final_chars: Vec<char> = word.chars().collect();
    let flen = final_chars.len();
    if flen >= 4
        && !is_vowel(final_chars[flen - 1], VOWELS)
        && final_chars[flen - 1] != 'I'
        && !is_vowel(final_chars[flen - 4], VOWELS)
        && matches!(
            (final_chars[flen - 3], final_chars[flen - 2]),
            ('a', 'a') | ('e', 'e') | ('o', 'o') | ('u', 'u')
        )
    {
        let mut out: String = final_chars[..flen - 3].iter().collect();
        out.push(final_chars[flen - 3]);
        out.push(final_chars[flen - 1]);
        word = out;
    }

    word.replace('I', "i").replace('Y', "y")
}

fn english_special_word(word: &str) -> Option<&'static str> {
    match word {
        "skis" => Some("ski"),
        "skies" | "sky" => Some("sky"),
        "dying" => Some("die"),
        "lying" => Some("lie"),
        "tying" => Some("tie"),
        "idly" => Some("idl"),
        "gently" => Some("gentl"),
        "ugly" => Some("ugli"),
        "early" => Some("earli"),
        "only" => Some("onli"),
        "singly" => Some("singl"),
        "news" => Some("news"),
        "howe" => Some("howe"),
        "atlas" => Some("atlas"),
        "cosmos" => Some("cosmos"),
        "bias" => Some("bias"),
        "andes" => Some("andes"),
        "inning" | "innings" => Some("inning"),
        "outing" | "outings" => Some("outing"),
        "canning" | "cannings" => Some("canning"),
        "herring" | "herrings" => Some("herring"),
        "earring" | "earrings" => Some("earring"),
        "proceed" | "proceeds" | "proceeded" | "proceeding" => Some("proceed"),
        "exceed" | "exceeds" | "exceeded" | "exceeding" => Some("exceed"),
        "succeed" | "succeeds" | "succeeded" | "succeeding" => Some("succeed"),
        _ => None,
    }
}

pub(crate) fn stem_english(input: &str, stopwords: &BTreeSet<String>) -> String {
    const VOWELS: &str = "aeiouy";
    const DOUBLE_CONS: &[&str] = &["bb", "dd", "ff", "gg", "mm", "nn", "pp", "rr", "tt"];
    const LI_ENDING: &str = "cdeghkmnrt";
    const STEP0: &[&str] = &["'s'", "'s", "'"];
    const STEP1A: &[&str] = &["sses", "ied", "ies", "us", "ss", "s"];
    const STEP1B: &[&str] = &["eedly", "ingly", "edly", "eed", "ing", "ed"];
    const STEP2: &[&str] = &[
        "ization", "ational", "fulness", "ousness", "iveness", "tional", "biliti", "lessli",
        "entli", "ation", "alism", "aliti", "ousli", "iviti", "fulli", "enci", "anci", "abli",
        "izer", "ator", "alli", "bli", "ogi", "li",
    ];
    const STEP3: &[&str] = &[
        "ational", "tional", "alize", "icate", "iciti", "ative", "ical", "ness", "ful",
    ];
    const STEP4: &[&str] = &[
        "ement", "ance", "ence", "able", "ible", "ment", "ant", "ent", "ism", "ate", "iti", "ous",
        "ive", "ize", "ion", "al", "er", "ic",
    ];

    let word_lc = input.to_lowercase();
    if stopwords.contains(&word_lc) || char_len(&word_lc) <= 2 {
        return word_lc;
    }
    if let Some(special) = english_special_word(&word_lc) {
        return special.to_owned();
    }

    let mut word = word_lc.replace(['\u{2019}', '\u{2018}', '\u{201b}'], "'");
    if let Some(stripped) = word.strip_prefix('\'') {
        word = stripped.to_owned();
    }

    let mut chars: Vec<char> = word.chars().collect();
    if chars.first() == Some(&'y') {
        chars[0] = 'Y';
    }
    for i in 1..chars.len() {
        if is_vowel(chars[i - 1], VOWELS) && chars[i] == 'y' {
            chars[i] = 'Y';
        }
    }
    word = chars.into_iter().collect();

    let (mut r1, mut r2) = if word.starts_with("gener") || word.starts_with("arsen") {
        let r1_s = drop_prefix(&word, 5);
        let r1_c: Vec<char> = r1_s.chars().collect();
        let mut r2_s = String::new();
        for i in 1..r1_c.len() {
            if !is_vowel(r1_c[i], VOWELS) && is_vowel(r1_c[i - 1], VOWELS) {
                r2_s = r1_c[i + 1..].iter().collect();
                break;
            }
        }
        (r1_s, r2_s)
    } else if word.starts_with("commun") {
        let r1_s = drop_prefix(&word, 6);
        let r1_c: Vec<char> = r1_s.chars().collect();
        let mut r2_s = String::new();
        for i in 1..r1_c.len() {
            if !is_vowel(r1_c[i], VOWELS) && is_vowel(r1_c[i - 1], VOWELS) {
                r2_s = r1_c[i + 1..].iter().collect();
                break;
            }
        }
        (r1_s, r2_s)
    } else {
        r1r2_standard(&word, VOWELS)
    };

    // STEP 0
    for &suf in STEP0 {
        if word.ends_with(suf) {
            let n = char_len(suf);
            word = drop_suffix(&word, n);
            r1 = drop_suffix(&r1, n);
            r2 = drop_suffix(&r2, n);
            break;
        }
    }

    // STEP 1a
    for &suf in STEP1A {
        if word.ends_with(suf) {
            match suf {
                "sses" => {
                    word = drop_suffix(&word, 2);
                    r1 = drop_suffix(&r1, 2);
                    r2 = drop_suffix(&r2, 2);
                }
                "ied" | "ies" => {
                    let drop_n = if char_len(&word) - 3 > 1 { 2 } else { 1 };
                    word = drop_suffix(&word, drop_n);
                    r1 = drop_suffix(&r1, drop_n);
                    r2 = drop_suffix(&r2, drop_n);
                }
                "s" => {
                    let prefix = drop_suffix(&word, 2);
                    if prefix.chars().any(|c| is_vowel(c, VOWELS)) {
                        word = drop_suffix(&word, 1);
                        r1 = drop_suffix(&r1, 1);
                        r2 = drop_suffix(&r2, 1);
                    }
                }
                _ => {}
            }
            break;
        }
    }

    // STEP 1b
    for &suf in STEP1B {
        if word.ends_with(suf) {
            let n = char_len(suf);
            if matches!(suf, "eed" | "eedly") {
                if r1.ends_with(suf) {
                    word = suffix_replace(&word, suf, "ee");
                    r1 = if char_len(&r1) >= n {
                        suffix_replace(&r1, suf, "ee")
                    } else {
                        String::new()
                    };
                    r2 = if char_len(&r2) >= n {
                        suffix_replace(&r2, suf, "ee")
                    } else {
                        String::new()
                    };
                }
            } else {
                let stem = drop_suffix(&word, n);
                if stem.chars().any(|c| is_vowel(c, VOWELS)) {
                    word = stem;
                    r1 = drop_suffix(&r1, n);
                    r2 = drop_suffix(&r2, n);
                    if ends_with_any(&word, &["at", "bl", "iz"]) {
                        word.push('e');
                        r1.push('e');
                        if char_len(&word) > 5 || char_len(&r1) >= 3 {
                            r2.push('e');
                        }
                    } else if ends_with_any(&word, DOUBLE_CONS) {
                        word = drop_suffix(&word, 1);
                        r1 = drop_suffix(&r1, 1);
                        r2 = drop_suffix(&r2, 1);
                    } else if r1.is_empty() {
                        let wc: Vec<char> = word.chars().collect();
                        let short_cvc = (wc.len() >= 3
                            && !is_vowel(wc[wc.len() - 1], VOWELS)
                            && !matches!(wc[wc.len() - 1], 'w' | 'x' | 'Y')
                            && is_vowel(wc[wc.len() - 2], VOWELS)
                            && !is_vowel(wc[wc.len() - 3], VOWELS))
                            || (wc.len() == 2
                                && is_vowel(wc[0], VOWELS)
                                && !is_vowel(wc[1], VOWELS));
                        if short_cvc {
                            word.push('e');
                        }
                    }
                }
            }
            break;
        }
    }

    // STEP 1c
    if char_len(&word) > 2
        && nth_from_end(&word, 1).is_some_and(|c| matches!(c, 'y' | 'Y'))
        && nth_from_end(&word, 2).is_some_and(|c| !is_vowel(c, VOWELS))
    {
        word = format!("{}i", drop_suffix(&word, 1));
        r1 = if !r1.is_empty() {
            format!("{}i", drop_suffix(&r1, 1))
        } else {
            String::new()
        };
        r2 = if !r2.is_empty() {
            format!("{}i", drop_suffix(&r2, 1))
        } else {
            String::new()
        };
    }

    // STEP 2
    for &suf in STEP2 {
        if word.ends_with(suf) {
            if r1.ends_with(suf) {
                let n = char_len(suf);
                match suf {
                    "tional" | "entli" | "fulli" | "lessli" => {
                        word = drop_suffix(&word, 2);
                        r1 = drop_suffix(&r1, 2);
                        r2 = drop_suffix(&r2, 2);
                    }
                    "enci" | "anci" | "abli" => {
                        word = format!("{}e", drop_suffix(&word, 1));
                        r1 = if !r1.is_empty() {
                            format!("{}e", drop_suffix(&r1, 1))
                        } else {
                            String::new()
                        };
                        r2 = if !r2.is_empty() {
                            format!("{}e", drop_suffix(&r2, 1))
                        } else {
                            String::new()
                        };
                    }
                    "izer" | "ization" => {
                        word = suffix_replace(&word, suf, "ize");
                        r1 = if char_len(&r1) >= n {
                            suffix_replace(&r1, suf, "ize")
                        } else {
                            String::new()
                        };
                        r2 = if char_len(&r2) >= n {
                            suffix_replace(&r2, suf, "ize")
                        } else {
                            String::new()
                        };
                    }
                    "ational" | "ation" | "ator" => {
                        word = suffix_replace(&word, suf, "ate");
                        r1 = if char_len(&r1) >= n {
                            suffix_replace(&r1, suf, "ate")
                        } else {
                            String::new()
                        };
                        r2 = if char_len(&r2) >= n {
                            suffix_replace(&r2, suf, "ate")
                        } else {
                            "e".to_owned()
                        };
                    }
                    "alism" | "aliti" | "alli" => {
                        word = suffix_replace(&word, suf, "al");
                        r1 = if char_len(&r1) >= n {
                            suffix_replace(&r1, suf, "al")
                        } else {
                            String::new()
                        };
                        r2 = if char_len(&r2) >= n {
                            suffix_replace(&r2, suf, "al")
                        } else {
                            String::new()
                        };
                    }
                    "fulness" => {
                        word = drop_suffix(&word, 4);
                        r1 = drop_suffix(&r1, 4);
                        r2 = drop_suffix(&r2, 4);
                    }
                    "ousli" | "ousness" => {
                        word = suffix_replace(&word, suf, "ous");
                        r1 = if char_len(&r1) >= n {
                            suffix_replace(&r1, suf, "ous")
                        } else {
                            String::new()
                        };
                        r2 = if char_len(&r2) >= n {
                            suffix_replace(&r2, suf, "ous")
                        } else {
                            String::new()
                        };
                    }
                    "iveness" | "iviti" => {
                        word = suffix_replace(&word, suf, "ive");
                        r1 = if char_len(&r1) >= n {
                            suffix_replace(&r1, suf, "ive")
                        } else {
                            String::new()
                        };
                        r2 = if char_len(&r2) >= n {
                            suffix_replace(&r2, suf, "ive")
                        } else {
                            "e".to_owned()
                        };
                    }
                    "biliti" | "bli" => {
                        word = suffix_replace(&word, suf, "ble");
                        r1 = if char_len(&r1) >= n {
                            suffix_replace(&r1, suf, "ble")
                        } else {
                            String::new()
                        };
                        r2 = if char_len(&r2) >= n {
                            suffix_replace(&r2, suf, "ble")
                        } else {
                            String::new()
                        };
                    }
                    "ogi" if nth_from_end(&word, 4) == Some('l') => {
                        word = drop_suffix(&word, 1);
                        r1 = drop_suffix(&r1, 1);
                        r2 = drop_suffix(&r2, 1);
                    }
                    "li" if nth_from_end(&word, 3).is_some_and(|c| LI_ENDING.contains(c)) => {
                        word = drop_suffix(&word, 2);
                        r1 = drop_suffix(&r1, 2);
                        r2 = drop_suffix(&r2, 2);
                    }
                    _ => {}
                }
            }
            break;
        }
    }

    // STEP 3
    for &suf in STEP3 {
        if word.ends_with(suf) {
            if r1.ends_with(suf) {
                let n = char_len(suf);
                match suf {
                    "tional" => {
                        word = drop_suffix(&word, 2);
                        r1 = drop_suffix(&r1, 2);
                        r2 = drop_suffix(&r2, 2);
                    }
                    "ational" => {
                        word = suffix_replace(&word, suf, "ate");
                        r1 = if char_len(&r1) >= n {
                            suffix_replace(&r1, suf, "ate")
                        } else {
                            String::new()
                        };
                        r2 = if char_len(&r2) >= n {
                            suffix_replace(&r2, suf, "ate")
                        } else {
                            String::new()
                        };
                    }
                    "alize" => {
                        word = drop_suffix(&word, 3);
                        r1 = drop_suffix(&r1, 3);
                        r2 = drop_suffix(&r2, 3);
                    }
                    "icate" | "iciti" | "ical" => {
                        word = suffix_replace(&word, suf, "ic");
                        r1 = if char_len(&r1) >= n {
                            suffix_replace(&r1, suf, "ic")
                        } else {
                            String::new()
                        };
                        r2 = if char_len(&r2) >= n {
                            suffix_replace(&r2, suf, "ic")
                        } else {
                            String::new()
                        };
                    }
                    "ful" | "ness" => {
                        word = drop_suffix(&word, n);
                        r1 = drop_suffix(&r1, n);
                        r2 = drop_suffix(&r2, n);
                    }
                    "ative" if r2.ends_with(suf) => {
                        word = drop_suffix(&word, 5);
                        r1 = drop_suffix(&r1, 5);
                        r2 = drop_suffix(&r2, 5);
                    }
                    _ => {}
                }
            }
            break;
        }
    }

    // STEP 4
    for &suf in STEP4 {
        if word.ends_with(suf) {
            if r2.ends_with(suf) {
                if suf == "ion" {
                    if nth_from_end(&word, 4).is_some_and(|c| matches!(c, 's' | 't')) {
                        word = drop_suffix(&word, 3);
                        r1 = drop_suffix(&r1, 3);
                        r2 = drop_suffix(&r2, 3);
                    }
                } else {
                    let n = char_len(suf);
                    word = drop_suffix(&word, n);
                    r1 = drop_suffix(&r1, n);
                    r2 = drop_suffix(&r2, n);
                }
            }
            break;
        }
    }

    // STEP 5
    if (r2.ends_with('l') && nth_from_end(&word, 2) == Some('l')) || r2.ends_with('e') {
        word = drop_suffix(&word, 1);
    } else if r1.ends_with('e') && char_len(&word) >= 4 {
        let c2 = nth_from_end(&word, 2);
        let c3 = nth_from_end(&word, 3);
        let c4 = nth_from_end(&word, 4);
        let not_short = c2.is_some_and(|c| is_vowel(c, VOWELS) || matches!(c, 'w' | 'x' | 'Y'))
            || c3.is_some_and(|c| !is_vowel(c, VOWELS))
            || c4.is_some_and(|c| is_vowel(c, VOWELS));
        if not_short {
            word = drop_suffix(&word, 1);
        }
    }

    word.replace('Y', "y")
}

pub(crate) fn stem_german(input: &str, stopwords: &BTreeSet<String>) -> String {
    const VOWELS: &str = "aeiouyäöü";
    const S_ENDING: &str = "bdfghklmnrt";
    const ST_ENDING: &str = "bdfghklmnt";
    const STEP1: &[&str] = &["ern", "em", "er", "en", "es", "e", "s"];
    const STEP2: &[&str] = &["est", "en", "er", "st"];
    const STEP3: &[&str] = &["isch", "lich", "heit", "keit", "end", "ung", "ig", "ik"];

    let word_lc = input.to_lowercase();
    if stopwords.contains(&word_lc) {
        return word_lc;
    }

    let mut chars: Vec<char> = word_lc.replace('ß', "ss").chars().collect();
    for i in 1..chars.len().saturating_sub(1) {
        if is_vowel(chars[i - 1], VOWELS) && is_vowel(chars[i + 1], VOWELS) {
            if chars[i] == 'u' {
                chars[i] = 'U';
            } else if chars[i] == 'y' {
                chars[i] = 'Y';
            }
        }
    }
    let mut word: String = chars.iter().collect();
    let (mut r1, mut r2) = r1r2_standard(&word, VOWELS);

    for i in 1..chars.len() {
        if !is_vowel(chars[i], VOWELS) && is_vowel(chars[i - 1], VOWELS) {
            if i + 1 < 3 {
                r1 = chars.iter().skip(3).collect();
            }
            break;
        }
    }

    for &suf in STEP1 {
        if r1.ends_with(suf) {
            let n = char_len(suf);
            if matches!(suf, "en" | "es" | "e") && slice_from_end(&word, n + 4, n) == "niss" {
                word = drop_suffix(&word, n + 1);
                r1 = drop_suffix(&r1, n + 1);
                r2 = drop_suffix(&r2, n + 1);
            } else if suf == "s" {
                if nth_from_end(&word, 2).is_some_and(|c| S_ENDING.contains(c)) {
                    word = drop_suffix(&word, 1);
                    r1 = drop_suffix(&r1, 1);
                    r2 = drop_suffix(&r2, 1);
                }
            } else {
                word = drop_suffix(&word, n);
                r1 = drop_suffix(&r1, n);
                r2 = drop_suffix(&r2, n);
            }
            break;
        }
    }

    for &suf in STEP2 {
        if r1.ends_with(suf) {
            let n = char_len(suf);
            if suf == "st" {
                if nth_from_end(&word, 3).is_some_and(|c| ST_ENDING.contains(c))
                    && char_len(&word) >= 6
                {
                    word = drop_suffix(&word, 2);
                    r1 = drop_suffix(&r1, 2);
                    r2 = drop_suffix(&r2, 2);
                }
            } else {
                word = drop_suffix(&word, n);
                r1 = drop_suffix(&r1, n);
                r2 = drop_suffix(&r2, n);
            }
            break;
        }
    }

    for &suf in STEP3 {
        if r2.ends_with(suf) {
            let n = char_len(suf);
            match suf {
                "end" | "ung" => {
                    if slice_from_end(&r2, n + 2, n).contains("ig")
                        && !slice_from_end(&r2, n + 3, n + 2).contains('e')
                    {
                        word = drop_suffix(&word, n + 2);
                    } else {
                        word = drop_suffix(&word, n);
                    }
                }
                "ig" | "ik" | "isch" if !slice_from_end(&r2, n + 1, n).contains('e') => {
                    word = drop_suffix(&word, n);
                }
                "lich" | "heit" => {
                    let prev2 = slice_from_end(&r1, n + 2, n);
                    if prev2.contains("er") || prev2.contains("en") {
                        word = drop_suffix(&word, n + 2);
                    } else {
                        word = drop_suffix(&word, n);
                    }
                }
                "keit" => {
                    if slice_from_end(&r2, n + 4, n).contains("lich") {
                        word = drop_suffix(&word, n + 4);
                    } else if slice_from_end(&r2, n + 2, n).contains("ig") {
                        word = drop_suffix(&word, n + 2);
                    } else {
                        word = drop_suffix(&word, n);
                    }
                }
                _ => {}
            }
            break;
        }
    }

    word.replace('ä', "a")
        .replace('ö', "o")
        .replace(['ü', 'U'], "u")
        .replace('Y', "y")
}

pub(crate) fn stem_norwegian(input: &str, stopwords: &BTreeSet<String>) -> String {
    const VOWELS: &str = "aeiouyæåø";
    const S_ENDING: &str = "bcdfghjlmnoprtvyz";
    const STEP1: &[&str] = &[
        "hetenes", "hetene", "hetens", "heter", "heten", "endes", "ande", "ende", "edes", "enes",
        "erte", "ede", "ane", "ene", "ens", "ers", "ets", "het", "ast", "ert", "en", "ar", "er",
        "as", "es", "et", "a", "e", "s",
    ];
    const STEP2: &[&str] = &["dt", "vt"];
    const STEP3: &[&str] = &[
        "hetslov", "eleg", "elig", "elov", "slov", "leg", "eig", "lig", "els", "lov", "ig",
    ];

    let mut word = input.to_lowercase();
    if stopwords.contains(&word) {
        return word;
    }
    let mut r1 = r1_scandinavian(&word, VOWELS);

    for &suf in STEP1 {
        if r1.ends_with(suf) {
            if matches!(suf, "erte" | "ert") {
                word = suffix_replace(&word, suf, "er");
                r1 = suffix_replace(&r1, suf, "er");
            } else if suf == "s" {
                if nth_from_end(&word, 2).is_some_and(|c| S_ENDING.contains(c))
                    || (nth_from_end(&word, 2) == Some('k')
                        && nth_from_end(&word, 3).is_some_and(|c| !is_vowel(c, VOWELS)))
                {
                    word = drop_suffix(&word, 1);
                    r1 = drop_suffix(&r1, 1);
                }
            } else {
                let n = char_len(suf);
                word = drop_suffix(&word, n);
                r1 = drop_suffix(&r1, n);
            }
            break;
        }
    }

    for &suf in STEP2 {
        if r1.ends_with(suf) {
            word = drop_suffix(&word, 1);
            r1 = drop_suffix(&r1, 1);
            break;
        }
    }

    for &suf in STEP3 {
        if r1.ends_with(suf) {
            word = drop_suffix(&word, char_len(suf));
            break;
        }
    }

    word
}

pub(crate) fn stem_swedish(input: &str, stopwords: &BTreeSet<String>) -> String {
    const VOWELS: &str = "aeiouyäåö";
    const S_ENDING: &str = "bcdfghjklmnoprtvy";
    const STEP1: &[&str] = &[
        "heterna", "hetens", "heter", "heten", "anden", "arnas", "ernas", "ornas", "andes",
        "andet", "arens", "arna", "erna", "orna", "ande", "arne", "aste", "aren", "ades", "erns",
        "ade", "are", "ern", "ens", "het", "ast", "ad", "en", "ar", "er", "or", "as", "es", "at",
        "a", "e", "s",
    ];
    const STEP2: &[&str] = &["dd", "gd", "nn", "dt", "gt", "kt", "tt"];
    const STEP3: &[&str] = &["fullt", "löst", "els", "lig", "ig"];

    let mut word = input.to_lowercase();
    if stopwords.contains(&word) {
        return word;
    }
    let mut r1 = r1_scandinavian(&word, VOWELS);

    for &suf in STEP1 {
        if r1.ends_with(suf) {
            if suf == "s" {
                if nth_from_end(&word, 2).is_some_and(|c| S_ENDING.contains(c)) {
                    word = drop_suffix(&word, 1);
                    r1 = drop_suffix(&r1, 1);
                }
            } else {
                let n = char_len(suf);
                word = drop_suffix(&word, n);
                r1 = drop_suffix(&r1, n);
            }
            break;
        }
    }

    for &suf in STEP2 {
        if r1.ends_with(suf) {
            word = drop_suffix(&word, 1);
            r1 = drop_suffix(&r1, 1);
            break;
        }
    }

    for &suf in STEP3 {
        if r1.ends_with(suf) {
            if matches!(suf, "els" | "lig" | "ig") {
                word = drop_suffix(&word, char_len(suf));
            } else {
                word = drop_suffix(&word, 1);
            }
            break;
        }
    }

    word
}
