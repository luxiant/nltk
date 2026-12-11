//! Non-Germanic/non-Romance Snowball stemmers: Arabic, Finnish, Hungarian, and Russian.

use std::collections::BTreeSet;

use super::{
    char_len, drop_prefix, drop_suffix, ends_with_any, is_vowel, nth_from_end, prefix_replace,
    r1r2_standard, slice_from_end, suffix_replace, tail_chars,
};

pub(crate) fn stem_arabic(input: &str, stopwords: &BTreeSet<String>) -> String {
    let mut is_verb = true;
    let mut is_noun = true;
    let mut is_defined = false;

    // checks_1
    for prefix in [
        "\u{0643}\u{0627}\u{0644}",
        "\u{0628}\u{0627}\u{0644}",
        "\u{0627}\u{0644}",
        "\u{0644}\u{0644}",
    ] {
        if input.starts_with(prefix) {
            let len = char_len(input);
            if matches!(
                prefix,
                "\u{0643}\u{0627}\u{0644}" | "\u{0628}\u{0627}\u{0644}"
            ) && len > 4
            {
                is_noun = true;
                is_verb = false;
                is_defined = true;
                break;
            }
            if matches!(prefix, "\u{0627}\u{0644}" | "\u{0644}\u{0644}") && len > 3 {
                is_noun = true;
                is_verb = false;
                is_defined = true;
                break;
            }
        }
    }

    // checks_2
    if (input.ends_with('\u{0629}') && char_len(input) > 2)
        || (input.ends_with("\u{0627}\u{062a}") && char_len(input) > 3)
    {
        is_noun = true;
        is_verb = false;
    }

    // normalize_pre: strip vocalization (U+064B..=U+0652), kasheeda (U+0640), punctuation (U+060C..=U+061F)
    let mut word: String = input
        .chars()
        .filter(|&c| {
            !('\u{064B}'..='\u{0652}').contains(&c)
                && c != '\u{0640}'
                && !('\u{060C}'..='\u{061F}').contains(&c)
        })
        .collect();

    if stopwords.contains(&word) || char_len(&word) <= 2 {
        return word;
    }

    let mut suf_verb_step1_ok = false;
    let mut suf_verb_step2a_ok = false;
    let mut suf_verb_step2b_ok = false;
    let mut suf_noun_step2c2_ok = false;
    let mut suf_noun_step2a_ok = false;
    let mut suf_noun_step2b_ok = false;
    let mut suf_noun_step1b_ok = false;
    let mut pre_step2a_ok = false;
    let mut pre_step3a_noun_ok = false;

    if is_verb {
        // Suffix_Verb_Step1
        for suf in [
            "\u{0647}",
            "\u{0643}",
            "\u{0646}\u{064a}",
            "\u{0646}\u{0627}",
            "\u{0647}\u{0627}",
            "\u{0647}\u{0645}",
            "\u{0647}\u{0646}",
            "\u{0643}\u{0645}",
            "\u{0643}\u{0646}",
            "\u{0647}\u{0645}\u{0627}",
            "\u{0643}\u{0645}\u{0627}",
            "\u{0643}\u{0645}\u{0648}",
        ] {
            if word.ends_with(suf) {
                let sl = char_len(suf);
                let wl = char_len(&word);
                if (sl == 1 && wl >= 4) || (sl == 2 && wl >= 5) || (sl == 3 && wl >= 6) {
                    word = drop_suffix(&word, sl);
                    suf_verb_step1_ok = true;
                    break;
                }
            }
        }

        let apply_verb_step2a = |w: &mut String, ok: &mut bool| {
            for suf in [
                "\u{062a}",
                "\u{0627}",
                "\u{0646}",
                "\u{064a}",
                "\u{0646}\u{0627}",
                "\u{062a}\u{0627}",
                "\u{062a}\u{0646}",
                "\u{0627}\u{0646}",
                "\u{0648}\u{0646}",
                "\u{064a}\u{0646}",
                "\u{062a}\u{0645}\u{0627}",
            ] {
                if w.ends_with(suf) && char_len(w) > 3 {
                    let wl = char_len(w);
                    if matches!(suf, "\u{062a}" | "\u{0627}" | "\u{0646}" | "\u{064a}") && wl >= 4 {
                        *w = drop_suffix(w, 1);
                        *ok = true;
                        break;
                    }
                    if matches!(
                        suf,
                        "\u{0646}\u{0627}" | "\u{062a}\u{0627}" | "\u{062a}\u{0646}"
                    ) && wl >= 5
                    {
                        *w = drop_suffix(w, 2);
                        *ok = true;
                        break;
                    }
                    if matches!(
                        suf,
                        "\u{0627}\u{0646}" | "\u{0648}\u{0646}" | "\u{064a}\u{0646}"
                    ) && wl > 5
                    {
                        *w = drop_suffix(w, 2);
                        *ok = true;
                        break;
                    }
                    if suf == "\u{062a}\u{0645}\u{0627}" && wl >= 6 {
                        *w = drop_suffix(w, 3);
                        *ok = true;
                        break;
                    }
                }
            }
        };

        if suf_verb_step1_ok {
            apply_verb_step2a(&mut word, &mut suf_verb_step2a_ok);
            if !suf_verb_step2a_ok {
                if word.ends_with("\u{062a}\u{0645}\u{0648}") && char_len(&word) >= 6 {
                    word = drop_suffix(&word, 3);
                } else if word.ends_with('\u{0648}') && char_len(&word) >= 4 {
                    word = drop_suffix(&word, 1);
                }
            }
        } else {
            for suf in ["\u{0648}\u{0627}", "\u{062a}\u{0645}"] {
                if word.ends_with(suf) && char_len(&word) >= 5 {
                    word = drop_suffix(&word, 2);
                    suf_verb_step2b_ok = true;
                    break;
                }
            }
            if !suf_verb_step2b_ok {
                apply_verb_step2a(&mut word, &mut suf_verb_step2a_ok);
            }
        }
    }

    if is_noun {
        // Suffix_Noun_Step2c2
        if word.ends_with('\u{0629}') && char_len(&word) >= 3 {
            word = drop_suffix(&word, 1);
            suf_noun_step2c2_ok = true;
        }
        if !suf_noun_step2c2_ok {
            let apply_noun_2a = |w: &mut String, ok: &mut bool| {
                for suf in ["\u{0627}", "\u{064a}", "\u{0648}"] {
                    if w.ends_with(suf) && char_len(w) > 4 {
                        *w = drop_suffix(w, 1);
                        *ok = true;
                        break;
                    }
                }
            };
            let apply_noun_2b = |w: &mut String, ok: &mut bool| {
                if w.ends_with("\u{0627}\u{062a}") && char_len(w) >= 5 {
                    *w = drop_suffix(w, 2);
                    *ok = true;
                }
            };
            let apply_noun_2c1 = |w: &mut String| {
                if w.ends_with('\u{062a}') && char_len(w) >= 4 {
                    *w = drop_suffix(w, 1);
                }
            };

            if !is_defined {
                // Suffix_Noun_Step1a
                for suf in [
                    "\u{064a}",
                    "\u{0643}",
                    "\u{0647}",
                    "\u{0646}\u{0627}",
                    "\u{0643}\u{0645}",
                    "\u{0647}\u{0627}",
                    "\u{0647}\u{0646}",
                    "\u{0647}\u{0645}",
                    "\u{0643}\u{0645}\u{0627}",
                    "\u{0647}\u{0645}\u{0627}",
                ] {
                    if word.ends_with(suf) {
                        let sl = char_len(suf);
                        let wl = char_len(&word);
                        if (sl == 1 && wl >= 4) || (sl == 2 && wl >= 5) || (sl == 3 && wl >= 6) {
                            word = drop_suffix(&word, sl);
                            break;
                        }
                    }
                }
                apply_noun_2a(&mut word, &mut suf_noun_step2a_ok);
                if !suf_noun_step2a_ok {
                    apply_noun_2b(&mut word, &mut suf_noun_step2b_ok);
                }
                if !suf_noun_step2b_ok && !suf_noun_step2a_ok {
                    apply_noun_2c1(&mut word);
                }
            } else {
                // Suffix_Noun_Step1b
                if word.ends_with('\u{0646}') && char_len(&word) > 5 {
                    word = drop_suffix(&word, 1);
                    suf_noun_step1b_ok = true;
                }
                if suf_noun_step1b_ok {
                    apply_noun_2a(&mut word, &mut suf_noun_step2a_ok);
                    if !suf_noun_step2a_ok {
                        apply_noun_2b(&mut word, &mut suf_noun_step2b_ok);
                    }
                    if !suf_noun_step2b_ok && !suf_noun_step2a_ok {
                        apply_noun_2c1(&mut word);
                    }
                } else {
                    apply_noun_2b(&mut word, &mut suf_noun_step2b_ok);
                }
            }
        }
        // Suffix_Noun_Step3
        if word.ends_with('\u{064a}') && char_len(&word) >= 3 {
            word = drop_suffix(&word, 1);
        }
    }

    if !is_noun && is_verb && word.ends_with('\u{0649}') {
        word = suffix_replace(&word, "\u{0649}", "\u{064a}");
    }

    // Prefix_Step1
    for (pre, repl) in [
        ("\u{0623}\u{0623}", "\u{0623}"),
        ("\u{0623}\u{0622}", "\u{0622}"),
        ("\u{0623}\u{0624}", "\u{0624}"),
        ("\u{0623}\u{0627}", "\u{0627}"),
        ("\u{0623}\u{0625}", "\u{0625}"),
    ] {
        if word.starts_with(pre) && char_len(&word) > 3 {
            word = prefix_replace(&word, pre, repl);
            break;
        }
    }

    // Prefix_Step2a
    for pre in ["\u{0641}\u{0627}\u{0644}", "\u{0648}\u{0627}\u{0644}"] {
        if word.starts_with(pre) && char_len(&word) > 5 {
            word = drop_prefix(&word, 3);
            pre_step2a_ok = true;
            break;
        }
    }
    if !pre_step2a_ok {
        for pre in ["\u{0641}", "\u{0648}"] {
            if word.starts_with(pre)
                && char_len(&word) > 3
                && !word.starts_with("\u{0648}\u{0627}")
                && !word.starts_with("\u{0641}\u{0627}")
            {
                word = drop_prefix(&word, 1);
                break;
            }
        }
    }

    // Prefix_Step3a_Noun
    for pre in [
        "\u{0627}\u{0644}",
        "\u{0644}\u{0644}",
        "\u{0643}\u{0627}\u{0644}",
        "\u{0628}\u{0627}\u{0644}",
    ] {
        if word.starts_with(pre) {
            let pl = char_len(pre);
            let wl = char_len(&word);
            if pl == 2 && wl > 4 {
                word = drop_prefix(&word, 2);
                pre_step3a_noun_ok = true;
                break;
            }
            if pl == 3 && wl > 5 {
                word = drop_prefix(&word, 3);
                break;
            }
        }
    }

    if !pre_step3a_noun_ok && is_noun {
        for pre in [
            "\u{0628}",
            "\u{0643}",
            "\u{0644}",
            "\u{0628}\u{0628}",
            "\u{0643}\u{0643}",
        ] {
            if word.starts_with(pre) {
                let wl = char_len(&word);
                if wl > 3 {
                    if pre == "\u{0628}" {
                        word = drop_prefix(&word, 1);
                        break;
                    }
                    if pre == "\u{0628}\u{0628}" {
                        word = prefix_replace(&word, pre, "\u{0628}");
                        break;
                    }
                    if pre == "\u{0643}\u{0643}" {
                        word = prefix_replace(&word, pre, "\u{0643}");
                        break;
                    }
                }
                if matches!(pre, "\u{0643}" | "\u{0644}") && wl > 4 {
                    word = drop_prefix(&word, 1);
                    break;
                }
            }
        }
    } else if is_verb {
        for (pre, repl) in [
            ("\u{0633}\u{064a}", "\u{064a}"),
            ("\u{0633}\u{062a}", "\u{062a}"),
            ("\u{0633}\u{0646}", "\u{0646}"),
            ("\u{0633}\u{0623}", "\u{0623}"),
        ] {
            if word.starts_with(pre) && char_len(&word) > 4 {
                word = prefix_replace(&word, pre, repl);
                break;
            }
        }
        for pre in [
            "\u{064a}\u{0633}\u{062a}",
            "\u{0646}\u{0633}\u{062a}",
            "\u{062a}\u{0633}\u{062a}",
        ] {
            if word.starts_with(pre) && char_len(&word) > 4 {
                word = prefix_replace(&word, pre, "\u{0627}\u{0633}\u{062a}");
                break;
            }
        }
    }

    // normalize_post
    for h in ["\u{0623}", "\u{0625}", "\u{0622}", "\u{0624}", "\u{0626}"] {
        if word.ends_with(h) {
            word = suffix_replace(&word, h, "\u{0621}");
            break;
        }
    }
    word.chars()
        .map(|c| match c {
            '\u{0622}' | '\u{0623}' | '\u{0625}' => '\u{0627}',
            '\u{0624}' => '\u{0648}',
            '\u{0626}' => '\u{064a}',
            other => other,
        })
        .collect()
}

pub(crate) fn stem_finnish(input: &str, stopwords: &BTreeSet<String>) -> String {
    const VOWELS: &str = "aeiouyäö";
    const RESTRICTED_VOWELS: &str = "aeiouäö";
    const CONSONANTS: &str = "bcdfghjklmnpqrstvwxz";
    const LONG_VOWELS: &[&str] = &["aa", "ee", "ii", "oo", "uu", "ää", "öö"];
    const DOUBLE_CONS: &[&str] = &[
        "bb", "cc", "dd", "ff", "gg", "hh", "jj", "kk", "ll", "mm", "nn", "pp", "qq", "rr", "ss",
        "tt", "vv", "ww", "xx", "zz",
    ];
    const STEP1: &[&str] = &[
        "kaan", "kään", "sti", "kin", "han", "hän", "ko", "kö", "pa", "pä",
    ];
    const STEP2: &[&str] = &["nsa", "nsä", "mme", "nne", "si", "ni", "an", "än", "en"];
    const STEP3: &[&str] = &[
        "siin", "tten", "seen", "han", "hen", "hin", "hon", "hän", "hön", "den", "tta", "ttä",
        "ssa", "ssä", "sta", "stä", "lla", "llä", "lta", "ltä", "lle", "ksi", "ine", "ta", "tä",
        "na", "nä", "a", "ä", "n",
    ];
    const STEP4: &[&str] = &[
        "impi", "impa", "impä", "immi", "imma", "immä", "mpi", "mpa", "mpä", "mmi", "mma", "mmä",
        "eja", "ejä",
    ];

    let mut word = input.to_lowercase();
    if stopwords.contains(&word) {
        return word;
    }

    let (mut r1, mut r2) = r1r2_standard(&word, VOWELS);
    let mut step3_success = false;

    for &suf in STEP1 {
        if r1.ends_with(suf) {
            let n = char_len(suf);
            if suf == "sti" {
                if r2.contains(suf) {
                    word = drop_suffix(&word, 3);
                    r1 = drop_suffix(&r1, 3);
                    r2 = drop_suffix(&r2, 3);
                }
            } else if nth_from_end(&word, n + 1).is_some_and(|c| "ntaeiouyäö".contains(c)) {
                word = drop_suffix(&word, n);
                r1 = drop_suffix(&r1, n);
                r2 = drop_suffix(&r2, n);
            }
            break;
        }
    }

    for &suf in STEP2 {
        if r1.ends_with(suf) {
            match suf {
                "si" => {
                    if nth_from_end(&word, 3) != Some('k') {
                        word = drop_suffix(&word, 2);
                        r1 = drop_suffix(&r1, 2);
                        r2 = drop_suffix(&r2, 2);
                    }
                }
                "ni" => {
                    word = drop_suffix(&word, 2);
                    r1 = drop_suffix(&r1, 2);
                    r2 = drop_suffix(&r2, 2);
                    if word.ends_with("kse") {
                        word = suffix_replace(&word, "kse", "ksi");
                    }
                    if r1.ends_with("kse") {
                        r1 = suffix_replace(&r1, "kse", "ksi");
                    }
                    if r2.ends_with("kse") {
                        r2 = suffix_replace(&r2, "kse", "ksi");
                    }
                }
                "an" => {
                    if matches!(slice_from_end(&word, 4, 2).as_str(), "ta" | "na")
                        || matches!(
                            slice_from_end(&word, 5, 2).as_str(),
                            "ssa" | "sta" | "lla" | "lta"
                        )
                    {
                        word = drop_suffix(&word, 2);
                        r1 = drop_suffix(&r1, 2);
                        r2 = drop_suffix(&r2, 2);
                    }
                }
                "än" => {
                    if matches!(slice_from_end(&word, 4, 2).as_str(), "tä" | "nä")
                        || matches!(
                            slice_from_end(&word, 5, 2).as_str(),
                            "ssä" | "stä" | "llä" | "ltä"
                        )
                    {
                        word = drop_suffix(&word, 2);
                        r1 = drop_suffix(&r1, 2);
                        r2 = drop_suffix(&r2, 2);
                    }
                }
                "en" => {
                    if matches!(slice_from_end(&word, 5, 2).as_str(), "lle" | "ine") {
                        word = drop_suffix(&word, 2);
                        r1 = drop_suffix(&r1, 2);
                        r2 = drop_suffix(&r2, 2);
                    }
                }
                _ => {
                    word = drop_suffix(&word, 3);
                    r1 = drop_suffix(&r1, 3);
                    r2 = drop_suffix(&r2, 3);
                }
            }
            break;
        }
    }

    for &suf in STEP3 {
        if r1.ends_with(suf) {
            let n = char_len(suf);
            match suf {
                "han" | "hen" | "hin" | "hon" | "hän" | "hön" => {
                    let expected = match suf {
                        "han" => 'a',
                        "hen" => 'e',
                        "hin" => 'i',
                        "hon" => 'o',
                        "hän" => 'ä',
                        _ => 'ö',
                    };
                    if nth_from_end(&word, 4) == Some(expected) {
                        word = drop_suffix(&word, 3);
                        r1 = drop_suffix(&r1, 3);
                        r2 = drop_suffix(&r2, 3);
                        step3_success = true;
                    }
                }
                "siin" | "den" | "tten" => {
                    if nth_from_end(&word, n + 1) == Some('i')
                        && nth_from_end(&word, n + 2).is_some_and(|c| RESTRICTED_VOWELS.contains(c))
                    {
                        word = drop_suffix(&word, n);
                        r1 = drop_suffix(&r1, n);
                        r2 = drop_suffix(&r2, n);
                        step3_success = true;
                    } else {
                        continue;
                    }
                }
                "seen" => {
                    if LONG_VOWELS.contains(&slice_from_end(&word, 6, 4).as_str()) {
                        word = drop_suffix(&word, 4);
                        r1 = drop_suffix(&r1, 4);
                        r2 = drop_suffix(&r2, 4);
                        step3_success = true;
                    } else {
                        continue;
                    }
                }
                "a" | "ä" => {
                    if nth_from_end(&word, 2).is_some_and(|c| is_vowel(c, VOWELS))
                        && nth_from_end(&word, 3).is_some_and(|c| CONSONANTS.contains(c))
                    {
                        word = drop_suffix(&word, 1);
                        r1 = drop_suffix(&r1, 1);
                        r2 = drop_suffix(&r2, 1);
                        step3_success = true;
                    }
                }
                "tta" | "ttä" => {
                    if nth_from_end(&word, 4) == Some('e') {
                        word = drop_suffix(&word, 3);
                        r1 = drop_suffix(&r1, 3);
                        r2 = drop_suffix(&r2, 3);
                        step3_success = true;
                    }
                }
                "n" => {
                    word = drop_suffix(&word, 1);
                    r1 = drop_suffix(&r1, 1);
                    r2 = drop_suffix(&r2, 1);
                    step3_success = true;
                    let t2 = tail_chars(&word, 2);
                    if t2 == "ie" || LONG_VOWELS.contains(&t2.as_str()) {
                        word = drop_suffix(&word, 1);
                        r1 = drop_suffix(&r1, 1);
                        r2 = drop_suffix(&r2, 1);
                    }
                }
                _ => {
                    word = drop_suffix(&word, n);
                    r1 = drop_suffix(&r1, n);
                    r2 = drop_suffix(&r2, n);
                    step3_success = true;
                }
            }
            break;
        }
    }

    for &suf in STEP4 {
        if r2.ends_with(suf) {
            let n = char_len(suf);
            if matches!(suf, "mpi" | "mpa" | "mpä" | "mmi" | "mma" | "mmä") {
                if slice_from_end(&word, 5, 3) != "po" {
                    word = drop_suffix(&word, 3);
                    r1 = drop_suffix(&r1, 3);
                    r2 = drop_suffix(&r2, 3);
                }
            } else {
                word = drop_suffix(&word, n);
                r1 = drop_suffix(&r1, n);
                r2 = drop_suffix(&r2, n);
            }
            break;
        }
    }

    if step3_success && nth_from_end(&r1, 1).is_some_and(|c| matches!(c, 'i' | 'j')) {
        word = drop_suffix(&word, 1);
        r1 = drop_suffix(&r1, 1);
    } else if !step3_success
        && char_len(&r1) >= 2
        && nth_from_end(&r1, 1) == Some('t')
        && nth_from_end(&r1, 2).is_some_and(|c| is_vowel(c, VOWELS))
    {
        word = drop_suffix(&word, 1);
        r1 = drop_suffix(&r1, 1);
        r2 = drop_suffix(&r2, 1);
        if r2.ends_with("imma") {
            word = drop_suffix(&word, 4);
            r1 = drop_suffix(&r1, 4);
        } else if r2.ends_with("mma") && slice_from_end(&r2, 5, 3) != "po" {
            word = drop_suffix(&word, 3);
            r1 = drop_suffix(&r1, 3);
        }
    }

    if LONG_VOWELS.contains(&tail_chars(&r1, 2).as_str()) {
        word = drop_suffix(&word, 1);
        r1 = drop_suffix(&r1, 1);
    }
    if char_len(&r1) >= 2
        && nth_from_end(&r1, 2).is_some_and(|c| CONSONANTS.contains(c))
        && nth_from_end(&r1, 1).is_some_and(|c| "aäei".contains(c))
    {
        word = drop_suffix(&word, 1);
        r1 = drop_suffix(&r1, 1);
    }
    if ends_with_any(&r1, &["oj", "uj"]) {
        word = drop_suffix(&word, 1);
        r1 = drop_suffix(&r1, 1);
    }
    if r1.ends_with("jo") {
        word = drop_suffix(&word, 1);
    }

    let wchars: Vec<char> = word.chars().collect();
    let wlen = wchars.len();
    for i in 1..wlen {
        let idx = wlen - i;
        if is_vowel(wchars[idx], VOWELS) {
            continue;
        }
        if idx >= 1 {
            let pair: String = [wchars[idx - 1], wchars[idx]].into_iter().collect();
            if DOUBLE_CONS.contains(&pair.as_str()) {
                let mut out: Vec<char> = Vec::with_capacity(wlen - 1);
                out.extend_from_slice(&wchars[..idx]);
                out.extend_from_slice(&wchars[idx + 1..]);
                return out.into_iter().collect();
            }
        }
        break;
    }

    word
}

fn r1_hungarian(word: &str, vowels: &str) -> String {
    const DIGRAPHS: &[&str] = &["cs", "dz", "dzs", "gy", "ly", "ny", "ty", "zs"];
    let chars: Vec<char> = word.chars().collect();
    if chars.is_empty() {
        return String::new();
    }
    if is_vowel(chars[0], vowels) {
        let rest: String = chars[1..].iter().collect();
        for &dg in DIGRAPHS {
            if rest.contains(dg)
                && let Some(last_ch) = dg.chars().last()
                && let Some(pos) = chars.iter().position(|&c| c == last_ch)
            {
                return chars[pos + 1..].iter().collect();
            }
        }
        for i in 1..chars.len() {
            if !is_vowel(chars[i], vowels) {
                return chars[i + 1..].iter().collect();
            }
        }
    } else {
        for i in 1..chars.len() {
            if is_vowel(chars[i], vowels) {
                return chars[i + 1..].iter().collect();
            }
        }
    }
    String::new()
}

pub(crate) fn stem_hungarian(input: &str, stopwords: &BTreeSet<String>) -> String {
    const VOWELS: &str = "aeiouöüáéíóõúû";
    const DOUBLE_CONS: &[&str] = &[
        "bb", "cc", "ccs", "dd", "ff", "gg", "ggy", "jj", "kk", "ll", "lly", "mm", "nn", "nny",
        "pp", "rr", "ss", "ssz", "tt", "tty", "vv", "zz", "zzs",
    ];
    const STEP2: &[&str] = &[
        "képpen", "onként", "enként", "anként", "képp", "ként", "ban", "ben", "nak", "nek", "val",
        "vel", "tól", "tõl", "ról", "rõl", "ból", "bõl", "hoz", "hez", "höz", "nál", "nél", "ért",
        "kor", "ba", "be", "ra", "re", "ig", "at", "et", "ot", "öt", "ul", "ül", "vá", "vé", "en",
        "on", "an", "ön", "n", "t",
    ];
    const STEP3: &[&str] = &["ánként", "án", "én"];
    const STEP4: &[&str] = &["astul", "estül", "ástul", "éstül", "stul", "stül"];
    const STEP6: &[&str] = &[
        "oké", "öké", "aké", "eké", "áké", "áéi", "éké", "ééi", "ké", "éi", "éé", "é",
    ];
    const STEP7: &[&str] = &[
        "ájuk", "éjük", "ünk", "unk", "juk", "jük", "ánk", "énk", "nk", "uk", "ük", "em", "om",
        "am", "od", "ed", "ad", "öd", "ja", "je", "ám", "ád", "ém", "éd", "m", "d", "a", "e", "o",
        "á", "é",
    ];
    const STEP8: &[&str] = &[
        "jaitok", "jeitek", "jaink", "jeink", "aitok", "eitek", "áitok", "éitek", "jaim", "jeim",
        "jaid", "jeid", "eink", "aink", "itek", "jeik", "jaik", "áink", "éink", "aim", "eim",
        "aid", "eid", "jai", "jei", "ink", "aik", "eik", "áim", "áid", "áik", "éim", "éid", "éik",
        "im", "id", "ai", "ei", "ik", "ái", "éi", "i",
    ];
    const STEP9: &[&str] = &["ák", "ék", "ök", "ok", "ek", "ak", "k"];

    let mut word = input.to_lowercase();
    if word.is_empty() || stopwords.contains(&word) {
        return word;
    }

    let mut r1 = r1_hungarian(&word, VOWELS);

    // STEP 1
    if ends_with_any(&r1, &["al", "el"]) {
        for &dc in DOUBLE_CONS {
            let dcl = char_len(dc);
            if slice_from_end(&word, 2 + dcl, 2) == dc {
                let mut next = drop_suffix(&word, 4);
                if let Some(c) = nth_from_end(&word, 3) {
                    next.push(c);
                }
                word = next;
                if slice_from_end(&r1, 2 + dcl, 2) == dc {
                    let mut nr1 = drop_suffix(&r1, 4);
                    if let Some(c) = nth_from_end(&r1, 3) {
                        nr1.push(c);
                    }
                    r1 = nr1;
                }
                break;
            }
        }
    }

    // STEP 2
    for &suf in STEP2 {
        if word.ends_with(suf) {
            if r1.ends_with(suf) {
                let n = char_len(suf);
                word = drop_suffix(&word, n);
                r1 = drop_suffix(&r1, n);
                if r1.ends_with('á') {
                    word = format!("{}a", drop_suffix(&word, 1));
                    r1 = suffix_replace(&r1, "á", "a");
                } else if r1.ends_with('é') {
                    word = format!("{}e", drop_suffix(&word, 1));
                    r1 = suffix_replace(&r1, "é", "e");
                }
            }
            break;
        }
    }

    // STEP 3
    for &suf in STEP3 {
        if r1.ends_with(suf) {
            let repl = if suf == "én" { "e" } else { "a" };
            word = suffix_replace(&word, suf, repl);
            r1 = suffix_replace(&r1, suf, repl);
            break;
        }
    }

    // STEP 4
    for &suf in STEP4 {
        if r1.ends_with(suf) {
            if suf == "ástul" {
                word = suffix_replace(&word, suf, "a");
                r1 = suffix_replace(&r1, suf, "a");
            } else if suf == "éstül" {
                word = suffix_replace(&word, suf, "e");
                r1 = suffix_replace(&r1, suf, "e");
            } else {
                let n = char_len(suf);
                word = drop_suffix(&word, n);
                r1 = drop_suffix(&r1, n);
            }
            break;
        }
    }

    // STEP 5
    for suf in ["á", "é"] {
        if r1.ends_with(suf) {
            for &dc in DOUBLE_CONS {
                let dcl = char_len(dc);
                if slice_from_end(&word, 1 + dcl, 1) == dc {
                    let mut next = drop_suffix(&word, 3);
                    if let Some(c) = nth_from_end(&word, 2) {
                        next.push(c);
                    }
                    word = next;
                    if slice_from_end(&r1, 1 + dcl, 1) == dc {
                        let mut nr1 = drop_suffix(&r1, 3);
                        if let Some(c) = nth_from_end(&r1, 2) {
                            nr1.push(c);
                        }
                        r1 = nr1;
                    }
                    break;
                }
            }
        }
    }

    // STEP 6
    for &suf in STEP6 {
        if r1.ends_with(suf) {
            if matches!(suf, "áké" | "áéi") {
                word = suffix_replace(&word, suf, "a");
                r1 = suffix_replace(&r1, suf, "a");
            } else if matches!(suf, "éké" | "ééi" | "éé") {
                word = suffix_replace(&word, suf, "e");
                r1 = suffix_replace(&r1, suf, "e");
            } else {
                let n = char_len(suf);
                word = drop_suffix(&word, n);
                r1 = drop_suffix(&r1, n);
            }
            break;
        }
    }

    // STEP 7
    for &suf in STEP7 {
        if word.ends_with(suf) {
            if r1.ends_with(suf) {
                if matches!(suf, "ánk" | "ájuk" | "ám" | "ád" | "á") {
                    word = suffix_replace(&word, suf, "a");
                    r1 = suffix_replace(&r1, suf, "a");
                } else if matches!(suf, "énk" | "éjük" | "ém" | "éd" | "é") {
                    word = suffix_replace(&word, suf, "e");
                    r1 = suffix_replace(&r1, suf, "e");
                } else {
                    let n = char_len(suf);
                    word = drop_suffix(&word, n);
                    r1 = drop_suffix(&r1, n);
                }
            }
            break;
        }
    }

    // STEP 8
    for &suf in STEP8 {
        if word.ends_with(suf) {
            if r1.ends_with(suf) {
                if matches!(suf, "áim" | "áid" | "ái" | "áink" | "áitok" | "áik") {
                    word = suffix_replace(&word, suf, "a");
                    r1 = suffix_replace(&r1, suf, "a");
                } else if matches!(suf, "éim" | "éid" | "éi" | "éink" | "éitek" | "éik") {
                    word = suffix_replace(&word, suf, "e");
                    r1 = suffix_replace(&r1, suf, "e");
                } else {
                    let n = char_len(suf);
                    word = drop_suffix(&word, n);
                    r1 = drop_suffix(&r1, n);
                }
            }
            break;
        }
    }

    // STEP 9
    for &suf in STEP9 {
        if word.ends_with(suf) {
            if r1.ends_with(suf) {
                if suf == "ák" {
                    word = suffix_replace(&word, suf, "a");
                } else if suf == "ék" {
                    word = suffix_replace(&word, suf, "e");
                } else {
                    word = drop_suffix(&word, char_len(suf));
                }
            }
            break;
        }
    }

    word
}

fn cyrillic_to_roman(word: &str) -> String {
    let mut out = String::with_capacity(word.len());
    for ch in word.chars() {
        match ch {
            'А' | 'а' => out.push('a'),
            'Б' | 'б' => out.push('b'),
            'В' | 'в' => out.push('v'),
            'Г' | 'г' => out.push('g'),
            'Д' | 'д' => out.push('d'),
            'Е' | 'е' | 'Ё' | 'ё' => out.push('e'),
            'Ж' | 'ж' => out.push_str("zh"),
            'З' | 'з' => out.push('z'),
            'И' | 'и' => out.push('i'),
            'Й' | 'й' => out.push_str("i`"),
            'К' | 'к' => out.push('k'),
            'Л' | 'л' => out.push('l'),
            'М' | 'м' => out.push('m'),
            'Н' | 'н' => out.push('n'),
            'О' | 'о' => out.push('o'),
            'П' | 'п' => out.push('p'),
            'Р' | 'р' => out.push('r'),
            'С' | 'с' => out.push('s'),
            'Т' | 'т' => out.push('t'),
            'У' | 'у' => out.push('u'),
            'Ф' | 'ф' => out.push('f'),
            'Х' | 'х' => out.push_str("kh"),
            'Ц' | 'ц' => out.push_str("t^s"),
            'Ч' | 'ч' => out.push_str("ch"),
            'Ш' | 'ш' => out.push_str("sh"),
            'Щ' | 'щ' => out.push_str("shch"),
            'Ъ' | 'ъ' => out.push_str("''"),
            'Ы' | 'ы' => out.push('y'),
            'Ь' | 'ь' => out.push('\''),
            'Э' | 'э' => out.push_str("e`"),
            'Ю' | 'ю' => out.push_str("i^u"),
            'Я' | 'я' => out.push_str("i^a"),
            other => out.push(other),
        }
    }
    out
}

fn roman_to_cyrillic(word: &str) -> String {
    word.replace("i^u", "\u{044e}")
        .replace("i^a", "\u{044f}")
        .replace("shch", "\u{0449}")
        .replace("kh", "\u{0445}")
        .replace("t^s", "\u{0446}")
        .replace("ch", "\u{0447}")
        .replace("e`", "\u{044d}")
        .replace("i`", "\u{0439}")
        .replace("sh", "\u{0448}")
        .replace('k', "\u{043a}")
        .replace('e', "\u{0435}")
        .replace("zh", "\u{0436}")
        .replace('a', "\u{0430}")
        .replace('b', "\u{0431}")
        .replace('v', "\u{0432}")
        .replace('g', "\u{0433}")
        .replace('d', "\u{0434}")
        .replace('z', "\u{0437}")
        .replace('i', "\u{0438}")
        .replace('l', "\u{043b}")
        .replace('m', "\u{043c}")
        .replace('n', "\u{043d}")
        .replace('o', "\u{043e}")
        .replace('p', "\u{043f}")
        .replace('r', "\u{0440}")
        .replace('s', "\u{0441}")
        .replace('t', "\u{0442}")
        .replace('u', "\u{0443}")
        .replace('f', "\u{0444}")
        .replace("''", "\u{044a}")
        .replace('y', "\u{044b}")
        .replace('\'', "\u{044c}")
}

fn regions_russian(word: &str) -> (String, String) {
    const VOWELS: &str = "AUEaeiouy";
    let compact = word
        .replace("i^a", "A")
        .replace("i^u", "U")
        .replace("e`", "E");
    let chars: Vec<char> = compact.chars().collect();
    let mut r1: &[char] = &[];
    for i in 1..chars.len() {
        if !is_vowel(chars[i], VOWELS) && is_vowel(chars[i - 1], VOWELS) {
            r1 = &chars[i + 1..];
            break;
        }
    }
    let mut r2: &[char] = &[];
    for i in 1..r1.len() {
        if !is_vowel(r1[i], VOWELS) && is_vowel(r1[i - 1], VOWELS) {
            r2 = &r1[i + 1..];
            break;
        }
    }
    let mut rv: &[char] = &[];
    for i in 0..chars.len() {
        if is_vowel(chars[i], VOWELS) {
            rv = &chars[i + 1..];
            break;
        }
    }
    let expand = |s: &[char]| -> String {
        s.iter()
            .collect::<String>()
            .replace('A', "i^a")
            .replace('U', "i^u")
            .replace('E', "e`")
    };
    (expand(rv), expand(r2))
}

fn preceded_by_a_or_ya(rv: &str, suf_len: usize) -> bool {
    slice_from_end(rv, suf_len + 3, suf_len) == "i^a"
        || slice_from_end(rv, suf_len + 1, suf_len) == "a"
}

pub(crate) fn stem_russian(input: &str, stopwords: &BTreeSet<String>) -> String {
    const GERUND: &[&str] = &[
        "ivshis'", "yvshis'", "vshis'", "ivshi", "yvshi", "vshi", "iv", "yv", "v",
    ];
    const REFLEXIVE: &[&str] = &["si^a", "s'"];
    const ADJ_BASE: &[&str] = &[
        "i^ui^u", "i^ai^a", "imi", "ymi", "ego", "ogo", "emu", "omu", "ikh", "ykh", "ui^u", "ai^a",
        "oi^u", "ei^u", "ee", "ie", "ye", "oe", "ei`", "ii`", "yi`", "oi`", "em", "im", "ym", "om",
    ];
    const PART_GROUP1: &[&str] = &["i^ushch", "shch", "vsh", "em", "nn"];
    const PART_GROUP2: &[&str] = &["ui^ushch", "ivsh", "yvsh"];
    const VERB: &[&str] = &[
        "esh'", "ei`te", "ui`te", "ui^ut", "ish'", "ete", "i`te", "i^ut", "nno", "ila", "yla",
        "ena", "ite", "ili", "yli", "ilo", "ylo", "eno", "i^at", "uet", "eny", "it'", "yt'",
        "ui^u", "la", "na", "li", "em", "lo", "no", "et", "ny", "t'", "ei`", "ui`", "il", "yl",
        "im", "ym", "en", "it", "yt", "i^u", "i`", "l", "n",
    ];
    const VERB_GROUP1: &[&str] = &[
        "la", "na", "ete", "i`te", "li", "i`", "l", "em", "n", "lo", "no", "et", "i^ut", "ny",
        "t'", "esh'", "nno",
    ];
    const NOUN: &[&str] = &[
        "ii^ami", "ii^akh", "i^ami", "ii^am", "i^akh", "ami", "iei`", "i^am", "iem", "akh", "ii^u",
        "'i^u", "ii^a", "'i^a", "ev", "ov", "ie", "'e", "ei", "ii", "ei`", "oi`", "ii`", "em",
        "am", "om", "i^u", "i^a", "a", "e", "i", "i`", "o", "u", "y", "'",
    ];

    if stopwords.contains(input) {
        return input.to_owned();
    }
    if !input.chars().any(|c| u32::from(c) > 255) {
        return input.to_owned();
    }

    let mut word = cyrillic_to_roman(input);
    let (mut rv, mut r2) = regions_russian(&word);
    let mut step1_success = false;

    for &suf in GERUND {
        if rv.ends_with(suf) {
            let n = suf.len();
            if matches!(suf, "v" | "vshi" | "vshis'") {
                if preceded_by_a_or_ya(&rv, n) {
                    word = drop_suffix(&word, n);
                    r2 = drop_suffix(&r2, n);
                    rv = drop_suffix(&rv, n);
                    step1_success = true;
                    break;
                }
            } else {
                word = drop_suffix(&word, n);
                r2 = drop_suffix(&r2, n);
                rv = drop_suffix(&rv, n);
                step1_success = true;
                break;
            }
        }
    }

    if !step1_success {
        for &suf in REFLEXIVE {
            if rv.ends_with(suf) {
                let n = suf.len();
                word = drop_suffix(&word, n);
                r2 = drop_suffix(&r2, n);
                rv = drop_suffix(&rv, n);
                break;
            }
        }

        // Adjectival = adjective ending optionally preceded by participle ending.
        // Match longest composite (participle + adjective) first, matching upstream tuple order.
        let mut adjectival_removed = false;
        let mut best_adj: Option<(usize, bool)> = None;
        for &adj in ADJ_BASE {
            if rv.ends_with(adj) {
                let adj_len = adj.len();
                let before_adj = &rv[..rv.len() - adj_len];
                let mut found_part = false;
                for &part in PART_GROUP2 {
                    if before_adj.ends_with(part) {
                        let total = part.len() + adj_len;
                        if best_adj.is_none_or(|(b, _)| total > b) {
                            best_adj = Some((total, false));
                        }
                        found_part = true;
                    }
                }
                for &part in PART_GROUP1 {
                    if before_adj.ends_with(part) {
                        let total = part.len() + adj_len;
                        if preceded_by_a_or_ya(&rv, total)
                            && best_adj.is_none_or(|(b, _)| total > b)
                        {
                            best_adj = Some((total, true));
                        }
                        found_part = true;
                    }
                }
                if !found_part && best_adj.is_none_or(|(b, _)| adj_len > b) {
                    best_adj = Some((adj_len, false));
                } else if best_adj.is_none_or(|(b, _)| adj_len > b) {
                    // Bare adjective still applies if Group 1 participle's a/ya condition failed.
                    best_adj = Some((adj_len, false));
                }
            }
        }
        if let Some((n, _)) = best_adj {
            word = drop_suffix(&word, n);
            r2 = drop_suffix(&r2, n);
            rv = drop_suffix(&rv, n);
            adjectival_removed = true;
        }

        let mut verb_removed = false;
        if !adjectival_removed {
            for &suf in VERB {
                if rv.ends_with(suf) {
                    let n = suf.len();
                    if VERB_GROUP1.contains(&suf) {
                        if preceded_by_a_or_ya(&rv, n) {
                            word = drop_suffix(&word, n);
                            r2 = drop_suffix(&r2, n);
                            rv = drop_suffix(&rv, n);
                            verb_removed = true;
                            break;
                        }
                    } else {
                        word = drop_suffix(&word, n);
                        r2 = drop_suffix(&r2, n);
                        rv = drop_suffix(&rv, n);
                        verb_removed = true;
                        break;
                    }
                }
            }
        }

        if !adjectival_removed && !verb_removed {
            for &suf in NOUN {
                if rv.ends_with(suf) {
                    let n = suf.len();
                    word = drop_suffix(&word, n);
                    r2 = drop_suffix(&r2, n);
                    rv = drop_suffix(&rv, n);
                    break;
                }
            }
        }
    }

    if rv.ends_with('i') {
        word = drop_suffix(&word, 1);
        r2 = drop_suffix(&r2, 1);
    }

    for suf in ["ost'", "ost"] {
        if r2.ends_with(suf) {
            word = drop_suffix(&word, suf.len());
            break;
        }
    }

    let mut undouble_success = false;
    let mut superlative_removed = false;
    if word.ends_with("nn") {
        word = drop_suffix(&word, 1);
        undouble_success = true;
    }
    if !undouble_success {
        for suf in ["ei`she", "ei`sh"] {
            if word.ends_with(suf) {
                word = drop_suffix(&word, suf.len());
                superlative_removed = true;
                break;
            }
        }
        if word.ends_with("nn") {
            word = drop_suffix(&word, 1);
        }
    }
    if !undouble_success && !superlative_removed && word.ends_with('\'') {
        word = drop_suffix(&word, 1);
    }

    roman_to_cyrillic(&word)
}
