//! Romance Snowball stemmers: French, Italian, Portuguese, Romanian, and Spanish.

use std::collections::BTreeSet;

use super::{
    char_len, drop_suffix, ends_with_any, is_vowel, nth_from_end, r1r2_standard, rv_standard,
    slice_from_end, suffix_replace, tail_chars,
};

fn rv_french(word: &str, vowels: &str) -> String {
    let chars: Vec<char> = word.chars().collect();
    if chars.len() < 2 {
        return String::new();
    }
    if word.starts_with("par")
        || word.starts_with("col")
        || word.starts_with("tap")
        || (is_vowel(chars[0], vowels) && is_vowel(chars[1], vowels))
    {
        return chars.iter().skip(3).collect();
    }
    for i in 1..chars.len() {
        if is_vowel(chars[i], vowels) {
            return chars[i + 1..].iter().collect();
        }
    }
    String::new()
}

pub(crate) fn stem_french(input: &str, stopwords: &BTreeSet<String>) -> String {
    const VOWELS: &str = "aeiouyâàëéêèïîôûù";
    const STEP1: &[&str] = &[
        "issements",
        "issement",
        "atrices",
        "atrice",
        "ateurs",
        "ations",
        "logies",
        "usions",
        "utions",
        "ements",
        "amment",
        "emment",
        "ances",
        "iqUes",
        "ismes",
        "ables",
        "istes",
        "ateur",
        "ation",
        "logie",
        "usion",
        "ution",
        "ences",
        "ement",
        "euses",
        "ments",
        "ance",
        "iqUe",
        "isme",
        "able",
        "iste",
        "ence",
        "ités",
        "ives",
        "eaux",
        "euse",
        "ment",
        "eux",
        "ité",
        "ive",
        "ifs",
        "aux",
        "if",
    ];
    const STEP2A: &[&str] = &[
        "issaIent", "issantes", "iraIent", "issante", "issants", "issions", "irions", "issais",
        "issait", "issant", "issent", "issiez", "issons", "irais", "irait", "irent", "iriez",
        "irons", "iront", "isses", "issez", "îmes", "îtes", "irai", "iras", "irez", "isse", "ies",
        "ira", "ît", "ie", "ir", "is", "it", "i",
    ];
    const STEP2B: &[&str] = &[
        "eraIent", "assions", "erions", "assent", "assiez", "èrent", "erais", "erait", "eriez",
        "erons", "eront", "aIent", "antes", "asses", "ions", "erai", "eras", "erez", "âmes",
        "âtes", "ante", "ants", "asse", "ées", "era", "iez", "ais", "ait", "ant", "ée", "és", "er",
        "ez", "ât", "ai", "as", "é", "a",
    ];
    const STEP4: &[&str] = &["ière", "Ière", "ion", "ier", "Ier", "e", "ë"];

    let word_lc = input.to_lowercase();
    if stopwords.contains(&word_lc) {
        return word_lc;
    }

    let mut chars: Vec<char> = word_lc.chars().collect();
    for i in 1..chars.len() {
        if chars[i - 1] == 'q' && chars[i] == 'u' {
            chars[i] = 'U';
        }
    }
    for i in 1..chars.len().saturating_sub(1) {
        if is_vowel(chars[i - 1], VOWELS) && is_vowel(chars[i + 1], VOWELS) {
            if chars[i] == 'u' {
                chars[i] = 'U';
            } else if chars[i] == 'i' {
                chars[i] = 'I';
            }
        }
        if (is_vowel(chars[i - 1], VOWELS) || is_vowel(chars[i + 1], VOWELS)) && chars[i] == 'y' {
            chars[i] = 'Y';
        }
    }

    let mut word: String = chars.into_iter().collect();
    let (r1, r2) = r1r2_standard(&word, VOWELS);
    let mut rv = rv_french(&word, VOWELS);

    let mut step1_success = false;
    let mut rv_ending_found = false;
    let mut step2a_success = false;
    let mut step2b_success = false;

    for &suf in STEP1 {
        if word.ends_with(suf) {
            let n = char_len(suf);
            if suf == "eaux" {
                word = drop_suffix(&word, 1);
                step1_success = true;
            } else if matches!(suf, "euse" | "euses") {
                if r2.contains(suf) {
                    word = drop_suffix(&word, n);
                    step1_success = true;
                } else if r1.contains(suf) {
                    word = suffix_replace(&word, suf, "eux");
                    step1_success = true;
                }
            } else if matches!(suf, "ement" | "ements") && rv.contains(suf) {
                word = drop_suffix(&word, n);
                step1_success = true;
                if tail_chars(&word, 2) == "iv" && r2.contains("iv") {
                    word = drop_suffix(&word, 2);
                    if tail_chars(&word, 2) == "at" && r2.contains("at") {
                        word = drop_suffix(&word, 2);
                    }
                } else if tail_chars(&word, 3) == "eus" {
                    if r2.contains("eus") {
                        word = drop_suffix(&word, 3);
                    } else if r1.contains("eus") {
                        word = format!("{}x", drop_suffix(&word, 1));
                    }
                } else if matches!(tail_chars(&word, 3).as_str(), "abl" | "iqU")
                    && (r2.contains("abl") || r2.contains("iqU"))
                {
                    word = drop_suffix(&word, 3);
                } else if matches!(tail_chars(&word, 3).as_str(), "ièr" | "Ièr")
                    && (rv.contains("ièr") || rv.contains("Ièr"))
                {
                    word = format!("{}i", drop_suffix(&word, 3));
                }
            } else if suf == "amment" && rv.contains(suf) {
                word = suffix_replace(&word, "amment", "ant");
                rv = suffix_replace(&rv, "amment", "ant");
                rv_ending_found = true;
            } else if suf == "emment" && rv.contains(suf) {
                word = suffix_replace(&word, "emment", "ent");
                rv = suffix_replace(&rv, "emment", "ent");
                rv_ending_found = true;
            } else if matches!(suf, "ment" | "ments")
                && rv.contains(suf)
                && !rv.starts_with(suf)
                && rv
                    .rfind(suf)
                    .and_then(|pos| rv[..pos].chars().next_back())
                    .is_some_and(|c| is_vowel(c, VOWELS))
            {
                word = drop_suffix(&word, n);
                rv = drop_suffix(&rv, n);
                rv_ending_found = true;
            } else if suf == "aux" && r1.contains(suf) {
                word = format!("{}l", drop_suffix(&word, 2));
                step1_success = true;
            } else if (matches!(suf, "issement" | "issements")
                && r1.contains(suf)
                && nth_from_end(&word, n + 1).is_some_and(|c| !is_vowel(c, VOWELS)))
                || (matches!(
                    suf,
                    "ance"
                        | "iqUe"
                        | "isme"
                        | "able"
                        | "iste"
                        | "eux"
                        | "ances"
                        | "iqUes"
                        | "ismes"
                        | "ables"
                        | "istes"
                ) && r2.contains(suf))
            {
                word = drop_suffix(&word, n);
                step1_success = true;
            } else if matches!(
                suf,
                "atrice" | "ateur" | "ation" | "atrices" | "ateurs" | "ations"
            ) && r2.contains(suf)
            {
                word = drop_suffix(&word, n);
                step1_success = true;
                if tail_chars(&word, 2) == "ic" {
                    if r2.contains("ic") {
                        word = drop_suffix(&word, 2);
                    } else {
                        word = format!("{}iqU", drop_suffix(&word, 2));
                    }
                }
            } else if matches!(suf, "logie" | "logies") && r2.contains(suf) {
                word = suffix_replace(&word, suf, "log");
                step1_success = true;
            } else if matches!(suf, "usion" | "ution" | "usions" | "utions") && r2.contains(suf) {
                word = suffix_replace(&word, suf, "u");
                step1_success = true;
            } else if matches!(suf, "ence" | "ences") && r2.contains(suf) {
                word = suffix_replace(&word, suf, "ent");
                step1_success = true;
            } else if matches!(suf, "ité" | "ités") && r2.contains(suf) {
                word = drop_suffix(&word, n);
                step1_success = true;
                if tail_chars(&word, 4) == "abil" {
                    if r2.contains("abil") {
                        word = drop_suffix(&word, 4);
                    } else {
                        word = format!("{}l", drop_suffix(&word, 2));
                    }
                } else if tail_chars(&word, 2) == "ic" {
                    if r2.contains("ic") {
                        word = drop_suffix(&word, 2);
                    } else {
                        word = format!("{}iqU", drop_suffix(&word, 2));
                    }
                } else if tail_chars(&word, 2) == "iv" && r2.contains("iv") {
                    word = drop_suffix(&word, 2);
                }
            } else if matches!(suf, "if" | "ive" | "ifs" | "ives") && r2.contains(suf) {
                word = drop_suffix(&word, n);
                step1_success = true;
                if tail_chars(&word, 2) == "at" && r2.contains("at") {
                    word = drop_suffix(&word, 2);
                    if tail_chars(&word, 2) == "ic" {
                        if r2.contains("ic") {
                            word = drop_suffix(&word, 2);
                        } else {
                            word = format!("{}iqU", drop_suffix(&word, 2));
                        }
                    }
                }
            }
            break;
        }
    }

    if !step1_success || rv_ending_found {
        for &suf in STEP2A {
            if word.ends_with(suf) {
                let n = char_len(suf);
                if rv.contains(suf)
                    && char_len(&rv) > n
                    && rv
                        .rfind(suf)
                        .and_then(|pos| rv[..pos].chars().next_back())
                        .is_some_and(|c| !is_vowel(c, VOWELS))
                {
                    word = drop_suffix(&word, n);
                    step2a_success = true;
                }
                break;
            }
        }

        if !step2a_success {
            for &suf in STEP2B {
                if rv.ends_with(suf) {
                    let n = char_len(suf);
                    if suf == "ions" && r2.contains("ions") {
                        word = drop_suffix(&word, 4);
                        step2b_success = true;
                    } else if matches!(
                        suf,
                        "eraIent"
                            | "erions"
                            | "èrent"
                            | "erais"
                            | "erait"
                            | "eriez"
                            | "erons"
                            | "eront"
                            | "erai"
                            | "eras"
                            | "erez"
                            | "ées"
                            | "era"
                            | "iez"
                            | "ée"
                            | "és"
                            | "er"
                            | "ez"
                            | "é"
                    ) {
                        word = drop_suffix(&word, n);
                        step2b_success = true;
                    } else if matches!(
                        suf,
                        "assions"
                            | "assent"
                            | "assiez"
                            | "aIent"
                            | "antes"
                            | "asses"
                            | "âmes"
                            | "âtes"
                            | "ante"
                            | "ants"
                            | "asse"
                            | "ais"
                            | "ait"
                            | "ant"
                            | "ât"
                            | "ai"
                            | "as"
                            | "a"
                    ) {
                        word = drop_suffix(&word, n);
                        rv = drop_suffix(&rv, n);
                        step2b_success = true;
                        if rv.ends_with('e') {
                            word = drop_suffix(&word, 1);
                        }
                    }
                    break;
                }
            }
        }
    }

    if step1_success || step2a_success || step2b_success {
        if word.ends_with('Y') {
            word = format!("{}i", drop_suffix(&word, 1));
        } else if word.ends_with('ç') {
            word = format!("{}c", drop_suffix(&word, 1));
        }
    } else {
        if char_len(&word) >= 2
            && word.ends_with('s')
            && nth_from_end(&word, 2).is_some_and(|c| !"aiouès".contains(c))
        {
            word = drop_suffix(&word, 1);
        }
        for &suf in STEP4 {
            if word.ends_with(suf) {
                if rv.contains(suf) {
                    if suf == "ion"
                        && r2.contains("ion")
                        && nth_from_end(&rv, 4).is_some_and(|c| matches!(c, 's' | 't'))
                    {
                        word = drop_suffix(&word, 3);
                    } else if matches!(suf, "ier" | "ière" | "Ier" | "Ière") {
                        word = suffix_replace(&word, suf, "i");
                    } else if suf == "e" || (suf == "ë" && slice_from_end(&word, 3, 1) == "gu") {
                        word = drop_suffix(&word, 1);
                    }
                }
                break;
            }
        }
    }

    if ends_with_any(&word, &["enn", "onn", "ett", "ell", "eill"]) {
        word = drop_suffix(&word, 1);
    }

    let mut wchars: Vec<char> = word.chars().collect();
    let wlen = wchars.len();
    for i in 1..wlen {
        let idx = wlen - i;
        if is_vowel(wchars[idx], VOWELS) {
            if i != 1 && matches!(wchars[idx], 'é' | 'è') {
                wchars[idx] = 'e';
            }
            break;
        }
    }
    let out: String = wchars.into_iter().collect();
    out.replace('I', "i").replace('U', "u").replace('Y', "y")
}

pub(crate) fn stem_italian(input: &str, stopwords: &BTreeSet<String>) -> String {
    const VOWELS: &str = "aeiouàèìòù";
    const STEP0: &[&str] = &[
        "gliela", "gliele", "glieli", "glielo", "gliene", "sene", "mela", "mele", "meli", "melo",
        "mene", "tela", "tele", "teli", "telo", "tene", "cela", "cele", "celi", "celo", "cene",
        "vela", "vele", "veli", "velo", "vene", "gli", "ci", "la", "le", "li", "lo", "mi", "ne",
        "si", "ti", "vi",
    ];
    const STEP1: &[&str] = &[
        "atrice", "atrici", "azione", "azioni", "uzione", "uzioni", "usione", "usioni", "amento",
        "amenti", "imento", "imenti", "amente", "abile", "abili", "ibile", "ibili", "mente",
        "atore", "atori", "logia", "logie", "anza", "anze", "iche", "ichi", "ismo", "ismi", "ista",
        "iste", "isti", "istà", "istè", "istì", "ante", "anti", "enza", "enze", "ico", "ici",
        "ica", "ice", "oso", "osi", "osa", "ose", "ità", "ivo", "ivi", "iva", "ive",
    ];
    const STEP2: &[&str] = &[
        "erebbero", "irebbero", "assero", "assimo", "eranno", "erebbe", "eremmo", "ereste",
        "eresti", "essero", "iranno", "irebbe", "iremmo", "ireste", "iresti", "iscano", "iscono",
        "issero", "arono", "avamo", "avano", "avate", "eremo", "erete", "erono", "evamo", "evano",
        "evate", "iremo", "irete", "irono", "ivamo", "ivano", "ivate", "ammo", "ando", "asse",
        "assi", "emmo", "enda", "ende", "endi", "endo", "erai", "erei", "Yamo", "iamo", "immo",
        "irai", "irei", "isca", "isce", "isci", "isco", "ano", "are", "ata", "ate", "ati", "ato",
        "ava", "avi", "avo", "erà", "ere", "erò", "ete", "eva", "evi", "evo", "irà", "ire", "irò",
        "ita", "ite", "iti", "ito", "iva", "ivi", "ivo", "ono", "uta", "ute", "uti", "uto", "ar",
        "ir",
    ];

    let word_lc = input.to_lowercase();
    if stopwords.contains(&word_lc) {
        return word_lc;
    }

    let mut chars: Vec<char> = word_lc
        .chars()
        .map(|c| match c {
            'á' => 'à',
            'é' => 'è',
            'í' => 'ì',
            'ó' => 'ò',
            'ú' => 'ù',
            other => other,
        })
        .collect();

    for i in 1..chars.len() {
        if chars[i - 1] == 'q' && chars[i] == 'u' {
            chars[i] = 'U';
        }
    }
    for i in 1..chars.len().saturating_sub(1) {
        if is_vowel(chars[i - 1], VOWELS) && is_vowel(chars[i + 1], VOWELS) {
            if chars[i] == 'u' {
                chars[i] = 'U';
            } else if chars[i] == 'i' {
                chars[i] = 'I';
            }
        }
    }

    let mut word: String = chars.into_iter().collect();
    let (mut r1, mut r2) = r1r2_standard(&word, VOWELS);
    let mut rv = rv_standard(&word, VOWELS);
    let mut step1_success = false;

    for &suf in STEP0 {
        if rv.ends_with(suf) {
            let n = char_len(suf);
            if matches!(slice_from_end(&rv, n + 4, n).as_str(), "ando" | "endo") {
                word = drop_suffix(&word, n);
                r1 = drop_suffix(&r1, n);
                r2 = drop_suffix(&r2, n);
                rv = drop_suffix(&rv, n);
            } else if matches!(slice_from_end(&rv, n + 2, n).as_str(), "ar" | "er" | "ir") {
                word = suffix_replace(&word, suf, "e");
                r1 = suffix_replace(&r1, suf, "e");
                r2 = suffix_replace(&r2, suf, "e");
                rv = suffix_replace(&rv, suf, "e");
            }
            break;
        }
    }

    for &suf in STEP1 {
        if word.ends_with(suf) {
            let n = char_len(suf);
            if suf == "amente" && r1.ends_with(suf) {
                step1_success = true;
                word = drop_suffix(&word, 6);
                r2 = drop_suffix(&r2, 6);
                rv = drop_suffix(&rv, 6);
                if r2.ends_with("iv") {
                    word = drop_suffix(&word, 2);
                    r2 = drop_suffix(&r2, 2);
                    rv = drop_suffix(&rv, 2);
                    if r2.ends_with("at") {
                        word = drop_suffix(&word, 2);
                        rv = drop_suffix(&rv, 2);
                    }
                } else if ends_with_any(&r2, &["os", "ic"]) {
                    word = drop_suffix(&word, 2);
                    rv = drop_suffix(&rv, 2);
                } else if r2.ends_with("abil") {
                    word = drop_suffix(&word, 4);
                    rv = drop_suffix(&rv, 4);
                }
            } else if matches!(suf, "amento" | "amenti" | "imento" | "imenti") && rv.ends_with(suf)
            {
                step1_success = true;
                word = drop_suffix(&word, 6);
                rv = drop_suffix(&rv, 6);
            } else if r2.ends_with(suf) {
                step1_success = true;
                match suf {
                    "azione" | "azioni" | "atore" | "atori" => {
                        word = drop_suffix(&word, n);
                        r2 = drop_suffix(&r2, n);
                        rv = drop_suffix(&rv, n);
                        if r2.ends_with("ic") {
                            word = drop_suffix(&word, 2);
                            rv = drop_suffix(&rv, 2);
                        }
                    }
                    "logia" | "logie" => {
                        word = drop_suffix(&word, 2);
                        rv = drop_suffix(&word, 2);
                    }
                    "uzione" | "uzioni" | "usione" | "usioni" => {
                        word = drop_suffix(&word, 5);
                        rv = drop_suffix(&rv, 5);
                    }
                    "enza" | "enze" => {
                        word = suffix_replace(&word, suf, "te");
                        rv = suffix_replace(&rv, suf, "te");
                    }
                    "ità" => {
                        word = drop_suffix(&word, 3);
                        r2 = drop_suffix(&r2, 3);
                        rv = drop_suffix(&rv, 3);
                        if ends_with_any(&r2, &["ic", "iv"]) {
                            word = drop_suffix(&word, 2);
                            rv = drop_suffix(&rv, 2);
                        } else if r2.ends_with("abil") {
                            word = drop_suffix(&word, 4);
                            rv = drop_suffix(&rv, 4);
                        }
                    }
                    "ivo" | "ivi" | "iva" | "ive" => {
                        word = drop_suffix(&word, 3);
                        r2 = drop_suffix(&r2, 3);
                        rv = drop_suffix(&rv, 3);
                        if r2.ends_with("at") {
                            word = drop_suffix(&word, 2);
                            r2 = drop_suffix(&r2, 2);
                            rv = drop_suffix(&rv, 2);
                            if r2.ends_with("ic") {
                                word = drop_suffix(&word, 2);
                                rv = drop_suffix(&rv, 2);
                            }
                        }
                    }
                    _ => {
                        word = drop_suffix(&word, n);
                        rv = drop_suffix(&rv, n);
                    }
                }
            }
            break;
        }
    }

    if !step1_success {
        for &suf in STEP2 {
            if rv.ends_with(suf) {
                let n = char_len(suf);
                word = drop_suffix(&word, n);
                rv = drop_suffix(&rv, n);
                break;
            }
        }
    }

    if ends_with_any(&rv, &["a", "e", "i", "o", "à", "è", "ì", "ò"]) {
        word = drop_suffix(&word, 1);
        rv = drop_suffix(&rv, 1);
        if rv.ends_with('i') {
            word = drop_suffix(&word, 1);
            rv = drop_suffix(&rv, 1);
        }
    }

    if ends_with_any(&rv, &["ch", "gh"]) {
        word = drop_suffix(&word, 1);
    }

    word.replace('I', "i").replace('U', "u")
}

pub(crate) fn stem_portuguese(input: &str, stopwords: &BTreeSet<String>) -> String {
    const VOWELS: &str = "aeiouáéíóúâêô";
    const STEP1: &[&str] = &[
        "amentos", "imentos", "uço~es", "amento", "imento", "adoras", "adores", "aço~es", "logias",
        "ências", "amente", "idades", "anças", "ismos", "istas", "adora", "aça~o", "antes",
        "ância", "logia", "uça~o", "ência", "mente", "idade", "ança", "ezas", "icos", "icas",
        "ismo", "ável", "ível", "ista", "osos", "osas", "ador", "ante", "ivas", "ivos", "iras",
        "eza", "ico", "ica", "oso", "osa", "iva", "ivo", "ira",
    ];
    const STEP2: &[&str] = &[
        "aríamos", "eríamos", "iríamos", "ássemos", "êssemos", "íssemos", "aríeis", "eríeis",
        "iríeis", "ásseis", "ésseis", "ísseis", "áramos", "éramos", "íramos", "ávamos", "aremos",
        "eremos", "iremos", "ariam", "eriam", "iriam", "assem", "essem", "issem", "ara~o", "era~o",
        "ira~o", "arias", "erias", "irias", "ardes", "erdes", "irdes", "asses", "esses", "isses",
        "astes", "estes", "istes", "áreis", "areis", "éreis", "ereis", "íreis", "ireis", "áveis",
        "íamos", "armos", "ermos", "irmos", "aria", "eria", "iria", "asse", "esse", "isse", "aste",
        "este", "iste", "arei", "erei", "irei", "aram", "eram", "iram", "avam", "arem", "erem",
        "irem", "ando", "endo", "indo", "adas", "idas", "arás", "aras", "erás", "eras", "irás",
        "avas", "ares", "eres", "ires", "íeis", "ados", "idos", "ámos", "amos", "emos", "imos",
        "iras", "ada", "ida", "ará", "ara", "erá", "era", "irá", "ava", "iam", "ado", "ido", "ias",
        "ais", "eis", "ira", "ia", "ei", "am", "em", "ar", "er", "ir", "as", "es", "is", "eu",
        "iu", "ou",
    ];
    const STEP4: &[&str] = &["os", "a", "i", "o", "á", "í", "ó"];

    let word_lc = input.to_lowercase();
    if stopwords.contains(&word_lc) {
        return word_lc;
    }

    let mut word = word_lc
        .replace('ã', "a~")
        .replace('õ', "o~")
        .replace("qü", "qu")
        .replace("gü", "gu");
    let (r1, mut r2) = r1r2_standard(&word, VOWELS);
    let mut rv = rv_standard(&word, VOWELS);
    let mut step1_success = false;
    let mut step2_success = false;

    for &suf in STEP1 {
        if word.ends_with(suf) {
            let n = char_len(suf);
            if suf == "amente" && r1.ends_with(suf) {
                step1_success = true;
                word = drop_suffix(&word, 6);
                r2 = drop_suffix(&r2, 6);
                rv = drop_suffix(&rv, 6);
                if r2.ends_with("iv") {
                    word = drop_suffix(&word, 2);
                    r2 = drop_suffix(&r2, 2);
                    rv = drop_suffix(&rv, 2);
                    if r2.ends_with("at") {
                        word = drop_suffix(&word, 2);
                        rv = drop_suffix(&rv, 2);
                    }
                } else if ends_with_any(&r2, &["os", "ic", "ad"]) {
                    word = drop_suffix(&word, 2);
                    rv = drop_suffix(&rv, 2);
                }
            } else if matches!(suf, "ira" | "iras")
                && rv.ends_with(suf)
                && slice_from_end(&word, n + 1, n) == "e"
            {
                step1_success = true;
                word = suffix_replace(&word, suf, "ir");
                rv = suffix_replace(&rv, suf, "ir");
            } else if r2.ends_with(suf) {
                step1_success = true;
                match suf {
                    "logia" | "logias" => {
                        word = suffix_replace(&word, suf, "log");
                        rv = suffix_replace(&rv, suf, "log");
                    }
                    "uça~o" | "uço~es" => {
                        word = suffix_replace(&word, suf, "u");
                        rv = suffix_replace(&rv, suf, "u");
                    }
                    "ência" | "ências" => {
                        word = suffix_replace(&word, suf, "ente");
                        rv = suffix_replace(&rv, suf, "ente");
                    }
                    "mente" => {
                        word = drop_suffix(&word, 5);
                        r2 = drop_suffix(&r2, 5);
                        rv = drop_suffix(&rv, 5);
                        if ends_with_any(&r2, &["ante", "avel", "ivel"]) {
                            word = drop_suffix(&word, 4);
                            rv = drop_suffix(&rv, 4);
                        }
                    }
                    "idade" | "idades" => {
                        word = drop_suffix(&word, n);
                        r2 = drop_suffix(&r2, n);
                        rv = drop_suffix(&rv, n);
                        if ends_with_any(&r2, &["ic", "iv"]) {
                            word = drop_suffix(&word, 2);
                            rv = drop_suffix(&rv, 2);
                        } else if r2.ends_with("abil") {
                            word = drop_suffix(&word, 4);
                            rv = drop_suffix(&rv, 4);
                        }
                    }
                    "iva" | "ivo" | "ivas" | "ivos" => {
                        word = drop_suffix(&word, n);
                        r2 = drop_suffix(&r2, n);
                        rv = drop_suffix(&rv, n);
                        if r2.ends_with("at") {
                            word = drop_suffix(&word, 2);
                            rv = drop_suffix(&rv, 2);
                        }
                    }
                    _ => {
                        word = drop_suffix(&word, n);
                        rv = drop_suffix(&rv, n);
                    }
                }
            }
            break;
        }
    }

    if !step1_success {
        for &suf in STEP2 {
            if rv.ends_with(suf) {
                let n = char_len(suf);
                step2_success = true;
                word = drop_suffix(&word, n);
                rv = drop_suffix(&rv, n);
                break;
            }
        }
    }

    if (step1_success || step2_success) && rv.ends_with('i') && nth_from_end(&word, 2) == Some('c')
    {
        word = drop_suffix(&word, 1);
        rv = drop_suffix(&rv, 1);
    }

    if !step1_success && !step2_success {
        for &suf in STEP4 {
            if rv.ends_with(suf) {
                let n = char_len(suf);
                word = drop_suffix(&word, n);
                rv = drop_suffix(&rv, n);
                break;
            }
        }
    }

    if ends_with_any(&rv, &["e", "é", "ê"]) {
        word = drop_suffix(&word, 1);
        rv = drop_suffix(&rv, 1);
        if (word.ends_with("gu") && rv.ends_with('u'))
            || (word.ends_with("ci") && rv.ends_with('i'))
        {
            word = drop_suffix(&word, 1);
        }
    } else if word.ends_with('ç') {
        word = suffix_replace(&word, "ç", "c");
    }

    word.replace("a~", "ã").replace("o~", "õ")
}

pub(crate) fn stem_romanian(input: &str, stopwords: &BTreeSet<String>) -> String {
    const VOWELS: &str = "aeiouăâî";
    const STEP0: &[&str] = &[
        "iilor", "ului", "elor", "iile", "ilor", "atei", "aţie", "aţia", "aua", "ele", "iua",
        "iei", "ile", "ul", "ea", "ii",
    ];
    const STEP1: &[&str] = &[
        "abilitate",
        "abilitati",
        "abilităţi",
        "ibilitate",
        "abilităi",
        "ivitate",
        "ivitati",
        "ivităţi",
        "icitate",
        "icitati",
        "icităţi",
        "icatori",
        "ivităi",
        "icităi",
        "icator",
        "aţiune",
        "atoare",
        "ătoare",
        "iţiune",
        "itoare",
        "iciva",
        "icive",
        "icivi",
        "icivă",
        "icala",
        "icale",
        "icali",
        "icală",
        "ativa",
        "ative",
        "ativi",
        "ativă",
        "atori",
        "ători",
        "itiva",
        "itive",
        "itivi",
        "itivă",
        "itori",
        "iciv",
        "ical",
        "ativ",
        "ator",
        "ător",
        "itiv",
        "itor",
    ];
    const STEP2: &[&str] = &[
        "abila", "abile", "abili", "abilă", "ibila", "ibile", "ibili", "ibilă", "atori", "itate",
        "itati", "ităţi", "abil", "ibil", "oasa", "oasă", "oase", "anta", "ante", "anti", "antă",
        "ator", "ităi", "iune", "iuni", "isme", "ista", "iste", "isti", "istă", "işti", "ata",
        "ată", "ati", "ate", "uta", "ută", "uti", "ute", "ita", "ită", "iti", "ite", "ica", "ice",
        "ici", "ică", "osi", "oşi", "ant", "iva", "ive", "ivi", "ivă", "ism", "ist", "at", "ut",
        "it", "ic", "os", "iv",
    ];
    const STEP3: &[&str] = &[
        "seserăţi",
        "aserăţi",
        "iserăţi",
        "âserăţi",
        "userăţi",
        "seserăm",
        "aserăm",
        "iserăm",
        "âserăm",
        "userăm",
        "serăţi",
        "seseşi",
        "seseră",
        "ească",
        "arăţi",
        "urăţi",
        "irăţi",
        "ârăţi",
        "aseşi",
        "aseră",
        "iseşi",
        "iseră",
        "âseşi",
        "âseră",
        "useşi",
        "useră",
        "serăm",
        "sesem",
        "indu",
        "ându",
        "ează",
        "eşti",
        "eşte",
        "ăşti",
        "ăşte",
        "eaţi",
        "iaţi",
        "arăm",
        "urăm",
        "irăm",
        "ârăm",
        "asem",
        "isem",
        "âsem",
        "usem",
        "seşi",
        "seră",
        "sese",
        "are",
        "ere",
        "ire",
        "âre",
        "ind",
        "ând",
        "eze",
        "ezi",
        "esc",
        "ăsc",
        "eam",
        "eai",
        "eau",
        "iam",
        "iai",
        "iau",
        "aşi",
        "ară",
        "uşi",
        "ură",
        "işi",
        "iră",
        "âşi",
        "âră",
        "ase",
        "ise",
        "âse",
        "use",
        "aţi",
        "eţi",
        "iţi",
        "âţi",
        "sei",
        "ez",
        "am",
        "ai",
        "au",
        "ea",
        "ia",
        "ui",
        "âi",
        "ăm",
        "em",
        "im",
        "âm",
        "se",
    ];

    let word_lc = input.to_lowercase();
    if stopwords.contains(&word_lc) {
        return word_lc;
    }

    let mut chars: Vec<char> = word_lc.chars().collect();
    for i in 1..chars.len().saturating_sub(1) {
        if is_vowel(chars[i - 1], VOWELS) && is_vowel(chars[i + 1], VOWELS) {
            if chars[i] == 'u' {
                chars[i] = 'U';
            } else if chars[i] == 'i' {
                chars[i] = 'I';
            }
        }
    }

    let mut word: String = chars.into_iter().collect();
    let (r1, mut r2) = r1r2_standard(&word, VOWELS);
    let mut rv = rv_standard(&word, VOWELS);
    let mut step1_success = false;
    let mut step2_success = false;

    for &suf in STEP0 {
        if word.ends_with(suf) {
            if r1.contains(suf) {
                let n = char_len(suf);
                if matches!(suf, "ul" | "ului") {
                    word = drop_suffix(&word, n);
                    rv = if rv.contains(suf) {
                        drop_suffix(&rv, n)
                    } else {
                        String::new()
                    };
                } else if suf == "aua"
                    || suf == "atei"
                    || (suf == "ile" && slice_from_end(&word, 5, 3) != "ab")
                {
                    word = drop_suffix(&word, 2);
                } else if matches!(suf, "ea" | "ele" | "elor") {
                    word = suffix_replace(&word, suf, "e");
                    rv = if rv.contains(suf) {
                        suffix_replace(&rv, suf, "e")
                    } else {
                        String::new()
                    };
                } else if matches!(suf, "ii" | "iua" | "iei" | "iile" | "iilor" | "ilor") {
                    word = suffix_replace(&word, suf, "i");
                    rv = if rv.contains(suf) {
                        suffix_replace(&rv, suf, "i")
                    } else {
                        String::new()
                    };
                } else if matches!(suf, "aţie" | "aţia") {
                    word = drop_suffix(&word, 1);
                }
            }
            break;
        }
    }

    loop {
        let mut replacement_done = false;
        for &suf in STEP1 {
            if word.ends_with(suf) {
                if r1.contains(suf) {
                    step1_success = true;
                    replacement_done = true;
                    match suf {
                        "abilitate" | "abilitati" | "abilităi" | "abilităţi" => {
                            word = suffix_replace(&word, suf, "abil");
                        }
                        "ibilitate" => word = drop_suffix(&word, 5),
                        "ivitate" | "ivitati" | "ivităi" | "ivităţi" => {
                            word = suffix_replace(&word, suf, "iv");
                        }
                        "icitate" | "icitati" | "icităi" | "icităţi" | "icator" | "icatori"
                        | "iciv" | "iciva" | "icive" | "icivi" | "icivă" | "ical" | "icala"
                        | "icale" | "icali" | "icală" => {
                            word = suffix_replace(&word, suf, "ic");
                        }
                        "ativ" | "ativa" | "ative" | "ativi" | "ativă" | "aţiune" | "atoare"
                        | "ator" | "atori" | "ătoare" | "ător" | "ători" => {
                            word = suffix_replace(&word, suf, "at");
                            if r2.contains(suf) {
                                r2 = suffix_replace(&r2, suf, "at");
                            }
                        }
                        "itiv" | "itiva" | "itive" | "itivi" | "itivă" | "iţiune" | "itoare"
                        | "itor" | "itori" => {
                            word = suffix_replace(&word, suf, "it");
                            if r2.contains(suf) {
                                r2 = suffix_replace(&r2, suf, "it");
                            }
                        }
                        _ => {}
                    }
                } else {
                    step1_success = false;
                }
                break;
            }
        }
        if !replacement_done {
            break;
        }
    }

    for &suf in STEP2 {
        if word.ends_with(suf) {
            if r2.contains(suf) {
                step2_success = true;
                if matches!(suf, "iune" | "iuni") {
                    if nth_from_end(&word, 5) == Some('ţ') {
                        word = format!("{}t", drop_suffix(&word, 5));
                    }
                } else if matches!(
                    suf,
                    "ism" | "isme" | "ist" | "ista" | "iste" | "isti" | "istă" | "işti"
                ) {
                    word = suffix_replace(&word, suf, "ist");
                } else {
                    word = drop_suffix(&word, char_len(suf));
                }
            }
            break;
        }
    }

    if !step1_success && !step2_success {
        for &suf in STEP3 {
            if word.ends_with(suf) {
                if rv.contains(suf) {
                    let n = char_len(suf);
                    if matches!(
                        suf,
                        "seserăţi"
                            | "seserăm"
                            | "serăţi"
                            | "seseşi"
                            | "seseră"
                            | "serăm"
                            | "sesem"
                            | "seşi"
                            | "seră"
                            | "sese"
                            | "aţi"
                            | "eţi"
                            | "iţi"
                            | "âţi"
                            | "sei"
                            | "ăm"
                            | "em"
                            | "im"
                            | "âm"
                            | "se"
                    ) {
                        word = drop_suffix(&word, n);
                        rv = drop_suffix(&rv, n);
                    } else if !rv.starts_with(suf)
                        && rv
                            .find(suf)
                            .and_then(|pos| rv[..pos].chars().next_back())
                            .is_some_and(|c| !"aeioăâî".contains(c))
                    {
                        word = drop_suffix(&word, n);
                    }
                }
                break;
            }
        }
    }

    for suf in ["ie", "a", "e", "i", "ă"] {
        if word.ends_with(suf) {
            if rv.contains(suf) {
                word = drop_suffix(&word, char_len(suf));
            }
            break;
        }
    }

    word.replace('I', "i").replace('U', "u")
}

fn replace_spanish_accents(word: &str) -> String {
    word.replace('á', "a")
        .replace('é', "e")
        .replace('í', "i")
        .replace('ó', "o")
        .replace('ú', "u")
}

pub(crate) fn stem_spanish(input: &str, stopwords: &BTreeSet<String>) -> String {
    const VOWELS: &str = "aeiouáéíóúü";
    const STEP0: &[&str] = &[
        "selas", "selos", "sela", "selo", "las", "les", "los", "nos", "me", "se", "la", "le", "lo",
    ];
    const STEP1: &[&str] = &[
        "amientos", "imientos", "amiento", "imiento", "acion", "aciones", "uciones", "ucion",
        "adoras", "adores", "ancias", "logías", "encias", "amente", "idades", "anzas", "ismos",
        "ables", "ibles", "istas", "adora", "ación", "antes", "ancia", "logía", "ución", "encia",
        "mente", "anza", "icos", "icas", "ismo", "able", "ible", "ista", "osos", "osas", "ador",
        "ante", "idad", "ivas", "ivos", "ico", "ica", "oso", "osa", "iva", "ivo",
    ];
    const STEP2A: &[&str] = &[
        "yeron", "yendo", "yamos", "yais", "yan", "yen", "yas", "yes", "ya", "ye", "yo", "yó",
    ];
    const STEP2B: &[&str] = &[
        "aríamos", "eríamos", "iríamos", "iéramos", "iésemos", "aríais", "aremos", "eríais",
        "eremos", "iríais", "iremos", "ierais", "ieseis", "asteis", "isteis", "ábamos", "áramos",
        "ásemos", "arían", "arías", "aréis", "erían", "erías", "eréis", "irían", "irías", "iréis",
        "ieran", "iesen", "ieron", "iendo", "ieras", "ieses", "abais", "arais", "aseis", "éamos",
        "arán", "arás", "aría", "erán", "erás", "ería", "irán", "irás", "iría", "iera", "iese",
        "aste", "iste", "aban", "aran", "asen", "aron", "ando", "abas", "adas", "idas", "aras",
        "ases", "íais", "ados", "idos", "amos", "imos", "emos", "ará", "aré", "erá", "eré", "irá",
        "iré", "aba", "ada", "ida", "ara", "ase", "ían", "ado", "ido", "ías", "áis", "éis", "ía",
        "ad", "ed", "id", "an", "ió", "ar", "er", "ir", "as", "ís", "en", "es",
    ];
    const STEP3: &[&str] = &["os", "a", "e", "o", "á", "é", "í", "ó"];

    let mut word = input.to_lowercase();
    if stopwords.contains(&word) {
        return word;
    }

    let (mut r1, mut r2) = r1r2_standard(&word, VOWELS);
    let mut rv = rv_standard(&word, VOWELS);
    let mut step1_success = false;

    for &suf in STEP0 {
        if !(word.ends_with(suf) && rv.ends_with(suf)) {
            continue;
        }
        let n = char_len(suf);
        let rv_pre = drop_suffix(&rv, n);
        let word_pre = drop_suffix(&word, n);
        if ends_with_any(
            &rv_pre,
            &[
                "ando", "ándo", "ar", "ár", "er", "ér", "iendo", "iéndo", "ir", "ír",
            ],
        ) || (rv_pre.ends_with("yendo") && word_pre.ends_with("uyendo"))
        {
            word = replace_spanish_accents(&word_pre);
            r1 = replace_spanish_accents(&drop_suffix(&r1, n));
            r2 = replace_spanish_accents(&drop_suffix(&r2, n));
            rv = replace_spanish_accents(&rv_pre);
        }
        break;
    }

    for &suf in STEP1 {
        if !word.ends_with(suf) {
            continue;
        }
        let n = char_len(suf);
        if suf == "amente" && r1.ends_with(suf) {
            step1_success = true;
            word = drop_suffix(&word, 6);
            r2 = drop_suffix(&r2, 6);
            rv = drop_suffix(&rv, 6);
            if r2.ends_with("iv") {
                word = drop_suffix(&word, 2);
                r2 = drop_suffix(&r2, 2);
                rv = drop_suffix(&rv, 2);
                if r2.ends_with("at") {
                    word = drop_suffix(&word, 2);
                    rv = drop_suffix(&rv, 2);
                }
            } else if ends_with_any(&r2, &["os", "ic", "ad"]) {
                word = drop_suffix(&word, 2);
                rv = drop_suffix(&rv, 2);
            }
        } else if r2.ends_with(suf) {
            step1_success = true;
            match suf {
                "adora" | "ador" | "ación" | "adoras" | "adores" | "acion" | "aciones" | "ante"
                | "antes" | "ancia" | "ancias" => {
                    word = drop_suffix(&word, n);
                    r2 = drop_suffix(&r2, n);
                    rv = drop_suffix(&rv, n);
                    if r2.ends_with("ic") {
                        word = drop_suffix(&word, 2);
                        rv = drop_suffix(&rv, 2);
                    }
                }
                "logía" | "logías" => {
                    word = suffix_replace(&word, suf, "log");
                    rv = suffix_replace(&rv, suf, "log");
                }
                "ución" | "uciones" | "ucion" => {
                    word = suffix_replace(&word, suf, "u");
                    rv = suffix_replace(&rv, suf, "u");
                }
                "encia" | "encias" => {
                    word = suffix_replace(&word, suf, "ente");
                    rv = suffix_replace(&rv, suf, "ente");
                }
                "mente" => {
                    word = drop_suffix(&word, n);
                    r2 = drop_suffix(&r2, n);
                    rv = drop_suffix(&rv, n);
                    if ends_with_any(&r2, &["ante", "able", "ible"]) {
                        word = drop_suffix(&word, 4);
                        rv = drop_suffix(&rv, 4);
                    }
                }
                "idad" | "idades" => {
                    word = drop_suffix(&word, n);
                    r2 = drop_suffix(&r2, n);
                    rv = drop_suffix(&rv, n);
                    for pre in ["abil", "ic", "iv"] {
                        if r2.ends_with(pre) {
                            let pn = char_len(pre);
                            word = drop_suffix(&word, pn);
                            rv = drop_suffix(&rv, pn);
                        }
                    }
                }
                "ivo" | "iva" | "ivos" | "ivas" => {
                    word = drop_suffix(&word, n);
                    r2 = drop_suffix(&r2, n);
                    rv = drop_suffix(&rv, n);
                    if r2.ends_with("at") {
                        word = drop_suffix(&word, 2);
                        rv = drop_suffix(&rv, 2);
                    }
                }
                _ => {
                    word = drop_suffix(&word, n);
                    rv = drop_suffix(&rv, n);
                }
            }
        }
        break;
    }

    if !step1_success {
        for &suf in STEP2A {
            let n = char_len(suf);
            if rv.ends_with(suf) && slice_from_end(&word, n + 1, n) == "u" {
                word = drop_suffix(&word, n);
                rv = drop_suffix(&rv, n);
                break;
            }
        }
        for &suf in STEP2B {
            if rv.ends_with(suf) {
                let n = char_len(suf);
                word = drop_suffix(&word, n);
                rv = drop_suffix(&rv, n);
                if matches!(suf, "en" | "es" | "éis" | "emos") {
                    if word.ends_with("gu") {
                        word = drop_suffix(&word, 1);
                    }
                    if rv.ends_with("gu") {
                        rv = drop_suffix(&rv, 1);
                    }
                }
                break;
            }
        }
    }

    for &suf in STEP3 {
        if rv.ends_with(suf) {
            let n = char_len(suf);
            word = drop_suffix(&word, n);
            if matches!(suf, "e" | "é") {
                rv = drop_suffix(&rv, n);
                if tail_chars(&word, 2) == "gu" && rv.ends_with('u') {
                    word = drop_suffix(&word, 1);
                }
            }
            break;
        }
    }

    replace_spanish_accents(&word)
}
