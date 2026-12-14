//! Utility functions for sentiment analysis feature extraction, negation marking,
//! and deterministic train/test splitting.

use std::collections::BTreeSet;

use nltk_resf_infra::Result;
use nltk_resf_infra::redos::{BoundedRegex, RedosLimits};
use nltk_resf_infra::util::bigrams;

use crate::classify::{FeatureSet, FeatureValue};
use crate::rng::SplitMix64;

/// Default deterministic seed used by [`split_train_test`], matching Python NLTK's `12345`.
pub const DEFAULT_SPLIT_SEED: u64 = 12_345;

/// Regular expression pattern for negation cues (Christopher Potts).
pub const NEGATION_PATTERN: &str = r"(?:^(?:never|no|nothing|nowhere|noone|none|not|havent|hasnt|hadnt|cant|couldnt|shouldnt|wont|wouldnt|dont|doesnt|didnt|isnt|arent|aint)$)|n't";

/// Regular expression pattern for clause-terminating punctuation.
pub const CLAUSE_PUNCT_PATTERN: &str = r"^[.:;!?]$";

/// Standard happy emoticons recognized by NLTK sentiment utilities.
pub const HAPPY: &[&str] = &[
    ":-)", ":)", ";)", ":o)", ":]", ":3", ":c)", ":>", "=]", "8)", "=)", ":}", ":^)", ":-D", ":D",
    "8-D", "8D", "x-D", "xD", "X-D", "XD", "=-D", "=D", "=-3", "=3", ":-))", ":'-)", ":')", ":*",
    ":^*", ">:P", ":-P", ":P", "X-P", "x-p", "xp", "XP", ":-p", ":p", "=p", ":-b", ":b", ">:)",
    ">;)", ">:-)", "<3",
];

/// Standard sad emoticons recognized by NLTK sentiment utilities.
pub const SAD: &[&str] = &[
    ":L", ":-/", ">:/", ":S", ">:[", ":@", ":-(", ":[", ":-||", "=L", ":<", ":-[", ":-<", "=\\",
    "=/", ">:(", ":(", ">.<", ":'-(", ":'(", ":\\", ":-c", ":c", ":{", ">:\\", ";(",
];

// DD:DQ-113 — Mark negation scope with `_NEG` suffix using ReDoS-bounded regexes.
/// Append `_NEG` to tokens appearing between a negation cue and clause punctuation.
///
/// When `double_neg_flip` is `true`, encountering another negation inside an active negation
/// scope deactivates the scope instead of appending `_NEG` to that cue.
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured limits,
/// or delegated operations fail.
pub fn mark_negation(document: &[&str], double_neg_flip: bool) -> Result<Vec<String>> {
    let limits = RedosLimits::default();
    let neg_re = BoundedRegex::new(NEGATION_PATTERN, limits)?;
    let punct_re = BoundedRegex::new(CLAUSE_PUNCT_PATTERN, limits)?;

    let mut out = Vec::with_capacity(document.len());
    let mut neg_scope = false;
    for &word in document {
        if neg_re.is_match(word)? {
            if !neg_scope || double_neg_flip {
                neg_scope = !neg_scope;
                out.push(word.to_owned());
            } else {
                out.push(format!("{word}_NEG"));
            }
        } else if neg_scope && punct_re.is_match(word)? {
            neg_scope = !neg_scope;
            out.push(word.to_owned());
        } else if neg_scope {
            out.push(format!("{word}_NEG"));
        } else {
            out.push(word.to_owned());
        }
    }
    Ok(out)
}

// DD:DQ-113 — Extract unigram presence FeatureSet compatible with nltk_nlp::classify.
/// Populate a [`FeatureSet`] mapping `"contains(<word>)"` to boolean presence in `document`.
///
/// If `handle_negation` is `true`, [`mark_negation`] is applied to `document` before lookup.
///
/// # Errors
///
/// Returns an [`NltkError`](nltk_resf_infra::NltkError) if input validation, configured limits,
/// or delegated operations fail.
pub fn extract_unigram_feats(
    document: &[&str],
    unigrams: &[&str],
    handle_negation: bool,
) -> Result<FeatureSet> {
    let mut features = FeatureSet::new();
    let owned_negated;
    let words: BTreeSet<&str> = if handle_negation {
        owned_negated = mark_negation(document, false)?;
        owned_negated.iter().map(String::as_str).collect()
    } else {
        document.iter().copied().collect()
    };

    for &word in unigrams {
        features.insert(
            format!("contains({word})"),
            FeatureValue::Bool(words.contains(word)),
        );
    }
    Ok(features)
}

// DD:DQ-113 — Extract contiguous bigram presence FeatureSet compatible with nltk_nlp::classify.
/// Populate a [`FeatureSet`] mapping `"contains(<w1> - <w2>)"` to boolean presence in `document`.
#[must_use]
pub fn extract_bigram_feats(document: &[&str], target_bigrams: &[(&str, &str)]) -> FeatureSet {
    let mut features = FeatureSet::new();
    let doc_bigrams: BTreeSet<(&str, &str)> = bigrams(document).map(|(&a, &b)| (a, b)).collect();
    for &(w1, w2) in target_bigrams {
        features.insert(
            format!("contains({w1} - {w2})"),
            FeatureValue::Bool(doc_bigrams.contains(&(w1, w2))),
        );
    }
    features
}

// DD:F-3 — Eliminate global RNG state in split_train_test via explicit SplitMix64 seeding.
// DD:DQ-113 — Deterministically shuffle and split instances 80/20 with an explicit seed.
/// Deterministically shuffle `all_instances` with `seed` (`SplitMix64`) and split up to `n`
/// instances into an 80% training set and 20% test set.
#[must_use]
pub fn split_train_test_with_seed<T: Clone>(
    all_instances: &[T],
    n: Option<usize>,
    seed: u64,
) -> (Vec<T>, Vec<T>) {
    let mut shuffled = all_instances.to_vec();
    let mut rng = SplitMix64::new(seed);
    for i in (1..shuffled.len()).rev() {
        let j = rng.gen_range_usize(i + 1);
        shuffled.swap(i, j);
    }

    let limit = match n {
        Some(v) if v > 0 && v <= shuffled.len() => v,
        _ => shuffled.len(),
    };
    let train_len = (0.8 * (limit as f64)) as usize;
    let train_set = shuffled[..train_len].to_vec();
    let test_set = shuffled[train_len..limit].to_vec();
    (train_set, test_set)
}

/// Convenience wrapper for [`split_train_test_with_seed`] using [`DEFAULT_SPLIT_SEED`] (`12345`).
#[must_use]
pub fn split_train_test<T: Clone>(all_instances: &[T], n: Option<usize>) -> (Vec<T>, Vec<T>) {
    split_train_test_with_seed(all_instances, n, DEFAULT_SPLIT_SEED)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mark_negation_matches_nltk_doctest() {
        let sent = [
            "I", "didn't", "like", "this", "movie", ".", "It", "was", "bad", ".",
        ];
        assert_eq!(
            mark_negation(&sent, false).unwrap(),
            vec![
                "I",
                "didn't",
                "like_NEG",
                "this_NEG",
                "movie_NEG",
                ".",
                "It",
                "was",
                "bad",
                "."
            ]
        );
        let double = ["I", "did", "not", "dislike", "no", "scene", "."];
        assert_eq!(
            mark_negation(&double, true).unwrap(),
            vec!["I", "did", "not", "dislike_NEG", "no", "scene", "."]
        );
    }

    #[test]
    fn unigram_and_bigram_feature_extractors_match_nltk() {
        let doc = ["ice", "is", "melting", "due", "to", "global", "warming"];
        let unigrams = ["ice", "police", "riot"];
        let ufeats = extract_unigram_feats(&doc, &unigrams, false).unwrap();
        assert_eq!(ufeats.get("contains(ice)"), Some(&FeatureValue::Bool(true)));
        assert_eq!(
            ufeats.get("contains(police)"),
            Some(&FeatureValue::Bool(false))
        );
        assert_eq!(
            ufeats.get("contains(riot)"),
            Some(&FeatureValue::Bool(false))
        );

        let bfeats = extract_bigram_feats(
            &doc,
            &[
                ("global", "warming"),
                ("police", "prevented"),
                ("love", "you"),
            ],
        );
        assert_eq!(
            bfeats.get("contains(global - warming)"),
            Some(&FeatureValue::Bool(true))
        );
        assert_eq!(
            bfeats.get("contains(love - you)"),
            Some(&FeatureValue::Bool(false))
        );
    }

    #[test]
    fn split_train_test_is_deterministic_and_80_20() {
        let items: Vec<usize> = (0..10).collect();
        let (tr1, te1) = split_train_test(&items, None);
        let (tr2, te2) = split_train_test(&items, None);
        assert_eq!(tr1, tr2);
        assert_eq!(te1, te2);
        assert_eq!(tr1.len(), 8);
        assert_eq!(te1.len(), 2);
    }
}
