//! chrF (Character n-gram F-score) machine translation evaluation metric (Popović, 2015, 2016).

use std::collections::BTreeMap;

use nltk_resf_infra::{NltkError, Result};

use crate::limits::NlpLimits;

/// Default minimum character n-gram order (`1`).
pub const DEFAULT_CHRF_MIN_LEN: usize = 1;

/// Default maximum character n-gram order (`6`).
pub const DEFAULT_CHRF_MAX_LEN: usize = 6;

/// Default recall-weighting parameter `beta` (`3.0`).
pub const DEFAULT_CHRF_BETA: f64 = 3.0;

/// Default fallback epsilon when precision, recall, or F-score denominator is zero (`1e-16`).
pub const DEFAULT_CHRF_EPSILON: f64 = 1e-16;

fn preprocess_chars(text: &str, ignore_whitespace: bool) -> Vec<char> {
    if ignore_whitespace {
        text.chars().filter(|c| !c.is_whitespace()).collect()
    } else {
        text.chars().collect()
    }
}

// DD:DQ-116 — Compute precision, recall, F-score, and support for generic item n-grams.
/// Compute `(precision, recall, f_score, support)` for order-`n` n-grams over `reference` and `hypothesis`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
pub fn chrf_precision_recall_fscore_support<T: Ord>(
    reference: &[T],
    hypothesis: &[T],
    n: usize,
    beta: f64,
    epsilon: f64,
) -> Result<(f64, f64, f64, usize)> {
    chrf_precision_recall_fscore_support_with_limits(
        reference,
        hypothesis,
        n,
        beta,
        epsilon,
        &NlpLimits::default(),
    )
}

/// Compute `(precision, recall, f_score, support)` enforcing `NlpLimits::max_translate_ngrams`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn chrf_precision_recall_fscore_support_with_limits<T: Ord>(
    reference: &[T],
    hypothesis: &[T],
    n: usize,
    beta: f64,
    epsilon: f64,
    limits: &NlpLimits,
) -> Result<(f64, f64, f64, usize)> {
    limits.validate()?;
    if n == 0 {
        return Err(NltkError::invalid_argument(
            "n",
            "chrF n-gram order must be at least 1",
        ));
    }
    if !beta.is_finite() || beta <= 0.0 {
        return Err(NltkError::invalid_argument(
            "beta",
            "chrF beta must be finite and positive",
        ));
    }
    if !epsilon.is_finite() || epsilon < 0.0 {
        return Err(NltkError::invalid_argument(
            "epsilon",
            "chrF epsilon must be finite and non-negative",
        ));
    }

    let mut ref_ngrams: BTreeMap<&[T], usize> = BTreeMap::new();
    if reference.len() >= n {
        for w in reference.windows(n) {
            if !ref_ngrams.contains_key(w) && ref_ngrams.len() >= limits.max_translate_ngrams {
                return Err(NltkError::invalid_argument(
                    "max_translate_ngrams",
                    "reference character n-gram count exceeds max_translate_ngrams",
                ));
            }
            *ref_ngrams.entry(w).or_insert(0) += 1;
        }
    }

    let mut hyp_ngrams: BTreeMap<&[T], usize> = BTreeMap::new();
    if hypothesis.len() >= n {
        for w in hypothesis.windows(n) {
            if !hyp_ngrams.contains_key(w) && hyp_ngrams.len() >= limits.max_translate_ngrams {
                return Err(NltkError::invalid_argument(
                    "max_translate_ngrams",
                    "hypothesis character n-gram count exceeds max_translate_ngrams",
                ));
            }
            *hyp_ngrams.entry(w).or_insert(0) += 1;
        }
    }

    let mut tp = 0usize;
    let mut tpfp = 0usize;
    for (ng, &hc) in &hyp_ngrams {
        tpfp += hc;
        if let Some(&rc) = ref_ngrams.get(ng) {
            tp += hc.min(rc);
        }
    }
    let tpfn: usize = ref_ngrams.values().sum();

    if tpfp == 0 || tpfn == 0 {
        return Ok((epsilon, epsilon, epsilon, tp));
    }
    let prec = (tp as f64) / (tpfp as f64);
    let rec = (tp as f64) / (tpfn as f64);
    let factor = beta * beta;
    let denom = factor * prec + rec;
    if denom == 0.0 {
        return Ok((epsilon, epsilon, epsilon, tp));
    }
    let fscore = (1.0 + factor) * (prec * rec) / denom;
    Ok((prec, rec, fscore, tp))
}

// DD:DQ-116 — Implement macro-averaged corpus_chrf and sentence_chrf matching NLTK chrf_score.py.
/// Compute macro-averaged corpus-level chrF score over `(references, hypotheses)` pairs.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn corpus_chrf(
    references: &[&str],
    hypotheses: &[&str],
    min_len: usize,
    max_len: usize,
    beta: f64,
    ignore_whitespace: bool,
) -> Result<f64> {
    if references.len() != hypotheses.len() {
        return Err(NltkError::invalid_argument(
            "hypotheses",
            "the number of hypotheses and references must be equal",
        ));
    }
    if min_len == 0 || max_len < min_len {
        return Err(NltkError::invalid_argument(
            "max_len",
            format!("invalid chrF n-gram range {min_len}..={max_len}"),
        ));
    }
    if hypotheses.is_empty() {
        return Ok(0.0);
    }

    let num_sents = hypotheses.len();
    let num_orders = max_len - min_len + 1;
    let mut order_totals = vec![0.0_f64; num_orders];

    for (&reference, &hypothesis) in references.iter().zip(hypotheses.iter()) {
        let ref_chars = preprocess_chars(reference, ignore_whitespace);
        let hyp_chars = preprocess_chars(hypothesis, ignore_whitespace);
        for (idx, n) in (min_len..=max_len).enumerate() {
            let (_p, _r, fscore, _tp) = chrf_precision_recall_fscore_support(
                &ref_chars,
                &hyp_chars,
                n,
                beta,
                DEFAULT_CHRF_EPSILON,
            )?;
            order_totals[idx] += fscore;
        }
    }

    let sum_totals: f64 = order_totals.iter().sum();
    Ok((sum_totals / (num_orders as f64)) / (num_sents as f64))
}

/// Compute sentence-level chrF score between `reference` and `hypothesis`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
pub fn sentence_chrf(
    reference: &str,
    hypothesis: &str,
    min_len: usize,
    max_len: usize,
    beta: f64,
    ignore_whitespace: bool,
) -> Result<f64> {
    corpus_chrf(
        &[reference],
        &[hypothesis],
        min_len,
        max_len,
        beta,
        ignore_whitespace,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chrf_matches_nltk_doctest_golden_values() {
        let ref1 = "It is a guide to action that ensures that the military will forever heed Party commands";
        let ref2 = "It is the guiding principle which guarantees the military forces always being under the command of the Party";
        let hyp1 = "It is a guide to action which ensures that the military always obeys the commands of the party";
        let hyp2 =
            "It is to insure the troops forever hearing the activity guidebook that party direct";

        let s1 = sentence_chrf(ref1, hyp1, 1, 6, 3.0, true).unwrap();
        let s2 = sentence_chrf(ref1, hyp2, 1, 6, 3.0, true).unwrap();
        assert!((s1 - 0.6349).abs() < 1e-3, "got {s1}");
        assert!((s2 - 0.3330).abs() < 1e-3, "got {s2}");

        let s_23 = sentence_chrf(ref1, hyp1, 2, 3, 3.0, true).unwrap();
        assert!((s_23 - 0.6617).abs() < 1e-3, "got {s_23}");

        let repeat = sentence_chrf(
            "the cat is on the mat",
            "the the the the the the the",
            1,
            6,
            3.0,
            true,
        )
        .unwrap();
        assert!((repeat - 0.1468).abs() < 1e-3, "got {repeat}");

        let corp = corpus_chrf(
            &[ref1, ref2, ref1, ref2],
            &[hyp1, hyp2, hyp2, hyp1],
            1,
            6,
            3.0,
            true,
        )
        .unwrap();
        assert!((corp - 0.3910).abs() < 1e-3, "got {corp}");
    }
}
