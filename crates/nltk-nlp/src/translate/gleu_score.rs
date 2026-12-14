//! GLEU (Google-BLEU) sentence- and corpus-level translation metric (Wu et al., 2016).

use std::collections::BTreeMap;

use nltk_resf_infra::{NltkError, Result};

use crate::limits::NlpLimits;

/// Default minimum n-gram length for GLEU (`1`).
pub const DEFAULT_GLEU_MIN_LEN: usize = 1;

/// Default maximum n-gram length for GLEU (`4`).
pub const DEFAULT_GLEU_MAX_LEN: usize = 4;

fn everygrams_count<'a>(
    tokens: &'a [String],
    min_len: usize,
    max_len: usize,
    limit: usize,
) -> Result<(BTreeMap<&'a [String], usize>, usize)> {
    let mut counts: BTreeMap<&'a [String], usize> = BTreeMap::new();
    let mut total = 0usize;
    let upper = max_len.min(tokens.len());
    for n in min_len..=upper {
        for window in tokens.windows(n) {
            if !counts.contains_key(window) && counts.len() >= limit {
                return Err(NltkError::invalid_argument(
                    "max_translate_ngrams",
                    format!(
                        "GLEU distinct n-gram count exceeds max_translate_ngrams limit {limit}"
                    ),
                ));
            }
            *counts.entry(window).or_insert(0) += 1;
            total += 1;
        }
    }
    Ok((counts, total))
}

// DD:DQ-116 — Implement Google-BLEU (GLEU) sentence and corpus metrics bounded by NlpLimits.
/// Compute corpus-level GLEU score under explicit [`NlpLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn corpus_gleu_with_limits(
    list_of_references: &[Vec<Vec<String>>],
    hypotheses: &[Vec<String>],
    min_len: usize,
    max_len: usize,
    limits: &NlpLimits,
) -> Result<f64> {
    limits.validate()?;
    if min_len == 0 || max_len < min_len {
        return Err(NltkError::invalid_argument(
            "max_len",
            format!("invalid GLEU n-gram range {min_len}..={max_len}"),
        ));
    }
    if list_of_references.len() != hypotheses.len() {
        return Err(NltkError::invalid_argument(
            "hypotheses",
            "the number of hypotheses and reference sets must be equal",
        ));
    }

    let mut corpus_n_match = 0usize;
    let mut corpus_n_all = 0usize;

    for (references, hypothesis) in list_of_references.iter().zip(hypotheses.iter()) {
        let (hyp_ngrams, tpfp) =
            everygrams_count(hypothesis, min_len, max_len, limits.max_translate_ngrams)?;

        let mut best: Option<(usize, usize)> = None;
        for reference in references {
            let (ref_ngrams, tpfn) =
                everygrams_count(reference, min_len, max_len, limits.max_translate_ngrams)?;
            let mut tp = 0usize;
            for (&ng, &hc) in &hyp_ngrams {
                if let Some(&rc) = ref_ngrams.get(ng) {
                    tp += hc.min(rc);
                }
            }
            let n_all = tpfp.max(tpfn);
            if n_all > 0 {
                let score = (tp as f64) / (n_all as f64);
                let replace = match best {
                    None => true,
                    Some((btp, ball)) => score > (btp as f64) / (ball as f64),
                };
                if replace {
                    best = Some((tp, n_all));
                }
            }
        }

        if let Some((n_match, n_all)) = best {
            corpus_n_match += n_match;
            corpus_n_all += n_all;
        }
    }

    if corpus_n_all == 0 {
        Ok(0.0)
    } else {
        Ok((corpus_n_match as f64) / (corpus_n_all as f64))
    }
}

/// Compute corpus-level GLEU score using default [`NlpLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
pub fn corpus_gleu(
    list_of_references: &[Vec<Vec<String>>],
    hypotheses: &[Vec<String>],
    min_len: usize,
    max_len: usize,
) -> Result<f64> {
    corpus_gleu_with_limits(
        list_of_references,
        hypotheses,
        min_len,
        max_len,
        &NlpLimits::default(),
    )
}

/// Compute sentence-level GLEU score using default [`NlpLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
pub fn sentence_gleu(
    references: &[Vec<String>],
    hypothesis: &[String],
    min_len: usize,
    max_len: usize,
) -> Result<f64> {
    let refs = [references.to_vec()];
    let hyps = [hypothesis.to_vec()];
    corpus_gleu(&refs, &hyps, min_len, max_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn gleu_matches_nltk_doctest_golden_values() {
        let ref_cat = tok("the cat is on the mat");
        let hyp_the = tok("the the the the the the the");
        let s_the = sentence_gleu(&[ref_cat], &hyp_the, 1, 4).unwrap();
        assert!((s_the - 0.0909).abs() < 1e-3, "got {s_the}");

        let hyp1 = tok(
            "It is a guide to action which ensures that the military always obeys the commands of the party",
        );
        let hyp2 = tok(
            "It is to insure the troops forever hearing the activity guidebook that party direct",
        );
        let ref1a = tok(
            "It is a guide to action that ensures that the military will forever heed Party commands",
        );
        let ref1b = tok(
            "It is the guiding principle which guarantees the military forces always being under the command of the Party",
        );
        let ref1c = tok(
            "It is the practical guide for the army always to heed the directions of the party",
        );
        assert!(
            (sentence_gleu(std::slice::from_ref(&ref1a), &hyp1, 1, 4).unwrap() - 0.4393).abs()
                < 1e-3
        );
        assert!(
            (sentence_gleu(std::slice::from_ref(&ref1a), &hyp2, 1, 4).unwrap() - 0.1206).abs()
                < 1e-3
        );

        let hyp_b = tok("he read the book because he was interested in world history");
        let ref_b = tok("he was interested in world history because he read the book");
        let cg = corpus_gleu(
            &[vec![ref1a, ref1b, ref1c], vec![ref_b]],
            &[hyp1, hyp_b],
            1,
            4,
        )
        .unwrap();
        assert!((cg - 0.5673).abs() < 1e-3, "got {cg}");
    }
}
