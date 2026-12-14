//! NIST (Doddington, 2002) machine translation evaluation metric.

use std::collections::BTreeMap;

use nltk_resf_infra::{NltkError, Result};

use crate::limits::NlpLimits;

/// Default highest n-gram order for NIST score (`5`).
pub const DEFAULT_NIST_ORDER: usize = 5;

/// Compute the NIST brevity length penalty (Doddington, 2002, Eq. 3).
#[must_use]
pub fn nist_length_penalty(ref_len: usize, hyp_len: usize) -> f64 {
    if ref_len == 0 {
        return 0.0;
    }
    let ratio = (hyp_len as f64) / (ref_len as f64);
    if ratio > 0.0 && ratio < 1.0 {
        let ratio_x = 1.5_f64;
        let score_x = 0.5_f64;
        let beta = score_x.ln() / (ratio_x.ln().powi(2));
        (beta * ratio.ln().powi(2)).exp()
    } else {
        ratio.clamp(0.0, 1.0)
    }
}

// DD:DQ-116 — Implement Doddington (2002) sentence_nist and corpus_nist bounded by NlpLimits.
/// Compute corpus-level NIST score with explicit [`NlpLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn corpus_nist_with_limits(
    list_of_references: &[Vec<Vec<String>>],
    hypotheses: &[Vec<String>],
    n: usize,
    limits: &NlpLimits,
) -> Result<f64> {
    limits.validate()?;
    if n == 0 {
        return Err(NltkError::invalid_argument(
            "n",
            "NIST n-gram order must be at least 1",
        ));
    }
    if list_of_references.len() != hypotheses.len() {
        return Err(NltkError::invalid_argument(
            "hypotheses",
            "the number of hypotheses and reference sets must be equal",
        ));
    }
    if hypotheses.is_empty() {
        return Ok(0.0);
    }

    let mut ngram_freq: BTreeMap<&[String], usize> = BTreeMap::new();
    let mut total_reference_words = 0usize;
    for references in list_of_references {
        if references.is_empty() {
            return Err(NltkError::invalid_argument(
                "list_of_references",
                "each hypothesis must have at least one reference sentence",
            ));
        }
        for reference in references {
            for order in 1..=n {
                if reference.len() >= order {
                    for window in reference.windows(order) {
                        if !ngram_freq.contains_key(window)
                            && ngram_freq.len() >= limits.max_translate_ngrams
                        {
                            return Err(NltkError::invalid_argument(
                                "max_translate_ngrams",
                                format!(
                                    "reference n-gram count exceeds max_translate_ngrams limit {}",
                                    limits.max_translate_ngrams
                                ),
                            ));
                        }
                        *ngram_freq.entry(window).or_insert(0) += 1;
                    }
                }
            }
            total_reference_words += reference.len();
        }
    }

    let mut info_weights: BTreeMap<&[String], f64> = BTreeMap::new();
    for (&ngram, &count) in &ngram_freq {
        let prefix = &ngram[..ngram.len() - 1];
        let numerator = if !prefix.is_empty() {
            ngram_freq
                .get(prefix)
                .copied()
                .unwrap_or(total_reference_words)
        } else {
            total_reference_words
        };
        info_weights.insert(ngram, ((numerator as f64) / (count as f64)).log2());
    }

    let mut num_per_order = vec![0.0_f64; n];
    let mut den_per_order = vec![0usize; n];
    let mut l_ref = 0usize;
    let mut l_sys = 0usize;

    for order in 1..=n {
        for (references, hypothesis) in list_of_references.iter().zip(hypotheses.iter()) {
            let hyp_len = hypothesis.len();
            let mut hyp_ngrams: BTreeMap<&[String], usize> = BTreeMap::new();
            if hyp_len >= order {
                for w in hypothesis.windows(order) {
                    *hyp_ngrams.entry(w).or_insert(0) += 1;
                }
            }
            let hyp_denom: usize = hyp_ngrams.values().sum();

            let mut best: Option<(f64, f64, usize, usize)> = None;
            for reference in references {
                let ref_len = reference.len();
                let mut ref_ngrams: BTreeMap<&[String], usize> = BTreeMap::new();
                if ref_len >= order {
                    for w in reference.windows(order) {
                        *ref_ngrams.entry(w).or_insert(0) += 1;
                    }
                }
                let mut numer = 0.0;
                for (&ng, &hc) in &hyp_ngrams {
                    if let Some(&rc) = ref_ngrams.get(ng) {
                        let overlap = hc.min(rc);
                        let weight = info_weights.get(ng).copied().unwrap_or(0.0);
                        numer += weight * (overlap as f64);
                    }
                }
                let prec = if hyp_denom == 0 {
                    0.0
                } else {
                    numer / (hyp_denom as f64)
                };
                let cand = (prec, numer, hyp_denom, ref_len);
                let replace = match best {
                    None => true,
                    Some(cur) => cand
                        .0
                        .total_cmp(&cur.0)
                        .then_with(|| cand.1.total_cmp(&cur.1))
                        .then_with(|| cand.2.cmp(&cur.2))
                        .then_with(|| cand.3.cmp(&cur.3))
                        .is_gt(),
                };
                if replace {
                    best = Some(cand);
                }
            }

            if let Some((_, best_num, best_den, best_ref_len)) = best {
                num_per_order[order - 1] += best_num;
                den_per_order[order - 1] += best_den;
                l_ref += best_ref_len;
                l_sys += hyp_len;
            }
        }
    }

    let mut nist_precision = 0.0;
    for order_idx in 0..n {
        if den_per_order[order_idx] > 0 {
            nist_precision += num_per_order[order_idx] / (den_per_order[order_idx] as f64);
        }
    }
    Ok(nist_precision * nist_length_penalty(l_ref, l_sys))
}

/// Compute corpus-level NIST score using default [`NlpLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
pub fn corpus_nist(
    list_of_references: &[Vec<Vec<String>>],
    hypotheses: &[Vec<String>],
    n: usize,
) -> Result<f64> {
    corpus_nist_with_limits(list_of_references, hypotheses, n, &NlpLimits::default())
}

/// Compute sentence-level NIST score using default [`NlpLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
pub fn sentence_nist(references: &[Vec<String>], hypothesis: &[String], n: usize) -> Result<f64> {
    let refs = [references.to_vec()];
    let hyps = [hypothesis.to_vec()];
    corpus_nist(&refs, &hyps, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn nist_matches_nltk_doctest_golden_values() {
        let hyp1 = tok(
            "It is a guide to action which ensures that the military always obeys the commands of the party",
        );
        let hyp2 = tok(
            "It is to insure the troops forever hearing the activity guidebook that party direct",
        );
        let ref1 = tok(
            "It is a guide to action that ensures that the military will forever heed Party commands",
        );
        let ref2 = tok(
            "It is the guiding principle which guarantees the military forces always being under the command of the Party",
        );
        let ref3 = tok(
            "It is the practical guide for the army always to heed the directions of the party",
        );
        let refs = vec![ref1, ref2, ref3];

        let s1 = sentence_nist(&refs, &hyp1, DEFAULT_NIST_ORDER).unwrap();
        let s2 = sentence_nist(&refs, &hyp2, DEFAULT_NIST_ORDER).unwrap();
        assert!((s1 - 3.3709).abs() < 1e-3, "got {s1}");
        assert!((s2 - 1.4619).abs() < 1e-3, "got {s2}");
    }
}
