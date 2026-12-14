//! RIBES (Rank-based Intuitive Bilingual Evaluation Score) translation metric (Isozaki et al., 2010).
//!
//! Uses memoized Knuth-Morris-Pratt n-gram counting and enforces `NlpLimits::max_alignment_sent_len`
//! (default 2000, CWE-407) on `word_rank_alignment`.

use std::collections::BTreeMap;

use nltk_resf_infra::util::choose;
use nltk_resf_infra::{NltkError, Result};

use crate::limits::NlpLimits;

/// Default unigram precision exponent `alpha` (`0.25`).
pub const DEFAULT_RIBES_ALPHA: f64 = 0.25;

/// Default brevity penalty exponent `beta` (`0.10`).
pub const DEFAULT_RIBES_BETA: f64 = 0.10;

/// Find the first starting index of `ngram` in `sentence`, if present.
#[must_use]
pub fn position_of_ngram(ngram: &[&str], sentence: &[&str]) -> Option<usize> {
    let m = ngram.len();
    if m == 0 || m > sentence.len() {
        return None;
    }
    sentence.windows(m).position(|w| w == ngram)
}

fn kmp_count_cached<'a>(
    sequence: &[&'a str],
    seq_id: u8,
    ngram: &[&'a str],
    cache: &mut BTreeMap<(u8, Vec<&'a str>), usize>,
) -> usize {
    let key = (seq_id, ngram.to_vec());
    if let Some(&cached) = cache.get(&key) {
        return cached;
    }
    let m = ngram.len();
    let mut count = 0usize;
    if m > 0 && m <= sequence.len() {
        let mut prefix = vec![0usize; m];
        let mut k = 0usize;
        for j in 1..m {
            while k > 0 && ngram[j] != ngram[k] {
                k = prefix[k - 1];
            }
            if ngram[j] == ngram[k] {
                k += 1;
            }
            prefix[j] = k;
        }
        let mut matched = 0usize;
        for &tok in sequence {
            while matched > 0 && tok != ngram[matched] {
                matched = prefix[matched - 1];
            }
            if tok == ngram[matched] {
                matched += 1;
                if matched == m {
                    count += 1;
                    matched = prefix[matched - 1];
                }
            }
        }
    }
    cache.insert(key, count);
    count
}

// DD:DQ-112 — Enforce NlpLimits::max_alignment_sent_len (default 2000) in RIBES alignment (CWE-407).
// DD:DQ-116 — Implement KMP-memoized word_rank_alignment matching NLTK ribes_score.py.
/// Compute the RIBES word rank alignment vector (`worder`) under explicit [`NlpLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn word_rank_alignment_with_limits(
    reference: &[&str],
    hypothesis: &[&str],
    limits: &NlpLimits,
) -> Result<Vec<usize>> {
    limits.validate()?;
    if reference.len().max(hypothesis.len()) > limits.max_alignment_sent_len {
        return Err(NltkError::invalid_argument(
            "reference",
            format!(
                "RIBES sequence length {} exceeds max_alignment_sent_len {}",
                reference.len().max(hypothesis.len()),
                limits.max_alignment_sent_len
            ),
        ));
    }

    let mut ref_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut ref_first: BTreeMap<&str, usize> = BTreeMap::new();
    for (idx, &tok) in reference.iter().enumerate() {
        *ref_counts.entry(tok).or_insert(0) += 1;
        ref_first.entry(tok).or_insert(idx);
    }
    let mut hyp_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for &tok in hypothesis {
        *hyp_counts.entry(tok).or_insert(0) += 1;
    }

    let mut cache: BTreeMap<(u8, Vec<&str>), usize> = BTreeMap::new();
    let mut worder = Vec::new();
    let hyp_len = hypothesis.len();

    for (i, &h_word) in hypothesis.iter().enumerate() {
        let ref_c = ref_counts.get(h_word).copied().unwrap_or(0);
        if ref_c == 0 {
            continue;
        }
        let hyp_c = hyp_counts.get(h_word).copied().unwrap_or(0);
        if ref_c == 1 && hyp_c == 1 {
            if let Some(&pos) = ref_first.get(h_word) {
                worder.push(pos);
            }
            continue;
        }

        let max_window = i.max(hyp_len - i + 1).min(reference.len());
        for window in 1..max_window {
            if i + window < hyp_len {
                let right_ng = &hypothesis[i..=(i + window)];
                let r_cnt = kmp_count_cached(reference, 0, right_ng, &mut cache);
                let h_cnt = kmp_count_cached(hypothesis, 1, right_ng, &mut cache);
                if r_cnt == 1 && h_cnt == 1 {
                    if let Some(pos) = position_of_ngram(right_ng, reference) {
                        worder.push(pos);
                    }
                    break;
                }
            }
            if window <= i {
                let left_ng = &hypothesis[(i - window)..=i];
                let r_cnt = kmp_count_cached(reference, 0, left_ng, &mut cache);
                let h_cnt = kmp_count_cached(hypothesis, 1, left_ng, &mut cache);
                if r_cnt == 1 && h_cnt == 1 {
                    if let Some(pos) = position_of_ngram(left_ng, reference) {
                        worder.push(pos + left_ng.len() - 1);
                    }
                    break;
                }
            }
        }
    }

    Ok(worder)
}

/// Compute the RIBES word rank alignment vector (`worder`) using default [`NlpLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
pub fn word_rank_alignment(reference: &[&str], hypothesis: &[&str]) -> Result<Vec<usize>> {
    word_rank_alignment_with_limits(reference, hypothesis, &NlpLimits::default())
}

/// Group consecutive monotonically `+1` increasing runs (length >= 2) in `worder`.
#[must_use]
pub fn find_increasing_sequences(worder: &[usize]) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    if worder.len() < 2 {
        return out;
    }
    let mut run = vec![worder[0]];
    for &x in &worder[1..] {
        if run.last().copied().is_some_and(|prev| prev + 1 == x) {
            run.push(x);
        } else {
            if run.len() > 1 {
                out.push(run);
            }
            run = vec![x];
        }
    }
    if run.len() > 1 {
        out.push(run);
    }
    out
}

/// Compute Kendall's Tau rank correlation for `worder` (normalized to `[0.0, 1.0]` when `normalize` is `true`).
#[must_use]
pub fn kendall_tau(worder: &[usize], normalize: bool) -> f64 {
    let n = worder.len();
    let tau = if n < 2 {
        -1.0
    } else {
        let mut inc = 0u64;
        for i in 0..n {
            for j in (i + 1)..n {
                if worder[i] < worder[j] {
                    inc += 1;
                }
            }
        }
        let possible = ((n as f64) * ((n - 1) as f64)) / 2.0;
        2.0 * (inc as f64) / possible - 1.0
    };
    if normalize { (tau + 1.0) / 2.0 } else { tau }
}

/// Compute Spearman's Rho rank correlation for `worder` (normalized to `[0.0, 1.0]` when `normalize` is `true`).
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn spearman_rho(worder: &[usize], normalize: bool) -> Result<f64> {
    let n = worder.len();
    if n < 2 {
        return Err(NltkError::invalid_argument(
            "worder",
            "spearman_rho requires at least 2 aligned ranks",
        ));
    }
    let sum_d_sq: f64 = worder
        .iter()
        .enumerate()
        .map(|(i, &wi)| {
            let diff = (wi as f64) - (i as f64);
            diff * diff
        })
        .sum();
    let denom = choose(n + 1, 3)? as f64;
    let rho = 1.0 - sum_d_sq / denom;
    Ok(if normalize { (rho + 1.0) / 2.0 } else { rho })
}

// DD:DQ-116 — Implement sentence_ribes and corpus_ribes matching NLTK ribes_score.py.
/// Compute sentence-level RIBES score under explicit [`NlpLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn sentence_ribes_with_limits(
    references: &[&[&str]],
    hypothesis: &[&str],
    alpha: f64,
    beta: f64,
    limits: &NlpLimits,
) -> Result<f64> {
    limits.validate()?;
    if !alpha.is_finite() || alpha < 0.0 {
        return Err(NltkError::invalid_argument(
            "alpha",
            "RIBES alpha must be finite and non-negative",
        ));
    }
    if !beta.is_finite() || beta < 0.0 {
        return Err(NltkError::invalid_argument(
            "beta",
            "RIBES beta must be finite and non-negative",
        ));
    }
    if references.is_empty() || hypothesis.is_empty() {
        return Ok(0.0);
    }

    let mut best_ribes = -1.0_f64;
    for &reference in references {
        let worder = word_rank_alignment_with_limits(reference, hypothesis, limits)?;
        let nkt = kendall_tau(&worder, true);
        let bp = (1.0 - (reference.len() as f64) / (hypothesis.len() as f64))
            .exp()
            .min(1.0);
        let p1 = (worder.len() as f64) / (hypothesis.len() as f64);
        let score = nkt * p1.powf(alpha) * bp.powf(beta);
        if score > best_ribes {
            best_ribes = score;
        }
    }
    Ok(best_ribes)
}

/// Compute sentence-level RIBES score using default [`NlpLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
pub fn sentence_ribes(
    references: &[&[&str]],
    hypothesis: &[&str],
    alpha: f64,
    beta: f64,
) -> Result<f64> {
    sentence_ribes_with_limits(references, hypothesis, alpha, beta, &NlpLimits::default())
}

/// Compute macro-averaged corpus-level RIBES score using default [`NlpLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn corpus_ribes(
    list_of_references: &[Vec<Vec<String>>],
    hypotheses: &[Vec<String>],
    alpha: f64,
    beta: f64,
) -> Result<f64> {
    if list_of_references.len() != hypotheses.len() {
        return Err(NltkError::invalid_argument(
            "hypotheses",
            "the number of reference sets must match the number of hypotheses",
        ));
    }
    if hypotheses.is_empty() {
        return Ok(0.0);
    }
    let limits = NlpLimits::default();
    let mut sum = 0.0;
    for (refs, hyp) in list_of_references.iter().zip(hypotheses.iter()) {
        let ref_vecs: Vec<Vec<&str>> = refs
            .iter()
            .map(|r| r.iter().map(String::as_str).collect())
            .collect();
        let ref_slices: Vec<&[&str]> = ref_vecs.iter().map(Vec::as_slice).collect();
        let hyp_slice: Vec<&str> = hyp.iter().map(String::as_str).collect();
        sum += sentence_ribes_with_limits(&ref_slices, &hyp_slice, alpha, beta, &limits)?;
    }
    Ok(sum / (hypotheses.len() as f64))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn ribes_matches_nltk_doctest_golden_values() {
        let worder = word_rank_alignment(
            &[
                "he",
                "was",
                "interested",
                "in",
                "world",
                "history",
                "because",
                "he",
                "read",
                "the",
                "book",
            ],
            &[
                "he",
                "read",
                "the",
                "book",
                "because",
                "he",
                "was",
                "interested",
                "in",
                "world",
                "history",
            ],
        )
        .unwrap();
        assert_eq!(worder, vec![7, 8, 9, 10, 6, 0, 1, 2, 3, 4, 5]);
        assert!((kendall_tau(&worder, false) - (-0.236)).abs() < 1e-3);
        assert!((kendall_tau(&worder, true) - 0.382).abs() < 1e-3);
        assert!((spearman_rho(&worder, false).unwrap() - (-0.591)).abs() < 1e-3);
        assert!((spearman_rho(&worder, true).unwrap() - 0.205).abs() < 1e-3);

        let hyp1 = tok(
            "It is a guide to action which ensures that the military always obeys the commands of the party",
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
        let hyp2 = tok("he read the book because he was interested in world history");
        let ref2a = tok("he was interested in world history because he read the book");
        let cr = corpus_ribes(
            &[vec![ref1a, ref1b, ref1c], vec![ref2a]],
            &[hyp1, hyp2],
            DEFAULT_RIBES_ALPHA,
            DEFAULT_RIBES_BETA,
        )
        .unwrap();
        assert!((cr - 0.633).abs() < 1e-3, "got {cr}");
    }
}
