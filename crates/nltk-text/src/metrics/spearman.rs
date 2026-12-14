//! Spearman rank correlation and ranking helpers for comparing collocation lists.

use std::collections::BTreeMap;

use nltk_resf_infra::{NltkError, Result};

/// Default score tie tolerance (`1e-15`) used by [`ranks_from_scores`].
// DD:DQ-65 — Named default rank_gap matching nltk.metrics.spearman.
pub const DEFAULT_RANK_GAP: f64 = 1e-15;

/// Compute the Spearman rank correlation coefficient between two rankings.
///
/// Only keys present in both rankings are compared; returns `0.0` when fewer than
/// 2 shared keys exist (matching upstream `ZeroDivisionError` fallback).
// DD:F-3 — Deterministic BTreeMap lookup for rank comparison.
// DD:DQ-65 — Pure-Rust spearman_correlation matching nltk.metrics.spearman.
#[must_use]
pub fn spearman_correlation<T: Ord>(
    ranks1: &BTreeMap<T, usize>,
    ranks2: &BTreeMap<T, usize>,
) -> f64 {
    let mut n = 0usize;
    let mut sum_sq = 0.0_f64;
    for (k, &r1) in ranks1 {
        if let Some(&r2) = ranks2.get(k) {
            let d = r1 as f64 - r2 as f64;
            sum_sq += d * d;
            n += 1;
        }
    }
    if n < 2 {
        return 0.0;
    }
    let nf = n as f64;
    1.0 - (6.0 * sum_sq / (nf * (nf * nf - 1.0)))
}

/// Assign strictly increasing zero-based ranks `(item, index)` to a sequence.
// DD:DQ-65 — Pure-Rust ranks_from_sequence matching nltk.metrics.spearman.
#[must_use]
pub fn ranks_from_sequence<T: Ord + Clone>(seq: &[T]) -> BTreeMap<T, usize> {
    let mut out = BTreeMap::new();
    for (i, item) in seq.iter().enumerate() {
        out.insert(item.clone(), i);
    }
    out
}

/// Assign ranks to a pre-sorted `(item, score)` sequence, tying consecutive items
/// whose score difference is `<= rank_gap`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
// DD:DQ-60 — Reject non-finite or negative rank_gap and non-finite scores.
// DD:DQ-65 — Pure-Rust ranks_from_scores matching nltk.metrics.spearman.
pub fn ranks_from_scores<T: Ord + Clone>(
    scores: &[(T, f64)],
    rank_gap: f64,
) -> Result<BTreeMap<T, usize>> {
    if !rank_gap.is_finite() || rank_gap < 0.0 {
        return Err(NltkError::invalid_argument(
            "rank_gap",
            "ranks_from_scores rank_gap must be finite and non-negative",
        ));
    }
    let mut out = BTreeMap::new();
    let mut prev_score: Option<f64> = None;
    let mut rank = 0usize;

    for (i, (key, score)) in scores.iter().enumerate() {
        if !score.is_finite() {
            return Err(NltkError::invalid_argument(
                "scores",
                "ranks_from_scores requires finite score values",
            ));
        }
        if let Some(prev) = prev_score
            && (score - prev).abs() > rank_gap
        {
            rank = i;
        }
        out.insert(key.clone(), rank);
        prev_score = Some(*score);
    }

    Ok(out)
}
