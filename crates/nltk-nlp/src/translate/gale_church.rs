//! Gale-Church (1993) length-based sentence alignment algorithm.
//!
//! Implemented in pure safe Rust using the built-in complementary error function (`erfcc`)
//! approximation without `scipy`, and bounded by `NlpLimits::max_alignment_sent_len`.

use std::collections::BTreeMap;

use nltk_resf_infra::{NltkError, Result};

use crate::limits::NlpLimits;

const LN_2: f64 = std::f64::consts::LN_2;

/// Complementary error function approximation matching NLTK's fallback `gale_church.erfcc`.
#[must_use]
pub fn erfcc(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = -1.26551223
        + t * (1.00002368
            + t * (0.37409196
                + t * (0.09678418
                    + t * (-0.18628806
                        + t * (0.27886807
                            + t * (-1.13520398
                                + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))));
    let r = t * (-z * z + poly).exp();
    if x >= 0.0 { r } else { 2.0 - r }
}

/// Standard normal CDF computed via [`erfcc`].
#[must_use]
pub fn norm_cdf(x: f64) -> f64 {
    1.0 - 0.5 * erfcc(x / std::f64::consts::SQRT_2)
}

/// Natural log of the standard normal survival function `ln(1 - CDF(x))`.
#[must_use]
pub fn norm_logsf(x: f64) -> f64 {
    let sf = 1.0 - norm_cdf(x);
    if sf <= 0.0 {
        f64::NEG_INFINITY
    } else {
        sf.ln()
    }
}

// DD:F-2 — Use Default + builder configuration for Gale-Church alignment parameters.
// DD:DQ-116 — Provide LanguageIndependent Gale-Church priors and variance parameters.
/// Language-independent length and bead prior parameters from Gale & Church (1993).
#[derive(Debug, Clone, PartialEq)]
pub struct LanguageIndependent {
    /// Bead prior probabilities keyed by `(source_count, target_count)`.
    pub priors: BTreeMap<(usize, usize), f64>,
    /// Mean target characters per source character (default `1.0`).
    pub average_characters: f64,
    /// Variance of character length difference per source character (default `6.8`).
    pub variance_characters: f64,
}

impl Default for LanguageIndependent {
    fn default() -> Self {
        let mut priors = BTreeMap::new();
        priors.insert((1, 0), 0.0099);
        priors.insert((0, 1), 0.0099);
        priors.insert((1, 1), 0.89);
        priors.insert((2, 1), 0.089);
        priors.insert((1, 2), 0.089);
        priors.insert((2, 2), 0.011);
        Self {
            priors,
            average_characters: 1.0,
            variance_characters: 6.8,
        }
    }
}

impl LanguageIndependent {
    /// Create default Gale-Church parameters.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn validate(&self) -> Result<()> {
        if !self.average_characters.is_finite() || self.average_characters <= 0.0 {
            return Err(NltkError::invalid_argument(
                "average_characters",
                "average_characters must be finite and positive",
            ));
        }
        if !self.variance_characters.is_finite() || self.variance_characters <= 0.0 {
            return Err(NltkError::invalid_argument(
                "variance_characters",
                "variance_characters must be finite and positive",
            ));
        }
        if self.priors.is_empty() {
            return Err(NltkError::invalid_argument(
                "priors",
                "Gale-Church priors must not be empty",
            ));
        }
        for (&(s, t), &p) in &self.priors {
            if !p.is_finite() || p <= 0.0 || (s == 0 && t == 0) {
                return Err(NltkError::invalid_argument(
                    "priors",
                    format!("invalid Gale-Church prior ({s}, {t}) -> {p}"),
                ));
            }
        }
        Ok(())
    }
}

/// Trace alignment sentence index pairs back from the DP `backlinks` table.
#[must_use]
pub fn trace(
    backlinks: &BTreeMap<(usize, usize), Option<(usize, usize)>>,
    source_sents_lens: &[usize],
    target_sents_lens: &[usize],
) -> Vec<(usize, usize)> {
    let mut links = Vec::new();
    let mut pos = (source_sents_lens.len(), target_sents_lens.len());
    while pos != (0, 0) {
        let Some(Some((s, t))) = backlinks.get(&pos).copied() else {
            if pos.0 == 0 || pos.1 == 0 {
                break;
            }
            pos = (pos.0 - 1, pos.1 - 1);
            continue;
        };
        if s > pos.0 || t > pos.1 || (s == 0 && t == 0) {
            break;
        }
        for i in 0..s {
            for j in 0..t {
                links.push((pos.0 - i - 1, pos.1 - j - 1));
            }
        }
        pos = (pos.0 - s, pos.1 - t);
    }
    links.reverse();
    links
}

/// Compute the negative log alignment cost of bead `alignment = (s, t)` ending at `(i, j)`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn align_log_prob(
    i: usize,
    j: usize,
    source_sents: &[usize],
    target_sents: &[usize],
    alignment: (usize, usize),
    params: &LanguageIndependent,
) -> Result<f64> {
    let prior = params.priors.get(&alignment).copied().ok_or_else(|| {
        NltkError::invalid_argument(
            "alignment",
            format!("unknown Gale-Church bead type {alignment:?}"),
        )
    })?;
    let l_s: f64 = (0..alignment.0)
        .map(|off| source_sents[i - off - 1] as f64)
        .sum();
    let l_t: f64 = (0..alignment.1)
        .map(|off| target_sents[j - off - 1] as f64)
        .sum();
    let m = (l_s + l_t / params.average_characters) / 2.0;
    let denom = (m * params.variance_characters).sqrt();
    if denom == 0.0 {
        return Ok(f64::NEG_INFINITY);
    }
    let delta = (l_s * params.average_characters - l_t) / denom;
    Ok(-(LN_2 + norm_logsf(delta.abs()) + prior.ln()))
}

// DD:DQ-112 — Enforce NlpLimits::max_alignment_sent_len in Gale-Church DP alignment (CWE-407/400).
// DD:DQ-116 — Align sentence lengths within a block using Gale-Church dynamic programming.
/// Align two blocks of sentence character lengths under explicit [`NlpLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn align_blocks_with_limits(
    source_sents_lens: &[usize],
    target_sents_lens: &[usize],
    params: &LanguageIndependent,
    limits: &NlpLimits,
) -> Result<Vec<(usize, usize)>> {
    limits.validate()?;
    params.validate()?;
    let longest = source_sents_lens.len().max(target_sents_lens.len());
    if longest > limits.max_alignment_sent_len {
        return Err(NltkError::invalid_argument(
            "source_sents_lens",
            format!(
                "Gale-Church block length {longest} exceeds max_alignment_sent_len {}",
                limits.max_alignment_sent_len
            ),
        ));
    }

    let alignment_types: Vec<(usize, usize)> = params.priors.keys().copied().collect();
    let n = source_sents_lens.len();
    let m = target_sents_lens.len();

    let mut d: Vec<Vec<f64>> = vec![vec![0.0; m + 1]; n + 1];
    let mut backlinks: BTreeMap<(usize, usize), Option<(usize, usize)>> = BTreeMap::new();

    for i in 0..=n {
        for j in 0..=m {
            let mut min_dist = f64::INFINITY;
            let mut min_align: Option<(usize, usize)> = None;
            for &a in &alignment_types {
                if a.0 > i || a.1 > j {
                    continue;
                }
                let prev_i = i - a.0;
                let prev_j = j - a.1;
                let cost = align_log_prob(i, j, source_sents_lens, target_sents_lens, a, params)?;
                let p = d[prev_i][prev_j] + cost;
                if p < min_dist {
                    min_dist = p;
                    min_align = Some(a);
                }
            }
            if min_dist.is_infinite() && min_dist.is_sign_positive() {
                min_dist = 0.0;
            }
            backlinks.insert((i, j), min_align);
            d[i][j] = min_dist;
        }
    }

    Ok(trace(&backlinks, source_sents_lens, target_sents_lens))
}

/// Align two blocks of sentence character lengths using default [`NlpLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
pub fn align_blocks(
    source_sents_lens: &[usize],
    target_sents_lens: &[usize],
    params: &LanguageIndependent,
) -> Result<Vec<(usize, usize)>> {
    align_blocks_with_limits(
        source_sents_lens,
        target_sents_lens,
        params,
        &NlpLimits::default(),
    )
}

/// Align multiple parallel blocks of sentence lengths without crossing block boundaries.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
pub fn align_texts(
    source_blocks: &[Vec<usize>],
    target_blocks: &[Vec<usize>],
    params: &LanguageIndependent,
) -> Result<Vec<Vec<(usize, usize)>>> {
    if source_blocks.len() != target_blocks.len() {
        return Err(NltkError::invalid_argument(
            "target_blocks",
            "source and target texts do not have the same number of blocks",
        ));
    }
    source_blocks
        .iter()
        .zip(target_blocks.iter())
        .map(|(sb, tb)| align_blocks(sb, tb, params))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gale_church_matches_nltk_doctests() {
        let p = LanguageIndependent::default();
        assert_eq!(
            align_blocks(&[5, 5, 5], &[7, 7, 7], &p).unwrap(),
            vec![(0, 0), (1, 1), (2, 2)]
        );
        assert_eq!(
            align_blocks(&[10, 5, 5], &[12, 20], &p).unwrap(),
            vec![(0, 0), (1, 1), (2, 1)]
        );
        assert_eq!(
            align_blocks(&[12, 20], &[10, 5, 5], &p).unwrap(),
            vec![(0, 0), (1, 1), (1, 2)]
        );
        assert_eq!(
            align_blocks(&[10, 2, 10, 10, 2, 10], &[12, 3, 20, 3, 12], &p).unwrap(),
            vec![(0, 0), (1, 1), (2, 2), (3, 2), (4, 3), (5, 4)]
        );
    }
}
