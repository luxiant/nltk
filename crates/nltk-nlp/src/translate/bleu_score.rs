//! BLEU (Bilingual Evaluation Understudy) score (Papineni et al., 2002) with
//! Chen & Cherry (2014) smoothing methods `method0`–`method7` and custom smoothing closures.

use std::collections::BTreeMap;

use nltk_resf_infra::{NltkError, Result};

use crate::limits::NlpLimits;

/// Default BLEU-4 uniform n-gram weights `(0.25, 0.25, 0.25, 0.25)`.
pub const DEFAULT_BLEU_WEIGHTS: [f64; 4] = [0.25, 0.25, 0.25, 0.25];

/// Default epsilon for Chen & Cherry smoothing `method1`.
pub const DEFAULT_BLEU_SMOOTH_EPSILON: f64 = 0.1;

/// Default `alpha` for Chen & Cherry smoothing `method6`.
pub const DEFAULT_BLEU_SMOOTH_ALPHA: usize = 5;

/// Default `k` for Chen & Cherry smoothing `method4` and `method7`.
pub const DEFAULT_BLEU_SMOOTH_K: usize = 5;

/// Unnormalized precision fraction `(numerator, denominator)` matching Python NLTK's
/// `Fraction(..., _normalize=False)` so corpus-level counts accumulate without reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrecisionFraction {
    /// Clipped matching n-gram count.
    pub numerator: usize,
    /// Total candidate n-gram count (minimum 1 to prevent division by zero).
    pub denominator: usize,
}

impl PrecisionFraction {
    /// Construct a new [`PrecisionFraction`], enforcing `denominator >= 1`.
    #[must_use]
    pub fn new(numerator: usize, denominator: usize) -> Self {
        Self {
            numerator,
            denominator: denominator.max(1),
        }
    }

    /// Convert this fraction to an `f64` ratio.
    #[must_use]
    pub fn as_f64(self) -> f64 {
        (self.numerator as f64) / (self.denominator as f64)
    }
}

// DD:DQ-16 — Mark extensible public smoothing enum as #[non_exhaustive].
// DD:DQ-116 — Expose Chen & Cherry (2014) BLEU smoothing methods 0–7 as a typed enum.
/// Chen & Cherry (2014) smoothing techniques for sentence- and corpus-level BLEU.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum BleuSmoothing {
    /// Method 0: No smoothing (zero-count precisions replaced by `f64::MIN_POSITIVE`, no warnings).
    #[default]
    Method0,
    /// Method 1: Add `epsilon` to zero-count numerators (`(num + epsilon) / den`).
    Method1 {
        /// Smoothing constant added to zero numerators (default `0.1`).
        epsilon: f64,
    },
    /// Method 2: Add 1 to numerator and denominator for n-gram orders `n >= 2` (Lin & Och, 2004).
    Method2,
    /// Method 3: NIST geometric sequence smoothing `1 / (2^k * den)` for zero-count orders.
    Method3,
    /// Method 4: Length-scaled geometric smoothing `1 / ((2^k * K / ln(hyp_len)) * den)`.
    Method4 {
        /// Scaling constant `K` (default `5`).
        k: usize,
    },
    /// Method 5: Recursive 3-order average across `n - 1`, `n`, and `n + 1`.
    Method5,
    /// Method 6: Interpolation with geometric-ratio prior (Gao & He, 2013); requires non-zero `p_2`.
    Method6 {
        /// Interpolation weight `alpha` (default `5`).
        alpha: usize,
    },
    /// Method 7: Composition of Method 4 followed by Method 5.
    Method7 {
        /// Scaling constant `K` passed to Method 4 (default `5`).
        k: usize,
    },
}

impl BleuSmoothing {
    /// Convenience constructor for [`BleuSmoothing::Method1`] with default `epsilon = 0.1`.
    #[must_use]
    pub fn method1() -> Self {
        Self::Method1 {
            epsilon: DEFAULT_BLEU_SMOOTH_EPSILON,
        }
    }

    /// Convenience constructor for [`BleuSmoothing::Method4`] with default `k = 5`.
    #[must_use]
    pub fn method4() -> Self {
        Self::Method4 {
            k: DEFAULT_BLEU_SMOOTH_K,
        }
    }

    /// Convenience constructor for [`BleuSmoothing::Method6`] with default `alpha = 5`.
    #[must_use]
    pub fn method6() -> Self {
        Self::Method6 {
            alpha: DEFAULT_BLEU_SMOOTH_ALPHA,
        }
    }

    /// Convenience constructor for [`BleuSmoothing::Method7`] with default `k = 5`.
    #[must_use]
    pub fn method7() -> Self {
        Self::Method7 {
            k: DEFAULT_BLEU_SMOOTH_K,
        }
    }

    /// Apply this smoothing technique to unnormalized precision fractions `p_n`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn apply(
        &self,
        p_n: &[PrecisionFraction],
        references: &[Vec<String>],
        hypothesis: &[String],
        hyp_len: usize,
        limits: &NlpLimits,
    ) -> Result<Vec<f64>> {
        match *self {
            Self::Method0 => Ok(p_n
                .iter()
                .map(|pf| {
                    if pf.numerator != 0 {
                        pf.as_f64()
                    } else {
                        f64::MIN_POSITIVE
                    }
                })
                .collect()),
            Self::Method1 { epsilon } => {
                if !epsilon.is_finite() || epsilon < 0.0 {
                    return Err(NltkError::invalid_argument(
                        "epsilon",
                        "BLEU method1 epsilon must be finite and non-negative",
                    ));
                }
                Ok(p_n
                    .iter()
                    .map(|pf| {
                        if pf.numerator == 0 {
                            ((pf.numerator as f64) + epsilon) / (pf.denominator as f64)
                        } else {
                            pf.as_f64()
                        }
                    })
                    .collect())
            }
            Self::Method2 => Ok(p_n
                .iter()
                .enumerate()
                .map(|(i, pf)| {
                    if i == 0 {
                        pf.as_f64()
                    } else {
                        ((pf.numerator + 1) as f64) / ((pf.denominator + 1) as f64)
                    }
                })
                .collect()),
            Self::Method3 => {
                let mut incvnt: u32 = 1;
                let mut out = Vec::with_capacity(p_n.len());
                for pf in p_n {
                    if pf.numerator == 0 {
                        let scale = 2.0_f64.powi(incvnt as i32);
                        out.push(1.0 / (scale * (pf.denominator as f64)));
                        incvnt = incvnt.saturating_add(1);
                    } else {
                        out.push(pf.as_f64());
                    }
                }
                Ok(out)
            }
            Self::Method4 { k } => {
                if k == 0 {
                    return Err(NltkError::invalid_argument(
                        "k",
                        "BLEU method4 k must be positive",
                    ));
                }
                let eff_hyp_len = if hyp_len > 0 {
                    hyp_len
                } else {
                    hypothesis.len()
                };
                let mut incvnt: u32 = 1;
                let mut out = Vec::with_capacity(p_n.len());
                for pf in p_n {
                    if pf.numerator == 0 && eff_hyp_len > 1 {
                        let denom_inner =
                            2.0_f64.powi(incvnt as i32) * (k as f64) / (eff_hyp_len as f64).ln();
                        let numer = 1.0 / denom_inner;
                        out.push(numer / (pf.denominator as f64));
                        incvnt = incvnt.saturating_add(1);
                    } else {
                        out.push(pf.as_f64());
                    }
                }
                Ok(out)
            }
            Self::Method5 => {
                let mut values: Vec<f64> = p_n.iter().map(|pf| pf.as_f64()).collect();
                Self::apply_method5_on_floats(&mut values, references, hypothesis, limits)?;
                Ok(values)
            }
            Self::Method6 { alpha } => {
                if p_n.len() < 3 || p_n[2].numerator == 0 {
                    return Err(NltkError::invalid_argument(
                        "p_n",
                        "BLEU method6 requires at least 3 n-gram orders with non-zero precision at index 2",
                    ));
                }
                let mut out: Vec<f64> = p_n.iter().map(|pf| pf.as_f64()).collect();
                let alpha_f = alpha as f64;
                for i in 2..p_n.len() {
                    let pi0 = if out[i - 2] == 0.0 {
                        0.0
                    } else {
                        (out[i - 1] * out[i - 1]) / out[i - 2]
                    };
                    let m = p_n[i].numerator as f64;
                    let order = i + 1;
                    let l = hypothesis.len().saturating_sub(order - 1) as f64;
                    out[i] = (m + alpha_f * pi0) / (l + alpha_f);
                }
                Ok(out)
            }
            Self::Method7 { k } => {
                let mut values =
                    Self::Method4 { k }.apply(p_n, references, hypothesis, hyp_len, limits)?;
                Self::apply_method5_on_floats(&mut values, references, hypothesis, limits)?;
                Ok(values)
            }
        }
    }

    fn apply_method5_on_floats(
        values: &mut [f64],
        references: &[Vec<String>],
        hypothesis: &[String],
        limits: &NlpLimits,
    ) -> Result<()> {
        if values.is_empty() {
            return Ok(());
        }
        let next_order = values.len() + 1;
        let p_extra = modified_precision_with_limits(references, hypothesis, next_order, limits)?;
        let mut extended = values.to_vec();
        extended.push(p_extra.as_f64());

        let mut prev_m = values[0] + 1.0;
        for i in 0..values.len() {
            let smoothed = (prev_m + values[i] + extended[i + 1]) / 3.0;
            values[i] = smoothed;
            prev_m = smoothed;
        }
        Ok(())
    }
}

fn count_ngrams_bounded<'a>(
    tokens: &'a [String],
    n: usize,
    limit: usize,
) -> Result<BTreeMap<&'a [String], usize>> {
    let mut counts: BTreeMap<&'a [String], usize> = BTreeMap::new();
    if n == 0 || tokens.len() < n {
        return Ok(counts);
    }
    for window in tokens.windows(n) {
        if !counts.contains_key(window) && counts.len() >= limit {
            return Err(NltkError::invalid_argument(
                "max_translate_ngrams",
                format!("distinct n-gram count exceeds max_translate_ngrams limit {limit}"),
            ));
        }
        *counts.entry(window).or_insert(0) += 1;
    }
    Ok(counts)
}

// DD:DQ-116 — Compute clipped modified n-gram precision returning unnormalized PrecisionFraction.
/// Compute clipped modified `n`-gram precision between `references` and `hypothesis`
/// under explicit [`NlpLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn modified_precision_with_limits(
    references: &[Vec<String>],
    hypothesis: &[String],
    n: usize,
    limits: &NlpLimits,
) -> Result<PrecisionFraction> {
    limits.validate()?;
    if n == 0 {
        return Err(NltkError::invalid_argument(
            "n",
            "n-gram order must be at least 1",
        ));
    }
    let hyp_counts = count_ngrams_bounded(hypothesis, n, limits.max_translate_ngrams)?;
    let mut max_counts: BTreeMap<&[String], usize> = BTreeMap::new();
    for reference in references {
        let ref_counts = count_ngrams_bounded(reference, n, limits.max_translate_ngrams)?;
        for &ngram in hyp_counts.keys() {
            let rc = ref_counts.get(ngram).copied().unwrap_or(0);
            let entry = max_counts.entry(ngram).or_insert(0);
            if rc > *entry {
                *entry = rc;
            }
        }
    }

    let mut numerator = 0usize;
    let mut denominator = 0usize;
    for (ngram, &count) in &hyp_counts {
        denominator += count;
        let max_c = max_counts.get(ngram).copied().unwrap_or(0);
        numerator += count.min(max_c);
    }
    Ok(PrecisionFraction::new(numerator, denominator.max(1)))
}

/// Compute clipped modified `n`-gram precision using default [`NlpLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
pub fn modified_precision(
    references: &[Vec<String>],
    hypothesis: &[String],
    n: usize,
) -> Result<PrecisionFraction> {
    modified_precision_with_limits(references, hypothesis, n, &NlpLimits::default())
}

/// Find the reference length closest to `hyp_len`, breaking distance ties toward the shorter reference.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
pub fn closest_ref_length(references: &[Vec<String>], hyp_len: usize) -> Result<usize> {
    references
        .iter()
        .map(Vec::len)
        .min_by_key(|&ref_len| (ref_len.abs_diff(hyp_len), ref_len))
        .ok_or_else(|| {
            NltkError::invalid_argument(
                "references",
                "at least one reference sentence is required for BLEU",
            )
        })
}

/// Compute BLEU brevity penalty given `closest_ref_len` and `hyp_len`.
#[must_use]
pub fn brevity_penalty(closest_ref_len: usize, hyp_len: usize) -> f64 {
    if hyp_len > closest_ref_len {
        1.0
    } else if hyp_len == 0 {
        0.0
    } else {
        (1.0 - (closest_ref_len as f64) / (hyp_len as f64)).exp()
    }
}

fn validate_weights(weights: &[f64]) -> Result<()> {
    if weights.is_empty() {
        return Err(NltkError::invalid_argument(
            "weights",
            "BLEU weights must not be empty",
        ));
    }
    for &w in weights {
        if !w.is_finite() || w < 0.0 {
            return Err(NltkError::invalid_argument(
                "weights",
                format!("BLEU weight must be finite and non-negative, got {w}"),
            ));
        }
    }
    Ok(())
}

// DD:DQ-116 — Support corpus-level BLEU with custom smoothing closures as well as BleuSmoothing enum.
/// Compute corpus-level BLEU using a caller-supplied smoothing closure and explicit [`NlpLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur, or propagates underlying [`NltkError`]
/// failures.
pub fn corpus_bleu_with_smoothing_fn<F>(
    list_of_references: &[Vec<Vec<String>>],
    hypotheses: &[Vec<String>],
    weights: &[f64],
    mut smoothing_fn: F,
    auto_reweigh: bool,
    limits: &NlpLimits,
) -> Result<f64>
where
    F: FnMut(&[PrecisionFraction], &[Vec<String>], &[String], usize) -> Result<Vec<f64>>,
{
    limits.validate()?;
    validate_weights(weights)?;
    if list_of_references.len() != hypotheses.len() {
        return Err(NltkError::invalid_argument(
            "hypotheses",
            "the number of hypotheses and reference sets must be equal",
        ));
    }
    if hypotheses.is_empty() {
        return Ok(0.0);
    }

    let max_n = weights.len();
    let mut p_numerators = vec![0usize; max_n];
    let mut p_denominators = vec![0usize; max_n];
    let mut hyp_lengths = 0usize;
    let mut ref_lengths = 0usize;

    let mut last_refs: &[Vec<String>] = &[];
    let mut last_hyp: &[String] = &[];

    for (references, hypothesis) in list_of_references.iter().zip(hypotheses.iter()) {
        for i in 1..=max_n {
            let p_i = modified_precision_with_limits(references, hypothesis, i, limits)?;
            p_numerators[i - 1] += p_i.numerator;
            p_denominators[i - 1] += p_i.denominator;
        }
        let hyp_len = hypothesis.len();
        hyp_lengths += hyp_len;
        ref_lengths += closest_ref_length(references, hyp_len)?;
        last_refs = references;
        last_hyp = hypothesis;
    }

    let bp = brevity_penalty(ref_lengths, hyp_lengths);
    if p_numerators[0] == 0 {
        return Ok(0.0);
    }

    let p_n: Vec<PrecisionFraction> = (0..max_n)
        .map(|i| PrecisionFraction::new(p_numerators[i], p_denominators[i]))
        .collect();
    let smoothed = smoothing_fn(&p_n, last_refs, last_hyp, hyp_lengths)?;
    if smoothed.len() < weights.len() {
        return Err(NltkError::domain(
            "translate",
            "BLEU smoothing function returned fewer precision scores than weight orders",
        ));
    }

    let effective_weights: Vec<f64> =
        if auto_reweigh && hyp_lengths > 0 && hyp_lengths < 4 && weights == DEFAULT_BLEU_WEIGHTS {
            vec![1.0 / (hyp_lengths as f64); hyp_lengths]
        } else {
            weights.to_vec()
        };

    let mut log_sum = 0.0;
    for (&w_i, &p_i) in effective_weights.iter().zip(smoothed.iter()) {
        if !p_i.is_finite() {
            return Err(NltkError::domain(
                "translate",
                "BLEU smoothing function produced a non-finite precision score",
            ));
        }
        if p_i > 0.0 {
            log_sum += w_i * p_i.ln();
        }
    }
    Ok(bp * log_sum.exp())
}

/// Compute corpus-level BLEU with [`BleuSmoothing`] and default [`NlpLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur.
pub fn corpus_bleu(
    list_of_references: &[Vec<Vec<String>>],
    hypotheses: &[Vec<String>],
    weights: &[f64],
    smoothing: Option<BleuSmoothing>,
    auto_reweigh: bool,
) -> Result<f64> {
    let smooth = smoothing.unwrap_or_default();
    let limits = NlpLimits::default();
    corpus_bleu_with_smoothing_fn(
        list_of_references,
        hypotheses,
        weights,
        |p_n, refs, hyp, hyp_len| smooth.apply(p_n, refs, hyp, hyp_len, &limits),
        auto_reweigh,
        &limits,
    )
}

/// Compute sentence-level BLEU with [`BleuSmoothing`] and default [`NlpLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur.
pub fn sentence_bleu(
    references: &[Vec<String>],
    hypothesis: &[String],
    weights: &[f64],
    smoothing: Option<BleuSmoothing>,
    auto_reweigh: bool,
) -> Result<f64> {
    corpus_bleu(
        std::slice::from_ref(&references.to_vec()),
        std::slice::from_ref(&hypothesis.to_vec()),
        weights,
        smoothing,
        auto_reweigh,
    )
}

/// Compute sentence-level BLEU with a caller-supplied smoothing closure.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur.
pub fn sentence_bleu_with_smoothing_fn<F>(
    references: &[Vec<String>],
    hypothesis: &[String],
    weights: &[f64],
    smoothing_fn: F,
    auto_reweigh: bool,
) -> Result<f64>
where
    F: FnMut(&[PrecisionFraction], &[Vec<String>], &[String], usize) -> Result<Vec<f64>>,
{
    let refs_corpus = [references.to_vec()];
    let hyps_corpus = [hypothesis.to_vec()];
    corpus_bleu_with_smoothing_fn(
        &refs_corpus,
        &hyps_corpus,
        weights,
        smoothing_fn,
        auto_reweigh,
        &NlpLimits::default(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn bleu_matches_nltk_doctest_golden_values_and_all_smoothing_methods() {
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
        let refs = vec![ref1.clone(), ref2.clone(), ref3.clone()];

        let s1 = sentence_bleu(&refs, &hyp1, &DEFAULT_BLEU_WEIGHTS, None, false).unwrap();
        assert!((s1 - 0.5045666840058485).abs() < 1e-4);

        let s2 = sentence_bleu(&refs, &hyp2, &DEFAULT_BLEU_WEIGHTS, None, false).unwrap();
        assert!(s2.abs() < 1e-12);

        let s2_m1 = sentence_bleu(
            &refs,
            &hyp2,
            &DEFAULT_BLEU_WEIGHTS,
            Some(BleuSmoothing::method1()),
            false,
        )
        .unwrap();
        assert!((s2_m1 - 0.0370).abs() < 1e-3);

        // Chen & Cherry methods 0..=7 on single reference.
        let single_ref = vec![ref1.clone()];
        let expected = [
            (BleuSmoothing::Method0, 0.4118),
            (BleuSmoothing::method1(), 0.4118),
            (BleuSmoothing::Method2, 0.4452),
            (BleuSmoothing::Method3, 0.4118),
            (BleuSmoothing::method4(), 0.4118),
            (BleuSmoothing::Method5, 0.4905),
            (BleuSmoothing::method6(), 0.4135),
            (BleuSmoothing::method7(), 0.4905),
        ];
        for (method, exp) in expected {
            let score = sentence_bleu(
                &single_ref,
                &hyp1,
                &DEFAULT_BLEU_WEIGHTS,
                Some(method),
                false,
            )
            .unwrap();
            assert!(
                (score - exp).abs() < 1e-3,
                "method {method:?}: got {score}, exp {exp}"
            );
        }

        // Corpus BLEU doctest.
        let hyp_b = tok("he read the book because he was interested in world history");
        let ref_b = tok("he was interested in world history because he read the book");
        let cb = corpus_bleu(
            &[refs, vec![ref_b]],
            &[hyp1, hyp_b],
            &DEFAULT_BLEU_WEIGHTS,
            None,
            false,
        )
        .unwrap();
        assert!((cb - 0.5920).abs() < 1e-3);
    }
}
