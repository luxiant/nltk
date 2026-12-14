//! Classification evaluation scores and deterministic seeded approximate randomization.

use std::collections::BTreeSet;

use nltk_resf_core::probability::ProbDistI;
use nltk_resf_infra::{NltkError, Result};

/// Maximum number of shuffles accepted by [`approxrand`] to prevent CPU exhaustion.
// DD:DQ-60 — Named upper bound for Monte Carlo permutation shuffles.
// DD:DQ-64 — Bound approxrand iterations deterministically.
pub const MAX_APPROXRAND_SHUFFLES: usize = 1_000_000;

/// Compute the fraction of positions where `reference[i] == test[i]`.
///
/// Rejects unequal lengths or empty slices with [`NltkError::InvalidArgument`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
// DD:DQ-64 — Implement accuracy with explicit empty and length-mismatch validation.
pub fn accuracy<T: PartialEq>(reference: &[T], test: &[T]) -> Result<f64> {
    if reference.len() != test.len() {
        return Err(NltkError::invalid_argument(
            "reference/test",
            format!(
                "lists must have the same length ({} != {})",
                reference.len(),
                test.len()
            ),
        ));
    }
    if reference.is_empty() {
        return Err(NltkError::invalid_argument(
            "reference/test",
            "accuracy requires non-empty slices",
        ));
    }
    let matches = reference
        .iter()
        .zip(test.iter())
        .filter(|(r, t)| r == t)
        .count();
    Ok(matches as f64 / reference.len() as f64)
}

/// Compute set precision `|reference ∩ test| / |test|`, returning `Ok(None)` if `test` is empty.
///
/// # Errors
///
/// Returns an [`NltkError`] if input validation, configured limits, or delegated operations fail.
// DD:DQ-64 — Return Result<Option<f64>> on empty denominator instead of NaN or silent zero.
pub fn precision<T: Ord>(reference: &BTreeSet<T>, test: &BTreeSet<T>) -> Result<Option<f64>> {
    if test.is_empty() {
        return Ok(None);
    }
    let inter = reference.intersection(test).count();
    Ok(Some(inter as f64 / test.len() as f64))
}

/// Compute set recall `|reference ∩ test| / |reference|`, returning `Ok(None)` if `reference` is empty.
///
/// # Errors
///
/// Returns an [`NltkError`] if input validation, configured limits, or delegated operations fail.
// DD:DQ-64 — Return Result<Option<f64>> on empty denominator.
pub fn recall<T: Ord>(reference: &BTreeSet<T>, test: &BTreeSet<T>) -> Result<Option<f64>> {
    if reference.is_empty() {
        return Ok(None);
    }
    let inter = reference.intersection(test).count();
    Ok(Some(inter as f64 / reference.len() as f64))
}

/// Compute the weighted harmonic mean `1 / (alpha / p + (1 - alpha) / r)` of precision and recall.
///
/// Rejects non-finite or out-of-range `alpha` (outside `[0.0, 1.0]`), returns `Ok(None)` if either
/// set is empty, and returns `Ok(Some(0.0))` when precision or recall is `0.0`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
// DD:DQ-64 — Implement f_measure with alpha validation and Result<Option<f64>> return contract.
pub fn f_measure<T: Ord>(
    reference: &BTreeSet<T>,
    test: &BTreeSet<T>,
    alpha: f64,
) -> Result<Option<f64>> {
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(NltkError::invalid_argument(
            "alpha",
            "f_measure alpha must be finite and within [0.0, 1.0]",
        ));
    }
    let Some(p) = precision(reference, test)? else {
        return Ok(None);
    };
    let Some(r) = recall(reference, test)? else {
        return Ok(None);
    };
    if p == 0.0 || r == 0.0 {
        return Ok(Some(0.0));
    }
    Ok(Some(1.0 / (alpha / p + (1.0 - alpha) / r)))
}

/// Compute the average base-2 log-likelihood `mean(dist.logprob(val))` across aligned slices.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur.
// DD:DQ-64 — Implement scores::log_likelihood over ProbDistI slices without root name collision.
pub fn log_likelihood<T: Ord, D: ProbDistI<T> + ?Sized>(
    reference: &[T],
    test: &[&D],
) -> Result<f64> {
    if reference.len() != test.len() {
        return Err(NltkError::invalid_argument(
            "reference/test",
            format!(
                "lists must have the same length ({} != {})",
                reference.len(),
                test.len()
            ),
        ));
    }
    if reference.is_empty() {
        return Err(NltkError::invalid_argument(
            "reference/test",
            "log_likelihood requires non-empty slices",
        ));
    }
    let mut total = 0.0_f64;
    for (val, dist) in reference.iter().zip(test.iter()) {
        let lp = dist.logprob(val);
        if !lp.is_finite() {
            return Err(NltkError::domain(
                "metrics",
                "log_likelihood encountered a non-finite log probability",
            ));
        }
        total += lp;
    }
    Ok(total / reference.len() as f64)
}

/// Result returned by [`approxrand`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ApproxRandResult {
    /// Approximate significance level `(exceed_count + 1) / (shuffles + 1)`.
    pub significance: f64,
    /// Number of shuffles whose pseudo-statistic was `>= actual_stat`.
    pub exceed_count: usize,
    /// Effective number of shuffles executed (capped at `(len(a) + len(b))!`).
    pub shuffles: usize,
}

/// Deterministic SplitMix64 PRNG avoiding any global mutable RNG state.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

fn saturating_factorial(n: usize) -> usize {
    let mut acc = 1usize;
    for k in 2..=n {
        acc = acc.saturating_mul(k);
        if acc == usize::MAX {
            break;
        }
    }
    acc
}

/// Approximate randomization significance test using a deterministic caller-provided `seed`.
///
/// Computes `actual_stat = |statistic(a) - statistic(b)|` and evaluates `shuffles` random
/// permutations of the combined pool using a pure-Rust SplitMix64 Fisher-Yates shuffle.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur.
// DD:F-3 — Eliminate global RNG state via explicit seed: u64 and pure-Rust SplitMix64 PRNG.
// DD:DQ-64 — Implement deterministic seeded approxrand with shuffle upper bound.
pub fn approxrand<F>(
    a: &[f64],
    b: &[f64],
    shuffles: usize,
    seed: u64,
    statistic: F,
) -> Result<ApproxRandResult>
where
    F: Fn(&[f64]) -> f64,
{
    if a.is_empty() || b.is_empty() {
        return Err(NltkError::invalid_argument(
            "a/b",
            "approxrand requires non-empty slices",
        ));
    }
    if shuffles == 0 || shuffles > MAX_APPROXRAND_SHUFFLES {
        return Err(NltkError::invalid_argument(
            "shuffles",
            format!("shuffles must be within 1..={MAX_APPROXRAND_SHUFFLES}"),
        ));
    }
    if a.iter().chain(b.iter()).any(|v| !v.is_finite()) {
        return Err(NltkError::invalid_argument(
            "a/b",
            "approxrand inputs must contain only finite floating-point values",
        ));
    }

    let total_len = a.len() + b.len();
    let effective_shuffles = shuffles.min(saturating_factorial(total_len));

    let stat_a = statistic(a);
    let stat_b = statistic(b);
    if !stat_a.is_finite() || !stat_b.is_finite() {
        return Err(NltkError::domain(
            "metrics",
            "approxrand statistic returned a non-finite value",
        ));
    }
    let actual_stat = (stat_a - stat_b).abs();

    let mut combined = Vec::with_capacity(total_len);
    combined.extend_from_slice(a);
    combined.extend_from_slice(b);

    let mut rng = SplitMix64::new(seed);
    let mut exceed_count = 0usize;
    let split = a.len();

    for _ in 0..effective_shuffles {
        rng.shuffle(&mut combined);
        let pa = statistic(&combined[..split]);
        let pb = statistic(&combined[split..]);
        if !pa.is_finite() || !pb.is_finite() {
            return Err(NltkError::domain(
                "metrics",
                "approxrand statistic returned a non-finite value during permutation",
            ));
        }
        if (pa - pb).abs() >= actual_stat {
            exceed_count += 1;
        }
    }

    let significance = (exceed_count as f64 + 1.0) / (effective_shuffles as f64 + 1.0);
    Ok(ApproxRandResult {
        significance,
        exceed_count,
        shuffles: effective_shuffles,
    })
}
