//! Deterministic frequency distributions, statistical probability estimators,
//! and base-2 logarithmic information utilities.
//!
//! Mirrors Python `nltk.probability` ([`FreqDist`], [`ConditionalFreqDist`], [`ProbDistI`],
//! [`MLEProbDist`], [`LidstoneProbDist`], [`LaplaceProbDist`], [`SimpleGoodTuringProbDist`],
//! [`KneserNeyProbDist`]), replacing `dict`-based iteration with `BTreeMap` for reproducible
//! tie-breaking and validating finite floating-point arguments with [`NltkError::InvalidArgument`].
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_core::probability::{FreqDist, MLEProbDist, ProbDistI};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let fd = FreqDist::from_iter_checked(["dog", "cat", "dog", "dog"])?;
//! assert_eq!(fd.n(), 4);
//! assert_eq!(fd.b(), 2);
//!
//! let mle = MLEProbDist::new(fd);
//! assert!((mle.prob(&"dog") - 0.75).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use nltk_resf_infra::{NltkError, Result};

// DD:DQ-32 — Match NLTK base-2 log-probability floor constant (-1e300).
/// Base-2 log-probability sentinel representing zero probability without returning `-inf`.
pub const NINF: f64 = -1.0e300;

// DD:DQ-32 — Expose the Gale-Sampson 95% confidence threshold used by Simple Good-Turing.
/// Confidence multiplier (`1.96`) used by [`SimpleGoodTuringProbDist`] when switching from
/// empirical counts to the log-log regression estimate.
pub const DEFAULT_SGT_CONFIDENCE_FACTOR: f64 = 1.96;

// DD:DQ-32 — Expose the default Kneser-Ney absolute discount factor (0.75).
/// Default absolute discount parameter (`0.75`) for [`KneserNeyProbDist`].
pub const DEFAULT_KNESER_NEY_DISCOUNT: f64 = 0.75;

fn add_logs_max_diff() -> f64 {
    1e-30_f64.log2()
}

// DD:DQ-29 — Reject non-finite floating-point arguments with NltkError::InvalidArgument.
fn validate_finite(parameter: &str, value: f64) -> Result<f64> {
    if !value.is_finite() {
        return Err(NltkError::invalid_argument(
            parameter,
            "value must be a finite floating-point number",
        ));
    }
    Ok(value)
}

fn validate_unit_quantile(u: f64) -> Result<f64> {
    if !u.is_finite() || !(0.0..1.0).contains(&u) {
        return Err(NltkError::invalid_argument(
            "u",
            "quantile must be finite and within [0.0, 1.0)",
        ));
    }
    Ok(u)
}

// DD:DQ-32 — Implement numerically stable base-2 log-space addition matching NLTK.
/// Return $\log_2(2^{\text{logx}} + 2^{\text{logy}})$ without overflow or underflow.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn add_logs(logx: f64, logy: f64) -> Result<f64> {
    validate_finite("logx", logx)?;
    validate_finite("logy", logy)?;

    let max_diff = add_logs_max_diff();
    if logx < logy + max_diff {
        return Ok(logy);
    }
    if logy < logx + max_diff {
        return Ok(logx);
    }

    let base = logx.min(logy);
    let combined = 2.0_f64.powf(logx - base) + 2.0_f64.powf(logy - base);
    Ok(base + combined.log2())
}

// DD:DQ-32 — Sum a slice of base-2 log probabilities, returning NINF for empty slices.
/// Return the base-2 log of the sum of `2.0.powf(x)` across `logs`, or [`NINF`] if empty.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn sum_logs(logs: &[f64]) -> Result<f64> {
    let Some((&first, rest)) = logs.split_first() else {
        return Ok(NINF);
    };
    let mut acc = validate_finite("logs", first)?;
    for &value in rest {
        acc = add_logs(acc, value)?;
    }
    Ok(acc)
}

// DD:DQ-29 — Validate probability values before computing information-theoretic metrics.
// DD:DQ-32 — Compute base-2 Shannon entropy in bits with 0 * log2(0) == 0.
/// Compute the base-2 Shannon entropy (in bits) of a probability distribution.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
/// propagates underlying [`NltkError`] failures from delegated operations.
pub fn entropy<T: Ord, D: ProbDistI<T> + ?Sized>(pdist: &D) -> Result<f64> {
    let mut total = 0.0_f64;
    for sample in pdist.samples() {
        let p = pdist.prob(sample);
        if !p.is_finite() || p < 0.0 {
            return Err(NltkError::invalid_argument(
                "pdist",
                "probability values must be finite and non-negative",
            ));
        }
        if p > 0.0 {
            total -= p * p.log2();
        }
    }
    if total == 0.0 {
        // Normalize -0.0 to +0.0 for deterministic comparisons.
        return Ok(0.0);
    }
    Ok(total)
}

// DD:DQ-32 — Compute base-2 cross-entropy / log-likelihood over observed actual distribution support.
/// Compute the base-2 log-likelihood of `test_pdist` weighted by `actual_pdist`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
pub fn log_likelihood<T: Ord, D1: ProbDistI<T> + ?Sized, D2: ProbDistI<T> + ?Sized>(
    test_pdist: &D1,
    actual_pdist: &D2,
) -> Result<f64> {
    let mut total = 0.0_f64;
    for sample in actual_pdist.samples() {
        let p_actual = actual_pdist.prob(sample);
        if !p_actual.is_finite() || p_actual < 0.0 {
            return Err(NltkError::invalid_argument(
                "actual_pdist",
                "probability values must be finite and non-negative",
            ));
        }
        if p_actual == 0.0 {
            continue;
        }
        let lp_test = test_pdist.logprob(sample);
        if !lp_test.is_finite() {
            return Err(NltkError::invalid_argument(
                "test_pdist",
                "log-probability values must be finite",
            ));
        }
        total += p_actual * lp_test;
    }
    Ok(total)
}

// DD:F-3 — Back FreqDist with BTreeMap for complete deterministic ordering and tie-breaking.
// DD:DQ-30 — Provide deterministic FreqDist with checked count overflow and text tabulation.
/// A deterministic frequency distribution recording outcome counts for ordered samples.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FreqDist<T: Ord + Clone> {
    counts: BTreeMap<T, u64>,
    total: u64,
}

impl<T: Ord + Clone> Default for FreqDist<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Ord + Clone> FreqDist<T> {
    /// Create an empty frequency distribution.
    pub fn new() -> Self {
        Self {
            counts: BTreeMap::new(),
            total: 0,
        }
    }

    /// Build a frequency distribution from an iterator of observed samples.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_iter_checked<I>(samples: I) -> Result<Self>
    where
        I: IntoIterator<Item = T>,
    {
        let mut fdist = Self::new();
        fdist.update(samples)?;
        Ok(fdist)
    }

    /// Build a frequency distribution from `(sample, count)` pairs.
    ///
    /// Zero-count entries are ignored; duplicate keys have their counts summed using checked
    /// arithmetic.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_counts<I>(pairs: I) -> Result<Self>
    where
        I: IntoIterator<Item = (T, u64)>,
    {
        let mut fdist = Self::new();
        for (sample, count) in pairs {
            if count > 0 {
                fdist.increment_by(sample, count)?;
            }
        }
        Ok(fdist)
    }

    /// Increment the count for `sample` by `1`, returning the updated count.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn increment(&mut self, sample: T) -> Result<u64> {
        self.increment_by(sample, 1)
    }

    /// Increment the count for `sample` by `count`, returning the updated count.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn increment_by(&mut self, sample: T, count: u64) -> Result<u64> {
        if count == 0 {
            return Ok(self.count(&sample));
        }
        let new_total = self.total.checked_add(count).ok_or_else(|| {
            NltkError::invalid_argument("count", "total frequency count overflowed u64")
        })?;
        let current = self.counts.get(&sample).copied().unwrap_or(0);
        let updated = current.checked_add(count).ok_or_else(|| {
            NltkError::invalid_argument("count", "sample frequency count overflowed u64")
        })?;
        self.counts.insert(sample, updated);
        self.total = new_total;
        Ok(updated)
    }

    /// Record all samples from an iterator into this distribution.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn update<I>(&mut self, samples: I) -> Result<()>
    where
        I: IntoIterator<Item = T>,
    {
        for sample in samples {
            self.increment(sample)?;
        }
        Ok(())
    }

    /// Add all counts from `other` into `self` with overflow validation.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn update_counts(&mut self, other: &Self) -> Result<()> {
        let mut next = self.clone();
        for (sample, &count) in &other.counts {
            next.increment_by(sample.clone(), count)?;
        }
        *self = next;
        Ok(())
    }

    /// Remove `sample` from the distribution and return its previous count, if present.
    pub fn remove(&mut self, sample: &T) -> Option<u64> {
        let removed = self.counts.remove(sample)?;
        self.total = self.total.saturating_sub(removed);
        Some(removed)
    }

    /// Remove all samples and reset the total outcome count to zero.
    pub fn clear(&mut self) {
        self.counts.clear();
        self.total = 0;
    }

    /// Return the recorded count for `sample` (`0` if unseen).
    pub fn count(&self, sample: &T) -> u64 {
        self.counts.get(sample).copied().unwrap_or(0)
    }

    /// Return `true` if `sample` has a positive count in this distribution.
    pub fn contains(&self, sample: &T) -> bool {
        self.counts.contains_key(sample)
    }

    /// Return `true` if no outcomes have been recorded.
    pub fn is_empty(&self) -> bool {
        self.counts.is_empty()
    }

    /// Return the total number of recorded outcomes (`N` in NLTK).
    pub fn n(&self) -> u64 {
        self.total
    }

    /// Alias for [`Self::n`]: return the total number of recorded outcomes.
    pub fn total(&self) -> u64 {
        self.total
    }

    /// Return the number of distinct observed sample bins (`B` in NLTK).
    pub fn b(&self) -> usize {
        self.counts.len()
    }

    /// Alias for [`Self::b`]: return the number of distinct observed sample bins.
    pub fn bins_observed(&self) -> usize {
        self.counts.len()
    }

    /// Return the relative frequency `count(sample) / N()`, or `0.0` if empty.
    pub fn freq(&self, sample: &T) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        (self.count(sample) as f64) / (self.total as f64)
    }

    /// Return the sample with the highest count, breaking ties by smallest key order.
    pub fn max(&self) -> Option<&T> {
        let mut best: Option<(&T, u64)> = None;
        for (sample, &count) in &self.counts {
            match best {
                None => best = Some((sample, count)),
                Some((_, best_count)) if count > best_count => best = Some((sample, count)),
                Some(_) => {}
            }
        }
        best.map(|(sample, _)| sample)
    }

    /// Return all samples that occurred exactly once, in ascending key order.
    pub fn hapaxes(&self) -> Vec<&T> {
        self.counts
            .iter()
            .filter_map(|(sample, &count)| if count == 1 { Some(sample) } else { None })
            .collect()
    }

    /// Return samples sorted by descending count, breaking ties by ascending key order.
    pub fn most_common(&self, limit: Option<usize>) -> Vec<(&T, u64)> {
        let mut items: Vec<(&T, u64)> = self
            .counts
            .iter()
            .map(|(sample, &count)| (sample, count))
            .collect();
        items.sort_by(|(k1, c1), (k2, c2)| c2.cmp(c1).then_with(|| k1.cmp(k2)));
        if let Some(n) = limit {
            items.truncate(n);
        }
        items
    }

    /// Return all observed samples in ascending key order.
    pub fn samples(&self) -> Vec<&T> {
        self.counts.keys().collect()
    }

    /// Iterate over `(sample, count)` entries in ascending key order.
    pub fn iter(&self) -> impl Iterator<Item = (&T, u64)> {
        self.counts.iter().map(|(k, &v)| (k, v))
    }

    /// Return the frequency-of-frequencies mapping `r -> Nr`.
    ///
    /// When `bins` is `Some(b)`, `b` must be at least [`Self::b`], and `r_nr[0]` is set to
    /// `b - self.b()`. When `bins` is `None`, `r_nr[0]` is `0`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn r_nr(&self, bins: Option<usize>) -> Result<BTreeMap<u64, usize>> {
        let unseen = match bins {
            Some(b) if b < self.b() => {
                return Err(NltkError::invalid_argument(
                    "bins",
                    format!(
                        "bins ({b}) must be greater than or equal to observed bins ({})",
                        self.b()
                    ),
                ));
            }
            Some(b) => b - self.b(),
            None => 0,
        };
        let mut map = BTreeMap::new();
        for &count in self.counts.values() {
            *map.entry(count).or_insert(0) += 1;
        }
        map.insert(0, unseen);
        Ok(map)
    }

    /// Return the number of sample types that occurred `r` times (`Nr(r)`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn nr(&self, r: u64, bins: Option<usize>) -> Result<usize> {
        let map = self.r_nr(bins)?;
        Ok(map.get(&r).copied().unwrap_or(0))
    }

    /// Return a new distribution containing the sum of counts from `self` and `other`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn add(&self, other: &Self) -> Result<Self> {
        let mut result = self.clone();
        result.update_counts(other)?;
        Ok(result)
    }

    /// Subtract counts in `other` from `self`, retaining only strictly positive results.
    pub fn sub(&self, other: &Self) -> Self {
        let mut result = Self::new();
        for (sample, &count) in &self.counts {
            let rhs = other.count(sample);
            if count > rhs {
                let diff = count - rhs;
                result.counts.insert(sample.clone(), diff);
                result.total += diff;
            }
        }
        result
    }

    /// Return the multiset intersection (minimum count for keys present in both distributions).
    pub fn intersect(&self, other: &Self) -> Self {
        let mut result = Self::new();
        for (sample, &count) in &self.counts {
            let rhs = other.count(sample);
            let min_count = count.min(rhs);
            if min_count > 0 {
                result.counts.insert(sample.clone(), min_count);
                result.total += min_count;
            }
        }
        result
    }

    /// Return the multiset union (maximum count across both distributions for every key).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn union(&self, other: &Self) -> Result<Self> {
        let mut result = Self::new();
        for (sample, &count) in &self.counts {
            let rhs = other.count(sample);
            result.increment_by(sample.clone(), count.max(rhs))?;
        }
        for (sample, &count) in &other.counts {
            if !self.counts.contains_key(sample) {
                result.increment_by(sample.clone(), count)?;
            }
        }
        Ok(result)
    }

    /// Return `true` if every sample in `self` has a count less than or equal to its count in `other`.
    pub fn is_subset(&self, other: &Self) -> bool {
        self.counts
            .iter()
            .all(|(sample, &count)| count <= other.count(sample))
    }

    /// Return a compact formatted string listing up to `max_len` most common entries.
    pub fn pformat(&self, max_len: usize) -> String
    where
        T: fmt::Display,
    {
        let mut items: Vec<String> = self
            .most_common(Some(max_len))
            .into_iter()
            .map(|(sample, count)| format!("{sample}: {count}"))
            .collect();
        if self.b() > max_len {
            items.push("...".to_string());
        }
        format!("FreqDist({{{}}})", items.join(", "))
    }

    // DD:rej:gui-and-plotting — Provide deterministic text tabulation instead of GUI plot().
    /// Render a two-row aligned frequency table of the most common samples.
    ///
    /// Returns an empty string when the distribution is empty or `limit == Some(0)`.
    pub fn tabulate(&self, limit: Option<usize>, cumulative: bool) -> String
    where
        T: fmt::Display,
    {
        let entries = self.most_common(limit);
        if entries.is_empty() {
            return String::new();
        }

        let labels: Vec<String> = entries.iter().map(|(s, _)| s.to_string()).collect();
        let mut values: Vec<u64> = Vec::with_capacity(entries.len());
        let mut running = 0u64;
        for &(_, count) in &entries {
            if cumulative {
                running = running.saturating_add(count);
                values.push(running);
            } else {
                values.push(count);
            }
        }
        let value_strs: Vec<String> = values.iter().map(ToString::to_string).collect();

        let width = labels
            .iter()
            .chain(value_strs.iter())
            .map(|s| s.chars().count())
            .max()
            .unwrap_or(0);

        let header = labels
            .iter()
            .map(|s| format!("{s:>width$}"))
            .collect::<Vec<_>>()
            .join(" ");
        let counts = value_strs
            .iter()
            .map(|s| format!("{s:>width$}"))
            .collect::<Vec<_>>()
            .join(" ");
        format!("{header}\n{counts}")
    }
}

impl<T: Ord + Clone> fmt::Display for FreqDist<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<FreqDist with {} samples and {} outcomes>",
            self.b(),
            self.n()
        )
    }
}

// DD:DQ-30 — Back ConditionalFreqDist with BTreeMap<C, FreqDist<T>> for deterministic ordering.
/// A deterministic collection of [`FreqDist`] distributions indexed by condition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConditionalFreqDist<C: Ord + Clone, T: Ord + Clone> {
    conditions: BTreeMap<C, FreqDist<T>>,
}

impl<C: Ord + Clone, T: Ord + Clone> Default for ConditionalFreqDist<C, T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<C: Ord + Clone, T: Ord + Clone> ConditionalFreqDist<C, T> {
    /// Create an empty conditional frequency distribution.
    pub fn new() -> Self {
        Self {
            conditions: BTreeMap::new(),
        }
    }

    /// Construct a conditional frequency distribution from `(condition, sample)` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_pairs<I>(pairs: I) -> Result<Self>
    where
        I: IntoIterator<Item = (C, T)>,
    {
        let mut cfd = Self::new();
        for (condition, sample) in pairs {
            cfd.increment(condition, sample)?;
        }
        Ok(cfd)
    }

    /// Return all registered conditions in ascending order.
    pub fn conditions(&self) -> Vec<&C> {
        self.conditions.keys().collect()
    }

    /// Return the number of registered conditions.
    pub fn len(&self) -> usize {
        self.conditions.len()
    }

    /// Return `true` if no conditions have been recorded.
    pub fn is_empty(&self) -> bool {
        self.conditions.is_empty()
    }

    /// Look up the frequency distribution for `condition` without mutating `self`.
    pub fn get(&self, condition: &C) -> Option<&FreqDist<T>> {
        self.conditions.get(condition)
    }

    /// Look up a mutable reference to an existing condition's frequency distribution.
    pub fn get_mut(&mut self, condition: &C) -> Option<&mut FreqDist<T>> {
        self.conditions.get_mut(condition)
    }

    /// Insert or replace the frequency distribution for `condition`.
    pub fn insert(&mut self, condition: C, fdist: FreqDist<T>) {
        self.conditions.insert(condition, fdist);
    }

    /// Increment `(condition, sample)` by `1`, creating the condition entry if needed.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn increment(&mut self, condition: C, sample: T) -> Result<u64> {
        self.increment_by(condition, sample, 1)
    }

    /// Increment `(condition, sample)` by `count`, creating the condition entry if needed.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn increment_by(&mut self, condition: C, sample: T, count: u64) -> Result<u64> {
        self.conditions
            .entry(condition)
            .or_default()
            .increment_by(sample, count)
    }

    /// Return the total number of outcomes recorded across all conditions.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn n(&self) -> Result<u64> {
        let mut total = 0u64;
        for fdist in self.conditions.values() {
            total = total.checked_add(fdist.n()).ok_or_else(|| {
                NltkError::invalid_argument(
                    "ConditionalFreqDist",
                    "total outcome count overflowed u64",
                )
            })?;
        }
        Ok(total)
    }

    /// Return the sum of two conditional frequency distributions.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn add(&self, other: &Self) -> Result<Self> {
        let mut result = self.clone();
        for (cond, rhs) in &other.conditions {
            let entry = result.conditions.entry(cond.clone()).or_default();
            entry.update_counts(rhs)?;
        }
        Ok(result)
    }

    /// Subtract `other` from `self`, pruning conditions that become empty.
    pub fn sub(&self, other: &Self) -> Self {
        let mut result = Self::new();
        for (cond, lhs) in &self.conditions {
            let next = match other.conditions.get(cond) {
                Some(rhs) => lhs.sub(rhs),
                None => lhs.clone(),
            };
            if !next.is_empty() {
                result.conditions.insert(cond.clone(), next);
            }
        }
        result
    }

    /// Return the element-wise union (maximum count) of two conditional frequency distributions.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn union(&self, other: &Self) -> Result<Self> {
        let mut result = Self::new();
        for (cond, lhs) in &self.conditions {
            let merged = match other.conditions.get(cond) {
                Some(rhs) => lhs.union(rhs)?,
                None => lhs.clone(),
            };
            if !merged.is_empty() {
                result.conditions.insert(cond.clone(), merged);
            }
        }
        for (cond, rhs) in &other.conditions {
            if !self.conditions.contains_key(cond) && !rhs.is_empty() {
                result.conditions.insert(cond.clone(), rhs.clone());
            }
        }
        Ok(result)
    }

    /// Return the element-wise intersection (minimum count) of two conditional frequency distributions.
    pub fn intersect(&self, other: &Self) -> Self {
        let mut result = Self::new();
        for (cond, lhs) in &self.conditions {
            if let Some(rhs) = other.conditions.get(cond) {
                let common = lhs.intersect(rhs);
                if !common.is_empty() {
                    result.conditions.insert(cond.clone(), common);
                }
            }
        }
        result
    }

    // DD:DQ-30 — Tabulate conditions without mutating internal state on missing condition keys.
    /// Render a deterministic text table of counts for the specified conditions and samples.
    ///
    /// Missing condition keys never mutate `self`. Returns an empty string when there are no
    /// conditions or samples to display.
    pub fn tabulate(
        &self,
        conditions: Option<&[C]>,
        samples: Option<&[T]>,
        cumulative: bool,
    ) -> String
    where
        C: fmt::Display,
        T: fmt::Display,
    {
        let cond_list: Vec<C> = match conditions {
            Some(list) => list.to_vec(),
            None => self.conditions.keys().cloned().collect(),
        };
        if cond_list.is_empty() {
            return String::new();
        }

        let sample_list: Vec<T> = match samples {
            Some(list) => list.to_vec(),
            None => {
                let mut set = BTreeSet::new();
                for cond in &cond_list {
                    if let Some(fdist) = self.conditions.get(cond) {
                        for s in fdist.samples() {
                            set.insert(s.clone());
                        }
                    }
                }
                set.into_iter().collect()
            }
        };
        if sample_list.is_empty() {
            return String::new();
        }

        let cond_labels: Vec<String> = cond_list.iter().map(ToString::to_string).collect();
        let sample_labels: Vec<String> = sample_list.iter().map(ToString::to_string).collect();

        let mut rows: Vec<Vec<String>> = Vec::with_capacity(cond_list.len());
        let mut width = sample_labels
            .iter()
            .map(|s| s.chars().count())
            .max()
            .unwrap_or(0);

        for cond in &cond_list {
            let fdist = self.conditions.get(cond);
            let mut row = Vec::with_capacity(sample_list.len());
            let mut running = 0u64;
            for sample in &sample_list {
                let c = fdist.map_or(0, |fd| fd.count(sample));
                let val = if cumulative {
                    running = running.saturating_add(c);
                    running
                } else {
                    c
                };
                let text = val.to_string();
                width = width.max(text.chars().count());
                row.push(text);
            }
            rows.push(row);
        }

        let cond_width = cond_labels
            .iter()
            .map(|s| s.chars().count())
            .max()
            .unwrap_or(0);

        let mut lines = Vec::with_capacity(cond_list.len() + 1);
        let mut header = " ".repeat(cond_width);
        for s in &sample_labels {
            header.push(' ');
            header.push_str(&format!("{s:>width$}"));
        }
        lines.push(header);

        for (cond_label, row) in cond_labels.iter().zip(rows.iter()) {
            let mut line = format!("{cond_label:>cond_width$}");
            for cell in row {
                line.push(' ');
                line.push_str(&format!("{cell:>width$}"));
            }
            lines.push(line);
        }

        lines.join("\n")
    }
}

impl<C: Ord + Clone, T: Ord + Clone> fmt::Display for ConditionalFreqDist<C, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<ConditionalFreqDist with {} conditions>",
            self.conditions.len()
        )
    }
}

// DD:DQ-31 — Define thread-safe ProbDistI with deterministic quantile sampling sample_at.
/// Probability distribution interface mapping ordered outcomes to probabilities in `[0.0, 1.0]`.
pub trait ProbDistI<T: Ord>: Send + Sync {
    /// Return the probability assigned to `sample`.
    fn prob(&self, sample: &T) -> f64;

    /// Return the base-2 logarithm of `self.prob(sample)`, or [`NINF`] when the probability is zero.
    fn logprob(&self, sample: &T) -> f64 {
        let p = self.prob(sample);
        if p > 0.0 && p.is_finite() {
            p.log2()
        } else {
            NINF
        }
    }

    /// Return the sample with the highest probability (tie-broken by smallest key), or `None` if empty.
    fn max(&self) -> Option<&T>;

    /// Return all known support samples in deterministic ascending key order.
    fn samples(&self) -> Vec<&T>;

    /// Return the probability mass discounted from observed counts, defaulting to `0.0`.
    fn discount(&self) -> f64 {
        0.0
    }

    /// Deterministically select a sample at quantile `u` in `[0.0, 1.0)`.
    ///
    /// Rejects non-finite or out-of-range quantiles with [`NltkError::InvalidArgument`] and
    /// returns `Ok(None)` only when the distribution has no support samples.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    fn sample_at(&self, u: f64) -> Result<Option<&T>> {
        let quantile = validate_unit_quantile(u)?;
        let samples = self.samples();
        if samples.is_empty() {
            return Ok(None);
        }
        let mut cumulative = 0.0_f64;
        let mut last_positive: Option<&T> = None;
        for sample in &samples {
            let p = self.prob(sample);
            if p > 0.0 {
                last_positive = Some(*sample);
                cumulative += p;
                if quantile < cumulative {
                    return Ok(Some(*sample));
                }
            }
        }
        Ok(last_positive.or_else(|| samples.last().copied()))
    }
}

// DD:DQ-31 — Define thread-safe ConditionalProbDistI trait.
/// Interface for conditional probability distributions indexed by ordered conditions.
pub trait ConditionalProbDistI<C: Ord, T: Ord>: Send + Sync {
    /// Concrete probability distribution type returned for each condition.
    type Dist: ProbDistI<T>;

    /// Return all available conditions in deterministic ascending order.
    fn conditions(&self) -> Vec<&C>;

    /// Retrieve the probability distribution associated with `condition`, if present.
    fn get(&self, condition: &C) -> Option<&Self::Dist>;
}

// DD:DQ-31 — Implement ConditionalProbDist constructed deterministically via a factory closure.
/// A conditional probability distribution built from a [`ConditionalFreqDist`] and estimator factory.
#[derive(Debug, Clone)]
pub struct ConditionalProbDist<C: Ord + Clone, T: Ord + Clone, D: ProbDistI<T>> {
    dists: BTreeMap<C, D>,
    _marker: std::marker::PhantomData<T>,
}

impl<C: Ord + Clone, T: Ord + Clone, D: ProbDistI<T>> ConditionalProbDist<C, T, D> {
    /// Build a [`ConditionalProbDist`] by applying `factory` to each condition's [`FreqDist`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn new<F>(cfdist: &ConditionalFreqDist<C, T>, mut factory: F) -> Result<Self>
    where
        F: FnMut(&FreqDist<T>) -> Result<D>,
    {
        let mut dists = BTreeMap::new();
        for cond in cfdist.conditions() {
            if let Some(fdist) = cfdist.get(cond) {
                let dist = factory(fdist)?;
                dists.insert(cond.clone(), dist);
            }
        }
        Ok(Self {
            dists,
            _marker: std::marker::PhantomData,
        })
    }

    /// Return the number of conditions stored in this distribution.
    pub fn len(&self) -> usize {
        self.dists.len()
    }

    /// Return `true` if no conditions are present.
    pub fn is_empty(&self) -> bool {
        self.dists.is_empty()
    }
}

impl<C: Ord + Clone + Send + Sync, T: Ord + Clone + Send + Sync, D: ProbDistI<T>>
    ConditionalProbDistI<C, T> for ConditionalProbDist<C, T, D>
{
    type Dist = D;

    fn conditions(&self) -> Vec<&C> {
        self.dists.keys().collect()
    }

    fn get(&self, condition: &C) -> Option<&Self::Dist> {
        self.dists.get(condition)
    }
}

// DD:DQ-31 — Implement DictionaryConditionalProbDist wrapping an explicit BTreeMap of distributions.
/// A conditional probability distribution backed directly by a deterministic condition map.
#[derive(Debug, Clone)]
pub struct DictionaryConditionalProbDist<C: Ord + Clone, T: Ord + Clone, D: ProbDistI<T>> {
    dists: BTreeMap<C, D>,
    _marker: std::marker::PhantomData<T>,
}

impl<C: Ord + Clone, T: Ord + Clone, D: ProbDistI<T>> Default
    for DictionaryConditionalProbDist<C, T, D>
{
    fn default() -> Self {
        Self::new(BTreeMap::new())
    }
}

impl<C: Ord + Clone, T: Ord + Clone, D: ProbDistI<T>> DictionaryConditionalProbDist<C, T, D> {
    /// Wrap an existing map of conditions to probability distributions.
    pub fn new(dists: BTreeMap<C, D>) -> Self {
        Self {
            dists,
            _marker: std::marker::PhantomData,
        }
    }

    /// Insert or replace the probability distribution for `condition`.
    pub fn insert(&mut self, condition: C, dist: D) {
        self.dists.insert(condition, dist);
    }

    /// Return the number of stored conditions.
    pub fn len(&self) -> usize {
        self.dists.len()
    }

    /// Return `true` if no conditions are stored.
    pub fn is_empty(&self) -> bool {
        self.dists.is_empty()
    }
}

impl<C: Ord + Clone + Send + Sync, T: Ord + Clone + Send + Sync, D: ProbDistI<T>>
    ConditionalProbDistI<C, T> for DictionaryConditionalProbDist<C, T, D>
{
    type Dist = D;

    fn conditions(&self) -> Vec<&C> {
        self.dists.keys().collect()
    }

    fn get(&self, condition: &C) -> Option<&Self::Dist> {
        self.dists.get(condition)
    }
}

// DD:DQ-32 — Implement DictionaryProbDist with optional log-space storage and normalization.
/// Probability distribution specified directly by a map from samples to probabilities or log-probabilities.
#[derive(Debug, Clone, PartialEq)]
pub struct DictionaryProbDist<T: Ord + Clone> {
    prob_dict: BTreeMap<T, f64>,
    log: bool,
}

impl<T: Ord + Clone> DictionaryProbDist<T> {
    /// Construct a [`DictionaryProbDist`] from `prob_dict`.
    ///
    /// When `log` is `true`, values are interpreted as base-2 log-probabilities. When
    /// `normalize` is `true`, the distribution is scaled to sum to `1.0` (or uniform when
    /// all masses are zero / `<= NINF`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn new(mut prob_dict: BTreeMap<T, f64>, log: bool, normalize: bool) -> Result<Self> {
        for &value in prob_dict.values() {
            validate_finite("prob_dict", value)?;
            if !log && value < 0.0 {
                return Err(NltkError::invalid_argument(
                    "prob_dict",
                    "probabilities must be non-negative when log is false",
                ));
            }
        }

        if normalize {
            if prob_dict.is_empty() {
                return Err(NltkError::invalid_argument(
                    "prob_dict",
                    "a DictionaryProbDist must have at least one sample before it can be normalized",
                ));
            }
            let len_f = prob_dict.len() as f64;
            if log {
                let values: Vec<f64> = prob_dict.values().copied().collect();
                let value_sum = sum_logs(&values)?;
                if value_sum <= NINF {
                    let logp = (1.0 / len_f).log2();
                    for v in prob_dict.values_mut() {
                        *v = logp;
                    }
                } else {
                    for v in prob_dict.values_mut() {
                        *v -= value_sum;
                    }
                }
            } else {
                let value_sum: f64 = prob_dict.values().sum();
                if value_sum == 0.0 {
                    let uniform = 1.0 / len_f;
                    for v in prob_dict.values_mut() {
                        *v = uniform;
                    }
                } else {
                    let norm_factor = 1.0 / value_sum;
                    for v in prob_dict.values_mut() {
                        *v *= norm_factor;
                    }
                }
            }
        }

        Ok(Self { prob_dict, log })
    }
}

impl<T: Ord + Clone + Send + Sync> ProbDistI<T> for DictionaryProbDist<T> {
    fn prob(&self, sample: &T) -> f64 {
        match self.prob_dict.get(sample) {
            Some(&v) if self.log => 2.0_f64.powf(v),
            Some(&v) => v,
            None => 0.0,
        }
    }

    fn logprob(&self, sample: &T) -> f64 {
        match self.prob_dict.get(sample) {
            Some(&v) if self.log => v,
            Some(&v) if v > 0.0 => v.log2(),
            _ => NINF,
        }
    }

    fn max(&self) -> Option<&T> {
        let mut best: Option<(&T, f64)> = None;
        for (sample, &value) in &self.prob_dict {
            match best {
                None => best = Some((sample, value)),
                Some((_, best_val)) if value > best_val => best = Some((sample, value)),
                Some(_) => {}
            }
        }
        best.map(|(sample, _)| sample)
    }

    fn samples(&self) -> Vec<&T> {
        self.prob_dict.keys().collect()
    }
}

// DD:DQ-32 — Implement UniformProbDist assigning equal mass over a non-empty sample set.
/// Probability distribution assigning uniform probability `1 / |S|` to each unique sample.
#[derive(Debug, Clone, PartialEq)]
pub struct UniformProbDist<T: Ord + Clone> {
    samples: BTreeSet<T>,
    prob: f64,
}

impl<T: Ord + Clone> UniformProbDist<T> {
    /// Construct a uniform probability distribution over `samples`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new<I>(samples: I) -> Result<Self>
    where
        I: IntoIterator<Item = T>,
    {
        let set: BTreeSet<T> = samples.into_iter().collect();
        if set.is_empty() {
            return Err(NltkError::invalid_argument(
                "samples",
                "a UniformProbDist must have at least one sample",
            ));
        }
        let prob = 1.0 / (set.len() as f64);
        Ok(Self { samples: set, prob })
    }
}

impl<T: Ord + Clone + Send + Sync> ProbDistI<T> for UniformProbDist<T> {
    fn prob(&self, sample: &T) -> f64 {
        if self.samples.contains(sample) {
            self.prob
        } else {
            0.0
        }
    }

    fn max(&self) -> Option<&T> {
        self.samples.iter().next()
    }

    fn samples(&self) -> Vec<&T> {
        self.samples.iter().collect()
    }
}

// DD:DQ-32 — Implement Maximum Likelihood Estimation probability distribution.
/// Maximum Likelihood Estimate probability distribution derived from a [`FreqDist`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MLEProbDist<T: Ord + Clone> {
    freqdist: FreqDist<T>,
}

impl<T: Ord + Clone> MLEProbDist<T> {
    /// Construct an [`MLEProbDist`] from `freqdist`.
    pub fn new(freqdist: FreqDist<T>) -> Self {
        Self { freqdist }
    }

    /// Return the underlying [`FreqDist`].
    pub fn freqdist(&self) -> &FreqDist<T> {
        &self.freqdist
    }
}

impl<T: Ord + Clone + Send + Sync> ProbDistI<T> for MLEProbDist<T> {
    fn prob(&self, sample: &T) -> f64 {
        self.freqdist.freq(sample)
    }

    fn max(&self) -> Option<&T> {
        self.freqdist.max()
    }

    fn samples(&self) -> Vec<&T> {
        self.freqdist.samples()
    }
}

// DD:DQ-32 — Implement Lidstone additive smoothing probability distribution.
/// Lidstone-smoothed probability distribution estimating `(c + gamma) / (N + B * gamma)`.
#[derive(Debug, Clone, PartialEq)]
pub struct LidstoneProbDist<T: Ord + Clone> {
    freqdist: FreqDist<T>,
    gamma: f64,
    bins: usize,
    divisor: f64,
}

impl<T: Ord + Clone> LidstoneProbDist<T> {
    /// Construct a [`LidstoneProbDist`] with additive smoothing `gamma` and optional `bins`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn new(freqdist: FreqDist<T>, gamma: f64, bins: Option<usize>) -> Result<Self> {
        validate_finite("gamma", gamma)?;
        if gamma < 0.0 {
            return Err(NltkError::invalid_argument(
                "gamma",
                "Lidstone gamma must be non-negative",
            ));
        }

        if bins == Some(0) || (bins.is_none() && freqdist.n() == 0) {
            return Err(NltkError::invalid_argument(
                "bins",
                "a Lidstone probability distribution must have at least one bin",
            ));
        }
        let total_bins = match bins {
            Some(b) if b < freqdist.b() => {
                return Err(NltkError::invalid_argument(
                    "bins",
                    format!(
                        "bins ({b}) must be greater than or equal to observed bins ({})",
                        freqdist.b()
                    ),
                ));
            }
            Some(b) => b,
            None => freqdist.b(),
        };

        let mut effective_gamma = gamma;
        let mut divisor = (freqdist.n() as f64) + (total_bins as f64) * effective_gamma;
        if divisor == 0.0 {
            effective_gamma = 0.0;
            divisor = 1.0;
        }

        Ok(Self {
            freqdist,
            gamma: effective_gamma,
            bins: total_bins,
            divisor,
        })
    }

    /// Return the underlying [`FreqDist`].
    pub fn freqdist(&self) -> &FreqDist<T> {
        &self.freqdist
    }

    /// Return the configured smoothing parameter `gamma`.
    pub fn gamma(&self) -> f64 {
        self.gamma
    }

    /// Return the configured number of bins `B`.
    pub fn bins(&self) -> usize {
        self.bins
    }
}

impl<T: Ord + Clone + Send + Sync> ProbDistI<T> for LidstoneProbDist<T> {
    fn prob(&self, sample: &T) -> f64 {
        ((self.freqdist.count(sample) as f64) + self.gamma) / self.divisor
    }

    fn max(&self) -> Option<&T> {
        self.freqdist.max()
    }

    fn samples(&self) -> Vec<&T> {
        self.freqdist.samples()
    }

    fn discount(&self) -> f64 {
        let gb = self.gamma * (self.bins as f64);
        let denom = (self.freqdist.n() as f64) + gb;
        if denom == 0.0 { 0.0 } else { gb / denom }
    }
}

// DD:DQ-32 — Implement Laplace (add-one) smoothing as Lidstone with gamma = 1.0.
/// Laplace (add-one) probability distribution, equivalent to [`LidstoneProbDist`] with `gamma = 1.0`.
#[derive(Debug, Clone, PartialEq)]
pub struct LaplaceProbDist<T: Ord + Clone> {
    inner: LidstoneProbDist<T>,
}

impl<T: Ord + Clone> LaplaceProbDist<T> {
    /// Construct a [`LaplaceProbDist`] from `freqdist` and optional `bins`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn new(freqdist: FreqDist<T>, bins: Option<usize>) -> Result<Self> {
        Ok(Self {
            inner: LidstoneProbDist::new(freqdist, 1.0, bins)?,
        })
    }

    /// Return the underlying [`FreqDist`].
    pub fn freqdist(&self) -> &FreqDist<T> {
        self.inner.freqdist()
    }
}

impl<T: Ord + Clone + Send + Sync> ProbDistI<T> for LaplaceProbDist<T> {
    fn prob(&self, sample: &T) -> f64 {
        self.inner.prob(sample)
    }

    fn max(&self) -> Option<&T> {
        self.inner.max()
    }

    fn samples(&self) -> Vec<&T> {
        self.inner.samples()
    }

    fn discount(&self) -> f64 {
        self.inner.discount()
    }
}

// DD:DQ-32 — Implement Expected Likelihood Estimate as Lidstone with gamma = 0.5.
/// Expected Likelihood Estimate (`ELE`) distribution, equivalent to [`LidstoneProbDist`] with `gamma = 0.5`.
#[derive(Debug, Clone, PartialEq)]
pub struct ELEProbDist<T: Ord + Clone> {
    inner: LidstoneProbDist<T>,
}

impl<T: Ord + Clone> ELEProbDist<T> {
    /// Construct an [`ELEProbDist`] from `freqdist` and optional `bins`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn new(freqdist: FreqDist<T>, bins: Option<usize>) -> Result<Self> {
        Ok(Self {
            inner: LidstoneProbDist::new(freqdist, 0.5, bins)?,
        })
    }

    /// Return the underlying [`FreqDist`].
    pub fn freqdist(&self) -> &FreqDist<T> {
        self.inner.freqdist()
    }
}

impl<T: Ord + Clone + Send + Sync> ProbDistI<T> for ELEProbDist<T> {
    fn prob(&self, sample: &T) -> f64 {
        self.inner.prob(sample)
    }

    fn max(&self) -> Option<&T> {
        self.inner.max()
    }

    fn samples(&self) -> Vec<&T> {
        self.inner.samples()
    }

    fn discount(&self) -> f64 {
        self.inner.discount()
    }
}

// DD:DQ-32 — Implement Witten-Bell smoothing with safe zero-unseen-bin handling.
/// Witten-Bell smoothed probability distribution.
#[derive(Debug, Clone, PartialEq)]
pub struct WittenBellProbDist<T: Ord + Clone> {
    freqdist: FreqDist<T>,
    t_types: usize,
    n_total: u64,
    p0: f64,
}

impl<T: Ord + Clone> WittenBellProbDist<T> {
    /// Construct a [`WittenBellProbDist`] from `freqdist` and optional `bins`.
    ///
    /// Rejects `bins < freqdist.b()`. When `bins` equals `freqdist.b()` (or is `None`),
    /// zero unseen bins exist and unseen events safely receive probability `0.0`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(freqdist: FreqDist<T>, bins: Option<usize>) -> Result<Self> {
        let t_types = freqdist.b();
        let total_bins = match bins {
            Some(b) if b < t_types => {
                return Err(NltkError::invalid_argument(
                    "bins",
                    format!("bins ({b}) must not be less than observed bins ({t_types})"),
                ));
            }
            Some(b) => b,
            None => t_types,
        };

        let z = total_bins - t_types;
        let n_total = freqdist.n();
        let p0 = if z == 0 {
            0.0
        } else if n_total == 0 {
            1.0 / (z as f64)
        } else {
            (t_types as f64) / ((z as f64) * ((n_total as f64) + (t_types as f64)))
        };

        Ok(Self {
            freqdist,
            t_types,
            n_total,
            p0,
        })
    }

    /// Return the underlying [`FreqDist`].
    pub fn freqdist(&self) -> &FreqDist<T> {
        &self.freqdist
    }
}

impl<T: Ord + Clone + Send + Sync> ProbDistI<T> for WittenBellProbDist<T> {
    fn prob(&self, sample: &T) -> f64 {
        let c = self.freqdist.count(sample);
        if c != 0 {
            (c as f64) / ((self.n_total as f64) + (self.t_types as f64))
        } else {
            self.p0
        }
    }

    fn max(&self) -> Option<&T> {
        self.freqdist.max()
    }

    fn samples(&self) -> Vec<&T> {
        self.freqdist.samples()
    }

    fn discount(&self) -> f64 {
        let denom = (self.n_total as f64) + (self.t_types as f64);
        if denom == 0.0 {
            0.0
        } else {
            (self.t_types as f64) / denom
        }
    }
}

// DD:DQ-28 — Implement Simple Good-Turing log-log linear regression in pure Rust std.
// DD:DQ-32 — Implement Gale & Sampson (1995) Simple Good-Turing probability estimator.
/// Simple Good-Turing probability distribution (Gale & Sampson 1995).
#[derive(Debug, Clone, PartialEq)]
pub struct SimpleGoodTuringProbDist<T: Ord + Clone> {
    freqdist: FreqDist<T>,
    bins: usize,
    r_nr_nonzero: BTreeMap<u64, usize>,
    slope: f64,
    intercept: f64,
    switch_at: u64,
    renormal: f64,
}

impl<T: Ord + Clone> SimpleGoodTuringProbDist<T> {
    /// Construct a [`SimpleGoodTuringProbDist`] from `freqdist` and optional `bins`.
    ///
    /// When `bins` is `None`, it defaults to `freqdist.b() + 1` so unseen events receive smoothed
    /// probability mass. Explicit `bins <= freqdist.b()` is rejected.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn new(freqdist: FreqDist<T>, bins: Option<usize>) -> Result<Self> {
        let b_obs = freqdist.b();
        let total_bins = match bins {
            Some(b) if b <= b_obs => {
                return Err(NltkError::invalid_argument(
                    "bins",
                    format!("bins ({b}) must be strictly greater than observed bins ({b_obs})"),
                ));
            }
            Some(b) => b,
            None => b_obs.checked_add(1).ok_or_else(|| {
                NltkError::invalid_argument("bins", "default bins overflowed usize")
            })?,
        };

        let mut r_nr_nonzero = freqdist.r_nr(None)?;
        r_nr_nonzero.remove(&0);

        let mut dist = Self {
            freqdist,
            bins: total_bins,
            r_nr_nonzero,
            slope: 0.0,
            intercept: 0.0,
            switch_at: 0,
            renormal: 1.0,
        };

        let pairs: Vec<(u64, usize)> = dist.r_nr_nonzero.iter().map(|(&r, &nr)| (r, nr)).collect();
        if !pairs.is_empty() {
            dist.find_best_fit(&pairs);
            dist.compute_switch(&pairs);
            dist.compute_renormal(&pairs);
        }

        Ok(dist)
    }

    fn find_best_fit(&mut self, pairs: &[(u64, usize)]) {
        let len = pairs.len();
        let mut log_r = Vec::with_capacity(len);
        let mut log_zr = Vec::with_capacity(len);

        for j in 0..len {
            let (r_j, nr_j) = pairs[j];
            let i = if j > 0 { pairs[j - 1].0 } else { 0 };
            let k = if j == len - 1 {
                2 * r_j - i
            } else {
                pairs[j + 1].0
            };
            let zr = (2.0 * (nr_j as f64)) / ((k - i) as f64);
            log_r.push((r_j as f64).ln());
            log_zr.push(zr.ln());
        }

        let count_f = len as f64;
        let x_mean = log_r.iter().sum::<f64>() / count_f;
        let y_mean = log_zr.iter().sum::<f64>() / count_f;

        let mut xy_cov = 0.0_f64;
        let mut x_var = 0.0_f64;
        for (&x, &y) in log_r.iter().zip(log_zr.iter()) {
            let dx = x - x_mean;
            xy_cov += dx * (y - y_mean);
            x_var += dx * dx;
        }

        self.slope = if x_var != 0.0 { xy_cov / x_var } else { 0.0 };
        self.intercept = y_mean - self.slope * x_mean;
    }

    fn compute_switch(&mut self, pairs: &[(u64, usize)]) {
        for i in 0..pairs.len() {
            let (r_i, nr_i) = pairs[i];
            if i + 1 == pairs.len() || pairs[i + 1].0 != r_i + 1 {
                self.switch_at = r_i;
                return;
            }
            let nr_next = pairs[i + 1].1;
            let smooth_r_star = ((r_i + 1) as f64) * self.smoothed_nr_unchecked(r_i + 1)
                / self.smoothed_nr_unchecked(r_i);
            let unsmooth_r_star = ((r_i + 1) as f64) * (nr_next as f64) / (nr_i as f64);
            let std_dev = Self::variance(r_i, nr_i, nr_next).sqrt();
            if (unsmooth_r_star - smooth_r_star).abs() <= DEFAULT_SGT_CONFIDENCE_FACTOR * std_dev {
                self.switch_at = r_i;
                return;
            }
        }
    }

    fn variance(r: u64, nr: usize, nr_1: usize) -> f64 {
        let r_f = r as f64;
        let nr_f = nr as f64;
        let nr_1_f = nr_1 as f64;
        (r_f + 1.0).powi(2) * (nr_1_f / (nr_f * nr_f)) * (1.0 + nr_1_f / nr_f)
    }

    fn compute_renormal(&mut self, pairs: &[(u64, usize)]) {
        let mut prob_cov = 0.0_f64;
        for &(r_i, nr_i) in pairs {
            prob_cov += (nr_i as f64) * self.prob_measure(r_i);
        }
        if prob_cov > 0.0 {
            self.renormal = (1.0 - self.prob_measure(0)) / prob_cov;
        }
    }

    fn smoothed_nr_unchecked(&self, r: u64) -> f64 {
        (self.intercept + self.slope * (r as f64).ln()).exp()
    }

    fn prob_measure(&self, count: u64) -> f64 {
        let n = self.freqdist.n();
        if count == 0 {
            if n == 0 {
                return 1.0;
            }
            let nr1 = self.r_nr_nonzero.get(&1).copied().unwrap_or(0);
            return (nr1 as f64) / (n as f64);
        }

        let (er_next, er) = if self.switch_at > count {
            let next = self.r_nr_nonzero.get(&(count + 1)).copied().unwrap_or(0) as f64;
            let curr = self.r_nr_nonzero.get(&count).copied().unwrap_or(0) as f64;
            (next, curr)
        } else {
            (
                self.smoothed_nr_unchecked(count + 1),
                self.smoothed_nr_unchecked(count),
            )
        };

        if er == 0.0 || n == 0 {
            return 0.0;
        }
        let r_star = ((count + 1) as f64) * er_next / er;
        r_star / (n as f64)
    }

    /// Evaluate the smoothed frequency-of-frequencies curve $S(r)$ for `r >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn smoothed_nr(&self, r: u64) -> Result<f64> {
        if r == 0 {
            return Err(NltkError::invalid_argument(
                "r",
                "frequency r must be at least 1 for smoothed_nr",
            ));
        }
        Ok(self.smoothed_nr_unchecked(r))
    }

    /// Return the underlying [`FreqDist`].
    pub fn freqdist(&self) -> &FreqDist<T> {
        &self.freqdist
    }
}

impl<T: Ord + Clone + Send + Sync> ProbDistI<T> for SimpleGoodTuringProbDist<T> {
    fn prob(&self, sample: &T) -> f64 {
        if self.freqdist.n() == 0 {
            return 1.0 / (self.bins as f64);
        }
        let count = self.freqdist.count(sample);
        let p = self.prob_measure(count);
        if count == 0 {
            let unseen_bins = self.bins - self.freqdist.b();
            if unseen_bins == 0 {
                0.0
            } else {
                p / (unseen_bins as f64)
            }
        } else {
            p * self.renormal
        }
    }

    fn max(&self) -> Option<&T> {
        self.freqdist.max()
    }

    fn samples(&self) -> Vec<&T> {
        self.freqdist.samples()
    }

    fn discount(&self) -> f64 {
        let n = self.freqdist.n();
        if n == 0 {
            0.0
        } else {
            self.smoothed_nr_unchecked(1) / (n as f64)
        }
    }
}

// DD:DQ-32 — Implement trigram-based Kneser-Ney backoff probability estimator.
/// Trigram-based Kneser-Ney backoff probability distribution.
#[derive(Debug, Clone, PartialEq)]
pub struct KneserNeyProbDist<T: Ord + Clone> {
    trigrams: FreqDist<(T, T, T)>,
    discount: f64,
    bigrams: BTreeMap<(T, T), u64>,
    wordtypes_after: BTreeMap<(T, T), u64>,
    trigrams_contain: BTreeMap<T, u64>,
    wordtypes_before: BTreeMap<(T, T), u64>,
}

impl<T: Ord + Clone> KneserNeyProbDist<T> {
    /// Construct a [`KneserNeyProbDist`] from a trigram [`FreqDist`] and optional discount.
    ///
    /// When `discount` is `None`, [`DEFAULT_KNESER_NEY_DISCOUNT`] (`0.75`) is used. Discounts
    /// outside `[0.0, 1.0]` or non-finite values are rejected.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn new(trigrams: FreqDist<(T, T, T)>, discount: Option<f64>) -> Result<Self> {
        let d = discount.unwrap_or(DEFAULT_KNESER_NEY_DISCOUNT);
        validate_finite("discount", d)?;
        if !(0.0..=1.0).contains(&d) {
            return Err(NltkError::invalid_argument(
                "discount",
                "Kneser-Ney discount must be within [0.0, 1.0]",
            ));
        }

        let mut bigrams: BTreeMap<(T, T), u64> = BTreeMap::new();
        let mut wordtypes_after: BTreeMap<(T, T), u64> = BTreeMap::new();
        let mut trigrams_contain: BTreeMap<T, u64> = BTreeMap::new();
        let mut wordtypes_before: BTreeMap<(T, T), u64> = BTreeMap::new();

        for ((w0, w1, w2), count) in trigrams.iter() {
            let prefix = (w0.clone(), w1.clone());
            let suffix = (w1.clone(), w2.clone());
            let entry = bigrams.entry(prefix.clone()).or_insert(0);
            *entry = entry.checked_add(count).ok_or_else(|| {
                NltkError::invalid_argument("trigrams", "bigram count overflowed u64")
            })?;
            *wordtypes_after.entry(prefix).or_insert(0) += 1;
            *trigrams_contain.entry(w1.clone()).or_insert(0) += 1;
            *wordtypes_before.entry(suffix).or_insert(0) += 1;
        }

        Ok(Self {
            trigrams,
            discount: d,
            bigrams,
            wordtypes_after,
            trigrams_contain,
            wordtypes_before,
        })
    }

    /// Return the underlying trigram [`FreqDist`].
    pub fn freqdist(&self) -> &FreqDist<(T, T, T)> {
        &self.trigrams
    }
}

impl<T: Ord + Clone + Send + Sync> ProbDistI<(T, T, T)> for KneserNeyProbDist<T> {
    fn prob(&self, sample: &(T, T, T)) -> f64 {
        let (w0, w1, w2) = sample;
        let prefix = (w0.clone(), w1.clone());

        let count = self.trigrams.count(sample);
        if count > 0 {
            let bigram_count = self.bigrams.get(&prefix).copied().unwrap_or(0);
            if bigram_count == 0 {
                return 0.0;
            }
            return ((count as f64) - self.discount).max(0.0) / (bigram_count as f64);
        }

        let suffix = (w1.clone(), w2.clone());
        if let (Some(&bigram_count), Some(&bfr)) = (
            self.bigrams.get(&prefix),
            self.wordtypes_before.get(&suffix),
        ) {
            if bigram_count == 0 {
                return 0.0;
            }
            let aftr = self.wordtypes_after.get(&prefix).copied().unwrap_or(0) as f64;
            let contain = self.trigrams_contain.get(w1).copied().unwrap_or(0) as f64;
            let beta_denom = contain - aftr;
            if beta_denom <= 0.0 {
                return 0.0;
            }
            let leftover_prob = (aftr * self.discount) / (bigram_count as f64);
            let beta = (bfr as f64) / beta_denom;
            return leftover_prob * beta;
        }

        0.0
    }

    fn max(&self) -> Option<&(T, T, T)> {
        self.trigrams.max()
    }

    fn samples(&self) -> Vec<&(T, T, T)> {
        self.trigrams.samples()
    }

    fn discount(&self) -> f64 {
        self.discount
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync_static<T: Send + Sync + 'static>() {}

    #[test]
    fn types_are_send_sync_static() {
        assert_send_sync_static::<FreqDist<String>>();
        assert_send_sync_static::<ConditionalFreqDist<String, String>>();
        assert_send_sync_static::<DictionaryProbDist<String>>();
        assert_send_sync_static::<UniformProbDist<String>>();
        assert_send_sync_static::<MLEProbDist<String>>();
        assert_send_sync_static::<LidstoneProbDist<String>>();
        assert_send_sync_static::<LaplaceProbDist<String>>();
        assert_send_sync_static::<ELEProbDist<String>>();
        assert_send_sync_static::<WittenBellProbDist<String>>();
        assert_send_sync_static::<SimpleGoodTuringProbDist<String>>();
        assert_send_sync_static::<KneserNeyProbDist<String>>();
        assert_send_sync_static::<ConditionalProbDist<String, String, MLEProbDist<String>>>();
        assert_send_sync_static::<DictionaryConditionalProbDist<String, String, MLEProbDist<String>>>(
        );
    }

    #[test]
    fn freqdist_determinism_and_set_algebra_parity() {
        // Golden parity against nltk/test/probability.doctest.
        let fd_a = FreqDist::from_iter_checked("abbb".chars()).unwrap();
        let fd_b = FreqDist::from_iter_checked("bcc".chars()).unwrap();

        let sum = fd_a.add(&fd_b).unwrap();
        assert_eq!(sum.most_common(None), vec![(&'b', 4), (&'c', 2), (&'a', 1)]);

        let fd_c = FreqDist::from_iter_checked("abbbc".chars()).unwrap();
        let fd_d = FreqDist::from_iter_checked("bccd".chars()).unwrap();
        let diff = fd_c.sub(&fd_d);
        assert_eq!(diff.most_common(None), vec![(&'b', 2), (&'a', 1)]);

        let uni = fd_a.union(&fd_b).unwrap();
        assert_eq!(uni.most_common(None), vec![(&'b', 3), (&'c', 2), (&'a', 1)]);

        let inter = fd_a.intersect(&fd_b);
        assert_eq!(inter.most_common(None), vec![(&'b', 1)]);

        // Tie-breaking determinism regardless of insertion order.
        let fd_order_1 =
            FreqDist::from_iter_checked(["zeta", "alpha", "beta", "alpha", "beta"]).unwrap();
        let fd_order_2 =
            FreqDist::from_iter_checked(["beta", "zeta", "alpha", "beta", "alpha"]).unwrap();
        assert_eq!(fd_order_1.max(), Some(&"alpha"));
        assert_eq!(fd_order_2.max(), Some(&"alpha"));
        assert_eq!(
            fd_order_1.most_common(None),
            vec![(&"alpha", 2), (&"beta", 2), (&"zeta", 1)]
        );
        assert_eq!(fd_order_1.most_common(None), fd_order_2.most_common(None));
        assert_eq!(fd_order_1.hapaxes(), vec![&"zeta"]);

        // Empty FreqDist edge behavior.
        let empty = FreqDist::<String>::new();
        assert_eq!(empty.max(), None);
        assert_eq!(empty.freq(&"x".to_string()), 0.0);
        assert_eq!(empty.tabulate(None, false), "");
    }

    #[test]
    fn freqdist_overflow_rejected() {
        let mut fd = FreqDist::new();
        fd.increment_by("x", u64::MAX).unwrap();
        assert!(matches!(
            fd.increment("x"),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(matches!(
            fd.increment("y"),
            Err(NltkError::InvalidArgument { .. })
        ));
    }

    #[test]
    fn cfd_tabulate_does_not_mutate_missing_conditions() {
        // Parity with nltk/test/unit/test_cfd_mutation.py.
        let empty = ConditionalFreqDist::<String, String>::new();
        assert!(empty.conditions().is_empty());
        assert_eq!(empty.tabulate(Some(&["BUG".to_string()]), None, false), "");
        assert!(empty.conditions().is_empty());

        let cfd = ConditionalFreqDist::from_pairs([
            (3usize, "the"),
            (3, "the"),
            (3, "dog"),
            (5, "mouse"),
        ])
        .unwrap();
        let table = cfd.tabulate(None, None, false);
        assert!(table.contains("dog"));
        assert!(table.contains("mouse"));
        assert!(table.contains("the"));
    }

    #[test]
    fn log_operations_entropy_and_log_likelihood() {
        assert_eq!(sum_logs(&[]).unwrap(), NINF);
        let added = add_logs(0.0, 0.0).unwrap();
        assert!((added - 1.0).abs() < 1e-12);
        let far = add_logs(-200.0, -1.0).unwrap();
        assert!((far - (-1.0)).abs() < 1e-12);

        assert!(matches!(
            add_logs(f64::NAN, 0.0),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(matches!(
            sum_logs(&[0.0, f64::INFINITY]),
            Err(NltkError::InvalidArgument { .. })
        ));

        let uniform = UniformProbDist::new(["a", "b", "c", "d"]).unwrap();
        assert!((entropy(&uniform).unwrap() - 2.0).abs() < 1e-12);
        assert!((log_likelihood(&uniform, &uniform).unwrap() - (-2.0)).abs() < 1e-12);

        // Zero-probability term in DictionaryProbDist must contribute 0 to entropy.
        let dict = DictionaryProbDist::new(
            BTreeMap::from([("a", 0.5), ("b", 0.5), ("c", 0.0)]),
            false,
            false,
        )
        .unwrap();
        assert!((entropy(&dict).unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn simple_good_turing_and_mle_golden_parity() {
        // Golden parity against nltk/test/probability.doctest Issue 175.
        let fd = FreqDist::from_counts([
            ("a", 1),
            ("b", 1),
            ("c", 2),
            ("d", 3),
            ("e", 4),
            ("f", 4),
            ("g", 4),
            ("h", 5),
            ("i", 5),
            ("j", 6),
            ("k", 6),
            ("l", 6),
            ("m", 7),
            ("n", 7),
            ("o", 8),
            ("p", 9),
            ("q", 10),
        ])
        .unwrap();
        assert_eq!(fd.n(), 88);
        assert_eq!(fd.b(), 17);

        let mle = MLEProbDist::new(fd.clone());
        assert!((mle.prob(&"a") - (1.0 / 88.0)).abs() < 1e-12);

        let sgt = SimpleGoodTuringProbDist::new(fd, None).unwrap();
        assert!((sgt.prob(&"a") - 0.017_649_766_667_026_317).abs() < 1e-12);
        assert!((sgt.prob(&"o") - 0.084_330_502_153_404_1).abs() < 1e-12);
        assert!((sgt.prob(&"z") - 0.022_727_272_727_272_728).abs() < 1e-12);
        assert!((sgt.prob(&"foobar") - 0.022_727_272_727_272_728).abs() < 1e-12);

        // Empty FreqDist edge behavior for SGT.
        let empty_sgt = SimpleGoodTuringProbDist::new(FreqDist::<&str>::new(), Some(4)).unwrap();
        assert!((empty_sgt.prob(&"x") - 0.25).abs() < 1e-12);
        assert_eq!(empty_sgt.discount(), 0.0);
    }

    #[test]
    fn lidstone_laplace_ele_witten_bell_and_kneser_ney() {
        let fd = FreqDist::from_iter_checked(["a", "a", "b"]).unwrap();

        let lid = LidstoneProbDist::new(fd.clone(), 0.5, Some(4)).unwrap();
        let ele = ELEProbDist::new(fd.clone(), Some(4)).unwrap();
        let lap = LaplaceProbDist::new(fd.clone(), Some(4)).unwrap();
        assert!((lid.prob(&"a") - ele.prob(&"a")).abs() < 1e-12);
        assert!((lid.prob(&"a") - 2.5 / 5.0).abs() < 1e-12);
        assert!((lap.prob(&"a") - 3.0 / 7.0).abs() < 1e-12);
        assert!((lap.discount() - 4.0 / 7.0).abs() < 1e-12);

        // Reject bins < B or negative gamma.
        assert!(LidstoneProbDist::new(fd.clone(), 0.5, Some(1)).is_err());
        assert!(LidstoneProbDist::new(fd.clone(), -0.1, Some(4)).is_err());

        // Witten-Bell safe Z == 0 defense and unseen smoothing.
        let wb_no_unseen = WittenBellProbDist::new(fd.clone(), None).unwrap();
        assert_eq!(wb_no_unseen.prob(&"unseen"), 0.0);
        assert!((wb_no_unseen.prob(&"a") - 2.0 / 5.0).abs() < 1e-12);
        assert!((wb_no_unseen.discount() - 2.0 / 5.0).abs() < 1e-12);

        let wb_with_unseen = WittenBellProbDist::new(fd, Some(4)).unwrap();
        assert!((wb_with_unseen.prob(&"unseen") - 2.0 / (2.0 * 5.0)).abs() < 1e-12);

        // Kneser-Ney trigram estimator including backoff.
        let trigrams = FreqDist::from_iter_checked([
            ("a", "b", "c"),
            ("a", "b", "c"),
            ("a", "b", "d"),
            ("x", "b", "e"),
            ("y", "b", "e"),
        ])
        .unwrap();
        let kn = KneserNeyProbDist::new(trigrams, None).unwrap();
        assert!((kn.discount() - 0.75).abs() < 1e-12);
        // Seen trigram: (2 - 0.75) / 3 = 1.25 / 3
        assert!((kn.prob(&("a", "b", "c")) - (1.25 / 3.0)).abs() < 1e-12);
        // Backoff trigram ("a", "b", "e"):
        // aftr("a","b") = 2, bigrams("a","b") = 3, bfr("b","e") = 2, contain("b") = 4
        // leftover = (2 * 0.75) / 3 = 0.5, beta = 2 / (4 - 2) = 1.0 => 0.5
        assert!((kn.prob(&("a", "b", "e")) - 0.5).abs() < 1e-12);
        assert_eq!(kn.prob(&("z", "z", "z")), 0.0);
    }

    #[test]
    fn sample_at_validation_and_determinism() {
        let dict =
            DictionaryProbDist::new(BTreeMap::from([("a", 0.25), ("b", 0.75)]), false, false)
                .unwrap();
        assert_eq!(dict.sample_at(0.0).unwrap(), Some(&"a"));
        assert_eq!(dict.sample_at(0.24).unwrap(), Some(&"a"));
        assert_eq!(dict.sample_at(0.25).unwrap(), Some(&"b"));
        assert_eq!(dict.sample_at(0.999).unwrap(), Some(&"b"));

        assert!(dict.sample_at(-0.01).is_err());
        assert!(dict.sample_at(1.0).is_err());
        assert!(dict.sample_at(f64::NAN).is_err());
        assert!(dict.sample_at(f64::INFINITY).is_err());

        let empty_mle = MLEProbDist::new(FreqDist::<&str>::new());
        assert_eq!(empty_mle.sample_at(0.5).unwrap(), None);
    }

    #[test]
    fn conditional_probdists_work() {
        let cfd = ConditionalFreqDist::from_pairs([("c1", "a"), ("c1", "a"), ("c2", "b")]).unwrap();
        let cpd = ConditionalProbDist::new(&cfd, |fd| Ok(MLEProbDist::new(fd.clone()))).unwrap();
        assert_eq!(cpd.conditions(), vec![&"c1", &"c2"]);
        assert_eq!(cpd.get(&"c1").unwrap().prob(&"a"), 1.0);
        assert!(cpd.get(&"missing").is_none());

        let mut map = BTreeMap::new();
        map.insert(
            "x",
            MLEProbDist::new(FreqDist::from_iter_checked(["a", "b"]).unwrap()),
        );
        let dcpd = DictionaryConditionalProbDist::new(map);
        assert!((dcpd.get(&"x").unwrap().prob(&"a") - 0.5).abs() < 1e-12);
    }
}
