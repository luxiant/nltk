//! Inter-annotator agreement coefficients (Artstein & Poesio, 2007):
//! `avg_Ao`, `S`, `pi`, `kappa`, `multi_kappa`, `alpha`, and `weighted_kappa`.

use std::collections::{BTreeMap, BTreeSet};

use nltk_resf_infra::{NltkError, Result};

use super::distance::binary_distance;

/// Maximum distinct labels accepted by [`AnnotationTask`] (CWE-407 O(|K|^2) bound).
// DD:DQ-60 — Named upper bound preventing quadratic disagreement loop DoS.
// DD:DQ-65 — Align MAX_AGREEMENT_LABELS with upstream agreement.py (10_000).
pub const MAX_AGREEMENT_LABELS: usize = 10_000;

const CLOSE_TOL: f64 = 1e-9;

/// Single annotation record `(coder, item, label)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Annotation<C, I, L> {
    /// Identifier of the annotator (coder).
    pub coder: C,
    /// Identifier of the annotated item.
    pub item: I,
    /// Label assigned to `item` by `coder`.
    pub label: L,
}

/// Deterministic inter-annotator agreement task backed by `BTreeSet` and `BTreeMap`.
// DD:F-3 — Deterministic BTreeMap/BTreeSet storage and Send + Sync compatibility.
// DD:DQ-65 — Implement AnnotationTask with avg_Ao, pi, S, kappa, multi_kappa, alpha, weighted_kappa, and missing_values.
#[derive(Debug, Clone)]
pub struct AnnotationTask<C: Ord + Clone, I: Ord + Clone, L: Ord + Clone, D = fn(&L, &L) -> f64> {
    distance: D,
    coders: BTreeSet<C>,
    items: BTreeSet<I>,
    labels: BTreeSet<L>,
    data: Vec<Annotation<C, I, L>>,
    missing_values: BTreeSet<L>,
}

impl<C: Ord + Clone, I: Ord + Clone, L: Ord + Clone> AnnotationTask<C, I, L, fn(&L, &L) -> f64> {
    /// Create a new `AnnotationTask` using the default [`binary_distance`] metric.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new<It>(data: It) -> Result<Self>
    where
        It: IntoIterator<Item = (C, I, L)>,
    {
        Self::with_distance_and_missing(data, binary_distance_fn::<L>, BTreeSet::new())
    }

    /// Create a new `AnnotationTask` using [`binary_distance`] and a set of missing-value
    /// placeholder labels that are ignored during loading (Issues #2865/#2732).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn with_missing_values<It>(data: It, missing_values: BTreeSet<L>) -> Result<Self>
    where
        It: IntoIterator<Item = (C, I, L)>,
    {
        Self::with_distance_and_missing(data, binary_distance_fn::<L>, missing_values)
    }
}

fn binary_distance_fn<L: PartialEq>(a: &L, b: &L) -> f64 {
    binary_distance(a, b)
}

impl<C, I, L, D> AnnotationTask<C, I, L, D>
where
    C: Ord + Clone,
    I: Ord + Clone,
    L: Ord + Clone,
    D: Fn(&L, &L) -> f64,
{
    /// Create an `AnnotationTask` with a custom pairwise label distance function.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn with_distance<It>(data: It, distance: D) -> Result<Self>
    where
        It: IntoIterator<Item = (C, I, L)>,
    {
        Self::with_distance_and_missing(data, distance, BTreeSet::new())
    }

    /// Create an `AnnotationTask` with both a custom distance function and missing-value placeholders.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_distance_and_missing<It>(
        data: It,
        distance: D,
        missing_values: BTreeSet<L>,
    ) -> Result<Self>
    where
        It: IntoIterator<Item = (C, I, L)>,
    {
        let mut task = Self {
            distance,
            coders: BTreeSet::new(),
            items: BTreeSet::new(),
            labels: BTreeSet::new(),
            data: Vec::new(),
            missing_values,
        };
        task.load_array(data)?;
        Ok(task)
    }

    /// Append `(coder, item, label)` triples to this task, dropping any `missing_values`
    /// and enforcing [`MAX_AGREEMENT_LABELS`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn load_array<It>(&mut self, array: It) -> Result<()>
    where
        It: IntoIterator<Item = (C, I, L)>,
    {
        for (coder, item, label) in array {
            if self.missing_values.contains(&label) {
                continue;
            }
            self.coders.insert(coder.clone());
            self.items.insert(item.clone());
            self.labels.insert(label.clone());
            if self.labels.len() > MAX_AGREEMENT_LABELS {
                return Err(NltkError::invalid_argument(
                    "data",
                    format!(
                        "AnnotationTask exceeded MAX_AGREEMENT_LABELS ({MAX_AGREEMENT_LABELS})"
                    ),
                ));
            }
            self.data.push(Annotation { coder, item, label });
        }
        Ok(())
    }

    /// Return the set of distinct coders.
    #[must_use]
    pub fn coders(&self) -> &BTreeSet<C> {
        &self.coders
    }

    /// Return the set of distinct items.
    #[must_use]
    pub fn items(&self) -> &BTreeSet<I> {
        &self.items
    }

    /// Return the set of distinct labels.
    #[must_use]
    pub fn labels(&self) -> &BTreeSet<L> {
        &self.labels
    }

    /// Return the loaded annotation records.
    #[must_use]
    pub fn data(&self) -> &[Annotation<C, I, L>] {
        &self.data
    }

    /// Count of annotations with label `k` (`Nk`).
    #[must_use]
    pub fn nk(&self, k: &L) -> usize {
        self.data.iter().filter(|a| &a.label == k).count()
    }

    /// Count of annotations for item `i` with label `k` (`Nik`).
    #[must_use]
    pub fn nik(&self, i: &I, k: &L) -> usize {
        self.data
            .iter()
            .filter(|a| &a.item == i && &a.label == k)
            .count()
    }

    /// Count of annotations by coder `c` with label `k` (`Nck`).
    #[must_use]
    pub fn nck(&self, c: &C, k: &L) -> usize {
        self.data
            .iter()
            .filter(|a| &a.coder == c && &a.label == k)
            .count()
    }

    fn eval_distance(&self, a: &L, b: &L) -> Result<f64> {
        let d = (self.distance)(a, b);
        if !d.is_finite() {
            return Err(NltkError::domain(
                "metrics",
                "AnnotationTask distance function returned a non-finite value",
            ));
        }
        Ok(d)
    }

    fn find_pair_labels(&self, c_a: &C, c_b: &C) -> Result<Vec<(&L, &L)>> {
        if self.items.is_empty() {
            return Err(NltkError::domain(
                "metrics",
                "AnnotationTask has no items to evaluate",
            ));
        }
        let mut by_item: BTreeMap<&I, (Option<&L>, Option<&L>)> = BTreeMap::new();
        for ann in &self.data {
            if &ann.coder == c_a {
                by_item.entry(&ann.item).or_insert((None, None)).0 = Some(&ann.label);
            } else if &ann.coder == c_b {
                by_item.entry(&ann.item).or_insert((None, None)).1 = Some(&ann.label);
            }
        }
        let mut pairs = Vec::with_capacity(self.items.len());
        for item in &self.items {
            match by_item.get(item) {
                Some((Some(la), Some(lb))) => pairs.push((*la, *lb)),
                _ => {
                    return Err(NltkError::domain(
                        "metrics",
                        "AnnotationTask requires every coder pair to annotate every item for pairwise coefficients",
                    ));
                }
            }
        }
        Ok(pairs)
    }

    fn pairwise_average<F>(&self, mut f: F) -> Result<f64>
    where
        F: FnMut(&C, &C) -> Result<f64>,
    {
        if self.coders.len() < 2 {
            return Err(NltkError::domain(
                "metrics",
                "AnnotationTask requires at least 2 coders for agreement calculation",
            ));
        }
        let coder_list: Vec<&C> = self.coders.iter().collect();
        let mut total = 0.0_f64;
        let mut count = 0usize;
        for i in 0..coder_list.len() {
            for j in (i + 1)..coder_list.len() {
                total += f(coder_list[i], coder_list[j])?;
                count += 1;
            }
        }
        Ok(total / count as f64)
    }

    fn chance_corrected_agreement(observed: f64, expected: f64) -> Result<f64> {
        if (expected - 1.0).abs() <= CLOSE_TOL {
            if (observed - 1.0).abs() <= CLOSE_TOL {
                return Ok(1.0);
            }
            return Err(NltkError::domain(
                "metrics",
                format!(
                    "expected agreement is 1.0 but observed agreement is {observed:.4}; distance function may violate distance(l, l) = 0"
                ),
            ));
        }
        Ok((observed - expected) / (1.0 - expected))
    }

    /// Observed agreement between two coders `c_a` and `c_b` across all items (`Ao`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    // DD:DQ-65 — Preserve Artstein & Poesio / NLTK Ao method name.
    #[allow(non_snake_case)]
    pub fn Ao(&self, c_a: &C, c_b: &C) -> Result<f64> {
        let pairs = self.find_pair_labels(c_a, c_b)?;
        let mut sum = 0.0_f64;
        for (la, lb) in pairs {
            sum += 1.0 - self.eval_distance(la, lb)?;
        }
        Ok(sum / self.items.len() as f64)
    }

    /// Average observed agreement across all coder pairs (`avg_Ao`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    // DD:DQ-65 — Preserve NLTK AnnotationTask::avg_Ao method name.
    #[allow(non_snake_case)]
    pub fn avg_Ao(&self) -> Result<f64> {
        self.pairwise_average(|a, b| self.Ao(a, b))
    }

    /// Bennett, Albert & Goldstein (1954) `S` coefficient.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    // DD:DQ-65 — Preserve NLTK AnnotationTask::S method name.
    #[allow(non_snake_case)]
    pub fn S(&self) -> Result<f64> {
        if self.labels.is_empty() {
            return Err(NltkError::domain(
                "metrics",
                "cannot calculate S: no data present",
            ));
        }
        let ae = 1.0 / self.labels.len() as f64;
        Self::chance_corrected_agreement(self.avg_Ao()?, ae)
    }

    /// Scott (1955) / Siegel & Castellan (1988) multi-coder `pi` coefficient.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    // DD:DQ-65 — Implement AnnotationTask::pi.
    pub fn pi(&self) -> Result<f64> {
        if self.items.is_empty() || self.coders.len() < 2 {
            return Err(NltkError::domain(
                "metrics",
                "cannot calculate pi: requires at least 2 coders and 1 item",
            ));
        }
        let mut label_freqs: BTreeMap<&L, u64> = BTreeMap::new();
        for ann in &self.data {
            *label_freqs.entry(&ann.label).or_insert(0) += 1;
        }
        let sum_sq: f64 = label_freqs.values().map(|&f| (f as f64).powi(2)).sum();
        let denom = ((self.items.len() * self.coders.len()) as f64).powi(2);
        let ae = sum_sq / denom;
        Self::chance_corrected_agreement(self.avg_Ao()?, ae)
    }

    /// Expected agreement between `c_a` and `c_b` for Cohen's kappa (`Ae_kappa`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    #[allow(non_snake_case)]
    pub fn Ae_kappa(&self, c_a: &C, c_b: &C) -> Result<f64> {
        if self.items.is_empty() {
            return Err(NltkError::domain(
                "metrics",
                "cannot calculate Ae_kappa: no items present",
            ));
        }
        let nitems = self.items.len() as f64;
        let mut counts_a: BTreeMap<&L, u64> = BTreeMap::new();
        let mut counts_b: BTreeMap<&L, u64> = BTreeMap::new();
        for ann in &self.data {
            if &ann.coder == c_a {
                *counts_a.entry(&ann.label).or_insert(0) += 1;
            } else if &ann.coder == c_b {
                *counts_b.entry(&ann.label).or_insert(0) += 1;
            }
        }
        let mut ae = 0.0_f64;
        for label in &self.labels {
            let ca = counts_a.get(label).copied().unwrap_or(0) as f64;
            let cb = counts_b.get(label).copied().unwrap_or(0) as f64;
            ae += (ca / nitems) * (cb / nitems);
        }
        Ok(ae)
    }

    /// Cohen (1960) kappa between a single pair of coders.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn kappa_pairwise(&self, c_a: &C, c_b: &C) -> Result<f64> {
        let ae = self.Ae_kappa(c_a, c_b)?;
        Self::chance_corrected_agreement(self.Ao(c_a, c_b)?, ae)
    }

    /// Cohen (1960) kappa averaged across all pairs of coders.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    // DD:DQ-65 — Implement AnnotationTask::kappa.
    pub fn kappa(&self) -> Result<f64> {
        self.pairwise_average(|a, b| self.kappa_pairwise(a, b))
    }

    /// Davies & Fleiss (1982) multi-coder kappa.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    // DD:DQ-65 — Implement AnnotationTask::multi_kappa.
    pub fn multi_kappa(&self) -> Result<f64> {
        let ae = self.pairwise_average(|a, b| self.Ae_kappa(a, b))?;
        Self::chance_corrected_agreement(self.avg_Ao()?, ae)
    }

    /// Observed disagreement between two coders for weighted kappa (`Do_Kw_pairwise`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    #[allow(non_snake_case)]
    pub fn Do_Kw_pairwise(&self, c_a: &C, c_b: &C, max_distance: f64) -> Result<f64> {
        if !max_distance.is_finite() || max_distance <= 0.0 {
            return Err(NltkError::invalid_argument(
                "max_distance",
                "max_distance must be finite and positive",
            ));
        }
        let pairs = self.find_pair_labels(c_a, c_b)?;
        let mut total = 0.0_f64;
        for (la, lb) in pairs {
            total += self.eval_distance(la, lb)?;
        }
        Ok(total / (self.items.len() as f64 * max_distance))
    }

    /// Observed disagreement averaged over all coder pairs (`Do_Kw`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    #[allow(non_snake_case)]
    pub fn Do_Kw(&self, max_distance: f64) -> Result<f64> {
        self.pairwise_average(|a, b| self.Do_Kw_pairwise(a, b, max_distance))
    }

    /// Cohen (1968) weighted kappa between a single pair of coders.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn weighted_kappa_pairwise(&self, c_a: &C, c_b: &C, max_distance: f64) -> Result<f64> {
        if !max_distance.is_finite() || max_distance <= 0.0 {
            return Err(NltkError::invalid_argument(
                "max_distance",
                "max_distance must be finite and positive",
            ));
        }
        if self.items.is_empty() {
            return Err(NltkError::domain(
                "metrics",
                "cannot calculate weighted_kappa: no items present",
            ));
        }
        let mut counts_a: BTreeMap<&L, u64> = BTreeMap::new();
        let mut counts_b: BTreeMap<&L, u64> = BTreeMap::new();
        for ann in &self.data {
            if &ann.coder == c_a {
                *counts_a.entry(&ann.label).or_insert(0) += 1;
            } else if &ann.coder == c_b {
                *counts_b.entry(&ann.label).or_insert(0) += 1;
            }
        }
        let mut total = 0.0_f64;
        for j in &self.labels {
            let ca = counts_a.get(j).copied().unwrap_or(0) as f64;
            if ca == 0.0 {
                continue;
            }
            for l in &self.labels {
                let cb = counts_b.get(l).copied().unwrap_or(0) as f64;
                if cb == 0.0 {
                    continue;
                }
                total += ca * cb * self.eval_distance(j, l)?;
            }
        }
        let de = total / (max_distance * (self.items.len() as f64).powi(2));
        let do_val = self.Do_Kw_pairwise(c_a, c_b, max_distance)?;
        if de.abs() <= CLOSE_TOL {
            if do_val.abs() <= CLOSE_TOL {
                return Ok(1.0);
            }
            return Err(NltkError::domain(
                "metrics",
                "expected disagreement is 0.0 while observed disagreement is non-zero",
            ));
        }
        Ok(1.0 - (do_val / de))
    }

    /// Cohen (1968) weighted kappa averaged over all coder pairs.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn weighted_kappa(&self, max_distance: f64) -> Result<f64> {
        self.pairwise_average(|a, b| self.weighted_kappa_pairwise(a, b, max_distance))
    }

    fn disagreement(&self, label_freqs: &BTreeMap<&L, u64>) -> Result<f64> {
        let total_labels: u64 = label_freqs.values().sum();
        if total_labels < 2 {
            return Err(NltkError::domain(
                "metrics",
                "disagreement requires at least 2 annotations",
            ));
        }
        let mut pairs = 0.0_f64;
        for (j, &nj) in label_freqs {
            for (l, &nl) in label_freqs {
                pairs += (nj as f64 * nl as f64) * self.eval_distance(l, j)?;
            }
        }
        Ok(pairs / (total_labels as f64 * (total_labels - 1) as f64))
    }

    /// Krippendorff's (1980) `alpha`, tolerating missing annotations by ignoring items
    /// annotated by fewer than 2 coders.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    // DD:DQ-65 — Implement AnnotationTask::alpha with missing-value support.
    pub fn alpha(&self) -> Result<f64> {
        if self.labels.is_empty() {
            return Err(NltkError::domain(
                "metrics",
                "cannot calculate alpha: no data present",
            ));
        }
        if self.labels.len() == 1 {
            return Ok(1.0);
        }
        if self.coders.len() == 1 && self.items.len() == 1 {
            return Err(NltkError::domain(
                "metrics",
                "cannot calculate alpha: only one coder and item present",
            ));
        }

        let mut by_item: BTreeMap<&I, Vec<&L>> = BTreeMap::new();
        for ann in &self.data {
            by_item.entry(&ann.item).or_default().push(&ann.label);
        }

        let mut all_valid_freqs: BTreeMap<&L, u64> = BTreeMap::new();
        let mut total_do = 0.0_f64;
        let mut total_valid_ratings = 0u64;

        for labels in by_item.values() {
            if labels.len() < 2 {
                continue;
            }
            let mut item_freqs: BTreeMap<&L, u64> = BTreeMap::new();
            for &lbl in labels {
                *item_freqs.entry(lbl).or_insert(0) += 1;
                *all_valid_freqs.entry(lbl).or_insert(0) += 1;
            }
            let count = labels.len() as u64;
            total_valid_ratings += count;
            total_do += self.disagreement(&item_freqs)? * count as f64;
        }

        if total_valid_ratings == 0 {
            return Err(NltkError::domain(
                "metrics",
                "cannot calculate alpha: no item has at least 2 annotations",
            ));
        }
        if all_valid_freqs.len() == 1 {
            return Ok(1.0);
        }

        let do_val = total_do / total_valid_ratings as f64;
        let de = self.disagreement(&all_valid_freqs)?;
        if de.abs() <= CLOSE_TOL {
            return Ok(1.0);
        }
        Ok(1.0 - do_val / de)
    }
}
