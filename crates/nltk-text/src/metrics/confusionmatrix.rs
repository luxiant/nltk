//! Sparse deterministic confusion matrix with O(n) construction and O(1) per-label reporting.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use nltk_resf_infra::{NltkError, Result};

/// Formatting options for [`ConfusionMatrix::pretty_format`].
// DD:DQ-16 — Provide Default and builder methods on formatting option structs.
// DD:DQ-64 — Configure ConfusionMatrix pretty_format rendering options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrettyFormatOptions {
    /// Display cell percentages relative to total count instead of raw counts.
    pub show_percents: bool,
    /// Display label names inside chart headers (true) or numeric indices with a key (false).
    pub values_in_chart: bool,
    /// Optional cap on the number of labels rendered.
    pub truncate: Option<usize>,
    /// Sort labels descending by reference row count before rendering.
    pub sort_by_count: bool,
}

impl Default for PrettyFormatOptions {
    fn default() -> Self {
        Self {
            show_percents: false,
            values_in_chart: true,
            truncate: None,
            sort_by_count: false,
        }
    }
}

impl PrettyFormatOptions {
    /// Toggle percentage display (`show_percents`).
    #[must_use]
    pub const fn with_show_percents(mut self, show_percents: bool) -> Self {
        self.show_percents = show_percents;
        self
    }

    /// Toggle displaying label strings vs numeric indices (`values_in_chart`).
    #[must_use]
    pub const fn with_values_in_chart(mut self, values_in_chart: bool) -> Self {
        self.values_in_chart = values_in_chart;
        self
    }

    /// Cap the number of rendered labels (`truncate`).
    #[must_use]
    pub const fn with_truncate(mut self, truncate: Option<usize>) -> Self {
        self.truncate = truncate;
        self
    }

    /// Toggle sorting labels by reference frequency (`sort_by_count`).
    #[must_use]
    pub const fn with_sort_by_count(mut self, sort_by_count: bool) -> Self {
        self.sort_by_count = sort_by_count;
        self
    }
}

/// Options for [`ConfusionMatrix::evaluate`].
// DD:DQ-16 — Provide Default and builder methods on evaluation option structs.
// DD:DQ-64 — Configure ConfusionMatrix::evaluate alpha, truncation, and sort order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvaluateOptions {
    /// Weighting factor for F-measure (default `0.5`).
    pub alpha: f64,
    /// Optional cap on the number of tags included in the table.
    pub truncate: Option<usize>,
    /// Sort tags descending by reference frequency.
    pub sort_by_count: bool,
}

impl Default for EvaluateOptions {
    fn default() -> Self {
        Self {
            alpha: 0.5,
            truncate: None,
            sort_by_count: false,
        }
    }
}

impl EvaluateOptions {
    /// Set the F-measure `alpha` weighting factor (must be within `[0.0, 1.0]`).
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set the optional tag row truncation limit.
    #[must_use]
    pub const fn with_truncate(mut self, truncate: Option<usize>) -> Self {
        self.truncate = truncate;
        self
    }

    /// Toggle sorting tags descending by reference count.
    #[must_use]
    pub const fn with_sort_by_count(mut self, sort_by_count: bool) -> Self {
        self.sort_by_count = sort_by_count;
        self
    }
}

/// Sparse, fully deterministic confusion matrix backed by `BTreeMap` and `BTreeSet`.
///
/// Stores only observed `(reference_idx, test_idx)` cells plus cached per-row and per-column
/// totals to avoid O(V^2) memory and reporting blow-ups (CVE-2026-12839 / CWE-770).
// DD:F-3 — Deterministic BTreeMap/BTreeSet storage and Send + Sync immutability.
// DD:DQ-64 — Implement sparse O(n) ConfusionMatrix with cached row and column totals.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfusionMatrix<T: Ord + Clone> {
    values: Vec<T>,
    indices: BTreeMap<T, usize>,
    confusion: BTreeMap<(usize, usize), u64>,
    row_totals: Vec<u64>,
    col_totals: Vec<u64>,
    max_conf: u64,
    total: u64,
    correct: u64,
}

impl<T: Ord + Clone> ConfusionMatrix<T> {
    /// Construct a `ConfusionMatrix` from equal-length `reference` and `test` sequences.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(reference: &[T], test: &[T]) -> Result<Self> {
        Self::with_sort_by_count(reference, test, false)
    }

    /// Construct a `ConfusionMatrix`, optionally ordering internal labels by total frequency.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn with_sort_by_count(reference: &[T], test: &[T], sort_by_count: bool) -> Result<Self> {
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

        let mut distinct = BTreeSet::new();
        for item in reference.iter().chain(test.iter()) {
            distinct.insert(item.clone());
        }
        let mut values: Vec<T> = distinct.into_iter().collect();

        if sort_by_count {
            let mut combined: BTreeMap<&T, u64> = BTreeMap::new();
            for item in reference.iter().chain(test.iter()) {
                *combined.entry(item).or_insert(0) += 1;
            }
            values.sort_by(|a, b| {
                let ca = combined.get(a).copied().unwrap_or(0);
                let cb = combined.get(b).copied().unwrap_or(0);
                cb.cmp(&ca).then_with(|| a.cmp(b))
            });
        }

        let mut indices = BTreeMap::new();
        for (idx, val) in values.iter().enumerate() {
            indices.insert(val.clone(), idx);
        }

        let mut confusion: BTreeMap<(usize, usize), u64> = BTreeMap::new();
        let mut row_totals = vec![0u64; values.len()];
        let mut col_totals = vec![0u64; values.len()];
        let mut max_conf = 0u64;
        let mut correct = 0u64;

        for (r, t) in reference.iter().zip(test.iter()) {
            if let (Some(&i), Some(&j)) = (indices.get(r), indices.get(t)) {
                let entry = confusion.entry((i, j)).or_insert(0);
                *entry += 1;
                if *entry > max_conf {
                    max_conf = *entry;
                }
                row_totals[i] += 1;
                col_totals[j] += 1;
                if i == j {
                    correct += 1;
                }
            }
        }

        Ok(Self {
            values,
            indices,
            confusion,
            row_totals,
            col_totals,
            max_conf,
            total: reference.len() as u64,
            correct,
        })
    }

    /// Return the count for `(reference_label, test_label)`, or `0` if unobserved.
    #[must_use]
    pub fn count(&self, reference_label: &T, test_label: &T) -> u64 {
        match (
            self.indices.get(reference_label),
            self.indices.get(test_label),
        ) {
            (Some(&i), Some(&j)) => self.confusion.get(&(i, j)).copied().unwrap_or(0),
            _ => 0,
        }
    }

    /// Return the total number of `(reference, test)` observations.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.total
    }

    /// Return the number of correct (on-diagonal) predictions.
    #[must_use]
    pub fn correct(&self) -> u64 {
        self.correct
    }

    /// Return the number of non-zero `(reference, test)` cells stored sparsely.
    #[must_use]
    pub fn non_zero_entries(&self) -> usize {
        self.confusion.len()
    }

    /// Return the ordered slice of distinct labels in the matrix.
    #[must_use]
    pub fn values(&self) -> &[T] {
        &self.values
    }

    /// Return per-label recall `TP / (TP + FN)` in O(1), or `0.0` if the row is empty.
    #[must_use]
    pub fn recall(&self, value: &T) -> f64 {
        let Some(&idx) = self.indices.get(value) else {
            return 0.0;
        };
        let row_total = self.row_totals[idx];
        if row_total == 0 {
            return 0.0;
        }
        let tp = self.confusion.get(&(idx, idx)).copied().unwrap_or(0);
        tp as f64 / row_total as f64
    }

    /// Return per-label precision `TP / (TP + FP)` in O(1), or `0.0` if the column is empty.
    #[must_use]
    pub fn precision(&self, value: &T) -> f64 {
        let Some(&idx) = self.indices.get(value) else {
            return 0.0;
        };
        let col_total = self.col_totals[idx];
        if col_total == 0 {
            return 0.0;
        }
        let tp = self.confusion.get(&(idx, idx)).copied().unwrap_or(0);
        tp as f64 / col_total as f64
    }

    /// Return per-label F-measure with weighting `alpha` (default `0.5`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn f_measure(&self, value: &T, alpha: f64) -> Result<f64> {
        if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
            return Err(NltkError::invalid_argument(
                "alpha",
                "ConfusionMatrix::f_measure alpha must be finite and within [0.0, 1.0]",
            ));
        }
        let p = self.precision(value);
        let r = self.recall(value);
        if p == 0.0 || r == 0.0 {
            return Ok(0.0);
        }
        Ok(1.0 / (alpha / p + (1.0 - alpha) / r))
    }

    fn ordered_indices(&self, sort_by_count: bool, truncate: Option<usize>) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.values.len()).collect();
        if sort_by_count {
            // Stable sort preserves deterministic label order on equal row totals.
            order.sort_by(|&a, &b| self.row_totals[b].cmp(&self.row_totals[a]));
        }
        if let Some(limit) = truncate {
            order.truncate(limit);
        }
        order
    }
}

impl<T: Ord + Clone + fmt::Display> ConfusionMatrix<T> {
    /// Render the confusion matrix as a formatted ASCII table matching NLTK's `pretty_format`.
    #[must_use]
    pub fn pretty_format(&self, options: PrettyFormatOptions) -> String {
        let order = self.ordered_indices(options.sort_by_count, options.truncate);
        if order.is_empty() {
            return "(row = reference; col = test)\n".to_owned();
        }

        let value_strings: Vec<String> = if options.values_in_chart {
            order
                .iter()
                .map(|&idx| self.values[idx].to_string())
                .collect()
        } else {
            (1..=order.len()).map(|n| n.to_string()).collect()
        };

        let valuelen = value_strings
            .iter()
            .map(|s| s.chars().count())
            .max()
            .unwrap_or(1);

        let entrylen = if options.show_percents {
            6
        } else {
            self.max_conf.to_string().len()
        };
        let zerostr = if options.show_percents {
            "     .".to_owned()
        } else {
            format!("{}.", " ".repeat(entrylen.saturating_sub(1)))
        };

        let mut out = String::new();

        // Vertical column headers
        for row in 0..valuelen {
            out.push_str(&" ".repeat(valuelen));
            out.push_str(" |");
            for val in &value_strings {
                let chars: Vec<char> = val.chars().collect();
                if row >= valuelen - chars.len() {
                    let ch = chars[row - (valuelen - chars.len())];
                    out.push_str(&" ".repeat(entrylen));
                    out.push(ch);
                } else {
                    out.push_str(&" ".repeat(entrylen + 1));
                }
            }
            out.push_str(" |\n");
        }

        // Top divider
        let divider = format!(
            "{}-+-{}+\n",
            "-".repeat(valuelen),
            "-".repeat((entrylen + 1) * order.len())
        );
        out.push_str(&divider);

        // Matrix rows
        for (val_str, &i) in value_strings.iter().zip(order.iter()) {
            let pad = valuelen.saturating_sub(val_str.chars().count());
            out.push_str(&" ".repeat(pad));
            out.push_str(val_str);
            out.push_str(" | ");

            for &j in &order {
                let count = self.confusion.get(&(i, j)).copied().unwrap_or(0);
                let cell = if count == 0 {
                    zerostr.clone()
                } else if options.show_percents {
                    let pct = if self.total == 0 {
                        0.0
                    } else {
                        100.0 * count as f64 / self.total as f64
                    };
                    format!("{pct:5.1}%")
                } else {
                    format!("{count:>entrylen$}")
                };

                out.push_str(&cell);
                if i == j {
                    if let Some(prev_space) = out.rfind(' ') {
                        let mut replaced = String::with_capacity(out.len() + 1);
                        replaced.push_str(&out[..prev_space]);
                        replaced.push('<');
                        replaced.push_str(&out[prev_space + 1..]);
                        replaced.push('>');
                        out = replaced;
                    }
                } else {
                    out.push(' ');
                }
            }
            out.push_str("|\n");
        }

        // Bottom divider and legend
        out.push_str(&divider);
        out.push_str("(row = reference; col = test)\n");
        if !options.values_in_chart {
            out.push_str("Value key:\n");
            for (pos, &idx) in order.iter().enumerate() {
                out.push_str(&format!("{:>6}: {}\n", pos + 1, self.values[idx]));
            }
        }
        out
    }

    /// Return the `Value key:` listing for all labels in this matrix.
    #[must_use]
    pub fn key(&self) -> String {
        let mut out = String::from("Value key:\n");
        if self.values.is_empty() {
            return out;
        }
        let indexlen = (self.values.len() - 1).to_string().len();
        for (i, val) in self.values.iter().enumerate() {
            out.push_str(&format!("  {i:>indexlen$}: {val}\n"));
        }
        out
    }

    /// Tabulate per-tag precision, recall, and F-measure matching `ConfusionMatrix.evaluate`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn evaluate(&self, options: EvaluateOptions) -> Result<String> {
        if !options.alpha.is_finite() || !(0.0..=1.0).contains(&options.alpha) {
            return Err(NltkError::invalid_argument(
                "alpha",
                "ConfusionMatrix::evaluate alpha must be finite and within [0.0, 1.0]",
            ));
        }

        let order = self.ordered_indices(options.sort_by_count, options.truncate);
        if order.is_empty() {
            return Ok(String::from(
                "Tag | Prec.  | Recall | F-measure\n----+--------+--------+-----------\n",
            ));
        }

        let tag_strings: Vec<String> = order.iter().map(|&i| self.values[i].to_string()).collect();
        let tag_col_len = tag_strings
            .iter()
            .map(|s| s.chars().count())
            .max()
            .unwrap_or(3)
            .max(3);

        let mut out = format!(
            "{}Tag | Prec.  | Recall | F-measure\n{}-+--------+--------+-----------\n",
            " ".repeat(tag_col_len - 3),
            "-".repeat(tag_col_len)
        );

        for (tag_str, &idx) in tag_strings.iter().zip(order.iter()) {
            let label = &self.values[idx];
            let p = self.precision(label);
            let r = self.recall(label);
            let f = self.f_measure(label, options.alpha)?;
            let pad = tag_col_len.saturating_sub(tag_str.chars().count());
            out.push_str(&format!(
                "{}{tag_str} | {p:<6.4} | {r:<6.4} | {f:.4}\n",
                " ".repeat(pad)
            ));
        }
        Ok(out)
    }
}

impl<T: Ord + Clone + fmt::Display> fmt::Display for ConfusionMatrix<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.pretty_format(PrettyFormatOptions::default()))
    }
}
