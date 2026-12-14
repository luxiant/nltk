//! Core part-of-speech tagger interface (`TaggerI`) and evaluation helpers (`TagMetrics`).

use std::collections::BTreeMap;

use nltk_resf_infra::{NltkError, Result};
use nltk_resf_text::metrics::{ConfusionMatrix, EvaluateOptions};

use crate::tag::util::untag_refs;

/// A single tagged token pair `(word, Option<tag>)`, matching `nltk_resf_corpus::reader::TaggedWord`.
pub type TaggedToken = (String, Option<String>);

// DD:DQ-104 — Provide structured per-tag precision, recall, F-measure, and support metrics.
/// Evaluation scores for a single part-of-speech tag computed from a confusion matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TagMetrics {
    /// Precision (`TP / (TP + FP)`), or `0.0` when the tag was never predicted.
    pub precision: f64,
    /// Recall (`TP / (TP + FN)`), or `0.0` when the tag never occurred in the gold corpus.
    pub recall: f64,
    /// Weighted harmonic mean of precision and recall (`alpha = 0.5` yields F1).
    pub f_measure: f64,
    /// Number of reference (gold) occurrences of this tag.
    pub support: u64,
}

// DD:F-1 — Preserve Python NLTK TaggerI interface with thread-safe Send + Sync contract.
// DD:DQ-104 — Define TaggerI returning Option<String> tags aligned with TaggedWord and evaluation methods.
/// Thread-safe interface for assigning tags (such as POS tags) to sequences of tokens.
pub trait TaggerI: Send + Sync {
    /// Assign a tag (or `None` when unclassified) to each token in `tokens`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn tag(&self, tokens: &[&str]) -> Result<Vec<TaggedToken>>;

    /// Apply [`Self::tag`] to each sentence in `sentences`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn tag_sents(&self, sentences: &[&[&str]]) -> Result<Vec<Vec<TaggedToken>>> {
        let mut out = Vec::with_capacity(sentences.len());
        for sent in sentences {
            out.push(self.tag(sent)?);
        }
        Ok(out)
    }

    /// Score token-level tagging accuracy against `gold` tagged sentences.
    ///
    /// Returns `Ok(0.0)` when `gold` contains zero tokens.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    fn accuracy(&self, gold: &[Vec<TaggedToken>]) -> Result<f64> {
        let mut correct: u64 = 0;
        let mut total: u64 = 0;
        for sent in gold {
            let words = untag_refs(sent);
            let predicted = self.tag(&words)?;
            if predicted.len() != sent.len() {
                return Err(NltkError::domain(
                    "tag",
                    format!(
                        "tagger returned {} tokens for sentence of length {}",
                        predicted.len(),
                        sent.len()
                    ),
                ));
            }
            for (g, p) in sent.iter().zip(predicted.iter()) {
                total = total.saturating_add(1);
                if g == p {
                    correct = correct.saturating_add(1);
                }
            }
        }
        if total == 0 {
            return Ok(0.0);
        }
        Ok((correct as f64) / (total as f64))
    }

    /// Build a deterministic [`ConfusionMatrix<String>`] comparing gold tags against predicted tags.
    ///
    /// `None` tags are represented as `"None"`, matching Python's `str(None)`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    fn confusion(&self, gold: &[Vec<TaggedToken>]) -> Result<ConfusionMatrix<String>> {
        let mut reference_tags = Vec::new();
        let mut test_tags = Vec::new();
        for sent in gold {
            let words = untag_refs(sent);
            let predicted = self.tag(&words)?;
            if predicted.len() != sent.len() {
                return Err(NltkError::domain(
                    "tag",
                    format!(
                        "tagger returned {} tokens for sentence of length {}",
                        predicted.len(),
                        sent.len()
                    ),
                ));
            }
            for ((_, g_tag), (_, p_tag)) in sent.iter().zip(predicted.iter()) {
                reference_tags.push(tag_label_string(g_tag.as_deref()));
                test_tags.push(tag_label_string(p_tag.as_deref()));
            }
        }
        ConfusionMatrix::new(&reference_tags, &test_tags)
    }

    /// Compute structured per-tag precision, recall, F-measure, and support against `gold`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    fn evaluate_per_tag(
        &self,
        gold: &[Vec<TaggedToken>],
        alpha: f64,
    ) -> Result<BTreeMap<String, TagMetrics>> {
        if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
            return Err(NltkError::invalid_argument(
                "alpha",
                "alpha must be a finite number in [0.0, 1.0]",
            ));
        }
        let mut support_counts: BTreeMap<String, u64> = BTreeMap::new();
        for sent in gold {
            for (_, g_tag) in sent {
                *support_counts
                    .entry(tag_label_string(g_tag.as_deref()))
                    .or_insert(0) += 1;
            }
        }
        let cm = self.confusion(gold)?;
        let mut results = BTreeMap::new();
        for label in cm.values() {
            let precision = cm.precision(label);
            let recall = cm.recall(label);
            let f_measure = cm.f_measure(label, alpha)?;
            let support = support_counts.get(label).copied().unwrap_or(0);
            results.insert(
                label.clone(),
                TagMetrics {
                    precision,
                    recall,
                    f_measure,
                    support,
                },
            );
        }
        Ok(results)
    }

    /// Format a tabulated per-tag precision, recall, and F-measure report matching NLTK's
    /// `TaggerI.evaluate_per_tag`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    fn format_evaluate_per_tag(
        &self,
        gold: &[Vec<TaggedToken>],
        alpha: f64,
        truncate: Option<usize>,
        sort_by_count: bool,
    ) -> Result<String> {
        let cm = self.confusion(gold)?;
        let opts = EvaluateOptions::default()
            .with_alpha(alpha)
            .with_truncate(truncate)
            .with_sort_by_count(sort_by_count);
        cm.evaluate(opts)
    }
}

fn tag_label_string(tag: Option<&str>) -> String {
    match tag {
        Some(t) => t.to_owned(),
        None => "None".to_owned(),
    }
}
