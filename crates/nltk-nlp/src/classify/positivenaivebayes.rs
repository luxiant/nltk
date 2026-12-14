//! Positive-unlabeled binary Naive Bayes classifier (`PositiveNaiveBayesClassifier`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use nltk_resf_core::probability::{DictionaryProbDist, ELEProbDist, FreqDist, ProbDistI};
use nltk_resf_infra::{NltkError, Result};

use crate::limits::NlpLimits;

use super::api::{ClassifierI, FeatureSet, FeatureValue};
use super::naivebayes::NaiveBayesClassifier;

// DD:DQ-95 — Match upstream PositiveNaiveBayesClassifier default positive prior (0.5).
/// Default prior probability of the positive (`true`) class in [`PositiveNaiveBayesClassifier`].
pub const DEFAULT_POSITIVE_PROB_PRIOR: f64 = 0.5;

// DD:F-1 — Preserve PositiveNaiveBayesClassifier naming and PU-learning workflow.
// DD:DQ-95 — Implement PositiveNaiveBayesClassifier reusing NaiveBayesClassifier<bool>.
/// Binary Naive Bayes classifier trained from positive-only and unlabeled feature sets.
#[derive(Debug, Clone)]
pub struct PositiveNaiveBayesClassifier {
    inner: NaiveBayesClassifier<bool>,
}

impl PositiveNaiveBayesClassifier {
    /// Train a positive-unlabeled Naive Bayes classifier with default prior `0.5` and default limits.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn train(
        positive_featuresets: &[FeatureSet],
        unlabeled_featuresets: &[FeatureSet],
    ) -> Result<Self> {
        Self::train_with_options(
            positive_featuresets,
            unlabeled_featuresets,
            DEFAULT_POSITIVE_PROB_PRIOR,
            &NlpLimits::default(),
        )
    }

    /// Train a positive-unlabeled Naive Bayes classifier with explicit `positive_prob_prior` and `limits`.
    ///
    /// Rejects empty positive or unlabeled inputs, non-finite priors, or priors outside `(0.0, 1.0)`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn train_with_options(
        positive_featuresets: &[FeatureSet],
        unlabeled_featuresets: &[FeatureSet],
        positive_prob_prior: f64,
        limits: &NlpLimits,
    ) -> Result<Self> {
        limits.validate()?;
        if positive_featuresets.is_empty() {
            return Err(NltkError::invalid_argument(
                "positive_featuresets",
                "PositiveNaiveBayesClassifier::train requires at least one positive example",
            ));
        }
        if unlabeled_featuresets.is_empty() {
            return Err(NltkError::invalid_argument(
                "unlabeled_featuresets",
                "PositiveNaiveBayesClassifier::train requires at least one unlabeled example",
            ));
        }
        if !positive_prob_prior.is_finite()
            || positive_prob_prior <= 0.0
            || positive_prob_prior >= 1.0
        {
            return Err(NltkError::invalid_argument(
                "positive_prob_prior",
                "positive_prob_prior must be finite and strictly within (0.0, 1.0)",
            ));
        }

        let mut positive_freqdist: BTreeMap<String, FreqDist<FeatureValue>> = BTreeMap::new();
        let mut unlabeled_freqdist: BTreeMap<String, FreqDist<FeatureValue>> = BTreeMap::new();
        let mut feature_values: BTreeMap<String, BTreeSet<FeatureValue>> = BTreeMap::new();
        let mut fnames: BTreeSet<String> = BTreeSet::new();

        for featureset in positive_featuresets {
            for (fname, fval) in featureset {
                if fnames.insert(fname.clone()) && fnames.len() > limits.max_features {
                    return Err(NltkError::invalid_argument(
                        "positive_featuresets",
                        format!(
                            "number of distinct feature names exceeds max_features ({})",
                            limits.max_features
                        ),
                    ));
                }
                positive_freqdist
                    .entry(fname.clone())
                    .or_default()
                    .increment(fval.clone())?;
                feature_values
                    .entry(fname.clone())
                    .or_default()
                    .insert(fval.clone());
            }
        }

        for featureset in unlabeled_featuresets {
            for (fname, fval) in featureset {
                if fnames.insert(fname.clone()) && fnames.len() > limits.max_features {
                    return Err(NltkError::invalid_argument(
                        "unlabeled_featuresets",
                        format!(
                            "number of distinct feature names exceeds max_features ({})",
                            limits.max_features
                        ),
                    ));
                }
                unlabeled_freqdist
                    .entry(fname.clone())
                    .or_default()
                    .increment(fval.clone())?;
                feature_values
                    .entry(fname.clone())
                    .or_default()
                    .insert(fval.clone());
            }
        }

        let num_positive = positive_featuresets.len() as u64;
        let num_unlabeled = unlabeled_featuresets.len() as u64;

        for fname in &fnames {
            let pos_fd = positive_freqdist.entry(fname.clone()).or_default();
            let pos_missing = num_positive.saturating_sub(pos_fd.n());
            if pos_missing > 0 {
                pos_fd.increment_by(FeatureValue::None, pos_missing)?;
            }
            let unl_fd = unlabeled_freqdist.entry(fname.clone()).or_default();
            let unl_missing = num_unlabeled.saturating_sub(unl_fd.n());
            if unl_missing > 0 {
                unl_fd.increment_by(FeatureValue::None, unl_missing)?;
            }
            feature_values
                .entry(fname.clone())
                .or_default()
                .insert(FeatureValue::None);
        }

        let negative_prob_prior = 1.0 - positive_prob_prior;
        let mut prior_map = BTreeMap::new();
        prior_map.insert(true, positive_prob_prior);
        prior_map.insert(false, negative_prob_prior);
        let label_probdist: Arc<dyn ProbDistI<bool>> =
            Arc::new(DictionaryProbDist::new(prior_map, false, false)?);

        let mut feature_probdist: BTreeMap<(bool, String), Arc<dyn ProbDistI<FeatureValue>>> =
            BTreeMap::new();

        for fname in &fnames {
            let bins = match feature_values.get(fname) {
                Some(vals) => vals.len(),
                None => 0,
            };
            let pos_fd = match positive_freqdist.remove(fname) {
                Some(fd) => fd,
                None => FreqDist::new(),
            };
            let pos_pdist = ELEProbDist::new(pos_fd, Some(bins))?;

            let unl_fd = match unlabeled_freqdist.remove(fname) {
                Some(fd) => fd,
                None => FreqDist::new(),
            };
            let global_pdist = ELEProbDist::new(unl_fd, Some(bins))?;

            let mut neg_probs: BTreeMap<FeatureValue, f64> = BTreeMap::new();
            if let Some(vals) = feature_values.get(fname) {
                for fval in vals {
                    let raw = (global_pdist.prob(fval)
                        - positive_prob_prior * pos_pdist.prob(fval))
                        / negative_prob_prior;
                    neg_probs.insert(fval.clone(), raw.max(0.0));
                }
            }
            let neg_pdist = DictionaryProbDist::new(neg_probs, false, true)?;
            feature_probdist.insert((true, fname.clone()), Arc::new(pos_pdist));
            feature_probdist.insert((false, fname.clone()), Arc::new(neg_pdist));
        }

        let inner = NaiveBayesClassifier::new(label_probdist, feature_probdist)?;
        Ok(Self { inner })
    }

    /// Return up to `n` most informative `(feature_name, feature_value)` pairs.
    pub fn most_informative_features(&self, n: usize) -> Vec<(String, FeatureValue)> {
        self.inner.most_informative_features(n)
    }

    /// Render a deterministic text table of the `n` most informative features.
    pub fn format_most_informative_features(&self, n: usize) -> String {
        self.inner.format_most_informative_features(n)
    }
}

impl ClassifierI<bool> for PositiveNaiveBayesClassifier {
    fn labels(&self) -> Vec<bool> {
        self.inner.labels()
    }

    fn classify(&self, featureset: &FeatureSet) -> Result<bool> {
        self.inner.classify(featureset)
    }

    fn prob_classify(&self, featureset: &FeatureSet) -> Result<DictionaryProbDist<bool>> {
        self.inner.prob_classify(featureset)
    }
}
