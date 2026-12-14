//! Classifier evaluation helpers (`accuracy`, `log_likelihood`, `apply_features`).

use nltk_resf_core::probability::ProbDistI;
use nltk_resf_infra::collections::{LazyMap, LazySequence};
use nltk_resf_infra::{NltkError, Result};

use super::api::{ClassifierI, FeatureSet};

// DD:DQ-95 — Implement classify::util::accuracy returning 0.0 for empty gold slices.
/// Compute classification accuracy as the fraction of `gold` examples predicted correctly.
///
/// Returns `Ok(0.0)` when `gold` is empty, matching upstream `nltk.classify.util.accuracy`.
///
/// # Errors
///
/// Returns an [`NltkError`] if input validation, configured limits, or delegated operations fail.
pub fn accuracy<L, C>(classifier: &C, gold: &[(FeatureSet, L)]) -> Result<f64>
where
    L: Ord + Clone,
    C: ClassifierI<L> + ?Sized,
{
    if gold.is_empty() {
        return Ok(0.0);
    }
    let featuresets: Vec<FeatureSet> = gold.iter().map(|(fs, _)| fs.clone()).collect();
    let predictions = classifier.classify_many(&featuresets)?;
    let mut correct = 0usize;
    for ((_, expected), predicted) in gold.iter().zip(&predictions) {
        if expected == predicted {
            correct += 1;
        }
    }
    Ok(correct as f64 / gold.len() as f64)
}

// DD:DQ-95 — Implement classify::util::log_likelihood as natural log of average gold probability.
/// Compute the classifier log-likelihood as `ln(mean(pdist.prob(gold_label)))`.
///
/// Matches upstream `nltk.classify.util.log_likelihood` (natural logarithm of the arithmetic mean
/// probability assigned to gold labels). Returns [`NltkError::InvalidArgument`] when `gold` is
/// empty and [`NltkError::Domain`] when the mean probability is non-positive or non-finite.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur, or propagates underlying [`NltkError`]
/// failures.
pub fn log_likelihood<L, C>(classifier: &C, gold: &[(FeatureSet, L)]) -> Result<f64>
where
    L: Ord + Clone + Send + Sync,
    C: ClassifierI<L> + ?Sized,
{
    if gold.is_empty() {
        return Err(NltkError::invalid_argument(
            "gold",
            "log_likelihood requires at least one labeled example",
        ));
    }
    let featuresets: Vec<FeatureSet> = gold.iter().map(|(fs, _)| fs.clone()).collect();
    let pdists = classifier.prob_classify_many(&featuresets)?;
    let mut sum = 0.0_f64;
    for ((_, label), pdist) in gold.iter().zip(pdists.iter()) {
        let prob = pdist.prob(label);
        if !prob.is_finite() || prob < 0.0 {
            return Err(NltkError::domain(
                "classify",
                "classifier returned a non-finite or negative probability",
            ));
        }
        sum += prob;
    }
    let mean = sum / gold.len() as f64;
    if !mean.is_finite() || mean <= 0.0 {
        return Err(NltkError::domain(
            "classify",
            "average gold probability must be strictly positive to compute log_likelihood",
        ));
    }
    Ok(mean.ln())
}

// DD:DQ-95 — Implement classify::util::apply_features with eager and LazyMap helpers.
/// Extract a [`FeatureSet`] for each unlabeled token in `tokens`.
pub fn apply_features<T, F>(feature_func: F, tokens: &[T]) -> Vec<FeatureSet>
where
    F: Fn(&T) -> FeatureSet,
{
    tokens.iter().map(feature_func).collect()
}

/// Extract `(FeatureSet, label)` pairs for each labeled token in `tokens`.
pub fn apply_features_labeled<T, L, F>(feature_func: F, tokens: &[(T, L)]) -> Vec<(FeatureSet, L)>
where
    L: Clone,
    F: Fn(&T) -> FeatureSet,
{
    tokens
        .iter()
        .map(|(tok, label)| (feature_func(tok), label.clone()))
        .collect()
}

/// Construct a lazy sequence applying `feature_func` on demand using [`LazyMap`].
pub fn apply_features_lazy<S, F>(
    feature_func: F,
    tokens: S,
) -> LazyMap<S, impl Fn(S::Item) -> FeatureSet + Send + Sync, FeatureSet>
where
    S: LazySequence + 'static,
    F: Fn(&S::Item) -> FeatureSet + Send + Sync + 'static,
{
    LazyMap::new(tokens, move |item| feature_func(&item))
}

/// Collect the deterministic sorted set of labels attested in `labeled_tokens`.
pub fn attested_labels<T, L: Ord + Clone>(labeled_tokens: &[(T, L)]) -> Vec<L> {
    let mut set = std::collections::BTreeSet::new();
    for (_, label) in labeled_tokens {
        set.insert(label.clone());
    }
    set.into_iter().collect()
}
