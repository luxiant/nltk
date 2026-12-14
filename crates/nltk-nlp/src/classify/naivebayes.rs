//! Deterministic Naive Bayes classifier (`NaiveBayesClassifier`) over heterogeneous [`FeatureSet`]s.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use nltk_resf_core::probability::{DictionaryProbDist, ELEProbDist, FreqDist, NINF, ProbDistI};
use nltk_resf_infra::{NltkError, Result};

use crate::limits::NlpLimits;

use super::api::{ClassifierI, FeatureSet, FeatureValue};

// DD:F-1 — Preserve Python NLTK NaiveBayesClassifier surface API and ELEProbDist default.
// DD:DQ-95 — Implement deterministic thread-safe NaiveBayesClassifier with most_informative_features.
/// A Naive Bayes classifier parameterized by label priors `P(label)` and conditional feature
/// distributions `P(fname=fval | label)`.
#[derive(Clone)]
pub struct NaiveBayesClassifier<L: Ord + Clone + Send + Sync + 'static> {
    label_probdist: Arc<dyn ProbDistI<L>>,
    feature_probdist: BTreeMap<(L, String), Arc<dyn ProbDistI<FeatureValue>>>,
    labels: Vec<L>,
    known_fnames: BTreeSet<String>,
}

impl<L: Ord + Clone + Send + Sync + fmt::Debug + 'static> fmt::Debug for NaiveBayesClassifier<L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NaiveBayesClassifier")
            .field("labels", &self.labels)
            .field("num_feature_names", &self.known_fnames.len())
            .finish()
    }
}

impl<L: Ord + Clone + Send + Sync + 'static> NaiveBayesClassifier<L> {
    /// Construct a classifier directly from explicit label and conditional feature distributions.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(
        label_probdist: Arc<dyn ProbDistI<L>>,
        feature_probdist: BTreeMap<(L, String), Arc<dyn ProbDistI<FeatureValue>>>,
    ) -> Result<Self> {
        let labels: Vec<L> = label_probdist.samples().into_iter().cloned().collect();
        if labels.is_empty() {
            return Err(NltkError::invalid_argument(
                "label_probdist",
                "NaiveBayesClassifier requires at least one label",
            ));
        }
        let mut known_fnames = BTreeSet::new();
        for (_, fname) in feature_probdist.keys() {
            known_fnames.insert(fname.clone());
        }
        Ok(Self {
            label_probdist,
            feature_probdist,
            labels,
            known_fnames,
        })
    }

    /// Train a Naive Bayes classifier with the default [`ELEProbDist`] estimator and [`NlpLimits::default()`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn train(labeled_featuresets: &[(FeatureSet, L)]) -> Result<Self> {
        Self::train_with_limits(labeled_featuresets, &NlpLimits::default())
    }

    /// Train a Naive Bayes classifier using [`ELEProbDist`] while enforcing `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn train_with_limits(
        labeled_featuresets: &[(FeatureSet, L)],
        limits: &NlpLimits,
    ) -> Result<Self> {
        limits.validate()?;
        if labeled_featuresets.is_empty() {
            return Err(NltkError::invalid_argument(
                "labeled_featuresets",
                "NaiveBayesClassifier::train requires at least one training example",
            ));
        }

        let mut label_freqdist: FreqDist<L> = FreqDist::new();
        let mut feature_freqdist: BTreeMap<(L, String), FreqDist<FeatureValue>> = BTreeMap::new();
        let mut feature_values: BTreeMap<String, BTreeSet<FeatureValue>> = BTreeMap::new();
        let mut fnames: BTreeSet<String> = BTreeSet::new();

        for (featureset, label) in labeled_featuresets {
            label_freqdist.increment(label.clone())?;
            if label_freqdist.b() > limits.max_labels {
                return Err(NltkError::invalid_argument(
                    "labeled_featuresets",
                    format!(
                        "number of labels exceeds max_labels ({})",
                        limits.max_labels
                    ),
                ));
            }
            for (fname, fval) in featureset {
                if fnames.insert(fname.clone()) && fnames.len() > limits.max_features {
                    return Err(NltkError::invalid_argument(
                        "labeled_featuresets",
                        format!(
                            "number of distinct feature names exceeds max_features ({})",
                            limits.max_features
                        ),
                    ));
                }
                let fd = feature_freqdist
                    .entry((label.clone(), fname.clone()))
                    .or_default();
                fd.increment(fval.clone())?;
                feature_values
                    .entry(fname.clone())
                    .or_default()
                    .insert(fval.clone());
            }
        }

        // Fill implicit FeatureValue::None for missing features, matching upstream NLTK.
        let labels_list: Vec<L> = label_freqdist.iter().map(|(k, _)| k.clone()).collect();
        for label in &labels_list {
            let num_samples = label_freqdist.count(label);
            for fname in &fnames {
                let fd = feature_freqdist
                    .entry((label.clone(), fname.clone()))
                    .or_default();
                let count = fd.n();
                if num_samples > count {
                    let missing = num_samples - count;
                    fd.increment_by(FeatureValue::None, missing)?;
                    feature_values
                        .entry(fname.clone())
                        .or_default()
                        .insert(FeatureValue::None);
                }
            }
        }

        let label_probdist: Arc<dyn ProbDistI<L>> =
            Arc::new(ELEProbDist::new(label_freqdist, None)?);
        let mut feature_probdist: BTreeMap<(L, String), Arc<dyn ProbDistI<FeatureValue>>> =
            BTreeMap::new();
        for ((label, fname), freqdist) in feature_freqdist {
            let bins = match feature_values.get(&fname) {
                Some(vals) => vals.len(),
                None => 0,
            };
            let probdist = ELEProbDist::new(freqdist, Some(bins))?;
            feature_probdist.insert((label, fname), Arc::new(probdist));
        }

        Self::new(label_probdist, feature_probdist)
    }

    /// Borrow the label prior probability distribution `P(label)`.
    pub fn label_probdist(&self) -> &dyn ProbDistI<L> {
        self.label_probdist.as_ref()
    }

    /// Borrow the conditional feature probability distribution `P(fval | label, fname)`, if present.
    pub fn feature_probdist(&self, label: &L, fname: &str) -> Option<&dyn ProbDistI<FeatureValue>> {
        self.feature_probdist
            .get(&(label.clone(), fname.to_owned()))
            .map(AsRef::as_ref)
    }

    /// Return up to `n` most informative `(feature_name, feature_value)` pairs ordered by
    /// descending `max_l P(f=v|l) / min_l P(f=v|l)` ratio (with deterministic tie-breaking).
    pub fn most_informative_features(&self, n: usize) -> Vec<(String, FeatureValue)> {
        let mut features: BTreeSet<(String, FeatureValue)> = BTreeSet::new();
        let mut maxprob: BTreeMap<(String, FeatureValue), f64> = BTreeMap::new();
        let mut minprob: BTreeMap<(String, FeatureValue), f64> = BTreeMap::new();

        for ((_, fname), probdist) in &self.feature_probdist {
            for fval in probdist.samples() {
                let key = (fname.clone(), fval.clone());
                features.insert(key.clone());
                let p = probdist.prob(fval);
                let cur_max = match maxprob.get(&key) {
                    Some(&v) => v,
                    None => 0.0,
                };
                let cur_min = match minprob.get(&key) {
                    Some(&v) => v,
                    None => 1.0,
                };
                let next_max = cur_max.max(p);
                let next_min = cur_min.min(p);
                maxprob.insert(key.clone(), next_max);
                minprob.insert(key.clone(), next_min);
            }
        }

        let mut ranked: Vec<(String, FeatureValue)> = features
            .into_iter()
            .filter(|feat| {
                let min_p = match minprob.get(feat) {
                    Some(&v) => v,
                    None => 0.0,
                };
                let max_p = match maxprob.get(feat) {
                    Some(&v) => v,
                    None => 0.0,
                };
                min_p > 0.0 && max_p > 0.0
            })
            .collect();

        ranked.sort_by(|a, b| {
            let ra = minprob[a] / maxprob[a];
            let rb = minprob[b] / maxprob[b];
            ra.total_cmp(&rb)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.is_none_or_bool().cmp(&b.1.is_none_or_bool()))
                .then_with(|| {
                    a.1.to_string()
                        .to_lowercase()
                        .cmp(&b.1.to_string().to_lowercase())
                })
                .then_with(|| a.1.cmp(&b.1))
        });

        ranked.truncate(n);
        ranked
    }

    /// Render a deterministic text table of the `n` most informative features, matching upstream
    /// `NaiveBayesClassifier.show_most_informative_features` without writing to stdout.
    pub fn format_most_informative_features(&self, n: usize) -> String
    where
        L: fmt::Display,
    {
        let mut lines = vec!["Most Informative Features".to_string()];
        for (fname, fval) in self.most_informative_features(n) {
            let mut present_labels: Vec<&L> = self
                .labels
                .iter()
                .filter(|label| {
                    self.feature_probdist
                        .get(&((*label).clone(), fname.clone()))
                        .is_some_and(|pd| pd.samples().contains(&&fval))
                })
                .collect();
            if present_labels.len() <= 1 {
                continue;
            }
            present_labels.sort_by(|a, b| {
                let pa = self
                    .feature_probdist
                    .get(&((*a).clone(), fname.clone()))
                    .map_or(0.0, |pd| pd.prob(&fval));
                let pb = self
                    .feature_probdist
                    .get(&((*b).clone(), fname.clone()))
                    .map_or(0.0, |pd| pd.prob(&fval));
                // Match upstream reverse=True with key=(-prob, label): ascending prob, descending label.
                pa.total_cmp(&pb).then_with(|| b.cmp(a))
            });
            let l0 = present_labels[0];
            let l1 = present_labels[present_labels.len() - 1];
            let p0 = self
                .feature_probdist
                .get(&(l0.clone(), fname.clone()))
                .map_or(0.0, |pd| pd.prob(&fval));
            let p1 = self
                .feature_probdist
                .get(&(l1.clone(), fname.clone()))
                .map_or(0.0, |pd| pd.prob(&fval));
            let ratio = if p0 == 0.0 {
                "INF".to_string()
            } else {
                format!("{:8.1}", p1 / p0)
            };
            let l1_short: String = l1.to_string().chars().take(6).collect();
            let l0_short: String = l0.to_string().chars().take(6).collect();
            let fval_repr = fval.format_python_repr();
            lines.push(format!(
                "{fname:>24} = {fval_repr:<14} {l1_short:>6} : {l0_short:<6} = {ratio} : 1.0"
            ));
        }
        lines.join("\n")
    }
}

impl<L: Ord + Clone + Send + Sync + 'static> ClassifierI<L> for NaiveBayesClassifier<L> {
    fn labels(&self) -> Vec<L> {
        self.labels.clone()
    }

    fn classify(&self, featureset: &FeatureSet) -> Result<L> {
        let pdist = self.prob_classify(featureset)?;
        match pdist.max() {
            Some(label) => Ok(label.clone()),
            None => Err(NltkError::domain(
                "classify",
                "NaiveBayesClassifier has no labels to classify",
            )),
        }
    }

    fn prob_classify(&self, featureset: &FeatureSet) -> Result<DictionaryProbDist<L>> {
        // Ignore feature names never observed with any label during training.
        let filtered: Vec<(&String, &FeatureValue)> = featureset
            .iter()
            .filter(|(fname, _)| self.known_fnames.contains(fname.as_str()))
            .collect();

        let mut logprobs: BTreeMap<L, f64> = BTreeMap::new();
        for label in &self.labels {
            let mut lp = self.label_probdist.logprob(label);
            for (fname, fval) in &filtered {
                match self
                    .feature_probdist
                    .get(&(label.clone(), (*fname).clone()))
                {
                    Some(pd) => {
                        lp += pd.logprob(fval);
                    }
                    None => {
                        lp = NINF;
                        break;
                    }
                }
                if !lp.is_finite() || lp < NINF {
                    lp = NINF;
                    break;
                }
            }
            if !lp.is_finite() || lp < NINF {
                lp = NINF;
            }
            logprobs.insert(label.clone(), lp);
        }

        DictionaryProbDist::new(logprobs, true, true)
    }
}
