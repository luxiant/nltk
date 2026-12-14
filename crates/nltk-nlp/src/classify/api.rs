//! Classifier traits (`ClassifierI`, `MultiClassifierI`), finite real wrapper (`FiniteF64`),
//! and heterogeneous feature representations (`FeatureValue`, `FeatureSet`).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::hash::{Hash, Hasher};

use nltk_resf_core::probability::DictionaryProbDist;
use nltk_resf_infra::{NltkError, Result};

// DD:F-3 — Reject NaN/Inf at construction time so float keys are totally ordered and panic-free.
// DD:DQ-94 — Define FiniteF64 normalizing -0.0 to 0.0 with total Eq, Ord, Hash, Send, Sync.
/// A guaranteed finite `f64` value with `-0.0` normalized to `0.0`.
///
/// Rejecting `NaN` and `±Infinity` at construction time enables deterministic `Eq`, `Ord`, and
/// `Hash` implementations suitable for [`BTreeMap`] keys and [`FeatureValue`] comparisons.
#[derive(Debug, Clone, Copy)]
pub struct FiniteF64(f64);

impl FiniteF64 {
    /// Wrap a finite floating-point number, normalizing `-0.0` to `0.0`.
    ///
    /// Returns [`NltkError::InvalidArgument`] when `value` is `NaN` or infinite.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(value: f64) -> Result<Self> {
        if !value.is_finite() {
            return Err(NltkError::invalid_argument(
                "value",
                "FiniteF64 requires a finite floating-point number",
            ));
        }
        let normalized = if value == 0.0 { 0.0 } else { value };
        Ok(Self(normalized))
    }

    /// Return the underlying finite `f64` value.
    pub fn get(self) -> f64 {
        self.0
    }
}

impl From<FiniteF64> for f64 {
    fn from(value: FiniteF64) -> Self {
        value.0
    }
}

impl TryFrom<f64> for FiniteF64 {
    type Error = NltkError;

    fn try_from(value: f64) -> Result<Self> {
        Self::new(value)
    }
}

impl PartialEq for FiniteF64 {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for FiniteF64 {}

impl PartialOrd for FiniteF64 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for FiniteF64 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl Hash for FiniteF64 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

impl fmt::Display for FiniteF64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

// DD:DQ-16 — Mark extensible public enums as #[non_exhaustive].
// DD:DQ-94 — Represent heterogeneous NLTK feature values deterministically.
/// Heterogeneous feature value stored in a [`FeatureSet`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum FeatureValue {
    /// Explicit missing or absent feature value (corresponds to Python `None`).
    None,
    /// Boolean feature value.
    Bool(bool),
    /// Signed 64-bit integer feature value.
    Int(i64),
    /// Finite floating-point feature value.
    Float(FiniteF64),
    /// UTF-8 string feature value.
    String(String),
}

impl FeatureValue {
    /// Format the value using Python-style literal representation for tree pseudocode and reports.
    pub(crate) fn format_python_repr(&self) -> String {
        match self {
            Self::None => "None".to_string(),
            Self::Bool(true) => "True".to_string(),
            Self::Bool(false) => "False".to_string(),
            Self::Int(v) => v.to_string(),
            Self::Float(v) => v.to_string(),
            Self::String(s) => format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'")),
        }
    }

    /// Return `true` for `None` or `Bool` variants (used in Python NLTK display sort keys).
    pub(crate) fn is_none_or_bool(&self) -> bool {
        matches!(self, Self::None | Self::Bool(_))
    }
}

impl fmt::Display for FeatureValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => f.write_str("None"),
            Self::Bool(true) => f.write_str("True"),
            Self::Bool(false) => f.write_str("False"),
            Self::Int(v) => write!(f, "{v}"),
            Self::Float(v) => write!(f, "{v}"),
            Self::String(s) => f.write_str(s),
        }
    }
}

impl From<bool> for FeatureValue {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<i64> for FeatureValue {
    fn from(value: i64) -> Self {
        Self::Int(value)
    }
}

impl From<i32> for FeatureValue {
    fn from(value: i32) -> Self {
        Self::Int(i64::from(value))
    }
}

impl From<FiniteF64> for FeatureValue {
    fn from(value: FiniteF64) -> Self {
        Self::Float(value)
    }
}

impl From<String> for FeatureValue {
    fn from(value: String) -> Self {
        Self::String(value)
    }
}

impl From<&str> for FeatureValue {
    fn from(value: &str) -> Self {
        Self::String(value.to_owned())
    }
}

// DD:F-3 — Back FeatureSet with BTreeMap for completely deterministic iteration order.
// DD:DQ-94 — Define FeatureSet as BTreeMap<String, FeatureValue>.
/// Deterministic mapping from feature names to heterogeneous [`FeatureValue`] values.
pub type FeatureSet = BTreeMap<String, FeatureValue>;

// DD:F-1 — Preserve Python NLTK ClassifierI surface naming and workflow.
// DD:DQ-94 — Define thread-safe single-label ClassifierI trait returning DictionaryProbDist.
/// Processing interface for single-label classification.
pub trait ClassifierI<L: Ord + Clone>: Send + Sync {
    /// Return all known category labels used by this classifier in deterministic order.
    fn labels(&self) -> Vec<L>;

    /// Predict the single most appropriate label for `featureset`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn classify(&self, featureset: &FeatureSet) -> Result<L>;

    /// Compute a normalized probability distribution over labels for `featureset`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn prob_classify(&self, featureset: &FeatureSet) -> Result<DictionaryProbDist<L>>;

    /// Apply [`Self::classify`] to each feature set in `featuresets`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn classify_many(&self, featuresets: &[FeatureSet]) -> Result<Vec<L>> {
        let mut results = Vec::with_capacity(featuresets.len());
        for fs in featuresets {
            results.push(self.classify(fs)?);
        }
        Ok(results)
    }

    /// Apply [`Self::prob_classify`] to each feature set in `featuresets`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn prob_classify_many(&self, featuresets: &[FeatureSet]) -> Result<Vec<DictionaryProbDist<L>>> {
        let mut results = Vec::with_capacity(featuresets.len());
        for fs in featuresets {
            results.push(self.prob_classify(fs)?);
        }
        Ok(results)
    }
}

// DD:F-1 — Preserve Python NLTK MultiClassifierI surface naming and workflow.
// DD:DQ-94 — Define thread-safe multi-label MultiClassifierI trait returning BTreeSet<L>.
/// Processing interface for multi-label classification where each instance may receive zero or
/// more labels.
pub trait MultiClassifierI<L: Ord + Clone>: Send + Sync {
    /// Return all known category labels used by this multi-classifier in deterministic order.
    fn labels(&self) -> Vec<L>;

    /// Predict the set of labels applicable to `featureset`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn classify(&self, featureset: &FeatureSet) -> Result<BTreeSet<L>>;

    /// Compute a normalized probability distribution over label sets for `featureset`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn prob_classify(&self, featureset: &FeatureSet) -> Result<DictionaryProbDist<BTreeSet<L>>>;

    /// Apply [`Self::classify`] to each feature set in `featuresets`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn classify_many(&self, featuresets: &[FeatureSet]) -> Result<Vec<BTreeSet<L>>> {
        let mut results = Vec::with_capacity(featuresets.len());
        for fs in featuresets {
            results.push(self.classify(fs)?);
        }
        Ok(results)
    }

    /// Apply [`Self::prob_classify`] to each feature set in `featuresets`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn prob_classify_many(
        &self,
        featuresets: &[FeatureSet],
    ) -> Result<Vec<DictionaryProbDist<BTreeSet<L>>>> {
        let mut results = Vec::with_capacity(featuresets.len());
        for fs in featuresets {
            results.push(self.prob_classify(fs)?);
        }
        Ok(results)
    }
}
