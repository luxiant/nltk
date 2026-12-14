//! Maximum Entropy classifier (`MaxentClassifier`, `ConditionalExponentialClassifier`),
//! feature encodings (`BinaryMaxentFeatureEncoding`, `TypedMaxentFeatureEncoding`),
//! pure-Rust GIS/IIS trainers, and non-pickle `tabdata` codec (`MaxentEncoder`, `MaxentDecoder`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use nltk_resf_core::probability::{DictionaryProbDist, NINF, ProbDistI};
use nltk_resf_infra::data::{ArchiveLimits, DataFinder, PathPointer, ResourceDecoder};
use nltk_resf_infra::pathsec::{SafePath, SafeRoot};
use nltk_resf_infra::tabdata::{decode_lines, decode_table, encode_lines, encode_table};
use nltk_resf_infra::{NltkError, Result, SecurityErrorKind};

use crate::limits::NlpLimits;

use super::api::{ClassifierI, FeatureSet, FeatureValue, FiniteF64};
use super::util::log_likelihood;

const FILE_WEIGHTS: &str = "weights.txt";
const FILE_MAPPING: &str = "mapping.tab";
const FILE_LABELS: &str = "labels.txt";
const FILE_ALWAYSON: &str = "alwayson.tab";

/// Default maximum GIS/IIS training iterations (`100`).
pub const DEFAULT_MAXENT_MAX_ITER: usize = 100;

/// Default IIS inner Newton convergence tolerance (`1e-12`).
pub const DEFAULT_MAXENT_NEWTON_CONVERGE: f64 = 1e-12;

/// Default IIS inner Newton maximum iterations (`300`).
pub const DEFAULT_MAXENT_MAX_NEWTON_ITER: usize = 300;

// DD:F-1 — Preserve Python NLTK MaxentFeatureEncodingI contract as a thread-safe Rust trait.
// DD:DQ-95 — Define MaxentFeatureEncoding trait mapping (FeatureSet, label) to sparse joint vectors.
/// Encoding interface mapping `(featureset, label)` pairs to sparse `(feature_id, value)` vectors.
pub trait MaxentFeatureEncoding<L: Ord + Clone>: Send + Sync {
    /// Encode `(featureset, label)` as a sparse list of `(feature_id, value)` pairs.
    fn encode(&self, featureset: &FeatureSet, label: &L) -> Vec<(usize, f64)>;

    /// Total dimensionality of joint feature vectors produced by this encoding.
    fn length(&self) -> usize;

    /// Slice of known labels in deterministic order.
    fn labels(&self) -> &[L];

    /// Human-readable description of joint feature `fid`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn describe(&self, fid: usize) -> Result<String>;
}

// DD:DQ-95 — Implement BinaryMaxentFeatureEncoding with alwayson_features and unseen_features.
/// Binary joint-feature encoding mapping `(fname, fval, label)` combinations to binary indicators.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryMaxentFeatureEncoding<L: Ord + Clone> {
    labels: Vec<L>,
    mapping: BTreeMap<(String, FeatureValue, L), usize>,
    alwayson: BTreeMap<L, usize>,
    unseen: BTreeMap<String, usize>,
    known_fval_pairs: BTreeSet<(String, FeatureValue)>,
    length: usize,
}

impl<L: Ord + Clone + fmt::Display> BinaryMaxentFeatureEncoding<L> {
    /// Construct a binary encoding from explicit `labels` and `(fname, fval, label) -> fid` mapping.
    ///
    /// Mapping feature IDs must be exactly the contiguous integers `0..mapping.len()`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(
        labels: Vec<L>,
        mapping: BTreeMap<(String, FeatureValue, L), usize>,
        unseen_features: bool,
        alwayson_features: bool,
    ) -> Result<Self> {
        if labels.is_empty() {
            return Err(NltkError::invalid_argument(
                "labels",
                "BinaryMaxentFeatureEncoding requires at least one label",
            ));
        }

        let mut seen_fids = vec![false; mapping.len()];
        for &fid in mapping.values() {
            if fid >= mapping.len() || seen_fids[fid] {
                return Err(NltkError::invalid_argument(
                    "mapping",
                    "mapping feature IDs must be exactly the contiguous range 0..mapping.len()",
                ));
            }
            seen_fids[fid] = true;
        }

        let mut length = mapping.len();
        let mut alwayson = BTreeMap::new();
        if alwayson_features {
            for label in &labels {
                alwayson.insert(label.clone(), length);
                length += 1;
            }
        }

        let mut unseen = BTreeMap::new();
        if unseen_features {
            let fnames: BTreeSet<String> = mapping.keys().map(|(f, _, _)| f.clone()).collect();
            for fname in fnames {
                unseen.insert(fname, length);
                length += 1;
            }
        }

        let known_fval_pairs = mapping
            .keys()
            .map(|(fname, fval, _)| (fname.clone(), fval.clone()))
            .collect();

        Ok(Self {
            labels,
            mapping,
            alwayson,
            unseen,
            known_fval_pairs,
            length,
        })
    }

    /// Construct a binary encoding with explicit feature IDs for both `mapping` and `alwayson`.
    ///
    /// Used by [`MaxentDecoder`] to preserve exact feature IDs from shipped `alwayson.tab` files.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Serialization`] when invalid or
    /// out-of-range arguments or malformed encoded or textual formats occur.
    pub fn from_explicit_parts(
        labels: Vec<L>,
        mapping: BTreeMap<(String, FeatureValue, L), usize>,
        alwayson: BTreeMap<L, usize>,
        unseen: BTreeMap<String, usize>,
    ) -> Result<Self> {
        if labels.is_empty() {
            return Err(NltkError::invalid_argument(
                "labels",
                "BinaryMaxentFeatureEncoding requires at least one label",
            ));
        }
        let total = mapping.len() + alwayson.len() + unseen.len();
        let mut seen = vec![false; total];
        for &fid in mapping
            .values()
            .chain(alwayson.values())
            .chain(unseen.values())
        {
            if fid >= total || seen[fid] {
                return Err(NltkError::serialization(
                    "maxent",
                    "feature IDs across mapping, alwayson, and unseen must be unique and contiguous in 0..total",
                ));
            }
            seen[fid] = true;
        }

        let known_fval_pairs = mapping
            .keys()
            .map(|(fname, fval, _)| (fname.clone(), fval.clone()))
            .collect();

        Ok(Self {
            labels,
            mapping,
            alwayson,
            unseen,
            known_fval_pairs,
            length: total,
        })
    }

    /// Learn a [`BinaryMaxentFeatureEncoding`] from labeled training feature sets.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn train(
        train_toks: &[(FeatureSet, L)],
        count_cutoff: usize,
        labels: Option<Vec<L>>,
        unseen_features: bool,
        alwayson_features: bool,
        limits: &NlpLimits,
    ) -> Result<Self> {
        limits.validate()?;
        if train_toks.is_empty() {
            return Err(NltkError::invalid_argument(
                "train_toks",
                "BinaryMaxentFeatureEncoding::train requires at least one training example",
            ));
        }

        let allowed_labels: Option<BTreeSet<L>> =
            labels.as_ref().map(|v| v.iter().cloned().collect());
        let mut seen_labels: BTreeSet<L> = BTreeSet::new();
        let mut counts: BTreeMap<(String, FeatureValue), usize> = BTreeMap::new();
        let mut mapping: BTreeMap<(String, FeatureValue, L), usize> = BTreeMap::new();

        for (fs, label) in train_toks {
            if let Some(allowed) = &allowed_labels
                && !allowed.contains(label)
            {
                return Err(NltkError::invalid_argument(
                    "train_toks",
                    format!("unexpected label `{label}` outside provided label set"),
                ));
            }
            if seen_labels.insert(label.clone()) && seen_labels.len() > limits.max_labels {
                return Err(NltkError::invalid_argument(
                    "train_toks",
                    format!(
                        "number of labels exceeds max_labels ({})",
                        limits.max_labels
                    ),
                ));
            }
            for (fname, fval) in fs {
                let c = counts.entry((fname.clone(), fval.clone())).or_insert(0);
                *c += 1;
                if *c >= count_cutoff {
                    let key = (fname.clone(), fval.clone(), label.clone());
                    if !mapping.contains_key(&key) {
                        let next_id = mapping.len();
                        if next_id >= limits.max_features {
                            return Err(NltkError::invalid_argument(
                                "train_toks",
                                format!(
                                    "number of joint features exceeds max_features ({})",
                                    limits.max_features
                                ),
                            ));
                        }
                        mapping.insert(key, next_id);
                    }
                }
            }
        }

        let final_labels = match labels {
            Some(v) => v,
            None => seen_labels.into_iter().collect(),
        };
        if final_labels.len() > limits.max_labels {
            return Err(NltkError::invalid_argument(
                "labels",
                format!(
                    "number of labels exceeds max_labels ({})",
                    limits.max_labels
                ),
            ));
        }

        let encoding = Self::new(final_labels, mapping, unseen_features, alwayson_features)?;
        if encoding.length > limits.max_features {
            return Err(NltkError::invalid_argument(
                "train_toks",
                format!(
                    "total encoded features ({}) exceeds max_features ({})",
                    encoding.length, limits.max_features
                ),
            ));
        }
        Ok(encoding)
    }

    /// Borrow the `(fname, fval, label) -> fid` mapping.
    pub fn mapping(&self) -> &BTreeMap<(String, FeatureValue, L), usize> {
        &self.mapping
    }

    /// Borrow the `label -> fid` always-on feature mapping.
    pub fn alwayson(&self) -> &BTreeMap<L, usize> {
        &self.alwayson
    }

    /// Borrow the `fname -> fid` unseen-value feature mapping.
    pub fn unseen(&self) -> &BTreeMap<String, usize> {
        &self.unseen
    }

    /// Return the number of unique input feature names present in `mapping`.
    pub fn unique_feature_name_count(&self) -> usize {
        self.mapping
            .keys()
            .map(|(fname, _, _)| fname.as_str())
            .collect::<BTreeSet<_>>()
            .len()
    }
}

impl<L: Ord + Clone + fmt::Display + Send + Sync> MaxentFeatureEncoding<L>
    for BinaryMaxentFeatureEncoding<L>
{
    fn encode(&self, featureset: &FeatureSet, label: &L) -> Vec<(usize, f64)> {
        let mut encoded = Vec::new();
        for (fname, fval) in featureset {
            if let Some(&fid) = self
                .mapping
                .get(&(fname.clone(), fval.clone(), label.clone()))
            {
                encoded.push((fid, 1.0));
            } else if !self.unseen.is_empty()
                && !self
                    .known_fval_pairs
                    .contains(&(fname.clone(), fval.clone()))
                && let Some(&fid) = self.unseen.get(fname)
            {
                encoded.push((fid, 1.0));
            }
        }
        if let Some(&fid) = self.alwayson.get(label) {
            encoded.push((fid, 1.0));
        }
        encoded
    }

    fn length(&self) -> usize {
        self.length
    }

    fn labels(&self) -> &[L] {
        &self.labels
    }

    fn describe(&self, fid: usize) -> Result<String> {
        for ((fname, fval, label), &id) in &self.mapping {
            if id == fid {
                return Ok(format!(
                    "{fname}=={} and label is '{label}'",
                    fval.format_python_repr()
                ));
            }
        }
        for (label, &id) in &self.alwayson {
            if id == fid {
                return Ok(format!("label is '{label}'"));
            }
        }
        for (fname, &id) in &self.unseen {
            if id == fid {
                return Ok(format!("{fname} is unseen"));
            }
        }
        Err(NltkError::invalid_argument(
            "fid",
            format!("feature id {fid} out of range"),
        ))
    }
}

/// Key discriminant used by [`TypedMaxentFeatureEncoding`] to separate numeric value features
/// from binary categorical features.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum TypedFeatureKey {
    Binary(FeatureValue),
    IntType,
    FloatType,
}

impl fmt::Display for TypedFeatureKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Binary(v) => f.write_str(&v.format_python_repr()),
            Self::IntType => f.write_str("<class 'int'>"),
            Self::FloatType => f.write_str("<class 'float'>"),
        }
    }
}

// DD:DQ-95 — Implement TypedMaxentFeatureEncoding supporting numeric (int/float) and binary features.
/// Typed joint-feature encoding that scales integer and float features by their numeric values
/// while treating boolean, string, and `None` features as binary indicators.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypedMaxentFeatureEncoding<L: Ord + Clone> {
    labels: Vec<L>,
    mapping: BTreeMap<(String, TypedFeatureKey, L), usize>,
    alwayson: BTreeMap<L, usize>,
    unseen: BTreeMap<String, usize>,
    known_binary_pairs: BTreeSet<(String, FeatureValue)>,
    length: usize,
}

impl<L: Ord + Clone + fmt::Display> TypedMaxentFeatureEncoding<L> {
    /// Learn a [`TypedMaxentFeatureEncoding`] from labeled training feature sets.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn train(
        train_toks: &[(FeatureSet, L)],
        count_cutoff: usize,
        labels: Option<Vec<L>>,
        unseen_features: bool,
        alwayson_features: bool,
        limits: &NlpLimits,
    ) -> Result<Self> {
        limits.validate()?;
        if train_toks.is_empty() {
            return Err(NltkError::invalid_argument(
                "train_toks",
                "TypedMaxentFeatureEncoding::train requires at least one training example",
            ));
        }

        let allowed_labels: Option<BTreeSet<L>> =
            labels.as_ref().map(|v| v.iter().cloned().collect());
        let mut seen_labels: BTreeSet<L> = BTreeSet::new();
        let mut counts: BTreeMap<(String, TypedFeatureKey), usize> = BTreeMap::new();
        let mut mapping: BTreeMap<(String, TypedFeatureKey, L), usize> = BTreeMap::new();

        for (fs, label) in train_toks {
            if let Some(allowed) = &allowed_labels
                && !allowed.contains(label)
            {
                return Err(NltkError::invalid_argument(
                    "train_toks",
                    format!("unexpected label `{label}` outside provided label set"),
                ));
            }
            if seen_labels.insert(label.clone()) && seen_labels.len() > limits.max_labels {
                return Err(NltkError::invalid_argument(
                    "train_toks",
                    format!(
                        "number of labels exceeds max_labels ({})",
                        limits.max_labels
                    ),
                ));
            }
            for (fname, fval) in fs {
                let tkey = match fval {
                    FeatureValue::Int(_) => TypedFeatureKey::IntType,
                    FeatureValue::Float(_) => TypedFeatureKey::FloatType,
                    other => TypedFeatureKey::Binary(other.clone()),
                };
                let c = counts.entry((fname.clone(), tkey.clone())).or_insert(0);
                *c += 1;
                if *c >= count_cutoff {
                    let key = (fname.clone(), tkey, label.clone());
                    if !mapping.contains_key(&key) {
                        let next_id = mapping.len();
                        if next_id >= limits.max_features {
                            return Err(NltkError::invalid_argument(
                                "train_toks",
                                format!(
                                    "number of joint features exceeds max_features ({})",
                                    limits.max_features
                                ),
                            ));
                        }
                        mapping.insert(key, next_id);
                    }
                }
            }
        }

        let final_labels = match labels {
            Some(v) => v,
            None => seen_labels.into_iter().collect(),
        };
        if final_labels.len() > limits.max_labels {
            return Err(NltkError::invalid_argument(
                "labels",
                format!(
                    "number of labels exceeds max_labels ({})",
                    limits.max_labels
                ),
            ));
        }

        let mut length = mapping.len();
        let mut alwayson = BTreeMap::new();
        if alwayson_features {
            for label in &final_labels {
                alwayson.insert(label.clone(), length);
                length += 1;
            }
        }

        let mut unseen = BTreeMap::new();
        if unseen_features {
            let fnames: BTreeSet<String> = mapping.keys().map(|(f, _, _)| f.clone()).collect();
            for fname in fnames {
                unseen.insert(fname, length);
                length += 1;
            }
        }

        if length > limits.max_features {
            return Err(NltkError::invalid_argument(
                "train_toks",
                format!(
                    "total encoded features ({length}) exceeds max_features ({})",
                    limits.max_features
                ),
            ));
        }

        let mut known_binary_pairs = BTreeSet::new();
        for (fname, tkey, _) in mapping.keys() {
            if let TypedFeatureKey::Binary(v) = tkey {
                known_binary_pairs.insert((fname.clone(), v.clone()));
            }
        }

        Ok(Self {
            labels: final_labels,
            mapping,
            alwayson,
            unseen,
            known_binary_pairs,
            length,
        })
    }
}

impl<L: Ord + Clone + fmt::Display + Send + Sync> MaxentFeatureEncoding<L>
    for TypedMaxentFeatureEncoding<L>
{
    fn encode(&self, featureset: &FeatureSet, label: &L) -> Vec<(usize, f64)> {
        let mut encoded = Vec::new();
        for (fname, fval) in featureset {
            match fval {
                FeatureValue::Int(n) => {
                    if let Some(&fid) =
                        self.mapping
                            .get(&(fname.clone(), TypedFeatureKey::IntType, label.clone()))
                    {
                        encoded.push((fid, *n as f64));
                    }
                }
                FeatureValue::Float(v) => {
                    if let Some(&fid) = self.mapping.get(&(
                        fname.clone(),
                        TypedFeatureKey::FloatType,
                        label.clone(),
                    )) {
                        encoded.push((fid, v.get()));
                    }
                }
                other => {
                    if let Some(&fid) = self.mapping.get(&(
                        fname.clone(),
                        TypedFeatureKey::Binary(other.clone()),
                        label.clone(),
                    )) {
                        encoded.push((fid, 1.0));
                    } else if !self.unseen.is_empty()
                        && !self
                            .known_binary_pairs
                            .contains(&(fname.clone(), other.clone()))
                        && let Some(&fid) = self.unseen.get(fname)
                    {
                        encoded.push((fid, 1.0));
                    }
                }
            }
        }
        if let Some(&fid) = self.alwayson.get(label) {
            encoded.push((fid, 1.0));
        }
        encoded
    }

    fn length(&self) -> usize {
        self.length
    }

    fn labels(&self) -> &[L] {
        &self.labels
    }

    fn describe(&self, fid: usize) -> Result<String> {
        for ((fname, tkey, label), &id) in &self.mapping {
            if id == fid {
                return Ok(format!("{fname}=={tkey} and label is '{label}'"));
            }
        }
        for (label, &id) in &self.alwayson {
            if id == fid {
                return Ok(format!("label is '{label}'"));
            }
        }
        for (fname, &id) in &self.unseen {
            if id == fid {
                return Ok(format!("{fname} is unseen"));
            }
        }
        Err(NltkError::invalid_argument(
            "fid",
            format!("feature id {fid} out of range"),
        ))
    }
}

/// Internal GIS correction-feature wrapper ensuring every joint feature vector sums to `c_const`.
struct GisCorrectionEncoding<L: Ord + Clone> {
    inner: Arc<dyn MaxentFeatureEncoding<L>>,
    c_const: f64,
}

impl<L: Ord + Clone + Send + Sync> MaxentFeatureEncoding<L> for GisCorrectionEncoding<L> {
    fn encode(&self, featureset: &FeatureSet, label: &L) -> Vec<(usize, f64)> {
        let mut vec = self.inner.encode(featureset, label);
        let total: f64 = vec.iter().map(|(_, v)| *v).sum();
        let correction = (self.c_const - total).max(0.0);
        vec.push((self.inner.length(), correction));
        vec
    }

    fn length(&self) -> usize {
        self.inner.length() + 1
    }

    fn labels(&self) -> &[L] {
        self.inner.labels()
    }

    fn describe(&self, fid: usize) -> Result<String> {
        if fid == self.inner.length() {
            Ok(format!("Correction feature ({})", self.c_const))
        } else {
            self.inner.describe(fid)
        }
    }
}

// DD:DQ-16 — Mark extensible public enums as #[non_exhaustive].
// DD:DQ-95 — Support pure-Rust GIS and IIS iterative scaling algorithms for MaxentClassifier.
/// Optimization algorithm for training a [`MaxentClassifier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MaxentAlgorithm {
    /// Generalized Iterative Scaling (GIS).
    Gis,
    /// Improved Iterative Scaling (IIS, default).
    Iis,
}

// DD:DQ-16 — Provide Default + builder configuration struct for MaxentClassifier training.
// DD:DQ-95 — Configure GIS/IIS training cutoffs, encoding flags, Newton parameters, and limits.
/// Training configuration for [`MaxentClassifier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaxentTrainConfig {
    /// Optimization algorithm (default [`MaxentAlgorithm::Iis`]).
    pub algorithm: MaxentAlgorithm,
    /// Maximum outer GIS/IIS iterations (default `100`).
    pub max_iter: usize,
    /// Optional log-likelihood stopping threshold (stored as negative upper bound).
    pub min_ll: Option<f64>,
    /// Optional minimum per-iteration log-likelihood improvement threshold.
    pub min_lldelta: Option<f64>,
    /// Minimum training count required for a feature to enter the encoding (default `0`).
    pub count_cutoff: usize,
    /// Whether to include unseen-value indicator features (default `false`).
    pub unseen_features: bool,
    /// Whether to include always-on label prior features (default `false`).
    pub alwayson_features: bool,
    /// Convergence tolerance for IIS Newton root-finding (default `1e-12`).
    pub newton_converge: f64,
    /// Maximum Newton steps per IIS iteration (default `300`).
    pub max_newton_iter: usize,
    /// Global NLP resource limits enforced during training.
    pub limits: NlpLimits,
}

impl Default for MaxentTrainConfig {
    fn default() -> Self {
        Self {
            algorithm: MaxentAlgorithm::Iis,
            max_iter: DEFAULT_MAXENT_MAX_ITER,
            min_ll: None,
            min_lldelta: None,
            count_cutoff: 0,
            unseen_features: false,
            alwayson_features: false,
            newton_converge: DEFAULT_MAXENT_NEWTON_CONVERGE,
            max_newton_iter: DEFAULT_MAXENT_MAX_NEWTON_ITER,
            limits: NlpLimits::default(),
        }
    }
}

impl MaxentTrainConfig {
    /// Create a default [`MaxentTrainConfig`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Select the iterative scaling algorithm (`Gis` or `Iis`).
    pub fn with_algorithm(mut self, algorithm: MaxentAlgorithm) -> Self {
        self.algorithm = algorithm;
        self
    }

    /// Set the maximum outer iterations.
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set the optional log-likelihood cutoff.
    pub fn with_min_ll(mut self, min_ll: Option<f64>) -> Self {
        self.min_ll = min_ll;
        self
    }

    /// Set the optional minimum log-likelihood improvement per iteration.
    pub fn with_min_lldelta(mut self, min_lldelta: Option<f64>) -> Self {
        self.min_lldelta = min_lldelta;
        self
    }

    /// Set the feature frequency cutoff.
    pub fn with_count_cutoff(mut self, count_cutoff: usize) -> Self {
        self.count_cutoff = count_cutoff;
        self
    }

    /// Enable or disable unseen-value features when building a default encoding.
    pub fn with_unseen_features(mut self, unseen_features: bool) -> Self {
        self.unseen_features = unseen_features;
        self
    }

    /// Enable or disable always-on label prior features when building a default encoding.
    pub fn with_alwayson_features(mut self, alwayson_features: bool) -> Self {
        self.alwayson_features = alwayson_features;
        self
    }

    /// Set IIS Newton convergence tolerance.
    pub fn with_newton_converge(mut self, newton_converge: f64) -> Self {
        self.newton_converge = newton_converge;
        self
    }

    /// Set IIS maximum Newton iterations per outer step.
    pub fn with_max_newton_iter(mut self, max_newton_iter: usize) -> Self {
        self.max_newton_iter = max_newton_iter;
        self
    }

    /// Override [`NlpLimits`].
    pub fn with_limits(mut self, limits: NlpLimits) -> Self {
        self.limits = limits;
        self
    }

    fn validate(&self) -> Result<()> {
        self.limits.validate()?;
        if self.max_iter == 0 || self.max_iter > self.limits.max_iterations {
            return Err(NltkError::invalid_argument(
                "max_iter",
                format!(
                    "max_iter ({}) must be in 1..={}",
                    self.max_iter, self.limits.max_iterations
                ),
            ));
        }
        if let Some(ll) = self.min_ll
            && !ll.is_finite()
        {
            return Err(NltkError::invalid_argument(
                "min_ll",
                "min_ll must be finite",
            ));
        }
        if let Some(delta) = self.min_lldelta
            && (!delta.is_finite() || delta < 0.0)
        {
            return Err(NltkError::invalid_argument(
                "min_lldelta",
                "min_lldelta must be finite and non-negative",
            ));
        }
        if !self.newton_converge.is_finite() || self.newton_converge <= 0.0 {
            return Err(NltkError::invalid_argument(
                "newton_converge",
                "newton_converge must be finite and positive",
            ));
        }
        if self.max_newton_iter == 0 || self.max_newton_iter > self.limits.max_iterations {
            return Err(NltkError::invalid_argument(
                "max_newton_iter",
                format!(
                    "max_newton_iter ({}) must be in 1..={}",
                    self.max_newton_iter, self.limits.max_iterations
                ),
            ));
        }
        Ok(())
    }
}

struct CutoffChecker {
    max_iter: usize,
    min_ll: Option<f64>,
    min_lldelta: Option<f64>,
    prev_ll: Option<f64>,
    iter: usize,
}

impl CutoffChecker {
    fn new(config: &MaxentTrainConfig) -> Self {
        Self {
            max_iter: config.max_iter,
            min_ll: config.min_ll.map(|v| -v.abs()),
            min_lldelta: config.min_lldelta.map(f64::abs),
            prev_ll: None,
            iter: 1,
        }
    }

    fn should_stop<L: Ord + Clone + Send + Sync + 'static>(
        &mut self,
        classifier: &MaxentClassifier<L>,
        train_toks: &[(FeatureSet, L)],
    ) -> Result<bool> {
        self.iter += 1;
        if self.iter >= self.max_iter {
            return Ok(true);
        }
        if self.min_ll.is_some() || self.min_lldelta.is_some() {
            let new_ll = log_likelihood(classifier, train_toks)?;
            if !new_ll.is_finite() {
                return Ok(true);
            }
            if let Some(min_ll) = self.min_ll
                && new_ll >= min_ll
            {
                return Ok(true);
            }
            if let (Some(delta), Some(prev)) = (self.min_lldelta, self.prev_ll)
                && (new_ll - prev) <= delta
            {
                return Ok(true);
            }
            self.prev_ll = Some(new_ll);
        }
        Ok(false)
    }
}

// DD:F-1 — Preserve Python NLTK MaxentClassifier API and base-2 exponential weight semantics.
// DD:DQ-95 — Implement pure-Rust MaxentClassifier trained via GIS or IIS.
/// Maximum Entropy (conditional exponential) classifier parameterized by a feature encoding and
/// base-2 log-weight vector.
#[derive(Clone)]
pub struct MaxentClassifier<L: Ord + Clone + Send + Sync + 'static> {
    encoding: Arc<dyn MaxentFeatureEncoding<L>>,
    weights: Vec<f64>,
    logarithmic: bool,
}

// DD:DQ-95 — Alias ConditionalExponentialClassifier to MaxentClassifier matching upstream NLTK.
/// Type alias for [`MaxentClassifier`], matching upstream `nltk.classify.ConditionalExponentialClassifier`.
pub type ConditionalExponentialClassifier<L> = MaxentClassifier<L>;

impl<L: Ord + Clone + Send + Sync + fmt::Debug + 'static> fmt::Debug for MaxentClassifier<L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MaxentClassifier")
            .field("labels", &self.encoding.labels())
            .field("num_features", &self.weights.len())
            .field("logarithmic", &self.logarithmic)
            .finish()
    }
}

impl<L: Ord + Clone + Send + Sync + 'static> MaxentClassifier<L> {
    /// Construct a [`MaxentClassifier`] from an encoding and weight vector.
    ///
    /// Rejects weight length mismatches and `NaN` weights (`-inf` is normalized to [`NINF`]).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(
        encoding: Arc<dyn MaxentFeatureEncoding<L>>,
        weights: Vec<f64>,
        logarithmic: bool,
    ) -> Result<Self> {
        if encoding.length() != weights.len() {
            return Err(NltkError::invalid_argument(
                "weights",
                format!(
                    "weight vector length ({}) does not match encoding length ({})",
                    weights.len(),
                    encoding.length()
                ),
            ));
        }
        let mut sanitized = Vec::with_capacity(weights.len());
        for &w in &weights {
            if w.is_nan() || w == f64::INFINITY {
                return Err(NltkError::invalid_argument(
                    "weights",
                    "weights must not contain NaN or +Infinity",
                ));
            }
            if w == f64::NEG_INFINITY || w < NINF {
                sanitized.push(NINF);
            } else {
                sanitized.push(w);
            }
        }
        Ok(Self {
            encoding,
            weights: sanitized,
            logarithmic,
        })
    }

    /// Borrow the feature weight vector.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Replace the feature weight vector after validating length and finiteness.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn set_weights(&mut self, new_weights: Vec<f64>) -> Result<()> {
        if self.encoding.length() != new_weights.len() {
            return Err(NltkError::invalid_argument(
                "new_weights",
                format!(
                    "weight vector length ({}) does not match encoding length ({})",
                    new_weights.len(),
                    self.encoding.length()
                ),
            ));
        }
        for &w in &new_weights {
            if w.is_nan() || w == f64::INFINITY {
                return Err(NltkError::invalid_argument(
                    "new_weights",
                    "weights must not contain NaN or +Infinity",
                ));
            }
        }
        self.weights = new_weights
            .into_iter()
            .map(|w| {
                if w == f64::NEG_INFINITY || w < NINF {
                    NINF
                } else {
                    w
                }
            })
            .collect();
        Ok(())
    }

    /// Borrow the underlying feature encoding.
    pub fn encoding(&self) -> &dyn MaxentFeatureEncoding<L> {
        self.encoding.as_ref()
    }

    /// Return `true` when weights are stored in base-2 log space.
    pub fn is_logarithmic(&self) -> bool {
        self.logarithmic
    }

    /// Return up to `n` feature IDs ordered by descending `|weight|` (tie-broken by ascending ID).
    pub fn most_informative_features(&self, n: usize) -> Vec<usize> {
        let mut fids: Vec<usize> = (0..self.weights.len()).collect();
        fids.sort_by(|&a, &b| {
            self.weights[b]
                .abs()
                .total_cmp(&self.weights[a].abs())
                .then_with(|| a.cmp(&b))
        });
        fids.truncate(n);
        fids
    }

    /// Format the `n` most informative features and their weights as a deterministic string table.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn format_most_informative_features(&self, n: usize) -> Result<String> {
        let fids = self.most_informative_features(n);
        let mut lines = Vec::with_capacity(fids.len());
        for fid in fids {
            let descr = self.encoding.describe(fid)?;
            lines.push(format!("{:8.3} {descr}", self.weights[fid]));
        }
        Ok(lines.join("\n"))
    }

    /// Train a [`MaxentClassifier`] with [`MaxentTrainConfig::default()`] (IIS, 100 iterations).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn train(train_toks: &[(FeatureSet, L)]) -> Result<Self>
    where
        L: fmt::Display,
    {
        Self::train_with_config(train_toks, &MaxentTrainConfig::default())
    }

    /// Train a [`MaxentClassifier`] using `config` and an automatically built binary encoding.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn train_with_config(
        train_toks: &[(FeatureSet, L)],
        config: &MaxentTrainConfig,
    ) -> Result<Self>
    where
        L: fmt::Display,
    {
        config.validate()?;
        let base_encoding = BinaryMaxentFeatureEncoding::train(
            train_toks,
            config.count_cutoff,
            None,
            config.unseen_features,
            config.alwayson_features,
            &config.limits,
        )?;
        match config.algorithm {
            MaxentAlgorithm::Gis => {
                let c_const = (base_encoding.unique_feature_name_count() + 1) as f64;
                let gis_enc: Arc<dyn MaxentFeatureEncoding<L>> = Arc::new(GisCorrectionEncoding {
                    inner: Arc::new(base_encoding),
                    c_const,
                });
                train_gis_internal(train_toks, gis_enc, c_const, config)
            }
            MaxentAlgorithm::Iis => train_iis_internal(train_toks, Arc::new(base_encoding), config),
        }
    }

    /// Train a [`MaxentClassifier`] with a caller-supplied [`MaxentFeatureEncoding`] and `config`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn train_with_encoding(
        train_toks: &[(FeatureSet, L)],
        encoding: Arc<dyn MaxentFeatureEncoding<L>>,
        config: &MaxentTrainConfig,
    ) -> Result<Self> {
        config.validate()?;
        if train_toks.is_empty() {
            return Err(NltkError::invalid_argument(
                "train_toks",
                "MaxentClassifier::train_with_encoding requires at least one training example",
            ));
        }
        if encoding.length() > config.limits.max_features {
            return Err(NltkError::invalid_argument(
                "encoding",
                format!(
                    "encoding length ({}) exceeds max_features ({})",
                    encoding.length(),
                    config.limits.max_features
                ),
            ));
        }
        if encoding.labels().len() > config.limits.max_labels {
            return Err(NltkError::invalid_argument(
                "encoding",
                format!(
                    "encoding label count ({}) exceeds max_labels ({})",
                    encoding.labels().len(),
                    config.limits.max_labels
                ),
            ));
        }
        match config.algorithm {
            MaxentAlgorithm::Gis => {
                let mut max_sum = 0.0_f64;
                for (fs, _) in train_toks {
                    for label in encoding.labels() {
                        let sum: f64 = encoding.encode(fs, label).iter().map(|(_, v)| *v).sum();
                        if !sum.is_finite() || sum < 0.0 {
                            return Err(NltkError::domain(
                                "classify",
                                "GIS requires non-negative finite joint feature sums",
                            ));
                        }
                        if sum > max_sum {
                            max_sum = sum;
                        }
                    }
                }
                let c_const = (max_sum + 1.0).max(1.0);
                let gis_enc: Arc<dyn MaxentFeatureEncoding<L>> = Arc::new(GisCorrectionEncoding {
                    inner: encoding,
                    c_const,
                });
                train_gis_internal(train_toks, gis_enc, c_const, config)
            }
            MaxentAlgorithm::Iis => train_iis_internal(train_toks, encoding, config),
        }
    }
}

impl<L: Ord + Clone + Send + Sync + 'static> ClassifierI<L> for MaxentClassifier<L> {
    fn labels(&self) -> Vec<L> {
        self.encoding.labels().to_vec()
    }

    fn classify(&self, featureset: &FeatureSet) -> Result<L> {
        let pdist = self.prob_classify(featureset)?;
        match pdist.max() {
            Some(label) => Ok(label.clone()),
            None => Err(NltkError::domain(
                "classify",
                "MaxentClassifier has no labels to classify",
            )),
        }
    }

    fn prob_classify(&self, featureset: &FeatureSet) -> Result<DictionaryProbDist<L>> {
        let mut prob_dict: BTreeMap<L, f64> = BTreeMap::new();
        for label in self.encoding.labels() {
            let fvec = self.encoding.encode(featureset, label);
            if self.logarithmic {
                let mut total = 0.0_f64;
                for (fid, fval) in fvec {
                    if fid >= self.weights.len() {
                        return Err(NltkError::domain(
                            "classify",
                            format!("encoded feature id {fid} out of range"),
                        ));
                    }
                    let w = self.weights[fid];
                    if w <= NINF {
                        if fval != 0.0 {
                            total = NINF;
                            break;
                        }
                    } else {
                        total += w * fval;
                    }
                }
                if !total.is_finite() || total < NINF {
                    total = NINF;
                }
                prob_dict.insert(label.clone(), total);
            } else {
                let mut prod = 1.0_f64;
                for (fid, fval) in fvec {
                    if fid >= self.weights.len() {
                        return Err(NltkError::domain(
                            "classify",
                            format!("encoded feature id {fid} out of range"),
                        ));
                    }
                    prod *= self.weights[fid].powf(fval);
                }
                if !prod.is_finite() || prod < 0.0 {
                    return Err(NltkError::domain(
                        "classify",
                        "non-logarithmic Maxent weight produced non-finite or negative score",
                    ));
                }
                prob_dict.insert(label.clone(), prod);
            }
        }
        DictionaryProbDist::new(prob_dict, self.logarithmic, true)
    }
}

fn calculate_empirical_fcount<L: Ord + Clone>(
    train_toks: &[(FeatureSet, L)],
    encoding: &dyn MaxentFeatureEncoding<L>,
) -> Result<Vec<f64>> {
    let mut fcount = vec![0.0_f64; encoding.length()];
    for (fs, label) in train_toks {
        for (fid, val) in encoding.encode(fs, label) {
            if fid >= fcount.len() {
                return Err(NltkError::domain(
                    "classify",
                    format!("encoded feature id {fid} out of range"),
                ));
            }
            fcount[fid] += val;
        }
    }
    Ok(fcount)
}

fn calculate_estimated_fcount<L: Ord + Clone + Send + Sync + 'static>(
    classifier: &MaxentClassifier<L>,
    train_toks: &[(FeatureSet, L)],
    encoding: &dyn MaxentFeatureEncoding<L>,
) -> Result<Vec<f64>> {
    let mut fcount = vec![0.0_f64; encoding.length()];
    for (fs, _) in train_toks {
        let pdist = classifier.prob_classify(fs)?;
        for label in encoding.labels() {
            let prob = pdist.prob(label);
            for (fid, fval) in encoding.encode(fs, label) {
                fcount[fid] += prob * fval;
            }
        }
    }
    Ok(fcount)
}

fn train_gis_internal<L: Ord + Clone + Send + Sync + 'static>(
    train_toks: &[(FeatureSet, L)],
    encoding: Arc<dyn MaxentFeatureEncoding<L>>,
    c_const: f64,
    config: &MaxentTrainConfig,
) -> Result<MaxentClassifier<L>> {
    let c_inv = 1.0 / c_const;
    let empirical = calculate_empirical_fcount(train_toks, encoding.as_ref())?;
    let mut unattested = vec![false; empirical.len()];
    let mut weights = vec![0.0_f64; empirical.len()];
    let mut log_empirical = vec![NINF; empirical.len()];

    for (fid, &emp) in empirical.iter().enumerate() {
        if emp == 0.0 {
            unattested[fid] = true;
            weights[fid] = NINF;
        } else if emp > 0.0 {
            log_empirical[fid] = emp.log2();
        } else {
            return Err(NltkError::domain(
                "classify",
                "GIS requires non-negative empirical feature counts",
            ));
        }
    }

    let mut classifier = MaxentClassifier::new(Arc::clone(&encoding), weights, true)?;
    let mut checker = CutoffChecker::new(config);

    loop {
        let estimated = calculate_estimated_fcount(&classifier, train_toks, encoding.as_ref())?;
        let mut next_weights = classifier.weights.clone();
        for fid in 0..next_weights.len() {
            if unattested[fid] {
                continue;
            }
            let est = estimated[fid];
            if est > 0.0 && est.is_finite() {
                let updated = next_weights[fid] + (log_empirical[fid] - est.log2()) * c_inv;
                if !updated.is_finite() {
                    return Err(NltkError::domain(
                        "classify",
                        "GIS weight update produced non-finite value",
                    ));
                }
                next_weights[fid] = updated;
            }
        }
        classifier.set_weights(next_weights)?;
        if checker.should_stop(&classifier, train_toks)? {
            break;
        }
    }

    Ok(classifier)
}

fn train_iis_internal<L: Ord + Clone + Send + Sync + 'static>(
    train_toks: &[(FeatureSet, L)],
    encoding: Arc<dyn MaxentFeatureEncoding<L>>,
    config: &MaxentTrainConfig,
) -> Result<MaxentClassifier<L>> {
    let n_toks = train_toks.len() as f64;
    let empirical_counts = calculate_empirical_fcount(train_toks, encoding.as_ref())?;
    let empirical_ffreq: Vec<f64> = empirical_counts.iter().map(|&c| c / n_toks).collect();

    // Compress distinct nf(fs, label) sums into dense row indices deterministically.
    let mut nf_set: BTreeSet<FiniteF64> = BTreeSet::new();
    for (fs, _) in train_toks {
        for label in encoding.labels() {
            let nf: f64 = encoding.encode(fs, label).iter().map(|(_, v)| *v).sum();
            let key = FiniteF64::new(nf)?;
            nf_set.insert(key);
        }
    }
    let nf_values: Vec<f64> = nf_set.iter().map(|v| v.get()).collect();
    let nf_index: BTreeMap<FiniteF64, usize> = nf_set
        .into_iter()
        .enumerate()
        .map(|(idx, val)| (val, idx))
        .collect();

    let n_feat = encoding.length();
    let mut unattested = vec![false; n_feat];
    let mut weights = vec![0.0_f64; n_feat];
    for (fid, &emp) in empirical_ffreq.iter().enumerate() {
        if emp == 0.0 {
            unattested[fid] = true;
            weights[fid] = NINF;
        }
    }

    let mut classifier = MaxentClassifier::new(Arc::clone(&encoding), weights, true)?;
    let mut checker = CutoffChecker::new(config);

    loop {
        let deltas = calculate_iis_deltas(
            train_toks,
            &classifier,
            &unattested,
            &empirical_ffreq,
            &nf_index,
            &nf_values,
            encoding.as_ref(),
            config,
        )?;
        let mut next_weights = classifier.weights.clone();
        for fid in 0..n_feat {
            if unattested[fid] {
                continue;
            }
            let updated = next_weights[fid] + deltas[fid];
            if !updated.is_finite() {
                return Err(NltkError::domain(
                    "classify",
                    "IIS weight update produced non-finite value",
                ));
            }
            next_weights[fid] = updated;
        }
        classifier.set_weights(next_weights)?;
        if checker.should_stop(&classifier, train_toks)? {
            break;
        }
    }

    Ok(classifier)
}

#[allow(clippy::too_many_arguments)]
fn calculate_iis_deltas<L: Ord + Clone + Send + Sync + 'static>(
    train_toks: &[(FeatureSet, L)],
    classifier: &MaxentClassifier<L>,
    unattested: &[bool],
    empirical_ffreq: &[f64],
    nf_index: &BTreeMap<FiniteF64, usize>,
    nf_values: &[f64],
    encoding: &dyn MaxentFeatureEncoding<L>,
    config: &MaxentTrainConfig,
) -> Result<Vec<f64>> {
    let n_nf = nf_values.len();
    let n_feat = encoding.length();
    let n_toks = train_toks.len() as f64;

    // Matrix A[r * n_feat + fid] = (1/N) * sum_{tok, label: nf == nf_values[r]} P(label|tok) * val
    let mut a_mat = vec![0.0_f64; n_nf * n_feat];
    for (fs, _) in train_toks {
        let dist = classifier.prob_classify(fs)?;
        for label in encoding.labels() {
            let fvec = encoding.encode(fs, label);
            let nf: f64 = fvec.iter().map(|(_, v)| *v).sum();
            let key = FiniteF64::new(nf)?;
            let Some(&row) = nf_index.get(&key) else {
                return Err(NltkError::domain(
                    "classify",
                    "IIS encountered unindexed feature sum nf",
                ));
            };
            let p = dist.prob(label);
            let row_offset = row * n_feat;
            for (fid, val) in fvec {
                a_mat[row_offset + fid] += p * val;
            }
        }
    }
    for entry in &mut a_mat {
        *entry /= n_toks;
    }

    let mut deltas = vec![1.0_f64; n_feat];
    for (fid, &is_unattested) in unattested.iter().enumerate() {
        if is_unattested {
            deltas[fid] = 0.0;
        }
    }

    for _ in 0..config.max_newton_iter {
        let mut abs_err_sum = 0.0_f64;
        let mut abs_delta_sum = 0.0_f64;

        for fid in 0..n_feat {
            if unattested[fid] {
                continue;
            }
            let delta = deltas[fid];
            let mut sum1 = 0.0_f64;
            let mut sum2 = 0.0_f64;
            for (r, &nf_r) in nf_values.iter().enumerate() {
                let a_val = a_mat[r * n_feat + fid];
                if a_val == 0.0 {
                    continue;
                }
                let exp_term = 2.0_f64.powf(nf_r * delta);
                let prod = a_val * exp_term;
                sum1 += prod;
                sum2 += nf_r * prod;
            }
            if !sum1.is_finite() || !sum2.is_finite() {
                return Err(NltkError::domain(
                    "classify",
                    "IIS Newton update diverged to non-finite value",
                ));
            }
            let diff = empirical_ffreq[fid] - sum1;
            abs_err_sum += diff.abs();
            if sum2 != 0.0 {
                deltas[fid] -= diff / (-sum2);
            }
            abs_delta_sum += deltas[fid].abs();
        }

        if abs_delta_sum == 0.0 || (abs_err_sum / abs_delta_sum) < config.newton_converge {
            break;
        }
    }

    Ok(deltas)
}

// ============================================================================
// Non-pickle Maxent tabdata codec (DQ-26 recovery, DQ-95)
// ============================================================================

/// Reject tab and all 10 Unicode line-break code points recognized by Python `str.splitlines()` (CWE-93).
fn holds_tab_file_separator(value: &str) -> bool {
    value.chars().any(|ch| {
        matches!(
            ch,
            '\t' | '\n'
                | '\r'
                | '\u{000B}'
                | '\u{000C}'
                | '\u{001C}'
                | '\u{001D}'
                | '\u{001E}'
                | '\u{0085}'
                | '\u{2028}'
                | '\u{2029}'
        )
    })
}

fn validate_tab_field(value: &str, component: &str) -> Result<()> {
    if holds_tab_file_separator(value) {
        return Err(NltkError::serialization(
            "maxent",
            format!(
                "{component} contains a tab or line break separator that Maxent tab files cannot carry"
            ),
        ));
    }
    Ok(())
}

// DD:DQ-26 — Recover MaxentEncoder/MaxentDecoder 4-file tabdata representation in layer-4 nltk-nlp.
// DD:DQ-95 — Represent the four UTF-8 files comprising a non-pickle Maxent model artifact.
/// In-memory representation of the four UTF-8 files constituting a Maxent `tab` model directory.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MaxentTabFiles {
    /// Contents of `weights.txt` (one finite `f64` weight per LF-delimited line).
    pub weights_txt: String,
    /// Contents of `mapping.tab` (4-column TSV `fname\tfval\tlabel\tfid`).
    pub mapping_tab: String,
    /// Contents of `labels.txt` (one label per LF-delimited line).
    pub labels_txt: String,
    /// Contents of `alwayson.tab` (2-column TSV `label\tfid`; may be empty).
    pub alwayson_tab: String,
}

impl MaxentTabFiles {
    /// Decode four raw byte slices as strict UTF-8 into [`MaxentTabFiles`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Serialization`] when malformed encoded or textual formats occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_utf8_bytes(
        weights: &[u8],
        mapping: &[u8],
        labels: &[u8],
        alwayson: &[u8],
    ) -> Result<Self> {
        Ok(Self {
            weights_txt: decode_strict_utf8(weights, FILE_WEIGHTS)?,
            mapping_tab: decode_strict_utf8(mapping, FILE_MAPPING)?,
            labels_txt: decode_strict_utf8(labels, FILE_LABELS)?,
            alwayson_tab: decode_strict_utf8(alwayson, FILE_ALWAYSON)?,
        })
    }
}

fn decode_strict_utf8(bytes: &[u8], file_name: &str) -> Result<String> {
    std::str::from_utf8(bytes)
        .map(ToOwned::to_owned)
        .map_err(|err| {
            NltkError::serialization(
                "utf-8",
                format!("maxent parameter file `{file_name}` is not valid UTF-8: {err}"),
            )
        })
}

// DD:DQ-18 — Consume layer-0 nltk_infra::tabdata primitives for non-pickle Maxent encoding.
// DD:DQ-26 — Recover MaxentEncoder in crates/nltk-nlp/src/classify/maxent.rs.
// DD:DQ-95 — Enforce CWE-93 separator rejection and LF-only UTF-8 encoding.
/// Non-pickle table encoder for [`MaxentClassifier`] parameter artifacts.
#[derive(Debug, Clone, Copy, Default)]
pub struct MaxentEncoder;

impl MaxentEncoder {
    /// Encode a `(fname, fval, label) -> fid` mapping into `mapping.tab` format.
    ///
    /// Matches upstream `nltk.tabdata.MaxentEncoder.tupdict2tab`: `wordlen` writes a bare integer,
    /// `None` writes `repr-None`, `bool` writes `repr-True`/`repr-False`, `int` writes
    /// `repr-<int>`, and strings are written verbatim after rejecting tabs and line breaks.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Serialization`] when malformed encoded or textual formats occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn encode_mapping(
        mapping: &BTreeMap<(String, FeatureValue, String), usize>,
    ) -> Result<String> {
        let mut rows: Vec<[String; 4]> = Vec::with_capacity(mapping.len());
        for ((fname, fval, label), &fid) in mapping {
            validate_tab_field(fname, "feature name")?;
            validate_tab_field(label, "mapping label")?;
            let encoded_val = encode_feature_value(fname, fval)?;
            rows.push([fname.clone(), encoded_val, label.clone(), fid.to_string()]);
        }
        encode_table(&rows)
    }

    /// Encode `weights` and a [`BinaryMaxentFeatureEncoding<String>`] into [`MaxentTabFiles`].
    ///
    /// Rejects non-finite weights, `Float` mapping values, and any tab or Unicode line break
    /// (CWE-93) before producing LF-delimited UTF-8 strings.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Serialization`] when invalid or
    /// out-of-range arguments or malformed encoded or textual formats occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn encode_tab_files(
        weights: &[f64],
        encoding: &BinaryMaxentFeatureEncoding<String>,
    ) -> Result<MaxentTabFiles> {
        if weights.len() != encoding.length() {
            return Err(NltkError::invalid_argument(
                "weights",
                format!(
                    "weight vector length ({}) does not match encoding length ({})",
                    weights.len(),
                    encoding.length()
                ),
            ));
        }
        if !encoding.unseen().is_empty() {
            return Err(NltkError::serialization(
                "maxent",
                "Maxent tab format does not encode unseen-value feature tables",
            ));
        }

        let mut weight_lines = Vec::with_capacity(weights.len());
        for &w in weights {
            if !w.is_finite() {
                return Err(NltkError::serialization(
                    "maxent",
                    "MaxentEncoder requires all saved weights to be finite",
                ));
            }
            weight_lines.push(w.to_string());
        }

        for label in encoding.labels() {
            validate_tab_field(label, "label")?;
        }
        let mut alwayson_rows: Vec<[String; 2]> = Vec::with_capacity(encoding.alwayson().len());
        for (label, &fid) in encoding.alwayson() {
            validate_tab_field(label, "always-on label")?;
            alwayson_rows.push([label.clone(), fid.to_string()]);
        }

        let weights_txt = encode_lines(&weight_lines)?;
        let mapping_tab = Self::encode_mapping(encoding.mapping())?;
        let labels_txt = encode_lines(encoding.labels())?;
        let alwayson_tab = encode_table(&alwayson_rows)?;

        Ok(MaxentTabFiles {
            weights_txt,
            mapping_tab,
            labels_txt,
            alwayson_tab,
        })
    }
}

fn encode_feature_value(fname: &str, fval: &FeatureValue) -> Result<String> {
    if fname == "wordlen" {
        return match fval {
            FeatureValue::Int(n) => Ok(n.to_string()),
            other => Err(NltkError::serialization(
                "maxent",
                format!("`wordlen` feature value must be an integer, got `{other}`"),
            )),
        };
    }
    match fval {
        FeatureValue::None => Ok("repr-None".to_string()),
        FeatureValue::Bool(true) => Ok("repr-True".to_string()),
        FeatureValue::Bool(false) => Ok("repr-False".to_string()),
        FeatureValue::Int(n) => Ok(format!("repr-{n}")),
        FeatureValue::String(s) => {
            validate_tab_field(s, "feature value")?;
            Ok(s.clone())
        }
        FeatureValue::Float(_) => Err(NltkError::serialization(
            "maxent",
            "Maxent tab format does not support floating-point feature values in mapping.tab",
        )),
    }
}

// DD:DQ-18 — Consume layer-0 nltk_infra::tabdata primitives for non-pickle Maxent decoding.
// DD:DQ-19 — Implement ResourceDecoder for MaxentDecoder mapping tables.
// DD:DQ-26 — Recover MaxentDecoder in crates/nltk-nlp/src/classify/maxent.rs.
// DD:DQ-95 — Validate finite weights, exact column counts, contiguous fids, and NlpLimits.
/// Non-pickle table decoder for [`MaxentClassifier`] parameter artifacts.
#[derive(Debug, Clone, Copy, Default)]
pub struct MaxentDecoder {
    limits: NlpLimits,
}

impl MaxentDecoder {
    /// Create a [`MaxentDecoder`] enforcing [`NlpLimits::default()`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a [`MaxentDecoder`] enforcing custom `limits`.
    pub fn with_limits(limits: NlpLimits) -> Self {
        Self { limits }
    }

    /// Decode a `mapping.tab` string into `(fname, fval, label) -> fid`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Serialization`] when invalid or
    /// out-of-range arguments or malformed encoded or textual formats occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn decode_mapping(
        input: &str,
        max_features: usize,
    ) -> Result<BTreeMap<(String, FeatureValue, String), usize>> {
        let rows = decode_table(input)?;
        if rows.len() > max_features {
            return Err(NltkError::serialization(
                "maxent",
                format!(
                    "mapping.tab row count ({}) exceeds max_features ({max_features})",
                    rows.len()
                ),
            ));
        }
        let mut mapping = BTreeMap::new();
        for (idx, row) in rows.into_iter().enumerate() {
            if row.len() != 4 {
                return Err(NltkError::serialization(
                    "maxent",
                    format!(
                        "mapping.tab line {} must have 4 tab-separated columns, found {}",
                        idx + 1,
                        row.len()
                    ),
                ));
            }
            let mut iter = row.into_iter();
            let (Some(fname), Some(raw_val), Some(label), Some(raw_fid)) =
                (iter.next(), iter.next(), iter.next(), iter.next())
            else {
                return Err(NltkError::serialization(
                    "maxent",
                    format!("mapping.tab line {} missing required columns", idx + 1),
                ));
            };
            let fval = decode_feature_value(&fname, &raw_val, idx + 1)?;
            let fid = raw_fid.parse::<usize>().map_err(|err| {
                NltkError::serialization(
                    "maxent",
                    format!(
                        "mapping.tab line {} invalid feature id `{raw_fid}`: {err}",
                        idx + 1
                    ),
                )
            })?;
            if mapping.insert((fname, fval, label), fid).is_some() {
                return Err(NltkError::serialization(
                    "maxent",
                    format!(
                        "mapping.tab line {} contains a duplicate feature key",
                        idx + 1
                    ),
                ));
            }
        }
        Ok(mapping)
    }

    /// Decode a [`MaxentTabFiles`] bundle into a ready-to-use [`MaxentClassifier<String>`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Serialization`] when invalid or
    /// out-of-range arguments or malformed encoded or textual formats occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn decode_tab_files(
        files: &MaxentTabFiles,
        limits: &NlpLimits,
    ) -> Result<MaxentClassifier<String>> {
        limits.validate()?;

        let weight_lines = decode_lines(&files.weights_txt)?;
        if weight_lines.len() > limits.max_features {
            return Err(NltkError::serialization(
                "maxent",
                format!(
                    "weights.txt count ({}) exceeds max_features ({})",
                    weight_lines.len(),
                    limits.max_features
                ),
            ));
        }
        let mut weights = Vec::with_capacity(weight_lines.len());
        for (idx, line) in weight_lines.iter().enumerate() {
            let trimmed = line.trim();
            let val = trimmed.parse::<f64>().map_err(|err| {
                NltkError::serialization(
                    "maxent",
                    format!(
                        "weights.txt line {} invalid float `{trimmed}`: {err}",
                        idx + 1
                    ),
                )
            })?;
            if !val.is_finite() {
                return Err(NltkError::serialization(
                    "maxent",
                    format!("weights.txt line {} weight must be finite", idx + 1),
                ));
            }
            weights.push(val);
        }

        let labels = decode_lines(&files.labels_txt)?;
        if labels.len() > limits.max_labels {
            return Err(NltkError::serialization(
                "maxent",
                format!(
                    "labels.txt count ({}) exceeds max_labels ({})",
                    labels.len(),
                    limits.max_labels
                ),
            ));
        }

        let mapping = Self::decode_mapping(&files.mapping_tab, limits.max_features)?;

        let alwayson_rows = decode_table(&files.alwayson_tab)?;
        let mut alwayson = BTreeMap::new();
        for (idx, row) in alwayson_rows.into_iter().enumerate() {
            if row.len() != 2 {
                return Err(NltkError::serialization(
                    "maxent",
                    format!(
                        "alwayson.tab line {} must have 2 tab-separated columns, found {}",
                        idx + 1,
                        row.len()
                    ),
                ));
            }
            let mut iter = row.into_iter();
            let (Some(label), Some(raw_fid)) = (iter.next(), iter.next()) else {
                return Err(NltkError::serialization(
                    "maxent",
                    format!("alwayson.tab line {} missing required columns", idx + 1),
                ));
            };
            let fid = raw_fid.parse::<usize>().map_err(|err| {
                NltkError::serialization(
                    "maxent",
                    format!(
                        "alwayson.tab line {} invalid feature id `{raw_fid}`: {err}",
                        idx + 1
                    ),
                )
            })?;
            if alwayson.insert(label, fid).is_some() {
                return Err(NltkError::serialization(
                    "maxent",
                    format!("alwayson.tab line {} contains a duplicate label", idx + 1),
                ));
            }
        }

        let total_features = mapping.len() + alwayson.len();
        if total_features > limits.max_features {
            return Err(NltkError::serialization(
                "maxent",
                format!(
                    "total decoded features ({total_features}) exceeds max_features ({})",
                    limits.max_features
                ),
            ));
        }
        if weights.len() != total_features {
            return Err(NltkError::serialization(
                "maxent",
                format!(
                    "weights count ({}) does not match mapping ({}) + alwayson ({}) features",
                    weights.len(),
                    mapping.len(),
                    alwayson.len()
                ),
            ));
        }

        let encoding = BinaryMaxentFeatureEncoding::from_explicit_parts(
            labels,
            mapping,
            alwayson,
            BTreeMap::new(),
        )?;
        MaxentClassifier::new(Arc::new(encoding), weights, true)
    }
}

impl ResourceDecoder for MaxentDecoder {
    type Output = BTreeMap<(String, FeatureValue, String), usize>;

    fn decode(&self, bytes: &[u8], resource_name: &str) -> Result<Self::Output> {
        let text = decode_strict_utf8(bytes, resource_name)?;
        Self::decode_mapping(&text, self.limits.max_features)
    }
}

fn decode_feature_value(fname: &str, raw: &str, line_num: usize) -> Result<FeatureValue> {
    if fname == "wordlen" {
        let n = raw.parse::<i64>().map_err(|err| {
            NltkError::serialization(
                "maxent",
                format!("mapping.tab line {line_num} invalid `wordlen` integer `{raw}`: {err}"),
            )
        })?;
        return Ok(FeatureValue::Int(n));
    }
    if raw == "repr-None" {
        return Ok(FeatureValue::None);
    }
    if raw == "repr-True" {
        return Ok(FeatureValue::Bool(true));
    }
    if raw == "repr-False" {
        return Ok(FeatureValue::Bool(false));
    }
    if let Some(tail) = raw.strip_prefix("repr-") {
        let digits = tail.strip_prefix('-').unwrap_or(tail);
        if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
            let n = tail.parse::<i64>().map_err(|err| {
                NltkError::serialization(
                    "maxent",
                    format!("mapping.tab line {line_num} integer overflow in `{raw}`: {err}"),
                )
            })?;
            return Ok(FeatureValue::Int(n));
        }
    }
    Ok(FeatureValue::String(raw.to_owned()))
}

fn read_tab_member(
    dir_ptr: &PathPointer,
    file_name: &str,
    archive_limits: &ArchiveLimits,
) -> Result<Vec<u8>> {
    match dir_ptr {
        PathPointer::FileSystem(fs_ptr) => {
            let root = SafeRoot::new(fs_ptr.path())?;
            let safe_file = root.resolve(file_name)?;
            let meta = fs::symlink_metadata(safe_file.as_path()).map_err(|err| {
                NltkError::io(
                    format!("inspecting maxent parameter file `{file_name}`"),
                    err,
                )
            })?;
            if meta.file_type().is_symlink() {
                return Err(NltkError::security_violation(
                    SecurityErrorKind::SymlinkEscape,
                    format!("refusing symbolic link maxent parameter file `{file_name}`"),
                ));
            }
            if !meta.is_file() {
                return Err(NltkError::invalid_argument(
                    "file_name",
                    format!("maxent parameter entry `{file_name}` is not a regular file"),
                ));
            }
            fs::read(safe_file.as_path()).map_err(|err| {
                NltkError::io(format!("reading maxent parameter file `{file_name}`"), err)
            })
        }
        PathPointer::Zip(zip_ptr) => {
            let child = zip_ptr.join(file_name)?;
            child.read_bytes(archive_limits)
        }
        _ => Err(NltkError::domain(
            "classify",
            "unsupported PathPointer variant for Maxent parameter file",
        )),
    }
}

// DD:DQ-95 — Load 4-file Maxent parameters safely through DataFinder (filesystem or ZIP archive).
/// Load a [`MaxentClassifier<String>`] from a 4-file Maxent `tab` directory resolved via `finder`.
///
/// Works transparently for both extracted filesystem directories and ZIP archives (such as
/// `taggers/maxent_treebank_pos_tagger_tab/english/` or
/// `chunkers/maxent_ne_chunker_tab/english_ace_binary/`).
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], [`NltkError::Io`],
/// [`NltkError::Serialization`], or [`NltkError::Domain`] if input validation, security/resource
/// limits, or processing constraints fail.
pub fn load_maxent_params(
    finder: &DataFinder,
    resource_dir: &str,
) -> Result<MaxentClassifier<String>> {
    load_maxent_params_with_limits(finder, resource_dir, &NlpLimits::default())
}

/// Load a [`MaxentClassifier<String>`] from a 4-file Maxent `tab` directory while enforcing `limits`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], [`NltkError::Io`],
/// [`NltkError::Serialization`], or [`NltkError::Domain`] if input validation, security/resource
/// limits, or processing constraints fail.
pub fn load_maxent_params_with_limits(
    finder: &DataFinder,
    resource_dir: &str,
    limits: &NlpLimits,
) -> Result<MaxentClassifier<String>> {
    limits.validate()?;
    let trimmed = resource_dir.trim_end_matches('/');
    let dir_ptr = match finder.find(resource_dir) {
        Ok(ptr) => ptr,
        Err(_) => finder.find(&format!("{trimmed}/"))?,
    };
    let archive_limits = finder.archive_limits();
    let weights = read_tab_member(&dir_ptr, FILE_WEIGHTS, archive_limits)?;
    let mapping = read_tab_member(&dir_ptr, FILE_MAPPING, archive_limits)?;
    let labels = read_tab_member(&dir_ptr, FILE_LABELS, archive_limits)?;
    let alwayson = read_tab_member(&dir_ptr, FILE_ALWAYSON, archive_limits)?;
    let tab_files = MaxentTabFiles::from_utf8_bytes(&weights, &mapping, &labels, &alwayson)?;
    MaxentDecoder::decode_tab_files(&tab_files, limits)
}

// DD:DQ-95 — Save 4-file Maxent parameters strictly inside SafeRoot with CWE-93 pre-validation.
/// Save `weights` and `encoding` as LF-only UTF-8 Maxent `tab` files under `root`/`rel_dir`.
///
/// Validates all weights, feature names, values, and labels (CWE-93) before creating any
/// directory or writing any file, and refuses path traversal or symlink escapes via [`SafeRoot`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], [`NltkError::Io`],
/// or [`NltkError::Serialization`] if input validation, security/resource limits, or processing
/// constraints fail.
pub fn save_maxent_params(
    root: &SafeRoot,
    rel_dir: impl AsRef<Path>,
    weights: &[f64],
    encoding: &BinaryMaxentFeatureEncoding<String>,
) -> Result<SafePath> {
    // Encode and validate everything in memory before touching the filesystem.
    let tab_files = MaxentEncoder::encode_tab_files(weights, encoding)?;

    let safe_dir = root.resolve(rel_dir.as_ref())?;
    if let Ok(meta) = fs::symlink_metadata(safe_dir.as_path()) {
        if meta.file_type().is_symlink() {
            return Err(NltkError::security_violation(
                SecurityErrorKind::SymlinkEscape,
                "refusing to write Maxent parameters through a symbolic link directory",
            ));
        }
        if !meta.is_dir() {
            return Err(NltkError::invalid_argument(
                "rel_dir",
                "Maxent parameter destination exists and is not a directory",
            ));
        }
    } else {
        fs::create_dir_all(safe_dir.as_path()).map_err(|err| {
            NltkError::io(
                format!(
                    "creating Maxent parameter directory `{}`",
                    safe_dir.as_path().display()
                ),
                err,
            )
        })?;
    }

    let dir_root = SafeRoot::new(safe_dir.as_path())?;
    let outputs = [
        (FILE_WEIGHTS, &tab_files.weights_txt),
        (FILE_MAPPING, &tab_files.mapping_tab),
        (FILE_LABELS, &tab_files.labels_txt),
        (FILE_ALWAYSON, &tab_files.alwayson_tab),
    ];

    for (name, content) in outputs {
        let target = dir_root.resolve(name)?;
        if let Ok(meta) = fs::symlink_metadata(target.as_path())
            && meta.file_type().is_symlink()
        {
            return Err(NltkError::security_violation(
                SecurityErrorKind::SymlinkEscape,
                format!("refusing to overwrite symbolic link `{name}`"),
            ));
        }
        fs::write(target.as_path(), content.as_bytes())
            .map_err(|err| NltkError::io(format!("writing Maxent parameter file `{name}`"), err))?;
    }

    Ok(safe_dir)
}
