//! Deterministic Decision Tree classifier (`DecisionTreeClassifier`) with bounded tree depth.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use nltk_resf_core::probability::{DictionaryProbDist, FreqDist, MLEProbDist, entropy};
use nltk_resf_infra::{NltkError, Result};

use crate::limits::NlpLimits;

use super::api::{ClassifierI, FeatureSet, FeatureValue};

// DD:DQ-95 — Match upstream DecisionTreeClassifier default training hyperparameters.
/// Default entropy stopping threshold (`0.05` bits) for [`DecisionTreeConfig`].
pub const DEFAULT_DECISION_TREE_ENTROPY_CUTOFF: f64 = 0.05;

/// Default maximum decision tree depth (`100`) for [`DecisionTreeConfig`].
pub const DEFAULT_DECISION_TREE_DEPTH_CUTOFF: usize = 100;

/// Default minimum support count (`10`) required to refine a node in [`DecisionTreeConfig`].
pub const DEFAULT_DECISION_TREE_SUPPORT_CUTOFF: usize = 10;

// DD:DQ-16 — Provide Default + builder configuration struct for DecisionTreeClassifier training.
// DD:DQ-95 — Configure DecisionTreeClassifier cutoffs, binary splits, and depth limits.
/// Training configuration for [`DecisionTreeClassifier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecisionTreeConfig {
    /// Minimum label entropy (in bits) required to further split a decision node.
    pub entropy_cutoff: f64,
    /// Maximum depth allowed for the learned decision tree.
    pub depth_cutoff: usize,
    /// Minimum number of training examples required at a node before refining it.
    pub support_cutoff: usize,
    /// When `true`, split on binary `(feature == value)` vs `default` branches instead of n-way splits.
    pub binary: bool,
    /// Global NLP resource bounds enforced during training.
    pub limits: NlpLimits,
}

impl Default for DecisionTreeConfig {
    fn default() -> Self {
        Self {
            entropy_cutoff: DEFAULT_DECISION_TREE_ENTROPY_CUTOFF,
            depth_cutoff: DEFAULT_DECISION_TREE_DEPTH_CUTOFF,
            support_cutoff: DEFAULT_DECISION_TREE_SUPPORT_CUTOFF,
            binary: false,
            limits: NlpLimits::default(),
        }
    }
}

impl DecisionTreeConfig {
    /// Create a default [`DecisionTreeConfig`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the entropy cutoff in bits (must be finite and non-negative).
    pub fn with_entropy_cutoff(mut self, entropy_cutoff: f64) -> Self {
        self.entropy_cutoff = entropy_cutoff;
        self
    }

    /// Set the depth cutoff (must not exceed `self.limits.max_tree_depth`).
    pub fn with_depth_cutoff(mut self, depth_cutoff: usize) -> Self {
        self.depth_cutoff = depth_cutoff;
        self
    }

    /// Set the support cutoff.
    pub fn with_support_cutoff(mut self, support_cutoff: usize) -> Self {
        self.support_cutoff = support_cutoff;
        self
    }

    /// Enable or disable binary feature-value splitting.
    pub fn with_binary(mut self, binary: bool) -> Self {
        self.binary = binary;
        self
    }

    /// Override [`NlpLimits`] enforced during training.
    pub fn with_limits(mut self, limits: NlpLimits) -> Self {
        self.limits = limits;
        self
    }

    fn validate(&self) -> Result<()> {
        self.limits.validate()?;
        if !self.entropy_cutoff.is_finite() || self.entropy_cutoff < 0.0 {
            return Err(NltkError::invalid_argument(
                "entropy_cutoff",
                "entropy_cutoff must be finite and non-negative",
            ));
        }
        if self.depth_cutoff > self.limits.max_tree_depth {
            return Err(NltkError::invalid_argument(
                "depth_cutoff",
                format!(
                    "depth_cutoff ({}) exceeds max_tree_depth ({})",
                    self.depth_cutoff, self.limits.max_tree_depth
                ),
            ));
        }
        Ok(())
    }
}

// DD:F-1 — Preserve DecisionTreeClassifier public API (train, error, refine, pretty_format, pseudocode).
// DD:DQ-95 — Implement deterministic DecisionTreeClassifier with explicit depth bounds.
/// Decision tree classifier mapping feature tests at internal nodes to category labels at leaves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecisionTreeClassifier<L: Ord + Clone> {
    label: L,
    feature_name: Option<String>,
    decisions: BTreeMap<FeatureValue, DecisionTreeClassifier<L>>,
    default: Option<Box<DecisionTreeClassifier<L>>>,
}

impl<L: Ord + Clone + Send + Sync> DecisionTreeClassifier<L> {
    /// Construct a decision tree node or leaf directly.
    pub fn new(
        label: L,
        feature_name: Option<String>,
        decisions: BTreeMap<FeatureValue, DecisionTreeClassifier<L>>,
        default: Option<DecisionTreeClassifier<L>>,
    ) -> Self {
        Self {
            label,
            feature_name,
            decisions,
            default: default.map(Box::new),
        }
    }

    /// Return the default majority label assigned at this node.
    pub fn label(&self) -> &L {
        &self.label
    }

    /// Return the feature name tested at this node, or `None` if this node is a leaf.
    pub fn feature_name(&self) -> Option<&str> {
        self.feature_name.as_deref()
    }

    /// Borrow the child decision branches keyed by [`FeatureValue`].
    pub fn decisions(&self) -> &BTreeMap<FeatureValue, DecisionTreeClassifier<L>> {
        &self.decisions
    }

    /// Borrow the fallback child subtree used for binary splits or unmatched feature values.
    pub fn default_branch(&self) -> Option<&DecisionTreeClassifier<L>> {
        self.default.as_deref()
    }

    /// Train a decision tree classifier with [`DecisionTreeConfig::default()`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn train(labeled_featuresets: &[(FeatureSet, L)]) -> Result<Self> {
        Self::train_with_config(labeled_featuresets, &DecisionTreeConfig::default())
    }

    /// Train a decision tree classifier according to `config`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn train_with_config(
        labeled_featuresets: &[(FeatureSet, L)],
        config: &DecisionTreeConfig,
    ) -> Result<Self> {
        config.validate()?;
        if labeled_featuresets.is_empty() {
            return Err(NltkError::invalid_argument(
                "labeled_featuresets",
                "DecisionTreeClassifier::train requires at least one training example",
            ));
        }

        let mut feature_names: BTreeSet<String> = BTreeSet::new();
        let mut labels_seen: BTreeSet<L> = BTreeSet::new();
        for (fs, label) in labeled_featuresets {
            if labels_seen.insert(label.clone()) && labels_seen.len() > config.limits.max_labels {
                return Err(NltkError::invalid_argument(
                    "labeled_featuresets",
                    format!(
                        "number of labels exceeds max_labels ({})",
                        config.limits.max_labels
                    ),
                ));
            }
            for fname in fs.keys() {
                if feature_names.insert(fname.clone())
                    && feature_names.len() > config.limits.max_features
                {
                    return Err(NltkError::invalid_argument(
                        "labeled_featuresets",
                        format!(
                            "number of distinct feature names exceeds max_features ({})",
                            config.limits.max_features
                        ),
                    ));
                }
            }
        }

        let feature_values: Option<BTreeMap<String, BTreeSet<FeatureValue>>> = if config.binary {
            let mut map: BTreeMap<String, BTreeSet<FeatureValue>> = BTreeMap::new();
            for (fs, _) in labeled_featuresets {
                for (fname, fval) in fs {
                    map.entry(fname.clone()).or_default().insert(fval.clone());
                }
            }
            Some(map)
        } else {
            None
        };

        Self::train_recursive(
            labeled_featuresets,
            &feature_names,
            feature_values.as_ref(),
            config.entropy_cutoff,
            config.depth_cutoff,
            config.support_cutoff,
            config.binary,
        )
    }

    fn train_recursive(
        labeled_featuresets: &[(FeatureSet, L)],
        feature_names: &BTreeSet<String>,
        feature_values: Option<&BTreeMap<String, BTreeSet<FeatureValue>>>,
        entropy_cutoff: f64,
        depth_cutoff: usize,
        support_cutoff: usize,
        binary: bool,
    ) -> Result<Self> {
        let mut tree = if !binary {
            Self::best_stump(feature_names, labeled_featuresets)?
        } else {
            let values_map = match feature_values {
                Some(m) => m,
                None => {
                    return Err(NltkError::domain(
                        "classify",
                        "binary decision tree training requires feature value map",
                    ));
                }
            };
            Self::best_binary_stump(feature_names, labeled_featuresets, values_map)?
        };

        let next_depth = depth_cutoff.saturating_sub(1);
        tree.refine_internal(
            labeled_featuresets,
            feature_names,
            feature_values,
            entropy_cutoff,
            next_depth,
            support_cutoff,
            binary,
        )?;
        Ok(tree)
    }

    /// Construct a single-leaf classifier predicting the most frequent label in `labeled_featuresets`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn leaf(labeled_featuresets: &[(FeatureSet, L)]) -> Result<Self> {
        let mut fdist: FreqDist<L> = FreqDist::new();
        for (_, label) in labeled_featuresets {
            fdist.increment(label.clone())?;
        }
        let Some(best_label) = fdist.max() else {
            return Err(NltkError::invalid_argument(
                "labeled_featuresets",
                "cannot create a decision tree leaf from empty training data",
            ));
        };
        Ok(Self::new(best_label.clone(), None, BTreeMap::new(), None))
    }

    /// Construct an n-way decision stump splitting on `feature_name`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn stump(feature_name: &str, labeled_featuresets: &[(FeatureSet, L)]) -> Result<Self> {
        let leaf = Self::leaf(labeled_featuresets)?;
        let mut freqs: BTreeMap<FeatureValue, FreqDist<L>> = BTreeMap::new();
        for (fs, label) in labeled_featuresets {
            let fval = match fs.get(feature_name) {
                Some(v) => v.clone(),
                None => FeatureValue::None,
            };
            freqs.entry(fval).or_default().increment(label.clone())?;
        }
        let mut decisions = BTreeMap::new();
        for (val, fdist) in freqs {
            if let Some(best) = fdist.max() {
                decisions.insert(val, Self::new(best.clone(), None, BTreeMap::new(), None));
            }
        }
        Ok(Self::new(
            leaf.label,
            Some(feature_name.to_owned()),
            decisions,
            None,
        ))
    }

    /// Construct a binary decision stump testing whether `feature_name == feature_value`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn binary_stump(
        feature_name: &str,
        feature_value: &FeatureValue,
        labeled_featuresets: &[(FeatureSet, L)],
    ) -> Result<Self> {
        let leaf = Self::leaf(labeled_featuresets)?;
        let mut pos_fdist: FreqDist<L> = FreqDist::new();
        let mut neg_fdist: FreqDist<L> = FreqDist::new();
        for (fs, label) in labeled_featuresets {
            let observed = match fs.get(feature_name) {
                Some(v) => v,
                None => &FeatureValue::None,
            };
            if observed == feature_value {
                pos_fdist.increment(label.clone())?;
            } else {
                neg_fdist.increment(label.clone())?;
            }
        }

        let mut decisions = BTreeMap::new();
        if let Some(pos_label) = pos_fdist.max() {
            decisions.insert(
                feature_value.clone(),
                Self::new(pos_label.clone(), None, BTreeMap::new(), None),
            );
        }
        let default = match neg_fdist.max() {
            Some(neg_label) => Some(Self::new(neg_label.clone(), None, BTreeMap::new(), None)),
            None => Some(Self::new(leaf.label.clone(), None, BTreeMap::new(), None)),
        };

        Ok(Self::new(
            leaf.label,
            Some(feature_name.to_owned()),
            decisions,
            default,
        ))
    }

    fn best_stump(
        feature_names: &BTreeSet<String>,
        labeled_featuresets: &[(FeatureSet, L)],
    ) -> Result<Self> {
        let mut best = Self::leaf(labeled_featuresets)?;
        let mut best_error = best.error(labeled_featuresets)?;
        for fname in feature_names {
            let candidate = Self::stump(fname, labeled_featuresets)?;
            let err = candidate.error(labeled_featuresets)?;
            if err < best_error {
                best_error = err;
                best = candidate;
            }
        }
        Ok(best)
    }

    fn best_binary_stump(
        feature_names: &BTreeSet<String>,
        labeled_featuresets: &[(FeatureSet, L)],
        feature_values: &BTreeMap<String, BTreeSet<FeatureValue>>,
    ) -> Result<Self> {
        let mut best = Self::leaf(labeled_featuresets)?;
        let mut best_error = best.error(labeled_featuresets)?;
        for fname in feature_names {
            if let Some(vals) = feature_values.get(fname) {
                for fval in vals {
                    let candidate = Self::binary_stump(fname, fval, labeled_featuresets)?;
                    let err = candidate.error(labeled_featuresets)?;
                    if err < best_error {
                        best_error = err;
                        best = candidate;
                    }
                }
            }
        }
        Ok(best)
    }

    /// Recursively refine this decision tree using `labeled_featuresets` and `config`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn refine(
        &mut self,
        labeled_featuresets: &[(FeatureSet, L)],
        config: &DecisionTreeConfig,
    ) -> Result<()> {
        config.validate()?;
        let mut feature_names: BTreeSet<String> = BTreeSet::new();
        for (fs, _) in labeled_featuresets {
            for fname in fs.keys() {
                feature_names.insert(fname.clone());
            }
        }
        let feature_values: Option<BTreeMap<String, BTreeSet<FeatureValue>>> = if config.binary {
            let mut map: BTreeMap<String, BTreeSet<FeatureValue>> = BTreeMap::new();
            for (fs, _) in labeled_featuresets {
                for (fname, fval) in fs {
                    map.entry(fname.clone()).or_default().insert(fval.clone());
                }
            }
            Some(map)
        } else {
            None
        };
        self.refine_internal(
            labeled_featuresets,
            &feature_names,
            feature_values.as_ref(),
            config.entropy_cutoff,
            config.depth_cutoff,
            config.support_cutoff,
            config.binary,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn refine_internal(
        &mut self,
        labeled_featuresets: &[(FeatureSet, L)],
        feature_names: &BTreeSet<String>,
        feature_values: Option<&BTreeMap<String, BTreeSet<FeatureValue>>>,
        entropy_cutoff: f64,
        depth_cutoff: usize,
        support_cutoff: usize,
        binary: bool,
    ) -> Result<()> {
        if labeled_featuresets.len() <= support_cutoff || depth_cutoff == 0 {
            return Ok(());
        }
        let Some(fname) = self.feature_name.clone() else {
            return Ok(());
        };

        let keys: Vec<FeatureValue> = self.decisions.keys().cloned().collect();
        for fval in keys {
            let subset: Vec<(FeatureSet, L)> = labeled_featuresets
                .iter()
                .filter(|(fs, _)| {
                    let observed = match fs.get(&fname) {
                        Some(v) => v,
                        None => &FeatureValue::None,
                    };
                    observed == &fval
                })
                .cloned()
                .collect();
            if subset.is_empty() {
                continue;
            }
            let mut label_freqs: FreqDist<L> = FreqDist::new();
            for (_, label) in &subset {
                label_freqs.increment(label.clone())?;
            }
            let mle = MLEProbDist::new(label_freqs);
            if entropy(&mle)? > entropy_cutoff {
                let child = Self::train_recursive(
                    &subset,
                    feature_names,
                    feature_values,
                    entropy_cutoff,
                    depth_cutoff,
                    support_cutoff,
                    binary,
                )?;
                self.decisions.insert(fval, child);
            }
        }

        if self.default.is_some() {
            let default_subset: Vec<(FeatureSet, L)> = labeled_featuresets
                .iter()
                .filter(|(fs, _)| {
                    let observed = match fs.get(&fname) {
                        Some(v) => v,
                        None => &FeatureValue::None,
                    };
                    !self.decisions.contains_key(observed)
                })
                .cloned()
                .collect();
            if !default_subset.is_empty() {
                let mut label_freqs: FreqDist<L> = FreqDist::new();
                for (_, label) in &default_subset {
                    label_freqs.increment(label.clone())?;
                }
                let mle = MLEProbDist::new(label_freqs);
                if entropy(&mle)? > entropy_cutoff {
                    let child = Self::train_recursive(
                        &default_subset,
                        feature_names,
                        feature_values,
                        entropy_cutoff,
                        depth_cutoff,
                        support_cutoff,
                        binary,
                    )?;
                    self.default = Some(Box::new(child));
                }
            }
        }

        Ok(())
    }

    /// Compute the misclassification error rate on `labeled_featuresets`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn error(&self, labeled_featuresets: &[(FeatureSet, L)]) -> Result<f64> {
        if labeled_featuresets.is_empty() {
            return Err(NltkError::invalid_argument(
                "labeled_featuresets",
                "DecisionTreeClassifier::error requires at least one labeled example",
            ));
        }
        let mut errors = 0usize;
        for (fs, expected) in labeled_featuresets {
            let predicted = self.classify_inner(fs);
            if predicted != expected {
                errors += 1;
            }
        }
        Ok(errors as f64 / labeled_featuresets.len() as f64)
    }

    fn classify_inner<'a>(&'a self, featureset: &FeatureSet) -> &'a L {
        let mut node = self;
        loop {
            let Some(fname) = &node.feature_name else {
                return &node.label;
            };
            let fval = match featureset.get(fname) {
                Some(v) => v,
                None => &FeatureValue::None,
            };
            if let Some(child) = node.decisions.get(fval) {
                node = child;
            } else if let Some(default_child) = &node.default {
                node = default_child;
            } else {
                return &node.label;
            }
        }
    }

    fn collect_labels(&self, out: &mut BTreeSet<L>) {
        out.insert(self.label.clone());
        for child in self.decisions.values() {
            child.collect_labels(out);
        }
        if let Some(default_child) = &self.default {
            default_child.collect_labels(out);
        }
    }

    fn sorted_decision_items(&self) -> Vec<(&FeatureValue, &DecisionTreeClassifier<L>)> {
        let mut items: Vec<(&FeatureValue, &DecisionTreeClassifier<L>)> =
            self.decisions.iter().collect();
        items.sort_by(|(a, _), (b, _)| {
            a.is_none_or_bool()
                .cmp(&b.is_none_or_bool())
                .then_with(|| {
                    a.to_string()
                        .to_lowercase()
                        .cmp(&b.to_string().to_lowercase())
                })
                .then_with(|| a.cmp(b))
        });
        items
    }

    /// Format this decision tree as an indented multi-line dotted diagram matching upstream NLTK.
    pub fn pretty_format(&self, width: usize, prefix: &str, depth: usize) -> String
    where
        L: fmt::Display,
    {
        let Some(fname) = &self.feature_name else {
            let dots = width.saturating_sub(prefix.len() + 15);
            return format!("{prefix}{} {}\n", ".".repeat(dots), self.label);
        };
        let mut out = String::new();
        for (fval, child) in self.sorted_decision_items() {
            let hdr = format!("{prefix}{fname}={fval}? ");
            let dots = width.saturating_sub(15 + hdr.len());
            out.push_str(&format!("{hdr}{} {}\n", ".".repeat(dots), child.label));
            if child.feature_name.is_some() && depth > 1 {
                let next_prefix = format!("{prefix}  ");
                out.push_str(&child.pretty_format(width, &next_prefix, depth - 1));
            }
        }
        if let Some(default_child) = &self.default {
            let dots = width.saturating_sub(prefix.len() + 21);
            out.push_str(&format!(
                "{prefix}else: {} {}\n",
                ".".repeat(dots),
                default_child.label
            ));
            if default_child.feature_name.is_some() && depth > 1 {
                let next_prefix = format!("{prefix}  ");
                out.push_str(&default_child.pretty_format(width, &next_prefix, depth - 1));
            }
        }
        out
    }

    /// Format this decision tree as nested `if` / `return` pseudocode matching upstream NLTK.
    pub fn pseudocode(&self, prefix: &str, depth: usize) -> String
    where
        L: fmt::Display,
    {
        let Some(fname) = &self.feature_name else {
            return format!("{prefix}return '{}'\n", self.label);
        };
        let mut out = String::new();
        let items = self.sorted_decision_items();
        for (fval, child) in &items {
            out.push_str(&format!(
                "{prefix}if {fname} == {}: ",
                fval.format_python_repr()
            ));
            if child.feature_name.is_some() && depth > 1 {
                let next_prefix = format!("{prefix}  ");
                out.push('\n');
                out.push_str(&child.pseudocode(&next_prefix, depth - 1));
            } else {
                out.push_str(&format!("return '{}'\n", child.label));
            }
        }
        if let Some(default_child) = &self.default {
            if items.len() == 1 {
                out.push_str(&format!(
                    "{prefix}if {fname} != {}: ",
                    items[0].0.format_python_repr()
                ));
            } else {
                out.push_str(&format!("{prefix}else: "));
            }
            if default_child.feature_name.is_some() && depth > 1 {
                let next_prefix = format!("{prefix}  ");
                out.push('\n');
                out.push_str(&default_child.pseudocode(&next_prefix, depth - 1));
            } else {
                out.push_str(&format!("return '{}'\n", default_child.label));
            }
        }
        out
    }
}

impl<L: Ord + Clone + fmt::Display + Send + Sync> fmt::Display for DecisionTreeClassifier<L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.pretty_format(70, "", 4))
    }
}

impl<L: Ord + Clone + Send + Sync> ClassifierI<L> for DecisionTreeClassifier<L> {
    fn labels(&self) -> Vec<L> {
        let mut set = BTreeSet::new();
        self.collect_labels(&mut set);
        set.into_iter().collect()
    }

    fn classify(&self, featureset: &FeatureSet) -> Result<L> {
        Ok(self.classify_inner(featureset).clone())
    }

    fn prob_classify(&self, _featureset: &FeatureSet) -> Result<DictionaryProbDist<L>> {
        Err(NltkError::domain(
            "classify",
            "DecisionTreeClassifier does not support probabilistic classification",
        ))
    }
}
