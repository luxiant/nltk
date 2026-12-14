//! Pure safe Rust transition-based dependency parsing (`ArcStandard` and `ArcEager`) with
//! built-in deterministic multi-class Averaged Perceptron classifier and non-pickle
//! `tabdata`/`jsontags` persistence.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::fs;

use nltk_resf_core::dependency::{DependencyGraph, DependencyNode};
use nltk_resf_infra::data::DataFinder;
use nltk_resf_infra::jsontags::{
    DEFAULT_MAX_JSON_DEPTH, JsonTagRegistry, JsonValue, parse_json_str,
};
use nltk_resf_infra::pathsec::SafeRoot;
use nltk_resf_infra::tabdata::{decode_table, encode_table};
use nltk_resf_infra::{NltkError, Result, SecurityErrorKind};

use crate::limits::ParseLimits;
use crate::rng::SplitMix64;

/// Default number of training epochs for [`AveragedPerceptronTransitionScorer`].
pub const DEFAULT_TRANSITION_EPOCHS: usize = 10;

/// Default explicit RNG seed used for deterministic training shuffles.
pub const DEFAULT_TRANSITION_SEED: u64 = 0;

const META_FILE: &str = "meta.json";
const WEIGHTS_FILE: &str = "weights.tsv";
const BIAS_FEATURE: &str = "__BIAS__";

/// A single oracle training example `(extracted_features, gold_transition)`.
pub type OracleExample = (Vec<String>, TransitionOp);

fn parse_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("parse", msg)
}

fn check_non_pickle_path(rel_dir: &str) -> Result<()> {
    let lower = rel_dir.trim().to_ascii_lowercase();
    let effective = lower.strip_suffix(".gz").unwrap_or(&lower);
    if effective.ends_with(".pickle") || effective.ends_with(".pkl") {
        return Err(NltkError::security_violation(
            SecurityErrorKind::UnsafeDeserialization,
            format!("refusing unsafe pickle transition model path `{rel_dir}`"),
        ));
    }
    Ok(())
}

// DD:DQ-16 — Mark extensible TransitionMode enum #[non_exhaustive].
// DD:DQ-133 — Support ArcStandard and ArcEager transition systems.
/// Transition system algorithm implemented by [`TransitionParser`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum TransitionMode {
    /// Nivre's Arc-Standard bottom-up transition system (`LEFTARC`, `RIGHTARC`, `SHIFT`).
    ArcStandard,
    /// Nivre's Arc-Eager incremental transition system (`LEFTARC`, `RIGHTARC`, `REDUCE`, `SHIFT`).
    ArcEager,
}

impl TransitionMode {
    /// Return the canonical string name (`"arc-standard"` or `"arc-eager"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ArcStandard => "arc-standard",
            Self::ArcEager => "arc-eager",
        }
    }

    /// Parse `"arc-standard"` or `"arc-eager"` into a [`TransitionMode`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn parse_mode(name: &str) -> Result<Self> {
        match name {
            "arc-standard" => Ok(Self::ArcStandard),
            "arc-eager" => Ok(Self::ArcEager),
            other => Err(NltkError::invalid_argument(
                "mode",
                format!(
                    "unsupported transition mode `{other}`; expected `arc-standard` or `arc-eager`"
                ),
            )),
        }
    }
}

impl fmt::Display for TransitionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

// DD:DQ-16 — Mark extensible TransitionOp enum #[non_exhaustive].
// DD:DQ-133 — Represent transition actions with first-colon splitting preserving UD labels.
/// Elementary parser transition operation applied to a [`Configuration`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum TransitionOp {
    /// Attach `stack[top]` as dependent of `buffer[0]` with dependency relation label.
    LeftArc(String),
    /// Attach `buffer[0]` as dependent of `stack[top]` with dependency relation label.
    RightArc(String),
    /// Move `buffer[0]` onto `stack`.
    Shift,
    /// Pop `stack[top]` once it already has a head (`ArcEager` only).
    Reduce,
}

impl TransitionOp {
    /// Format as NLTK transition key (`"LEFTARC:<rel>"`, `"RIGHTARC:<rel>"`, `"SHIFT"`, `"REDUCE"`).
    pub fn to_label(&self) -> String {
        match self {
            Self::LeftArc(rel) => format!("LEFTARC:{rel}"),
            Self::RightArc(rel) => format!("RIGHTARC:{rel}"),
            Self::Shift => "SHIFT".to_string(),
            Self::Reduce => "REDUCE".to_string(),
        }
    }

    /// Parse an NLTK transition key, splitting only on the first `:` so compound relation labels
    /// such as `"nmod:poss"` remain intact.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn from_label(label: &str) -> Result<Self> {
        if label == "SHIFT" {
            return Ok(Self::Shift);
        }
        if label == "REDUCE" {
            return Ok(Self::Reduce);
        }
        if let Some((op, rel)) = label.split_once(':') {
            match op {
                "LEFTARC" => return Ok(Self::LeftArc(rel.to_string())),
                "RIGHTARC" => return Ok(Self::RightArc(rel.to_string())),
                _ => {}
            }
        }
        Err(parse_err(format!(
            "unrecognized transition label `{label}`"
        )))
    }
}

impl fmt::Display for TransitionOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_label())
    }
}

fn is_informative(val: Option<&str>, allow_underscore: bool) -> bool {
    let Some(s) = val else {
        return false;
    };
    if s.is_empty() {
        return false;
    }
    if !allow_underscore && s == "_" {
        return false;
    }
    true
}

// DD:DQ-133 — O(1) VecDeque buffer configuration with Kubler/McDonald/Nivre Table 3.2 features.
/// Partial parse state `(stack, buffer, arcs)` manipulated by [`TransitionOp`]s.
#[derive(Debug, Clone)]
pub struct Configuration {
    stack: Vec<usize>,
    buffer: VecDeque<usize>,
    arcs: Vec<(usize, String, usize)>,
    tokens: BTreeMap<usize, DependencyNode>,
    max_address: usize,
}

impl Configuration {
    /// Initialize a [`Configuration`] from `dep_graph` with `stack = [0]` and
    /// `buffer = [1, 2, ..., n]`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn new(dep_graph: &DependencyGraph) -> Result<Self> {
        let mut tokens = dep_graph.nodes().clone();
        tokens.entry(0).or_insert_with(DependencyNode::top);
        let mut non_root_addrs: Vec<usize> =
            tokens.keys().copied().filter(|&addr| addr > 0).collect();
        non_root_addrs.sort_unstable();
        let max_address = non_root_addrs.last().copied().unwrap_or(0);
        let buffer = VecDeque::from(non_root_addrs);
        Ok(Self {
            stack: vec![0],
            buffer,
            arcs: Vec::new(),
            tokens,
            max_address,
        })
    }

    /// Borrow the parser stack (`0` is the synthetic root).
    pub fn stack(&self) -> &[usize] {
        &self.stack
    }

    /// Borrow the remaining input buffer (`O(1)` front pop).
    pub fn buffer(&self) -> &VecDeque<usize> {
        &self.buffer
    }

    /// Borrow accumulated directed arcs `(head, relation, dependent)`.
    pub fn arcs(&self) -> &[(usize, String, usize)] {
        &self.arcs
    }

    /// Return the highest token address in this configuration.
    pub fn max_address(&self) -> usize {
        self.max_address
    }

    /// Return `true` when the buffer is exhausted (`buffer.is_empty()`).
    pub fn is_terminal(&self) -> bool {
        self.buffer.is_empty()
    }

    /// Extract the 14 standard Kubler/McDonald/Nivre Table 3.2 features matching upstream NLTK.
    pub fn extract_features(&self) -> Vec<String> {
        let mut result = Vec::new();

        if let Some(&stack_idx0) = self.stack.last() {
            if let Some(token) = self.tokens.get(&stack_idx0) {
                if is_informative(token.word.as_deref(), true)
                    && let Some(w) = token.word.as_deref()
                {
                    result.push(format!("STK_0_FORM_{w}"));
                }
                if is_informative(token.lemma.as_deref(), false)
                    && let Some(l) = token.lemma.as_deref()
                {
                    result.push(format!("STK_0_LEMMA_{l}"));
                }
                if is_informative(token.tag.as_deref(), false)
                    && let Some(t) = token.tag.as_deref()
                {
                    result.push(format!("STK_0_POS_{t}"));
                }
                if is_informative(token.feats.as_deref(), false)
                    && let Some(feats) = token.feats.as_deref()
                {
                    for feat in feats.split('|') {
                        result.push(format!("STK_0_FEATS_{feat}"));
                    }
                }
            }

            if self.stack.len() > 1 {
                let stack_idx1 = self.stack[self.stack.len() - 2];
                if let Some(token) = self.tokens.get(&stack_idx1)
                    && is_informative(token.tag.as_deref(), false)
                    && let Some(t) = token.tag.as_deref()
                {
                    result.push(format!("STK_1_POS_{t}"));
                }
            }

            let (ldep, rdep) = self.extreme_dep_labels(stack_idx0);
            if is_informative(ldep, false)
                && let Some(l) = ldep
            {
                result.push(format!("STK_0_LDEP_{l}"));
            }
            if is_informative(rdep, false)
                && let Some(r) = rdep
            {
                result.push(format!("STK_0_RDEP_{r}"));
            }
        }

        if let Some(&buffer_idx0) = self.buffer.front() {
            if let Some(token) = self.tokens.get(&buffer_idx0) {
                if is_informative(token.word.as_deref(), true)
                    && let Some(w) = token.word.as_deref()
                {
                    result.push(format!("BUF_0_FORM_{w}"));
                }
                if is_informative(token.lemma.as_deref(), false)
                    && let Some(l) = token.lemma.as_deref()
                {
                    result.push(format!("BUF_0_LEMMA_{l}"));
                }
                if is_informative(token.tag.as_deref(), false)
                    && let Some(t) = token.tag.as_deref()
                {
                    result.push(format!("BUF_0_POS_{t}"));
                }
                if is_informative(token.feats.as_deref(), false)
                    && let Some(feats) = token.feats.as_deref()
                {
                    for feat in feats.split('|') {
                        result.push(format!("BUF_0_FEATS_{feat}"));
                    }
                }
            }

            if let Some(&buffer_idx1) = self.buffer.get(1)
                && let Some(token) = self.tokens.get(&buffer_idx1)
            {
                if is_informative(token.word.as_deref(), true)
                    && let Some(w) = token.word.as_deref()
                {
                    result.push(format!("BUF_1_FORM_{w}"));
                }
                if is_informative(token.tag.as_deref(), false)
                    && let Some(t) = token.tag.as_deref()
                {
                    result.push(format!("BUF_1_POS_{t}"));
                }
            }

            if let Some(&buffer_idx2) = self.buffer.get(2)
                && let Some(token) = self.tokens.get(&buffer_idx2)
                && is_informative(token.tag.as_deref(), false)
                && let Some(t) = token.tag.as_deref()
            {
                result.push(format!("BUF_2_POS_{t}"));
            }

            if let Some(&buffer_idx3) = self.buffer.get(3)
                && let Some(token) = self.tokens.get(&buffer_idx3)
                && is_informative(token.tag.as_deref(), false)
                && let Some(t) = token.tag.as_deref()
            {
                result.push(format!("BUF_3_POS_{t}"));
            }

            let (ldep, rdep) = self.extreme_dep_labels(buffer_idx0);
            if is_informative(ldep, false)
                && let Some(l) = ldep
            {
                result.push(format!("BUF_0_LDEP_{l}"));
            }
            if is_informative(rdep, false)
                && let Some(r) = rdep
            {
                result.push(format!("BUF_0_RDEP_{r}"));
            }
        }

        result
    }

    fn extreme_dep_labels(&self, head: usize) -> (Option<&str>, Option<&str>) {
        let mut left_most: Option<usize> = None;
        let mut right_most: Option<usize> = None;
        let mut dep_left: Option<&str> = None;
        let mut dep_right: Option<&str> = None;
        for (wi, rel, wj) in &self.arcs {
            if *wi == head {
                if *wj > *wi && right_most.is_none_or(|rm| *wj > rm) {
                    right_most = Some(*wj);
                    dep_right = Some(rel.as_str());
                }
                if *wj < *wi && left_most.is_none_or(|lm| *wj < lm) {
                    left_most = Some(*wj);
                    dep_left = Some(rel.as_str());
                }
            }
        }
        (dep_left, dep_right)
    }

    /// Attempt to apply `op` under `mode`, mutating `self` and returning `true` on success or
    /// `false` if the transition preconditions are not satisfied.
    pub fn apply(&mut self, mode: TransitionMode, op: &TransitionOp) -> bool {
        match op {
            TransitionOp::LeftArc(rel) => self.left_arc(mode, rel),
            TransitionOp::RightArc(rel) => self.right_arc(mode, rel),
            TransitionOp::Reduce => self.reduce(mode),
            TransitionOp::Shift => self.shift(),
        }
    }

    /// Apply `LEFTARC(rel)` under `mode`, refusing invalid root (`0`) attachments.
    pub fn left_arc(&mut self, mode: TransitionMode, relation: &str) -> bool {
        let (Some(&b0), Some(&s0)) = (self.buffer.front(), self.stack.last()) else {
            return false;
        };
        if b0 == 0 || s0 == 0 {
            return false;
        }
        if mode == TransitionMode::ArcEager && self.arcs.iter().any(|&(_, _, child)| child == s0) {
            return false;
        }
        self.stack.pop();
        self.arcs.push((b0, relation.to_string(), s0));
        true
    }

    /// Apply `RIGHTARC(rel)` under `mode`.
    pub fn right_arc(&mut self, mode: TransitionMode, relation: &str) -> bool {
        if self.buffer.is_empty() || self.stack.is_empty() {
            return false;
        }
        match mode {
            TransitionMode::ArcStandard => {
                let Some(s0) = self.stack.pop() else {
                    return false;
                };
                let Some(b0_slot) = self.buffer.front_mut() else {
                    self.stack.push(s0);
                    return false;
                };
                let b0 = *b0_slot;
                *b0_slot = s0;
                self.arcs.push((s0, relation.to_string(), b0));
                true
            }
            TransitionMode::ArcEager => {
                let Some(&s0) = self.stack.last() else {
                    return false;
                };
                let Some(b0) = self.buffer.pop_front() else {
                    return false;
                };
                self.stack.push(b0);
                self.arcs.push((s0, relation.to_string(), b0));
                true
            }
        }
    }

    /// Apply `REDUCE` (`ArcEager` only, requiring `stack[top]` to already have an incoming arc).
    pub fn reduce(&mut self, mode: TransitionMode) -> bool {
        if mode != TransitionMode::ArcEager {
            return false;
        }
        let Some(&s0) = self.stack.last() else {
            return false;
        };
        if !self.arcs.iter().any(|&(_, _, child)| child == s0) {
            return false;
        }
        self.stack.pop();
        true
    }

    /// Apply `SHIFT` (identical across `ArcStandard` and `ArcEager`).
    pub fn shift(&mut self) -> bool {
        let Some(b0) = self.buffer.pop_front() else {
            return false;
        };
        self.stack.push(b0);
        true
    }
}

impl fmt::Display for Configuration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let buf: Vec<usize> = self.buffer.iter().copied().collect();
        write!(
            f,
            "Stack : {:?}  Buffer : {:?}   Arcs : {:?}",
            self.stack, buf, self.arcs
        )
    }
}

// DD:DQ-133 — Injectable thread-safe TransitionScorer decoupling TransitionParser from external ML.
/// Thread-safe transition scoring trait injected into [`TransitionParser`].
pub trait TransitionScorer: Send + Sync {
    /// Score candidate [`TransitionOp`]s for the current configuration's extracted `features`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn score_transitions(&self, features: &[String]) -> Result<Vec<(TransitionOp, f64)>>;
}

// DD:F-3 — Deterministic BTreeMap + SplitMix64 multi-class Averaged Perceptron transition scorer.
// DD:DQ-133 — Pure safe Rust Averaged Perceptron with non-pickle tabdata/jsontags persistence.
/// Built-in deterministic multi-class Averaged Perceptron scorer for [`TransitionParser`].
#[derive(Debug, Clone)]
pub struct AveragedPerceptronTransitionScorer {
    classes: Vec<String>,
    weights: BTreeMap<String, BTreeMap<String, f64>>,
}

impl AveragedPerceptronTransitionScorer {
    /// Train a multi-class averaged perceptron over `(features, gold_op)` oracle instances.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn train(
        examples: &[(Vec<String>, TransitionOp)],
        epochs: usize,
        seed: u64,
    ) -> Result<Self> {
        if epochs == 0 {
            return Err(NltkError::invalid_argument(
                "epochs",
                "transition perceptron epochs must be at least 1",
            ));
        }
        if examples.is_empty() {
            return Err(NltkError::invalid_argument(
                "examples",
                "cannot train transition scorer on an empty oracle dataset",
            ));
        }

        let mut class_set = BTreeSet::new();
        for (_, op) in examples {
            class_set.insert(op.to_label());
        }
        let classes: Vec<String> = class_set.into_iter().collect();

        let mut weights: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
        let mut totals: BTreeMap<(String, String), f64> = BTreeMap::new();
        let mut tstamps: BTreeMap<(String, String), usize> = BTreeMap::new();
        let mut step = 0usize;
        let mut rng = SplitMix64::new(seed);
        let mut indices: Vec<usize> = (0..examples.len()).collect();

        for _ in 0..epochs {
            // Deterministic Fisher-Yates shuffle.
            for i in (1..indices.len()).rev() {
                let j = rng.gen_range_usize(i + 1);
                indices.swap(i, j);
            }

            for &idx in &indices {
                step += 1;
                let (feats, gold_op) = &examples[idx];
                let truth = gold_op.to_label();
                let guess = Self::predict_label(&classes, &weights, feats);
                if guess != truth {
                    for feat in
                        std::iter::once(BIAS_FEATURE).chain(feats.iter().map(String::as_str))
                    {
                        Self::update_weight(
                            &mut weights,
                            &mut totals,
                            &mut tstamps,
                            feat,
                            &truth,
                            1.0,
                            step,
                        );
                        Self::update_weight(
                            &mut weights,
                            &mut totals,
                            &mut tstamps,
                            feat,
                            &guess,
                            -1.0,
                            step,
                        );
                    }
                }
            }
        }

        // Finalize averaged weights.
        let mut averaged: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
        let denom = step.max(1) as f64;
        for (feat, class_map) in weights {
            let mut avg_map = BTreeMap::new();
            for (cls, w) in class_map {
                let key = (feat.clone(), cls.clone());
                let prev_t = tstamps.get(&key).copied().unwrap_or(0);
                let total = totals.get(&key).copied().unwrap_or(0.0)
                    + (step.saturating_sub(prev_t) as f64) * w;
                let avg = total / denom;
                if avg != 0.0 && avg.is_finite() {
                    avg_map.insert(cls, avg);
                }
            }
            if !avg_map.is_empty() {
                averaged.insert(feat, avg_map);
            }
        }

        Ok(Self {
            classes,
            weights: averaged,
        })
    }

    fn update_weight(
        weights: &mut BTreeMap<String, BTreeMap<String, f64>>,
        totals: &mut BTreeMap<(String, String), f64>,
        tstamps: &mut BTreeMap<(String, String), usize>,
        feat: &str,
        cls: &str,
        delta: f64,
        step: usize,
    ) {
        let entry = weights
            .entry(feat.to_string())
            .or_default()
            .entry(cls.to_string())
            .or_insert(0.0);
        let key = (feat.to_string(), cls.to_string());
        let prev_t = tstamps.get(&key).copied().unwrap_or(0);
        let acc = totals.entry(key.clone()).or_insert(0.0);
        *acc += (step.saturating_sub(prev_t) as f64) * (*entry);
        *entry += delta;
        tstamps.insert(key, step);
    }

    fn predict_label(
        classes: &[String],
        weights: &BTreeMap<String, BTreeMap<String, f64>>,
        features: &[String],
    ) -> String {
        let mut scores: BTreeMap<&str, f64> = classes.iter().map(|c| (c.as_str(), 0.0)).collect();
        for feat in std::iter::once(BIAS_FEATURE).chain(features.iter().map(String::as_str)) {
            if let Some(cmap) = weights.get(feat) {
                for (cls, &w) in cmap {
                    if let Some(slot) = scores.get_mut(cls.as_str()) {
                        *slot += w;
                    }
                }
            }
        }
        let mut best_cls = classes.first().map(String::as_str).unwrap_or("SHIFT");
        let mut best_score = f64::NEG_INFINITY;
        for (cls, score) in scores {
            if score > best_score || (score == best_score && cls < best_cls) {
                best_score = score;
                best_cls = cls;
            }
        }
        best_cls.to_string()
    }

    /// Borrow the sorted transition class labels learned by this scorer.
    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    /// Save model metadata and weights inside `root/rel_dir` using `jsontags` + `tabdata`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`], [`NltkError::Io`], or [`NltkError::Domain`] if
    /// input validation, security/resource limits, or processing constraints fail.
    pub fn save_to_root(&self, mode: TransitionMode, root: &SafeRoot, rel_dir: &str) -> Result<()> {
        check_non_pickle_path(rel_dir)?;
        let meta_rel = format!("{}/{}", rel_dir.trim_end_matches('/'), META_FILE);
        let weights_rel = format!("{}/{}", rel_dir.trim_end_matches('/'), WEIGHTS_FILE);

        let meta_path = root.resolve(&meta_rel)?;
        let weights_path = root.resolve(&weights_rel)?;
        if let Some(parent) = meta_path.as_path().parent() {
            fs::create_dir_all(parent).map_err(|err| {
                NltkError::io(
                    format!("creating transition model directory `{rel_dir}`"),
                    err,
                )
            })?;
        }

        let mut meta_obj = BTreeMap::new();
        meta_obj.insert(
            "mode".to_string(),
            JsonValue::String(mode.as_str().to_string()),
        );
        meta_obj.insert(
            "classes".to_string(),
            JsonValue::Array(
                self.classes
                    .iter()
                    .map(|c| JsonValue::String(c.clone()))
                    .collect(),
            ),
        );
        let meta_json = JsonTagRegistry::new().encode_value(&JsonValue::Object(meta_obj))?;

        let mut rows: Vec<Vec<String>> = Vec::new();
        for (feat, cmap) in &self.weights {
            for (cls, &w) in cmap {
                if !w.is_finite() {
                    return Err(parse_err("cannot serialize non-finite perceptron weight"));
                }
                rows.push(vec![feat.clone(), cls.clone(), format!("{w:.17}")]);
            }
        }
        let weights_tsv = encode_table(&rows)?;

        fs::write(meta_path.as_path(), meta_json.as_bytes()).map_err(|err| {
            NltkError::io(format!("writing transition metadata `{meta_rel}`"), err)
        })?;
        fs::write(weights_path.as_path(), weights_tsv.as_bytes()).map_err(|err| {
            NltkError::io(format!("writing transition weights `{weights_rel}`"), err)
        })?;
        Ok(())
    }

    /// Load a non-pickle transition scorer and its [`TransitionMode`] through `finder`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Serialization`], or [`NltkError::Domain`] if input validation,
    /// security/resource limits, or processing constraints fail.
    pub fn load_from_finder(finder: &DataFinder, rel_dir: &str) -> Result<(TransitionMode, Self)> {
        check_non_pickle_path(rel_dir)?;
        let base = rel_dir.trim_end_matches('/');
        let meta_text = finder.load_text(&format!("{base}/{META_FILE}"))?;
        let weights_text = finder.load_text(&format!("{base}/{WEIGHTS_FILE}"))?;

        let meta = parse_json_str(&meta_text, DEFAULT_MAX_JSON_DEPTH)?;
        let JsonValue::Object(map) = meta else {
            return Err(NltkError::serialization(
                "json",
                "transition model meta.json must be a JSON object",
            ));
        };
        let mode_str = match map.get("mode") {
            Some(JsonValue::String(s)) => s.as_str(),
            _ => {
                return Err(NltkError::serialization(
                    "json",
                    "transition model meta.json missing string field `mode`",
                ));
            }
        };
        let mode = TransitionMode::parse_mode(mode_str)?;

        let mut classes = Vec::new();
        match map.get("classes") {
            Some(JsonValue::Array(arr)) => {
                for item in arr {
                    let JsonValue::String(s) = item else {
                        return Err(NltkError::serialization(
                            "json",
                            "transition model `classes` entries must be strings",
                        ));
                    };
                    let _ = TransitionOp::from_label(s)?;
                    classes.push(s.clone());
                }
            }
            _ => {
                return Err(NltkError::serialization(
                    "json",
                    "transition model meta.json missing array field `classes`",
                ));
            }
        }
        if classes.is_empty() {
            return Err(NltkError::serialization(
                "json",
                "transition model `classes` cannot be empty",
            ));
        }

        let rows = decode_table(&weights_text)?;
        let mut weights: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
        for (idx, row) in rows.into_iter().enumerate() {
            if row.len() != 3 {
                return Err(NltkError::serialization(
                    "tabdata",
                    format!(
                        "transition weights.tsv row {} has {} columns; expected 3",
                        idx + 1,
                        row.len()
                    ),
                ));
            }
            let w = row[2].parse::<f64>().map_err(|err| {
                NltkError::serialization(
                    "tabdata",
                    format!("invalid weight on row {}: {err}", idx + 1),
                )
            })?;
            if !w.is_finite() {
                return Err(NltkError::serialization(
                    "tabdata",
                    format!("non-finite weight on row {}", idx + 1),
                ));
            }
            weights
                .entry(row[0].clone())
                .or_default()
                .insert(row[1].clone(), w);
        }

        Ok((mode, Self { classes, weights }))
    }
}

impl TransitionScorer for AveragedPerceptronTransitionScorer {
    fn score_transitions(&self, features: &[String]) -> Result<Vec<(TransitionOp, f64)>> {
        let mut scores: BTreeMap<&str, f64> =
            self.classes.iter().map(|c| (c.as_str(), 0.0)).collect();
        for feat in std::iter::once(BIAS_FEATURE).chain(features.iter().map(String::as_str)) {
            if let Some(cmap) = self.weights.get(feat) {
                for (cls, &w) in cmap {
                    if let Some(slot) = scores.get_mut(cls.as_str()) {
                        *slot += w;
                    }
                }
            }
        }
        let mut out = Vec::with_capacity(scores.len());
        for (cls, score) in scores {
            if !score.is_finite() {
                return Err(parse_err("transition scorer produced a non-finite score"));
            }
            out.push((TransitionOp::from_label(cls)?, score));
        }
        Ok(out)
    }
}

// DD:DQ-133 — Pure safe Rust TransitionParser supporting ArcStandard, ArcEager, and custom scorers.
/// Transition-based dependency parser supporting `ArcStandard` and `ArcEager` with a built-in
/// pure-Rust Averaged Perceptron classifier or caller-injected [`TransitionScorer`].
pub struct TransitionParser {
    mode: TransitionMode,
    builtin_scorer: Option<AveragedPerceptronTransitionScorer>,
    custom_scorer: Option<Box<dyn TransitionScorer>>,
    limits: ParseLimits,
}

impl fmt::Debug for TransitionParser {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TransitionParser")
            .field("mode", &self.mode)
            .field("has_builtin_scorer", &self.builtin_scorer.is_some())
            .field("has_custom_scorer", &self.custom_scorer.is_some())
            .field("limits", &self.limits)
            .finish()
    }
}

impl TransitionParser {
    /// Construct an untrained [`TransitionParser`] for `mode` with [`ParseLimits::default`].
    pub fn new(mode: TransitionMode) -> Self {
        Self {
            mode,
            builtin_scorer: None,
            custom_scorer: None,
            limits: ParseLimits::default(),
        }
    }

    /// Construct an untrained [`TransitionParser`] with explicit [`ParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn with_limits(mode: TransitionMode, limits: ParseLimits) -> Result<Self> {
        limits.validate()?;
        Ok(Self {
            mode,
            builtin_scorer: None,
            custom_scorer: None,
            limits,
        })
    }

    /// Construct a [`TransitionParser`] backed by a caller-supplied [`TransitionScorer`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn with_scorer(
        mode: TransitionMode,
        scorer: Box<dyn TransitionScorer>,
        limits: ParseLimits,
    ) -> Result<Self> {
        limits.validate()?;
        Ok(Self {
            mode,
            builtin_scorer: None,
            custom_scorer: Some(scorer),
            limits,
        })
    }

    /// Return the configured [`TransitionMode`].
    pub fn mode(&self) -> TransitionMode {
        self.mode
    }

    /// Borrow the active [`ParseLimits`].
    pub fn limits(&self) -> &ParseLimits {
        &self.limits
    }

    /// Return `true` if `depgraph` contains no crossing dependency arcs (`O(V^3)` set check).
    pub fn is_projective(depgraph: &DependencyGraph) -> bool {
        let mut arcs: Vec<(usize, usize)> = Vec::new();
        for node in depgraph.nodes().values() {
            if let Some(parent_idx) = node.head {
                arcs.push((parent_idx, node.address));
            }
        }
        let arc_set: BTreeSet<(usize, usize)> = arcs.iter().copied().collect();
        let node_count = depgraph.len();

        for (p, c) in arcs {
            let (left, right) = if c < p { (c, p) } else { (p, c) };
            for k in (left + 1)..right {
                for m in 0..node_count {
                    if (m < left || m > right)
                        && (arc_set.contains(&(k, m)) || arc_set.contains(&(m, k)))
                    {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn dep_relation(
        idx_parent: usize,
        idx_child: usize,
        depgraph: &DependencyGraph,
    ) -> Option<&str> {
        let p_node = depgraph.get_by_address(idx_parent)?;
        let c_node = depgraph.get_by_address(idx_child)?;
        c_node.word.as_deref()?;
        if c_node.head == Some(p_node.address) {
            Some(c_node.rel.as_deref().unwrap_or(""))
        } else {
            None
        }
    }

    /// Extract `(features, oracle_transition)` training pairs from all projective graphs in
    /// `depgraphs`, matching upstream `ArcStandard` and `ArcEager` static oracles.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn extract_oracle_examples(
        &self,
        depgraphs: &[DependencyGraph],
    ) -> Result<(usize, Vec<OracleExample>)> {
        let mut count_proj = 0usize;
        let mut examples = Vec::new();

        for dg in depgraphs {
            let token_count = dg.nodes().keys().filter(|&&k| k > 0).count();
            self.limits.check_token_count(token_count)?;
            if !Self::is_projective(dg) {
                continue;
            }
            count_proj += 1;
            let mut conf = Configuration::new(dg)?;
            let mut steps = 0usize;

            while !conf.is_terminal() {
                steps += 1;
                if steps > self.limits.max_steps {
                    return Err(parse_err(format!(
                        "TransitionParser oracle exceeded max_steps ({})",
                        self.limits.max_steps
                    )));
                }
                let Some(&b0) = conf.buffer().front() else {
                    break;
                };
                let features = conf.extract_features();

                let chosen = match self.mode {
                    TransitionMode::ArcStandard => {
                        let mut op = None;
                        if let Some(&s0) = conf.stack().last() {
                            if let Some(rel) = Self::dep_relation(b0, s0, dg) {
                                op = Some(TransitionOp::LeftArc(rel.to_string()));
                            } else if let Some(rel) = Self::dep_relation(s0, b0, dg) {
                                let mut all_children_attached = true;
                                for w in 0..=conf.max_address() {
                                    if w != b0
                                        && let Some(relw) = Self::dep_relation(b0, w, dg)
                                        && !conf
                                            .arcs()
                                            .iter()
                                            .any(|(h, r, c)| *h == b0 && r == relw && *c == w)
                                    {
                                        all_children_attached = false;
                                        break;
                                    }
                                }
                                if all_children_attached {
                                    op = Some(TransitionOp::RightArc(rel.to_string()));
                                }
                            }
                        }
                        op.unwrap_or(TransitionOp::Shift)
                    }
                    TransitionMode::ArcEager => {
                        let mut op = None;
                        if let Some(&s0) = conf.stack().last() {
                            if let Some(rel) = Self::dep_relation(b0, s0, dg) {
                                op = Some(TransitionOp::LeftArc(rel.to_string()));
                            } else if let Some(rel) = Self::dep_relation(s0, b0, dg) {
                                op = Some(TransitionOp::RightArc(rel.to_string()));
                            } else {
                                let mut should_reduce = false;
                                for k in 0..s0 {
                                    if Self::dep_relation(k, b0, dg).is_some()
                                        || Self::dep_relation(b0, k, dg).is_some()
                                    {
                                        should_reduce = true;
                                        break;
                                    }
                                }
                                if should_reduce && conf.arcs().iter().any(|&(_, _, c)| c == s0) {
                                    op = Some(TransitionOp::Reduce);
                                }
                            }
                        }
                        op.unwrap_or(TransitionOp::Shift)
                    }
                };

                if !conf.apply(self.mode, &chosen) {
                    if !conf.shift() {
                        break;
                    }
                    examples.push((features, TransitionOp::Shift));
                } else {
                    examples.push((features, chosen));
                }
            }
        }

        Ok((count_proj, examples))
    }

    /// Train the built-in [`AveragedPerceptronTransitionScorer`] on `depgraphs` with explicit
    /// `epochs` and `seed`, returning the number of valid projective training graphs used.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn train(
        &mut self,
        depgraphs: &[DependencyGraph],
        epochs: usize,
        seed: u64,
    ) -> Result<usize> {
        let (count_proj, examples) = self.extract_oracle_examples(depgraphs)?;
        if examples.is_empty() {
            return Err(NltkError::invalid_argument(
                "depgraphs",
                "no projective dependency graphs with transitions available for training",
            ));
        }
        let scorer = AveragedPerceptronTransitionScorer::train(&examples, epochs, seed)?;
        self.builtin_scorer = Some(scorer);
        self.custom_scorer = None;
        Ok(count_proj)
    }

    /// Train the built-in scorer using [`DEFAULT_TRANSITION_EPOCHS`] and
    /// [`DEFAULT_TRANSITION_SEED`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn train_default(&mut self, depgraphs: &[DependencyGraph]) -> Result<usize> {
        self.train(
            depgraphs,
            DEFAULT_TRANSITION_EPOCHS,
            DEFAULT_TRANSITION_SEED,
        )
    }

    /// Persist the trained built-in model inside `root/rel_dir` using `jsontags` + `tabdata`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`], [`NltkError::Io`], or [`NltkError::Domain`] if
    /// input validation, security/resource limits, or processing constraints fail.
    pub fn save_to_root(&self, root: &SafeRoot, rel_dir: &str) -> Result<()> {
        let Some(scorer) = &self.builtin_scorer else {
            return Err(parse_err(
                "TransitionParser::save_to_root requires a trained built-in perceptron scorer",
            ));
        };
        scorer.save_to_root(self.mode, root, rel_dir)
    }

    /// Load a non-pickle [`TransitionParser`] from `finder` at `rel_dir` with default limits.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Serialization`], or [`NltkError::Domain`] if input validation,
    /// security/resource limits, or processing constraints fail.
    pub fn load_from_finder(finder: &DataFinder, rel_dir: &str) -> Result<Self> {
        Self::load_from_finder_with_limits(finder, rel_dir, ParseLimits::default())
    }

    /// Load a non-pickle [`TransitionParser`] from `finder` at `rel_dir` under explicit `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Serialization`], or [`NltkError::Domain`] if input validation,
    /// security/resource limits, or processing constraints fail.
    pub fn load_from_finder_with_limits(
        finder: &DataFinder,
        rel_dir: &str,
        limits: ParseLimits,
    ) -> Result<Self> {
        limits.validate()?;
        let (mode, scorer) = AveragedPerceptronTransitionScorer::load_from_finder(finder, rel_dir)?;
        Ok(Self {
            mode,
            builtin_scorer: Some(scorer),
            custom_scorer: None,
            limits,
        })
    }

    fn active_scorer(&self) -> Result<&dyn TransitionScorer> {
        if let Some(scorer) = &self.custom_scorer {
            Ok(scorer.as_ref())
        } else if let Some(scorer) = &self.builtin_scorer {
            Ok(scorer)
        } else {
            Err(parse_err(
                "TransitionParser must be trained or given a TransitionScorer before parsing",
            ))
        }
    }

    /// Parse a batch of input [`DependencyGraph`] skeletons, filling predicted `head`, `rel`,
    /// `deps`, and `root` fields deterministically.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn parse(&self, depgraphs: &[DependencyGraph]) -> Result<Vec<DependencyGraph>> {
        let scorer = self.active_scorer()?;
        let mut results = Vec::with_capacity(depgraphs.len());

        for dg in depgraphs {
            let token_count = dg.nodes().keys().filter(|&&k| k > 0).count();
            self.limits.check_token_count(token_count)?;
            let mut conf = Configuration::new(dg)?;
            let mut steps = 0usize;

            while !conf.is_terminal() {
                steps += 1;
                if steps > self.limits.max_steps {
                    return Err(parse_err(format!(
                        "TransitionParser exceeded max_steps ({})",
                        self.limits.max_steps
                    )));
                }
                let features = conf.extract_features();
                let mut scored = scorer.score_transitions(&features)?;
                for (_, s) in &scored {
                    if !s.is_finite() {
                        return Err(NltkError::invalid_argument(
                            "scores",
                            "TransitionScorer returned a non-finite transition score",
                        ));
                    }
                }
                scored.sort_by(|(op1, s1), (op2, s2)| {
                    s2.total_cmp(s1)
                        .then_with(|| op1.to_label().cmp(&op2.to_label()))
                });

                let mut applied = false;
                for (op, _) in &scored {
                    if conf.apply(self.mode, op) {
                        applied = true;
                        break;
                    }
                }
                if !applied && !conf.shift() {
                    break;
                }
            }

            // Reconstruct output DependencyGraph from conf.arcs.
            let mut out = DependencyGraph::new();
            let mut heads: BTreeMap<usize, (usize, String)> = BTreeMap::new();
            for (head, rel, child) in conf.arcs() {
                heads.insert(*child, (*head, rel.clone()));
            }
            let mut root_addr = None;
            for (&addr, orig_node) in dg.nodes() {
                if addr == 0 {
                    continue;
                }
                let (head_addr, rel) = heads
                    .get(&addr)
                    .cloned()
                    .unwrap_or_else(|| (0usize, String::new()));
                let mut node = orig_node.clone();
                node.deps.clear();
                node.head = Some(head_addr);
                node.rel = Some(rel);
                out.add_node(node);
                if head_addr == 0 && root_addr.is_none() {
                    root_addr = Some(addr);
                }
            }
            for &addr in dg.nodes().keys() {
                if addr == 0 {
                    continue;
                }
                let head_addr = heads.get(&addr).map(|(h, _)| *h).unwrap_or(0);
                out.add_arc(head_addr, addr)?;
            }
            out.set_root(root_addr);
            results.push(out);
        }

        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn demo_gold_graph() -> DependencyGraph {
        DependencyGraph::from_conll(
            "\
Economic\tJJ\t2\tATT
news\tNN\t3\tSBJ
has\tVBD\t0\tROOT
little\tJJ\t5\tATT
effect\tNN\t3\tOBJ
on\tIN\t5\tATT
financial\tJJ\t8\tATT
markets\tNNS\t6\tPC
.\t.\t3\tPU
",
        )
        .unwrap()
    }

    #[test]
    fn configuration_features_and_oracles_match_upstream_demo() {
        let gold = demo_gold_graph();
        let conf = Configuration::new(&gold).unwrap();
        assert_eq!(
            conf.extract_features().join(", "),
            "STK_0_POS_TOP, BUF_0_FORM_Economic, BUF_0_LEMMA_Economic, BUF_0_POS_JJ, BUF_1_FORM_news, BUF_1_POS_NN, BUF_2_POS_VBD, BUF_3_POS_JJ"
        );

        let std_parser = TransitionParser::new(TransitionMode::ArcStandard);
        let (cnt_std, std_ex) = std_parser
            .extract_oracle_examples(std::slice::from_ref(&gold))
            .unwrap();
        assert_eq!(cnt_std, 1);
        let std_seq: Vec<String> = std_ex.iter().map(|(_, op)| op.to_label()).collect();
        assert_eq!(
            std_seq.join(", "),
            "SHIFT, LEFTARC:ATT, SHIFT, LEFTARC:SBJ, SHIFT, SHIFT, LEFTARC:ATT, SHIFT, SHIFT, SHIFT, LEFTARC:ATT, RIGHTARC:PC, RIGHTARC:ATT, RIGHTARC:OBJ, SHIFT, RIGHTARC:PU, RIGHTARC:ROOT, SHIFT"
        );

        let eager_parser = TransitionParser::new(TransitionMode::ArcEager);
        let (cnt_eager, eager_ex) = eager_parser.extract_oracle_examples(&[gold]).unwrap();
        assert_eq!(cnt_eager, 1);
        let eager_seq: Vec<String> = eager_ex.iter().map(|(_, op)| op.to_label()).collect();
        assert_eq!(
            eager_seq.join(", "),
            "SHIFT, LEFTARC:ATT, SHIFT, LEFTARC:SBJ, RIGHTARC:ROOT, SHIFT, LEFTARC:ATT, RIGHTARC:OBJ, RIGHTARC:ATT, SHIFT, LEFTARC:ATT, RIGHTARC:PC, REDUCE, REDUCE, REDUCE, RIGHTARC:PU"
        );
    }

    #[test]
    fn transition_parser_trains_persists_and_preserves_colon_relations() {
        // Universal Dependencies label containing a colon (`nmod:poss`).
        let ud_gold = DependencyGraph::from_conll(
            "\
his\tPRP$\t2\tnmod:poss
dog\tNN\t3\tnsubj
barks\tVBZ\t0\tROOT
",
        )
        .unwrap();

        let mut parser = TransitionParser::new(TransitionMode::ArcEager);
        let trained = parser
            .train(std::slice::from_ref(&ud_gold), 15, 42)
            .unwrap();
        assert_eq!(trained, 1);

        let parsed = parser.parse(std::slice::from_ref(&ud_gold)).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(
            parsed[0].get_by_address(1).unwrap().rel.as_deref(),
            Some("nmod:poss")
        );

        // Non-pickle persistence roundtrip inside SafeRoot + pickle rejection.
        let dir = std::env::temp_dir().join(format!(
            "nltk_parse_transition_model_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let root = SafeRoot::new(&dir).unwrap();
        parser.save_to_root(&root, "models/tp_eager").unwrap();

        assert!(matches!(
            parser.save_to_root(&root, "models/bad.pickle"),
            Err(NltkError::SecurityViolation {
                kind: SecurityErrorKind::UnsafeDeserialization,
                ..
            })
        ));

        let finder = DataFinder::new(vec![dir.clone()]);
        let reloaded = TransitionParser::load_from_finder(&finder, "models/tp_eager").unwrap();
        assert_eq!(reloaded.mode(), TransitionMode::ArcEager);
        let reparsed = reloaded.parse(&[ud_gold]).unwrap();
        assert_eq!(
            reparsed[0].get_by_address(1).unwrap().rel.as_deref(),
            Some("nmod:poss")
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
