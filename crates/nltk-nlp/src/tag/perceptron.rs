//! Averaged Perceptron POS tagger (`AveragedPerceptron`, `PerceptronTagger`) with
//! non-pickle JSON table codecs (`averaged_perceptron_tagger_<lang>`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;

use nltk_resf_infra::data::{ArchiveLimits, DataFinder};
use nltk_resf_infra::jsontags::{
    DEFAULT_MAX_JSON_DEPTH, JsonTagRegistry, JsonValue, parse_json_str,
};
use nltk_resf_infra::pathsec::{SafePath, SafeRoot};
use nltk_resf_infra::{NltkError, Result, SecurityErrorKind};

use crate::limits::NlpLimits;
use crate::rng::SplitMix64;
use crate::tag::api::{TaggedToken, TaggerI};

/// Default pretrained tagger prefix matching NLTK 3.9+ JSON model archives.
pub const DEFAULT_PERCEPTRON_TAGGER_NAME: &str = "averaged_perceptron_tagger";

/// Default language code for [`PerceptronTagger`] (`"eng"`).
pub const DEFAULT_PERCEPTRON_LANG: &str = "eng";

/// Default number of training epochs (`nr_iter = 5`).
pub const DEFAULT_PERCEPTRON_ITERATIONS: usize = 5;

/// Default deterministic `SplitMix64` seed for training sentence shuffling.
pub const DEFAULT_PERCEPTRON_SEED: u64 = 0;

/// Minimum token frequency required to add an unambiguous word to the direct-lookup tag dictionary.
pub const FREQUENCY_THRESHOLD: usize = 20;

/// Minimum dominant-tag ratio required to add a word to the direct-lookup tag dictionary.
pub const AMBIGUITY_THRESHOLD: f64 = 0.97;

/// Left boundary context padding tokens matching NLTK's `PerceptronTagger.START`.
pub const START_TOKENS: [&str; 2] = ["-START-", "-START2-"];

/// Right boundary context padding tokens matching NLTK's `PerceptronTagger.END`.
pub const END_TOKENS: [&str; 2] = ["-END-", "-END2-"];

const MAX_NAME_COMPONENT_LEN: usize = 64;

// DD:DQ-108 — Represent the 3-file NLTK 3.9+ non-pickle JSON perceptron model in memory.
/// Raw JSON payloads for the three files of an `averaged_perceptron_tagger_<lang>` model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PerceptronModelFiles {
    /// Contents of `averaged_perceptron_tagger_<lang>.weights.json`.
    pub weights_json: String,
    /// Contents of `averaged_perceptron_tagger_<lang>.tagdict.json`.
    pub tagdict_json: String,
    /// Contents of `averaged_perceptron_tagger_<lang>.classes.json`.
    pub classes_json: String,
}

// DD:F-2 — Use Default + builder methods for configuration structs.
// DD:DQ-16 — Provide forward-compatible PerceptronTrainConfig with builder methods.
// DD:DQ-108 — Require explicit SplitMix64 seed and enforce NlpLimits during perceptron training.
/// Configuration parameters controlling [`PerceptronTagger::train`].
#[derive(Debug, Clone, PartialEq)]
pub struct PerceptronTrainConfig {
    /// Number of training passes over the corpus (default `5`).
    pub nr_iter: usize,
    /// Explicit PRNG seed for Fisher-Yates shuffling between epochs (default `0`).
    pub seed: u64,
    /// Language code recorded on the trained tagger (default `"eng"`).
    pub lang: String,
    /// Resource ceilings enforced during training and inference.
    pub limits: NlpLimits,
}

impl Default for PerceptronTrainConfig {
    fn default() -> Self {
        Self {
            nr_iter: DEFAULT_PERCEPTRON_ITERATIONS,
            seed: DEFAULT_PERCEPTRON_SEED,
            lang: DEFAULT_PERCEPTRON_LANG.to_owned(),
            limits: NlpLimits::default(),
        }
    }
}

impl PerceptronTrainConfig {
    /// Create a default [`PerceptronTrainConfig`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the number of training epochs (`nr_iter`).
    pub fn with_nr_iter(mut self, nr_iter: usize) -> Self {
        self.nr_iter = nr_iter;
        self
    }

    /// Override the deterministic `SplitMix64` shuffling seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Override the tagger's language code.
    pub fn with_lang(mut self, lang: impl Into<String>) -> Self {
        self.lang = lang.into();
        self
    }

    /// Override [`NlpLimits`].
    pub fn with_limits(mut self, limits: NlpLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Validate all training parameters.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::SecurityViolation`] when invalid or
    /// out-of-range arguments or security or resource-bound policies occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn validate(&self) -> Result<()> {
        self.limits.validate()?;
        if self.nr_iter == 0 || self.nr_iter > self.limits.max_iterations {
            return Err(NltkError::invalid_argument(
                "nr_iter",
                format!(
                    "nr_iter {} must be in 1..={}",
                    self.nr_iter, self.limits.max_iterations
                ),
            ));
        }
        validate_name_component(&self.lang, "language code")?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// AveragedPerceptron
// ---------------------------------------------------------------------------

// DD:F-3 — Deterministic BTreeMap/BTreeSet AveragedPerceptron with no global mutable state.
// DD:DQ-108 — Match upstream (score, label) lexicographical-largest tie-break for pretrained parity.
/// Linear multi-class Averaged Perceptron classifier used by [`PerceptronTagger`].
#[derive(Debug, Clone, PartialEq)]
pub struct AveragedPerceptron {
    weights: BTreeMap<String, BTreeMap<String, f64>>,
    classes: BTreeSet<String>,
    totals: BTreeMap<(String, String), f64>,
    tstamps: BTreeMap<(String, String), usize>,
    instances: usize,
}

impl Default for AveragedPerceptron {
    fn default() -> Self {
        Self::new()
    }
}

impl AveragedPerceptron {
    /// Construct an empty [`AveragedPerceptron`].
    pub fn new() -> Self {
        Self {
            weights: BTreeMap::new(),
            classes: BTreeSet::new(),
            totals: BTreeMap::new(),
            tstamps: BTreeMap::new(),
            instances: 0,
        }
    }

    /// Construct an [`AveragedPerceptron`] from pre-trained `weights` and `classes`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn from_weights(
        weights: BTreeMap<String, BTreeMap<String, f64>>,
        classes: BTreeSet<String>,
    ) -> Result<Self> {
        for (feat, class_weights) in &weights {
            for (cls, &w) in class_weights {
                if !w.is_finite() {
                    return Err(NltkError::domain(
                        "tag",
                        format!(
                            "non-finite perceptron weight for feature `{feat}` / class `{cls}`"
                        ),
                    ));
                }
            }
        }
        Ok(Self {
            weights,
            classes,
            totals: BTreeMap::new(),
            tstamps: BTreeMap::new(),
            instances: 0,
        })
    }

    /// Return the feature weight table.
    pub fn weights(&self) -> &BTreeMap<String, BTreeMap<String, f64>> {
        &self.weights
    }

    /// Return the ordered set of known class labels.
    pub fn classes(&self) -> &BTreeSet<String> {
        &self.classes
    }

    /// Set the class label vocabulary.
    pub fn set_classes(&mut self, classes: BTreeSet<String>) {
        self.classes = classes;
    }

    /// Predict the highest-scoring class label for `features` and optionally its softmax confidence.
    ///
    /// Ties on exact score are broken deterministically by selecting the lexicographically largest
    /// class label, matching Python NLTK's `max(self.classes, key=lambda label: (scores[label], label))`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn predict(
        &self,
        features: &BTreeMap<String, f64>,
        return_conf: bool,
    ) -> Result<(String, Option<f64>)> {
        if self.classes.is_empty() {
            return Err(NltkError::domain(
                "tag",
                "AveragedPerceptron cannot predict with an empty class set",
            ));
        }

        let mut scores: BTreeMap<&str, f64> = BTreeMap::new();
        for (feat, &value) in features {
            if value == 0.0 {
                continue;
            }
            if !value.is_finite() {
                return Err(NltkError::invalid_argument(
                    "features",
                    format!("non-finite feature value for `{feat}`"),
                ));
            }
            let Some(class_weights) = self.weights.get(feat) else {
                continue;
            };
            for (label, &weight) in class_weights {
                *scores.entry(label.as_str()).or_insert(0.0) += value * weight;
            }
        }

        // Match Python's `max(self.classes, key=lambda label: (scores[label], label))`:
        // iterating ascending BTreeSet with `>=` picks the lexicographically largest label on ties.
        let mut best_label: Option<&str> = None;
        let mut best_score = f64::NEG_INFINITY;
        for label in &self.classes {
            let s = scores.get(label.as_str()).copied().unwrap_or(0.0);
            if best_label.is_none() || s > best_score || s == best_score {
                best_score = s;
                best_label = Some(label.as_str());
            }
        }

        let Some(winner) = best_label else {
            return Err(NltkError::domain(
                "tag",
                "AveragedPerceptron failed to select a class label",
            ));
        };

        let conf = if return_conf {
            Some(softmax_max(&scores, self.classes.len()))
        } else {
            None
        };

        Ok((winner.to_owned(), conf))
    }

    /// Perform one online perceptron weight update given `truth`, `guess`, and active `features`.
    pub fn update(&mut self, truth: &str, guess: &str, features: &BTreeMap<String, f64>) {
        self.instances += 1;
        if truth == guess {
            return;
        }
        let step = self.instances;
        for feat in features.keys() {
            let entry = self.weights.entry(feat.clone()).or_default();
            let w_truth = entry.get(truth).copied().unwrap_or(0.0);
            let key_truth = (feat.clone(), truth.to_owned());
            let prev_t_truth = self.tstamps.get(&key_truth).copied().unwrap_or(0);
            *self.totals.entry(key_truth.clone()).or_insert(0.0) +=
                ((step - prev_t_truth) as f64) * w_truth;
            self.tstamps.insert(key_truth, step);
            entry.insert(truth.to_owned(), w_truth + 1.0);

            let w_guess = entry.get(guess).copied().unwrap_or(0.0);
            let key_guess = (feat.clone(), guess.to_owned());
            let prev_t_guess = self.tstamps.get(&key_guess).copied().unwrap_or(0);
            *self.totals.entry(key_guess.clone()).or_insert(0.0) +=
                ((step - prev_t_guess) as f64) * w_guess;
            self.tstamps.insert(key_guess, step);
            entry.insert(guess.to_owned(), w_guess - 1.0);
        }
    }

    /// Finalize averaged weights across all observed training instances, rounding to 3 decimals
    /// and pruning zero weights to match NLTK's `AveragedPerceptron.average_weights`.
    pub fn average_weights(&mut self) {
        if self.instances == 0 {
            return;
        }
        let denom = self.instances as f64;
        let mut averaged_all: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
        for (feat, class_weights) in &self.weights {
            let mut new_weights = BTreeMap::new();
            for (cls, &weight) in class_weights {
                let param = (feat.clone(), cls.clone());
                let prev_total = self.totals.get(&param).copied().unwrap_or(0.0);
                let prev_ts = self.tstamps.get(&param).copied().unwrap_or(0);
                let total = prev_total + ((self.instances - prev_ts) as f64) * weight;
                let averaged = ((total / denom) * 1000.0).round() / 1000.0;
                if averaged != 0.0 {
                    new_weights.insert(cls.clone(), averaged);
                }
            }
            averaged_all.insert(feat.clone(), new_weights);
        }
        self.weights = averaged_all;
        self.totals.clear();
        self.tstamps.clear();
    }
}

fn softmax_max(scores: &BTreeMap<&str, f64>, num_classes: usize) -> f64 {
    if scores.is_empty() {
        return if num_classes == 0 {
            0.0
        } else {
            1.0 / (num_classes as f64)
        };
    }
    let mut max_s = f64::NEG_INFINITY;
    for &v in scores.values() {
        if v > max_s {
            max_s = v;
        }
    }
    let mut sum_exp = 0.0_f64;
    let mut max_exp = 0.0_f64;
    for &v in scores.values() {
        let e = (v - max_s).exp();
        sum_exp += e;
        if e > max_exp {
            max_exp = e;
        }
    }
    if sum_exp > 0.0 && sum_exp.is_finite() {
        max_exp / sum_exp
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------------
// PerceptronTagger
// ---------------------------------------------------------------------------

// DD:rej:pickle-deserialization — Exclusively load/save NLTK 3.9+ JSON parameter tables, never pickle.
// DD:DQ-108 — Implement greedy Averaged Perceptron POS tagger with 14 NLTK features and SafeRoot I/O.
/// Greedy Averaged Perceptron POS tagger (Honnibal / NLTK 3.9+ non-pickle JSON format).
#[derive(Debug, Clone, PartialEq)]
pub struct PerceptronTagger {
    model: AveragedPerceptron,
    tagdict: BTreeMap<String, String>,
    classes: BTreeSet<String>,
    lang: String,
    tagger_name: String,
    limits: NlpLimits,
}

impl PerceptronTagger {
    /// Construct an empty, untrained [`PerceptronTagger`] for `lang`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`] when security or resource-bound policies occur,
    /// or propagates underlying [`NltkError`] failures from delegated operations.
    pub fn new_untrained(lang: impl Into<String>) -> Result<Self> {
        let lang_str = lang.into();
        validate_name_component(&lang_str, "language code")?;
        Ok(Self {
            model: AveragedPerceptron::new(),
            tagdict: BTreeMap::new(),
            classes: BTreeSet::new(),
            lang: lang_str,
            tagger_name: DEFAULT_PERCEPTRON_TAGGER_NAME.to_owned(),
            limits: NlpLimits::default(),
        })
    }

    /// Decode a [`PerceptronTagger`] from in-memory JSON parameter files (Tier 1 stateless loader).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn from_model_files(
        files: &PerceptronModelFiles,
        lang: impl Into<String>,
        limits: NlpLimits,
    ) -> Result<Self> {
        limits.validate()?;
        let lang_str = lang.into();
        validate_name_component(&lang_str, "language code")?;

        let weights = parse_weights_json(&files.weights_json, &limits)?;
        let tagdict = parse_tagdict_json(&files.tagdict_json, &limits)?;
        let classes = parse_classes_json(&files.classes_json, &limits)?;
        let model = AveragedPerceptron::from_weights(weights, classes.clone())?;

        Ok(Self {
            model,
            tagdict,
            classes,
            lang: lang_str,
            tagger_name: DEFAULT_PERCEPTRON_TAGGER_NAME.to_owned(),
            limits,
        })
    }

    /// Load a pretrained `averaged_perceptron_tagger_<lang>` model from `finder` (Tier 2 stateless loader).
    ///
    /// Rejects path traversal in `lang` with [`SecurityErrorKind::PathTraversal`] before touching `finder`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Serialization`], or [`NltkError::Domain`] if input validation,
    /// security/resource limits, or processing constraints fail.
    pub fn load(finder: &DataFinder, lang: &str) -> Result<Self> {
        Self::load_with_limits(finder, lang, NlpLimits::default())
    }

    /// Load a pretrained `averaged_perceptron_tagger_<lang>` model from `finder` with explicit [`NlpLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Serialization`], or [`NltkError::Domain`] if input validation,
    /// security/resource limits, or processing constraints fail.
    pub fn load_with_limits(finder: &DataFinder, lang: &str, limits: NlpLimits) -> Result<Self> {
        limits.validate()?;
        validate_name_component(lang, "language code")?;
        let base_dir = format!("taggers/{DEFAULT_PERCEPTRON_TAGGER_NAME}_{lang}");
        let (weights_file, tagdict_file, classes_file) =
            param_file_names(DEFAULT_PERCEPTRON_TAGGER_NAME, lang)?;

        let weights_json = read_utf8_resource(finder, &format!("{base_dir}/{weights_file}"))?;
        let tagdict_json = read_utf8_resource(finder, &format!("{base_dir}/{tagdict_file}"))?;
        let classes_json = read_utf8_resource(finder, &format!("{base_dir}/{classes_file}"))?;

        Self::from_model_files(
            &PerceptronModelFiles {
                weights_json,
                tagdict_json,
                classes_json,
            },
            lang,
            limits,
        )
    }

    /// Load a pretrained `averaged_perceptron_tagger_<lang>` model via [`DataFinder::from_env`]
    /// (Tier 3 convenience entry point).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`],
    /// [`NltkError::Serialization`], or [`NltkError::Domain`] if input validation,
    /// security/resource limits, or processing constraints fail.
    pub fn from_env(lang: &str) -> Result<Self> {
        let finder = DataFinder::from_env();
        Self::load(&finder, lang)
    }

    /// Encode this tagger into the 3-file NLTK 3.9+ JSON model representation in memory.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn encode_model_files(&self) -> Result<PerceptronModelFiles> {
        let registry = JsonTagRegistry::new();

        let mut weights_obj = BTreeMap::new();
        for (feat, class_map) in self.model.weights() {
            let mut inner = BTreeMap::new();
            for (cls, &w) in class_map {
                inner.insert(cls.clone(), JsonValue::Float(w));
            }
            weights_obj.insert(feat.clone(), JsonValue::Object(inner));
        }
        let weights_json = registry.encode_value(&JsonValue::Object(weights_obj))?;

        let mut tagdict_obj = BTreeMap::new();
        for (word, tag) in &self.tagdict {
            tagdict_obj.insert(word.clone(), JsonValue::String(tag.clone()));
        }
        let tagdict_json = registry.encode_value(&JsonValue::Object(tagdict_obj))?;

        let classes_arr: Vec<JsonValue> = self
            .classes
            .iter()
            .map(|c| JsonValue::String(c.clone()))
            .collect();
        let classes_json = registry.encode_value(&JsonValue::Array(classes_arr))?;

        Ok(PerceptronModelFiles {
            weights_json,
            tagdict_json,
            classes_json,
        })
    }

    /// Persist this tagger's 3 JSON parameter files inside `root`/`rel_dir`, enforcing
    /// [`SafeRoot`] path containment and single-component `lang` validation (CWE-22/CWE-59).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Io`] if input validation, security/resource limits, or processing constraints
    /// fail.
    pub fn save_to_json(&self, root: &SafeRoot, rel_dir: &str, lang: &str) -> Result<SafePath> {
        validate_name_component(lang, "language code")?;
        validate_name_component(&self.tagger_name, "tagger name")?;
        if rel_dir.is_empty() || rel_dir.trim().is_empty() {
            return Err(NltkError::invalid_argument(
                "rel_dir",
                "model output directory must not be empty",
            ));
        }

        let dir_path = root.resolve(rel_dir)?;
        fs::create_dir_all(dir_path.as_path()).map_err(|err| {
            NltkError::io(
                format!(
                    "creating perceptron model dir `{}`",
                    dir_path.as_path().display()
                ),
                err,
            )
        })?;

        let files = self.encode_model_files()?;
        let (weights_name, tagdict_name, classes_name) = param_file_names(&self.tagger_name, lang)?;
        let pairs = [
            (weights_name, files.weights_json),
            (tagdict_name, files.tagdict_json),
            (classes_name, files.classes_json),
        ];

        for (file_name, content) in pairs {
            let rel_file = format!("{}/{file_name}", rel_dir.trim_end_matches('/'));
            let target = root.resolve(&rel_file)?;
            fs::write(target.as_path(), content.as_bytes()).map_err(|err| {
                NltkError::io(
                    format!(
                        "writing perceptron model file `{}`",
                        target.as_path().display()
                    ),
                    err,
                )
            })?;
        }

        Ok(dir_path)
    }

    /// Train a [`PerceptronTagger`] from `sentences` using explicit [`PerceptronTrainConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`], [`NltkError::SecurityViolation`], or
    /// [`NltkError::Domain`] if input validation, security/resource limits, or processing
    /// constraints fail.
    pub fn train(sentences: &[Vec<TaggedToken>], config: &PerceptronTrainConfig) -> Result<Self> {
        config.validate()?;
        if sentences.is_empty() {
            return Err(NltkError::invalid_argument(
                "sentences",
                "training corpus must not be empty",
            ));
        }

        let mut corpus: Vec<Vec<(String, String)>> = Vec::with_capacity(sentences.len());
        let mut counts: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
        let mut classes: BTreeSet<String> = BTreeSet::new();

        for (idx, sent) in sentences.iter().enumerate() {
            if sent.len() > config.limits.max_tag_sentence_len {
                return Err(NltkError::invalid_argument(
                    "sentences",
                    format!(
                        "training sentence {idx} length {} exceeds limit of {}",
                        sent.len(),
                        config.limits.max_tag_sentence_len
                    ),
                ));
            }
            if sent.is_empty() {
                continue;
            }
            let mut clean_sent = Vec::with_capacity(sent.len());
            for (word, tag_opt) in sent {
                let Some(tag) = tag_opt else {
                    return Err(NltkError::invalid_argument(
                        "sentences",
                        format!("unlabeled token `{word}` in perceptron training sentence {idx}"),
                    ));
                };
                *counts
                    .entry(word.clone())
                    .or_default()
                    .entry(tag.clone())
                    .or_insert(0) += 1;
                classes.insert(tag.clone());
                clean_sent.push((word.clone(), tag.clone()));
            }
            corpus.push(clean_sent);
        }

        if corpus.is_empty() || classes.is_empty() {
            return Err(NltkError::invalid_argument(
                "sentences",
                "training corpus contains zero labeled tokens",
            ));
        }
        if classes.len() > config.limits.max_labels {
            return Err(NltkError::invalid_argument(
                "max_labels",
                format!(
                    "class count {} exceeds maximum limit of {}",
                    classes.len(),
                    config.limits.max_labels
                ),
            ));
        }

        let mut tagdict: BTreeMap<String, String> = BTreeMap::new();
        for (word, tag_freqs) in counts {
            let n: usize = tag_freqs.values().sum();
            let mut best_tag: Option<(String, usize)> = None;
            for (tag, cnt) in tag_freqs {
                match &best_tag {
                    None => best_tag = Some((tag, cnt)),
                    Some((_, best_cnt)) if cnt > *best_cnt => best_tag = Some((tag, cnt)),
                    _ => {}
                }
            }
            if let Some((tag, mode)) = best_tag
                && n >= FREQUENCY_THRESHOLD
                && ((mode as f64) / (n as f64)) >= AMBIGUITY_THRESHOLD
            {
                tagdict.insert(word, tag);
            }
        }

        let mut model = AveragedPerceptron::new();
        model.set_classes(classes.clone());
        let mut rng = SplitMix64::new(config.seed);

        for _ in 0..config.nr_iter {
            for sentence in &corpus {
                let words: Vec<&str> = sentence.iter().map(|(w, _)| w.as_str()).collect();
                let mut prev = START_TOKENS[0].to_owned();
                let mut prev2 = START_TOKENS[1].to_owned();
                let context = build_context(&words);

                for (i, (word, truth)) in sentence.iter().enumerate() {
                    let guess = match tagdict.get(word) {
                        Some(fixed) => fixed.clone(),
                        None => {
                            let feats = get_features(i, word, &context, &prev, &prev2);
                            let (pred, _) = model.predict(&feats, false)?;
                            model.update(truth, &pred, &feats);
                            pred
                        }
                    };
                    prev2 = prev;
                    prev = guess;
                }
            }
            // Deterministic Fisher-Yates shuffle between epochs using SplitMix64.
            for i in (1..corpus.len()).rev() {
                let j = rng.gen_range_usize(i + 1);
                corpus.swap(i, j);
            }
        }

        model.average_weights();
        if model.weights().len() > config.limits.max_features {
            return Err(NltkError::invalid_argument(
                "max_features",
                format!(
                    "trained feature count {} exceeds limit of {}",
                    model.weights().len(),
                    config.limits.max_features
                ),
            ));
        }

        Ok(Self {
            model,
            tagdict,
            classes,
            lang: config.lang.clone(),
            tagger_name: DEFAULT_PERCEPTRON_TAGGER_NAME.to_owned(),
            limits: config.limits,
        })
    }

    /// Return the underlying [`AveragedPerceptron`] model.
    pub fn model(&self) -> &AveragedPerceptron {
        &self.model
    }

    /// Return the high-frequency unambiguous tag dictionary.
    pub fn tagdict(&self) -> &BTreeMap<String, String> {
        &self.tagdict
    }

    /// Return the ordered set of POS classes known to this tagger.
    pub fn classes(&self) -> &BTreeSet<String> {
        &self.classes
    }

    /// Return the language code configured for this tagger.
    pub fn lang(&self) -> &str {
        &self.lang
    }

    /// Normalize a token for contextual feature extraction (`!HYPHEN`, `!YEAR`, `!DIGITS`, lowercase).
    pub fn normalize(word: &str) -> String {
        if word.contains('-') && !word.starts_with('-') {
            return "!HYPHEN".to_owned();
        }
        if !word.is_empty() && word.chars().all(|c| c.is_ascii_digit()) && word.chars().count() == 4
        {
            return "!YEAR".to_owned();
        }
        if word.chars().next().is_some_and(|c| c.is_ascii_digit()) {
            return "!DIGITS".to_owned();
        }
        word.to_lowercase()
    }

    /// Tag `tokens` returning concrete `(word, tag)` pairs (using `tagdict`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn tag_tokens(&self, tokens: &[&str]) -> Result<Vec<(String, String)>> {
        self.tag_tokens_with_options(tokens, true)
    }

    /// Tag `tokens` returning concrete `(word, tag)` pairs with configurable `use_tagdict`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn tag_tokens_with_options(
        &self,
        tokens: &[&str],
        use_tagdict: bool,
    ) -> Result<Vec<(String, String)>> {
        if tokens.len() > self.limits.max_tag_sentence_len {
            return Err(NltkError::invalid_argument(
                "tokens",
                format!(
                    "sentence length {} exceeds maximum limit of {}",
                    tokens.len(),
                    self.limits.max_tag_sentence_len
                ),
            ));
        }
        let mut prev = START_TOKENS[0].to_owned();
        let mut prev2 = START_TOKENS[1].to_owned();
        let context = build_context(tokens);
        let mut output = Vec::with_capacity(tokens.len());

        for (i, &word) in tokens.iter().enumerate() {
            let tag = if use_tagdict {
                match self.tagdict.get(word) {
                    Some(t) => t.clone(),
                    None => {
                        let feats = get_features(i, word, &context, &prev, &prev2);
                        self.model.predict(&feats, false)?.0
                    }
                }
            } else {
                let feats = get_features(i, word, &context, &prev, &prev2);
                self.model.predict(&feats, false)?.0
            };
            output.push((word.to_owned(), tag.clone()));
            prev2 = prev;
            prev = tag;
        }
        Ok(output)
    }

    /// Tag `tokens` returning concrete `(word, tag, confidence)` triples.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn tag_with_conf(
        &self,
        tokens: &[&str],
        use_tagdict: bool,
    ) -> Result<Vec<(String, String, f64)>> {
        if tokens.len() > self.limits.max_tag_sentence_len {
            return Err(NltkError::invalid_argument(
                "tokens",
                format!(
                    "sentence length {} exceeds maximum limit of {}",
                    tokens.len(),
                    self.limits.max_tag_sentence_len
                ),
            ));
        }
        let mut prev = START_TOKENS[0].to_owned();
        let mut prev2 = START_TOKENS[1].to_owned();
        let context = build_context(tokens);
        let mut output = Vec::with_capacity(tokens.len());

        for (i, &word) in tokens.iter().enumerate() {
            let (tag, conf) = if use_tagdict {
                match self.tagdict.get(word) {
                    Some(t) => (t.clone(), 1.0),
                    None => {
                        let feats = get_features(i, word, &context, &prev, &prev2);
                        let (t, c) = self.model.predict(&feats, true)?;
                        (t, c.unwrap_or(0.0))
                    }
                }
            } else {
                let feats = get_features(i, word, &context, &prev, &prev2);
                let (t, c) = self.model.predict(&feats, true)?;
                (t, c.unwrap_or(0.0))
            };
            output.push((word.to_owned(), tag.clone(), conf));
            prev2 = prev;
            prev = tag;
        }
        Ok(output)
    }
}

impl TaggerI for PerceptronTagger {
    fn tag(&self, tokens: &[&str]) -> Result<Vec<TaggedToken>> {
        let tagged = self.tag_tokens(tokens)?;
        Ok(tagged.into_iter().map(|(w, t)| (w, Some(t))).collect())
    }
}

fn build_context(tokens: &[&str]) -> Vec<String> {
    let mut ctx = Vec::with_capacity(tokens.len() + 4);
    ctx.push(START_TOKENS[0].to_owned());
    ctx.push(START_TOKENS[1].to_owned());
    for &w in tokens {
        ctx.push(PerceptronTagger::normalize(w));
    }
    ctx.push(END_TOKENS[0].to_owned());
    ctx.push(END_TOKENS[1].to_owned());
    ctx
}

/// Extract NLTK's exact 14 perceptron POS features (Issue #2483 safe for empty `word`).
fn get_features(
    index: usize,
    word: &str,
    context: &[String],
    prev: &str,
    prev2: &str,
) -> BTreeMap<String, f64> {
    let i = index + START_TOKENS.len();
    let mut features: BTreeMap<String, f64> = BTreeMap::new();
    let mut add = |key: String| {
        *features.entry(key).or_insert(0.0) += 1.0;
    };

    let pref1 = word
        .chars()
        .next()
        .map_or_else(String::new, |c| c.to_string());
    add("bias".to_owned());
    add(format!("i suffix {}", last_3_chars(word)));
    add(format!("i pref1 {pref1}"));
    add(format!("i-1 tag {prev}"));
    add(format!("i-2 tag {prev2}"));
    add(format!("i tag+i-2 tag {prev} {prev2}"));
    add(format!("i word {}", context[i]));
    add(format!("i-1 tag+i word {prev} {}", context[i]));
    add(format!("i-1 word {}", context[i - 1]));
    add(format!("i-1 suffix {}", last_3_chars(&context[i - 1])));
    add(format!("i-2 word {}", context[i - 2]));
    add(format!("i+1 word {}", context[i + 1]));
    add(format!("i+1 suffix {}", last_3_chars(&context[i + 1])));
    add(format!("i+2 word {}", context[i + 2]));

    features
}

fn last_3_chars(s: &str) -> String {
    let count = s.chars().count();
    if count <= 3 {
        s.to_owned()
    } else {
        s.chars().skip(count - 3).collect()
    }
}

pub(crate) fn validate_name_component(value: &str, kind: &str) -> Result<()> {
    if value.is_empty()
        || value.trim().is_empty()
        || value.len() > MAX_NAME_COMPONENT_LEN
        || value == "."
        || value == ".."
        || value.contains("..")
        || value.contains('/')
        || value.contains('\\')
        || value.contains('\0')
        || value.chars().any(char::is_control)
    {
        return Err(NltkError::security_violation(
            SecurityErrorKind::PathTraversal,
            format!("invalid tagger {kind} `{value}`: must be a single safe filename component"),
        ));
    }
    Ok(())
}

fn param_file_names(tagger_name: &str, lang: &str) -> Result<(String, String, String)> {
    validate_name_component(tagger_name, "tagger name")?;
    validate_name_component(lang, "language code")?;
    let w = format!("{tagger_name}_{lang}.weights.json");
    let t = format!("{tagger_name}_{lang}.tagdict.json");
    let c = format!("{tagger_name}_{lang}.classes.json");
    validate_name_component(&w, "model filename")?;
    validate_name_component(&t, "model filename")?;
    validate_name_component(&c, "model filename")?;
    Ok((w, t, c))
}

fn read_utf8_resource(finder: &DataFinder, resource: &str) -> Result<String> {
    let pointer = finder.find(resource)?;
    let bytes = pointer.read_bytes(&ArchiveLimits::default())?;
    String::from_utf8(bytes).map_err(|err| {
        NltkError::serialization(
            "perceptron",
            format!("non-UTF-8 perceptron model file `{resource}`: {err}"),
        )
    })
}

fn parse_weights_json(
    input: &str,
    limits: &NlpLimits,
) -> Result<BTreeMap<String, BTreeMap<String, f64>>> {
    let root = parse_json_str(input, DEFAULT_MAX_JSON_DEPTH)?;
    let JsonValue::Object(outer) = root else {
        return Err(NltkError::domain(
            "tag",
            "perceptron weights JSON root must be an object",
        ));
    };
    if outer.len() > limits.max_features {
        return Err(NltkError::invalid_argument(
            "max_features",
            format!(
                "perceptron weights contain {} features, exceeding limit of {}",
                outer.len(),
                limits.max_features
            ),
        ));
    }
    let mut weights = BTreeMap::new();
    for (feat, val) in outer {
        let JsonValue::Object(inner) = val else {
            return Err(NltkError::domain(
                "tag",
                format!("perceptron weights entry for `{feat}` must be a class->weight object"),
            ));
        };
        let mut class_map = BTreeMap::new();
        for (cls, num) in inner {
            let w = match num {
                JsonValue::Float(f) if f.is_finite() => f,
                JsonValue::Int(i) => i as f64,
                _ => {
                    return Err(NltkError::domain(
                        "tag",
                        format!("invalid numeric weight for `{feat}` / `{cls}`"),
                    ));
                }
            };
            class_map.insert(cls, w);
        }
        weights.insert(feat, class_map);
    }
    Ok(weights)
}

fn parse_tagdict_json(input: &str, limits: &NlpLimits) -> Result<BTreeMap<String, String>> {
    let root = parse_json_str(input, DEFAULT_MAX_JSON_DEPTH)?;
    let JsonValue::Object(entries) = root else {
        return Err(NltkError::domain(
            "tag",
            "perceptron tagdict JSON root must be an object",
        ));
    };
    if entries.len() > limits.max_features {
        return Err(NltkError::invalid_argument(
            "max_features",
            format!(
                "perceptron tagdict contains {} entries, exceeding limit of {}",
                entries.len(),
                limits.max_features
            ),
        ));
    }
    let mut map = BTreeMap::new();
    for (word, val) in entries {
        let JsonValue::String(tag) = val else {
            return Err(NltkError::domain(
                "tag",
                format!("perceptron tagdict value for `{word}` must be a string"),
            ));
        };
        map.insert(word, tag);
    }
    Ok(map)
}

fn parse_classes_json(input: &str, limits: &NlpLimits) -> Result<BTreeSet<String>> {
    let root = parse_json_str(input, DEFAULT_MAX_JSON_DEPTH)?;
    let JsonValue::Array(items) = root else {
        return Err(NltkError::domain(
            "tag",
            "perceptron classes JSON root must be an array",
        ));
    };
    if items.len() > limits.max_labels {
        return Err(NltkError::invalid_argument(
            "max_labels",
            format!(
                "perceptron classes contain {} labels, exceeding limit of {}",
                items.len(),
                limits.max_labels
            ),
        ));
    }
    let mut set = BTreeSet::new();
    for item in items {
        let JsonValue::String(cls) = item else {
            return Err(NltkError::domain(
                "tag",
                "perceptron classes JSON array must contain only strings",
            ));
        };
        set.insert(cls);
    }
    Ok(set)
}
