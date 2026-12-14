//! Deterministic indexed error-driven Brill tagger trainer (`BrillTaggerTrainer`, `BrillTrainConfig`).

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound;
use std::sync::Arc;

use nltk_resf_infra::{NltkError, Result};

use crate::limits::NlpLimits;
use crate::tag::api::{TaggedToken, TaggerI};
use crate::tag::brill::{BrillTagger, BrillTrainStats};
use crate::tag::util::untag_refs;
use crate::tbl::{RuleFormat, TagRule, Template};

/// Default maximum number of rules learned by [`BrillTaggerTrainer`].
pub const DEFAULT_BRILL_MAX_RULES: usize = 200;

/// Default minimum net error reduction score required for a rule to be selected.
pub const DEFAULT_BRILL_MIN_SCORE: isize = 2;

// DD:F-2 — Use Default + builder methods for configuration structs.
// DD:DQ-16 — Provide extensible BrillTrainConfig with builder methods.
// DD:DQ-106 — Configure BrillTaggerTrainer bounds and deterministic tie-breaking.
/// Configuration parameters controlling [`BrillTaggerTrainer::train_with_config`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrillTrainConfig {
    /// Maximum number of transformation rules to learn (default `200`).
    pub max_rules: usize,
    /// Minimum net error reduction `fixed - broken` required to accept a rule (default `2`).
    pub min_score: isize,
    /// Optional minimum rule precision `fixed / (fixed + broken)` in `(0.0, 1.0]`.
    pub min_acc: Option<f64>,
    /// Adjudicate equal-score candidate rules deterministically by [`RuleFormat::Repr`] (default `true`).
    pub deterministic: bool,
    /// Resource ceilings enforced during training and on the resulting [`BrillTagger`].
    pub limits: NlpLimits,
}

impl Default for BrillTrainConfig {
    fn default() -> Self {
        Self {
            max_rules: DEFAULT_BRILL_MAX_RULES,
            min_score: DEFAULT_BRILL_MIN_SCORE,
            min_acc: None,
            deterministic: true,
            limits: NlpLimits::default(),
        }
    }
}

impl BrillTrainConfig {
    /// Create a [`BrillTrainConfig`] with default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the maximum number of learned rules.
    pub fn with_max_rules(mut self, max_rules: usize) -> Self {
        self.max_rules = max_rules;
        self
    }

    /// Override the minimum net error reduction score.
    pub fn with_min_score(mut self, min_score: isize) -> Self {
        self.min_score = min_score;
        self
    }

    /// Override the minimum rule accuracy threshold (`fixed / (fixed + broken)`).
    pub fn with_min_acc(mut self, min_acc: Option<f64>) -> Self {
        self.min_acc = min_acc;
        self
    }

    /// Set whether equal-score rules are ordered deterministically by [`RuleFormat::Repr`].
    pub fn with_deterministic(mut self, deterministic: bool) -> Self {
        self.deterministic = deterministic;
        self
    }

    /// Override the [`NlpLimits`] enforced during training.
    pub fn with_limits(mut self, limits: NlpLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Validate all configuration parameters against [`NlpLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn validate(&self) -> Result<()> {
        self.limits.validate()?;
        if self.max_rules > self.limits.max_rules {
            return Err(NltkError::invalid_argument(
                "max_rules",
                format!(
                    "max_rules {} exceeds NlpLimits::max_rules {}",
                    self.max_rules, self.limits.max_rules
                ),
            ));
        }
        if self.min_score <= 0 {
            return Err(NltkError::invalid_argument(
                "min_score",
                "min_score must be strictly positive",
            ));
        }
        if let Some(acc) = self.min_acc
            && (!acc.is_finite() || acc <= 0.0 || acc > 1.0)
        {
            return Err(NltkError::invalid_argument(
                "min_acc",
                "min_acc must be a finite number in (0.0, 1.0]",
            ));
        }
        Ok(())
    }
}

// DD:F-3 — Pure deterministic error-driven Brill trainer with zero stdout side effects.
// DD:DQ-106 — Implement BrillTaggerTrainer assigning deterministic IDs to unassigned templates.
/// Trainer that induces a [`BrillTagger`] using the indexed error-driven TBL algorithm.
#[derive(Clone)]
pub struct BrillTaggerTrainer {
    initial_tagger: Arc<dyn TaggerI>,
    templates: Vec<Template>,
    config: BrillTrainConfig,
}

impl BrillTaggerTrainer {
    /// Construct a [`BrillTaggerTrainer`] with default [`BrillTrainConfig`].
    ///
    /// Templates with an empty `id` are deterministically assigned 0-based 3-digit identifiers
    /// (`"000"`, `"001"`, ...).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(initial_tagger: Arc<dyn TaggerI>, templates: Vec<Template>) -> Result<Self> {
        Self::with_config(initial_tagger, templates, BrillTrainConfig::default())
    }

    /// Construct a [`BrillTaggerTrainer`] with explicit [`BrillTrainConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_config(
        initial_tagger: Arc<dyn TaggerI>,
        templates: Vec<Template>,
        config: BrillTrainConfig,
    ) -> Result<Self> {
        config.validate()?;
        if templates.is_empty() {
            return Err(NltkError::invalid_argument(
                "templates",
                "BrillTaggerTrainer requires at least one template",
            ));
        }
        if templates.len() > config.limits.max_templates {
            return Err(NltkError::invalid_argument(
                "templates",
                format!(
                    "template count {} exceeds maximum limit of {}",
                    templates.len(),
                    config.limits.max_templates
                ),
            ));
        }
        let assigned: Vec<Template> = templates
            .into_iter()
            .enumerate()
            .map(|(idx, tpl)| {
                if tpl.id().is_empty() {
                    tpl.with_assigned_id(format!("{idx:03}"))
                } else {
                    tpl
                }
            })
            .collect();
        Ok(Self {
            initial_tagger,
            templates: assigned,
            config,
        })
    }

    /// Train a [`BrillTagger`] on `train_sents` using the trainer's configured [`BrillTrainConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn train(&self, train_sents: &[Vec<TaggedToken>]) -> Result<BrillTagger> {
        self.train_with_config(train_sents, &self.config)
    }

    /// Train a [`BrillTagger`] on `train_sents` using an explicit `config`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn train_with_config(
        &self,
        train_sents: &[Vec<TaggedToken>],
        config: &BrillTrainConfig,
    ) -> Result<BrillTagger> {
        config.validate()?;
        if self.templates.len() > config.limits.max_templates {
            return Err(NltkError::invalid_argument(
                "templates",
                format!(
                    "template count {} exceeds maximum limit of {}",
                    self.templates.len(),
                    config.limits.max_templates
                ),
            ));
        }
        if train_sents.is_empty() {
            return Err(NltkError::invalid_argument(
                "train_sents",
                "training corpus must not be empty",
            ));
        }

        let mut test_sents: Vec<Vec<TaggedToken>> = Vec::with_capacity(train_sents.len());
        let mut token_count = 0usize;
        for (idx, sent) in train_sents.iter().enumerate() {
            if sent.len() > config.limits.max_tag_sentence_len {
                return Err(NltkError::invalid_argument(
                    "train_sents",
                    format!(
                        "training sentence {idx} length {} exceeds limit of {}",
                        sent.len(),
                        config.limits.max_tag_sentence_len
                    ),
                ));
            }
            token_count += sent.len();
            let words = untag_refs(sent);
            let tagged = self.initial_tagger.tag(&words)?;
            if tagged.len() != sent.len() {
                return Err(NltkError::domain(
                    "tag",
                    format!(
                        "initial tagger returned {} tokens for sentence {idx} of length {}",
                        tagged.len(),
                        sent.len()
                    ),
                ));
            }
            test_sents.push(tagged);
        }
        if token_count == 0 {
            return Err(NltkError::invalid_argument(
                "train_sents",
                "training corpus contains zero tokens",
            ));
        }

        let initial_errors: usize = test_sents
            .iter()
            .zip(train_sents.iter())
            .map(|(ts, gs)| {
                ts.iter()
                    .zip(gs.iter())
                    .filter(|((_, tt), (_, gt))| tt != gt)
                    .count()
            })
            .sum();
        let initial_acc = 1.0 - (initial_errors as f64) / (token_count as f64);

        let mut state = FastBrillState::init(&self.templates, train_sents, &test_sents);
        let mut learned_rules: Vec<TagRule> = Vec::new();
        let mut rule_scores: Vec<isize> = Vec::new();

        while learned_rules.len() < config.max_rules {
            let Some(best_rule) = state.best_rule(
                train_sents,
                &test_sents,
                config.min_score,
                config.min_acc,
                config.deterministic,
            ) else {
                break;
            };
            let score = state.rule_scores.get(&best_rule).copied().unwrap_or(0);
            learned_rules.push(best_rule.clone());
            rule_scores.push(score);

            state.apply_rule(&best_rule, &mut test_sents);
            state.update_tag_positions(&best_rule);
            state.update_rules(&self.templates, &best_rule, train_sents, &test_sents);
        }

        let score_sum: isize = rule_scores.iter().sum();
        let final_errors = (initial_errors as isize).saturating_sub(score_sum).max(0) as usize;
        let final_acc = 1.0 - (final_errors as f64) / (token_count as f64);

        let stats = BrillTrainStats {
            token_count,
            sequence_count: train_sents.len(),
            template_count: self.templates.len(),
            min_score: config.min_score,
            min_acc: config.min_acc,
            initial_errors,
            initial_acc,
            final_errors,
            final_acc,
            rule_scores,
        };
        BrillTagger::with_limits(
            Arc::clone(&self.initial_tagger),
            learned_rules,
            self.templates.clone(),
            Some(stats),
            config.limits,
        )
    }
}

/// Internal index state for the indexed error-driven Brill TBL training algorithm.
struct FastBrillState {
    tag_positions: BTreeMap<Option<String>, BTreeSet<(usize, usize)>>,
    rules_by_position: BTreeMap<(usize, usize), BTreeSet<TagRule>>,
    positions_by_rule: BTreeMap<TagRule, BTreeMap<(usize, usize), i8>>,
    rules_by_score: BTreeMap<isize, BTreeSet<TagRule>>,
    rule_scores: BTreeMap<TagRule, isize>,
    first_unknown_position: BTreeMap<TagRule, (usize, usize)>,
}

impl FastBrillState {
    fn init(
        templates: &[Template],
        train_sents: &[Vec<TaggedToken>],
        test_sents: &[Vec<TaggedToken>],
    ) -> Self {
        let mut state = Self {
            tag_positions: BTreeMap::new(),
            rules_by_position: BTreeMap::new(),
            positions_by_rule: BTreeMap::new(),
            rules_by_score: BTreeMap::new(),
            rule_scores: BTreeMap::new(),
            first_unknown_position: BTreeMap::new(),
        };

        for (sentnum, sent) in test_sents.iter().enumerate() {
            for (wordnum, (_, tag)) in sent.iter().enumerate() {
                state
                    .tag_positions
                    .entry(tag.clone())
                    .or_default()
                    .insert((sentnum, wordnum));

                let correct_tag = &train_sents[sentnum][wordnum].1;
                if tag != correct_tag {
                    for template in templates {
                        for rule in template.applicable_rules(sent, wordnum, correct_tag.as_deref())
                        {
                            state.update_rule_applies(rule, sentnum, wordnum, train_sents);
                        }
                    }
                }
            }
        }
        state
    }

    fn update_rule_applies(
        &mut self,
        rule: TagRule,
        sentnum: usize,
        wordnum: usize,
        train_sents: &[Vec<TaggedToken>],
    ) {
        let pos = (sentnum, wordnum);
        if self
            .positions_by_rule
            .get(&rule)
            .is_some_and(|map| map.contains_key(&pos))
        {
            return;
        }

        let correct_tag = &train_sents[sentnum][wordnum].1;
        let effect: i8 = if &rule.replacement_tag == correct_tag {
            1
        } else if &rule.original_tag == correct_tag {
            -1
        } else {
            0
        };

        self.positions_by_rule
            .entry(rule.clone())
            .or_default()
            .insert(pos, effect);
        self.rules_by_position
            .entry(pos)
            .or_default()
            .insert(rule.clone());

        let old_score = self.rule_scores.get(&rule).copied();
        let new_score = old_score.unwrap_or(0) + isize::from(effect);
        self.rule_scores.insert(rule.clone(), new_score);

        if let Some(prev) = old_score
            && let Some(bucket) = self.rules_by_score.get_mut(&prev)
        {
            bucket.remove(&rule);
            if bucket.is_empty() {
                self.rules_by_score.remove(&prev);
            }
        }
        self.rules_by_score
            .entry(new_score)
            .or_default()
            .insert(rule);
    }

    fn update_rule_not_applies(&mut self, rule: &TagRule, sentnum: usize, wordnum: usize) {
        let pos = (sentnum, wordnum);
        let Some(effect) = self
            .positions_by_rule
            .get_mut(rule)
            .and_then(|map| map.remove(&pos))
        else {
            return;
        };

        if let Some(pos_rules) = self.rules_by_position.get_mut(&pos) {
            pos_rules.remove(rule);
        }

        let old_score = self.rule_scores.get(rule).copied().unwrap_or(0);
        let new_score = old_score - isize::from(effect);
        self.rule_scores.insert(rule.clone(), new_score);

        if let Some(bucket) = self.rules_by_score.get_mut(&old_score) {
            bucket.remove(rule);
            if bucket.is_empty() {
                self.rules_by_score.remove(&old_score);
            }
        }
        self.rules_by_score
            .entry(new_score)
            .or_default()
            .insert(rule.clone());
    }

    fn best_rule(
        &mut self,
        train_sents: &[Vec<TaggedToken>],
        test_sents: &[Vec<TaggedToken>],
        min_score: isize,
        min_acc: Option<f64>,
        deterministic: bool,
    ) -> Option<TagRule> {
        let mut upper = Bound::Unbounded;
        loop {
            let (&max_score, bucket) = self
                .rules_by_score
                .range((Bound::Unbounded, upper))
                .next_back()?;
            if max_score < min_score || max_score <= 0 {
                return None;
            }

            let mut candidates: Vec<TagRule> = bucket.iter().cloned().collect();
            if deterministic {
                candidates.sort_by_key(|r| r.format(RuleFormat::Repr));
            }

            for rule in candidates {
                let start_pos = self
                    .first_unknown_position
                    .get(&rule)
                    .copied()
                    .unwrap_or((0, 0));
                let scan_positions: Vec<(usize, usize)> =
                    match self.tag_positions.get(&rule.original_tag) {
                        Some(set) => set
                            .range((Bound::Included(start_pos), Bound::Unbounded))
                            .copied()
                            .collect(),
                        None => Vec::new(),
                    };

                for (sentnum, wordnum) in scan_positions {
                    if rule.applies(&test_sents[sentnum], wordnum) {
                        self.update_rule_applies(rule.clone(), sentnum, wordnum, train_sents);
                        let current_score = self.rule_scores.get(&rule).copied().unwrap_or(0);
                        if current_score < max_score {
                            self.first_unknown_position
                                .insert(rule.clone(), (sentnum, wordnum + 1));
                            break;
                        }
                    }
                }

                let final_score = self.rule_scores.get(&rule).copied().unwrap_or(0);
                if final_score == max_score {
                    self.first_unknown_position
                        .insert(rule.clone(), (train_sents.len() + 1, 0));
                    match min_acc {
                        None => return Some(rule),
                        Some(threshold) => {
                            let mut fixed = 0usize;
                            let mut broken = 0usize;
                            if let Some(effects) = self.positions_by_rule.get(&rule) {
                                for &eff in effects.values() {
                                    if eff == 1 {
                                        fixed += 1;
                                    } else if eff == -1 {
                                        broken += 1;
                                    }
                                }
                            }
                            let denom = fixed + broken;
                            if denom > 0 && ((fixed as f64) / (denom as f64)) >= threshold {
                                return Some(rule);
                            }
                        }
                    }
                }
            }

            if self
                .rules_by_score
                .get(&max_score)
                .is_some_and(BTreeSet::is_empty)
            {
                self.rules_by_score.remove(&max_score);
            }
            upper = Bound::Excluded(max_score);
        }
    }

    fn apply_rule(&self, rule: &TagRule, test_sents: &mut [Vec<TaggedToken>]) {
        let Some(pos_map) = self.positions_by_rule.get(rule) else {
            return;
        };
        for &(sentnum, wordnum) in pos_map.keys() {
            if let Some(tok) = test_sents.get_mut(sentnum).and_then(|s| s.get_mut(wordnum)) {
                tok.1 = rule.replacement_tag.clone();
            }
        }
    }

    fn update_tag_positions(&mut self, rule: &TagRule) {
        let positions: Vec<(usize, usize)> = match self.positions_by_rule.get(rule) {
            Some(map) => map.keys().copied().collect(),
            None => return,
        };
        if let Some(orig_set) = self.tag_positions.get_mut(&rule.original_tag) {
            for pos in &positions {
                orig_set.remove(pos);
            }
        }
        let repl_set = self
            .tag_positions
            .entry(rule.replacement_tag.clone())
            .or_default();
        for pos in positions {
            repl_set.insert(pos);
        }
    }

    fn update_rules(
        &mut self,
        templates: &[Template],
        rule: &TagRule,
        train_sents: &[Vec<TaggedToken>],
        test_sents: &[Vec<TaggedToken>],
    ) {
        let mut neighbors: BTreeSet<(usize, usize)> = BTreeSet::new();
        if let Some(pos_map) = self.positions_by_rule.get(rule) {
            for &(sentnum, wordnum) in pos_map.keys() {
                let seq_len = test_sents[sentnum].len();
                for tpl in templates {
                    for idx in tpl.get_neighborhood(seq_len, wordnum) {
                        neighbors.insert((sentnum, idx));
                    }
                }
            }
        }

        let scanned_rules: Vec<(TagRule, (usize, usize))> = self
            .first_unknown_position
            .iter()
            .map(|(r, &pos)| (r.clone(), pos))
            .collect();

        for (sentnum, wordnum) in neighbors {
            let test_sent = &test_sents[sentnum];
            let correct_tag = &train_sents[sentnum][wordnum].1;

            let mut old_rules: BTreeSet<TagRule> = self
                .rules_by_position
                .get(&(sentnum, wordnum))
                .cloned()
                .unwrap_or_else(BTreeSet::new);

            let to_check: Vec<TagRule> = old_rules.iter().cloned().collect();
            for old_rule in to_check {
                if !old_rule.applies(test_sent, wordnum) {
                    self.update_rule_not_applies(&old_rule, sentnum, wordnum);
                }
            }

            for tpl in templates {
                for new_rule in tpl.applicable_rules(test_sent, wordnum, correct_tag.as_deref()) {
                    if !old_rules.contains(&new_rule) {
                        old_rules.insert(new_rule.clone());
                        self.update_rule_applies(new_rule, sentnum, wordnum, train_sents);
                    }
                }
            }

            for (candidate, unk_pos) in &scanned_rules {
                if *unk_pos > (sentnum, wordnum)
                    && !old_rules.contains(candidate)
                    && candidate.applies(test_sent, wordnum)
                {
                    old_rules.insert(candidate.clone());
                    self.update_rule_applies(candidate.clone(), sentnum, wordnum, train_sents);
                }
            }
        }
    }
}
