//! Brill transformational rule-based POS tagger and built-in template presets.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::Arc;

use nltk_resf_infra::{NltkError, Result};

use crate::limits::NlpLimits;
use crate::tag::api::{TaggedToken, TaggerI};
use crate::tbl::{Feature, FeatureKind, TagRule, Template};

fn preset_templates(defs: &[&[(FeatureKind, &[isize])]]) -> Vec<Template> {
    defs.iter()
        .enumerate()
        .map(|(idx, feat_specs)| {
            let features = feat_specs
                .iter()
                .map(|&(kind, positions)| Feature {
                    kind,
                    positions: positions.to_vec(),
                    end: None,
                })
                .collect();
            Template {
                id: format!("{idx:03}"),
                features,
            }
        })
        .collect()
}

// DD:DQ-106 — Provide NLTK's 4 built-in Brill template presets with deterministic IDs.
/// Return the 18 templates from NLTK's original Brill demo (`nltk.tag.brill.nltkdemo18`).
pub fn nltkdemo18() -> Vec<Template> {
    use FeatureKind::{Pos, Word};
    preset_templates(&[
        &[(Pos, &[-1])],
        &[(Pos, &[1])],
        &[(Pos, &[-2])],
        &[(Pos, &[2])],
        &[(Pos, &[-2, -1])],
        &[(Pos, &[1, 2])],
        &[(Pos, &[-3, -2, -1])],
        &[(Pos, &[1, 2, 3])],
        &[(Pos, &[-1]), (Pos, &[1])],
        &[(Word, &[-1])],
        &[(Word, &[1])],
        &[(Word, &[-2])],
        &[(Word, &[2])],
        &[(Word, &[-2, -1])],
        &[(Word, &[1, 2])],
        &[(Word, &[-3, -2, -1])],
        &[(Word, &[1, 2, 3])],
        &[(Word, &[-1]), (Word, &[1])],
    ])
}

/// Return the 23 templates from `nltk.tag.brill.nltkdemo18plus` (18 base + 5 multi-feature).
pub fn nltkdemo18plus() -> Vec<Template> {
    use FeatureKind::{Pos, Word};
    let mut templates = nltkdemo18();
    let extras: &[&[(FeatureKind, &[isize])]] = &[
        &[(Word, &[-1]), (Pos, &[1])],
        &[(Pos, &[-1]), (Word, &[1])],
        &[(Word, &[-1]), (Word, &[0]), (Pos, &[1])],
        &[(Pos, &[-1]), (Word, &[0]), (Word, &[1])],
        &[(Pos, &[-1]), (Word, &[0]), (Pos, &[1])],
    ];
    let offset = templates.len();
    for (idx, feat_specs) in extras.iter().enumerate() {
        let features = feat_specs
            .iter()
            .map(|&(kind, positions)| Feature {
                kind,
                positions: positions.to_vec(),
                end: None,
            })
            .collect();
        templates.push(Template {
            id: format!("{:03}", offset + idx),
            features,
        });
    }
    templates
}

/// Return the 37 templates from the fnTBL POS tagging distribution (`nltk.tag.brill.fntbl37`).
pub fn fntbl37() -> Vec<Template> {
    use FeatureKind::{Pos, Word};
    preset_templates(&[
        &[(Word, &[0]), (Word, &[1]), (Word, &[2])],
        &[(Word, &[-1]), (Word, &[0]), (Word, &[1])],
        &[(Word, &[0]), (Word, &[-1])],
        &[(Word, &[0]), (Word, &[1])],
        &[(Word, &[0]), (Word, &[2])],
        &[(Word, &[0]), (Word, &[-2])],
        &[(Word, &[1, 2])],
        &[(Word, &[-2, -1])],
        &[(Word, &[1, 2, 3])],
        &[(Word, &[-3, -2, -1])],
        &[(Word, &[0]), (Pos, &[2])],
        &[(Word, &[0]), (Pos, &[-2])],
        &[(Word, &[0]), (Pos, &[1])],
        &[(Word, &[0]), (Pos, &[-1])],
        &[(Word, &[0])],
        &[(Word, &[-2])],
        &[(Word, &[2])],
        &[(Word, &[1])],
        &[(Word, &[-1])],
        &[(Pos, &[-1]), (Pos, &[1])],
        &[(Pos, &[1]), (Pos, &[2])],
        &[(Pos, &[-1]), (Pos, &[-2])],
        &[(Pos, &[1])],
        &[(Pos, &[-1])],
        &[(Pos, &[-2])],
        &[(Pos, &[2])],
        &[(Pos, &[1, 2, 3])],
        &[(Pos, &[1, 2])],
        &[(Pos, &[-3, -2, -1])],
        &[(Pos, &[-2, -1])],
        &[(Pos, &[1]), (Word, &[0]), (Word, &[1])],
        &[(Pos, &[1]), (Word, &[0]), (Word, &[-1])],
        &[(Pos, &[-1]), (Word, &[-1]), (Word, &[0])],
        &[(Pos, &[-1]), (Word, &[0]), (Word, &[1])],
        &[(Pos, &[-2]), (Pos, &[-1])],
        &[(Pos, &[1]), (Pos, &[2])],
        &[(Pos, &[1]), (Pos, &[2]), (Word, &[1])],
    ])
}

/// Return the 24 templates from Brill (1995) (`nltk.tag.brill.brill24`).
pub fn brill24() -> Vec<Template> {
    use FeatureKind::{Pos, Word};
    preset_templates(&[
        &[(Pos, &[-1])],
        &[(Pos, &[1])],
        &[(Pos, &[-2])],
        &[(Pos, &[2])],
        &[(Pos, &[-2, -1])],
        &[(Pos, &[1, 2])],
        &[(Pos, &[-3, -2, -1])],
        &[(Pos, &[1, 2, 3])],
        &[(Pos, &[-1]), (Pos, &[1])],
        &[(Pos, &[-2]), (Pos, &[-1])],
        &[(Pos, &[1]), (Pos, &[2])],
        &[(Word, &[-1])],
        &[(Word, &[1])],
        &[(Word, &[-2])],
        &[(Word, &[2])],
        &[(Word, &[-2, -1])],
        &[(Word, &[1, 2])],
        &[(Word, &[-1, 0])],
        &[(Word, &[0, 1])],
        &[(Word, &[0])],
        &[(Word, &[-1]), (Pos, &[-1])],
        &[(Word, &[1]), (Pos, &[1])],
        &[(Word, &[0]), (Word, &[-1]), (Pos, &[-1])],
        &[(Word, &[0]), (Word, &[1]), (Pos, &[1])],
    ])
}

// DD:DQ-106 — Capture structured Brill training and incremental test statistics without global state.
/// Statistics collected during Brill training or [`BrillTagger::batch_tag_incremental`].
#[derive(Debug, Clone, PartialEq)]
pub struct BrillTrainStats {
    /// Total token count in the corpus.
    pub token_count: usize,
    /// Total sentence count in the corpus.
    pub sequence_count: usize,
    /// Number of templates available during training (0 for test statistics).
    pub template_count: usize,
    /// Minimum net score threshold used during training.
    pub min_score: isize,
    /// Optional minimum rule accuracy threshold used during training.
    pub min_acc: Option<f64>,
    /// Number of initial tagger errors before applying Brill rules.
    pub initial_errors: usize,
    /// Initial tagger accuracy (`1.0 - initial_errors / token_count`).
    pub initial_acc: f64,
    /// Number of errors remaining after applying all rules.
    pub final_errors: usize,
    /// Final accuracy (`1.0 - final_errors / token_count`).
    pub final_acc: f64,
    /// Net error reduction achieved by each learned rule in order.
    pub rule_scores: Vec<isize>,
}

// DD:F-3 — Thread-safe Send + Sync BrillTagger with zero stdout side effects.
// DD:DQ-106 — Implement BrillTagger over initial TaggerI and ordered Vec<TagRule>.
/// Brill transformational rule-based POS tagger.
#[derive(Clone)]
pub struct BrillTagger {
    initial_tagger: Arc<dyn TaggerI>,
    rules: Vec<TagRule>,
    templates: Vec<Template>,
    train_stats: Option<BrillTrainStats>,
    limits: NlpLimits,
}

impl BrillTagger {
    /// Construct a [`BrillTagger`] from an `initial_tagger` and ordered transformation `rules`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(initial_tagger: Arc<dyn TaggerI>, rules: Vec<TagRule>) -> Result<Self> {
        Self::with_limits(
            initial_tagger,
            rules,
            Vec::new(),
            None,
            NlpLimits::default(),
        )
    }

    /// Construct a [`BrillTagger`] carrying template metadata, optional training statistics, and
    /// explicit [`NlpLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_limits(
        initial_tagger: Arc<dyn TaggerI>,
        rules: Vec<TagRule>,
        templates: Vec<Template>,
        train_stats: Option<BrillTrainStats>,
        limits: NlpLimits,
    ) -> Result<Self> {
        limits.validate()?;
        if rules.len() > limits.max_rules {
            return Err(NltkError::invalid_argument(
                "rules",
                format!(
                    "rule count {} exceeds maximum limit of {}",
                    rules.len(),
                    limits.max_rules
                ),
            ));
        }
        if templates.len() > limits.max_templates {
            return Err(NltkError::invalid_argument(
                "templates",
                format!(
                    "template count {} exceeds maximum limit of {}",
                    templates.len(),
                    limits.max_templates
                ),
            ));
        }
        Ok(Self {
            initial_tagger,
            rules,
            templates,
            train_stats,
            limits,
        })
    }

    /// Return the ordered slice of transformation rules.
    pub fn rules(&self) -> &[TagRule] {
        &self.rules
    }

    /// Return the templates associated with this tagger, if recorded during training.
    pub fn templates(&self) -> &[Template] {
        &self.templates
    }

    /// Return training statistics collected by [`crate::tag::BrillTaggerTrainer`], if present.
    pub fn train_stats(&self) -> Option<&BrillTrainStats> {
        self.train_stats.as_ref()
    }

    /// Tag `sequences` incrementally rule-by-rule against `gold` to compute per-rule test scores.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn batch_tag_incremental(
        &self,
        sequences: &[&[&str]],
        gold: &[Vec<TaggedToken>],
    ) -> Result<(Vec<Vec<TaggedToken>>, BrillTrainStats)> {
        if sequences.len() != gold.len() {
            return Err(NltkError::invalid_argument(
                "gold",
                format!(
                    "sequence count {} does not match gold sentence count {}",
                    sequences.len(),
                    gold.len()
                ),
            ));
        }
        let mut tagged_sents: Vec<Vec<TaggedToken>> = Vec::with_capacity(sequences.len());
        let mut token_count = 0usize;
        for (idx, (&seq, g_sent)) in sequences.iter().zip(gold.iter()).enumerate() {
            if seq.len() != g_sent.len() {
                return Err(NltkError::invalid_argument(
                    "gold",
                    format!(
                        "token count mismatch at sentence {idx}: input has {}, gold has {}",
                        seq.len(),
                        g_sent.len()
                    ),
                ));
            }
            if seq.len() > self.limits.max_tag_sentence_len {
                return Err(NltkError::invalid_argument(
                    "sequences",
                    format!(
                        "sentence {idx} length {} exceeds limit of {}",
                        seq.len(),
                        self.limits.max_tag_sentence_len
                    ),
                ));
            }
            token_count += seq.len();
            tagged_sents.push(self.initial_tagger.tag(seq)?);
        }

        let initial_errors = count_errors(&tagged_sents, gold);
        let initial_acc = if token_count == 0 {
            1.0
        } else {
            1.0 - (initial_errors as f64) / (token_count as f64)
        };

        let mut errors = Vec::with_capacity(self.rules.len() + 1);
        errors.push(initial_errors);
        for rule in &self.rules {
            for sent in &mut tagged_sents {
                let _ = rule.apply(sent, None);
            }
            errors.push(count_errors(&tagged_sents, gold));
        }

        let rule_scores: Vec<isize> = errors
            .windows(2)
            .map(|w| (w[0] as isize) - (w[1] as isize))
            .collect();
        let final_errors = *errors.last().unwrap_or(&initial_errors);
        let final_acc = if token_count == 0 {
            1.0
        } else {
            1.0 - (final_errors as f64) / (token_count as f64)
        };

        let stats = BrillTrainStats {
            token_count,
            sequence_count: sequences.len(),
            template_count: self.templates.len(),
            min_score: 0,
            min_acc: None,
            initial_errors,
            initial_acc,
            final_errors,
            final_acc,
            rule_scores,
        };
        Ok((tagged_sents, stats))
    }

    /// Format template efficiency statistics as a deterministic string (no stdout side effects).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn format_template_statistics(
        &self,
        test_stats: Option<&BrillTrainStats>,
        include_unused: bool,
    ) -> Result<String> {
        let Some(train_stats) = &self.train_stats else {
            return Err(NltkError::domain(
                "tag",
                "BrillTagger has no recorded training statistics",
            ));
        };
        if train_stats.rule_scores.len() != self.rules.len() {
            return Err(NltkError::domain(
                "tag",
                format!(
                    "corrupt statistics: {} train scores for {} rules",
                    train_stats.rule_scores.len(),
                    self.rules.len()
                ),
            ));
        }

        let mut template_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut weighted_train: BTreeMap<String, isize> = BTreeMap::new();
        for (rule, &score) in self.rules.iter().zip(train_stats.rule_scores.iter()) {
            *template_counts.entry(rule.template_id.clone()).or_insert(0) += 1;
            *weighted_train.entry(rule.template_id.clone()).or_insert(0) += score;
        }
        let tot_train: isize = train_stats.rule_scores.iter().sum();

        let template_lookup: BTreeMap<&str, &Template> =
            self.templates.iter().map(|tpl| (tpl.id(), tpl)).collect();

        let mut out = String::new();
        if let Some(t_stats) = test_stats {
            if t_stats.rule_scores.len() != self.rules.len() {
                return Err(NltkError::domain(
                    "tag",
                    format!(
                        "corrupt test statistics: {} test scores for {} rules",
                        t_stats.rule_scores.len(),
                        self.rules.len()
                    ),
                ));
            }
            let mut weighted_test: BTreeMap<String, isize> = BTreeMap::new();
            for (rule, &score) in self.rules.iter().zip(t_stats.rule_scores.iter()) {
                *weighted_test.entry(rule.template_id.clone()).or_insert(0) += score;
            }
            let tot_test: isize = t_stats.rule_scores.iter().sum();

            let _ = writeln!(
                out,
                "TEMPLATE STATISTICS (TEST AND TRAIN) ({} templates, {} rules)",
                template_counts.len(),
                self.rules.len()
            );
            let _ = writeln!(
                out,
                "TEST  ({:7} tokens) initial {:5} {:.4} final: {:5} {:.4}",
                t_stats.token_count,
                t_stats.initial_errors,
                t_stats.initial_acc,
                t_stats.final_errors,
                t_stats.final_acc
            );
            let _ = writeln!(
                out,
                "TRAIN ({:7} tokens) initial {:5} {:.4} final: {:5} {:.4}",
                train_stats.token_count,
                train_stats.initial_errors,
                train_stats.initial_acc,
                train_stats.final_errors,
                train_stats.final_acc
            );
            let head = "#ID | Score (test) | Score (train) |  #Rules     | Template";
            let _ = writeln!(out, "{head}\n{}", "-".repeat(head.len()));

            let mut ranked: Vec<(String, isize)> = weighted_test.into_iter().collect();
            ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
            for (tid, test_score) in ranked {
                let train_score = weighted_train.get(&tid).copied().unwrap_or(0);
                let rule_cnt = template_counts.get(&tid).copied().unwrap_or(0);
                let test_frac = safe_ratio(test_score as f64, tot_test as f64);
                let train_frac = safe_ratio(train_score as f64, tot_train as f64);
                let rule_frac = safe_ratio(rule_cnt as f64, self.rules.len() as f64);
                let tpl_str = template_lookup
                    .get(tid.as_str())
                    .map(|t| t.to_string())
                    .unwrap_or_else(|| tid.clone());
                let _ = writeln!(
                    out,
                    "{tid} |{test_score:5}  {test_frac:6.3} |  {train_score:4}   {train_frac:.3} |{rule_cnt:4}   {rule_frac:.3} | {tpl_str}"
                );
            }
        } else {
            let _ = writeln!(
                out,
                "TEMPLATE STATISTICS (TRAIN)  {} templates, {} rules)",
                template_counts.len(),
                self.rules.len()
            );
            let _ = writeln!(
                out,
                "TRAIN ({:7} tokens) initial {:5} {:.4} final: {:5} {:.4}",
                train_stats.token_count,
                train_stats.initial_errors,
                train_stats.initial_acc,
                train_stats.final_errors,
                train_stats.final_acc
            );
            let head = "#ID | Score (train) |  #Rules     | Template";
            let _ = writeln!(out, "{head}\n{}", "-".repeat(head.len()));

            let mut ranked: Vec<(String, isize)> = weighted_train.into_iter().collect();
            ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
            for (tid, train_score) in ranked {
                let rule_cnt = template_counts.get(&tid).copied().unwrap_or(0);
                let train_frac = safe_ratio(train_score as f64, tot_train as f64);
                let rule_frac = safe_ratio(rule_cnt as f64, self.rules.len() as f64);
                let tpl_str = template_lookup
                    .get(tid.as_str())
                    .map(|t| t.to_string())
                    .unwrap_or_else(|| tid.clone());
                let _ = writeln!(
                    out,
                    "{tid} | {train_score:5}   {train_frac:5.3} |{rule_cnt:4}   {rule_frac:.3} | {tpl_str}"
                );
            }
        }

        if include_unused {
            let used: BTreeSet<&str> = self.rules.iter().map(|r| r.template_id()).collect();
            let unused: Vec<&Template> = self
                .templates
                .iter()
                .filter(|tpl| !used.contains(tpl.id()))
                .collect();
            let _ = writeln!(out, "\nUNUSED TEMPLATES ({})", unused.len());
            for tpl in unused {
                let _ = writeln!(out, "{} {tpl}", tpl.id());
            }
        }
        Ok(out)
    }
}

impl TaggerI for BrillTagger {
    fn tag(&self, tokens: &[&str]) -> Result<Vec<TaggedToken>> {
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
        let mut tagged = self.initial_tagger.tag(tokens)?;
        let mut tag_to_positions: BTreeMap<Option<String>, BTreeSet<usize>> = BTreeMap::new();
        for (i, (_, tag)) in tagged.iter().enumerate() {
            tag_to_positions.entry(tag.clone()).or_default().insert(i);
        }

        for rule in &self.rules {
            let positions: Vec<usize> = match tag_to_positions.get(&rule.original_tag) {
                Some(set) => set.iter().copied().collect(),
                None => continue,
            };
            let changed = rule.apply(&mut tagged, Some(&positions));
            if !changed.is_empty() {
                if let Some(orig_set) = tag_to_positions.get_mut(&rule.original_tag) {
                    for &idx in &changed {
                        orig_set.remove(&idx);
                    }
                }
                let repl_set = tag_to_positions
                    .entry(rule.replacement_tag.clone())
                    .or_default();
                for idx in changed {
                    repl_set.insert(idx);
                }
            }
        }

        Ok(tagged)
    }
}

fn count_errors(predicted: &[Vec<TaggedToken>], gold: &[Vec<TaggedToken>]) -> usize {
    predicted
        .iter()
        .zip(gold.iter())
        .map(|(ps, gs)| {
            ps.iter()
                .zip(gs.iter())
                .filter(|((_, pt), (_, gt))| pt != gt)
                .count()
        })
        .sum()
}

fn safe_ratio(numer: f64, denom: f64) -> f64 {
    if denom == 0.0 { 0.0 } else { numer / denom }
}
