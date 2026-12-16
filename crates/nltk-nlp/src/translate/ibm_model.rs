//! Shared core types, probability tables, hill-climbing, and alignment sampling for IBM Models 1–5.

use std::collections::{BTreeMap, BTreeSet};

use nltk_resf_infra::{NltkError, Result};

use crate::limits::NlpLimits;
use crate::translate::api::{AlignedSent, Alignment};

// DD:DQ-115 — Expose IBMModel minimum probability floor matching NLTK (1.0e-12).
/// Minimum probability clamp applied in IBM Models 1–5 to prevent underflow and division by zero.
pub const IBM_MIN_PROB: f64 = 1.0e-12;

/// Default number of EM iterations used by [`IbmTrainConfig`].
pub const DEFAULT_IBM_ITERATIONS: usize = 5;

// DD:F-2 — Provide Default + builder training configuration for IBM alignment models.
// DD:DQ-115 — Configure IBM EM iterations and NlpLimits uniformly across IBMModel1–IBMModel5.
/// Training configuration shared across `IBMModel1` through `IBMModel5`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IbmTrainConfig {
    /// Number of EM training iterations.
    pub iterations: usize,
    /// Resource limits enforced on iterations and sentence lengths.
    pub limits: NlpLimits,
}

impl Default for IbmTrainConfig {
    fn default() -> Self {
        Self {
            iterations: DEFAULT_IBM_ITERATIONS,
            limits: NlpLimits::default(),
        }
    }
}

impl IbmTrainConfig {
    /// Create a new [`IbmTrainConfig`] with `iterations` and default [`NlpLimits`].
    #[must_use]
    pub fn new(iterations: usize) -> Self {
        Self {
            iterations,
            limits: NlpLimits::default(),
        }
    }

    /// Override the number of EM iterations.
    #[must_use]
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Override the enforced [`NlpLimits`].
    #[must_use]
    pub fn with_limits(mut self, limits: NlpLimits) -> Self {
        self.limits = limits;
        self
    }

    pub(crate) fn validate_corpus(&self, corpus: &[AlignedSent]) -> Result<()> {
        self.limits.validate()?;
        if self.iterations > self.limits.max_iterations {
            return Err(NltkError::invalid_argument(
                "iterations",
                format!(
                    "IBM training iterations {} exceeds max_iterations limit {}",
                    self.iterations, self.limits.max_iterations
                ),
            ));
        }
        if corpus.is_empty() {
            return Err(NltkError::invalid_argument(
                "sentence_aligned_corpus",
                "IBM training corpus must not be empty",
            ));
        }
        for (idx, sent) in corpus.iter().enumerate() {
            if sent.words().len() > self.limits.max_alignment_sent_len
                || sent.mots().len() > self.limits.max_alignment_sent_len
            {
                return Err(NltkError::invalid_argument(
                    "sentence_aligned_corpus",
                    format!(
                        "sentence {idx} length ({}, {}) exceeds max_alignment_sent_len {}",
                        sent.words().len(),
                        sent.mots().len(),
                        self.limits.max_alignment_sent_len
                    ),
                ));
            }
        }
        Ok(())
    }
}

/// Return the maximum target sentence length (`words.len()`) across `corpus`.
#[must_use]
pub fn longest_target_sentence_length(corpus: &[AlignedSent]) -> usize {
    corpus.iter().map(|s| s.words().len()).max().unwrap_or(0)
}

pub(crate) fn factorial_f64(n: usize) -> f64 {
    let mut acc = 1.0_f64;
    for k in 2..=n {
        acc *= k as f64;
    }
    acc
}

// DD:DQ-115 — Shared deterministic IBMModel probability state backed by BTreeMap/BTreeSet.
/// Common vocabulary and probability tables shared by `IBMModel1` through `IBMModel5`.
#[derive(Debug, Clone)]
pub struct IBMModel {
    /// Source vocabulary including `None` for the NULL token.
    pub src_vocab: BTreeSet<Option<String>>,
    /// Target vocabulary.
    pub trg_vocab: BTreeSet<String>,
    /// Lexical translation table `t(target | source)` indexed by `[target][source]`.
    pub translation_table: BTreeMap<String, BTreeMap<Option<String>, f64>>,
    /// Model 2 alignment table `a(i | j, l, m)` indexed by `(i, j, l, m)`.
    pub alignment_table: BTreeMap<(usize, usize, usize, usize), f64>,
    /// Fertility table `n(phi | source)` indexed by `(phi, source)`.
    pub fertility_table: BTreeMap<(usize, Option<String>), f64>,
    /// Probability `p1` of generating a NULL-aligned target word.
    pub p1: f64,
}

impl IBMModel {
    /// Minimum probability floor (`1.0e-12`).
    pub const MIN_PROB: f64 = IBM_MIN_PROB;

    /// Initialize vocabularies from `corpus` and empty probability tables with `p1 = 0.5`.
    #[must_use]
    pub fn new(corpus: &[AlignedSent]) -> Self {
        let mut src_vocab = BTreeSet::new();
        let mut trg_vocab = BTreeSet::new();
        for sent in corpus {
            for w in sent.words() {
                trg_vocab.insert(w.clone());
            }
            for m in sent.mots() {
                src_vocab.insert(Some(m.clone()));
            }
        }
        src_vocab.insert(None);
        Self {
            src_vocab,
            trg_vocab,
            translation_table: BTreeMap::new(),
            alignment_table: BTreeMap::new(),
            fertility_table: BTreeMap::new(),
            p1: 0.5,
        }
    }

    /// Look up `translation_table[target][source]`, falling back to `IBM_MIN_PROB`.
    #[must_use]
    pub fn translation_prob(&self, target: &str, source: Option<&str>) -> f64 {
        let key = source.map(str::to_owned);
        self.translation_table
            .get(target)
            .and_then(|m| m.get(&key))
            .copied()
            .unwrap_or(IBM_MIN_PROB)
    }

    /// Look up `alignment_table[(i, j, l, m)]`, falling back to `IBM_MIN_PROB`.
    #[must_use]
    pub fn alignment_prob(&self, i: usize, j: usize, l: usize, m: usize) -> f64 {
        self.alignment_table
            .get(&(i, j, l, m))
            .copied()
            .unwrap_or(IBM_MIN_PROB)
    }

    /// Look up `fertility_table[(phi, source)]`, falling back to `IBM_MIN_PROB`.
    #[must_use]
    pub fn fertility_prob(&self, phi: usize, source: Option<&str>) -> f64 {
        let key = source.map(str::to_owned);
        self.fertility_table
            .get(&(phi, key))
            .copied()
            .unwrap_or(IBM_MIN_PROB)
    }

    pub(crate) fn reset_probabilities(&mut self) {
        self.translation_table.clear();
        self.alignment_table.clear();
        self.fertility_table.clear();
        self.p1 = 0.5;
    }

    pub(crate) fn maximize_lexical_translation_probabilities(&mut self, counts: &Counts) {
        for (t, src_map) in &counts.t_given_s {
            let entry = self.translation_table.entry(t.clone()).or_default();
            for (s, &num) in src_map {
                let denom = counts.any_t_given_s.get(s).copied().unwrap_or(0.0);
                let estimate = if denom > 0.0 {
                    num / denom
                } else {
                    IBM_MIN_PROB
                };
                entry.insert(s.clone(), estimate.max(IBM_MIN_PROB));
            }
        }
    }

    pub(crate) fn maximize_fertility_probabilities(&mut self, counts: &Counts) {
        for ((phi, s), &num) in &counts.fertility {
            let denom = counts.fertility_for_any_phi.get(s).copied().unwrap_or(0.0);
            let estimate = if denom > 0.0 {
                num / denom
            } else {
                IBM_MIN_PROB
            };
            self.fertility_table
                .insert((*phi, s.clone()), estimate.max(IBM_MIN_PROB));
        }
    }

    pub(crate) fn maximize_null_generation_probabilities(&mut self, counts: &Counts) {
        let denom = counts.p1 + counts.p0;
        let estimate = if denom > 0.0 {
            counts.p1 / denom
        } else {
            IBM_MIN_PROB
        };
        let clamped = estimate.clamp(IBM_MIN_PROB, 1.0 - IBM_MIN_PROB);
        self.p1 = clamped;
    }

    pub(crate) fn best_model2_alignment(
        &self,
        sentence_pair: &AlignedSent,
        j_pegged: Option<usize>,
        i_pegged: usize,
    ) -> AlignmentInfo {
        let l = sentence_pair.mots().len();
        let m = sentence_pair.words().len();
        let mut src_sentence = Vec::with_capacity(l + 1);
        src_sentence.push(None);
        for w in sentence_pair.mots() {
            src_sentence.push(Some(w.clone()));
        }
        let mut trg_sentence = Vec::with_capacity(m + 1);
        trg_sentence.push("UNUSED".to_owned());
        for w in sentence_pair.words() {
            trg_sentence.push(w.clone());
        }

        let mut alignment = vec![0usize; m + 1];
        let mut cepts = vec![Vec::new(); l + 1];

        for j in 1..=m {
            let best_i = if j_pegged == Some(j) {
                i_pegged
            } else {
                let mut cur_best = 0usize;
                let mut max_prob = IBM_MIN_PROB;
                let t = &trg_sentence[j];
                for (i, s_opt) in src_sentence.iter().enumerate() {
                    let prob = self.translation_prob(t, s_opt.as_deref())
                        * self.alignment_prob(i, j, l, m);
                    if prob >= max_prob {
                        max_prob = prob;
                        cur_best = i;
                    }
                }
                cur_best
            };
            alignment[j] = best_i;
            cepts[best_i].push(j);
        }

        AlignmentInfo {
            alignment,
            src_sentence,
            trg_sentence,
            cepts,
            score: None,
        }
    }

    pub(crate) fn neighboring(
        alignment_info: &AlignmentInfo,
        j_pegged: Option<usize>,
    ) -> BTreeMap<Vec<usize>, AlignmentInfo> {
        let mut neighbors = BTreeMap::new();
        let l = alignment_info.src_sentence.len().saturating_sub(1);
        let m = alignment_info.trg_sentence.len().saturating_sub(1);

        // Single alignment point moves.
        for j in 1..=m {
            if j_pegged == Some(j) {
                continue;
            }
            for i in 0..=l {
                let mut new_alignment = alignment_info.alignment.clone();
                let mut new_cepts = alignment_info.cepts.clone();
                let old_i = alignment_info.alignment[j];
                new_alignment[j] = i;
                insert_sorted(&mut new_cepts[i], j);
                if let Some(pos) = new_cepts[old_i].iter().position(|&x| x == j) {
                    new_cepts[old_i].remove(pos);
                }
                let key = new_alignment.clone();
                neighbors.entry(key).or_insert_with(|| AlignmentInfo {
                    alignment: new_alignment,
                    src_sentence: alignment_info.src_sentence.clone(),
                    trg_sentence: alignment_info.trg_sentence.clone(),
                    cepts: new_cepts,
                    score: None,
                });
            }
        }

        // Pairwise alignment point swaps.
        for j in 1..=m {
            if j_pegged == Some(j) {
                continue;
            }
            for other_j in 1..=m {
                if j_pegged == Some(other_j) || other_j == j {
                    continue;
                }
                let mut new_alignment = alignment_info.alignment.clone();
                let mut new_cepts = alignment_info.cepts.clone();
                let other_i = alignment_info.alignment[other_j];
                let i = alignment_info.alignment[j];

                new_alignment[j] = other_i;
                new_alignment[other_j] = i;

                if let Some(pos) = new_cepts[other_i].iter().position(|&x| x == other_j) {
                    new_cepts[other_i].remove(pos);
                }
                insert_sorted(&mut new_cepts[other_i], j);
                if let Some(pos) = new_cepts[i].iter().position(|&x| x == j) {
                    new_cepts[i].remove(pos);
                }
                insert_sorted(&mut new_cepts[i], other_j);

                let key = new_alignment.clone();
                neighbors.entry(key).or_insert_with(|| AlignmentInfo {
                    alignment: new_alignment,
                    src_sentence: alignment_info.src_sentence.clone(),
                    trg_sentence: alignment_info.trg_sentence.clone(),
                    cepts: new_cepts,
                    score: None,
                });
            }
        }

        neighbors
    }

    pub(crate) fn hillclimb_with<F>(
        initial: AlignmentInfo,
        j_pegged: Option<usize>,
        mut score_fn: F,
    ) -> Result<AlignmentInfo>
    where
        F: FnMut(&AlignmentInfo) -> Result<f64>,
    {
        let mut alignment = initial;
        let mut max_prob = score_fn(&alignment)?;
        loop {
            let prev_vec = alignment.alignment.clone();
            let neighbors = Self::neighboring(&alignment, j_pegged);
            for (_key, cand) in neighbors {
                let prob = score_fn(&cand)?;
                if prob > max_prob {
                    alignment = cand;
                    max_prob = prob;
                }
            }
            if alignment.alignment == prev_vec {
                break;
            }
        }
        alignment.score = Some(max_prob);
        Ok(alignment)
    }

    pub(crate) fn sample_with<F>(
        &self,
        sentence_pair: &AlignedSent,
        mut score_fn: F,
    ) -> Result<(BTreeMap<Vec<usize>, AlignmentInfo>, AlignmentInfo)>
    where
        F: FnMut(&AlignmentInfo) -> Result<f64>,
    {
        let mut sampled: BTreeMap<Vec<usize>, AlignmentInfo> = BTreeMap::new();
        let l = sentence_pair.mots().len();
        let m = sentence_pair.words().len();

        let initial = self.best_model2_alignment(sentence_pair, None, 0);
        let potential = Self::hillclimb_with(initial, None, &mut score_fn)?;
        for (k, v) in Self::neighboring(&potential, None) {
            sampled.entry(k).or_insert(v);
        }
        let mut best_alignment = potential;

        for j in 1..=m {
            for i in 0..=l {
                let init = self.best_model2_alignment(sentence_pair, Some(j), i);
                let cand = Self::hillclimb_with(init, Some(j), &mut score_fn)?;
                for (k, v) in Self::neighboring(&cand, Some(j)) {
                    sampled.entry(k).or_insert(v);
                }
                if cand.score.unwrap_or(0.0) > best_alignment.score.unwrap_or(0.0) {
                    best_alignment = cand;
                }
            }
        }

        Ok((sampled, best_alignment))
    }
}

fn insert_sorted(vec: &mut Vec<usize>, value: usize) {
    let idx = vec.partition_point(|&x| x < value);
    vec.insert(idx, value);
}

/// Internal 1-indexed alignment representation used during IBM Model 3–5 hill-climbing and EM.
#[derive(Debug, Clone)]
pub(crate) struct AlignmentInfo {
    pub(crate) alignment: Vec<usize>,
    pub(crate) src_sentence: Vec<Option<String>>,
    pub(crate) trg_sentence: Vec<String>,
    pub(crate) cepts: Vec<Vec<usize>>,
    pub(crate) score: Option<f64>,
}

impl AlignmentInfo {
    pub(crate) fn fertility_of_i(&self, i: usize) -> usize {
        self.cepts[i].len()
    }

    pub(crate) fn is_head_word(&self, j: usize) -> bool {
        let i = self.alignment[j];
        self.cepts[i].first().copied() == Some(j)
    }

    pub(crate) fn center_of_cept(&self, i_opt: Option<usize>) -> usize {
        let Some(i) = i_opt else {
            return 0;
        };
        let tablet = &self.cepts[i];
        if tablet.is_empty() {
            return 0;
        }
        let sum: usize = tablet.iter().sum();
        ((sum as f64) / (tablet.len() as f64)).ceil() as usize
    }

    pub(crate) fn previous_cept(&self, j: usize) -> Option<usize> {
        let i = self.alignment[j];
        if i <= 1 {
            return None;
        }
        let mut prev = i - 1;
        while prev > 0 && self.fertility_of_i(prev) == 0 {
            prev -= 1;
        }
        if prev == 0 { None } else { Some(prev) }
    }

    pub(crate) fn previous_in_tablet(&self, j: usize) -> Option<usize> {
        let i = self.alignment[j];
        let pos = self.cepts[i].iter().position(|&x| x == j)?;
        if pos == 0 {
            None
        } else {
            Some(self.cepts[i][pos - 1])
        }
    }

    pub(crate) fn zero_indexed_alignment(&self) -> Alignment {
        let mut pairs = Vec::with_capacity(self.trg_sentence.len().saturating_sub(1));
        for (j, &src_i) in self
            .alignment
            .iter()
            .enumerate()
            .take(self.trg_sentence.len())
            .skip(1)
        {
            let zero_i = if src_i == 0 { None } else { Some(src_i - 1) };
            pairs.push((j - 1, zero_i));
        }
        Alignment::new(pairs)
    }
}

#[derive(Debug, Default)]
pub(crate) struct Counts {
    pub(crate) t_given_s: BTreeMap<String, BTreeMap<Option<String>, f64>>,
    pub(crate) any_t_given_s: BTreeMap<Option<String>, f64>,
    pub(crate) p0: f64,
    pub(crate) p1: f64,
    pub(crate) fertility: BTreeMap<(usize, Option<String>), f64>,
    pub(crate) fertility_for_any_phi: BTreeMap<Option<String>, f64>,
}

impl Counts {
    pub(crate) fn update_lexical_translation_direct(
        &mut self,
        count: f64,
        s: Option<&str>,
        t: &str,
    ) {
        let s_key = s.map(str::to_owned);
        *self
            .t_given_s
            .entry(t.to_owned())
            .or_default()
            .entry(s_key.clone())
            .or_insert(0.0) += count;
        *self.any_t_given_s.entry(s_key).or_insert(0.0) += count;
    }

    pub(crate) fn update_lexical_translation(
        &mut self,
        count: f64,
        info: &AlignmentInfo,
        j: usize,
    ) {
        let i = info.alignment[j];
        let t = &info.trg_sentence[j];
        let s = info.src_sentence[i].as_deref();
        self.update_lexical_translation_direct(count, s, t);
    }

    pub(crate) fn update_null_generation(&mut self, count: f64, info: &AlignmentInfo) {
        let m = info.trg_sentence.len().saturating_sub(1) as f64;
        let null_fert = info.fertility_of_i(0) as f64;
        self.p1 += null_fert * count;
        self.p0 += (m - 2.0 * null_fert) * count;
    }

    pub(crate) fn update_fertility(&mut self, count: f64, info: &AlignmentInfo) {
        for (i, s) in info.src_sentence.iter().enumerate() {
            let phi = info.fertility_of_i(i);
            *self.fertility.entry((phi, s.clone())).or_insert(0.0) += count;
            *self.fertility_for_any_phi.entry(s.clone()).or_insert(0.0) += count;
        }
    }
}
