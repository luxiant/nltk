//! Phrase-based statistical machine translation [`StackDecoder`] (Koehn, 2010).
//!
//! Enforces `NlpLimits::max_decoder_stack_size` and breaks equal-score ties deterministically
//! by ascending lexicographic translation sequence.

use std::collections::BTreeMap;
use std::sync::Arc;

use nltk_resf_infra::{NltkError, Result};

use crate::limits::NlpLimits;
use crate::lm::LanguageModel;
use crate::translate::api::{PhraseTable, PhraseTableEntry};

/// Default stack size matching Python `StackDecoder.stack_size = 100`.
pub const DEFAULT_STACK_SIZE: usize = 100;

/// Default distortion factor matching Python `StackDecoder.distortion_factor = 0.5`.
pub const DEFAULT_DISTORTION_FACTOR: f64 = 0.5;

/// Default fallback log probability for unseen phrases in [`MapLanguageModel`].
pub const DEFAULT_LM_FLOOR_LOG_PROB: f64 = -999.0;

// DD:DQ-115 — Define Send + Sync PhraseLanguageModel trait decoupling StackDecoder from concrete LM types.
/// Target-language phrase scoring interface consumed by [`StackDecoder`].
pub trait PhraseLanguageModel: Send + Sync {
    /// Return the log probability of a standalone target `phrase` (used for future cost estimation).
    fn probability(&self, phrase: &[&str]) -> f64;

    /// Return the incremental log probability change when appending `phrase` after `context`.
    fn probability_change(&self, context: &[&str], phrase: &[&str]) -> f64;
}

/// Deterministic `BTreeMap`-backed phrase language model adapter for [`StackDecoder`].
#[derive(Debug, Clone)]
pub struct MapLanguageModel {
    probs: BTreeMap<Vec<String>, f64>,
    default_log_prob: f64,
}

impl Default for MapLanguageModel {
    fn default() -> Self {
        Self {
            probs: BTreeMap::new(),
            default_log_prob: DEFAULT_LM_FLOOR_LOG_PROB,
        }
    }
}

impl MapLanguageModel {
    /// Create a [`MapLanguageModel`] with `default_log_prob` fallback for unseen phrases.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(default_log_prob: f64) -> Result<Self> {
        if !default_log_prob.is_finite() {
            return Err(NltkError::invalid_argument(
                "default_log_prob",
                "default log probability must be finite",
            ));
        }
        Ok(Self {
            probs: BTreeMap::new(),
            default_log_prob,
        })
    }

    /// Insert a log probability entry for `phrase`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn insert(&mut self, phrase: Vec<String>, log_prob: f64) -> Result<()> {
        if !log_prob.is_finite() {
            return Err(NltkError::invalid_argument(
                "log_prob",
                "phrase log probability must be finite",
            ));
        }
        self.probs.insert(phrase, log_prob);
        Ok(())
    }

    fn lookup(&self, phrase: &[&str]) -> f64 {
        let key: Vec<String> = phrase.iter().map(|&s| s.to_owned()).collect();
        self.probs
            .get(&key)
            .copied()
            .unwrap_or(self.default_log_prob)
    }
}

impl PhraseLanguageModel for MapLanguageModel {
    fn probability(&self, phrase: &[&str]) -> f64 {
        self.lookup(phrase)
    }

    fn probability_change(&self, _context: &[&str], phrase: &[&str]) -> f64 {
        self.lookup(phrase)
    }
}

/// Adapter exposing any `nltk_resf_nlp::lm::LanguageModel` as a [`PhraseLanguageModel`].
#[derive(Debug, Clone)]
pub struct NgramPhraseLanguageModel<M: LanguageModel> {
    lm: M,
    floor_log_prob: f64,
}

impl<M: LanguageModel> NgramPhraseLanguageModel<M> {
    /// Wrap an n-gram [`LanguageModel`] with a finite natural-log floor for zero-probability tokens.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(lm: M, floor_log_prob: f64) -> Result<Self> {
        if !floor_log_prob.is_finite() {
            return Err(NltkError::invalid_argument(
                "floor_log_prob",
                "floor log probability must be finite",
            ));
        }
        Ok(Self { lm, floor_log_prob })
    }

    fn score_with_history(&self, history: &[&str], phrase: &[&str]) -> f64 {
        let order = self.lm.order();
        let mut ctx: Vec<&str> = history.to_vec();
        let mut total = 0.0;
        for &tok in phrase {
            let ctx_slice = if order <= 1 {
                None
            } else {
                let take = order - 1;
                let start = ctx.len().saturating_sub(take);
                Some(&ctx[start..])
            };
            let prob = self.lm.score(tok, ctx_slice).unwrap_or(0.0);
            if prob > 0.0 && prob.is_finite() {
                total += prob.ln();
            } else {
                total += self.floor_log_prob;
            }
            ctx.push(tok);
        }
        total
    }
}

impl<M: LanguageModel> PhraseLanguageModel for NgramPhraseLanguageModel<M> {
    fn probability(&self, phrase: &[&str]) -> f64 {
        self.score_with_history(&[], phrase)
    }

    fn probability_change(&self, context: &[&str], phrase: &[&str]) -> f64 {
        self.score_with_history(context, phrase)
    }
}

// DD:F-2 — Use Default + builder configuration for StackDecoder.
// DD:DQ-115 — Enforce stack size, beam threshold, distortion factor, and NlpLimits.
/// Configuration parameters for [`StackDecoder`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StackDecoderConfig {
    /// Exponential translation length penalty (positive favors shorter output).
    pub word_penalty: f64,
    /// Beam threshold in `[0.0, 1.0]` pruning hypotheses below `best + ln(beam_threshold)`.
    pub beam_threshold: f64,
    /// Maximum hypotheses retained per stack (bounded by `limits.max_decoder_stack_size`).
    pub stack_size: usize,
    /// Reordering distortion factor in `[0.0, 1.0]` (default `0.5`).
    pub distortion_factor: f64,
    /// Resource bounds applied during decoding.
    pub limits: NlpLimits,
}

impl Default for StackDecoderConfig {
    fn default() -> Self {
        Self {
            word_penalty: 0.0,
            beam_threshold: 0.0,
            stack_size: DEFAULT_STACK_SIZE,
            distortion_factor: DEFAULT_DISTORTION_FACTOR,
            limits: NlpLimits::default(),
        }
    }
}

impl StackDecoderConfig {
    /// Create a default [`StackDecoderConfig`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the word penalty.
    #[must_use]
    pub fn with_word_penalty(mut self, word_penalty: f64) -> Self {
        self.word_penalty = word_penalty;
        self
    }

    /// Set the beam threshold in `[0.0, 1.0]`.
    #[must_use]
    pub fn with_beam_threshold(mut self, beam_threshold: f64) -> Self {
        self.beam_threshold = beam_threshold;
        self
    }

    /// Set the maximum hypothesis stack size.
    #[must_use]
    pub fn with_stack_size(mut self, stack_size: usize) -> Self {
        self.stack_size = stack_size;
        self
    }

    /// Set the distortion factor in `[0.0, 1.0]`.
    #[must_use]
    pub fn with_distortion_factor(mut self, distortion_factor: f64) -> Self {
        self.distortion_factor = distortion_factor;
        self
    }

    /// Override the enforced [`NlpLimits`].
    #[must_use]
    pub fn with_limits(mut self, limits: NlpLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Validate all configuration parameters and limits.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn validate(&self) -> Result<()> {
        self.limits.validate()?;
        if !self.word_penalty.is_finite() {
            return Err(NltkError::invalid_argument(
                "word_penalty",
                "word_penalty must be finite",
            ));
        }
        if !self.beam_threshold.is_finite()
            || self.beam_threshold < 0.0
            || self.beam_threshold > 1.0
        {
            return Err(NltkError::invalid_argument(
                "beam_threshold",
                "beam_threshold must lie within [0.0, 1.0]",
            ));
        }
        if self.stack_size == 0 || self.stack_size > self.limits.max_decoder_stack_size {
            return Err(NltkError::invalid_argument(
                "stack_size",
                format!(
                    "stack_size {} must be within 1..={}",
                    self.stack_size, self.limits.max_decoder_stack_size
                ),
            ));
        }
        if !self.distortion_factor.is_finite()
            || self.distortion_factor < 0.0
            || self.distortion_factor > 1.0
        {
            return Err(NltkError::invalid_argument(
                "distortion_factor",
                "distortion_factor must lie within [0.0, 1.0]",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct Hypothesis {
    raw_score: f64,
    future_score: f64,
    last_src_span: Option<(usize, usize)>,
    covered: Vec<bool>,
    covered_count: usize,
    translation: Vec<String>,
}

impl Hypothesis {
    fn empty(sentence_len: usize) -> Self {
        Self {
            raw_score: 0.0,
            future_score: 0.0,
            last_src_span: None,
            covered: vec![false; sentence_len],
            covered_count: 0,
            translation: Vec::new(),
        }
    }

    fn total_score(&self) -> f64 {
        self.raw_score + self.future_score
    }

    fn untranslated_spans(&self) -> Vec<(usize, usize)> {
        let mut spans = Vec::new();
        let mut start = None;
        for (idx, &is_cov) in self.covered.iter().enumerate() {
            if !is_cov && start.is_none() {
                start = Some(idx);
            } else if is_cov && let Some(s) = start.take() {
                spans.push((s, idx));
            }
        }
        if let Some(s) = start {
            spans.push((s, self.covered.len()));
        }
        spans
    }
}

#[derive(Debug, Clone)]
struct Stack {
    max_size: usize,
    log_beam_threshold: f64,
    items: Vec<Hypothesis>,
}

impl Stack {
    fn new(max_size: usize, beam_threshold: f64) -> Self {
        let log_beam_threshold = if beam_threshold == 0.0 {
            f64::NEG_INFINITY
        } else {
            beam_threshold.ln()
        };
        Self {
            max_size,
            log_beam_threshold,
            items: Vec::new(),
        }
    }

    fn push(&mut self, hypothesis: Hypothesis) {
        self.items.push(hypothesis);
        // DD:F-3 — Deterministic ordering: score desc, then translation lexicographically asc.
        self.items.sort_by(|a, b| {
            b.total_score()
                .total_cmp(&a.total_score())
                .then_with(|| a.translation.cmp(&b.translation))
        });
        if self.items.len() > self.max_size {
            self.items.truncate(self.max_size);
        }
        if let Some(best) = self.items.first() {
            let threshold = best.total_score() + self.log_beam_threshold;
            while let Some(last) = self.items.last() {
                if last.total_score() < threshold {
                    self.items.pop();
                } else {
                    break;
                }
            }
        }
    }
}

// DD:DQ-115 — Phrase-based StackDecoder combining PhraseTable, PhraseLanguageModel, distortion, and beam pruning.
/// Phrase-based stack decoder for statistical machine translation.
pub struct StackDecoder {
    phrase_table: PhraseTable,
    language_model: Arc<dyn PhraseLanguageModel>,
    config: StackDecoderConfig,
    log_distortion_factor: f64,
}

impl StackDecoder {
    /// Construct a [`StackDecoder`] with default [`StackDecoderConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(
        phrase_table: PhraseTable,
        language_model: Arc<dyn PhraseLanguageModel>,
    ) -> Result<Self> {
        Self::with_config(phrase_table, language_model, StackDecoderConfig::default())
    }

    /// Construct a [`StackDecoder`] with an explicit [`StackDecoderConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_config(
        phrase_table: PhraseTable,
        language_model: Arc<dyn PhraseLanguageModel>,
        config: StackDecoderConfig,
    ) -> Result<Self> {
        config.validate()?;
        let log_distortion_factor = if config.distortion_factor == 0.0 {
            1e-9_f64.ln()
        } else {
            config.distortion_factor.ln()
        };
        Ok(Self {
            phrase_table,
            language_model,
            config,
            log_distortion_factor,
        })
    }

    /// Return the active [`StackDecoderConfig`].
    #[must_use]
    pub fn config(&self) -> StackDecoderConfig {
        self.config
    }

    /// Translate `src_sentence` into a target token sequence.
    ///
    /// Returns an empty `Vec` if no complete coverage exists in the phrase table.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn translate(&self, src_sentence: &[&str]) -> Result<Vec<String>> {
        let sentence_len = src_sentence.len();
        if sentence_len > self.config.limits.max_alignment_sent_len {
            return Err(NltkError::invalid_argument(
                "src_sentence",
                format!(
                    "source sentence length {sentence_len} exceeds max_alignment_sent_len {}",
                    self.config.limits.max_alignment_sent_len
                ),
            ));
        }
        if sentence_len == 0 {
            return Ok(Vec::new());
        }

        let sentence: Vec<String> = src_sentence.iter().map(|&s| s.to_owned()).collect();
        let all_phrases = self.find_all_src_phrases(&sentence);
        let future_table = self.compute_future_scores(&sentence);

        let mut stacks: Vec<Stack> = (0..=sentence_len)
            .map(|_| Stack::new(self.config.stack_size, self.config.beam_threshold))
            .collect();
        stacks[0].push(Hypothesis::empty(sentence_len));

        for stack_idx in 0..sentence_len {
            let current_items = stacks[stack_idx].items.clone();
            for hyp in &current_items {
                let expansions = Self::valid_phrases(&all_phrases, hyp);
                let context_refs: Vec<&str> = hyp.translation.iter().map(String::as_str).collect();
                for (start, end) in expansions {
                    let src_slice = &sentence[start..end];
                    let Some(options) = self.phrase_table.translations_for(src_slice) else {
                        continue;
                    };
                    for opt in options {
                        let raw_score = self.expansion_score(hyp, &context_refs, opt, (start, end));
                        let mut covered = hyp.covered.clone();
                        for cell in &mut covered[start..end] {
                            *cell = true;
                        }
                        let covered_count = hyp.covered_count + (end - start);
                        let mut translation =
                            Vec::with_capacity(hyp.translation.len() + opt.trg_phrase.len());
                        translation.extend(hyp.translation.iter().cloned());
                        translation.extend(opt.trg_phrase.iter().cloned());

                        let mut new_hyp = Hypothesis {
                            raw_score,
                            future_score: 0.0,
                            last_src_span: Some((start, end)),
                            covered,
                            covered_count,
                            translation,
                        };
                        new_hyp.future_score = Self::future_score(&new_hyp, &future_table);
                        stacks[covered_count].push(new_hyp);
                    }
                }
            }
        }

        Ok(stacks[sentence_len]
            .items
            .first()
            .map(|h| h.translation.clone())
            .unwrap_or_default())
    }

    fn find_all_src_phrases(&self, sentence: &[String]) -> Vec<Vec<usize>> {
        let n = sentence.len();
        let mut indices = vec![Vec::new(); n];
        for start in 0..n {
            for end in (start + 1)..=n {
                if self.phrase_table.contains(&sentence[start..end]) {
                    indices[start].push(end);
                }
            }
        }
        indices
    }

    fn compute_future_scores(&self, sentence: &[String]) -> Vec<Vec<f64>> {
        let n = sentence.len();
        let mut scores = vec![vec![f64::NEG_INFINITY; n + 1]; n + 1];
        for seq_len in 1..=n {
            for start in 0..=(n - seq_len) {
                let end = start + seq_len;
                let phrase = &sentence[start..end];
                if let Some(opts) = self.phrase_table.translations_for(phrase)
                    && let Some(best) = opts.first()
                {
                    let trg_refs: Vec<&str> = best.trg_phrase.iter().map(String::as_str).collect();
                    scores[start][end] = best.log_prob + self.language_model.probability(&trg_refs);
                }
                for mid in (start + 1)..end {
                    let combined = scores[start][mid] + scores[mid][end];
                    if combined > scores[start][end] {
                        scores[start][end] = combined;
                    }
                }
            }
        }
        scores
    }

    fn future_score(hyp: &Hypothesis, future_table: &[Vec<f64>]) -> f64 {
        let mut total = 0.0;
        for (start, end) in hyp.untranslated_spans() {
            total += future_table[start][end];
        }
        total
    }

    fn expansion_score(
        &self,
        hyp: &Hypothesis,
        context_refs: &[&str],
        opt: &PhraseTableEntry,
        src_span: (usize, usize),
    ) -> f64 {
        let trg_refs: Vec<&str> = opt.trg_phrase.iter().map(String::as_str).collect();
        let distortion = match hyp.last_src_span {
            None => 0.0,
            Some((_, prev_end)) => {
                let dist = (src_span.0 as isize - prev_end as isize).unsigned_abs() as f64;
                dist * self.log_distortion_factor
            }
        };
        hyp.raw_score
            + opt.log_prob
            + self
                .language_model
                .probability_change(context_refs, &trg_refs)
            + distortion
            - self.config.word_penalty * (opt.trg_phrase.len() as f64)
    }

    fn valid_phrases(all_phrases: &[Vec<usize>], hyp: &Hypothesis) -> Vec<(usize, usize)> {
        let mut valid = Vec::new();
        for (mut start, avail_end) in hyp.untranslated_spans() {
            while start < avail_end {
                for &phrase_end in &all_phrases[start] {
                    if phrase_end > avail_end {
                        break;
                    }
                    valid.push((start, phrase_end));
                }
                start += 1;
            }
        }
        valid
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stack_decoder_matches_nltk_doctest() {
        let mut pt = PhraseTable::new();
        pt.add(vec!["niemand".into()], vec!["nobody".into()], 0.8_f64.ln())
            .unwrap();
        pt.add(
            vec!["niemand".into()],
            vec!["no".into(), "one".into()],
            0.2_f64.ln(),
        )
        .unwrap();
        pt.add(
            vec!["erwartet".into()],
            vec!["expects".into()],
            0.8_f64.ln(),
        )
        .unwrap();
        pt.add(
            vec!["erwartet".into()],
            vec!["expecting".into()],
            0.2_f64.ln(),
        )
        .unwrap();
        pt.add(
            vec!["niemand".into(), "erwartet".into()],
            vec!["one".into(), "does".into(), "not".into(), "expect".into()],
            0.1_f64.ln(),
        )
        .unwrap();
        pt.add(
            vec!["die".into(), "spanische".into(), "inquisition".into()],
            vec!["the".into(), "spanish".into(), "inquisition".into()],
            0.8_f64.ln(),
        )
        .unwrap();
        pt.add(vec!["!".into()], vec!["!".into()], 0.8_f64.ln())
            .unwrap();

        let mut lm = MapLanguageModel::default();
        lm.insert(vec!["nobody".into()], 0.5_f64.ln()).unwrap();
        lm.insert(vec!["expects".into()], 0.4_f64.ln()).unwrap();
        lm.insert(
            vec!["the".into(), "spanish".into(), "inquisition".into()],
            0.2_f64.ln(),
        )
        .unwrap();
        lm.insert(vec!["!".into()], 0.1_f64.ln()).unwrap();

        let decoder = StackDecoder::new(pt, Arc::new(lm)).unwrap();
        let out = decoder
            .translate(&[
                "niemand",
                "erwartet",
                "die",
                "spanische",
                "inquisition",
                "!",
            ])
            .unwrap();
        assert_eq!(
            out,
            vec!["nobody", "expects", "the", "spanish", "inquisition", "!"]
        );
    }
}
