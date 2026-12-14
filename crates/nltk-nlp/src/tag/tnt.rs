//! Brants (2000) Trigrams'n'Tags (`TnT`) second-order statistical HMM POS tagger.

use std::collections::BTreeMap;
use std::sync::Arc;

use nltk_resf_core::probability::{ConditionalFreqDist, FreqDist};
use nltk_resf_infra::{NltkError, Result};

use crate::limits::NlpLimits;
use crate::tag::api::{TaggedToken, TaggerI};

/// Default beam search pruning threshold `N` from Brants (2000) section 2.5.
pub const DEFAULT_TNT_BEAM: usize = 1_000;

/// Maximum infrequent word frequency included in the built-in suffix trie (Brants 2000).
pub const DEFAULT_TNT_SUFFIX_MAX_FREQ: u64 = 10;

/// Maximum character length of suffixes stored in the built-in suffix trie (Brants 2000).
pub const DEFAULT_TNT_MAX_SUFFIX_LEN: usize = 10;

/// Fallback tag emitted by an untrained [`TnT`] tagger with no external `unk` tagger.
pub const TNT_UNKNOWN_TAG: &str = "Unk";

/// Default sentence-ending punctuation tokens recognized by [`basic_sent_chop`] and `segment = true`.
pub const DEFAULT_SENT_MARKS: [&str; 4] = [".", "!", "?", ";"];

/// Base-2 log floor used when a probability underflows (`log2(1e-300)`).
fn log_floor_2() -> f64 {
    1e-300_f64.log2()
}

fn safe_log2(p: f64) -> f64 {
    if p > 1e-300 { p.log2() } else { log_floor_2() }
}

fn safe_inverse(n: u64) -> f64 {
    if n == 0 { 0.0 } else { 1.0 / (n as f64) }
}

/// Internal second-order HMM state distinguishing BOS/EOS sentinels from lexical tags.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum StateKey {
    Bos,
    Eos,
    Tag(String, bool),
}

type BeamTable = BTreeMap<(StateKey, StateKey), (f64, StateKey)>;

// DD:F-2 — Use Default + builder methods for configuration structs.
// DD:DQ-16 — Provide forward-compatible TnTConfig with builder methods.
// DD:DQ-107 — Configure TnT beam threshold, capitalization flag, optional unk tagger, and NlpLimits.
/// Configuration options for constructing a [`TnT`] statistical POS tagger.
#[derive(Clone)]
pub struct TnTConfig {
    /// Beam search pruning threshold `N` (default `1_000`, must be in `1..=limits.max_tnt_beam`).
    pub beam_threshold: usize,
    /// Include word capitalization in tag states (`C` flag in Brants 2000, default `false`).
    pub use_capitalization: bool,
    /// Optional external unknown-word tagger overriding the built-in suffix model.
    pub unk: Option<Arc<dyn TaggerI>>,
    /// Resource ceilings enforced during training and decoding.
    pub limits: NlpLimits,
}

impl Default for TnTConfig {
    fn default() -> Self {
        Self {
            beam_threshold: DEFAULT_TNT_BEAM,
            use_capitalization: false,
            unk: None,
            limits: NlpLimits::default(),
        }
    }
}

impl TnTConfig {
    /// Create a default [`TnTConfig`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the beam search pruning threshold `N`.
    pub fn with_beam_threshold(mut self, beam_threshold: usize) -> Self {
        self.beam_threshold = beam_threshold;
        self
    }

    /// Toggle the capitalization flag (`C`).
    pub fn with_capitalization(mut self, use_capitalization: bool) -> Self {
        self.use_capitalization = use_capitalization;
        self
    }

    /// Supply an external unknown-word tagger (`unk`).
    pub fn with_unk(mut self, unk: Option<Arc<dyn TaggerI>>) -> Self {
        self.unk = unk;
        self
    }

    /// Override [`NlpLimits`].
    pub fn with_limits(mut self, limits: NlpLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Validate configuration parameters against [`NlpLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn validate(&self) -> Result<()> {
        self.limits.validate()?;
        if self.beam_threshold == 0 || self.beam_threshold > self.limits.max_tnt_beam {
            return Err(NltkError::invalid_argument(
                "beam_threshold",
                format!(
                    "beam threshold N={} must be in 1..={}",
                    self.beam_threshold, self.limits.max_tnt_beam
                ),
            ));
        }
        Ok(())
    }
}

// DD:F-3 — Pure Send + Sync immutable-inference TnT tagger with deterministic BTreeMap tie-breaking.
// DD:DQ-107 — Implement Brants (2000) deleted interpolation, suffix abstraction, beam pruning, and EOS.
/// Brants (2000) Trigrams'n'Tags second-order HMM POS tagger.
#[derive(Clone)]
pub struct TnT {
    beam_threshold: usize,
    log2_beam_threshold: f64,
    use_capitalization: bool,
    unk: Option<Arc<dyn TaggerI>>,
    limits: NlpLimits,

    tag_unigrams: FreqDist<StateKey>,
    tag_bigrams: ConditionalFreqDist<StateKey, StateKey>,
    tag_trigrams: ConditionalFreqDist<(StateKey, StateKey), StateKey>,
    word_tag_freqs: ConditionalFreqDist<String, String>,

    lambda1: f64,
    lambda2: f64,
    lambda3: f64,
    num_tag_tokens: u64,

    suffix_trie_lower: ConditionalFreqDist<String, String>,
    suffix_trie_upper: ConditionalFreqDist<String, String>,
    tag_prior_probs: BTreeMap<String, f64>,
    theta: f64,

    trans_logp_unigram: BTreeMap<StateKey, f64>,
    trans_logp_bigram: BTreeMap<StateKey, BTreeMap<StateKey, f64>>,
    trans_logp_trigram: BTreeMap<(StateKey, StateKey), BTreeMap<StateKey, f64>>,
}

impl Default for TnT {
    fn default() -> Self {
        Self::new()
    }
}

impl TnT {
    /// Construct an untrained [`TnT`] tagger with default [`TnTConfig`].
    pub fn new() -> Self {
        let cfg = TnTConfig::default();
        Self {
            beam_threshold: cfg.beam_threshold,
            log2_beam_threshold: (cfg.beam_threshold as f64).log2(),
            use_capitalization: cfg.use_capitalization,
            unk: cfg.unk,
            limits: cfg.limits,
            tag_unigrams: FreqDist::new(),
            tag_bigrams: ConditionalFreqDist::new(),
            tag_trigrams: ConditionalFreqDist::new(),
            word_tag_freqs: ConditionalFreqDist::new(),
            lambda1: 0.0,
            lambda2: 0.0,
            lambda3: 0.0,
            num_tag_tokens: 0,
            suffix_trie_lower: ConditionalFreqDist::new(),
            suffix_trie_upper: ConditionalFreqDist::new(),
            tag_prior_probs: BTreeMap::new(),
            theta: 0.0,
            trans_logp_unigram: BTreeMap::new(),
            trans_logp_bigram: BTreeMap::new(),
            trans_logp_trigram: BTreeMap::new(),
        }
    }

    /// Construct an untrained [`TnT`] tagger with explicit [`TnTConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_config(config: TnTConfig) -> Result<Self> {
        config.validate()?;
        let mut tagger = Self::new();
        tagger.beam_threshold = config.beam_threshold;
        tagger.log2_beam_threshold = (config.beam_threshold as f64).log2();
        tagger.use_capitalization = config.use_capitalization;
        tagger.unk = config.unk;
        tagger.limits = config.limits;
        Ok(tagger)
    }

    /// Return the deleted-interpolation weights `(lambda_1, lambda_2, lambda_3)`.
    pub const fn lambdas(&self) -> (f64, f64, f64) {
        (self.lambda1, self.lambda2, self.lambda3)
    }

    /// Return the successive-abstraction suffix smoothing weight `theta`.
    pub const fn theta(&self) -> f64 {
        self.theta
    }

    /// Return the configured beam pruning threshold `N`.
    pub const fn beam_threshold(&self) -> usize {
        self.beam_threshold
    }

    /// Return whether capitalization is encoded into hidden states (`C`).
    pub const fn uses_capitalization(&self) -> bool {
        self.use_capitalization
    }

    /// Train (or retrain from scratch) on a corpus of tagged sentences.
    ///
    /// Empty training corpora reset all counts and deleted-interpolation weights to `(0, 0, 0)`,
    /// matching NLTK's `TnT.train([])`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn train(&mut self, data: &[Vec<TaggedToken>]) -> Result<()> {
        self.tag_unigrams = FreqDist::new();
        self.tag_bigrams = ConditionalFreqDist::new();
        self.tag_trigrams = ConditionalFreqDist::new();
        self.word_tag_freqs = ConditionalFreqDist::new();

        for (sent_idx, sent) in data.iter().enumerate() {
            if sent.len() > self.limits.max_tag_sentence_len {
                return Err(NltkError::invalid_argument(
                    "data",
                    format!(
                        "training sentence {sent_idx} length {} exceeds limit of {}",
                        sent.len(),
                        self.limits.max_tag_sentence_len
                    ),
                ));
            }
            let mut prev2 = StateKey::Bos;
            let mut prev1 = StateKey::Bos;
            let mut has_tokens = false;

            for (word, tag_opt) in sent {
                let Some(tag) = tag_opt else {
                    return Err(NltkError::invalid_argument(
                        "data",
                        format!("unlabeled token `{word}` in TnT training sentence {sent_idx}"),
                    ));
                };
                has_tokens = true;
                let cap = self.use_capitalization && is_capitalized(word);
                let state = StateKey::Tag(tag.clone(), cap);

                self.word_tag_freqs.increment(word.clone(), tag.clone())?;
                self.tag_unigrams.increment(state.clone())?;
                self.tag_bigrams.increment(prev1.clone(), state.clone())?;
                self.tag_trigrams
                    .increment((prev2.clone(), prev1.clone()), state.clone())?;

                prev2 = prev1;
                prev1 = state;
            }

            if has_tokens {
                self.tag_unigrams.increment(StateKey::Eos)?;
                self.tag_bigrams.increment(prev1.clone(), StateKey::Eos)?;
                self.tag_trigrams.increment((prev2, prev1), StateKey::Eos)?;
            }
        }

        self.compute_lambdas();
        self.num_tag_tokens = self.tag_unigrams.n();
        self.log2_beam_threshold = (self.beam_threshold as f64).log2();
        self.build_transition_logp_cache();
        self.build_suffix_model()?;
        Ok(())
    }

    /// Tag a single token slice, optionally splitting on sentence-final punctuation `[.!?;]`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn tag_with_segment(&self, tokens: &[&str], segment: bool) -> Result<Vec<TaggedToken>> {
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
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if segment {
            let mut output = Vec::with_capacity(tokens.len());
            let mut buf: Vec<&str> = Vec::new();
            for &tok in tokens {
                buf.push(tok);
                if DEFAULT_SENT_MARKS.contains(&tok) {
                    let states = self.decode_sentence(&buf)?;
                    for (&w, st) in buf.iter().zip(states) {
                        output.push((w.to_owned(), Some(st)));
                    }
                    buf.clear();
                }
            }
            if !buf.is_empty() {
                let states = self.decode_sentence(&buf)?;
                for (&w, st) in buf.iter().zip(states) {
                    output.push((w.to_owned(), Some(st)));
                }
            }
            return Ok(output);
        }

        let states = self.decode_sentence(tokens)?;
        Ok(tokens
            .iter()
            .zip(states)
            .map(|(&w, st)| (w.to_owned(), Some(st)))
            .collect())
    }

    /// Tag multiple sentences, forwarding `segment` to [`Self::tag_with_segment`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn tagdata(&self, sentences: &[&[&str]], segment: bool) -> Result<Vec<Vec<TaggedToken>>> {
        let mut out = Vec::with_capacity(sentences.len());
        for &sent in sentences {
            out.push(self.tag_with_segment(sent, segment)?);
        }
        Ok(out)
    }

    fn compute_lambdas(&mut self) {
        let unigram_n_minus_1 = self.tag_unigrams.n().saturating_sub(1);
        let mut l1_mass = 0.0_f64;
        let mut l2_mass = 0.0_f64;
        let mut l3_mass = 0.0_f64;

        for pair in self.tag_trigrams.conditions() {
            let Some(trigram_dist) = self.tag_trigrams.get(pair) else {
                continue;
            };
            let bigram_dist = self.tag_bigrams.get(&pair.1);
            let tri_n_m1 = trigram_dist.n().saturating_sub(1);
            let bi_n_m1 = bigram_dist.map_or(0, |d| d.n().saturating_sub(1));

            for (state_i, count) in trigram_dist.iter() {
                let c1 = if unigram_n_minus_1 > 0 {
                    (self.tag_unigrams.count(state_i).saturating_sub(1) as f64)
                        / (unigram_n_minus_1 as f64)
                } else {
                    0.0
                };
                let bi_count = bigram_dist.map_or(0, |d| d.count(state_i));
                let c2 = if bi_n_m1 > 0 {
                    (bi_count.saturating_sub(1) as f64) / (bi_n_m1 as f64)
                } else {
                    0.0
                };
                let c3 = if tri_n_m1 > 0 {
                    (count.saturating_sub(1) as f64) / (tri_n_m1 as f64)
                } else {
                    0.0
                };

                let max_c = c1.max(c2).max(c3);
                let w1 = (c1 == max_c) as u8;
                let w2 = (c2 == max_c) as u8;
                let w3 = (c3 == max_c) as u8;
                let winners = f64::from(w1 + w2 + w3);
                let share = (count as f64) / winners;
                if w1 == 1 {
                    l1_mass += share;
                }
                if w2 == 1 {
                    l2_mass += share;
                }
                if w3 == 1 {
                    l3_mass += share;
                }
            }
        }

        let total = l1_mass + l2_mass + l3_mass;
        if total > 0.0 {
            self.lambda1 = l1_mass / total;
            self.lambda2 = l2_mass / total;
            self.lambda3 = l3_mass / total;
        } else {
            self.lambda1 = 0.0;
            self.lambda2 = 0.0;
            self.lambda3 = 0.0;
        }
    }

    fn build_transition_logp_cache(&mut self) {
        let inv_total = safe_inverse(self.num_tag_tokens);
        let mut unigram_part: BTreeMap<StateKey, f64> = BTreeMap::new();
        let mut trans_uni: BTreeMap<StateKey, f64> = BTreeMap::new();
        for (state, count) in self.tag_unigrams.iter() {
            let p = self.lambda1 * ((count as f64) * inv_total);
            unigram_part.insert(state.clone(), p);
            trans_uni.insert(state.clone(), safe_log2(p));
        }

        let mut trans_bi: BTreeMap<StateKey, BTreeMap<StateKey, f64>> = BTreeMap::new();
        for prev1 in self.tag_bigrams.conditions() {
            let Some(bi_dist) = self.tag_bigrams.get(prev1) else {
                continue;
            };
            let inv_bi = safe_inverse(bi_dist.n());
            let mut inner = BTreeMap::new();
            for (curr, count) in bi_dist.iter() {
                let uni_p = unigram_part.get(curr).copied().unwrap_or(0.0);
                inner.insert(
                    curr.clone(),
                    safe_log2(uni_p + self.lambda2 * (count as f64) * inv_bi),
                );
            }
            trans_bi.insert(prev1.clone(), inner);
        }

        let mut trans_tri: BTreeMap<(StateKey, StateKey), BTreeMap<StateKey, f64>> =
            BTreeMap::new();
        for pair in self.tag_trigrams.conditions() {
            let Some(tri_dist) = self.tag_trigrams.get(pair) else {
                continue;
            };
            let bi_dist = self.tag_bigrams.get(&pair.1);
            let inv_tri = safe_inverse(tri_dist.n());
            let inv_bi = bi_dist.map_or(0.0, |d| safe_inverse(d.n()));
            let mut inner = BTreeMap::new();
            for (curr, count) in tri_dist.iter() {
                let uni_p = unigram_part.get(curr).copied().unwrap_or(0.0);
                let bi_c = bi_dist.map_or(0, |d| d.count(curr));
                let p = uni_p
                    + self.lambda2 * (bi_c as f64) * inv_bi
                    + self.lambda3 * (count as f64) * inv_tri;
                inner.insert(curr.clone(), safe_log2(p));
            }
            trans_tri.insert(pair.clone(), inner);
        }

        self.trans_logp_unigram = trans_uni;
        self.trans_logp_bigram = trans_bi;
        self.trans_logp_trigram = trans_tri;
    }

    fn build_suffix_model(&mut self) -> Result<()> {
        let mut tag_counts: BTreeMap<String, u64> = BTreeMap::new();
        for (state, count) in self.tag_unigrams.iter() {
            if let StateKey::Tag(tag, _) = state {
                *tag_counts.entry(tag.clone()).or_insert(0) += count;
            }
        }
        let total: u64 = tag_counts.values().sum();
        let mut priors = BTreeMap::new();
        if total > 0 {
            for (tag, count) in tag_counts {
                priors.insert(tag, (count as f64) / (total as f64));
            }
        }

        let theta = if priors.len() > 1 {
            let n_p = priors.len() as f64;
            let mean: f64 = priors.values().sum::<f64>() / n_p;
            let var: f64 = priors
                .values()
                .map(|p| {
                    let d = p - mean;
                    d * d
                })
                .sum::<f64>()
                / (n_p - 1.0);
            var.sqrt()
        } else {
            0.0
        };

        let mut trie_lower: ConditionalFreqDist<String, String> = ConditionalFreqDist::new();
        let mut trie_upper: ConditionalFreqDist<String, String> = ConditionalFreqDist::new();

        for word in self.word_tag_freqs.conditions() {
            let Some(tag_freqs) = self.word_tag_freqs.get(word) else {
                continue;
            };
            if word.is_empty() || tag_freqs.n() > DEFAULT_TNT_SUFFIX_MAX_FREQ {
                continue;
            }
            let chars: Vec<char> = word.chars().collect();
            let cap = chars[0].is_uppercase();
            let trie = if cap {
                &mut trie_upper
            } else {
                &mut trie_lower
            };
            let max_len = chars.len().min(DEFAULT_TNT_MAX_SUFFIX_LEN);
            for m in 1..=max_len {
                let suffix: String = chars[chars.len() - m..].iter().collect();
                for (tag, cnt) in tag_freqs.iter() {
                    trie.increment_by(suffix.clone(), tag.clone(), cnt)?;
                }
            }
        }

        self.tag_prior_probs = priors;
        self.theta = theta;
        self.suffix_trie_lower = trie_lower;
        self.suffix_trie_upper = trie_upper;
        Ok(())
    }

    fn unknown_tag_scores(&self, word: &str) -> BTreeMap<String, f64> {
        if self.tag_prior_probs.is_empty() {
            return BTreeMap::new();
        }
        let chars: Vec<char> = word.chars().collect();
        let cap = chars.first().is_some_and(|c| c.is_uppercase());
        let trie = if cap {
            &self.suffix_trie_upper
        } else {
            &self.suffix_trie_lower
        };
        let max_len = chars.len().min(DEFAULT_TNT_MAX_SUFFIX_LEN);

        let mut longest = 0usize;
        for m in (1..=max_len).rev() {
            let suffix: String = chars[chars.len() - m..].iter().collect();
            if trie.get(&suffix).is_some() {
                longest = m;
                break;
            }
        }

        if longest == 0 {
            return self
                .tag_prior_probs
                .iter()
                .filter(|(_, p)| **p > 0.0)
                .map(|(t, _)| (t.clone(), 1.0))
                .collect();
        }

        if self.theta == 0.0 {
            let suffix: String = chars[chars.len() - longest..].iter().collect();
            let mut result = BTreeMap::new();
            if let Some(dist) = trie.get(&suffix) {
                let inv_n = safe_inverse(dist.n());
                for (tag, count) in dist.iter() {
                    if let Some(&prior) = self.tag_prior_probs.get(tag)
                        && prior > 0.0
                    {
                        result.insert(tag.clone(), ((count as f64) * inv_n) / prior);
                    }
                }
            }
            return result;
        }

        let denom = 1.0 + self.theta;
        let miss_scale = self.theta / denom;
        let mut global_scale = 1.0_f64;
        let mut delta: BTreeMap<String, f64> = BTreeMap::new();

        for i in 1..=longest {
            let suffix: String = chars[chars.len() - i..].iter().collect();
            let Some(dist) = trie.get(&suffix) else {
                continue;
            };
            let inv_n = safe_inverse(dist.n());
            global_scale *= miss_scale;
            let corr_scale = inv_n / (denom * global_scale);
            for (tag, count) in dist.iter() {
                *delta.entry(tag.clone()).or_insert(0.0) += (count as f64) * corr_scale;
            }
        }

        let mut result = BTreeMap::new();
        for (tag, &prior) in &self.tag_prior_probs {
            if prior <= 0.0 {
                continue;
            }
            let score = match delta.get(tag) {
                Some(&extra) => global_scale * (1.0 + extra / prior),
                None => global_scale,
            };
            result.insert(tag.clone(), score);
        }
        result
    }

    fn decode_sentence(&self, sent: &[&str]) -> Result<Vec<String>> {
        let t_len = sent.len();
        if t_len == 0 {
            return Ok(Vec::new());
        }

        let floor = log_floor_2();
        let mut states: BTreeMap<(StateKey, StateKey), (f64, StateKey)> = BTreeMap::new();
        states.insert((StateKey::Bos, StateKey::Bos), (0.0, StateKey::Bos));
        let mut history: Vec<BTreeMap<(StateKey, StateKey), (f64, StateKey)>> =
            Vec::with_capacity(t_len + 1);
        history.push(states.clone());

        for &word in sent {
            let cap = self.use_capitalization && is_capitalized(word);
            let candidates: Vec<(StateKey, f64, f64)> = if let Some(tag_freqs) =
                self.word_tag_freqs.get(&word.to_owned())
            {
                tag_freqs
                    .iter()
                    .map(|(tag, cnt)| {
                        let st = StateKey::Tag(tag.clone(), cap);
                        let uni_cnt = self.tag_unigrams.count(&st);
                        let emit = if uni_cnt > 0 {
                            ((cnt as f64) / (uni_cnt as f64)).log2()
                        } else {
                            floor
                        };
                        let uni_lp = self.trans_logp_unigram.get(&st).copied().unwrap_or(floor);
                        (st, emit, uni_lp)
                    })
                    .collect()
            } else if let Some(unk_tagger) = &self.unk {
                let unk_out = unk_tagger.tag(&[word])?;
                if unk_out.len() != 1 {
                    return Err(NltkError::domain(
                        "tag",
                        format!(
                            "unk tagger returned {} tags for 1 word; expected exactly 1",
                            unk_out.len()
                        ),
                    ));
                }
                let tag = unk_out[0]
                    .1
                    .clone()
                    .unwrap_or_else(|| TNT_UNKNOWN_TAG.to_owned());
                let st = StateKey::Tag(tag, cap);
                let uni_lp = self.trans_logp_unigram.get(&st).copied().unwrap_or(floor);
                vec![(st, 0.0, uni_lp)]
            } else {
                let suffix_scores = self.unknown_tag_scores(word);
                if suffix_scores.is_empty() {
                    let st = StateKey::Tag(TNT_UNKNOWN_TAG.to_owned(), cap);
                    let uni_lp = self.trans_logp_unigram.get(&st).copied().unwrap_or(floor);
                    vec![(st, 0.0, uni_lp)]
                } else {
                    suffix_scores
                        .into_iter()
                        .map(|(tag, score)| {
                            let st = StateKey::Tag(tag, cap);
                            let uni_lp = self.trans_logp_unigram.get(&st).copied().unwrap_or(floor);
                            (st, safe_log2(score), uni_lp)
                        })
                        .collect()
                }
            };

            let (new_states, best_logp) = self.expand_states(&states, &candidates);
            let cutoff = best_logp - self.log2_beam_threshold;
            states = new_states
                .into_iter()
                .filter(|(_, (score, _))| *score >= cutoff)
                .collect();
            history.push(states.clone());
        }

        // Score EOS transition using deleted interpolation over unigram/bigram/trigram EOS counts.
        let p_eos_uni = if self.num_tag_tokens > 0 {
            (self.tag_unigrams.count(&StateKey::Eos) as f64) / (self.num_tag_tokens as f64)
        } else {
            0.0
        };

        let mut best_final: Option<((StateKey, StateKey), f64)> = None;
        for (pred_key, (prefix_logp, _)) in &states {
            let p_eos_bi = match self.tag_bigrams.get(&pred_key.1) {
                Some(d) if d.n() > 0 => (d.count(&StateKey::Eos) as f64) / (d.n() as f64),
                _ => 0.0,
            };
            let p_eos_tri = match self.tag_trigrams.get(pred_key) {
                Some(d) if d.n() > 0 => (d.count(&StateKey::Eos) as f64) / (d.n() as f64),
                _ => 0.0,
            };
            let p_eos =
                self.lambda1 * p_eos_uni + self.lambda2 * p_eos_bi + self.lambda3 * p_eos_tri;
            let final_logp = prefix_logp + safe_log2(p_eos);
            match &best_final {
                None => best_final = Some((pred_key.clone(), final_logp)),
                Some((_, best_lp)) if final_logp > *best_lp => {
                    best_final = Some((pred_key.clone(), final_logp));
                }
                _ => {}
            }
        }

        let Some((best_key, _)) = best_final else {
            return Err(NltkError::domain(
                "tag",
                "TnT Viterbi beam became empty during decoding",
            ));
        };

        let mut rev_states: Vec<StateKey> = Vec::with_capacity(t_len);
        rev_states.push(best_key.1.clone());
        if t_len >= 2 {
            rev_states.push(best_key.0.clone());
        }
        let mut curr_key = best_key;
        for level in (3..=t_len).rev() {
            let Some((_, back)) = history[level].get(&curr_key) else {
                return Err(NltkError::domain(
                    "tag",
                    "TnT Viterbi backpointer missing during path reconstruction",
                ));
            };
            let prev_state = back.clone();
            rev_states.push(prev_state.clone());
            curr_key = (prev_state, curr_key.0);
        }
        rev_states.reverse();

        Ok(rev_states
            .into_iter()
            .map(|st| match st {
                StateKey::Tag(tag, _) => tag,
                StateKey::Bos => "BOS".to_owned(),
                StateKey::Eos => "EOS".to_owned(),
            })
            .collect())
    }

    fn expand_states(
        &self,
        states: &BeamTable,
        candidates: &[(StateKey, f64, f64)],
    ) -> (BeamTable, f64) {
        let mut new_states: BeamTable = BTreeMap::new();
        let mut best_logp = f64::NEG_INFINITY;

        for (pred_key, &(prefix_logp, _)) in states {
            let (prev2, prev1) = pred_key;
            let tri_map = self.trans_logp_trigram.get(pred_key);
            let bi_map = self.trans_logp_bigram.get(prev1);

            for (state_i, log_emit, uni_lp) in candidates {
                let trans_lp = tri_map
                    .and_then(|m| m.get(state_i).copied())
                    .or_else(|| bi_map.and_then(|m| m.get(state_i).copied()))
                    .unwrap_or(*uni_lp);
                let path_logp = prefix_logp + (trans_lp + *log_emit);
                let next_key = (prev1.clone(), state_i.clone());

                let replace = match new_states.get(&next_key) {
                    None => true,
                    Some(&(existing, _)) => path_logp > existing,
                };
                if replace {
                    new_states.insert(next_key, (path_logp, prev2.clone()));
                    if path_logp > best_logp {
                        best_logp = path_logp;
                    }
                }
            }
        }
        (new_states, best_logp)
    }
}

impl TaggerI for TnT {
    fn tag(&self, tokens: &[&str]) -> Result<Vec<TaggedToken>> {
        self.tag_with_segment(tokens, false)
    }
}

/// Split a flat token sequence into sentence-like segments ending on `sent_marks`
/// (defaults to `[".", "!", "?", ";"]`).
// DD:DQ-107 — Provide basic_sent_chop helper matching nltk.tag.tnt.basic_sent_chop.
pub fn basic_sent_chop(tokens: &[&str], sent_marks: Option<&[&str]>) -> Vec<Vec<String>> {
    let marks = sent_marks.unwrap_or(&DEFAULT_SENT_MARKS);
    let mut sentences = Vec::new();
    let mut current = Vec::new();
    for &tok in tokens {
        current.push(tok.to_owned());
        if marks.contains(&tok) {
            sentences.push(current);
            current = Vec::new();
        }
    }
    if !current.is_empty() {
        sentences.push(current);
    }
    sentences
}

fn is_capitalized(word: &str) -> bool {
    word.chars().next().is_some_and(char::is_uppercase)
}
