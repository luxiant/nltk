//! Language model trait (`LanguageModel`), base-2 log scoring (`NEG_INF`, `log_base2`),
//! cross-entropy, perplexity, and deterministic seeded generation.

use nltk_resf_infra::{NltkError, Result};

use crate::limits::NlpLimits;
use crate::rng::SplitMix64;

use super::counter::NgramCounter;
use super::vocabulary::Vocabulary;

// DD:DQ-99 — Match upstream nltk.lm.util.NEG_INF (-inf) for logscore(0.0).
/// Negative infinity returned by [`log_base2`] and [`LanguageModel::logscore`] for zero probability.
pub const NEG_INF: f64 = f64::NEG_INFINITY;

/// Positive infinity returned by [`LanguageModel::entropy`] and [`LanguageModel::perplexity`]
/// when any evaluated n-gram receives zero score.
pub const POS_INF: f64 = f64::INFINITY;

// DD:DQ-99 — Compute base-2 logarithm returning NEG_INF for score == 0.0 and rejecting invalid scores.
/// Compute $\log_2(\text{score})$, returning [`NEG_INF`] when `score == 0.0`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
pub fn log_base2(score: f64) -> Result<f64> {
    if !score.is_finite() || score < 0.0 {
        return Err(NltkError::invalid_argument(
            "score",
            "probability score must be finite and non-negative",
        ));
    }
    if score == 0.0 {
        Ok(NEG_INF)
    } else {
        Ok(score.log2())
    }
}

// DD:F-1 — Preserve Python NLTK LanguageModel surface API with thread-safe Send + Sync contract.
// DD:DQ-98 — Require explicit random_seed: u64 in LanguageModel::generate for full determinism.
/// Interface shared by all n-gram language models.
pub trait LanguageModel: Send + Sync {
    /// Maximum n-gram order modeled by this language model (`>= 1`).
    fn order(&self) -> usize;

    /// Borrow the model's [`Vocabulary`].
    fn vocab(&self) -> &Vocabulary;

    /// Borrow the model's [`NgramCounter`].
    fn counts(&self) -> &NgramCounter;

    /// Borrow the active [`NlpLimits`].
    fn limits(&self) -> &NlpLimits;

    /// Train the model on sentences of n-gram tuples, optionally initializing an empty vocabulary
    /// from `vocabulary_text`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn fit(&mut self, text: &[Vec<Vec<String>>], vocabulary_text: Option<&[String]>) -> Result<()>;

    /// Compute the score of `word` given `context` without OOV vocabulary masking.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn unmasked_score(&self, word: &str, context: Option<&[&str]>) -> Result<f64>;

    /// Mask `word` and `context` through [`Self::vocab`] and compute the model score.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn score(&self, word: &str, context: Option<&[&str]>) -> Result<f64> {
        let masked_word = self.vocab().lookup(word);
        match context {
            Some(ctx) if !ctx.is_empty() => {
                let masked_ctx: Vec<&str> = ctx.iter().map(|w| self.vocab().lookup(w)).collect();
                self.unmasked_score(masked_word, Some(&masked_ctx))
            }
            _ => self.unmasked_score(masked_word, None),
        }
    }

    /// Compute $\log_2(\text{self.score(word, context)})$, returning [`NEG_INF`] when the score is `0.0`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    fn logscore(&self, word: &str, context: Option<&[&str]>) -> Result<f64> {
        log_base2(self.score(word, context)?)
    }

    /// Calculate cross-entropy $-\frac{1}{N} \sum \log_2 P(w_i \mid c_i)$ over `text_ngrams`.
    ///
    /// Returns `Ok(f64::INFINITY)` if any evaluated n-gram has score `0.0`, and
    /// [`NltkError::InvalidArgument`] if `text_ngrams` or any n-gram tuple is empty.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    fn entropy(&self, text_ngrams: &[Vec<String>]) -> Result<f64> {
        if text_ngrams.is_empty() {
            return Err(NltkError::invalid_argument(
                "text_ngrams",
                "entropy requires at least one n-gram",
            ));
        }
        let mut total = 0.0_f64;
        for ngram in text_ngrams {
            let Some((word, ctx_slice)) = ngram.split_last() else {
                return Err(NltkError::invalid_argument(
                    "text_ngrams",
                    "n-gram tuple must contain at least one token",
                ));
            };
            let ctx_refs: Vec<&str> = ctx_slice.iter().map(String::as_str).collect();
            let lp = if ctx_refs.is_empty() {
                self.logscore(word, None)?
            } else {
                self.logscore(word, Some(&ctx_refs))?
            };
            if lp == NEG_INF {
                return Ok(POS_INF);
            }
            total += lp;
        }
        Ok(-(total / text_ngrams.len() as f64))
    }

    /// Calculate perplexity $2^{\text{entropy(text\_ngrams)}}$.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    fn perplexity(&self, text_ngrams: &[Vec<String>]) -> Result<f64> {
        let h = self.entropy(text_ngrams)?;
        if h.is_infinite() && h.is_sign_positive() {
            Ok(POS_INF)
        } else {
            Ok(2.0_f64.powf(h))
        }
    }

    /// Deterministically generate `num_words` tokens conditioned on optional `text_seed` using
    /// an explicit `random_seed` (`SplitMix64`).
    ///
    /// Does not stop early on `"<s>"` or `"</s>"`, matching upstream `nltk.lm.api.LanguageModel.generate`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    fn generate(
        &self,
        num_words: usize,
        text_seed: Option<&[&str]>,
        random_seed: u64,
    ) -> Result<Vec<String>> {
        if num_words > self.limits().max_generate_tokens {
            return Err(NltkError::invalid_argument(
                "num_words",
                format!(
                    "num_words ({num_words}) exceeds max_generate_tokens ({})",
                    self.limits().max_generate_tokens
                ),
            ));
        }
        if num_words == 0 {
            return Ok(Vec::new());
        }

        let mut rng = SplitMix64::new(random_seed);
        let mut history: Vec<String> = match text_seed {
            Some(seed_tokens) => seed_tokens.iter().map(|s| (*s).to_owned()).collect(),
            None => Vec::new(),
        };
        let mut generated = Vec::with_capacity(num_words);
        let max_ctx_len = self.order().saturating_sub(1);

        for _ in 0..num_words {
            let start = history.len().saturating_sub(max_ctx_len);
            let mut ctx: Vec<String> = history[start..].to_vec();
            let mut masked_ctx = self.vocab().lookup_seq(&ctx);

            let mut candidates_fd = self.counts().context_counts(&masked_ctx);
            while !ctx.is_empty() && candidates_fd.is_none_or(|fd| fd.b() == 0) {
                ctx.remove(0);
                masked_ctx = self.vocab().lookup_seq(&ctx);
                candidates_fd = self.counts().context_counts(&masked_ctx);
            }

            let Some(fd) = candidates_fd else {
                return Err(NltkError::domain(
                    "lm",
                    "cannot generate from a language model with no observed counts",
                ));
            };
            // FreqDist keys are stored in BTreeMap, so iteration is already sorted deterministically.
            let samples: Vec<&String> = fd.iter().map(|(k, _)| k).collect();
            if samples.is_empty() {
                return Err(NltkError::domain(
                    "lm",
                    "cannot generate from a language model with empty candidate support",
                ));
            }

            let ctx_refs: Vec<&str> = ctx.iter().map(String::as_str).collect();
            let ctx_opt = if ctx_refs.is_empty() {
                None
            } else {
                Some(ctx_refs.as_slice())
            };

            let mut weights = Vec::with_capacity(samples.len());
            let mut total_weight = 0.0_f64;
            for sample in &samples {
                let w = self.score(sample, ctx_opt)?;
                if !w.is_finite() || w < 0.0 {
                    return Err(NltkError::domain(
                        "lm",
                        "language model returned invalid weight during generation",
                    ));
                }
                weights.push(w);
                total_weight += w;
            }
            if !total_weight.is_finite() || total_weight <= 0.0 {
                return Err(NltkError::domain(
                    "lm",
                    "language model candidate weights sum to zero during generation",
                ));
            }

            let threshold = total_weight * rng.next_f64_unit();
            let mut cumulative = 0.0_f64;
            let mut chosen = samples[samples.len() - 1];
            for (sample, weight) in samples.iter().zip(weights.iter()) {
                cumulative += *weight;
                if threshold < cumulative {
                    chosen = *sample;
                    break;
                }
            }

            let token = chosen.clone();
            history.push(token.clone());
            generated.push(token);
        }

        Ok(generated)
    }

    /// Convenience helper generating a single token deterministically from `random_seed`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    fn generate_one(&self, text_seed: Option<&[&str]>, random_seed: u64) -> Result<String> {
        let mut tokens = self.generate(1, text_seed, random_seed)?;
        match tokens.pop() {
            Some(tok) => Ok(tok),
            None => Err(NltkError::domain(
                "lm",
                "generate_one did not produce a token",
            )),
        }
    }
}
