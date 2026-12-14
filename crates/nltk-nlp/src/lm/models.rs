//! Seven standard n-gram language models (`MLE`, `Lidstone`, `Laplace`, `StupidBackoff`,
//! `AbsoluteDiscountingInterpolated`, `WittenBellInterpolated`, `KneserNeyInterpolated`)
//! and generic [`InterpolatedLanguageModel`].

use nltk_resf_infra::{NltkError, Result};

use crate::limits::NlpLimits;

use super::api::LanguageModel;
use super::counter::NgramCounter;
use super::smoothing::{
    AbsoluteDiscounting, DEFAULT_ABSOLUTE_DISCOUNT, DEFAULT_KNESER_NEY_DISCOUNT, KneserNey,
    Smoothing, WittenBell,
};
use super::vocabulary::Vocabulary;

/// Default backoff scaling factor (`0.4`) for [`StupidBackoff`].
pub const DEFAULT_STUPID_BACKOFF_ALPHA: f64 = 0.4;

fn resolve_vocabulary(vocabulary: Option<Vocabulary>) -> Vocabulary {
    if let Some(v) = vocabulary {
        return v;
    }
    Vocabulary::default()
}

fn validate_order(order: usize, limits: &NlpLimits) -> Result<()> {
    limits.validate()?;
    if order == 0 || order > limits.max_ngram_order {
        return Err(NltkError::invalid_argument(
            "order",
            format!(
                "language model order ({order}) must be in 1..={}",
                limits.max_ngram_order
            ),
        ));
    }
    Ok(())
}

fn fit_shared(
    vocab: &mut Vocabulary,
    counts: &mut NgramCounter,
    text: &[Vec<Vec<String>>],
    vocabulary_text: Option<&[String]>,
) -> Result<()> {
    if vocab.is_empty() {
        let Some(vtext) = vocabulary_text else {
            return Err(NltkError::invalid_argument(
                "vocabulary_text",
                "Cannot fit without a vocabulary or text to create it from.",
            ));
        };
        vocab.update(vtext.iter().cloned())?;
    }
    let masked_sentences: Vec<Vec<Vec<String>>> = text
        .iter()
        .map(|sent| sent.iter().map(|ngram| vocab.lookup_seq(ngram)).collect())
        .collect();
    counts.update(&masked_sentences)
}

fn truncate_context<'a>(order: usize, context: Option<&'a [&'a str]>) -> &'a [&'a str] {
    let Some(ctx) = context else {
        return &[];
    };
    let max_ctx = order.saturating_sub(1);
    if max_ctx == 0 {
        &[]
    } else if ctx.len() > max_ctx {
        &ctx[ctx.len() - max_ctx..]
    } else {
        ctx
    }
}

// ============================================================================
// 1. MLE
// ============================================================================

// DD:DQ-99 — Implement MLE n-gram language model.
/// Maximum Likelihood Estimator (unsmoothed) n-gram language model.
#[derive(Debug, Clone)]
pub struct MLE {
    order: usize,
    vocab: Vocabulary,
    counts: NgramCounter,
    limits: NlpLimits,
}

impl MLE {
    /// Create a new [`MLE`] model of `order` with default vocabulary and limits.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(order: usize) -> Result<Self> {
        Self::with_options(order, None, None, NlpLimits::default())
    }

    /// Create a new [`MLE`] model with optional pre-built vocabulary, counter, and custom `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_options(
        order: usize,
        vocabulary: Option<Vocabulary>,
        counter: Option<NgramCounter>,
        limits: NlpLimits,
    ) -> Result<Self> {
        validate_order(order, &limits)?;
        let counts = match counter {
            Some(c) => c,
            None => NgramCounter::with_max_distinct_ngrams(limits.max_distinct_ngrams)?,
        };
        Ok(Self {
            order,
            vocab: resolve_vocabulary(vocabulary),
            counts,
            limits,
        })
    }
}

impl LanguageModel for MLE {
    fn order(&self) -> usize {
        self.order
    }

    fn vocab(&self) -> &Vocabulary {
        &self.vocab
    }

    fn counts(&self) -> &NgramCounter {
        &self.counts
    }

    fn limits(&self) -> &NlpLimits {
        &self.limits
    }

    fn fit(&mut self, text: &[Vec<Vec<String>>], vocabulary_text: Option<&[String]>) -> Result<()> {
        fit_shared(&mut self.vocab, &mut self.counts, text, vocabulary_text)
    }

    fn unmasked_score(&self, word: &str, context: Option<&[&str]>) -> Result<f64> {
        let ctx_vec: Vec<String> = match context {
            Some(ctx) => ctx.iter().map(|s| (*s).to_owned()).collect(),
            None => Vec::new(),
        };
        match self.counts.context_counts(&ctx_vec) {
            Some(fd) => Ok(fd.freq(&word.to_owned())),
            None => Ok(0.0),
        }
    }
}

// ============================================================================
// 2. Lidstone & 3. Laplace
// ============================================================================

// DD:DQ-99 — Implement Lidstone additive-smoothing language model.
/// Lidstone add-`gamma` smoothed n-gram language model.
#[derive(Debug, Clone)]
pub struct Lidstone {
    gamma: f64,
    order: usize,
    vocab: Vocabulary,
    counts: NgramCounter,
    limits: NlpLimits,
}

impl Lidstone {
    /// Create a new [`Lidstone`] model with smoothing parameter `gamma > 0.0` and `order`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(gamma: f64, order: usize) -> Result<Self> {
        Self::with_options(gamma, order, None, None, NlpLimits::default())
    }

    /// Create a new [`Lidstone`] model with explicit vocabulary, counter, and limits.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_options(
        gamma: f64,
        order: usize,
        vocabulary: Option<Vocabulary>,
        counter: Option<NgramCounter>,
        limits: NlpLimits,
    ) -> Result<Self> {
        validate_order(order, &limits)?;
        if !gamma.is_finite() || gamma <= 0.0 {
            return Err(NltkError::invalid_argument(
                "gamma",
                "Lidstone gamma must be finite and strictly positive",
            ));
        }
        let counts = match counter {
            Some(c) => c,
            None => NgramCounter::with_max_distinct_ngrams(limits.max_distinct_ngrams)?,
        };
        Ok(Self {
            gamma,
            order,
            vocab: resolve_vocabulary(vocabulary),
            counts,
            limits,
        })
    }

    /// Return the configured additive smoothing parameter `gamma`.
    pub fn gamma(&self) -> f64 {
        self.gamma
    }
}

impl LanguageModel for Lidstone {
    fn order(&self) -> usize {
        self.order
    }

    fn vocab(&self) -> &Vocabulary {
        &self.vocab
    }

    fn counts(&self) -> &NgramCounter {
        &self.counts
    }

    fn limits(&self) -> &NlpLimits {
        &self.limits
    }

    fn fit(&mut self, text: &[Vec<Vec<String>>], vocabulary_text: Option<&[String]>) -> Result<()> {
        fit_shared(&mut self.vocab, &mut self.counts, text, vocabulary_text)
    }

    fn unmasked_score(&self, word: &str, context: Option<&[&str]>) -> Result<f64> {
        let ctx_vec: Vec<String> = match context {
            Some(ctx) => ctx.iter().map(|s| (*s).to_owned()).collect(),
            None => Vec::new(),
        };
        let (word_count, norm_count) = match self.counts.context_counts(&ctx_vec) {
            Some(fd) => (fd.count(&word.to_owned()) as f64, fd.n() as f64),
            None => (0.0, 0.0),
        };
        let denom = norm_count + (self.vocab.len() as f64) * self.gamma;
        if !denom.is_finite() || denom <= 0.0 {
            return Err(NltkError::domain(
                "lm",
                "Lidstone denominator must be positive (fit model or supply non-empty vocabulary)",
            ));
        }
        Ok((word_count + self.gamma) / denom)
    }
}

// DD:DQ-99 — Implement Laplace (add-one) language model delegating to Lidstone(gamma = 1.0).
/// Laplace (add-one, `gamma = 1.0`) smoothed n-gram language model.
#[derive(Debug, Clone)]
pub struct Laplace {
    inner: Lidstone,
}

impl Laplace {
    /// Create a new [`Laplace`] model of `order`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn new(order: usize) -> Result<Self> {
        Ok(Self {
            inner: Lidstone::new(1.0, order)?,
        })
    }

    /// Create a new [`Laplace`] model with explicit vocabulary, counter, and limits.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_options(
        order: usize,
        vocabulary: Option<Vocabulary>,
        counter: Option<NgramCounter>,
        limits: NlpLimits,
    ) -> Result<Self> {
        Ok(Self {
            inner: Lidstone::with_options(1.0, order, vocabulary, counter, limits)?,
        })
    }

    /// Return the smoothing parameter (`1.0`).
    pub fn gamma(&self) -> f64 {
        self.inner.gamma()
    }
}

impl LanguageModel for Laplace {
    fn order(&self) -> usize {
        self.inner.order()
    }

    fn vocab(&self) -> &Vocabulary {
        self.inner.vocab()
    }

    fn counts(&self) -> &NgramCounter {
        self.inner.counts()
    }

    fn limits(&self) -> &NlpLimits {
        self.inner.limits()
    }

    fn fit(&mut self, text: &[Vec<Vec<String>>], vocabulary_text: Option<&[String]>) -> Result<()> {
        self.inner.fit(text, vocabulary_text)
    }

    fn unmasked_score(&self, word: &str, context: Option<&[&str]>) -> Result<f64> {
        self.inner.unmasked_score(word, context)
    }
}

// ============================================================================
// 4. StupidBackoff
// ============================================================================

// DD:DQ-99 — Implement StupidBackoff language model with default alpha 0.4 and context truncation.
/// Stupid Backoff n-gram language model (Brants et al., 2007).
#[derive(Debug, Clone)]
pub struct StupidBackoff {
    alpha: f64,
    order: usize,
    vocab: Vocabulary,
    counts: NgramCounter,
    limits: NlpLimits,
}

impl StupidBackoff {
    /// Create a new [`StupidBackoff`] model with default `alpha = 0.4` and `order`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(order: usize) -> Result<Self> {
        Self::with_options(
            DEFAULT_STUPID_BACKOFF_ALPHA,
            order,
            None,
            None,
            NlpLimits::default(),
        )
    }

    /// Create a new [`StupidBackoff`] model with explicit `alpha`, vocabulary, counter, and limits.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_options(
        alpha: f64,
        order: usize,
        vocabulary: Option<Vocabulary>,
        counter: Option<NgramCounter>,
        limits: NlpLimits,
    ) -> Result<Self> {
        validate_order(order, &limits)?;
        if !alpha.is_finite() || alpha < 0.0 {
            return Err(NltkError::invalid_argument(
                "alpha",
                "StupidBackoff alpha must be finite and non-negative",
            ));
        }
        let counts = match counter {
            Some(c) => c,
            None => NgramCounter::with_max_distinct_ngrams(limits.max_distinct_ngrams)?,
        };
        Ok(Self {
            alpha,
            order,
            vocab: resolve_vocabulary(vocabulary),
            counts,
            limits,
        })
    }

    /// Return the configured backoff scaling factor `alpha`.
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    fn score_recursive(&self, word: &str, ctx: &[&str]) -> f64 {
        if ctx.is_empty() {
            return self.counts.unigrams().freq(&word.to_owned());
        }
        let ctx_vec: Vec<String> = ctx.iter().map(|s| (*s).to_owned()).collect();
        if let Some(fd) = self.counts.context_counts(&ctx_vec) {
            let word_count = fd.count(&word.to_owned());
            let norm_count = fd.n();
            if word_count > 0 && norm_count > 0 {
                return word_count as f64 / norm_count as f64;
            }
        }
        self.alpha * self.score_recursive(word, &ctx[1..])
    }
}

impl LanguageModel for StupidBackoff {
    fn order(&self) -> usize {
        self.order
    }

    fn vocab(&self) -> &Vocabulary {
        &self.vocab
    }

    fn counts(&self) -> &NgramCounter {
        &self.counts
    }

    fn limits(&self) -> &NlpLimits {
        &self.limits
    }

    fn fit(&mut self, text: &[Vec<Vec<String>>], vocabulary_text: Option<&[String]>) -> Result<()> {
        fit_shared(&mut self.vocab, &mut self.counts, text, vocabulary_text)
    }

    fn unmasked_score(&self, word: &str, context: Option<&[&str]>) -> Result<f64> {
        let truncated = truncate_context(self.order, context);
        Ok(self.score_recursive(word, truncated))
    }
}

// ============================================================================
// Generic InterpolatedLanguageModel<S> & 5-7 Concrete Interpolated Models
// ============================================================================

// DD:DQ-99 — Implement generic InterpolatedLanguageModel<S: Smoothing> following Chen & Goodman.
/// Common interpolation engine combining any [`Smoothing`] estimator across lower-order contexts.
#[derive(Debug, Clone)]
pub struct InterpolatedLanguageModel<S: Smoothing> {
    order: usize,
    vocab: Vocabulary,
    counts: NgramCounter,
    estimator: S,
    limits: NlpLimits,
}

impl<S: Smoothing> InterpolatedLanguageModel<S> {
    /// Construct an [`InterpolatedLanguageModel`] backed by `estimator`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn new(
        order: usize,
        estimator: S,
        vocabulary: Option<Vocabulary>,
        counter: Option<NgramCounter>,
        limits: NlpLimits,
    ) -> Result<Self> {
        validate_order(order, &limits)?;
        let counts = match counter {
            Some(c) => c,
            None => NgramCounter::with_max_distinct_ngrams(limits.max_distinct_ngrams)?,
        };
        Ok(Self {
            order,
            vocab: resolve_vocabulary(vocabulary),
            counts,
            estimator,
            limits,
        })
    }

    /// Borrow the underlying [`Smoothing`] estimator.
    pub fn estimator(&self) -> &S {
        &self.estimator
    }

    fn score_recursive(&self, word: &str, ctx: &[&str]) -> Result<f64> {
        if ctx.is_empty() {
            return self
                .estimator
                .unigram_score(word, &self.vocab, &self.counts);
        }
        let ctx_vec: Vec<String> = ctx.iter().map(|s| (*s).to_owned()).collect();
        let has_context_counts = self
            .counts
            .context_counts(&ctx_vec)
            .is_some_and(|fd| fd.n() > 0);
        let (alpha, gamma) = if !has_context_counts {
            (0.0, 1.0)
        } else {
            self.estimator
                .alpha_gamma(word, &ctx_vec, &self.vocab, &self.counts)?
        };
        let lower = self.score_recursive(word, &ctx[1..])?;
        Ok(alpha + gamma * lower)
    }
}

impl<S: Smoothing> LanguageModel for InterpolatedLanguageModel<S> {
    fn order(&self) -> usize {
        self.order
    }

    fn vocab(&self) -> &Vocabulary {
        &self.vocab
    }

    fn counts(&self) -> &NgramCounter {
        &self.counts
    }

    fn limits(&self) -> &NlpLimits {
        &self.limits
    }

    fn fit(&mut self, text: &[Vec<Vec<String>>], vocabulary_text: Option<&[String]>) -> Result<()> {
        fit_shared(&mut self.vocab, &mut self.counts, text, vocabulary_text)
    }

    fn unmasked_score(&self, word: &str, context: Option<&[&str]>) -> Result<f64> {
        let truncated = truncate_context(self.order, context);
        self.score_recursive(word, truncated)
    }
}

// DD:DQ-99 — Implement WittenBellInterpolated over InterpolatedLanguageModel<WittenBell>.
/// Interpolated Witten-Bell n-gram language model.
#[derive(Debug, Clone)]
pub struct WittenBellInterpolated {
    inner: InterpolatedLanguageModel<WittenBell>,
}

impl WittenBellInterpolated {
    /// Create a new [`WittenBellInterpolated`] model of `order`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(order: usize) -> Result<Self> {
        Self::with_options(order, None, None, NlpLimits::default())
    }

    /// Create a new [`WittenBellInterpolated`] model with explicit vocabulary, counter, and limits.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_options(
        order: usize,
        vocabulary: Option<Vocabulary>,
        counter: Option<NgramCounter>,
        limits: NlpLimits,
    ) -> Result<Self> {
        Ok(Self {
            inner: InterpolatedLanguageModel::new(
                order,
                WittenBell::new(),
                vocabulary,
                counter,
                limits,
            )?,
        })
    }
}

impl LanguageModel for WittenBellInterpolated {
    fn order(&self) -> usize {
        self.inner.order()
    }

    fn vocab(&self) -> &Vocabulary {
        self.inner.vocab()
    }

    fn counts(&self) -> &NgramCounter {
        self.inner.counts()
    }

    fn limits(&self) -> &NlpLimits {
        self.inner.limits()
    }

    fn fit(&mut self, text: &[Vec<Vec<String>>], vocabulary_text: Option<&[String]>) -> Result<()> {
        self.inner.fit(text, vocabulary_text)
    }

    fn unmasked_score(&self, word: &str, context: Option<&[&str]>) -> Result<f64> {
        self.inner.unmasked_score(word, context)
    }
}

// DD:DQ-99 — Implement AbsoluteDiscountingInterpolated with default discount 0.75.
/// Interpolated Absolute Discounting n-gram language model.
#[derive(Debug, Clone)]
pub struct AbsoluteDiscountingInterpolated {
    inner: InterpolatedLanguageModel<AbsoluteDiscounting>,
}

impl AbsoluteDiscountingInterpolated {
    /// Create a new [`AbsoluteDiscountingInterpolated`] model with default `discount = 0.75`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(order: usize) -> Result<Self> {
        Self::with_options(
            order,
            DEFAULT_ABSOLUTE_DISCOUNT,
            None,
            None,
            NlpLimits::default(),
        )
    }

    /// Create a new [`AbsoluteDiscountingInterpolated`] model with explicit `discount`, vocabulary,
    /// counter, and limits.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_options(
        order: usize,
        discount: f64,
        vocabulary: Option<Vocabulary>,
        counter: Option<NgramCounter>,
        limits: NlpLimits,
    ) -> Result<Self> {
        let estimator = AbsoluteDiscounting::new(discount)?;
        Ok(Self {
            inner: InterpolatedLanguageModel::new(order, estimator, vocabulary, counter, limits)?,
        })
    }

    /// Return the configured absolute discount parameter.
    pub fn discount(&self) -> f64 {
        self.inner.estimator().discount()
    }
}

impl LanguageModel for AbsoluteDiscountingInterpolated {
    fn order(&self) -> usize {
        self.inner.order()
    }

    fn vocab(&self) -> &Vocabulary {
        self.inner.vocab()
    }

    fn counts(&self) -> &NgramCounter {
        self.inner.counts()
    }

    fn limits(&self) -> &NlpLimits {
        self.inner.limits()
    }

    fn fit(&mut self, text: &[Vec<Vec<String>>], vocabulary_text: Option<&[String]>) -> Result<()> {
        self.inner.fit(text, vocabulary_text)
    }

    fn unmasked_score(&self, word: &str, context: Option<&[&str]>) -> Result<f64> {
        self.inner.unmasked_score(word, context)
    }
}

// DD:DQ-99 — Implement KneserNeyInterpolated with default discount 0.1 and [0.0, 1.0] validation.
/// Interpolated Kneser-Ney n-gram language model.
#[derive(Debug, Clone)]
pub struct KneserNeyInterpolated {
    inner: InterpolatedLanguageModel<KneserNey>,
}

impl KneserNeyInterpolated {
    /// Create a new [`KneserNeyInterpolated`] model with default `discount = 0.1`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(order: usize) -> Result<Self> {
        Self::with_options(
            order,
            DEFAULT_KNESER_NEY_DISCOUNT,
            None,
            None,
            NlpLimits::default(),
        )
    }

    /// Create a new [`KneserNeyInterpolated`] model with explicit `discount`, vocabulary, counter,
    /// and limits.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_options(
        order: usize,
        discount: f64,
        vocabulary: Option<Vocabulary>,
        counter: Option<NgramCounter>,
        limits: NlpLimits,
    ) -> Result<Self> {
        let estimator = KneserNey::new(order, discount)?;
        Ok(Self {
            inner: InterpolatedLanguageModel::new(order, estimator, vocabulary, counter, limits)?,
        })
    }

    /// Return the configured Kneser-Ney discount parameter.
    pub fn discount(&self) -> f64 {
        self.inner.estimator().discount()
    }
}

impl LanguageModel for KneserNeyInterpolated {
    fn order(&self) -> usize {
        self.inner.order()
    }

    fn vocab(&self) -> &Vocabulary {
        self.inner.vocab()
    }

    fn counts(&self) -> &NgramCounter {
        self.inner.counts()
    }

    fn limits(&self) -> &NlpLimits {
        self.inner.limits()
    }

    fn fit(&mut self, text: &[Vec<Vec<String>>], vocabulary_text: Option<&[String]>) -> Result<()> {
        self.inner.fit(text, vocabulary_text)
    }

    fn unmasked_score(&self, word: &str, context: Option<&[&str]>) -> Result<f64> {
        self.inner.unmasked_score(word, context)
    }
}
