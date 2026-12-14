//! Sequential backoff taggers (`Default`, `Regexp`, `Affix`, `Ngram`/`Unigram`/`Bigram`/`Trigram`)
//! and classifier-based taggers (`ClassifierBasedTagger`, `ClassifierBasedPOSTagger`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use nltk_resf_core::probability::{ConditionalFreqDist, ProbDistI};
use nltk_resf_infra::redos::{BoundedRegex, RedosLimits};
use nltk_resf_infra::{NltkError, Result};

use crate::classify::{ClassifierI, FeatureSet, FeatureValue, NaiveBayesClassifier};
use crate::limits::NlpLimits;
use crate::tag::api::{TaggedToken, TaggerI};
use crate::tag::util::untag_refs;

/// Default affix length for [`AffixTagger`] (`-3` selects 3-character suffixes).
pub const DEFAULT_AFFIX_LENGTH: isize = -3;

/// Default minimum stem length required before [`AffixTagger`] extracts an affix.
pub const DEFAULT_MIN_STEM_LENGTH: usize = 2;

/// Default minimum frequency cutoff for context-based sequential taggers.
pub const DEFAULT_CONTEXT_CUTOFF: usize = 0;

/// Feature detector callback mapping `(tokens, index, history)` into a [`FeatureSet`].
pub type FeatureDetector =
    Arc<dyn Fn(&[&str], usize, &[Option<String>]) -> FeatureSet + Send + Sync>;

// DD:F-1 — Provide NLTK SequentialBackoffTagger dynamic delegation via Send + Sync BackoffTagger.
// DD:DQ-105 — Bound backoff chain delegation depth with NlpLimits::max_backoff_depth.
/// Thread-safe sequential backoff tagger trait supporting dynamic `Option<Arc<dyn BackoffTagger>>` chains.
pub trait BackoffTagger: TaggerI {
    /// Choose a tag for `tokens[index]` given preceding `history` without consulting the backoff.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn choose_tag(
        &self,
        tokens: &[&str],
        index: usize,
        history: &[Option<String>],
    ) -> Result<Option<String>>;

    /// Return this tagger's optional backoff tagger.
    fn backoff(&self) -> Option<&Arc<dyn BackoffTagger>>;

    /// Return the configured resource limits for this tagger.
    fn limits(&self) -> NlpLimits {
        NlpLimits::default()
    }

    /// Tag `tokens[index]` by trying `self` and walking the backoff chain up to `max_backoff_depth`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    fn tag_one(
        &self,
        tokens: &[&str],
        index: usize,
        history: &[Option<String>],
    ) -> Result<Option<String>> {
        let max_depth = self.limits().max_backoff_depth;
        if let Some(tag) = self.choose_tag(tokens, index, history)? {
            return Ok(Some(tag));
        }
        let mut depth: usize = 1;
        let mut cursor = self.backoff();
        while let Some(next) = cursor {
            if depth >= max_depth {
                return Err(NltkError::invalid_argument(
                    "backoff",
                    format!("backoff chain depth exceeds maximum limit of {max_depth}"),
                ));
            }
            if let Some(tag) = next.choose_tag(tokens, index, history)? {
                return Ok(Some(tag));
            }
            depth += 1;
            cursor = next.backoff();
        }
        Ok(None)
    }
}

fn validate_backoff_chain(
    backoff: &Option<Arc<dyn BackoffTagger>>,
    limits: &NlpLimits,
) -> Result<()> {
    limits.validate()?;
    let mut depth: usize = 1;
    let mut cursor = backoff.as_ref();
    while let Some(next) = cursor {
        depth += 1;
        if depth > limits.max_backoff_depth {
            return Err(NltkError::invalid_argument(
                "backoff",
                format!(
                    "backoff chain depth {depth} exceeds maximum limit of {}",
                    limits.max_backoff_depth
                ),
            ));
        }
        cursor = next.backoff();
    }
    Ok(())
}

fn tag_sequence_with_backoff(
    tagger: &dyn BackoffTagger,
    tokens: &[&str],
    limits: &NlpLimits,
) -> Result<Vec<TaggedToken>> {
    if tokens.len() > limits.max_tag_sentence_len {
        return Err(NltkError::invalid_argument(
            "tokens",
            format!(
                "sentence length {} exceeds maximum limit of {}",
                tokens.len(),
                limits.max_tag_sentence_len
            ),
        ));
    }
    let mut history: Vec<Option<String>> = Vec::with_capacity(tokens.len());
    let mut output: Vec<TaggedToken> = Vec::with_capacity(tokens.len());
    for (idx, &tok) in tokens.iter().enumerate() {
        let chosen = tagger.tag_one(tokens, idx, &history)?;
        history.push(chosen.clone());
        output.push((tok.to_owned(), chosen));
    }
    Ok(output)
}

// ---------------------------------------------------------------------------
// 1. DefaultTagger
// ---------------------------------------------------------------------------

// DD:DQ-105 — Implement DefaultTagger assigning a fixed fallback tag to every token.
/// Sequential tagger that assigns the same fixed tag to every token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefaultTagger {
    tag: String,
    limits: NlpLimits,
}

impl DefaultTagger {
    /// Create a [`DefaultTagger`] assigning `tag` to all tokens.
    pub fn new(tag: impl Into<String>) -> Self {
        Self {
            tag: tag.into(),
            limits: NlpLimits::default(),
        }
    }

    /// Create a [`DefaultTagger`] with explicit [`NlpLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_limits(tag: impl Into<String>, limits: NlpLimits) -> Result<Self> {
        limits.validate()?;
        Ok(Self {
            tag: tag.into(),
            limits,
        })
    }

    /// Return the fixed tag assigned by this tagger.
    pub fn default_tag(&self) -> &str {
        &self.tag
    }
}

impl TaggerI for DefaultTagger {
    fn tag(&self, tokens: &[&str]) -> Result<Vec<TaggedToken>> {
        tag_sequence_with_backoff(self, tokens, &self.limits)
    }
}

impl BackoffTagger for DefaultTagger {
    fn choose_tag(
        &self,
        _tokens: &[&str],
        _index: usize,
        _history: &[Option<String>],
    ) -> Result<Option<String>> {
        Ok(Some(self.tag.clone()))
    }

    fn backoff(&self) -> Option<&Arc<dyn BackoffTagger>> {
        None
    }

    fn limits(&self) -> NlpLimits {
        self.limits
    }
}

// ---------------------------------------------------------------------------
// 2. RegexpTagger
// ---------------------------------------------------------------------------

// DD:DQ-105 — Implement RegexpTagger backed by BoundedRegex with start-anchored Python re.match parity.
/// Sequential tagger matching tokens in order against a list of ReDoS-bounded regular expressions.
#[derive(Clone)]
pub struct RegexpTagger {
    rules: Vec<(BoundedRegex, String)>,
    backoff: Option<Arc<dyn BackoffTagger>>,
    limits: NlpLimits,
}

impl RegexpTagger {
    /// Construct a [`RegexpTagger`] from `(pattern, tag)` pairs using default [`RedosLimits`].
    ///
    /// Patterns are anchored at the start of each token (`\A(?:...)`) to match Python NLTK's
    /// `re.match` semantics.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(
        patterns: Vec<(String, String)>,
        backoff: Option<Arc<dyn BackoffTagger>>,
    ) -> Result<Self> {
        Self::with_limits(
            patterns,
            backoff,
            RedosLimits::default(),
            NlpLimits::default(),
        )
    }

    /// Construct a [`RegexpTagger`] with explicit [`RedosLimits`] and [`NlpLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_limits(
        patterns: Vec<(String, String)>,
        backoff: Option<Arc<dyn BackoffTagger>>,
        redos_limits: RedosLimits,
        limits: NlpLimits,
    ) -> Result<Self> {
        validate_backoff_chain(&backoff, &limits)?;
        if patterns.len() > limits.max_rules {
            return Err(NltkError::invalid_argument(
                "patterns",
                format!(
                    "pattern count {} exceeds maximum limit of {}",
                    patterns.len(),
                    limits.max_rules
                ),
            ));
        }
        let mut compiled = Vec::with_capacity(patterns.len());
        for (pattern, tag) in patterns {
            // Check raw pattern length first, then anchor at token start to match Python re.match.
            let _raw_check = BoundedRegex::new(&pattern, redos_limits)?;
            let anchored = format!("\\A(?:{pattern})");
            let regex = BoundedRegex::new(&anchored, redos_limits)?;
            compiled.push((regex, tag));
        }
        Ok(Self {
            rules: compiled,
            backoff,
            limits,
        })
    }

    /// Return the number of compiled `(pattern, tag)` rules.
    pub fn size(&self) -> usize {
        self.rules.len()
    }
}

impl TaggerI for RegexpTagger {
    fn tag(&self, tokens: &[&str]) -> Result<Vec<TaggedToken>> {
        tag_sequence_with_backoff(self, tokens, &self.limits)
    }
}

impl BackoffTagger for RegexpTagger {
    fn choose_tag(
        &self,
        tokens: &[&str],
        index: usize,
        _history: &[Option<String>],
    ) -> Result<Option<String>> {
        let Some(&token) = tokens.get(index) else {
            return Ok(None);
        };
        for (regex, tag) in &self.rules {
            if regex.is_match(token)? {
                return Ok(Some(tag.clone()));
            }
        }
        Ok(None)
    }

    fn backoff(&self) -> Option<&Arc<dyn BackoffTagger>> {
        self.backoff.as_ref()
    }

    fn limits(&self) -> NlpLimits {
        self.limits
    }
}

// ---------------------------------------------------------------------------
// Shared context-table training helper (ContextTagger semantics)
// ---------------------------------------------------------------------------

fn train_context_table<K, F>(
    train: &[Vec<TaggedToken>],
    backoff: &Option<Arc<dyn BackoffTagger>>,
    cutoff: usize,
    limits: &NlpLimits,
    context_fn: F,
) -> Result<BTreeMap<K, String>>
where
    K: Ord + Clone,
    F: Fn(&[&str], usize, &[Option<String>]) -> Option<K>,
{
    if train.is_empty() {
        return Err(NltkError::invalid_argument(
            "train",
            "training corpus must not be empty",
        ));
    }
    let mut useful_contexts: BTreeSet<K> = BTreeSet::new();
    let mut cfd: ConditionalFreqDist<K, String> = ConditionalFreqDist::new();

    for sentence in train {
        if sentence.len() > limits.max_tag_sentence_len {
            return Err(NltkError::invalid_argument(
                "train",
                format!(
                    "training sentence length {} exceeds limit of {}",
                    sentence.len(),
                    limits.max_tag_sentence_len
                ),
            ));
        }
        let tokens = untag_refs(sentence);
        let tags: Vec<Option<String>> = sentence.iter().map(|(_, t)| t.clone()).collect();

        for (index, (_, tag_opt)) in sentence.iter().enumerate() {
            let Some(tag) = tag_opt else {
                continue;
            };
            let Some(ctx) = context_fn(&tokens, index, &tags[..index]) else {
                continue;
            };
            cfd.increment(ctx.clone(), tag.clone())?;
            let backoff_matches = match backoff {
                None => false,
                Some(b) => {
                    b.tag_one(&tokens, index, &tags[..index])?.as_deref() == Some(tag.as_str())
                }
            };
            if !backoff_matches {
                useful_contexts.insert(ctx);
            }
        }
    }

    let mut table: BTreeMap<K, String> = BTreeMap::new();
    for ctx in useful_contexts {
        if let Some(fd) = cfd.get(&ctx)
            && let Some(best_tag) = fd.max()
        {
            let hits = fd.count(best_tag) as usize;
            if hits > cutoff {
                if table.len() >= limits.max_features {
                    return Err(NltkError::invalid_argument(
                        "max_features",
                        format!(
                            "context table size exceeds maximum limit of {}",
                            limits.max_features
                        ),
                    ));
                }
                table.insert(ctx, best_tag.clone());
            }
        }
    }
    Ok(table)
}

// ---------------------------------------------------------------------------
// 3. AffixTagger
// ---------------------------------------------------------------------------

// DD:DQ-105 — Implement AffixTagger with UTF-8 char-boundary prefix/suffix extraction.
/// Context tagger that predicts a token's tag from a fixed-length prefix or suffix substring.
#[derive(Clone)]
pub struct AffixTagger {
    affix_length: isize,
    min_word_length: usize,
    context_to_tag: BTreeMap<String, String>,
    backoff: Option<Arc<dyn BackoffTagger>>,
    limits: NlpLimits,
}

impl AffixTagger {
    /// Train an [`AffixTagger`] using default parameters (`affix_length = -3`,
    /// `min_stem_length = 2`, `cutoff = 0`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn train(
        train: &[Vec<TaggedToken>],
        backoff: Option<Arc<dyn BackoffTagger>>,
    ) -> Result<Self> {
        Self::train_with_options(
            train,
            DEFAULT_AFFIX_LENGTH,
            DEFAULT_MIN_STEM_LENGTH,
            backoff,
            DEFAULT_CONTEXT_CUTOFF,
            NlpLimits::default(),
        )
    }

    /// Train an [`AffixTagger`] with explicit `affix_length`, `min_stem_length`, `backoff`,
    /// `cutoff`, and [`NlpLimits`].
    ///
    /// Positive `affix_length` extracts prefixes; negative `affix_length` extracts suffixes.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn train_with_options(
        train: &[Vec<TaggedToken>],
        affix_length: isize,
        min_stem_length: usize,
        backoff: Option<Arc<dyn BackoffTagger>>,
        cutoff: usize,
        limits: NlpLimits,
    ) -> Result<Self> {
        validate_backoff_chain(&backoff, &limits)?;
        if affix_length == 0 {
            return Err(NltkError::invalid_argument(
                "affix_length",
                "affix_length must not be zero",
            ));
        }
        let min_word_length = min_stem_length.saturating_add(affix_length.unsigned_abs());
        let table = train_context_table(train, &backoff, cutoff, &limits, |tokens, index, _| {
            extract_affix(tokens.get(index).copied()?, affix_length, min_word_length)
        })?;
        Ok(Self {
            affix_length,
            min_word_length,
            context_to_tag: table,
            backoff,
            limits,
        })
    }

    /// Construct an [`AffixTagger`] directly from a pre-built `affix -> tag` table.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_model(
        model: BTreeMap<String, String>,
        affix_length: isize,
        min_stem_length: usize,
        backoff: Option<Arc<dyn BackoffTagger>>,
        limits: NlpLimits,
    ) -> Result<Self> {
        validate_backoff_chain(&backoff, &limits)?;
        if affix_length == 0 {
            return Err(NltkError::invalid_argument(
                "affix_length",
                "affix_length must not be zero",
            ));
        }
        let min_word_length = min_stem_length.saturating_add(affix_length.unsigned_abs());
        Ok(Self {
            affix_length,
            min_word_length,
            context_to_tag: model,
            backoff,
            limits,
        })
    }

    /// Return the number of entries in the affix lookup table.
    pub fn size(&self) -> usize {
        self.context_to_tag.len()
    }
}

fn extract_affix(token: &str, affix_length: isize, min_word_length: usize) -> Option<String> {
    let char_len = token.chars().count();
    if char_len < min_word_length {
        return None;
    }
    let abs_len = affix_length.unsigned_abs();
    if affix_length > 0 {
        Some(token.chars().take(abs_len).collect())
    } else {
        Some(token.chars().skip(char_len - abs_len).collect())
    }
}

impl TaggerI for AffixTagger {
    fn tag(&self, tokens: &[&str]) -> Result<Vec<TaggedToken>> {
        tag_sequence_with_backoff(self, tokens, &self.limits)
    }
}

impl BackoffTagger for AffixTagger {
    fn choose_tag(
        &self,
        tokens: &[&str],
        index: usize,
        _history: &[Option<String>],
    ) -> Result<Option<String>> {
        let Some(&tok) = tokens.get(index) else {
            return Ok(None);
        };
        let Some(ctx) = extract_affix(tok, self.affix_length, self.min_word_length) else {
            return Ok(None);
        };
        Ok(self.context_to_tag.get(&ctx).cloned())
    }

    fn backoff(&self) -> Option<&Arc<dyn BackoffTagger>> {
        self.backoff.as_ref()
    }

    fn limits(&self) -> NlpLimits {
        self.limits
    }
}

// ---------------------------------------------------------------------------
// 4–7. NgramTagger, UnigramTagger, BigramTagger, TrigramTagger
// ---------------------------------------------------------------------------

/// Context key `(preceding_tags, current_word)` used by [`NgramTagger`].
pub type NgramContext = (Vec<Option<String>>, String);

// DD:DQ-105 — Implement deterministic BTreeMap-backed NgramTagger with cutoff and backoff pruning.
/// Sequential tagger choosing a token's tag from its surface word and preceding `n - 1` tags.
#[derive(Clone)]
pub struct NgramTagger {
    n: usize,
    context_to_tag: BTreeMap<NgramContext, String>,
    backoff: Option<Arc<dyn BackoffTagger>>,
    limits: NlpLimits,
}

impl NgramTagger {
    /// Train an `n`-gram tagger on `train` with optional `backoff` and frequency `cutoff`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn train(
        n: usize,
        train: &[Vec<TaggedToken>],
        backoff: Option<Arc<dyn BackoffTagger>>,
        cutoff: usize,
    ) -> Result<Self> {
        Self::train_with_limits(n, train, backoff, cutoff, NlpLimits::default())
    }

    /// Train an `n`-gram tagger with explicit [`NlpLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn train_with_limits(
        n: usize,
        train: &[Vec<TaggedToken>],
        backoff: Option<Arc<dyn BackoffTagger>>,
        cutoff: usize,
        limits: NlpLimits,
    ) -> Result<Self> {
        validate_backoff_chain(&backoff, &limits)?;
        if n == 0 || n > limits.max_ngram_order {
            return Err(NltkError::invalid_argument(
                "n",
                format!("n-gram order {n} must be in 1..={}", limits.max_ngram_order),
            ));
        }
        let table = train_context_table(
            train,
            &backoff,
            cutoff,
            &limits,
            |tokens, index, history| ngram_context(n, tokens, index, history),
        )?;
        Ok(Self {
            n,
            context_to_tag: table,
            backoff,
            limits,
        })
    }

    /// Construct an [`NgramTagger`] directly from a pre-built context-to-tag map.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_model(
        n: usize,
        model: BTreeMap<NgramContext, String>,
        backoff: Option<Arc<dyn BackoffTagger>>,
        limits: NlpLimits,
    ) -> Result<Self> {
        validate_backoff_chain(&backoff, &limits)?;
        if n == 0 || n > limits.max_ngram_order {
            return Err(NltkError::invalid_argument(
                "n",
                format!("n-gram order {n} must be in 1..={}", limits.max_ngram_order),
            ));
        }
        Ok(Self {
            n,
            context_to_tag: model,
            backoff,
            limits,
        })
    }

    /// Return the n-gram order `n`.
    pub const fn order(&self) -> usize {
        self.n
    }

    /// Return the number of stored context-to-tag entries.
    pub fn size(&self) -> usize {
        self.context_to_tag.len()
    }
}

fn ngram_context(
    n: usize,
    tokens: &[&str],
    index: usize,
    history: &[Option<String>],
) -> Option<NgramContext> {
    let &word = tokens.get(index)?;
    let start = index.saturating_sub(n - 1);
    let end = index.min(history.len());
    let tag_ctx = if start <= end {
        history[start..end].to_vec()
    } else {
        Vec::new()
    };
    Some((tag_ctx, word.to_owned()))
}

impl TaggerI for NgramTagger {
    fn tag(&self, tokens: &[&str]) -> Result<Vec<TaggedToken>> {
        tag_sequence_with_backoff(self, tokens, &self.limits)
    }
}

impl BackoffTagger for NgramTagger {
    fn choose_tag(
        &self,
        tokens: &[&str],
        index: usize,
        history: &[Option<String>],
    ) -> Result<Option<String>> {
        let Some(ctx) = ngram_context(self.n, tokens, index, history) else {
            return Ok(None);
        };
        Ok(self.context_to_tag.get(&ctx).cloned())
    }

    fn backoff(&self) -> Option<&Arc<dyn BackoffTagger>> {
        self.backoff.as_ref()
    }

    fn limits(&self) -> NlpLimits {
        self.limits
    }
}

// DD:DQ-105 — Provide UnigramTagger, BigramTagger, and TrigramTagger specializations over NgramTagger.
/// Unigram tagger (`n = 1`) mapping each observed word directly to its most frequent training tag.
#[derive(Clone)]
pub struct UnigramTagger {
    inner: NgramTagger,
}

impl UnigramTagger {
    /// Train a [`UnigramTagger`] on `train`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn train(
        train: &[Vec<TaggedToken>],
        backoff: Option<Arc<dyn BackoffTagger>>,
        cutoff: usize,
    ) -> Result<Self> {
        Ok(Self {
            inner: NgramTagger::train(1, train, backoff, cutoff)?,
        })
    }

    /// Construct a [`UnigramTagger`] from a `word -> tag` dictionary.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_model(
        model: BTreeMap<String, String>,
        backoff: Option<Arc<dyn BackoffTagger>>,
    ) -> Result<Self> {
        let converted: BTreeMap<NgramContext, String> = model
            .into_iter()
            .map(|(w, t)| ((Vec::new(), w), t))
            .collect();
        Ok(Self {
            inner: NgramTagger::from_model(1, converted, backoff, NlpLimits::default())?,
        })
    }

    /// Return the number of stored unigram entries.
    pub fn size(&self) -> usize {
        self.inner.size()
    }
}

impl TaggerI for UnigramTagger {
    fn tag(&self, tokens: &[&str]) -> Result<Vec<TaggedToken>> {
        self.inner.tag(tokens)
    }
}

impl BackoffTagger for UnigramTagger {
    fn choose_tag(
        &self,
        tokens: &[&str],
        index: usize,
        history: &[Option<String>],
    ) -> Result<Option<String>> {
        self.inner.choose_tag(tokens, index, history)
    }

    fn backoff(&self) -> Option<&Arc<dyn BackoffTagger>> {
        self.inner.backoff()
    }

    fn limits(&self) -> NlpLimits {
        self.inner.limits()
    }
}

/// Bigram tagger (`n = 2`) conditioning each token's tag on the word and immediately preceding tag.
#[derive(Clone)]
pub struct BigramTagger {
    inner: NgramTagger,
}

impl BigramTagger {
    /// Train a [`BigramTagger`] on `train`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn train(
        train: &[Vec<TaggedToken>],
        backoff: Option<Arc<dyn BackoffTagger>>,
        cutoff: usize,
    ) -> Result<Self> {
        Ok(Self {
            inner: NgramTagger::train(2, train, backoff, cutoff)?,
        })
    }

    /// Return the number of stored bigram entries.
    pub fn size(&self) -> usize {
        self.inner.size()
    }
}

impl TaggerI for BigramTagger {
    fn tag(&self, tokens: &[&str]) -> Result<Vec<TaggedToken>> {
        self.inner.tag(tokens)
    }
}

impl BackoffTagger for BigramTagger {
    fn choose_tag(
        &self,
        tokens: &[&str],
        index: usize,
        history: &[Option<String>],
    ) -> Result<Option<String>> {
        self.inner.choose_tag(tokens, index, history)
    }

    fn backoff(&self) -> Option<&Arc<dyn BackoffTagger>> {
        self.inner.backoff()
    }

    fn limits(&self) -> NlpLimits {
        self.inner.limits()
    }
}

/// Trigram tagger (`n = 3`) conditioning each token's tag on the word and two preceding tags.
#[derive(Clone)]
pub struct TrigramTagger {
    inner: NgramTagger,
}

impl TrigramTagger {
    /// Train a [`TrigramTagger`] on `train`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn train(
        train: &[Vec<TaggedToken>],
        backoff: Option<Arc<dyn BackoffTagger>>,
        cutoff: usize,
    ) -> Result<Self> {
        Ok(Self {
            inner: NgramTagger::train(3, train, backoff, cutoff)?,
        })
    }

    /// Return the number of stored trigram entries.
    pub fn size(&self) -> usize {
        self.inner.size()
    }
}

impl TaggerI for TrigramTagger {
    fn tag(&self, tokens: &[&str]) -> Result<Vec<TaggedToken>> {
        self.inner.tag(tokens)
    }
}

impl BackoffTagger for TrigramTagger {
    fn choose_tag(
        &self,
        tokens: &[&str],
        index: usize,
        history: &[Option<String>],
    ) -> Result<Option<String>> {
        self.inner.choose_tag(tokens, index, history)
    }

    fn backoff(&self) -> Option<&Arc<dyn BackoffTagger>> {
        self.inner.backoff()
    }

    fn limits(&self) -> NlpLimits {
        self.inner.limits()
    }
}

// ---------------------------------------------------------------------------
// 8–9. ClassifierBasedTagger & ClassifierBasedPOSTagger
// ---------------------------------------------------------------------------

// DD:DQ-105 — Implement ClassifierBasedTagger consuming layer-4 ClassifierI<String>.
/// Sequential backoff tagger delegating per-token tag classification to a [`ClassifierI<String>`].
#[derive(Clone)]
pub struct ClassifierBasedTagger {
    classifier: Arc<dyn ClassifierI<String>>,
    feature_detector: FeatureDetector,
    backoff: Option<Arc<dyn BackoffTagger>>,
    cutoff_prob: Option<f64>,
    limits: NlpLimits,
}

impl ClassifierBasedTagger {
    /// Construct a [`ClassifierBasedTagger`] from an already-trained `classifier` and `feature_detector`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_classifier(
        classifier: Arc<dyn ClassifierI<String>>,
        feature_detector: FeatureDetector,
        backoff: Option<Arc<dyn BackoffTagger>>,
        cutoff_prob: Option<f64>,
        limits: NlpLimits,
    ) -> Result<Self> {
        validate_backoff_chain(&backoff, &limits)?;
        validate_cutoff_prob(cutoff_prob)?;
        Ok(Self {
            classifier,
            feature_detector,
            backoff,
            cutoff_prob,
            limits,
        })
    }

    /// Train a [`ClassifierBasedTagger`] using [`NaiveBayesClassifier::train`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn train(
        train: &[Vec<TaggedToken>],
        feature_detector: FeatureDetector,
        backoff: Option<Arc<dyn BackoffTagger>>,
        cutoff_prob: Option<f64>,
    ) -> Result<Self> {
        Self::train_with_builder(
            train,
            feature_detector,
            |labeled| {
                let nb = NaiveBayesClassifier::train(labeled)?;
                Ok(Arc::new(nb) as Arc<dyn ClassifierI<String>>)
            },
            backoff,
            cutoff_prob,
            NlpLimits::default(),
        )
    }

    /// Train a [`ClassifierBasedTagger`] using a caller-supplied classifier `builder`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn train_with_builder<B>(
        train: &[Vec<TaggedToken>],
        feature_detector: FeatureDetector,
        builder: B,
        backoff: Option<Arc<dyn BackoffTagger>>,
        cutoff_prob: Option<f64>,
        limits: NlpLimits,
    ) -> Result<Self>
    where
        B: FnOnce(&[(FeatureSet, String)]) -> Result<Arc<dyn ClassifierI<String>>>,
    {
        validate_backoff_chain(&backoff, &limits)?;
        validate_cutoff_prob(cutoff_prob)?;
        if train.is_empty() {
            return Err(NltkError::invalid_argument(
                "train",
                "training corpus must not be empty",
            ));
        }

        let mut labeled: Vec<(FeatureSet, String)> = Vec::new();
        for sentence in train {
            if sentence.len() > limits.max_tag_sentence_len {
                return Err(NltkError::invalid_argument(
                    "train",
                    format!(
                        "training sentence length {} exceeds limit of {}",
                        sentence.len(),
                        limits.max_tag_sentence_len
                    ),
                ));
            }
            let tokens = untag_refs(sentence);
            let mut history: Vec<Option<String>> = Vec::with_capacity(sentence.len());
            for (index, (_, tag_opt)) in sentence.iter().enumerate() {
                if let Some(tag) = tag_opt {
                    let fs = (feature_detector)(&tokens, index, &history);
                    labeled.push((fs, tag.clone()));
                }
                history.push(tag_opt.clone());
            }
        }
        if labeled.is_empty() {
            return Err(NltkError::invalid_argument(
                "train",
                "training corpus contains no labeled tokens",
            ));
        }
        let classifier = builder(&labeled)?;
        Ok(Self {
            classifier,
            feature_detector,
            backoff,
            cutoff_prob,
            limits,
        })
    }

    /// Return a reference to the underlying classifier.
    pub fn classifier(&self) -> &Arc<dyn ClassifierI<String>> {
        &self.classifier
    }

    /// Extract features for `tokens[index]` given preceding `history`.
    pub fn detect_features(
        &self,
        tokens: &[&str],
        index: usize,
        history: &[Option<String>],
    ) -> FeatureSet {
        (self.feature_detector)(tokens, index, history)
    }
}

fn validate_cutoff_prob(cutoff_prob: Option<f64>) -> Result<()> {
    if let Some(p) = cutoff_prob
        && (!p.is_finite() || !(0.0..=1.0).contains(&p))
    {
        return Err(NltkError::invalid_argument(
            "cutoff_prob",
            "cutoff_prob must be finite and within [0.0, 1.0]",
        ));
    }
    Ok(())
}

impl TaggerI for ClassifierBasedTagger {
    fn tag(&self, tokens: &[&str]) -> Result<Vec<TaggedToken>> {
        tag_sequence_with_backoff(self, tokens, &self.limits)
    }
}

impl BackoffTagger for ClassifierBasedTagger {
    fn choose_tag(
        &self,
        tokens: &[&str],
        index: usize,
        history: &[Option<String>],
    ) -> Result<Option<String>> {
        if index >= tokens.len() {
            return Ok(None);
        }
        let fs = (self.feature_detector)(tokens, index, history);
        match self.cutoff_prob {
            None => Ok(Some(self.classifier.classify(&fs)?)),
            Some(cutoff) => {
                let pdist = self.classifier.prob_classify(&fs)?;
                let Some(best) = pdist.max() else {
                    return Ok(None);
                };
                if pdist.prob(best) >= cutoff {
                    Ok(Some(best.clone()))
                } else {
                    Ok(None)
                }
            }
        }
    }

    fn backoff(&self) -> Option<&Arc<dyn BackoffTagger>> {
        self.backoff.as_ref()
    }

    fn limits(&self) -> NlpLimits {
        self.limits
    }
}

// DD:DQ-105 — Implement ClassifierBasedPOSTagger with NLTK's 13-feature POS detector.
/// Classifier-based POS tagger using NLTK's standard 13-feature lexical/contextual POS detector.
#[derive(Clone)]
pub struct ClassifierBasedPOSTagger {
    inner: ClassifierBasedTagger,
}

impl ClassifierBasedPOSTagger {
    /// Train a [`ClassifierBasedPOSTagger`] using [`NaiveBayesClassifier::train`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn train(
        train: &[Vec<TaggedToken>],
        backoff: Option<Arc<dyn BackoffTagger>>,
        cutoff_prob: Option<f64>,
    ) -> Result<Self> {
        let detector: FeatureDetector = Arc::new(pos_feature_detector);
        Ok(Self {
            inner: ClassifierBasedTagger::train(train, detector, backoff, cutoff_prob)?,
        })
    }

    /// Train a [`ClassifierBasedPOSTagger`] with a custom classifier `builder` and [`NlpLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn train_with_builder<B>(
        train: &[Vec<TaggedToken>],
        builder: B,
        backoff: Option<Arc<dyn BackoffTagger>>,
        cutoff_prob: Option<f64>,
        limits: NlpLimits,
    ) -> Result<Self>
    where
        B: FnOnce(&[(FeatureSet, String)]) -> Result<Arc<dyn ClassifierI<String>>>,
    {
        let detector: FeatureDetector = Arc::new(pos_feature_detector);
        Ok(Self {
            inner: ClassifierBasedTagger::train_with_builder(
                train,
                detector,
                builder,
                backoff,
                cutoff_prob,
                limits,
            )?,
        })
    }

    /// Extract NLTK's standard 13 POS features for `tokens[index]` given `history`.
    pub fn feature_detector(
        tokens: &[&str],
        index: usize,
        history: &[Option<String>],
    ) -> FeatureSet {
        pos_feature_detector(tokens, index, history)
    }

    /// Return a reference to the underlying classifier.
    pub fn classifier(&self) -> &Arc<dyn ClassifierI<String>> {
        self.inner.classifier()
    }
}

impl TaggerI for ClassifierBasedPOSTagger {
    fn tag(&self, tokens: &[&str]) -> Result<Vec<TaggedToken>> {
        self.inner.tag(tokens)
    }
}

impl BackoffTagger for ClassifierBasedPOSTagger {
    fn choose_tag(
        &self,
        tokens: &[&str],
        index: usize,
        history: &[Option<String>],
    ) -> Result<Option<String>> {
        self.inner.choose_tag(tokens, index, history)
    }

    fn backoff(&self) -> Option<&Arc<dyn BackoffTagger>> {
        self.inner.backoff()
    }

    fn limits(&self) -> NlpLimits {
        self.inner.limits()
    }
}

fn pos_feature_detector(tokens: &[&str], index: usize, history: &[Option<String>]) -> FeatureSet {
    let word = tokens.get(index).copied().unwrap_or("");
    let (prevword, prevprevword, prevtag, prevprevtag): (
        Option<String>,
        Option<String>,
        Option<String>,
        Option<String>,
    ) = if index == 0 {
        (None, None, None, None)
    } else if index == 1 {
        (
            tokens.first().map(|w| w.to_lowercase()),
            None,
            history.first().and_then(Clone::clone),
            None,
        )
    } else {
        (
            tokens.get(index - 1).map(|w| w.to_lowercase()),
            tokens.get(index - 2).map(|w| w.to_lowercase()),
            history.get(index - 1).and_then(Clone::clone),
            history.get(index - 2).and_then(Clone::clone),
        )
    };

    let lower = word.to_lowercase();
    let shape = classify_word_shape(word);

    let mut features = FeatureSet::new();
    features.insert("prevtag".to_owned(), opt_str_feature(prevtag.as_deref()));
    features.insert(
        "prevprevtag".to_owned(),
        opt_str_feature(prevprevtag.as_deref()),
    );
    features.insert("word".to_owned(), FeatureValue::String(word.to_owned()));
    features.insert("word.lower".to_owned(), FeatureValue::String(lower.clone()));
    features.insert(
        "suffix3".to_owned(),
        FeatureValue::String(last_n_chars(&lower, 3)),
    );
    features.insert(
        "suffix2".to_owned(),
        FeatureValue::String(last_n_chars(&lower, 2)),
    );
    features.insert(
        "suffix1".to_owned(),
        FeatureValue::String(last_n_chars(&lower, 1)),
    );
    features.insert(
        "prevprevword".to_owned(),
        opt_str_feature(prevprevword.as_deref()),
    );
    features.insert("prevword".to_owned(), opt_str_feature(prevword.as_deref()));
    features.insert(
        "prevtag+word".to_owned(),
        FeatureValue::String(format!("{}+{lower}", py_opt_str(prevtag.as_deref()))),
    );
    features.insert(
        "prevprevtag+word".to_owned(),
        FeatureValue::String(format!("{}+{lower}", py_opt_str(prevprevtag.as_deref()))),
    );
    features.insert(
        "prevword+word".to_owned(),
        FeatureValue::String(format!("{}+{lower}", py_opt_str(prevword.as_deref()))),
    );
    features.insert("shape".to_owned(), FeatureValue::String(shape.to_owned()));
    features
}

fn opt_str_feature(val: Option<&str>) -> FeatureValue {
    match val {
        Some(s) => FeatureValue::String(s.to_owned()),
        None => FeatureValue::None,
    }
}

fn py_opt_str(val: Option<&str>) -> &str {
    match val {
        Some(s) => s,
        None => "None",
    }
}

fn last_n_chars(s: &str, n: usize) -> String {
    let count = s.chars().count();
    if count <= n {
        s.to_owned()
    } else {
        s.chars().skip(count - n).collect()
    }
}

/// Linear-time word shape classification matching NLTK's `ClassifierBasedPOSTagger.feature_detector`.
fn classify_word_shape(word: &str) -> &'static str {
    if is_number_shape(word) {
        "number"
    } else if !word.is_empty() && word.chars().all(|c| !is_word_char(c)) {
        "punct"
    } else if is_upcase_shape(word) {
        "upcase"
    } else if !word.is_empty() && word.chars().all(|c| c.is_ascii_lowercase()) {
        "downcase"
    } else if !word.is_empty() && word.chars().all(is_word_char) {
        "mixedcase"
    } else {
        "other"
    }
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Matches Python `r"[0-9]+(\.[0-9]*)?|[0-9]*\.[0-9]+$"` anchored at start.
fn is_number_shape(word: &str) -> bool {
    let bytes = word.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let mut i = 0;
    let mut digits_before = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        digits_before += 1;
        i += 1;
    }
    if digits_before > 0 {
        if i == bytes.len() {
            return true;
        }
        if bytes[i] == b'.' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            return i == bytes.len();
        }
        return false;
    }
    if bytes[i] == b'.' {
        i += 1;
        let mut digits_after = 0;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            digits_after += 1;
            i += 1;
        }
        return digits_after > 0 && i == bytes.len();
    }
    false
}

/// Matches `[A-Z][a-z]+$`.
fn is_upcase_shape(word: &str) -> bool {
    let mut chars = word.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_uppercase() {
        return false;
    }
    let mut count = 0usize;
    for ch in chars {
        if !ch.is_ascii_lowercase() {
            return false;
        }
        count += 1;
    }
    count > 0
}
