//! Unsupervised Punkt sentence-boundary trainer (`PunktTrainer`) and configuration.

use std::collections::BTreeSet;

use nltk_resf_core::probability::FreqDist;
use nltk_resf_infra::error::{NltkError, Result};

use super::{
    ORTHO_BEG_UC, ORTHO_MID_UC, PunktLanguageVars, PunktParameters, PunktToken,
    annotate_first_pass, is_non_punct_type, ortho_flag, tokenize_words_for_punkt,
};
use crate::tokenize::TokenizeLimits;

// DD:DQ-55 — Separate all PunktTrainer statistical thresholds as named pub const defaults.
/// Default cut-off score for classifying a period-final token as an abbreviation (`0.3`).
pub const DEFAULT_PUNKT_ABBREV: f64 = 0.3;
/// Default flag controlling whether the non-period abbreviation penalty is disabled (`false`).
pub const DEFAULT_PUNKT_IGNORE_ABBREV_PENALTY: bool = false;
/// Default upper frequency cut-off for Mikheev's rare abbreviation detection (`5`).
pub const DEFAULT_PUNKT_ABBREV_BACKOFF: u64 = 5;
/// Default minimum Dunning log-likelihood required for a collocation (`7.88`).
pub const DEFAULT_PUNKT_COLLOCATION: f64 = 7.88;
/// Default minimum Dunning log-likelihood required for a frequent sentence starter (`30.0`).
pub const DEFAULT_PUNKT_SENT_STARTER: f64 = 30.0;
/// Default minimum bigram count required in addition to log-likelihood for collocations (`1`).
pub const DEFAULT_PUNKT_MIN_COLLOC_FREQ: u64 = 1;
/// Default flag for considering all period-final bigrams as collocation candidates (`false`).
pub const DEFAULT_PUNKT_INCLUDE_ALL_COLLOCS: bool = false;
/// Default flag for considering abbreviation bigrams as collocation candidates (`false`).
pub const DEFAULT_PUNKT_INCLUDE_ABBREV_COLLOCS: bool = false;

// DD:DQ-16 — Provide Default and builder methods on PunktTrainConfig.
// DD:DQ-55 — Expose configurable training thresholds for PunktTrainer.
/// Hyperparameter configuration for [`PunktTrainer`].
#[derive(Debug, Clone, PartialEq)]
pub struct PunktTrainConfig {
    /// Cut-off score for classifying a candidate token as an abbreviation.
    pub abbrev: f64,
    /// Disable the exponential penalty for occurrences without a final period when `true`.
    pub ignore_abbrev_penalty: bool,
    /// Upper frequency cut-off for rare abbreviation discovery.
    pub abbrev_backoff: u64,
    /// Minimal log-likelihood ratio for a bigram to be recorded as a collocation.
    pub collocation: f64,
    /// Minimal log-likelihood ratio for a word to be recorded as a frequent sentence starter.
    pub sent_starter: f64,
    /// Minimum count threshold (strictly exceeded) for candidate collocations.
    pub min_colloc_freq: u64,
    /// Consider all period-final bigrams as candidate collocations.
    pub include_all_collocs: bool,
    /// Consider abbreviation-led bigrams as candidate collocations.
    pub include_abbrev_collocs: bool,
    /// Input size limits enforced during training.
    pub limits: TokenizeLimits,
}

impl Default for PunktTrainConfig {
    fn default() -> Self {
        Self {
            abbrev: DEFAULT_PUNKT_ABBREV,
            ignore_abbrev_penalty: DEFAULT_PUNKT_IGNORE_ABBREV_PENALTY,
            abbrev_backoff: DEFAULT_PUNKT_ABBREV_BACKOFF,
            collocation: DEFAULT_PUNKT_COLLOCATION,
            sent_starter: DEFAULT_PUNKT_SENT_STARTER,
            min_colloc_freq: DEFAULT_PUNKT_MIN_COLLOC_FREQ,
            include_all_collocs: DEFAULT_PUNKT_INCLUDE_ALL_COLLOCS,
            include_abbrev_collocs: DEFAULT_PUNKT_INCLUDE_ABBREV_COLLOCS,
            limits: TokenizeLimits::default(),
        }
    }
}

impl PunktTrainConfig {
    /// Set the abbreviation cut-off score.
    pub fn with_abbrev(mut self, abbrev: f64) -> Self {
        self.abbrev = abbrev;
        self
    }

    /// Set whether to ignore the non-period abbreviation penalty.
    pub fn with_ignore_abbrev_penalty(mut self, ignore: bool) -> Self {
        self.ignore_abbrev_penalty = ignore;
        self
    }

    /// Set the rare abbreviation backoff frequency threshold.
    pub fn with_abbrev_backoff(mut self, backoff: u64) -> Self {
        self.abbrev_backoff = backoff;
        self
    }

    /// Set the collocation log-likelihood threshold.
    pub fn with_collocation(mut self, collocation: f64) -> Self {
        self.collocation = collocation;
        self
    }

    /// Set the frequent sentence starter log-likelihood threshold.
    pub fn with_sent_starter(mut self, sent_starter: f64) -> Self {
        self.sent_starter = sent_starter;
        self
    }

    /// Set the minimum collocation frequency bound.
    pub fn with_min_colloc_freq(mut self, min_colloc_freq: u64) -> Self {
        self.min_colloc_freq = min_colloc_freq;
        self
    }

    /// Enable or disable considering all period-final bigrams as collocations.
    pub fn with_include_all_collocs(mut self, include_all_collocs: bool) -> Self {
        self.include_all_collocs = include_all_collocs;
        self
    }

    /// Enable or disable considering abbreviation-led bigrams as collocations.
    pub fn with_include_abbrev_collocs(mut self, include_abbrev_collocs: bool) -> Self {
        self.include_abbrev_collocs = include_abbrev_collocs;
        self
    }

    /// Override the active [`TokenizeLimits`].
    pub fn with_limits(mut self, limits: TokenizeLimits) -> Self {
        self.limits = limits;
        self
    }

    fn validate(&self) -> Result<()> {
        if !self.abbrev.is_finite() {
            return Err(NltkError::invalid_argument(
                "abbrev",
                "Punkt abbrev threshold must be finite",
            ));
        }
        if !self.collocation.is_finite() {
            return Err(NltkError::invalid_argument(
                "collocation",
                "Punkt collocation threshold must be finite",
            ));
        }
        if !self.sent_starter.is_finite() {
            return Err(NltkError::invalid_argument(
                "sent_starter",
                "Punkt sent_starter threshold must be finite",
            ));
        }
        Ok(())
    }
}

// DD:F-3 — Guarantee deterministic unsupervised Punkt training via FreqDist and BTree collections.
// DD:DQ-55 — Implement Kiss & Strunk (2006) two-stage PunktTrainer with safe numeric bounds.
/// Unsupervised trainer that learns [`PunktParameters`] from plaintext corpora.
#[derive(Debug, Clone)]
pub struct PunktTrainer {
    params: PunktParameters,
    lang_vars: PunktLanguageVars,
    config: PunktTrainConfig,
    type_fdist: FreqDist<String>,
    num_period_toks: u64,
    collocation_fdist: FreqDist<(String, String)>,
    sent_starter_fdist: FreqDist<String>,
    sentbreak_count: u64,
    finalized: bool,
}

impl Default for PunktTrainer {
    fn default() -> Self {
        Self::new()
    }
}

impl PunktTrainer {
    /// Create a fresh [`PunktTrainer`] with default [`PunktLanguageVars`] and [`PunktTrainConfig`].
    pub fn new() -> Self {
        Self {
            params: PunktParameters::new(),
            lang_vars: PunktLanguageVars::default(),
            config: PunktTrainConfig::default(),
            type_fdist: FreqDist::new(),
            num_period_toks: 0,
            collocation_fdist: FreqDist::new(),
            sent_starter_fdist: FreqDist::new(),
            sentbreak_count: 0,
            finalized: true,
        }
    }

    /// Create a [`PunktTrainer`] with custom [`PunktTrainConfig`] and [`PunktLanguageVars`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_config(config: PunktTrainConfig, lang_vars: PunktLanguageVars) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            params: PunktParameters::new(),
            lang_vars,
            config,
            type_fdist: FreqDist::new(),
            num_period_toks: 0,
            collocation_fdist: FreqDist::new(),
            sent_starter_fdist: FreqDist::new(),
            sentbreak_count: 0,
            finalized: true,
        })
    }

    /// Borrow the active [`PunktTrainConfig`].
    pub fn config(&self) -> &PunktTrainConfig {
        &self.config
    }

    /// Borrow the active [`PunktLanguageVars`].
    pub fn lang_vars(&self) -> &PunktLanguageVars {
        &self.lang_vars
    }

    /// Collect statistics from `text`, optionally running [`Self::finalize_training`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn train(&mut self, text: &str, finalize: bool) -> Result<()> {
        self.config.validate()?;
        self.config.limits.check_input_bytes(text)?;
        let tokens = tokenize_words_for_punkt(&self.lang_vars, text);
        self.train_punkt_tokens(tokens)?;
        if finalize {
            self.finalize_training();
        }
        Ok(())
    }

    /// Collect statistics from a pre-tokenized slice of token strings.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn train_tokens(&mut self, tokens: &[&str], finalize: bool) -> Result<()> {
        self.config.validate()?;
        let total_bytes: usize = tokens.iter().map(|t| t.len()).sum();
        if total_bytes > self.config.limits.max_input_bytes {
            return Err(NltkError::invalid_argument(
                "tokens",
                format!(
                    "training token byte length {total_bytes} exceeds max_input_bytes ({})",
                    self.config.limits.max_input_bytes
                ),
            ));
        }
        let punkt_tokens: Vec<PunktToken> = tokens
            .iter()
            .map(|t| PunktToken::new((*t).to_owned(), false, false))
            .collect();
        self.train_punkt_tokens(punkt_tokens)?;
        if finalize {
            self.finalize_training();
        }
        Ok(())
    }

    fn train_punkt_tokens(&mut self, mut tokens: Vec<PunktToken>) -> Result<()> {
        self.finalized = false;

        let mut unique_types = BTreeSet::new();
        for tok in &tokens {
            self.type_fdist.increment(tok.typ.clone())?;
            if tok.period_final {
                self.num_period_toks = self.num_period_toks.saturating_add(1);
            }
            unique_types.insert(tok.typ.clone());
        }

        let reclassifications = self.reclassify_abbrev_types(&unique_types);
        for (abbr, score, is_add) in reclassifications {
            if score >= self.config.abbrev {
                if is_add {
                    self.params.abbrev_types.insert(abbr);
                }
            } else if !is_add {
                self.params.abbrev_types.remove(&abbr);
            }
        }

        annotate_first_pass(&mut tokens, &self.lang_vars, &self.params);
        self.collect_orthography_data(&tokens);
        self.sentbreak_count = self
            .sentbreak_count
            .saturating_add(tokens.iter().filter(|t| t.sentbreak).count() as u64);

        for window in tokens.windows(2) {
            let tok1 = &window[0];
            let tok2 = &window[1];
            if !tok1.period_final {
                continue;
            }

            if self.is_rare_abbrev_type(tok1, tok2) {
                self.params
                    .abbrev_types
                    .insert(tok1.type_no_period().to_owned());
            }

            if is_potential_sent_starter(tok2, tok1) {
                self.sent_starter_fdist.increment(tok2.typ.clone())?;
            }

            if self.is_potential_collocation(tok1, tok2) {
                self.collocation_fdist.increment((
                    tok1.type_no_period().to_owned(),
                    tok2.type_no_sentperiod().to_owned(),
                ))?;
            }
        }

        Ok(())
    }

    /// Finalize stage-2 parameter discovery (frequent sentence starters and collocations).
    pub fn finalize_training(&mut self) {
        self.params.clear_sent_starters();
        for typ in self.find_sent_starters() {
            self.params.sent_starters.insert(typ);
        }

        self.params.clear_collocations();
        for pair in self.find_collocations() {
            self.params.collocations.insert(pair);
        }

        self.finalized = true;
    }

    /// Finalize training if needed and return a clone of the learned [`PunktParameters`].
    pub fn get_params(&mut self) -> PunktParameters {
        if !self.finalized {
            self.finalize_training();
        }
        self.params.clone()
    }

    fn collect_orthography_data(&mut self, tokens: &[PunktToken]) {
        let mut context = "internal";

        for tok in tokens {
            if tok.parastart && context != "unknown" {
                context = "initial";
            }
            if tok.linestart && context == "internal" {
                context = "unknown";
            }

            let typ = tok.type_no_sentperiod();
            let flag = ortho_flag(context, tok.first_case());
            if flag != 0 {
                self.params.add_ortho_context(typ, flag);
            }

            if tok.sentbreak {
                if !(tok.is_number() || tok.is_initial()) {
                    context = "initial";
                } else {
                    context = "unknown";
                }
            } else if tok.ellipsis || tok.abbr {
                context = "unknown";
            } else {
                context = "internal";
            }
        }
    }

    fn reclassify_abbrev_types(&self, types: &BTreeSet<String>) -> Vec<(String, f64, bool)> {
        let total_n = self.type_fdist.n();
        if total_n == 0 {
            return Vec::new();
        }

        let mut results = Vec::new();
        for raw_typ in types {
            if !is_non_punct_type(raw_typ) || raw_typ == "##number##" {
                continue;
            }

            let (candidate, is_add) = if let Some(stripped) = raw_typ.strip_suffix('.') {
                if self.params.abbrev_types.contains(raw_typ) {
                    continue;
                }
                (stripped, true)
            } else {
                if !self.params.abbrev_types.contains(raw_typ) {
                    continue;
                }
                (raw_typ.as_str(), false)
            };

            let num_periods = candidate.chars().filter(|&c| c == '.').count() + 1;
            let char_len = candidate.chars().count();
            let num_nonperiods = char_len.saturating_sub(num_periods - 1);
            if num_nonperiods == 0 {
                continue;
            }

            let with_period = format!("{candidate}.");
            let count_with_period = self.type_fdist.count(&with_period);
            let candidate_owned = candidate.to_owned();
            let count_without_period = self.type_fdist.count(&candidate_owned);

            let ll = dunning_log_likelihood(
                count_with_period.saturating_add(count_without_period),
                self.num_period_toks,
                count_with_period,
                total_n,
            );

            let f_length = (-(num_nonperiods as f64)).exp();
            let f_periods = num_periods as f64;
            let f_penalty = if self.config.ignore_abbrev_penalty {
                1.0
            } else {
                (num_nonperiods as f64).powf(-(count_without_period as f64))
            };
            let score = ll * f_length * f_periods * f_penalty;
            if score.is_finite() {
                results.push((candidate.to_owned(), score, is_add));
            }
        }

        results
    }

    fn is_rare_abbrev_type(&self, cur_tok: &PunktToken, next_tok: &PunktToken) -> bool {
        if cur_tok.abbr || !cur_tok.sentbreak {
            return false;
        }

        let typ = cur_tok.type_no_sentperiod();
        let trimmed = typ.strip_suffix('.').unwrap_or(typ);
        let typ_owned = typ.to_owned();
        let trimmed_owned = trimmed.to_owned();
        let count = self.type_fdist.count(&typ_owned) + self.type_fdist.count(&trimmed_owned);
        if self.params.abbrev_types.contains(typ) || count >= self.config.abbrev_backoff {
            return false;
        }

        if let Some(first_ch) = next_tok.tok.chars().next()
            && self.lang_vars.internal_punctuation.contains(first_ch)
        {
            return true;
        }

        if next_tok.first_lower() {
            let typ2 = next_tok.type_no_sentperiod();
            let ctx = self.params.ortho_context.get(typ2).copied().unwrap_or(0);
            if (ctx & ORTHO_BEG_UC) != 0 && (ctx & ORTHO_MID_UC) == 0 {
                return true;
            }
        }

        false
    }

    fn is_potential_collocation(&self, tok1: &PunktToken, tok2: &PunktToken) -> bool {
        (self.config.include_all_collocs
            || (self.config.include_abbrev_collocs && tok1.abbr)
            || (tok1.sentbreak && (tok1.is_number() || tok1.is_initial())))
            && tok1.is_non_punct()
            && tok2.is_non_punct()
    }

    fn find_sent_starters(&self) -> Vec<String> {
        let total_n = self.type_fdist.n();
        if total_n == 0 || self.sentbreak_count == 0 {
            return Vec::new();
        }

        let mut starters = Vec::new();
        for (typ, typ_at_break_count) in self.sent_starter_fdist.iter() {
            if typ.is_empty() || typ_at_break_count == 0 {
                continue;
            }
            let with_dot = format!("{typ}.");
            let typ_count = self.type_fdist.count(typ) + self.type_fdist.count(&with_dot);
            if typ_count < typ_at_break_count {
                continue;
            }

            let ll =
                col_log_likelihood(self.sentbreak_count, typ_count, typ_at_break_count, total_n);
            if ll.is_finite()
                && ll >= self.config.sent_starter
                && (total_n as f64 / self.sentbreak_count as f64)
                    > (typ_count as f64 / typ_at_break_count as f64)
            {
                starters.push(typ.clone());
            }
        }
        starters
    }

    fn find_collocations(&self) -> Vec<(String, String)> {
        let total_n = self.type_fdist.n();
        if total_n == 0 {
            return Vec::new();
        }

        let mut collocs = Vec::new();
        for ((typ1, typ2), col_count) in self.collocation_fdist.iter() {
            if self.params.sent_starters.contains(typ2) {
                continue;
            }
            let typ1_dot = format!("{typ1}.");
            let typ2_dot = format!("{typ2}.");
            let typ1_count = self.type_fdist.count(typ1) + self.type_fdist.count(&typ1_dot);
            let typ2_count = self.type_fdist.count(typ2) + self.type_fdist.count(&typ2_dot);

            if typ1_count > 1
                && typ2_count > 1
                && col_count > self.config.min_colloc_freq
                && col_count <= typ1_count.min(typ2_count)
            {
                let ll = col_log_likelihood(typ1_count, typ2_count, col_count, total_n);
                if ll.is_finite()
                    && ll >= self.config.collocation
                    && (total_n as f64 / typ1_count as f64) > (typ2_count as f64 / col_count as f64)
                {
                    collocs.push((typ1.clone(), typ2.clone()));
                }
            }
        }
        collocs
    }
}

fn is_potential_sent_starter(cur_tok: &PunktToken, prev_tok: &PunktToken) -> bool {
    prev_tok.sentbreak && !(prev_tok.is_number() || prev_tok.is_initial()) && cur_tok.is_alpha()
}

/// Modified Dunning log-likelihood ratio used for abbreviation scoring.
fn dunning_log_likelihood(count_a: u64, count_b: u64, count_ab: u64, n: u64) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let p1 = count_b as f64 / n as f64;
    let p2 = 0.99_f64;
    let ca = count_a as f64;
    let cab = count_ab as f64;

    let null_hypo = cab * (p1 + 1e-8).ln() + (ca - cab) * (1.0 - p1 + 1e-8).ln();
    let alt_hypo = cab * p2.ln() + (ca - cab) * (1.0 - p2).ln();
    -2.0 * (null_hypo - alt_hypo)
}

/// Standard Dunning log-likelihood ratio for collocations and sentence starters.
fn col_log_likelihood(count_a: u64, count_b: u64, count_ab: u64, n: u64) -> f64 {
    if n == 0 || count_a == 0 {
        return 0.0;
    }

    let nf = n as f64;
    let ca = count_a as f64;
    let cb = count_b as f64;
    let cab = count_ab as f64;

    let p = cb / nf;
    let p1 = cab / ca;
    let p2 = if n == count_a {
        1.0
    } else {
        (cb - cab) / (nf - ca)
    };

    let summand1 = if p > 0.0 && p < 1.0 {
        cab * p.ln() + (ca - cab) * (1.0 - p).ln()
    } else {
        0.0
    };

    let summand2 = if p > 0.0 && p < 1.0 {
        (cb - cab) * p.ln() + (nf - ca - cb + cab) * (1.0 - p).ln()
    } else {
        0.0
    };

    let summand3 = if count_a == count_ab || p1 <= 0.0 || p1 >= 1.0 {
        0.0
    } else {
        cab * p1.ln() + (ca - cab) * (1.0 - p1).ln()
    };

    let summand4 = if count_b == count_ab || p2 <= 0.0 || p2 >= 1.0 {
        0.0
    } else {
        (cb - cab) * p2.ln() + (nf - ca - cb + cab) * (1.0 - p2).ln()
    };

    let likelihood = summand1 + summand2 - summand3 - summand4;
    -2.0 * likelihood
}
