//! Hidden Markov Model POS tagger (`HiddenMarkovModelTagger`, `HiddenMarkovModelTrainer`)
//! and recovered mutable probability distribution (`MutableProbDist`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use nltk_resf_core::probability::{
    ConditionalFreqDist, DictionaryProbDist, FreqDist, LidstoneProbDist, MLEProbDist, NINF,
    ProbDistI,
};
use nltk_resf_infra::{NltkError, Result};

use crate::limits::NlpLimits;
use crate::rng::SplitMix64;
use crate::tag::api::{TaggedToken, TaggerI};

/// Default Lidstone smoothing gamma used by [`HiddenMarkovModelTagger::train`].
pub const DEFAULT_HMM_LIDSTONE_GAMMA: f64 = 0.1;

/// Default maximum Baum-Welch iterations for [`HiddenMarkovModelTrainer::train_unsupervised`].
pub const DEFAULT_HMM_BAUM_WELCH_MAX_ITER: usize = 1_000;

/// Default log-probability convergence tolerance for Baum-Welch.
pub const DEFAULT_HMM_CONVERGENCE_LOGPROB: f64 = 1e-6;

/// Default seed used for deterministic `SplitMix64` initialization in Baum-Welch.
pub const DEFAULT_HMM_SEED: u64 = 0;

// ---------------------------------------------------------------------------
// MutableProbDist<T> (recovered from core-1 DQ-40 deferral)
// ---------------------------------------------------------------------------

// DD:DQ-40 — Recover MutableProbDist in nltk_nlp::tag::hmm where Baum-Welch updates distributions.
// DD:DQ-107 — Implement deterministic BTreeMap-backed MutableProbDist fixing upstream max() bug.
/// Mutable probability distribution storing probabilities (or base-2 log probabilities)
/// over a fixed ordered support set.
#[derive(Debug, Clone, PartialEq)]
pub struct MutableProbDist<T: Ord + Clone> {
    values: BTreeMap<T, f64>,
    store_logs: bool,
}

impl<T: Ord + Clone> MutableProbDist<T> {
    /// Construct a [`MutableProbDist`] by copying probabilities for `samples` from `prob_dist`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn from_prob_dist<D: ProbDistI<T> + ?Sized>(
        prob_dist: &D,
        samples: &[T],
        store_logs: bool,
    ) -> Result<Self> {
        let mut values = BTreeMap::new();
        for sample in samples {
            let val = if store_logs {
                let lp = prob_dist.logprob(sample);
                if lp.is_nan() || lp == f64::INFINITY {
                    return Err(NltkError::invalid_argument(
                        "prob_dist",
                        "source distribution produced invalid log probability",
                    ));
                }
                if lp <= NINF || lp == f64::NEG_INFINITY {
                    NINF
                } else {
                    lp
                }
            } else {
                let p = prob_dist.prob(sample);
                if !p.is_finite() || p < 0.0 {
                    return Err(NltkError::invalid_argument(
                        "prob_dist",
                        "source distribution produced invalid probability",
                    ));
                }
                p
            };
            values.insert(sample.clone(), val);
        }
        Ok(Self { values, store_logs })
    }

    /// Construct a [`MutableProbDist`] directly from a pre-populated `BTreeMap`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_map(values: BTreeMap<T, f64>, store_logs: bool) -> Result<Self> {
        let mut normalized = BTreeMap::new();
        for (sample, val) in values {
            let clean = validate_stored_value(val, store_logs)?;
            normalized.insert(sample, clean);
        }
        Ok(Self {
            values: normalized,
            store_logs,
        })
    }

    /// Return `true` if probabilities are stored in base-2 log space.
    pub const fn stores_logs(&self) -> bool {
        self.store_logs
    }

    /// Update the stored probability (or base-2 log probability when `is_log` is `true`) for
    /// an existing `sample` in the support set.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn update(&mut self, sample: &T, prob: f64, is_log: bool) -> Result<()> {
        if !self.values.contains_key(sample) {
            return Err(NltkError::invalid_argument(
                "sample",
                "cannot update unknown sample not present in MutableProbDist support",
            ));
        }
        let stored = if self.store_logs {
            if is_log {
                validate_stored_value(prob, true)?
            } else {
                if !prob.is_finite() || prob < 0.0 {
                    return Err(NltkError::invalid_argument(
                        "prob",
                        "probability must be finite and non-negative",
                    ));
                }
                if prob == 0.0 { NINF } else { prob.log2() }
            }
        } else if is_log {
            let lp = validate_stored_value(prob, true)?;
            if lp <= NINF { 0.0 } else { 2.0_f64.powf(lp) }
        } else {
            validate_stored_value(prob, false)?
        };
        if let Some(slot) = self.values.get_mut(sample) {
            *slot = stored;
        }
        Ok(())
    }
}

fn validate_stored_value(val: f64, is_log: bool) -> Result<f64> {
    if is_log {
        if val.is_nan() || val == f64::INFINITY {
            return Err(NltkError::invalid_argument(
                "prob",
                "log probability must not be NaN or +inf",
            ));
        }
        if val <= NINF || val == f64::NEG_INFINITY {
            Ok(NINF)
        } else {
            Ok(val)
        }
    } else {
        if !val.is_finite() || val < 0.0 {
            return Err(NltkError::invalid_argument(
                "prob",
                "probability must be finite and non-negative",
            ));
        }
        Ok(val)
    }
}

impl<T: Ord + Clone + Send + Sync> ProbDistI<T> for MutableProbDist<T> {
    fn prob(&self, sample: &T) -> f64 {
        let Some(&val) = self.values.get(sample) else {
            return 0.0;
        };
        if self.store_logs {
            if val <= NINF { 0.0 } else { 2.0_f64.powf(val) }
        } else {
            val
        }
    }

    fn logprob(&self, sample: &T) -> f64 {
        let Some(&val) = self.values.get(sample) else {
            return NINF;
        };
        if self.store_logs {
            val
        } else if val > 0.0 {
            val.log2()
        } else {
            NINF
        }
    }

    /// Return the sample with the maximum probability (ties broken by smallest key).
    ///
    /// Corrects Python NLTK's `MutableProbDist.max()` bug which compared sample indices.
    fn max(&self) -> Option<&T> {
        let mut best: Option<(&T, f64)> = None;
        for (sample, &val) in &self.values {
            match best {
                None => best = Some((sample, val)),
                Some((_, best_val)) if val > best_val => best = Some((sample, val)),
                _ => {}
            }
        }
        best.map(|(sample, _)| sample)
    }

    fn samples(&self) -> Vec<&T> {
        self.values.keys().collect()
    }
}

// ---------------------------------------------------------------------------
// Baum-Welch Configuration
// ---------------------------------------------------------------------------

// DD:F-2 — Use Default + builder methods for configuration structs.
// DD:DQ-16 — Provide forward-compatible Baum-Welch configuration with builder methods.
// DD:DQ-107 — Require explicit SplitMix64 seed and enforce NlpLimits in Baum-Welch.
/// Configuration for unsupervised Baum-Welch training in [`HiddenMarkovModelTrainer`].
#[derive(Clone)]
pub struct HmmBaumWelchConfig {
    /// Optional initial model refined by Baum-Welch. If `None`, initialized via `SplitMix64(seed)`.
    pub initial_model: Option<HiddenMarkovModelTagger>,
    /// Maximum EM iterations (default `1_000`, bounded by `limits.max_iterations`).
    pub max_iterations: usize,
    /// Absolute change in total log-probability below which Baum-Welch terminates (default `1e-6`).
    pub convergence_logprob: f64,
    /// Whether to update emission distributions in addition to transition distributions (default `true`).
    pub update_outputs: bool,
    /// Deterministic PRNG seed for random initialization when `initial_model` is `None`.
    pub seed: u64,
    /// Resource ceilings enforced during training.
    pub limits: NlpLimits,
}

impl Default for HmmBaumWelchConfig {
    fn default() -> Self {
        Self {
            initial_model: None,
            max_iterations: DEFAULT_HMM_BAUM_WELCH_MAX_ITER,
            convergence_logprob: DEFAULT_HMM_CONVERGENCE_LOGPROB,
            update_outputs: true,
            seed: DEFAULT_HMM_SEED,
            limits: NlpLimits::default(),
        }
    }
}

impl HmmBaumWelchConfig {
    /// Create a default [`HmmBaumWelchConfig`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Supply an initial [`HiddenMarkovModelTagger`] for Baum-Welch refinement.
    pub fn with_initial_model(mut self, model: HiddenMarkovModelTagger) -> Self {
        self.initial_model = Some(model);
        self
    }

    /// Override maximum Baum-Welch iterations.
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Override log-probability convergence tolerance.
    pub fn with_convergence_logprob(mut self, convergence_logprob: f64) -> Self {
        self.convergence_logprob = convergence_logprob;
        self
    }

    /// Toggle updating emission distributions during Baum-Welch.
    pub fn with_update_outputs(mut self, update_outputs: bool) -> Self {
        self.update_outputs = update_outputs;
        self
    }

    /// Override the deterministic `SplitMix64` seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Override [`NlpLimits`].
    pub fn with_limits(mut self, limits: NlpLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Validate all configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn validate(&self) -> Result<()> {
        self.limits.validate()?;
        if self.max_iterations == 0 || self.max_iterations > self.limits.max_iterations {
            return Err(NltkError::invalid_argument(
                "max_iterations",
                format!(
                    "max_iterations {} must be in 1..={}",
                    self.max_iterations, self.limits.max_iterations
                ),
            ));
        }
        if !self.convergence_logprob.is_finite() || self.convergence_logprob < 0.0 {
            return Err(NltkError::invalid_argument(
                "convergence_logprob",
                "convergence_logprob must be finite and non-negative",
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// HiddenMarkovModelTagger
// ---------------------------------------------------------------------------

// DD:F-3 — Pure safe Rust Vec<f64> log-space HMM without numpy or global state.
// DD:DQ-107 — Implement HiddenMarkovModelTagger with Viterbi, forward-backward, entropy, and sampling.
/// Generative Hidden Markov Model sequence tagger operating in base-2 log probability space.
#[derive(Clone)]
pub struct HiddenMarkovModelTagger {
    symbols: Vec<String>,
    states: Vec<String>,
    transitions: BTreeMap<String, Arc<dyn ProbDistI<String>>>,
    outputs: BTreeMap<String, Arc<dyn ProbDistI<String>>>,
    priors: Arc<dyn ProbDistI<String>>,
    limits: NlpLimits,
}

impl HiddenMarkovModelTagger {
    /// Construct a [`HiddenMarkovModelTagger`] with default [`NlpLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(
        symbols: Vec<String>,
        states: Vec<String>,
        transitions: BTreeMap<String, Arc<dyn ProbDistI<String>>>,
        outputs: BTreeMap<String, Arc<dyn ProbDistI<String>>>,
        priors: Arc<dyn ProbDistI<String>>,
    ) -> Result<Self> {
        Self::with_limits(
            symbols,
            states,
            transitions,
            outputs,
            priors,
            NlpLimits::default(),
        )
    }

    /// Construct a [`HiddenMarkovModelTagger`] with explicit [`NlpLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_limits(
        symbols: Vec<String>,
        states: Vec<String>,
        transitions: BTreeMap<String, Arc<dyn ProbDistI<String>>>,
        outputs: BTreeMap<String, Arc<dyn ProbDistI<String>>>,
        priors: Arc<dyn ProbDistI<String>>,
        limits: NlpLimits,
    ) -> Result<Self> {
        limits.validate()?;
        let unique_states = dedup_preserve_order(states);
        let unique_symbols = dedup_preserve_order(symbols);
        if unique_states.is_empty() {
            return Err(NltkError::invalid_argument(
                "states",
                "HMM must have at least one state",
            ));
        }
        if unique_states.len() > limits.max_hmm_states {
            return Err(NltkError::invalid_argument(
                "states",
                format!(
                    "HMM state count {} exceeds maximum limit of {}",
                    unique_states.len(),
                    limits.max_hmm_states
                ),
            ));
        }
        for state in &unique_states {
            if !transitions.contains_key(state) {
                return Err(NltkError::invalid_argument(
                    "transitions",
                    format!("missing transition distribution for state `{state}`"),
                ));
            }
            if !outputs.contains_key(state) {
                return Err(NltkError::invalid_argument(
                    "outputs",
                    format!("missing emission distribution for state `{state}`"),
                ));
            }
        }
        Ok(Self {
            symbols: unique_symbols,
            states: unique_states,
            transitions,
            outputs,
            priors,
            limits,
        })
    }

    /// Construct a [`HiddenMarkovModelTagger`] directly from explicit probability matrices
    /// `(A, B, pi)` (matching NLTK's `_create_hmm_tagger` helper).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_matrices(
        states: Vec<String>,
        symbols: Vec<String>,
        transitions_matrix: &[Vec<f64>],
        outputs_matrix: &[Vec<f64>],
        priors_vec: &[f64],
    ) -> Result<Self> {
        let n = states.len();
        let m = symbols.len();
        if n == 0 {
            return Err(NltkError::invalid_argument(
                "states",
                "states must not be empty",
            ));
        }
        if transitions_matrix.len() != n || outputs_matrix.len() != n || priors_vec.len() != n {
            return Err(NltkError::invalid_argument(
                "matrices",
                "HMM matrix row counts must match state count",
            ));
        }

        let mut pi_map = BTreeMap::new();
        for (state, &p) in states.iter().zip(priors_vec.iter()) {
            pi_map.insert(state.clone(), p);
        }
        let priors: Arc<dyn ProbDistI<String>> =
            Arc::new(DictionaryProbDist::new(pi_map, false, false)?);

        let mut transitions: BTreeMap<String, Arc<dyn ProbDistI<String>>> = BTreeMap::new();
        let mut outputs: BTreeMap<String, Arc<dyn ProbDistI<String>>> = BTreeMap::new();
        for (i, state) in states.iter().enumerate() {
            if transitions_matrix[i].len() != n {
                return Err(NltkError::invalid_argument(
                    "transitions_matrix",
                    format!("transition row {i} length does not match state count {n}"),
                ));
            }
            if outputs_matrix[i].len() != m {
                return Err(NltkError::invalid_argument(
                    "outputs_matrix",
                    format!("output row {i} length does not match symbol count {m}"),
                ));
            }
            let mut a_row = BTreeMap::new();
            for (j, next_state) in states.iter().enumerate() {
                a_row.insert(next_state.clone(), transitions_matrix[i][j]);
            }
            transitions.insert(
                state.clone(),
                Arc::new(DictionaryProbDist::new(a_row, false, false)?),
            );

            let mut b_row = BTreeMap::new();
            for (k, sym) in symbols.iter().enumerate() {
                b_row.insert(sym.clone(), outputs_matrix[i][k]);
            }
            outputs.insert(
                state.clone(),
                Arc::new(DictionaryProbDist::new(b_row, false, false)?),
            );
        }

        Self::new(symbols, states, transitions, outputs, priors)
    }

    /// Train a [`HiddenMarkovModelTagger`] from labeled sequences using NLTK's default
    /// Lidstone(0.1) smoothed estimator.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn train(labeled_sequences: &[Vec<TaggedToken>]) -> Result<Self> {
        let trainer = HiddenMarkovModelTrainer::new(Vec::new(), Vec::new());
        trainer.train_supervised_with_estimator(labeled_sequences, |fd, bins| {
            let effective_bins = bins.max(fd.b()).max(1);
            let dist = LidstoneProbDist::new(
                fd.clone(),
                DEFAULT_HMM_LIDSTONE_GAMMA,
                Some(effective_bins),
            )?;
            Ok(Arc::new(dist) as Arc<dyn ProbDistI<String>>)
        })
    }

    /// Return the ordered slice of HMM state labels.
    pub fn states(&self) -> &[String] {
        &self.states
    }

    /// Return the ordered slice of HMM emission symbols.
    pub fn symbols(&self) -> &[String] {
        &self.symbols
    }

    /// Return the prior state distribution.
    pub fn priors(&self) -> &Arc<dyn ProbDistI<String>> {
        &self.priors
    }

    /// Return the transition probability distributions indexed by source state.
    pub fn transitions(&self) -> &BTreeMap<String, Arc<dyn ProbDistI<String>>> {
        &self.transitions
    }

    /// Return the emission probability distributions indexed by state.
    pub fn outputs(&self) -> &BTreeMap<String, Arc<dyn ProbDistI<String>>> {
        &self.outputs
    }

    fn transition_logprob(&self, from_state: &str, to_state: &str) -> f64 {
        match self.transitions.get(from_state) {
            Some(dist) => clamp_logprob(dist.logprob(&to_state.to_owned())),
            None => NINF,
        }
    }

    fn output_logprob(&self, state: &str, symbol: &str) -> f64 {
        match self.outputs.get(state) {
            Some(dist) => clamp_logprob(dist.logprob(&symbol.to_owned())),
            None => NINF,
        }
    }

    fn prior_logprob(&self, state: &str) -> f64 {
        clamp_logprob(self.priors.logprob(&state.to_owned()))
    }

    /// Decode the highest-probability state sequence using Viterbi dynamic programming in
    /// base-2 `f64` log space.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn best_path(&self, tokens: &[&str]) -> Result<Vec<String>> {
        self.check_sentence_len(tokens.len())?;
        let t_len = tokens.len();
        if t_len == 0 {
            return Ok(Vec::new());
        }
        let n = self.states.len();

        // Precompute N x N transition log-probability matrix.
        let mut trans = vec![NINF; n * n];
        for i in 0..n {
            for j in 0..n {
                trans[i * n + j] = self.transition_logprob(&self.states[i], &self.states[j]);
            }
        }

        let mut v_prev = vec![NINF; n];
        let mut backpointers = vec![vec![0usize; n]; t_len];

        for (i, slot) in v_prev.iter_mut().enumerate() {
            *slot = self.prior_logprob(&self.states[i])
                + self.output_logprob(&self.states[i], tokens[0]);
        }

        for t in 1..t_len {
            let mut v_curr = vec![NINF; n];
            for j in 0..n {
                let emit = self.output_logprob(&self.states[j], tokens[t]);
                let mut best_i = 0usize;
                let mut best_score = v_prev[0] + trans[j];
                for i in 1..n {
                    let cand = v_prev[i] + trans[i * n + j];
                    if cand > best_score {
                        best_score = cand;
                        best_i = i;
                    }
                }
                v_curr[j] = best_score + emit;
                backpointers[t][j] = best_i;
            }
            v_prev = v_curr;
        }

        let mut best_final = 0usize;
        for i in 1..n {
            if v_prev[i] > v_prev[best_final] {
                best_final = i;
            }
        }

        let mut path_idx = Vec::with_capacity(t_len);
        let mut current = best_final;
        path_idx.push(current);
        for t in (1..t_len).rev() {
            current = backpointers[t][current];
            path_idx.push(current);
        }
        path_idx.reverse();
        Ok(path_idx
            .into_iter()
            .map(|idx| self.states[idx].clone())
            .collect())
    }

    /// Compute the forward base-2 log-probability trellis `alpha[t][s]` (`T x N`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn forward_probability(&self, tokens: &[&str]) -> Result<Vec<Vec<f64>>> {
        self.check_sentence_len(tokens.len())?;
        let t_len = tokens.len();
        if t_len == 0 {
            return Ok(Vec::new());
        }
        let n = self.states.len();
        let mut alpha = vec![vec![NINF; n]; t_len];

        for (i, slot) in alpha[0].iter_mut().enumerate() {
            *slot = self.prior_logprob(&self.states[i])
                + self.output_logprob(&self.states[i], tokens[0]);
        }

        for t in 1..t_len {
            let mut summand = vec![NINF; n];
            for j in 0..n {
                for i in 0..n {
                    summand[i] =
                        alpha[t - 1][i] + self.transition_logprob(&self.states[i], &self.states[j]);
                }
                alpha[t][j] =
                    logsumexp2(&summand) + self.output_logprob(&self.states[j], tokens[t]);
            }
        }
        Ok(alpha)
    }

    /// Compute the backward base-2 log-probability trellis `beta[t][s]` (`T x N`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn backward_probability(&self, tokens: &[&str]) -> Result<Vec<Vec<f64>>> {
        self.check_sentence_len(tokens.len())?;
        let t_len = tokens.len();
        if t_len == 0 {
            return Ok(Vec::new());
        }
        let n = self.states.len();
        let mut beta = vec![vec![NINF; n]; t_len];
        for slot in &mut beta[t_len - 1] {
            *slot = 0.0; // log2(1)
        }

        for t in (0..t_len - 1).rev() {
            let next_tok = tokens[t + 1];
            let emit: Vec<f64> = (0..n)
                .map(|j| self.output_logprob(&self.states[j], next_tok))
                .collect();
            let mut summand = vec![NINF; n];
            for i in 0..n {
                for j in 0..n {
                    summand[j] = self.transition_logprob(&self.states[i], &self.states[j])
                        + emit[j]
                        + beta[t + 1][j];
                }
                beta[t][i] = logsumexp2(&summand);
            }
        }
        Ok(beta)
    }

    /// Return the marginal base-2 log-probability $\log_2 P(O)$ of an unlabeled observation sequence.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn log_probability(&self, tokens: &[&str]) -> Result<f64> {
        if tokens.is_empty() {
            return Ok(0.0);
        }
        let alpha = self.forward_probability(tokens)?;
        Ok(logsumexp2(&alpha[alpha.len() - 1]))
    }

    /// Return the joint base-2 log-probability $\log_2 P(O, S)$ of a labeled `(token, state)` sequence.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn log_probability_labeled(&self, tagged: &[(&str, &str)]) -> Result<f64> {
        self.check_sentence_len(tagged.len())?;
        let Some(&(first_tok, first_state)) = tagged.first() else {
            return Ok(0.0);
        };
        let mut lp = self.prior_logprob(first_state) + self.output_logprob(first_state, first_tok);
        let mut prev_state = first_state;
        for &(tok, state) in &tagged[1..] {
            lp += self.transition_logprob(prev_state, state) + self.output_logprob(state, tok);
            prev_state = state;
        }
        Ok(clamp_logprob(lp))
    }

    /// Return the marginal probability $P(O) = 2^{\log_2 P(O)}$ of an unlabeled sequence.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn probability(&self, tokens: &[&str]) -> Result<f64> {
        let lp = self.log_probability(tokens)?;
        Ok(exp2_safe(lp))
    }

    /// Return the joint probability $P(O, S)$ of a labeled `(token, state)` sequence.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn probability_labeled(&self, tagged: &[(&str, &str)]) -> Result<f64> {
        let lp = self.log_probability_labeled(tagged)?;
        Ok(exp2_safe(lp))
    }

    /// Compute the base-2 entropy $H(S \mid O)$ over all hidden state labellings of `tokens`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn entropy(&self, tokens: &[&str]) -> Result<f64> {
        if tokens.is_empty() {
            return Ok(0.0);
        }
        let t_len = tokens.len();
        let n = self.states.len();
        let alpha = self.forward_probability(tokens)?;
        let beta = self.backward_probability(tokens)?;
        let norm = logsumexp2(&alpha[t_len - 1]);
        if norm <= NINF {
            return Err(NltkError::domain(
                "tag",
                "cannot compute HMM entropy for zero-probability observation sequence",
            ));
        }

        let mut h = norm;

        // t = 0 prior contribution
        for i in 0..n {
            let p = exp2_safe(alpha[0][i] + beta[0][i] - norm);
            if p > 0.0 {
                h -= p * self.prior_logprob(&self.states[i]);
            }
        }

        // state transition contributions
        for (t0, alpha_t0) in alpha.iter().enumerate().take(t_len - 1) {
            let t1 = t0 + 1;
            for (i0, &alpha_val) in alpha_t0.iter().enumerate() {
                for (i1, &beta_val) in beta[t1].iter().enumerate() {
                    let tr = self.transition_logprob(&self.states[i0], &self.states[i1]);
                    let em = self.output_logprob(&self.states[i1], tokens[t1]);
                    let p = exp2_safe(alpha_val + tr + em + beta_val - norm);
                    if p > 0.0 {
                        h -= p * tr;
                    }
                }
            }
        }

        // emission contributions
        for t in 0..t_len {
            for i in 0..n {
                let p = exp2_safe(alpha[t][i] + beta[t][i] - norm);
                if p > 0.0 {
                    h -= p * self.output_logprob(&self.states[i], tokens[t]);
                }
            }
        }

        if h.abs() < 1e-15 { Ok(0.0) } else { Ok(h) }
    }

    /// Compute pointwise base-2 state entropy $H(S_t \mid O)$ at each token index `t`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn point_entropy(&self, tokens: &[&str]) -> Result<Vec<f64>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let t_len = tokens.len();
        let n = self.states.len();
        let alpha = self.forward_probability(tokens)?;
        let beta = self.backward_probability(tokens)?;
        let norm = logsumexp2(&alpha[t_len - 1]);
        if norm <= NINF {
            return Err(NltkError::domain(
                "tag",
                "cannot compute HMM point entropy for zero-probability observation sequence",
            ));
        }

        let mut entropies = vec![0.0; t_len];
        for t in 0..t_len {
            let mut h_t = 0.0;
            for s in 0..n {
                let log_p = alpha[t][s] + beta[t][s] - norm;
                let p = exp2_safe(log_p);
                if p > 0.0 {
                    h_t -= p * log_p;
                }
            }
            entropies[t] = if h_t.abs() < 1e-15 { 0.0 } else { h_t };
        }
        Ok(entropies)
    }

    /// Deterministically generate a `(symbol, state)` sequence of `length` using `SplitMix64(seed)`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn random_sample(&self, seed: u64, length: usize) -> Result<Vec<(String, String)>> {
        self.check_sentence_len(length)?;
        if length == 0 {
            return Ok(Vec::new());
        }
        if self.symbols.is_empty() {
            return Err(NltkError::domain(
                "tag",
                "cannot sample from HMM with empty emission alphabet",
            ));
        }
        let mut rng = SplitMix64::new(seed);
        let mut out = Vec::with_capacity(length);

        let mut state = sample_from_list(self.priors.as_ref(), rng.next_f64_unit(), &self.states)?;
        let first_out = self.outputs.get(&state).ok_or_else(|| {
            NltkError::domain("tag", format!("missing output dist for `{state}`"))
        })?;
        let sym = sample_from_list(first_out.as_ref(), rng.next_f64_unit(), &self.symbols)?;
        out.push((sym, state.clone()));

        for _ in 1..length {
            let trans = self.transitions.get(&state).ok_or_else(|| {
                NltkError::domain("tag", format!("missing transition dist for `{state}`"))
            })?;
            state = sample_from_list(trans.as_ref(), rng.next_f64_unit(), &self.states)?;
            let emit = self.outputs.get(&state).ok_or_else(|| {
                NltkError::domain("tag", format!("missing output dist for `{state}`"))
            })?;
            let sym = sample_from_list(emit.as_ref(), rng.next_f64_unit(), &self.symbols)?;
            out.push((sym, state.clone()));
        }
        Ok(out)
    }

    fn check_sentence_len(&self, len: usize) -> Result<()> {
        if len > self.limits.max_tag_sentence_len {
            return Err(NltkError::invalid_argument(
                "tokens",
                format!(
                    "sentence length {len} exceeds maximum limit of {}",
                    self.limits.max_tag_sentence_len
                ),
            ));
        }
        Ok(())
    }
}

impl TaggerI for HiddenMarkovModelTagger {
    fn tag(&self, tokens: &[&str]) -> Result<Vec<TaggedToken>> {
        let path = self.best_path(tokens)?;
        Ok(tokens
            .iter()
            .zip(path)
            .map(|(&w, tag)| (w.to_owned(), Some(tag)))
            .collect())
    }
}

// ---------------------------------------------------------------------------
// HiddenMarkovModelTrainer
// ---------------------------------------------------------------------------

// DD:DQ-107 — Implement supervised (MLE / custom estimator) and deterministic Baum-Welch trainer.
/// Trainer for inducing [`HiddenMarkovModelTagger`] models via supervised estimation or Baum-Welch.
#[derive(Debug, Clone)]
pub struct HiddenMarkovModelTrainer {
    states: Vec<String>,
    symbols: Vec<String>,
    limits: NlpLimits,
}

impl Default for HiddenMarkovModelTrainer {
    fn default() -> Self {
        Self::new(Vec::new(), Vec::new())
    }
}

impl HiddenMarkovModelTrainer {
    /// Construct a [`HiddenMarkovModelTrainer`] with optional initial `states` and `symbols`.
    pub fn new(states: Vec<String>, symbols: Vec<String>) -> Self {
        Self {
            states: dedup_preserve_order(states),
            symbols: dedup_preserve_order(symbols),
            limits: NlpLimits::default(),
        }
    }

    /// Override [`NlpLimits`] enforced during training.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_limits(mut self, limits: NlpLimits) -> Result<Self> {
        limits.validate()?;
        self.limits = limits;
        Ok(self)
    }

    /// Supervised training using the default Maximum Likelihood Estimate ([`MLEProbDist`]).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn train_supervised(
        &self,
        labeled_sequences: &[Vec<TaggedToken>],
    ) -> Result<HiddenMarkovModelTagger> {
        self.train_supervised_with_estimator(labeled_sequences, |fd, _bins| {
            let dist = MLEProbDist::new(fd.clone());
            Ok(Arc::new(dist) as Arc<dyn ProbDistI<String>>)
        })
    }

    /// Supervised training using a caller-supplied probability estimator `estimator(fdist, bins)`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn train_supervised_with_estimator<E>(
        &self,
        labeled_sequences: &[Vec<TaggedToken>],
        estimator: E,
    ) -> Result<HiddenMarkovModelTagger>
    where
        E: Fn(&FreqDist<String>, usize) -> Result<Arc<dyn ProbDistI<String>>>,
    {
        self.limits.validate()?;
        if labeled_sequences.is_empty() {
            return Err(NltkError::invalid_argument(
                "labeled_sequences",
                "labeled training sequences must not be empty",
            ));
        }

        let mut states = self.states.clone();
        let mut symbols = self.symbols.clone();
        let mut known_states: BTreeSet<String> = states.iter().cloned().collect();
        let mut known_symbols: BTreeSet<String> = symbols.iter().cloned().collect();

        let mut starting: FreqDist<String> = FreqDist::new();
        let mut trans_cfd: ConditionalFreqDist<String, String> = ConditionalFreqDist::new();
        let mut out_cfd: ConditionalFreqDist<String, String> = ConditionalFreqDist::new();

        for (idx, seq) in labeled_sequences.iter().enumerate() {
            if seq.len() > self.limits.max_tag_sentence_len {
                return Err(NltkError::invalid_argument(
                    "labeled_sequences",
                    format!(
                        "training sequence {idx} length {} exceeds limit of {}",
                        seq.len(),
                        self.limits.max_tag_sentence_len
                    ),
                ));
            }
            let mut prev_state: Option<String> = None;
            for (word, tag_opt) in seq {
                let Some(state) = tag_opt else {
                    return Err(NltkError::invalid_argument(
                        "labeled_sequences",
                        format!(
                            "unlabeled token `{word}` in supervised HMM training sequence {idx}"
                        ),
                    ));
                };
                if let Some(prev) = &prev_state {
                    trans_cfd.increment(prev.clone(), state.clone())?;
                } else {
                    starting.increment(state.clone())?;
                }
                out_cfd.increment(state.clone(), word.clone())?;
                prev_state = Some(state.clone());

                if known_states.insert(state.clone()) {
                    states.push(state.clone());
                }
                if known_symbols.insert(word.clone()) {
                    symbols.push(word.clone());
                }
            }
        }

        if states.is_empty() {
            return Err(NltkError::invalid_argument(
                "labeled_sequences",
                "labeled training sequences contain zero tokens",
            ));
        }
        if states.len() > self.limits.max_hmm_states {
            return Err(NltkError::invalid_argument(
                "states",
                format!(
                    "HMM state count {} exceeds maximum limit of {}",
                    states.len(),
                    self.limits.max_hmm_states
                ),
            ));
        }

        let n_states = states.len();
        let n_symbols = symbols.len().max(1);
        let empty_fd: FreqDist<String> = FreqDist::new();
        let pi = estimator(&starting, n_states)?;

        let mut transitions: BTreeMap<String, Arc<dyn ProbDistI<String>>> = BTreeMap::new();
        let mut outputs: BTreeMap<String, Arc<dyn ProbDistI<String>>> = BTreeMap::new();
        for state in &states {
            let t_fd = trans_cfd.get(state).unwrap_or(&empty_fd);
            transitions.insert(state.clone(), estimator(t_fd, n_states)?);
            let o_fd = out_cfd.get(state).unwrap_or(&empty_fd);
            outputs.insert(state.clone(), estimator(o_fd, n_symbols)?);
        }

        HiddenMarkovModelTagger::with_limits(symbols, states, transitions, outputs, pi, self.limits)
    }

    /// Unsupervised Baum-Welch EM training using [`MutableProbDist`] and explicit `SplitMix64` seeding.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn train_unsupervised(
        &self,
        unlabeled_sequences: &[Vec<String>],
        config: &HmmBaumWelchConfig,
    ) -> Result<HiddenMarkovModelTagger> {
        config.validate()?;
        if unlabeled_sequences.is_empty() {
            return Err(NltkError::invalid_argument(
                "unlabeled_sequences",
                "unlabeled training sequences must not be empty",
            ));
        }

        let initial = match &config.initial_model {
            Some(m) => m.clone(),
            None => self.init_random_model(config.seed, config.limits)?,
        };

        let states = initial.states.clone();
        let symbols = initial.symbols.clone();
        let n = states.len();
        let m = symbols.len();
        if n == 0 || m == 0 {
            return Err(NltkError::invalid_argument(
                "initial_model",
                "Baum-Welch requires non-empty states and symbols",
            ));
        }
        if n > config.limits.max_hmm_states {
            return Err(NltkError::invalid_argument(
                "states",
                format!(
                    "HMM state count {n} exceeds maximum limit of {}",
                    config.limits.max_hmm_states
                ),
            ));
        }

        let symbol_numbers: BTreeMap<&str, usize> = symbols
            .iter()
            .enumerate()
            .map(|(idx, sym)| (sym.as_str(), idx))
            .collect();

        // Validate sequences up front.
        let mut non_empty_count = 0usize;
        for (idx, seq) in unlabeled_sequences.iter().enumerate() {
            if seq.len() > config.limits.max_tag_sentence_len {
                return Err(NltkError::invalid_argument(
                    "unlabeled_sequences",
                    format!(
                        "unlabeled sequence {idx} length {} exceeds limit of {}",
                        seq.len(),
                        config.limits.max_tag_sentence_len
                    ),
                ));
            }
            if !seq.is_empty() {
                non_empty_count += 1;
                for sym in seq {
                    if !symbol_numbers.contains_key(sym.as_str()) {
                        return Err(NltkError::invalid_argument(
                            "unlabeled_sequences",
                            format!(
                                "unobserved symbol `{sym}` in sequence {idx} is not in HMM alphabet"
                            ),
                        ));
                    }
                }
            }
        }
        if non_empty_count == 0 {
            return Err(NltkError::invalid_argument(
                "unlabeled_sequences",
                "unlabeled sequences contain zero tokens",
            ));
        }

        // Convert transitions (and optionally outputs) into MutableProbDist<String>.
        let mut mut_transitions: BTreeMap<String, MutableProbDist<String>> = BTreeMap::new();
        for s in &states {
            let dist = initial
                .transitions
                .get(s)
                .ok_or_else(|| NltkError::domain("tag", format!("missing transition for `{s}`")))?;
            mut_transitions.insert(
                s.clone(),
                MutableProbDist::from_prob_dist(dist.as_ref(), &states, true)?,
            );
        }

        let mut mut_outputs: BTreeMap<String, MutableProbDist<String>> = BTreeMap::new();
        if config.update_outputs {
            for s in &states {
                let dist = initial
                    .outputs
                    .get(s)
                    .ok_or_else(|| NltkError::domain("tag", format!("missing output for `{s}`")))?;
                mut_outputs.insert(
                    s.clone(),
                    MutableProbDist::from_prob_dist(dist.as_ref(), &symbols, true)?,
                );
            }
        }

        let mut current = rebuild_hmm(
            &symbols,
            &states,
            &mut_transitions,
            if config.update_outputs {
                Some(&mut_outputs)
            } else {
                None
            },
            &initial.outputs,
            &initial.priors,
            config.limits,
        )?;

        let mut last_logprob: Option<f64> = None;

        for iter in 0..config.max_iterations {
            let mut a_numer = vec![vec![NINF; n]; n];
            let mut b_numer = vec![vec![NINF; m]; n];
            let mut a_denom = vec![NINF; n];
            let mut b_denom = vec![NINF; n];
            let mut total_logprob = 0.0_f64;

            for seq in unlabeled_sequences {
                if seq.is_empty() {
                    continue;
                }
                let tok_refs: Vec<&str> = seq.iter().map(String::as_str).collect();
                let alpha = current.forward_probability(&tok_refs)?;
                let beta = current.backward_probability(&tok_refs)?;
                let t_len = tok_refs.len();
                let lpk = logsumexp2(&alpha[t_len - 1]);
                if lpk <= NINF || !lpk.is_finite() {
                    return Err(NltkError::domain(
                        "tag",
                        "Baum-Welch encountered zero or non-finite sequence probability",
                    ));
                }

                let mut seq_a_numer = vec![vec![NINF; n]; n];
                let mut seq_b_numer = vec![vec![NINF; m]; n];
                let mut seq_a_denom = vec![NINF; n];
                let mut seq_b_denom = vec![NINF; n];

                for t in 0..t_len {
                    let xi = *symbol_numbers
                        .get(tok_refs[t])
                        .ok_or_else(|| NltkError::domain("tag", "symbol index missing"))?;
                    let alpha_plus_beta: Vec<f64> =
                        (0..n).map(|i| alpha[t][i] + beta[t][i]).collect();

                    if t < t_len - 1 {
                        let next_tok = tok_refs[t + 1];
                        let next_emit: Vec<f64> = (0..n)
                            .map(|j| current.output_logprob(&states[j], next_tok))
                            .collect();
                        for i in 0..n {
                            for j in 0..n {
                                let tr = current.transition_logprob(&states[i], &states[j]);
                                let term = alpha[t][i] + tr + next_emit[j] + beta[t + 1][j];
                                seq_a_numer[i][j] = logaddexp2(seq_a_numer[i][j], term);
                            }
                            seq_a_denom[i] = logaddexp2(seq_a_denom[i], alpha_plus_beta[i]);
                        }
                    } else {
                        for i in 0..n {
                            seq_b_denom[i] = logaddexp2(seq_a_denom[i], alpha_plus_beta[i]);
                        }
                    }

                    for i in 0..n {
                        seq_b_numer[i][xi] = logaddexp2(seq_b_numer[i][xi], alpha_plus_beta[i]);
                    }
                }

                for i in 0..n {
                    for j in 0..n {
                        a_numer[i][j] = logaddexp2(a_numer[i][j], seq_a_numer[i][j] - lpk);
                    }
                    for k in 0..m {
                        b_numer[i][k] = logaddexp2(b_numer[i][k], seq_b_numer[i][k] - lpk);
                    }
                    a_denom[i] = logaddexp2(a_denom[i], seq_a_denom[i] - lpk);
                    b_denom[i] = logaddexp2(b_denom[i], seq_b_denom[i] - lpk);
                }

                total_logprob += lpk;
                if !total_logprob.is_finite() {
                    return Err(NltkError::domain(
                        "tag",
                        "Baum-Welch log-probability diverged to a non-finite value",
                    ));
                }
            }

            // Update MutableProbDist parameters with log-space normalization.
            for i in 0..n {
                let si = &states[i];
                let mut log_ai: Vec<f64> = (0..n)
                    .map(|j| {
                        if a_denom[i] <= NINF || a_numer[i][j] <= NINF {
                            NINF
                        } else {
                            a_numer[i][j] - a_denom[i]
                        }
                    })
                    .collect();
                let norm_a = logsumexp2(&log_ai);
                if norm_a > NINF && norm_a.is_finite() {
                    for val in &mut log_ai {
                        if *val > NINF {
                            *val -= norm_a;
                        }
                    }
                    if let Some(dist) = mut_transitions.get_mut(si) {
                        for j in 0..n {
                            dist.update(&states[j], log_ai[j], true)?;
                        }
                    }
                }

                if config.update_outputs {
                    let mut log_bi: Vec<f64> = (0..m)
                        .map(|k| {
                            if b_denom[i] <= NINF || b_numer[i][k] <= NINF {
                                NINF
                            } else {
                                b_numer[i][k] - b_denom[i]
                            }
                        })
                        .collect();
                    let norm_b = logsumexp2(&log_bi);
                    if norm_b > NINF && norm_b.is_finite() {
                        for val in &mut log_bi {
                            if *val > NINF {
                                *val -= norm_b;
                            }
                        }
                        if let Some(dist) = mut_outputs.get_mut(si) {
                            for k in 0..m {
                                dist.update(&symbols[k], log_bi[k], true)?;
                            }
                        }
                    }
                }
            }

            current = rebuild_hmm(
                &symbols,
                &states,
                &mut_transitions,
                if config.update_outputs {
                    Some(&mut_outputs)
                } else {
                    None
                },
                &initial.outputs,
                &initial.priors,
                config.limits,
            )?;

            if iter > 0
                && let Some(prev_lp) = last_logprob
                && (total_logprob - prev_lp).abs() < config.convergence_logprob
            {
                break;
            }
            last_logprob = Some(total_logprob);
        }

        Ok(current)
    }

    fn init_random_model(&self, seed: u64, limits: NlpLimits) -> Result<HiddenMarkovModelTagger> {
        if self.states.is_empty() || self.symbols.is_empty() {
            return Err(NltkError::invalid_argument(
                "states",
                "Baum-Welch without an initial model requires non-empty trainer states and symbols",
            ));
        }
        let mut rng = SplitMix64::new(seed);
        let priors = random_prob_dist(&self.states, &mut rng)?;
        let mut transitions = BTreeMap::new();
        let mut outputs = BTreeMap::new();
        for s in &self.states {
            transitions.insert(s.clone(), random_prob_dist(&self.states, &mut rng)?);
            outputs.insert(s.clone(), random_prob_dist(&self.symbols, &mut rng)?);
        }
        HiddenMarkovModelTagger::with_limits(
            self.symbols.clone(),
            self.states.clone(),
            transitions,
            outputs,
            priors,
            limits,
        )
    }
}

fn rebuild_hmm(
    symbols: &[String],
    states: &[String],
    mut_transitions: &BTreeMap<String, MutableProbDist<String>>,
    mut_outputs: Option<&BTreeMap<String, MutableProbDist<String>>>,
    fallback_outputs: &BTreeMap<String, Arc<dyn ProbDistI<String>>>,
    priors: &Arc<dyn ProbDistI<String>>,
    limits: NlpLimits,
) -> Result<HiddenMarkovModelTagger> {
    let transitions: BTreeMap<String, Arc<dyn ProbDistI<String>>> = mut_transitions
        .iter()
        .map(|(k, v)| (k.clone(), Arc::new(v.clone()) as Arc<dyn ProbDistI<String>>))
        .collect();
    let outputs: BTreeMap<String, Arc<dyn ProbDistI<String>>> = match mut_outputs {
        Some(mo) => mo
            .iter()
            .map(|(k, v)| (k.clone(), Arc::new(v.clone()) as Arc<dyn ProbDistI<String>>))
            .collect(),
        None => fallback_outputs.clone(),
    };
    HiddenMarkovModelTagger::with_limits(
        symbols.to_vec(),
        states.to_vec(),
        transitions,
        outputs,
        Arc::clone(priors),
        limits,
    )
}

fn random_prob_dist(
    samples: &[String],
    rng: &mut SplitMix64,
) -> Result<Arc<dyn ProbDistI<String>>> {
    let mut raw: Vec<f64> = Vec::with_capacity(samples.len());
    let mut sum = 0.0_f64;
    for _ in samples {
        // Strictly positive draw in (0, 1] so no state/emission starts dead.
        let v = rng.next_f64_unit() + 1e-6;
        raw.push(v);
        sum += v;
    }
    let mut map = BTreeMap::new();
    for (sample, v) in samples.iter().zip(raw) {
        map.insert(sample.clone(), v / sum);
    }
    Ok(Arc::new(DictionaryProbDist::new(map, false, false)?))
}

fn dedup_preserve_order(items: Vec<String>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for item in items {
        if seen.insert(item.clone()) {
            out.push(item);
        }
    }
    out
}

fn clamp_logprob(lp: f64) -> f64 {
    if !lp.is_finite() || lp <= NINF {
        NINF
    } else {
        lp
    }
}

fn exp2_safe(lp: f64) -> f64 {
    if !lp.is_finite() || lp <= -1075.0 {
        0.0
    } else {
        2.0_f64.powf(lp)
    }
}

fn logsumexp2(values: &[f64]) -> f64 {
    let mut max_val = NINF;
    for &v in values {
        if v > max_val {
            max_val = v;
        }
    }
    if max_val <= NINF || !max_val.is_finite() {
        return NINF;
    }
    let mut sum = 0.0_f64;
    for &v in values {
        if v > NINF {
            let diff = v - max_val;
            if diff > -1075.0 {
                sum += 2.0_f64.powf(diff);
            }
        }
    }
    if sum <= 0.0 {
        NINF
    } else {
        max_val + sum.log2()
    }
}

fn logaddexp2(a: f64, b: f64) -> f64 {
    if a <= NINF {
        return b;
    }
    if b <= NINF {
        return a;
    }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    let diff = lo - hi;
    if diff <= -1075.0 {
        hi
    } else {
        hi + (1.0 + 2.0_f64.powf(diff)).log2()
    }
}

fn sample_from_list(
    dist: &dyn ProbDistI<String>,
    quantile: f64,
    candidates: &[String],
) -> Result<String> {
    let mut cum = 0.0_f64;
    let mut last_pos: Option<&String> = None;
    for candidate in candidates {
        let p = dist.prob(candidate);
        if p > 0.0 {
            last_pos = Some(candidate);
            if cum <= quantile && quantile <= cum + p {
                return Ok(candidate.clone());
            }
            cum += p;
        }
    }
    if (cum - 1.0).abs() <= 1e-6
        && let Some(item) = last_pos
    {
        return Ok(item.clone());
    }
    Err(NltkError::domain(
        "tag",
        "invalid probability distribution in HMM sampling: probabilities do not sum to 1.0",
    ))
}
