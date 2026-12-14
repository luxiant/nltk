//! Thread-safe first-order theorem prover and model builder interfaces.
//!
//! External theorem-prover binary wrappers (`Prover9`, `Mace4`) are omitted from this pure-Rust
//! crate; callers inject pure-Rust [`Prover`] and [`ModelBuilder`] implementations directly.

use nltk_resf_core::logic::Expression;
use nltk_resf_infra::Result;

use crate::sem::evaluate::Valuation;

// DD:DQ-145 — Define Send + Sync Prover, ModelBuilder, and ProofResult traits without Prover9/Mace4 (O-1).

/// Outcome of a theorem-proving attempt, including the proof verdict and trace string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofResult {
    /// `true` when the goal was proved from the assumptions (or assumptions alone are refutable).
    pub proved: bool,
    /// Human-readable deterministic proof trace.
    pub trace: String,
}

impl ProofResult {
    /// Create a new [`ProofResult`].
    pub fn new(proved: bool, trace: impl Into<String>) -> Self {
        Self {
            proved,
            trace: trace.into(),
        }
    }
}

/// Thread-safe interface for first-order theorem provers.
pub trait Prover: Send + Sync {
    /// Attempt to prove `goal` from `assumptions`, returning both verdict and trace.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if the input violates validation,
    /// resource-bound, or domain constraints for this implementation.
    fn prove_with_trace(
        &self,
        goal: Option<&Expression>,
        assumptions: &[Expression],
    ) -> Result<ProofResult>;

    /// Attempt to prove `goal` from `assumptions`, returning `true` if proved.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if the input violates validation,
    /// resource-bound, or domain constraints for this implementation.
    fn prove(&self, goal: Option<&Expression>, assumptions: &[Expression]) -> Result<bool> {
        Ok(self.prove_with_trace(goal, assumptions)?.proved)
    }
}

/// Thread-safe interface for first-order model builders.
pub trait ModelBuilder: Send + Sync {
    /// Attempt to construct a [`Valuation`] satisfying `assumptions` (and `-goal` if given).
    ///
    /// Returns `Ok(Some(valuation))` if a model was found, or `Ok(None)` if no model was found.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if the input violates validation,
    /// resource-bound, or domain constraints for this implementation.
    fn build_model(
        &self,
        goal: Option<&Expression>,
        assumptions: &[Expression],
    ) -> Result<Option<Valuation>>;
}
