//! Layer-6 formal semantics (`sem`) and first-order automated reasoning (`inference`) crate
//! for the `nltk-resf` workspace.
//!
//! Completes the unidirectional workspace DAG (`nltk-resf -> nltk-resf-semantics ->
//! nltk-resf-parse -> nltk-resf-nlp -> nltk-resf-corpus -> nltk-resf-text -> nltk-resf-core ->
//! nltk-resf-infra`), separating semantic interpretation and theorem proving from lower-layer
//! parsing and logic without import cycles.
//!
//! # Design Guarantees
//!
//! - Safe Rust only (`#![deny(unsafe_code)]`) with zero production panics or `unwrap()` calls.
//! - Explicit domain-size, DRS nesting-depth, Cooper-reading, Glue-premise, prover-step, and
//!   clause/agenda ceilings via [`limits::SemanticsLimits`].
//! - Non-recursive heap-stack Tableau proving, sound unification resolution, and deterministic
//!   ASCII DRT box formatting.
//! - Zero external theorem-prover binary requirements (`Prover9`, `Mace4`, `Boxer` omitted).
//!
//! # Modules
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`limits`] | Configurable [`limits::SemanticsLimits`] and default security/resource bounds. |
//! | [`sem`] | Model-theoretic evaluation, Cooper storage, DRT, linear logic, Glue, relation extraction, Skolemization, Hole Semantics, and LFG. |
//! | [`inference`] | [`inference::Prover`], [`inference::TableauProver`], [`inference::ResolutionProver`], discourse testing, and nonmonotonic inference. |
//!
//! # Quick Start
//!
//! ```rust
//! use nltk_resf_core::logic::Expression;
//! use nltk_resf_semantics::inference::{Prover, ResolutionProver};
//! use nltk_resf_semantics::sem::{Assignment, EvalValue, Model, read_valuation};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let val = read_valuation("john => j\nwalk => {j}")?;
//! let dom = val.domain();
//! let model = Model::new(dom.clone(), val)?;
//! assert_eq!(model.evaluate("walk(john)", &Assignment::empty(dom))?, EvalValue::Bool(true));
//!
//! let goal = Expression::from_string("P(a)")?;
//! let assumption = Expression::from_string("all x.P(x)")?;
//! assert!(ResolutionProver::default().prove(Some(&goal), &[assumption])?);
//! # Ok(())
//! # }
//! ```

// DD:F-3 — Deny unsafe code across the entire nltk-semantics crate.
// DD:DQ-138 — Establish layer-6 nltk-semantics with unidirectional dependencies and #![deny(unsafe_code)].
#![deny(unsafe_code)]
// DD:DQ-159 — Enforce missing_docs across lower library crates.
#![warn(missing_docs)]

pub mod inference;
pub mod limits;
pub mod sem;

#[cfg(test)]
mod tests;
