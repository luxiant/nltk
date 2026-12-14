//! First-order automated theorem proving, discourse reasoning, and nonmonotonic inference.
//!
//! Mirrors Python `nltk.inference` with pure safe Rust [`TableauProver`],
//! [`ResolutionProver`], [`DiscourseTester`], and nonmonotonic wrappers
//! ([`ClosedDomainProver`], [`UniqueNamesProver`], [`ClosedWorldProver`]), all bounded by
//! [`SemanticsLimits`](crate::limits::SemanticsLimits) without external prover binaries.
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_core::logic::Expression;
//! use nltk_resf_semantics::inference::{Prover, ResolutionProver, TableauProver};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let goal = Expression::from_string("mortal(socrates)")?;
//! let assumptions = vec![
//!     Expression::from_string("man(socrates)")?,
//!     Expression::from_string("all x.(man(x) -> mortal(x))")?,
//! ];
//! assert!(ResolutionProver::default().prove(Some(&goal), &assumptions)?);
//! assert!(TableauProver::default().prove(Some(&goal), &assumptions)?);
//! # Ok(())
//! # }
//! ```

pub mod api;
pub mod discourse;
pub mod nonmonotonic;
pub mod resolution;
pub mod tableau;

pub use api::{ModelBuilder, ProofResult, Prover};
pub use discourse::{
    CfgReadingCommand, DepParseFn, DiscourseTester, DrtGlueReadingCommand, Reading, ReadingCommand,
    load_fol,
};
pub use nonmonotonic::{ClosedDomainProver, ClosedWorldProver, UniqueNamesProver, get_domain};
pub use resolution::{
    ANSWER_KEY, Clause, ResolutionBindings, ResolutionProver, clausify, decorate_clauses,
    most_general_unification,
};
pub use tableau::{Agenda, Categories, Context, TableauProver};
