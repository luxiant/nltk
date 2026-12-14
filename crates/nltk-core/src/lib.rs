//! Layer-1 core domain data structures for the `nltk-resf` workspace.
//!
//! Depends unidirectionally on [`nltk_resf_infra`] with zero additional external dependencies,
//! providing deterministic probability distributions, value-owned syntax trees, cycle-guarded
//! dependency graphs, arena-graph feature structures, formal grammars (`CFG`, `PCFG`,
//! `FeatureGrammar`, `DependencyGrammar`), and first-order predicate logic / lambda calculus.
//!
//! # Design Guarantees
//!
//! - Safe Rust only (`#![deny(unsafe_code)]`) with zero production panics or `unwrap()` calls.
//! - Deterministic iteration and tie-breaking backed by `BTreeMap` and `BTreeSet`.
//! - Explicit nesting depth, node count, and step budgets preventing stack overflow and
//!   exponential unification or beta-reduction blow-up.
//! - Non-recursive iterative parsers for bracketed trees, CoNLL dependency graphs, and grammars.
//!
//! # Modules
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`probability`] | Frequency distributions ([`probability::FreqDist`]), statistical estimators, and base-2 log utilities. |
//! | [`tree`] | Value-owned [`tree::Tree`], bracketed parser, pretty-printer, and CNF transforms. |
//! | [`dependency`] | Cycle-guarded [`dependency::DependencyGraph`], CoNLL codecs, and DOT formatting. |
//! | [`featstruct`] | Arena-graph [`featstruct::FeatStruct`], reentrance, unification, and subsumption. |
//! | [`grammar`] | Plain and feature grammars ([`grammar::CFG`], [`grammar::PCFG`], [`grammar::FeatureGrammar`]) and decoders. |
//! | [`logic`] | First-order logic and lambda calculus [`logic::Expression`], alpha conversion, and beta reduction. |
//!
//! # Quick Start
//!
//! ```rust
//! use nltk_resf_core::grammar::CFG;
//! use nltk_resf_core::probability::FreqDist;
//! use nltk_resf_core::tree::Tree;
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let freq = FreqDist::from_iter_checked(["the", "cat", "the"])?;
//! assert_eq!(freq.count(&"the"), 2);
//!
//! let tree = Tree::from_string("(S (NP cats) (VP sleep))")?;
//! assert_eq!(tree.leaves(), vec![&"cats".to_owned(), &"sleep".to_owned()]);
//!
//! let cfg = CFG::from_string("S -> NP VP\nNP -> 'cats'\nVP -> 'sleep'")?;
//! assert_eq!(cfg.productions().len(), 3);
//! # Ok(())
//! # }
//! ```

// DD:F-3 — Deny unsafe code across the layer-1 core crate.
// DD:DQ-27 — Establish crates/nltk-core as a workspace member with #![deny(unsafe_code)].
#![deny(unsafe_code)]
// DD:DQ-159 — Enforce missing_docs across lower library crates.
#![warn(missing_docs)]

// DD:F-1 — Align core domain modules into a unidirectional layer above nltk-infra.
// DD:DQ-28 — Implement core-1 modules using pure Rust std and nltk-infra only.
// DD:DQ-41 — Implement core-2 modules using pure Rust std and nltk-infra only.

pub mod dependency;
pub mod featstruct;
pub mod grammar;
pub mod logic;
pub mod probability;
pub mod tree;
