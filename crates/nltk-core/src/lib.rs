//! Layer-1 core domain data structures for the Natural Language Toolkit in Rust.
//!
//! This crate depends unidirectionally on [`nltk_infra`] and introduces zero additional
//! external crate dependencies, providing deterministic statistical distributions,
//! value-owned syntax trees and tree transformations, cycle-guarded dependency graphs,
//! pure first-order logic and lambda calculus, arena-graph feature structures, and
//! formal grammars (`CFG`, `PCFG`, `FeatureGrammar`, `DependencyGrammar`).

// DD:F-3 — Deny unsafe code across the layer-1 core crate.
// DD:DQ-27 — Establish crates/nltk-core as a workspace member with #![deny(unsafe_code)].
#![deny(unsafe_code)]

// DD:F-1 — Align core domain modules into a unidirectional layer above nltk-infra.
// DD:DQ-28 — Implement core-1 modules using pure Rust std and nltk-infra only.
// DD:DQ-41 — Implement core-2 modules using pure Rust std and nltk-infra only.

/// Deterministic dependency graph model, CoNLL codecs, cycle detection, and DOT serialization.
pub mod dependency;

/// Safe Rust arena-graph feature structures, reentrance, unification, and FVM formatting.
pub mod featstruct;

/// Formal grammars (`CFG`, `PCFG`, `FeatureGrammar`, `DependencyGrammar`) and resource decoders.
pub mod grammar;

/// Pure first-order predicate logic, lambda calculus, bounded beta reduction, and type checking.
pub mod logic;

/// Deterministic frequency distributions, statistical estimators, and base-2 log utilities.
pub mod probability;

/// Value-owned syntax trees, non-recursive bracketed parser, formatting, and tree transforms.
pub mod tree;
