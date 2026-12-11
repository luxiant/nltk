//! Layer-1 core domain data structures for the Natural Language Toolkit in Rust.
//!
//! This crate depends unidirectionally on [`nltk_infra`] and introduces zero additional
//! external crate dependencies, providing deterministic statistical distributions,
//! value-owned syntax trees and tree transformations, and cycle-guarded dependency graphs.

// DD:F-3 — Deny unsafe code across the layer-1 core crate.
// DD:DQ-27 — Establish crates/nltk-core as a workspace member with #![deny(unsafe_code)].
#![deny(unsafe_code)]

// DD:F-1 — Align core domain modules into a unidirectional layer above nltk-infra.
// DD:DQ-28 — Implement core-1 modules using pure Rust std and nltk-infra only.

/// Deterministic dependency graph model, CoNLL codecs, cycle detection, and DOT serialization.
pub mod dependency;

/// Deterministic frequency distributions, statistical estimators, and base-2 log utilities.
pub mod probability;

/// Value-owned syntax trees, non-recursive bracketed parser, formatting, and tree transforms.
pub mod tree;
