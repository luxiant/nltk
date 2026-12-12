//! Layer-6 formal semantics (`sem`) and first-order automated reasoning (`inference`) crate
//! for pure safe Rust NLTK.
//!
//! Completes the unidirectional workspace DAG (`nltk -> nltk-semantics -> nltk-parse ->
//! nltk-nlp -> nltk-corpus -> nltk-text -> nltk-core -> nltk-infra`), dismantling the final
//! `sem <-> parse` axis of upstream NLTK's Cycle Cluster 1.

// DD:F-3 — Deny unsafe code across the entire nltk-semantics crate.
// DD:DQ-138 — Establish layer-6 nltk-semantics with unidirectional dependencies and #![deny(unsafe_code)].
#![deny(unsafe_code)]

pub mod inference;
pub mod limits;
pub mod sem;

#[cfg(test)]
mod tests;
