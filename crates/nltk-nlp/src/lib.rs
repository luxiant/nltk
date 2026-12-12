//! Layer-4 NLP algorithms for classification, clustering, and n-gram language modeling.
//!
//! All algorithms are implemented in pure safe Rust (`#![deny(unsafe_code)]`) with
//! deterministic data structures (`BTreeMap`, `BTreeSet`), explicit seeded PRNG (`SplitMix64`),
//! and configurable resource bounds ([`limits::NlpLimits`]).

// DD:F-3 — Deny unsafe code across the layer-4 nltk-nlp crate.
// DD:DQ-92 — Establish crates/nltk-nlp as the 7th workspace member in the unidirectional DAG.
#![deny(unsafe_code)]

pub mod classify;
pub mod cluster;
pub mod limits;
pub mod lm;
mod rng;
