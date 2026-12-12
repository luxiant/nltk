//! Layer-4 NLP algorithms for classification, clustering, n-gram language modeling,
//! transformation-based learning (`tbl`), and part-of-speech tagging (`tag`).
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
pub mod tag;
pub mod tbl;
