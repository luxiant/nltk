//! Layer-2 text processing crate for the Natural Language Toolkit in Rust.
//!
//! Provides deterministic, thread-safe (`Send + Sync`) tokenizers, Punkt unsupervised
//! sentence boundary detection with non-pickle `punkt_tab` decoding, stateless top-level
//! tokenization helpers, pure-Rust stemmers, evaluation and association metrics, and
//! collocation finders built solely on `nltk-core` and `nltk-infra`.

// DD:F-3 — Deny unsafe code across the layer-2 nltk-text crate.
// DD:DQ-50 — Enforce #![deny(unsafe_code)] at the crate root of crates/nltk-text.
// DD:DQ-60 — Expand nltk-text with stem, metrics, and collocations with zero new external crates.
#![deny(unsafe_code)]

pub mod collocations;
pub mod metrics;
pub mod stem;
pub mod tokenize;
