//! Layer-2 text processing crate for the Natural Language Toolkit in Rust.
//!
//! Provides deterministic, thread-safe (`Send + Sync`) tokenizers, Punkt unsupervised
//! sentence boundary detection with non-pickle `punkt_tab` decoding, and stateless
//! top-level tokenization helpers built solely on `nltk-core` and `nltk-infra`.

// DD:F-3 — Deny unsafe code across the layer-2 nltk-text crate.
// DD:DQ-50 — Enforce #![deny(unsafe_code)] at the crate root of crates/nltk-text.
#![deny(unsafe_code)]

pub mod tokenize;
