//! Layer-2 text processing crate for the `nltk-resf` workspace.
//!
//! Provides deterministic, thread-safe (`Send + Sync`) tokenizers, Punkt unsupervised
//! sentence boundary detection with non-pickle `punkt_tab` decoding, pure-Rust stemmers,
//! evaluation and association metrics, and collocation finders built solely on
//! [`nltk_resf_core`] and [`nltk_resf_infra`].
//!
//! # Design Guarantees
//!
//! - Safe Rust only (`#![deny(unsafe_code)]`) with zero production panics or `unwrap()` calls.
//! - Stateless, `Send + Sync` tokenizers and stemmers with explicit input and token-length caps.
//! - Deterministic collocation ranking and metric evaluation using `BTreeMap` and explicit tie-breaking.
//! - Zero pickle dependencies: Punkt models decode exclusively from `punkt_tab` TSV tables.
//!
//! # Modules
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`tokenize`] | [`tokenize::TokenizerI`], regex/Treebank/Tweet/Toktok/MWE/syllable tokenizers, and Punkt sentence splitting. |
//! | [`stem`] | [`stem::StemmerI`] and 9 pure-Rust stemmers (Porter, Snowball, Lancaster, ISRI, RSLP, Cistem, ARLSTem, Regexp). |
//! | [`metrics`] | Edit distance, confusion matrix, inter-annotator agreement, segmentation, Spearman rank, Paice, and association measures. |
//! | [`collocations`] | Deterministic bigram, trigram, and quadgram collocation finders ([`collocations::BigramCollocationFinder`]). |
//!
//! # Quick Start
//!
//! ```rust
//! use nltk_resf_text::metrics::edit_distance;
//! use nltk_resf_text::stem::{PorterStemmer, StemmerI};
//! use nltk_resf_text::tokenize::{NLTKWordTokenizer, TokenizerI};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let tokens = NLTKWordTokenizer::new().tokenize("Cats are running.")?;
//! assert_eq!(tokens, vec!["Cats", "are", "running", "."]);
//!
//! let stemmer = PorterStemmer::new();
//! assert_eq!(stemmer.stem("running")?, "run");
//! assert_eq!(edit_distance("kitten", "sitting")?, 3);
//! # Ok(())
//! # }
//! ```

// DD:F-3 — Deny unsafe code across the layer-2 nltk-text crate.
// DD:DQ-50 — Enforce #![deny(unsafe_code)] at the crate root of crates/nltk-text.
// DD:DQ-60 — Expand nltk-text with stem, metrics, and collocations with zero new external crates.
#![deny(unsafe_code)]
// DD:DQ-159 — Enforce missing_docs across lower library crates.
#![warn(missing_docs)]

pub mod collocations;
pub mod metrics;
pub mod stem;
pub mod tokenize;
