//! Layer-4 NLP algorithms for the `nltk-resf` workspace.
//!
//! Provides statistical classification, vector-space clustering, n-gram language modeling,
//! transformation-based learning (`tbl`), part-of-speech tagging (`tag`), sentiment analysis
//! (`sentiment`), word sense disambiguation (`wsd`), statistical machine translation and
//! evaluation metrics (`translate`), text exploration (`text`), and corpus-dependent
//! tokenizers (`tokenize`).
//!
//! # Design Guarantees
//!
//! - Safe Rust only (`#![deny(unsafe_code)]`) with zero production panics or `unwrap()` calls.
//! - Deterministic training and inference using `BTreeMap`, `BTreeSet`, and explicit `SplitMix64`
//!   seeds.
//! - Explicit iteration, feature, cluster, beam, and sentence-length bounds via
//!   [`limits::NlpLimits`].
//! - Zero pickle dependencies and zero stdout/plotting side effects.
//!
//! # Modules
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`limits`] | Configurable resource bounds ([`limits::NlpLimits`]) and default limits. |
//! | [`classify`] | [`classify::NaiveBayesClassifier`], decision trees, Maxent, and `TextCat`. |
//! | [`cluster`] | [`cluster::KMeansClusterer`], [`cluster::GAAClusterer`], [`cluster::EMClusterer`], and SVD. |
//! | [`lm`] | N-gram language models (`MLE`, `Lidstone`, `Laplace`, `StupidBackoff`, interpolated smoothers). |
//! | [`tbl`] | Transformation-Based Learning templates, rules, and error analysis. |
//! | [`tag`] | Sequential backoff, Brill, HMM, TnT, and averaged-perceptron POS taggers. |
//! | [`sentiment`] | Rule-based VADER polarity analysis and classifier-backed [`sentiment::SentimentAnalyzer`]. |
//! | [`wsd`] | Stateless Lesk word sense disambiguation over WordNet synsets. |
//! | [`translate`] | IBM Models 1–5, phrase extraction, stack decoding, and BLEU/NIST/chrF/METEOR/GLEU/RIBES metrics. |
//! | [`text`] | Concordance indexing, context indexing, token regex search, and TF-IDF collections. |
//! | [`tokenize`] | Corpus-dependent [`tokenize::TextTilingTokenizer`] and [`tokenize::NISTTokenizer`]. |
//!
//! # Quick Start
//!
//! ```rust
//! use nltk_resf_nlp::tag::{DefaultTagger, TaggerI};
//! use nltk_resf_nlp::translate::bleu_score::sentence_bleu;
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let tagger = DefaultTagger::new("NN");
//! let tagged = tagger.tag(&["cats", "sleep"])?;
//! assert_eq!(tagged[0], ("cats".to_owned(), Some("NN".to_owned())));
//!
//! let sent: Vec<String> = ["the", "cat", "sat", "on", "mat"].iter().map(|s| (*s).to_owned()).collect();
//! let score = sentence_bleu(&[sent.clone()], &sent, &[0.25; 4], None, false)?;
//! assert!((score - 1.0).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```

// DD:F-3 — Deny unsafe code across the layer-4 nltk-nlp crate.
// DD:DQ-92 — Establish crates/nltk-nlp as the 7th workspace member in the unidirectional DAG.
#![deny(unsafe_code)]
// DD:DQ-159 — Enforce missing_docs across lower library crates.
#![warn(missing_docs)]

pub mod classify;
pub mod cluster;
pub mod limits;
pub mod lm;
mod rng;
pub mod sentiment;
pub mod tag;
pub mod tbl;
pub mod text;
pub mod tokenize;
pub mod translate;
pub mod wsd;
