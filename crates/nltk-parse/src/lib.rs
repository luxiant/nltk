//! Layer-5 syntactic parsing, shallow chunking, CCG, and TGrep2 crate for the `nltk-resf` workspace.
//!
//! Provides resource-bounded, deterministic, pure safe Rust implementations of shallow
//! chunking, context-free and probabilistic chart parsing, feature-grammar chart parsing,
//! projective/non-projective/transition dependency parsing, Combinatory Categorial Grammar
//! (CCG), and TGrep2 tree-pattern search.
//!
//! # Design Guarantees
//!
//! - Safe Rust only (`#![deny(unsafe_code)]`) with zero production panics or `unwrap()` calls.
//! - Explicit search-step, chart-edge, parse-tree-node, unification, CCG category-depth, and
//!   TGrep pattern bounds via [`limits::ParseLimits`].
//! - Non-recursive iterative parsing and deterministic ordering across all chart and dependency
//!   parsers.
//! - Zero pickle dependencies: named-entity chunkers and transition parsers serialize via safe
//!   structured formats only.
//!
//! # Modules
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`limits`] | Configurable [`limits::ParseLimits`] and default ceilings for chunking and parsing. |
//! | [`chunk`] | [`chunk::ChunkParserI`], [`chunk::RegexpParser`], [`chunk::ChunkScore`], and stateless [`chunk::NEChunkParser`]. |
//! | [`parse`] | CFG, PCFG, feature-CFG, Earley, Viterbi, `pchart`, projective/non-projective/transition dependency parsers. |
//! | [`ccg`] | CCG categories, combinators, [`ccg::CCGLexicon`], [`ccg::CCGChartParser`], and derivation formatting. |
//! | [`tgrep`] | TGrep2 tree-pattern search engine over `ParentedView` and bounded regular expressions. |
//!
//! # Quick Start
//!
//! ```rust
//! use nltk_resf_core::grammar::CFG;
//! use nltk_resf_parse::parse::{EarleyChartParser, ParserI};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let cfg = CFG::from_string("S -> NP VP\nNP -> 'cats'\nVP -> 'sleep'")?;
//! let parser = EarleyChartParser::new(cfg);
//! let trees = parser.parse(&["cats", "sleep"])?;
//! assert_eq!(trees.len(), 1);
//! assert_eq!(trees[0].label(), "S");
//! # Ok(())
//! # }
//! ```

// DD:F-3 — Deny unsafe code across the layer-5 nltk-parse crate.
// DD:DQ-121 — Declare #![deny(unsafe_code)] at crates/nltk-parse/src/lib.rs crate root.
#![deny(unsafe_code)]
// DD:DQ-159 — Enforce missing_docs across lower library crates.
#![warn(missing_docs)]

pub mod ccg;
pub mod chunk;
pub mod limits;
pub mod parse;
pub(crate) mod rng;
pub mod tgrep;
