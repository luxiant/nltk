//! Layer-5 syntactic parsing, shallow chunking, CCG, and TGrep2 crate for the Rust NLTK workspace.
//!
//! Provides resource-bounded, deterministic, pure safe Rust implementations of:
//! - [`limits`]: configurable [`limits::ParseLimits`] preventing unbounded search, edge,
//!   unification, category-depth, TGrep, and tree blowup;
//! - [`chunk`]: shallow chunking (`ChunkParserI`, `RegexpParser`, `ChunkScore`, `chunk::util`,
//!   non-pickle `NEChunkParser`, stateless `ne_chunk`/`ne_chunk_sents`);
//! - [`parse`]: syntactic parsing (`ParserI`, `ProbabilisticParserI`, `FeatureParserI`,
//!   `RecursiveDescentParser`, `ShiftReduceParser`, `ChartParser`, `EarleyChartParser`,
//!   `ViterbiParser`, `pchart`, `featurechart`, projective/non-projective/transition dependency
//!   parsers, `Stepping*` state machines, and stateless `load_parser` for `.cfg`/`.pcfg`/`.fcfg`);
//! - [`ccg`]: Combinatory Categorial Grammar categories, combinators, deterministic lexicon,
//!   CYK chart parser with lambda-calculus semantic composition, and pure derivation formatting;
//! - [`tgrep`]: pure safe Rust TGrep2 tree-pattern search engine over `ParentedView` and
//!   `BoundedRegex`.

// DD:F-3 — Deny unsafe code across the layer-5 nltk-parse crate.
// DD:DQ-121 — Declare #![deny(unsafe_code)] at crates/nltk-parse/src/lib.rs crate root.
#![deny(unsafe_code)]

pub mod ccg;
pub mod chunk;
pub mod limits;
pub mod parse;
pub(crate) mod rng;
pub mod tgrep;
