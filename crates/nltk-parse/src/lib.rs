//! Layer-5 syntactic parsing and shallow chunking crate for the Rust NLTK workspace.
//!
//! Provides resource-bounded, deterministic, pure safe Rust implementations of:
//! - [`limits`]: configurable [`limits::ParseLimits`] preventing unbounded search, edge, and tree blowup;
//! - [`chunk`]: shallow chunking (`ChunkParserI`, `RegexpParser`, `ChunkScore`, `chunk::util`,
//!   non-pickle `NEChunkParser`, stateless `ne_chunk`/`ne_chunk_sents`);
//! - [`parse`]: syntactic parsing (`ParserI`, `ProbabilisticParserI`, `RecursiveDescentParser`,
//!   `ShiftReduceParser`, `ChartParser`, `EarleyChartParser`, `ViterbiParser`, `pchart` 5-parser
//!   family, `Stepping*` state machines, and stateless `load_parser`).

// DD:F-3 — Deny unsafe code across the layer-5 nltk-parse crate.
// DD:DQ-121 — Declare #![deny(unsafe_code)] at crates/nltk-parse/src/lib.rs crate root.
#![deny(unsafe_code)]

pub mod chunk;
pub mod limits;
pub mod parse;
pub(crate) mod rng;
