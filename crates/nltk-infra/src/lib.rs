//! Layer-0 infrastructure crate for the `nltk-resf` workspace.
//!
//! Provides unified error types, lazy sequence combinators, deterministic ordered collections,
//! sequence and graph utilities, filesystem path sandboxing, resource-bounded regular
//! expressions, non-pickle serialization (`jsontags`, `tabdata`), bounded XML parsing,
//! stateless resource lookup (`data`), and an offline-testable package downloader (`downloader`).
//!
//! # Design Guarantees
//!
//! - Safe Rust only (`#![deny(unsafe_code)]`) with zero production `unwrap()` or panic paths.
//! - Deterministic iteration and serialization via `BTreeMap` and `BTreeSet`.
//! - Explicit security boundaries for path traversal, symlink escapes, ZIP bombs, XML entities,
//!   and ReDoS patterns.
//! - External dependency types (`regex`, `serde_json`, `zip`, optional `ureq`) remain private
//!   behind workspace-owned wrappers and [`NltkError`].
//!
//! # Feature Flags
//!
//! | Feature | Default | Effect | Dependency Impact |
//! | --- | --- | --- | --- |
//! | `default` | Yes | Offline-safe core infrastructure without network I/O | Core dependencies only (`regex`, `serde`, `serde_json`, `zip`) |
//! | `http` | No | Enables `downloader::HttpClientTransport` and `downloader::HttpTransportConfig` | Adds synchronous pure-Rust TLS client (`ureq` with `rustls`) |
//!
//! # Modules
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`error`] | Unified [`NltkError`], [`Result`], and [`SecurityErrorKind`] error hierarchy. |
//! | [`collections`] | Lazy sequence combinators and deterministic insertion-ordered [`collections::OrderedMap`]. |
//! | [`util`] | Sequence padding, n-grams, everygrams, skipgrams, combinatorics, and graph helpers. |
//! | [`pathsec`] | Canonical sandbox roots ([`pathsec::SafeRoot`]) and archive member path validation. |
//! | [`redos`] | Linear-time [`redos::BoundedRegex`] with compile-size and input-byte caps. |
//! | [`xml`] | Bounded pure-Rust XML parser defending against DTD and entity expansion attacks. |
//! | [`jsontags`] | Whitelist-based `!`-tagged JSON codec registry replacing Python pickle. |
//! | [`tabdata`] | Pure standard-library TSV encoding and decoding helpers. |
//! | [`data`] | Stateless [`data::DataFinder`], path pointers, and [`data::ResourceDecoder`] trait. |
//! | [`downloader`] | Package index parser, checksum verifier, and transport-injected [`downloader::Downloader`]. |
//!
//! # Quick Start
//!
//! ```rust
//! use nltk_resf_infra::redos::{BoundedRegex, RedosLimits};
//! use nltk_resf_infra::util::ngrams;
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let matcher = BoundedRegex::new(r"[A-Za-z]+", RedosLimits::default())?;
//! let matches = matcher.find_all("Rust NLP")?;
//! assert_eq!(matches, vec![(0, 4), (5, 8)]);
//!
//! let bigrams: Vec<Vec<&str>> = ngrams(["natural", "language", "toolkit"], 2)?.collect();
//! assert_eq!(bigrams, vec![vec!["natural", "language"], vec!["language", "toolkit"]]);
//! # Ok(())
//! # }
//! ```

// DD:F-3 — Deny unsafe code across the layer-0 infrastructure crate.
#![deny(unsafe_code)]
// DD:DQ-159 — Enforce missing_docs across lower library crates.
#![warn(missing_docs)]

// DD:DQ-21 — Keep external zip crate isolated behind the private archive adapter.
mod archive;
// DD:DQ-23 — Keep pure-Rust SHA-256 and MD5 checksum helpers behind a private adapter.
mod checksum;
// DD:DQ-150 — Keep external ureq HTTP/TLS crate isolated behind a private optional adapter.
#[cfg(feature = "http")]
mod http;

pub mod collections;
pub mod data;
pub mod downloader;
pub mod error;
pub mod jsontags;
pub mod pathsec;
pub mod redos;
pub mod tabdata;
pub mod util;
// DD:DQ-72 — Promote pure-Rust safe XML parser to a public nltk-infra module without exposing it on the top-level nltk facade.
pub mod xml;

// DD:DQ-21 — Re-export ArchiveLimits and its default bounds at the crate root without leaking zip types.
pub use crate::archive::{
    ArchiveLimits, DEFAULT_MAX_ARCHIVE_ENTRIES, DEFAULT_MAX_ARCHIVE_ENTRY_BYTES,
    DEFAULT_MAX_ARCHIVE_TOTAL_BYTES, DEFAULT_MAX_COMPRESSION_RATIO,
};
// DD:DQ-7 — Re-export core error types at the nltk-infra crate root.
pub use crate::error::{NltkError, Result, SecurityErrorKind};
