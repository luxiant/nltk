//! Layer-0 infrastructure crate for the Rust NLTK workspace.
//!
//! Provides unified error handling, lazy sequence combinators, deterministic collections and
//! pure utilities, filesystem path sandboxing, resource-bounded regular expressions, safe
//! non-pickle serialization (`jsontags`, `tabdata`), thread-safe resource loading (`data`),
//! and an offline-testable package downloader (`downloader`).

// DD:F-3 — Deny unsafe code across the layer-0 infrastructure crate.
#![deny(unsafe_code)]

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
