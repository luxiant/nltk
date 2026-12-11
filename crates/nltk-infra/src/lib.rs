//! Layer-0 infrastructure crate for the Rust NLTK workspace.
//!
//! Provides unified error handling, lazy sequence combinators, deterministic collections and
//! pure utilities, filesystem path sandboxing, and resource-bounded regular expressions.

// DD:F-3 — Deny unsafe code across the layer-0 infrastructure crate.
#![deny(unsafe_code)]

pub mod collections;
pub mod error;
pub mod pathsec;
pub mod redos;
pub mod util;

// DD:DQ-7 — Re-export core error types at the nltk-infra crate root.
pub use crate::error::{NltkError, Result, SecurityErrorKind};
