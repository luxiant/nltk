//! Unified error types for the `nltk-resf` workspace.
//!
//! All fallible workspace operations return [`Result`] backed by [`NltkError`], categorizing
//! security policy rejections with [`SecurityErrorKind`]. External crate error types are
//! converted at crate boundaries so callers depend only on [`NltkError`].
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_infra::error::{NltkError, SecurityErrorKind};
//!
//! let err = NltkError::security_violation(
//!     SecurityErrorKind::PathTraversal,
//!     "parent directory component rejected",
//! );
//! assert!(err.to_string().contains("path traversal"));
//! ```

use std::error::Error;
use std::fmt;
use std::path::PathBuf;

// DD:DQ-7 — Provide a crate-wide Result alias backed by NltkError.
/// Convenience result alias using [`NltkError`].
pub type Result<T> = std::result::Result<T, NltkError>;

// DD:DQ-7 — Mark SecurityErrorKind as #[non_exhaustive] for forward compatibility.
// DD:DQ-8 — Enumerate the core security violation categories.
// DD:DQ-19 — Include UnsafeDeserialization to reject pickle payloads at the type boundary.
// DD:DQ-22 — Include UnsafeXml to reject DTD, entity, and unbounded XML payloads.
/// Categories of security policy violations enforced by NLTK boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SecurityErrorKind {
    /// A path attempted to escape a sandbox root via absolute, prefix, NUL, or `..` components.
    PathTraversal,
    /// A resolved filesystem target escaped its sandbox root through a symbolic link.
    SymlinkEscape,
    /// An archive member path failed validation against extraction safety rules.
    InvalidArchiveEntry,
    /// A regular expression exceeded pattern length or compiled automaton limits.
    RegexComplexityExceeded,
    /// Input text supplied to a bounded regular expression exceeded the configured byte limit.
    RegexInputTooLarge,
    /// A caller attempted to load an unsafe serialization format such as Python pickle.
    UnsafeDeserialization,
    /// An XML document contained forbidden DTD/entity declarations or exceeded safety bounds.
    UnsafeXml,
}

impl SecurityErrorKind {
    /// Return a stable, human-readable label for this security error category.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::PathTraversal => "path traversal",
            Self::SymlinkEscape => "symlink escape",
            Self::InvalidArchiveEntry => "invalid archive entry",
            Self::RegexComplexityExceeded => "regex complexity exceeded",
            Self::RegexInputTooLarge => "regex input too large",
            Self::UnsafeDeserialization => "unsafe deserialization",
            Self::UnsafeXml => "unsafe xml",
        }
    }
}

impl fmt::Display for SecurityErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

// DD:DQ-7 — Manually implement Display and std::error::Error without proc-macro crates.
// DD:DQ-8 — Provide eight explicit error variants covering I/O, lookup, validation, security, and deferred features.
/// Unified error type propagated across all NLTK crates.
#[derive(Debug)]
#[non_exhaustive]
pub enum NltkError {
    /// Filesystem or stream I/O failure annotated with operational context.
    Io {
        /// Short description of the operation that failed.
        context: String,
        /// Underlying standard library I/O error.
        source: std::io::Error,
    },
    /// Requested corpus, model, or data resource could not be located.
    Lookup {
        /// Logical name or path of the requested resource.
        resource: String,
        /// Candidate locations inspected before failing.
        searched_paths: Vec<PathBuf>,
        /// Additional diagnostic detail.
        detail: String,
    },
    /// Caller provided an out-of-range or malformed parameter value.
    InvalidArgument {
        /// Parameter name that failed validation.
        parameter: String,
        /// Explanation of why the argument was rejected.
        detail: String,
    },
    /// Operation violated a filesystem, archive, or regular expression security policy.
    SecurityViolation {
        /// Classification of the security violation.
        kind: SecurityErrorKind,
        /// Contextual details explaining the rejected input.
        detail: String,
    },
    /// Regular expression pattern failed syntax compilation or runtime checks.
    Regex {
        /// Pattern source associated with the error.
        pattern: String,
        /// Engine or validation failure detail.
        detail: String,
    },
    /// Structured data serialization or deserialization error.
    Serialization {
        /// Data format identifier (for example, `json` or `tsv`).
        format: String,
        /// Failure detail.
        detail: String,
    },
    /// Domain-specific error raised by a higher-level NLP module.
    Domain {
        /// Static module name where the domain error originated.
        module: &'static str,
        /// Domain error detail.
        detail: String,
    },
    /// Explicitly deferred capability referencing a ledger deferred entry identifier.
    Unimplemented {
        /// Identifier of the governing deferred ledger record.
        deferred_id: &'static str,
        /// Name of the unimplemented feature.
        feature: &'static str,
    },
}

impl NltkError {
    /// Construct an [`NltkError::Io`] variant with operational context.
    pub fn io(context: impl Into<String>, source: std::io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }

    /// Construct an [`NltkError::Lookup`] variant for a missing resource.
    pub fn lookup(
        resource: impl Into<String>,
        searched_paths: Vec<PathBuf>,
        detail: impl Into<String>,
    ) -> Self {
        Self::Lookup {
            resource: resource.into(),
            searched_paths,
            detail: detail.into(),
        }
    }

    /// Construct an [`NltkError::InvalidArgument`] variant for a rejected parameter.
    pub fn invalid_argument(parameter: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::InvalidArgument {
            parameter: parameter.into(),
            detail: detail.into(),
        }
    }

    /// Construct an [`NltkError::SecurityViolation`] variant.
    pub fn security_violation(kind: SecurityErrorKind, detail: impl Into<String>) -> Self {
        Self::SecurityViolation {
            kind,
            detail: detail.into(),
        }
    }

    /// Construct an [`NltkError::Regex`] variant.
    pub fn regex(pattern: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::Regex {
            pattern: pattern.into(),
            detail: detail.into(),
        }
    }

    /// Construct an [`NltkError::Serialization`] variant.
    pub fn serialization(format: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::Serialization {
            format: format.into(),
            detail: detail.into(),
        }
    }

    /// Construct an [`NltkError::Domain`] variant.
    pub fn domain(module: &'static str, detail: impl Into<String>) -> Self {
        Self::Domain {
            module,
            detail: detail.into(),
        }
    }

    /// Construct an [`NltkError::Unimplemented`] variant backed by a deferred ledger ID.
    pub fn unimplemented(deferred_id: &'static str, feature: &'static str) -> Self {
        Self::Unimplemented {
            deferred_id,
            feature,
        }
    }
}

impl fmt::Display for NltkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { context, source } => write!(f, "I/O error during {context}: {source}"),
            Self::Lookup {
                resource,
                searched_paths,
                detail,
            } => {
                write!(f, "resource `{resource}` not found: {detail}")?;
                if !searched_paths.is_empty() {
                    write!(f, " (searched {} path(s))", searched_paths.len())?;
                }
                Ok(())
            }
            Self::InvalidArgument { parameter, detail } => {
                write!(f, "invalid argument `{parameter}`: {detail}")
            }
            Self::SecurityViolation { kind, detail } => {
                write!(f, "security violation ({kind}): {detail}")
            }
            Self::Regex { pattern, detail } => {
                write!(f, "regular expression error for `{pattern}`: {detail}")
            }
            Self::Serialization { format, detail } => {
                write!(f, "serialization error ({format}): {detail}")
            }
            Self::Domain { module, detail } => {
                write!(f, "domain error in `{module}`: {detail}")
            }
            Self::Unimplemented {
                deferred_id,
                feature,
            } => write!(
                f,
                "feature `{feature}` is not implemented (tracked under {deferred_id})"
            ),
        }
    }
}

impl Error for NltkError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Lookup { .. }
            | Self::InvalidArgument { .. }
            | Self::SecurityViolation { .. }
            | Self::Regex { .. }
            | Self::Serialization { .. }
            | Self::Domain { .. }
            | Self::Unimplemented { .. } => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync_static<T: Send + Sync + 'static>() {}

    #[test]
    fn error_types_are_send_sync_static() {
        assert_send_sync_static::<NltkError>();
        assert_send_sync_static::<SecurityErrorKind>();
    }

    #[test]
    fn io_error_exposes_source_and_others_return_none() {
        let io_err = NltkError::io(
            "reading corpus file",
            std::io::Error::new(std::io::ErrorKind::NotFound, "missing"),
        );
        assert!(io_err.source().is_some());
        assert!(io_err.to_string().contains("reading corpus file"));

        let arg_err = NltkError::invalid_argument("n", "must be greater than zero");
        assert!(arg_err.source().is_none());
        assert!(arg_err.to_string().contains("invalid argument `n`"));

        let sec_err = NltkError::security_violation(
            SecurityErrorKind::PathTraversal,
            "parent traversal rejected",
        );
        assert!(sec_err.source().is_none());
        assert!(sec_err.to_string().contains("path traversal"));

        let lookup_err = NltkError::lookup(
            "corpora/brown",
            vec![PathBuf::from("/usr/share/nltk_data")],
            "not installed",
        );
        assert!(lookup_err.source().is_none());
        assert!(lookup_err.to_string().contains("searched 1 path(s)"));

        let regex_err = NltkError::regex("[unclosed", "unclosed character class");
        assert!(regex_err.source().is_none());

        let ser_err = NltkError::serialization("json", "unexpected EOF");
        assert!(ser_err.source().is_none());

        let dom_err = NltkError::domain("tokenize", "empty sentence model");
        assert!(dom_err.source().is_none());

        let unimpl_err = NltkError::unimplemented("O-1", "stanford parser wrapper");
        assert!(unimpl_err.source().is_none());
        assert!(unimpl_err.to_string().contains("O-1"));
    }

    #[test]
    fn display_messages_never_contain_dd_marker() {
        let samples = [
            NltkError::io("test", std::io::Error::other("io")),
            NltkError::lookup("res", vec![], "missing"),
            NltkError::invalid_argument("n", "zero"),
            NltkError::security_violation(SecurityErrorKind::SymlinkEscape, "escaped"),
            NltkError::security_violation(
                SecurityErrorKind::UnsafeDeserialization,
                "pickle format rejected",
            ),
            NltkError::security_violation(
                SecurityErrorKind::UnsafeXml,
                "doctype declaration rejected",
            ),
            NltkError::regex("(", "bad"),
            NltkError::serialization("json", "bad"),
            NltkError::domain("util", "bad"),
            NltkError::unimplemented("O-2", "misc"),
        ];
        for err in samples {
            assert!(!err.to_string().contains("DD:"));
        }
    }

    #[test]
    fn extended_security_error_kinds_format_cleanly() {
        let pickle_err = NltkError::security_violation(
            SecurityErrorKind::UnsafeDeserialization,
            "pickle deserialization is disabled",
        );
        assert_eq!(
            SecurityErrorKind::UnsafeDeserialization.as_str(),
            "unsafe deserialization"
        );
        assert!(pickle_err.to_string().contains("unsafe deserialization"));
        assert!(!pickle_err.to_string().contains("DD:"));

        let xml_err = NltkError::security_violation(
            SecurityErrorKind::UnsafeXml,
            "DTD declaration forbidden",
        );
        assert_eq!(SecurityErrorKind::UnsafeXml.as_str(), "unsafe xml");
        assert!(xml_err.to_string().contains("unsafe xml"));
        assert!(!xml_err.to_string().contains("DD:"));
    }
}
