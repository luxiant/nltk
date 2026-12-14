//! Bounded regular expression wrapper preventing compile-time and input-size DoS.
//!
//! Wraps a linear-time finite-automaton engine behind [`BoundedRegex`] and [`RedosLimits`],
//! enforcing explicit pattern length, compiled automaton size, DFA cache size, and input byte
//! caps without exposing external crate types.
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_infra::redos::{BoundedRegex, RedosLimits};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let re = BoundedRegex::new(r"\w+", RedosLimits::default())?;
//! assert!(re.is_match("token")?);
//! assert_eq!(re.find_all("a b")?, vec![(0, 1), (2, 3)]);
//! # Ok(())
//! # }
//! ```

use regex::RegexBuilder;

use crate::error::{NltkError, Result, SecurityErrorKind};

// DD:DQ-13 — Align default pattern length bound with upstream nltk.redos.MAX_PATTERN_LENGTH.
/// Default maximum regular expression source length in bytes (`100_000`).
pub const DEFAULT_MAX_PATTERN_LEN: usize = 100_000;

// DD:DQ-13 — Enforce an explicit input byte cap for bounded regular expression execution.
/// Default maximum input slice length accepted by [`BoundedRegex`] in bytes (`1 MiB`).
pub const DEFAULT_MAX_INPUT_LEN: usize = 1_048_576;

// DD:DQ-13 — Cap compiled regex automaton size to bound memory consumption.
/// Default compiled regular expression size limit in bytes (`10 MiB`).
pub const DEFAULT_COMPILED_SIZE_LIMIT: usize = 10 * 1024 * 1024;

// DD:DQ-13 — Cap lazy DFA cache size during regular expression matching.
/// Default DFA cache size limit in bytes (`2 MiB`).
pub const DEFAULT_DFA_SIZE_LIMIT: usize = 2 * 1024 * 1024;

// DD:DQ-13 — Provide explicit resource bounds for BoundedRegex compilation and matching.
/// Resource limits enforced by [`BoundedRegex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RedosLimits {
    /// Maximum allowed byte length of the pattern source string.
    pub max_pattern_len: usize,
    /// Maximum allowed byte length of input text passed to matching methods.
    pub max_input_len: usize,
    /// Maximum memory size in bytes for the compiled regular expression.
    pub compiled_size_limit: usize,
    /// Maximum memory size in bytes for the engine's DFA cache.
    pub dfa_size_limit: usize,
}

impl Default for RedosLimits {
    fn default() -> Self {
        Self {
            max_pattern_len: DEFAULT_MAX_PATTERN_LEN,
            max_input_len: DEFAULT_MAX_INPUT_LEN,
            compiled_size_limit: DEFAULT_COMPILED_SIZE_LIMIT,
            dfa_size_limit: DEFAULT_DFA_SIZE_LIMIT,
        }
    }
}

// DD:F-2 — Isolate the external regex::Regex type behind BoundedRegex.
// DD:F-3 — Combine linear-time finite automata with explicit compile and input bounds.
// DD:DQ-13 — Translate complexity, input-size, and syntax failures into NltkError variants.
/// Linear-time regular expression guarded by [`RedosLimits`].
///
/// The underlying regular expression engine type is kept private so external crate types
/// never leak into the public NLTK API surface.
#[derive(Debug, Clone)]
pub struct BoundedRegex {
    regex: regex::Regex,
    limits: RedosLimits,
    pattern: String,
}

impl BoundedRegex {
    /// Compile `pattern` under `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`] with
    /// [`SecurityErrorKind::RegexComplexityExceeded`] when `pattern` exceeds
    /// `limits.max_pattern_len` or `limits.compiled_size_limit`, or
    /// [`NltkError::Regex`] when `pattern` has invalid syntax.
    pub fn new(pattern: &str, limits: RedosLimits) -> Result<Self> {
        if pattern.len() > limits.max_pattern_len {
            return Err(NltkError::security_violation(
                SecurityErrorKind::RegexComplexityExceeded,
                format!(
                    "pattern length {} exceeds max_pattern_len ({})",
                    pattern.len(),
                    limits.max_pattern_len
                ),
            ));
        }

        let compiled = RegexBuilder::new(pattern)
            .size_limit(limits.compiled_size_limit)
            .dfa_size_limit(limits.dfa_size_limit)
            .build()
            .map_err(|err| match err {
                regex::Error::CompiledTooBig(limit) => NltkError::security_violation(
                    SecurityErrorKind::RegexComplexityExceeded,
                    format!("compiled regular expression exceeded size limit ({limit} bytes)"),
                ),
                other => NltkError::regex(pattern, other.to_string()),
            })?;

        Ok(Self {
            regex: compiled,
            limits,
            pattern: pattern.to_string(),
        })
    }

    /// Return the original pattern source string.
    pub fn pattern(&self) -> &str {
        &self.pattern
    }

    /// Return the active [`RedosLimits`] configured for this instance.
    pub fn limits(&self) -> &RedosLimits {
        &self.limits
    }

    fn check_input_len(&self, text: &str) -> Result<()> {
        if text.len() > self.limits.max_input_len {
            return Err(NltkError::security_violation(
                SecurityErrorKind::RegexInputTooLarge,
                format!(
                    "input length {} exceeds max_input_len ({})",
                    text.len(),
                    self.limits.max_input_len
                ),
            ));
        }
        Ok(())
    }

    /// Return `true` if `text` matches anywhere, after enforcing `max_input_len`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`] with
    /// [`SecurityErrorKind::RegexInputTooLarge`] if `text.len()` exceeds
    /// `self.limits().max_input_len`.
    pub fn is_match(&self, text: &str) -> Result<bool> {
        self.check_input_len(text)?;
        Ok(self.regex.is_match(text))
    }

    /// Return the byte range `(start, end)` of the first leftmost match in `text`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`] with
    /// [`SecurityErrorKind::RegexInputTooLarge`] if `text.len()` exceeds
    /// `self.limits().max_input_len`.
    pub fn find(&self, text: &str) -> Result<Option<(usize, usize)>> {
        self.check_input_len(text)?;
        Ok(self.regex.find(text).map(|m| (m.start(), m.end())))
    }

    /// Return byte ranges `(start, end)` of all non-overlapping matches in `text`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`] with
    /// [`SecurityErrorKind::RegexInputTooLarge`] if `text.len()` exceeds
    /// `self.limits().max_input_len`.
    pub fn find_all(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        self.check_input_len(text)?;
        Ok(self
            .regex
            .find_iter(text)
            .map(|m| (m.start(), m.end()))
            .collect())
    }

    /// Split `text` by all non-overlapping matches of this regular expression.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`] with
    /// [`SecurityErrorKind::RegexInputTooLarge`] if `text.len()` exceeds
    /// `self.limits().max_input_len`.
    pub fn split<'a>(&self, text: &'a str) -> Result<Vec<&'a str>> {
        self.check_input_len(text)?;
        Ok(self.regex.split(text).collect())
    }

    // DD:DQ-13 — Expose bounded capture-group extraction without leaking regex::Captures.
    /// Return the matched slice for capture `group` (1-indexed) of the first match in `text`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::SecurityViolation`] with
    /// [`SecurityErrorKind::RegexInputTooLarge`] if `text.len()` exceeds
    /// `self.limits().max_input_len`.
    pub fn capture_group<'a>(&self, text: &'a str, group: usize) -> Result<Option<&'a str>> {
        self.check_input_len(text)?;
        Ok(self
            .regex
            .captures(text)
            .and_then(|caps| caps.get(group))
            .map(|m| m.as_str()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn bounded_regex_is_send_and_sync() {
        assert_send_sync::<BoundedRegex>();
        assert_send_sync::<RedosLimits>();
    }

    #[test]
    fn bounded_regex_matches_finds_and_splits() {
        let rx = BoundedRegex::new(r"\w+", RedosLimits::default()).unwrap();
        assert_eq!(rx.pattern(), r"\w+");
        assert_eq!(rx.limits(), &RedosLimits::default());
        assert!(rx.is_match("hello, world!").unwrap());
        assert_eq!(rx.find("hello, world!").unwrap(), Some((0, 5)));
        assert_eq!(rx.find_all("hello, world!").unwrap(), vec![(0, 5), (7, 12)]);

        let sep = BoundedRegex::new(r"[,\s]+", RedosLimits::default()).unwrap();
        assert_eq!(sep.split("a, b  c").unwrap(), vec!["a", "b", "c"]);
    }

    #[test]
    fn bounded_regex_enforces_pattern_compile_and_input_limits() {
        let tight_pattern = RedosLimits {
            max_pattern_len: 4,
            ..RedosLimits::default()
        };
        assert!(matches!(
            BoundedRegex::new("abcde", tight_pattern),
            Err(NltkError::SecurityViolation {
                kind: SecurityErrorKind::RegexComplexityExceeded,
                ..
            })
        ));

        let tight_compile = RedosLimits {
            compiled_size_limit: 128,
            ..RedosLimits::default()
        };
        assert!(matches!(
            BoundedRegex::new(r"[a-z]{500}", tight_compile),
            Err(NltkError::SecurityViolation {
                kind: SecurityErrorKind::RegexComplexityExceeded,
                ..
            })
        ));

        assert!(matches!(
            BoundedRegex::new("[unclosed", RedosLimits::default()),
            Err(NltkError::Regex { .. })
        ));

        let tight_input = RedosLimits {
            max_input_len: 5,
            ..RedosLimits::default()
        };
        let rx = BoundedRegex::new("a+", tight_input).unwrap();
        assert!(rx.is_match("aaaaa").unwrap());
        assert!(matches!(
            rx.is_match("aaaaaa"),
            Err(NltkError::SecurityViolation {
                kind: SecurityErrorKind::RegexInputTooLarge,
                ..
            })
        ));
        assert!(matches!(
            rx.find("aaaaaa"),
            Err(NltkError::SecurityViolation {
                kind: SecurityErrorKind::RegexInputTooLarge,
                ..
            })
        ));
        assert!(matches!(
            rx.find_all("aaaaaa"),
            Err(NltkError::SecurityViolation {
                kind: SecurityErrorKind::RegexInputTooLarge,
                ..
            })
        ));
        assert!(matches!(
            rx.split("aaaaaa"),
            Err(NltkError::SecurityViolation {
                kind: SecurityErrorKind::RegexInputTooLarge,
                ..
            })
        ));
    }

    #[test]
    fn linear_time_engine_handles_classic_redos_pattern_promptly() {
        let rx = BoundedRegex::new(r"^(a+)+$", RedosLimits::default()).unwrap();
        let adversarial = format!("{}!", "a".repeat(1_000));
        assert!(!rx.is_match(&adversarial).unwrap());
    }
}
