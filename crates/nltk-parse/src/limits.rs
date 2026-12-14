//! Resource limits for chunking and syntactic parsing preventing unbounded search and DoS.
//!
//! Centralizes token, chart-edge, parse-tree-node, search-step, unification, CCG category,
//! and TGrep bounds in [`ParseLimits`].
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_parse::limits::ParseLimits;
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let limits = ParseLimits::default().with_max_tokens(200).with_max_parses(50);
//! limits.validate()?;
//! assert_eq!(limits.max_tokens, 200);
//! # Ok(())
//! # }
//! ```

use nltk_resf_infra::{NltkError, Result};

// DD:DQ-122 — Define explicit default resource bounds for parsing and chunking.
/// Default maximum number of input tokens accepted by a parser or chunker (`1_000`).
pub const DEFAULT_MAX_TOKENS: usize = 1_000;

/// Default maximum number of edges stored in a single chart (`100_000`).
pub const DEFAULT_MAX_EDGES: usize = 100_000;

/// Default maximum number of complete parse trees materialized by a parser (`10_000`).
pub const DEFAULT_MAX_PARSES: usize = 10_000;

/// Default maximum search or tree depth allowed during parsing (`256`).
pub const DEFAULT_MAX_PARSE_DEPTH: usize = 256;

/// Default maximum number of elementary search steps allowed per parse call (`1_000_000`).
pub const DEFAULT_MAX_STEPS: usize = 1_000_000;

/// Default maximum number of cascade loop iterations in `RegexpParser` (`64`).
pub const DEFAULT_MAX_CHUNK_LOOPS: usize = 64;

/// Default maximum beam width accepted by probabilistic beam-search chart parsers (`100_000`).
pub const DEFAULT_MAX_BEAM_SIZE: usize = 100_000;

/// Default maximum number of parse-tree nodes materialized during chart extraction (`1_000_000`,
/// aligned with upstream `MAX_PARSE_TREES` for CVE-2026-12886).
pub const DEFAULT_MAX_PARSE_TREE_NODES: usize = 1_000_000;

// DD:DQ-130 — Define default resource bounds for parse-2 unification, CCG categories, and tgrep.
/// Default maximum unification step budget per feature-chart unification call (`100_000`).
pub const DEFAULT_MAX_UNIFY_STEPS: usize = 100_000;

/// Default maximum nesting depth accepted for CCG categories (`256`).
pub const DEFAULT_MAX_CCG_CAT_DEPTH: usize = 256;

/// Default maximum byte length accepted for a TGrep pattern string (`100_000`).
pub const DEFAULT_MAX_TGREP_PATTERN_LEN: usize = 100_000;

/// Default maximum bracket/parenthesis nesting depth accepted in a TGrep pattern (`50`).
pub const DEFAULT_MAX_TGREP_DEPTH: usize = 50;

// DD:DQ-16 — Provide Default and builder methods on ParseLimits.
// DD:DQ-122 — Bound token count, chart edges, parse count, search depth, steps, loops, and beam size.
/// Configurable resource limits enforced across `nltk_resf_parse::chunk` and `nltk_resf_parse::parse`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseLimits {
    /// Maximum input token count per sentence.
    pub max_tokens: usize,
    /// Maximum number of edges permitted in a parse chart.
    pub max_edges: usize,
    /// Maximum number of complete parse trees returned per sentence.
    pub max_parses: usize,
    /// Maximum derivation / frontier / tree nesting depth.
    pub max_parse_depth: usize,
    /// Maximum elementary search or DP steps per parse call.
    pub max_steps: usize,
    /// Maximum `loop` repetitions permitted in [`crate::chunk::RegexpParser`].
    pub max_chunk_loops: usize,
    /// Maximum `beam_size` permitted in probabilistic chart parsers.
    pub max_beam_size: usize,
    /// Maximum number of parse-tree nodes constructed during chart tree extraction.
    pub max_parse_tree_nodes: usize,
    /// Maximum unification step budget per feature-chart unification call.
    pub max_unify_steps: usize,
    /// Maximum category nesting depth accepted by CCG lexicon parsing and combinators.
    pub max_ccg_cat_depth: usize,
    /// Maximum byte length accepted for a TGrep search pattern.
    pub max_tgrep_pattern_len: usize,
    /// Maximum `(`/`[` nesting depth accepted for a TGrep search pattern.
    pub max_tgrep_depth: usize,
}

impl Default for ParseLimits {
    fn default() -> Self {
        Self {
            max_tokens: DEFAULT_MAX_TOKENS,
            max_edges: DEFAULT_MAX_EDGES,
            max_parses: DEFAULT_MAX_PARSES,
            max_parse_depth: DEFAULT_MAX_PARSE_DEPTH,
            max_steps: DEFAULT_MAX_STEPS,
            max_chunk_loops: DEFAULT_MAX_CHUNK_LOOPS,
            max_beam_size: DEFAULT_MAX_BEAM_SIZE,
            max_parse_tree_nodes: DEFAULT_MAX_PARSE_TREE_NODES,
            max_unify_steps: DEFAULT_MAX_UNIFY_STEPS,
            max_ccg_cat_depth: DEFAULT_MAX_CCG_CAT_DEPTH,
            max_tgrep_pattern_len: DEFAULT_MAX_TGREP_PATTERN_LEN,
            max_tgrep_depth: DEFAULT_MAX_TGREP_DEPTH,
        }
    }
}

impl ParseLimits {
    /// Set the maximum number of input tokens per sentence.
    pub fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.max_tokens = max_tokens;
        self
    }

    /// Set the maximum number of chart edges.
    pub fn with_max_edges(mut self, max_edges: usize) -> Self {
        self.max_edges = max_edges;
        self
    }

    /// Set the maximum number of complete parse trees returned.
    pub fn with_max_parses(mut self, max_parses: usize) -> Self {
        self.max_parses = max_parses;
        self
    }

    /// Set the maximum parse search or tree depth.
    pub fn with_max_parse_depth(mut self, max_parse_depth: usize) -> Self {
        self.max_parse_depth = max_parse_depth;
        self
    }

    /// Set the maximum elementary parser steps per call.
    pub fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    /// Set the maximum number of `RegexpParser` loop iterations.
    pub fn with_max_chunk_loops(mut self, max_chunk_loops: usize) -> Self {
        self.max_chunk_loops = max_chunk_loops;
        self
    }

    /// Set the maximum beam size for probabilistic chart parsers.
    pub fn with_max_beam_size(mut self, max_beam_size: usize) -> Self {
        self.max_beam_size = max_beam_size;
        self
    }

    /// Set the maximum number of tree nodes built during chart tree extraction.
    pub fn with_max_parse_tree_nodes(mut self, max_parse_tree_nodes: usize) -> Self {
        self.max_parse_tree_nodes = max_parse_tree_nodes;
        self
    }

    /// Set the maximum unification step budget per feature-chart unification call.
    pub fn with_max_unify_steps(mut self, max_unify_steps: usize) -> Self {
        self.max_unify_steps = max_unify_steps;
        self
    }

    /// Set the maximum nesting depth accepted for CCG categories.
    pub fn with_max_ccg_cat_depth(mut self, max_ccg_cat_depth: usize) -> Self {
        self.max_ccg_cat_depth = max_ccg_cat_depth;
        self
    }

    /// Set the maximum byte length accepted for a TGrep pattern string.
    pub fn with_max_tgrep_pattern_len(mut self, max_tgrep_pattern_len: usize) -> Self {
        self.max_tgrep_pattern_len = max_tgrep_pattern_len;
        self
    }

    /// Set the maximum nesting depth accepted for a TGrep pattern string.
    pub fn with_max_tgrep_depth(mut self, max_tgrep_depth: usize) -> Self {
        self.max_tgrep_depth = max_tgrep_depth;
        self
    }

    /// Validate that every configured limit is strictly positive (`>= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn validate(&self) -> Result<()> {
        let checks = [
            ("max_tokens", self.max_tokens),
            ("max_edges", self.max_edges),
            ("max_parses", self.max_parses),
            ("max_parse_depth", self.max_parse_depth),
            ("max_steps", self.max_steps),
            ("max_chunk_loops", self.max_chunk_loops),
            ("max_beam_size", self.max_beam_size),
            ("max_parse_tree_nodes", self.max_parse_tree_nodes),
            ("max_unify_steps", self.max_unify_steps),
            ("max_ccg_cat_depth", self.max_ccg_cat_depth),
            ("max_tgrep_pattern_len", self.max_tgrep_pattern_len),
            ("max_tgrep_depth", self.max_tgrep_depth),
        ];
        for (name, value) in checks {
            if value == 0 {
                return Err(NltkError::invalid_argument(
                    name,
                    format!("ParseLimits::{name} must be at least 1"),
                ));
            }
        }
        Ok(())
    }

    /// Verify that `token_count` does not exceed `self.max_tokens`.
    pub(crate) fn check_token_count(&self, token_count: usize) -> Result<()> {
        self.validate()?;
        if token_count > self.max_tokens {
            return Err(NltkError::invalid_argument(
                "tokens",
                format!(
                    "input token count ({token_count}) exceeds max_tokens ({})",
                    self.max_tokens
                ),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_limits_defaults_and_builders() {
        let limits = ParseLimits::default();
        assert_eq!(limits.max_tokens, DEFAULT_MAX_TOKENS);
        assert_eq!(limits.max_edges, DEFAULT_MAX_EDGES);
        assert_eq!(limits.max_parses, DEFAULT_MAX_PARSES);
        assert_eq!(limits.max_parse_depth, DEFAULT_MAX_PARSE_DEPTH);
        assert_eq!(limits.max_steps, DEFAULT_MAX_STEPS);
        assert_eq!(limits.max_chunk_loops, DEFAULT_MAX_CHUNK_LOOPS);
        assert_eq!(limits.max_beam_size, DEFAULT_MAX_BEAM_SIZE);
        assert_eq!(limits.max_parse_tree_nodes, DEFAULT_MAX_PARSE_TREE_NODES);
        assert_eq!(limits.max_unify_steps, DEFAULT_MAX_UNIFY_STEPS);
        assert_eq!(limits.max_ccg_cat_depth, DEFAULT_MAX_CCG_CAT_DEPTH);
        assert_eq!(limits.max_tgrep_pattern_len, DEFAULT_MAX_TGREP_PATTERN_LEN);
        assert_eq!(limits.max_tgrep_depth, DEFAULT_MAX_TGREP_DEPTH);
        assert!(limits.validate().is_ok());

        let custom = limits
            .with_max_tokens(50)
            .with_max_edges(500)
            .with_max_parses(20)
            .with_max_parse_depth(32)
            .with_max_steps(1_000)
            .with_max_chunk_loops(8)
            .with_max_beam_size(16)
            .with_max_parse_tree_nodes(2_000)
            .with_max_unify_steps(5_000)
            .with_max_ccg_cat_depth(32)
            .with_max_tgrep_pattern_len(4_096)
            .with_max_tgrep_depth(16);
        assert!(custom.validate().is_ok());
        assert_eq!(custom.max_unify_steps, 5_000);
        assert_eq!(custom.max_ccg_cat_depth, 32);
        assert_eq!(custom.max_tgrep_pattern_len, 4_096);
        assert_eq!(custom.max_tgrep_depth, 16);
        assert!(custom.check_token_count(50).is_ok());
        assert!(matches!(
            custom.check_token_count(51),
            Err(NltkError::InvalidArgument { parameter, .. }) if parameter == "tokens"
        ));

        assert!(matches!(
            ParseLimits::default().with_max_edges(0).validate(),
            Err(NltkError::InvalidArgument { parameter, .. }) if parameter == "max_edges"
        ));
        assert!(matches!(
            ParseLimits::default().with_max_unify_steps(0).validate(),
            Err(NltkError::InvalidArgument { parameter, .. }) if parameter == "max_unify_steps"
        ));
        assert!(matches!(
            ParseLimits::default().with_max_tgrep_depth(0).validate(),
            Err(NltkError::InvalidArgument { parameter, .. }) if parameter == "max_tgrep_depth"
        ));
    }
}
