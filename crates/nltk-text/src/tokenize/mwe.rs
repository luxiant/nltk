//! Multi-word expression (MWE) tokenizer backed by a deterministic `BTreeMap` trie.

use std::collections::BTreeMap;

use nltk_resf_infra::error::{NltkError, Result};

use super::TokenizeLimits;

#[derive(Debug, Clone, Default)]
struct MweNode {
    children: BTreeMap<String, MweNode>,
    is_leaf: bool,
}

// DD:F-3 — Use BTreeMap-backed trie for deterministic, Send + Sync MWE matching.
// DD:DQ-54 — Provide MWETokenizer merging pre-tokenized multi-word expressions via longest match.
/// Tokenizer that merges known multi-word expressions in a pre-tokenized token sequence.
#[derive(Debug, Clone)]
pub struct MWETokenizer {
    root: MweNode,
    separator: String,
    limits: TokenizeLimits,
}

impl Default for MWETokenizer {
    fn default() -> Self {
        Self {
            root: MweNode::default(),
            separator: "_".to_owned(),
            limits: TokenizeLimits::default(),
        }
    }
}

impl MWETokenizer {
    /// Create an empty [`MWETokenizer`] with default separator `"_"`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an [`MWETokenizer`] populated with `mwes` and separator `"_"`.
    pub fn from_mwes<I, M, S>(mwes: I) -> Self
    where
        I: IntoIterator<Item = M>,
        M: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut tokenizer = Self::new();
        for mwe in mwes {
            tokenizer.add_mwe(mwe);
        }
        tokenizer
    }

    /// Configure the separator string inserted between merged tokens.
    pub fn with_separator(mut self, separator: impl Into<String>) -> Self {
        self.separator = separator.into();
        self
    }

    /// Override the active [`TokenizeLimits`].
    pub fn with_limits(mut self, limits: TokenizeLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Borrow the active separator string.
    pub fn separator(&self) -> &str {
        &self.separator
    }

    /// Borrow the active [`TokenizeLimits`].
    pub fn limits(&self) -> &TokenizeLimits {
        &self.limits
    }

    /// Insert a multi-word expression into the trie.
    ///
    /// Empty expressions are ignored so they never produce empty-match loops.
    pub fn add_mwe<M, S>(&mut self, mwe: M)
    where
        M: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let parts: Vec<String> = mwe.into_iter().map(|s| s.as_ref().to_owned()).collect();
        if parts.is_empty() {
            return;
        }

        let mut node = &mut self.root;
        for part in parts {
            node = node.children.entry(part).or_default();
        }
        node.is_leaf = true;
    }

    /// Merge registered multi-word expressions in `tokens` using greedy longest-match semantics.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn tokenize(&self, tokens: &[&str]) -> Result<Vec<String>> {
        let total_bytes: usize = tokens.iter().map(|t| t.len()).sum();
        if total_bytes > self.limits.max_input_bytes {
            return Err(NltkError::invalid_argument(
                "tokens",
                format!(
                    "total token byte length {total_bytes} exceeds max_input_bytes ({})",
                    self.limits.max_input_bytes
                ),
            ));
        }

        let mut result = Vec::with_capacity(tokens.len());
        let mut i = 0usize;
        let n = tokens.len();

        while i < n {
            if let Some(first_child) = self.root.children.get(tokens[i]) {
                let mut node = first_child;
                let mut j = i + 1;
                let mut last_match = if node.is_leaf { Some(j) } else { None };

                while j < n {
                    if let Some(next_node) = node.children.get(tokens[j]) {
                        node = next_node;
                        j += 1;
                        if node.is_leaf {
                            last_match = Some(j);
                        }
                    } else {
                        break;
                    }
                }

                if let Some(end) = last_match {
                    result.push(tokens[i..end].join(&self.separator));
                    i = end;
                } else {
                    result.push(tokens[i].to_owned());
                    i += 1;
                }
            } else {
                result.push(tokens[i].to_owned());
                i += 1;
            }
        }

        Ok(result)
    }
}
