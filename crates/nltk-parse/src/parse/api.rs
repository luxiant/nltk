//! Core syntactic parsing traits (`ParserI` and `ProbabilisticParserI`).

use nltk_core::grammar::{CFG, PCFG};
use nltk_core::tree::{ProbabilisticTree, Tree};
use nltk_infra::Result;

// DD:F-1 — Preserve Python NLTK ParserI contract as a thread-safe Rust trait.
// DD:DQ-125 — Define ParserI returning Result<Vec<Tree<String, String>>> with parse_one/parse_all/parse_sents.
/// Thread-safe interface for syntactic parsers producing phrase-structure [`Tree`]s.
pub trait ParserI: Send + Sync {
    /// Borrow the underlying [`CFG`], if this parser is backed by a plain context-free grammar.
    fn grammar(&self) -> Option<&CFG> {
        None
    }

    /// Return all complete parse trees licensed by the grammar for `tokens`.
    fn parse(&self, tokens: &[&str]) -> Result<Vec<Tree<String, String>>>;

    /// Return the first complete parse tree for `tokens`, or `Ok(None)` if no parse exists.
    fn parse_one(&self, tokens: &[&str]) -> Result<Option<Tree<String, String>>> {
        Ok(self.parse(tokens)?.into_iter().next())
    }

    /// Return all complete parse trees for `tokens` (alias for [`Self::parse`]).
    fn parse_all(&self, tokens: &[&str]) -> Result<Vec<Tree<String, String>>> {
        self.parse(tokens)
    }

    /// Parse each sentence in `sents` and return one list of parse trees per sentence.
    fn parse_sents(&self, sents: &[&[&str]]) -> Result<Vec<Vec<Tree<String, String>>>> {
        let mut out = Vec::with_capacity(sents.len());
        for sent in sents {
            out.push(self.parse(sent)?);
        }
        Ok(out)
    }
}

// DD:F-1 — Preserve Python NLTK probabilistic parser surface with an explicit Send + Sync trait.
// DD:DQ-127 — Define ProbabilisticParserI returning ProbabilisticTree<String, String> over PCFG.
/// Thread-safe interface for probabilistic syntactic parsers backed by a [`PCFG`].
pub trait ProbabilisticParserI: Send + Sync {
    /// Borrow the underlying [`PCFG`].
    fn grammar(&self) -> &PCFG;

    /// Return complete [`ProbabilisticTree`]s for `tokens`, sorted deterministically by
    /// descending probability and ascending tree order.
    fn parse(&self, tokens: &[&str]) -> Result<Vec<ProbabilisticTree<String, String>>>;

    /// Return the highest-probability parse tree for `tokens`, or `Ok(None)` if none exists.
    fn parse_one(&self, tokens: &[&str]) -> Result<Option<ProbabilisticTree<String, String>>> {
        Ok(self.parse(tokens)?.into_iter().next())
    }

    /// Return all complete parse trees for `tokens` (alias for [`Self::parse`]).
    fn parse_all(&self, tokens: &[&str]) -> Result<Vec<ProbabilisticTree<String, String>>> {
        self.parse(tokens)
    }

    /// Parse each sentence in `sents` and return one list of probabilistic parse trees per sentence.
    fn parse_sents(
        &self,
        sents: &[&[&str]],
    ) -> Result<Vec<Vec<ProbabilisticTree<String, String>>>> {
        let mut out = Vec::with_capacity(sents.len());
        for sent in sents {
            out.push(self.parse(sent)?);
        }
        Ok(out)
    }
}
