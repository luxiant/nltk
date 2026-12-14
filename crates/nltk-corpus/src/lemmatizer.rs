//! Stateless, thread-safe WordNet lemmatizer (`nltk_resf::stem::WordNetLemmatizer`).
//!
//! Implemented inside `nltk-resf-corpus` and re-exported on the top-level `nltk_resf::stem`
//! facade to preserve Python NLTK import continuity while keeping the crate DAG strictly acyclic.
//!
//! # Examples
//!
//! ```rust,no_run
//! use nltk_resf_corpus::lemmatizer::WordNetLemmatizer;
//! use nltk_resf_corpus::reader::wordnet::WordNetPos;
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let lemmatizer = WordNetLemmatizer::from_env()?;
//! assert_eq!(lemmatizer.lemmatize("cats", WordNetPos::Noun)?, "cat");
//! assert_eq!(lemmatizer.lemmatize("better", WordNetPos::Adjective)?, "good");
//! # Ok(())
//! # }
//! ```

use nltk_resf_infra::Result;
use nltk_resf_infra::data::DataFinder;

use crate::loaders::wordnet_with_finder;
use crate::reader::wordnet::{WordNetCorpusReader, WordNetPos};

// DD:F-1 — Preserve nltk.stem.WordNetLemmatizer surface continuity without corpus <-> stem cycles.
// DD:DQ-87 — Provide stateless 3-tier constructors (new, load, from_env) and shortest-lemma selection.
/// Lemmatizer backed by a [`WordNetCorpusReader`] with no global mutable state.
#[derive(Debug, Clone)]
pub struct WordNetLemmatizer {
    wordnet: WordNetCorpusReader,
}

impl WordNetLemmatizer {
    /// Construct a [`WordNetLemmatizer`] from an explicitly provided [`WordNetCorpusReader`].
    pub fn new(wordnet: WordNetCorpusReader) -> Self {
        Self { wordnet }
    }

    /// Load a [`WordNetLemmatizer`] using an explicit [`DataFinder`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn load(finder: &DataFinder) -> Result<Self> {
        let wordnet = wordnet_with_finder(finder)?;
        Ok(Self { wordnet })
    }

    /// Load a [`WordNetLemmatizer`] using [`DataFinder::from_env`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn from_env() -> Result<Self> {
        Self::load(&DataFinder::from_env())
    }

    /// Borrow the underlying [`WordNetCorpusReader`].
    pub fn wordnet(&self) -> &WordNetCorpusReader {
        &self.wordnet
    }

    /// Delegate to [`WordNetCorpusReader::morphy`], returning the first WordNet base form or `None`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn morphy(
        &self,
        form: &str,
        pos: Option<WordNetPos>,
        check_exceptions: bool,
    ) -> Result<Option<String>> {
        self.wordnet.morphy(form, pos, check_exceptions)
    }

    /// Lemmatize `word` for `pos` by picking the shortest candidate lemma from WordNet `_morphy`,
    /// or returning `word` unchanged when no lemma is found.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn lemmatize(&self, word: &str, pos: WordNetPos) -> Result<String> {
        let candidates = self.wordnet.morphy_candidates(word, pos, true)?;
        let shortest = candidates.into_iter().min_by_key(|s| s.chars().count());
        Ok(shortest.unwrap_or_else(|| word.to_owned()))
    }

    /// Lemmatize `word` using the default part of speech ([`WordNetPos::Noun`]).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn lemmatize_default(&self, word: &str) -> Result<String> {
        self.lemmatize(word, WordNetPos::Noun)
    }
}
