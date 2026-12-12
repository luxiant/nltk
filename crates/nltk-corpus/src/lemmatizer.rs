//! Stateless, thread-safe WordNet lemmatizer (`nltk::stem::WordNetLemmatizer`).
//!
//! Implemented inside layer-3 `nltk-corpus` and re-exported on the top-level `nltk::stem` facade
//! to preserve Python NLTK import continuity while keeping the crate DAG strictly acyclic.

use nltk_infra::Result;
use nltk_infra::data::DataFinder;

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
    pub fn load(finder: &DataFinder) -> Result<Self> {
        let wordnet = wordnet_with_finder(finder)?;
        Ok(Self { wordnet })
    }

    /// Load a [`WordNetLemmatizer`] using [`DataFinder::from_env`].
    pub fn from_env() -> Result<Self> {
        Self::load(&DataFinder::from_env())
    }

    /// Borrow the underlying [`WordNetCorpusReader`].
    pub fn wordnet(&self) -> &WordNetCorpusReader {
        &self.wordnet
    }

    /// Delegate to [`WordNetCorpusReader::morphy`], returning the first WordNet base form or `None`.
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
    pub fn lemmatize(&self, word: &str, pos: WordNetPos) -> Result<String> {
        let candidates = self.wordnet.morphy_candidates(word, pos, true)?;
        let shortest = candidates.into_iter().min_by_key(|s| s.chars().count());
        Ok(shortest.unwrap_or_else(|| word.to_owned()))
    }

    /// Lemmatize `word` using the default part of speech ([`WordNetPos::Noun`]).
    pub fn lemmatize_default(&self, word: &str) -> Result<String> {
        self.lemmatize(word, WordNetPos::Noun)
    }
}
