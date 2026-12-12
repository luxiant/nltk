//! Layer-3 corpus readers, pure-Rust character encodings, lazy views, and stateless corpus loaders.
//!
//! Depends unidirectionally on `nltk-text`, `nltk-core`, and `nltk-infra` with zero additional
//! external crates and `#![deny(unsafe_code)]`.

// DD:F-3 — Deny unsafe code across the layer-3 corpus crate.
// DD:DQ-70 — Enforce #![deny(unsafe_code)] at the root of crates/nltk-corpus.
#![deny(unsafe_code)]

mod jis0208;

pub mod encoding;
pub mod lemmatizer;
pub mod limits;
pub mod loaders;
pub mod reader;

#[cfg(test)]
mod tests;

pub use crate::encoding::{CorpusEncoding, EncodingSpec};
pub use crate::lemmatizer::WordNetLemmatizer;
pub use crate::limits::{
    CorpusLimits, DEFAULT_CORPUS_MAX_FILE_BYTES, DEFAULT_CORPUS_MAX_FILES,
    DEFAULT_CORPUS_MAX_LINE_BYTES, DEFAULT_CORPUS_MAX_XML_BYTES, DEFAULT_CORPUS_MAX_XML_DEPTH,
    DEFAULT_MAX_MORPHY_WORD_LEN, DEFAULT_MAX_WORDNET_CLOSURE_DEPTH, DEFAULT_MAX_WORDNET_PATHS,
    WordNetLimits,
};
pub use crate::loaders::{
    brown, brown_with_finder, cmudict, cmudict_with_finder, conll2000, conll2000_with_finder,
    conll2002, conll2002_with_finder, dependency_treebank, dependency_treebank_with_finder,
    framenet, framenet_with_finder, gutenberg, gutenberg_with_finder, knbc, knbc_with_finder,
    movie_reviews, movie_reviews_with_finder, names, names_with_finder, nombank,
    nombank_with_finder, opinion_lexicon, opinion_lexicon_with_finder, propbank,
    propbank_with_finder, qc, qc_with_finder, reuters, reuters_with_finder, semcor,
    semcor_with_finder, sentence_polarity, sentence_polarity_with_finder, sentiwordnet,
    sentiwordnet_with_finder, shakespeare, shakespeare_with_finder, stopwords,
    stopwords_with_finder, subjectivity, subjectivity_with_finder, swadesh, swadesh_with_finder,
    treebank, treebank_chunk, treebank_chunk_with_finder, treebank_raw, treebank_raw_with_finder,
    treebank_with_finder, twitter_samples, twitter_samples_with_finder, verbnet,
    verbnet_with_finder, verbnet3, verbnet3_with_finder, wordnet, wordnet_ic,
    wordnet_ic_with_finder, wordnet_with_finder, wordnet31, wordnet31_with_finder, words,
    words_with_finder,
};
