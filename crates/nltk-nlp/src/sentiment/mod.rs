//! Stateless sentiment analysis: rule-based VADER ([`vader`]), feature and negation
//! utilities ([`util`]), and classifier-backed [`SentimentAnalyzer`].
//!
//! Mirrors Python `nltk.sentiment` without global lexicon state, pickle persistence, or stdout
//! side effects.
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_nlp::sentiment::mark_negation;
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let marked = mark_negation(&["I", "do", "not", "like", "rain", "."], false)?;
//! assert_eq!(marked[3], "like_NEG");
//! assert_eq!(marked[5], ".");
//! # Ok(())
//! # }
//! ```

pub mod sentiment_analyzer;
pub mod util;
pub mod vader;

pub use self::sentiment_analyzer::{SentimentAnalyzer, SentimentFeatureExtractor};
pub use self::util::{
    CLAUSE_PUNCT_PATTERN, DEFAULT_SPLIT_SEED, HAPPY, NEGATION_PATTERN, SAD, extract_bigram_feats,
    extract_unigram_feats, mark_negation, split_train_test, split_train_test_with_seed,
};
pub use self::vader::{
    B_DECR, B_INCR, BOOSTER_DICT, C_INCR, N_SCALAR, NEGATE, PUNC_LIST, PolarityScores,
    SPECIAL_CASE_IDIOMS, SentiText, SentimentIntensityAnalyzer, VADER_LEXICON_RESOURCE,
    VADER_NORMALIZE_ALPHA, negated, normalize, scalar_inc_dec,
};
