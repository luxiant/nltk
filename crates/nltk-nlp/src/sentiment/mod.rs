//! Stateless sentiment analysis: rule-based VADER (`vader`), feature/negation utilities (`util`),
//! and classifier-backed [`SentimentAnalyzer`].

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
