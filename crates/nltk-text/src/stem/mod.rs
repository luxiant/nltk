//! Pure-Rust stemming algorithms and the thread-safe `StemmerI` interface.
//!
//! `WordNetLemmatizer` depends on `nltk.corpus.wordnet` and lives in the higher-level
//! corpus layer to keep the crate graph strictly acyclic.

pub mod arlstem;
pub mod arlstem2;
pub mod cistem;
pub mod isri;
pub mod lancaster;
pub mod porter;
pub mod regexp;
pub mod rslp;
pub mod snowball;

#[cfg(test)]
mod tests;

use nltk_infra::{NltkError, Result};

pub use arlstem::ARLSTem;
pub use arlstem2::ARLSTem2;
pub use cistem::Cistem;
pub use isri::ISRIStemmer;
pub use lancaster::{
    DEFAULT_LANCASTER_MAX_ITERATIONS, DEFAULT_LANCASTER_MAX_WORD_LEN, LancasterStemmer,
};
pub use porter::{PorterMode, PorterStemmer};
pub use regexp::RegexpStemmer;
pub use rslp::RSLPStemmer;
pub use snowball::{SnowballLanguage, SnowballStemmer};

/// Default maximum token length (in Unicode scalar values) accepted by pure stemmers.
// DD:DQ-60 — Named upper bound preventing unbounded CPU/memory work on hostile tokens.
pub const DEFAULT_MAX_STEM_TOKEN_LEN: usize = 4096;

/// Thread-safe stemming interface mirroring `nltk.stem.api.StemmerI`.
// DD:F-1 — Preserve Python NLTK StemmerI trait naming and surface ergonomics.
// DD:F-3 — Require Send + Sync and explicit Result error propagation on stemmers.
// DD:DQ-61 — Define thread-safe StemmerI trait returning Result<String>.
pub trait StemmerI: Send + Sync {
    /// Strip morphological affixes from `word` and return the stem.
    fn stem(&self, word: &str) -> Result<String>;
}

pub(crate) fn check_stem_token_len(word: &str, max_len: usize, stemmer_name: &str) -> Result<()> {
    let len = word.chars().count();
    if len > max_len {
        return Err(NltkError::invalid_argument(
            "word",
            format!("{stemmer_name}: token length {len} exceeds maximum allowed length {max_len}"),
        ));
    }
    Ok(())
}
