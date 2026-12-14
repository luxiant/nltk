//! Corpus-dependent tokenizers ([`TextTilingTokenizer`], [`NISTTokenizer`]) placed above the
//! corpus layer and re-exported under the top-level `nltk_resf::tokenize` facade.
//!
//! Keeps the crate graph acyclic by separating tokenizers that optionally load stopwords or
//! `misc/perluniprops` resources from the lower-layer `nltk-resf-text` tokenizers.
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_nlp::tokenize::NISTTokenizer;
//! use nltk_resf_text::tokenize::TokenizerI;
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let tokenizer = NISTTokenizer::new()?;
//! let tokens = tokenizer.tokenize("Good muffins cost $3.88 in New York.")?;
//! assert!(tokens.contains(&"muffins".to_owned()));
//! # Ok(())
//! # }
//! ```

pub mod nist;
pub mod texttiling;

pub use self::nist::{NISTTokenizer, PERLUNIPROPS_RESOURCE_DIR, xml_unescape};
pub use self::texttiling::{
    CutoffPolicy, DEFAULT_TEXTTILING_K, DEFAULT_TEXTTILING_SMOOTHING_ROUNDS,
    DEFAULT_TEXTTILING_SMOOTHING_WIDTH, DEFAULT_TEXTTILING_W, MAX_TEXTTILING_TEXT_LEN,
    MIN_PARAGRAPH_CHARS, SimilarityMethod, SmoothingWindow, TextTilingConfig, TextTilingDemoOutput,
    TextTilingTokenizer, smooth,
};
