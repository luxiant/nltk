//! Corpus-dependent tokenizers recovered into layer 4 (`TextTilingTokenizer`, `NISTTokenizer`)
//! and re-exported under the top-level `nltk::tokenize` facade.

pub mod nist;
pub mod texttiling;

pub use self::nist::{NISTTokenizer, PERLUNIPROPS_RESOURCE_DIR, xml_unescape};
pub use self::texttiling::{
    CutoffPolicy, DEFAULT_TEXTTILING_K, DEFAULT_TEXTTILING_SMOOTHING_ROUNDS,
    DEFAULT_TEXTTILING_SMOOTHING_WIDTH, DEFAULT_TEXTTILING_W, MAX_TEXTTILING_TEXT_LEN,
    MIN_PARAGRAPH_CHARS, SimilarityMethod, SmoothingWindow, TextTilingConfig, TextTilingDemoOutput,
    TextTilingTokenizer, smooth,
};
