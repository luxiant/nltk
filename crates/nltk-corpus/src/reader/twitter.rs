//! Local line-delimited JSON Twitter corpus reader (`TwitterCorpusReader`).
//!
//! Reads local JSONL files only; no network client or Twitter API integration is included.

use std::sync::Arc;

use nltk_resf_infra::jsontags::{DEFAULT_MAX_JSON_DEPTH, JsonValue, parse_json_str};
use nltk_resf_infra::{NltkError, Result};
use nltk_resf_text::tokenize::{TokenizerI, TweetTokenizer};

use crate::encoding::{CorpusEncoding, EncodingSpec};
use crate::limits::CorpusLimits;
use crate::reader::api::{CorpusBase, CorpusReader, CorpusRoot, FileIdSpec};

// DD:DQ-80 — Provide local line-delimited JSON TwitterCorpusReader without network client code.
// DD:rej:twitter-client — Restrict Twitter support strictly to local offline JSON corpus files.
/// Reader for local line-delimited JSON tweet corpora (such as `twitter_samples`).
#[derive(Clone)]
pub struct TwitterCorpusReader {
    base: CorpusBase,
    word_tokenizer: Arc<dyn TokenizerI>,
    max_json_depth: usize,
}

impl TwitterCorpusReader {
    /// Construct a [`TwitterCorpusReader`] with default [`TweetTokenizer`], UTF-8 encoding,
    /// and default limits.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn new(root: CorpusRoot, fileids: FileIdSpec) -> Result<Self> {
        Self::with_options(
            root,
            fileids,
            Arc::new(TweetTokenizer::new()),
            EncodingSpec::default(),
            CorpusLimits::default(),
        )
    }

    /// Construct a [`TwitterCorpusReader`] with explicit tokenizer, encoding, and limits.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn with_options(
        root: CorpusRoot,
        fileids: FileIdSpec,
        word_tokenizer: Arc<dyn TokenizerI>,
        encoding: impl Into<EncodingSpec>,
        limits: CorpusLimits,
    ) -> Result<Self> {
        let base = CorpusBase::new(root, fileids, encoding.into(), limits)?;
        Ok(Self {
            base,
            word_tokenizer,
            max_json_depth: DEFAULT_MAX_JSON_DEPTH,
        })
    }

    /// Override the maximum JSON structural nesting depth accepted per tweet line.
    pub fn with_max_json_depth(mut self, max_json_depth: usize) -> Self {
        self.max_json_depth = max_json_depth;
        self
    }

    /// Parse every non-empty JSON line in `fileids` into a deterministic [`JsonValue`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn docs(&self, fileids: Option<&[&str]>) -> Result<Vec<JsonValue>> {
        let ids = self.base.resolve_fileids(fileids)?;
        let mut docs = Vec::new();
        for fid in &ids {
            let text = self.base.read_file_text(fid)?;
            if text.is_empty() {
                return Err(NltkError::domain(
                    "corpus",
                    format!("twitter JSON corpus file `{fid}` is empty"),
                ));
            }
            for (line_idx, line) in text.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if trimmed.len() > self.base.limits().max_line_bytes {
                    return Err(NltkError::invalid_argument(
                        "max_line_bytes",
                        format!(
                            "tweet JSON line {} in `{fid}` exceeds max_line_bytes ({})",
                            line_idx + 1,
                            self.base.limits().max_line_bytes
                        ),
                    ));
                }
                let val = parse_json_str(trimmed, self.max_json_depth)?;
                docs.push(val);
            }
        }
        Ok(docs)
    }

    /// Extract the `"text"` string field from each JSON object tweet in `fileids`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn strings(&self, fileids: Option<&[&str]>) -> Result<Vec<String>> {
        let docs = self.docs(fileids)?;
        let mut out = Vec::new();
        for doc in docs {
            if let JsonValue::Object(map) = doc
                && let Some(JsonValue::String(text)) = map.get("text")
            {
                out.push(text.clone());
            }
        }
        Ok(out)
    }

    /// Tokenize every tweet text string using the configured word tokenizer (default [`TweetTokenizer`]).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn tokenized(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<String>>> {
        let texts = self.strings(fileids)?;
        let mut out = Vec::with_capacity(texts.len());
        for text in texts {
            out.push(self.word_tokenizer.tokenize(&text)?);
        }
        Ok(out)
    }
}

impl CorpusReader for TwitterCorpusReader {
    fn root(&self) -> &CorpusRoot {
        self.base.root()
    }

    fn limits(&self) -> &CorpusLimits {
        self.base.limits()
    }

    fn fileids(&self) -> &[String] {
        self.base.fileids()
    }

    fn encoding(&self, fileid: &str) -> CorpusEncoding {
        self.base.encoding(fileid)
    }

    fn resolve_fileids(&self, fileids: Option<&[&str]>) -> Result<Vec<String>> {
        self.base.resolve_fileids(fileids)
    }

    fn raw_bytes(&self, fileids: Option<&[&str]>) -> Result<Vec<u8>> {
        self.base.raw_bytes(fileids)
    }

    fn raw(&self, fileids: Option<&[&str]>) -> Result<String> {
        self.base.raw(fileids)
    }

    fn readme(&self) -> Result<String> {
        self.base.readme()
    }
}
