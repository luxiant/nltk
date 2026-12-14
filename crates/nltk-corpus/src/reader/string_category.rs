//! String-category tuple corpus reader (`StringCategoryCorpusReader`, for example `qc`).

use nltk_resf_infra::{NltkError, Result};

use crate::encoding::{CorpusEncoding, EncodingSpec};
use crate::limits::CorpusLimits;
use crate::reader::api::{CorpusBase, CorpusReader, CorpusRoot, FileIdSpec};

// DD:DQ-80 — Provide StringCategoryCorpusReader parsing `<category><delim><text>` lines.
/// Reader for corpora whose non-empty lines consist of `<category><delimiter><text>` pairs
/// (such as the Question Classification `qc` corpus).
#[derive(Debug, Clone)]
pub struct StringCategoryCorpusReader {
    base: CorpusBase,
    delimiter: String,
}

impl StringCategoryCorpusReader {
    /// Construct a [`StringCategoryCorpusReader`] with default `" "` delimiter, UTF-8 encoding,
    /// and default limits.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(root: CorpusRoot, fileids: FileIdSpec) -> Result<Self> {
        Self::with_options(
            root,
            fileids,
            " ",
            EncodingSpec::default(),
            CorpusLimits::default(),
        )
    }

    /// Construct a [`StringCategoryCorpusReader`] with explicit delimiter, encoding, and limits.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_options(
        root: CorpusRoot,
        fileids: FileIdSpec,
        delimiter: impl Into<String>,
        encoding: impl Into<EncodingSpec>,
        limits: CorpusLimits,
    ) -> Result<Self> {
        let delimiter = delimiter.into();
        if delimiter.is_empty() {
            return Err(NltkError::invalid_argument(
                "delimiter",
                "StringCategoryCorpusReader delimiter must not be empty",
            ));
        }
        let base = CorpusBase::new(root, fileids, encoding.into(), limits)?;
        Ok(Self { base, delimiter })
    }

    /// Return `(category, text)` tuples from `fileids` (or all files when `None`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn tuples(&self, fileids: Option<&[&str]>) -> Result<Vec<(String, String)>> {
        let ids = self.base.resolve_fileids(fileids)?;
        let mut out = Vec::new();
        for fid in &ids {
            let text = self.base.read_file_text(fid)?;
            for (line_idx, raw_line) in text.lines().enumerate() {
                let line = raw_line.trim();
                if line.is_empty() {
                    continue;
                }
                let Some((cat, body)) = line.split_once(self.delimiter.as_str()) else {
                    return Err(NltkError::domain(
                        "corpus",
                        format!(
                            "malformed line {} in `{fid}`: missing delimiter `{}`",
                            line_idx + 1,
                            self.delimiter
                        ),
                    ));
                };
                out.push((cat.to_owned(), body.to_owned()));
            }
        }
        Ok(out)
    }
}

impl CorpusReader for StringCategoryCorpusReader {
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
