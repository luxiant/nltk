//! Hu and Liu opinion lexicon corpus reader (`OpinionLexiconCorpusReader`).

use std::io::{BufRead, Cursor};

use nltk_resf_infra::Result;

use crate::encoding::{CorpusEncoding, EncodingSpec};
use crate::limits::CorpusLimits;
use crate::reader::api::{CorpusBase, CorpusReader, CorpusRoot, FileIdSpec};
use crate::reader::util::read_blankline_block_with_limit;

// DD:DQ-80 — Provide OpinionLexiconCorpusReader skipping the initial README block.
/// Reader for the Hu and Liu opinion lexicon (`positive-words.txt` / `negative-words.txt`),
/// automatically skipping the leading README block of each file.
#[derive(Debug, Clone)]
pub struct OpinionLexiconCorpusReader {
    base: CorpusBase,
}

impl OpinionLexiconCorpusReader {
    /// Construct an [`OpinionLexiconCorpusReader`] with default UTF-8 encoding and limits.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn new(root: CorpusRoot, fileids: FileIdSpec) -> Result<Self> {
        Self::with_options(
            root,
            fileids,
            EncodingSpec::default(),
            CorpusLimits::default(),
        )
    }

    /// Construct an [`OpinionLexiconCorpusReader`] with explicit encoding and [`CorpusLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn with_options(
        root: CorpusRoot,
        fileids: FileIdSpec,
        encoding: impl Into<EncodingSpec>,
        limits: CorpusLimits,
    ) -> Result<Self> {
        let base = CorpusBase::new(root, fileids, encoding.into(), limits)?;
        Ok(Self { base })
    }

    /// Return all opinion words from `fileids` (or all files when `None`), skipping the initial
    /// README block of each file.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Io`](nltk_resf_infra::NltkError::Io) when filesystem or stream I/O
    /// failures occur, or propagates underlying [`NltkError`](nltk_resf_infra::NltkError)
    /// failures from delegated operations.
    pub fn words(&self, fileids: Option<&[&str]>) -> Result<Vec<String>> {
        let ids = self.base.resolve_fileids(fileids)?;
        let max_line = self.base.limits().max_line_bytes;
        let mut out = Vec::new();
        for fid in &ids {
            let text = self.base.read_file_text(fid)?;
            let mut cursor = Cursor::new(text.as_bytes());
            // Skip the initial README block (first blank-line-delimited block).
            let _ = read_blankline_block_with_limit(&mut cursor, max_line)?;
            let mut rest = String::new();
            cursor
                .read_line(&mut rest)
                .map_err(|err| nltk_resf_infra::NltkError::io("reading opinion lexicon", err))?;
            let pos = cursor.position() as usize;
            // Re-read remaining text from right after the skipped header block.
            let remaining_start = pos.saturating_sub(rest.len());
            if remaining_start < text.len() {
                for line in text[remaining_start..].lines() {
                    let trimmed = line.trim();
                    if !trimmed.is_empty() {
                        out.push(trimmed.to_owned());
                    }
                }
            }
        }
        Ok(out)
    }

    /// Return all positive opinion words from `"positive-words.txt"`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Io`](nltk_resf_infra::NltkError::Io) when filesystem or stream I/O
    /// failures occur.
    pub fn positive(&self) -> Result<Vec<String>> {
        self.words(Some(&["positive-words.txt"]))
    }

    /// Return all negative opinion words from `"negative-words.txt"`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Io`](nltk_resf_infra::NltkError::Io) when filesystem or stream I/O
    /// failures occur.
    pub fn negative(&self) -> Result<Vec<String>> {
        self.words(Some(&["negative-words.txt"]))
    }
}

impl CorpusReader for OpinionLexiconCorpusReader {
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
