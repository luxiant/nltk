//! Safe XML corpus reader (`XMLCorpusReader`) backed by `nltk_resf_infra::xml`.

use nltk_resf_infra::xml::{XmlElement, parse_xml_with_config};
use nltk_resf_infra::{NltkError, Result};
use nltk_resf_text::tokenize::{TokenizerI, WordPunctTokenizer};

use crate::encoding::{CorpusEncoding, EncodingSpec};
use crate::limits::CorpusLimits;
use crate::reader::api::{CorpusBase, CorpusReader, CorpusRoot, FileIdSpec};

// DD:DQ-72 — Reuse nltk_infra::xml safe pure-Rust XML parser enforcing UnsafeXml XXE blocks.
// DD:DQ-79 — Provide XMLCorpusReader with xml() and words() for corpora such as Shakespeare.
/// Reader for corpora whose documents are XML files (for example, `shakespeare`).
///
/// Rejects `<!DOCTYPE`, `<!ENTITY`, `<!ELEMENT`, `<!ATTLIST`, unknown entity references,
/// and excessive document size or nesting depth with `SecurityErrorKind::UnsafeXml`.
#[derive(Debug, Clone)]
pub struct XMLCorpusReader {
    base: CorpusBase,
}

impl XMLCorpusReader {
    /// Construct an [`XMLCorpusReader`] with default UTF-8 encoding and limits.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn new(root: CorpusRoot, fileids: FileIdSpec) -> Result<Self> {
        Self::with_options(
            root,
            fileids,
            EncodingSpec::default(),
            CorpusLimits::default(),
        )
    }

    /// Construct an [`XMLCorpusReader`] with explicit encoding and [`CorpusLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn with_options(
        root: CorpusRoot,
        fileids: FileIdSpec,
        encoding: impl Into<EncodingSpec>,
        limits: CorpusLimits,
    ) -> Result<Self> {
        let base = CorpusBase::new(root, fileids, encoding.into(), limits)?;
        Ok(Self { base })
    }

    fn resolve_single_fileid(&self, fileid: Option<&str>) -> Result<String> {
        match fileid {
            Some(fid) => {
                let mut resolved = self.base.resolve_fileids(Some(&[fid]))?;
                Ok(resolved.remove(0))
            }
            None => {
                if self.base.fileids().len() == 1 {
                    Ok(self.base.fileids()[0].clone())
                } else {
                    Err(NltkError::invalid_argument(
                        "fileid",
                        format!(
                            "XMLCorpusReader requires a single fileid (corpus has {} files)",
                            self.base.fileids().len()
                        ),
                    ))
                }
            }
        }
    }

    /// Parse the specified XML document (or the sole file when `fileid` is `None`) into an
    /// [`XmlElement`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn xml(&self, fileid: Option<&str>) -> Result<XmlElement> {
        let fid = self.resolve_single_fileid(fileid)?;
        let text = self.base.read_file_text(&fid)?;
        let xml_cfg = self.base.limits().xml_parse_config();
        parse_xml_with_config(&text, &xml_cfg)
    }

    /// Return all words and punctuation tokens extracted from text nodes of the specified XML file.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn words(&self, fileid: Option<&str>) -> Result<Vec<String>> {
        let root = self.xml(fileid)?;
        let tokenizer = WordPunctTokenizer::new();
        let mut out = Vec::new();
        for text in root.text_nodes() {
            if !text.trim().is_empty() {
                out.extend(tokenizer.tokenize(text)?);
            }
        }
        Ok(out)
    }
}

impl CorpusReader for XMLCorpusReader {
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
