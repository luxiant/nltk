//! Categorized one-sentence-per-line corpus reader (`CategorizedSentencesCorpusReader`).

use std::sync::Arc;

use nltk_resf_infra::Result;
use nltk_resf_text::tokenize::{TokenizerI, WhitespaceTokenizer};

use crate::encoding::{CorpusEncoding, EncodingSpec};
use crate::limits::CorpusLimits;
use crate::reader::api::{
    CategorizedCorpusReader, CategoryMap, CategorySource, CorpusBase, CorpusFilter, CorpusReader,
    CorpusRoot, FileIdSpec,
};

// DD:DQ-76 — Compose CategoryMap for categorized one-sentence-per-line datasets.
// DD:DQ-80 — Provide CategorizedSentencesCorpusReader for sentence_polarity and subjectivity.
/// Reader for categorized corpora where each line represents one sentence (for example,
/// `sentence_polarity` and `subjectivity`).
#[derive(Clone)]
pub struct CategorizedSentencesCorpusReader {
    base: CorpusBase,
    categories: CategoryMap,
    word_tokenizer: Arc<dyn TokenizerI>,
    sent_tokenizer: Option<Arc<dyn TokenizerI>>,
}

impl CategorizedSentencesCorpusReader {
    /// Construct a [`CategorizedSentencesCorpusReader`] with default [`WhitespaceTokenizer`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn new(
        root: CorpusRoot,
        fileids: FileIdSpec,
        category_source: CategorySource,
    ) -> Result<Self> {
        Self::with_options(
            root,
            fileids,
            category_source,
            Arc::new(WhitespaceTokenizer::new()),
            None,
            EncodingSpec::default(),
            CorpusLimits::default(),
        )
    }

    /// Construct a [`CategorizedSentencesCorpusReader`] with explicit tokenizers, encoding, and limits.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn with_options(
        root: CorpusRoot,
        fileids: FileIdSpec,
        category_source: CategorySource,
        word_tokenizer: Arc<dyn TokenizerI>,
        sent_tokenizer: Option<Arc<dyn TokenizerI>>,
        encoding: impl Into<EncodingSpec>,
        limits: CorpusLimits,
    ) -> Result<Self> {
        let base = CorpusBase::new(root, fileids, encoding.into(), limits)?;
        let categories = CategoryMap::build(&base, &category_source)?;
        Ok(Self {
            base,
            categories,
            word_tokenizer,
            sent_tokenizer,
        })
    }

    /// Return tokenized sentences matching `filter`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn sents(&self, filter: CorpusFilter<'_>) -> Result<Vec<Vec<String>>> {
        let ids = self.resolve_filter(filter)?;
        let mut out = Vec::new();
        for fid in &ids {
            let text = self.base.read_file_text(fid)?;
            for line in text.lines() {
                if line.is_empty() {
                    continue;
                }
                if let Some(ref sent_tok) = self.sent_tokenizer {
                    for sent in sent_tok.tokenize(line)? {
                        let words = self.word_tokenizer.tokenize(&sent)?;
                        if !words.is_empty() {
                            out.push(words);
                        }
                    }
                } else {
                    let words = self.word_tokenizer.tokenize(line)?;
                    if !words.is_empty() {
                        out.push(words);
                    }
                }
            }
        }
        Ok(out)
    }

    /// Return flat tokenized words matching `filter`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn words(&self, filter: CorpusFilter<'_>) -> Result<Vec<String>> {
        let mut out = Vec::new();
        for sent in self.sents(filter)? {
            out.extend(sent);
        }
        Ok(out)
    }
}

impl CorpusReader for CategorizedSentencesCorpusReader {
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

impl CategorizedCorpusReader for CategorizedSentencesCorpusReader {
    fn categories(&self, fileids: Option<&[&str]>) -> Result<Vec<String>> {
        self.categories.categories(&self.base, fileids)
    }

    fn fileids_by_categories(&self, categories: &[&str]) -> Result<Vec<String>> {
        self.categories.fileids_by_categories(categories)
    }

    fn resolve_filter(&self, filter: CorpusFilter<'_>) -> Result<Vec<String>> {
        self.categories.resolve_filter(&self.base, filter)
    }
}
