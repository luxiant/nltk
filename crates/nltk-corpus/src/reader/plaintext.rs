//! Plaintext and categorized plaintext corpus readers (`PlaintextCorpusReader`,
//! `CategorizedPlaintextCorpusReader`).

use std::sync::Arc;

use nltk_resf_infra::Result;
use nltk_resf_infra::data::DataFinder;
use nltk_resf_text::tokenize::{PunktSentenceTokenizer, TokenizerI, WordPunctTokenizer};

use crate::encoding::{CorpusEncoding, EncodingSpec};
use crate::limits::CorpusLimits;
use crate::reader::api::{
    CategorizedCorpusReader, CategoryMap, CategorySource, CorpusBase, CorpusFilter, CorpusReader,
    CorpusRoot, FileIdSpec,
};
use crate::reader::util::{CorpusView, split_blankline_blocks};

// DD:DQ-16 — Provide Default and builder-style setters on public configuration types.
// DD:DQ-77 — Configure PlaintextCorpusReader tokenizers, encoding, and limits cleanly.
/// Options configuring [`PlaintextCorpusReader`] and [`CategorizedPlaintextCorpusReader`].
#[derive(Clone)]
pub struct PlaintextOptions {
    /// Word tokenizer applied to raw lines and sentences (default [`WordPunctTokenizer`]).
    pub word_tokenizer: Arc<dyn TokenizerI>,
    /// Optional sentence tokenizer (default `None`; when absent, `sents()`/`paras()` try
    /// loading English `punkt_tab` via `DataFinder::from_env()`).
    pub sent_tokenizer: Option<Arc<dyn TokenizerI>>,
    /// Character encoding assignment across corpus files.
    pub encoding: EncodingSpec,
    /// Resource ceilings applied during reading.
    pub limits: CorpusLimits,
}

impl Default for PlaintextOptions {
    fn default() -> Self {
        Self {
            word_tokenizer: Arc::new(WordPunctTokenizer::new()),
            sent_tokenizer: None,
            encoding: EncodingSpec::default(),
            limits: CorpusLimits::default(),
        }
    }
}

impl PlaintextOptions {
    /// Create default [`PlaintextOptions`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the word tokenizer.
    pub fn with_word_tokenizer(mut self, tokenizer: Arc<dyn TokenizerI>) -> Self {
        self.word_tokenizer = tokenizer;
        self
    }

    /// Inject a sentence tokenizer for offline or language-specific sentence segmentation.
    pub fn with_sent_tokenizer(mut self, tokenizer: Arc<dyn TokenizerI>) -> Self {
        self.sent_tokenizer = Some(tokenizer);
        self
    }

    /// Override the character encoding specification.
    pub fn with_encoding(mut self, encoding: impl Into<EncodingSpec>) -> Self {
        self.encoding = encoding.into();
        self
    }

    /// Override the [`CorpusLimits`].
    pub fn with_limits(mut self, limits: CorpusLimits) -> Self {
        self.limits = limits;
        self
    }
}

// DD:DQ-77 — Thread-safe plaintext corpus reader supporting injected tokenizers and offline safety.
/// Reader for corpora consisting of unannotated plaintext documents separated into paragraphs
/// by blank lines.
#[derive(Clone)]
pub struct PlaintextCorpusReader {
    base: CorpusBase,
    word_tokenizer: Arc<dyn TokenizerI>,
    sent_tokenizer: Option<Arc<dyn TokenizerI>>,
}

impl PlaintextCorpusReader {
    /// Construct a new [`PlaintextCorpusReader`] with default options.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn new(root: CorpusRoot, fileids: FileIdSpec) -> Result<Self> {
        Self::with_options(root, fileids, PlaintextOptions::default())
    }

    /// Construct a new [`PlaintextCorpusReader`] with explicit [`PlaintextOptions`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn with_options(
        root: CorpusRoot,
        fileids: FileIdSpec,
        options: PlaintextOptions,
    ) -> Result<Self> {
        let base = CorpusBase::new(root, fileids, options.encoding, options.limits)?;
        Ok(Self {
            base,
            word_tokenizer: options.word_tokenizer,
            sent_tokenizer: options.sent_tokenizer,
        })
    }

    /// Return all words and punctuation tokens for `fileids` (or all files when `None`).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn words(&self, fileids: Option<&[&str]>) -> Result<Vec<String>> {
        let ids = self.base.resolve_fileids(fileids)?;
        let mut out = Vec::new();
        for fid in &ids {
            let text = self.base.read_file_text(fid)?;
            for line in text.lines() {
                if !line.is_empty() {
                    out.extend(self.word_tokenizer.tokenize(line)?);
                }
            }
        }
        Ok(out)
    }

    /// Return a [`CorpusView`] over [`Self::words`] implementing `LazySequence`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn words_view(&self, fileids: Option<&[&str]>) -> Result<CorpusView<String>> {
        Ok(CorpusView::from_vec(self.words(fileids)?))
    }

    /// Segment paragraphs into tokenized sentences using an explicitly provided `sent_tokenizer`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn sents_with(
        &self,
        sent_tokenizer: &dyn TokenizerI,
        fileids: Option<&[&str]>,
    ) -> Result<Vec<Vec<String>>> {
        let ids = self.base.resolve_fileids(fileids)?;
        let mut sents = Vec::new();
        for fid in &ids {
            let text = self.base.read_file_text(fid)?;
            let paras = split_blankline_blocks(&text, self.base.limits())?;
            for para in paras {
                for sent in sent_tokenizer.tokenize(&para)? {
                    let words = self.word_tokenizer.tokenize(&sent)?;
                    if !words.is_empty() {
                        sents.push(words);
                    }
                }
            }
        }
        Ok(sents)
    }

    /// Segment paragraphs into tokenized sentences, loading English `punkt_tab` from `finder`
    /// if no sentence tokenizer was configured on this reader.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn sents_with_finder(
        &self,
        finder: &DataFinder,
        fileids: Option<&[&str]>,
    ) -> Result<Vec<Vec<String>>> {
        if let Some(ref tok) = self.sent_tokenizer {
            return self.sents_with(tok.as_ref(), fileids);
        }
        let punkt = PunktSentenceTokenizer::load(finder, "english")?;
        self.sents_with(&punkt, fileids)
    }

    /// Segment paragraphs into tokenized sentences using the configured sentence tokenizer, or
    /// attempting to load English `punkt_tab` via [`DataFinder::from_env`] when none is configured.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn sents(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<String>>> {
        if let Some(ref tok) = self.sent_tokenizer {
            return self.sents_with(tok.as_ref(), fileids);
        }
        let finder = DataFinder::from_env();
        let punkt = PunktSentenceTokenizer::load(&finder, "english")?;
        self.sents_with(&punkt, fileids)
    }

    /// Segment documents into paragraphs of tokenized sentences using an explicit `sent_tokenizer`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn paras_with(
        &self,
        sent_tokenizer: &dyn TokenizerI,
        fileids: Option<&[&str]>,
    ) -> Result<Vec<Vec<Vec<String>>>> {
        let ids = self.base.resolve_fileids(fileids)?;
        let mut out_paras = Vec::new();
        for fid in &ids {
            let text = self.base.read_file_text(fid)?;
            let paras = split_blankline_blocks(&text, self.base.limits())?;
            for para in paras {
                let mut sent_list = Vec::new();
                for sent in sent_tokenizer.tokenize(&para)? {
                    let words = self.word_tokenizer.tokenize(&sent)?;
                    if !words.is_empty() {
                        sent_list.push(words);
                    }
                }
                if !sent_list.is_empty() {
                    out_paras.push(sent_list);
                }
            }
        }
        Ok(out_paras)
    }

    /// Segment documents into paragraphs using the configured sentence tokenizer, or loading
    /// English `punkt_tab` from `finder`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn paras_with_finder(
        &self,
        finder: &DataFinder,
        fileids: Option<&[&str]>,
    ) -> Result<Vec<Vec<Vec<String>>>> {
        if let Some(ref tok) = self.sent_tokenizer {
            return self.paras_with(tok.as_ref(), fileids);
        }
        let punkt = PunktSentenceTokenizer::load(finder, "english")?;
        self.paras_with(&punkt, fileids)
    }

    /// Segment documents into paragraphs using the configured sentence tokenizer, or loading
    /// English `punkt_tab` via [`DataFinder::from_env`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn paras(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<Vec<String>>>> {
        if let Some(ref tok) = self.sent_tokenizer {
            return self.paras_with(tok.as_ref(), fileids);
        }
        let finder = DataFinder::from_env();
        let punkt = PunktSentenceTokenizer::load(&finder, "english")?;
        self.paras_with(&punkt, fileids)
    }
}

impl CorpusReader for PlaintextCorpusReader {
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

// DD:DQ-76 — Compose PlaintextCorpusReader with CategoryMap instead of multiple inheritance.
// DD:DQ-77 — Categorized plaintext corpus reader for Reuters, Movie Reviews, and similar corpora.
/// Categorized plaintext corpus reader composing [`PlaintextCorpusReader`] with [`CategoryMap`].
#[derive(Clone)]
pub struct CategorizedPlaintextCorpusReader {
    inner: PlaintextCorpusReader,
    categories: CategoryMap,
}

impl CategorizedPlaintextCorpusReader {
    /// Construct a categorized plaintext corpus reader with default [`PlaintextOptions`].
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
        Self::with_options(root, fileids, category_source, PlaintextOptions::default())
    }

    /// Construct a categorized plaintext corpus reader with custom [`PlaintextOptions`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn with_options(
        root: CorpusRoot,
        fileids: FileIdSpec,
        category_source: CategorySource,
        options: PlaintextOptions,
    ) -> Result<Self> {
        let inner = PlaintextCorpusReader::with_options(root, fileids, options)?;
        let categories = CategoryMap::build(&inner.base, &category_source)?;
        Ok(Self { inner, categories })
    }

    /// Return concatenated raw text matching `filter`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn raw_filtered(&self, filter: CorpusFilter<'_>) -> Result<String> {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.raw(Some(&refs))
    }

    /// Return tokenized words matching `filter`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn words(&self, filter: CorpusFilter<'_>) -> Result<Vec<String>> {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.words(Some(&refs))
    }

    /// Return a [`CorpusView`] over [`Self::words`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn words_view(&self, filter: CorpusFilter<'_>) -> Result<CorpusView<String>> {
        Ok(CorpusView::from_vec(self.words(filter)?))
    }

    /// Return tokenized sentences matching `filter` using an explicit `sent_tokenizer`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn sents_with(
        &self,
        sent_tokenizer: &dyn TokenizerI,
        filter: CorpusFilter<'_>,
    ) -> Result<Vec<Vec<String>>> {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.sents_with(sent_tokenizer, Some(&refs))
    }

    /// Return tokenized sentences matching `filter` using `finder` for `punkt_tab` when needed.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn sents_with_finder(
        &self,
        finder: &DataFinder,
        filter: CorpusFilter<'_>,
    ) -> Result<Vec<Vec<String>>> {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.sents_with_finder(finder, Some(&refs))
    }

    /// Return tokenized sentences matching `filter`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn sents(&self, filter: CorpusFilter<'_>) -> Result<Vec<Vec<String>>> {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.sents(Some(&refs))
    }

    /// Return paragraphs of tokenized sentences matching `filter` using an explicit `sent_tokenizer`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn paras_with(
        &self,
        sent_tokenizer: &dyn TokenizerI,
        filter: CorpusFilter<'_>,
    ) -> Result<Vec<Vec<Vec<String>>>> {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.paras_with(sent_tokenizer, Some(&refs))
    }

    /// Return paragraphs of tokenized sentences matching `filter` using `finder`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn paras_with_finder(
        &self,
        finder: &DataFinder,
        filter: CorpusFilter<'_>,
    ) -> Result<Vec<Vec<Vec<String>>>> {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.paras_with_finder(finder, Some(&refs))
    }

    /// Return paragraphs of tokenized sentences matching `filter`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn paras(&self, filter: CorpusFilter<'_>) -> Result<Vec<Vec<Vec<String>>>> {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.paras(Some(&refs))
    }
}

impl CorpusReader for CategorizedPlaintextCorpusReader {
    fn root(&self) -> &CorpusRoot {
        self.inner.root()
    }

    fn limits(&self) -> &CorpusLimits {
        self.inner.limits()
    }

    fn fileids(&self) -> &[String] {
        self.inner.fileids()
    }

    fn encoding(&self, fileid: &str) -> CorpusEncoding {
        self.inner.encoding(fileid)
    }

    fn resolve_fileids(&self, fileids: Option<&[&str]>) -> Result<Vec<String>> {
        self.inner.resolve_fileids(fileids)
    }

    fn raw_bytes(&self, fileids: Option<&[&str]>) -> Result<Vec<u8>> {
        self.inner.raw_bytes(fileids)
    }

    fn raw(&self, fileids: Option<&[&str]>) -> Result<String> {
        self.inner.raw(fileids)
    }

    fn readme(&self) -> Result<String> {
        self.inner.readme()
    }
}

impl CategorizedCorpusReader for CategorizedPlaintextCorpusReader {
    fn categories(&self, fileids: Option<&[&str]>) -> Result<Vec<String>> {
        self.categories.categories(&self.inner.base, fileids)
    }

    fn fileids_by_categories(&self, categories: &[&str]) -> Result<Vec<String>> {
        self.categories.fileids_by_categories(categories)
    }

    fn resolve_filter(&self, filter: CorpusFilter<'_>) -> Result<Vec<String>> {
        self.categories.resolve_filter(&self.inner.base, filter)
    }
}
