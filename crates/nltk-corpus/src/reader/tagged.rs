//! POS-tagged corpus readers (`TaggedCorpusReader`, `CategorizedTaggedCorpusReader`) and
//! `str2tuple` / `tuple2str` utilities.

use std::sync::Arc;

use nltk_resf_infra::{NltkError, Result};
use nltk_resf_text::tokenize::{LineTokenizer, TokenizerI, WhitespaceTokenizer};

use crate::encoding::{CorpusEncoding, EncodingSpec};
use crate::limits::CorpusLimits;
use crate::reader::api::{
    CategorizedCorpusReader, CategoryMap, CategorySource, CorpusBase, CorpusFilter, CorpusReader,
    CorpusRoot, FileIdSpec,
};
use crate::reader::util::{CorpusView, split_blankline_blocks};

// DD:DQ-78 — Provide NLTK str2tuple splitting at the rightmost separator and uppercasing tags.
/// Split a tagged token string (such as `"fly/NN"`) at the rightmost occurrence of `sep`.
///
/// The tag is normalized to uppercase. If `sep` does not occur in `s`, returns `(s, None)`.
pub fn str2tuple(s: &str, sep: &str) -> (String, Option<String>) {
    if sep.is_empty() {
        return (s.to_owned(), None);
    }
    match s.rfind(sep) {
        Some(idx) => {
            let word = &s[..idx];
            let tag = s[idx + sep.len()..].to_uppercase();
            (word.to_owned(), Some(tag))
        }
        None => (s.to_owned(), None),
    }
}

// DD:DQ-78 — Provide NLTK tuple2str rejecting tags that contain the separator.
/// Format a `(word, Option<tag>)` pair into `"word<sep>tag"` (or `"word"` when `tag` is `None`).
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
pub fn tuple2str(word: &str, tag: Option<&str>, sep: &str) -> Result<String> {
    if sep.is_empty() {
        return Err(NltkError::invalid_argument(
            "sep",
            "tag separator must not be empty",
        ));
    }
    match tag {
        None => Ok(word.to_owned()),
        Some(t) => {
            if t.contains(sep) {
                return Err(NltkError::invalid_argument(
                    "tag",
                    format!("POS tag `{t}` must not contain separator `{sep}`"),
                ));
            }
            Ok(format!("{word}{sep}{t}"))
        }
    }
}

// DD:DQ-16 — Provide Default and builder-style setters on public configuration types.
// DD:DQ-78 — Configure TaggedCorpusReader separator, tokenizers, encoding, and limits.
/// Options configuring [`TaggedCorpusReader`] and [`CategorizedTaggedCorpusReader`].
#[derive(Clone)]
pub struct TaggedOptions {
    /// Separator between word and POS tag (default `"/"`).
    pub sep: String,
    /// Word tokenizer splitting sentences into tagged tokens (default [`WhitespaceTokenizer`]).
    pub word_tokenizer: Arc<dyn TokenizerI>,
    /// Sentence tokenizer splitting paragraphs into sentences (default [`LineTokenizer`]).
    pub sent_tokenizer: Arc<dyn TokenizerI>,
    /// Character encoding assignment across corpus files.
    pub encoding: EncodingSpec,
    /// Resource ceilings applied during reading.
    pub limits: CorpusLimits,
}

impl Default for TaggedOptions {
    fn default() -> Self {
        Self {
            sep: "/".to_owned(),
            word_tokenizer: Arc::new(WhitespaceTokenizer::new()),
            sent_tokenizer: Arc::new(LineTokenizer::new()),
            encoding: EncodingSpec::default(),
            limits: CorpusLimits::default(),
        }
    }
}

impl TaggedOptions {
    /// Create default [`TaggedOptions`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the word/tag separator (for example, `"_"`).
    pub fn with_sep(mut self, sep: impl Into<String>) -> Self {
        self.sep = sep.into();
        self
    }

    /// Override the word tokenizer.
    pub fn with_word_tokenizer(mut self, tokenizer: Arc<dyn TokenizerI>) -> Self {
        self.word_tokenizer = tokenizer;
        self
    }

    /// Override the sentence tokenizer.
    pub fn with_sent_tokenizer(mut self, tokenizer: Arc<dyn TokenizerI>) -> Self {
        self.sent_tokenizer = tokenizer;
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

/// Tagged word pair `(word, Option<tag>)`.
pub type TaggedWord = (String, Option<String>);

// DD:DQ-78 — Thread-safe POS-tagged corpus reader with injected tagset mapping closures.
/// Reader for part-of-speech tagged corpora (such as the Brown corpus).
#[derive(Clone)]
pub struct TaggedCorpusReader {
    base: CorpusBase,
    sep: String,
    word_tokenizer: Arc<dyn TokenizerI>,
    sent_tokenizer: Arc<dyn TokenizerI>,
}

impl TaggedCorpusReader {
    /// Construct a [`TaggedCorpusReader`] with default options.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(root: CorpusRoot, fileids: FileIdSpec) -> Result<Self> {
        Self::with_options(root, fileids, TaggedOptions::default())
    }

    /// Construct a [`TaggedCorpusReader`] with explicit [`TaggedOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_options(
        root: CorpusRoot,
        fileids: FileIdSpec,
        options: TaggedOptions,
    ) -> Result<Self> {
        if options.sep.is_empty() {
            return Err(NltkError::invalid_argument(
                "sep",
                "tag separator must not be empty",
            ));
        }
        let base = CorpusBase::new(root, fileids, options.encoding, options.limits)?;
        Ok(Self {
            base,
            sep: options.sep,
            word_tokenizer: options.word_tokenizer,
            sent_tokenizer: options.sent_tokenizer,
        })
    }

    /// Return the configured word/tag separator.
    pub fn sep(&self) -> &str {
        &self.sep
    }

    /// Return untagged words across `fileids` (or all files when `None`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn words(&self, fileids: Option<&[&str]>) -> Result<Vec<String>> {
        Ok(self
            .tagged_words(fileids)?
            .into_iter()
            .map(|(w, _)| w)
            .collect())
    }

    /// Return a [`CorpusView`] over [`Self::words`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn words_view(&self, fileids: Option<&[&str]>) -> Result<CorpusView<String>> {
        Ok(CorpusView::from_vec(self.words(fileids)?))
    }

    /// Return untagged sentences across `fileids`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn sents(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<String>>> {
        Ok(self
            .tagged_sents(fileids)?
            .into_iter()
            .map(|sent| sent.into_iter().map(|(w, _)| w).collect())
            .collect())
    }

    /// Return untagged paragraphs across `fileids`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn paras(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<Vec<String>>>> {
        Ok(self
            .tagged_paras(fileids)?
            .into_iter()
            .map(|para| {
                para.into_iter()
                    .map(|sent| sent.into_iter().map(|(w, _)| w).collect())
                    .collect()
            })
            .collect())
    }

    /// Return `(word, Option<tag>)` pairs across `fileids`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn tagged_words(&self, fileids: Option<&[&str]>) -> Result<Vec<TaggedWord>> {
        let mut out = Vec::new();
        for para in self.tagged_paras(fileids)? {
            for sent in para {
                out.extend(sent);
            }
        }
        Ok(out)
    }

    /// Return tagged words with tags transformed by caller-supplied closure `tag_mapper`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn tagged_words_mapped<F>(
        &self,
        fileids: Option<&[&str]>,
        mut tag_mapper: F,
    ) -> Result<Vec<TaggedWord>>
    where
        F: FnMut(Option<&str>) -> Option<String>,
    {
        Ok(self
            .tagged_words(fileids)?
            .into_iter()
            .map(|(w, t)| {
                let mapped = tag_mapper(t.as_deref());
                (w, mapped)
            })
            .collect())
    }

    /// Return tagged sentences across `fileids`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn tagged_sents(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<TaggedWord>>> {
        let mut out = Vec::new();
        for para in self.tagged_paras(fileids)? {
            out.extend(para);
        }
        Ok(out)
    }

    /// Return tagged sentences with tags transformed by caller-supplied closure `tag_mapper`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn tagged_sents_mapped<F>(
        &self,
        fileids: Option<&[&str]>,
        mut tag_mapper: F,
    ) -> Result<Vec<Vec<TaggedWord>>>
    where
        F: FnMut(Option<&str>) -> Option<String>,
    {
        Ok(self
            .tagged_sents(fileids)?
            .into_iter()
            .map(|sent| {
                sent.into_iter()
                    .map(|(w, t)| {
                        let mapped = tag_mapper(t.as_deref());
                        (w, mapped)
                    })
                    .collect()
            })
            .collect())
    }

    /// Return tagged paragraphs across `fileids`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn tagged_paras(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<Vec<TaggedWord>>>> {
        let ids = self.base.resolve_fileids(fileids)?;
        let mut out_paras = Vec::new();
        for fid in &ids {
            let text = self.base.read_file_text(fid)?;
            let blocks = split_blankline_blocks(&text, self.base.limits())?;
            for block in blocks {
                let mut para = Vec::new();
                for sent_str in self.sent_tokenizer.tokenize(&block)? {
                    let raw_tokens = self.word_tokenizer.tokenize(&sent_str)?;
                    if raw_tokens.is_empty() {
                        continue;
                    }
                    let sent: Vec<TaggedWord> = raw_tokens
                        .iter()
                        .map(|tok| str2tuple(tok, &self.sep))
                        .collect();
                    para.push(sent);
                }
                if !para.is_empty() {
                    out_paras.push(para);
                }
            }
        }
        Ok(out_paras)
    }

    /// Return tagged paragraphs with tags transformed by caller-supplied closure `tag_mapper`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn tagged_paras_mapped<F>(
        &self,
        fileids: Option<&[&str]>,
        mut tag_mapper: F,
    ) -> Result<Vec<Vec<Vec<TaggedWord>>>>
    where
        F: FnMut(Option<&str>) -> Option<String>,
    {
        Ok(self
            .tagged_paras(fileids)?
            .into_iter()
            .map(|para| {
                para.into_iter()
                    .map(|sent| {
                        sent.into_iter()
                            .map(|(w, t)| {
                                let mapped = tag_mapper(t.as_deref());
                                (w, mapped)
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect())
    }
}

impl CorpusReader for TaggedCorpusReader {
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

// DD:DQ-76 — Compose TaggedCorpusReader with CategoryMap instead of multiple inheritance.
// DD:DQ-78 — Categorized POS-tagged corpus reader (for example, Brown).
/// Categorized POS-tagged corpus reader composing [`TaggedCorpusReader`] with [`CategoryMap`].
#[derive(Clone)]
pub struct CategorizedTaggedCorpusReader {
    inner: TaggedCorpusReader,
    categories: CategoryMap,
}

impl CategorizedTaggedCorpusReader {
    /// Construct a categorized tagged corpus reader with default [`TaggedOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(
        root: CorpusRoot,
        fileids: FileIdSpec,
        category_source: CategorySource,
    ) -> Result<Self> {
        Self::with_options(root, fileids, category_source, TaggedOptions::default())
    }

    /// Construct a categorized tagged corpus reader with explicit [`TaggedOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_options(
        root: CorpusRoot,
        fileids: FileIdSpec,
        category_source: CategorySource,
        options: TaggedOptions,
    ) -> Result<Self> {
        let inner = TaggedCorpusReader::with_options(root, fileids, options)?;
        let categories = CategoryMap::build(&inner.base, &category_source)?;
        Ok(Self { inner, categories })
    }

    /// Return concatenated raw text matching `filter`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn raw_filtered(&self, filter: CorpusFilter<'_>) -> Result<String> {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.raw(Some(&refs))
    }

    /// Return untagged words matching `filter`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn words(&self, filter: CorpusFilter<'_>) -> Result<Vec<String>> {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.words(Some(&refs))
    }

    /// Return untagged sentences matching `filter`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn sents(&self, filter: CorpusFilter<'_>) -> Result<Vec<Vec<String>>> {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.sents(Some(&refs))
    }

    /// Return untagged paragraphs matching `filter`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn paras(&self, filter: CorpusFilter<'_>) -> Result<Vec<Vec<Vec<String>>>> {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.paras(Some(&refs))
    }

    /// Return tagged words matching `filter`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn tagged_words(&self, filter: CorpusFilter<'_>) -> Result<Vec<TaggedWord>> {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.tagged_words(Some(&refs))
    }

    /// Return tagged words matching `filter` with tags transformed by `tag_mapper`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn tagged_words_mapped<F>(
        &self,
        filter: CorpusFilter<'_>,
        tag_mapper: F,
    ) -> Result<Vec<TaggedWord>>
    where
        F: FnMut(Option<&str>) -> Option<String>,
    {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.tagged_words_mapped(Some(&refs), tag_mapper)
    }

    /// Return tagged sentences matching `filter`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn tagged_sents(&self, filter: CorpusFilter<'_>) -> Result<Vec<Vec<TaggedWord>>> {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.tagged_sents(Some(&refs))
    }

    /// Return tagged sentences matching `filter` with tags transformed by `tag_mapper`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn tagged_sents_mapped<F>(
        &self,
        filter: CorpusFilter<'_>,
        tag_mapper: F,
    ) -> Result<Vec<Vec<TaggedWord>>>
    where
        F: FnMut(Option<&str>) -> Option<String>,
    {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.tagged_sents_mapped(Some(&refs), tag_mapper)
    }

    /// Return tagged paragraphs matching `filter`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn tagged_paras(&self, filter: CorpusFilter<'_>) -> Result<Vec<Vec<Vec<TaggedWord>>>> {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.tagged_paras(Some(&refs))
    }

    /// Return tagged paragraphs matching `filter` with tags transformed by `tag_mapper`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn tagged_paras_mapped<F>(
        &self,
        filter: CorpusFilter<'_>,
        tag_mapper: F,
    ) -> Result<Vec<Vec<Vec<TaggedWord>>>>
    where
        F: FnMut(Option<&str>) -> Option<String>,
    {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.tagged_paras_mapped(Some(&refs), tag_mapper)
    }
}

impl CorpusReader for CategorizedTaggedCorpusReader {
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

impl CategorizedCorpusReader for CategorizedTaggedCorpusReader {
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
