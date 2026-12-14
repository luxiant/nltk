//! Word list, stopwords (with code-defined `english-extended`), and Swadesh corpus readers.

use std::collections::BTreeSet;

use nltk_resf_infra::Result;

use crate::encoding::{CorpusEncoding, EncodingSpec};
use crate::limits::CorpusLimits;
use crate::reader::api::{CorpusBase, CorpusReader, CorpusRoot, FileIdSpec};
use crate::reader::util::CorpusView;

/// Code-defined additions layered onto `stopwords/english` to produce `english-extended`.
const ENGLISH_EXTENDED_ADDITIONS: &[&str] = &[
    "can't", "cannot", "could", "could've", "daren't", "here's", "how's", "let's", "mayn't",
    "might've", "must've", "never", "ought", "oughtn't", "that's", "there's", "what's", "when's",
    "where's", "who's", "why's", "without", "would", "would've",
];

// DD:DQ-77 — Provide WordListCorpusReader reading one entry per non-empty line.
/// Reader for word-list corpora containing one word or phrase per line (ignoring blank lines).
#[derive(Debug, Clone)]
pub struct WordListCorpusReader {
    base: CorpusBase,
}

impl WordListCorpusReader {
    /// Construct a [`WordListCorpusReader`] with default UTF-8 encoding and default limits.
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

    /// Construct a [`WordListCorpusReader`] with explicit encoding and resource limits.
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

    /// Return all non-empty lines from `fileids` (or all files when `None`).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn words(&self, fileids: Option<&[&str]>) -> Result<Vec<String>> {
        self.words_ignoring(fileids, None)
    }

    /// Return all non-empty lines, skipping lines that start with `ignore_prefix` if provided.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn words_ignoring(
        &self,
        fileids: Option<&[&str]>,
        ignore_prefix: Option<&str>,
    ) -> Result<Vec<String>> {
        let raw = self.base.raw(fileids)?;
        Ok(split_wordlist_lines(&raw, ignore_prefix))
    }

    /// Return a [`CorpusView`] over [`Self::words`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn words_view(&self, fileids: Option<&[&str]>) -> Result<CorpusView<String>> {
        Ok(CorpusView::from_vec(self.words(fileids)?))
    }
}

impl CorpusReader for WordListCorpusReader {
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

/// Generate U+2019 curly-apostrophe variants for every entry containing a straight `'`.
pub fn curly_variants(words: &[String]) -> Vec<String> {
    let mut variants = BTreeSet::new();
    for word in words {
        if word.contains('\'') {
            variants.insert(word.replace('\'', "\u{2019}"));
        }
    }
    variants.into_iter().collect()
}

// DD:DQ-80 — Provide StopwordsCorpusReader with code-defined `english-extended` virtual fileid.
/// Stopwords word-list reader supporting the code-defined virtual fileid `"english-extended"`
/// whenever `"english"` is present in the corpus.
#[derive(Debug, Clone)]
pub struct StopwordsCorpusReader {
    inner: WordListCorpusReader,
    all_fileids: Vec<String>,
    has_english_extended: bool,
}

impl StopwordsCorpusReader {
    /// Virtual fileid name for the extended English stopword list.
    pub const ENGLISH_EXTENDED_FILEID: &'static str = "english-extended";

    /// Construct a [`StopwordsCorpusReader`] with default UTF-8 encoding and limits.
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

    /// Construct a [`StopwordsCorpusReader`] with explicit encoding and limits.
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
        let inner = WordListCorpusReader::with_options(root, fileids, encoding, limits)?;
        let mut all: BTreeSet<String> = inner.fileids().iter().cloned().collect();
        let has_english_extended = all.contains("english");
        if has_english_extended {
            all.insert(Self::ENGLISH_EXTENDED_FILEID.to_owned());
        }
        Ok(Self {
            inner,
            all_fileids: all.into_iter().collect(),
            has_english_extended,
        })
    }

    fn build_english_extended(&self, ignore_prefix: Option<&str>) -> Result<Vec<String>> {
        let mut words = self
            .inner
            .words_ignoring(Some(&["english"]), ignore_prefix)?;
        let mut seen: BTreeSet<String> = words.iter().cloned().collect();
        for &add in ENGLISH_EXTENDED_ADDITIONS {
            if seen.insert(add.to_owned()) {
                words.push(add.to_owned());
            }
        }
        let curly = curly_variants(&words);
        for variant in curly {
            if seen.insert(variant.clone()) {
                words.push(variant);
            }
        }
        Ok(words)
    }

    /// Return stopwords for `fileids` (or all physical + virtual fileids when `None`).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn words(&self, fileids: Option<&[&str]>) -> Result<Vec<String>> {
        self.words_ignoring(fileids, None)
    }

    /// Return stopwords skipping lines beginning with `ignore_prefix`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn words_ignoring(
        &self,
        fileids: Option<&[&str]>,
        ignore_prefix: Option<&str>,
    ) -> Result<Vec<String>> {
        let targets: Vec<String> = match fileids {
            None => self.inner.fileids().to_vec(),
            Some(ids) => self.resolve_fileids(Some(ids))?,
        };
        let mut out = Vec::new();
        for fid in &targets {
            if fid == Self::ENGLISH_EXTENDED_FILEID && self.has_english_extended {
                out.extend(self.build_english_extended(ignore_prefix)?);
            } else {
                out.extend(
                    self.inner
                        .words_ignoring(Some(&[fid.as_str()]), ignore_prefix)?,
                );
            }
        }
        Ok(out)
    }
}

impl CorpusReader for StopwordsCorpusReader {
    fn root(&self) -> &CorpusRoot {
        self.inner.root()
    }

    fn limits(&self) -> &CorpusLimits {
        self.inner.limits()
    }

    fn fileids(&self) -> &[String] {
        &self.all_fileids
    }

    fn encoding(&self, fileid: &str) -> CorpusEncoding {
        if fileid == Self::ENGLISH_EXTENDED_FILEID {
            CorpusEncoding::Utf8
        } else {
            self.inner.encoding(fileid)
        }
    }

    fn resolve_fileids(&self, fileids: Option<&[&str]>) -> Result<Vec<String>> {
        match fileids {
            None => Ok(self.all_fileids.clone()),
            Some(ids) => {
                let mut resolved = Vec::with_capacity(ids.len());
                for &fid in ids {
                    if fid == Self::ENGLISH_EXTENDED_FILEID && self.has_english_extended {
                        resolved.push(fid.to_owned());
                    } else {
                        let single = self.inner.resolve_fileids(Some(&[fid]))?;
                        resolved.extend(single);
                    }
                }
                Ok(resolved)
            }
        }
    }

    fn raw_bytes(&self, fileids: Option<&[&str]>) -> Result<Vec<u8>> {
        Ok(self.raw(fileids)?.into_bytes())
    }

    fn raw(&self, fileids: Option<&[&str]>) -> Result<String> {
        let targets = self.resolve_fileids(fileids)?;
        let mut out = String::new();
        for fid in &targets {
            if fid == Self::ENGLISH_EXTENDED_FILEID && self.has_english_extended {
                let words = self.build_english_extended(None)?;
                out.push_str(&words.join("\n"));
                out.push('\n');
            } else {
                out.push_str(&self.inner.raw(Some(&[fid.as_str()]))?);
            }
        }
        Ok(out)
    }

    fn readme(&self) -> Result<String> {
        self.inner.readme()
    }
}

// DD:DQ-80 — Provide SwadeshCorpusReader aligning parallel language wordlists row-by-row.
/// Reader for comparative Swadesh word-list corpora.
#[derive(Debug, Clone)]
pub struct SwadeshCorpusReader {
    inner: WordListCorpusReader,
}

impl SwadeshCorpusReader {
    /// Construct a [`SwadeshCorpusReader`] with default UTF-8 encoding and limits.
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

    /// Construct a [`SwadeshCorpusReader`] with explicit encoding and limits.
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
        Ok(Self {
            inner: WordListCorpusReader::with_options(root, fileids, encoding, limits)?,
        })
    }

    /// Return all words from `fileids` (or all files when `None`).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn words(&self, fileids: Option<&[&str]>) -> Result<Vec<String>> {
        self.inner.words(fileids)
    }

    /// Zip parallel word lists across `fileids` (or all languages when `None`), truncating to
    /// the shortest list to match upstream Python `zip(*wordlists)` semantics.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if resource lookup, sandbox
    /// validation, decoding, or configured corpus limits fail.
    pub fn entries(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<String>>> {
        let ids = self.inner.resolve_fileids(fileids)?;
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut lists = Vec::with_capacity(ids.len());
        let mut min_len = usize::MAX;
        for fid in &ids {
            let words = self.inner.words(Some(&[fid.as_str()]))?;
            min_len = min_len.min(words.len());
            lists.push(words);
        }
        let mut rows = Vec::with_capacity(min_len);
        for row_idx in 0..min_len {
            let mut row = Vec::with_capacity(lists.len());
            for list in &lists {
                row.push(list[row_idx].clone());
            }
            rows.push(row);
        }
        Ok(rows)
    }
}

impl CorpusReader for SwadeshCorpusReader {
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

fn split_wordlist_lines(raw: &str, ignore_prefix: Option<&str>) -> Vec<String> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let stripped = line.strip_suffix('\r').unwrap_or(line);
        if stripped.is_empty() {
            continue;
        }
        if let Some(prefix) = ignore_prefix
            && stripped.starts_with(prefix)
        {
            continue;
        }
        out.push(stripped.to_owned());
    }
    out
}
