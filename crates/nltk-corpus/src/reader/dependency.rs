//! CoNLL dependency treebank corpus reader (`DependencyCorpusReader`).

use nltk_resf_core::dependency::DependencyGraph;
use nltk_resf_infra::{NltkError, Result};

use crate::encoding::{CorpusEncoding, EncodingSpec};
use crate::limits::CorpusLimits;
use crate::reader::api::{CorpusBase, CorpusReader, CorpusRoot, FileIdSpec};
use crate::reader::util::{CorpusView, split_blankline_blocks};

const DOCSTART_PREFIX: &str = "-DOCSTART- -DOCSTART- O";

// DD:DQ-79 — Parse dependency treebanks via nltk_core::dependency::DependencyGraph.
/// Reader for tab-delimited CoNLL dependency corpora (3, 4, or 10 columns, such as
/// `dependency_treebank`).
#[derive(Debug, Clone)]
pub struct DependencyCorpusReader {
    base: CorpusBase,
}

impl DependencyCorpusReader {
    /// Construct a [`DependencyCorpusReader`] with default UTF-8 encoding and limits.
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

    /// Construct a [`DependencyCorpusReader`] with explicit encoding and [`CorpusLimits`].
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

    fn read_sentence_blocks(&self, fileids: Option<&[&str]>) -> Result<Vec<(String, String)>> {
        let ids = self.base.resolve_fileids(fileids)?;
        let mut out = Vec::new();
        for fid in &ids {
            let text = self.base.read_file_text(fid)?;
            for block in split_blankline_blocks(&text, self.base.limits())? {
                let mut sent = block.trim();
                if let Some(rest) = sent.strip_prefix(DOCSTART_PREFIX) {
                    sent = rest.trim_start();
                }
                if !sent.is_empty() {
                    out.push((fid.clone(), sent.to_owned()));
                }
            }
        }
        Ok(out)
    }

    /// Return POS-tagged sentences `(word, pos)` extracted from 3-, 4-, or 10-column dependency rows.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn tagged_sents(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<(String, String)>>> {
        let blocks = self.read_sentence_blocks(fileids)?;
        let mut out = Vec::with_capacity(blocks.len());
        for (fid, sent) in blocks {
            let mut tagged = Vec::new();
            for (line_idx, line) in sent.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let cols: Vec<&str> = line.split('\t').collect();
                match cols.len() {
                    3 | 4 => tagged.push((cols[0].to_owned(), cols[1].to_owned())),
                    10 => tagged.push((cols[1].to_owned(), cols[4].to_owned())),
                    n => {
                        return Err(NltkError::domain(
                            "corpus",
                            format!(
                                "unexpected column count ({n}) in dependency file `{fid}` line {}: expected 3, 4, or 10",
                                line_idx + 1
                            ),
                        ));
                    }
                }
            }
            if !tagged.is_empty() {
                out.push(tagged);
            }
        }
        Ok(out)
    }

    /// Return flat POS-tagged words across `fileids`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn tagged_words(&self, fileids: Option<&[&str]>) -> Result<Vec<(String, String)>> {
        let mut out = Vec::new();
        for sent in self.tagged_sents(fileids)? {
            out.extend(sent);
        }
        Ok(out)
    }

    /// Return untagged sentences across `fileids`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn sents(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<String>>> {
        Ok(self
            .tagged_sents(fileids)?
            .into_iter()
            .map(|sent| sent.into_iter().map(|(w, _)| w).collect())
            .collect())
    }

    /// Return flat untagged words across `fileids`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn words(&self, fileids: Option<&[&str]>) -> Result<Vec<String>> {
        let mut out = Vec::new();
        for sent in self.sents(fileids)? {
            out.extend(sent);
        }
        Ok(out)
    }

    /// Return a [`CorpusView`] over [`Self::words`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn words_view(&self, fileids: Option<&[&str]>) -> Result<CorpusView<String>> {
        Ok(CorpusView::from_vec(self.words(fileids)?))
    }

    /// Parse every sentence into a cycle-safe [`DependencyGraph`] under `limits.depgraph_config`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn parsed_sents(&self, fileids: Option<&[&str]>) -> Result<Vec<DependencyGraph>> {
        let blocks = self.read_sentence_blocks(fileids)?;
        let cfg = &self.base.limits().depgraph_config;
        let mut graphs = Vec::with_capacity(blocks.len());
        for (fid, sent) in blocks {
            let graph = DependencyGraph::from_conll_with_config(&sent, cfg).map_err(|err| {
                NltkError::domain(
                    "corpus",
                    format!("failed to parse dependency graph in `{fid}`: {err}"),
                )
            })?;
            graphs.push(graph);
        }
        Ok(graphs)
    }
}

impl CorpusReader for DependencyCorpusReader {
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
