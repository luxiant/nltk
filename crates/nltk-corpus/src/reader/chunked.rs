//! Chunked corpus reader (`ChunkedCorpusReader`) and bracketed tag-string parser (`tagstr2tree`).

use std::io::Cursor;

use nltk_resf_core::tree::{Tree, TreeNode};
use nltk_resf_infra::{NltkError, Result};

use crate::encoding::{CorpusEncoding, EncodingSpec};
use crate::limits::CorpusLimits;
use crate::reader::api::{CorpusBase, CorpusReader, CorpusRoot, FileIdSpec};
use crate::reader::tagged::{TaggedWord, str2tuple};
use crate::reader::util::{CorpusView, split_blankline_blocks, tagged_treebank_para_block_reader};

/// Shallow chunk tree whose leaves are `(word, Option<tag>)` pairs.
pub type ChunkTree = Tree<String, TaggedWord>;

/// Child node of a shallow chunk tree: either a chunk subtree or an unchunked tagged word.
pub type ChunkNode = TreeNode<String, TaggedWord>;

// DD:DQ-78 — Pure-Rust linear bracket parser matching nltk.chunk.tagstr2tree semantics.
/// Parse bracketed tagged text (such as `"[ Pierre/NNP Vinken/NNP ] ,/, old/JJ"`) into a shallow
/// [`ChunkTree`].
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
pub fn tagstr2tree(s: &str, chunk_label: &str, root_label: &str, sep: &str) -> Result<ChunkTree> {
    let mut root_children: Vec<ChunkNode> = Vec::new();
    let mut active_chunk: Option<Vec<ChunkNode>> = None;

    let bytes = s.as_bytes();
    let mut i = 0usize;
    let len = bytes.len();

    while i < len {
        let ch = match s[i..].chars().next() {
            Some(c) => c,
            None => break,
        };
        if ch.is_whitespace() {
            i += ch.len_utf8();
            continue;
        }
        if ch == '[' {
            if active_chunk.is_some() {
                return Err(NltkError::domain(
                    "corpus",
                    format!("unexpected nested `[` at byte offset {i}"),
                ));
            }
            active_chunk = Some(Vec::new());
            i += 1;
        } else if ch == ']' {
            let Some(children) = active_chunk.take() else {
                return Err(NltkError::domain(
                    "corpus",
                    format!("unexpected closing `]` at byte offset {i}"),
                ));
            };
            root_children.push(TreeNode::Node(Tree::new(chunk_label.to_owned(), children)));
            i += 1;
        } else {
            let start = i;
            while i < len {
                let next_ch = match s[i..].chars().next() {
                    Some(c) => c,
                    None => break,
                };
                if next_ch.is_whitespace() || next_ch == '[' || next_ch == ']' {
                    break;
                }
                i += next_ch.len_utf8();
            }
            let token = &s[start..i];
            let pair = str2tuple(token, sep);
            if let Some(ref mut chunk_children) = active_chunk {
                chunk_children.push(TreeNode::Leaf(pair));
            } else {
                root_children.push(TreeNode::Leaf(pair));
            }
        }
    }

    if active_chunk.is_some() {
        return Err(NltkError::domain(
            "corpus",
            format!("expected closing `]` before end of chunked string (offset {len})"),
        ));
    }

    Ok(Tree::new(root_label.to_owned(), root_children))
}

// DD:DQ-16 — Mark extensible public enums as #[non_exhaustive].
/// Sentence segmentation strategy for [`ChunkedCorpusReader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ChunkedSentSplit {
    /// Split sentences on newline boundaries (default).
    #[default]
    Line,
    /// Linear-time scanner equivalent to Penn Treebank `(?<=/\.)\s*(?![^\[]*\])`.
    TreebankTagged,
}

// DD:DQ-16 — Mark extensible public enums as #[non_exhaustive].
/// Paragraph block segmentation strategy for [`ChunkedCorpusReader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ChunkedParaSplit {
    /// Split paragraphs on blank lines (default).
    #[default]
    BlankLine,
    /// Split paragraphs on lines of 6 or more `=` characters (`treebank/tagged`).
    TreebankEquals,
}

// DD:DQ-16 — Provide Default and builder-style setters on public configuration types.
// DD:DQ-78 — Configure ChunkedCorpusReader without lookahead regexes.
/// Options configuring [`ChunkedCorpusReader`].
#[derive(Debug, Clone)]
pub struct ChunkedOptions {
    /// Label assigned to bracketed chunk subtrees (default `"NP"`).
    pub chunk_label: String,
    /// Root label assigned to sentence chunk trees (default `"S"`).
    pub root_label: String,
    /// Word/tag separator (default `"/"`).
    pub sep: String,
    /// Sentence splitting mode.
    pub sent_split: ChunkedSentSplit,
    /// Paragraph splitting mode.
    pub para_split: ChunkedParaSplit,
    /// Character encoding specification.
    pub encoding: EncodingSpec,
    /// Resource ceilings.
    pub limits: CorpusLimits,
}

impl Default for ChunkedOptions {
    fn default() -> Self {
        Self {
            chunk_label: "NP".to_owned(),
            root_label: "S".to_owned(),
            sep: "/".to_owned(),
            sent_split: ChunkedSentSplit::Line,
            para_split: ChunkedParaSplit::BlankLine,
            encoding: EncodingSpec::default(),
            limits: CorpusLimits::default(),
        }
    }
}

impl ChunkedOptions {
    /// Create default [`ChunkedOptions`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the chunk label (default `"NP"`).
    pub fn with_chunk_label(mut self, label: impl Into<String>) -> Self {
        self.chunk_label = label.into();
        self
    }

    /// Override the root label (default `"S"`).
    pub fn with_root_label(mut self, label: impl Into<String>) -> Self {
        self.root_label = label.into();
        self
    }

    /// Override the word/tag separator.
    pub fn with_sep(mut self, sep: impl Into<String>) -> Self {
        self.sep = sep.into();
        self
    }

    /// Override the sentence splitting strategy.
    pub fn with_sent_split(mut self, sent_split: ChunkedSentSplit) -> Self {
        self.sent_split = sent_split;
        self
    }

    /// Override the paragraph splitting strategy.
    pub fn with_para_split(mut self, para_split: ChunkedParaSplit) -> Self {
        self.para_split = para_split;
        self
    }

    /// Override the encoding specification.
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

// DD:DQ-78 — Linear-time sentence splitter replacing Penn Treebank lookbehind/lookahead regex.
/// Split a Penn Treebank tagged paragraph into sentences right after `/.` tokens outside `[...]`.
fn split_treebank_tagged_sents(para: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = para.as_bytes();
    let len = bytes.len();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut in_bracket = false;

    while i < len {
        match bytes[i] {
            b'[' => {
                in_bracket = true;
                i += 1;
            }
            b']' => {
                in_bracket = false;
                i += 1;
            }
            b'/' if !in_bracket && i + 1 < len && bytes[i + 1] == b'.' => {
                let end_of_dot = i + 2;
                let mut ws_end = end_of_dot;
                while ws_end < len {
                    let Some(ch) = para[ws_end..].chars().next() else {
                        break;
                    };
                    if ch.is_whitespace() {
                        ws_end += ch.len_utf8();
                    } else {
                        break;
                    }
                }
                if ws_end > end_of_dot || end_of_dot == len {
                    let piece = para[start..end_of_dot].trim();
                    if !piece.is_empty() {
                        out.push(piece);
                    }
                    start = ws_end;
                    i = ws_end;
                } else {
                    i = end_of_dot;
                }
            }
            _ => {
                i += 1;
            }
        }
    }

    if start < len {
        let tail = para[start..].trim();
        if !tail.is_empty() {
            out.push(tail);
        }
    }
    out
}

// DD:DQ-78 — Thread-safe chunked corpus reader returning shallow Tree<String, TaggedWord>.
/// Reader for bracketed chunked corpora (such as `treebank/tagged`).
#[derive(Debug, Clone)]
pub struct ChunkedCorpusReader {
    base: CorpusBase,
    chunk_label: String,
    root_label: String,
    sep: String,
    sent_split: ChunkedSentSplit,
    para_split: ChunkedParaSplit,
}

impl ChunkedCorpusReader {
    /// Construct a [`ChunkedCorpusReader`] with default options.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn new(root: CorpusRoot, fileids: FileIdSpec) -> Result<Self> {
        Self::with_options(root, fileids, ChunkedOptions::default())
    }

    /// Construct a [`ChunkedCorpusReader`] with explicit [`ChunkedOptions`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn with_options(
        root: CorpusRoot,
        fileids: FileIdSpec,
        options: ChunkedOptions,
    ) -> Result<Self> {
        let base = CorpusBase::new(root, fileids, options.encoding, options.limits)?;
        Ok(Self {
            base,
            chunk_label: options.chunk_label,
            root_label: options.root_label,
            sep: options.sep,
            sent_split: options.sent_split,
            para_split: options.para_split,
        })
    }

    fn split_paras(&self, text: &str) -> Result<Vec<String>> {
        match self.para_split {
            ChunkedParaSplit::BlankLine => split_blankline_blocks(text, self.base.limits()),
            ChunkedParaSplit::TreebankEquals => {
                let mut cursor = Cursor::new(text.as_bytes());
                let mut paras = Vec::new();
                loop {
                    let batch = tagged_treebank_para_block_reader(&mut cursor)?;
                    if batch.is_empty() {
                        break;
                    }
                    paras.extend(batch);
                }
                Ok(paras)
            }
        }
    }

    fn split_sents<'a>(&self, para: &'a str) -> Vec<&'a str> {
        match self.sent_split {
            ChunkedSentSplit::Line => para
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .collect(),
            ChunkedSentSplit::TreebankTagged => split_treebank_tagged_sents(para),
        }
    }

    /// Return chunked paragraphs (each paragraph is a list of shallow [`ChunkTree`]s).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn chunked_paras(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<ChunkTree>>> {
        let ids = self.base.resolve_fileids(fileids)?;
        let mut out_paras = Vec::new();
        for fid in &ids {
            let text = self.base.read_file_text(fid)?;
            for para in self.split_paras(&text)? {
                let mut trees = Vec::new();
                for sent_str in self.split_sents(&para) {
                    let tree =
                        tagstr2tree(sent_str, &self.chunk_label, &self.root_label, &self.sep)?;
                    if !tree.children().is_empty() {
                        trees.push(tree);
                    }
                }
                if !trees.is_empty() {
                    out_paras.push(trees);
                }
            }
        }
        Ok(out_paras)
    }

    /// Return chunked sentences as shallow [`ChunkTree`]s.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn chunked_sents(&self, fileids: Option<&[&str]>) -> Result<Vec<ChunkTree>> {
        let mut out = Vec::new();
        for para in self.chunked_paras(fileids)? {
            out.extend(para);
        }
        Ok(out)
    }

    /// Return flat sequence of top-level [`ChunkNode`] items (chunks and unchunked tagged words).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn chunked_words(&self, fileids: Option<&[&str]>) -> Result<Vec<ChunkNode>> {
        let mut out = Vec::new();
        for tree in self.chunked_sents(fileids)? {
            out.extend(tree.children().iter().cloned());
        }
        Ok(out)
    }

    /// Return tagged paragraphs (stripping chunk brackets).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn tagged_paras(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<Vec<TaggedWord>>>> {
        Ok(self
            .chunked_paras(fileids)?
            .into_iter()
            .map(|para| {
                para.into_iter()
                    .map(|tree| tree.leaves().into_iter().cloned().collect())
                    .collect()
            })
            .collect())
    }

    /// Return tagged sentences (stripping chunk brackets).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn tagged_sents(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<TaggedWord>>> {
        Ok(self
            .chunked_sents(fileids)?
            .into_iter()
            .map(|tree| tree.leaves().into_iter().cloned().collect())
            .collect())
    }

    /// Return tagged words (stripping chunk brackets).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn tagged_words(&self, fileids: Option<&[&str]>) -> Result<Vec<TaggedWord>> {
        let mut out = Vec::new();
        for sent in self.tagged_sents(fileids)? {
            out.extend(sent);
        }
        Ok(out)
    }

    /// Return untagged paragraphs.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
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

    /// Return untagged sentences.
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

    /// Return untagged words.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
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
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn words_view(&self, fileids: Option<&[&str]>) -> Result<CorpusView<String>> {
        Ok(CorpusView::from_vec(self.words(fileids)?))
    }
}

impl CorpusReader for ChunkedCorpusReader {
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
