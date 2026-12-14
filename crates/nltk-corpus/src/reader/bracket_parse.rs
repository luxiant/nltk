//! Bracketed constituency parse tree corpus readers (`BracketParseCorpusReader`,
//! `CategorizedBracketParseCorpusReader`).

use nltk_resf_core::tree::{Tree, TreeNode};
use nltk_resf_infra::redos::BoundedRegex;
use nltk_resf_infra::{NltkError, Result};

use crate::encoding::{CorpusEncoding, EncodingSpec};
use crate::limits::CorpusLimits;
use crate::reader::api::{
    CategorizedCorpusReader, CategoryMap, CategorySource, CorpusBase, CorpusFilter, CorpusReader,
    CorpusRoot, FileIdSpec,
};
use crate::reader::util::{
    CorpusView, read_regexp_block, read_sexpr_block, split_blankline_blocks, strip_comment_lines,
};

// DD:DQ-16 — Mark extensible public enums as #[non_exhaustive].
// DD:DQ-79 — Support unindented_paren, sexpr, and blankline block detection modes.
/// Block detection strategy used by [`BracketParseCorpusReader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum DetectBlocks {
    /// Every unindented `(` at column 0 starts a new parse tree block (default, Penn Treebank).
    #[default]
    UnindentedParen,
    /// Match balanced top-level parentheses across arbitrary line breaks.
    SExpr,
    /// Split parse tree blocks on blank lines.
    Blankline,
}

// DD:DQ-16 — Provide Default and builder-style setters on public configuration types.
/// Options configuring [`BracketParseCorpusReader`] and [`CategorizedBracketParseCorpusReader`].
#[derive(Debug, Clone)]
pub struct BracketParseOptions {
    /// Optional column-0 comment marker character stripped before parsing.
    pub comment_char: Option<char>,
    /// Block detection mode (default [`DetectBlocks::UnindentedParen`]).
    pub detect_blocks: DetectBlocks,
    /// Character encoding specification.
    pub encoding: EncodingSpec,
    /// Resource ceilings (including `tree_config`).
    pub limits: CorpusLimits,
}

impl Default for BracketParseOptions {
    fn default() -> Self {
        Self {
            comment_char: None,
            detect_blocks: DetectBlocks::UnindentedParen,
            encoding: EncodingSpec::default(),
            limits: CorpusLimits::default(),
        }
    }
}

impl BracketParseOptions {
    /// Create default [`BracketParseOptions`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Strip lines starting with `comment_char` at column 0 before parsing.
    pub fn with_comment_char(mut self, comment_char: char) -> Self {
        self.comment_char = Some(comment_char);
        self
    }

    /// Override the block detection strategy.
    pub fn with_detect_blocks(mut self, detect_blocks: DetectBlocks) -> Self {
        self.detect_blocks = detect_blocks;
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

/// Normalize bracket parse leaves matching upstream `BracketParseCorpusReader._normalize`:
/// - `(<single-char>)` -> `(<c> <c>)`
/// - `(<tag> <word> <root>)` -> `(<tag> <word>)`
fn normalize_bracket_tree(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        if bytes[i] == b'('
            && let Some(close_rel) = input[i + 1..].find([')', '('])
        {
            let delim_pos = i + 1 + close_rel;
            if bytes[delim_pos] == b')' {
                let inner = &input[i + 1..delim_pos];
                let mut chars = inner.chars();
                if let (Some(only), None) = (chars.next(), chars.next())
                    && !only.is_whitespace()
                {
                    out.push('(');
                    out.push(only);
                    out.push(' ');
                    out.push(only);
                    out.push(')');
                    i = delim_pos + 1;
                    continue;
                }
                let parts: Vec<&str> = inner.split(' ').collect();
                if parts.len() == 3
                    && parts
                        .iter()
                        .all(|p| !p.is_empty() && !p.chars().any(char::is_whitespace))
                {
                    out.push('(');
                    out.push_str(parts[0]);
                    out.push(' ');
                    out.push_str(parts[1]);
                    out.push(')');
                    i = delim_pos + 1;
                    continue;
                }
            }
        }
        if let Some(ch) = input[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

/// Extract preterminal `(word, tag)` pairs from a parsed constituency tree in left-to-right order.
fn extract_tree_pos_tags(tree: &Tree<String, String>) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut stack: Vec<&Tree<String, String>> = vec![tree];
    while let Some(node) = stack.pop() {
        let children = node.children();
        if children.len() == 1
            && let TreeNode::Leaf(word) = &children[0]
        {
            out.push((word.clone(), node.label().clone()));
            continue;
        }
        for child in children.iter().rev() {
            if let TreeNode::Node(sub) = child {
                stack.push(sub);
            }
        }
    }
    out
}

// DD:F-3 — Propagate parse errors strictly without silent flat-tree fallback or stderr writes.
// DD:DQ-79 — Parse bracketed treebanks using nltk_core::tree::Tree::from_string_with_config.
/// Reader for corpora consisting of parenthesized parse trees (such as Penn Treebank `treebank`).
#[derive(Debug, Clone)]
pub struct BracketParseCorpusReader {
    base: CorpusBase,
    comment_char: Option<char>,
    detect_blocks: DetectBlocks,
}

impl BracketParseCorpusReader {
    /// Construct a [`BracketParseCorpusReader`] with default options.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn new(root: CorpusRoot, fileids: FileIdSpec) -> Result<Self> {
        Self::with_options(root, fileids, BracketParseOptions::default())
    }

    /// Construct a [`BracketParseCorpusReader`] with explicit [`BracketParseOptions`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn with_options(
        root: CorpusRoot,
        fileids: FileIdSpec,
        options: BracketParseOptions,
    ) -> Result<Self> {
        let base = CorpusBase::new(root, fileids, options.encoding, options.limits)?;
        Ok(Self {
            base,
            comment_char: options.comment_char,
            detect_blocks: options.detect_blocks,
        })
    }

    fn read_tree_blocks(&self, text: &str) -> Result<Vec<String>> {
        match self.detect_blocks {
            DetectBlocks::SExpr => read_sexpr_block(text, self.comment_char),
            DetectBlocks::Blankline => {
                let cleaned = match self.comment_char {
                    Some(cc) => strip_comment_lines(text, cc),
                    None => text.to_owned(),
                };
                split_blankline_blocks(&cleaned, self.base.limits())
            }
            DetectBlocks::UnindentedParen => {
                let start_rx = BoundedRegex::new(r"^\(", self.base.limits().redos_limits)?;
                let mut blocks = read_regexp_block(text, &start_rx, None)?;
                if let Some(cc) = self.comment_char {
                    blocks = blocks
                        .into_iter()
                        .map(|b| strip_comment_lines(&b, cc))
                        .collect();
                }
                Ok(blocks)
            }
        }
    }

    /// Parse all sentences in `fileids` (or the whole corpus when `None`) into [`Tree`] values.
    ///
    /// Preserves `-NONE-` trace nodes and strips empty top-level bracketing `( (S ...) )`.
    /// Malformed trees return `Err(NltkError::Domain { module: "corpus", .. })`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn parsed_sents(&self, fileids: Option<&[&str]>) -> Result<Vec<Tree<String, String>>> {
        let ids = self.base.resolve_fileids(fileids)?;
        let tree_cfg = &self.base.limits().tree_config;
        let mut out = Vec::new();
        for fid in &ids {
            let text = self.base.read_file_text(fid)?;
            for block in self.read_tree_blocks(&text)? {
                let trimmed = block.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let normalized = normalize_bracket_tree(trimmed);
                let tree = Tree::from_string_with_config(&normalized, tree_cfg).map_err(|err| {
                    NltkError::domain(
                        "corpus",
                        format!("failed to parse bracket tree in `{fid}`: {err}"),
                    )
                })?;
                out.push(tree);
            }
        }
        Ok(out)
    }

    /// Return a [`CorpusView`] over [`Self::parsed_sents`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn parsed_sents_view(
        &self,
        fileids: Option<&[&str]>,
    ) -> Result<CorpusView<Tree<String, String>>> {
        Ok(CorpusView::from_vec(self.parsed_sents(fileids)?))
    }

    /// Return POS-tagged sentences `(word, tag)` extracted from preterminal tree nodes.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn tagged_sents(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<(String, String)>>> {
        Ok(self
            .parsed_sents(fileids)?
            .iter()
            .map(extract_tree_pos_tags)
            .filter(|sent| !sent.is_empty())
            .collect())
    }

    /// Return POS-tagged sentences with tags transformed by `tag_mapper`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn tagged_sents_mapped<F>(
        &self,
        fileids: Option<&[&str]>,
        mut tag_mapper: F,
    ) -> Result<Vec<Vec<(String, String)>>>
    where
        F: FnMut(&str) -> String,
    {
        Ok(self
            .tagged_sents(fileids)?
            .into_iter()
            .map(|sent| sent.into_iter().map(|(w, t)| (w, tag_mapper(&t))).collect())
            .collect())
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

    /// Return untagged sentences (leaf sequences of parsed trees).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn sents(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<String>>> {
        Ok(self
            .parsed_sents(fileids)?
            .into_iter()
            .map(|tree| tree.leaves().into_iter().cloned().collect::<Vec<String>>())
            .filter(|sent| !sent.is_empty())
            .collect())
    }

    /// Return flat list of leaf words across `fileids`.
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
}

impl CorpusReader for BracketParseCorpusReader {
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

// DD:DQ-76 — Compose BracketParseCorpusReader with CategoryMap instead of multiple inheritance.
// DD:DQ-79 — Categorized bracket-parse corpus reader (for example, full PTB).
/// Categorized bracket-parse corpus reader composing [`BracketParseCorpusReader`] with [`CategoryMap`].
#[derive(Debug, Clone)]
pub struct CategorizedBracketParseCorpusReader {
    inner: BracketParseCorpusReader,
    categories: CategoryMap,
}

impl CategorizedBracketParseCorpusReader {
    /// Construct a categorized bracket-parse corpus reader with default options.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn new(
        root: CorpusRoot,
        fileids: FileIdSpec,
        category_source: CategorySource,
    ) -> Result<Self> {
        Self::with_options(
            root,
            fileids,
            category_source,
            BracketParseOptions::default(),
        )
    }

    /// Construct a categorized bracket-parse corpus reader with explicit [`BracketParseOptions`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if resource lookup, sandbox validation, decoding, or configured
    /// corpus limits fail.
    pub fn with_options(
        root: CorpusRoot,
        fileids: FileIdSpec,
        category_source: CategorySource,
        options: BracketParseOptions,
    ) -> Result<Self> {
        let inner = BracketParseCorpusReader::with_options(root, fileids, options)?;
        let categories = CategoryMap::build(&inner.base, &category_source)?;
        Ok(Self { inner, categories })
    }

    /// Return parsed sentence trees matching `filter`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn parsed_sents(&self, filter: CorpusFilter<'_>) -> Result<Vec<Tree<String, String>>> {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.parsed_sents(Some(&refs))
    }

    /// Return POS-tagged sentences matching `filter`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn tagged_sents(&self, filter: CorpusFilter<'_>) -> Result<Vec<Vec<(String, String)>>> {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.tagged_sents(Some(&refs))
    }

    /// Return POS-tagged words matching `filter`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn tagged_words(&self, filter: CorpusFilter<'_>) -> Result<Vec<(String, String)>> {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.tagged_words(Some(&refs))
    }

    /// Return untagged sentences matching `filter`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn sents(&self, filter: CorpusFilter<'_>) -> Result<Vec<Vec<String>>> {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.sents(Some(&refs))
    }

    /// Return untagged words matching `filter`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn words(&self, filter: CorpusFilter<'_>) -> Result<Vec<String>> {
        let ids = self.resolve_filter(filter)?;
        let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        self.inner.words(Some(&refs))
    }
}

impl CorpusReader for CategorizedBracketParseCorpusReader {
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

impl CategorizedCorpusReader for CategorizedBracketParseCorpusReader {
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
