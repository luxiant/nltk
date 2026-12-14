//! CoNLL tabular corpus readers (`ConllColumn`, `ConllCorpusReader`, `ConllChunkCorpusReader`).

use std::collections::BTreeMap;

use nltk_resf_core::tree::{Tree, TreeNode};
use nltk_resf_infra::{NltkError, Result};

use crate::encoding::{CorpusEncoding, EncodingSpec};
use crate::limits::CorpusLimits;
use crate::reader::api::{CorpusBase, CorpusReader, CorpusRoot, FileIdSpec};
use crate::reader::util::{CorpusView, split_blankline_blocks};

/// Shallow chunk tree produced from CoNLL IOB columns, with `(word, pos)` leaves.
pub type ConllChunkTree = Tree<String, (String, String)>;

/// Top-level chunk node from CoNLL chunked corpora.
pub type ConllChunkNode = TreeNode<String, (String, String)>;

/// Single `(word, pos, iob)` tuple from CoNLL corpora.
pub type IobToken = (String, String, String);

/// Semantic role span `((start_word_idx, end_word_idx), role_label)`.
pub type SrlSpan = ((usize, usize), String);

// DD:DQ-16 — Mark extensible public enums as #[non_exhaustive].
// DD:DQ-78 — Represent CoNLL column schemas as a strongly typed enum.
/// Column semantic type in a CoNLL tabular corpus.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ConllColumn {
    /// Surface word column (`"words"`).
    Words,
    /// Part-of-speech tag column (`"pos"`).
    Pos,
    /// Constituency parse tree fragment column (`"tree"`).
    Tree,
    /// IOB chunk or named-entity tag column (`"chunk"`).
    Chunk,
    /// Named-entity column (`"ne"`).
    Ne,
    /// Semantic role labeling predicate / argument column (`"srl"`).
    Srl,
    /// Ignored column (`"ignore"`).
    Ignore,
}

impl ConllColumn {
    /// Canonical lowercase name of this column type.
    pub fn name(self) -> &'static str {
        match self {
            Self::Words => "words",
            Self::Pos => "pos",
            Self::Tree => "tree",
            Self::Chunk => "chunk",
            Self::Ne => "ne",
            Self::Srl => "srl",
            Self::Ignore => "ignore",
        }
    }
}

// DD:DQ-16 — Provide Default and builder-style setters on public configuration types.
/// Options configuring [`ConllCorpusReader`] and [`ConllChunkCorpusReader`].
#[derive(Debug, Clone)]
pub struct ConllOptions {
    /// Optional whitelist of chunk types included in chunk trees (`None` keeps all chunk types).
    pub chunk_types: Option<Vec<String>>,
    /// Root node label used when building chunk trees (default `"S"`).
    pub root_label: String,
    /// Whether `srl_spans` expects a roleset column immediately before the predicate column.
    pub srl_includes_roleset: bool,
    /// Optional explicit column separator (`None` splits on ASCII/Unicode whitespace).
    pub separator: Option<String>,
    /// Character encoding specification.
    pub encoding: EncodingSpec,
    /// Resource ceilings.
    pub limits: CorpusLimits,
}

impl Default for ConllOptions {
    fn default() -> Self {
        Self {
            chunk_types: None,
            root_label: "S".to_owned(),
            srl_includes_roleset: true,
            separator: None,
            encoding: EncodingSpec::default(),
            limits: CorpusLimits::default(),
        }
    }
}

impl ConllOptions {
    /// Create default [`ConllOptions`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Restrict constructed chunk trees to the specified chunk types.
    pub fn with_chunk_types<I, S>(mut self, types: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.chunk_types = Some(types.into_iter().map(Into::into).collect());
        self
    }

    /// Override the root label used for chunk trees (default `"S"`).
    pub fn with_root_label(mut self, root_label: impl Into<String>) -> Self {
        self.root_label = root_label.into();
        self
    }

    /// Set whether SRL tables include a roleset column before the predicate column.
    pub fn with_srl_includes_roleset(mut self, includes_roleset: bool) -> Self {
        self.srl_includes_roleset = includes_roleset;
        self
    }

    /// Set an explicit column separator string (such as `"\t"`).
    pub fn with_separator(mut self, sep: impl Into<String>) -> Self {
        self.separator = Some(sep.into());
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

// DD:DQ-78 — Thread-safe CoNLL tabular corpus reader with strict IOB/parse/SRL validation.
/// Reader for CoNLL-style whitespace- or delimiter-separated tabular corpora.
#[derive(Debug, Clone)]
pub struct ConllCorpusReader {
    base: CorpusBase,
    colmap: BTreeMap<ConllColumn, usize>,
    chunk_types: Option<Vec<String>>,
    root_label: String,
    srl_includes_roleset: bool,
    separator: Option<String>,
}

impl ConllCorpusReader {
    /// Construct a [`ConllCorpusReader`] with default [`ConllOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(root: CorpusRoot, fileids: FileIdSpec, columntypes: &[ConllColumn]) -> Result<Self> {
        Self::with_options(root, fileids, columntypes, ConllOptions::default())
    }

    /// Construct a [`ConllCorpusReader`] with explicit [`ConllOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_options(
        root: CorpusRoot,
        fileids: FileIdSpec,
        columntypes: &[ConllColumn],
        options: ConllOptions,
    ) -> Result<Self> {
        if columntypes.is_empty() {
            return Err(NltkError::invalid_argument(
                "columntypes",
                "CoNLL corpus must define at least one column type",
            ));
        }
        let mut colmap = BTreeMap::new();
        for (idx, &col) in columntypes.iter().enumerate() {
            if col != ConllColumn::Ignore {
                colmap.insert(col, idx);
            }
        }
        let base = CorpusBase::new(root, fileids, options.encoding, options.limits)?;
        Ok(Self {
            base,
            colmap,
            chunk_types: options.chunk_types,
            root_label: options.root_label,
            srl_includes_roleset: options.srl_includes_roleset,
            separator: options.separator,
        })
    }

    fn require_col(&self, col: ConllColumn) -> Result<usize> {
        self.colmap.get(&col).copied().ok_or_else(|| {
            NltkError::domain(
                "corpus",
                format!("CoNLL corpus does not define a `{}` column", col.name()),
            )
        })
    }

    fn read_grids(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<Vec<String>>>> {
        let ids = self.base.resolve_fileids(fileids)?;
        let words_col = self.colmap.get(&ConllColumn::Words).copied().unwrap_or(0);
        let mut grids = Vec::new();

        for fid in &ids {
            let text = self.base.read_file_text(fid)?;
            let blocks = split_blankline_blocks(&text, self.base.limits())?;
            for block in blocks {
                let trimmed = block.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let mut grid: Vec<Vec<String>> = trimmed
                    .lines()
                    .filter(|line| !line.trim().is_empty())
                    .map(|line| match &self.separator {
                        Some(sep) => line.split(sep.as_str()).map(ToOwned::to_owned).collect(),
                        None => line.split_whitespace().map(ToOwned::to_owned).collect(),
                    })
                    .collect();

                if grid.is_empty() {
                    continue;
                }

                // Discard leading -DOCSTART- marker row (matches upstream CoNLL-2002 ned.* parity).
                if grid[0].get(words_col).map(String::as_str) == Some("-DOCSTART-") {
                    grid.remove(0);
                }
                if grid.is_empty() {
                    continue;
                }

                let expected_cols = grid[0].len();
                for (row_idx, row) in grid.iter().enumerate() {
                    if row.len() != expected_cols {
                        return Err(NltkError::domain(
                            "corpus",
                            format!(
                                "inconsistent CoNLL column count in `{fid}` row {}: expected {expected_cols}, found {}",
                                row_idx + 1,
                                row.len()
                            ),
                        ));
                    }
                }
                grids.push(grid);
            }
        }
        Ok(grids)
    }

    fn get_column(grid: &[Vec<String>], col_idx: usize) -> Result<Vec<&str>> {
        let mut out = Vec::with_capacity(grid.len());
        for row in grid {
            let val = row.get(col_idx).ok_or_else(|| {
                NltkError::domain(
                    "corpus",
                    format!(
                        "CoNLL row has {} columns, missing column index {col_idx}",
                        row.len()
                    ),
                )
            })?;
            out.push(val.as_str());
        }
        Ok(out)
    }

    /// Return tokenized sentences from the `Words` column.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn sents(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<String>>> {
        let words_col = self.require_col(ConllColumn::Words)?;
        let grids = self.read_grids(fileids)?;
        let mut out = Vec::with_capacity(grids.len());
        for grid in &grids {
            let words = Self::get_column(grid, words_col)?;
            out.push(words.into_iter().map(ToOwned::to_owned).collect());
        }
        Ok(out)
    }

    /// Return all words across the corpus.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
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
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn words_view(&self, fileids: Option<&[&str]>) -> Result<CorpusView<String>> {
        Ok(CorpusView::from_vec(self.words(fileids)?))
    }

    /// Return POS-tagged sentences `(word, pos)`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn tagged_sents(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<(String, String)>>> {
        let words_col = self.require_col(ConllColumn::Words)?;
        let pos_col = self.require_col(ConllColumn::Pos)?;
        let grids = self.read_grids(fileids)?;
        let mut out = Vec::with_capacity(grids.len());
        for grid in &grids {
            let words = Self::get_column(grid, words_col)?;
            let tags = Self::get_column(grid, pos_col)?;
            let sent = words
                .into_iter()
                .zip(tags)
                .map(|(w, t)| (w.to_owned(), t.to_owned()))
                .collect();
            out.push(sent);
        }
        Ok(out)
    }

    /// Return POS-tagged sentences with tags transformed by caller-supplied `tag_mapper`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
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

    /// Return POS-tagged words.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn tagged_words(&self, fileids: Option<&[&str]>) -> Result<Vec<(String, String)>> {
        let mut out = Vec::new();
        for sent in self.tagged_sents(fileids)? {
            out.extend(sent);
        }
        Ok(out)
    }

    /// Return POS-tagged words with tags transformed by caller-supplied `tag_mapper`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn tagged_words_mapped<F>(
        &self,
        fileids: Option<&[&str]>,
        mut tag_mapper: F,
    ) -> Result<Vec<(String, String)>>
    where
        F: FnMut(&str) -> String,
    {
        Ok(self
            .tagged_words(fileids)?
            .into_iter()
            .map(|(w, t)| (w, tag_mapper(&t)))
            .collect())
    }

    /// Return sentences of `(word, pos, iob)` triples.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn iob_sents(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<IobToken>>> {
        let words_col = self.require_col(ConllColumn::Words)?;
        let pos_col = self.require_col(ConllColumn::Pos)?;
        let chunk_col = self.require_col(ConllColumn::Chunk)?;
        let grids = self.read_grids(fileids)?;
        let mut out = Vec::with_capacity(grids.len());
        for grid in &grids {
            let words = Self::get_column(grid, words_col)?;
            let pos = Self::get_column(grid, pos_col)?;
            let chunks = Self::get_column(grid, chunk_col)?;
            let sent = words
                .into_iter()
                .zip(pos)
                .zip(chunks)
                .map(|((w, p), c)| (w.to_owned(), p.to_owned(), c.to_owned()))
                .collect();
            out.push(sent);
        }
        Ok(out)
    }

    /// Return flat list of `(word, pos, iob)` triples.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn iob_words(&self, fileids: Option<&[&str]>) -> Result<Vec<IobToken>> {
        let mut out = Vec::new();
        for sent in self.iob_sents(fileids)? {
            out.extend(sent);
        }
        Ok(out)
    }

    /// Return shallow chunk trees per sentence, filtering chunk types by `chunk_types` (or the
    /// reader's configured chunk types when `None`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn chunked_sents(
        &self,
        fileids: Option<&[&str]>,
        chunk_types: Option<&[&str]>,
    ) -> Result<Vec<ConllChunkTree>> {
        let words_col = self.require_col(ConllColumn::Words)?;
        let pos_col = self.require_col(ConllColumn::Pos)?;
        let chunk_col = self.require_col(ConllColumn::Chunk)?;

        let allowed: Option<Vec<&str>> = match chunk_types {
            Some(types) => Some(types.to_vec()),
            None => self
                .chunk_types
                .as_ref()
                .map(|v| v.iter().map(String::as_str).collect()),
        };

        let grids = self.read_grids(fileids)?;
        let mut out = Vec::with_capacity(grids.len());
        for grid in &grids {
            let words = Self::get_column(grid, words_col)?;
            let pos = Self::get_column(grid, pos_col)?;
            let chunks = Self::get_column(grid, chunk_col)?;
            let tree = build_conll_chunk_tree(
                &self.root_label,
                &words,
                &pos,
                &chunks,
                allowed.as_deref(),
            )?;
            out.push(tree);
        }
        Ok(out)
    }

    /// Return flat top-level chunk nodes (chunks and unchunked `(word, pos)` leaves).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn chunked_words(
        &self,
        fileids: Option<&[&str]>,
        chunk_types: Option<&[&str]>,
    ) -> Result<Vec<ConllChunkNode>> {
        let mut out = Vec::new();
        for tree in self.chunked_sents(fileids, chunk_types)? {
            out.extend(tree.children().iter().cloned());
        }
        Ok(out)
    }

    /// Parse constituency trees from `Words`, `Pos`, and `Tree` columns using `nltk-core`'s
    /// non-recursive bracket parser under `limits.tree_config`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn parsed_sents(&self, fileids: Option<&[&str]>) -> Result<Vec<Tree<String, String>>> {
        let words_col = self.require_col(ConllColumn::Words)?;
        let pos_col = self.require_col(ConllColumn::Pos)?;
        let tree_col = self.require_col(ConllColumn::Tree)?;

        let grids = self.read_grids(fileids)?;
        let mut out = Vec::with_capacity(grids.len());
        for grid in &grids {
            let words = Self::get_column(grid, words_col)?;
            let pos = Self::get_column(grid, pos_col)?;
            let parse_tags = Self::get_column(grid, tree_col)?;

            let mut treestr = String::new();
            for ((w, p), parse_tag) in words.into_iter().zip(pos).zip(parse_tags) {
                let word = escape_conll_paren(w);
                let pos_tag = escape_conll_paren(p);
                let parts: Vec<&str> = parse_tag.split('*').collect();
                if parts.len() != 2 {
                    return Err(NltkError::domain(
                        "corpus",
                        format!(
                            "malformed parse tag `{parse_tag}`: expected exactly one `*` placeholder"
                        ),
                    ));
                }
                let left = parts[0];
                let right_close_count = parts[1].bytes().filter(|&b| b == b')').count();
                treestr.push_str(left);
                treestr.push_str(" (");
                treestr.push_str(pos_tag);
                treestr.push(' ');
                treestr.push_str(word);
                treestr.push_str(") ");
                for _ in 0..right_close_count {
                    treestr.push(')');
                }
            }

            let parsed =
                match Tree::from_string_with_config(&treestr, &self.base.limits().tree_config) {
                    Ok(tree) => tree,
                    Err(_) => {
                        let wrapped = format!("({} {})", self.root_label, treestr);
                        Tree::from_string_with_config(&wrapped, &self.base.limits().tree_config)?
                    }
                };
            out.push(parsed);
        }
        Ok(out)
    }

    /// Extract semantic role spans per sentence from the `Srl` columns.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn srl_spans(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<Vec<SrlSpan>>>> {
        let srl_col = self.require_col(ConllColumn::Srl)?;
        let grids = self.read_grids(fileids)?;
        let mut all_sents = Vec::with_capacity(grids.len());

        for grid in &grids {
            let (pred_col, start_col) = if self.srl_includes_roleset {
                (srl_col + 1, srl_col + 2)
            } else {
                (srl_col, srl_col + 1)
            };
            let predicates = Self::get_column(grid, pred_col)?;
            let num_preds = predicates.iter().filter(|&&p| p != "-").count();
            let mut spanlists = Vec::with_capacity(num_preds);

            for pred_idx in 0..num_preds {
                let col = Self::get_column(grid, start_col + pred_idx)?;
                let mut spanlist = Vec::new();
                let mut stack: Vec<(String, usize)> = Vec::new();
                for (wordnum, srl_tag) in col.into_iter().enumerate() {
                    let parts: Vec<&str> = srl_tag.split('*').collect();
                    if parts.len() != 2 {
                        return Err(NltkError::domain(
                            "corpus",
                            format!(
                                "malformed SRL tag `{srl_tag}`: expected exactly one `*` placeholder"
                            ),
                        ));
                    }
                    for tag in parts[0].split('(') {
                        if !tag.is_empty() {
                            stack.push((tag.to_owned(), wordnum));
                        }
                    }
                    let close_count = parts[1].bytes().filter(|&b| b == b')').count();
                    for _ in 0..close_count {
                        let Some((tag, start)) = stack.pop() else {
                            return Err(NltkError::domain(
                                "corpus",
                                format!("unbalanced closing `)` in SRL tag `{srl_tag}`"),
                            ));
                        };
                        spanlist.push(((start, wordnum + 1), tag));
                    }
                }
                if !stack.is_empty() {
                    return Err(NltkError::domain(
                        "corpus",
                        "unclosed SRL span at end of sentence",
                    ));
                }
                spanlists.push(spanlist);
            }
            all_sents.push(spanlists);
        }
        Ok(all_sents)
    }
}

fn escape_conll_paren(s: &str) -> &str {
    match s {
        "(" => "-LRB-",
        ")" => "-RRB-",
        other => other,
    }
}

fn build_conll_chunk_tree(
    root_label: &str,
    words: &[&str],
    pos_tags: &[&str],
    chunk_tags: &[&str],
    chunk_types: Option<&[&str]>,
) -> Result<ConllChunkTree> {
    let mut root_children: Vec<ConllChunkNode> = Vec::new();
    let mut open_chunk: Option<(String, Vec<ConllChunkNode>)> = None;

    for ((&word, &pos), &chunk_tag) in words.iter().zip(pos_tags).zip(chunk_tags) {
        let (mut state, chunk_type) = if chunk_tag == "O" {
            ("O", "")
        } else {
            let Some((st, ty)) = chunk_tag.split_once('-') else {
                return Err(NltkError::domain(
                    "corpus",
                    format!("malformed chunk tag `{chunk_tag}`: expected `O` or `<B|I>-<type>`"),
                ));
            };
            if (st != "B" && st != "I") || ty.is_empty() {
                return Err(NltkError::domain(
                    "corpus",
                    format!("malformed chunk tag `{chunk_tag}`: expected `O` or `<B|I>-<type>`"),
                ));
            }
            (st, ty)
        };

        if let Some(allowed) = chunk_types
            && !allowed.contains(&chunk_type)
        {
            state = "O";
        }

        // Treat a mismatching `I` like a `B`.
        if state == "I" {
            let matches_open = open_chunk
                .as_ref()
                .is_some_and(|(label, _)| label == chunk_type);
            if !matches_open {
                state = "B";
            }
        }

        if matches!(state, "B" | "O")
            && let Some((label, children)) = open_chunk.take()
        {
            root_children.push(TreeNode::Node(Tree::new(label, children)));
        }

        if state == "B" {
            open_chunk = Some((chunk_type.to_owned(), Vec::new()));
        }

        let leaf = TreeNode::Leaf((word.to_owned(), pos.to_owned()));
        if let Some((_, ref mut children)) = open_chunk {
            children.push(leaf);
        } else {
            root_children.push(leaf);
        }
    }

    if let Some((label, children)) = open_chunk.take() {
        root_children.push(TreeNode::Node(Tree::new(label, children)));
    }

    Ok(Tree::new(root_label.to_owned(), root_children))
}

impl CorpusReader for ConllCorpusReader {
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

// DD:DQ-78 — Provide ConllChunkCorpusReader preconfigured with (Words, Pos, Chunk) columns.
/// Convenience CoNLL corpus reader for three-column `(words, pos, chunk)` chunking corpora
/// such as `conll2000` and `conll2002`.
#[derive(Debug, Clone)]
pub struct ConllChunkCorpusReader {
    inner: ConllCorpusReader,
}

impl ConllChunkCorpusReader {
    /// Construct a [`ConllChunkCorpusReader`] with default options and specified `chunk_types`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new<I, S>(root: CorpusRoot, fileids: FileIdSpec, chunk_types: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let opts = ConllOptions::default().with_chunk_types(chunk_types);
        Self::with_options(root, fileids, opts)
    }

    /// Construct a [`ConllChunkCorpusReader`] with explicit [`ConllOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_options(
        root: CorpusRoot,
        fileids: FileIdSpec,
        options: ConllOptions,
    ) -> Result<Self> {
        let inner = ConllCorpusReader::with_options(
            root,
            fileids,
            &[ConllColumn::Words, ConllColumn::Pos, ConllColumn::Chunk],
            options,
        )?;
        Ok(Self { inner })
    }

    /// Return all words across the corpus.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn words(&self, fileids: Option<&[&str]>) -> Result<Vec<String>> {
        self.inner.words(fileids)
    }

    /// Return tokenized sentences.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn sents(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<String>>> {
        self.inner.sents(fileids)
    }

    /// Return POS-tagged words.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn tagged_words(&self, fileids: Option<&[&str]>) -> Result<Vec<(String, String)>> {
        self.inner.tagged_words(fileids)
    }

    /// Return POS-tagged sentences.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn tagged_sents(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<(String, String)>>> {
        self.inner.tagged_sents(fileids)
    }

    /// Return `(word, pos, iob)` triples.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn iob_words(&self, fileids: Option<&[&str]>) -> Result<Vec<IobToken>> {
        self.inner.iob_words(fileids)
    }

    /// Return sentences of `(word, pos, iob)` triples.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn iob_sents(&self, fileids: Option<&[&str]>) -> Result<Vec<Vec<IobToken>>> {
        self.inner.iob_sents(fileids)
    }

    /// Return shallow chunk trees per sentence.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn chunked_sents(
        &self,
        fileids: Option<&[&str]>,
        chunk_types: Option<&[&str]>,
    ) -> Result<Vec<ConllChunkTree>> {
        self.inner.chunked_sents(fileids, chunk_types)
    }

    /// Return top-level chunk nodes across sentences.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn chunked_words(
        &self,
        fileids: Option<&[&str]>,
        chunk_types: Option<&[&str]>,
    ) -> Result<Vec<ConllChunkNode>> {
        self.inner.chunked_words(fileids, chunk_types)
    }
}

impl CorpusReader for ConllChunkCorpusReader {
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
