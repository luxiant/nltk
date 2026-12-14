//! Chunk evaluation (`ChunkScore`, `accuracy`) and format converters (`tree2conlltags`,
//! `conlltags2tree`, `conllstr2tree`, `tree2conllstr`, `tagstr2tree`, `ieerstr2tree`).

use std::collections::BTreeSet;
use std::fmt;

use nltk_resf_core::tree::{ImmutableTree, Tree, TreeNode};
use nltk_resf_infra::redos::{BoundedRegex, RedosLimits};
use nltk_resf_infra::{NltkError, Result};
use nltk_resf_nlp::tag::util::str2tuple;
use nltk_resf_text::metrics::scores::accuracy as sequence_accuracy;

use crate::chunk::api::{ChunkNode, ChunkParserI, ChunkTree};

/// Default chunk types recognized by CoNLL chunk readers (`["NP", "PP", "VP"]`).
pub const DEFAULT_CONLL_CHUNK_TYPES: &[&str] = &["NP", "PP", "VP"];

/// Default root node label used by chunk format converters (`"S"`).
pub const DEFAULT_CHUNK_ROOT_LABEL: &str = "S";

/// Default chunk label used by [`tagstr2tree`] (`"NP"`).
pub const DEFAULT_TAGSTR_CHUNK_LABEL: &str = "NP";

/// Default word/tag separator used by [`tagstr2tree`] (`"/"`).
pub const DEFAULT_TAGSTR_SEP: &str = "/";

/// Default chunk label filter regex used by [`ChunkScore`] (`".*"`).
pub const DEFAULT_CHUNK_LABEL_PATTERN: &str = ".*";

/// Default F-measure precision/recall balance parameter (`0.5`, i.e., F1).
pub const DEFAULT_CHUNK_F_ALPHA: f64 = 0.5;

fn chunk_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("chunk", msg)
}

// DD:F-1 — Preserve Python NLTK chunk.util.accuracy over flattened gold chunk trees.
// DD:DQ-123 — Compute token-level IOB accuracy via nltk_text::metrics::accuracy.
/// Score token-level IOB accuracy of `chunker` against `gold` chunk trees.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn accuracy<P: ChunkParserI + ?Sized>(chunker: &P, gold: &[ChunkTree]) -> Result<f64> {
    let mut gold_tags: Vec<(String, String, String)> = Vec::new();
    let mut test_tags: Vec<(String, String, String)> = Vec::new();
    for gold_tree in gold {
        let leaves: Vec<(String, String)> = gold_tree.leaves().into_iter().cloned().collect();
        let test_tree = chunker.parse(&leaves)?;
        gold_tags.extend(tree2conlltags(gold_tree)?);
        test_tags.extend(tree2conlltags(&test_tree)?);
    }
    if gold_tags.is_empty() && test_tags.is_empty() {
        return Ok(1.0);
    }
    sequence_accuracy(&gold_tags, &test_tags)
}

type ScoredChunkSet = BTreeSet<((usize, usize), ImmutableTree<String, (String, String)>)>;

// DD:F-3 — Use BTreeSet for deterministic missed/incorrect/correct/guessed chunk ordering.
// DD:DQ-123 — Implement ChunkScore with BoundedRegex chunk_label filtering and IOB accuracy.
/// Deterministic evaluation accumulator for [`ChunkParserI`] outputs.
#[derive(Debug, Clone)]
pub struct ChunkScore {
    correct: ScoredChunkSet,
    guessed: ScoredChunkSet,
    chunk_label_rx: Option<BoundedRegex>,
    sentence_count: usize,
    tags_correct: usize,
    tags_total: usize,
}

impl Default for ChunkScore {
    fn default() -> Self {
        Self::new()
    }
}

impl ChunkScore {
    /// Construct a new [`ChunkScore`] comparing all chunk labels (`".*"`).
    pub fn new() -> Self {
        Self {
            correct: BTreeSet::new(),
            guessed: BTreeSet::new(),
            chunk_label_rx: None,
            sentence_count: 0,
            tags_correct: 0,
            tags_total: 0,
        }
    }

    /// Construct a [`ChunkScore`] that only compares chunks whose label matches `chunk_label`.
    ///
    /// Anchors `chunk_label` at the start of the label string to match upstream Python `re.match`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn with_chunk_label(chunk_label: &str, limits: RedosLimits) -> Result<Self> {
        let anchored = format!("\\A(?:{chunk_label})");
        let rx = BoundedRegex::new(&anchored, limits)?;
        Ok(Self {
            correct: BTreeSet::new(),
            guessed: BTreeSet::new(),
            chunk_label_rx: Some(rx),
            sentence_count: 0,
            tags_correct: 0,
            tags_total: 0,
        })
    }

    /// Accumulate a `(correct, guessed)` pair of chunk trees for one sentence.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn score(&mut self, correct: &ChunkTree, guessed: &ChunkTree) -> Result<()> {
        extract_chunksets(
            correct,
            self.sentence_count,
            self.chunk_label_rx.as_ref(),
            &mut self.correct,
        )?;
        extract_chunksets(
            guessed,
            self.sentence_count,
            self.chunk_label_rx.as_ref(),
            &mut self.guessed,
        )?;
        self.sentence_count += 1;

        // Track per-token IOB accuracy when both trees are shallow (matching upstream behavior
        // for nested chunk trees where tree2conlltags cannot represent deeper nesting).
        if let (Ok(correct_tags), Ok(guessed_tags)) =
            (tree2conlltags(correct), tree2conlltags(guessed))
        {
            self.tags_total += correct_tags.len();
            self.tags_correct += guessed_tags
                .iter()
                .zip(correct_tags.iter())
                .filter(|(g, c)| g == c)
                .count();
        }
        Ok(())
    }

    /// Return overall token-level IOB accuracy (`1.0` when no shallow tokens were scored).
    pub fn accuracy(&self) -> f64 {
        if self.tags_total == 0 {
            1.0
        } else {
            self.tags_correct as f64 / self.tags_total as f64
        }
    }

    /// Return overall chunk precision (`0.0` when no chunks were guessed).
    pub fn precision(&self) -> f64 {
        let tp = self.tp_count();
        let div = self.guessed.len();
        if div == 0 {
            0.0
        } else {
            tp as f64 / div as f64
        }
    }

    /// Return overall chunk recall (`0.0` when no gold chunks exist).
    pub fn recall(&self) -> f64 {
        let tp = self.tp_count();
        let div = self.correct.len();
        if div == 0 {
            0.0
        } else {
            tp as f64 / div as f64
        }
    }

    /// Return weighted F-measure for `alpha` in `[0.0, 1.0]` (`0.5` is F1).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn f_measure(&self, alpha: f64) -> Result<f64> {
        if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
            return Err(NltkError::invalid_argument(
                "alpha",
                format!("f_measure alpha must be finite and in [0.0, 1.0], got {alpha}"),
            ));
        }
        let p = self.precision();
        let r = self.recall();
        if p == 0.0 || r == 0.0 {
            return Ok(0.0);
        }
        Ok(1.0 / (alpha / p + (1.0 - alpha) / r))
    }

    /// Return unweighted F1 score (`alpha = 0.5`).
    pub fn f1(&self) -> f64 {
        let p = self.precision();
        let r = self.recall();
        if p == 0.0 || r == 0.0 {
            0.0
        } else {
            2.0 * p * r / (p + r)
        }
    }

    /// Return chunks present in the gold trees but missed by the parser, in deterministic order.
    pub fn missed(&self) -> Vec<ImmutableTree<String, (String, String)>> {
        self.correct
            .difference(&self.guessed)
            .map(|(_, t)| t.clone())
            .collect()
    }

    /// Return chunks emitted by the parser that do not match any gold chunk, in deterministic order.
    pub fn incorrect(&self) -> Vec<ImmutableTree<String, (String, String)>> {
        self.guessed
            .difference(&self.correct)
            .map(|(_, t)| t.clone())
            .collect()
    }

    /// Return all gold chunks recorded so far, in deterministic order.
    pub fn correct(&self) -> Vec<ImmutableTree<String, (String, String)>> {
        self.correct.iter().map(|(_, t)| t.clone()).collect()
    }

    /// Return all guessed chunks recorded so far, in deterministic order.
    pub fn guessed(&self) -> Vec<ImmutableTree<String, (String, String)>> {
        self.guessed.iter().map(|(_, t)| t.clone()).collect()
    }

    /// Return total number of gold chunks (`TP + FN`).
    pub fn len(&self) -> usize {
        self.correct.len()
    }

    /// Return `true` if no gold chunks have been scored.
    pub fn is_empty(&self) -> bool {
        self.correct.is_empty()
    }

    fn tp_count(&self) -> usize {
        self.guessed.intersection(&self.correct).count()
    }
}

impl fmt::Display for ChunkScore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ChunkParse score:\n    IOB Accuracy: {:5.1}%\n    Precision:    {:5.1}%\n    Recall:       {:5.1}%\n    F-Measure:    {:5.1}%",
            self.accuracy() * 100.0,
            self.precision() * 100.0,
            self.recall() * 100.0,
            self.f1() * 100.0,
        )
    }
}

fn extract_chunksets(
    tree: &ChunkTree,
    sent_idx: usize,
    chunk_label_rx: Option<&BoundedRegex>,
    dest: &mut ScoredChunkSet,
) -> Result<()> {
    let mut pos = 0usize;
    for child in tree.children() {
        match child {
            TreeNode::Node(sub) => {
                let matches = match chunk_label_rx {
                    Some(rx) => rx.is_match(sub.label())?,
                    None => true,
                };
                if matches {
                    dest.insert(((sent_idx, pos), sub.clone().freeze()));
                }
                pos += sub.leaves().len();
            }
            TreeNode::Leaf(_) => {
                pos += 1;
            }
        }
    }
    Ok(())
}

// DD:DQ-123 — Convert a shallow ChunkTree into CoNLL (word, pos, IOB) triples.
/// Convert a shallow [`ChunkTree`] to a sequence of `(word, pos, iob_tag)` triples.
///
/// Rejects trees nested deeper than one chunk level below the root.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
pub fn tree2conlltags(tree: &ChunkTree) -> Result<Vec<(String, String, String)>> {
    let mut tags = Vec::new();
    for child in tree.children() {
        match child {
            TreeNode::Node(sub) => {
                let category = sub.label();
                let mut prefix = "B-";
                for contents in sub.children() {
                    match contents {
                        TreeNode::Node(_) => {
                            return Err(chunk_err(
                                "tree is too deeply nested to be converted to CoNLL IOB tags",
                            ));
                        }
                        TreeNode::Leaf((word, pos)) => {
                            tags.push((word.clone(), pos.clone(), format!("{prefix}{category}")));
                            prefix = "I-";
                        }
                    }
                }
            }
            TreeNode::Leaf((word, pos)) => {
                tags.push((word.clone(), pos.clone(), "O".to_owned()));
            }
        }
    }
    Ok(tags)
}

// DD:DQ-123 — Convert CoNLL IOB triples into a shallow ChunkTree with chunk_types filtering and strict mode.
/// Convert `(word, pos, iob_tag)` triples into a shallow [`ChunkTree`].
///
/// When `chunk_types` is `Some(allowed)`, any chunk tag whose category is not in `allowed` is
/// treated as `"O"`. When `strict` is `false`, a stray `"I-X"` tag without a matching preceding
/// chunk is promoted to `"B-X"`; when `strict` is `true`, it returns an error.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
pub fn conlltags2tree(
    sentence: &[(String, String, String)],
    chunk_types: Option<&[&str]>,
    root_label: &str,
    strict: bool,
) -> Result<ChunkTree> {
    let opt_refs: Vec<(&str, &str, Option<&str>)> = sentence
        .iter()
        .map(|(w, p, c)| (w.as_str(), p.as_str(), Some(c.as_str())))
        .collect();
    conlltags2tree_impl(&opt_refs, chunk_types, root_label, strict)
}

/// Variant of [`conlltags2tree`] accepting optional IOB tags (`None` is treated as `"O"` when
/// `strict == false` and rejected when `strict == true`).
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
pub fn conlltags2tree_opt(
    sentence: &[(String, String, Option<String>)],
    chunk_types: Option<&[&str]>,
    root_label: &str,
    strict: bool,
) -> Result<ChunkTree> {
    let opt_refs: Vec<(&str, &str, Option<&str>)> = sentence
        .iter()
        .map(|(w, p, c)| (w.as_str(), p.as_str(), c.as_deref()))
        .collect();
    conlltags2tree_impl(&opt_refs, chunk_types, root_label, strict)
}

fn conlltags2tree_impl(
    sentence: &[(&str, &str, Option<&str>)],
    chunk_types: Option<&[&str]>,
    root_label: &str,
    strict: bool,
) -> Result<ChunkTree> {
    let mut children: Vec<ChunkNode> = Vec::new();
    for &(word, postag, chunktag) in sentence {
        let Some(raw_tag) = chunktag else {
            if strict {
                return Err(chunk_err("bad CoNLL tag sequence: missing chunk tag"));
            }
            children.push(TreeNode::Leaf((word.to_owned(), postag.to_owned())));
            continue;
        };

        if raw_tag == "O" {
            children.push(TreeNode::Leaf((word.to_owned(), postag.to_owned())));
        } else if let Some(cat) = raw_tag.strip_prefix("B-") {
            if let Some(allowed) = chunk_types
                && !allowed.contains(&cat)
            {
                children.push(TreeNode::Leaf((word.to_owned(), postag.to_owned())));
                continue;
            }
            children.push(TreeNode::Node(Tree::new(
                cat.to_owned(),
                vec![TreeNode::Leaf((word.to_owned(), postag.to_owned()))],
            )));
        } else if let Some(cat) = raw_tag.strip_prefix("I-") {
            if let Some(allowed) = chunk_types
                && !allowed.contains(&cat)
            {
                children.push(TreeNode::Leaf((word.to_owned(), postag.to_owned())));
                continue;
            }
            let can_append = match children.last() {
                Some(TreeNode::Node(prev)) => prev.label() == cat,
                _ => false,
            };
            if can_append {
                if let Some(TreeNode::Node(prev)) = children.last_mut() {
                    prev.push(TreeNode::Leaf((word.to_owned(), postag.to_owned())));
                }
            } else if strict {
                return Err(chunk_err(format!(
                    "bad CoNLL tag sequence: unexpected `{raw_tag}` without preceding `{cat}` chunk"
                )));
            } else {
                children.push(TreeNode::Node(Tree::new(
                    cat.to_owned(),
                    vec![TreeNode::Leaf((word.to_owned(), postag.to_owned()))],
                )));
            }
        } else {
            return Err(chunk_err(format!("bad CoNLL tag `{raw_tag}`")));
        }
    }
    Ok(Tree::new(root_label.to_owned(), children))
}

// DD:DQ-123 — Parse CoNLL 2000 IOB multiline text into a shallow ChunkTree.
/// Parse a CoNLL-2000 style multiline string (`word pos IOB`) into a [`ChunkTree`].
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn conllstr2tree(s: &str, chunk_types: Option<&[&str]>, root_label: &str) -> Result<ChunkTree> {
    let mut children: Vec<ChunkNode> = Vec::new();
    let mut active_chunk: Option<Tree<String, (String, String)>> = None;

    for (lineno, raw_line) in s.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let (Some(word), Some(pos), Some(iob_raw)) = (parts.next(), parts.next(), parts.next())
        else {
            return Err(chunk_err(format!(
                "invalid CoNLL chunk line {}: expected at least 3 whitespace-separated fields",
                lineno + 1
            )));
        };

        let (mut state, chunk_type) = parse_iob_field(iob_raw, lineno + 1)?;
        if let Some(allowed) = chunk_types {
            match chunk_type {
                Some(cat) if allowed.contains(&cat) => {}
                _ => state = 'O',
            }
        }

        let mismatch_i = state == 'I'
            && match (&active_chunk, chunk_type) {
                (Some(cur), Some(cat)) => cur.label() != cat,
                _ => true,
            };

        if (matches!(state, 'B' | 'O') || mismatch_i)
            && let Some(finished) = active_chunk.take()
        {
            children.push(TreeNode::Node(finished));
        }

        if state == 'B' || mismatch_i {
            let label = chunk_type.ok_or_else(|| {
                chunk_err(format!(
                    "invalid CoNLL chunk line {}: `{iob_raw}` missing chunk category",
                    lineno + 1
                ))
            })?;
            active_chunk = Some(Tree::new(label.to_owned(), Vec::new()));
        }

        let leaf = TreeNode::Leaf((word.to_owned(), pos.to_owned()));
        if let Some(ref mut cur) = active_chunk {
            cur.push(leaf);
        } else {
            children.push(leaf);
        }
    }

    if let Some(finished) = active_chunk {
        children.push(TreeNode::Node(finished));
    }

    Ok(Tree::new(root_label.to_owned(), children))
}

fn parse_iob_field(iob: &str, lineno: usize) -> Result<(char, Option<&str>)> {
    let mut chars = iob.chars();
    let Some(state) = chars.next() else {
        return Err(chunk_err(format!(
            "invalid CoNLL chunk line {lineno}: empty IOB tag"
        )));
    };
    if !matches!(state, 'I' | 'O' | 'B') {
        return Err(chunk_err(format!(
            "invalid CoNLL chunk line {lineno}: invalid IOB state `{state}`"
        )));
    }
    let rest = chars.as_str();
    let rest = rest.strip_prefix('-').unwrap_or(rest);
    let chunk_type = if rest.is_empty() { None } else { Some(rest) };
    Ok((state, chunk_type))
}

// DD:DQ-123 — Render a shallow ChunkTree into CoNLL IOB multiline text.
/// Convert a shallow [`ChunkTree`] into CoNLL IOB multiline text (`"word pos IOB"` per line).
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn tree2conllstr(tree: &ChunkTree) -> Result<String> {
    let tags = tree2conlltags(tree)?;
    let lines: Vec<String> = tags
        .into_iter()
        .map(|(w, p, c)| format!("{w} {p} {c}"))
        .collect();
    Ok(lines.join("\n"))
}

// DD:DQ-123 — Parse bracketed tagged chunk text into a ChunkTree and bridge nltk_corpus::reader::ChunkTree.
/// Parse bracketed tagged text (such as `"[ The/DT cat/NN ] sat/VBD"`) into a [`ChunkTree`].
///
/// Tokens without `sep` receive an empty POS tag (`""`).
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
pub fn tagstr2tree(s: &str, chunk_label: &str, root_label: &str, sep: &str) -> Result<ChunkTree> {
    let mut root_children: Vec<ChunkNode> = Vec::new();
    let mut active_chunk: Option<Vec<ChunkNode>> = None;

    let mut i = 0usize;
    let len = s.len();

    while i < len {
        let Some(ch) = s[i..].chars().next() else {
            break;
        };
        if ch.is_whitespace() {
            i += ch.len_utf8();
            continue;
        }
        if ch == '[' {
            if active_chunk.is_some() {
                return Err(chunk_err(format!("unexpected `[` at byte offset {i}")));
            }
            active_chunk = Some(Vec::new());
            i += 1;
        } else if ch == ']' {
            let Some(chunk_children) = active_chunk.take() else {
                return Err(chunk_err(format!("unexpected `]` at byte offset {i}")));
            };
            root_children.push(TreeNode::Node(Tree::new(
                chunk_label.to_owned(),
                chunk_children,
            )));
            i += 1;
        } else {
            let start = i;
            while i < len {
                let Some(next_ch) = s[i..].chars().next() else {
                    break;
                };
                if next_ch.is_whitespace() || next_ch == '[' || next_ch == ']' {
                    break;
                }
                i += next_ch.len_utf8();
            }
            let token = &s[start..i];
            let (word, tag_opt) = str2tuple(token, sep);
            let leaf = TreeNode::Leaf((word, tag_opt.unwrap_or_default()));
            if let Some(ref mut chunk_children) = active_chunk {
                chunk_children.push(leaf);
            } else {
                root_children.push(leaf);
            }
        }
    }

    if active_chunk.is_some() {
        return Err(chunk_err(format!("expected `]` at byte offset {len}")));
    }

    Ok(Tree::new(root_label.to_owned(), root_children))
}

/// Losslessly convert a [`nltk_resf_corpus::reader::ChunkTree`] (with `Option<String>` POS tags) into a
/// [`ChunkTree`], substituting `default_tag` when a leaf has `None`.
pub fn from_corpus_chunk_tree(
    tree: &nltk_resf_corpus::reader::ChunkTree,
    default_tag: &str,
) -> ChunkTree {
    fn convert_node(node: &nltk_resf_corpus::reader::ChunkNode, default_tag: &str) -> ChunkNode {
        match node {
            TreeNode::Node(sub) => TreeNode::Node(from_corpus_chunk_tree(sub, default_tag)),
            TreeNode::Leaf((w, t)) => {
                TreeNode::Leaf((w.clone(), t.as_deref().unwrap_or(default_tag).to_owned()))
            }
        }
    }
    let children = tree
        .children()
        .iter()
        .map(|c| convert_node(c, default_tag))
        .collect();
    Tree::new(tree.label().clone(), children)
}

/// Convert a [`ChunkTree`] back into a [`nltk_resf_corpus::reader::ChunkTree`] (`Some(tag)` leaves).
pub fn to_corpus_chunk_tree(tree: &ChunkTree) -> nltk_resf_corpus::reader::ChunkTree {
    let children = tree
        .children()
        .iter()
        .map(|node| match node {
            TreeNode::Node(sub) => TreeNode::Node(to_corpus_chunk_tree(sub)),
            TreeNode::Leaf((w, t)) => TreeNode::Leaf((w.clone(), Some(t.clone()))),
        })
        .collect();
    Tree::new(tree.label().clone(), children)
}

/// Structured IEER document returned by [`ieerstr2tree`] when the input carries `<DOC>...</DOC>`
/// metadata tags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IeerDocument {
    /// Document identifier from `<DOCNO>...</DOCNO>`, if present.
    pub docno: Option<String>,
    /// Document type from `<DOCTYPE>...</DOCTYPE>`, if present.
    pub doctype: Option<String>,
    /// Timestamp from `<DATE_TIME>...</DATE_TIME>`, if present.
    pub date_time: Option<String>,
    /// Parsed headline chunk tree from `<HEADLINE>...</HEADLINE>`, if present.
    pub headline: Option<Tree<String, String>>,
    /// Parsed body chunk tree from `<TEXT>...</TEXT>`.
    pub text: Tree<String, String>,
}

// DD:DQ-16 — Mark extensible IeerResult enum #[non_exhaustive].
// DD:DQ-123 — Statically type ieerstr2tree output as Document vs plain Tree.
/// Result of parsing an IEER named-entity string with [`ieerstr2tree`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum IeerResult {
    /// Full `<DOC>...</DOC>` document with header fields and parsed body/headline trees.
    Document(IeerDocument),
    /// Standalone IEER text fragment without a `<DOC>` wrapper.
    Tree(Tree<String, String>),
}

/// Parse an IEER named-entity annotated string into an [`IeerResult`].
///
/// Uses linear-time tag scanning (`<[^<>]{1,400}>|[^\s<]+` equivalent) to prevent CWE-407
/// quadratic re-anchoring on unclosed `<` sequences.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn ieerstr2tree(s: &str, root_label: &str) -> Result<IeerResult> {
    let trimmed = s.trim();
    if let Some(doc) = try_parse_ieer_doc(trimmed, root_label)? {
        return Ok(IeerResult::Document(doc));
    }
    let tree = ieer_read_text(s, root_label)?;
    Ok(IeerResult::Tree(tree))
}

fn try_parse_ieer_doc(s: &str, root_label: &str) -> Result<Option<IeerDocument>> {
    let Some(rest) = s.strip_prefix("<DOC>") else {
        return Ok(None);
    };
    let Some(body_end) = rest.rfind("</DOC>") else {
        return Ok(None);
    };
    let inner = &rest[..body_end];
    let Some(body_start) = inner.find("<BODY>") else {
        return Ok(None);
    };
    let Some(body_close) = inner.rfind("</BODY>") else {
        return Ok(None);
    };
    if body_close < body_start + "<BODY>".len() {
        return Ok(None);
    }

    let header = &inner[..body_start];
    let body = &inner[body_start + "<BODY>".len()..body_close];

    let docno = extract_xml_tag_text(header, "DOCNO").map(|v| v.trim().to_owned());
    let doctype = extract_xml_tag_text(header, "DOCTYPE").map(|v| v.trim().to_owned());
    let date_time = extract_xml_tag_text(header, "DATE_TIME").map(|v| v.trim().to_owned());

    let headline = match extract_xml_tag_text(body, "HEADLINE") {
        Some(h) => Some(ieer_read_text(h.trim(), root_label)?),
        None => None,
    };
    let Some(text_raw) = extract_xml_tag_text(body, "TEXT") else {
        return Ok(None);
    };
    let text = ieer_read_text(text_raw, root_label)?;

    Ok(Some(IeerDocument {
        docno,
        doctype,
        date_time,
        headline,
        text,
    }))
}

fn extract_xml_tag_text<'a>(s: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = s.find(&open)? + open.len();
    let tail = &s[start..];
    let end = tail.find(&close)?;
    Some(&tail[..end])
}

fn ieer_read_text(s: &str, root_label: &str) -> Result<Tree<String, String>> {
    let rx = BoundedRegex::new(r"<[^<>]{1,400}>|[^\s<]+", RedosLimits::default())?;
    let mut stack: Vec<Tree<String, String>> = vec![Tree::new(root_label.to_owned(), Vec::new())];

    for (start, end) in rx.find_all(s)? {
        let piece = &s[start..end];
        if piece.starts_with("<b_") {
            let chunk_type = extract_ieer_type_attr(piece).ok_or_else(|| {
                chunk_err(format!(
                    "bad IEER start tag `{piece}` at byte offset {start}"
                ))
            })?;
            stack.push(Tree::new(chunk_type.to_owned(), Vec::new()));
        } else if piece.starts_with("<e_") {
            if stack.len() <= 1 {
                return Err(chunk_err(format!(
                    "bad IEER string: unmatched closing tag at byte offset {start}"
                )));
            }
            let Some(finished) = stack.pop() else {
                return Err(chunk_err("bad IEER string: empty tag stack"));
            };
            let Some(parent) = stack.last_mut() else {
                return Err(chunk_err("bad IEER string: missing root frame"));
            };
            parent.push(TreeNode::Node(finished));
        } else {
            let Some(current) = stack.last_mut() else {
                return Err(chunk_err("bad IEER string: missing root frame"));
            };
            current.push(TreeNode::Leaf(piece.to_owned()));
        }
    }

    if stack.len() != 1 {
        return Err(chunk_err("bad IEER string: unclosed named-entity tag"));
    }
    stack
        .pop()
        .ok_or_else(|| chunk_err("bad IEER string: missing root tree"))
}

fn extract_ieer_type_attr(tag: &str) -> Option<&str> {
    let marker = "type=\"";
    let idx = tag.find(marker)?;
    let rest = &tag[idx + marker.len()..];
    let end = rest.find('"')?;
    let val = &rest[..end];
    if !val.is_empty() && val.chars().all(|c| c.is_alphanumeric() || c == '_') {
        Some(val)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tagstr_conll_roundtrip_and_strict_mode() {
        let s = "[ The/DT cat/NN ] sat/VBD on/IN [ the/DT mat/NN ] ./.";
        let tree = tagstr2tree(s, "NP", "S", "/").unwrap();
        let tags = tree2conlltags(&tree).unwrap();
        assert_eq!(
            tags,
            vec![
                ("The".to_owned(), "DT".to_owned(), "B-NP".to_owned()),
                ("cat".to_owned(), "NN".to_owned(), "I-NP".to_owned()),
                ("sat".to_owned(), "VBD".to_owned(), "O".to_owned()),
                ("on".to_owned(), "IN".to_owned(), "O".to_owned()),
                ("the".to_owned(), "DT".to_owned(), "B-NP".to_owned()),
                ("mat".to_owned(), "NN".to_owned(), "I-NP".to_owned()),
                (".".to_owned(), ".".to_owned(), "O".to_owned()),
            ]
        );
        let rebuilt = conlltags2tree(&tags, Some(DEFAULT_CONLL_CHUNK_TYPES), "S", true).unwrap();
        assert_eq!(rebuilt, tree);

        let conll_str = tree2conllstr(&tree).unwrap();
        let from_str = conllstr2tree(&conll_str, Some(DEFAULT_CONLL_CHUNK_TYPES), "S").unwrap();
        assert_eq!(from_str, tree);

        // Stray I-NP is promoted when strict == false, rejected when strict == true.
        let stray = vec![("cat".to_owned(), "NN".to_owned(), "I-NP".to_owned())];
        assert!(conlltags2tree(&stray, None, "S", false).is_ok());
        assert!(conlltags2tree(&stray, None, "S", true).is_err());

        // chunk_types filtering in conlltags2tree.
        let filtered = conlltags2tree(&tags, Some(&["VP"]), "S", false).unwrap();
        assert!(filtered.children().iter().all(TreeNode::is_leaf));
    }

    #[test]
    fn ieerstr2tree_parses_doc_and_fragment_and_handles_adversarial_lt() {
        let frag = r#"In <b_enamex type="LOCATION">New York</b_enamex> <e_enamex>today"#;
        // Upstream uses <b_enamex type="..."> ... <e_enamex> without </b_enamex>:
        let _ = frag;
        let valid_frag = r#"In <b_enamex type="LOCATION">New York<e_enamex> today"#;
        let res = ieerstr2tree(valid_frag, "S").unwrap();
        match res {
            IeerResult::Tree(t) => {
                assert_eq!(t.label(), "S");
                assert_eq!(t.children().len(), 3);
            }
            _ => panic!("expected standalone Tree"),
        }

        let doc_str = r#"<DOC>
<DOCNO> NYT1998 </DOCNO>
<DOCTYPE> NEWS </DOCTYPE>
<DATE_TIME> 1998-01-01 </DATE_TIME>
<BODY>
<HEADLINE> <b_enamex type="PERSON">Alice<e_enamex> wins </HEADLINE>
<TEXT> <b_enamex type="ORGANIZATION">Acme Corp<e_enamex> grew </TEXT>
</BODY>
</DOC>"#;
        match ieerstr2tree(doc_str, "S").unwrap() {
            IeerResult::Document(doc) => {
                assert_eq!(doc.docno.as_deref(), Some("NYT1998"));
                assert_eq!(doc.doctype.as_deref(), Some("NEWS"));
                assert_eq!(doc.date_time.as_deref(), Some("1998-01-01"));
                assert!(doc.headline.is_some());
                assert_eq!(doc.text.children().len(), 2);
            }
            _ => panic!("expected Document"),
        }

        // CWE-407: many unclosed '<' must complete linearly without hanging.
        let adversarial = "<".repeat(20_000);
        assert!(ieerstr2tree(&adversarial, "S").is_ok());
    }

    #[test]
    fn chunk_score_computes_precision_recall_f1_deterministically() {
        let gold = tagstr2tree(
            "[ The/DT cat/NN ] sat/VBD on/IN [ the/DT mat/NN ] [ the/DT dog/NN ] chewed/VBD ./.",
            "NP",
            "S",
            "/",
        )
        .unwrap();
        let guess = tagstr2tree(
            "[ The/DT cat/NN ] sat/VBD on/IN [ the/DT mat/NN the/DT dog/NN ] chewed/VBD ./.",
            "NP",
            "S",
            "/",
        )
        .unwrap();
        let mut score = ChunkScore::new();
        score.score(&gold, &guess).unwrap();
        assert!((score.precision() - 0.5).abs() < 1e-12);
        assert!((score.recall() - (1.0 / 3.0)).abs() < 1e-12);
        assert!((score.f1() - 0.4).abs() < 1e-12);
        assert_eq!(score.missed().len(), 2);
        assert_eq!(score.incorrect().len(), 1);
        assert_eq!(score.len(), 3);
        let rendered = score.to_string();
        assert!(rendered.contains("ChunkParse score:"));
        assert!(rendered.contains("Precision:     50.0%"));
    }
}
