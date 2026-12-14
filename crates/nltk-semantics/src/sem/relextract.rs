//! Linear-time relation extraction over chunked Named Entity trees and IEER documents.

use nltk_resf_core::tree::{Tree, TreeNode};
use nltk_resf_infra::redos::BoundedRegex;
use nltk_resf_infra::{NltkError, Result};
use nltk_resf_parse::chunk::{ChunkTree, IeerDocument};

// DD:DQ-139 — Propagate BoundedRegex ReDoS errors as SecurityViolation and domain errors cleanly.
// DD:DQ-144 — Implement RelDict, RelDoc, RelCorpus, tree2semi_rel, semi_rel2reldict, extract_rels, rtuple, and clause.

fn sem_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("sem", msg)
}

/// Supported Named Entity corpus schemas for [`extract_rels`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum RelCorpus {
    /// ACE entity tag set (`LOCATION`, `ORGANIZATION`, `PERSON`, `GPE`, `FACILITY`, ...).
    Ace,
    /// CoNLL-2002 entity tag set (`LOC`, `PER`, `ORG`).
    Conll2002,
    /// IEER entity tag set (`LOCATION`, `ORGANIZATION`, `PERSON`, `DURATION`, ...).
    Ieer,
}

impl RelCorpus {
    /// Return the recognized NE class names for this corpus schema.
    pub fn ne_classes(self) -> &'static [&'static str] {
        match self {
            Self::Ieer => &[
                "LOCATION",
                "ORGANIZATION",
                "PERSON",
                "DURATION",
                "DATE",
                "CARDINAL",
                "PERCENT",
                "MONEY",
                "MEASURE",
            ],
            Self::Conll2002 => &["LOC", "PER", "ORG"],
            Self::Ace => &[
                "LOCATION",
                "ORGANIZATION",
                "PERSON",
                "DURATION",
                "DATE",
                "CARDINAL",
                "PERCENT",
                "MONEY",
                "MEASURE",
                "FACILITY",
                "GPE",
            ],
        }
    }
}

/// Statically typed document input accepted by [`extract_rels`].
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum RelDoc<'a> {
    /// POS-tagged chunk tree (`Tree<String, (String, String)>`, e.g. ACE or CoNLL-2002).
    Chunk(&'a ChunkTree),
    /// Untagged chunk tree (`Tree<String, String>`, e.g. IEER text tree).
    Tree(&'a Tree<String, String>),
    /// Structured IEER document containing `text` and optional `headline` trees.
    Ieer(&'a IeerDocument),
}

/// Single semi-relation pair: preceding tokens plus a Named Entity subtree (`label`, `leaves`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemiRel {
    /// Tokens occurring immediately before the Named Entity subtree.
    pub prefix: Vec<RelToken>,
    /// Named Entity label (e.g. `"ORG"`, `"ORGANIZATION"`, `"LOC"`).
    pub label: String,
    /// Leaf tokens inside the Named Entity subtree.
    pub leaves: Vec<RelToken>,
}

/// Token inside a chunk tree: either an untagged string or a `(word, tag)` pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RelToken {
    /// Bare word token (IEER).
    Word(String),
    /// POS-tagged `(word, tag)` token (ACE / CoNLL-2002).
    Tagged(String, String),
}

impl RelToken {
    fn word(&self) -> &str {
        match self {
            Self::Word(w) | Self::Tagged(w, _) => w.as_str(),
        }
    }

    fn format_tagged(&self) -> String {
        match self {
            Self::Word(w) => w.clone(),
            Self::Tagged(w, t) => format!("{w}/{t}"),
        }
    }
}

/// Extracted binary relation record between two Named Entity mentions.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RelDict {
    /// Left context tokens (up to `window`) preceding the subject mention.
    pub lcon: String,
    /// Subject Named Entity class label.
    pub subjclass: String,
    /// Subject mention text.
    pub subjtext: String,
    /// Canonicalized subject symbol.
    pub subjsym: String,
    /// Intervening filler string between subject and object mentions (with tags if present).
    pub filler: String,
    /// Intervening filler string without POS tags.
    pub untagged_filler: String,
    /// Object Named Entity class label.
    pub objclass: String,
    /// Object mention text.
    pub objtext: String,
    /// Canonicalized object symbol.
    pub objsym: String,
    /// Right context tokens (up to `window`) following the object mention.
    pub rcon: String,
}

/// Expand short NE labels (`LOC`, `ORG`, `PER`) to long labels (`LOCATION`, `ORGANIZATION`, `PERSON`).
pub fn expand_ne_class(label: &str) -> &str {
    match label {
        "LOC" => "LOCATION",
        "ORG" => "ORGANIZATION",
        "PER" => "PERSON",
        other => other,
    }
}

/// Abbreviate long NE labels (`LOCATION`, `ORGANIZATION`, `PERSON`) to short labels (`LOC`, `ORG`, `PER`).
pub fn class_abbrev(label: &str) -> &str {
    match label {
        "LOCATION" => "LOC",
        "ORGANIZATION" => "ORG",
        "PERSON" => "PER",
        other => other,
    }
}

fn join_tokens(tokens: &[RelToken], sep: &str, untag: bool) -> String {
    let mut out = String::new();
    for (idx, tok) in tokens.iter().enumerate() {
        if idx > 0 {
            out.push_str(sep);
        }
        if untag {
            out.push_str(tok.word());
        } else {
            out.push_str(&tok.format_tagged());
        }
    }
    out
}

/// Decode common named HTML entities found in IEER / newswire text (`&amp;`, `&lt;`, `&gt;`, etc.).
fn descape_html_entities(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'&'
            && let Some(rel_semi) = input[i + 1..].find(';')
        {
            let name = &input[i + 1..i + 1 + rel_semi];
            if !name.is_empty()
                && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                && let Some(decoded) = html_entity_lookup(name)
            {
                out.push_str(decoded);
                i += rel_semi + 2;
                continue;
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

fn html_entity_lookup(name: &str) -> Option<&'static str> {
    match name {
        "amp" | "AMP" => Some("&"),
        "lt" | "LT" => Some("<"),
        "gt" | "GT" => Some(">"),
        "quot" | "QUOT" => Some("\""),
        "apos" => Some("'"),
        "nbsp" => Some("\u{00A0}"),
        "ndash" => Some("\u{2013}"),
        "mdash" => Some("\u{2014}"),
        "lsquo" => Some("\u{2018}"),
        "rsquo" => Some("\u{2019}"),
        "ldquo" => Some("\u{201C}"),
        "rdquo" => Some("\u{201D}"),
        "eacute" => Some("\u{00E9}"),
        "egrave" => Some("\u{00E8}"),
        "aacute" => Some("\u{00E1}"),
        "oacute" => Some("\u{00F3}"),
        "uacute" => Some("\u{00FA}"),
        "ntilde" => Some("\u{00F1}"),
        "uuml" => Some("\u{00FC}"),
        "ouml" => Some("\u{00F6}"),
        "auml" => Some("\u{00E4}"),
        "ccedil" => Some("\u{00E7}"),
        _ => None,
    }
}

/// Canonicalize a token slice into a lowercase, underscore-joined symbol with HTML entities
/// decoded and periods stripped.
pub fn list2sym<S: AsRef<str>>(words: &[S]) -> String {
    let mut joined = String::new();
    for (idx, w) in words.iter().enumerate() {
        if idx > 0 {
            joined.push('_');
        }
        joined.push_str(w.as_ref());
    }
    let lowered = joined.to_lowercase();
    let decoded = descape_html_entities(&lowered);
    decoded.replace('.', "")
}

fn list2sym_tokens(tokens: &[RelToken]) -> String {
    let words: Vec<&str> = tokens.iter().map(RelToken::word).collect();
    list2sym(&words)
}

/// Group a POS-tagged [`ChunkTree`] into semi-relation pairs `(prefix_tokens, NE subtree)`.
pub fn tree2semi_rel(tree: &ChunkTree) -> Vec<SemiRel> {
    let mut pairs = Vec::new();
    let mut prefix = Vec::new();
    for child in tree.children() {
        match child {
            TreeNode::Leaf((w, t)) => prefix.push(RelToken::Tagged(w.clone(), t.clone())),
            TreeNode::Node(sub) => {
                let leaves = sub
                    .leaves()
                    .into_iter()
                    .map(|(w, t)| RelToken::Tagged(w.clone(), t.clone()))
                    .collect();
                pairs.push(SemiRel {
                    prefix: std::mem::take(&mut prefix),
                    label: sub.label().clone(),
                    leaves,
                });
            }
        }
    }
    pairs
}

/// Group an untagged `Tree<String, String>` (e.g. IEER tree) into semi-relation pairs.
pub fn tree2semi_rel_untagged(tree: &Tree<String, String>) -> Vec<SemiRel> {
    let mut pairs = Vec::new();
    let mut prefix = Vec::new();
    for child in tree.children() {
        match child {
            TreeNode::Leaf(w) => prefix.push(RelToken::Word(w.clone())),
            TreeNode::Node(sub) => {
                let leaves = sub
                    .leaves()
                    .into_iter()
                    .map(|w| RelToken::Word(w.clone()))
                    .collect();
                pairs.push(SemiRel {
                    prefix: std::mem::take(&mut prefix),
                    label: sub.label().clone(),
                    leaves,
                });
            }
        }
    }
    pairs
}

/// Convert semi-relation pairs into [`RelDict`] records in linear `O(n)` time.
///
/// Mirrors upstream `semi_rel2reldict`: yields `pairs.len().saturating_sub(2)` triples,
/// capturing up to `window` left-context and right-context tokens per relation.
pub fn semi_rel2reldict(pairs: &[SemiRel], window: usize) -> Vec<RelDict> {
    if pairs.len() < 3 {
        return Vec::new();
    }
    let count = pairs.len() - 2;
    let mut result = Vec::with_capacity(count);
    for k in 0..count {
        let p0 = &pairs[k];
        let p1 = &pairs[k + 1];
        let p2 = &pairs[k + 2];

        let lcon_slice = if window == 0 || p0.prefix.len() <= window {
            if window == 0 { &[][..] } else { &p0.prefix[..] }
        } else {
            &p0.prefix[p0.prefix.len() - window..]
        };
        let rcon_end = p2.prefix.len().min(window);
        let rcon_slice = &p2.prefix[..rcon_end];

        result.push(RelDict {
            lcon: join_tokens(lcon_slice, " ", false),
            subjclass: p0.label.clone(),
            subjtext: join_tokens(&p0.leaves, " ", false),
            subjsym: list2sym_tokens(&p0.leaves),
            filler: join_tokens(&p1.prefix, " ", false),
            untagged_filler: join_tokens(&p1.prefix, " ", true),
            objclass: p1.label.clone(),
            objtext: join_tokens(&p1.leaves, " ", false),
            objsym: list2sym_tokens(&p1.leaves),
            rcon: join_tokens(rcon_slice, " ", false),
        });
    }
    result
}

fn resolve_ne_class<'a>(class_name: &'a str, corpus: RelCorpus, role: &str) -> Result<&'a str> {
    let classes = corpus.ne_classes();
    if classes.contains(&class_name) {
        return Ok(class_name);
    }
    let expanded = expand_ne_class(class_name);
    if classes.contains(&expanded) {
        return Ok(expanded);
    }
    Err(sem_err(format!(
        "unrecognized {role} NE class '{class_name}' for corpus {corpus:?}"
    )))
}

/// Extract relations matching `subjclass`, `objclass`, `window` filler word bound, and
/// optional start-anchored (`offset == 0`) [`BoundedRegex`] filler `pattern`.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
/// underlying [`NltkError`] failures from delegated operations.
pub fn extract_rels(
    subjclass: &str,
    objclass: &str,
    doc: RelDoc<'_>,
    corpus: RelCorpus,
    pattern: Option<&BoundedRegex>,
    window: usize,
) -> Result<Vec<RelDict>> {
    let subj = if subjclass.is_empty() {
        ""
    } else {
        resolve_ne_class(subjclass, corpus, "subject")?
    };
    let obj = if objclass.is_empty() {
        ""
    } else {
        resolve_ne_class(objclass, corpus, "object")?
    };

    let pairs = match (corpus, doc) {
        (RelCorpus::Ace | RelCorpus::Conll2002, RelDoc::Chunk(tree)) => tree2semi_rel(tree),
        (RelCorpus::Ace | RelCorpus::Conll2002, RelDoc::Tree(tree)) => tree2semi_rel_untagged(tree),
        (RelCorpus::Ieer, RelDoc::Ieer(ieer_doc)) => {
            let mut combined = tree2semi_rel_untagged(&ieer_doc.text);
            if let Some(ref headline) = ieer_doc.headline {
                combined.extend(tree2semi_rel_untagged(headline));
            }
            combined
        }
        (RelCorpus::Ieer, RelDoc::Tree(tree)) => tree2semi_rel_untagged(tree),
        (RelCorpus::Ieer, RelDoc::Chunk(tree)) => tree2semi_rel(tree),
        (_, RelDoc::Ieer(ieer_doc)) => {
            let mut combined = tree2semi_rel_untagged(&ieer_doc.text);
            if let Some(ref headline) = ieer_doc.headline {
                combined.extend(tree2semi_rel_untagged(headline));
            }
            combined
        }
    };

    let reldicts = semi_rel2reldict(&pairs, 5);
    let mut out = Vec::new();
    for rel in reldicts {
        if rel.subjclass != subj || rel.objclass != obj {
            continue;
        }
        if rel.filler.split_whitespace().count() > window {
            continue;
        }
        if let Some(re) = pattern {
            // Upstream uses Python `re.match`, which anchors at byte offset 0.
            let matched = re.find(&rel.filler)?;
            if !matches!(matched, Some((0, _))) {
                continue;
            }
        }
        out.push(rel);
    }
    Ok(out)
}

/// Format a string using Python-style single-quoted representation, escaping control
/// characters (`\n`, `\r`, `\t`, `\x1b`, `\x07`, U+2028/U+2029, etc.) so raw control bytes
/// never appear in `rtuple` or `clause` output.
fn py_repr_str(s: &str) -> String {
    let use_double = s.contains('\'') && !s.contains('"');
    let quote = if use_double { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if c.is_control() || c == '\u{2028}' || c == '\u{2029}' => {
                let code = c as u32;
                if code <= 0xFF {
                    out.push_str(&format!("\\x{code:02x}"));
                } else if code <= 0xFFFF {
                    out.push_str(&format!("\\u{code:04x}"));
                } else {
                    out.push_str(&format!("\\U{code:08x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Format a [`RelDict`] as an rtuple string `[SUBJ: 'text'] 'filler' [OBJ: 'text']` with
/// optional left and right context and control-character escaping.
pub fn rtuple(reldict: &RelDict, lcon: bool, rcon: bool) -> String {
    let mut out = String::new();
    if lcon {
        out.push_str("...");
        out.push_str(&py_repr_str(&reldict.lcon));
        out.push(')');
    }
    out.push_str(&format!(
        "[{}: {}] {} [{}: {}]",
        class_abbrev(&reldict.subjclass),
        py_repr_str(&reldict.subjtext),
        py_repr_str(&reldict.filler),
        class_abbrev(&reldict.objclass),
        py_repr_str(&reldict.objtext),
    ));
    if rcon {
        out.push('(');
        out.push_str(&py_repr_str(&reldict.rcon));
        out.push_str("...");
    }
    out
}

/// Format a [`RelDict`] as a canonical Prolog-style clause `relsym('subjsym', 'objsym')`.
pub fn clause(reldict: &RelDict, relsym: &str) -> String {
    format!(
        "{}({}, {})",
        relsym,
        py_repr_str(&reldict.subjsym),
        py_repr_str(&reldict.objsym)
    )
}
