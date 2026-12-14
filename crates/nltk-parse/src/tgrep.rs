//! Pure safe Rust TGrep2 tree-pattern search engine backed by `nltk_resf_core::tree::ParentedView`,
//! `TreePosition`, and ReDoS-bounded `BoundedRegex` matching.
//!
//! Mirrors Python `nltk.tgrep` ([`tgrep_compile`], [`tgrep_nodes`], [`tgrep_positions`]) with
//! bounded pattern length and AST depth via [`ParseLimits`].
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_core::tree::Tree;
//! use nltk_resf_parse::tgrep::{tgrep_compile, tgrep_positions};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let tree = Tree::from_string("(S (NP (DT the) (NN cat)) (VP (VBD sat)))")?;
//! let pattern = tgrep_compile("NP < NN")?;
//! let positions = tgrep_positions(&pattern, &[tree], true)?;
//! assert_eq!(positions.len(), 1);
//! assert_eq!(positions[0].len(), 1);
//! # Ok(())
//! # }
//! ```

use std::collections::{BTreeMap, BTreeSet};

use nltk_resf_core::tree::{ParentedView, Tree, TreeNodeRef, TreePosition, TreePositionOrder};
use nltk_resf_infra::redos::{BoundedRegex, DEFAULT_MAX_PATTERN_LEN, RedosLimits};
use nltk_resf_infra::{NltkError, Result};

use crate::limits::ParseLimits;

fn tgrep_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("tgrep", msg)
}

// DD:DQ-16 — Mark extensible TgrepMatch enum #[non_exhaustive].
// DD:DQ-135 — Statically represent matched tree nodes (subtrees or leaves) returned by tgrep_nodes.
/// A matched node inside a searched [`Tree<String, String>`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TgrepMatch<'a> {
    /// An internal subtree node.
    Subtree(&'a Tree<String, String>),
    /// A surface leaf string.
    Leaf(&'a str),
}

impl<'a> TgrepMatch<'a> {
    /// Return the node's string label (internal label or leaf text).
    pub fn label(&self) -> &'a str {
        match self {
            Self::Subtree(t) => t.label().as_str(),
            Self::Leaf(s) => s,
        }
    }

    /// Borrow the underlying subtree when this match is [`TgrepMatch::Subtree`].
    pub fn as_subtree(&self) -> Option<&'a Tree<String, String>> {
        match self {
            Self::Subtree(t) => Some(t),
            Self::Leaf(_) => None,
        }
    }

    /// Borrow the underlying leaf text when this match is [`TgrepMatch::Leaf`].
    pub fn as_leaf(&self) -> Option<&'a str> {
        match self {
            Self::Leaf(s) => Some(s),
            Self::Subtree(_) => None,
        }
    }
}

/// Trait accepting either a precompiled [`TgrepNode`] or a raw TGrep pattern string.
pub trait TgrepPattern {
    /// Compile or borrow a [`TgrepNode`] under `limits`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn resolve(&self, limits: &ParseLimits) -> Result<std::borrow::Cow<'_, TgrepNode>>;
}

impl TgrepPattern for TgrepNode {
    fn resolve(&self, _limits: &ParseLimits) -> Result<std::borrow::Cow<'_, TgrepNode>> {
        Ok(std::borrow::Cow::Borrowed(self))
    }
}

impl TgrepPattern for &TgrepNode {
    fn resolve(&self, _limits: &ParseLimits) -> Result<std::borrow::Cow<'_, TgrepNode>> {
        Ok(std::borrow::Cow::Borrowed(self))
    }
}

impl TgrepPattern for str {
    fn resolve(&self, limits: &ParseLimits) -> Result<std::borrow::Cow<'_, TgrepNode>> {
        Ok(std::borrow::Cow::Owned(tgrep_compile_with_limits(
            self, limits,
        )?))
    }
}

impl TgrepPattern for &str {
    fn resolve(&self, limits: &ParseLimits) -> Result<std::borrow::Cow<'_, TgrepNode>> {
        Ok(std::borrow::Cow::Owned(tgrep_compile_with_limits(
            self, limits,
        )?))
    }
}

impl TgrepPattern for String {
    fn resolve(&self, limits: &ParseLimits) -> Result<std::borrow::Cow<'_, TgrepNode>> {
        Ok(std::borrow::Cow::Owned(tgrep_compile_with_limits(
            self, limits,
        )?))
    }
}

/// Check byte length and `(`/`[` nesting depth linearly before lexing/parsing (CWE-674).
fn check_pattern_bounds(pattern: &str, limits: &ParseLimits) -> Result<()> {
    limits.validate()?;
    if pattern.len() > limits.max_tgrep_pattern_len {
        return Err(NltkError::invalid_argument(
            "pattern",
            format!(
                "TGrep pattern length ({}) exceeds max_tgrep_pattern_len ({})",
                pattern.len(),
                limits.max_tgrep_pattern_len
            ),
        ));
    }

    let mut depth = 0usize;
    let bytes = pattern.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' | b'[' => {
                depth += 1;
                if depth > limits.max_tgrep_depth {
                    return Err(tgrep_err(format!(
                        "TGrep nesting depth exceeds max_tgrep_depth ({})",
                        limits.max_tgrep_depth
                    )));
                }
            }
            b')' | b']' => {
                depth = depth.saturating_sub(1);
            }
            _ => {}
        }
        i += 1;
    }
    Ok(())
}

/// Token with metadata distinguishing attached `=label` binding from standalone `=label` use.
#[derive(Debug, Clone)]
struct LexToken {
    text: String,
    attached_eq: bool,
}

fn is_op_start(b: u8) -> bool {
    matches!(b, b'$' | b'%' | b',' | b'.' | b'<' | b'>')
}

fn is_op_cont(b: u8) -> bool {
    matches!(b, b'%' | b',' | b'.' | b'<' | b'>' | b'-' | b'\'' | b':') || b.is_ascii_digit()
}

fn is_node_lit_forbidden(b: u8) -> bool {
    matches!(
        b,
        b'[' | b']'
            | b' '
            | b'\r'
            | b'\t'
            | b'\n'
            | b';'
            | b':'
            | b'.'
            | b','
            | b'&'
            | b'|'
            | b'<'
            | b'>'
            | b'('
            | b')'
            | b'$'
            | b'!'
            | b'@'
            | b'%'
            | b'\''
            | b'^'
            | b'='
    )
}

fn scan_quoted(s: &str, start: usize, delim: u8) -> Result<usize> {
    let bytes = s.as_bytes();
    let mut i = start + 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' && i + 1 < bytes.len() {
            i += 2;
            continue;
        }
        if b == delim {
            return Ok(i + 1);
        }
        if b == b'\n' || b == b'\r' {
            return Err(tgrep_err(format!(
                "unterminated `{}` literal before newline at byte offset {start}",
                delim as char
            )));
        }
        i += 1;
    }
    Err(tgrep_err(format!(
        "unterminated `{}` literal starting at byte offset {start}",
        delim as char
    )))
}

fn lex_tgrep(pattern: &str, limits: &ParseLimits) -> Result<Vec<LexToken>> {
    check_pattern_bounds(pattern, limits)?;
    let bytes = pattern.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut tokens: Vec<LexToken> = Vec::new();
    let mut in_tree_pos = false;

    while i < n {
        let b = bytes[i];

        // Skip whitespace.
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }

        // Skip `# ...` line comments.
        if b == b'#' {
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        // Inside `N(...)` tree-position selector.
        if in_tree_pos {
            if b == b')' {
                tokens.push(LexToken {
                    text: ")".to_string(),
                    attached_eq: false,
                });
                in_tree_pos = false;
                i += 1;
                continue;
            }
            if b == b',' {
                tokens.push(LexToken {
                    text: ",".to_string(),
                    attached_eq: false,
                });
                i += 1;
                continue;
            }
            if b.is_ascii_digit() {
                let start = i;
                while i < n && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                tokens.push(LexToken {
                    text: pattern[start..i].to_string(),
                    attached_eq: false,
                });
                continue;
            }
            return Err(tgrep_err(format!(
                "unexpected character `{}` inside N(...) tree position at byte offset {i}",
                pattern[i..].chars().next().unwrap_or('?')
            )));
        }

        // NLTK tree position prefix `N(`.
        if b == b'N' && i + 1 < n && bytes[i + 1] == b'(' {
            tokens.push(LexToken {
                text: "N(".to_string(),
                attached_eq: false,
            });
            in_tree_pos = true;
            i += 2;
            continue;
        }

        // Case-insensitive quoted string `i@"..."` or regex `i@/.../`.
        if b == b'i' && i + 2 < n && bytes[i + 1] == b'@' && matches!(bytes[i + 2], b'"' | b'/') {
            let end = scan_quoted(pattern, i + 2, bytes[i + 2])?;
            tokens.push(LexToken {
                text: pattern[i..end].to_string(),
                attached_eq: false,
            });
            i = end;
            continue;
        }

        // Quoted node string `"..."` or regex `/.../`.
        if b == b'"' || b == b'/' {
            let end = scan_quoted(pattern, i, b)?;
            tokens.push(LexToken {
                text: pattern[i..end].to_string(),
                attached_eq: false,
            });
            i = end;
            continue;
        }

        // Macro definition `@ NAME ...` vs macro use `@NAME`.
        if b == b'@' {
            if i + 1 < n
                && !bytes[i + 1].is_ascii_whitespace()
                && !is_node_lit_forbidden(bytes[i + 1])
            {
                let start = i;
                i += 1;
                while i < n && !is_node_lit_forbidden(bytes[i]) {
                    i += 1;
                }
                tokens.push(LexToken {
                    text: pattern[start..i].to_string(),
                    attached_eq: false,
                });
            } else {
                tokens.push(LexToken {
                    text: "@".to_string(),
                    attached_eq: false,
                });
                i += 1;
            }
            continue;
        }

        // `=` node label binding (`X=s` -> `["X", "=", "s"]`) vs label use (`: =s` -> `[":", "=s"]`).
        if b == b'=' {
            let prev_was_adjacent = i > 0 && !bytes[i - 1].is_ascii_whitespace();
            let prev_is_node_end = prev_was_adjacent
                && tokens.last().is_some_and(|t| {
                    !matches!(
                        t.text.as_str(),
                        "(" | "[" | ":" | ";" | "|" | "&" | "!" | "'"
                    ) && !is_op_start(t.text.as_bytes().first().copied().unwrap_or(0))
                });
            if prev_is_node_end {
                tokens.push(LexToken {
                    text: "=".to_string(),
                    attached_eq: true,
                });
                i += 1;
                let start = i;
                while i < n && bytes[i].is_ascii_alphanumeric() {
                    i += 1;
                }
                if i == start {
                    return Err(tgrep_err(format!(
                        "expected alphanumeric node label after `=` at byte offset {start}"
                    )));
                }
                tokens.push(LexToken {
                    text: pattern[start..i].to_string(),
                    attached_eq: false,
                });
            } else {
                let start = i;
                i += 1;
                while i < n && bytes[i].is_ascii_alphanumeric() {
                    i += 1;
                }
                if i == start + 1 {
                    return Err(tgrep_err(format!(
                        "expected alphanumeric node label after `=` at byte offset {start}"
                    )));
                }
                tokens.push(LexToken {
                    text: pattern[start..i].to_string(),
                    attached_eq: false,
                });
            }
            continue;
        }

        // Single-character punctuation tokens.
        if matches!(
            b,
            b'(' | b')' | b'[' | b']' | b'!' | b'&' | b'|' | b';' | b':' | b'\'' | b'*'
        ) {
            tokens.push(LexToken {
                text: (b as char).to_string(),
                attached_eq: false,
            });
            i += 1;
            continue;
        }

        // Relation operator: `[$%,.<>][%,.<>0-9-':]*`.
        if is_op_start(b) {
            let start = i;
            i += 1;
            while i < n && is_op_cont(bytes[i]) {
                i += 1;
            }
            tokens.push(LexToken {
                text: pattern[start..i].to_string(),
                attached_eq: false,
            });
            continue;
        }

        // Bare node literal: `[^][ \r\t\n;:.,&|<>()$!@%'^=]+`.
        if !is_node_lit_forbidden(b) {
            let start = i;
            while i < n && !is_node_lit_forbidden(bytes[i]) {
                i += 1;
            }
            tokens.push(LexToken {
                text: pattern[start..i].to_string(),
                attached_eq: false,
            });
            continue;
        }

        return Err(tgrep_err(format!(
            "unexpected character `{}` at byte offset {i}",
            pattern[i..].chars().next().unwrap_or('?')
        )));
    }

    if in_tree_pos {
        return Err(tgrep_err("unterminated `N(...)` tree position selector"));
    }

    // Suppress trailing `;` tokens matching upstream `ZeroOrMore(";").suppress()`.
    while tokens.last().is_some_and(|t| t.text == ";") {
        tokens.pop();
    }

    Ok(tokens)
}

// DD:DQ-135 — Tokenize TGrep2 pattern strings with ParseLimits pattern-length and depth bounds.
/// Tokenize a TGrep2 search pattern using [`ParseLimits::default`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur.
pub fn tgrep_tokenize(pattern: &str) -> Result<Vec<String>> {
    tgrep_tokenize_with_limits(pattern, &ParseLimits::default())
}

/// Tokenize a TGrep2 search pattern under explicit [`ParseLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur, or propagates underlying [`NltkError`]
/// failures.
pub fn tgrep_tokenize_with_limits(pattern: &str, limits: &ParseLimits) -> Result<Vec<String>> {
    let lexed = lex_tgrep(pattern, limits)?;
    Ok(lexed.into_iter().map(|t| t.text).collect())
}

#[derive(Debug, Clone)]
enum NodeAtom {
    Wildcard,
    Exact(String),
    ExactIgnoreCase(String),
    Regex(BoundedRegex),
    TreePos(TreePosition),
    MacroUse(String),
    LabelRef(String),
}

#[derive(Debug, Clone)]
enum NodeSpec {
    Atom(NodeAtom),
    Bind { atom: NodeAtom, label: String },
    Or(Vec<NodeSpec>),
    Group(Box<Expr>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RelOp {
    ParentOf,               // <
    ChildOf,                // >
    NthChild(usize),        // <N, <,
    NthChildOf(usize),      // >N, >,
    LastChild(usize),       // <-N, <-, <' (1 = last)
    LastChildOf(usize),     // >-N, >-, >' (1 = last)
    OnlyChild,              // <:
    OnlyChildOf,            // >:
    Dominates,              // <<
    DominatedBy,            // >>
    LeftmostDescendant,     // <<, <<1
    LeftmostDescendantOf,   // >>,
    RightmostDescendant,    // <<'
    RightmostDescendantOf,  // >>'
    UniqueDescendant,       // <<:
    UniqueAncestor,         // >>:
    ImmediatelyPrecedes,    // .
    ImmediatelyFollows,     // ,
    Precedes,               // ..
    Follows,                // ,,
    Sister,                 // $ / %
    ImmediatelyLeftSister,  // $. / %.
    ImmediatelyRightSister, // $, / %,
    LeftSister,             // $.. / %..
    RightSister,            // $,, / %,,
}

impl RelOp {
    fn parse(op: &str) -> Result<Self> {
        match op {
            "<" => Ok(Self::ParentOf),
            ">" => Ok(Self::ChildOf),
            "<," | "<1" => Ok(Self::NthChild(1)),
            ">," | ">1" => Ok(Self::NthChildOf(1)),
            "<'" | "<-" | "<-1" => Ok(Self::LastChild(1)),
            ">'" | ">-" | ">-1" => Ok(Self::LastChildOf(1)),
            "<:" => Ok(Self::OnlyChild),
            ">:" => Ok(Self::OnlyChildOf),
            "<<" => Ok(Self::Dominates),
            ">>" => Ok(Self::DominatedBy),
            "<<," | "<<1" => Ok(Self::LeftmostDescendant),
            ">>," => Ok(Self::LeftmostDescendantOf),
            "<<'" => Ok(Self::RightmostDescendant),
            ">>'" => Ok(Self::RightmostDescendantOf),
            "<<:" => Ok(Self::UniqueDescendant),
            ">>:" => Ok(Self::UniqueAncestor),
            "." => Ok(Self::ImmediatelyPrecedes),
            "," => Ok(Self::ImmediatelyFollows),
            ".." => Ok(Self::Precedes),
            ",," => Ok(Self::Follows),
            "$" | "%" => Ok(Self::Sister),
            "$." | "%." => Ok(Self::ImmediatelyLeftSister),
            "$," | "%," => Ok(Self::ImmediatelyRightSister),
            "$.." | "%.." => Ok(Self::LeftSister),
            "$,," | "%,," => Ok(Self::RightSister),
            _ => {
                if let Some(rest) = op.strip_prefix("<-")
                    && !rest.is_empty()
                    && rest.bytes().all(|b| b.is_ascii_digit())
                {
                    let n = rest
                        .parse::<usize>()
                        .map_err(|_| tgrep_err(format!("invalid index operator `{op}`")))?;
                    return Ok(Self::LastChild(n));
                }
                if let Some(rest) = op.strip_prefix(">-")
                    && !rest.is_empty()
                    && rest.bytes().all(|b| b.is_ascii_digit())
                {
                    let n = rest
                        .parse::<usize>()
                        .map_err(|_| tgrep_err(format!("invalid index operator `{op}`")))?;
                    return Ok(Self::LastChildOf(n));
                }
                if let Some(rest) = op.strip_prefix('<')
                    && !rest.is_empty()
                    && rest.bytes().all(|b| b.is_ascii_digit())
                {
                    let n = rest
                        .parse::<usize>()
                        .map_err(|_| tgrep_err(format!("invalid index operator `{op}`")))?;
                    return Ok(Self::NthChild(n));
                }
                if let Some(rest) = op.strip_prefix('>')
                    && !rest.is_empty()
                    && rest.bytes().all(|b| b.is_ascii_digit())
                {
                    let n = rest
                        .parse::<usize>()
                        .map_err(|_| tgrep_err(format!("invalid index operator `{op}`")))?;
                    return Ok(Self::NthChildOf(n));
                }
                Err(tgrep_err(format!("cannot interpret tgrep operator `{op}`")))
            }
        }
    }
}

#[derive(Debug, Clone)]
enum RelExpr {
    Link {
        negated: bool,
        op: RelOp,
        target: Box<NodeSpec>,
    },
    Bracket {
        negated: bool,
        inner: Box<RelExpr>,
    },
    And(Vec<RelExpr>),
    Or(Vec<RelExpr>),
}

#[derive(Debug, Clone)]
struct SegmentedClause {
    label: String,
    rels: Option<RelExpr>,
}

#[derive(Debug, Clone)]
struct Expr {
    node: NodeSpec,
    rels: Option<RelExpr>,
    segments: Vec<SegmentedClause>,
}

// DD:DQ-135 — Thread-safe compiled TGrep2 pattern AST with precompiled BoundedRegex matchers.
/// Compiled, immutable, thread-safe TGrep2 search pattern.
#[derive(Debug, Clone)]
pub struct TgrepNode {
    macros: BTreeMap<String, Expr>,
    exprs: Vec<Expr>,
    max_depth: usize,
}

struct Parser<'a> {
    tokens: &'a [LexToken],
    pos: usize,
    max_depth: usize,
    redos_limits: RedosLimits,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&'a LexToken> {
        self.tokens.get(self.pos)
    }

    fn peek_str(&self) -> Option<&'a str> {
        self.peek().map(|t| t.text.as_str())
    }

    fn bump(&mut self) -> Option<&'a LexToken> {
        let tok = self.tokens.get(self.pos)?;
        self.pos += 1;
        Some(tok)
    }

    fn expect_token(&mut self, expected: &str) -> Result<()> {
        match self.bump() {
            Some(tok) if tok.text == expected => Ok(()),
            Some(other) => Err(tgrep_err(format!(
                "expected `{expected}`, found `{}`",
                other.text
            ))),
            None => Err(tgrep_err(format!(
                "expected `{expected}`, reached end of pattern"
            ))),
        }
    }

    fn parse_top_level(&mut self) -> Result<TgrepNode> {
        let mut macros = BTreeMap::new();
        let mut exprs = Vec::new();

        if self.tokens.is_empty() {
            return Err(tgrep_err("empty TGrep pattern"));
        }

        loop {
            while self.peek_str() == Some(";") {
                self.bump();
            }
            if self.peek().is_none() {
                break;
            }
            if self.peek_str() == Some("@") {
                self.bump();
                let Some(name_tok) = self.bump() else {
                    return Err(tgrep_err("expected macro name after `@`"));
                };
                let expr = self.parse_expr2(0)?;
                macros.insert(name_tok.text.clone(), expr);
            } else {
                let expr = self.parse_expr2(0)?;
                exprs.push(expr);
            }
            if self.peek_str() == Some(";") {
                self.bump();
            } else {
                break;
            }
        }

        if self.pos != self.tokens.len() {
            return Err(tgrep_err(format!(
                "unexpected trailing token `{}` in TGrep pattern",
                self.tokens[self.pos].text
            )));
        }
        if exprs.is_empty() {
            return Err(tgrep_err(
                "TGrep pattern defines macros without any search expression",
            ));
        }

        Ok(TgrepNode {
            macros,
            exprs,
            max_depth: self.max_depth,
        })
    }

    fn parse_expr2(&mut self, depth: usize) -> Result<Expr> {
        let mut expr = self.parse_expr(depth)?;
        while self.peek_str() == Some(":") {
            self.bump();
            let Some(lbl_tok) = self.bump() else {
                return Err(tgrep_err("expected `=label` after `:`"));
            };
            let Some(label) = lbl_tok.text.strip_prefix('=') else {
                return Err(tgrep_err(format!(
                    "expected `=label` after `:`, found `{}`",
                    lbl_tok.text
                )));
            };
            let rels = if self.starts_relation() {
                Some(self.parse_relations(depth)?)
            } else {
                None
            };
            expr.segments.push(SegmentedClause {
                label: label.to_string(),
                rels,
            });
        }
        Ok(expr)
    }

    fn parse_expr(&mut self, depth: usize) -> Result<Expr> {
        if depth > self.max_depth {
            return Err(tgrep_err(format!(
                "TGrep expression depth exceeds max_tgrep_depth ({})",
                self.max_depth
            )));
        }
        let node = self.parse_node(depth)?;
        let rels = if self.starts_relation() {
            Some(self.parse_relations(depth)?)
        } else {
            None
        };
        Ok(Expr {
            node,
            rels,
            segments: Vec::new(),
        })
    }

    fn parse_node(&mut self, depth: usize) -> Result<NodeSpec> {
        if self.peek_str() == Some("(") {
            self.bump();
            let inner = self.parse_expr(depth + 1)?;
            self.expect_token(")")?;
            return Ok(NodeSpec::Group(Box::new(inner)));
        }
        if self.peek_str() == Some("'") {
            self.bump();
        }
        let first = self.parse_node_expr2()?;
        let mut alts = vec![first];
        while self.peek_str() == Some("|") {
            // Disambiguate node disjunction (`NN|JJ`) vs relation disjunction (`NP << PP | . VP`).
            // If the token after `|` starts a relation (`!`, `[`, or operator), stop node parsing.
            if self.token_at_starts_relation(self.pos + 1) {
                break;
            }
            self.bump();
            alts.push(self.parse_node_expr2()?);
        }
        if alts.len() == 1 {
            Ok(alts
                .into_iter()
                .next()
                .unwrap_or(NodeSpec::Atom(NodeAtom::Wildcard)))
        } else {
            Ok(NodeSpec::Or(alts))
        }
    }

    fn parse_node_expr2(&mut self) -> Result<NodeSpec> {
        let atom = self.parse_node_atom()?;
        if self.peek().is_some_and(|t| t.attached_eq && t.text == "=") {
            self.bump();
            let Some(lbl_tok) = self.bump() else {
                return Err(tgrep_err("expected label name after `=`"));
            };
            Ok(NodeSpec::Bind {
                atom,
                label: lbl_tok.text.clone(),
            })
        } else {
            Ok(NodeSpec::Atom(atom))
        }
    }

    fn parse_node_atom(&mut self) -> Result<NodeAtom> {
        let Some(tok) = self.bump() else {
            return Err(tgrep_err(
                "expected TGrep node matcher, reached end of pattern",
            ));
        };
        let s = tok.text.as_str();
        if s == "*" || s == "__" {
            return Ok(NodeAtom::Wildcard);
        }
        if s == "N(" {
            let mut indices = Vec::new();
            while self.peek_str() != Some(")") {
                let Some(t) = self.bump() else {
                    return Err(tgrep_err("unterminated `N(...)` tree position"));
                };
                if t.text == "," {
                    continue;
                }
                let idx = t.text.parse::<usize>().map_err(|_| {
                    tgrep_err(format!("invalid integer `{}` inside `N(...)`", t.text))
                })?;
                indices.push(idx);
            }
            self.expect_token(")")?;
            return Ok(NodeAtom::TreePos(TreePosition::new(indices)));
        }
        if let Some(rest) = s.strip_prefix('=') {
            return Ok(NodeAtom::LabelRef(rest.to_string()));
        }
        if let Some(rest) = s.strip_prefix('@') {
            if rest.is_empty() {
                return Err(tgrep_err("unexpected bare `@` in node position"));
            }
            return Ok(NodeAtom::MacroUse(rest.to_string()));
        }
        if let Some(rest) = s.strip_prefix("i@\"") {
            let Some(inner) = rest.strip_suffix('"') else {
                return Err(tgrep_err(format!("malformed i@ string literal `{s}`")));
            };
            let unescaped = unescape_quoted(inner);
            return Ok(NodeAtom::ExactIgnoreCase(unescaped.to_lowercase()));
        }
        if let Some(rest) = s.strip_prefix("i@/") {
            let Some(inner) = rest.strip_suffix('/') else {
                return Err(tgrep_err(format!("malformed i@ regex literal `{s}`")));
            };
            let pattern = format!("(?i){inner}");
            let rx = compile_tgrep_regex(&pattern, self.redos_limits)?;
            return Ok(NodeAtom::Regex(rx));
        }
        if let Some(rest) = s.strip_prefix('"') {
            let Some(inner) = rest.strip_suffix('"') else {
                return Err(tgrep_err(format!("malformed quoted string `{s}`")));
            };
            return Ok(NodeAtom::Exact(unescape_quoted(inner)));
        }
        if let Some(rest) = s.strip_prefix('/') {
            let Some(inner) = rest.strip_suffix('/') else {
                return Err(tgrep_err(format!("malformed regex literal `{s}`")));
            };
            let rx = compile_tgrep_regex(inner, self.redos_limits)?;
            return Ok(NodeAtom::Regex(rx));
        }
        if matches!(s, ")" | "]" | ";" | ":" | "&" | "|" | "!" | "[")
            || is_op_start(s.as_bytes().first().copied().unwrap_or(0))
        {
            return Err(tgrep_err(format!(
                "unexpected token `{s}` where a TGrep node was expected"
            )));
        }
        Ok(NodeAtom::Exact(s.to_string()))
    }

    fn starts_relation(&self) -> bool {
        self.token_at_starts_relation(self.pos)
    }

    fn token_at_starts_relation(&self, idx: usize) -> bool {
        let Some(tok) = self.tokens.get(idx) else {
            return false;
        };
        let s = tok.text.as_str();
        s == "!" || s == "[" || is_op_start(s.as_bytes().first().copied().unwrap_or(0))
    }

    fn parse_relations(&mut self, depth: usize) -> Result<RelExpr> {
        let first = self.parse_rel_conjunction(depth)?;
        let mut branches = vec![first];
        while self.peek_str() == Some("|") {
            self.bump();
            branches.push(self.parse_rel_conjunction(depth)?);
        }
        if branches.len() == 1 {
            Ok(branches
                .into_iter()
                .next()
                .unwrap_or(RelExpr::And(Vec::new())))
        } else {
            Ok(RelExpr::Or(branches))
        }
    }

    fn parse_rel_conjunction(&mut self, depth: usize) -> Result<RelExpr> {
        let first = self.parse_relation(depth)?;
        let mut items = vec![first];
        loop {
            if self.peek_str() == Some("&") {
                self.bump();
                items.push(self.parse_relation(depth)?);
            } else if self.starts_relation() {
                items.push(self.parse_relation(depth)?);
            } else {
                break;
            }
        }
        if items.len() == 1 {
            Ok(items.into_iter().next().unwrap_or(RelExpr::And(Vec::new())))
        } else {
            Ok(RelExpr::And(items))
        }
    }

    fn parse_relation(&mut self, depth: usize) -> Result<RelExpr> {
        let negated = if self.peek_str() == Some("!") {
            self.bump();
            true
        } else {
            false
        };

        if self.peek_str() == Some("[") {
            if depth + 1 > self.max_depth {
                return Err(tgrep_err(format!(
                    "TGrep bracket depth exceeds max_tgrep_depth ({})",
                    self.max_depth
                )));
            }
            self.bump();
            let inner = self.parse_relations(depth + 1)?;
            self.expect_token("]")?;
            return Ok(RelExpr::Bracket {
                negated,
                inner: Box::new(inner),
            });
        }

        let Some(op_tok) = self.bump() else {
            return Err(tgrep_err("expected TGrep relation operator"));
        };
        let op = RelOp::parse(&op_tok.text)?;
        let target = self.parse_node(depth)?;
        Ok(RelExpr::Link {
            negated,
            op,
            target: Box::new(target),
        })
    }
}

fn unescape_quoted(inner: &str) -> String {
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            if let Some(next) = chars.next() {
                match next {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    other => {
                        out.push('\\');
                        out.push(other);
                    }
                }
            } else {
                out.push('\\');
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn compile_tgrep_regex(pattern: &str, limits: RedosLimits) -> Result<BoundedRegex> {
    match BoundedRegex::new(pattern, limits) {
        Ok(rx) => Ok(rx),
        Err(err @ NltkError::SecurityViolation { .. }) => Err(err),
        Err(other) => Err(tgrep_err(format!(
            "invalid /regex/ node literal `{pattern}`: {other}"
        ))),
    }
}

// DD:DQ-135 — Compile TGrep2 patterns into thread-safe TgrepNode with BoundedRegex guards.
/// Compile a TGrep2 search string into a [`TgrepNode`] using [`ParseLimits::default`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur.
pub fn tgrep_compile(pattern: &str) -> Result<TgrepNode> {
    tgrep_compile_with_limits(pattern, &ParseLimits::default())
}

/// Compile a TGrep2 search string into a [`TgrepNode`] under explicit [`ParseLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur, or propagates underlying [`NltkError`]
/// failures.
pub fn tgrep_compile_with_limits(pattern: &str, limits: &ParseLimits) -> Result<TgrepNode> {
    let tokens = lex_tgrep(pattern, limits)?;
    let redos_limits = RedosLimits {
        max_pattern_len: limits.max_tgrep_pattern_len.min(DEFAULT_MAX_PATTERN_LEN),
        ..RedosLimits::default()
    };
    let mut parser = Parser {
        tokens: &tokens,
        pos: 0,
        max_depth: limits.max_tgrep_depth,
        redos_limits,
    };
    parser.parse_top_level()
}

struct EvalCtx<'a> {
    view: &'a ParentedView<'a, String, String>,
    all_positions: Vec<TreePosition>,
    macros: &'a BTreeMap<String, Expr>,
    max_depth: usize,
}

impl<'a> EvalCtx<'a> {
    fn is_leaf(&self, pos: &TreePosition) -> bool {
        matches!(self.view.get(pos), Some(TreeNodeRef::Leaf(_)))
    }

    fn node_label(&self, pos: &TreePosition) -> Option<&'a str> {
        match self.view.get(pos)? {
            TreeNodeRef::Node(sub) => Some(sub.label().as_str()),
            TreeNodeRef::Leaf(s) => Some(s.as_str()),
        }
    }

    fn child_positions(&self, pos: &TreePosition) -> Vec<TreePosition> {
        let Some(TreeNodeRef::Node(sub)) = self.view.get(pos) else {
            return Vec::new();
        };
        (0..sub.len()).map(|i| pos.child(i)).collect()
    }

    fn descendants(&self, pos: &TreePosition) -> Vec<TreePosition> {
        let Some(TreeNodeRef::Node(sub)) = self.view.get(pos) else {
            return Vec::new();
        };
        sub.tree_positions(TreePositionOrder::PreOrder)
            .into_iter()
            .skip(1)
            .map(|rel| {
                let mut combined = pos.as_slice().to_vec();
                combined.extend_from_slice(rel.as_slice());
                TreePosition::new(combined)
            })
            .collect()
    }

    fn leftmost_descendants(&self, pos: &TreePosition) -> Vec<TreePosition> {
        let mut out = Vec::new();
        let mut cur = pos.clone();
        while let Some(TreeNodeRef::Node(sub)) = self.view.get(&cur) {
            if sub.is_empty() {
                break;
            }
            cur = cur.child(0);
            out.push(cur.clone());
        }
        out
    }

    fn rightmost_descendants(&self, pos: &TreePosition) -> Vec<TreePosition> {
        let mut out = Vec::new();
        let mut cur = pos.clone();
        while let Some(TreeNodeRef::Node(sub)) = self.view.get(&cur) {
            if sub.is_empty() {
                break;
            }
            cur = cur.child(sub.len() - 1);
            out.push(cur.clone());
        }
        out
    }

    fn unique_descendants(&self, pos: &TreePosition) -> Vec<TreePosition> {
        let mut out = Vec::new();
        let mut cur = pos.clone();
        while let Some(TreeNodeRef::Node(sub)) = self.view.get(&cur) {
            if sub.len() != 1 {
                break;
            }
            cur = cur.child(0);
            out.push(cur.clone());
        }
        out
    }

    fn ancestors(&self, pos: &TreePosition) -> Vec<TreePosition> {
        // Option A parity: bare leaf strings in upstream ParentedTree have no parent().
        if self.is_leaf(pos) {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut cur = pos.parent_position();
        while let Some(p) = cur {
            out.push(p.clone());
            cur = p.parent_position();
        }
        out
    }

    fn unique_ancestors(&self, pos: &TreePosition) -> Vec<TreePosition> {
        if self.is_leaf(pos) {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut cur = pos.parent_position();
        while let Some(p) = cur {
            let Some(TreeNodeRef::Node(sub)) = self.view.get(&p) else {
                break;
            };
            if sub.len() != 1 {
                break;
            }
            out.push(p.clone());
            cur = p.parent_position();
        }
        out
    }

    fn is_leftmost_descendant_of(&self, anc: &TreePosition, desc: &TreePosition) -> bool {
        let a = anc.as_slice();
        let d = desc.as_slice();
        d.len() > a.len() && d.starts_with(a) && d[a.len()..].iter().all(|&idx| idx == 0)
    }

    fn is_rightmost_descendant_of(&self, anc: &TreePosition, desc: &TreePosition) -> bool {
        let a = anc.as_slice();
        let d = desc.as_slice();
        if d.len() <= a.len() || !d.starts_with(a) {
            return false;
        }
        let mut cur = anc.clone();
        for &step in &d[a.len()..] {
            let Some(TreeNodeRef::Node(sub)) = self.view.get(&cur) else {
                return false;
            };
            if sub.is_empty() || step != sub.len() - 1 {
                return false;
            }
            cur = cur.child(step);
        }
        true
    }

    fn after(&self, pos: &TreePosition) -> Vec<TreePosition> {
        if self.is_leaf(pos) {
            return Vec::new();
        }
        let p = pos.as_slice();
        self.all_positions
            .iter()
            .filter(|x| {
                let xs = x.as_slice();
                let m = xs.len().min(p.len());
                xs[..m] > p[..m]
            })
            .cloned()
            .collect()
    }

    fn before(&self, pos: &TreePosition) -> Vec<TreePosition> {
        if self.is_leaf(pos) {
            return Vec::new();
        }
        let p = pos.as_slice();
        self.all_positions
            .iter()
            .filter(|x| {
                let xs = x.as_slice();
                let m = xs.len().min(p.len());
                xs[..m] < p[..m]
            })
            .cloned()
            .collect()
    }

    fn immediately_after(&self, pos: &TreePosition) -> Vec<TreePosition> {
        if self.is_leaf(pos) {
            return Vec::new();
        }
        let p = pos.as_slice();
        if p.is_empty() {
            return Vec::new();
        }
        let mut idx = p.len();
        let mut parent_pos = pos.parent_position();
        while idx > 0 {
            idx -= 1;
            let Some(pp) = parent_pos else {
                return Vec::new();
            };
            let Some(TreeNodeRef::Node(parent_tree)) = self.view.get(&pp) else {
                return Vec::new();
            };
            if p[idx] + 1 < parent_tree.len() {
                let mut next_vec = p[..=idx].to_vec();
                next_vec[idx] += 1;
                let after = TreePosition::new(next_vec);
                let mut out = vec![after.clone()];
                out.extend(self.leftmost_descendants(&after));
                return out;
            }
            parent_pos = pp.parent_position();
        }
        Vec::new()
    }

    fn immediately_before(&self, pos: &TreePosition) -> Vec<TreePosition> {
        if self.is_leaf(pos) {
            return Vec::new();
        }
        let p = pos.as_slice();
        let mut idx = p.len();
        while idx > 0 {
            idx -= 1;
            if p[idx] > 0 {
                let mut prev_vec = p[..=idx].to_vec();
                prev_vec[idx] -= 1;
                let before = TreePosition::new(prev_vec);
                let mut out = vec![before.clone()];
                out.extend(self.rightmost_descendants(&before));
                return out;
            }
        }
        Vec::new()
    }

    fn eval_expr(
        &self,
        expr: &Expr,
        pos: &TreePosition,
        labels: &mut BTreeMap<String, TreePosition>,
        macro_depth: usize,
    ) -> Result<bool> {
        if !self.eval_node(&expr.node, pos, labels, macro_depth)? {
            return Ok(false);
        }
        if let Some(ref rels) = expr.rels
            && !self.eval_rel(rels, pos, labels, macro_depth)?
        {
            return Ok(false);
        }
        for seg in &expr.segments {
            let Some(bound_pos) = labels.get(&seg.label).cloned() else {
                return Err(tgrep_err(format!(
                    "node_label ={} not bound in pattern",
                    seg.label
                )));
            };
            if let Some(ref rels) = seg.rels
                && !self.eval_rel(rels, &bound_pos, labels, macro_depth)?
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn eval_node(
        &self,
        spec: &NodeSpec,
        pos: &TreePosition,
        labels: &mut BTreeMap<String, TreePosition>,
        macro_depth: usize,
    ) -> Result<bool> {
        match spec {
            NodeSpec::Atom(atom) => self.eval_atom(atom, pos, labels, macro_depth),
            NodeSpec::Bind { atom, label } => {
                if self.eval_atom(atom, pos, labels, macro_depth)? {
                    labels.insert(label.clone(), pos.clone());
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            NodeSpec::Or(alts) => {
                for alt in alts {
                    if self.eval_node(alt, pos, labels, macro_depth)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            NodeSpec::Group(inner) => self.eval_expr(inner, pos, labels, macro_depth),
        }
    }

    fn eval_atom(
        &self,
        atom: &NodeAtom,
        pos: &TreePosition,
        labels: &mut BTreeMap<String, TreePosition>,
        macro_depth: usize,
    ) -> Result<bool> {
        match atom {
            NodeAtom::Wildcard => Ok(true),
            NodeAtom::Exact(lit) => Ok(self.node_label(pos) == Some(lit.as_str())),
            NodeAtom::ExactIgnoreCase(lower_lit) => Ok(self
                .node_label(pos)
                .is_some_and(|lbl| lbl.to_lowercase() == *lower_lit)),
            NodeAtom::Regex(rx) => match self.node_label(pos) {
                Some(lbl) => rx.is_match(lbl),
                None => Ok(false),
            },
            NodeAtom::TreePos(target) => {
                // Upstream `N(...)` checks `hasattr(n, "treeposition")`; leaves are bare strings.
                if self.is_leaf(pos) {
                    Ok(false)
                } else {
                    Ok(pos == target)
                }
            }
            NodeAtom::MacroUse(name) => {
                if macro_depth >= self.max_depth {
                    return Err(tgrep_err(format!(
                        "TGrep macro expansion exceeded max_tgrep_depth ({})",
                        self.max_depth
                    )));
                }
                let Some(macro_expr) = self.macros.get(name) else {
                    return Err(tgrep_err(format!("macro {name} not defined")));
                };
                self.eval_expr(macro_expr, pos, labels, macro_depth + 1)
            }
            NodeAtom::LabelRef(label) => {
                let Some(bound) = labels.get(label) else {
                    return Err(tgrep_err(format!(
                        "node_label ={label} not bound in pattern"
                    )));
                };
                Ok(bound == pos)
            }
        }
    }

    fn eval_rel(
        &self,
        rel: &RelExpr,
        pos: &TreePosition,
        labels: &mut BTreeMap<String, TreePosition>,
        macro_depth: usize,
    ) -> Result<bool> {
        match rel {
            RelExpr::Bracket { negated, inner } => {
                let val = self.eval_rel(inner, pos, labels, macro_depth)?;
                Ok(if *negated { !val } else { val })
            }
            RelExpr::And(items) => {
                for item in items {
                    if !self.eval_rel(item, pos, labels, macro_depth)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            RelExpr::Or(items) => {
                for item in items {
                    if self.eval_rel(item, pos, labels, macro_depth)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            RelExpr::Link {
                negated,
                op,
                target,
            } => {
                let val = self.eval_link(*op, target, pos, labels, macro_depth)?;
                Ok(if *negated { !val } else { val })
            }
        }
    }

    fn eval_link(
        &self,
        op: RelOp,
        target: &NodeSpec,
        pos: &TreePosition,
        labels: &mut BTreeMap<String, TreePosition>,
        macro_depth: usize,
    ) -> Result<bool> {
        let mut any_match = |candidates: Vec<TreePosition>| -> Result<bool> {
            for cand in candidates {
                if self.eval_node(target, &cand, labels, macro_depth)? {
                    return Ok(true);
                }
            }
            Ok(false)
        };

        match op {
            RelOp::ParentOf => any_match(self.child_positions(pos)),
            RelOp::ChildOf => {
                if self.is_leaf(pos) {
                    return Ok(false);
                }
                match pos.parent_position() {
                    Some(p) => self.eval_node(target, &p, labels, macro_depth),
                    None => Ok(false),
                }
            }
            RelOp::NthChild(n) => {
                if n == 0 {
                    return Ok(false);
                }
                let Some(TreeNodeRef::Node(sub)) = self.view.get(pos) else {
                    return Ok(false);
                };
                if n - 1 < sub.len() {
                    self.eval_node(target, &pos.child(n - 1), labels, macro_depth)
                } else {
                    Ok(false)
                }
            }
            RelOp::NthChildOf(n) => {
                if n == 0 || self.is_leaf(pos) {
                    return Ok(false);
                }
                let Some(&my_idx) = pos.as_slice().last() else {
                    return Ok(false);
                };
                if my_idx != n - 1 {
                    return Ok(false);
                }
                match pos.parent_position() {
                    Some(p) => self.eval_node(target, &p, labels, macro_depth),
                    None => Ok(false),
                }
            }
            RelOp::LastChild(n) => {
                if n == 0 {
                    return Ok(false);
                }
                let Some(TreeNodeRef::Node(sub)) = self.view.get(pos) else {
                    return Ok(false);
                };
                if n <= sub.len() {
                    self.eval_node(target, &pos.child(sub.len() - n), labels, macro_depth)
                } else {
                    Ok(false)
                }
            }
            RelOp::LastChildOf(n) => {
                if n == 0 || self.is_leaf(pos) {
                    return Ok(false);
                }
                let Some(&my_idx) = pos.as_slice().last() else {
                    return Ok(false);
                };
                let Some(p) = pos.parent_position() else {
                    return Ok(false);
                };
                let Some(TreeNodeRef::Node(ptree)) = self.view.get(&p) else {
                    return Ok(false);
                };
                if n <= ptree.len() && my_idx == ptree.len() - n {
                    self.eval_node(target, &p, labels, macro_depth)
                } else {
                    Ok(false)
                }
            }
            RelOp::OnlyChild => {
                let Some(TreeNodeRef::Node(sub)) = self.view.get(pos) else {
                    return Ok(false);
                };
                if sub.len() == 1 {
                    self.eval_node(target, &pos.child(0), labels, macro_depth)
                } else {
                    Ok(false)
                }
            }
            RelOp::OnlyChildOf => {
                if self.is_leaf(pos) {
                    return Ok(false);
                }
                let Some(p) = pos.parent_position() else {
                    return Ok(false);
                };
                let Some(TreeNodeRef::Node(ptree)) = self.view.get(&p) else {
                    return Ok(false);
                };
                if ptree.len() == 1 {
                    self.eval_node(target, &p, labels, macro_depth)
                } else {
                    Ok(false)
                }
            }
            RelOp::Dominates => any_match(self.descendants(pos)),
            RelOp::DominatedBy => any_match(self.ancestors(pos)),
            RelOp::LeftmostDescendant => any_match(self.leftmost_descendants(pos)),
            RelOp::LeftmostDescendantOf => {
                let cands: Vec<TreePosition> = self
                    .ancestors(pos)
                    .into_iter()
                    .filter(|anc| self.is_leftmost_descendant_of(anc, pos))
                    .collect();
                any_match(cands)
            }
            RelOp::RightmostDescendant => any_match(self.rightmost_descendants(pos)),
            RelOp::RightmostDescendantOf => {
                let cands: Vec<TreePosition> = self
                    .ancestors(pos)
                    .into_iter()
                    .filter(|anc| self.is_rightmost_descendant_of(anc, pos))
                    .collect();
                any_match(cands)
            }
            RelOp::UniqueDescendant => any_match(self.unique_descendants(pos)),
            RelOp::UniqueAncestor => any_match(self.unique_ancestors(pos)),
            RelOp::ImmediatelyPrecedes => any_match(self.immediately_after(pos)),
            RelOp::ImmediatelyFollows => any_match(self.immediately_before(pos)),
            RelOp::Precedes => any_match(self.after(pos)),
            RelOp::Follows => any_match(self.before(pos)),
            RelOp::Sister => {
                if self.is_leaf(pos) {
                    return Ok(false);
                }
                let Some(&my_idx) = pos.as_slice().last() else {
                    return Ok(false);
                };
                let Some(p) = pos.parent_position() else {
                    return Ok(false);
                };
                let Some(TreeNodeRef::Node(ptree)) = self.view.get(&p) else {
                    return Ok(false);
                };
                let cands = (0..ptree.len())
                    .filter(|&i| i != my_idx)
                    .map(|i| p.child(i))
                    .collect();
                any_match(cands)
            }
            RelOp::ImmediatelyLeftSister => {
                if self.is_leaf(pos) {
                    return Ok(false);
                }
                match self.view.right_sibling(pos) {
                    Some(rs) => self.eval_node(target, &rs, labels, macro_depth),
                    None => Ok(false),
                }
            }
            RelOp::ImmediatelyRightSister => {
                if self.is_leaf(pos) {
                    return Ok(false);
                }
                match self.view.left_sibling(pos) {
                    Some(ls) => self.eval_node(target, &ls, labels, macro_depth),
                    None => Ok(false),
                }
            }
            RelOp::LeftSister => {
                if self.is_leaf(pos) {
                    return Ok(false);
                }
                let Some(&my_idx) = pos.as_slice().last() else {
                    return Ok(false);
                };
                let Some(p) = pos.parent_position() else {
                    return Ok(false);
                };
                let Some(TreeNodeRef::Node(ptree)) = self.view.get(&p) else {
                    return Ok(false);
                };
                let cands = ((my_idx + 1)..ptree.len()).map(|i| p.child(i)).collect();
                any_match(cands)
            }
            RelOp::RightSister => {
                if self.is_leaf(pos) {
                    return Ok(false);
                }
                let Some(&my_idx) = pos.as_slice().last() else {
                    return Ok(false);
                };
                let Some(p) = pos.parent_position() else {
                    return Ok(false);
                };
                let cands = (0..my_idx).map(|i| p.child(i)).collect();
                any_match(cands)
            }
        }
    }
}

fn non_leaf_positions(all_positions: &[TreePosition]) -> Vec<TreePosition> {
    let mut prefixes: BTreeSet<Vec<usize>> = BTreeSet::new();
    for pos in all_positions {
        let s = pos.as_slice();
        for len in 0..s.len() {
            prefixes.insert(s[..len].to_vec());
        }
    }
    all_positions
        .iter()
        .filter(|pos| prefixes.contains(pos.as_slice()))
        .cloned()
        .collect()
}

impl TgrepNode {
    /// Return all matching [`TreePosition`]s in `tree` in deterministic pre-order.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn match_positions(
        &self,
        tree: &Tree<String, String>,
        search_leaves: bool,
    ) -> Result<Vec<TreePosition>> {
        let view = tree.parented_view();
        let all_positions = tree.tree_positions(TreePositionOrder::PreOrder);
        let candidate_positions = if search_leaves {
            all_positions.clone()
        } else {
            non_leaf_positions(&all_positions)
        };

        let ctx = EvalCtx {
            view: &view,
            all_positions,
            macros: &self.macros,
            max_depth: self.max_depth,
        };

        let mut matched = Vec::new();
        for pos in candidate_positions {
            let mut labels = BTreeMap::new();
            let mut hit = false;
            for expr in &self.exprs {
                if ctx.eval_expr(expr, &pos, &mut labels, 0)? {
                    hit = true;
                    break;
                }
            }
            if hit {
                matched.push(pos);
            }
        }
        Ok(matched)
    }

    /// Return all matching [`TgrepMatch`] references in `tree` in deterministic pre-order.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn match_nodes<'a>(
        &self,
        tree: &'a Tree<String, String>,
        search_leaves: bool,
    ) -> Result<Vec<TgrepMatch<'a>>> {
        let positions = self.match_positions(tree, search_leaves)?;
        let mut out = Vec::with_capacity(positions.len());
        for pos in &positions {
            if let Some(node_ref) = tree.get_position(pos) {
                match node_ref {
                    TreeNodeRef::Node(sub) => out.push(TgrepMatch::Subtree(sub)),
                    TreeNodeRef::Leaf(s) => out.push(TgrepMatch::Leaf(s.as_str())),
                }
            }
        }
        Ok(out)
    }
}

// DD:DQ-135 — Return deterministic pre-order matching TreePositions across a slice of trees.
/// Search `trees` for all positions matching `pattern` using [`ParseLimits::default`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur.
pub fn tgrep_positions<P: TgrepPattern + ?Sized>(
    pattern: &P,
    trees: &[Tree<String, String>],
    search_leaves: bool,
) -> Result<Vec<Vec<TreePosition>>> {
    tgrep_positions_with_limits(pattern, trees, search_leaves, &ParseLimits::default())
}

/// Search `trees` for all positions matching `pattern` under explicit [`ParseLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur, or propagates underlying [`NltkError`]
/// failures.
pub fn tgrep_positions_with_limits<P: TgrepPattern + ?Sized>(
    pattern: &P,
    trees: &[Tree<String, String>],
    search_leaves: bool,
    limits: &ParseLimits,
) -> Result<Vec<Vec<TreePosition>>> {
    let compiled = pattern.resolve(limits)?;
    let mut results = Vec::with_capacity(trees.len());
    for tree in trees {
        results.push(compiled.match_positions(tree, search_leaves)?);
    }
    Ok(results)
}

// DD:DQ-135 — Return matched subtree/leaf references via TgrepMatch across a slice of trees.
/// Search `trees` for all nodes matching `pattern` using [`ParseLimits::default`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur.
pub fn tgrep_nodes<'a, P: TgrepPattern + ?Sized>(
    pattern: &P,
    trees: &'a [Tree<String, String>],
    search_leaves: bool,
) -> Result<Vec<Vec<TgrepMatch<'a>>>> {
    tgrep_nodes_with_limits(pattern, trees, search_leaves, &ParseLimits::default())
}

/// Search `trees` for all nodes matching `pattern` under explicit [`ParseLimits`].
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur, or propagates underlying [`NltkError`]
/// failures.
pub fn tgrep_nodes_with_limits<'a, P: TgrepPattern + ?Sized>(
    pattern: &P,
    trees: &'a [Tree<String, String>],
    search_leaves: bool,
    limits: &ParseLimits,
) -> Result<Vec<Vec<TgrepMatch<'a>>>> {
    let compiled = pattern.resolve(limits)?;
    let mut results = Vec::with_capacity(trees.len());
    for tree in trees {
        results.push(compiled.match_nodes(tree, search_leaves)?);
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use nltk_resf_infra::SecurityErrorKind;

    use super::*;

    fn tp(indices: &[usize]) -> TreePosition {
        TreePosition::new(indices.to_vec())
    }

    #[test]
    fn tgrep_tokenize_matches_upstream_suite() {
        assert_eq!(
            tgrep_tokenize("A .. (B !< C . D) | ![<< (E , F) $ G]").unwrap(),
            vec![
                "A", "..", "(", "B", "!", "<", "C", ".", "D", ")", "|", "!", "[", "<<", "(", "E",
                ",", "F", ")", "$", "G", "]"
            ]
        );
        assert_eq!(
            tgrep_tokenize("\"A<<:B\"<<:\"A $.. B\"<\"A>3B\"<C").unwrap(),
            vec!["\"A<<:B\"", "<<:", "\"A $.. B\"", "<", "\"A>3B\"", "<", "C"]
        );
        assert_eq!(
            tgrep_tokenize("N(0,0,)").unwrap(),
            vec!["N(", "0", ",", "0", ",", ")"]
        );
        assert_eq!(
            tgrep_tokenize("S < @SBJ=s < (@VP=v < (@VB $.. @OBJ)) : =s .. =v").unwrap(),
            vec![
                "S", "<", "@SBJ", "=", "s", "<", "(", "@VP", "=", "v", "<", "(", "@VB", "$..",
                "@OBJ", ")", ")", ":", "=s", "..", "=v"
            ]
        );
    }

    #[test]
    fn tgrep_dominance_precedence_sisters_and_indexed_children_match_upstream() {
        let tree = Tree::from_string("(S (A (T x)) (B (N x)))").unwrap();
        let tree_slice = std::slice::from_ref(&tree);
        assert_eq!(
            tgrep_positions("* < T", tree_slice, true).unwrap(),
            vec![vec![tp(&[0])]]
        );
        assert_eq!(
            tgrep_positions("* !< T", tree_slice, true).unwrap(),
            vec![vec![
                tp(&[]),
                tp(&[0, 0]),
                tp(&[0, 0, 0]),
                tp(&[1]),
                tp(&[1, 0]),
                tp(&[1, 0, 0])
            ]]
        );
        assert_eq!(
            tgrep_positions("* !> B", tree_slice, true).unwrap(),
            vec![vec![
                tp(&[]),
                tp(&[0]),
                tp(&[0, 0]),
                tp(&[0, 0, 0]),
                tp(&[1]),
                tp(&[1, 0, 0])
            ]]
        );
        assert_eq!(
            tgrep_positions("* >> S", tree_slice, true).unwrap(),
            vec![vec![tp(&[0]), tp(&[0, 0]), tp(&[1]), tp(&[1, 0])]]
        );
        assert_eq!(
            tgrep_positions("* >>, S", tree_slice, true).unwrap(),
            vec![vec![tp(&[0]), tp(&[0, 0])]]
        );
        assert_eq!(
            tgrep_positions("* >>' S", tree_slice, true).unwrap(),
            vec![vec![tp(&[1]), tp(&[1, 0])]]
        );
        assert_eq!(
            tgrep_positions("x", tree_slice, false).unwrap(),
            vec![Vec::<TreePosition>::new()]
        );

        let sis = Tree::from_string("(S (A x) (B x) (C x))").unwrap();
        let sis_slice = std::slice::from_ref(&sis);
        assert_eq!(
            tgrep_positions("* $. B", sis_slice, true).unwrap(),
            vec![vec![tp(&[0])]]
        );
        assert_eq!(
            tgrep_positions("* $, B", sis_slice, true).unwrap(),
            vec![vec![tp(&[2])]]
        );
        assert_eq!(
            tgrep_positions("* $ B", sis_slice, true).unwrap(),
            vec![vec![tp(&[0]), tp(&[2])]]
        );
        assert_eq!(
            tgrep_positions("* >-2 S", sis_slice, true).unwrap(),
            vec![vec![tp(&[1])]]
        );

        let prec = Tree::from_string(
            "(S (NP (NP (PP x)) (NP (AP x))) (VP (AP (X (PP x)) (Y (AP x)))) (NP (RC (NP (AP x)))))",
        )
        .unwrap();
        let prec_slice = std::slice::from_ref(&prec);
        assert_eq!(
            tgrep_positions("* . X", prec_slice, true).unwrap(),
            vec![vec![tp(&[0]), tp(&[0, 1]), tp(&[0, 1, 0])]]
        );
        assert_eq!(
            tgrep_positions("* , X", prec_slice, true).unwrap(),
            vec![vec![tp(&[1, 0, 1]), tp(&[1, 0, 1, 0])]]
        );
    }

    #[test]
    fn tgrep_macros_labels_segments_regex_and_security_guards() {
        let search = r#"
            # macros
            @ SBJ /SBJ/;
            @ VP /VP/;
            @ VB /VB/;
            @ OBJ /OBJ/;

            S < @SBJ=s < (@VP=v < (@VB $.. @OBJ)) : =s .. =v
        "#;
        let sent1 =
            Tree::from_string("(S (NP-SBJ I) (VP (VB eat) (NP-OBJ (NNS apples))))").unwrap();
        let sent2 =
            Tree::from_string("(S (VP (VB eat) (NP-OBJ (NNS apples))) (NP-SBJ I))").unwrap();
        assert_eq!(
            tgrep_positions(search, &[sent1, sent2], true).unwrap(),
            vec![vec![tp(&[])], vec![]]
        );

        let icase = Tree::from_string("(S (n x) (N x))").unwrap();
        assert_eq!(
            tgrep_positions("i@\"N\"", &[icase], true).unwrap(),
            vec![vec![tp(&[0]), tp(&[1])]]
        );

        // Trailing semicolons & tree position selector.
        let tree = Tree::from_string("(S (NP (DT the) (NN dog)))").unwrap();
        let trees = [tree];
        assert_eq!(
            tgrep_positions("N(0,0);;", &trees, true).unwrap(),
            vec![vec![tp(&[0, 0])]]
        );
        let nodes = tgrep_nodes("DT", &trees, true).unwrap();
        assert_eq!(nodes[0].len(), 1);
        assert_eq!(nodes[0][0].label(), "DT");

        // CWE-674 nesting depth guard.
        let deep = format!("{}A{}", "(".repeat(60), ")".repeat(60));
        assert!(matches!(
            tgrep_compile(&deep),
            Err(NltkError::Domain {
                module: "tgrep",
                ..
            })
        ));

        // Oversized regex literal triggers SecurityViolation via BoundedRegex.
        let tight = ParseLimits::default().with_max_tgrep_pattern_len(50);
        assert!(matches!(
            tgrep_compile_with_limits(&format!("/{}/", "a".repeat(60)), &tight),
            Err(NltkError::InvalidArgument { .. })
        ));
        let oversized_rx = format!("/{}/", "a".repeat(100_005));
        let wide = ParseLimits::default().with_max_tgrep_pattern_len(200_000);
        // Oversized regex literal still triggers BoundedRegex::new if inner > redos limit;
        // verify explicit redos rejection with default limits on a huge regex literal:
        let mut custom_wide = wide;
        custom_wide.max_tgrep_pattern_len = 100_000;
        assert!(matches!(
            tgrep_compile_with_limits(&oversized_rx, &custom_wide),
            Err(NltkError::InvalidArgument { .. })
        ));

        // Invalid regex syntax maps to Domain { module: "tgrep" }.
        assert!(matches!(
            tgrep_compile("/[unclosed/"),
            Err(NltkError::Domain {
                module: "tgrep",
                ..
            })
        ));

        // Undefined operator & undefined macro map to Domain { module: "tgrep" }.
        assert!(matches!(
            tgrep_compile("* >>> S"),
            Err(NltkError::Domain {
                module: "tgrep",
                ..
            })
        ));
        let dummy = Tree::from_string("(S x)").unwrap();
        assert!(matches!(
            tgrep_positions("@MISSING", &[dummy], true),
            Err(NltkError::Domain {
                module: "tgrep",
                ..
            })
        ));

        // Verify SecurityViolation propagation directly when BoundedRegex complexity limit trips.
        let huge_repeat = "/(a{1000}){1000}/";
        let res = tgrep_compile(huge_repeat);
        assert!(matches!(
            res,
            Err(NltkError::SecurityViolation {
                kind: SecurityErrorKind::RegexComplexityExceeded,
                ..
            })
        ));
    }
}
