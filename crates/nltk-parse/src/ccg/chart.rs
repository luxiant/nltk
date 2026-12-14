//! Deterministic CYK chart parser for Combinatory Categorial Grammars (`CCGEdge`, `CCGLeafEdge`,
//! `CCGChart`, `CCGChartParser`, semantic composition, and side-effect-free `format_ccg_derivation`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use nltk_resf_core::logic::{Expression, ReduceConfig};
use nltk_resf_core::tree::{Tree, TreeNode};
use nltk_resf_infra::{NltkError, Result};

use crate::ccg::api::CcgCategory;
use crate::ccg::combinator::CcgRuleKind;
use crate::ccg::lexicon::{CCGLexicon, Token};
use crate::ccg::logic::{
    compute_composition_semantics, compute_function_semantics, compute_substitution_semantics,
    compute_type_raised_semantics,
};
use crate::limits::ParseLimits;

fn ccg_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("ccg", msg)
}

// DD:DQ-134 — Statically typed CCG derivation tree label preserving Token, semantics, and rule.
/// Node label inside a [`CcgTree`] pairing the derived [`Token`] (word/phrase, [`CcgCategory`],
/// optional [`Expression`] semantics) with the combinator rule symbol (`">"`, `"<B"`, `"Leaf"`, etc.).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CcgTreeLabel {
    /// Derived or lexical token with category and optional semantics.
    pub token: Token,
    /// Combinator rule symbol (or `"Leaf"` for lexical leaves).
    pub rule: String,
}

impl CcgTreeLabel {
    /// Construct a new [`CcgTreeLabel`].
    pub fn new(token: Token, rule: impl Into<String>) -> Self {
        Self {
            token,
            rule: rule.into(),
        }
    }
}

impl fmt::Display for CcgTreeLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {})", self.token, self.rule)
    }
}

// DD:DQ-134 — Typed CCG parse tree preserving category, semantics, and rule provenance.
/// Parse tree produced by [`CCGChartParser::parse`].
pub type CcgTree = Tree<CcgTreeLabel, String>;

/// Convert a [`CcgTree`] into a plain string-labeled [`Tree<String, String>`].
pub fn ccg_tree_to_string_tree(tree: &CcgTree) -> Tree<String, String> {
    let children = tree
        .children()
        .iter()
        .map(|child| match child {
            TreeNode::Node(sub) => TreeNode::Node(ccg_tree_to_string_tree(sub)),
            TreeNode::Leaf(leaf) => TreeNode::Leaf(leaf.clone()),
        })
        .collect();
    Tree::new(tree.label().to_string(), children)
}

/// Internal combinator edge inside a [`CCGChart`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CCGEdge {
    span: (usize, usize),
    categ: CcgCategory,
    rule: CcgRuleKind,
}

impl CCGEdge {
    /// Construct a [`CCGEdge`] over `span` with resulting `categ` and applied `rule`.
    pub fn new(span: (usize, usize), categ: CcgCategory, rule: CcgRuleKind) -> Self {
        Self { span, categ, rule }
    }

    /// Return `(start, end)` token indices.
    pub fn span(&self) -> (usize, usize) {
        self.span
    }

    /// Return the start index.
    pub fn start(&self) -> usize {
        self.span.0
    }

    /// Return the end index.
    pub fn end(&self) -> usize {
        self.span.1
    }

    /// Borrow the resulting [`CcgCategory`].
    pub fn categ(&self) -> &CcgCategory {
        &self.categ
    }

    /// Return the [`CcgRuleKind`] that produced this edge.
    pub fn rule(&self) -> CcgRuleKind {
        self.rule
    }
}

/// Lexical leaf edge inside a [`CCGChart`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CCGLeafEdge {
    pos: usize,
    token: Token,
    leaf: String,
}

impl CCGLeafEdge {
    /// Construct a [`CCGLeafEdge`] at token index `pos`.
    pub fn new(pos: usize, token: Token, leaf: impl Into<String>) -> Self {
        Self {
            pos,
            token,
            leaf: leaf.into(),
        }
    }

    /// Return `(pos, pos + 1)`.
    pub fn span(&self) -> (usize, usize) {
        (self.pos, self.pos + 1)
    }

    /// Return `pos`.
    pub fn start(&self) -> usize {
        self.pos
    }

    /// Return `pos + 1`.
    pub fn end(&self) -> usize {
        self.pos + 1
    }

    /// Borrow the lexical [`Token`].
    pub fn token(&self) -> &Token {
        &self.token
    }

    /// Borrow the lexical [`CcgCategory`].
    pub fn categ(&self) -> &CcgCategory {
        self.token.categ()
    }

    /// Borrow the surface leaf string.
    pub fn leaf(&self) -> &str {
        &self.leaf
    }
}

// DD:DQ-16 — Mark extensible CcgChartEdge enum #[non_exhaustive].
/// Union of internal and leaf edges stored in [`CCGChart`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum CcgChartEdge {
    /// Combinator derivation edge.
    Internal(CCGEdge),
    /// Lexical leaf edge.
    Leaf(CCGLeafEdge),
}

impl CcgChartEdge {
    /// Return `(start, end)` token span.
    pub fn span(&self) -> (usize, usize) {
        match self {
            Self::Internal(e) => e.span(),
            Self::Leaf(e) => e.span(),
        }
    }

    /// Return span start index.
    pub fn start(&self) -> usize {
        self.span().0
    }

    /// Return span end index.
    pub fn end(&self) -> usize {
        self.span().1
    }

    /// Borrow this edge's [`CcgCategory`].
    pub fn categ(&self) -> &CcgCategory {
        match self {
            Self::Internal(e) => e.categ(),
            Self::Leaf(e) => e.categ(),
        }
    }
}

// DD:DQ-134 — Deterministic CCG chart enforcing ParseLimits and CVE-2026-12886 node budget.
/// Deterministic CYK chart for Combinatory Categorial Grammar parsing.
#[derive(Debug, Clone)]
pub struct CCGChart {
    tokens: Vec<String>,
    limits: ParseLimits,
    edges: Vec<CcgChartEdge>,
    edge_set: BTreeSet<CcgChartEdge>,
    by_span: BTreeMap<(usize, usize), Vec<CcgChartEdge>>,
    edge_to_cpls: BTreeMap<CcgChartEdge, BTreeSet<Vec<CcgChartEdge>>>,
    steps: usize,
}

impl CCGChart {
    /// Construct an empty [`CCGChart`] for `tokens` under `limits`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn with_limits(tokens: Vec<String>, limits: ParseLimits) -> Result<Self> {
        limits.check_token_count(tokens.len())?;
        Ok(Self {
            tokens,
            limits,
            edges: Vec::new(),
            edge_set: BTreeSet::new(),
            by_span: BTreeMap::new(),
            edge_to_cpls: BTreeMap::new(),
            steps: 0,
        })
    }

    /// Borrow input tokens.
    pub fn leaves(&self) -> &[String] {
        &self.tokens
    }

    /// Return input token count.
    pub fn num_leaves(&self) -> usize {
        self.tokens.len()
    }

    /// Return total unique edges stored in the chart.
    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }

    /// Borrow all edges in deterministic insertion order.
    pub fn edges(&self) -> &[CcgChartEdge] {
        &self.edges
    }

    /// Return all edges spanning `(start, end)`.
    pub fn edges_for_span(&self, span: (usize, usize)) -> Vec<CcgChartEdge> {
        self.by_span.get(&span).cloned().unwrap_or_default()
    }

    fn tick_step(&mut self) -> Result<()> {
        self.steps += 1;
        if self.steps > self.limits.max_steps {
            return Err(ccg_err(format!(
                "CCGChartParser exceeded max_steps ({})",
                self.limits.max_steps
            )));
        }
        Ok(())
    }

    /// Insert `edge` with child-pointer list `cpl`. Returns `Ok(true)` if new edge or new CPL.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn insert(&mut self, edge: CcgChartEdge, cpl: Vec<CcgChartEdge>) -> Result<bool> {
        self.tick_step()?;
        let is_new = !self.edge_set.contains(&edge);
        if is_new {
            if self.edges.len() >= self.limits.max_edges {
                return Err(ccg_err(format!(
                    "CCGChart exceeded max_edges ({})",
                    self.limits.max_edges
                )));
            }
            self.edge_set.insert(edge.clone());
            self.edges.push(edge.clone());
            self.by_span
                .entry(edge.span())
                .or_default()
                .push(edge.clone());
        }
        let added_cpl = if cpl.is_empty() {
            self.edge_to_cpls.entry(edge).or_default();
            false
        } else {
            self.edge_to_cpls.entry(edge).or_default().insert(cpl)
        };
        Ok(is_new || added_cpl)
    }

    /// Extract all complete [`CcgTree`] derivations whose root category equals `start`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn parses(&self, start: &CcgCategory) -> Result<Vec<CcgTree>> {
        let mut results = Vec::new();
        let mut node_budget = self.limits.max_parse_tree_nodes;
        let reduce_cfg = ReduceConfig::default();

        for edge in self.edges_for_span((0, self.tokens.len())) {
            if edge.categ() == start {
                let mut visiting = BTreeSet::new();
                let trees =
                    self.extract_trees(&edge, 0, &mut visiting, &mut node_budget, &reduce_cfg)?;
                for t in trees {
                    results.push(t);
                    if results.len() > self.limits.max_parses {
                        return Err(ccg_err(format!(
                            "CCGChart exceeded max_parses ({})",
                            self.limits.max_parses
                        )));
                    }
                }
            }
        }
        Ok(results)
    }

    fn extract_trees(
        &self,
        edge: &CcgChartEdge,
        depth: usize,
        visiting: &mut BTreeSet<CcgChartEdge>,
        node_budget: &mut usize,
        reduce_cfg: &ReduceConfig,
    ) -> Result<Vec<CcgTree>> {
        if depth > self.limits.max_parse_depth {
            return Err(ccg_err(format!(
                "CCGChart tree extraction exceeded max_parse_depth ({})",
                self.limits.max_parse_depth
            )));
        }

        if let CcgChartEdge::Leaf(le) = edge {
            spend_node(node_budget, self.limits.max_parse_tree_nodes)?;
            let label = CcgTreeLabel::new(le.token().clone(), "Leaf");
            return Ok(vec![Tree::new(
                label,
                vec![TreeNode::Leaf(le.leaf().to_string())],
            )]);
        }

        if !visiting.insert(edge.clone()) {
            return Ok(Vec::new());
        }

        let CcgChartEdge::Internal(ie) = edge else {
            visiting.remove(edge);
            return Ok(Vec::new());
        };

        let cpls: Vec<Vec<CcgChartEdge>> = self
            .edge_to_cpls
            .get(edge)
            .map(|s| s.iter().cloned().collect())
            .unwrap_or_default();

        let mut trees = Vec::new();
        let phrase = self.tokens[ie.start()..ie.end()].join(" ");

        for cpl in cpls {
            let mut combos: Vec<Vec<CcgTree>> = vec![Vec::new()];
            let mut valid = true;

            for child_edge in &cpl {
                let child_trees =
                    self.extract_trees(child_edge, depth + 1, visiting, node_budget, reduce_cfg)?;
                if child_trees.is_empty() {
                    valid = false;
                    break;
                }
                let mut next = Vec::new();
                for prefix in &combos {
                    for ct in &child_trees {
                        let mut ext = prefix.clone();
                        ext.push(ct.clone());
                        next.push(ext);
                        if next.len() > self.limits.max_parses {
                            visiting.remove(edge);
                            return Err(ccg_err(format!(
                                "CCGChart exceeded max_parses ({})",
                                self.limits.max_parses
                            )));
                        }
                    }
                }
                combos = next;
            }

            if valid {
                for children in combos {
                    spend_node(node_budget, self.limits.max_parse_tree_nodes)?;
                    let sem = compute_edge_semantics(&children, ie.rule(), reduce_cfg)?;
                    let tok = Token::new(phrase.clone(), ie.categ().clone(), sem);
                    let label = CcgTreeLabel::new(tok, ie.rule().symbol());
                    let node_children = children.into_iter().map(TreeNode::Node).collect();
                    trees.push(Tree::new(label, node_children));
                    if trees.len() > self.limits.max_parses {
                        visiting.remove(edge);
                        return Err(ccg_err(format!(
                            "CCGChart exceeded max_parses ({})",
                            self.limits.max_parses
                        )));
                    }
                }
            }
        }

        visiting.remove(edge);
        Ok(trees)
    }
}

fn spend_node(remaining: &mut usize, max_nodes: usize) -> Result<()> {
    if *remaining == 0 {
        return Err(ccg_err(format!(
            "CCGChart tree extraction exceeded max_parse_tree_nodes ({max_nodes})"
        )));
    }
    *remaining -= 1;
    Ok(())
}

fn compute_edge_semantics(
    children: &[CcgTree],
    rule: CcgRuleKind,
    reduce_cfg: &ReduceConfig,
) -> Result<Option<Expression>> {
    let Some(first) = children.first() else {
        return Ok(None);
    };
    if first.label().token.semantics().is_none() {
        return Ok(None);
    }

    if children.len() == 1 {
        let Some(sem) = first.label().token.semantics() else {
            return Ok(None);
        };
        return Ok(Some(compute_type_raised_semantics(sem, reduce_cfg)?));
    }

    if children.len() == 2 {
        let (fn_child, arg_child) = if rule.is_backward() {
            (&children[1], &children[0])
        } else {
            (&children[0], &children[1])
        };
        let (Some(fn_sem), Some(arg_sem)) = (
            fn_child.label().token.semantics(),
            arg_child.label().token.semantics(),
        ) else {
            return Ok(None);
        };
        let combined = match rule {
            CcgRuleKind::ForwardApplication | CcgRuleKind::BackwardApplication => {
                compute_function_semantics(fn_sem, arg_sem, reduce_cfg)?
            }
            CcgRuleKind::ForwardComposition
            | CcgRuleKind::BackwardComposition
            | CcgRuleKind::BackwardBx => {
                compute_composition_semantics(fn_sem, arg_sem, reduce_cfg)?
            }
            CcgRuleKind::ForwardSubstitution | CcgRuleKind::BackwardSx => {
                compute_substitution_semantics(fn_sem, arg_sem, reduce_cfg)?
            }
            CcgRuleKind::ForwardTypeRaise | CcgRuleKind::BackwardTypeRaise => {
                compute_type_raised_semantics(fn_sem, reduce_cfg)?
            }
        };
        return Ok(Some(combined));
    }

    Ok(None)
}

// DD:DQ-134 — Deterministic CYK CCGChartParser returning typed CcgTree derivations.
/// CYK chart parser for Combinatory Categorial Grammars.
#[derive(Debug, Clone)]
pub struct CCGChartParser {
    lexicon: CCGLexicon,
    rules: Vec<CcgRuleKind>,
    limits: ParseLimits,
}

impl CCGChartParser {
    /// Construct a [`CCGChartParser`] with [`ParseLimits::default`].
    pub fn new(lexicon: CCGLexicon, rules: &[CcgRuleKind]) -> Self {
        Self {
            lexicon,
            rules: rules.to_vec(),
            limits: ParseLimits::default(),
        }
    }

    /// Construct a [`CCGChartParser`] under explicit [`ParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn with_limits(
        lexicon: CCGLexicon,
        rules: &[CcgRuleKind],
        limits: ParseLimits,
    ) -> Result<Self> {
        limits.validate()?;
        Ok(Self {
            lexicon,
            rules: rules.to_vec(),
            limits,
        })
    }

    /// Borrow the [`CCGLexicon`].
    pub fn lexicon(&self) -> &CCGLexicon {
        &self.lexicon
    }

    /// Borrow the active combinator rules.
    pub fn rules(&self) -> &[CcgRuleKind] {
        &self.rules
    }

    /// Borrow the active [`ParseLimits`].
    pub fn limits(&self) -> &ParseLimits {
        &self.limits
    }

    /// Populate and return the deterministic [`CCGChart`] for `tokens`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn chart_parse(&self, tokens: &[&str]) -> Result<CCGChart> {
        self.limits.check_token_count(tokens.len())?;
        let owned: Vec<String> = tokens.iter().map(|&t| t.to_string()).collect();
        let mut chart = CCGChart::with_limits(owned, self.limits)?;
        let n = chart.num_leaves();

        // Initialize leaf edges from lexicon.
        for (idx, &word) in tokens.iter().enumerate() {
            let Some(cats) = self.lexicon.categories(word) else {
                return Err(ccg_err(format!(
                    "CCG lexicon does not cover input token `{word}`"
                )));
            };
            for tok in cats {
                let leaf = CcgChartEdge::Leaf(CCGLeafEdge::new(idx, tok.clone(), word));
                chart.insert(leaf, Vec::new())?;
            }
        }

        let max_depth = self.limits.max_ccg_cat_depth;

        // CYK span loop with local fixpoint so newly type-raised edges immediately participate.
        for span in 2..=n {
            for start in 0..=(n - span) {
                for part in 1..span {
                    let lstart = start;
                    let mid = start + part;
                    let rend = start + span;

                    let mut processed_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
                    loop {
                        let left_edges = chart.edges_for_span((lstart, mid));
                        let right_edges = chart.edges_for_span((mid, rend));
                        let mut changed = false;

                        for (li, left) in left_edges.iter().enumerate() {
                            for (ri, right) in right_edges.iter().enumerate() {
                                if !processed_pairs.insert((li, ri)) {
                                    continue;
                                }
                                for &rule in &self.rules {
                                    let combined =
                                        rule.combine(left.categ(), right.categ(), max_depth)?;
                                    for res_cat in combined {
                                        let (edge_span, cpl) = match rule {
                                            CcgRuleKind::ForwardTypeRaise => {
                                                (left.span(), vec![left.clone()])
                                            }
                                            CcgRuleKind::BackwardTypeRaise => {
                                                (right.span(), vec![right.clone()])
                                            }
                                            _ => {
                                                ((lstart, rend), vec![left.clone(), right.clone()])
                                            }
                                        };
                                        let new_edge = CcgChartEdge::Internal(CCGEdge::new(
                                            edge_span, res_cat, rule,
                                        ));
                                        if chart.insert(new_edge, cpl)? && rule.is_type_raise() {
                                            changed = true;
                                        }
                                    }
                                }
                            }
                        }

                        if !changed {
                            break;
                        }
                    }
                }
            }
        }

        Ok(chart)
    }

    /// Parse `tokens` into all valid [`CcgTree`] derivations.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn parse(&self, tokens: &[&str]) -> Result<Vec<CcgTree>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let chart = self.chart_parse(tokens)?;
        chart.parses(self.lexicon.start())
    }

    /// Parse `tokens` and return the first [`CcgTree`] derivation, if any.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn parse_one(&self, tokens: &[&str]) -> Result<Option<CcgTree>> {
        Ok(self.parse(tokens)?.into_iter().next())
    }

    /// Parse a batch of tokenized sentences.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn parse_sents(&self, sents: &[&[&str]]) -> Result<Vec<Vec<CcgTree>>> {
        let mut out = Vec::with_capacity(sents.len());
        for sent in sents {
            out.push(self.parse(sent)?);
        }
        Ok(out)
    }
}

// DD:DQ-134 — Pure string CCG derivation formatter with zero stdout side effects.
/// Format a [`CcgTree`] as an ASCII CCG proof derivation (replacing Python's `printCCGDerivation`
/// without printing to stdout).
pub fn format_ccg_derivation(tree: &CcgTree) -> String {
    let mut leaves: Vec<(&str, String)> = Vec::new();
    collect_leaf_headers(tree, &mut leaves);

    let mut leaf_line = String::new();
    let mut cat_line = String::new();
    for (word, cat_str) in &leaves {
        let wlen = word.chars().count();
        let clen = cat_str.chars().count();
        let nextlen = 2 + wlen.max(clen);
        let lcat = (nextlen - clen) / 2;
        let rcat = lcat + (nextlen - clen) % 2;
        cat_line.push_str(&" ".repeat(lcat));
        cat_line.push_str(cat_str);
        cat_line.push_str(&" ".repeat(rcat));

        let lword = (nextlen - wlen) / 2;
        let rword = lword + (nextlen - wlen) % 2;
        leaf_line.push_str(&" ".repeat(lword));
        leaf_line.push_str(word);
        leaf_line.push_str(&" ".repeat(rword));
    }

    let mut lines = vec![
        leaf_line.trim_end().to_string(),
        cat_line.trim_end().to_string(),
    ];
    format_ccg_steps(0, tree, &mut lines);
    lines.join("\n")
}

fn collect_leaf_headers<'a>(tree: &'a CcgTree, out: &mut Vec<(&'a str, String)>) {
    if tree.label().rule == "Leaf" {
        if let Some(TreeNode::Leaf(word)) = tree.children().first() {
            out.push((word.as_str(), tree.label().token.to_string()));
        }
        return;
    }
    for child in tree.children() {
        if let TreeNode::Node(sub) = child {
            collect_leaf_headers(sub, out);
        }
    }
}

fn format_ccg_steps(lwidth: usize, tree: &CcgTree, lines: &mut Vec<String>) -> usize {
    if tree.label().rule == "Leaf" {
        let word_len = tree
            .children()
            .first()
            .and_then(|c| c.as_leaf())
            .map(|w| w.chars().count())
            .unwrap_or(0);
        let cat_len = tree.label().token.to_string().chars().count();
        return lwidth + 2 + word_len.max(cat_len);
    }

    let mut rwidth = lwidth;
    for child in tree.children() {
        if let TreeNode::Node(sub) = child {
            rwidth = rwidth.max(format_ccg_steps(rwidth, sub, lines));
        }
    }

    let span_width = rwidth.saturating_sub(lwidth);
    lines.push(format!(
        "{}{}{}",
        " ".repeat(lwidth),
        "-".repeat(span_width),
        tree.label().rule
    ));
    let res_str = tree.label().token.to_string();
    let res_len = res_str.chars().count();
    let pad = span_width.saturating_sub(res_len) / 2 + lwidth;
    lines.push(format!("{}{res_str}", " ".repeat(pad)));
    rwidth
}
