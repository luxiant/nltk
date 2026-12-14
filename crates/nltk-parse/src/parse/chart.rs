//! Deterministic CFG chart parsing (`TreeEdge`, `LeafEdge`, `Edge`, `Chart`, `LeftCornerTable`,
//! `ChartRuleKind`, `ChartStrategy`, `ChartParser`, `TopDownChartParser`, `BottomUpChartParser`,
//! `BottomUpLeftCornerChartParser`, `LeftCornerChartParser`, `SteppingChartParser`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use nltk_resf_core::grammar::{CFG, Nonterminal, Production, Symbol};
use nltk_resf_core::tree::{Tree, TreeNode};
use nltk_resf_infra::util::{invert_graph, transitive_closure};
use nltk_resf_infra::{NltkError, Result};

use crate::limits::ParseLimits;
use crate::parse::api::ParserI;

fn parse_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("parse", msg)
}

// DD:DQ-126 — Value-owned TreeEdge with total Ord/Eq/Hash and Send + Sync.
/// A dotted context-free production hypothesis spanning `span.0..span.1` in a [`Chart`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TreeEdge {
    span: (usize, usize),
    lhs: Nonterminal,
    rhs: Vec<Symbol>,
    dot: usize,
}

impl TreeEdge {
    /// Construct a validated [`TreeEdge`] with `span.0 <= span.1` and `dot <= rhs.len()`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(
        span: (usize, usize),
        lhs: Nonterminal,
        rhs: Vec<Symbol>,
        dot: usize,
    ) -> Result<Self> {
        if span.0 > span.1 {
            return Err(NltkError::invalid_argument(
                "span",
                format!("TreeEdge span start ({}) exceeds end ({})", span.0, span.1),
            ));
        }
        if dot > rhs.len() {
            return Err(NltkError::invalid_argument(
                "dot",
                format!("TreeEdge dot ({dot}) exceeds RHS length ({})", rhs.len()),
            ));
        }
        Ok(Self {
            span,
            lhs,
            rhs,
            dot,
        })
    }

    /// Construct a zero-width [`TreeEdge`] at `index` (`[index:index] lhs -> * rhs`) from `prod`.
    pub fn from_production(prod: &Production, index: usize) -> Self {
        Self {
            span: (index, index),
            lhs: prod.lhs().clone(),
            rhs: prod.rhs().to_vec(),
            dot: 0,
        }
    }

    /// Return `(start, end)` token span indices.
    pub fn span(&self) -> (usize, usize) {
        self.span
    }

    /// Return the starting token index.
    pub fn start(&self) -> usize {
        self.span.0
    }

    /// Return the ending token index.
    pub fn end(&self) -> usize {
        self.span.1
    }

    /// Return the token span width (`end - start`).
    pub fn length(&self) -> usize {
        self.span.1 - self.span.0
    }

    /// Borrow the left-hand side [`Nonterminal`].
    pub fn lhs(&self) -> &Nonterminal {
        &self.lhs
    }

    /// Borrow the right-hand side [`Symbol`] slice.
    pub fn rhs(&self) -> &[Symbol] {
        &self.rhs
    }

    /// Return the current dot index (`0..=rhs.len()`).
    pub fn dot(&self) -> usize {
        self.dot
    }

    /// Return `true` when all RHS symbols have been matched (`dot == rhs.len()`).
    pub fn is_complete(&self) -> bool {
        self.dot == self.rhs.len()
    }

    /// Return `true` when at least one RHS symbol remains after the dot.
    pub fn is_incomplete(&self) -> bool {
        self.dot < self.rhs.len()
    }

    /// Borrow the next unmatched [`Symbol`] after the dot, or `None` if complete.
    pub fn nextsym(&self) -> Option<&Symbol> {
        self.rhs.get(self.dot)
    }

    /// Return a new [`TreeEdge`] with the dot advanced by one and ending at `new_end`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn move_dot_forward(&self, new_end: usize) -> Result<Self> {
        if self.is_complete() {
            return Err(parse_err("cannot advance dot on a complete TreeEdge"));
        }
        Self::new(
            (self.span.0, new_end),
            self.lhs.clone(),
            self.rhs.clone(),
            self.dot + 1,
        )
    }
}

impl fmt::Display for TreeEdge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}:{}] {} ->", self.span.0, self.span.1, self.lhs)?;
        for (idx, sym) in self.rhs.iter().enumerate() {
            if idx == self.dot {
                f.write_str(" *")?;
            }
            write!(f, " {sym}")?;
        }
        if self.dot == self.rhs.len() {
            f.write_str(" *")?;
        }
        Ok(())
    }
}

// DD:DQ-126 — Value-owned LeafEdge representing a single terminal token at `index`.
/// A complete chart edge representing a single terminal token at position `index`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LeafEdge {
    leaf: String,
    index: usize,
}

impl LeafEdge {
    /// Construct a new [`LeafEdge`] for terminal `leaf` at token position `index`.
    pub fn new(leaf: impl Into<String>, index: usize) -> Self {
        Self {
            leaf: leaf.into(),
            index,
        }
    }

    /// Borrow the terminal string.
    pub fn leaf(&self) -> &str {
        &self.leaf
    }

    /// Return the token index of this leaf.
    pub fn index(&self) -> usize {
        self.index
    }

    /// Return `(index, index + 1)`.
    pub fn span(&self) -> (usize, usize) {
        (self.index, self.index + 1)
    }

    /// Return `index`.
    pub fn start(&self) -> usize {
        self.index
    }

    /// Return `index + 1`.
    pub fn end(&self) -> usize {
        self.index + 1
    }

    /// Return `1`.
    pub fn length(&self) -> usize {
        1
    }

    /// Always `true` for a [`LeafEdge`].
    pub fn is_complete(&self) -> bool {
        true
    }

    /// Always `false` for a [`LeafEdge`].
    pub fn is_incomplete(&self) -> bool {
        false
    }
}

impl fmt::Display for LeafEdge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}:{}] '{}'", self.index, self.index + 1, self.leaf)
    }
}

// DD:DQ-16 — Mark extensible Edge enum #[non_exhaustive].
// DD:DQ-126 — Unified value-owned Edge enum (Eq + Ord + Hash + Send + Sync).
/// A chart hypothesis edge: either a dotted production [`TreeEdge`] or a terminal [`LeafEdge`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum Edge {
    /// Dotted CFG production edge.
    Tree(TreeEdge),
    /// Single terminal leaf edge.
    Leaf(LeafEdge),
}

impl Edge {
    /// Return `(start, end)` token span indices.
    pub fn span(&self) -> (usize, usize) {
        match self {
            Self::Tree(e) => e.span(),
            Self::Leaf(e) => e.span(),
        }
    }

    /// Return the start token index.
    pub fn start(&self) -> usize {
        self.span().0
    }

    /// Return the end token index.
    pub fn end(&self) -> usize {
        self.span().1
    }

    /// Return the token span width.
    pub fn length(&self) -> usize {
        match self {
            Self::Tree(e) => e.length(),
            Self::Leaf(e) => e.length(),
        }
    }

    /// Return the left-hand side as a [`Symbol`] (`Nonterminal` for [`Edge::Tree`], `Terminal`
    /// for [`Edge::Leaf`]).
    pub fn lhs_symbol(&self) -> Symbol {
        match self {
            Self::Tree(e) => Symbol::Nonterminal(e.lhs().clone()),
            Self::Leaf(e) => Symbol::Terminal(e.leaf().to_owned()),
        }
    }

    /// Borrow the right-hand side slice (`&[]` for [`Edge::Leaf`]).
    pub fn rhs(&self) -> &[Symbol] {
        match self {
            Self::Tree(e) => e.rhs(),
            Self::Leaf(_) => &[],
        }
    }

    /// Return the dot index (`0` for [`Edge::Leaf`]).
    pub fn dot(&self) -> usize {
        match self {
            Self::Tree(e) => e.dot(),
            Self::Leaf(_) => 0,
        }
    }

    /// Return `true` if this edge is complete.
    pub fn is_complete(&self) -> bool {
        match self {
            Self::Tree(e) => e.is_complete(),
            Self::Leaf(_) => true,
        }
    }

    /// Return `true` if this edge is incomplete.
    pub fn is_incomplete(&self) -> bool {
        !self.is_complete()
    }

    /// Borrow the next unmatched symbol after the dot, or `None` if complete.
    pub fn nextsym(&self) -> Option<&Symbol> {
        match self {
            Self::Tree(e) => e.nextsym(),
            Self::Leaf(_) => None,
        }
    }

    /// Return `true` if this edge is [`Edge::Leaf`].
    pub fn is_leaf(&self) -> bool {
        matches!(self, Self::Leaf(_))
    }

    /// Borrow the inner [`TreeEdge`] if this is [`Edge::Tree`].
    pub fn as_tree(&self) -> Option<&TreeEdge> {
        match self {
            Self::Tree(e) => Some(e),
            Self::Leaf(_) => None,
        }
    }

    /// Borrow the inner [`LeafEdge`] if this is [`Edge::Leaf`].
    pub fn as_leaf(&self) -> Option<&LeafEdge> {
        match self {
            Self::Leaf(e) => Some(e),
            Self::Tree(_) => None,
        }
    }
}

impl fmt::Display for Edge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tree(e) => write!(f, "{e}"),
            Self::Leaf(e) => write!(f, "{e}"),
        }
    }
}

// DD:F-3 — Precompute deterministic left-corner transitive closure via BTreeMap/BTreeSet.
// DD:DQ-126 — Cache LeftCornerTable inside nltk-parse without modifying layer-1 nltk-core.
/// Precomputed left-corner relation for a [`CFG`], computed via
/// [`nltk_resf_infra::util::transitive_closure`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeftCornerTable {
    leftcorners: BTreeMap<Symbol, BTreeSet<Symbol>>,
    parents: BTreeMap<Symbol, BTreeSet<Symbol>>,
}

impl LeftCornerTable {
    /// Compute and cache the transitive left-corner relation from `grammar.productions()`.
    pub fn from_grammar(grammar: &CFG) -> Self {
        let mut direct: BTreeMap<Symbol, BTreeSet<Symbol>> = BTreeMap::new();
        for prod in grammar.productions() {
            if let Some(first) = prod.rhs().first() {
                direct
                    .entry(Symbol::Nonterminal(prod.lhs().clone()))
                    .or_default()
                    .insert(first.clone());
            }
        }
        let leftcorners = transitive_closure(&direct, false);
        let parents = invert_graph(&leftcorners);
        Self {
            leftcorners,
            parents,
        }
    }

    /// Return `true` if `child` is a direct or transitive left corner of `parent`.
    pub fn is_leftcorner(&self, parent: &Nonterminal, child: &Symbol) -> bool {
        self.leftcorners
            .get(&Symbol::Nonterminal(parent.clone()))
            .is_some_and(|set| set.contains(child))
    }

    /// Return all direct and transitive left-corner symbols of `parent`.
    pub fn leftcorners(&self, parent: &Nonterminal) -> BTreeSet<Symbol> {
        self.leftcorners
            .get(&Symbol::Nonterminal(parent.clone()))
            .cloned()
            .unwrap_or_default()
    }

    /// Return all nonterminals of which `child` is a direct or transitive left corner.
    pub fn leftcorner_parents(&self, child: &Symbol) -> BTreeSet<Nonterminal> {
        self.parents
            .get(child)
            .map(|set| {
                set.iter()
                    .filter_map(|s| s.as_nonterminal().cloned())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Bottom-up left-corner lookahead filter matching upstream `_bottomup_filter`.
    pub(crate) fn bottomup_filter(
        &self,
        next_token: Option<&str>,
        rhs: &[Symbol],
        dot: usize,
    ) -> bool {
        if rhs.len() <= dot + 1 {
            return true;
        }
        match &rhs[dot + 1] {
            Symbol::Terminal(t) => next_token == Some(t.as_str()),
            Symbol::Nonterminal(nt) => match next_token {
                Some(tok) => self.is_leftcorner(nt, &Symbol::Terminal(tok.to_owned())),
                None => false,
            },
            _ => false,
        }
    }
}

struct TreeExtractionBudget {
    remaining_nodes: usize,
    max_nodes: usize,
    max_depth: usize,
    max_parses: usize,
}

impl TreeExtractionBudget {
    fn new(limits: &ParseLimits) -> Self {
        Self {
            remaining_nodes: limits.max_parse_tree_nodes,
            max_nodes: limits.max_parse_tree_nodes,
            max_depth: limits.max_parse_depth,
            max_parses: limits.max_parses,
        }
    }

    fn spend_node(&mut self) -> Result<()> {
        if self.remaining_nodes == 0 {
            return Err(parse_err(format!(
                "refusing to extract parse trees: exceeded max_parse_tree_nodes ({})",
                self.max_nodes
            )));
        }
        self.remaining_nodes -= 1;
        Ok(())
    }
}

// DD:F-3 — Deterministic BTreeMap-backed Chart preventing cyclic tree recursion and CWE-770 node blowup.
// DD:DQ-122 — Enforce max_edges, max_parses, max_parse_depth, and max_parse_tree_nodes.
// DD:DQ-126 — Chart blackboard storing edges, child pointer lists, tree extraction, and safe DOT export.
/// Deterministic chart blackboard storing parse hypotheses, child pointer lists, and lookup indexes.
#[derive(Debug, Clone)]
pub struct Chart {
    tokens: Vec<String>,
    edges: Vec<Edge>,
    edge_to_cpls: BTreeMap<Edge, Vec<Vec<Edge>>>,
    complete_by_start_lhs: BTreeMap<(usize, Symbol), Vec<Edge>>,
    incomplete_by_end_next: BTreeMap<(usize, Symbol), Vec<Edge>>,
    empty_complete_by_pos_lhs: BTreeMap<(usize, Symbol), Vec<Edge>>,
    edges_by_end: BTreeMap<usize, Vec<Edge>>,
    limits: ParseLimits,
}

impl Chart {
    /// Construct a new empty [`Chart`] for `tokens` using [`ParseLimits::default`].
    pub fn new(tokens: &[&str]) -> Self {
        Self {
            tokens: tokens.iter().map(|&t| t.to_owned()).collect(),
            edges: Vec::new(),
            edge_to_cpls: BTreeMap::new(),
            complete_by_start_lhs: BTreeMap::new(),
            incomplete_by_end_next: BTreeMap::new(),
            empty_complete_by_pos_lhs: BTreeMap::new(),
            edges_by_end: BTreeMap::new(),
            limits: ParseLimits::default(),
        }
    }

    /// Construct a new empty [`Chart`] for `tokens` enforcing `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn with_limits(tokens: &[&str], limits: ParseLimits) -> Result<Self> {
        limits.check_token_count(tokens.len())?;
        let mut chart = Self::new(tokens);
        chart.limits = limits;
        Ok(chart)
    }

    /// Clear all edges and indexes while keeping the sentence tokens and limits.
    pub fn initialize(&mut self) {
        self.edges.clear();
        self.edge_to_cpls.clear();
        self.complete_by_start_lhs.clear();
        self.incomplete_by_end_next.clear();
        self.empty_complete_by_pos_lhs.clear();
        self.edges_by_end.clear();
    }

    /// Return the number of terminal tokens in the sentence.
    pub fn num_leaves(&self) -> usize {
        self.tokens.len()
    }

    /// Borrow the token at `index`, if in range.
    pub fn leaf(&self, index: usize) -> Option<&str> {
        self.tokens.get(index).map(String::as_str)
    }

    /// Borrow all sentence tokens.
    pub fn leaves(&self) -> &[String] {
        &self.tokens
    }

    /// Borrow all chart edges in deterministic insertion order.
    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }

    /// Return the number of distinct edges currently in the chart.
    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }

    /// Return all edges whose `end() == end`.
    pub fn edges_ending_at(&self, end: usize) -> &[Edge] {
        self.edges_by_end.get(&end).map_or(&[], Vec::as_slice)
    }

    /// Return all complete edges starting at `start` with left-hand side `lhs`.
    pub fn select_complete(&self, start: usize, lhs: &Symbol) -> &[Edge] {
        self.complete_by_start_lhs
            .get(&(start, lhs.clone()))
            .map_or(&[], Vec::as_slice)
    }

    /// Return all zero-width complete edges at `pos` (`start == pos && end == pos`) with `lhs`.
    pub fn select_empty_complete(&self, pos: usize, lhs: &Symbol) -> &[Edge] {
        self.empty_complete_by_pos_lhs
            .get(&(pos, lhs.clone()))
            .map_or(&[], Vec::as_slice)
    }

    /// Return all incomplete edges ending at `end` expecting `nextsym`.
    pub fn select_incomplete(&self, end: usize, nextsym: &Symbol) -> &[Edge] {
        self.incomplete_by_end_next
            .get(&(end, nextsym.clone()))
            .map_or(&[], Vec::as_slice)
    }

    /// Borrow the child pointer lists associated with `edge`.
    pub fn child_pointer_lists(&self, edge: &Edge) -> &[Vec<Edge>] {
        self.edge_to_cpls.get(edge).map_or(&[], Vec::as_slice)
    }

    /// Insert `edge` with a single child pointer list `cpl`.
    ///
    /// Returns `Ok(true)` if either the edge or the child pointer list was newly added.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn insert(&mut self, edge: Edge, cpl: Vec<Edge>) -> Result<bool> {
        let is_new_edge = !self.edge_to_cpls.contains_key(&edge);
        if is_new_edge {
            if self.edges.len() >= self.limits.max_edges {
                return Err(parse_err(format!(
                    "Chart exceeded max_edges ({})",
                    self.limits.max_edges
                )));
            }
            self.edges.push(edge.clone());
            self.edges_by_end
                .entry(edge.end())
                .or_default()
                .push(edge.clone());
            if edge.is_complete() {
                let key = (edge.start(), edge.lhs_symbol());
                self.complete_by_start_lhs
                    .entry(key)
                    .or_default()
                    .push(edge.clone());
                if edge.start() == edge.end() {
                    self.empty_complete_by_pos_lhs
                        .entry((edge.start(), edge.lhs_symbol()))
                        .or_default()
                        .push(edge.clone());
                }
            } else if let Some(next_sym) = edge.nextsym() {
                self.incomplete_by_end_next
                    .entry((edge.end(), next_sym.clone()))
                    .or_default()
                    .push(edge.clone());
            }
            self.edge_to_cpls.insert(edge.clone(), Vec::new());
        }

        let Some(cpls) = self.edge_to_cpls.get_mut(&edge) else {
            return Ok(is_new_edge);
        };
        if cpls.contains(&cpl) {
            return Ok(is_new_edge);
        }
        cpls.push(cpl);
        Ok(true)
    }

    /// Insert `new_edge` derived by extending every child pointer list of `previous_edge` with
    /// `child_edge`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn insert_with_backpointer(
        &mut self,
        new_edge: Edge,
        previous_edge: &Edge,
        child_edge: &Edge,
    ) -> Result<bool> {
        let prev_cpls = self.child_pointer_lists(previous_edge).to_vec();
        let mut modified = false;
        for mut cpl in prev_cpls {
            cpl.push(child_edge.clone());
            if self.insert(new_edge.clone(), cpl)? {
                modified = true;
            }
        }
        Ok(modified)
    }

    /// Extract all complete parse trees spanning `0..num_leaves()` rooted at `root`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn parses(&self, root: &Nonterminal) -> Result<Vec<Tree<String, String>>> {
        let mut budget = TreeExtractionBudget::new(&self.limits);
        let mut memo: BTreeMap<Edge, Vec<TreeNode<String, String>>> = BTreeMap::new();
        let mut out: Vec<Tree<String, String>> = Vec::new();
        let root_sym = Symbol::Nonterminal(root.clone());

        for edge in self.select_complete(0, &root_sym) {
            if edge.end() == self.tokens.len() {
                let nodes = self.extract_edge_nodes(edge, true, 0, &mut memo, &mut budget)?;
                for node in nodes {
                    if let TreeNode::Node(tree) = node {
                        if out.len() >= budget.max_parses {
                            return Err(parse_err(format!(
                                "Chart::parses exceeded max_parses ({})",
                                budget.max_parses
                            )));
                        }
                        out.push(tree);
                    }
                }
            }
        }

        Ok(out)
    }

    /// Extract syntax trees associated with `edge`.
    ///
    /// Enforces `max_parse_tree_nodes` (CVE-2026-12886), `max_parse_depth`, and cycle-safe
    /// memoization so cyclic unary derivations never recurse infinitely.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn trees(&self, edge: &Edge, complete: bool) -> Result<Vec<Tree<String, String>>> {
        let mut budget = TreeExtractionBudget::new(&self.limits);
        let mut memo: BTreeMap<Edge, Vec<TreeNode<String, String>>> = BTreeMap::new();
        let nodes = self.extract_edge_nodes(edge, complete, 0, &mut memo, &mut budget)?;
        let mut trees = Vec::new();
        for node in nodes {
            if let TreeNode::Node(tree) = node {
                if trees.len() >= budget.max_parses {
                    return Err(parse_err(format!(
                        "Chart::trees exceeded max_parses ({})",
                        budget.max_parses
                    )));
                }
                trees.push(tree);
            }
        }
        Ok(trees)
    }

    fn extract_edge_nodes(
        &self,
        edge: &Edge,
        complete: bool,
        depth: usize,
        memo: &mut BTreeMap<Edge, Vec<TreeNode<String, String>>>,
        budget: &mut TreeExtractionBudget,
    ) -> Result<Vec<TreeNode<String, String>>> {
        if depth > budget.max_depth {
            return Err(parse_err(format!(
                "Chart tree extraction exceeded max_parse_depth ({})",
                budget.max_depth
            )));
        }

        if let Some(cached) = memo.get(edge) {
            return Ok(cached.clone());
        }

        if complete && edge.is_incomplete() {
            return Ok(Vec::new());
        }

        if let Edge::Leaf(leaf_edge) = edge {
            let leaf = self
                .tokens
                .get(leaf_edge.index())
                .cloned()
                .unwrap_or_else(|| leaf_edge.leaf().to_owned());
            let out = vec![TreeNode::Leaf(leaf)];
            memo.insert(edge.clone(), out.clone());
            return Ok(out);
        }

        let Some(tree_edge) = edge.as_tree() else {
            return Ok(Vec::new());
        };

        // Mark active edge with an empty entry to break cyclic unary derivations cleanly.
        memo.insert(edge.clone(), Vec::new());

        let lhs = tree_edge.lhs().symbol().to_owned();
        let mut built: Vec<TreeNode<String, String>> = Vec::new();

        for cpl in self.child_pointer_lists(edge) {
            let mut child_choices: Vec<Vec<TreeNode<String, String>>> =
                Vec::with_capacity(cpl.len());
            let mut empty_branch = false;
            for child_edge in cpl {
                let choices =
                    self.extract_edge_nodes(child_edge, complete, depth + 1, memo, budget)?;
                if choices.is_empty() {
                    empty_branch = true;
                    break;
                }
                child_choices.push(choices);
            }
            if empty_branch {
                continue;
            }

            let mut current: Vec<TreeNode<String, String>> = Vec::with_capacity(cpl.len());
            build_cartesian_trees(&lhs, &child_choices, 0, &mut current, &mut built, budget)?;
        }

        if tree_edge.is_incomplete() {
            let mut unexpanded: Vec<TreeNode<String, String>> = Vec::new();
            for sym in &tree_edge.rhs()[tree_edge.dot()..] {
                budget.spend_node()?;
                unexpanded.push(TreeNode::Node(Tree::new(
                    sym.as_str().to_owned(),
                    Vec::new(),
                )));
            }
            for node in &mut built {
                if let TreeNode::Node(tree) = node {
                    for extra in &unexpanded {
                        tree.push(extra.clone());
                    }
                }
            }
        }

        memo.insert(edge.clone(), built.clone());
        Ok(built)
    }

    /// Format the sentence leaf header line for chart display.
    pub fn pretty_format_leaves(&self, width: Option<usize>) -> String {
        let w = width.unwrap_or_else(|| 50 / (self.tokens.len() + 1));
        if w <= 1 {
            return String::new();
        }
        let cell = w - 1;
        let mut out = String::from("|.");
        for tok in &self.tokens {
            let truncated: String = tok.chars().take(cell).collect();
            let pad_total = cell.saturating_sub(truncated.chars().count());
            let left = pad_total / 2;
            let right = pad_total - left;
            for _ in 0..left {
                out.push(' ');
            }
            out.push_str(&truncated);
            for _ in 0..right {
                out.push(' ');
            }
            out.push('.');
        }
        out.push('|');
        out
    }

    /// Format a single `edge` row aligned beneath [`Self::pretty_format_leaves`].
    pub fn pretty_format_edge(&self, edge: &Edge, width: Option<usize>) -> String {
        let w = width.unwrap_or_else(|| (50 / (self.tokens.len() + 1)).max(1));
        let start = edge.start();
        let end = edge.end();
        let mut s = String::from("|");
        for _ in 0..start {
            s.push('.');
            for _ in 0..w.saturating_sub(1) {
                s.push(' ');
            }
        }
        if start == end {
            s.push(if edge.is_complete() { '#' } else { '>' });
        } else if edge.is_complete() && edge.span() == (0, self.tokens.len()) {
            s.push('[');
            let fill = w * (end - start - 1) + w.saturating_sub(1);
            for _ in 0..fill {
                s.push('=');
            }
            s.push(']');
        } else if edge.is_complete() {
            s.push('[');
            let fill = w * (end - start - 1) + w.saturating_sub(1);
            for _ in 0..fill {
                s.push('-');
            }
            s.push(']');
        } else {
            s.push('[');
            let fill = w * (end - start - 1) + w.saturating_sub(1);
            for _ in 0..fill {
                s.push('-');
            }
            s.push('>');
        }
        for _ in 0..self.tokens.len().saturating_sub(end) {
            for _ in 0..w.saturating_sub(1) {
                s.push(' ');
            }
            s.push('.');
        }
        s.push_str("| ");
        s.push_str(&edge.to_string());
        s
    }

    /// Render the full chart in deterministic `(length, start, Edge)` order.
    pub fn pretty_format(&self, width: Option<usize>) -> String {
        let mut sorted: Vec<&Edge> = self.edges.iter().collect();
        sorted.sort_by(|a, b| {
            a.length()
                .cmp(&b.length())
                .then_with(|| a.start().cmp(&b.start()))
                .then_with(|| a.cmp(b))
        });
        let mut lines = vec![self.pretty_format_leaves(width)];
        for edge in sorted {
            lines.push(self.pretty_format_edge(edge, width));
        }
        lines.join("\n")
    }

    // DD:F-3 — Escape DOT labels/identifiers (CWE-116) and reject NUL bytes in Chart::dot_digraph.
    /// Render this chart as a Graphviz DOT `digraph` string with CWE-116 escaping and NUL-byte
    /// rejection.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn dot_digraph(&self) -> Result<String> {
        let mut s = String::from("digraph nltk_chart {\n");
        s.push_str("  rankdir=LR;\n");
        s.push_str("  node [height=0.1,width=0.1];\n");
        s.push_str("  node [style=filled, color=\"lightgray\"];\n");

        for y in (0..=self.num_edges()).rev() {
            if y == 0 {
                s.push_str("  node [style=filled, color=\"black\"];\n");
            }
            for x in 0..=self.num_leaves() {
                if y == 0 || x <= self.edges[y - 1].start() || x >= self.edges[y - 1].end() {
                    s.push_str(&format!("  \"{x:04}.{y:04}\" [label=\"\"];\n"));
                }
            }
        }

        s.push_str("  x [style=invis]; x->\"0000.0000\" [style=invis];\n");

        for x in 0..=self.num_leaves() {
            s.push_str("  {rank=same;");
            for y in 0..=self.num_edges() {
                if y == 0 || x <= self.edges[y - 1].start() || x >= self.edges[y - 1].end() {
                    s.push_str(&format!(" \"{x:04}.{y:04}\""));
                }
            }
            s.push_str("}\n");
        }

        s.push_str("  edge [style=invis, weight=100];\n");
        s.push_str("  node [shape=plaintext];\n");
        for (x, leaf) in self.tokens.iter().enumerate() {
            let escaped_leaf = escape_dot_label(leaf)?;
            s.push_str(&format!("  \"leaf_{x:04}\" [label=\"{escaped_leaf}\"];\n"));
        }
        s.push_str("  \"0000.0000\"");
        for x in 0..self.num_leaves() {
            s.push_str(&format!("->\"leaf_{x:04}\"->\"{:04}.0000\"", x + 1));
        }
        s.push_str(";\n\n");

        s.push_str("  edge [style=solid, weight=1];\n");
        for (y, edge) in self.edges.iter().enumerate() {
            let row = y + 1;
            for x in 0..edge.start() {
                s.push_str(&format!(
                    "  \"{x:04}.{row:04}\" -> \"{:04}.{row:04}\" [style=\"invis\"];\n",
                    x + 1
                ));
            }
            let escaped_edge = escape_dot_label(&edge.to_string())?;
            s.push_str(&format!(
                "  \"{:04}.{row:04}\" -> \"{:04}.{row:04}\" [label=\"{escaped_edge}\"];\n",
                edge.start(),
                edge.end()
            ));
            for x in edge.end()..self.num_leaves() {
                s.push_str(&format!(
                    "  \"{x:04}.{row:04}\" -> \"{:04}.{row:04}\" [style=\"invis\"];\n",
                    x + 1
                ));
            }
        }
        s.push_str("}\n");
        Ok(s)
    }
}

fn escape_dot_label(text: &str) -> Result<String> {
    if text.contains('\0') {
        return Err(parse_err("DOT label must not contain NUL bytes"));
    }
    let mut escaped = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            other => escaped.push(other),
        }
    }
    Ok(escaped)
}

fn build_cartesian_trees(
    lhs: &str,
    choices: &[Vec<TreeNode<String, String>>],
    idx: usize,
    current: &mut Vec<TreeNode<String, String>>,
    out: &mut Vec<TreeNode<String, String>>,
    budget: &mut TreeExtractionBudget,
) -> Result<()> {
    if idx == choices.len() {
        budget.spend_node()?;
        out.push(TreeNode::Node(Tree::new(lhs.to_owned(), current.clone())));
        return Ok(());
    }
    for choice in &choices[idx] {
        current.push(choice.clone());
        build_cartesian_trees(lhs, choices, idx + 1, current, out, budget)?;
        current.pop();
    }
    Ok(())
}

// DD:DQ-16 — Mark extensible ChartRuleKind enum #[non_exhaustive].
// DD:DQ-126 — Enumerate all CFG and Earley/Incremental chart inference rules.
/// Elementary inference rule used inside a [`ChartStrategy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ChartRuleKind {
    /// Axiom: insert a [`LeafEdge`] for every token in the sentence.
    LeafInit,
    /// Axiom: insert `[0:0] S -> * rhs` for every start-symbol production.
    TopDownInit,
    /// Axiom: insert `[i:i] A -> *` for every empty production at every position `0..=N`.
    EmptyPredict,
    /// Inference (1-edge): top-down prediction for incomplete edges.
    TopDownPredict,
    /// Inference (1-edge): cached top-down prediction with lexical lookahead pruning.
    CachedTopDownPredict,
    /// Inference (1-edge): bottom-up prediction `[i:i] B -> * A beta` from complete `A`.
    BottomUpPredict,
    /// Inference (1-edge): bottom-up left-corner predict+combine `[i:j] B -> A * beta`.
    BottomUpPredictCombine,
    /// Inference (1-edge): fundamental rule advancing dots across matching edges.
    SingleEdgeFundamental,
    /// Inference (1-edge): left-corner filtered bottom-up predict+combine.
    FilteredBottomUpPredictCombine,
    /// Inference (1-edge): left-corner filtered fundamental rule.
    FilteredSingleEdgeFundamental,
    /// Incremental inference (1-edge): fundamental rule matching only empty right edges when left is incomplete.
    CompleteFundamental,
    /// Earley completer rule (applies [`Self::CompleteFundamental`] to non-leaf edges).
    Completer,
    /// Earley scanner rule (applies [`Self::CompleteFundamental`] to leaf edges).
    Scanner,
    /// Incremental left-corner filtered fundamental rule (complete edges only).
    FilteredCompleteFundamental,
}

impl ChartRuleKind {
    /// Return `true` if this rule is a zero-edge axiom rule.
    pub fn is_axiom(self) -> bool {
        matches!(
            self,
            Self::LeafInit | Self::TopDownInit | Self::EmptyPredict
        )
    }

    /// Return `true` if this rule requires a precomputed [`LeftCornerTable`].
    pub fn needs_leftcorner(self) -> bool {
        matches!(
            self,
            Self::FilteredBottomUpPredictCombine
                | Self::FilteredSingleEdgeFundamental
                | Self::FilteredCompleteFundamental
        )
    }
}

// DD:DQ-126 — Named chart parsing strategies matching NLTK TD/BU/BU_LC/LC and Incremental/Earley presets.
/// Ordered list of [`ChartRuleKind`]s defining a chart parsing strategy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChartStrategy {
    rules: Vec<ChartRuleKind>,
}

impl ChartStrategy {
    /// Standard top-down strategy (`TD_STRATEGY`).
    pub fn top_down() -> Self {
        Self {
            rules: vec![
                ChartRuleKind::LeafInit,
                ChartRuleKind::TopDownInit,
                ChartRuleKind::CachedTopDownPredict,
                ChartRuleKind::SingleEdgeFundamental,
            ],
        }
    }

    /// Standard bottom-up strategy (`BU_STRATEGY`).
    pub fn bottom_up() -> Self {
        Self {
            rules: vec![
                ChartRuleKind::LeafInit,
                ChartRuleKind::EmptyPredict,
                ChartRuleKind::BottomUpPredict,
                ChartRuleKind::SingleEdgeFundamental,
            ],
        }
    }

    /// Standard bottom-up left-corner strategy (`BU_LC_STRATEGY`, default for [`ChartParser`]).
    pub fn bottom_up_left_corner() -> Self {
        Self {
            rules: vec![
                ChartRuleKind::LeafInit,
                ChartRuleKind::EmptyPredict,
                ChartRuleKind::BottomUpPredictCombine,
                ChartRuleKind::SingleEdgeFundamental,
            ],
        }
    }

    /// Filtered left-corner strategy (`LC_STRATEGY`, requires non-empty grammar).
    pub fn left_corner() -> Self {
        Self {
            rules: vec![
                ChartRuleKind::LeafInit,
                ChartRuleKind::FilteredBottomUpPredictCombine,
                ChartRuleKind::FilteredSingleEdgeFundamental,
            ],
        }
    }

    /// Earley incremental strategy (`EARLEY_STRATEGY`).
    pub fn earley() -> Self {
        Self {
            rules: vec![
                ChartRuleKind::LeafInit,
                ChartRuleKind::TopDownInit,
                ChartRuleKind::Completer,
                ChartRuleKind::Scanner,
                ChartRuleKind::CachedTopDownPredict,
            ],
        }
    }

    /// Incremental top-down strategy (`TD_INCREMENTAL_STRATEGY`).
    pub fn top_down_incremental() -> Self {
        Self {
            rules: vec![
                ChartRuleKind::LeafInit,
                ChartRuleKind::TopDownInit,
                ChartRuleKind::CachedTopDownPredict,
                ChartRuleKind::CompleteFundamental,
            ],
        }
    }

    /// Incremental bottom-up strategy (`BU_INCREMENTAL_STRATEGY`).
    pub fn bottom_up_incremental() -> Self {
        Self {
            rules: vec![
                ChartRuleKind::LeafInit,
                ChartRuleKind::EmptyPredict,
                ChartRuleKind::BottomUpPredict,
                ChartRuleKind::CompleteFundamental,
            ],
        }
    }

    /// Incremental bottom-up left-corner strategy (`BU_LC_INCREMENTAL_STRATEGY`).
    pub fn bottom_up_left_corner_incremental() -> Self {
        Self {
            rules: vec![
                ChartRuleKind::LeafInit,
                ChartRuleKind::EmptyPredict,
                ChartRuleKind::BottomUpPredictCombine,
                ChartRuleKind::CompleteFundamental,
            ],
        }
    }

    /// Incremental filtered left-corner strategy (`LC_INCREMENTAL_STRATEGY`).
    pub fn left_corner_incremental() -> Self {
        Self {
            rules: vec![
                ChartRuleKind::LeafInit,
                ChartRuleKind::FilteredBottomUpPredictCombine,
                ChartRuleKind::FilteredCompleteFundamental,
            ],
        }
    }

    /// Build a custom strategy from an explicit rule sequence.
    pub fn custom(rules: Vec<ChartRuleKind>) -> Self {
        Self { rules }
    }

    /// Borrow the ordered slice of rules in this strategy.
    pub fn rules(&self) -> &[ChartRuleKind] {
        &self.rules
    }

    /// Return `true` if any rule in this strategy requires a [`LeftCornerTable`].
    pub fn needs_leftcorner(&self) -> bool {
        self.rules.iter().any(|r| r.needs_leftcorner())
    }
}

impl Default for ChartStrategy {
    fn default() -> Self {
        Self::bottom_up_left_corner()
    }
}

pub(crate) fn apply_axiom(
    rule: ChartRuleKind,
    chart: &mut Chart,
    grammar: &CFG,
) -> Result<Vec<Edge>> {
    let mut added = Vec::new();
    match rule {
        ChartRuleKind::LeafInit => {
            let leaves = chart.leaves().to_vec();
            for (index, leaf) in leaves.into_iter().enumerate() {
                let edge = Edge::Leaf(LeafEdge::new(leaf, index));
                if chart.insert(edge.clone(), Vec::new())? {
                    added.push(edge);
                }
            }
        }
        ChartRuleKind::TopDownInit => {
            let prods = grammar.productions_for_lhs(grammar.start());
            for prod in prods {
                let edge = Edge::Tree(TreeEdge::from_production(prod, 0));
                if chart.insert(edge.clone(), Vec::new())? {
                    added.push(edge);
                }
            }
        }
        ChartRuleKind::EmptyPredict => {
            let empty_prods = grammar.productions_filtered(None, None, true);
            for prod in empty_prods {
                for pos in 0..=chart.num_leaves() {
                    let edge = Edge::Tree(TreeEdge::from_production(prod, pos));
                    if chart.insert(edge.clone(), Vec::new())? {
                        added.push(edge);
                    }
                }
            }
        }
        _ => {}
    }
    Ok(added)
}

pub(crate) fn apply_inference_rule(
    rule: ChartRuleKind,
    chart: &mut Chart,
    grammar: &CFG,
    edge: &Edge,
    leftcorner: Option<&LeftCornerTable>,
    td_cache: &mut BTreeSet<(Nonterminal, usize)>,
) -> Result<Vec<Edge>> {
    let mut added = Vec::new();
    match rule {
        ChartRuleKind::TopDownPredict => {
            if let Some(Symbol::Nonterminal(nt)) = edge.nextsym() {
                let end = edge.end();
                for prod in grammar.productions_for_lhs(nt) {
                    let new_edge = Edge::Tree(TreeEdge::from_production(prod, end));
                    if chart.insert(new_edge.clone(), Vec::new())? {
                        added.push(new_edge);
                    }
                }
            }
        }
        ChartRuleKind::CachedTopDownPredict => {
            if let Some(Symbol::Nonterminal(nt)) = edge.nextsym() {
                let end = edge.end();
                if td_cache.insert((nt.clone(), end)) {
                    for prod in grammar.productions_for_lhs(nt) {
                        if let Some(Symbol::Terminal(first_term)) = prod.rhs().first()
                            && chart.leaf(end) != Some(first_term.as_str())
                        {
                            continue;
                        }
                        let new_edge = Edge::Tree(TreeEdge::from_production(prod, end));
                        if chart.insert(new_edge.clone(), Vec::new())? {
                            added.push(new_edge);
                        }
                    }
                }
            }
        }
        ChartRuleKind::BottomUpPredict => {
            if edge.is_complete() {
                let lhs_sym = edge.lhs_symbol();
                let start = edge.start();
                for prod in grammar.productions_filtered(None, Some(&lhs_sym), false) {
                    let new_edge = Edge::Tree(TreeEdge::from_production(prod, start));
                    if chart.insert(new_edge.clone(), Vec::new())? {
                        added.push(new_edge);
                    }
                }
            }
        }
        ChartRuleKind::BottomUpPredictCombine => {
            if edge.is_complete() {
                let lhs_sym = edge.lhs_symbol();
                for prod in grammar.productions_filtered(None, Some(&lhs_sym), false) {
                    let new_edge = Edge::Tree(TreeEdge::new(
                        edge.span(),
                        prod.lhs().clone(),
                        prod.rhs().to_vec(),
                        1,
                    )?);
                    if chart.insert(new_edge.clone(), vec![edge.clone()])? {
                        added.push(new_edge);
                    }
                }
            }
        }
        ChartRuleKind::FilteredBottomUpPredictCombine => {
            if edge.is_complete() {
                let lc = leftcorner.ok_or_else(|| {
                    parse_err("FilteredBottomUpPredictCombine requires a LeftCornerTable")
                })?;
                let lhs_sym = edge.lhs_symbol();
                let next_token = chart.leaf(edge.end()).map(ToOwned::to_owned);
                for prod in grammar.productions_filtered(None, Some(&lhs_sym), false) {
                    if lc.bottomup_filter(next_token.as_deref(), prod.rhs(), 0) {
                        let new_edge = Edge::Tree(TreeEdge::new(
                            edge.span(),
                            prod.lhs().clone(),
                            prod.rhs().to_vec(),
                            1,
                        )?);
                        if chart.insert(new_edge.clone(), vec![edge.clone()])? {
                            added.push(new_edge);
                        }
                    }
                }
            }
        }
        ChartRuleKind::SingleEdgeFundamental => {
            apply_fundamental(chart, edge, false, None, &mut added)?;
        }
        ChartRuleKind::FilteredSingleEdgeFundamental => {
            let lc = leftcorner.ok_or_else(|| {
                parse_err("FilteredSingleEdgeFundamental requires a LeftCornerTable")
            })?;
            apply_fundamental(chart, edge, false, Some(lc), &mut added)?;
        }
        ChartRuleKind::CompleteFundamental => {
            apply_fundamental(chart, edge, true, None, &mut added)?;
        }
        ChartRuleKind::Completer => {
            if !edge.is_leaf() {
                apply_fundamental(chart, edge, true, None, &mut added)?;
            }
        }
        ChartRuleKind::Scanner => {
            if edge.is_leaf() {
                apply_fundamental(chart, edge, true, None, &mut added)?;
            }
        }
        ChartRuleKind::FilteredCompleteFundamental => {
            if edge.is_complete() {
                let lc = leftcorner.ok_or_else(|| {
                    parse_err("FilteredCompleteFundamental requires a LeftCornerTable")
                })?;
                apply_fundamental(chart, edge, true, Some(lc), &mut added)?;
            }
        }
        ChartRuleKind::LeafInit | ChartRuleKind::TopDownInit | ChartRuleKind::EmptyPredict => {}
    }
    Ok(added)
}

fn apply_fundamental(
    chart: &mut Chart,
    edge: &Edge,
    incremental: bool,
    leftcorner: Option<&LeftCornerTable>,
    added: &mut Vec<Edge>,
) -> Result<()> {
    if edge.is_complete() {
        let lhs_sym = edge.lhs_symbol();
        let left_candidates = chart.select_incomplete(edge.start(), &lhs_sym).to_vec();
        let next_tok = chart.leaf(edge.end()).map(ToOwned::to_owned);
        for left_edge in left_candidates {
            let Some(left_tree) = left_edge.as_tree() else {
                continue;
            };
            if let Some(lc) = leftcorner
                && !lc.bottomup_filter(next_tok.as_deref(), left_tree.rhs(), left_tree.dot())
            {
                continue;
            }
            let new_edge = Edge::Tree(left_tree.move_dot_forward(edge.end())?);
            if chart.insert_with_backpointer(new_edge.clone(), &left_edge, edge)? {
                added.push(new_edge);
            }
        }
    } else if let Some(next_sym) = edge.nextsym() {
        let Some(left_tree) = edge.as_tree() else {
            return Ok(());
        };
        let right_candidates = if incremental {
            chart.select_empty_complete(edge.end(), next_sym).to_vec()
        } else {
            chart.select_complete(edge.end(), next_sym).to_vec()
        };
        for right_edge in right_candidates {
            if let Some(lc) = leftcorner {
                let next_tok = chart.leaf(right_edge.end());
                if !lc.bottomup_filter(next_tok, left_tree.rhs(), left_tree.dot()) {
                    continue;
                }
            }
            let new_edge = Edge::Tree(left_tree.move_dot_forward(right_edge.end())?);
            if chart.insert_with_backpointer(new_edge.clone(), edge, &right_edge)? {
                added.push(new_edge);
            }
        }
    }
    Ok(())
}

// DD:DQ-122 — Enforce ParseLimits (max_tokens, max_edges, max_steps, max_parses, max_parse_tree_nodes).
// DD:DQ-126 — Generic agenda-driven ChartParser supporting all CFG strategies.
/// Agenda-based context-free [`ChartParser`] parameterized by a [`ChartStrategy`].
#[derive(Debug, Clone)]
pub struct ChartParser {
    grammar: CFG,
    strategy: ChartStrategy,
    leftcorner: Option<LeftCornerTable>,
    limits: ParseLimits,
}

impl ChartParser {
    /// Construct a [`ChartParser`] with the default bottom-up left-corner strategy (`BU_LC_STRATEGY`).
    pub fn new(grammar: CFG) -> Self {
        Self {
            grammar,
            strategy: ChartStrategy::bottom_up_left_corner(),
            leftcorner: None,
            limits: ParseLimits::default(),
        }
    }

    /// Construct a [`ChartParser`] with an explicit [`ChartStrategy`] and [`ParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn with_strategy(
        grammar: CFG,
        strategy: ChartStrategy,
        limits: ParseLimits,
    ) -> Result<Self> {
        limits.validate()?;
        if strategy.needs_leftcorner() && !grammar.is_nonempty() {
            return Err(NltkError::invalid_argument(
                "grammar",
                "LeftCornerChartParser strategy requires a grammar without empty productions",
            ));
        }
        let leftcorner = if strategy.needs_leftcorner() {
            Some(LeftCornerTable::from_grammar(&grammar))
        } else {
            None
        };
        Ok(Self {
            grammar,
            strategy,
            leftcorner,
            limits,
        })
    }

    /// Borrow the active [`ChartStrategy`].
    pub fn strategy(&self) -> &ChartStrategy {
        &self.strategy
    }

    /// Borrow the active [`ParseLimits`].
    pub fn limits(&self) -> &ParseLimits {
        &self.limits
    }

    /// Run chart parsing on `tokens` and return the completed [`Chart`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn chart_parse(&self, tokens: &[&str]) -> Result<Chart> {
        self.limits.check_token_count(tokens.len())?;
        self.grammar.check_coverage(tokens)?;

        let mut chart = Chart::with_limits(tokens, self.limits)?;
        let mut td_cache: BTreeSet<(Nonterminal, usize)> = BTreeSet::new();

        let axioms: Vec<ChartRuleKind> = self
            .strategy
            .rules()
            .iter()
            .copied()
            .filter(|r| r.is_axiom())
            .collect();
        let inference_rules: Vec<ChartRuleKind> = self
            .strategy
            .rules()
            .iter()
            .copied()
            .filter(|r| !r.is_axiom())
            .collect();

        for axiom in axioms {
            let _ = apply_axiom(axiom, &mut chart, &self.grammar)?;
        }

        let mut agenda: Vec<Edge> = chart.edges().iter().rev().cloned().collect();
        let mut steps = 0usize;

        while let Some(edge) = agenda.pop() {
            steps += 1;
            if steps > self.limits.max_steps {
                return Err(parse_err(format!(
                    "ChartParser exceeded max_steps ({})",
                    self.limits.max_steps
                )));
            }
            for &rule in &inference_rules {
                let new_edges = apply_inference_rule(
                    rule,
                    &mut chart,
                    &self.grammar,
                    &edge,
                    self.leftcorner.as_ref(),
                    &mut td_cache,
                )?;
                agenda.extend(new_edges);
            }
        }

        Ok(chart)
    }
}

impl ParserI for ChartParser {
    fn grammar(&self) -> Option<&CFG> {
        Some(&self.grammar)
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<Tree<String, String>>> {
        let chart = self.chart_parse(tokens)?;
        chart.parses(self.grammar.start())
    }
}

// DD:DQ-126 — TopDownChartParser, BottomUpChartParser, BottomUpLeftCornerChartParser, LeftCornerChartParser.
/// Chart parser using the top-down strategy (`TD_STRATEGY`).
#[derive(Debug, Clone)]
pub struct TopDownChartParser {
    inner: ChartParser,
}

impl TopDownChartParser {
    /// Construct a [`TopDownChartParser`] with [`ParseLimits::default`].
    pub fn new(grammar: CFG) -> Self {
        Self {
            inner: ChartParser {
                grammar,
                strategy: ChartStrategy::top_down(),
                leftcorner: None,
                limits: ParseLimits::default(),
            },
        }
    }

    /// Construct a [`TopDownChartParser`] with explicit [`ParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn with_limits(grammar: CFG, limits: ParseLimits) -> Result<Self> {
        Ok(Self {
            inner: ChartParser::with_strategy(grammar, ChartStrategy::top_down(), limits)?,
        })
    }

    /// Build and return the populated [`Chart`] for `tokens`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn chart_parse(&self, tokens: &[&str]) -> Result<Chart> {
        self.inner.chart_parse(tokens)
    }
}

impl ParserI for TopDownChartParser {
    fn grammar(&self) -> Option<&CFG> {
        self.inner.grammar()
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<Tree<String, String>>> {
        self.inner.parse(tokens)
    }
}

/// Chart parser using the bottom-up strategy (`BU_STRATEGY`).
#[derive(Debug, Clone)]
pub struct BottomUpChartParser {
    inner: ChartParser,
}

impl BottomUpChartParser {
    /// Construct a [`BottomUpChartParser`] with [`ParseLimits::default`].
    pub fn new(grammar: CFG) -> Self {
        Self {
            inner: ChartParser {
                grammar,
                strategy: ChartStrategy::bottom_up(),
                leftcorner: None,
                limits: ParseLimits::default(),
            },
        }
    }

    /// Construct a [`BottomUpChartParser`] with explicit [`ParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn with_limits(grammar: CFG, limits: ParseLimits) -> Result<Self> {
        Ok(Self {
            inner: ChartParser::with_strategy(grammar, ChartStrategy::bottom_up(), limits)?,
        })
    }

    /// Build and return the populated [`Chart`] for `tokens`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn chart_parse(&self, tokens: &[&str]) -> Result<Chart> {
        self.inner.chart_parse(tokens)
    }
}

impl ParserI for BottomUpChartParser {
    fn grammar(&self) -> Option<&CFG> {
        self.inner.grammar()
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<Tree<String, String>>> {
        self.inner.parse(tokens)
    }
}

/// Chart parser using the bottom-up left-corner strategy (`BU_LC_STRATEGY`).
#[derive(Debug, Clone)]
pub struct BottomUpLeftCornerChartParser {
    inner: ChartParser,
}

impl BottomUpLeftCornerChartParser {
    /// Construct a [`BottomUpLeftCornerChartParser`] with [`ParseLimits::default`].
    pub fn new(grammar: CFG) -> Self {
        Self {
            inner: ChartParser::new(grammar),
        }
    }

    /// Construct a [`BottomUpLeftCornerChartParser`] with explicit [`ParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn with_limits(grammar: CFG, limits: ParseLimits) -> Result<Self> {
        Ok(Self {
            inner: ChartParser::with_strategy(
                grammar,
                ChartStrategy::bottom_up_left_corner(),
                limits,
            )?,
        })
    }

    /// Build and return the populated [`Chart`] for `tokens`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn chart_parse(&self, tokens: &[&str]) -> Result<Chart> {
        self.inner.chart_parse(tokens)
    }
}

impl ParserI for BottomUpLeftCornerChartParser {
    fn grammar(&self) -> Option<&CFG> {
        self.inner.grammar()
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<Tree<String, String>>> {
        self.inner.parse(tokens)
    }
}

/// Chart parser using the left-corner filtered strategy (`LC_STRATEGY`).
///
/// Rejects grammars containing empty productions with [`NltkError::InvalidArgument`].
#[derive(Debug, Clone)]
pub struct LeftCornerChartParser {
    inner: ChartParser,
}

impl LeftCornerChartParser {
    /// Construct a [`LeftCornerChartParser`] with [`ParseLimits::default`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn new(grammar: CFG) -> Result<Self> {
        Self::with_limits(grammar, ParseLimits::default())
    }

    /// Construct a [`LeftCornerChartParser`] with explicit [`ParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn with_limits(grammar: CFG, limits: ParseLimits) -> Result<Self> {
        Ok(Self {
            inner: ChartParser::with_strategy(grammar, ChartStrategy::left_corner(), limits)?,
        })
    }

    /// Build and return the populated [`Chart`] for `tokens`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn chart_parse(&self, tokens: &[&str]) -> Result<Chart> {
        self.inner.chart_parse(tokens)
    }
}

impl ParserI for LeftCornerChartParser {
    fn grammar(&self) -> Option<&CFG> {
        self.inner.grammar()
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<Tree<String, String>>> {
        self.inner.parse(tokens)
    }
}

// DD:DQ-126 — Pure, side-effect-free SteppingChartParser state machine.
/// Step-by-step chart parser state machine adding one edge per [`Self::step`] call, allowing
/// mid-parse strategy, grammar, or chart changes without GUI or console side effects.
#[derive(Debug, Clone)]
pub struct SteppingChartParser {
    grammar: CFG,
    strategy: ChartStrategy,
    leftcorner: Option<LeftCornerTable>,
    limits: ParseLimits,
    chart: Option<Chart>,
    current_chartrule: Option<ChartRuleKind>,
    pending_edges: Vec<Edge>,
    agenda: Vec<Edge>,
    active_edge: Option<Edge>,
    td_cache: BTreeSet<(Nonterminal, usize)>,
    axioms_done: bool,
    rule_cursor: usize,
}

impl SteppingChartParser {
    /// Construct a new [`SteppingChartParser`] with `grammar` and `strategy`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn new(grammar: CFG, strategy: ChartStrategy) -> Result<Self> {
        Self::with_limits(grammar, strategy, ParseLimits::default())
    }

    /// Construct a [`SteppingChartParser`] with explicit [`ParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn with_limits(grammar: CFG, strategy: ChartStrategy, limits: ParseLimits) -> Result<Self> {
        limits.validate()?;
        if strategy.needs_leftcorner() && !grammar.is_nonempty() {
            return Err(NltkError::invalid_argument(
                "grammar",
                "LeftCorner strategy requires a grammar without empty productions",
            ));
        }
        let leftcorner = if strategy.needs_leftcorner() {
            Some(LeftCornerTable::from_grammar(&grammar))
        } else {
            None
        };
        Ok(Self {
            grammar,
            strategy,
            leftcorner,
            limits,
            chart: None,
            current_chartrule: None,
            pending_edges: Vec::new(),
            agenda: Vec::new(),
            active_edge: None,
            td_cache: BTreeSet::new(),
            axioms_done: false,
            rule_cursor: 0,
        })
    }

    /// Initialize (or reset) the chart for `tokens`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn initialize(&mut self, tokens: &[&str]) -> Result<()> {
        self.chart = Some(Chart::with_limits(tokens, self.limits)?);
        self.restart_cursors();
        Ok(())
    }

    fn restart_cursors(&mut self) {
        self.pending_edges.clear();
        self.agenda = self
            .chart
            .as_ref()
            .map(|c| c.edges().iter().rev().cloned().collect())
            .unwrap_or_default();
        self.active_edge = None;
        self.td_cache.clear();
        self.axioms_done = false;
        self.rule_cursor = 0;
        self.current_chartrule = None;
    }

    /// Borrow the current [`ChartStrategy`].
    pub fn strategy(&self) -> &ChartStrategy {
        &self.strategy
    }

    /// Borrow the active [`Chart`], if initialized.
    pub fn chart(&self) -> Option<&Chart> {
        self.chart.as_ref()
    }

    /// Return the [`ChartRuleKind`] that produced the most recently stepped edge.
    pub fn current_chartrule(&self) -> Option<ChartRuleKind> {
        self.current_chartrule
    }

    /// Change the active [`ChartStrategy`] and restart rule scanning over the current chart.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn set_strategy(&mut self, strategy: ChartStrategy) -> Result<()> {
        if strategy == self.strategy {
            return Ok(());
        }
        if strategy.needs_leftcorner() && !self.grammar.is_nonempty() {
            return Err(NltkError::invalid_argument(
                "strategy",
                "LeftCorner strategy requires a grammar without empty productions",
            ));
        }
        self.leftcorner = if strategy.needs_leftcorner() {
            Some(LeftCornerTable::from_grammar(&self.grammar))
        } else {
            None
        };
        self.strategy = strategy;
        self.restart_cursors();
        Ok(())
    }

    /// Replace the grammar and restart rule scanning over the current chart.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn set_grammar(&mut self, grammar: CFG) -> Result<()> {
        if self.strategy.needs_leftcorner() && !grammar.is_nonempty() {
            return Err(NltkError::invalid_argument(
                "grammar",
                "active LeftCorner strategy requires a grammar without empty productions",
            ));
        }
        self.leftcorner = if self.strategy.needs_leftcorner() {
            Some(LeftCornerTable::from_grammar(&grammar))
        } else {
            None
        };
        self.grammar = grammar;
        self.restart_cursors();
        Ok(())
    }

    /// Replace the active [`Chart`] and restart rule scanning.
    pub fn set_chart(&mut self, chart: Chart) {
        self.chart = Some(chart);
        self.restart_cursors();
    }

    /// Return all complete parse trees currently present in the chart.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn parses(&self) -> Result<Vec<Tree<String, String>>> {
        let Some(ref chart) = self.chart else {
            return Err(parse_err("SteppingChartParser must be initialized first"));
        };
        chart.parses(self.grammar.start())
    }

    /// Advance the chart by a single newly derived edge, returning `Ok(None)` when saturated.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn step(&mut self) -> Result<Option<Edge>> {
        if self.chart.is_none() {
            return Err(parse_err("SteppingChartParser must be initialized first"));
        }

        if !self.pending_edges.is_empty() {
            return Ok(Some(self.pending_edges.remove(0)));
        }

        let Some(ref mut chart) = self.chart else {
            return Ok(None);
        };

        // 1. Run axiom rules once after initialization / restart.
        if !self.axioms_done {
            for &rule in self.strategy.rules() {
                if rule.is_axiom() {
                    let added = apply_axiom(rule, chart, &self.grammar)?;
                    if !added.is_empty() {
                        self.current_chartrule = Some(rule);
                        self.agenda.extend(added.iter().rev().cloned());
                        self.pending_edges = added;
                        return Ok(Some(self.pending_edges.remove(0)));
                    }
                }
            }
            self.axioms_done = true;
        }

        // 2. Drain agenda of newly added or CPL-updated edges across inference rules.
        let inference_rules: Vec<ChartRuleKind> = self
            .strategy
            .rules()
            .iter()
            .copied()
            .filter(|r| !r.is_axiom())
            .collect();
        if inference_rules.is_empty() {
            return Ok(None);
        }

        loop {
            if self.active_edge.is_none() {
                let Some(next) = self.agenda.pop() else {
                    return Ok(None);
                };
                self.active_edge = Some(next);
                self.rule_cursor = 0;
            }

            let Some(ref edge) = self.active_edge else {
                return Ok(None);
            };

            while self.rule_cursor < inference_rules.len() {
                let rule = inference_rules[self.rule_cursor];
                self.rule_cursor += 1;
                let added = apply_inference_rule(
                    rule,
                    chart,
                    &self.grammar,
                    edge,
                    self.leftcorner.as_ref(),
                    &mut self.td_cache,
                )?;
                if !added.is_empty() {
                    self.current_chartrule = Some(rule);
                    self.agenda.extend(added.iter().cloned());
                    self.pending_edges = added;
                    return Ok(Some(self.pending_edges.remove(0)));
                }
            }

            self.active_edge = None;
        }
    }
}

impl ParserI for SteppingChartParser {
    fn grammar(&self) -> Option<&CFG> {
        Some(&self.grammar)
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<Tree<String, String>>> {
        self.limits.check_token_count(tokens.len())?;
        self.grammar.check_coverage(tokens)?;
        let mut runner =
            Self::with_limits(self.grammar.clone(), self.strategy.clone(), self.limits)?;
        runner.initialize(tokens)?;
        let mut steps = 0usize;
        while runner.step()?.is_some() {
            steps += 1;
            if steps > self.limits.max_steps {
                return Err(parse_err(format!(
                    "SteppingChartParser exceeded max_steps ({})",
                    self.limits.max_steps
                )));
            }
        }
        runner.parses()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn demo_grammar() -> CFG {
        CFG::from_string(
            r#"
            S  -> NP VP
            PP -> "with" NP
            NP -> NP PP | Det Noun | "John" | "I"
            VP -> VP PP | Verb NP | Verb
            Det -> "the" | "my" | "a"
            Noun -> "dog" | "cookie"
            Verb -> "ate" | "saw"
            "#,
        )
        .unwrap()
    }

    #[test]
    fn all_chart_strategies_and_stepping_produce_five_golden_parses() {
        let g = demo_grammar();
        let sent = [
            "I", "saw", "John", "with", "a", "dog", "with", "my", "cookie",
        ];

        let td = TopDownChartParser::new(g.clone()).parse(&sent).unwrap();
        let bu = BottomUpChartParser::new(g.clone()).parse(&sent).unwrap();
        let bulc = BottomUpLeftCornerChartParser::new(g.clone())
            .parse(&sent)
            .unwrap();
        let lc = LeftCornerChartParser::new(g.clone())
            .unwrap()
            .parse(&sent)
            .unwrap();
        let step = SteppingChartParser::new(g, ChartStrategy::top_down())
            .unwrap()
            .parse(&sent)
            .unwrap();

        let to_set = |v: Vec<Tree<String, String>>| -> BTreeSet<Tree<String, String>> {
            v.into_iter().collect()
        };
        assert_eq!(td.len(), 5);
        assert_eq!(to_set(td.clone()), to_set(bu));
        assert_eq!(to_set(td.clone()), to_set(bulc));
        assert_eq!(to_set(td.clone()), to_set(lc));
        assert_eq!(to_set(td), to_set(step));
    }

    #[test]
    fn leftcorner_rejects_empty_grammar_and_chart_blocks_catalan_and_dot_injection() {
        let eps = CFG::from_string("S -> A 'a'\nA ->").unwrap();
        assert!(matches!(
            LeftCornerChartParser::new(eps),
            Err(NltkError::InvalidArgument { parameter, .. }) if parameter == "grammar"
        ));

        // CVE-2026-12886: Catalan blowup S -> S S | 'a' must hit max_parse_tree_nodes cleanly.
        let catalan = CFG::from_string("S -> S S | 'a'").unwrap();
        let parser = ChartParser::with_strategy(
            catalan,
            ChartStrategy::bottom_up_left_corner(),
            ParseLimits::default().with_max_parse_tree_nodes(200),
        )
        .unwrap();
        let tokens = ["a"; 10];
        let err = parser.parse(&tokens).unwrap_err();
        assert!(matches!(
            err,
            NltkError::Domain {
                module: "parse",
                ..
            }
        ));

        // CWE-116 DOT escaping & NUL rejection.
        let mut chart = Chart::new(&["a\"b\nc"]);
        let _ = chart
            .insert(Edge::Leaf(LeafEdge::new("a\"b\nc", 0)), vec![])
            .unwrap();
        let dot = chart.dot_digraph().unwrap();
        assert!(dot.contains(r#"a\"b\nc"#));

        let nul_chart = Chart::new(&["bad\0tok"]);
        assert!(nul_chart.dot_digraph().is_err());
    }

    #[test]
    fn cyclic_unary_grammar_extracts_acyclic_trees_without_infinite_recursion() {
        let cyclic = CFG::from_string("S -> S | 'a'").unwrap();
        let parser = ChartParser::new(cyclic);
        let parses = parser.parse(&["a"]).unwrap();
        // Both acyclic edge derivations `(S a)` and `(S (S a))` are extracted; the self-cycle
        // on `S -> S *` is broken via active-edge memoization.
        assert_eq!(parses.len(), 2);
    }
}
