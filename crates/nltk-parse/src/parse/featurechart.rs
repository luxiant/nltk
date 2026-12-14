//! Feature-based chart and Earley parsers (`FeatureTree`, `FeatureParserI`, `FeatureTreeEdge`,
//! `FeatureEdge`, `FeatureChart`, `InstantiateVarsChart`, `FeatureLeftCornerTable`,
//! `FeatureChartParser` strategy family, and `FeatureEarleyChartParser` / `FeatureIncremental*`).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::hash::{Hash, Hasher};

use nltk_resf_core::featstruct::{
    Bindings, FeatStruct, FeatValue, UnifyConfig, find_variables, rename_variables,
    substitute_bindings, unify_with_config,
};
use nltk_resf_core::grammar::{FeatureGrammar, FeatureProduction, FeatureSymbol};
use nltk_resf_core::logic::{Variable, unique_variable};
use nltk_resf_core::tree::{Tree, TreeNode};
use nltk_resf_infra::util::{invert_graph, transitive_closure};
use nltk_resf_infra::{NltkError, Result};

use crate::limits::ParseLimits;
use crate::parse::chart::LeafEdge;

fn parse_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("parse", msg)
}

// DD:DQ-131 — Preserve nonterminal FeatStruct and SEM logic expressions losslessly in FeatureTree.
/// Parse tree whose internal node labels are [`FeatStruct`]s (preserving `SEM` and agreement
/// features) and whose leaves are surface token strings.
pub type FeatureTree = Tree<FeatStruct, String>;

// DD:DQ-131 — Provide lossless string-tree bridge for interoperability with ParserI consumers.
/// Convert a [`FeatureTree`] into a string-labeled [`Tree<String, String>`] by formatting each
/// internal [`FeatStruct`] node label via [`Display`](fmt::Display).
pub fn feature_tree_to_string_tree(tree: &FeatureTree) -> Tree<String, String> {
    let children = tree
        .children()
        .iter()
        .map(|child| match child {
            TreeNode::Node(sub) => TreeNode::Node(feature_tree_to_string_tree(sub)),
            TreeNode::Leaf(leaf) => TreeNode::Leaf(leaf.clone()),
        })
        .collect();
    Tree::new(tree.label().to_string(), children)
}

// DD:F-1 — Provide NLTK-compatible feature parser interface with thread safety.
// DD:DQ-131 — Define thread-safe FeatureParserI returning Result<Vec<FeatureTree>>.
/// Common thread-safe interface implemented by feature-based syntactic parsers.
pub trait FeatureParserI: Send + Sync {
    /// Borrow the underlying [`FeatureGrammar`].
    fn grammar(&self) -> &FeatureGrammar;

    /// Parse a tokenized sentence into all valid [`FeatureTree`] derivations permitted by the
    /// parser's grammar and resource limits.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn parse(&self, tokens: &[&str]) -> Result<Vec<FeatureTree>>;

    /// Parse a tokenized sentence and return the first derivation, if any.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    fn parse_one(&self, tokens: &[&str]) -> Result<Option<FeatureTree>> {
        Ok(self.parse(tokens)?.into_iter().next())
    }

    /// Parse a batch of tokenized sentences in order.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    fn parse_sents(&self, sents: &[&[&str]]) -> Result<Vec<Vec<FeatureTree>>> {
        let mut out = Vec::with_capacity(sents.len());
        for sent in sents {
            out.push(self.parse(sent)?);
        }
        Ok(out)
    }
}

/// Canonical value-owned representation of a bound variable value enabling total `Ord` and `Hash`
/// on [`FeatureTreeEdge`] without modifying `crates/nltk-core`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum BindingKey {
    Atom(FeatValue),
    Struct(FeatStruct),
}

fn canonicalize_bindings(bindings: &Bindings) -> Vec<(Variable, BindingKey)> {
    bindings
        .iter()
        .map(|(var, val)| {
            let key = match val {
                FeatValue::Ref(_) => match bindings.get_struct(var) {
                    Some(fs) => BindingKey::Struct(fs),
                    None => BindingKey::Atom(val.clone()),
                },
                other => BindingKey::Atom(other.clone()),
            };
            (var.clone(), key)
        })
        .collect()
}

fn collect_binding_variables(bindings: &Bindings, out: &mut BTreeSet<Variable>) {
    for (var, val) in bindings.iter() {
        out.insert(var.clone());
        match val {
            FeatValue::Variable(v) => {
                out.insert(v.clone());
            }
            FeatValue::Expression(expr) => {
                out.extend(expr.variables());
            }
            FeatValue::Ref(_) => {
                if let Some(sub) = bindings.get_struct(var) {
                    out.extend(find_variables(&sub));
                }
            }
            _ => {}
        }
    }
}

fn collect_production_variables(prod: &FeatureProduction) -> BTreeSet<Variable> {
    let mut vars = find_variables(prod.lhs());
    for sym in prod.rhs() {
        if let FeatureSymbol::Nonterminal(fs) = sym {
            vars.extend(find_variables(fs));
        }
    }
    vars
}

// DD:DQ-131 — Value-owned FeatureTreeEdge with total Ord/Eq/Hash and complete-edge substitution.
/// A dotted feature-grammar production hypothesis with shared variable [`Bindings`].
///
/// When `dot == rhs.len()` and `bindings` is non-empty, construction applies `bindings` to `lhs`
/// and every nonterminal in `rhs` (including embedded `SEM` beta reduction) and clears `bindings`
/// so equivalent completed edges deduplicate identically.
#[derive(Debug, Clone)]
pub struct FeatureTreeEdge {
    span: (usize, usize),
    lhs: FeatStruct,
    rhs: Vec<FeatureSymbol>,
    dot: usize,
    bindings: Bindings,
    binding_key: Vec<(Variable, BindingKey)>,
}

impl PartialEq for FeatureTreeEdge {
    fn eq(&self, other: &Self) -> bool {
        self.span == other.span
            && self.dot == other.dot
            && self.lhs == other.lhs
            && self.rhs == other.rhs
            && self.binding_key == other.binding_key
    }
}

impl Eq for FeatureTreeEdge {}

impl PartialOrd for FeatureTreeEdge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for FeatureTreeEdge {
    fn cmp(&self, other: &Self) -> Ordering {
        self.span
            .cmp(&other.span)
            .then_with(|| self.dot.cmp(&other.dot))
            .then_with(|| self.lhs.cmp(&other.lhs))
            .then_with(|| self.rhs.cmp(&other.rhs))
            .then_with(|| self.binding_key.cmp(&other.binding_key))
    }
}

impl Hash for FeatureTreeEdge {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.span.hash(state);
        self.dot.hash(state);
        self.lhs.hash(state);
        self.rhs.hash(state);
        self.binding_key.hash(state);
    }
}

impl FeatureTreeEdge {
    /// Construct a validated [`FeatureTreeEdge`], applying and clearing `bindings` automatically
    /// when `dot == rhs.len()`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn new(
        span: (usize, usize),
        lhs: FeatStruct,
        rhs: Vec<FeatureSymbol>,
        dot: usize,
        bindings: Bindings,
    ) -> Result<Self> {
        if span.0 > span.1 {
            return Err(NltkError::invalid_argument(
                "span",
                format!(
                    "FeatureTreeEdge span start ({}) exceeds end ({})",
                    span.0, span.1
                ),
            ));
        }
        if dot > rhs.len() {
            return Err(NltkError::invalid_argument(
                "dot",
                format!(
                    "FeatureTreeEdge dot ({dot}) exceeds RHS length ({})",
                    rhs.len()
                ),
            ));
        }

        let (final_lhs, final_rhs, final_bindings) = if dot == rhs.len() && !bindings.is_empty() {
            let bound_lhs = substitute_bindings(&lhs, &bindings)?;
            let mut bound_rhs = Vec::with_capacity(rhs.len());
            for sym in rhs {
                match sym {
                    FeatureSymbol::Nonterminal(fs) => {
                        bound_rhs.push(FeatureSymbol::Nonterminal(substitute_bindings(
                            &fs, &bindings,
                        )?));
                    }
                    FeatureSymbol::Terminal(t) => bound_rhs.push(FeatureSymbol::Terminal(t)),
                    other => bound_rhs.push(other),
                }
            }
            (bound_lhs, bound_rhs, Bindings::new())
        } else {
            (lhs, rhs, bindings)
        };

        let binding_key = canonicalize_bindings(&final_bindings);
        Ok(Self {
            span,
            lhs: final_lhs,
            rhs: final_rhs,
            dot,
            bindings: final_bindings,
            binding_key,
        })
    }

    /// Construct a zero-width [`FeatureTreeEdge`] at `index` from `prod`.
    pub fn from_production(prod: &FeatureProduction, index: usize) -> Self {
        let bindings = Bindings::new();
        Self {
            span: (index, index),
            lhs: prod.lhs().clone(),
            rhs: prod.rhs().to_vec(),
            dot: 0,
            bindings,
            binding_key: Vec::new(),
        }
    }

    /// Return `(start, end)` token indices.
    pub fn span(&self) -> (usize, usize) {
        self.span
    }

    /// Return the start token index.
    pub fn start(&self) -> usize {
        self.span.0
    }

    /// Return the end token index.
    pub fn end(&self) -> usize {
        self.span.1
    }

    /// Return `end - start`.
    pub fn length(&self) -> usize {
        self.span.1 - self.span.0
    }

    /// Borrow the left-hand side [`FeatStruct`].
    pub fn lhs(&self) -> &FeatStruct {
        &self.lhs
    }

    /// Borrow the right-hand side [`FeatureSymbol`] slice.
    pub fn rhs(&self) -> &[FeatureSymbol] {
        &self.rhs
    }

    /// Return the dot position (`0..=rhs.len()`).
    pub fn dot(&self) -> usize {
        self.dot
    }

    /// Return `true` when `dot == rhs.len()`.
    pub fn is_complete(&self) -> bool {
        self.dot == self.rhs.len()
    }

    /// Return `true` when `dot < rhs.len()`.
    pub fn is_incomplete(&self) -> bool {
        self.dot < self.rhs.len()
    }

    /// Borrow the next unmatched [`FeatureSymbol`], if incomplete.
    pub fn nextsym(&self) -> Option<&FeatureSymbol> {
        self.rhs.get(self.dot)
    }

    /// Return the next unmatched symbol with current `bindings` substituted in.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn next_with_bindings(&self) -> Result<Option<FeatureSymbol>> {
        match self.nextsym() {
            None => Ok(None),
            Some(FeatureSymbol::Nonterminal(fs)) => Ok(Some(FeatureSymbol::Nonterminal(
                substitute_bindings(fs, &self.bindings)?,
            ))),
            Some(other) => Ok(Some(other.clone())),
        }
    }

    /// Borrow the current [`Bindings`].
    pub fn bindings(&self) -> &Bindings {
        &self.bindings
    }

    /// Return the set of all [`Variable`]s occurring in `lhs`, `rhs`, or `bindings`.
    pub fn variables(&self) -> BTreeSet<Variable> {
        let mut vars = find_variables(&self.lhs);
        for sym in &self.rhs {
            if let FeatureSymbol::Nonterminal(fs) = sym {
                vars.extend(find_variables(fs));
            }
        }
        collect_binding_variables(&self.bindings, &mut vars);
        vars
    }

    /// Advance the dot by one with updated `new_end` and `bindings`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn move_dot_forward(&self, new_end: usize, bindings: Bindings) -> Result<Self> {
        if self.is_complete() {
            return Err(parse_err(
                "cannot advance dot on a complete FeatureTreeEdge",
            ));
        }
        Self::new(
            (self.span.0, new_end),
            self.lhs.clone(),
            self.rhs.clone(),
            self.dot + 1,
            bindings,
        )
    }

    fn with_lhs(&self, new_lhs: FeatStruct) -> Self {
        Self {
            span: self.span,
            lhs: new_lhs,
            rhs: self.rhs.clone(),
            dot: self.dot,
            bindings: self.bindings.clone(),
            binding_key: self.binding_key.clone(),
        }
    }
}

impl fmt::Display for FeatureTreeEdge {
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
        if !self.is_complete() {
            f.write_str(" {")?;
            for (idx, (var, val)) in self.bindings.iter().enumerate() {
                if idx > 0 {
                    f.write_str(", ")?;
                }
                match val {
                    FeatValue::Ref(_) => {
                        if let Some(fs) = self.bindings.get_struct(var) {
                            write!(f, "{var}: {fs}")?;
                        } else {
                            write!(f, "{var}: {val:?}")?;
                        }
                    }
                    other => write!(f, "{var}: {other:?}")?,
                }
            }
            f.write_str("}")?;
        }
        Ok(())
    }
}

// DD:DQ-16 — Mark extensible FeatureEdge enum #[non_exhaustive].
// DD:DQ-131 — Represent feature chart edges as value-owned Tree or Leaf variants.
/// A chart edge stored inside [`FeatureChart`] or [`InstantiateVarsChart`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum FeatureEdge {
    /// A dotted feature-grammar production edge.
    Tree(FeatureTreeEdge),
    /// A terminal leaf edge spanning `(index, index + 1)`.
    Leaf(LeafEdge),
}

impl FeatureEdge {
    /// Return `(start, end)` token indices.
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

    /// Borrow the underlying [`FeatureTreeEdge`] when `self` is [`FeatureEdge::Tree`].
    pub fn as_tree(&self) -> Option<&FeatureTreeEdge> {
        match self {
            Self::Tree(e) => Some(e),
            Self::Leaf(_) => None,
        }
    }

    /// Borrow the underlying [`LeafEdge`] when `self` is [`FeatureEdge::Leaf`].
    pub fn as_leaf(&self) -> Option<&LeafEdge> {
        match self {
            Self::Leaf(e) => Some(e),
            Self::Tree(_) => None,
        }
    }
}

impl fmt::Display for FeatureEdge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tree(e) => fmt::Display::fmt(e, f),
            Self::Leaf(e) => fmt::Display::fmt(e, f),
        }
    }
}

/// Type-level symbol used to key [`FeatureChart`] indexes and [`FeatureLeftCornerTable`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum FeatureTypeKey {
    Nonterminal(Option<FeatValue>),
    Terminal(String),
}

fn feature_symbol_key(sym: &FeatureSymbol) -> FeatureTypeKey {
    match sym {
        FeatureSymbol::Nonterminal(fs) => FeatureTypeKey::Nonterminal(fs.type_value().cloned()),
        FeatureSymbol::Terminal(t) => FeatureTypeKey::Terminal(t.clone()),
        _ => FeatureTypeKey::Nonterminal(None),
    }
}

fn feature_edge_lhs_key(edge: &FeatureEdge) -> FeatureTypeKey {
    match edge {
        FeatureEdge::Tree(te) => FeatureTypeKey::Nonterminal(te.lhs().type_value().cloned()),
        FeatureEdge::Leaf(le) => FeatureTypeKey::Terminal(le.leaf().to_string()),
    }
}

/// Return `true` when every production in `grammar` has a non-empty right-hand side.
pub fn is_feature_grammar_nonempty(grammar: &FeatureGrammar) -> bool {
    grammar.productions().iter().all(|p| !p.rhs().is_empty())
}

// DD:DQ-131 — Precompute type-level left-corner closure internally without modifying nltk-core.
/// Precomputed `*type*`-level left-corner reachability table for [`FeatureLeftCornerChartParser`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeatureLeftCornerTable {
    parents: BTreeMap<FeatureTypeKey, BTreeSet<FeatureTypeKey>>,
}

impl FeatureLeftCornerTable {
    /// Precompute the reflexive-transitive left-corner closure for `grammar`.
    ///
    /// Rejects grammars containing empty (`epsilon`) productions with
    /// [`NltkError::InvalidArgument`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn from_grammar(grammar: &FeatureGrammar) -> Result<Self> {
        if !is_feature_grammar_nonempty(grammar) {
            return Err(NltkError::invalid_argument(
                "grammar",
                "FeatureLeftCornerTable requires a feature grammar without empty productions",
            ));
        }

        let mut direct: BTreeMap<FeatureTypeKey, BTreeSet<FeatureTypeKey>> = BTreeMap::new();
        for prod in grammar.productions() {
            if let Some(first) = prod.rhs().first() {
                let lhs_key = FeatureTypeKey::Nonterminal(prod.lhs().type_value().cloned());
                let first_key = feature_symbol_key(first);
                direct.entry(lhs_key).or_default().insert(first_key);
            }
        }

        let closure = transitive_closure(&direct, true);
        let parents = invert_graph(&closure);
        Ok(Self { parents })
    }

    /// Return `true` when `lhs_type` can derive `child_key` as a left corner (or equals it).
    fn is_left_corner(&self, lhs: &FeatStruct, child: &FeatureTypeKey) -> bool {
        let lhs_key = FeatureTypeKey::Nonterminal(lhs.type_value().cloned());
        if &lhs_key == child {
            return true;
        }
        self.parents
            .get(child)
            .is_some_and(|ancestors| ancestors.contains(&lhs_key))
    }
}

// DD:DQ-130 — Enforce ParseLimits (max_edges, max_steps, max_parses, max_parse_depth, max_unify_steps).
// DD:DQ-131 — Deterministic BTreeMap/BTreeSet feature chart with type-keyed indexes and tree extraction.
/// Deterministic feature chart storing [`FeatureEdge`]s, backpointers, and `*type*`-keyed indexes.
#[derive(Debug, Clone)]
pub struct FeatureChart {
    tokens: Vec<String>,
    limits: ParseLimits,
    edges: Vec<FeatureEdge>,
    edge_set: BTreeSet<FeatureEdge>,
    edge_to_cpls: BTreeMap<FeatureEdge, BTreeSet<Vec<FeatureEdge>>>,
    by_end: BTreeMap<usize, Vec<FeatureEdge>>,
    incomplete_by_end_next: BTreeMap<(usize, FeatureTypeKey), Vec<FeatureTreeEdge>>,
    complete_by_start_lhs: BTreeMap<(usize, FeatureTypeKey), Vec<FeatureEdge>>,
    complete_empty_by_pos_lhs: BTreeMap<(usize, FeatureTypeKey), Vec<FeatureEdge>>,
    steps: usize,
}

impl FeatureChart {
    /// Construct an empty [`FeatureChart`] for `tokens` using [`ParseLimits::default`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn new(tokens: Vec<String>) -> Result<Self> {
        Self::with_limits(tokens, ParseLimits::default())
    }

    /// Construct an empty [`FeatureChart`] for `tokens` under explicit `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn with_limits(tokens: Vec<String>, limits: ParseLimits) -> Result<Self> {
        limits.check_token_count(tokens.len())?;
        Ok(Self {
            tokens,
            limits,
            edges: Vec::new(),
            edge_set: BTreeSet::new(),
            edge_to_cpls: BTreeMap::new(),
            by_end: BTreeMap::new(),
            incomplete_by_end_next: BTreeMap::new(),
            complete_by_start_lhs: BTreeMap::new(),
            complete_empty_by_pos_lhs: BTreeMap::new(),
            steps: 0,
        })
    }

    /// Borrow the input token sequence.
    pub fn leaves(&self) -> &[String] {
        &self.tokens
    }

    /// Borrow the token at `index`.
    pub fn leaf(&self, index: usize) -> Option<&str> {
        self.tokens.get(index).map(String::as_str)
    }

    /// Return the number of input tokens.
    pub fn num_leaves(&self) -> usize {
        self.tokens.len()
    }

    /// Return the number of unique edges currently stored in the chart.
    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }

    /// Borrow all edges in deterministic insertion order.
    pub fn edges(&self) -> &[FeatureEdge] {
        &self.edges
    }

    /// Borrow the active [`ParseLimits`].
    pub fn limits(&self) -> &ParseLimits {
        &self.limits
    }

    /// Return `true` if `edge` is already present in the chart.
    pub fn contains(&self, edge: &FeatureEdge) -> bool {
        self.edge_set.contains(edge)
    }

    /// Return the child-pointer lists recorded for `edge`.
    pub fn child_pointer_lists(&self, edge: &FeatureEdge) -> Vec<Vec<FeatureEdge>> {
        self.edge_to_cpls
            .get(edge)
            .map(|set| set.iter().cloned().collect())
            .unwrap_or_default()
    }

    fn tick_step(&mut self) -> Result<()> {
        self.steps += 1;
        if self.steps > self.limits.max_steps {
            return Err(parse_err(format!(
                "feature chart parser exceeded max_steps ({})",
                self.limits.max_steps
            )));
        }
        Ok(())
    }

    /// Insert `edge` together with child-pointer lists `cpls`.
    ///
    /// Returns `Ok(true)` if `edge` is new or if at least one new child-pointer list was added.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn insert(&mut self, edge: FeatureEdge, cpls: Vec<Vec<FeatureEdge>>) -> Result<bool> {
        self.tick_step()?;
        let is_new_edge = !self.edge_set.contains(&edge);
        if is_new_edge {
            if self.edges.len() >= self.limits.max_edges {
                return Err(parse_err(format!(
                    "feature chart exceeded max_edges ({})",
                    self.limits.max_edges
                )));
            }
            self.edge_set.insert(edge.clone());
            self.edges.push(edge.clone());
            self.register_indexes(&edge);
        }

        let entry = self.edge_to_cpls.entry(edge).or_default();
        let mut added_cpl = false;
        for cpl in cpls {
            if entry.insert(cpl) {
                added_cpl = true;
            }
        }
        Ok(is_new_edge || added_cpl)
    }

    /// Insert `new_edge` created by advancing `previous_edge` over `child_edge`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn insert_with_backpointer(
        &mut self,
        new_edge: FeatureTreeEdge,
        previous_edge: &FeatureTreeEdge,
        child_edge: &FeatureEdge,
    ) -> Result<bool> {
        let prev_key = FeatureEdge::Tree(previous_edge.clone());
        let prev_cpls: Vec<Vec<FeatureEdge>> = self
            .edge_to_cpls
            .get(&prev_key)
            .map(|s| s.iter().cloned().collect())
            .unwrap_or_default();

        let new_cpls: Vec<Vec<FeatureEdge>> = if prev_cpls.is_empty() {
            vec![vec![child_edge.clone()]]
        } else {
            prev_cpls
                .into_iter()
                .map(|mut cpl| {
                    cpl.push(child_edge.clone());
                    cpl
                })
                .collect()
        };
        self.insert(FeatureEdge::Tree(new_edge), new_cpls)
    }

    fn register_indexes(&mut self, edge: &FeatureEdge) {
        self.by_end
            .entry(edge.end())
            .or_default()
            .push(edge.clone());
        if edge.is_complete() {
            let key = feature_edge_lhs_key(edge);
            self.complete_by_start_lhs
                .entry((edge.start(), key.clone()))
                .or_default()
                .push(edge.clone());
            if edge.start() == edge.end() {
                self.complete_empty_by_pos_lhs
                    .entry((edge.start(), key))
                    .or_default()
                    .push(edge.clone());
            }
        } else if let FeatureEdge::Tree(te) = edge
            && let Some(next) = te.nextsym()
        {
            let key = feature_symbol_key(next);
            self.incomplete_by_end_next
                .entry((te.end(), key))
                .or_default()
                .push(te.clone());
        }
    }

    fn edges_ending_at(&self, end: usize) -> Vec<FeatureEdge> {
        self.by_end.get(&end).cloned().unwrap_or_default()
    }

    fn incomplete_for(&self, end: usize, next_key: &FeatureTypeKey) -> Vec<FeatureTreeEdge> {
        self.incomplete_by_end_next
            .get(&(end, next_key.clone()))
            .cloned()
            .unwrap_or_default()
    }

    fn complete_for(&self, start: usize, lhs_key: &FeatureTypeKey) -> Vec<FeatureEdge> {
        self.complete_by_start_lhs
            .get(&(start, lhs_key.clone()))
            .cloned()
            .unwrap_or_default()
    }

    fn complete_empty_for(&self, pos: usize, lhs_key: &FeatureTypeKey) -> Vec<FeatureEdge> {
        self.complete_empty_by_pos_lhs
            .get(&(pos, lhs_key.clone()))
            .cloned()
            .unwrap_or_default()
    }

    /// Extract all complete parse [`FeatureTree`]s whose root spans `(0, num_leaves)` and unifies
    /// with `start`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn parses(&self, start: &FeatStruct) -> Result<Vec<FeatureTree>> {
        let unify_cfg = UnifyConfig::default()
            .with_max_steps(self.limits.max_unify_steps)
            .with_rename_vars(true);
        let mut results = Vec::new();
        let mut seen = BTreeSet::new();
        let mut node_budget = self.limits.max_parse_tree_nodes;

        for edge in &self.edges {
            let FeatureEdge::Tree(te) = edge else {
                continue;
            };
            if te.start() == 0
                && te.end() == self.tokens.len()
                && te.is_complete()
                && te.lhs().type_value() == start.type_value()
                && unify_with_config(te.lhs(), start, None, &unify_cfg)?.is_some()
            {
                let mut visiting = BTreeSet::new();
                let trees = self.extract_trees(edge, 0, &mut visiting, &mut node_budget)?;
                for tree in trees {
                    if seen.insert(tree.clone()) {
                        results.push(tree);
                        if results.len() > self.limits.max_parses {
                            return Err(parse_err(format!(
                                "feature chart exceeded max_parses ({})",
                                self.limits.max_parses
                            )));
                        }
                    }
                }
            }
        }
        Ok(results)
    }

    fn extract_trees(
        &self,
        edge: &FeatureEdge,
        depth: usize,
        visiting: &mut BTreeSet<FeatureEdge>,
        node_budget: &mut usize,
    ) -> Result<Vec<FeatureTree>> {
        if depth > self.limits.max_parse_depth {
            return Err(parse_err(format!(
                "feature chart tree extraction exceeded max_parse_depth ({})",
                self.limits.max_parse_depth
            )));
        }
        let FeatureEdge::Tree(te) = edge else {
            return Ok(Vec::new());
        };
        if !te.is_complete() {
            return Ok(Vec::new());
        }
        if !visiting.insert(edge.clone()) {
            // Break unary / epsilon cycles safely.
            return Ok(Vec::new());
        }

        let cpls = self.child_pointer_lists(edge);
        let mut trees = Vec::new();

        if cpls.is_empty() {
            if te.rhs().is_empty() {
                spend_tree_node(node_budget, self.limits.max_parse_tree_nodes)?;
                trees.push(Tree::new(te.lhs().clone(), Vec::new()));
            }
            visiting.remove(edge);
            return Ok(trees);
        }

        for cpl in cpls {
            if cpl.is_empty() {
                spend_tree_node(node_budget, self.limits.max_parse_tree_nodes)?;
                trees.push(Tree::new(te.lhs().clone(), Vec::new()));
                if trees.len() > self.limits.max_parses {
                    visiting.remove(edge);
                    return Err(parse_err(format!(
                        "feature chart exceeded max_parses ({})",
                        self.limits.max_parses
                    )));
                }
                continue;
            }

            let mut combos: Vec<Vec<TreeNode<FeatStruct, String>>> = vec![Vec::new()];
            let mut valid = true;

            for child_edge in &cpl {
                let child_options: Vec<TreeNode<FeatStruct, String>> = match child_edge {
                    FeatureEdge::Leaf(le) => vec![TreeNode::Leaf(le.leaf().to_string())],
                    FeatureEdge::Tree(_) => self
                        .extract_trees(child_edge, depth + 1, visiting, node_budget)?
                        .into_iter()
                        .map(TreeNode::Node)
                        .collect(),
                };
                if child_options.is_empty() {
                    valid = false;
                    break;
                }
                let mut next_combos = Vec::new();
                for prefix in &combos {
                    for opt in &child_options {
                        let mut extended = prefix.clone();
                        extended.push(opt.clone());
                        next_combos.push(extended);
                        if next_combos.len() > self.limits.max_parses {
                            visiting.remove(edge);
                            return Err(parse_err(format!(
                                "feature chart exceeded max_parses ({})",
                                self.limits.max_parses
                            )));
                        }
                    }
                }
                combos = next_combos;
            }

            if valid {
                for children in combos {
                    spend_tree_node(node_budget, self.limits.max_parse_tree_nodes)?;
                    trees.push(Tree::new(te.lhs().clone(), children));
                    if trees.len() > self.limits.max_parses {
                        visiting.remove(edge);
                        return Err(parse_err(format!(
                            "feature chart exceeded max_parses ({})",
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

fn spend_tree_node(remaining: &mut usize, max_nodes: usize) -> Result<()> {
    if *remaining == 0 {
        return Err(parse_err(format!(
            "feature chart tree extraction exceeded max_parse_tree_nodes ({max_nodes})"
        )));
    }
    *remaining -= 1;
    Ok(())
}

// DD:F-3 — Eliminate global logic._counter in InstantiateVarsChart using chart-local BTreeSet.
// DD:DQ-131 — Deterministically instantiate `@`-prefixed variables on complete edges.
/// Specialized feature chart that instantiates `@`-prefixed variables in completed edge LHS
/// feature structures with deterministic fresh [`Variable`]s scoped to this chart instance.
#[derive(Debug, Clone)]
pub struct InstantiateVarsChart {
    inner: FeatureChart,
    used_vars: BTreeSet<Variable>,
    instantiated: BTreeSet<FeatureTreeEdge>,
}

impl InstantiateVarsChart {
    /// Construct a new [`InstantiateVarsChart`] for `tokens` using [`ParseLimits::default`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn new(tokens: Vec<String>) -> Result<Self> {
        Self::with_limits(tokens, ParseLimits::default())
    }

    /// Construct a new [`InstantiateVarsChart`] under explicit `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn with_limits(tokens: Vec<String>, limits: ParseLimits) -> Result<Self> {
        Ok(Self {
            inner: FeatureChart::with_limits(tokens, limits)?,
            used_vars: BTreeSet::new(),
            instantiated: BTreeSet::new(),
        })
    }

    /// Borrow the underlying [`FeatureChart`].
    pub fn chart(&self) -> &FeatureChart {
        &self.inner
    }

    /// Consume `self` and return the underlying [`FeatureChart`].
    pub fn into_inner(self) -> FeatureChart {
        self.inner
    }

    /// Instantiate any `@`-prefixed variables in a complete [`FeatureTreeEdge`]'s LHS, returning
    /// the instantiated edge and whether instantiation was applied.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn instantiate_edge(&mut self, edge: &FeatureTreeEdge) -> Result<FeatureTreeEdge> {
        if !edge.is_complete()
            || self.inner.contains(&FeatureEdge::Tree(edge.clone()))
            || self.instantiated.contains(edge)
        {
            return Ok(edge.clone());
        }

        let lhs_vars = find_variables(edge.lhs());
        self.used_vars.extend(lhs_vars.iter().cloned());

        let mut bindings = Bindings::new();
        let mut any_at = false;
        for var in lhs_vars {
            if var.name().starts_with('@') {
                let prefix = var.name().trim_start_matches('@');
                let hint = if prefix.is_empty() { "z" } else { prefix };
                let hint_var = Variable::new(hint)?;
                let fresh = unique_variable(Some(&hint_var), &self.used_vars)?;
                self.used_vars.insert(fresh.clone());
                bindings.insert(var, FeatValue::Variable(fresh))?;
                any_at = true;
            }
        }

        if !any_at {
            return Ok(edge.clone());
        }

        self.instantiated.insert(edge.clone());
        let new_lhs = substitute_bindings(edge.lhs(), &bindings)?;
        Ok(edge.with_lhs(new_lhs))
    }

    /// Insert `edge` after instantiating `@`-prefixed variables on completed edges.
    ///
    /// Returns `Ok(Some(stored_edge))` if the edge or a new child-pointer list was inserted.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn insert(
        &mut self,
        edge: FeatureEdge,
        cpls: Vec<Vec<FeatureEdge>>,
    ) -> Result<Option<FeatureEdge>> {
        let stored = match edge {
            FeatureEdge::Tree(ref te) if te.is_complete() => {
                if self.instantiated.contains(te) {
                    return Ok(None);
                }
                FeatureEdge::Tree(self.instantiate_edge(te)?)
            }
            other => other,
        };
        if self.inner.insert(stored.clone(), cpls)? {
            Ok(Some(stored))
        } else {
            Ok(None)
        }
    }

    /// Insert `new_edge` with backpointer after instantiating `@`-prefixed variables if complete.
    ///
    /// Returns `Ok(Some(stored_edge))` if inserted.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn insert_with_backpointer(
        &mut self,
        new_edge: FeatureTreeEdge,
        previous_edge: &FeatureTreeEdge,
        child_edge: &FeatureEdge,
    ) -> Result<Option<FeatureEdge>> {
        let stored_te = if new_edge.is_complete() {
            if self.instantiated.contains(&new_edge) {
                return Ok(None);
            }
            self.instantiate_edge(&new_edge)?
        } else {
            new_edge
        };
        if self
            .inner
            .insert_with_backpointer(stored_te.clone(), previous_edge, child_edge)?
        {
            Ok(Some(FeatureEdge::Tree(stored_te)))
        } else {
            Ok(None)
        }
    }

    /// Extract complete parse trees unifying with `start`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn parses(&self, start: &FeatStruct) -> Result<Vec<FeatureTree>> {
        self.inner.parses(start)
    }
}

enum ChartSink<'a> {
    Plain(&'a mut FeatureChart),
    Instantiate(&'a mut InstantiateVarsChart),
}

impl ChartSink<'_> {
    fn chart(&self) -> &FeatureChart {
        match self {
            Self::Plain(c) => c,
            Self::Instantiate(c) => c.chart(),
        }
    }

    fn insert(
        &mut self,
        edge: FeatureEdge,
        cpls: Vec<Vec<FeatureEdge>>,
    ) -> Result<Option<FeatureEdge>> {
        match self {
            Self::Plain(c) => {
                if c.insert(edge.clone(), cpls)? {
                    Ok(Some(edge))
                } else {
                    Ok(None)
                }
            }
            Self::Instantiate(c) => c.insert(edge, cpls),
        }
    }

    fn insert_with_backpointer(
        &mut self,
        new_edge: FeatureTreeEdge,
        previous_edge: &FeatureTreeEdge,
        child_edge: &FeatureEdge,
    ) -> Result<Option<FeatureEdge>> {
        match self {
            Self::Plain(c) => {
                if c.insert_with_backpointer(new_edge.clone(), previous_edge, child_edge)? {
                    Ok(Some(FeatureEdge::Tree(new_edge)))
                } else {
                    Ok(None)
                }
            }
            Self::Instantiate(c) => c.insert_with_backpointer(new_edge, previous_edge, child_edge),
        }
    }
}

// DD:DQ-16 — Mark extensible FeatureChartRuleKind enum #[non_exhaustive].
/// Individual inference rules composable into a [`FeatureChartStrategy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum FeatureChartRuleKind {
    /// Initialize one [`LeafEdge`] per input token.
    LeafInit,
    /// Initialize empty (epsilon) productions at every token boundary.
    EmptyPredict,
    /// Seed top-down edges from productions whose LHS unifies with `grammar.start()`.
    TopDownInit,
    /// Predict productions matching an incomplete edge's next nonterminal.
    TopDownPredict,
    /// Predict productions whose first RHS symbol matches a complete edge's LHS type/terminal.
    BottomUpPredict,
    /// Predict and immediately combine a complete edge with a matching production's first RHS.
    BottomUpPredictCombine,
    /// Left-corner filtered bottom-up predict-combine rule.
    FilteredBottomUpPredictCombine,
    /// Single-edge fundamental rule (both complete and incomplete sides).
    SingleEdgeFundamental,
    /// Left-corner filtered single-edge fundamental rule.
    FilteredSingleEdgeFundamental,
    /// Incremental Earley/chart fundamental rule (only checks empty complete edges on incomplete side).
    CompleteFundamental,
    /// Earley completer rule (applies `CompleteFundamental` to non-leaf edges).
    Completer,
    /// Earley scanner rule (applies `CompleteFundamental` to leaf edges).
    Scanner,
    /// Earley predictor rule (equivalent to `TopDownPredict`).
    Predictor,
}

/// Strategy preset governing which rules a [`FeatureChartParser`] or
/// [`FeatureIncrementalChartParser`] executes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeatureChartStrategy {
    rules: Vec<FeatureChartRuleKind>,
    incremental: bool,
    uses_left_corner: bool,
}

impl FeatureChartStrategy {
    /// Construct a custom non-incremental feature chart strategy.
    pub fn custom(rules: Vec<FeatureChartRuleKind>) -> Self {
        let uses_left_corner = rules.iter().any(|r| {
            matches!(
                r,
                FeatureChartRuleKind::FilteredBottomUpPredictCombine
                    | FeatureChartRuleKind::FilteredSingleEdgeFundamental
            )
        });
        Self {
            rules,
            incremental: false,
            uses_left_corner,
        }
    }

    /// Top-down feature chart strategy (`TD_FEATURE_STRATEGY`).
    pub fn top_down() -> Self {
        Self {
            rules: vec![
                FeatureChartRuleKind::LeafInit,
                FeatureChartRuleKind::TopDownInit,
                FeatureChartRuleKind::TopDownPredict,
                FeatureChartRuleKind::SingleEdgeFundamental,
            ],
            incremental: false,
            uses_left_corner: false,
        }
    }

    /// Bottom-up feature chart strategy (`BU_FEATURE_STRATEGY`).
    pub fn bottom_up() -> Self {
        Self {
            rules: vec![
                FeatureChartRuleKind::LeafInit,
                FeatureChartRuleKind::EmptyPredict,
                FeatureChartRuleKind::BottomUpPredict,
                FeatureChartRuleKind::SingleEdgeFundamental,
            ],
            incremental: false,
            uses_left_corner: false,
        }
    }

    /// Bottom-up left-corner feature chart strategy (`BU_LC_FEATURE_STRATEGY`, default).
    pub fn bottom_up_left_corner() -> Self {
        Self {
            rules: vec![
                FeatureChartRuleKind::LeafInit,
                FeatureChartRuleKind::EmptyPredict,
                FeatureChartRuleKind::BottomUpPredictCombine,
                FeatureChartRuleKind::SingleEdgeFundamental,
            ],
            incremental: false,
            uses_left_corner: false,
        }
    }

    /// Left-corner filtered feature chart strategy (requires non-empty feature grammar).
    pub fn left_corner() -> Self {
        Self {
            rules: vec![
                FeatureChartRuleKind::LeafInit,
                FeatureChartRuleKind::FilteredBottomUpPredictCombine,
                FeatureChartRuleKind::FilteredSingleEdgeFundamental,
            ],
            incremental: false,
            uses_left_corner: true,
        }
    }

    /// Earley incremental feature chart strategy (`EARLEY_FEATURE_STRATEGY`).
    pub fn earley() -> Self {
        Self {
            rules: vec![
                FeatureChartRuleKind::LeafInit,
                FeatureChartRuleKind::TopDownInit,
                FeatureChartRuleKind::Completer,
                FeatureChartRuleKind::Scanner,
                FeatureChartRuleKind::Predictor,
            ],
            incremental: true,
            uses_left_corner: false,
        }
    }

    /// Incremental top-down feature chart strategy (`TD_INCREMENTAL_FEATURE_STRATEGY`).
    pub fn incremental_top_down() -> Self {
        Self {
            rules: vec![
                FeatureChartRuleKind::LeafInit,
                FeatureChartRuleKind::TopDownInit,
                FeatureChartRuleKind::TopDownPredict,
                FeatureChartRuleKind::CompleteFundamental,
            ],
            incremental: true,
            uses_left_corner: false,
        }
    }

    /// Incremental bottom-up feature chart strategy (`BU_INCREMENTAL_FEATURE_STRATEGY`).
    pub fn incremental_bottom_up() -> Self {
        Self {
            rules: vec![
                FeatureChartRuleKind::LeafInit,
                FeatureChartRuleKind::EmptyPredict,
                FeatureChartRuleKind::BottomUpPredict,
                FeatureChartRuleKind::CompleteFundamental,
            ],
            incremental: true,
            uses_left_corner: false,
        }
    }

    /// Incremental bottom-up left-corner feature chart strategy (`BU_LC_INCREMENTAL_FEATURE_STRATEGY`).
    pub fn incremental_bottom_up_left_corner() -> Self {
        Self {
            rules: vec![
                FeatureChartRuleKind::LeafInit,
                FeatureChartRuleKind::EmptyPredict,
                FeatureChartRuleKind::BottomUpPredictCombine,
                FeatureChartRuleKind::CompleteFundamental,
            ],
            incremental: true,
            uses_left_corner: false,
        }
    }

    /// Borrow the ordered rule list in this strategy.
    pub fn rules(&self) -> &[FeatureChartRuleKind] {
        &self.rules
    }

    /// Return `true` if this strategy executes incrementally left-to-right by token end index.
    pub fn is_incremental(&self) -> bool {
        self.incremental
    }
}

/// Precomputed deterministic lookup indexes over a [`FeatureGrammar`].
#[derive(Debug, Clone)]
struct GrammarIndex {
    lhs_by_type: BTreeMap<Option<FeatValue>, Vec<usize>>,
    rhs0_by_key: BTreeMap<FeatureTypeKey, Vec<usize>>,
    empty_prods: Vec<usize>,
    prod_vars: Vec<BTreeSet<Variable>>,
}

impl GrammarIndex {
    fn build(grammar: &FeatureGrammar) -> Self {
        let mut lhs_by_type: BTreeMap<Option<FeatValue>, Vec<usize>> = BTreeMap::new();
        let mut rhs0_by_key: BTreeMap<FeatureTypeKey, Vec<usize>> = BTreeMap::new();
        let mut empty_prods = Vec::new();
        let mut prod_vars = Vec::with_capacity(grammar.productions().len());

        for (idx, prod) in grammar.productions().iter().enumerate() {
            lhs_by_type
                .entry(prod.lhs().type_value().cloned())
                .or_default()
                .push(idx);
            match prod.rhs().first() {
                None => empty_prods.push(idx),
                Some(first) => {
                    rhs0_by_key
                        .entry(feature_symbol_key(first))
                        .or_default()
                        .push(idx);
                }
            }
            prod_vars.push(collect_production_variables(prod));
        }

        Self {
            lhs_by_type,
            rhs0_by_key,
            empty_prods,
            prod_vars,
        }
    }
}

fn apply_fundamental(
    sink: &mut ChartSink<'_>,
    left_edge: &FeatureTreeEdge,
    right_edge: &FeatureEdge,
    lc_filter: Option<&FeatureLeftCornerTable>,
    unify_cfg: &UnifyConfig,
) -> Result<Vec<FeatureEdge>> {
    if left_edge.end() != right_edge.start()
        || left_edge.is_complete()
        || right_edge.is_incomplete()
    {
        return Ok(Vec::new());
    }
    let Some(nextsym) = left_edge.nextsym() else {
        return Ok(Vec::new());
    };

    let mut bindings = left_edge.bindings().clone();
    match (nextsym, right_edge) {
        (FeatureSymbol::Nonterminal(next_fs), FeatureEdge::Tree(right_te)) => {
            if next_fs.type_value() != right_te.lhs().type_value() {
                return Ok(Vec::new());
            }
            let used_vars = left_edge.variables();
            let renamed_found = rename_variables(right_te.lhs(), None, &used_vars)?;
            let unified =
                unify_with_config(next_fs, &renamed_found, Some(&mut bindings), unify_cfg)?;
            if unified.is_none() {
                return Ok(Vec::new());
            }
        }
        (FeatureSymbol::Terminal(expected), FeatureEdge::Leaf(leaf)) => {
            if expected != leaf.leaf() {
                return Ok(Vec::new());
            }
        }
        _ => return Ok(Vec::new()),
    }

    let new_edge = left_edge.move_dot_forward(right_edge.end(), bindings)?;
    if let Some(table) = lc_filter
        && new_edge.is_incomplete()
        && let Some(after_dot) = new_edge.nextsym()
    {
        let end = new_edge.end();
        let next_leaf = sink.chart().leaf(end);
        let Some(token) = next_leaf else {
            return Ok(Vec::new());
        };
        let leaf_key = FeatureTypeKey::Terminal(token.to_string());
        let allowed = match after_dot {
            FeatureSymbol::Terminal(t) => t == token,
            FeatureSymbol::Nonterminal(fs) => table.is_left_corner(fs, &leaf_key),
            _ => false,
        };
        if !allowed {
            return Ok(Vec::new());
        }
    }

    if let Some(stored) = sink.insert_with_backpointer(new_edge, left_edge, right_edge)? {
        Ok(vec![stored])
    } else {
        Ok(Vec::new())
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_edge_rule(
    rule: FeatureChartRuleKind,
    sink: &mut ChartSink<'_>,
    grammar: &FeatureGrammar,
    index: &GrammarIndex,
    edge: &FeatureEdge,
    lc_table: Option<&FeatureLeftCornerTable>,
    td_done: &mut BTreeSet<(FeatStruct, usize)>,
    unify_cfg_no_rename: &UnifyConfig,
    unify_cfg_rename: &UnifyConfig,
) -> Result<Vec<FeatureEdge>> {
    let mut emitted = Vec::new();
    match rule {
        FeatureChartRuleKind::LeafInit
        | FeatureChartRuleKind::EmptyPredict
        | FeatureChartRuleKind::TopDownInit => {}
        FeatureChartRuleKind::TopDownPredict | FeatureChartRuleKind::Predictor => {
            let FeatureEdge::Tree(te) = edge else {
                return Ok(emitted);
            };
            if te.is_complete() {
                return Ok(emitted);
            }
            let Some(FeatureSymbol::Nonterminal(next_bound)) = te.next_with_bindings()? else {
                return Ok(emitted);
            };
            let pos = te.end();
            if !td_done.insert((next_bound.clone(), pos)) {
                return Ok(emitted);
            }
            let next_type = next_bound.type_value().cloned();
            if let Some(prod_indices) = index.lhs_by_type.get(&next_type) {
                for &pidx in prod_indices {
                    let prod = &grammar.productions()[pidx];
                    if let Some(FeatureSymbol::Terminal(first_term)) = prod.rhs().first()
                        && sink.chart().leaf(pos) != Some(first_term.as_str())
                    {
                        continue;
                    }
                    if unify_with_config(prod.lhs(), &next_bound, None, unify_cfg_rename)?.is_some()
                    {
                        let new_edge = FeatureTreeEdge::from_production(prod, pos);
                        if let Some(stored) =
                            sink.insert(FeatureEdge::Tree(new_edge), vec![Vec::new()])?
                        {
                            emitted.push(stored);
                        }
                    }
                }
            }
        }
        FeatureChartRuleKind::BottomUpPredict => {
            if edge.is_incomplete() {
                return Ok(emitted);
            }
            let key = feature_edge_lhs_key(edge);
            if let Some(prod_indices) = index.rhs0_by_key.get(&key) {
                for &pidx in prod_indices {
                    let prod = &grammar.productions()[pidx];
                    let new_edge = FeatureTreeEdge::from_production(prod, edge.start());
                    if let Some(stored) =
                        sink.insert(FeatureEdge::Tree(new_edge), vec![Vec::new()])?
                    {
                        emitted.push(stored);
                    }
                }
            }
        }
        FeatureChartRuleKind::BottomUpPredictCombine
        | FeatureChartRuleKind::FilteredBottomUpPredictCombine => {
            if edge.is_incomplete() {
                return Ok(emitted);
            }
            let key = feature_edge_lhs_key(edge);
            let lc_filter = if rule == FeatureChartRuleKind::FilteredBottomUpPredictCombine {
                lc_table
            } else {
                None
            };
            if let Some(prod_indices) = index.rhs0_by_key.get(&key) {
                for &pidx in prod_indices {
                    let prod = &grammar.productions()[pidx];
                    let mut bindings = Bindings::new();
                    if let FeatureEdge::Tree(te) = edge {
                        let Some(FeatureSymbol::Nonterminal(first_nt)) = prod.rhs().first() else {
                            continue;
                        };
                        let renamed_found =
                            rename_variables(te.lhs(), None, &index.prod_vars[pidx])?;
                        if unify_with_config(
                            first_nt,
                            &renamed_found,
                            Some(&mut bindings),
                            unify_cfg_no_rename,
                        )?
                        .is_none()
                        {
                            continue;
                        }
                    }

                    let new_edge = FeatureTreeEdge::from_production(prod, edge.start())
                        .move_dot_forward(edge.end(), bindings)?;

                    if let Some(table) = lc_filter
                        && new_edge.is_incomplete()
                        && let Some(after_dot) = new_edge.nextsym()
                    {
                        let Some(token) = sink.chart().leaf(new_edge.end()) else {
                            continue;
                        };
                        let leaf_key = FeatureTypeKey::Terminal(token.to_string());
                        let allowed = match after_dot {
                            FeatureSymbol::Terminal(t) => t == token,
                            FeatureSymbol::Nonterminal(fs) => table.is_left_corner(fs, &leaf_key),
                            _ => false,
                        };
                        if !allowed {
                            continue;
                        }
                    }

                    if let Some(stored) =
                        sink.insert(FeatureEdge::Tree(new_edge), vec![vec![edge.clone()]])?
                    {
                        emitted.push(stored);
                    }
                }
            }
        }
        FeatureChartRuleKind::SingleEdgeFundamental
        | FeatureChartRuleKind::FilteredSingleEdgeFundamental => {
            let lc_filter = if rule == FeatureChartRuleKind::FilteredSingleEdgeFundamental {
                lc_table
            } else {
                None
            };
            if edge.is_complete() {
                let lhs_key = feature_edge_lhs_key(edge);
                let left_candidates = sink.chart().incomplete_for(edge.start(), &lhs_key);
                for left_edge in &left_candidates {
                    emitted.extend(apply_fundamental(
                        sink,
                        left_edge,
                        edge,
                        lc_filter,
                        unify_cfg_no_rename,
                    )?);
                }
            } else if let FeatureEdge::Tree(left_te) = edge
                && let Some(next) = left_te.nextsym()
            {
                let next_key = feature_symbol_key(next);
                let right_candidates = sink.chart().complete_for(left_te.end(), &next_key);
                for right_edge in &right_candidates {
                    emitted.extend(apply_fundamental(
                        sink,
                        left_te,
                        right_edge,
                        lc_filter,
                        unify_cfg_no_rename,
                    )?);
                }
            }
        }
        FeatureChartRuleKind::CompleteFundamental
        | FeatureChartRuleKind::Completer
        | FeatureChartRuleKind::Scanner => {
            if rule == FeatureChartRuleKind::Completer && matches!(edge, FeatureEdge::Leaf(_)) {
                return Ok(emitted);
            }
            if rule == FeatureChartRuleKind::Scanner && !matches!(edge, FeatureEdge::Leaf(_)) {
                return Ok(emitted);
            }
            if edge.is_complete() {
                let lhs_key = feature_edge_lhs_key(edge);
                let left_candidates = sink.chart().incomplete_for(edge.start(), &lhs_key);
                for left_edge in &left_candidates {
                    emitted.extend(apply_fundamental(
                        sink,
                        left_edge,
                        edge,
                        None,
                        unify_cfg_no_rename,
                    )?);
                }
            } else if let FeatureEdge::Tree(left_te) = edge
                && let Some(next) = left_te.nextsym()
            {
                let next_key = feature_symbol_key(next);
                let right_candidates = sink.chart().complete_empty_for(left_te.end(), &next_key);
                for right_edge in &right_candidates {
                    emitted.extend(apply_fundamental(
                        sink,
                        left_te,
                        right_edge,
                        None,
                        unify_cfg_no_rename,
                    )?);
                }
            }
        }
    }
    Ok(emitted)
}

fn run_feature_parse(
    grammar: &FeatureGrammar,
    index: &GrammarIndex,
    strategy: &FeatureChartStrategy,
    lc_table: Option<&FeatureLeftCornerTable>,
    limits: &ParseLimits,
    sink: &mut ChartSink<'_>,
) -> Result<()> {
    let unify_cfg_no_rename = UnifyConfig::default()
        .with_max_steps(limits.max_unify_steps)
        .with_rename_vars(false);
    let unify_cfg_rename = UnifyConfig::default()
        .with_max_steps(limits.max_unify_steps)
        .with_rename_vars(true);

    // Phase 1: zero-edge axioms.
    let mut initial_edges = Vec::new();
    for &rule in &strategy.rules {
        match rule {
            FeatureChartRuleKind::LeafInit => {
                let tokens: Vec<String> = sink.chart().leaves().to_vec();
                for (idx, tok) in tokens.into_iter().enumerate() {
                    let edge = FeatureEdge::Leaf(LeafEdge::new(tok, idx));
                    if let Some(stored) = sink.insert(edge, Vec::new())? {
                        initial_edges.push(stored);
                    }
                }
            }
            FeatureChartRuleKind::EmptyPredict => {
                let n = sink.chart().num_leaves();
                for &pidx in &index.empty_prods {
                    let prod = &grammar.productions()[pidx];
                    for pos in 0..=n {
                        let edge = FeatureEdge::Tree(FeatureTreeEdge::from_production(prod, pos));
                        if let Some(stored) = sink.insert(edge, vec![Vec::new()])? {
                            initial_edges.push(stored);
                        }
                    }
                }
            }
            FeatureChartRuleKind::TopDownInit => {
                let start_type = grammar.start().type_value().cloned();
                if let Some(prod_indices) = index.lhs_by_type.get(&start_type) {
                    for &pidx in prod_indices {
                        let prod = &grammar.productions()[pidx];
                        if unify_with_config(prod.lhs(), grammar.start(), None, &unify_cfg_rename)?
                            .is_some()
                        {
                            let edge = FeatureEdge::Tree(FeatureTreeEdge::from_production(prod, 0));
                            if let Some(stored) = sink.insert(edge, vec![Vec::new()])? {
                                initial_edges.push(stored);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let edge_rules: Vec<FeatureChartRuleKind> = strategy
        .rules
        .iter()
        .copied()
        .filter(|r| {
            !matches!(
                r,
                FeatureChartRuleKind::LeafInit
                    | FeatureChartRuleKind::EmptyPredict
                    | FeatureChartRuleKind::TopDownInit
            )
        })
        .collect();

    let mut td_done = BTreeSet::new();

    if strategy.incremental {
        let n = sink.chart().num_leaves();
        for end in 0..=n {
            let mut agenda = sink.chart().edges_ending_at(end);
            while let Some(edge) = agenda.pop() {
                for &rule in &edge_rules {
                    let new_edges = apply_edge_rule(
                        rule,
                        sink,
                        grammar,
                        index,
                        &edge,
                        lc_table,
                        &mut td_done,
                        &unify_cfg_no_rename,
                        &unify_cfg_rename,
                    )?;
                    for ne in new_edges {
                        if ne.end() == end {
                            agenda.push(ne);
                        }
                    }
                }
            }
        }
    } else {
        let mut queue: VecDeque<FeatureEdge> = VecDeque::from(initial_edges);
        while let Some(edge) = queue.pop_front() {
            for &rule in &edge_rules {
                let new_edges = apply_edge_rule(
                    rule,
                    sink,
                    grammar,
                    index,
                    &edge,
                    lc_table,
                    &mut td_done,
                    &unify_cfg_no_rename,
                    &unify_cfg_rename,
                )?;
                for ne in new_edges {
                    queue.push_back(ne);
                }
            }
        }
    }

    Ok(())
}

// DD:DQ-131 — Implement FeatureChartParser over FeatureGrammar with configurable strategy and limits.
/// General deterministic chart parser for [`FeatureGrammar`] (defaults to bottom-up left-corner).
#[derive(Debug, Clone)]
pub struct FeatureChartParser {
    grammar: FeatureGrammar,
    index: GrammarIndex,
    strategy: FeatureChartStrategy,
    lc_table: Option<FeatureLeftCornerTable>,
    limits: ParseLimits,
}

impl FeatureChartParser {
    /// Construct a [`FeatureChartParser`] using [`FeatureChartStrategy::bottom_up_left_corner`]
    /// and [`ParseLimits::default`].
    pub fn new(grammar: FeatureGrammar) -> Self {
        let index = GrammarIndex::build(&grammar);
        Self {
            grammar,
            index,
            strategy: FeatureChartStrategy::bottom_up_left_corner(),
            lc_table: None,
            limits: ParseLimits::default(),
        }
    }

    /// Construct a [`FeatureChartParser`] with an explicit [`FeatureChartStrategy`] and
    /// [`ParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn with_strategy(
        grammar: FeatureGrammar,
        strategy: FeatureChartStrategy,
        limits: ParseLimits,
    ) -> Result<Self> {
        limits.validate()?;
        let lc_table = if strategy.uses_left_corner {
            Some(FeatureLeftCornerTable::from_grammar(&grammar)?)
        } else {
            None
        };
        let index = GrammarIndex::build(&grammar);
        Ok(Self {
            grammar,
            index,
            strategy,
            lc_table,
            limits,
        })
    }

    /// Construct a [`FeatureChartParser`] using the default strategy and explicit `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn with_limits(grammar: FeatureGrammar, limits: ParseLimits) -> Result<Self> {
        Self::with_strategy(
            grammar,
            FeatureChartStrategy::bottom_up_left_corner(),
            limits,
        )
    }

    /// Borrow the active [`FeatureChartStrategy`].
    pub fn strategy(&self) -> &FeatureChartStrategy {
        &self.strategy
    }

    /// Borrow the active [`ParseLimits`].
    pub fn limits(&self) -> &ParseLimits {
        &self.limits
    }

    /// Run chart recognition and return the populated [`FeatureChart`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn chart_parse(&self, tokens: &[&str]) -> Result<FeatureChart> {
        self.limits.check_token_count(tokens.len())?;
        self.grammar.check_coverage(tokens)?;
        let owned: Vec<String> = tokens.iter().map(|&t| t.to_string()).collect();
        let mut chart = FeatureChart::with_limits(owned, self.limits)?;
        let mut sink = ChartSink::Plain(&mut chart);
        run_feature_parse(
            &self.grammar,
            &self.index,
            &self.strategy,
            self.lc_table.as_ref(),
            &self.limits,
            &mut sink,
        )?;
        Ok(chart)
    }

    /// Run chart recognition using [`InstantiateVarsChart`] to instantiate `@`-prefixed variables.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn chart_parse_instantiate_vars(&self, tokens: &[&str]) -> Result<InstantiateVarsChart> {
        self.limits.check_token_count(tokens.len())?;
        self.grammar.check_coverage(tokens)?;
        let owned: Vec<String> = tokens.iter().map(|&t| t.to_string()).collect();
        let mut chart = InstantiateVarsChart::with_limits(owned, self.limits)?;
        let mut sink = ChartSink::Instantiate(&mut chart);
        run_feature_parse(
            &self.grammar,
            &self.index,
            &self.strategy,
            self.lc_table.as_ref(),
            &self.limits,
            &mut sink,
        )?;
        Ok(chart)
    }

    /// Parse `tokens` using [`InstantiateVarsChart`] and return all resulting [`FeatureTree`]s.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn parse_with_instantiate_vars(&self, tokens: &[&str]) -> Result<Vec<FeatureTree>> {
        let chart = self.chart_parse_instantiate_vars(tokens)?;
        chart.parses(self.grammar.start())
    }
}

impl FeatureParserI for FeatureChartParser {
    fn grammar(&self) -> &FeatureGrammar {
        &self.grammar
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<FeatureTree>> {
        let chart = self.chart_parse(tokens)?;
        chart.parses(self.grammar.start())
    }
}

macro_rules! define_feature_parser_wrapper {
    ($doc:literal, $name:ident, $strategy_fn:ident, fallible_new) => {
        #[doc = $doc]
        #[derive(Debug, Clone)]
        pub struct $name {
            inner: FeatureChartParser,
        }

        impl $name {
            /// Construct with [`ParseLimits::default`].
            ///
            /// # Errors
            ///
            /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
            /// out-of-range arguments or domain or algorithmic constraints occur.
            pub fn new(grammar: FeatureGrammar) -> Result<Self> {
                Self::with_limits(grammar, ParseLimits::default())
            }

            /// Construct with explicit [`ParseLimits`].
            ///
            /// # Errors
            ///
            /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
            /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
            /// underlying [`NltkError`] failures.
            pub fn with_limits(grammar: FeatureGrammar, limits: ParseLimits) -> Result<Self> {
                Ok(Self {
                    inner: FeatureChartParser::with_strategy(
                        grammar,
                        FeatureChartStrategy::$strategy_fn(),
                        limits,
                    )?,
                })
            }

            /// Run chart recognition and return the populated [`FeatureChart`].
            ///
            /// # Errors
            ///
            /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
            /// out-of-range arguments or domain or algorithmic constraints occur.
            pub fn chart_parse(&self, tokens: &[&str]) -> Result<FeatureChart> {
                self.inner.chart_parse(tokens)
            }

            /// Parse `tokens` with [`InstantiateVarsChart`].
            ///
            /// # Errors
            ///
            /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
            /// out-of-range arguments or domain or algorithmic constraints occur.
            pub fn parse_with_instantiate_vars(&self, tokens: &[&str]) -> Result<Vec<FeatureTree>> {
                self.inner.parse_with_instantiate_vars(tokens)
            }

            /// Borrow the active [`ParseLimits`].
            pub fn limits(&self) -> &ParseLimits {
                self.inner.limits()
            }
        }

        impl FeatureParserI for $name {
            fn grammar(&self) -> &FeatureGrammar {
                self.inner.grammar()
            }

            fn parse(&self, tokens: &[&str]) -> Result<Vec<FeatureTree>> {
                self.inner.parse(tokens)
            }
        }
    };
    ($doc:literal, $name:ident, $strategy_fn:ident) => {
        #[doc = $doc]
        #[derive(Debug, Clone)]
        pub struct $name {
            inner: FeatureChartParser,
        }

        impl $name {
            /// Construct with [`ParseLimits::default`].
            pub fn new(grammar: FeatureGrammar) -> Self {
                let index = GrammarIndex::build(&grammar);
                Self {
                    inner: FeatureChartParser {
                        grammar,
                        index,
                        strategy: FeatureChartStrategy::$strategy_fn(),
                        lc_table: None,
                        limits: ParseLimits::default(),
                    },
                }
            }

            /// Construct with explicit [`ParseLimits`].
            ///
            /// # Errors
            ///
            /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
            /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
            /// underlying [`NltkError`] failures.
            pub fn with_limits(grammar: FeatureGrammar, limits: ParseLimits) -> Result<Self> {
                Ok(Self {
                    inner: FeatureChartParser::with_strategy(
                        grammar,
                        FeatureChartStrategy::$strategy_fn(),
                        limits,
                    )?,
                })
            }

            /// Run chart recognition and return the populated [`FeatureChart`].
            ///
            /// # Errors
            ///
            /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
            /// out-of-range arguments or domain or algorithmic constraints occur.
            pub fn chart_parse(&self, tokens: &[&str]) -> Result<FeatureChart> {
                self.inner.chart_parse(tokens)
            }

            /// Parse `tokens` with [`InstantiateVarsChart`].
            ///
            /// # Errors
            ///
            /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
            /// out-of-range arguments or domain or algorithmic constraints occur.
            pub fn parse_with_instantiate_vars(&self, tokens: &[&str]) -> Result<Vec<FeatureTree>> {
                self.inner.parse_with_instantiate_vars(tokens)
            }

            /// Borrow the active [`ParseLimits`].
            pub fn limits(&self) -> &ParseLimits {
                self.inner.limits()
            }
        }

        impl FeatureParserI for $name {
            fn grammar(&self) -> &FeatureGrammar {
                self.inner.grammar()
            }

            fn parse(&self, tokens: &[&str]) -> Result<Vec<FeatureTree>> {
                self.inner.parse(tokens)
            }
        }
    };
}

define_feature_parser_wrapper!(
    "Top-down feature chart parser (`TD_FEATURE_STRATEGY`).",
    FeatureTopDownChartParser,
    top_down
);
define_feature_parser_wrapper!(
    "Bottom-up feature chart parser (`BU_FEATURE_STRATEGY`).",
    FeatureBottomUpChartParser,
    bottom_up
);
define_feature_parser_wrapper!(
    "Bottom-up left-corner feature chart parser (`BU_LC_FEATURE_STRATEGY`).",
    FeatureBottomUpLeftCornerChartParser,
    bottom_up_left_corner
);
define_feature_parser_wrapper!(
    "Left-corner filtered feature chart parser (requires non-empty feature grammar).",
    FeatureLeftCornerChartParser,
    left_corner,
    fallible_new
);
define_feature_parser_wrapper!(
    "Incremental Earley feature chart parser (`EARLEY_FEATURE_STRATEGY`).",
    FeatureEarleyChartParser,
    earley
);
define_feature_parser_wrapper!(
    "Incremental feature chart parser (defaults to `BU_LC_INCREMENTAL_FEATURE_STRATEGY`).",
    FeatureIncrementalChartParser,
    incremental_bottom_up_left_corner
);
define_feature_parser_wrapper!(
    "Incremental top-down feature chart parser (`TD_INCREMENTAL_FEATURE_STRATEGY`).",
    FeatureIncrementalTopDownChartParser,
    incremental_top_down
);
define_feature_parser_wrapper!(
    "Incremental bottom-up feature chart parser (`BU_INCREMENTAL_FEATURE_STRATEGY`).",
    FeatureIncrementalBottomUpChartParser,
    incremental_bottom_up
);
define_feature_parser_wrapper!(
    "Incremental bottom-up left-corner feature chart parser (`BU_LC_INCREMENTAL_FEATURE_STRATEGY`).",
    FeatureIncrementalBottomUpLeftCornerChartParser,
    incremental_bottom_up_left_corner
);

#[cfg(test)]
mod tests {
    use nltk_resf_core::featstruct::FeatKey;

    use super::*;

    fn demo_feature_grammar() -> FeatureGrammar {
        FeatureGrammar::from_string(
            r#"
            S  -> NP VP
            PP -> Prep NP
            NP -> NP PP
            VP -> VP PP
            VP -> Verb NP
            VP -> Verb
            NP -> Det[pl=?x] Noun[pl=?x]
            NP -> "John"
            NP -> "I"
            Det -> "the"
            Det -> "my"
            Det[-pl] -> "a"
            Noun[-pl] -> "dog"
            Noun[-pl] -> "cookie"
            Verb -> "ate"
            Verb -> "saw"
            Prep -> "with"
            Prep -> "under"
            "#,
        )
        .unwrap()
    }

    #[test]
    fn all_feature_parsers_agree_on_demo_and_variable_renaming() {
        let g = demo_feature_grammar();
        let sent = [
            "I", "saw", "John", "with", "a", "dog", "with", "my", "cookie",
        ];
        let base: BTreeSet<String> = FeatureChartParser::new(g.clone())
            .parse(&sent)
            .unwrap()
            .into_iter()
            .map(|t| feature_tree_to_string_tree(&t).to_string())
            .collect();
        assert_eq!(base.len(), 5);

        let parsers: Vec<Box<dyn FeatureParserI>> = vec![
            Box::new(FeatureTopDownChartParser::new(g.clone())),
            Box::new(FeatureBottomUpChartParser::new(g.clone())),
            Box::new(FeatureBottomUpLeftCornerChartParser::new(g.clone())),
            Box::new(FeatureLeftCornerChartParser::new(g.clone()).unwrap()),
            Box::new(FeatureEarleyChartParser::new(g.clone())),
            Box::new(FeatureIncrementalChartParser::new(g.clone())),
            Box::new(FeatureIncrementalTopDownChartParser::new(g.clone())),
            Box::new(FeatureIncrementalBottomUpChartParser::new(g.clone())),
            Box::new(FeatureIncrementalBottomUpLeftCornerChartParser::new(g)),
        ];
        for p in parsers {
            let trees: BTreeSet<String> = p
                .parse(&sent)
                .unwrap()
                .into_iter()
                .map(|t| feature_tree_to_string_tree(&t).to_string())
                .collect();
            assert_eq!(trees, base);
        }

        // Variable collision regression from upstream parse.doctest.
        let whatwasthat = FeatureGrammar::from_string(
            r#"
            S[] -> NP[num=?N] VP[num=?N, slash=?X]
            NP[num=?X] -> "what"
            NP[num=?X] -> "that"
            VP[num=?P, slash=none] -> V[num=?P] NP[]
            V[num=sg] -> "was"
            "#,
        )
        .unwrap();
        assert_eq!(
            FeatureEarleyChartParser::new(whatwasthat)
                .parse(&["what", "was", "that"])
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn feature_chart_preserves_sem_and_instantiates_at_vars() {
        let sem_g = FeatureGrammar::from_string(
            r#"
            % start S
            S[SEM=<?vp(?subj)>] -> NP[SEM=?subj] VP[SEM=?vp]
            VP[SEM=?v] -> V[SEM=?v]
            NP[SEM=<cyril>] -> 'Cyril'
            V[SEM=<\x.bark(x)>] -> 'barks'
            "#,
        )
        .unwrap();
        let trees = FeatureEarleyChartParser::new(sem_g)
            .parse(&["Cyril", "barks"])
            .unwrap();
        assert_eq!(trees.len(), 1);
        let sem = trees[0].label().get(&FeatKey::name("SEM")).unwrap();
        assert_eq!(
            format!("{sem:?}"),
            format!(
                "{:?}",
                FeatValue::Expression(
                    nltk_resf_core::logic::Expression::from_string("bark(cyril)").unwrap()
                )
            )
        );

        let at_g = FeatureGrammar::from_string(
            r#"
            % start S
            S[X=?a, Y=?b] -> A[SEM=?a] A[SEM=?b]
            A[SEM=<@x>] -> 'a'
            "#,
        )
        .unwrap();
        let parser = FeatureChartParser::new(at_g);
        let inst_trees = parser.parse_with_instantiate_vars(&["a", "a"]).unwrap();
        assert_eq!(inst_trees.len(), 1);
        let x_val = inst_trees[0].label().get(&FeatKey::name("X")).unwrap();
        let y_val = inst_trees[0].label().get(&FeatKey::name("Y")).unwrap();
        assert_ne!(x_val, y_val);
    }

    #[test]
    fn left_corner_rejects_empty_and_accumulating_dos_is_bounded() {
        let eps_g = FeatureGrammar::from_string(
            r#"
            % start S
            S -> NP VP
            NP -> 'a'
            VP ->
            "#,
        )
        .unwrap();
        assert!(matches!(
            FeatureLeftCornerChartParser::new(eps_g.clone()),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert_eq!(
            FeatureEarleyChartParser::new(eps_g)
                .parse(&["a"])
                .unwrap()
                .len(),
            1
        );

        // Accumulating feature grammar DoS regression from test_parser_dos.py.
        let acc_g = FeatureGrammar::from_string(
            "% start S\nS[f=?x] -> N[f=?x]\nN[f=[g=?x]] -> N[f=?x] 'a'\nN[f=z] -> 'a'\n",
        )
        .unwrap();
        let tight = ParseLimits::default().with_max_edges(200);
        let bu = FeatureChartParser::with_limits(acc_g.clone(), tight).unwrap();
        let tokens: Vec<&str> = vec!["a"; 40];
        assert!(matches!(
            bu.parse(&tokens),
            Err(NltkError::Domain {
                module: "parse",
                ..
            })
        ));

        // Top-down / Earley remain O(n) edges on the same grammar.
        let earley = FeatureEarleyChartParser::new(acc_g);
        assert!(earley.chart_parse(&tokens).unwrap().num_edges() < 2000);
    }
}
