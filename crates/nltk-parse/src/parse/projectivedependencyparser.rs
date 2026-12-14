//! Rule-based and probabilistic projective dependency parsers
//! ([`ProjectiveDependencyParser`] and [`ProbabilisticProjectiveDependencyParser`]).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use nltk_resf_core::dependency::{DependencyGraph, DependencyNode};
use nltk_resf_core::grammar::{
    DependencyGrammar, DependencyProduction, ProbabilisticDependencyGrammar,
};
use nltk_resf_core::probability::FreqDist;
use nltk_resf_core::tree::Tree;
use nltk_resf_infra::{NltkError, Result};

use crate::limits::ParseLimits;

/// Default maximum input token count for projective dependency parsers (`500`, CWE-407).
///
/// Projective span-concatenation allocates an `(n + 1) x (n + 1)` chart and executes an
/// `O(n^3)` loop regardless of grammar sparsity.
pub const DEFAULT_PROJECTIVE_MAX_TOKENS: usize = 500;

/// Smoothing probability applied in Eisner Model C when an unseen modifier context occurs.
const UNSEEN_CONTEXT_SMOOTHING: f64 = 1e-8;

fn parse_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("parse", msg)
}

/// Contiguous token span with internal projective head-to-modifier arcs.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct DependencySpan {
    start_index: usize,
    end_index: usize,
    head_index: usize,
    arcs: Vec<isize>,
    tags: Vec<String>,
}

impl DependencySpan {
    fn new(
        start_index: usize,
        end_index: usize,
        head_index: usize,
        arcs: Vec<isize>,
        tags: Vec<String>,
    ) -> Self {
        Self {
            start_index,
            end_index,
            head_index,
            arcs,
            tags,
        }
    }
}

impl fmt::Display for DependencySpan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Span {}-{}; Head Index: {}",
            self.start_index, self.end_index, self.head_index
        )
    }
}

fn build_graph_from_span(tokens: &[&str], span: &DependencySpan) -> Result<DependencyGraph> {
    let mut dg = DependencyGraph::new();
    let mut root_addr = None;
    for (idx, &tok) in tokens.iter().enumerate() {
        let addr = idx + 1;
        let head_addr = if span.arcs[idx] < 0 {
            0usize
        } else {
            (span.arcs[idx] as usize) + 1
        };
        let mut node = DependencyNode::new(addr);
        node.word = Some(tok.to_string());
        node.lemma = Some(tok.to_string());
        let tag = span
            .tags
            .get(idx)
            .cloned()
            .unwrap_or_else(|| "null".to_string());
        node.ctag = Some(tag.clone());
        node.tag = Some(tag);
        node.head = Some(head_addr);
        node.rel = Some("ROOT".to_string());
        dg.add_node(node);
        if head_addr == 0 {
            root_addr = Some(addr);
        }
    }
    for idx in 0..tokens.len() {
        let addr = idx + 1;
        let head_addr = if span.arcs[idx] < 0 {
            0usize
        } else {
            (span.arcs[idx] as usize) + 1
        };
        dg.add_arc(head_addr, addr)?;
    }
    dg.set_root(root_addr);
    Ok(dg)
}

fn concatenate_spans(
    span1: &DependencySpan,
    span2: &DependencySpan,
    tokens: &[&str],
    contains_arc: impl Fn(&str, &str) -> bool,
) -> Vec<DependencySpan> {
    let (left, right) = if span1.start_index > span2.start_index {
        (span2, span1)
    } else {
        (span1, span2)
    };
    if left.start_index == right.start_index {
        return Vec::new();
    }

    let mut out = Vec::new();
    let base_tags: Vec<String> = left.tags.iter().chain(right.tags.iter()).cloned().collect();

    // Rightward cover: left.head -> right.head
    if contains_arc(tokens[left.head_index], tokens[right.head_index]) {
        let mut arcs: Vec<isize> = left.arcs.iter().chain(right.arcs.iter()).copied().collect();
        arcs[right.head_index - left.start_index] = left.head_index as isize;
        out.push(DependencySpan::new(
            left.start_index,
            right.end_index,
            left.head_index,
            arcs,
            base_tags.clone(),
        ));
    }

    // Leftward cover: right.head -> left.head
    if contains_arc(tokens[right.head_index], tokens[left.head_index]) {
        let mut arcs: Vec<isize> = left.arcs.iter().chain(right.arcs.iter()).copied().collect();
        arcs[left.head_index - left.start_index] = right.head_index as isize;
        out.push(DependencySpan::new(
            left.start_index,
            right.end_index,
            right.head_index,
            arcs,
            base_tags,
        ));
    }

    out
}

// DD:DQ-132 — Rule-based projective dependency parser enforcing ParseLimits and determinism.
/// Projective, rule-based dependency parser using Eisner-style bottom-up span concatenation.
#[derive(Debug, Clone)]
pub struct ProjectiveDependencyParser {
    grammar: DependencyGrammar,
    limits: ParseLimits,
}

impl ProjectiveDependencyParser {
    /// Construct a [`ProjectiveDependencyParser`] with default `max_tokens = 500` (CWE-407).
    pub fn new(grammar: DependencyGrammar) -> Self {
        Self {
            grammar,
            limits: ParseLimits::default().with_max_tokens(DEFAULT_PROJECTIVE_MAX_TOKENS),
        }
    }

    /// Construct a [`ProjectiveDependencyParser`] under explicit [`ParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn with_limits(grammar: DependencyGrammar, limits: ParseLimits) -> Result<Self> {
        limits.validate()?;
        Ok(Self { grammar, limits })
    }

    /// Borrow the underlying [`DependencyGrammar`].
    pub fn grammar(&self) -> &DependencyGrammar {
        &self.grammar
    }

    /// Borrow the active [`ParseLimits`].
    pub fn limits(&self) -> &ParseLimits {
        &self.limits
    }

    /// Parse `tokens` into all valid projective [`DependencyGraph`]s in deterministic order.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn parse_graphs(&self, tokens: &[&str]) -> Result<Vec<DependencyGraph>> {
        self.limits.check_token_count(tokens.len())?;
        let n = tokens.len();
        if n == 0 {
            return Ok(Vec::new());
        }

        let mut chart: Vec<Vec<BTreeSet<DependencySpan>>> =
            vec![vec![BTreeSet::new(); n + 1]; n + 1];
        let mut total_spans = 0usize;
        let mut steps = 0usize;

        for i in 1..=n {
            let span = DependencySpan::new(i - 1, i, i - 1, vec![-1], vec!["null".to_string()]);
            if chart[i][i - 1].insert(span) {
                total_spans += 1;
                if total_spans > self.limits.max_edges {
                    return Err(parse_err(format!(
                        "ProjectiveDependencyParser exceeded max_edges ({})",
                        self.limits.max_edges
                    )));
                }
            }
        }

        for i in 1..=n {
            if i < 2 {
                continue;
            }
            for j in (0..=i - 2).rev() {
                for k in ((j + 1)..=(i - 1)).rev() {
                    let left_spans: Vec<DependencySpan> = chart[k][j].iter().cloned().collect();
                    let right_spans: Vec<DependencySpan> = chart[i][k].iter().cloned().collect();
                    for span1 in &left_spans {
                        for span2 in &right_spans {
                            steps += 1;
                            if steps > self.limits.max_steps {
                                return Err(parse_err(format!(
                                    "ProjectiveDependencyParser exceeded max_steps ({})",
                                    self.limits.max_steps
                                )));
                            }
                            let combined = concatenate_spans(span1, span2, tokens, |h, d| {
                                self.grammar.contains(h, d)
                            });
                            for newspan in combined {
                                if chart[i][j].insert(newspan) {
                                    total_spans += 1;
                                    if total_spans > self.limits.max_edges {
                                        return Err(parse_err(format!(
                                            "ProjectiveDependencyParser exceeded max_edges ({})",
                                            self.limits.max_edges
                                        )));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut graphs = Vec::new();
        for span in &chart[n][0] {
            if graphs.len() >= self.limits.max_parses {
                return Err(parse_err(format!(
                    "ProjectiveDependencyParser exceeded max_parses ({})",
                    self.limits.max_parses
                )));
            }
            graphs.push(build_graph_from_span(tokens, span)?);
        }
        Ok(graphs)
    }

    /// Parse `tokens` into all valid projective dependency [`Tree`]s in deterministic order.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn parse(&self, tokens: &[&str]) -> Result<Vec<Tree<String, String>>> {
        let graphs = self.parse_graphs(tokens)?;
        let mut trees = Vec::with_capacity(graphs.len());
        for dg in &graphs {
            trees.push(dg.to_tree()?);
        }
        trees.sort();
        Ok(trees)
    }
}

fn sorted_children(dg: &DependencyGraph, node_index: usize) -> Vec<usize> {
    let Some(node) = dg.get_by_address(node_index) else {
        return Vec::new();
    };
    let mut children: Vec<usize> = node.deps.values().flat_map(|v| v.iter().copied()).collect();
    children.sort_unstable();
    children.dedup();
    children
}

// DD:DQ-132 — Probabilistic projective dependency parser (Eisner Model C) without modifying nltk-core.
/// Probabilistic, projective dependency parser implementing Eisner's (1996) Model C over
/// [`ProbabilisticDependencyGrammar`] and [`FreqDist`].
#[derive(Debug, Clone)]
pub struct ProbabilisticProjectiveDependencyParser {
    grammar: Option<ProbabilisticDependencyGrammar>,
    events: BTreeMap<String, usize>,
    tags: BTreeMap<String, BTreeSet<String>>,
    limits: ParseLimits,
}

impl Default for ProbabilisticProjectiveDependencyParser {
    fn default() -> Self {
        Self::new()
    }
}

impl ProbabilisticProjectiveDependencyParser {
    /// Construct an untrained [`ProbabilisticProjectiveDependencyParser`] with default
    /// `max_tokens = 500` (CWE-407).
    pub fn new() -> Self {
        Self {
            grammar: None,
            events: BTreeMap::new(),
            tags: BTreeMap::new(),
            limits: ParseLimits::default().with_max_tokens(DEFAULT_PROJECTIVE_MAX_TOKENS),
        }
    }

    /// Construct an untrained parser under explicit [`ParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn with_limits(limits: ParseLimits) -> Result<Self> {
        limits.validate()?;
        Ok(Self {
            grammar: None,
            events: BTreeMap::new(),
            tags: BTreeMap::new(),
            limits,
        })
    }

    /// Borrow the trained [`ProbabilisticDependencyGrammar`], if [`train`](Self::train) has run.
    pub fn grammar(&self) -> Option<&ProbabilisticDependencyGrammar> {
        self.grammar.as_ref()
    }

    /// Borrow the active [`ParseLimits`].
    pub fn limits(&self) -> &ParseLimits {
        &self.limits
    }

    /// Train Eisner's Model C parameters and [`ProbabilisticDependencyGrammar`] from `graphs`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn train(&mut self, graphs: &[DependencyGraph]) -> Result<()> {
        let mut productions = Vec::new();
        let mut events: BTreeMap<String, usize> = BTreeMap::new();
        let mut tags: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut head_fd: FreqDist<String> = FreqDist::new();
        let mut prod_fd: FreqDist<DependencyProduction> = FreqDist::new();

        for dg in graphs {
            for (&node_index, node) in dg.nodes() {
                if node_index == 0 {
                    continue;
                }
                let head_word = node.word.as_deref().unwrap_or("");
                let head_tag = node.tag.as_deref().unwrap_or("null");
                tags.entry(head_word.to_string())
                    .or_default()
                    .insert(head_tag.to_string());

                let children = sorted_children(dg, node_index);
                let nr_left = dg.left_children(node_index) as isize;
                let nr_right = dg.right_children(node_index) as isize;
                let nr_children = children.len() as isize;

                for child_index in -(nr_left + 1)..=(nr_right + 1) {
                    if child_index == 0 {
                        continue;
                    }
                    let mut child = "STOP";
                    let mut child_tag = "STOP";
                    let mut prev_tag = "START";

                    if child_index < 0 {
                        let array_index = child_index + nr_left;
                        if array_index >= 0 && array_index < nr_children {
                            let caddr = children[array_index as usize];
                            if let Some(cnode) = dg.get_by_address(caddr) {
                                child = cnode.word.as_deref().unwrap_or("");
                                child_tag = cnode.tag.as_deref().unwrap_or("null");
                            }
                        }
                        if child_index != -1 {
                            let prev_idx = array_index + 1;
                            if prev_idx >= 0 && prev_idx < nr_children {
                                let paddr = children[prev_idx as usize];
                                if let Some(pnode) = dg.get_by_address(paddr) {
                                    prev_tag = pnode.tag.as_deref().unwrap_or("null");
                                }
                            }
                        }
                        if child != "STOP" {
                            let prod = DependencyProduction::new(
                                head_word.to_string(),
                                vec![child.to_string()],
                            );
                            head_fd.increment(head_word.to_string())?;
                            prod_fd.increment(prod.clone())?;
                            productions.push(prod);
                        }
                        let head_event = format!(
                            "(head ({child} {child_tag}) (mods ({prev_tag}, {head_word}, {head_tag}) left))"
                        );
                        let mod_event =
                            format!("(mods ({prev_tag}, {head_word}, {head_tag}) left))");
                        *events.entry(head_event).or_insert(0) += 1;
                        *events.entry(mod_event).or_insert(0) += 1;
                    } else {
                        let array_index = child_index + nr_left - 1;
                        if array_index >= 0 && array_index < nr_children {
                            let caddr = children[array_index as usize];
                            if let Some(cnode) = dg.get_by_address(caddr) {
                                child = cnode.word.as_deref().unwrap_or("");
                                child_tag = cnode.tag.as_deref().unwrap_or("null");
                            }
                        }
                        if child_index != 1 {
                            let prev_idx = array_index - 1;
                            if prev_idx >= 0 && prev_idx < nr_children {
                                let paddr = children[prev_idx as usize];
                                if let Some(pnode) = dg.get_by_address(paddr) {
                                    prev_tag = pnode.tag.as_deref().unwrap_or("null");
                                }
                            }
                        }
                        if child != "STOP" {
                            let prod = DependencyProduction::new(
                                head_word.to_string(),
                                vec![child.to_string()],
                            );
                            head_fd.increment(head_word.to_string())?;
                            prod_fd.increment(prod.clone())?;
                            productions.push(prod);
                        }
                        let head_event = format!(
                            "(head ({child} {child_tag}) (mods ({prev_tag}, {head_word}, {head_tag}) right))"
                        );
                        let mod_event =
                            format!("(mods ({prev_tag}, {head_word}, {head_tag}) right))");
                        *events.entry(head_event).or_insert(0) += 1;
                        *events.entry(mod_event).or_insert(0) += 1;
                    }
                }
            }
        }

        let mut prob_events = BTreeMap::new();
        for (prod, count) in prod_fd.iter() {
            let total = head_fd.count(&prod.lhs().to_string());
            let prob = if total == 0 {
                0.0
            } else {
                count as f64 / total as f64
            };
            prob_events.insert(prod.clone(), prob);
        }

        self.grammar = Some(ProbabilisticDependencyGrammar::new(
            productions,
            prob_events,
        )?);
        self.events = events;
        self.tags = tags;
        Ok(())
    }

    /// Compute the Eisner Model C probability of a candidate [`DependencyGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn compute_prob(&self, dg: &DependencyGraph) -> Result<f64> {
        if self.grammar.is_none() {
            return Err(parse_err(
                "ProbabilisticProjectiveDependencyParser must be trained before scoring",
            ));
        }
        let mut prob = 1.0_f64;
        for (&node_index, node) in dg.nodes() {
            if node_index == 0 {
                continue;
            }
            let head_word = node.word.as_deref().unwrap_or("");
            let head_tag = node.tag.as_deref().unwrap_or("null");
            let children = sorted_children(dg, node_index);
            let nr_left = dg.left_children(node_index) as isize;
            let nr_right = dg.right_children(node_index) as isize;
            let nr_children = children.len() as isize;

            for child_index in -(nr_left + 1)..=(nr_right + 1) {
                if child_index == 0 {
                    continue;
                }
                let mut child = "STOP";
                let mut child_tag = "STOP";
                let mut prev_tag = "START";

                let (head_event, mod_event) = if child_index < 0 {
                    let array_index = child_index + nr_left;
                    if array_index >= 0 && array_index < nr_children {
                        let caddr = children[array_index as usize];
                        if let Some(cnode) = dg.get_by_address(caddr) {
                            child = cnode.word.as_deref().unwrap_or("");
                            child_tag = cnode.tag.as_deref().unwrap_or("null");
                        }
                    }
                    if child_index != -1 {
                        let prev_idx = array_index + 1;
                        if prev_idx >= 0 && prev_idx < nr_children {
                            let paddr = children[prev_idx as usize];
                            if let Some(pnode) = dg.get_by_address(paddr) {
                                prev_tag = pnode.tag.as_deref().unwrap_or("null");
                            }
                        }
                    }
                    (
                        format!(
                            "(head ({child} {child_tag}) (mods ({prev_tag}, {head_word}, {head_tag}) left))"
                        ),
                        format!("(mods ({prev_tag}, {head_word}, {head_tag}) left))"),
                    )
                } else {
                    let array_index = child_index + nr_left - 1;
                    if array_index >= 0 && array_index < nr_children {
                        let caddr = children[array_index as usize];
                        if let Some(cnode) = dg.get_by_address(caddr) {
                            child = cnode.word.as_deref().unwrap_or("");
                            child_tag = cnode.tag.as_deref().unwrap_or("null");
                        }
                    }
                    if child_index != 1 {
                        let prev_idx = array_index - 1;
                        if prev_idx >= 0 && prev_idx < nr_children {
                            let paddr = children[prev_idx as usize];
                            if let Some(pnode) = dg.get_by_address(paddr) {
                                prev_tag = pnode.tag.as_deref().unwrap_or("null");
                            }
                        }
                    }
                    (
                        format!(
                            "(head ({child} {child_tag}) (mods ({prev_tag}, {head_word}, {head_tag}) right))"
                        ),
                        format!("(mods ({prev_tag}, {head_word}, {head_tag}) right))"),
                    )
                };

                let h_count = self.events.get(&head_event).copied().unwrap_or(0);
                let m_count = self.events.get(&mod_event).copied().unwrap_or(0);
                if m_count != 0 {
                    prob *= h_count as f64 / m_count as f64;
                } else {
                    prob = UNSEEN_CONTEXT_SMOOTHING;
                }
            }
        }
        if !prob.is_finite() {
            return Err(parse_err(
                "ProbabilisticProjectiveDependencyParser computed a non-finite probability",
            ));
        }
        Ok(prob)
    }

    /// Parse `tokens` and return `(tree, score)` pairs sorted deterministically by
    /// `(prob desc, tree Ord asc)`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn parse_with_scores(&self, tokens: &[&str]) -> Result<Vec<(Tree<String, String>, f64)>> {
        self.limits.check_token_count(tokens.len())?;
        let Some(grammar) = &self.grammar else {
            return Err(parse_err(
                "ProbabilisticProjectiveDependencyParser must be trained before parsing",
            ));
        };
        let n = tokens.len();
        if n == 0 {
            return Ok(Vec::new());
        }

        let mut chart: Vec<Vec<BTreeSet<DependencySpan>>> =
            vec![vec![BTreeSet::new(); n + 1]; n + 1];
        let mut total_spans = 0usize;
        let mut steps = 0usize;

        for i in 1..=n {
            let Some(word_tags) = self.tags.get(tokens[i - 1]) else {
                return Ok(Vec::new());
            };
            for tag in word_tags {
                let span = DependencySpan::new(i - 1, i, i - 1, vec![-1], vec![tag.clone()]);
                if chart[i][i - 1].insert(span) {
                    total_spans += 1;
                    if total_spans > self.limits.max_edges {
                        return Err(parse_err(format!(
                            "ProbabilisticProjectiveDependencyParser exceeded max_edges ({})",
                            self.limits.max_edges
                        )));
                    }
                }
            }
        }

        for i in 1..=n {
            if i < 2 {
                continue;
            }
            for j in (0..=i - 2).rev() {
                for k in ((j + 1)..=(i - 1)).rev() {
                    let left_spans: Vec<DependencySpan> = chart[k][j].iter().cloned().collect();
                    let right_spans: Vec<DependencySpan> = chart[i][k].iter().cloned().collect();
                    for span1 in &left_spans {
                        for span2 in &right_spans {
                            steps += 1;
                            if steps > self.limits.max_steps {
                                return Err(parse_err(format!(
                                    "ProbabilisticProjectiveDependencyParser exceeded max_steps ({})",
                                    self.limits.max_steps
                                )));
                            }
                            let combined = concatenate_spans(span1, span2, tokens, |h, d| {
                                grammar.contains(h, d)
                            });
                            for newspan in combined {
                                if chart[i][j].insert(newspan) {
                                    total_spans += 1;
                                    if total_spans > self.limits.max_edges {
                                        return Err(parse_err(format!(
                                            "ProbabilisticProjectiveDependencyParser exceeded max_edges ({})",
                                            self.limits.max_edges
                                        )));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut scored = Vec::new();
        for span in &chart[n][0] {
            if scored.len() >= self.limits.max_parses {
                return Err(parse_err(format!(
                    "ProbabilisticProjectiveDependencyParser exceeded max_parses ({})",
                    self.limits.max_parses
                )));
            }
            let dg = build_graph_from_span(tokens, span)?;
            let score = self.compute_prob(&dg)?;
            let tree = dg.to_tree()?;
            scored.push((tree, score));
        }

        scored.sort_by(|(t1, s1), (t2, s2)| s2.total_cmp(s1).then_with(|| t1.cmp(t2)));
        Ok(scored)
    }

    /// Parse `tokens` and return dependency [`Tree`]s ordered from highest to lowest probability.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn parse(&self, tokens: &[&str]) -> Result<Vec<Tree<String, String>>> {
        Ok(self
            .parse_with_scores(tokens)?
            .into_iter()
            .map(|(tree, _)| tree)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projective_parser_matches_doctest_and_enforces_cap() {
        let g = DependencyGrammar::from_string(
            "
            'fell' -> 'price' | 'stock'
            'price' -> 'of' 'the'
            'of' -> 'stock'
            'stock' -> 'the'
            ",
        )
        .unwrap();
        let dp = ProjectiveDependencyParser::new(g);
        let trees = dp
            .parse(&["the", "price", "of", "the", "stock", "fell"])
            .unwrap();
        let rendered: Vec<String> = trees.iter().map(ToString::to_string).collect();
        assert_eq!(
            rendered,
            vec![
                "(fell (price the (of (stock the))))",
                "(fell (price the of) (stock the))",
                "(fell (price the of the) stock)",
            ]
        );

        let over: Vec<&str> = vec!["the"; DEFAULT_PROJECTIVE_MAX_TOKENS + 1];
        assert!(matches!(
            dp.parse(&over),
            Err(NltkError::InvalidArgument { parameter, .. }) if parameter == "tokens"
        ));
    }

    #[test]
    fn probabilistic_projective_trains_and_parses_conll() {
        let conll = "\
Cathy\tN\t2\tSUBJ
zag\tV\t0\tROOT
hen\tPron\t2\tOBJ
wild\tAdj\t5\tMOD
zwaaien\tV\t2\tVC
.\tPunc\t5\tPUNC
";
        let dg = DependencyGraph::from_conll(conll).unwrap();
        let mut ppdp = ProbabilisticProjectiveDependencyParser::new();
        let over: Vec<&str> = vec!["a"; DEFAULT_PROJECTIVE_MAX_TOKENS + 1];
        assert!(matches!(
            ppdp.parse(&over),
            Err(NltkError::InvalidArgument { .. })
        ));

        ppdp.train(&[dg]).unwrap();
        let parses = ppdp
            .parse_with_scores(&["Cathy", "zag", "hen", "wild", "zwaaien", "."])
            .unwrap();
        assert!(!parses.is_empty());
        assert_eq!(parses[0].0.to_string(), "(zag Cathy hen (zwaaien wild .))");
        assert!(parses[0].1 > 0.0);
    }
}
