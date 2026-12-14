//! Probabilistic bottom-up chart parsers: [`InsideChartParser`], [`RandomChartParser`],
//! [`UnsortedChartParser`], [`LongestChartParser`], and [`BeamSearchChartParser`].

use std::collections::BTreeMap;

use nltk_resf_core::grammar::{Nonterminal, PCFG, Symbol};
use nltk_resf_core::probability::NINF;
use nltk_resf_core::tree::{ProbabilisticTree, Tree, TreeNode};
use nltk_resf_infra::{NltkError, Result};
use nltk_resf_nlp::classify::FiniteF64;

use crate::limits::ParseLimits;
use crate::parse::api::ProbabilisticParserI;
use crate::parse::chart::{Edge, LeafEdge, TreeEdge};
use crate::parse::viterbi::log2_to_prob_saturated;
use crate::rng::SplitMix64;

fn parse_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("parse", msg)
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ProbEdge {
    edge: Edge,
    prob: FiniteF64,
}

impl ProbEdge {
    fn new(edge: Edge, prob: f64) -> Result<Self> {
        if !prob.is_finite() {
            return Err(NltkError::invalid_argument(
                "prob",
                format!("edge probability must be finite, got {prob}"),
            ));
        }
        let clamped = prob.clamp(0.0, 1.0);
        Ok(Self {
            edge,
            prob: FiniteF64::new(clamped)?,
        })
    }

    fn prob(&self) -> f64 {
        self.prob.get()
    }

    fn start(&self) -> usize {
        self.edge.start()
    }

    fn end(&self) -> usize {
        self.edge.end()
    }

    fn length(&self) -> usize {
        self.edge.length()
    }

    fn is_complete(&self) -> bool {
        self.edge.is_complete()
    }

    fn is_incomplete(&self) -> bool {
        self.edge.is_incomplete()
    }

    fn lhs_symbol(&self) -> Symbol {
        self.edge.lhs_symbol()
    }

    fn nextsym(&self) -> Option<&Symbol> {
        self.edge.nextsym()
    }
}

#[derive(Debug, Clone)]
struct ProbChart {
    tokens: Vec<String>,
    edges: Vec<ProbEdge>,
    edge_to_cpls: BTreeMap<ProbEdge, Vec<Vec<ProbEdge>>>,
    complete_by_start_lhs: BTreeMap<(usize, Symbol), Vec<ProbEdge>>,
    incomplete_by_end_next: BTreeMap<(usize, Symbol), Vec<ProbEdge>>,
    limits: ParseLimits,
}

impl ProbChart {
    fn new(tokens: &[&str], limits: ParseLimits) -> Self {
        Self {
            tokens: tokens.iter().map(|&t| t.to_owned()).collect(),
            edges: Vec::new(),
            edge_to_cpls: BTreeMap::new(),
            complete_by_start_lhs: BTreeMap::new(),
            incomplete_by_end_next: BTreeMap::new(),
            limits,
        }
    }

    fn insert(&mut self, edge: ProbEdge, cpl: Vec<ProbEdge>) -> Result<bool> {
        let is_new = !self.edge_to_cpls.contains_key(&edge);
        if is_new {
            if self.edges.len() >= self.limits.max_edges {
                return Err(parse_err(format!(
                    "probabilistic chart exceeded max_edges ({})",
                    self.limits.max_edges
                )));
            }
            self.edges.push(edge.clone());
            if edge.is_complete() {
                self.complete_by_start_lhs
                    .entry((edge.start(), edge.lhs_symbol()))
                    .or_default()
                    .push(edge.clone());
            } else if let Some(next_sym) = edge.nextsym() {
                self.incomplete_by_end_next
                    .entry((edge.end(), next_sym.clone()))
                    .or_default()
                    .push(edge.clone());
            }
            self.edge_to_cpls.insert(edge.clone(), Vec::new());
        }

        let Some(cpls) = self.edge_to_cpls.get_mut(&edge) else {
            return Ok(is_new);
        };
        if cpls.contains(&cpl) {
            return Ok(is_new);
        }
        cpls.push(cpl);
        Ok(true)
    }

    fn child_pointer_lists(&self, edge: &ProbEdge) -> &[Vec<ProbEdge>] {
        self.edge_to_cpls.get(edge).map_or(&[], Vec::as_slice)
    }

    fn select_complete(&self, start: usize, lhs: &Symbol) -> &[ProbEdge] {
        self.complete_by_start_lhs
            .get(&(start, lhs.clone()))
            .map_or(&[], Vec::as_slice)
    }

    fn select_incomplete(&self, end: usize, nextsym: &Symbol) -> &[ProbEdge] {
        self.incomplete_by_end_next
            .get(&(end, nextsym.clone()))
            .map_or(&[], Vec::as_slice)
    }

    fn extract_parses(
        &self,
        root: &Nonterminal,
        prod_logprobs: &BTreeMap<(Nonterminal, Vec<Symbol>), f64>,
    ) -> Result<Vec<ProbabilisticTree<String, String>>> {
        let mut remaining_nodes = self.limits.max_parse_tree_nodes;
        let mut memo: BTreeMap<ProbEdge, Vec<TreeNode<String, String>>> = BTreeMap::new();
        let mut trees: Vec<Tree<String, String>> = Vec::new();
        let root_sym = Symbol::Nonterminal(root.clone());

        for edge in self.select_complete(0, &root_sym) {
            if edge.end() == self.tokens.len() {
                let nodes = self.extract_edge_nodes(edge, 0, &mut memo, &mut remaining_nodes)?;
                for node in nodes {
                    if let TreeNode::Node(tree) = node {
                        if trees.len() >= self.limits.max_parses {
                            return Err(parse_err(format!(
                                "probabilistic chart exceeded max_parses ({})",
                                self.limits.max_parses
                            )));
                        }
                        trees.push(tree);
                    }
                }
            }
        }

        let mut scored: Vec<ProbabilisticTree<String, String>> = Vec::with_capacity(trees.len());
        for tree in trees {
            let logprob = compute_tree_logprob(&tree, prod_logprobs)?;
            let prob = log2_to_prob_saturated(logprob);
            scored.push(ProbabilisticTree::from_tree(tree, prob)?);
        }

        // Deterministic sort: (prob desc, tree Ord asc).
        scored.sort_by(|a, b| {
            b.prob()
                .total_cmp(&a.prob())
                .then_with(|| a.tree().cmp(b.tree()))
        });
        Ok(scored)
    }

    fn extract_edge_nodes(
        &self,
        edge: &ProbEdge,
        depth: usize,
        memo: &mut BTreeMap<ProbEdge, Vec<TreeNode<String, String>>>,
        remaining_nodes: &mut usize,
    ) -> Result<Vec<TreeNode<String, String>>> {
        if depth > self.limits.max_parse_depth {
            return Err(parse_err(format!(
                "probabilistic chart tree extraction exceeded max_parse_depth ({})",
                self.limits.max_parse_depth
            )));
        }
        if let Some(cached) = memo.get(edge) {
            return Ok(cached.clone());
        }
        if edge.is_incomplete() {
            return Ok(Vec::new());
        }
        if let Edge::Leaf(leaf_edge) = &edge.edge {
            let leaf = self
                .tokens
                .get(leaf_edge.index())
                .cloned()
                .unwrap_or_else(|| leaf_edge.leaf().to_owned());
            let out = vec![TreeNode::Leaf(leaf)];
            memo.insert(edge.clone(), out.clone());
            return Ok(out);
        }
        let Some(tree_edge) = edge.edge.as_tree() else {
            return Ok(Vec::new());
        };

        memo.insert(edge.clone(), Vec::new());
        let lhs = tree_edge.lhs().symbol().to_owned();
        let mut built: Vec<TreeNode<String, String>> = Vec::new();

        for cpl in self.child_pointer_lists(edge) {
            let mut choices: Vec<Vec<TreeNode<String, String>>> = Vec::with_capacity(cpl.len());
            let mut empty_branch = false;
            for child in cpl {
                let c = self.extract_edge_nodes(child, depth + 1, memo, remaining_nodes)?;
                if c.is_empty() {
                    empty_branch = true;
                    break;
                }
                choices.push(c);
            }
            if empty_branch {
                continue;
            }
            let mut current = Vec::with_capacity(cpl.len());
            build_prob_cartesian(
                &lhs,
                &choices,
                0,
                &mut current,
                &mut built,
                remaining_nodes,
                self.limits.max_parse_tree_nodes,
            )?;
        }

        memo.insert(edge.clone(), built.clone());
        Ok(built)
    }
}

fn build_prob_cartesian(
    lhs: &str,
    choices: &[Vec<TreeNode<String, String>>],
    idx: usize,
    current: &mut Vec<TreeNode<String, String>>,
    out: &mut Vec<TreeNode<String, String>>,
    remaining_nodes: &mut usize,
    max_nodes: usize,
) -> Result<()> {
    if idx == choices.len() {
        if *remaining_nodes == 0 {
            return Err(parse_err(format!(
                "probabilistic chart exceeded max_parse_tree_nodes ({max_nodes})"
            )));
        }
        *remaining_nodes -= 1;
        out.push(TreeNode::Node(Tree::new(lhs.to_owned(), current.clone())));
        return Ok(());
    }
    for choice in &choices[idx] {
        current.push(choice.clone());
        build_prob_cartesian(
            lhs,
            choices,
            idx + 1,
            current,
            out,
            remaining_nodes,
            max_nodes,
        )?;
        current.pop();
    }
    Ok(())
}

fn compute_tree_logprob(
    tree: &Tree<String, String>,
    prod_logprobs: &BTreeMap<(Nonterminal, Vec<Symbol>), f64>,
) -> Result<f64> {
    let lhs = Nonterminal::new(tree.label().clone())?;
    let mut rhs = Vec::with_capacity(tree.children().len());
    let mut child_logprob = 0.0_f64;

    for child in tree.children() {
        match child {
            TreeNode::Node(sub) => {
                rhs.push(Symbol::Nonterminal(Nonterminal::new(sub.label().clone())?));
                let clp = compute_tree_logprob(sub, prod_logprobs)?;
                if child_logprob <= NINF || clp <= NINF {
                    child_logprob = NINF;
                } else {
                    child_logprob += clp;
                }
            }
            TreeNode::Leaf(leaf) => {
                rhs.push(Symbol::Terminal(leaf.clone()));
            }
        }
    }

    let prod_lp = prod_logprobs.get(&(lhs, rhs)).copied().unwrap_or(NINF);
    if prod_lp <= NINF || child_logprob <= NINF {
        Ok(NINF)
    } else {
        Ok(prod_lp + child_logprob)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QueuePolicy {
    Inside,
    Random { seed: u64 },
    Unsorted,
    Longest,
}

#[derive(Debug, Clone)]
struct ProbabilisticChartEngine {
    grammar: PCFG,
    policy: QueuePolicy,
    beam_size: usize,
    limits: ParseLimits,
}

impl ProbabilisticChartEngine {
    fn new(
        grammar: PCFG,
        policy: QueuePolicy,
        beam_size: usize,
        limits: ParseLimits,
    ) -> Result<Self> {
        limits.validate()?;
        if beam_size > limits.max_beam_size {
            return Err(NltkError::invalid_argument(
                "beam_size",
                format!(
                    "beam_size ({beam_size}) exceeds max_beam_size ({})",
                    limits.max_beam_size
                ),
            ));
        }
        Ok(Self {
            grammar,
            policy,
            beam_size,
            limits,
        })
    }

    fn with_beam_size(mut self, beam_size: usize) -> Result<Self> {
        if beam_size > self.limits.max_beam_size {
            return Err(NltkError::invalid_argument(
                "beam_size",
                format!(
                    "beam_size ({beam_size}) exceeds max_beam_size ({})",
                    self.limits.max_beam_size
                ),
            ));
        }
        self.beam_size = beam_size;
        Ok(self)
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<ProbabilisticTree<String, String>>> {
        self.limits.check_token_count(tokens.len())?;
        self.grammar.check_coverage(tokens)?;

        let mut chart = ProbChart::new(tokens, self.limits);
        let mut queue: Vec<ProbEdge> = Vec::new();
        let mut rng = match self.policy {
            QueuePolicy::Random { seed } => Some(SplitMix64::new(seed)),
            _ => None,
        };

        // Initialize leaf edges (prob = 1.0) and any empty productions.
        for (idx, &tok) in tokens.iter().enumerate() {
            let edge = ProbEdge::new(Edge::Leaf(LeafEdge::new(tok, idx)), 1.0)?;
            if chart.insert(edge.clone(), Vec::new())? {
                queue.push(edge);
            }
        }
        for prod in self.grammar.productions() {
            if prod.rhs().is_empty() {
                for pos in 0..=tokens.len() {
                    let te = TreeEdge::from_production(prod.production(), pos);
                    let edge = ProbEdge::new(Edge::Tree(te), prod.prob())?;
                    if chart.insert(edge.clone(), Vec::new())? {
                        queue.push(edge);
                    }
                }
            }
        }

        let mut steps = 0usize;
        while !queue.is_empty() {
            steps += 1;
            if steps > self.limits.max_steps {
                return Err(parse_err(format!(
                    "probabilistic chart parser exceeded max_steps ({})",
                    self.limits.max_steps
                )));
            }

            self.sort_queue(&mut queue, &mut rng);

            if self.beam_size > 0 && queue.len() > self.beam_size {
                let drop_count = queue.len() - self.beam_size;
                queue.drain(..drop_count);
            }

            let Some(edge) = queue.pop() else {
                break;
            };

            // Bottom-up prediction for complete edges.
            if edge.is_complete() {
                let lhs_sym = edge.lhs_symbol();
                for prod in self.grammar.productions() {
                    if prod.rhs().first() == Some(&lhs_sym) {
                        let te = TreeEdge::from_production(prod.production(), edge.start());
                        let new_edge = ProbEdge::new(Edge::Tree(te), prod.prob())?;
                        if chart.insert(new_edge.clone(), Vec::new())? {
                            queue.push(new_edge);
                        }
                    }
                }
            }

            // Single-edge probabilistic fundamental rule.
            let fundamental_added = apply_prob_fundamental(&mut chart, &edge)?;
            queue.extend(fundamental_added);
        }

        let mut prod_logprobs: BTreeMap<(Nonterminal, Vec<Symbol>), f64> = BTreeMap::new();
        for prod in self.grammar.productions() {
            prod_logprobs.insert((prod.lhs().clone(), prod.rhs().to_vec()), prod.logprob());
        }

        chart.extract_parses(self.grammar.start(), &prod_logprobs)
    }

    fn sort_queue(&self, queue: &mut [ProbEdge], rng: &mut Option<SplitMix64>) {
        match self.policy {
            QueuePolicy::Inside => {
                // Worst at front, best at back (popped next).
                // On equal probability, reverse Edge Ord places lexicographically smallest Edge
                // at the back so it is popped first and survives beam pruning.
                queue.sort_by(|a, b| {
                    a.prob()
                        .total_cmp(&b.prob())
                        .then_with(|| b.edge.cmp(&a.edge))
                });
            }
            QueuePolicy::Longest => {
                queue.sort_by(|a, b| {
                    a.length()
                        .cmp(&b.length())
                        .then_with(|| b.edge.cmp(&a.edge))
                });
            }
            QueuePolicy::Random { .. } => {
                if let Some(prng) = rng
                    && queue.len() > 1
                {
                    let idx = prng.gen_range_usize(queue.len());
                    let last = queue.len() - 1;
                    queue.swap(idx, last);
                }
            }
            QueuePolicy::Unsorted => {}
        }
    }
}

fn apply_prob_fundamental(chart: &mut ProbChart, edge: &ProbEdge) -> Result<Vec<ProbEdge>> {
    let mut added = Vec::new();
    if edge.is_incomplete() {
        let Some(next_sym) = edge.nextsym() else {
            return Ok(added);
        };
        let Some(left_tree) = edge.edge.as_tree() else {
            return Ok(added);
        };
        let rights = chart.select_complete(edge.end(), next_sym).to_vec();
        let left_cpls = chart.child_pointer_lists(edge).to_vec();
        for right in rights {
            let new_tree = left_tree.move_dot_forward(right.end())?;
            let new_prob = edge.prob() * right.prob();
            let new_edge = ProbEdge::new(Edge::Tree(new_tree), new_prob)?;
            let mut changed = false;
            for mut cpl in left_cpls.clone() {
                cpl.push(right.clone());
                if chart.insert(new_edge.clone(), cpl)? {
                    changed = true;
                }
            }
            if changed {
                added.push(new_edge);
            }
        }
    } else {
        let lhs_sym = edge.lhs_symbol();
        let lefts = chart.select_incomplete(edge.start(), &lhs_sym).to_vec();
        for left in lefts {
            let Some(left_tree) = left.edge.as_tree() else {
                continue;
            };
            let left_cpls = chart.child_pointer_lists(&left).to_vec();
            let new_tree = left_tree.move_dot_forward(edge.end())?;
            let new_prob = left.prob() * edge.prob();
            let new_edge = ProbEdge::new(Edge::Tree(new_tree), new_prob)?;
            let mut changed = false;
            for mut cpl in left_cpls {
                cpl.push(edge.clone());
                if chart.insert(new_edge.clone(), cpl)? {
                    changed = true;
                }
            }
            if changed {
                added.push(new_edge);
            }
        }
    }
    Ok(added)
}

// DD:DQ-127 — InsideChartParser ordering edges by descending inside probability and deterministic Ord ties.
/// Bottom-up [`PCFG`] chart parser expanding edges in descending order of inside probability.
#[derive(Debug, Clone)]
pub struct InsideChartParser {
    engine: ProbabilisticChartEngine,
}

impl InsideChartParser {
    /// Construct an [`InsideChartParser`] with unlimited beam (`beam_size = 0`) and default limits.
    pub fn new(grammar: PCFG) -> Self {
        Self {
            engine: ProbabilisticChartEngine {
                grammar,
                policy: QueuePolicy::Inside,
                beam_size: 0,
                limits: ParseLimits::default(),
            },
        }
    }

    /// Construct an [`InsideChartParser`] with explicit `beam_size` (`0` = unlimited) and `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_options(grammar: PCFG, beam_size: usize, limits: ParseLimits) -> Result<Self> {
        Ok(Self {
            engine: ProbabilisticChartEngine::new(grammar, QueuePolicy::Inside, beam_size, limits)?,
        })
    }

    /// Configure the queue `beam_size` (`0` = unlimited; rejects `> max_beam_size`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_beam_size(mut self, beam_size: usize) -> Result<Self> {
        self.engine = self.engine.with_beam_size(beam_size)?;
        Ok(self)
    }

    /// Return the configured `beam_size` (`0` means unlimited).
    pub fn beam_size(&self) -> usize {
        self.engine.beam_size
    }

    /// Borrow the active [`ParseLimits`].
    pub fn limits(&self) -> &ParseLimits {
        &self.engine.limits
    }
}

impl ProbabilisticParserI for InsideChartParser {
    fn grammar(&self) -> &PCFG {
        &self.engine.grammar
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<ProbabilisticTree<String, String>>> {
        self.engine.parse(tokens)
    }
}

// DD:F-3 — Seed RandomChartParser explicitly with SplitMix64 (no global RNG state).
// DD:DQ-127 — RandomChartParser with deterministic seed and optional beam_size.
/// Bottom-up [`PCFG`] chart parser selecting edges randomly using a deterministic `SplitMix64` seed.
#[derive(Debug, Clone)]
pub struct RandomChartParser {
    engine: ProbabilisticChartEngine,
    seed: u64,
}

impl RandomChartParser {
    /// Construct a [`RandomChartParser`] with an explicit deterministic `seed`.
    pub fn new(grammar: PCFG, seed: u64) -> Self {
        Self {
            engine: ProbabilisticChartEngine {
                grammar,
                policy: QueuePolicy::Random { seed },
                beam_size: 0,
                limits: ParseLimits::default(),
            },
            seed,
        }
    }

    /// Construct a [`RandomChartParser`] with explicit `seed`, `beam_size`, and `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_options(
        grammar: PCFG,
        seed: u64,
        beam_size: usize,
        limits: ParseLimits,
    ) -> Result<Self> {
        Ok(Self {
            engine: ProbabilisticChartEngine::new(
                grammar,
                QueuePolicy::Random { seed },
                beam_size,
                limits,
            )?,
            seed,
        })
    }

    /// Configure the queue `beam_size` (`0` = unlimited; rejects `> max_beam_size`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_beam_size(mut self, beam_size: usize) -> Result<Self> {
        self.engine = self.engine.with_beam_size(beam_size)?;
        Ok(self)
    }

    /// Return the deterministic PRNG seed.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Return the configured `beam_size` (`0` means unlimited).
    pub fn beam_size(&self) -> usize {
        self.engine.beam_size
    }
}

impl ProbabilisticParserI for RandomChartParser {
    fn grammar(&self) -> &PCFG {
        &self.engine.grammar
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<ProbabilisticTree<String, String>>> {
        self.engine.parse(tokens)
    }
}

// DD:DQ-127 — UnsortedChartParser expanding edges without queue sorting and supporting beam_size.
/// Bottom-up [`PCFG`] chart parser expanding queued edges without sorting.
#[derive(Debug, Clone)]
pub struct UnsortedChartParser {
    engine: ProbabilisticChartEngine,
}

impl UnsortedChartParser {
    /// Construct an [`UnsortedChartParser`] with unlimited beam (`beam_size = 0`).
    pub fn new(grammar: PCFG) -> Self {
        Self {
            engine: ProbabilisticChartEngine {
                grammar,
                policy: QueuePolicy::Unsorted,
                beam_size: 0,
                limits: ParseLimits::default(),
            },
        }
    }

    /// Construct an [`UnsortedChartParser`] with explicit `beam_size` and `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_options(grammar: PCFG, beam_size: usize, limits: ParseLimits) -> Result<Self> {
        Ok(Self {
            engine: ProbabilisticChartEngine::new(
                grammar,
                QueuePolicy::Unsorted,
                beam_size,
                limits,
            )?,
        })
    }

    /// Configure the queue `beam_size` (`0` = unlimited; rejects `> max_beam_size`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_beam_size(mut self, beam_size: usize) -> Result<Self> {
        self.engine = self.engine.with_beam_size(beam_size)?;
        Ok(self)
    }

    /// Return the configured `beam_size` (`0` means unlimited).
    pub fn beam_size(&self) -> usize {
        self.engine.beam_size
    }
}

impl ProbabilisticParserI for UnsortedChartParser {
    fn grammar(&self) -> &PCFG {
        &self.engine.grammar
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<ProbabilisticTree<String, String>>> {
        self.engine.parse(tokens)
    }
}

// DD:DQ-127 — LongestChartParser expanding longest edges first with deterministic Edge Ord tie-breaking.
/// Bottom-up [`PCFG`] chart parser expanding longest-span edges first.
#[derive(Debug, Clone)]
pub struct LongestChartParser {
    engine: ProbabilisticChartEngine,
}

impl LongestChartParser {
    /// Construct a [`LongestChartParser`] with unlimited beam (`beam_size = 0`).
    pub fn new(grammar: PCFG) -> Self {
        Self {
            engine: ProbabilisticChartEngine {
                grammar,
                policy: QueuePolicy::Longest,
                beam_size: 0,
                limits: ParseLimits::default(),
            },
        }
    }

    /// Construct a [`LongestChartParser`] with explicit `beam_size` and `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_options(grammar: PCFG, beam_size: usize, limits: ParseLimits) -> Result<Self> {
        Ok(Self {
            engine: ProbabilisticChartEngine::new(
                grammar,
                QueuePolicy::Longest,
                beam_size,
                limits,
            )?,
        })
    }

    /// Configure the queue `beam_size` (`0` = unlimited; rejects `> max_beam_size`).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_beam_size(mut self, beam_size: usize) -> Result<Self> {
        self.engine = self.engine.with_beam_size(beam_size)?;
        Ok(self)
    }

    /// Return the configured `beam_size` (`0` means unlimited).
    pub fn beam_size(&self) -> usize {
        self.engine.beam_size
    }
}

impl ProbabilisticParserI for LongestChartParser {
    fn grammar(&self) -> &PCFG {
        &self.engine.grammar
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<ProbabilisticTree<String, String>>> {
        self.engine.parse(tokens)
    }
}

// DD:DQ-122 — Validate strictly positive beam_size <= max_beam_size on BeamSearchChartParser.
// DD:DQ-127 — BeamSearchChartParser as a specialized beam_size > 0 InsideChartParser wrapper.
/// Specialized beam-search probabilistic chart parser requiring a strictly positive `beam_size`
/// bounded by [`ParseLimits::max_beam_size`].
#[derive(Debug, Clone)]
pub struct BeamSearchChartParser {
    inner: InsideChartParser,
}

impl BeamSearchChartParser {
    /// Construct a [`BeamSearchChartParser`] with `beam_size >= 1` and [`ParseLimits::default`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(grammar: PCFG, beam_size: usize) -> Result<Self> {
        Self::with_limits(grammar, beam_size, ParseLimits::default())
    }

    /// Construct a [`BeamSearchChartParser`] with explicit `beam_size >= 1` and `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_limits(grammar: PCFG, beam_size: usize, limits: ParseLimits) -> Result<Self> {
        if beam_size == 0 {
            return Err(NltkError::invalid_argument(
                "beam_size",
                "BeamSearchChartParser requires beam_size >= 1",
            ));
        }
        Ok(Self {
            inner: InsideChartParser::with_options(grammar, beam_size, limits)?,
        })
    }

    /// Return the active strictly positive `beam_size`.
    pub fn beam_size(&self) -> usize {
        self.inner.beam_size()
    }

    /// Borrow the active [`ParseLimits`].
    pub fn limits(&self) -> &ParseLimits {
        self.inner.limits()
    }
}

impl ProbabilisticParserI for BeamSearchChartParser {
    fn grammar(&self) -> &PCFG {
        self.inner.grammar()
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<ProbabilisticTree<String, String>>> {
        self.inner.parse(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy_pcfg() -> PCFG {
        PCFG::from_string(
            "
            S -> NP VP [1.0]
            NP -> Det N [0.5] | NP PP [0.25] | 'John' [0.1] | 'I' [0.15]
            Det -> 'the' [0.8] | 'my' [0.2]
            N -> 'man' [0.5] | 'telescope' [0.5]
            VP -> VP PP [0.1] | V NP [0.7] | V [0.2]
            V -> 'ate' [0.35] | 'saw' [0.65]
            PP -> P NP [1.0]
            P -> 'with' [0.61] | 'under' [0.39]
            ",
        )
        .unwrap()
    }

    #[test]
    fn all_five_pchart_parsers_return_deterministic_sorted_parses() {
        let pcfg = toy_pcfg();
        let tokens = ["I", "saw", "the", "man", "with", "my", "telescope"];

        let inside = InsideChartParser::new(pcfg.clone()).parse(&tokens).unwrap();
        let random_a = RandomChartParser::new(pcfg.clone(), 42)
            .parse(&tokens)
            .unwrap();
        let random_b = RandomChartParser::new(pcfg.clone(), 42)
            .parse(&tokens)
            .unwrap();
        let unsorted = UnsortedChartParser::new(pcfg.clone())
            .parse(&tokens)
            .unwrap();
        let longest = LongestChartParser::new(pcfg.clone())
            .parse(&tokens)
            .unwrap();
        let beam = BeamSearchChartParser::new(pcfg.clone(), 128)
            .unwrap()
            .parse(&tokens)
            .unwrap();

        assert_eq!(inside.len(), 2);
        assert!(inside[0].prob() > inside[1].prob());
        assert_eq!(random_a, random_b);
        assert_eq!(inside, random_a);
        assert_eq!(inside, unsorted);
        assert_eq!(inside, longest);
        assert_eq!(inside, beam);

        // BeamSearchChartParser rejects beam_size == 0 and > max_beam_size.
        assert!(matches!(
            BeamSearchChartParser::new(pcfg.clone(), 0),
            Err(NltkError::InvalidArgument { parameter, .. }) if parameter == "beam_size"
        ));
        let tight = ParseLimits::default().with_max_beam_size(10);
        assert!(matches!(
            InsideChartParser::with_options(pcfg.clone(), 11, tight),
            Err(NltkError::InvalidArgument { parameter, .. }) if parameter == "beam_size"
        ));
        assert!(matches!(
            InsideChartParser::new(pcfg).with_beam_size(200_000),
            Err(NltkError::InvalidArgument { parameter, .. }) if parameter == "beam_size"
        ));
    }
}
