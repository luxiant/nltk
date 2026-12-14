//! Rule-based and probabilistic non-projective dependency parsers
//! ([`NonprojectiveDependencyParser`], [`DependencyScorerI`], [`NaiveBayesDependencyScorer`],
//! [`ProbabilisticNonprojectiveDependencyParser`]).

use std::collections::{BTreeMap, BTreeSet};

use nltk_resf_core::dependency::{DependencyGraph, DependencyNode};
use nltk_resf_core::grammar::DependencyGrammar;
use nltk_resf_core::probability::ProbDistI;
use nltk_resf_infra::{NltkError, Result};
use nltk_resf_nlp::classify::{ClassifierI, FeatureSet, FeatureValue, NaiveBayesClassifier};

use crate::limits::ParseLimits;

const NB_SCORE_SMOOTHING: f64 = 1e-11;

fn parse_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("parse", msg)
}

// DD:DQ-132 — Thread-safe scorer trait for weighted directed dependency graphs.
/// Scoring interface producing a 3D edge-weight matrix `[head][dep] -> Vec<f64>` for
/// [`ProbabilisticNonprojectiveDependencyParser`].
pub trait DependencyScorerI: Send + Sync {
    /// Score all directed candidate arcs `(head, dep)` in `graph` (indexed `0..=n` where `0` is
    /// the synthetic root).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if the input violates validation, resource-bound, or domain
    /// constraints for this implementation.
    fn score(&self, graph: &DependencyGraph) -> Result<Vec<Vec<Vec<f64>>>>;
}

fn edge_features(head: &DependencyNode, child: &DependencyNode) -> FeatureSet {
    let mut fs = FeatureSet::new();
    let insert_opt = |map: &mut FeatureSet, key: &str, val: Option<&str>| {
        let fv = match val {
            Some(s) => FeatureValue::String(s.to_string()),
            None => FeatureValue::None,
        };
        map.insert(key.to_string(), fv);
    };
    insert_opt(&mut fs, "a", head.word.as_deref());
    insert_opt(&mut fs, "b", head.tag.as_deref());
    insert_opt(&mut fs, "c", child.word.as_deref());
    insert_opt(&mut fs, "d", child.tag.as_deref());
    fs
}

// DD:DQ-132 — Unidirectionally reuse layer-4 NaiveBayesClassifier for dependency edge scoring.
/// Dependency arc scorer backed by [`NaiveBayesClassifier`] over `(head_word, head_tag,
/// child_word, child_tag)` features.
#[derive(Debug, Clone)]
pub struct NaiveBayesDependencyScorer {
    classifier: Option<NaiveBayesClassifier<String>>,
}

impl Default for NaiveBayesDependencyScorer {
    fn default() -> Self {
        Self::new()
    }
}

impl NaiveBayesDependencyScorer {
    /// Construct an untrained [`NaiveBayesDependencyScorer`].
    pub fn new() -> Self {
        Self { classifier: None }
    }

    /// Train a new [`NaiveBayesDependencyScorer`] from annotated [`DependencyGraph`]s.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn train(graphs: &[DependencyGraph]) -> Result<Self> {
        let mut scorer = Self::new();
        scorer.train_in_place(graphs)?;
        Ok(scorer)
    }

    /// Train (or re-train) this scorer in place from `graphs`.
    ///
    /// Positive examples (`"T"`) are all `(head, child)` pairs where `child.head == Some(head.address)`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn train_in_place(&mut self, graphs: &[DependencyGraph]) -> Result<()> {
        let mut examples: Vec<(FeatureSet, String)> = Vec::new();
        for graph in graphs {
            for head_node in graph.nodes().values() {
                for (&child_addr, child_node) in graph.nodes() {
                    let is_arc = child_node.head == Some(head_node.address)
                        || head_node
                            .deps
                            .values()
                            .any(|children| children.contains(&child_addr));
                    let label = if is_arc { "T" } else { "F" };
                    examples.push((edge_features(head_node, child_node), label.to_string()));
                }
            }
        }
        if examples.is_empty() {
            return Err(NltkError::invalid_argument(
                "graphs",
                "NaiveBayesDependencyScorer::train requires at least one non-empty DependencyGraph",
            ));
        }
        self.classifier = Some(NaiveBayesClassifier::train(&examples)?);
        Ok(())
    }

    /// Borrow the trained underlying [`NaiveBayesClassifier`], if available.
    pub fn classifier(&self) -> Option<&NaiveBayesClassifier<String>> {
        self.classifier.as_ref()
    }
}

impl DependencyScorerI for NaiveBayesDependencyScorer {
    fn score(&self, graph: &DependencyGraph) -> Result<Vec<Vec<Vec<f64>>>> {
        let Some(clf) = &self.classifier else {
            return Err(parse_err(
                "NaiveBayesDependencyScorer must be trained before scoring",
            ));
        };
        let ordered_nodes: Vec<&DependencyNode> = graph.nodes().values().collect();
        let n = ordered_nodes.len();
        let mut matrix = Vec::with_capacity(n);
        for &head_node in &ordered_nodes {
            let mut row = Vec::with_capacity(n);
            for &child_node in &ordered_nodes {
                let fs = edge_features(head_node, child_node);
                let pdist = clf.prob_classify(&fs)?;
                let prob_t = pdist.prob(&"T".to_string());
                let score = (prob_t + NB_SCORE_SMOOTHING).ln();
                if !score.is_finite() {
                    return Err(parse_err(
                        "NaiveBayesDependencyScorer produced a non-finite log score",
                    ));
                }
                row.push(vec![score]);
            }
            matrix.push(row);
        }
        Ok(matrix)
    }
}

// DD:DQ-132 — Probabilistic non-projective MST parser (Chu-Liu/Edmonds) with deterministic ties.
/// Probabilistic non-projective dependency parser implementing the Chu-Liu/Edmonds maximum
/// spanning arborescence algorithm (McDonald et al., 2005).
pub struct ProbabilisticNonprojectiveDependencyParser {
    scorer: Option<Box<dyn DependencyScorerI>>,
    limits: ParseLimits,
}

/// Compatibility alias matching Python NLTK's `ProbabilisticNonprojectiveParser`.
pub type ProbabilisticNonprojectiveParser = ProbabilisticNonprojectiveDependencyParser;

impl Default for ProbabilisticNonprojectiveDependencyParser {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for ProbabilisticNonprojectiveDependencyParser {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProbabilisticNonprojectiveDependencyParser")
            .field("has_scorer", &self.scorer.is_some())
            .field("limits", &self.limits)
            .finish()
    }
}

impl ProbabilisticNonprojectiveDependencyParser {
    /// Construct an untrained [`ProbabilisticNonprojectiveDependencyParser`] with default limits.
    pub fn new() -> Self {
        Self {
            scorer: None,
            limits: ParseLimits::default(),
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
            scorer: None,
            limits,
        })
    }

    /// Construct a parser directly with an already-ready [`DependencyScorerI`] implementation.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn with_scorer(scorer: Box<dyn DependencyScorerI>, limits: ParseLimits) -> Result<Self> {
        limits.validate()?;
        Ok(Self {
            scorer: Some(scorer),
            limits,
        })
    }

    /// Train a [`NaiveBayesDependencyScorer`] on `graphs` and install it as this parser's scorer.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn train(&mut self, graphs: &[DependencyGraph]) -> Result<()> {
        let scorer = NaiveBayesDependencyScorer::train(graphs)?;
        self.scorer = Some(Box::new(scorer));
        Ok(())
    }

    /// Install a custom [`DependencyScorerI`] implementation on this parser.
    pub fn set_scorer(&mut self, scorer: Box<dyn DependencyScorerI>) {
        self.scorer = Some(scorer);
    }

    /// Borrow the active [`ParseLimits`].
    pub fn limits(&self) -> &ParseLimits {
        &self.limits
    }

    /// Find the maximum spanning directed dependency tree for `(tokens, tags)`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn parse(&self, tokens: &[&str], tags: &[Option<&str>]) -> Result<Vec<DependencyGraph>> {
        self.limits.check_token_count(tokens.len())?;
        if tokens.len() != tags.len() {
            return Err(NltkError::invalid_argument(
                "tags",
                format!(
                    "tags length ({}) must match tokens length ({})",
                    tags.len(),
                    tokens.len()
                ),
            ));
        }
        let Some(scorer) = &self.scorer else {
            return Err(parse_err(
                "ProbabilisticNonprojectiveDependencyParser requires a trained scorer before parsing",
            ));
        };
        let n = tokens.len();
        if n == 0 {
            return Ok(Vec::new());
        }

        // Build input graph with synthetic root 0 and token nodes 1..=n.
        let mut input_graph = DependencyGraph::new();
        for (idx, (&tok, &tag)) in tokens.iter().zip(tags.iter()).enumerate() {
            let addr = idx + 1;
            let mut node = DependencyNode::new(addr);
            node.word = Some(tok.to_string());
            node.lemma = Some(tok.to_string());
            node.tag = tag.map(ToOwned::to_owned);
            node.ctag = node.tag.clone();
            node.rel = Some("NTOP".to_string());
            input_graph.add_node(node);
        }

        let raw_scores = scorer.score(&input_graph)?;
        let size = n + 1;
        if raw_scores.len() != size || raw_scores.iter().any(|row| row.len() != size) {
            return Err(NltkError::invalid_argument(
                "scores",
                format!(
                    "dependency scorer returned a {}x? matrix; expected {size}x{size}",
                    raw_scores.len()
                ),
            ));
        }

        // Reduce multi-score cells to their maximum finite weight while rejecting NaN/Inf.
        let mut initial_edges: Vec<(usize, usize, f64)> = Vec::new();
        for (u, row) in raw_scores.iter().enumerate() {
            for (v, cell) in row.iter().enumerate() {
                if v == 0 || u == v {
                    continue;
                }
                let mut best: Option<f64> = None;
                for &w in cell {
                    if !w.is_finite() {
                        return Err(NltkError::invalid_argument(
                            "scores",
                            format!("dependency arc ({u} -> {v}) has non-finite score {w}"),
                        ));
                    }
                    if best.is_none_or(|b| w > b) {
                        best = Some(w);
                    }
                }
                if let Some(weight) = best {
                    initial_edges.push((u, v, weight));
                }
            }
        }

        let mut steps = 0usize;
        let parents = chu_liu_edmonds(size, 0, &initial_edges, &mut steps, self.limits.max_steps)?;

        let mut result_graph = DependencyGraph::new();
        let mut root_addr = None;
        for (idx, (&tok, &tag)) in tokens.iter().zip(tags.iter()).enumerate() {
            let addr = idx + 1;
            let head_addr = parents[addr];
            let mut node = DependencyNode::new(addr);
            node.word = Some(tok.to_string());
            node.lemma = Some(tok.to_string());
            node.tag = tag.map(ToOwned::to_owned);
            node.ctag = node.tag.clone();
            node.head = Some(head_addr);
            node.rel = Some(if head_addr == 0 {
                "ROOT".to_string()
            } else {
                String::new()
            });
            result_graph.add_node(node);
            if head_addr == 0 && root_addr.is_none() {
                root_addr = Some(addr);
            }
        }
        for (addr, &head_addr) in parents.iter().enumerate().skip(1) {
            result_graph.add_arc(head_addr, addr)?;
        }
        result_graph.set_root(root_addr);
        Ok(vec![result_graph])
    }
}

/// Deterministic Chu-Liu/Edmonds maximum spanning arborescence rooted at `root`.
///
/// Returns `parents[v] = u` for every `v in 0..num_nodes` (`parents[root] = root`).
fn chu_liu_edmonds(
    num_nodes: usize,
    root: usize,
    edges: &[(usize, usize, f64)],
    steps: &mut usize,
    max_steps: usize,
) -> Result<Vec<usize>> {
    *steps += 1;
    if *steps > max_steps {
        return Err(parse_err(format!(
            "ProbabilisticNonprojectiveDependencyParser exceeded max_steps ({max_steps})"
        )));
    }

    // 1. For every non-root node v, select highest-weight incoming edge (u -> v).
    // Tie-break deterministically by smallest source u.
    let mut best_in: Vec<Option<(usize, f64)>> = vec![None; num_nodes];
    for &(u, v, w) in edges {
        if v == root || u == v {
            continue;
        }
        let replace = match best_in[v] {
            None => true,
            Some((prev_u, prev_w)) => match w.total_cmp(&prev_w) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Equal => u < prev_u,
                std::cmp::Ordering::Less => false,
            },
        };
        if replace {
            best_in[v] = Some((u, w));
        }
    }

    for (v, entry) in best_in.iter().enumerate() {
        if v != root && entry.is_none() {
            return Err(parse_err(format!(
                "no incoming candidate dependency arc for node {v}"
            )));
        }
    }

    // 2. Detect directed cycles in the chosen incoming-edge forest.
    let mut visited = vec![0usize; num_nodes];
    let mut comp_id = vec![None; num_nodes];
    let mut cycle_nodes: Vec<usize> = Vec::new();
    let mut stamp = 0usize;

    for v in 0..num_nodes {
        if v == root || visited[v] != 0 {
            continue;
        }
        stamp += 1;
        let mut cur = v;
        let mut path = Vec::new();
        while cur != root && visited[cur] == 0 {
            visited[cur] = stamp;
            path.push(cur);
            cur = match best_in[cur] {
                Some((parent, _)) => parent,
                None => root,
            };
        }
        if cur != root
            && visited[cur] == stamp
            && let Some(pos) = path.iter().position(|&x| x == cur)
        {
            cycle_nodes = path[pos..].to_vec();
            break;
        }
    }

    if cycle_nodes.is_empty() {
        let mut parents = vec![root; num_nodes];
        for (v, entry) in best_in.iter().enumerate() {
            if let Some((u, _)) = entry {
                parents[v] = *u;
            }
        }
        return Ok(parents);
    }

    // 3. Contract the detected cycle into a single super-node `cycle_id`.
    let cycle_set: BTreeSet<usize> = cycle_nodes.iter().copied().collect();
    let mut next_id = 0usize;
    for (v, slot) in comp_id.iter_mut().enumerate() {
        if !cycle_set.contains(&v) {
            *slot = Some(next_id);
            next_id += 1;
        }
    }
    let cycle_id = next_id;
    let contracted_count = next_id + 1;
    for &v in &cycle_nodes {
        comp_id[v] = Some(cycle_id);
    }
    let contracted_root = comp_id[root].unwrap_or(0);

    // Track best contracted edge `(cu, cv) -> (orig_u, orig_v, adjusted_w)`.
    let mut contracted_best: BTreeMap<(usize, usize), (usize, usize, f64)> = BTreeMap::new();
    for &(u, v, w) in edges {
        let Some(cu) = comp_id[u] else { continue };
        let Some(cv) = comp_id[v] else { continue };
        if cu == cv || cv == contracted_root {
            continue;
        }
        let adjusted = if cv == cycle_id {
            let in_cycle_w = best_in[v].map(|(_, bw)| bw).unwrap_or(0.0);
            w - in_cycle_w
        } else {
            w
        };
        let replace = match contracted_best.get(&(cu, cv)) {
            None => true,
            Some(&(prev_u, prev_v, prev_w)) => match adjusted.total_cmp(&prev_w) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Equal => (u, v) < (prev_u, prev_v),
                std::cmp::Ordering::Less => false,
            },
        };
        if replace {
            contracted_best.insert((cu, cv), (u, v, adjusted));
        }
    }

    let contracted_edges: Vec<(usize, usize, f64)> = contracted_best
        .iter()
        .map(|(&(cu, cv), &(_, _, w))| (cu, cv, w))
        .collect();

    let contracted_parents = chu_liu_edmonds(
        contracted_count,
        contracted_root,
        &contracted_edges,
        steps,
        max_steps,
    )?;

    // 4. Expand the contracted arborescence back to the original node space.
    let mut parents = vec![root; num_nodes];
    for (v, entry) in best_in.iter().enumerate() {
        if cycle_set.contains(&v)
            && let Some((u, _)) = entry
        {
            parents[v] = *u;
        }
    }

    for (cv, &cu) in contracted_parents.iter().enumerate() {
        if cv == contracted_root {
            continue;
        }
        if let Some(&(orig_u, orig_v, _)) = contracted_best.get(&(cu, cv)) {
            parents[orig_v] = orig_u;
        }
    }

    Ok(parents)
}

// DD:DQ-132 — Rule-based non-projective parser filtering cycles and enforcing ParseLimits.
/// Rule-based non-projective dependency parser enumerating all acyclic spanning dependency
/// trees licensed by a [`DependencyGrammar`].
#[derive(Debug, Clone)]
pub struct NonprojectiveDependencyParser {
    grammar: DependencyGrammar,
    limits: ParseLimits,
}

impl NonprojectiveDependencyParser {
    /// Construct a [`NonprojectiveDependencyParser`] with [`ParseLimits::default`].
    pub fn new(grammar: DependencyGrammar) -> Self {
        Self {
            grammar,
            limits: ParseLimits::default(),
        }
    }

    /// Construct a [`NonprojectiveDependencyParser`] under explicit [`ParseLimits`].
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

    /// Enumerate all acyclic non-projective [`DependencyGraph`] parses licensed by the grammar.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn parse(&self, tokens: &[&str]) -> Result<Vec<DependencyGraph>> {
        self.limits.check_token_count(tokens.len())?;
        let n = tokens.len();
        if n == 0 {
            return Ok(Vec::new());
        }

        let mut forced_roots = Vec::new();
        let mut possible_heads: Vec<Vec<usize>> = Vec::with_capacity(n);
        for (i, &word) in tokens.iter().enumerate() {
            let mut heads = Vec::new();
            for (j, &head) in tokens.iter().enumerate() {
                if i != j && self.grammar.contains(head, word) {
                    heads.push(j);
                }
            }
            if heads.is_empty() {
                forced_roots.push(i);
            }
            possible_heads.push(heads);
        }

        // If two or more words cannot have any head, no single-root spanning tree exists.
        if forced_roots.len() >= 2 {
            return Ok(Vec::new());
        }

        let candidate_roots: Vec<usize> = if forced_roots.len() == 1 {
            forced_roots
        } else {
            (0..n).collect()
        };

        let mut results = Vec::new();
        let mut steps = 0usize;

        for root_idx in candidate_roots {
            let mut assignment: Vec<Option<usize>> = vec![None; n];
            self.backtrack_assignments(
                tokens,
                root_idx,
                0,
                &possible_heads,
                &mut assignment,
                &mut steps,
                &mut results,
            )?;
        }

        Ok(results)
    }

    #[allow(clippy::too_many_arguments)]
    fn backtrack_assignments(
        &self,
        tokens: &[&str],
        root_idx: usize,
        pos: usize,
        possible_heads: &[Vec<usize>],
        assignment: &mut [Option<usize>],
        steps: &mut usize,
        results: &mut Vec<DependencyGraph>,
    ) -> Result<()> {
        *steps += 1;
        if *steps > self.limits.max_steps {
            return Err(parse_err(format!(
                "NonprojectiveDependencyParser exceeded max_steps ({})",
                self.limits.max_steps
            )));
        }

        if pos == tokens.len() {
            let mut dg = DependencyGraph::new();
            for (i, &tok) in tokens.iter().enumerate() {
                let addr = i + 1;
                let head_addr = match assignment[i] {
                    None => 0usize,
                    Some(h) => h + 1,
                };
                let mut node = DependencyNode::new(addr);
                node.word = Some(tok.to_string());
                node.lemma = Some(tok.to_string());
                node.head = Some(head_addr);
                node.rel = Some(if head_addr == 0 {
                    "ROOT".to_string()
                } else {
                    String::new()
                });
                dg.add_node(node);
            }
            for (i, &head_opt) in assignment.iter().enumerate() {
                let addr = i + 1;
                let head_addr = match head_opt {
                    None => 0usize,
                    Some(h) => h + 1,
                };
                dg.add_arc(head_addr, addr)?;
            }
            dg.set_root(Some(root_idx + 1));

            // Filter out cyclic head assignments so every emitted graph is a valid spanning tree.
            if dg.contains_cycle().is_none() {
                if results.len() >= self.limits.max_parses {
                    return Err(parse_err(format!(
                        "NonprojectiveDependencyParser exceeded max_parses ({})",
                        self.limits.max_parses
                    )));
                }
                results.push(dg);
            }
            return Ok(());
        }

        if pos == root_idx {
            assignment[pos] = None;
            return self.backtrack_assignments(
                tokens,
                root_idx,
                pos + 1,
                possible_heads,
                assignment,
                steps,
                results,
            );
        }

        for &head in &possible_heads[pos] {
            assignment[pos] = Some(head);
            self.backtrack_assignments(
                tokens,
                root_idx,
                pos + 1,
                possible_heads,
                assignment,
                steps,
                results,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct HallDemoScorer;

    impl DependencyScorerI for HallDemoScorer {
        fn score(&self, _graph: &DependencyGraph) -> Result<Vec<Vec<Vec<f64>>>> {
            Ok(vec![
                vec![vec![], vec![5.0], vec![1.0], vec![1.0]],
                vec![vec![], vec![], vec![11.0], vec![4.0]],
                vec![vec![], vec![10.0], vec![], vec![5.0]],
                vec![vec![], vec![8.0], vec![8.0], vec![]],
            ])
        }
    }

    #[test]
    fn nonprojective_rule_based_matches_doctest_and_bounds_dense_dos() {
        let g = DependencyGrammar::from_string(
            "
            'taught' -> 'play' | 'man'
            'man' -> 'the'
            'play' -> 'golf' | 'dog' | 'to'
            'dog' -> 'his'
            ",
        )
        .unwrap();
        let dp = NonprojectiveDependencyParser::new(g);
        let graphs = dp
            .parse(&["the", "man", "taught", "his", "dog", "to", "play", "golf"])
            .unwrap();
        assert_eq!(graphs.len(), 1);
        assert_eq!(
            graphs[0].to_tree().unwrap().to_string(),
            "(taught (man the) (play (dog his) to golf))"
        );

        let g4 = DependencyGrammar::from_string(
            "
            'taught' -> 'play' | 'man'
            'man' -> 'the' | 'in'
            'in' -> 'corner'
            'corner' -> 'the'
            'play' -> 'golf' | 'dachshund' | 'to'
            'dachshund' -> 'his'
            ",
        )
        .unwrap();
        let graphs4 = NonprojectiveDependencyParser::new(g4)
            .parse(&[
                "the",
                "man",
                "in",
                "the",
                "corner",
                "taught",
                "his",
                "dachshund",
                "to",
                "play",
                "golf",
            ])
            .unwrap();
        assert_eq!(graphs4.len(), 4);

        // Dense 9-word grammar DoS regression from test_parser_dos.py.
        let words: Vec<String> = (0..9).map(|i| format!("w{i}")).collect();
        let rules = words
            .iter()
            .map(|h| {
                let deps: Vec<String> = words
                    .iter()
                    .filter(|d| *d != h)
                    .map(|d| format!("'{d}'"))
                    .collect();
                format!("'{h}' -> {}", deps.join(" | "))
            })
            .collect::<Vec<_>>()
            .join("\n");
        let dense = DependencyGrammar::from_string(&rules).unwrap();
        let bounded = NonprojectiveDependencyParser::with_limits(
            dense,
            ParseLimits::default().with_max_steps(500),
        )
        .unwrap();
        let refs: Vec<&str> = words.iter().map(String::as_str).collect();
        assert!(matches!(
            bounded.parse(&refs),
            Err(NltkError::Domain {
                module: "parse",
                ..
            })
        ));
    }

    #[test]
    fn chu_liu_edmonds_and_naive_bayes_scorer_work_deterministically() {
        let parser = ProbabilisticNonprojectiveDependencyParser::with_scorer(
            Box::new(HallDemoScorer),
            ParseLimits::default(),
        )
        .unwrap();
        let parses = parser
            .parse(&["v1", "v2", "v3"], &[None, None, None])
            .unwrap();
        assert_eq!(parses.len(), 1);
        assert!(parses[0].contains_cycle().is_none());
        // Optimal arborescence for Hall Fig. 2: 0 -> 1 (5), 1 -> 2 (11), 2 -> 3 (5) = total 21.
        assert_eq!(parses[0].get_by_address(1).unwrap().head, Some(0));
        assert_eq!(parses[0].get_by_address(2).unwrap().head, Some(1));
        assert_eq!(parses[0].get_by_address(3).unwrap().head, Some(2));

        let conll = "\
Cathy\tN\t2\tSUBJ
zag\tV\t0\tROOT
hen\tPron\t2\tOBJ
wild\tAdj\t5\tMOD
zwaaien\tV\t2\tVC
.\tPunc\t5\tPUNC
";
        let dg = DependencyGraph::from_conll(conll).unwrap();
        let mut npp = ProbabilisticNonprojectiveParser::new();
        npp.train(&[dg]).unwrap();
        let nb_parses = npp
            .parse(
                &["Cathy", "zag", "hen", "zwaaien", "."],
                &[Some("N"), Some("V"), Some("Pron"), Some("V"), Some("Punc")],
            )
            .unwrap();
        assert_eq!(nb_parses.len(), 1);
        assert!(nb_parses[0].contains_cycle().is_none());
    }
}
