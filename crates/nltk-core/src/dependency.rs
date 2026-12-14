//! Deterministic dependency graph model, CoNLL codecs, cycle detection, and DOT serialization.
//!
//! Mirrors Python `nltk.parse.dependencygraph` ([`DependencyGraph`], [`DependencyNode`],
//! [`ConllStyle`]) with explicit node and traversal depth caps ([`DEFAULT_MAX_DEPGRAPH_NODES`],
//! [`DEFAULT_MAX_DEPGRAPH_DEPTH`]), cycle detection, and sanitized DOT output.
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_core::dependency::{ConllStyle, DependencyGraph};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let conll = "Cats\tNNS\t2\tNSUBJ\nsleep\tVBP\t0\tROOT\n";
//! let graph = DependencyGraph::from_conll(conll)?;
//! assert!(graph.contains_cycle().is_none());
//! let exported = graph.to_conll(ConllStyle::FourColumn)?;
//! assert!(exported.contains("Cats\tNNS\t2\tNSUBJ"));
//! # Ok(())
//! # }
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use nltk_resf_infra::{NltkError, Result};

use crate::tree::{Tree, TreeNode};

// DD:DQ-37 — Bound CoNLL node count and traversal depth to prevent unbounded resource use.
/// Default maximum number of nodes permitted when parsing CoNLL input.
pub const DEFAULT_MAX_DEPGRAPH_NODES: usize = 100_000;

// DD:DQ-38 — Match NLTK DependencyGraph MAX_DEPTH = 200 to prevent deep traversal overflow.
/// Default maximum traversal depth permitted by [`DependencyGraph::to_tree`] and [`DependencyGraph::triples`].
pub const DEFAULT_MAX_DEPGRAPH_DEPTH: usize = 200;

/// Default relation label identifying arcs attached to the virtual `TOP` root (address `0`).
pub const DEFAULT_TOP_RELATION_LABEL: &str = "ROOT";

// DD:DQ-16 — Mark extensible CoNLL output style enum #[non_exhaustive].
// DD:DQ-37 — Support 3-column, 4-column, and 10-column CoNLL serialization styles.
/// Column format emitted by [`DependencyGraph::to_conll`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ConllStyle {
    /// Three tab-separated columns: `word`, `tag`, `head`.
    ThreeColumn,
    /// Four tab-separated columns: `word`, `tag`, `head`, `rel`.
    FourColumn,
    /// Ten tab-separated columns: `id`, `word`, `lemma`, `ctag`, `tag`, `feats`, `head`, `rel`, `_`, `_`.
    TenColumn,
}

// DD:DQ-16 — Provide Default and builder methods for CoNLL parser configuration.
// DD:DQ-37 — Configure cell separator, top relation label, zero-based heads, comments, and bounds.
/// Configuration options for [`DependencyGraph::from_conll_with_config`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConllParseConfig {
    cell_separator: Option<String>,
    top_relation_label: String,
    zero_based: bool,
    ignore_comments: bool,
    max_nodes: usize,
    max_depth: usize,
}

impl Default for ConllParseConfig {
    fn default() -> Self {
        Self {
            cell_separator: None,
            top_relation_label: DEFAULT_TOP_RELATION_LABEL.to_string(),
            zero_based: false,
            ignore_comments: false,
            max_nodes: DEFAULT_MAX_DEPGRAPH_NODES,
            max_depth: DEFAULT_MAX_DEPGRAPH_DEPTH,
        }
    }
}

impl ConllParseConfig {
    /// Split CoNLL columns on an explicit separator string instead of arbitrary whitespace.
    pub fn with_cell_separator(mut self, separator: Option<String>) -> Self {
        self.cell_separator = separator;
        self
    }

    /// Set the relation label identifying the root arc from virtual node `0` (default `"ROOT"`).
    pub fn with_top_relation_label(mut self, label: impl Into<String>) -> Self {
        self.top_relation_label = label.into();
        self
    }

    /// Interpret zero-based head indices where `-1` denotes the virtual root (such as ZPar output).
    pub fn with_zero_based(mut self, zero_based: bool) -> Self {
        self.zero_based = zero_based;
        self
    }

    /// Skip lines starting with `#` (CoNLL-U metadata comments) when `true` (default `false`).
    pub fn with_ignore_comments(mut self, ignore_comments: bool) -> Self {
        self.ignore_comments = ignore_comments;
        self
    }

    /// Set the maximum permitted number of nodes in a parsed graph.
    pub fn with_max_nodes(mut self, max_nodes: usize) -> Self {
        self.max_nodes = max_nodes;
        self
    }

    /// Set the maximum traversal depth used by `to_tree` and `triples` on the resulting graph.
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }
}

// DD:DQ-36 — Model dependency graph nodes with deterministic BTreeMap<String, Vec<usize>> arcs.
/// A single token node (or virtual `TOP` node at address `0`) inside a [`DependencyGraph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DependencyNode {
    /// 1-based token index, or `0` for the virtual `TOP` root.
    pub address: usize,
    /// Surface word form (`None` for the virtual `TOP` node).
    pub word: Option<String>,
    /// Lemma form.
    pub lemma: Option<String>,
    /// Coarse part-of-speech tag (`Some("TOP")` for node `0`).
    pub ctag: Option<String>,
    /// Fine part-of-speech tag (`Some("TOP")` for node `0`).
    pub tag: Option<String>,
    /// Morphological features field.
    pub feats: Option<String>,
    /// Head token address (`None` for the virtual `TOP` node).
    pub head: Option<usize>,
    /// Dependency relation label to the head.
    pub rel: Option<String>,
    /// Outgoing dependent arcs grouped deterministically by relation label.
    pub deps: BTreeMap<String, Vec<usize>>,
}

impl DependencyNode {
    /// Create an empty node placeholder for `address`.
    pub fn new(address: usize) -> Self {
        Self {
            address,
            word: None,
            lemma: None,
            ctag: None,
            tag: None,
            feats: None,
            head: None,
            rel: None,
            deps: BTreeMap::new(),
        }
    }

    /// Create the virtual `TOP` root node at address `0`.
    pub fn top() -> Self {
        Self {
            address: 0,
            word: None,
            lemma: None,
            ctag: Some("TOP".to_string()),
            tag: Some("TOP".to_string()),
            feats: None,
            head: None,
            rel: None,
            deps: BTreeMap::new(),
        }
    }
}

// DD:DQ-37 — Represent extracted dependency triples `((head_word, head_tag), rel, (dep_word, dep_tag))`.
/// A directed dependency relation triple extracted by [`DependencyGraph::triples`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DependencyTriple {
    /// Head token word form.
    pub head_word: Option<String>,
    /// Head token coarse tag (`ctag`).
    pub head_tag: Option<String>,
    /// Dependency relation label on the dependent token.
    pub rel: Option<String>,
    /// Dependent token word form.
    pub dep_word: Option<String>,
    /// Dependent token coarse tag (`ctag`).
    pub dep_tag: Option<String>,
}

// DD:F-3 — Back DependencyGraph with BTreeMap<usize, DependencyNode> for complete determinism.
// DD:DQ-36 — Place pure DependencyGraph in layer-1 nltk-core to break corpus <-> parse cycles.
/// Deterministic dependency graph container storing labeled head-to-dependent arcs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DependencyGraph {
    nodes: BTreeMap<usize, DependencyNode>,
    root: Option<usize>,
    top_relation_label: String,
    max_depth: usize,
}

impl Default for DependencyGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl DependencyGraph {
    /// Construct an empty [`DependencyGraph`] initialized with the virtual `TOP` node at address `0`.
    pub fn new() -> Self {
        let mut nodes = BTreeMap::new();
        nodes.insert(0, DependencyNode::top());
        Self {
            nodes,
            root: None,
            top_relation_label: DEFAULT_TOP_RELATION_LABEL.to_string(),
            max_depth: DEFAULT_MAX_DEPGRAPH_DEPTH,
        }
    }

    // DD:DQ-37 — Parse 3-, 4-, 7-, and 10-column CoNLL / Malt-TAB inputs using default config.
    /// Parse a single dependency graph from CoNLL / Malt-TAB text using default [`ConllParseConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn from_conll(input: &str) -> Result<Self> {
        Self::from_conll_with_config(input, &ConllParseConfig::default())
    }

    // DD:DQ-37 — Support 3, 4, 7, and 10 column formats with deterministic node/arc wiring.
    // DD:DQ-38 — Permit loading cyclic graphs during parsing so contains_cycle() can diagnose them.
    /// Parse a single dependency graph from CoNLL / Malt-TAB text according to `config`.
    ///
    /// Accepts 3-, 4-, 7-, and 10-column tabular inputs. Cyclic head references are loaded so
    /// callers can inspect them with [`Self::contains_cycle`]; traversal methods [`Self::to_tree`]
    /// and [`Self::triples`] reject cycles without unbounded recursion.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn from_conll_with_config(input: &str, config: &ConllParseConfig) -> Result<Self> {
        let mut graph = Self::new();
        graph.top_relation_label = config.top_relation_label.clone();
        graph.max_depth = config.max_depth;

        let mut expected_cols: Option<usize> = None;
        let mut row_index = 0usize;

        for raw_line in input.lines() {
            let line = raw_line.trim_end();
            if line.is_empty() {
                continue;
            }
            if config.ignore_comments && line.starts_with('#') {
                continue;
            }
            row_index += 1;

            let cells: Vec<&str> = match &config.cell_separator {
                Some(sep) => line.split(sep.as_str()).collect(),
                None => line.split_whitespace().collect(),
            };

            let col_count = cells.len();
            match expected_cols {
                None => {
                    if !matches!(col_count, 3 | 4 | 7 | 10) {
                        return Err(NltkError::domain(
                            "dependency",
                            format!(
                                "number of CoNLL fields ({col_count}) not supported (expected 3, 4, 7, or 10)"
                            ),
                        ));
                    }
                    expected_cols = Some(col_count);
                }
                Some(expected) if expected != col_count => {
                    return Err(NltkError::domain(
                        "dependency",
                        format!(
                            "inconsistent CoNLL column count on row {row_index}: expected {expected}, found {col_count}"
                        ),
                    ));
                }
                Some(_) => {}
            }

            let (address, word, lemma, ctag, tag, feats, head_str, rel) = match col_count {
                3 => (
                    row_index, cells[0], cells[0], cells[1], cells[1], "", cells[2], "",
                ),
                4 => (
                    row_index, cells[0], cells[0], cells[1], cells[1], "", cells[2], cells[3],
                ),
                7 => {
                    let parsed_idx = cells[0].parse::<usize>().unwrap_or(row_index);
                    (
                        parsed_idx, cells[1], cells[2], cells[3], cells[3], "", cells[5], cells[6],
                    )
                }
                10 => {
                    let parsed_idx = cells[0].parse::<usize>().unwrap_or(row_index);
                    (
                        parsed_idx, cells[1], cells[2], cells[3], cells[4], cells[5], cells[6],
                        cells[7],
                    )
                }
                _ => {
                    return Err(NltkError::domain(
                        "dependency",
                        format!("unsupported CoNLL column count: {col_count}"),
                    ));
                }
            };

            if head_str == "_" {
                continue;
            }

            let head_raw = head_str.parse::<i64>().map_err(|_| {
                NltkError::domain(
                    "dependency",
                    format!("invalid integer head `{head_str}` on row {row_index}"),
                )
            })?;
            let adjusted_head = if config.zero_based {
                head_raw
                    .checked_add(1)
                    .ok_or_else(|| NltkError::domain("dependency", "head index overflowed i64"))?
            } else {
                head_raw
            };
            let head = usize::try_from(adjusted_head).map_err(|_| {
                NltkError::domain(
                    "dependency",
                    format!("negative head address `{adjusted_head}` on row {row_index}"),
                )
            })?;

            // Preserve any outgoing deps already registered on `address` by earlier rows.
            let node = graph
                .nodes
                .entry(address)
                .or_insert_with(|| DependencyNode::new(address));
            node.address = address;
            node.word = Some(word.to_string());
            node.lemma = Some(lemma.to_string());
            node.ctag = Some(ctag.to_string());
            node.tag = Some(tag.to_string());
            node.feats = Some(feats.to_string());
            node.head = Some(head);
            node.rel = Some(rel.to_string());

            let arc_rel = if col_count == 3 && head == 0 {
                config.top_relation_label.clone()
            } else {
                rel.to_string()
            };

            let head_node = graph
                .nodes
                .entry(head)
                .or_insert_with(|| DependencyNode::new(head));
            head_node.deps.entry(arc_rel).or_default().push(address);

            if graph.nodes.len() > config.max_nodes {
                return Err(NltkError::domain(
                    "dependency",
                    format!(
                        "dependency graph node count exceeded max_nodes ({})",
                        config.max_nodes
                    ),
                ));
            }
        }

        if let Some(top_node) = graph.nodes.get(&0)
            && let Some(root_deps) = top_node.deps.get(&config.top_relation_label)
            && let Some(&first_root) = root_deps.first()
        {
            graph.root = Some(first_root);
        }

        Ok(graph)
    }

    /// Override the maximum traversal depth used by [`Self::to_tree`] and [`Self::triples`].
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Insert `node` into the graph if its address is not already present (merging if empty).
    pub fn add_node(&mut self, node: DependencyNode) {
        self.nodes.insert(node.address, node);
    }

    /// Add a directed dependency arc from `head_address` to `mod_address` using the modifier's `rel`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn add_arc(&mut self, head_address: usize, mod_address: usize) -> Result<()> {
        let relation = self
            .nodes
            .get(&mod_address)
            .ok_or_else(|| {
                NltkError::domain(
                    "dependency",
                    format!("modifier node address {mod_address} does not exist"),
                )
            })?
            .rel
            .as_deref()
            .unwrap_or("")
            .to_string();

        let head_node = self.nodes.get_mut(&head_address).ok_or_else(|| {
            NltkError::domain(
                "dependency",
                format!("head node address {head_address} does not exist"),
            )
        })?;
        head_node
            .deps
            .entry(relation)
            .or_default()
            .push(mod_address);
        Ok(())
    }

    /// Look up a node by its address.
    pub fn get_by_address(&self, address: usize) -> Option<&DependencyNode> {
        self.nodes.get(&address)
    }

    /// Return `true` if a node exists at `address`.
    pub fn contains_address(&self, address: usize) -> bool {
        self.nodes.contains_key(&address)
    }

    /// Return the root token node (if any node depends on `TOP` via `top_relation_label`).
    pub fn root(&self) -> Option<&DependencyNode> {
        let addr = self.root?;
        self.nodes.get(&addr)
    }

    /// Return the address of the root token node, if present.
    pub fn root_address(&self) -> Option<usize> {
        self.root
    }

    /// Set or clear the root token node address.
    pub fn set_root(&mut self, address: Option<usize>) {
        self.root = address;
    }

    /// Borrow the deterministic map of all nodes (including virtual `TOP` at `0`).
    pub fn nodes(&self) -> &BTreeMap<usize, DependencyNode> {
        &self.nodes
    }

    /// Return the number of nodes in the graph (including virtual `TOP`).
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Return `true` if the graph contains no nodes.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Return the configured top relation label.
    pub fn top_relation_label(&self) -> &str {
        &self.top_relation_label
    }

    /// Return the count of dependent children of `address` whose address is strictly less than `address`.
    pub fn left_children(&self, address: usize) -> usize {
        let Some(node) = self.nodes.get(&address) else {
            return 0;
        };
        node.deps
            .values()
            .flatten()
            .filter(|&&dep| dep < address)
            .count()
    }

    /// Return the count of dependent children of `address` whose address is strictly greater than `address`.
    pub fn right_children(&self, address: usize) -> usize {
        let Some(node) = self.nodes.get(&address) else {
            return 0;
        };
        node.deps
            .values()
            .flatten()
            .filter(|&&dep| dep > address)
            .count()
    }

    fn dep_addresses(node: &DependencyNode) -> Vec<usize> {
        let mut deps: Vec<usize> = node.deps.values().flatten().copied().collect();
        deps.sort_unstable();
        deps
    }

    // DD:DQ-38 — Detect directed cycles iteratively in O(V + E) using 3-color DFS across all nodes.
    /// Detect whether the dependency graph contains any directed cycle.
    ///
    /// Runs an iterative three-color depth-first search across every node in $O(V + E)$ time,
    /// detecting self-loops, multi-node cycles, and disconnected cyclic components. Returns
    /// `Some(cycle_path)` listing the node addresses forming a directed cycle, or `None` if acyclic.
    pub fn contains_cycle(&self) -> Option<Vec<usize>> {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Color {
            White,
            Gray,
            Black,
        }

        let mut color: BTreeMap<usize, Color> = self
            .nodes
            .keys()
            .map(|&addr| (addr, Color::White))
            .collect();

        for &start in self.nodes.keys() {
            if color.get(&start).copied().unwrap_or(Color::White) != Color::White {
                continue;
            }
            color.insert(start, Color::Gray);
            let mut path = vec![start];
            let initial_deps = match self.nodes.get(&start) {
                Some(node) => Self::dep_addresses(node),
                None => Vec::new(),
            };
            let mut stack: Vec<(Vec<usize>, usize)> = vec![(initial_deps, 0)];

            while let Some((deps, idx)) = stack.last_mut() {
                if *idx < deps.len() {
                    let dep = deps[*idx];
                    *idx += 1;
                    if !self.nodes.contains_key(&dep) {
                        continue;
                    }
                    match color.get(&dep).copied().unwrap_or(Color::White) {
                        Color::Gray => {
                            if let Some(pos) = path.iter().position(|&n| n == dep) {
                                return Some(path[pos..].to_vec());
                            }
                            return Some(vec![dep]);
                        }
                        Color::White => {
                            color.insert(dep, Color::Gray);
                            path.push(dep);
                            let next_deps = match self.nodes.get(&dep) {
                                Some(node) => Self::dep_addresses(node),
                                None => Vec::new(),
                            };
                            stack.push((next_deps, 0));
                        }
                        Color::Black => {}
                    }
                } else {
                    stack.pop();
                    if let Some(done) = path.pop() {
                        color.insert(done, Color::Black);
                    }
                }
            }
        }

        None
    }

    // DD:DQ-29 — Report cycles, missing roots, and depth overflows as NltkError::Domain("dependency").
    // DD:DQ-37 — Convert a rooted acyclic DependencyGraph into an unlabeled nltk_core::tree::Tree.
    // DD:DQ-38 — Guard tree conversion with an active path set and max_depth to prevent recursion DoS.
    /// Convert the rooted dependency graph into a [`Tree`], omitting arc labels.
    ///
    /// Rejects rootless graphs, cycles reachable from the root, and trees deeper than `max_depth`
    /// with [`NltkError::Domain`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn to_tree(&self) -> Result<Tree<String, String>> {
        let root_addr = self
            .root
            .ok_or_else(|| NltkError::domain("dependency", "dependency graph has no root node"))?;
        let mut active_path = BTreeSet::new();
        self.build_subtree(root_addr, 0, &mut active_path)
    }

    fn build_subtree(
        &self,
        addr: usize,
        depth: usize,
        active_path: &mut BTreeSet<usize>,
    ) -> Result<Tree<String, String>> {
        if depth > self.max_depth {
            return Err(NltkError::domain(
                "dependency",
                format!(
                    "DependencyGraph::to_tree exceeded max_depth {}",
                    self.max_depth
                ),
            ));
        }
        if !active_path.insert(addr) {
            return Err(NltkError::domain(
                "dependency",
                format!("cycle detected in dependency graph at node address {addr}"),
            ));
        }

        let node = self.nodes.get(&addr).ok_or_else(|| {
            NltkError::domain(
                "dependency",
                format!("missing dependency node at address {addr}"),
            )
        })?;
        let word = node.word.as_deref().unwrap_or("").to_string();
        let deps = Self::dep_addresses(node);

        let mut children = Vec::with_capacity(deps.len());
        for dep_addr in deps {
            let dep_node = self.nodes.get(&dep_addr).ok_or_else(|| {
                NltkError::domain(
                    "dependency",
                    format!("missing dependent node at address {dep_addr}"),
                )
            })?;
            let dep_children = Self::dep_addresses(dep_node);
            if dep_children.is_empty() {
                if depth + 1 > self.max_depth {
                    active_path.remove(&addr);
                    return Err(NltkError::domain(
                        "dependency",
                        format!(
                            "DependencyGraph::to_tree exceeded max_depth {}",
                            self.max_depth
                        ),
                    ));
                }
                if active_path.contains(&dep_addr) {
                    active_path.remove(&addr);
                    return Err(NltkError::domain(
                        "dependency",
                        format!("cycle detected in dependency graph at node address {dep_addr}"),
                    ));
                }
                children.push(TreeNode::Leaf(
                    dep_node.word.as_deref().unwrap_or("").to_string(),
                ));
            } else {
                let sub = self.build_subtree(dep_addr, depth + 1, active_path)?;
                children.push(TreeNode::Node(sub));
            }
        }

        active_path.remove(&addr);
        Ok(Tree::new(word, children))
    }

    // DD:DQ-37 — Extract deterministic pre-order dependency triples starting from root.
    // DD:DQ-38 — Guard triple extraction against cycles and excessive depth without recursion DoS.
    /// Extract all [`DependencyTriple`] edges reachable from the root in deterministic pre-order.
    ///
    /// Rejects rootless graphs, cycles reachable from the root, and depths exceeding `max_depth`
    /// with [`NltkError::Domain`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn triples(&self) -> Result<Vec<DependencyTriple>> {
        let root_addr = self
            .root
            .ok_or_else(|| NltkError::domain("dependency", "dependency graph has no root node"))?;
        let mut out = Vec::new();
        let mut active_path = BTreeSet::new();
        self.collect_triples(root_addr, 0, &mut active_path, &mut out)?;
        Ok(out)
    }

    fn collect_triples(
        &self,
        addr: usize,
        depth: usize,
        active_path: &mut BTreeSet<usize>,
        out: &mut Vec<DependencyTriple>,
    ) -> Result<()> {
        if depth > self.max_depth {
            return Err(NltkError::domain(
                "dependency",
                format!(
                    "DependencyGraph::triples exceeded max_depth {}",
                    self.max_depth
                ),
            ));
        }
        if !active_path.insert(addr) {
            return Err(NltkError::domain(
                "dependency",
                format!("cycle detected in dependency graph at node address {addr}"),
            ));
        }

        let node = self.nodes.get(&addr).ok_or_else(|| {
            NltkError::domain(
                "dependency",
                format!("missing dependency node at address {addr}"),
            )
        })?;

        for dep_addr in Self::dep_addresses(node) {
            let dep = self.nodes.get(&dep_addr).ok_or_else(|| {
                NltkError::domain(
                    "dependency",
                    format!("missing dependent node at address {dep_addr}"),
                )
            })?;
            out.push(DependencyTriple {
                head_word: node.word.clone(),
                head_tag: node.ctag.clone(),
                rel: dep.rel.clone(),
                dep_word: dep.word.clone(),
                dep_tag: dep.ctag.clone(),
            });
            self.collect_triples(dep_addr, depth + 1, active_path, out)?;
        }

        active_path.remove(&addr);
        Ok(())
    }

    // DD:DQ-37 — Serialize DependencyGraph to 3-, 4-, or 10-column CoNLL with CWE-93 field checks.
    /// Render the dependency graph in 3-, 4-, or 10-column CoNLL format.
    ///
    /// Rejects fields containing tabs, line breaks, NUL bytes, or other control characters to
    /// prevent CoNLL column/row injection (CWE-93).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn to_conll(&self, style: ConllStyle) -> Result<String> {
        let mut out = String::new();
        for (&addr, node) in &self.nodes {
            if node.tag.as_deref() == Some("TOP") {
                continue;
            }
            let word = validate_conll_field(addr, "word", node.word.as_deref().unwrap_or("None"))?;
            let tag = validate_conll_field(addr, "tag", node.tag.as_deref().unwrap_or("None"))?;
            let head_text = match node.head {
                Some(h) => h.to_string(),
                None => "None".to_string(),
            };
            let head = validate_conll_field(addr, "head", &head_text)?;

            match style {
                ConllStyle::ThreeColumn => {
                    out.push_str(&format!("{word}\t{tag}\t{head}\n"));
                }
                ConllStyle::FourColumn => {
                    let rel =
                        validate_conll_field(addr, "rel", node.rel.as_deref().unwrap_or("None"))?;
                    out.push_str(&format!("{word}\t{tag}\t{head}\t{rel}\n"));
                }
                ConllStyle::TenColumn => {
                    let lemma = validate_conll_field(
                        addr,
                        "lemma",
                        node.lemma.as_deref().unwrap_or("None"),
                    )?;
                    let ctag =
                        validate_conll_field(addr, "ctag", node.ctag.as_deref().unwrap_or("None"))?;
                    let feats = validate_conll_field(
                        addr,
                        "feats",
                        node.feats.as_deref().unwrap_or("None"),
                    )?;
                    let rel =
                        validate_conll_field(addr, "rel", node.rel.as_deref().unwrap_or("None"))?;
                    out.push_str(&format!(
                        "{addr}\t{word}\t{lemma}\t{ctag}\t{tag}\t{feats}\t{head}\t{rel}\t_\t_\n"
                    ));
                }
            }
        }
        Ok(out)
    }

    // DD:DQ-37 — Emit pure Graphviz DOT text with CWE-116 escaping and zero external binary calls.
    // DD:rej:gui-and-plotting — Return DOT string directly without invoking external dot renderers.
    /// Render the dependency graph as a pure Graphviz DOT digraph string.
    ///
    /// Rejects NUL bytes inside labels and escapes `\`, `"`, `\n`, and `\r` (CWE-116).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn to_dot(&self) -> Result<String> {
        let mut out = String::from("digraph G{\nedge [dir=forward]\nnode [shape=plaintext]\n");
        for (&addr, node) in &self.nodes {
            let word_raw = node.word.as_deref().unwrap_or("None");
            let word = escape_dot_label(word_raw)?;
            out.push_str(&format!("\n{addr} [label=\"{addr} ({word})\"]"));
            for (rel, deps) in &node.deps {
                let escaped_rel = escape_dot_label(rel)?;
                for &dep in deps {
                    out.push_str(&format!("\n{addr} -> {dep} [label=\"{escaped_rel}\"]"));
                }
            }
        }
        out.push_str("\n}");
        Ok(out)
    }
}

impl fmt::Display for DependencyGraph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<DependencyGraph with {} nodes>", self.nodes.len())
    }
}

fn validate_conll_field<'a>(address: usize, name: &str, value: &'a str) -> Result<&'a str> {
    if value
        .chars()
        .any(|c| c == '\t' || c == '\n' || c == '\r' || c == '\0' || c.is_control())
    {
        return Err(NltkError::domain(
            "dependency",
            format!(
                "CoNLL field `{name}` on node {address} contains a forbidden control or delimiter character"
            ),
        ));
    }
    Ok(value)
}

fn escape_dot_label(text: &str) -> Result<String> {
    if text.contains('\0') {
        return Err(NltkError::domain(
            "dependency",
            "DOT label must not contain NUL bytes",
        ));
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

#[cfg(test)]
mod tests {
    use super::*;

    const TREEBANK_DATA: &str = "\
Pierre  NNP     2       NMOD
Vinken  NNP     8       SUB
,       ,       2       P
61      CD      5       NMOD
years   NNS     6       AMOD
old     JJ      2       NMOD
,       ,       2       P
will    MD      0       ROOT
join    VB      8       VC
the     DT      11      NMOD
board   NN      9       OBJ
as      IN      9       VMOD
a       DT      15      NMOD
nonexecutive    JJ      15      NMOD
director        NN      12      PMOD
Nov.    NNP     9       VMOD
29      CD      16      NMOD
.       .       9       VMOD
";

    fn assert_send_sync_static<T: Send + Sync + 'static>() {}

    #[test]
    fn dependency_types_are_send_sync_static() {
        assert_send_sync_static::<DependencyGraph>();
        assert_send_sync_static::<DependencyNode>();
        assert_send_sync_static::<DependencyTriple>();
        assert_send_sync_static::<ConllParseConfig>();
        assert_send_sync_static::<ConllStyle>();
    }

    #[test]
    fn treebank_conll4_tree_and_triples_golden_parity() {
        // Golden parity against nltk/test/dependency.doctest.
        let dg = DependencyGraph::from_conll(TREEBANK_DATA).unwrap();
        assert_eq!(dg.contains_cycle(), None);
        assert_eq!(dg.root_address(), Some(8));

        let tree = dg.to_tree().unwrap();
        assert_eq!(
            tree.pformat(),
            "(will\n  (Vinken Pierre , (old (years 61)) ,)\n  (join (board the) (as (director a nonexecutive)) (Nov. 29) .))"
        );

        let triples = dg.triples().unwrap();
        assert_eq!(triples.len(), 17);
        let rendered: Vec<String> = triples
            .iter()
            .map(|t| {
                format!(
                    "({}, {}), {}, ({}, {})",
                    t.head_word.as_deref().unwrap_or(""),
                    t.head_tag.as_deref().unwrap_or(""),
                    t.rel.as_deref().unwrap_or(""),
                    t.dep_word.as_deref().unwrap_or(""),
                    t.dep_tag.as_deref().unwrap_or(""),
                )
            })
            .collect();
        assert_eq!(
            rendered,
            vec![
                "(will, MD), SUB, (Vinken, NNP)",
                "(Vinken, NNP), NMOD, (Pierre, NNP)",
                "(Vinken, NNP), P, (,, ,)",
                "(Vinken, NNP), NMOD, (old, JJ)",
                "(old, JJ), AMOD, (years, NNS)",
                "(years, NNS), NMOD, (61, CD)",
                "(Vinken, NNP), P, (,, ,)",
                "(will, MD), VC, (join, VB)",
                "(join, VB), OBJ, (board, NN)",
                "(board, NN), NMOD, (the, DT)",
                "(join, VB), VMOD, (as, IN)",
                "(as, IN), PMOD, (director, NN)",
                "(director, NN), NMOD, (a, DT)",
                "(director, NN), NMOD, (nonexecutive, JJ)",
                "(join, VB), VMOD, (Nov., NNP)",
                "(Nov., NNP), NMOD, (29, CD)",
                "(join, VB), VMOD, (., .)",
            ]
        );
    }

    #[test]
    fn conll_3_7_10_zero_based_and_roundtrip_golden_parity() {
        // 3-column to_dot parity from nltk/parse/dependencygraph.py docstring.
        let dg3 = DependencyGraph::from_conll("John N 2\nloves V 0\nMary N 2").unwrap();
        let expected_dot = "\
digraph G{
edge [dir=forward]
node [shape=plaintext]

0 [label=\"0 (None)\"]
0 -> 2 [label=\"ROOT\"]
1 [label=\"1 (John)\"]
2 [label=\"2 (loves)\"]
2 -> 1 [label=\"\"]
2 -> 3 [label=\"\"]
3 [label=\"3 (Mary)\"]
}";
        assert_eq!(dg3.to_dot().unwrap(), expected_dot);
        assert_eq!(
            dg3.to_conll(ConllStyle::ThreeColumn).unwrap(),
            "John\tN\t2\nloves\tV\t0\nMary\tN\t2\n"
        );

        // 10-column with top_relation_label="null" from nltk/test/dependency.doctest.
        let conll10 = "\
1\tI\t_\tNN\tNN\t_\t2\tnn\t_\t_
2\tshot\t_\tNN\tNN\t_\t0\tnull\t_\t_
3\tan\t_\tAT\tAT\t_\t2\tdep\t_\t_
4\telephant\t_\tNN\tNN\t_\t7\tnn\t_\t_
5\tin\t_\tNN\tNN\t_\t7\tnn\t_\t_
6\tmy\t_\tNN\tNN\t_\t7\tnn\t_\t_
7\tpajamas\t_\tNNS\tNNS\t_\t3\tdobj\t_\t_
";
        let dg10 = DependencyGraph::from_conll_with_config(
            conll10,
            &ConllParseConfig::default().with_top_relation_label("null"),
        )
        .unwrap();
        assert_eq!(dg10.len(), 8);
        assert_eq!(dg10.root_address(), Some(2));
        assert_eq!(dg10.root().unwrap().word.as_deref(), Some("shot"));
        assert_eq!(dg10.to_conll(ConllStyle::TenColumn).unwrap(), conll10);

        // 7-column CoNLL input support.
        let conll7 = "1\tcat\tcat\tNN\t_\t2\tsubj\n2\tsat\tsit\tVBD\t_\t0\tROOT\n";
        let dg7 = DependencyGraph::from_conll(conll7).unwrap();
        assert_eq!(dg7.root_address(), Some(2));
        assert_eq!(dg7.to_tree().unwrap().pformat(), "(sat cat)");

        // Zero-based indexing (zpar_data from nltk/test/dependency.doctest).
        let zpar = "John\tN\t1\tSUB\nloves\tV\t-1\tROOT\nMary\tN\t1\tOBJ\n";
        let zdg = DependencyGraph::from_conll_with_config(
            zpar,
            &ConllParseConfig::default().with_zero_based(true),
        )
        .unwrap();
        assert_eq!(zdg.root_address(), Some(2));
        assert_eq!(zdg.to_tree().unwrap().pformat(), "(loves John Mary)");

        // Optional CoNLL-U comment skipping.
        let commented = "# sent_id = 1\nJohn\tN\t2\tSUB\nloves\tV\t0\tROOT\n";
        assert!(DependencyGraph::from_conll(commented).is_err());
        let dg_comment = DependencyGraph::from_conll_with_config(
            commented,
            &ConllParseConfig::default().with_ignore_comments(true),
        )
        .unwrap();
        assert_eq!(dg_comment.root_address(), Some(2));
    }

    #[test]
    fn cycle_attack_regression_suite() {
        // Parity with nltk/test/unit/test_attack_depgraph_cycle.py.
        // 1) 2-node cycle parsed from CoNLL: loads cleanly, detected by contains_cycle.
        let two_cycle = DependencyGraph::from_conll("w1\tX\t2\tdep\nw2\tX\t1\tdep\n").unwrap();
        let cycle = two_cycle.contains_cycle().unwrap();
        let cycle_set: BTreeSet<usize> = cycle.into_iter().collect();
        assert_eq!(cycle_set, BTreeSet::from([1, 2]));
        assert!(matches!(
            two_cycle.to_tree(),
            Err(NltkError::Domain {
                module: "dependency",
                ..
            })
        ));
        assert!(matches!(
            two_cycle.triples(),
            Err(NltkError::Domain {
                module: "dependency",
                ..
            })
        ));

        // 2) Self-loop at node 1.
        let self_loop = DependencyGraph::from_conll("w1\tX\t1\tdep\n").unwrap();
        assert_eq!(self_loop.contains_cycle(), Some(vec![1]));

        // 3) Rooted graph containing a cycle reachable from root: to_tree & triples block safely.
        let mut rooted_cycle =
            DependencyGraph::from_conll("a\tX\t0\tROOT\nb\tX\t1\tdep\n").unwrap();
        rooted_cycle.add_arc(2, 1).unwrap();
        assert!(rooted_cycle.contains_cycle().is_some());
        assert!(matches!(
            rooted_cycle.to_tree(),
            Err(NltkError::Domain {
                module: "dependency",
                ..
            })
        ));
        assert!(matches!(
            rooted_cycle.triples(),
            Err(NltkError::Domain {
                module: "dependency",
                ..
            })
        ));

        // 4) Disconnected cycle alongside an acyclic rooted component.
        let disconnected = DependencyGraph::from_conll(
            "root\tV\t0\tROOT\nchild\tN\t1\tobj\nc1\tN\t4\tdep\nc2\tN\t3\tdep\n",
        )
        .unwrap();
        let disc_cycle = disconnected.contains_cycle().unwrap();
        let disc_set: BTreeSet<usize> = disc_cycle.into_iter().collect();
        assert_eq!(disc_set, BTreeSet::from([3, 4]));

        // 5) Acyclic chain returns None and obeys max_depth.
        let chain = (1..=8)
            .map(|i| {
                if i == 1 {
                    "w1\tX\t0\tROOT".to_string()
                } else {
                    format!("w{i}\tX\t{}\tdep", i - 1)
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        let acyclic = DependencyGraph::from_conll(&chain).unwrap();
        assert_eq!(acyclic.contains_cycle(), None);
        assert!(acyclic.to_tree().is_ok());

        let shallow = acyclic.with_max_depth(3);
        assert!(matches!(
            shallow.to_tree(),
            Err(NltkError::Domain {
                module: "dependency",
                ..
            })
        ));
        assert!(matches!(
            shallow.triples(),
            Err(NltkError::Domain {
                module: "dependency",
                ..
            })
        ));
    }

    #[test]
    fn conll_and_dot_injection_hardening() {
        // CWE-93: control characters in CoNLL output rejected.
        let mut dg = DependencyGraph::from_conll("ok\tN\t0\tROOT\n").unwrap();
        let mut bad_node = DependencyNode::new(2);
        bad_node.word = Some("evil\tcol".to_string());
        bad_node.tag = Some("N".to_string());
        bad_node.head = Some(1);
        bad_node.rel = Some("dep".to_string());
        dg.add_node(bad_node);
        assert!(matches!(
            dg.to_conll(ConllStyle::FourColumn),
            Err(NltkError::Domain {
                module: "dependency",
                ..
            })
        ));

        // CWE-116: DOT label escaping and NUL byte rejection.
        let mut quote_dg = DependencyGraph::from_conll("say\"hi\"\tN\t0\tROOT\n").unwrap();
        let dot = quote_dg.to_dot().unwrap();
        assert!(dot.contains("1 (say\\\"hi\\\")"));

        let mut nul_node = DependencyNode::new(2);
        nul_node.word = Some("bad\0word".to_string());
        nul_node.tag = Some("N".to_string());
        nul_node.head = Some(1);
        nul_node.rel = Some("dep".to_string());
        quote_dg.add_node(nul_node);
        assert!(matches!(
            quote_dg.to_dot(),
            Err(NltkError::Domain {
                module: "dependency",
                ..
            })
        ));
    }
}
