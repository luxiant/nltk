//! Lexical Functional Grammar (`FStructure`) conversion to/from [`DependencyGraph`] and
//! Glue Semantics formula lists.

use std::collections::BTreeMap;
use std::fmt;

use nltk_resf_core::dependency::{DependencyGraph, DependencyNode};
use nltk_resf_infra::{NltkError, Result};

use crate::sem::glue::{GlueDict, GlueFormula};

// DD:DQ-139 — Eliminate global counters in FStructure label assignment via local counter state.
// DD:DQ-144 — Provide pure-Rust LFG FStructure conversion and pretty formatting.

fn sem_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("sem", msg)
}

/// Entry stored under a lowercase feature key in an LFG [`FStructure`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub enum FStructValue {
    /// Nested functional structure.
    SubStruct(FStructure),
    /// Atomic `(word, tag)` pair (e.g., specifier or tense value).
    Atom(String, String),
    /// List of sub-structures.
    List(Vec<FStructure>),
}

/// Lexical Functional Grammar functional structure (`FStructure`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Default)]
pub struct FStructure {
    /// Optional alphabetical label (e.g. `"f"`, `"g"`).
    pub label: Option<String>,
    /// Optional predicate `(word, tag)` pair.
    pub pred: Option<(String, String)>,
    /// Lowercase feature keys mapped deterministically to ordered value lists.
    pub features: BTreeMap<String, Vec<FStructValue>>,
}

impl FStructure {
    /// Create an empty [`FStructure`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Append `item` under lowercase `key`, creating the list if absent.
    pub fn safe_append(&mut self, key: &str, item: FStructValue) {
        self.features
            .entry(key.to_lowercase())
            .or_default()
            .push(item);
    }

    /// Look up values under lowercase `key`.
    pub fn get(&self, key: &str) -> Option<&[FStructValue]> {
        self.features.get(&key.to_lowercase()).map(Vec::as_slice)
    }

    /// Return `true` if lowercase `key` is present.
    pub fn contains_key(&self, key: &str) -> bool {
        self.features.contains_key(&key.to_lowercase())
    }

    /// Convert a [`DependencyGraph`] into an [`FStructure`] starting from its root node.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn read_depgraph(depgraph: &DependencyGraph) -> Result<Self> {
        let Some(root) = depgraph.root() else {
            return Err(sem_err("dependency graph has no root node"));
        };
        let mut counter = 0usize;
        match read_depgraph_node(root, depgraph, &mut counter)? {
            FStructValue::SubStruct(fs) => Ok(fs),
            other => Err(sem_err(format!(
                "root dependency node produced non-FStructure value {other:?}"
            ))),
        }
    }

    /// Convert this [`FStructure`] back into a [`DependencyGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn to_depgraph(&self) -> Result<DependencyGraph> {
        let mut graph = DependencyGraph::new();
        let mut next_addr = 1usize;
        self.write_to_depgraph(&mut graph, &mut next_addr, 0, "ROOT")?;

        // Populate `deps` map on all head nodes from child `head` pointers.
        let child_links: Vec<(usize, usize)> = graph
            .nodes()
            .values()
            .filter(|n| n.address != 0)
            .filter_map(|n| n.head.map(|h| (h, n.address)))
            .collect();
        for (head, child) in child_links {
            graph.add_arc(head, child)?;
        }
        if graph.contains_address(1) {
            graph.set_root(Some(1));
        }
        Ok(graph)
    }

    /// Convert this [`FStructure`] into a [`GlueFormula`] list via [`Self::to_depgraph`] and `glue_dict`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn to_glueformula_list(&self, glue_dict: &GlueDict) -> Result<Vec<GlueFormula>> {
        let dg = self.to_depgraph()?;
        glue_dict.to_glueformula_list(&dg)
    }

    /// Format this [`FStructure`] as an indented multi-line LFG matrix.
    pub fn pretty_format(&self, indent: usize) -> String {
        let mut accum = match &self.label {
            Some(lbl) => format!("{lbl}:["),
            None => "[".to_string(),
        };
        if let Some((word, _)) = &self.pred {
            accum.push_str(&format!("pred '{word}'"));
        }
        let label_len = self.label.as_ref().map_or(0, String::len);
        let pad = " ".repeat(indent);
        for (feature, items) in &self.features {
            for item in items {
                match item {
                    FStructValue::SubStruct(sub) => {
                        let next_indent = indent + feature.len() + 3 + label_len;
                        accum.push_str(&format!(
                            "\n{pad}{feature} {}",
                            sub.pretty_format(next_indent)
                        ));
                    }
                    FStructValue::Atom(word, _) => {
                        accum.push_str(&format!("\n{pad}{feature} '{word}'"));
                    }
                    FStructValue::List(list) => {
                        let join_pad = format!("\n{}", " ".repeat(indent + feature.len() + 2));
                        let formatted: Vec<String> =
                            list.iter().map(|fs| fs.pretty_format(indent + 3)).collect();
                        accum.push_str(&format!(
                            "\n{pad}{feature} {{{}}}",
                            formatted.join(&join_pad)
                        ));
                    }
                }
            }
        }
        accum.push(']');
        accum
    }

    fn write_to_depgraph(
        &self,
        graph: &mut DependencyGraph,
        next_addr: &mut usize,
        head: usize,
        rel: &str,
    ) -> Result<()> {
        let Some((word, tag)) = &self.pred else {
            return Err(sem_err(
                "cannot convert FStructure without pred to DependencyGraph",
            ));
        };
        let index = *next_addr;
        *next_addr += 1;
        let mut node = DependencyNode::new(index);
        node.word = Some(word.clone());
        node.tag = Some(tag.clone());
        node.ctag = Some(tag.clone());
        node.head = Some(head);
        node.rel = Some(rel.to_string());
        graph.add_node(node);

        for (feature, items) in &self.features {
            let mut sorted_items = items.clone();
            sorted_items.sort();
            for item in sorted_items {
                match item {
                    FStructValue::SubStruct(sub) => {
                        sub.write_to_depgraph(graph, next_addr, index, feature)?;
                    }
                    FStructValue::Atom(w, t) => {
                        let child_addr = *next_addr;
                        *next_addr += 1;
                        let mut child = DependencyNode::new(child_addr);
                        child.word = Some(w);
                        child.tag = Some(t.clone());
                        child.ctag = Some(t);
                        child.head = Some(index);
                        child.rel = Some(feature.clone());
                        graph.add_node(child);
                    }
                    FStructValue::List(list) => {
                        for sub in list {
                            sub.write_to_depgraph(graph, next_addr, index, feature)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl fmt::Display for FStructure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.pretty_format(3))
    }
}

fn read_depgraph_node(
    node: &DependencyNode,
    depgraph: &DependencyGraph,
    counter: &mut usize,
) -> Result<FStructValue> {
    let rel_lower = node.rel.as_deref().unwrap_or("").to_lowercase();
    let word = node.word.clone().unwrap_or_default();
    let tag = node.tag.clone().unwrap_or_default();

    if rel_lower == "spec" || rel_lower == "punct" {
        return Ok(FStructValue::Atom(word, tag));
    }

    *counter += 1;
    let mut fstruct = FStructure::new();
    fstruct.label = Some(make_label(*counter));

    if tag.starts_with("VB") {
        if tag.as_bytes().get(2) == Some(&b'D') {
            fstruct.safe_append(
                "tense",
                FStructValue::Atom("PAST".to_string(), "tense".to_string()),
            );
        }
        fstruct.pred = Some((word, tag[..2].to_string()));
    } else {
        fstruct.pred = Some((word, tag));
    }

    for dep_indices in node.deps.values() {
        for &idx in dep_indices {
            if let Some(child) = depgraph.get_by_address(idx) {
                let child_rel = child.rel.as_deref().unwrap_or("");
                let val = read_depgraph_node(child, depgraph, counter)?;
                fstruct.safe_append(child_rel, val);
            }
        }
    }

    Ok(FStructValue::SubStruct(fstruct))
}

pub(crate) fn make_label(value: usize) -> String {
    const LETTERS: [char; 26] = [
        'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w',
        'x', 'y', 'z', 'a', 'b', 'c', 'd', 'e',
    ];
    let idx = value.saturating_sub(1) % 26;
    let num = value / 26;
    if num > 0 {
        format!("{}{num}", LETTERS[idx])
    } else {
        LETTERS[idx].to_string()
    }
}
