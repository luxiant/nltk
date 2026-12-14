//! Distance metrics (`euclidean_distance`, `cosine_distance`, `DistanceMetric`) and
//! value-owned hierarchical [`Dendrogram`].

use std::fmt;
use std::sync::Arc;

use nltk_resf_infra::{NltkError, Result};

use super::api::validate_finite_slice;

// DD:DQ-96 — Implement pure safe Rust euclidean_distance with dimension and finiteness checks.
/// Return the Euclidean distance $\|u - v\|_2$ between two equally sized finite vectors.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur, or propagates underlying [`NltkError`]
/// failures.
pub fn euclidean_distance(u: &[f64], v: &[f64]) -> Result<f64> {
    if u.is_empty() || u.len() != v.len() {
        return Err(NltkError::invalid_argument(
            "u, v",
            "vectors must be non-empty and share the same dimensionality",
        ));
    }
    validate_finite_slice(u, "u")?;
    validate_finite_slice(v, "v")?;
    let mut sum_sq = 0.0_f64;
    for (&a, &b) in u.iter().zip(v.iter()) {
        let diff = a - b;
        sum_sq += diff * diff;
    }
    let dist = sum_sq.sqrt();
    if !dist.is_finite() {
        return Err(NltkError::domain(
            "cluster",
            "euclidean_distance overflowed to a non-finite value",
        ));
    }
    Ok(dist)
}

// DD:DQ-96 — Implement pure safe Rust cosine_distance rejecting zero vectors cleanly.
/// Return the cosine distance $1 - \frac{u \cdot v}{\|u\|_2 \|v\|_2}$ between two finite non-zero vectors.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur, or propagates underlying [`NltkError`]
/// failures.
pub fn cosine_distance(u: &[f64], v: &[f64]) -> Result<f64> {
    if u.is_empty() || u.len() != v.len() {
        return Err(NltkError::invalid_argument(
            "u, v",
            "vectors must be non-empty and share the same dimensionality",
        ));
    }
    validate_finite_slice(u, "u")?;
    validate_finite_slice(v, "v")?;
    let mut dot = 0.0_f64;
    let mut norm_u_sq = 0.0_f64;
    let mut norm_v_sq = 0.0_f64;
    for (&a, &b) in u.iter().zip(v.iter()) {
        dot += a * b;
        norm_u_sq += a * a;
        norm_v_sq += b * b;
    }
    let denom = norm_u_sq.sqrt() * norm_v_sq.sqrt();
    if !denom.is_finite() || denom == 0.0 {
        return Err(NltkError::domain(
            "cluster",
            "cosine_distance is undefined for zero-norm vectors",
        ));
    }
    let cosine = (dot / denom).clamp(-1.0, 1.0);
    Ok(1.0 - cosine)
}

// DD:DQ-16 — Mark extensible public enums as #[non_exhaustive].
// DD:DQ-96 — Provide DistanceMetric enum alongside custom distance closure support.
/// Built-in vector distance metrics for clustering algorithms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DistanceMetric {
    /// Euclidean ($L_2$) distance.
    Euclidean,
    /// Cosine distance (`1 - cosine_similarity`).
    Cosine,
}

impl DistanceMetric {
    /// Evaluate this distance metric between vectors `u` and `v`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn distance(self, u: &[f64], v: &[f64]) -> Result<f64> {
        match self {
            Self::Euclidean => euclidean_distance(u, v),
            Self::Cosine => cosine_distance(u, v),
        }
    }
}

pub(crate) type CustomDistanceFn = Arc<dyn Fn(&[f64], &[f64]) -> Result<f64> + Send + Sync>;

/// Thread-safe distance evaluator supporting built-in [`DistanceMetric`] or custom closures.
#[derive(Clone)]
pub(crate) enum DistanceEvaluator {
    Metric(DistanceMetric),
    Custom(CustomDistanceFn),
}

impl fmt::Debug for DistanceEvaluator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Metric(m) => f.debug_tuple("Metric").field(m).finish(),
            Self::Custom(_) => f.write_str("Custom(<closure>)"),
        }
    }
}

impl DistanceEvaluator {
    pub(crate) fn distance(&self, u: &[f64], v: &[f64]) -> Result<f64> {
        let d = match self {
            Self::Metric(m) => m.distance(u, v)?,
            Self::Custom(func) => func(u, v)?,
        };
        if !d.is_finite() {
            return Err(NltkError::domain(
                "cluster",
                "distance function returned a non-finite value",
            ));
        }
        Ok(d)
    }
}

/// Value-owned tree node of a [`Dendrogram`].
#[derive(Debug, Clone, PartialEq)]
enum DendrogramNode {
    Leaf {
        leaf_index: usize,
        vector: Vec<f64>,
    },
    Internal {
        merge_order: usize,
        children: Vec<DendrogramNode>,
    },
}

impl DendrogramNode {
    fn priority(&self) -> usize {
        match self {
            Self::Leaf { .. } => 0,
            Self::Internal { merge_order, .. } => *merge_order,
        }
    }

    fn leftmost_leaf_index(&self) -> usize {
        match self {
            Self::Leaf { leaf_index, .. } => *leaf_index,
            Self::Internal { children, .. } => children
                .first()
                .map_or(0, DendrogramNode::leftmost_leaf_index),
        }
    }

    fn collect_leaves(&self, out: &mut Vec<Vec<f64>>) {
        match self {
            Self::Leaf { vector, .. } => out.push(vector.clone()),
            Self::Internal { children, .. } => {
                for child in children {
                    child.collect_leaves(out);
                }
            }
        }
    }

    fn collect_leaf_indices(&self, out: &mut Vec<usize>) {
        match self {
            Self::Leaf { leaf_index, .. } => out.push(*leaf_index),
            Self::Internal { children, .. } => {
                for child in children {
                    child.collect_leaf_indices(out);
                }
            }
        }
    }
}

// DD:DQ-96 — Provide Send + Sync value-owned Dendrogram with groups() and ASCII format_ascii().
// DD:rej:gui-and-plotting — Render dendrograms strictly as deterministic ASCII text without GUI.
/// Value-owned hierarchical clustering dendrogram recording the sequence of cluster merges.
#[derive(Debug, Clone, PartialEq)]
pub struct Dendrogram {
    items: Vec<DendrogramNode>,
    original_leaves: Vec<Vec<f64>>,
    next_merge_order: usize,
}

impl Dendrogram {
    /// Construct a new [`Dendrogram`] initialized with singleton leaf vectors.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(items: Vec<Vec<f64>>) -> Result<Self> {
        if items.is_empty() {
            return Err(NltkError::invalid_argument(
                "items",
                "Dendrogram requires at least one leaf item",
            ));
        }
        let nodes = items
            .iter()
            .enumerate()
            .map(|(leaf_index, vector)| DendrogramNode::Leaf {
                leaf_index,
                vector: vector.clone(),
            })
            .collect();
        Ok(Self {
            items: nodes,
            original_leaves: items,
            next_merge_order: 1,
        })
    }

    /// Return the total number of original leaves in this dendrogram.
    pub fn len(&self) -> usize {
        self.original_leaves.len()
    }

    /// Return `true` if the dendrogram has no leaves.
    pub fn is_empty(&self) -> bool {
        self.original_leaves.is_empty()
    }

    /// Merge the current top-level nodes at `indices` (must contain at least two distinct valid
    /// indices; merged node replaces `indices[0]` and remaining indices are removed).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn merge(&mut self, indices: &[usize]) -> Result<()> {
        if indices.len() < 2 {
            return Err(NltkError::invalid_argument(
                "indices",
                "Dendrogram::merge requires at least two indices",
            ));
        }
        for &idx in indices {
            if idx >= self.items.len() {
                return Err(NltkError::invalid_argument(
                    "indices",
                    format!(
                        "merge index {idx} out of bounds for {} active nodes",
                        self.items.len()
                    ),
                ));
            }
        }

        let mut children = Vec::with_capacity(indices.len());
        for &idx in indices {
            children.push(self.items[idx].clone());
        }
        let merged = DendrogramNode::Internal {
            merge_order: self.next_merge_order,
            children,
        };
        self.next_merge_order += 1;

        let target = indices[0];
        self.items[target] = merged;
        let mut to_remove: Vec<usize> = indices[1..].to_vec();
        to_remove.sort_unstable();
        to_remove.dedup();
        if to_remove.len() != indices.len() - 1 || to_remove.contains(&target) {
            return Err(NltkError::invalid_argument(
                "indices",
                "Dendrogram::merge indices must be distinct",
            ));
        }
        for idx in to_remove.into_iter().rev() {
            self.items.remove(idx);
        }
        Ok(())
    }

    fn root_node(&self) -> DendrogramNode {
        if self.items.len() > 1 {
            DendrogramNode::Internal {
                merge_order: self.next_merge_order,
                children: self.items.clone(),
            }
        } else {
            self.items[0].clone()
        }
    }

    fn cut_nodes(&self, n: usize) -> Result<Vec<DendrogramNode>> {
        if n == 0 {
            return Err(NltkError::invalid_argument(
                "n",
                "number of dendrogram groups must be at least 1",
            ));
        }
        let root = self.root_node();
        let mut queue: Vec<(usize, usize, DendrogramNode)> =
            vec![(root.priority(), root.leftmost_leaf_index(), root)];

        while queue.len() < n {
            let Some((prio, leaf_idx, node)) = queue.pop() else {
                break;
            };
            match node {
                DendrogramNode::Leaf { .. } => {
                    queue.push((prio, leaf_idx, node));
                    break;
                }
                DendrogramNode::Internal { children, .. } => {
                    for child in children {
                        queue.push((child.priority(), child.leftmost_leaf_index(), child));
                    }
                    // Earliest merges at the front, latest merges at the end (popped next).
                    queue.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                }
            }
        }

        Ok(queue.into_iter().map(|(_, _, node)| node).collect())
    }

    /// Return the `n` groups of leaf vectors produced by cutting the dendrogram at depth `n`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn groups(&self, n: usize) -> Result<Vec<Vec<Vec<f64>>>> {
        let nodes = self.cut_nodes(n)?;
        let mut out = Vec::with_capacity(nodes.len());
        for node in nodes {
            let mut leaves = Vec::new();
            node.collect_leaves(&mut leaves);
            out.push(leaves);
        }
        Ok(out)
    }

    /// Return the `n` groups of original leaf indices produced by cutting the dendrogram at depth `n`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn group_indices(&self, n: usize) -> Result<Vec<Vec<usize>>> {
        let nodes = self.cut_nodes(n)?;
        let mut out = Vec::with_capacity(nodes.len());
        for node in nodes {
            let mut indices = Vec::new();
            node.collect_leaf_indices(&mut indices);
            out.push(indices);
        }
        Ok(out)
    }

    /// Render the dendrogram as a deterministic ASCII diagram matching upstream `Dendrogram.show()`.
    pub fn format_ascii(&self, leaf_labels: Option<&[String]>) -> String {
        let n_leaves = self.original_leaves.len();
        let last_row: Vec<String> = match leaf_labels {
            Some(labels) if labels.len() == n_leaves => labels.to_vec(),
            _ => (0..n_leaves).map(|i| i.to_string()).collect(),
        };

        let width = last_row
            .iter()
            .map(|s| s.chars().count())
            .max()
            .unwrap_or(1)
            + 1;
        let lhalf = width / 2;
        let rhalf = width.saturating_sub(lhalf + 1);
        let fmt_cell = |centre: char, left: char, right: char| -> String {
            let mut s = String::with_capacity(width);
            for _ in 0..lhalf {
                s.push(left);
            }
            s.push(centre);
            for _ in 0..rhalf {
                s.push(right);
            }
            s
        };

        let root = self.root_node();
        let mut queue: Vec<(usize, usize, DendrogramNode)> = match &root {
            DendrogramNode::Internal { .. } => {
                vec![(root.priority(), root.leftmost_leaf_index(), root)]
            }
            DendrogramNode::Leaf { .. } => Vec::new(),
        };
        let mut verticals: Vec<String> = vec![fmt_cell(' ', ' ', ' '); n_leaves];
        let mut out = String::new();

        while let Some((_, _, node)) = queue.pop() {
            if let DendrogramNode::Internal { children, .. } = node {
                let child_left_leaves: Vec<usize> = children
                    .iter()
                    .map(DendrogramNode::leftmost_leaf_index)
                    .collect();
                let min_idx = child_left_leaves.iter().copied().min().unwrap_or(0);
                let max_idx = child_left_leaves.iter().copied().max().unwrap_or(0);

                for (i, vertical) in verticals.iter_mut().enumerate() {
                    if child_left_leaves.contains(&i) {
                        if i == min_idx {
                            out.push_str(&fmt_cell('+', ' ', '-'));
                        } else if i == max_idx {
                            out.push_str(&fmt_cell('+', '-', ' '));
                        } else {
                            out.push_str(&fmt_cell('+', '-', '-'));
                        }
                        *vertical = fmt_cell('|', ' ', ' ');
                    } else if i >= min_idx && i <= max_idx {
                        out.push_str(&fmt_cell('-', '-', '-'));
                    } else {
                        out.push_str(vertical);
                    }
                }
                out.push('\n');

                for child in children {
                    if matches!(child, DendrogramNode::Internal { .. }) {
                        queue.push((child.priority(), child.leftmost_leaf_index(), child));
                    }
                }
                queue.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

                for vertical in &verticals {
                    out.push_str(vertical);
                }
                out.push('\n');
            }
        }

        for label in &last_row {
            let len = label.chars().count();
            let pad = width.saturating_sub(len);
            let left_pad = pad / 2;
            let right_pad = pad - left_pad;
            for _ in 0..left_pad {
                out.push(' ');
            }
            out.push_str(label);
            for _ in 0..right_pad {
                out.push(' ');
            }
        }
        out.push('\n');
        out
    }
}
