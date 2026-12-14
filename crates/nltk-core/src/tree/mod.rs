//! Value-owned syntax trees, non-recursive bracketed parser, formatting, and transforms.
//!
//! Mirrors Python `nltk.tree` ([`Tree`], [`ImmutableTree`], [`ProbabilisticTree`],
//! [`chomsky_normal_form`], [`un_chomsky_normal_form`], [`collapse_unary`]) using value-owned
//! nodes without parent-pointer reference cycles and bounded iterative parsing
//! ([`DEFAULT_MAX_TREE_DEPTH`], [`DEFAULT_MAX_TREE_NODES`]).
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_core::tree::{CnfOptions, Tree, chomsky_normal_form};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let mut tree = Tree::from_string("(S (NP the cat) (VP (V chased) (NP a mouse)))")?;
//! assert_eq!(tree.label(), "S");
//! assert_eq!(tree.height(), 4);
//! chomsky_normal_form(&mut tree, &CnfOptions::default())?;
//! assert_eq!(tree.leaves().len(), 5);
//! # Ok(())
//! # }
//! ```

mod pretty;
mod transforms;

use std::collections::BTreeMap;
use std::fmt;

use nltk_resf_infra::{NltkError, Result};

use crate::grammar::{Nonterminal, Production, Symbol};
use crate::probability::NINF;

pub use pretty::{PformatOptions, PrettyPrintOptions};
pub use transforms::{
    CnfFactor, CnfOptions, CollapseUnaryOptions, UnCnfOptions, chomsky_normal_form, collapse_unary,
    un_chomsky_normal_form,
};

// DD:DQ-35 — Bound bracket nesting depth and total node count in Tree::from_string.
/// Default maximum bracket nesting depth accepted by [`Tree::from_string`].
pub const DEFAULT_MAX_TREE_DEPTH: usize = 256;

// DD:DQ-35 — Bound total parsed nodes to prevent unbounded allocation during tree parsing.
/// Default maximum number of nodes (internal nodes plus leaves) accepted by [`Tree::from_string`].
pub const DEFAULT_MAX_TREE_NODES: usize = 1_000_000;

// DD:DQ-16 — Mark extensible traversal-order enum #[non_exhaustive].
// DD:DQ-33 — Support preorder, postorder, bothorder, and leaves position enumeration.
/// Traversal order used by [`Tree::tree_positions`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum TreePositionOrder {
    /// Visit each node before its children.
    #[default]
    PreOrder,
    /// Visit each node after its children.
    PostOrder,
    /// Visit each internal node both before and after its children.
    BothOrder,
    /// Visit leaf positions only.
    Leaves,
}

// DD:DQ-33 — Model tree children cleanly as either a nested subtree or a terminal leaf.
/// A child element inside a [`Tree`]: either a nested subtree or a terminal leaf value.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TreeNode<L = String, T = String> {
    /// A nested internal subtree.
    Node(Tree<L, T>),
    /// A terminal leaf value.
    Leaf(T),
}

impl<L, T> TreeNode<L, T> {
    /// Return `true` if this child is a nested [`Tree`].
    pub fn is_node(&self) -> bool {
        matches!(self, Self::Node(_))
    }

    /// Return `true` if this child is a terminal leaf.
    pub fn is_leaf(&self) -> bool {
        matches!(self, Self::Leaf(_))
    }

    /// Borrow the inner subtree if this child is [`TreeNode::Node`].
    pub fn as_node(&self) -> Option<&Tree<L, T>> {
        match self {
            Self::Node(tree) => Some(tree),
            Self::Leaf(_) => None,
        }
    }

    /// Mutably borrow the inner subtree if this child is [`TreeNode::Node`].
    pub fn as_node_mut(&mut self) -> Option<&mut Tree<L, T>> {
        match self {
            Self::Node(tree) => Some(tree),
            Self::Leaf(_) => None,
        }
    }

    /// Borrow the inner leaf value if this child is [`TreeNode::Leaf`].
    pub fn as_leaf(&self) -> Option<&T> {
        match self {
            Self::Leaf(leaf) => Some(leaf),
            Self::Node(_) => None,
        }
    }

    /// Mutably borrow the inner leaf value if this child is [`TreeNode::Leaf`].
    pub fn as_leaf_mut(&mut self) -> Option<&mut T> {
        match self {
            Self::Leaf(leaf) => Some(leaf),
            Self::Node(_) => None,
        }
    }
}

/// Borrowed reference to a node addressed by a [`TreePosition`], including the root tree itself.
#[derive(Debug, PartialEq, Eq)]
pub enum TreeNodeRef<'a, L = String, T = String> {
    /// Reference to an internal tree (including the root at position `[]`).
    Node(&'a Tree<L, T>),
    /// Reference to a terminal leaf value.
    Leaf(&'a T),
}

impl<'a, L, T> Clone for TreeNodeRef<'a, L, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, L, T> Copy for TreeNodeRef<'a, L, T> {}

impl<'a, L, T> TreeNodeRef<'a, L, T> {
    /// Return the referenced subtree if this is [`TreeNodeRef::Node`].
    pub fn as_node(self) -> Option<&'a Tree<L, T>> {
        match self {
            Self::Node(t) => Some(t),
            Self::Leaf(_) => None,
        }
    }

    /// Return the referenced leaf if this is [`TreeNodeRef::Leaf`].
    pub fn as_leaf(self) -> Option<&'a T> {
        match self {
            Self::Leaf(v) => Some(v),
            Self::Node(_) => None,
        }
    }
}

/// Mutable reference to a node addressed by a [`TreePosition`], including the root tree itself.
#[derive(Debug, PartialEq, Eq)]
pub enum TreeNodeMut<'a, L = String, T = String> {
    /// Mutable reference to an internal tree (including the root at position `[]`).
    Node(&'a mut Tree<L, T>),
    /// Mutable reference to a terminal leaf value.
    Leaf(&'a mut T),
}

// DD:DQ-33 — Represent tree paths as an ordered TreePosition wrapper over Vec<usize>.
// DD:DQ-34 — Provide safe parent, sibling, and root-to-node path navigation on TreePosition.
/// Path of child indices addressing a node or leaf inside a [`Tree`].
///
/// An empty index sequence (`[]`) addresses the root tree itself.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct TreePosition(Vec<usize>);

impl TreePosition {
    /// Return the root tree position (`[]`).
    pub fn root() -> Self {
        Self(Vec::new())
    }

    /// Construct a [`TreePosition`] from an explicit sequence of child indices.
    pub fn new(indices: Vec<usize>) -> Self {
        Self(indices)
    }

    /// Borrow the underlying slice of child indices.
    pub fn as_slice(&self) -> &[usize] {
        &self.0
    }

    /// Return the depth (number of steps from the root) of this position.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Return `true` if this position has depth zero (addresses the root).
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Return `true` if this position addresses the root (`[]`).
    pub fn is_root(&self) -> bool {
        self.0.is_empty()
    }

    /// Return the position of the `index`-th child beneath `self`.
    pub fn child(&self, index: usize) -> Self {
        let mut next = Vec::with_capacity(self.0.len() + 1);
        next.extend_from_slice(&self.0);
        next.push(index);
        Self(next)
    }

    /// Return the position of the immediate parent, or `None` if `self` is the root.
    pub fn parent_position(&self) -> Option<Self> {
        if self.0.is_empty() {
            return None;
        }
        Some(Self(self.0[..self.0.len() - 1].to_vec()))
    }

    /// Return the position of the immediate left sibling, or `None` for the root or index `0`.
    pub fn left_sibling_position(&self) -> Option<Self> {
        let &last = self.0.last()?;
        if last == 0 {
            return None;
        }
        let mut sibling = self.0.clone();
        if let Some(slot) = sibling.last_mut() {
            *slot = last - 1;
        }
        Some(Self(sibling))
    }

    /// Return the position of the immediate right sibling when `sibling_count` permits, or `None`.
    pub fn right_sibling_position(&self, sibling_count: usize) -> Option<Self> {
        let &last = self.0.last()?;
        let next = last.checked_add(1)?;
        if next >= sibling_count {
            return None;
        }
        let mut sibling = self.0.clone();
        if let Some(slot) = sibling.last_mut() {
            *slot = next;
        }
        Some(Self(sibling))
    }

    /// Return every prefix position from the root (`[]`) down to and including `self`.
    pub fn root_to_node_path(&self) -> Vec<Self> {
        (0..=self.0.len())
            .map(|len| Self(self.0[..len].to_vec()))
            .collect()
    }
}

impl From<Vec<usize>> for TreePosition {
    fn from(indices: Vec<usize>) -> Self {
        Self(indices)
    }
}

impl From<&[usize]> for TreePosition {
    fn from(indices: &[usize]) -> Self {
        Self(indices.to_vec())
    }
}

// DD:DQ-16 — Provide Default and builder methods for tree parser configuration.
// DD:DQ-35 — Configure brackets, depth/node bounds, and empty top bracketing removal.
/// Configuration for the iterative bracketed tree parser [`Tree::from_string_with_config`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeParseConfig {
    open_bracket: char,
    close_bracket: char,
    max_depth: usize,
    max_nodes: usize,
    remove_empty_top_bracketing: bool,
}

impl Default for TreeParseConfig {
    fn default() -> Self {
        Self {
            open_bracket: '(',
            close_bracket: ')',
            max_depth: DEFAULT_MAX_TREE_DEPTH,
            max_nodes: DEFAULT_MAX_TREE_NODES,
            remove_empty_top_bracketing: false,
        }
    }
}

impl TreeParseConfig {
    /// Set custom opening and closing bracket characters.
    ///
    /// Rejects whitespace brackets and identical open/close characters.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn with_brackets(mut self, open: char, close: char) -> Result<Self> {
        if open.is_whitespace() || close.is_whitespace() {
            return Err(NltkError::invalid_argument(
                "brackets",
                "whitespace brackets are not allowed",
            ));
        }
        if open == close {
            return Err(NltkError::invalid_argument(
                "brackets",
                "opening and closing brackets must be distinct characters",
            ));
        }
        self.open_bracket = open;
        self.close_bracket = close;
        Ok(self)
    }

    /// Set the maximum permitted nesting depth.
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Set the maximum permitted total node count (internal nodes plus leaves).
    pub fn with_max_nodes(mut self, max_nodes: usize) -> Self {
        self.max_nodes = max_nodes;
        self
    }

    /// Strip an empty-labeled top wrapper (`((S ...))`) when it wraps a single subtree.
    pub fn with_remove_empty_top_bracketing(mut self, remove: bool) -> Self {
        self.remove_empty_top_bracketing = remove;
        self
    }
}

// DD:DQ-33 — Implement value-owned, Send + Sync Tree<L, T> with core NLTK query methods.
/// Value-owned hierarchical syntax tree with labeled internal nodes and typed terminal leaves.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Tree<L = String, T = String> {
    pub(super) label: L,
    pub(super) children: Vec<TreeNode<L, T>>,
}

impl<L, T> Tree<L, T> {
    /// Construct a new [`Tree`] from a node `label` and `children`.
    pub fn new(label: L, children: Vec<TreeNode<L, T>>) -> Self {
        Self { label, children }
    }

    /// Return a reference to this tree's node label.
    pub fn label(&self) -> &L {
        &self.label
    }

    /// Replace this tree's node label.
    pub fn set_label(&mut self, label: L) {
        self.label = label;
    }

    /// Return the slice of direct children.
    pub fn children(&self) -> &[TreeNode<L, T>] {
        &self.children
    }

    /// Return a mutable reference to the vector of direct children.
    pub fn children_mut(&mut self) -> &mut Vec<TreeNode<L, T>> {
        &mut self.children
    }

    /// Return the number of direct children.
    pub fn len(&self) -> usize {
        self.children.len()
    }

    /// Return `true` if this tree has no children.
    pub fn is_empty(&self) -> bool {
        self.children.is_empty()
    }

    /// Append a child node or leaf to this tree.
    pub fn push(&mut self, child: TreeNode<L, T>) {
        self.children.push(child);
    }

    /// Return all terminal leaves in left-to-right order (iterative traversal).
    pub fn leaves(&self) -> Vec<&T> {
        let mut out = Vec::new();
        let mut stack: Vec<TreeNodeRef<'_, L, T>> = vec![TreeNodeRef::Node(self)];
        while let Some(item) = stack.pop() {
            match item {
                TreeNodeRef::Leaf(leaf) => out.push(leaf),
                TreeNodeRef::Node(tree) => {
                    for child in tree.children.iter().rev() {
                        match child {
                            TreeNode::Node(sub) => stack.push(TreeNodeRef::Node(sub)),
                            TreeNode::Leaf(leaf) => stack.push(TreeNodeRef::Leaf(leaf)),
                        }
                    }
                }
            }
        }
        out
    }

    /// Return all subtrees (including `self`) in pre-order (iterative traversal).
    pub fn subtrees(&self) -> Vec<&Tree<L, T>> {
        self.subtrees_filtered(|_| true)
    }

    /// Return all subtrees satisfying `predicate` in pre-order (iterative traversal).
    pub fn subtrees_filtered<F>(&self, mut predicate: F) -> Vec<&Tree<L, T>>
    where
        F: FnMut(&Tree<L, T>) -> bool,
    {
        let mut out = Vec::new();
        let mut stack = vec![self];
        while let Some(tree) = stack.pop() {
            if predicate(tree) {
                out.push(tree);
            }
            for child in tree.children.iter().rev() {
                if let TreeNode::Node(sub) = child {
                    stack.push(sub);
                }
            }
        }
        out
    }

    /// Compute the height of this tree iteratively.
    ///
    /// A tree with no children has height `1`; a tree containing only leaves has height `2`;
    /// any other tree has height `1 + max(child_height)` where leaves count as height `1`.
    pub fn height(&self) -> usize {
        let mut nodes: Vec<&Tree<L, T>> = vec![self];
        let mut child_ids: Vec<Vec<Option<usize>>> = vec![Vec::new()];
        let mut work = vec![0usize];

        while let Some(id) = work.pop() {
            let node = nodes[id];
            let mut slots = Vec::with_capacity(node.children.len());
            for child in &node.children {
                match child {
                    TreeNode::Node(sub) => {
                        let cid = nodes.len();
                        nodes.push(sub);
                        child_ids.push(Vec::new());
                        slots.push(Some(cid));
                        work.push(cid);
                    }
                    TreeNode::Leaf(_) => slots.push(None),
                }
            }
            child_ids[id] = slots;
        }

        let mut heights = vec![1usize; nodes.len()];
        for id in (0..nodes.len()).rev() {
            let mut max_child = 0usize;
            for slot in &child_ids[id] {
                let h = match slot {
                    Some(cid) => heights[*cid],
                    None => 1,
                };
                max_child = max_child.max(h);
            }
            heights[id] = 1 + max_child;
        }
        heights[0]
    }

    /// Extract `(leaf, preterminal_label)` pairs in left-to-right order.
    pub fn pos(&self) -> Vec<(&T, &L)> {
        let mut out = Vec::new();
        let mut items: Vec<(&Tree<L, T>, usize)> = vec![(self, 0)];
        while let Some((node, idx)) = items.pop() {
            if idx < node.children.len() {
                items.push((node, idx + 1));
                match &node.children[idx] {
                    TreeNode::Node(sub) => items.push((sub, 0)),
                    TreeNode::Leaf(leaf) => out.push((leaf, &node.label)),
                }
            }
        }
        out
    }

    /// Return a flattened tree attaching all leaves directly under the root label.
    pub fn flatten(&self) -> Tree<L, T>
    where
        L: Clone,
        T: Clone,
    {
        let flat_children = self
            .leaves()
            .into_iter()
            .cloned()
            .map(TreeNode::Leaf)
            .collect();
        Tree::new(self.label.clone(), flat_children)
    }

    /// Enumerate all [`TreePosition`] paths in the requested traversal `order`.
    pub fn tree_positions(&self, order: TreePositionOrder) -> Vec<TreePosition> {
        let mut out = Vec::new();
        enum Event<'a, L, T> {
            Enter(&'a Tree<L, T>, TreePosition),
            Exit(TreePosition),
            Leaf(TreePosition),
        }

        let mut stack = vec![Event::Enter(self, TreePosition::root())];
        while let Some(ev) = stack.pop() {
            match ev {
                Event::Enter(node, pos) => {
                    if matches!(
                        order,
                        TreePositionOrder::PreOrder | TreePositionOrder::BothOrder
                    ) {
                        out.push(pos.clone());
                    }
                    if matches!(
                        order,
                        TreePositionOrder::PostOrder | TreePositionOrder::BothOrder
                    ) {
                        stack.push(Event::Exit(pos.clone()));
                    }
                    for (idx, child) in node.children.iter().enumerate().rev() {
                        let cpos = pos.child(idx);
                        match child {
                            TreeNode::Node(sub) => stack.push(Event::Enter(sub, cpos)),
                            TreeNode::Leaf(_) => stack.push(Event::Leaf(cpos)),
                        }
                    }
                }
                Event::Exit(pos) => out.push(pos),
                Event::Leaf(pos) => out.push(pos),
            }
        }
        out
    }

    /// Return the [`TreePosition`] of the `index`-th leaf in left-to-right order.
    pub fn leaf_treeposition(&self, index: usize) -> Option<TreePosition> {
        let mut remaining = index;
        let mut stack: Vec<(TreeNodeRef<'_, L, T>, TreePosition)> =
            vec![(TreeNodeRef::Node(self), TreePosition::root())];
        while let Some((item, pos)) = stack.pop() {
            match item {
                TreeNodeRef::Leaf(_) => {
                    if remaining == 0 {
                        return Some(pos);
                    }
                    remaining -= 1;
                }
                TreeNodeRef::Node(tree) => {
                    for (i, child) in tree.children.iter().enumerate().rev() {
                        let cpos = pos.child(i);
                        match child {
                            TreeNode::Node(sub) => stack.push((TreeNodeRef::Node(sub), cpos)),
                            TreeNode::Leaf(leaf) => stack.push((TreeNodeRef::Leaf(leaf), cpos)),
                        }
                    }
                }
            }
        }
        None
    }

    /// Return the lowest [`TreePosition`] dominating `leaves()[start..end]`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn treeposition_spanning_leaves(&self, start: usize, end: usize) -> Result<TreePosition> {
        if end <= start {
            return Err(NltkError::invalid_argument(
                "end",
                "end leaf index must be strictly greater than start",
            ));
        }
        let start_pos = self.leaf_treeposition(start).ok_or_else(|| {
            NltkError::invalid_argument("start", "start leaf index is out of bounds")
        })?;
        let end_pos = self
            .leaf_treeposition(end - 1)
            .ok_or_else(|| NltkError::invalid_argument("end", "end leaf index is out of bounds"))?;

        let s = start_pos.as_slice();
        let e = end_pos.as_slice();
        let mut common = 0usize;
        while common < s.len() && common < e.len() && s[common] == e[common] {
            common += 1;
        }
        Ok(TreePosition::new(s[..common].to_vec()))
    }

    /// Resolve `pos` to a borrowed [`TreeNodeRef`], or `None` if any index is out of bounds.
    pub fn get_position(&self, pos: &TreePosition) -> Option<TreeNodeRef<'_, L, T>> {
        let mut current = TreeNodeRef::Node(self);
        for &idx in pos.as_slice() {
            match current {
                TreeNodeRef::Node(tree) => match tree.children.get(idx)? {
                    TreeNode::Node(sub) => current = TreeNodeRef::Node(sub),
                    TreeNode::Leaf(leaf) => current = TreeNodeRef::Leaf(leaf),
                },
                TreeNodeRef::Leaf(_) => return None,
            }
        }
        Some(current)
    }

    /// Resolve `pos` to a mutable [`TreeNodeMut`], or `None` if any index is out of bounds.
    pub fn get_position_mut(&mut self, pos: &TreePosition) -> Option<TreeNodeMut<'_, L, T>> {
        let mut current = TreeNodeMut::Node(self);
        for &idx in pos.as_slice() {
            match current {
                TreeNodeMut::Node(tree) => match tree.children.get_mut(idx)? {
                    TreeNode::Node(sub) => current = TreeNodeMut::Node(sub),
                    TreeNode::Leaf(leaf) => current = TreeNodeMut::Leaf(leaf),
                },
                TreeNodeMut::Leaf(_) => return None,
            }
        }
        Some(current)
    }

    /// Borrow the subtree at `pos`, returning `None` if `pos` is invalid or addresses a leaf.
    pub fn get_subtree(&self, pos: &TreePosition) -> Option<&Tree<L, T>> {
        self.get_position(pos)?.as_node()
    }

    /// Mutably borrow the subtree at `pos`, returning `None` if invalid or a leaf.
    pub fn get_subtree_mut(&mut self, pos: &TreePosition) -> Option<&mut Tree<L, T>> {
        match self.get_position_mut(pos)? {
            TreeNodeMut::Node(tree) => Some(tree),
            TreeNodeMut::Leaf(_) => None,
        }
    }

    /// Borrow the leaf at `pos`, returning `None` if `pos` is invalid or addresses a subtree.
    pub fn get_leaf(&self, pos: &TreePosition) -> Option<&T> {
        self.get_position(pos)?.as_leaf()
    }

    /// Convert this tree into an [`ImmutableTree`].
    pub fn freeze(self) -> ImmutableTree<L, T> {
        ImmutableTree { inner: self }
    }

    /// Build a read-only [`ParentedView`] supporting parent and sibling queries without cycles.
    pub fn parented_view(&self) -> ParentedView<'_, L, T> {
        ParentedView::new(self)
    }

    /// Format this tree in bracketed notation using default [`PformatOptions`].
    pub fn pformat(&self) -> String
    where
        L: fmt::Display,
        T: fmt::Display,
    {
        self.pformat_with(&PformatOptions::default())
    }

    /// Format this tree in bracketed notation using custom `options`.
    pub fn pformat_with(&self, options: &PformatOptions) -> String
    where
        L: fmt::Display,
        T: fmt::Display,
    {
        pretty::pformat_tree(self, options)
    }

    /// Render a 2D ASCII art representation using default [`PrettyPrintOptions`].
    pub fn pretty_print(&self) -> String
    where
        L: fmt::Display,
        T: fmt::Display,
    {
        self.pretty_print_with(&PrettyPrintOptions::default())
    }

    /// Render a 2D ASCII or Unicode art representation using custom `options`.
    pub fn pretty_print_with(&self, options: &PrettyPrintOptions) -> String
    where
        L: fmt::Display,
        T: fmt::Display,
    {
        pretty::pretty_print_tree(self, options)
    }
}

impl Tree<String, String> {
    // DD:DQ-35 — Parse bracketed tree strings iteratively with default depth and node caps.
    /// Parse a bracketed tree string using default [`TreeParseConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn from_string(input: &str) -> Result<Self> {
        Self::from_string_with_config(input, &TreeParseConfig::default())
    }

    // DD:DQ-29 — Report tree parse errors and bound violations as NltkError::Domain("tree").
    // DD:DQ-35 — Implement explicit-stack non-recursive bracketed tree parser preserving escapes.
    /// Parse a bracketed tree string iteratively according to `config`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn from_string_with_config(input: &str, config: &TreeParseConfig) -> Result<Self> {
        let open_b = config.open_bracket;
        let close_b = config.close_bracket;
        let chars: Vec<char> = input.chars().collect();
        let len = chars.len();
        let mut cursor = 0usize;

        type ParseFrame = (Option<String>, Vec<TreeNode<String, String>>);

        // Sentinel frame at index 0 collects the completed top-level tree.
        let mut stack: Vec<ParseFrame> = vec![(None, Vec::new())];
        let mut node_count = 0usize;

        while cursor < len {
            while cursor < len && chars[cursor].is_whitespace() {
                cursor += 1;
            }
            if cursor >= len {
                break;
            }

            let ch = chars[cursor];
            if ch == open_b {
                if stack.len() == 1 && !stack[0].1.is_empty() {
                    return Err(NltkError::domain(
                        "tree",
                        format!(
                            "unexpected opening bracket `{open_b}` after completed root tree at char {cursor}"
                        ),
                    ));
                }
                cursor += 1;
                while cursor < len && chars[cursor].is_whitespace() {
                    cursor += 1;
                }
                let label = scan_token(&chars, &mut cursor, open_b, close_b);

                node_count += 1;
                if node_count > config.max_nodes {
                    return Err(NltkError::domain(
                        "tree",
                        format!("tree node count exceeded max_nodes ({})", config.max_nodes),
                    ));
                }

                stack.push((Some(label), Vec::new()));
                let current_depth = stack.len() - 1;
                if current_depth > config.max_depth {
                    return Err(NltkError::domain(
                        "tree",
                        format!(
                            "tree nesting depth {current_depth} exceeded max_depth ({})",
                            config.max_depth
                        ),
                    ));
                }
            } else if ch == close_b {
                if stack.len() == 1 {
                    let detail = if stack[0].1.is_empty() {
                        format!("expected `{open_b}` but found `{close_b}` at char {cursor}")
                    } else {
                        format!("expected end-of-string but found `{close_b}` at char {cursor}")
                    };
                    return Err(NltkError::domain("tree", detail));
                }
                cursor += 1;
                if let Some((Some(label), children)) = stack.pop() {
                    let subtree = Tree::new(label, children);
                    if let Some(parent) = stack.last_mut() {
                        parent.1.push(TreeNode::Node(subtree));
                    }
                }
            } else {
                if stack.len() == 1 {
                    return Err(NltkError::domain(
                        "tree",
                        format!("expected `{open_b}` but found leaf token at char {cursor}"),
                    ));
                }
                let leaf = scan_token(&chars, &mut cursor, open_b, close_b);
                node_count += 1;
                if node_count > config.max_nodes {
                    return Err(NltkError::domain(
                        "tree",
                        format!("tree node count exceeded max_nodes ({})", config.max_nodes),
                    ));
                }
                if let Some(parent) = stack.last_mut() {
                    parent.1.push(TreeNode::Leaf(leaf));
                }
            }
        }

        if stack.len() > 1 {
            return Err(NltkError::domain(
                "tree",
                format!("expected `{close_b}` before end-of-string"),
            ));
        }

        let Some((_, mut roots)) = stack.pop() else {
            return Err(NltkError::domain(
                "tree",
                format!("expected `{open_b}` but found end-of-string"),
            ));
        };
        if roots.is_empty() {
            return Err(NltkError::domain(
                "tree",
                format!("expected `{open_b}` but found end-of-string"),
            ));
        }

        let Some(TreeNode::Node(mut tree)) = roots.pop() else {
            return Err(NltkError::domain("tree", "parsed root was not a subtree"));
        };

        if config.remove_empty_top_bracketing
            && tree.label.is_empty()
            && tree.children.len() == 1
            && matches!(tree.children.first(), Some(TreeNode::Node(_)))
            && let Some(TreeNode::Node(inner)) = tree.children.pop()
        {
            tree = inner;
        }

        Ok(tree)
    }

    /// Convert this tree in-place into Chomsky Normal Form.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn chomsky_normal_form(&mut self, options: &CnfOptions) -> Result<()> {
        chomsky_normal_form(self, options)
    }

    /// Reverse Chomsky Normal Form (and optionally unary collapsing) in-place.
    pub fn un_chomsky_normal_form(&mut self, options: &UnCnfOptions) {
        un_chomsky_normal_form(self, options);
    }

    /// Collapse unary chains in-place.
    pub fn collapse_unary(&mut self, options: &CollapseUnaryOptions) {
        collapse_unary(self, options);
    }

    // DD:DQ-33 — Extract context-free productions from a syntax tree in pre-order.
    // DD:DQ-46 — Connect Tree<String, String>::productions() to grammar::Production for induce_pcfg.
    /// Generate the context-free [`Production`]s represented by this tree in pre-order.
    pub fn productions(&self) -> Vec<Production> {
        let mut out = Vec::new();
        self.collect_productions(&mut out);
        out
    }

    fn collect_productions(&self, out: &mut Vec<Production>) {
        let rhs = self
            .children
            .iter()
            .map(|child| match child {
                TreeNode::Node(sub) => {
                    Symbol::Nonterminal(Nonterminal::from_raw(sub.label.clone()))
                }
                TreeNode::Leaf(leaf) => Symbol::Terminal(leaf.clone()),
            })
            .collect();
        out.push(Production::new(
            Nonterminal::from_raw(self.label.clone()),
            rhs,
        ));
        for child in &self.children {
            if let TreeNode::Node(sub) = child {
                sub.collect_productions(out);
            }
        }
    }
}

/// Scan a label or leaf token, preserving backslash-escaped brackets verbatim as in NLTK.
fn scan_token(chars: &[char], cursor: &mut usize, open_b: char, close_b: char) -> String {
    let mut token = String::new();
    let len = chars.len();
    while *cursor < len {
        let ch = chars[*cursor];
        if ch == '\\'
            && *cursor + 1 < len
            && (chars[*cursor + 1] == open_b || chars[*cursor + 1] == close_b)
        {
            token.push('\\');
            token.push(chars[*cursor + 1]);
            *cursor += 2;
        } else if ch.is_whitespace() || ch == open_b || ch == close_b {
            break;
        } else {
            token.push(ch);
            *cursor += 1;
        }
    }
    token
}

impl<L: fmt::Display, T: fmt::Display> fmt::Display for Tree<L, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.pformat())
    }
}

// DD:DQ-33 — Provide ImmutableTree implementing Eq, Hash, Ord, Send, and Sync for FreqDist keys.
/// Immutable syntax tree wrapper usable directly as a key in [`crate::probability::FreqDist`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ImmutableTree<L = String, T = String> {
    inner: Tree<L, T>,
}

impl<L, T> ImmutableTree<L, T> {
    /// Construct an [`ImmutableTree`] from a node label and children.
    pub fn new(label: L, children: Vec<TreeNode<L, T>>) -> Self {
        Self {
            inner: Tree::new(label, children),
        }
    }

    /// Borrow the underlying [`Tree`].
    pub fn as_tree(&self) -> &Tree<L, T> {
        &self.inner
    }

    /// Convert back into a mutable owned [`Tree`].
    pub fn into_tree(self) -> Tree<L, T> {
        self.inner
    }

    /// Return the node label.
    pub fn label(&self) -> &L {
        self.inner.label()
    }

    /// Return the direct children slice.
    pub fn children(&self) -> &[TreeNode<L, T>] {
        self.inner.children()
    }

    /// Return all leaves in left-to-right order.
    pub fn leaves(&self) -> Vec<&T> {
        self.inner.leaves()
    }

    /// Return the tree height.
    pub fn height(&self) -> usize {
        self.inner.height()
    }
}

impl ImmutableTree<String, String> {
    /// Parse a bracketed string directly into an [`ImmutableTree`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn from_string(input: &str) -> Result<Self> {
        Ok(Tree::from_string(input)?.freeze())
    }
}

impl<L, T> From<Tree<L, T>> for ImmutableTree<L, T> {
    fn from(inner: Tree<L, T>) -> Self {
        Self { inner }
    }
}

impl<L, T> From<ImmutableTree<L, T>> for Tree<L, T> {
    fn from(value: ImmutableTree<L, T>) -> Self {
        value.inner
    }
}

impl<L: fmt::Display, T: fmt::Display> fmt::Display for ImmutableTree<L, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.fmt(f)
    }
}

// DD:DQ-29 — Reject non-finite or out-of-range probabilities in ProbabilisticTree.
// DD:DQ-33 — Provide ProbabilisticTree pairing a Tree with a validated probability in [0.0, 1.0].
/// A [`Tree`] paired with a validated probability in `[0.0, 1.0]`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbabilisticTree<L = String, T = String> {
    tree: Tree<L, T>,
    prob: f64,
}

impl<L, T> ProbabilisticTree<L, T> {
    fn validate_prob(prob: f64) -> Result<f64> {
        if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
            return Err(NltkError::invalid_argument(
                "prob",
                "tree probability must be finite and within [0.0, 1.0]",
            ));
        }
        Ok(prob)
    }

    /// Construct a [`ProbabilisticTree`] with probability `prob` in `[0.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(label: L, children: Vec<TreeNode<L, T>>, prob: f64) -> Result<Self> {
        Self::from_tree(Tree::new(label, children), prob)
    }

    /// Wrap an existing [`Tree`] with probability `prob` in `[0.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn from_tree(tree: Tree<L, T>, prob: f64) -> Result<Self> {
        let valid_prob = Self::validate_prob(prob)?;
        Ok(Self {
            tree,
            prob: valid_prob,
        })
    }

    /// Construct a [`ProbabilisticTree`] from a base-2 log-probability `<= 0.0`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn from_logprob(label: L, children: Vec<TreeNode<L, T>>, logprob: f64) -> Result<Self> {
        if !logprob.is_finite() || logprob > 0.0 {
            return Err(NltkError::invalid_argument(
                "logprob",
                "tree log-probability must be finite and <= 0.0",
            ));
        }
        let prob = if logprob <= NINF {
            0.0
        } else {
            2.0_f64.powf(logprob)
        };
        Self::new(label, children, prob)
    }

    /// Return the probability associated with this tree.
    pub fn prob(&self) -> f64 {
        self.prob
    }

    /// Return the base-2 log-probability associated with this tree, or [`NINF`] when `prob == 0.0`.
    pub fn logprob(&self) -> f64 {
        if self.prob > 0.0 {
            self.prob.log2()
        } else {
            NINF
        }
    }

    /// Update the probability after validating that it is finite and within `[0.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn set_prob(&mut self, prob: f64) -> Result<()> {
        self.prob = Self::validate_prob(prob)?;
        Ok(())
    }

    /// Update the probability from a base-2 log-probability `<= 0.0`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn set_logprob(&mut self, logprob: f64) -> Result<()> {
        if !logprob.is_finite() || logprob > 0.0 {
            return Err(NltkError::invalid_argument(
                "logprob",
                "tree log-probability must be finite and <= 0.0",
            ));
        }
        self.prob = if logprob <= NINF {
            0.0
        } else {
            2.0_f64.powf(logprob)
        };
        Ok(())
    }

    /// Borrow the underlying [`Tree`].
    pub fn tree(&self) -> &Tree<L, T> {
        &self.tree
    }

    /// Consume `self` and return the underlying [`Tree`].
    pub fn into_tree(self) -> Tree<L, T> {
        self.tree
    }

    /// Return the root label.
    pub fn label(&self) -> &L {
        self.tree.label()
    }

    /// Return the direct children slice.
    pub fn children(&self) -> &[TreeNode<L, T>] {
        self.tree.children()
    }

    /// Return all leaves in left-to-right order.
    pub fn leaves(&self) -> Vec<&T> {
        self.tree.leaves()
    }

    /// Return the tree height.
    pub fn height(&self) -> usize {
        self.tree.height()
    }
}

impl<L: fmt::Display, T: fmt::Display> fmt::Display for ProbabilisticTree<L, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let formatted = self
            .tree
            .pformat_with(&PformatOptions::default().with_margin(60));
        write!(f, "{formatted} (p={})", self.prob)
    }
}

// DD:DQ-34 — Provide read-only ParentedView indexing positions for safe parent/sibling traversal.
/// Read-only indexed view over a [`Tree`] enabling parent, sibling, and ancestor navigation
/// without cyclic pointers or interior mutability.
#[derive(Debug, Clone)]
pub struct ParentedView<'a, L = String, T = String> {
    root: &'a Tree<L, T>,
    index: BTreeMap<TreePosition, TreeNodeRef<'a, L, T>>,
    child_counts: BTreeMap<TreePosition, usize>,
}

impl<'a, L, T> ParentedView<'a, L, T> {
    /// Build a [`ParentedView`] indexing every node and leaf position of `root`.
    pub fn new(root: &'a Tree<L, T>) -> Self {
        let mut index = BTreeMap::new();
        let mut child_counts = BTreeMap::new();
        let mut stack: Vec<(TreePosition, TreeNodeRef<'a, L, T>)> =
            vec![(TreePosition::root(), TreeNodeRef::Node(root))];

        while let Some((pos, node_ref)) = stack.pop() {
            index.insert(pos.clone(), node_ref);
            if let TreeNodeRef::Node(tree) = node_ref {
                child_counts.insert(pos.clone(), tree.children.len());
                for (i, child) in tree.children.iter().enumerate().rev() {
                    let cpos = pos.child(i);
                    let cref = match child {
                        TreeNode::Node(sub) => TreeNodeRef::Node(sub),
                        TreeNode::Leaf(leaf) => TreeNodeRef::Leaf(leaf),
                    };
                    stack.push((cpos, cref));
                }
            }
        }

        Self {
            root,
            index,
            child_counts,
        }
    }

    /// Return the root tree backing this view.
    pub fn root(&self) -> &'a Tree<L, T> {
        self.root
    }

    /// Look up the node or leaf at `pos`.
    pub fn get(&self, pos: &TreePosition) -> Option<TreeNodeRef<'a, L, T>> {
        self.index.get(pos).copied()
    }

    /// Return the parent position of `pos` if `pos` is a valid non-root position.
    pub fn parent(&self, pos: &TreePosition) -> Option<TreePosition> {
        if !self.index.contains_key(pos) {
            return None;
        }
        pos.parent_position()
    }

    /// Return the parent subtree of `pos` if `pos` is a valid non-root position.
    pub fn parent_node(&self, pos: &TreePosition) -> Option<&'a Tree<L, T>> {
        let parent_pos = self.parent(pos)?;
        self.get(&parent_pos)?.as_node()
    }

    /// Return the immediate left sibling position of `pos` if it exists.
    pub fn left_sibling(&self, pos: &TreePosition) -> Option<TreePosition> {
        if !self.index.contains_key(pos) {
            return None;
        }
        let left = pos.left_sibling_position()?;
        self.index.contains_key(&left).then_some(left)
    }

    /// Return the immediate right sibling position of `pos` if it exists.
    pub fn right_sibling(&self, pos: &TreePosition) -> Option<TreePosition> {
        let parent_pos = self.parent(pos)?;
        let count = self.child_counts.get(&parent_pos).copied().unwrap_or(0);
        let right = pos.right_sibling_position(count)?;
        self.index.contains_key(&right).then_some(right)
    }

    /// Return the sequence of positions from the root down to `pos`, or `None` if `pos` is invalid.
    pub fn root_to_node_path(&self, pos: &TreePosition) -> Option<Vec<TreePosition>> {
        if !self.index.contains_key(pos) {
            return None;
        }
        Some(pos.root_to_node_path())
    }

    /// Return all indexed positions in deterministic order.
    pub fn positions(&self) -> Vec<&TreePosition> {
        self.index.keys().collect()
    }

    /// Return the total number of indexed positions (nodes plus leaves).
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Return `true` if no positions are indexed.
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probability::FreqDist;

    fn assert_send_sync_static<T: Send + Sync + 'static>() {}

    #[test]
    fn tree_types_are_send_sync_static() {
        assert_send_sync_static::<Tree>();
        assert_send_sync_static::<ImmutableTree>();
        assert_send_sync_static::<ProbabilisticTree>();
        assert_send_sync_static::<TreePosition>();
        assert_send_sync_static::<TreeParseConfig>();
    }

    #[test]
    fn parse_escapes_empty_nodes_and_errors_parity() {
        // Parity with nltk/test/unit/test_tree.py.
        for source in [r"(S \))", r"(S \()", r"(S (NP \)) (VP ok))"] {
            let tree = Tree::from_string(source).unwrap();
            assert_eq!(tree.to_string(), source);
        }

        let escaped = Tree::from_string(r"(S (\( x))").unwrap();
        assert_eq!(
            escaped
                .get_subtree(&TreePosition::new(vec![0]))
                .unwrap()
                .label(),
            r"\("
        );
        assert_eq!(escaped.leaves(), vec!["x"]);

        let emoji = Tree::from_string(r"(EMOJI :\))").unwrap();
        assert_eq!(emoji.label(), "EMOJI");
        assert_eq!(emoji.leaves(), vec![r":\)"]);
        assert_eq!(emoji.to_string(), r"(EMOJI :\))");

        // Empty nodes and empty-top-bracketing removal (nltk/test/tree.doctest).
        assert_eq!(Tree::from_string("(S)").unwrap().to_string(), "(S )");
        assert_eq!(Tree::from_string("()").unwrap().to_string(), "( )");
        assert_eq!(
            Tree::from_string("((A) leaf)").unwrap().to_string(),
            "( (A ) leaf)"
        );

        let stripped = Tree::from_string_with_config(
            "((S (NP I) (VP (V enjoyed) (NP my cookie))))",
            &TreeParseConfig::default().with_remove_empty_top_bracketing(true),
        )
        .unwrap();
        assert_eq!(
            stripped.to_string(),
            "(S (NP I) (VP (V enjoyed) (NP my cookie)))"
        );

        // Custom brackets.
        let square = Tree::from_string_with_config(
            "[S [NP I] [VP [V saw]]]",
            &TreeParseConfig::default().with_brackets('[', ']').unwrap(),
        )
        .unwrap();
        assert_eq!(square.to_string(), "(S (NP I) (VP (V saw)))");
        assert!(TreeParseConfig::default().with_brackets('(', ' ').is_err());

        // Malformed bracket inputs.
        for bad in [
            "(NP my cookie) (NP my milk)",
            ")NP my cookie(",
            "(NP my cookie))",
            "my cookie)",
            "(NP my cookie",
            "",
        ] {
            assert!(
                matches!(
                    Tree::from_string(bad),
                    Err(NltkError::Domain { module: "tree", .. })
                ),
                "expected tree domain error for {bad:?}"
            );
        }
    }

    #[test]
    fn deep_nesting_and_node_limit_guards() {
        // 1,000 nested brackets must not overflow the stack and must be rejected by default cap.
        let deep = format!("{}leaf{}", "(X ".repeat(1_000), ")".repeat(1_000));
        assert!(matches!(
            Tree::from_string(&deep),
            Err(NltkError::Domain { module: "tree", .. })
        ));

        // Node count cap blocks wide inputs cleanly.
        let wide = "(S a b c d e)";
        let cfg = TreeParseConfig::default().with_max_nodes(4);
        assert!(matches!(
            Tree::from_string_with_config(wide, &cfg),
            Err(NltkError::Domain { module: "tree", .. })
        ));
    }

    #[test]
    fn treepositions_parented_view_and_immutable_freqdist_key() {
        let tree =
            Tree::from_string("(s (dp (d the) (np dog)) (vp (v chased) (dp (d the) (np cat))))")
                .unwrap();
        assert_eq!(tree.height(), 5);
        assert_eq!(tree.leaves(), vec!["the", "dog", "chased", "the", "cat"]);
        assert_eq!(
            tree.pos(),
            vec![
                (&"the".to_string(), &"d".to_string()),
                (&"dog".to_string(), &"np".to_string()),
                (&"chased".to_string(), &"v".to_string()),
                (&"the".to_string(), &"d".to_string()),
                (&"cat".to_string(), &"np".to_string()),
            ]
        );
        assert_eq!(tree.tree_positions(TreePositionOrder::PreOrder).len(), 14);
        assert_eq!(
            tree.leaf_treeposition(4),
            Some(TreePosition::new(vec![1, 1, 1, 0]))
        );
        assert_eq!(
            tree.treeposition_spanning_leaves(0, 2).unwrap(),
            TreePosition::new(vec![0])
        );

        let view = tree.parented_view();
        let dp_left = TreePosition::new(vec![0]);
        let vp_right = TreePosition::new(vec![1]);
        assert_eq!(view.parent(&dp_left), Some(TreePosition::root()));
        assert_eq!(view.right_sibling(&dp_left), Some(vp_right.clone()));
        assert_eq!(view.left_sibling(&vp_right), Some(dp_left));
        assert_eq!(view.left_sibling(&TreePosition::new(vec![0])), None);
        assert_eq!(
            view.root_to_node_path(&TreePosition::new(vec![1, 0, 0])),
            Some(vec![
                TreePosition::root(),
                TreePosition::new(vec![1]),
                TreePosition::new(vec![1, 0]),
                TreePosition::new(vec![1, 0, 0]),
            ])
        );

        // ImmutableTree directly usable as FreqDist key.
        let imm1 = ImmutableTree::from_string("(NP (D the) (N cat))").unwrap();
        let imm2 = ImmutableTree::from_string("(NP (D the) (N dog))").unwrap();
        let fd = FreqDist::from_iter_checked([imm1.clone(), imm1.clone(), imm2]).unwrap();
        assert_eq!(fd.count(&imm1), 2);
        assert_eq!(fd.max(), Some(&imm1));
    }

    #[test]
    fn probabilistic_tree_validation() {
        let pt = ProbabilisticTree::new("S", vec![TreeNode::Leaf("ok")], 0.5).unwrap();
        assert_eq!(pt.prob(), 0.5);
        assert!((pt.logprob() - (-1.0)).abs() < 1e-12);
        assert_eq!(pt.to_string(), "(S ok) (p=0.5)");

        let from_lp =
            ProbabilisticTree::from_logprob("S", vec![TreeNode::Leaf("ok")], -2.0).unwrap();
        assert!((from_lp.prob() - 0.25).abs() < 1e-12);

        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.01, 1.01] {
            assert!(matches!(
                ProbabilisticTree::new("S", vec![TreeNode::Leaf("ok")], invalid),
                Err(NltkError::InvalidArgument { .. })
            ));
        }
        assert!(matches!(
            ProbabilisticTree::from_logprob("S", vec![TreeNode::Leaf("ok")], 0.1),
            Err(NltkError::InvalidArgument { .. })
        ));
    }

    #[test]
    fn pformat_and_pretty_print_golden_parity() {
        let tree =
            Tree::from_string("(s (dp (d the) (np dog)) (vp (v chased) (dp (d the) (np cat))))")
                .unwrap();
        assert_eq!(
            tree.pformat(),
            "(s (dp (d the) (np dog)) (vp (v chased) (dp (d the) (np cat))))"
        );

        let custom = tree.pformat_with(
            &PformatOptions::default()
                .with_indent(3)
                .with_nodesep("=")
                .with_parens("{", "}")
                .with_quotes("[", "]"),
        );
        assert_eq!(
            custom,
            "{s=\n     {dp= {d= [the]} {np= [dog]}}\n     {vp= {v= [chased]} {dp= {d= [the]} {np= [cat]}}}}"
        );

        let simple = Tree::from_string("(S (NP Mary) (VP walks))").unwrap();
        let ascii = simple.pretty_print();
        assert!(ascii.contains("S"));
        assert!(ascii.contains("NP"));
        assert!(ascii.contains("VP"));
        assert!(ascii.contains("Mary"));
        assert!(ascii.contains("walks"));
        assert!(ascii.contains("_|_"));

        let unicode = tree.pretty_print_with(
            &PrettyPrintOptions::default()
                .with_unicodelines(true)
                .with_nodedist(4),
        );
        assert!(unicode.contains('\u{250c}'));
        assert!(unicode.contains('\u{2534}'));
        assert!(unicode.contains("chased"));
    }

    #[test]
    fn treetransforms_golden_parity_and_depth_guard() {
        // Golden parity against nltk/test/treetransforms.doctest.
        let wsj = "(TOP (S (S (VP (VBN Turned) (ADVP (RB loose)) (PP (IN in) (NP (NP (NNP Shane) (NNP Longman) (POS 's)) (NN trading) (NN room))))) (, ,) (NP (DT the) (NN yuppie) (NNS dealers)) (VP (AUX do) (NP (NP (RB little)) (ADJP (RB right)))) (. .)))";
        let original = Tree::from_string(wsj).unwrap();

        let mut collapsed = original.clone();
        collapsed.collapse_unary(&CollapseUnaryOptions::default());
        let expected_collapsed = "(TOP\n  (S\n    (S+VP\n      (VBN Turned)\n      (ADVP (RB loose))\n      (PP\n        (IN in)\n        (NP\n          (NP (NNP Shane) (NNP Longman) (POS 's))\n          (NN trading)\n          (NN room))))\n    (, ,)\n    (NP (DT the) (NN yuppie) (NNS dealers))\n    (VP (AUX do) (NP (NP (RB little)) (ADJP (RB right))))\n    (. .)))";
        assert_eq!(collapsed.pformat(), expected_collapsed);

        let mut collapsed_all = original.clone();
        collapsed_all.collapse_unary(
            &CollapseUnaryOptions::default()
                .with_collapse_pos(true)
                .with_collapse_root(true),
        );
        assert_eq!(collapsed_all.label(), "TOP+S");

        // Left-factored CNF golden parity.
        let mut left_cnf = collapsed.clone();
        left_cnf
            .chomsky_normal_form(&CnfOptions::default().with_factor(CnfFactor::Left))
            .unwrap();
        let expected_left = "(TOP\n  (S\n    (S|<S+VP-,-NP-VP>\n      (S|<S+VP-,-NP>\n        (S|<S+VP-,>\n          (S+VP\n            (S+VP|<VBN-ADVP> (VBN Turned) (ADVP (RB loose)))\n            (PP\n              (IN in)\n              (NP\n                (NP|<NP-NN>\n                  (NP\n                    (NP|<NNP-NNP> (NNP Shane) (NNP Longman))\n                    (POS 's))\n                  (NN trading))\n                (NN room))))\n          (, ,))\n        (NP (NP|<DT-NN> (DT the) (NN yuppie)) (NNS dealers)))\n      (VP (AUX do) (NP (NP (RB little)) (ADJP (RB right)))))\n    (. .)))";
        assert_eq!(left_cnf.pformat(), expected_left);

        // Right-factored CNF golden parity.
        let mut right_cnf = collapsed.clone();
        right_cnf
            .chomsky_normal_form(&CnfOptions::default().with_factor(CnfFactor::Right))
            .unwrap();
        let expected_right = "(TOP\n  (S\n    (S+VP\n      (VBN Turned)\n      (S+VP|<ADVP-PP>\n        (ADVP (RB loose))\n        (PP\n          (IN in)\n          (NP\n            (NP (NNP Shane) (NP|<NNP-POS> (NNP Longman) (POS 's)))\n            (NP|<NN-NN> (NN trading) (NN room))))))\n    (S|<,-NP-VP-.>\n      (, ,)\n      (S|<NP-VP-.>\n        (NP (DT the) (NP|<NN-NNS> (NN yuppie) (NNS dealers)))\n        (S|<VP-.>\n          (VP (AUX do) (NP (NP (RB little)) (ADJP (RB right))))\n          (. .))))))";
        assert_eq!(right_cnf.pformat(), expected_right);

        // Markov smoothing + roundtrip un_chomsky_normal_form golden parity.
        let mut markov = collapsed;
        markov
            .chomsky_normal_form(
                &CnfOptions::default()
                    .with_horz_markov(Some(2))
                    .with_vert_markov(1),
            )
            .unwrap();
        let expected_markov = "(TOP\n  (S^<TOP>\n    (S+VP^<S>\n      (VBN Turned)\n      (S+VP|<ADVP-PP>^<S>\n        (ADVP^<S+VP> (RB loose))\n        (PP^<S+VP>\n          (IN in)\n          (NP^<PP>\n            (NP^<NP>\n              (NNP Shane)\n              (NP|<NNP-POS>^<NP> (NNP Longman) (POS 's)))\n            (NP|<NN-NN>^<PP> (NN trading) (NN room))))))\n    (S|<,-NP>^<TOP>\n      (, ,)\n      (S|<NP-VP>^<TOP>\n        (NP^<S> (DT the) (NP|<NN-NNS>^<S> (NN yuppie) (NNS dealers)))\n        (S|<VP-.>^<TOP>\n          (VP^<S>\n            (AUX do)\n            (NP^<VP> (NP^<NP> (RB little)) (ADJP^<NP> (RB right))))\n          (. .))))))";
        assert_eq!(markov.pformat(), expected_markov);

        markov.un_chomsky_normal_form(&UnCnfOptions::default());
        assert_eq!(markov, original);

        // Width-to-depth amplification guard rejects wide tree before mutating it.
        let mut wide = Tree::new(
            "S".to_string(),
            (0..20)
                .map(|i| {
                    TreeNode::Node(Tree::new(
                        "A".to_string(),
                        vec![TreeNode::Leaf(format!("w{i}"))],
                    ))
                })
                .collect(),
        );
        let snapshot = wide.clone();
        assert!(matches!(
            wide.chomsky_normal_form(&CnfOptions::default().with_max_depth(10)),
            Err(NltkError::Domain { module: "tree", .. })
        ));
        assert_eq!(wide, snapshot);
    }

    #[test]
    fn tree_productions_extracts_preorder_cfg_rules() {
        let tree =
            Tree::from_string("(S (NP (DT the) (NN dog)) (VP (V chased) (NP (DT the) (NN cat))))")
                .unwrap();
        let prods: Vec<String> = tree
            .productions()
            .into_iter()
            .map(|p| p.to_string())
            .collect();
        assert_eq!(
            prods,
            vec![
                "S -> NP VP",
                "NP -> DT NN",
                "DT -> 'the'",
                "NN -> 'dog'",
                "VP -> V NP",
                "V -> 'chased'",
                "NP -> DT NN",
                "DT -> 'the'",
                "NN -> 'cat'",
            ]
        );
    }
}
