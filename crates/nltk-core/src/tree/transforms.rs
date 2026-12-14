//! Chomsky Normal Form (CNF), un-CNF, and unary collapsing tree transformations.

use nltk_resf_infra::{NltkError, Result};

use super::{DEFAULT_MAX_TREE_DEPTH, Tree, TreeNode};

// DD:DQ-16 — Mark extensible configuration enums #[non_exhaustive] for forward compatibility.
// DD:DQ-35 — Support right and left factoring modes for Chomsky Normal Form binarization.
/// Factoring direction used during [`chomsky_normal_form`] binarization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum CnfFactor {
    /// Right-factor n-ary productions (`A -> B A|<C-D>`).
    #[default]
    Right,
    /// Left-factor n-ary productions (`A -> A|<B-C> D`).
    Left,
}

// DD:DQ-16 — Provide Default and builder methods for tree transform options.
// DD:DQ-35 — Guard CNF binarization against width-to-depth amplification exceeding max_depth.
/// Options controlling [`chomsky_normal_form`] binarization and Markov annotation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CnfOptions {
    factor: CnfFactor,
    horz_markov: Option<usize>,
    vert_markov: usize,
    child_char: String,
    parent_char: String,
    max_depth: usize,
}

impl Default for CnfOptions {
    fn default() -> Self {
        Self {
            factor: CnfFactor::Right,
            horz_markov: None,
            vert_markov: 0,
            child_char: "|".to_string(),
            parent_char: "^".to_string(),
            max_depth: DEFAULT_MAX_TREE_DEPTH,
        }
    }
}

impl CnfOptions {
    /// Choose right or left binarization factoring.
    pub fn with_factor(mut self, factor: CnfFactor) -> Self {
        self.factor = factor;
        self
    }

    /// Set horizontal Markov smoothing order (`None` keeps all sibling labels).
    pub fn with_horz_markov(mut self, horz_markov: Option<usize>) -> Self {
        self.horz_markov = horz_markov;
        self
    }

    /// Set vertical Markov parent-annotation order (`0` disables parent annotation).
    pub fn with_vert_markov(mut self, vert_markov: usize) -> Self {
        self.vert_markov = vert_markov;
        self
    }

    /// Set the separator marking artificial binarized child labels (default `"|"`).
    pub fn with_child_char(mut self, child_char: impl Into<String>) -> Self {
        self.child_char = child_char.into();
        self
    }

    /// Set the separator marking vertical parent annotations (default `"^"`).
    pub fn with_parent_char(mut self, parent_char: impl Into<String>) -> Self {
        self.parent_char = parent_char.into();
        self
    }

    /// Set the maximum permitted nesting depth after binarization.
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }
}

// DD:DQ-35 — Configure un_chomsky_normal_form restoration matching NLTK defaults.
/// Options controlling [`un_chomsky_normal_form`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnCnfOptions {
    expand_unary: bool,
    child_char: String,
    parent_char: String,
    unary_char: String,
}

impl Default for UnCnfOptions {
    fn default() -> Self {
        Self {
            expand_unary: true,
            child_char: "|".to_string(),
            parent_char: "^".to_string(),
            unary_char: "+".to_string(),
        }
    }
}

impl UnCnfOptions {
    /// Control whether collapsed unary labels (`unary_char`) are expanded back into chains.
    pub fn with_expand_unary(mut self, expand_unary: bool) -> Self {
        self.expand_unary = expand_unary;
        self
    }

    /// Set the artificial binarization marker (default `"|"`).
    pub fn with_child_char(mut self, child_char: impl Into<String>) -> Self {
        self.child_char = child_char.into();
        self
    }

    /// Set the parent annotation marker (default `"^"`).
    pub fn with_parent_char(mut self, parent_char: impl Into<String>) -> Self {
        self.parent_char = parent_char.into();
        self
    }

    /// Set the unary collapse join marker (default `"+"`).
    pub fn with_unary_char(mut self, unary_char: impl Into<String>) -> Self {
        self.unary_char = unary_char.into();
        self
    }
}

// DD:DQ-35 — Configure collapse_unary matching NLTK defaults.
/// Options controlling [`collapse_unary`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CollapseUnaryOptions {
    collapse_pos: bool,
    collapse_root: bool,
    join_char: String,
}

impl Default for CollapseUnaryOptions {
    fn default() -> Self {
        Self {
            collapse_pos: false,
            collapse_root: false,
            join_char: "+".to_string(),
        }
    }
}

impl CollapseUnaryOptions {
    /// Control whether pre-terminal (POS) nodes above leaves are collapsed into their parent.
    pub fn with_collapse_pos(mut self, collapse_pos: bool) -> Self {
        self.collapse_pos = collapse_pos;
        self
    }

    /// Control whether a unary root production is eligible for collapsing.
    pub fn with_collapse_root(mut self, collapse_root: bool) -> Self {
        self.collapse_root = collapse_root;
        self
    }

    /// Set the separator joining collapsed unary labels (default `"+"`).
    pub fn with_join_char(mut self, join_char: impl Into<String>) -> Self {
        self.join_char = join_char.into();
        self
    }
}

/// Compute the exact nesting depth `tree` would reach after binarization without mutating it.
fn binarised_depth(tree: &Tree<String, String>, factor: CnfFactor) -> usize {
    let mut nodes: Vec<&Tree<String, String>> = Vec::new();
    let mut children_ids: Vec<Vec<Option<usize>>> = Vec::new();
    let mut work: Vec<usize> = Vec::new();

    nodes.push(tree);
    children_ids.push(Vec::new());
    work.push(0);

    while let Some(id) = work.pop() {
        let node = nodes[id];
        let mut child_slots = Vec::with_capacity(node.children.len());
        for child in &node.children {
            match child {
                TreeNode::Node(sub) => {
                    let child_id = nodes.len();
                    nodes.push(sub);
                    children_ids.push(Vec::new());
                    child_slots.push(Some(child_id));
                    work.push(child_id);
                }
                TreeNode::Leaf(_) => {
                    child_slots.push(None);
                }
            }
        }
        children_ids[id] = child_slots;
    }

    // Children always receive indices strictly larger than their parent, so reverse index order
    // evaluates every child before its parent without call-stack recursion.
    let mut depths = vec![0usize; nodes.len()];
    for id in (0..nodes.len()).rev() {
        let slots = &children_ids[id];
        let width = slots.len();
        let mut deepest = 1usize;
        for (position, slot) in slots.iter().enumerate() {
            let child_depth = match slot {
                Some(child_id) => depths[*child_id],
                None => 0,
            };
            let levels = if width > 2 {
                match factor {
                    CnfFactor::Right => (position + 1).min(width - 1),
                    CnfFactor::Left => (width - position).min(width - 1),
                }
            } else {
                1
            };
            deepest = deepest.max(levels + child_depth);
        }
        depths[id] = deepest;
    }

    depths[0]
}

// DD:DQ-29 — Return NltkError::Domain("tree") when CNF binarization would exceed max_depth.
// DD:DQ-35 — Implement Chomsky Normal Form binarization with Markov smoothing in-place.
/// Convert `tree` in-place into Chomsky Normal Form according to `options`.
///
/// Pre-computes the post-binarization nesting depth before mutating `tree` and returns
/// [`NltkError::Domain`] if the resulting depth would exceed `options.max_depth`.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
pub fn chomsky_normal_form(tree: &mut Tree<String, String>, options: &CnfOptions) -> Result<()> {
    let projected = binarised_depth(tree, options.factor);
    if projected > options.max_depth {
        return Err(NltkError::domain(
            "tree",
            format!(
                "binarizing tree would produce nesting depth {projected}, exceeding max_depth {}",
                options.max_depth
            ),
        ));
    }

    let root_label = tree.label.clone();
    cnf_visit(tree, true, &[root_label], options);
    Ok(())
}

fn cnf_visit(
    node: &mut Tree<String, String>,
    is_root: bool,
    ancestors: &[String],
    options: &CnfOptions,
) {
    let original_label = node.label.clone();
    let mut parent_string = String::new();
    let mut next_ancestors: Vec<String> = ancestors.to_vec();

    if options.vert_markov != 0 && !is_root && node.children.first().is_some_and(TreeNode::is_node)
    {
        parent_string = format!("{}<{}>", options.parent_char, ancestors.join("-"));
        node.label.push_str(&parent_string);
        let keep = options.vert_markov.saturating_sub(1);
        next_ancestors = Vec::with_capacity(1 + keep);
        next_ancestors.push(original_label.clone());
        next_ancestors.extend(ancestors.iter().take(keep).cloned());
    }

    // Capture original child labels *before* recursing so horizontal Markov annotations use
    // unannotated child names, matching NLTK's `chomsky_normal_form`.
    let original_child_labels: Vec<String> = if node.children.len() > 2 {
        node.children
            .iter()
            .map(|c| match c {
                TreeNode::Node(sub) => sub.label.clone(),
                TreeNode::Leaf(leaf) => leaf.clone(),
            })
            .collect()
    } else {
        Vec::new()
    };

    // Visit original children before introducing artificial CNF nodes so vertical parent
    // annotations reflect the pre-binarization hierarchy, matching NLTK.
    for child in &mut node.children {
        if let TreeNode::Node(sub) = child {
            cnf_visit(sub, false, &next_ancestors, options);
        }
    }

    if node.children.len() > 2 {
        let children = std::mem::take(&mut node.children);
        node.children = match options.factor {
            CnfFactor::Right => binarize_right(
                &original_label,
                &parent_string,
                &original_child_labels,
                children,
                options,
            ),
            CnfFactor::Left => binarize_left(
                &original_label,
                &parent_string,
                &original_child_labels,
                children,
                options,
            ),
        };
    }
}

fn binarize_right(
    original_label: &str,
    parent_string: &str,
    child_labels: &[String],
    mut children: Vec<TreeNode<String, String>>,
    options: &CnfOptions,
) -> Vec<TreeNode<String, String>> {
    let num_children = children.len();
    let Some(last) = children.pop() else {
        return Vec::new();
    };
    let Some(second_last) = children.pop() else {
        return vec![last];
    };

    let mut current = {
        let idx = num_children - 2;
        let end = match options.horz_markov {
            Some(hm) => (idx + hm).min(num_children),
            None => num_children,
        };
        let head = format!(
            "{}{}<{}>{}",
            original_label,
            options.child_char,
            child_labels[idx..end].join("-"),
            parent_string
        );
        Tree::new(head, vec![second_last, last])
    };

    for idx in (1..(num_children - 2)).rev() {
        let Some(left_child) = children.pop() else {
            break;
        };
        let end = match options.horz_markov {
            Some(hm) => (idx + hm).min(num_children),
            None => num_children,
        };
        let head = format!(
            "{}{}<{}>{}",
            original_label,
            options.child_char,
            child_labels[idx..end].join("-"),
            parent_string
        );
        current = Tree::new(head, vec![left_child, TreeNode::Node(current)]);
    }

    let Some(first) = children.pop() else {
        return vec![TreeNode::Node(current)];
    };
    vec![first, TreeNode::Node(current)]
}

fn binarize_left(
    original_label: &str,
    parent_string: &str,
    child_labels: &[String],
    children: Vec<TreeNode<String, String>>,
    options: &CnfOptions,
) -> Vec<TreeNode<String, String>> {
    let num_children = children.len();
    let mut iter = children.into_iter();
    let Some(first) = iter.next() else {
        return Vec::new();
    };
    let Some(second) = iter.next() else {
        return vec![first];
    };

    // Innermost artificial node corresponds to i = num_children - 2 (combining c_0 and c_1).
    let mut current = {
        let i = num_children - 2;
        let end = num_children - i;
        let start = match options.horz_markov {
            Some(hm) => end.saturating_sub(hm),
            None => 0,
        };
        let head = format!(
            "{}{}<{}>{}",
            original_label,
            options.child_char,
            child_labels[start..end].join("-"),
            parent_string
        );
        Tree::new(head, vec![first, second])
    };

    // Build outward from i = num_children - 3 down to i = 1.
    for i in (1..(num_children - 2)).rev() {
        let Some(right_child) = iter.next() else {
            break;
        };
        let end = num_children - i;
        let start = match options.horz_markov {
            Some(hm) => end.saturating_sub(hm),
            None => 0,
        };
        let head = format!(
            "{}{}<{}>{}",
            original_label,
            options.child_char,
            child_labels[start..end].join("-"),
            parent_string
        );
        current = Tree::new(head, vec![TreeNode::Node(current), right_child]);
    }

    match iter.next() {
        Some(last) => vec![TreeNode::Node(current), last],
        None => vec![TreeNode::Node(current)],
    }
}

// DD:DQ-35 — Restore CNF trees in a single linear left-to-right pass preventing quadratic blowup.
/// Reverse [`chomsky_normal_form`] (and optionally [`collapse_unary`]) in-place in $O(n)$ time.
pub fn un_chomsky_normal_form(tree: &mut Tree<String, String>, options: &UnCnfOptions) {
    let mut stack: Vec<&mut Tree<String, String>> = vec![tree];

    while let Some(node) = stack.pop() {
        // Splice every artificial child containing `child_char` up into `node` in one linear pass.
        if !options.child_char.is_empty()
            && node.children.iter().any(|child| {
                matches!(child, TreeNode::Node(sub) if sub.label.contains(&options.child_char))
            })
        {
            let original_children = std::mem::take(&mut node.children);
            let mut splice_stack: Vec<TreeNode<String, String>> =
                original_children.into_iter().rev().collect();
            let mut flattened = Vec::new();
            while let Some(child) = splice_stack.pop() {
                match child {
                    TreeNode::Node(sub) if sub.label.contains(&options.child_char) => {
                        for grandchild in sub.children.into_iter().rev() {
                            splice_stack.push(grandchild);
                        }
                    }
                    other => flattened.push(other),
                }
            }
            node.children = flattened;
        }

        if !options.parent_char.is_empty()
            && let Some(parent_idx) = node.label.find(&options.parent_char)
        {
            node.label.truncate(parent_idx);
        }

        if options.expand_unary
            && !options.unary_char.is_empty()
            && let Some(unary_idx) = node.label.find(&options.unary_char)
        {
            let rest = node.label[(unary_idx + options.unary_char.len())..].to_string();
            node.label.truncate(unary_idx);
            let existing_children = std::mem::take(&mut node.children);
            node.children = vec![TreeNode::Node(Tree::new(rest, existing_children))];
        }

        for child in node.children.iter_mut().rev() {
            if let TreeNode::Node(sub) = child {
                stack.push(sub);
            }
        }
    }
}

// DD:DQ-35 — Collapse unary chains iteratively in-place matching NLTK collapse_unary semantics.
/// Collapse unary subtrees into combined labels joined by `options.join_char` in-place.
pub fn collapse_unary(tree: &mut Tree<String, String>, options: &CollapseUnaryOptions) {
    let mut stack: Vec<&mut Tree<String, String>> = Vec::new();
    if !options.collapse_root && tree.children.len() == 1 {
        if let Some(TreeNode::Node(single)) = tree.children.first_mut() {
            stack.push(single);
        }
    } else {
        stack.push(tree);
    }

    while let Some(node) = stack.pop() {
        loop {
            let can_collapse = node.children.len() == 1
                && match node.children.first() {
                    Some(TreeNode::Node(child)) => {
                        options.collapse_pos
                            || child.children.first().is_some_and(TreeNode::is_node)
                    }
                    _ => false,
                };
            if !can_collapse {
                break;
            }
            if let Some(TreeNode::Node(child)) = node.children.pop() {
                node.label.push_str(&options.join_char);
                node.label.push_str(&child.label);
                node.children = child.children;
            }
        }

        for child in node.children.iter_mut().rev() {
            if let TreeNode::Node(sub) = child {
                stack.push(sub);
            }
        }
    }
}
