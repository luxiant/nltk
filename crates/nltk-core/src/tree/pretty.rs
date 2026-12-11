//! Tree text formatting (`pformat`) and 2D ASCII/Unicode grid pretty-printing.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use super::{Tree, TreeNode, TreePosition, TreePositionOrder};

// DD:DQ-35 — Provide configurable bracketed tree pretty-formatting matching NLTK Tree.pformat.
/// Configuration options for bracketed [`Tree::pformat_with`] formatting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PformatOptions {
    margin: usize,
    indent: usize,
    nodesep: String,
    open_paren: String,
    close_paren: String,
    leaf_quote_open: String,
    leaf_quote_close: String,
}

impl Default for PformatOptions {
    fn default() -> Self {
        Self {
            margin: 70,
            indent: 0,
            nodesep: String::new(),
            open_paren: "(".to_string(),
            close_paren: ")".to_string(),
            leaf_quote_open: String::new(),
            leaf_quote_close: String::new(),
        }
    }
}

impl PformatOptions {
    /// Set the right margin column at which line wrapping begins.
    pub fn with_margin(mut self, margin: usize) -> Self {
        self.margin = margin;
        self
    }

    /// Set the starting indentation level.
    pub fn with_indent(mut self, indent: usize) -> Self {
        self.indent = indent;
        self
    }

    /// Set the separator string placed directly after each node label.
    pub fn with_nodesep(mut self, nodesep: impl Into<String>) -> Self {
        self.nodesep = nodesep.into();
        self
    }

    /// Set the opening and closing delimiters surrounding non-leaf nodes.
    pub fn with_parens(mut self, open: impl Into<String>, close: impl Into<String>) -> Self {
        self.open_paren = open.into();
        self.close_paren = close.into();
        self
    }

    /// Set the opening and closing quote strings surrounding leaf nodes.
    pub fn with_quotes(mut self, open: impl Into<String>, close: impl Into<String>) -> Self {
        self.leaf_quote_open = open.into();
        self.leaf_quote_close = close.into();
        self
    }
}

pub(super) fn pformat_tree<L: fmt::Display, T: fmt::Display>(
    tree: &Tree<L, T>,
    options: &PformatOptions,
) -> String {
    pformat_at(tree, options, options.indent)
}

fn pformat_flat<L: fmt::Display, T: fmt::Display>(
    tree: &Tree<L, T>,
    options: &PformatOptions,
) -> String {
    let mut child_strs = Vec::with_capacity(tree.children.len());
    for child in &tree.children {
        match child {
            TreeNode::Node(sub) => child_strs.push(pformat_flat(sub, options)),
            TreeNode::Leaf(leaf) => child_strs.push(format!(
                "{}{}{}",
                options.leaf_quote_open, leaf, options.leaf_quote_close
            )),
        }
    }
    format!(
        "{}{}{} {}{}",
        options.open_paren,
        tree.label,
        options.nodesep,
        child_strs.join(" "),
        options.close_paren
    )
}

fn pformat_at<L: fmt::Display, T: fmt::Display>(
    tree: &Tree<L, T>,
    options: &PformatOptions,
    indent: usize,
) -> String {
    let flat = pformat_flat(tree, options);
    if flat.chars().count() + indent < options.margin {
        return flat;
    }

    let mut out = format!("{}{}{}", options.open_paren, tree.label, options.nodesep);
    let next_indent = indent + 2;
    let indent_str = " ".repeat(next_indent);
    for child in &tree.children {
        out.push('\n');
        out.push_str(&indent_str);
        match child {
            TreeNode::Node(sub) => out.push_str(&pformat_at(sub, options, next_indent)),
            TreeNode::Leaf(leaf) => {
                out.push_str(&options.leaf_quote_open);
                out.push_str(&leaf.to_string());
                out.push_str(&options.leaf_quote_close);
            }
        }
    }
    out.push_str(&options.close_paren);
    out
}

// DD:DQ-35 — Provide pure text ASCII/Unicode pretty-printing for continuous syntax trees.
// DD:rej:gui-and-plotting — Exclude GUI, HTML, ANSI, and SVG output from core-1 pretty-printing.
/// Configuration options for 2D text art rendering in [`Tree::pretty_print_with`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrettyPrintOptions {
    nodedist: usize,
    unicodelines: bool,
    abbreviate: Option<usize>,
    maxwidth: Option<usize>,
}

impl Default for PrettyPrintOptions {
    fn default() -> Self {
        Self {
            nodedist: 1,
            unicodelines: false,
            abbreviate: None,
            maxwidth: Some(16),
        }
    }
}

impl PrettyPrintOptions {
    /// Set horizontal spacing between adjacent columns.
    pub fn with_nodedist(mut self, nodedist: usize) -> Self {
        self.nodedist = nodedist;
        self
    }

    /// Use Unicode box-drawing characters instead of 7-bit ASCII art.
    pub fn with_unicodelines(mut self, unicodelines: bool) -> Self {
        self.unicodelines = unicodelines;
        self
    }

    /// Truncate labels longer than `limit` characters with an ellipsis.
    pub fn with_abbreviate(mut self, limit: Option<usize>) -> Self {
        self.abbreviate = limit;
        self
    }

    /// Wrap labels longer than `maxwidth` characters (`None` disables wrapping).
    pub fn with_maxwidth(mut self, maxwidth: Option<usize>) -> Self {
        self.maxwidth = maxwidth;
        self
    }
}

#[derive(Debug, Clone)]
enum GridNode {
    Internal(String),
    Terminal(String),
}

impl GridNode {
    fn is_internal(&self) -> bool {
        matches!(self, Self::Internal(_))
    }

    fn label(&self) -> &str {
        match self {
            Self::Internal(s) | Self::Terminal(s) => s,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cell {
    Empty,
    VertLine,
    Corner,
    Node(usize),
}

fn center_str(text: &str, width: usize, fill: char) -> String {
    let len = text.chars().count();
    if len >= width {
        return text.to_string();
    }
    let total_pad = width - len;
    // Match Python str.center rounding: odd width puts extra pad on right, even on left.
    let left_pad = if width % 2 == 1 {
        total_pad / 2
    } else {
        total_pad.div_ceil(2)
    };
    let right_pad = total_pad - left_pad;
    let mut out = String::with_capacity(width * fill.len_utf8());
    for _ in 0..left_pad {
        out.push(fill);
    }
    out.push_str(text);
    for _ in 0..right_pad {
        out.push(fill);
    }
    out
}

fn ljust_str(text: &str, width: usize, fill: char) -> String {
    let len = text.chars().count();
    if len >= width {
        return text.to_string();
    }
    let mut out = String::from(text);
    for _ in 0..(width - len) {
        out.push(fill);
    }
    out
}

fn rjust_str(text: &str, width: usize, fill: char) -> String {
    let len = text.chars().count();
    if len >= width {
        return text.to_string();
    }
    let mut out = String::new();
    for _ in 0..(width - len) {
        out.push(fill);
    }
    out.push_str(text);
    out
}

fn wrap_label(label: &str, maxwidth: usize) -> Vec<String> {
    if maxwidth == 0 {
        return vec![label.to_string()];
    }
    let chars: Vec<char> = label.chars().collect();
    if chars.len() <= maxwidth {
        return vec![label.to_string()];
    }
    let mut lines = Vec::new();
    let mut start = 0;
    while start < chars.len() {
        let end = (start + maxwidth).min(chars.len());
        let chunk: String = chars[start..end].iter().collect();
        let trimmed = chunk.trim();
        if !trimmed.is_empty() {
            lines.push(trimmed.to_string());
        }
        start = end;
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

fn crosscell(cur: &str, x: &str) -> String {
    let mut cur_chars: Vec<char> = cur.chars().collect();
    let x_chars: Vec<char> = x.chars().collect();
    if cur_chars.len() < x_chars.len() {
        return x.to_string();
    }
    let cur_len = cur_chars.len();
    let x_len = x_chars.len();
    let splitl = cur_len
        .saturating_sub(cur_len / 2)
        .saturating_sub(x_len / 2)
        .saturating_sub(1);
    let end = (splitl + x_len).min(cur_len);
    for (idx, ch) in x_chars.into_iter().take(end - splitl).enumerate() {
        cur_chars[splitl + idx] = ch;
    }
    cur_chars.into_iter().collect()
}

fn normalize_for_grid<L: fmt::Display, T: fmt::Display>(
    tree: &Tree<L, T>,
) -> (Tree<String, usize>, Vec<String>) {
    let mut sentence = Vec::new();
    let normalized = normalize_node(tree, &mut sentence);
    (normalized, sentence)
}

fn normalize_node<L: fmt::Display, T: fmt::Display>(
    tree: &Tree<L, T>,
    sentence: &mut Vec<String>,
) -> Tree<String, usize> {
    let label = tree.label.to_string();
    if tree.children.is_empty() {
        let idx = sentence.len();
        sentence.push("...".to_string());
        return Tree::new(label, vec![TreeNode::Leaf(idx)]);
    }
    let mut children = Vec::with_capacity(tree.children.len());
    for child in &tree.children {
        match child {
            TreeNode::Node(sub) => children.push(TreeNode::Node(normalize_node(sub, sentence))),
            TreeNode::Leaf(leaf) => {
                let idx = sentence.len();
                sentence.push(leaf.to_string());
                children.push(TreeNode::Leaf(idx));
            }
        }
    }
    Tree::new(label, children)
}

pub(super) fn pretty_print_tree<L: fmt::Display, T: fmt::Display>(
    tree: &Tree<L, T>,
    options: &PrettyPrintOptions,
) -> String {
    let (norm_tree, sentence) = normalize_for_grid(tree);
    if sentence.is_empty() {
        return format!("{}\n", tree.label);
    }

    let scale = 2usize;
    let positions = norm_tree.tree_positions(TreePositionOrder::PreOrder);
    let mut ids: BTreeMap<TreePosition, usize> = BTreeMap::new();
    for (idx, pos) in positions.iter().enumerate() {
        ids.insert(pos.clone(), idx);
    }

    let maxdepth = positions.iter().map(TreePosition::len).max().unwrap_or(0) + 1;
    let mut levels: BTreeMap<usize, Vec<TreePosition>> = BTreeMap::new();
    for level in 0..maxdepth.saturating_sub(1) {
        levels.insert(level, Vec::new());
    }
    let mut terminals: Vec<TreePosition> = Vec::new();
    let mut leaf_spans: BTreeMap<TreePosition, Vec<usize>> = BTreeMap::new();

    for pos in &positions {
        if let Some(sub) = norm_tree.get_subtree(pos) {
            let level = maxdepth.saturating_sub(sub.height());
            levels.entry(level).or_default().push(pos.clone());
            let leaf_vals: Vec<usize> = sub.leaves().into_iter().copied().collect();
            leaf_spans.insert(pos.clone(), leaf_vals);
        } else if let Some(&leaf_idx) = norm_tree.get_leaf(pos) {
            terminals.push(pos.clone());
            leaf_spans.insert(pos.clone(), vec![leaf_idx]);
        }
    }

    for level_nodes in levels.values_mut() {
        level_nodes.sort_by_key(|pos| {
            let span = leaf_spans.get(pos).map(Vec::as_slice).unwrap_or(&[]);
            let min_l = span.iter().copied().min().unwrap_or(0);
            let max_l = span.iter().copied().max().unwrap_or(0);
            max_l.saturating_sub(min_l)
        });
    }
    terminals.sort();

    let mut matrix: Vec<Vec<Cell>> = vec![vec![Cell::Empty; sentence.len() * scale]];
    let mut nodes: BTreeMap<usize, GridNode> = BTreeMap::new();
    let mut childcols: BTreeMap<TreePosition, BTreeSet<(usize, usize)>> = BTreeMap::new();

    for pos in &terminals {
        if let (Some(&leaf_idx), Some(&node_id)) = (norm_tree.get_leaf(pos), ids.get(pos)) {
            let col = leaf_idx * scale;
            matrix[0][col] = Cell::Node(node_id);
            let Some(word) = sentence.get(leaf_idx).cloned() else {
                continue;
            };
            nodes.insert(node_id, GridNode::Terminal(word));
            if let Some(parent) = pos.parent_position() {
                childcols.entry(parent).or_default().insert((0, col));
            }
        }
    }

    let level_keys: Vec<usize> = levels.keys().copied().rev().collect();
    for lvl in level_keys {
        let Some(nodes_at_depth) = levels.get(&lvl) else {
            continue;
        };
        let mut start_of_level = matrix.len();
        let next_row: Vec<Cell> = matrix
            .last()
            .map(|prev| {
                prev.iter()
                    .map(|&cell| match cell {
                        Cell::Corner | Cell::Empty => Cell::Empty,
                        _ => Cell::VertLine,
                    })
                    .collect()
            })
            .unwrap_or_else(|| vec![Cell::Empty; sentence.len() * scale]);
        matrix.push(next_row);

        for pos in nodes_at_depth {
            let Some(&node_id) = ids.get(pos) else {
                continue;
            };
            let Some(sub) = norm_tree.get_subtree(pos) else {
                continue;
            };
            let Some(children_set) = childcols.get(pos).cloned() else {
                continue;
            };
            if children_set.is_empty() {
                continue;
            }
            if node_id == 0 {
                start_of_level = matrix.len();
            }
            let candidates: Vec<usize> = children_set.iter().map(|&(_, col)| col).collect();
            let candidate_set: BTreeSet<usize> = candidates.iter().copied().collect();
            let minidx = candidates.iter().copied().min().unwrap_or(0);
            let maxidx = candidates.iter().copied().max().unwrap_or(0);

            let leaves = leaf_spans.get(pos).map(Vec::as_slice).unwrap_or(&[]);
            let leaf_sum: usize = leaves.iter().sum();
            let mut center = if leaves.is_empty() {
                (minidx + maxidx) / 2
            } else {
                (scale * leaf_sum) / leaves.len()
            };
            if minidx < maxidx && !(minidx < center && center < maxidx) {
                center = candidates.iter().sum::<usize>() / candidates.len();
            }
            if maxidx.saturating_sub(minidx) > 2 * scale {
                center -= center % scale;
                if minidx < maxidx && !(minidx < center && center < maxidx) {
                    center += scale;
                }
            }

            let mut placed: Option<(usize, usize)> = None;
            let mut rowidx = start_of_level;
            while placed.is_none() {
                if rowidx == matrix.len() {
                    let prev = match matrix.last() {
                        Some(row) => row.clone(),
                        None => Vec::new(),
                    };
                    let new_row = prev
                        .into_iter()
                        .map(|cell| match cell {
                            Cell::Corner | Cell::Empty => Cell::Empty,
                            _ => Cell::VertLine,
                        })
                        .collect();
                    matrix.push(new_row);
                }

                if candidates.len() == 1 {
                    placed = Some((rowidx, candidates[0]));
                    break;
                }

                let span_clear = matrix[rowidx][minidx..=maxidx]
                    .iter()
                    .all(|&c| matches!(c, Cell::Empty | Cell::VertLine));
                if span_clear {
                    'search: for n in 0..scale {
                        let mut i = center + n;
                        let mut j = center + n;
                        while j > minidx || i < maxidx {
                            if i < maxidx
                                && (matrix[rowidx][i] == Cell::Empty || candidate_set.contains(&i))
                            {
                                placed = Some((rowidx, i));
                                break 'search;
                            }
                            if j > minidx
                                && (matrix[rowidx][j] == Cell::Empty || candidate_set.contains(&j))
                            {
                                placed = Some((rowidx, j));
                                break 'search;
                            }
                            i += scale;
                            j = j.saturating_sub(scale);
                            if j == 0 && i >= maxidx {
                                break;
                            }
                        }
                    }
                }
                rowidx += 1;
            }

            if let Some((r, c)) = placed {
                for &(_, x) in &children_set {
                    matrix[r][x] = Cell::Corner;
                }
                matrix[r][c] = Cell::Node(node_id);
                nodes.insert(node_id, GridNode::Internal(sub.label.clone()));
                if let Some(parent) = pos.parent_position() {
                    childcols.entry(parent).or_default().insert((r, c));
                }
            }
        }
    }

    // Compact unused columns and rows, then reverse rows so root sits at row 0.
    let col_count = sentence.len() * scale;
    let used_cols: Vec<usize> = (0..col_count)
        .filter(|&c| matrix.iter().any(|row| matches!(row[c], Cell::Node(_))))
        .collect();
    let compacted: Vec<Vec<Cell>> = matrix
        .into_iter()
        .rev()
        .map(|row| used_cols.iter().map(|&c| row[c]).collect::<Vec<_>>())
        .filter(|row| {
            !row.iter()
                .all(|&c| matches!(c, Cell::Empty | Cell::VertLine))
        })
        .collect();

    let mut coords: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    for (r, row) in compacted.iter().enumerate() {
        for (c, &cell) in row.iter().enumerate() {
            if let Cell::Node(id) = cell {
                coords.insert(id, (r, c));
            }
        }
    }

    // Build child -> parent edge map.
    let mut edges: BTreeMap<usize, usize> = BTreeMap::new();
    for pos in &positions {
        if let Some(parent_pos) = pos.parent_position()
            && let (Some(&child_id), Some(&parent_id)) = (ids.get(pos), ids.get(&parent_pos))
        {
            edges.insert(child_id, parent_id);
        }
    }

    render_grid(&nodes, &coords, &edges, options)
}

fn render_grid(
    nodes: &BTreeMap<usize, GridNode>,
    coords: &BTreeMap<usize, (usize, usize)>,
    edges: &BTreeMap<usize, usize>,
    options: &PrettyPrintOptions,
) -> String {
    let (horzline_ch, leftcorner, rightcorner, vertline, tee, bottom, cross, ellipsis) =
        if options.unicodelines {
            (
                '\u{2500}',
                "\u{250c}",
                "\u{2510}",
                " \u{2502} ",
                "\u{2500}\u{252c}\u{2500}",
                "\u{2500}\u{2534}\u{2500}",
                "\u{2500}\u{253c}\u{2500}",
                "\u{2026}",
            )
        } else {
            ('_', " ", " ", " | ", "___", "_|_", "_|_", ".")
        };
    let horzline_str = horzline_ch.to_string();

    let mut grid_rows: BTreeMap<usize, BTreeMap<usize, usize>> = BTreeMap::new();
    let mut max_col_width: BTreeMap<usize, usize> = BTreeMap::new();
    let mut max_row_height: BTreeMap<usize, usize> = BTreeMap::new();
    let mut max_col = 0usize;
    let mut min_child_col: BTreeMap<usize, usize> = BTreeMap::new();
    let mut max_child_col: BTreeMap<usize, usize> = BTreeMap::new();
    let mut child_cols: BTreeMap<usize, BTreeSet<(usize, usize)>> = BTreeMap::new();
    let mut labels: BTreeMap<usize, Vec<String>> = BTreeMap::new();

    for (&node_id, node) in nodes {
        let Some(&(row, col)) = coords.get(&node_id) else {
            continue;
        };
        grid_rows.entry(row).or_default().insert(col, node_id);
        max_col = max_col.max(col);

        let mut text = node.label().to_string();
        if let Some(abbr) = options.abbreviate
            && text.chars().count() > abbr
        {
            let truncated: String = text.chars().take(abbr).collect();
            text = format!("{truncated}{ellipsis}");
        }
        let lines = match options.maxwidth {
            Some(mw) if text.chars().count() > mw => wrap_label(&text, mw),
            _ => text.split('\n').map(ToString::to_string).collect(),
        };
        let longest = lines.iter().map(|l| l.chars().count()).max().unwrap_or(0);
        let h_entry = max_row_height.entry(row).or_insert(1);
        *h_entry = (*h_entry).max(lines.len());
        let w_entry = max_col_width.entry(col).or_insert(3);
        *w_entry = (*w_entry).max(longest);
        labels.insert(node_id, lines);

        if let Some(&parent) = edges.get(&node_id) {
            child_cols.entry(parent).or_default().insert((row, col));
            let min_entry = min_child_col.entry(parent).or_insert(col);
            *min_entry = (*min_entry).min(col);
            let max_entry = max_child_col.entry(parent).or_insert(col);
            *max_entry = (*max_entry).max(col);
        }
    }

    let max_row = grid_rows.keys().copied().max().unwrap_or(0);
    let mut result: Vec<String> = Vec::new();
    let row_keys: Vec<usize> = grid_rows.keys().copied().rev().collect();

    for row in row_keys {
        let row_height = max_row_height.get(&row).copied().unwrap_or(1);
        let mut noderows: Vec<Vec<String>> = (0..row_height)
            .map(|_| {
                (0..=max_col)
                    .map(|c| " ".repeat(max_col_width.get(&c).copied().unwrap_or(3)))
                    .collect()
            })
            .collect();
        let mut branchrow: Vec<String> = (0..=max_col)
            .map(|c| " ".repeat(max_col_width.get(&c).copied().unwrap_or(3)))
            .collect();

        if let Some(cols_in_row) = grid_rows.get(&row) {
            for (&col, &node_id) in cols_in_row {
                let Some(node) = nodes.get(&node_id) else {
                    continue;
                };
                let col_w = max_col_width.get(&col).copied().unwrap_or(3);
                if node.is_internal() {
                    if let (Some(&min_c), Some(&max_c)) =
                        (min_child_col.get(&node_id), max_child_col.get(&node_id))
                        && min_c < max_c
                    {
                        let min_w = max_col_width.get(&min_c).copied().unwrap_or(3);
                        let max_w = max_col_width.get(&max_c).copied().unwrap_or(3);
                        let a = min_w.div_ceil(2).saturating_sub(1);
                        let b = max_w / 2;
                        let left_cell = format!("{}{}", " ".repeat(a), leftcorner);
                        let right_cell = format!("{}{}", rightcorner, " ".repeat(b));
                        branchrow[min_c] = ljust_str(&left_cell, min_w, horzline_ch);
                        branchrow[max_c] = rjust_str(&right_cell, max_w, horzline_ch);

                        let bcols: BTreeSet<usize> = match child_cols.get(&node_id) {
                            Some(set) => set.iter().map(|&(_, c)| c).collect(),
                            None => BTreeSet::new(),
                        };
                        for (mid, slot) in
                            branchrow.iter_mut().enumerate().take(max_c).skip(min_c + 1)
                        {
                            let mid_w = max_col_width.get(&mid).copied().unwrap_or(3);
                            let line = if mid == col && bcols.contains(&mid) {
                                cross
                            } else if mid == col {
                                bottom
                            } else if bcols.contains(&mid) {
                                tee
                            } else {
                                &horzline_str
                            };
                            *slot = center_str(line, mid_w, horzline_ch);
                        }
                    } else {
                        branchrow[col] = crosscell(&branchrow[col], vertline);
                    }
                }

                let node_lines = labels.get(&node_id).map(Vec::as_slice).unwrap_or(&[]);
                let has_children = child_cols.get(&node_id).is_some_and(|s| !s.is_empty());
                for (x, noderow) in noderows.iter_mut().enumerate().take(row_height) {
                    if let Some(line) = node_lines.get(x) {
                        noderow[col] = center_str(line, col_w, ' ');
                    } else {
                        let filler = if has_children { vertline } else { " " };
                        noderow[col] = center_str(filler, col_w, ' ');
                    }
                }
            }
        }

        if row != max_row {
            for (&n_id, &(child_row, col)) in coords {
                if n_id > 0
                    && let Some(&parent_id) = edges.get(&n_id)
                    && let Some(&(parent_row, _)) = coords.get(&parent_id)
                    && parent_row < row
                    && row < child_row
                {
                    branchrow[col] = crosscell(&branchrow[col], vertline);
                    let occupied = grid_rows.get(&row).is_some_and(|m| m.contains_key(&col));
                    if !occupied {
                        for noderow in &mut noderows {
                            noderow[col] = crosscell(&noderow[col], vertline);
                        }
                    }
                }
            }

            let mut joined_branch = String::new();
            for idx in 0..branchrow.len() {
                let a = &branchrow[idx];
                let b = branchrow.get(idx + 1).map(String::as_str).unwrap_or(" ");
                let a_last = a.chars().last().unwrap_or(' ');
                let b_first = b.chars().next().unwrap_or(' ');
                let fill = if a_last != ' ' { a_last } else { b_first };
                joined_branch.push_str(a);
                for _ in 0..options.nodedist {
                    joined_branch.push(fill);
                }
            }
            result.push(joined_branch.trim_end().to_string());
        }

        let sep = " ".repeat(options.nodedist);
        for noderow in noderows.into_iter().rev() {
            result.push(noderow.join(&sep).trim_end().to_string());
        }
    }

    result.reverse();
    let mut out = result.join("\n");
    out.push('\n');
    out
}
