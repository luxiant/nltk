//! Deterministic compact (`Display`) and multi-line FVM (`pformat`) formatters for [`FeatStruct`].

use std::collections::{BTreeMap, BTreeSet};

use super::{FeatKey, FeatNode, FeatStruct, FeatValue, NodeId};

fn find_reentrances(fs: &FeatStruct) -> BTreeSet<NodeId> {
    let mut seen = BTreeSet::new();
    let mut reentrant = BTreeSet::new();
    collect_reentrances(fs, fs.root(), &mut seen, &mut reentrant);
    reentrant
}

fn collect_reentrances(
    fs: &FeatStruct,
    node_id: NodeId,
    seen: &mut BTreeSet<NodeId>,
    reentrant: &mut BTreeSet<NodeId>,
) {
    if !seen.insert(node_id) {
        reentrant.insert(node_id);
        return;
    }
    let Some(node) = fs.node(node_id) else {
        return;
    };
    match node {
        FeatNode::Dict(map) => {
            for val in map.values() {
                if let FeatValue::Ref(child) = val {
                    collect_reentrances(fs, *child, seen, reentrant);
                }
            }
        }
        FeatNode::List(items) => {
            for val in items {
                if let FeatValue::Ref(child) = val {
                    collect_reentrances(fs, *child, seen, reentrant);
                }
            }
        }
    }
}

pub(super) fn format_compact(fs: &FeatStruct) -> String {
    let reentrant = find_reentrances(fs);
    let mut assigned = BTreeMap::new();
    format_compact_node(fs, fs.root(), &reentrant, &mut assigned)
}

fn format_compact_node(
    fs: &FeatStruct,
    node_id: NodeId,
    reentrant: &BTreeSet<NodeId>,
    assigned: &mut BTreeMap<NodeId, usize>,
) -> String {
    let tag_prefix = if reentrant.contains(&node_id) {
        let next_tag = assigned.len() + 1;
        let tag = *assigned.entry(node_id).or_insert(next_tag);
        format!("({tag})")
    } else {
        String::new()
    };

    let Some(node) = fs.node(node_id) else {
        return format!("{tag_prefix}[]");
    };

    match node {
        FeatNode::Dict(map) => {
            let mut prefix = String::new();
            let mut suffix = String::new();
            let mut segments = Vec::new();

            for (key, val) in map {
                if let FeatValue::Ref(child) = val
                    && let Some(existing_tag) = assigned.get(child)
                {
                    segments.push(format!("{key}->({existing_tag})"));
                    continue;
                }

                if *key == FeatKey::Type && prefix.is_empty() {
                    match val {
                        FeatValue::String(s) => {
                            prefix = s.clone();
                            continue;
                        }
                        FeatValue::Variable(v) => {
                            prefix = v.to_string();
                            continue;
                        }
                        _ => {}
                    }
                }

                if *key == FeatKey::Slash && suffix.is_empty() {
                    match val {
                        FeatValue::Variable(v) => {
                            suffix = format!("/{v}");
                            continue;
                        }
                        FeatValue::Ref(child) => {
                            let child_str = format_compact_node(fs, *child, reentrant, assigned);
                            suffix = format!("/{child_str}");
                            continue;
                        }
                        _ => {}
                    }
                }

                match val {
                    FeatValue::Bool(true) => segments.push(format!("+{key}")),
                    FeatValue::Bool(false) => segments.push(format!("-{key}")),
                    FeatValue::Variable(v) => segments.push(format!("{key}={v}")),
                    FeatValue::Expression(e) => segments.push(format!("{key}=<{e}>")),
                    FeatValue::String(s) => segments.push(format!("{key}={}", quote_single(s))),
                    FeatValue::Int(n) => segments.push(format!("{key}={n}")),
                    FeatValue::None => segments.push(format!("{key}=None")),
                    FeatValue::Ref(child) => {
                        let child_str = format_compact_node(fs, *child, reentrant, assigned);
                        segments.push(format!("{key}={child_str}"));
                    }
                }
            }

            format!("{tag_prefix}{prefix}[{}]{suffix}", segments.join(", "))
        }
        FeatNode::List(items) => {
            let mut segments = Vec::with_capacity(items.len());
            for val in items {
                match val {
                    FeatValue::Ref(child) => {
                        if let Some(existing_tag) = assigned.get(child) {
                            segments.push(format!("->({existing_tag})"));
                        } else {
                            segments.push(format_compact_node(fs, *child, reentrant, assigned));
                        }
                    }
                    FeatValue::Variable(v) => segments.push(v.to_string()),
                    FeatValue::Expression(e) => segments.push(e.to_string()),
                    FeatValue::String(s) => segments.push(quote_single(s)),
                    FeatValue::Int(n) => segments.push(n.to_string()),
                    FeatValue::Bool(true) => segments.push("True".to_string()),
                    FeatValue::Bool(false) => segments.push("False".to_string()),
                    FeatValue::None => segments.push("None".to_string()),
                }
            }
            format!("{tag_prefix}[{}]", segments.join(", "))
        }
    }
}

pub(super) fn format_fvm(fs: &FeatStruct) -> String {
    let reentrant = find_reentrances(fs);
    let mut assigned = BTreeMap::new();
    match fs.node(fs.root()) {
        Some(FeatNode::List(_)) => format_compact_node(fs, fs.root(), &reentrant, &mut assigned),
        _ => format_fvm_dict(fs, fs.root(), &reentrant, &mut assigned).join("\n"),
    }
}

fn format_fvm_dict(
    fs: &FeatStruct,
    node_id: NodeId,
    reentrant: &BTreeSet<NodeId>,
    assigned: &mut BTreeMap<NodeId, usize>,
) -> Vec<String> {
    let my_tag = if reentrant.contains(&node_id) {
        let next_tag = assigned.len() + 1;
        Some(*assigned.entry(node_id).or_insert(next_tag))
    } else {
        None
    };

    let Some(FeatNode::Dict(map)) = fs.node(node_id) else {
        return vec![format_compact_node(fs, node_id, reentrant, assigned)];
    };

    if map.is_empty() {
        return match my_tag {
            Some(tag) => vec![format!("({tag}) []")],
            None => vec!["[]".to_string()],
        };
    }

    let max_key_len = map
        .keys()
        .map(|k| k.as_str().chars().count())
        .max()
        .unwrap_or(0);

    let mut lines: Vec<String> = Vec::new();
    for (key, val) in map {
        let key_str = key.as_str();
        let pad = max_key_len.saturating_sub(key_str.chars().count());
        let padded_key = format!("{key_str}{}", " ".repeat(pad));

        match val {
            FeatValue::Variable(v) => lines.push(format!("{padded_key} = {v}")),
            FeatValue::Expression(e) => lines.push(format!("{padded_key} = <{e}>")),
            FeatValue::String(s) => lines.push(format!("{padded_key} = {}", quote_single(s))),
            FeatValue::Int(n) => lines.push(format!("{padded_key} = {n}")),
            FeatValue::Bool(true) => lines.push(format!("{padded_key} = True")),
            FeatValue::Bool(false) => lines.push(format!("{padded_key} = False")),
            FeatValue::None => lines.push(format!("{padded_key} = None")),
            FeatValue::Ref(child) => {
                if let Some(existing_tag) = assigned.get(child) {
                    lines.push(format!("{padded_key} -> ({existing_tag})"));
                } else if matches!(fs.node(*child), Some(FeatNode::List(_))) {
                    let list_str = format_compact_node(fs, *child, reentrant, assigned);
                    lines.push(format!("{padded_key} = {list_str}"));
                } else {
                    if let Some(last) = lines.last()
                        && !last.is_empty()
                    {
                        lines.push(String::new());
                    }
                    let mut child_lines = format_fvm_dict(fs, *child, reentrant, assigned);
                    let indent = " ".repeat(max_key_len + 3);
                    for line in &mut child_lines {
                        *line = format!("{indent}{line}");
                    }
                    let mid = child_lines.len().saturating_sub(1) / 2;
                    if let Some(mid_line) = child_lines.get_mut(mid) {
                        let suffix = mid_line.chars().skip(max_key_len + 2).collect::<String>();
                        *mid_line = format!("{padded_key} ={suffix}");
                    }
                    lines.extend(child_lines);
                    lines.push(String::new());
                }
            }
        }
    }

    if lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }

    let max_line_len = lines.iter().map(|l| l.chars().count()).max().unwrap_or(0);
    let mut boxed: Vec<String> = lines
        .into_iter()
        .map(|line| {
            let pad = max_line_len.saturating_sub(line.chars().count());
            format!("[ {line}{} ]", " ".repeat(pad))
        })
        .collect();

    if let Some(tag) = my_tag {
        let tag_str = format!("({tag}) ");
        let tag_len = tag_str.chars().count();
        let blank = " ".repeat(tag_len);
        for line in &mut boxed {
            *line = format!("{blank}{line}");
        }
        let mid = boxed.len().saturating_sub(1) / 2;
        if let Some(mid_line) = boxed.get_mut(mid) {
            let suffix = mid_line.chars().skip(tag_len).collect::<String>();
            *mid_line = format!("{tag_str}{suffix}");
        }
    }

    boxed
}

fn quote_single(s: &str) -> String {
    if s.contains('\'') && !s.contains('"') {
        let escaped = escape_str(s, '"');
        return format!("\"{escaped}\"");
    }
    let escaped = escape_str(s, '\'');
    format!("'{escaped}'")
}

fn escape_str(s: &str, quote: char) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if ch == quote => {
                out.push('\\');
                out.push(ch);
            }
            other => out.push(other),
        }
    }
    out
}
