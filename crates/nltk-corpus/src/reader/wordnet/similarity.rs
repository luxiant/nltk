//! Path-based and Information Content (IC) semantic similarity metrics for WordNet synsets.

use std::collections::{BTreeMap, VecDeque};

use nltk_resf_infra::{NltkError, Result};

use super::ic::WordNetIc;
use super::store::WordNetStore;
use super::{Synset, SynsetId, WORDNET_INF, WordNetPos};

/// Taxonomy node representing either a concrete synset or a simulated `*ROOT*` node (`None`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum TaxNode {
    Synset(SynsetId),
    SimulatedRoot,
}

/// Compute shortest distances from `start` to all reachable broader ancestors (BFS).
fn shortest_hypernym_paths(
    store: &WordNetStore,
    start: TaxNode,
    simulate_root: bool,
) -> Result<BTreeMap<TaxNode, usize>> {
    let mut dists: BTreeMap<TaxNode, usize> = BTreeMap::new();
    match start {
        TaxNode::SimulatedRoot => {
            dists.insert(TaxNode::SimulatedRoot, 0);
            return Ok(dists);
        }
        TaxNode::Synset(start_id) => {
            let mut queue: VecDeque<(SynsetId, usize)> = VecDeque::new();
            queue.push_back((start_id, 0));
            while let Some((curr, depth)) = queue.pop_front() {
                if dists.contains_key(&TaxNode::Synset(curr)) {
                    continue;
                }
                if depth > store.limits.max_closure_depth {
                    return Err(NltkError::domain(
                        "wordnet",
                        format!(
                            "hypernym BFS exceeded max_closure_depth ({})",
                            store.limits.max_closure_depth
                        ),
                    ));
                }
                dists.insert(TaxNode::Synset(curr), depth);
                let next_depth = depth.saturating_add(1);
                for parent in store.broader_ids(curr) {
                    if !dists.contains_key(&TaxNode::Synset(parent)) {
                        queue.push_back((parent, next_depth));
                    }
                }
            }
            if simulate_root {
                let max_d = dists.values().copied().max().unwrap_or(0);
                dists.insert(TaxNode::SimulatedRoot, max_d.saturating_add(1));
            }
        }
    }
    Ok(dists)
}

/// Shortest path distance (in edges) between two taxonomy nodes.
fn shortest_distance_nodes(
    store: &WordNetStore,
    a: TaxNode,
    b: TaxNode,
    simulate_root: bool,
) -> Result<Option<usize>> {
    if a == b {
        return Ok(Some(0));
    }
    let d1 = shortest_hypernym_paths(store, a, simulate_root)?;
    let d2 = shortest_hypernym_paths(store, b, simulate_root)?;
    let mut best: Option<usize> = None;
    for (node, dist1) in d1 {
        if let Some(&dist2) = d2.get(&node) {
            let total = dist1.saturating_add(dist2);
            best = Some(match best {
                Some(prev) => prev.min(total),
                None => total,
            });
        }
    }
    Ok(best)
}

/// Shortest path distance between two [`Synset`] instances in the hypernym taxonomy.
pub(crate) fn shortest_path_distance(
    a: &Synset,
    b: &Synset,
    simulate_root: bool,
) -> Result<Option<usize>> {
    if a.id() == b.id() {
        return Ok(Some(0));
    }
    shortest_distance_nodes(
        a.store_ref(),
        TaxNode::Synset(a.id()),
        TaxNode::Synset(b.id()),
        simulate_root,
    )
}

// DD:DQ-86 — Implement WordNet path_similarity with simulate_root parity.
/// Path distance similarity: `1.0 / (distance + 1)`.
pub(crate) fn path_similarity(a: &Synset, b: &Synset, simulate_root: bool) -> Result<Option<f64>> {
    let store = a.store_ref();
    let eff_sim = simulate_root && (store.needs_root(a.pos()) || store.needs_root(b.pos()));
    let dist = shortest_path_distance(a, b, eff_sim)?;
    Ok(dist.map(|d| 1.0 / ((d as f64) + 1.0)))
}

// DD:DQ-86 — Implement Leacock-Chodorow similarity (-ln((distance + 1) / (2 * max_depth))).
/// Leacock-Chodorow similarity; rejects differing POS with [`NltkError::InvalidArgument`].
pub(crate) fn lch_similarity(a: &Synset, b: &Synset, simulate_root: bool) -> Result<Option<f64>> {
    if a.pos() != b.pos() {
        return Err(NltkError::invalid_argument(
            "other",
            format!(
                "computing lch_similarity requires `{}` and `{}` to have the same part of speech",
                a.name(),
                b.name()
            ),
        ));
    }
    let store = a.store_ref();
    let need_root = store.needs_root(a.pos());
    let depth = store.taxonomy_max_depth(a.pos(), need_root)?;
    if depth == 0 {
        return Ok(None);
    }
    let dist = shortest_path_distance(a, b, simulate_root && need_root)?;
    Ok(dist.map(|d| -(((d as f64) + 1.0) / (2.0 * (depth as f64))).ln()))
}

// DD:DQ-86 — Implement Wu-Palmer similarity using lowest_common_hypernyms(use_min_depth=true) and 1-based root depth.
/// Wu-Palmer similarity based on LCS depth and shortest distances from each synset to the LCS.
pub(crate) fn wup_similarity(a: &Synset, b: &Synset, simulate_root: bool) -> Result<Option<f64>> {
    let store = a.store_ref();
    let need_root = store.needs_root(a.pos()) || store.needs_root(b.pos());
    let eff_sim = simulate_root && need_root;

    // Collect common hypernyms using the same min_depth LCS tie-breaking as NLTK.
    let common = a.common_hypernyms(b)?;
    let mut best_depth: Option<usize> = None;
    let mut subsumers: Vec<TaxNode> = Vec::new();

    for ss in &common {
        let d = ss.min_depth()?;
        match best_depth {
            None => {
                best_depth = Some(d);
                subsumers.push(TaxNode::Synset(ss.id()));
            }
            Some(bd) if d > bd => {
                best_depth = Some(d);
                subsumers.clear();
                subsumers.push(TaxNode::Synset(ss.id()));
            }
            Some(bd) if d == bd => {
                subsumers.push(TaxNode::Synset(ss.id()));
            }
            Some(_) => {}
        }
    }

    if eff_sim {
        // Simulated `*ROOT*` has min_depth == 0.
        match best_depth {
            None => {
                subsumers.push(TaxNode::SimulatedRoot);
            }
            Some(0) => {
                subsumers.push(TaxNode::SimulatedRoot);
            }
            Some(_) => {}
        }
    }

    if subsumers.is_empty() {
        return Ok(None);
    }

    // Sort deterministically by canonical name (`*ROOT*` sorts before letters just like ASCII '*' < 'a').
    subsumers.sort_by(|lhs, rhs| {
        let lhs_name = tax_node_name(store, *lhs);
        let rhs_name = tax_node_name(store, *rhs);
        lhs_name.cmp(rhs_name)
    });

    let self_node = TaxNode::Synset(a.id());
    let subsumer = if subsumers.contains(&self_node) {
        self_node
    } else {
        subsumers[0]
    };

    let subsumer_max_depth = match subsumer {
        TaxNode::SimulatedRoot => 0usize,
        TaxNode::Synset(sid) => Synset::from_parts(sid, a.store_arc()).max_depth()?,
    };
    let depth = (subsumer_max_depth as f64) + 1.0;

    let Some(d1) = shortest_distance_nodes(store, TaxNode::Synset(a.id()), subsumer, eff_sim)?
    else {
        return Ok(None);
    };
    let Some(d2) = shortest_distance_nodes(store, TaxNode::Synset(b.id()), subsumer, eff_sim)?
    else {
        return Ok(None);
    };

    let len1 = (d1 as f64) + depth;
    let len2 = (d2 as f64) + depth;
    let denom = len1 + len2;
    if denom == 0.0 {
        return Ok(Some(0.0));
    }
    Ok(Some((2.0 * depth) / denom))
}

fn tax_node_name(store: &WordNetStore, node: TaxNode) -> &str {
    match node {
        TaxNode::SimulatedRoot => "*ROOT*",
        TaxNode::Synset(id) => store.get_synset(id).map(|r| r.name.as_str()).unwrap_or(""),
    }
}

// DD:DQ-86 — Compute WordNet information content with explicit validation against missing POS and zero root count.
/// Compute `-ln(count(synset) / count(root))`, returning [`WORDNET_INF`] when `count(synset) == 0.0`.
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
pub fn information_content(synset: &Synset, ic: &WordNetIc) -> Result<f64> {
    let pos = if synset.pos() == WordNetPos::AdjectiveSatellite {
        WordNetPos::Adjective
    } else {
        synset.pos()
    };
    let Some(pos_map) = ic.pos_counts(pos) else {
        return Err(NltkError::invalid_argument(
            "ic",
            format!("information content table has no entries for part-of-speech `{pos}`"),
        ));
    };
    let count = pos_map.get(&synset.offset()).copied().unwrap_or(0.0);
    if !count.is_finite() || count < 0.0 {
        return Err(NltkError::invalid_argument(
            "ic",
            "information content entry must be finite and non-negative",
        ));
    }
    if count == 0.0 {
        return Ok(WORDNET_INF);
    }
    let root_count = pos_map.get(&0).copied().unwrap_or(0.0);
    if !root_count.is_finite() || root_count <= 0.0 {
        return Err(NltkError::invalid_argument(
            "ic",
            format!("information content root count for part-of-speech `{pos}` must be positive"),
        ));
    }
    let ratio = count / root_count;
    if !ratio.is_finite() || ratio <= 0.0 {
        return Err(NltkError::invalid_argument(
            "ic",
            "information content probability ratio must be positive and finite",
        ));
    }
    Ok(-ratio.ln())
}

fn lcs_ic(a: &Synset, b: &Synset, ic: &WordNetIc) -> Result<(f64, f64, f64)> {
    if a.pos() != b.pos() {
        return Err(NltkError::invalid_argument(
            "other",
            format!(
                "computing least common subsumer IC requires `{}` and `{}` to have the same part of speech",
                a.name(),
                b.name()
            ),
        ));
    }
    let ic1 = information_content(a, ic)?;
    let ic2 = information_content(b, ic)?;
    let subsumers = a.common_hypernyms(b)?;
    let subsumer_ic = if subsumers.is_empty() {
        0.0
    } else {
        let mut max_ic = f64::NEG_INFINITY;
        for s in &subsumers {
            let val = information_content(s, ic)?;
            if val > max_ic {
                max_ic = val;
            }
        }
        if max_ic.is_finite() { max_ic } else { 0.0 }
    };
    Ok((ic1, ic2, subsumer_ic))
}

// DD:DQ-86 — Implement Resnik similarity (IC of the most informative common subsumer).
/// Resnik similarity: `IC(lcs)`.
pub(crate) fn res_similarity(a: &Synset, b: &Synset, ic: &WordNetIc) -> Result<f64> {
    let (_, _, lcs) = lcs_ic(a, b, ic)?;
    Ok(lcs)
}

// DD:DQ-86 — Implement Jiang-Conrath similarity with WORDNET_INF zero-denominator parity.
/// Jiang-Conrath similarity: `1.0 / (IC(s1) + IC(s2) - 2 * IC(lcs))`.
pub(crate) fn jcn_similarity(a: &Synset, b: &Synset, ic: &WordNetIc) -> Result<f64> {
    if a.id() == b.id() {
        return Ok(WORDNET_INF);
    }
    let (ic1, ic2, lcs) = lcs_ic(a, b, ic)?;
    if ic1 == 0.0 || ic2 == 0.0 {
        return Ok(0.0);
    }
    let diff = ic1 + ic2 - 2.0 * lcs;
    if diff == 0.0 {
        return Ok(WORDNET_INF);
    }
    Ok(1.0 / diff)
}

// DD:DQ-86 — Implement Lin similarity with explicit zero-denominator guard returning 0.0.
/// Lin similarity: `2.0 * IC(lcs) / (IC(s1) + IC(s2))`.
pub(crate) fn lin_similarity(a: &Synset, b: &Synset, ic: &WordNetIc) -> Result<f64> {
    let (ic1, ic2, lcs) = lcs_ic(a, b, ic)?;
    let denom = ic1 + ic2;
    if denom == 0.0 {
        return Ok(0.0);
    }
    Ok((2.0 * lcs) / denom)
}
