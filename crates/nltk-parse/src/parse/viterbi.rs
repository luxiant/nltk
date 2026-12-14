//! Bottom-up dynamic programming [`ViterbiParser`] for [`PCFG`] grammars.

use std::collections::BTreeMap;

use nltk_resf_core::grammar::{PCFG, Symbol};
use nltk_resf_core::probability::NINF;
use nltk_resf_core::tree::{ProbabilisticTree, Tree, TreeNode};
use nltk_resf_infra::{NltkError, Result};

use crate::limits::ParseLimits;
use crate::parse::api::ProbabilisticParserI;

fn parse_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("parse", msg)
}

#[derive(Debug, Clone)]
enum ViterbiEntry {
    Leaf(String),
    Subtree {
        tree: Tree<String, String>,
        logprob: f64,
    },
}

impl ViterbiEntry {
    fn logprob(&self) -> f64 {
        match self {
            Self::Leaf(_) => 0.0,
            Self::Subtree { logprob, .. } => *logprob,
        }
    }

    fn to_tree_node(&self) -> TreeNode<String, String> {
        match self {
            Self::Leaf(tok) => TreeNode::Leaf(tok.clone()),
            Self::Subtree { tree, .. } => TreeNode::Node(tree.clone()),
        }
    }
}

pub(crate) fn log2_to_prob_saturated(logprob: f64) -> f64 {
    if !logprob.is_finite() || logprob <= NINF {
        return 0.0;
    }
    let p = 2.0_f64.powf(logprob);
    if !p.is_finite() || p <= 0.0 {
        0.0
    } else if p >= 1.0 {
        1.0
    } else {
        p
    }
}

// DD:DQ-122 — Enforce ParseLimits::max_tokens and max_steps against combinatorial RHS explosion.
// DD:DQ-127 — Implement ViterbiParser using internal log2 accumulation, strict > unary convergence,
//             and underflow saturation to 0.0.
/// Bottom-up dynamic programming [`PCFG`] parser finding the single highest-probability parse tree.
#[derive(Debug, Clone)]
pub struct ViterbiParser {
    grammar: PCFG,
    limits: ParseLimits,
}

impl ViterbiParser {
    /// Construct a new [`ViterbiParser`] with [`ParseLimits::default`].
    pub fn new(grammar: PCFG) -> Self {
        Self {
            grammar,
            limits: ParseLimits::default(),
        }
    }

    /// Construct a [`ViterbiParser`] with explicit [`ParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn with_limits(grammar: PCFG, limits: ParseLimits) -> Result<Self> {
        limits.validate()?;
        Ok(Self { grammar, limits })
    }

    /// Borrow the active [`ParseLimits`].
    pub fn limits(&self) -> &ParseLimits {
        &self.limits
    }

    fn add_constituents_spanning(
        &self,
        span: (usize, usize),
        constituents: &mut BTreeMap<(usize, usize, Symbol), ViterbiEntry>,
        steps: &mut usize,
    ) -> Result<()> {
        let mut changed = true;
        while changed {
            changed = false;
            let mut updates: Vec<(Symbol, Tree<String, String>, f64)> = Vec::new();

            for prod in self.grammar.productions() {
                let prod_logprob = prod.logprob();
                if !prod_logprob.is_finite() && prod_logprob != NINF {
                    return Err(NltkError::invalid_argument(
                        "grammar",
                        "PCFG production has non-finite log-probability",
                    ));
                }

                let mut matched_children: Vec<Vec<ViterbiEntry>> = Vec::new();
                let mut current: Vec<ViterbiEntry> = Vec::with_capacity(prod.rhs().len());
                self.match_rhs(
                    prod.rhs(),
                    span,
                    constituents,
                    &mut current,
                    &mut matched_children,
                    steps,
                )?;

                for children in matched_children {
                    let mut total_logprob = prod_logprob;
                    let mut nodes = Vec::with_capacity(children.len());
                    for child in children {
                        let clp = child.logprob();
                        if total_logprob <= NINF || clp <= NINF {
                            total_logprob = NINF;
                        } else {
                            total_logprob += clp;
                        }
                        nodes.push(child.to_tree_node());
                    }
                    let tree = Tree::new(prod.lhs().symbol().to_owned(), nodes);
                    updates.push((Symbol::Nonterminal(prod.lhs().clone()), tree, total_logprob));
                }
            }

            for (lhs_sym, tree, logprob) in updates {
                let key = (span.0, span.1, lhs_sym);
                // Strict `>` comparison guarantees automatic termination on unary cycles
                // (`A -> A [p]` always satisfies `logprob + log2(p) <= logprob`).
                let should_replace = match constituents.get(&key) {
                    None => true,
                    Some(existing) => logprob > existing.logprob(),
                };
                if should_replace {
                    constituents.insert(key, ViterbiEntry::Subtree { tree, logprob });
                    changed = true;
                }
            }
        }
        Ok(())
    }

    fn match_rhs(
        &self,
        rhs: &[Symbol],
        span: (usize, usize),
        constituents: &BTreeMap<(usize, usize, Symbol), ViterbiEntry>,
        current: &mut Vec<ViterbiEntry>,
        out: &mut Vec<Vec<ViterbiEntry>>,
        steps: &mut usize,
    ) -> Result<()> {
        *steps += 1;
        if *steps > self.limits.max_steps {
            return Err(parse_err(format!(
                "ViterbiParser exceeded max_steps ({}); grammar may have combinatorial RHS splits",
                self.limits.max_steps
            )));
        }

        let (start, end) = span;
        if start >= end && rhs.is_empty() {
            out.push(current.clone());
            return Ok(());
        }
        if start >= end || rhs.is_empty() {
            return Ok(());
        }

        if rhs.len() == 1 {
            if let Some(entry) = constituents.get(&(start, end, rhs[0].clone())) {
                current.push(entry.clone());
                out.push(current.clone());
                current.pop();
            }
            return Ok(());
        }

        for split in start..=end {
            if let Some(left) = constituents.get(&(start, split, rhs[0].clone())) {
                current.push(left.clone());
                self.match_rhs(&rhs[1..], (split, end), constituents, current, out, steps)?;
                current.pop();
            }
        }
        Ok(())
    }
}

impl ProbabilisticParserI for ViterbiParser {
    fn grammar(&self) -> &PCFG {
        &self.grammar
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<ProbabilisticTree<String, String>>> {
        self.limits.check_token_count(tokens.len())?;
        self.grammar.check_coverage(tokens)?;

        let mut constituents: BTreeMap<(usize, usize, Symbol), ViterbiEntry> = BTreeMap::new();
        for (idx, &tok) in tokens.iter().enumerate() {
            constituents.insert(
                (idx, idx + 1, Symbol::Terminal(tok.to_owned())),
                ViterbiEntry::Leaf(tok.to_owned()),
            );
        }

        let mut steps = 0usize;
        let n = tokens.len();

        // Populate zero-width (epsilon) constituents if any exist.
        if self
            .grammar
            .productions()
            .iter()
            .any(|p| p.rhs().is_empty())
        {
            for pos in 0..=n {
                self.add_constituents_spanning((pos, pos), &mut constituents, &mut steps)?;
            }
        }

        for length in 1..=n {
            for start in 0..=(n - length) {
                self.add_constituents_spanning(
                    (start, start + length),
                    &mut constituents,
                    &mut steps,
                )?;
            }
        }

        let start_key = (0, n, Symbol::Nonterminal(self.grammar.start().clone()));
        match constituents.get(&start_key) {
            Some(ViterbiEntry::Subtree { tree, logprob }) => {
                let prob = log2_to_prob_saturated(*logprob);
                Ok(vec![ProbabilisticTree::from_tree(tree.clone(), prob)?])
            }
            _ => Ok(Vec::new()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn viterbi_finds_most_probable_parse_and_handles_unary_cycles_and_underflow() {
        let pcfg = PCFG::from_string(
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
        .unwrap();

        let parser = ViterbiParser::new(pcfg);
        let parses = parser
            .parse(&["I", "saw", "the", "man", "with", "my", "telescope"])
            .unwrap();
        assert_eq!(parses.len(), 1);
        // Expected probability for NP-attachment (0.25 vs VP-attachment 0.1):
        // S->NP VP (1.0) * NP->'I' (0.15) * VP->V NP (0.7) * V->'saw' (0.65)
        // * NP->NP PP (0.25) * NP->Det N (0.5) * Det->'the' (0.8) * N->'man' (0.5)
        // * PP->P NP (1.0) * P->'with' (0.61) * NP->Det N (0.5) * Det->'my' (0.2) * N->'telescope' (0.5)
        let expected_p =
            1.0 * 0.15 * 0.7 * 0.65 * 0.25 * 0.5 * 0.8 * 0.5 * 1.0 * 0.61 * 0.5 * 0.2 * 0.5;
        assert!((parses[0].prob() - expected_p).abs() < 1e-12);

        // Unary cycle A -> A [0.5] | 'a' [0.5] terminates automatically via strict >.
        let cyclic = PCFG::from_string("S -> S [0.5] | 'a' [0.5]").unwrap();
        let cp = ViterbiParser::new(cyclic);
        let res = cp.parse(&["a"]).unwrap();
        assert_eq!(res.len(), 1);
        assert!((res[0].prob() - 0.5).abs() < 1e-12);

        // Extreme log2 underflow saturates cleanly to 0.0 without NaN or panic.
        assert_eq!(log2_to_prob_saturated(-2000.0), 0.0);
        assert_eq!(log2_to_prob_saturated(NINF), 0.0);
    }
}
