//! Top-down recursive descent CFG parsers: non-recursive stack-based [`RecursiveDescentParser`]
//! and pure state-machine [`SteppingRecursiveDescentParser`].

use std::collections::BTreeMap;

use nltk_resf_core::grammar::{CFG, Production, Symbol};
use nltk_resf_core::tree::{ImmutableTree, Tree, TreeNode, TreeNodeMut, TreeNodeRef, TreePosition};
use nltk_resf_infra::{NltkError, Result};

use crate::limits::ParseLimits;
use crate::parse::api::ParserI;

fn parse_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("parse", msg)
}

fn production_to_tree(prod: &Production) -> Tree<String, String> {
    let mut children = Vec::with_capacity(prod.rhs().len());
    for sym in prod.rhs() {
        match sym {
            Symbol::Nonterminal(nt) => {
                children.push(TreeNode::Node(Tree::new(
                    nt.symbol().to_owned(),
                    Vec::new(),
                )));
            }
            Symbol::Terminal(term) => {
                children.push(TreeNode::Leaf(term.clone()));
            }
            _ => {}
        }
    }
    Tree::new(prod.lhs().symbol().to_owned(), children)
}

fn replace_tree_at(
    tree: &Tree<String, String>,
    pos: &TreePosition,
    replacement: Tree<String, String>,
) -> Result<Tree<String, String>> {
    if pos.is_root() {
        return Ok(replacement);
    }
    let mut cloned = tree.clone();
    match cloned.get_position_mut(pos) {
        Some(TreeNodeMut::Node(slot)) => {
            *slot = replacement;
            Ok(cloned)
        }
        _ => Err(parse_err("invalid tree frontier position during expansion")),
    }
}

// DD:DQ-122 — Enforce ParseLimits (max_tokens, max_parse_depth, max_steps, max_parses) in RD search.
// DD:DQ-126 — Implement iterative work-stack RecursiveDescentParser without call-stack recursion.
/// Top-down CFG parser implemented with an explicit iterative work stack (no call-stack recursion).
#[derive(Debug, Clone)]
pub struct RecursiveDescentParser {
    grammar: CFG,
    limits: ParseLimits,
}

impl RecursiveDescentParser {
    /// Construct a new [`RecursiveDescentParser`] with [`ParseLimits::default`].
    pub fn new(grammar: CFG) -> Self {
        Self {
            grammar,
            limits: ParseLimits::default(),
        }
    }

    /// Construct a [`RecursiveDescentParser`] with explicit [`ParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn with_limits(grammar: CFG, limits: ParseLimits) -> Result<Self> {
        limits.validate()?;
        Ok(Self { grammar, limits })
    }

    /// Borrow the active [`ParseLimits`].
    pub fn limits(&self) -> &ParseLimits {
        &self.limits
    }
}

impl ParserI for RecursiveDescentParser {
    fn grammar(&self) -> Option<&CFG> {
        Some(&self.grammar)
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<Tree<String, String>>> {
        self.limits.check_token_count(tokens.len())?;
        self.grammar.check_coverage(tokens)?;

        let initial_tree = Tree::new(self.grammar.start().symbol().to_owned(), Vec::new());
        let initial_frontier = vec![TreePosition::root()];

        // Work stack frames: (token_index, partial_tree, frontier, expansion_depth).
        type RdFrame = (usize, Tree<String, String>, Vec<TreePosition>, usize);
        let mut stack: Vec<RdFrame> = vec![(0, initial_tree, initial_frontier, 0)];
        let mut results: Vec<Tree<String, String>> = Vec::new();
        let mut steps: usize = 0;

        while let Some((tok_idx, tree, frontier, depth)) = stack.pop() {
            steps += 1;
            if steps > self.limits.max_steps {
                return Err(parse_err(format!(
                    "RecursiveDescentParser exceeded max_steps ({}); grammar may be ambiguous or left-recursive",
                    self.limits.max_steps
                )));
            }

            if frontier.is_empty() {
                if tok_idx == tokens.len() {
                    if results.len() >= self.limits.max_parses {
                        return Err(parse_err(format!(
                            "RecursiveDescentParser exceeded max_parses ({})",
                            self.limits.max_parses
                        )));
                    }
                    results.push(tree);
                }
                continue;
            }

            if depth > self.limits.max_parse_depth {
                return Err(parse_err(format!(
                    "RecursiveDescentParser exceeded max_parse_depth ({}); grammar may be left-recursive",
                    self.limits.max_parse_depth
                )));
            }

            let head_pos = &frontier[0];
            let tail = &frontier[1..];

            match tree.get_position(head_pos) {
                Some(TreeNodeRef::Node(sub)) => {
                    let label = sub.label();
                    // Collect matching productions and push in reverse order to preserve
                    // upstream left-to-right grammar production search order.
                    let matching: Vec<&Production> = self
                        .grammar
                        .productions()
                        .iter()
                        .filter(|p| p.lhs().symbol() == label)
                        .collect();

                    for prod in matching.into_iter().rev() {
                        let subtree = production_to_tree(prod);
                        let new_tree = replace_tree_at(&tree, head_pos, subtree)?;
                        let mut new_frontier = Vec::with_capacity(prod.rhs().len() + tail.len());
                        for child_idx in 0..prod.rhs().len() {
                            new_frontier.push(head_pos.child(child_idx));
                        }
                        new_frontier.extend(tail.iter().cloned());
                        stack.push((tok_idx, new_tree, new_frontier, depth + 1));
                    }
                }
                Some(TreeNodeRef::Leaf(expected)) => {
                    if tok_idx < tokens.len() && expected.as_str() == tokens[tok_idx] {
                        stack.push((tok_idx + 1, tree, tail.to_vec(), depth));
                    }
                }
                None => {
                    return Err(parse_err("invalid tree frontier position"));
                }
            }
        }

        Ok(results)
    }
}

// DD:DQ-16 — Mark extensible RdStepOutcome enum #[non_exhaustive].
/// Outcome returned by [`SteppingRecursiveDescentParser::step`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum RdStepOutcome {
    /// Matched the next terminal token from the input.
    Matched(String),
    /// Expanded the leading nonterminal on the frontier with a production.
    Expanded(Production),
    /// Backtracked to the previous parser state in history.
    Backtracked,
    /// Search space exhausted; no further operations are available.
    Done,
}

#[derive(Debug, Clone)]
struct RdSnapshot {
    remaining_text: Vec<String>,
    tree: Tree<String, String>,
    frontier: Vec<TreePosition>,
}

// DD:DQ-126 — Pure, side-effect-free SteppingRecursiveDescentParser state machine.
/// Step-by-step top-down recursive descent parser state machine with undo/backtracking history
/// and zero GUI or console side effects.
#[derive(Debug, Clone)]
pub struct SteppingRecursiveDescentParser {
    grammar: CFG,
    limits: ParseLimits,
    remaining_text: Vec<String>,
    tree: Option<Tree<String, String>>,
    frontier: Vec<TreePosition>,
    tried_expansions: BTreeMap<ImmutableTree<String, String>, Vec<Production>>,
    tried_matches: BTreeMap<ImmutableTree<String, String>, Vec<String>>,
    history: Vec<RdSnapshot>,
    parses: Vec<Tree<String, String>>,
}

impl SteppingRecursiveDescentParser {
    /// Construct a new [`SteppingRecursiveDescentParser`] with [`ParseLimits::default`].
    pub fn new(grammar: CFG) -> Self {
        Self {
            grammar,
            limits: ParseLimits::default(),
            remaining_text: Vec::new(),
            tree: None,
            frontier: Vec::new(),
            tried_expansions: BTreeMap::new(),
            tried_matches: BTreeMap::new(),
            history: Vec::new(),
            parses: Vec::new(),
        }
    }

    /// Construct a [`SteppingRecursiveDescentParser`] with explicit [`ParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn with_limits(grammar: CFG, limits: ParseLimits) -> Result<Self> {
        limits.validate()?;
        let mut parser = Self::new(grammar);
        parser.limits = limits;
        Ok(parser)
    }

    /// Initialize (or reset) the parser state for `tokens`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn initialize(&mut self, tokens: &[&str]) -> Result<()> {
        self.limits.check_token_count(tokens.len())?;
        self.remaining_text = tokens.iter().map(|&t| t.to_owned()).collect();
        self.tree = Some(Tree::new(
            self.grammar.start().symbol().to_owned(),
            Vec::new(),
        ));
        self.frontier = vec![TreePosition::root()];
        self.tried_expansions.clear();
        self.tried_matches.clear();
        self.history.clear();
        self.parses.clear();
        Ok(())
    }

    /// Borrow the unconsumed remaining tokens.
    pub fn remaining_text(&self) -> &[String] {
        &self.remaining_text
    }

    /// Borrow the current frontier positions.
    pub fn frontier(&self) -> &[TreePosition] {
        &self.frontier
    }

    /// Borrow the current partial syntax tree, if initialized.
    pub fn tree(&self) -> Option<&Tree<String, String>> {
        self.tree.as_ref()
    }

    /// Borrow all complete parses discovered so far.
    pub fn parses(&self) -> &[Tree<String, String>] {
        &self.parses
    }

    /// Return `true` when the current state represents a complete parse.
    pub fn currently_complete(&self) -> bool {
        self.tree.is_some() && self.frontier.is_empty() && self.remaining_text.is_empty()
    }

    /// Replace the grammar used for subsequent steps.
    pub fn set_grammar(&mut self, grammar: CFG) {
        self.grammar = grammar;
    }

    /// Return all grammar productions applicable to the leading frontier nonterminal.
    pub fn expandable_productions(&self) -> Vec<Production> {
        let Some(ref tree) = self.tree else {
            return Vec::new();
        };
        let Some(head_pos) = self.frontier.first() else {
            return Vec::new();
        };
        let Some(TreeNodeRef::Node(sub)) = tree.get_position(head_pos) else {
            return Vec::new();
        };
        self.grammar
            .productions()
            .iter()
            .filter(|p| p.lhs().symbol() == sub.label())
            .cloned()
            .collect()
    }

    /// Return all applicable productions not yet tried for the current partial tree.
    pub fn untried_expandable_productions(&self) -> Vec<Production> {
        let Some(ref tree) = self.tree else {
            return Vec::new();
        };
        let key = tree.clone().freeze();
        let tried = self.tried_expansions.get(&key);
        self.expandable_productions()
            .into_iter()
            .filter(|p| tried.is_none_or(|list| !list.contains(p)))
            .collect()
    }

    /// Return `true` if there is a remaining token not yet tried for matching on the current tree.
    pub fn untried_match(&self) -> bool {
        let (Some(tree), Some(next_tok)) = (&self.tree, self.remaining_text.first()) else {
            return false;
        };
        let key = tree.clone().freeze();
        self.tried_matches
            .get(&key)
            .is_none_or(|list| !list.contains(next_tok))
    }

    /// Perform a single stepping operation: try match, else try expand, else backtrack.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn step(&mut self) -> Result<RdStepOutcome> {
        if self.untried_match()
            && let Some(tok) = self.match_token()?
        {
            return Ok(RdStepOutcome::Matched(tok));
        }
        if let Some(prod) = self.expand(None)? {
            return Ok(RdStepOutcome::Expanded(prod));
        }
        if self.backtrack() {
            return Ok(RdStepOutcome::Backtracked);
        }
        Ok(RdStepOutcome::Done)
    }

    /// Expand the leading frontier nonterminal using `production` (or the next untried one).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn expand(&mut self, production: Option<&Production>) -> Result<Option<Production>> {
        let Some(ref cur_tree) = self.tree else {
            return Ok(None);
        };
        let Some(head_pos) = self.frontier.first().cloned() else {
            return Ok(None);
        };
        let Some(TreeNodeRef::Node(sub)) = cur_tree.get_position(&head_pos) else {
            return Ok(None);
        };
        let label = sub.label().clone();

        let candidates: Vec<Production> = match production {
            Some(p) => vec![p.clone()],
            None => self.untried_expandable_productions(),
        };

        for prod in candidates {
            let key = cur_tree.clone().freeze();
            self.tried_expansions
                .entry(key)
                .or_default()
                .push(prod.clone());

            if prod.lhs().symbol() != label {
                continue;
            }

            if self.history.len() >= self.limits.max_parse_depth {
                return Err(parse_err(format!(
                    "SteppingRecursiveDescentParser exceeded max_parse_depth ({})",
                    self.limits.max_parse_depth
                )));
            }

            let subtree = production_to_tree(&prod);
            let new_tree = replace_tree_at(cur_tree, &head_pos, subtree)?;
            let mut new_frontier = Vec::with_capacity(prod.rhs().len() + self.frontier.len());
            for child_idx in 0..prod.rhs().len() {
                new_frontier.push(head_pos.child(child_idx));
            }
            new_frontier.extend(self.frontier[1..].iter().cloned());

            self.push_state(self.remaining_text.clone(), new_tree, new_frontier)?;
            return Ok(Some(prod));
        }

        Ok(None)
    }

    /// Attempt to match the leading frontier terminal against the next remaining token.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn match_token(&mut self) -> Result<Option<String>> {
        let Some(ref cur_tree) = self.tree else {
            return Ok(None);
        };
        let Some(next_tok) = self.remaining_text.first().cloned() else {
            return Ok(None);
        };
        let key = cur_tree.clone().freeze();
        self.tried_matches
            .entry(key)
            .or_default()
            .push(next_tok.clone());

        let Some(head_pos) = self.frontier.first() else {
            return Ok(None);
        };
        let Some(TreeNodeRef::Leaf(expected)) = cur_tree.get_position(head_pos) else {
            return Ok(None);
        };

        if expected == &next_tok {
            let new_remaining = self.remaining_text[1..].to_vec();
            let new_tree = cur_tree.clone();
            let new_frontier = self.frontier[1..].to_vec();
            self.push_state(new_remaining, new_tree, new_frontier)?;
            return Ok(Some(next_tok));
        }

        Ok(None)
    }

    /// Backtrack to the most recent saved state in history.
    pub fn backtrack(&mut self) -> bool {
        let Some(prev) = self.history.pop() else {
            return false;
        };
        self.remaining_text = prev.remaining_text;
        self.tree = Some(prev.tree);
        self.frontier = prev.frontier;
        true
    }

    fn push_state(
        &mut self,
        new_remaining: Vec<String>,
        new_tree: Tree<String, String>,
        new_frontier: Vec<TreePosition>,
    ) -> Result<()> {
        if let Some(old_tree) = self.tree.take() {
            self.history.push(RdSnapshot {
                remaining_text: std::mem::take(&mut self.remaining_text),
                tree: old_tree,
                frontier: std::mem::take(&mut self.frontier),
            });
        }
        self.remaining_text = new_remaining;
        self.frontier = new_frontier;
        let is_complete = self.frontier.is_empty() && self.remaining_text.is_empty();
        if is_complete {
            if self.parses.len() >= self.limits.max_parses {
                self.tree = Some(new_tree);
                return Err(parse_err(format!(
                    "SteppingRecursiveDescentParser exceeded max_parses ({})",
                    self.limits.max_parses
                )));
            }
            self.parses.push(new_tree.clone());
        }
        self.tree = Some(new_tree);
        Ok(())
    }
}

impl ParserI for SteppingRecursiveDescentParser {
    fn grammar(&self) -> Option<&CFG> {
        Some(&self.grammar)
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<Tree<String, String>>> {
        self.limits.check_token_count(tokens.len())?;
        self.grammar.check_coverage(tokens)?;
        let mut runner = Self::with_limits(self.grammar.clone(), self.limits)?;
        runner.initialize(tokens)?;
        let mut steps = 0usize;
        loop {
            steps += 1;
            if steps > self.limits.max_steps {
                return Err(parse_err(format!(
                    "SteppingRecursiveDescentParser exceeded max_steps ({})",
                    self.limits.max_steps
                )));
            }
            if matches!(runner.step()?, RdStepOutcome::Done) {
                break;
            }
        }
        Ok(runner.parses)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_grammar() -> CFG {
        CFG::from_string(
            "
            S -> NP VP
            NP -> Det N | Det N PP | 'I'
            VP -> V NP | V NP PP
            PP -> P NP
            N -> 'man' | 'park' | 'telescope' | 'dog'
            Det -> 'the' | 'a'
            P -> 'in' | 'with'
            V -> 'saw'
            ",
        )
        .unwrap()
    }

    #[test]
    fn recursive_descent_and_stepping_match_golden_parses() {
        let g = sample_grammar();
        let tokens = ["I", "saw", "a", "man", "in", "the", "park"];
        let rd = RecursiveDescentParser::new(g.clone());
        let parses = rd.parse(&tokens).unwrap();
        assert_eq!(parses.len(), 2);

        let stepping = SteppingRecursiveDescentParser::new(g);
        let step_parses = stepping.parse(&tokens).unwrap();
        assert_eq!(step_parses, parses);
    }

    #[test]
    fn recursive_descent_bounds_left_recursion() {
        let left_rec = CFG::from_string("S -> S 'a' | 'a'").unwrap();
        let limits = ParseLimits::default()
            .with_max_parse_depth(16)
            .with_max_steps(1_000);
        let rd = RecursiveDescentParser::with_limits(left_rec, limits).unwrap();
        let err = rd.parse(&["a"]).unwrap_err();
        assert!(matches!(
            err,
            NltkError::Domain {
                module: "parse",
                ..
            }
        ));
    }
}
