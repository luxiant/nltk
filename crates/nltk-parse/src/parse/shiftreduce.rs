//! Bottom-up deterministic [`ShiftReduceParser`] and pure state-machine
//! [`SteppingShiftReduceParser`].

use nltk_resf_core::grammar::{CFG, Production, Symbol};
use nltk_resf_core::tree::{Tree, TreeNode};
use nltk_resf_infra::{NltkError, Result};

use crate::limits::ParseLimits;
use crate::parse::api::ParserI;

fn parse_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("parse", msg)
}

fn match_rhs(rhs: &[Symbol], stack_suffix: &[TreeNode<String, String>]) -> bool {
    if rhs.len() != stack_suffix.len() {
        return false;
    }
    for (sym, node) in rhs.iter().zip(stack_suffix.iter()) {
        match (sym, node) {
            (Symbol::Nonterminal(nt), TreeNode::Node(tree)) => {
                if tree.label() != nt.symbol() {
                    return false;
                }
            }
            (Symbol::Terminal(term), TreeNode::Leaf(leaf)) => {
                if leaf != term {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}

fn try_reduce_once(
    stack: &mut Vec<TreeNode<String, String>>,
    productions: &[Production],
) -> Option<Production> {
    for prod in productions {
        let rhs = prod.rhs();
        let rhslen = rhs.len();
        if rhslen == 0 {
            if stack.is_empty() {
                stack.push(TreeNode::Node(Tree::new(
                    prod.lhs().symbol().to_owned(),
                    Vec::new(),
                )));
                return Some(prod.clone());
            }
            continue;
        }
        if stack.len() >= rhslen {
            let start = stack.len() - rhslen;
            if match_rhs(rhs, &stack[start..]) {
                let children = stack.split_off(start);
                stack.push(TreeNode::Node(Tree::new(
                    prod.lhs().symbol().to_owned(),
                    children,
                )));
                return Some(prod.clone());
            }
        }
    }
    None
}

// DD:DQ-122 — Enforce ParseLimits::max_tokens and max_steps against cyclic unary reductions (CWE-835).
// DD:DQ-126 — Implement deterministic ShiftReduceParser without console warnings.
/// Deterministic bottom-up shift-reduce CFG parser returning at most one parse tree.
#[derive(Debug, Clone)]
pub struct ShiftReduceParser {
    grammar: CFG,
    limits: ParseLimits,
}

impl ShiftReduceParser {
    /// Construct a new [`ShiftReduceParser`] with [`ParseLimits::default`].
    pub fn new(grammar: CFG) -> Self {
        Self {
            grammar,
            limits: ParseLimits::default(),
        }
    }

    /// Construct a [`ShiftReduceParser`] with explicit [`ParseLimits`].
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

    /// Return grammar productions whose RHS is shadowed by a later shorter prefix production
    /// (pure query equivalent of upstream's `_check_grammar` warning).
    pub fn unreachable_productions(&self) -> Vec<Production> {
        let prods = self.grammar.productions();
        let mut unreachable = Vec::new();
        for i in 0..prods.len() {
            let rhs1 = prods[i].rhs();
            for prod2 in &prods[i + 1..] {
                let rhs2 = prod2.rhs();
                if rhs2.len() <= rhs1.len() && rhs1[..rhs2.len()] == *rhs2 {
                    unreachable.push(prods[i].clone());
                    break;
                }
            }
        }
        unreachable
    }
}

impl ParserI for ShiftReduceParser {
    fn grammar(&self) -> Option<&CFG> {
        Some(&self.grammar)
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<Tree<String, String>>> {
        self.limits.check_token_count(tokens.len())?;
        self.grammar.check_coverage(tokens)?;

        let mut stack: Vec<TreeNode<String, String>> = Vec::with_capacity(tokens.len());
        let mut steps = 0usize;

        for &tok in tokens {
            steps += 1;
            if steps > self.limits.max_steps {
                return Err(parse_err(format!(
                    "ShiftReduceParser exceeded max_steps ({})",
                    self.limits.max_steps
                )));
            }
            stack.push(TreeNode::Leaf(tok.to_owned()));

            while try_reduce_once(&mut stack, self.grammar.productions()).is_some() {
                steps += 1;
                if steps > self.limits.max_steps {
                    return Err(parse_err(format!(
                        "ShiftReduceParser exceeded max_steps ({}); grammar may contain a cyclic unary production",
                        self.limits.max_steps
                    )));
                }
            }
        }

        if stack.len() == 1
            && let Some(TreeNode::Node(tree)) = stack.pop()
            && tree.label() == self.grammar.start().symbol()
        {
            return Ok(vec![tree]);
        }

        Ok(Vec::new())
    }
}

// DD:DQ-16 — Mark extensible SrStepOutcome enum #[non_exhaustive].
/// Outcome returned by [`SteppingShiftReduceParser::step`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SrStepOutcome {
    /// Reduced the top of the stack using the returned [`Production`].
    Reduced(Production),
    /// Shifted the next token onto the stack.
    Shifted(String),
    /// Neither a reduction nor a shift was possible.
    Done,
}

#[derive(Debug, Clone)]
struct SrSnapshot {
    stack: Vec<TreeNode<String, String>>,
    remaining_text: Vec<String>,
}

// DD:DQ-126 — Pure, side-effect-free SteppingShiftReduceParser state machine.
/// Step-by-step bottom-up shift-reduce parser state machine with undo history and zero GUI or
/// console side effects.
#[derive(Debug, Clone)]
pub struct SteppingShiftReduceParser {
    grammar: CFG,
    limits: ParseLimits,
    stack: Vec<TreeNode<String, String>>,
    remaining_text: Vec<String>,
    history: Vec<SrSnapshot>,
}

impl SteppingShiftReduceParser {
    /// Construct a new [`SteppingShiftReduceParser`] with [`ParseLimits::default`].
    pub fn new(grammar: CFG) -> Self {
        Self {
            grammar,
            limits: ParseLimits::default(),
            stack: Vec::new(),
            remaining_text: Vec::new(),
            history: Vec::new(),
        }
    }

    /// Construct a [`SteppingShiftReduceParser`] with explicit [`ParseLimits`].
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

    /// Initialize (or reset) the stepping state for `tokens`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn initialize(&mut self, tokens: &[&str]) -> Result<()> {
        self.limits.check_token_count(tokens.len())?;
        self.stack.clear();
        self.remaining_text = tokens.iter().map(|&t| t.to_owned()).collect();
        self.history.clear();
        Ok(())
    }

    /// Borrow the current parser stack.
    pub fn stack(&self) -> &[TreeNode<String, String>] {
        &self.stack
    }

    /// Borrow the remaining unshifted tokens.
    pub fn remaining_text(&self) -> &[String] {
        &self.remaining_text
    }

    /// Replace the grammar used for subsequent steps.
    pub fn set_grammar(&mut self, grammar: CFG) {
        self.grammar = grammar;
    }

    /// Perform a single reduce (if possible) or shift step.
    pub fn step(&mut self) -> SrStepOutcome {
        if let Some(prod) = self.reduce(None) {
            return SrStepOutcome::Reduced(prod);
        }
        if let Some(tok) = self.shift() {
            return SrStepOutcome::Shifted(tok);
        }
        SrStepOutcome::Done
    }

    /// Shift one token from `remaining_text` onto `stack`, returning the shifted token if any.
    pub fn shift(&mut self) -> Option<String> {
        if self.remaining_text.is_empty() {
            return None;
        }
        self.history.push(SrSnapshot {
            stack: self.stack.clone(),
            remaining_text: self.remaining_text.clone(),
        });
        let tok = self.remaining_text.remove(0);
        self.stack.push(TreeNode::Leaf(tok.clone()));
        Some(tok)
    }

    /// Reduce the rightmost stack elements using `production` (or the earliest matching one).
    pub fn reduce(&mut self, production: Option<&Production>) -> Option<Production> {
        let snapshot = SrSnapshot {
            stack: self.stack.clone(),
            remaining_text: self.remaining_text.clone(),
        };
        let reduced = match production {
            Some(prod) => try_reduce_once(&mut self.stack, std::slice::from_ref(prod)),
            None => try_reduce_once(&mut self.stack, self.grammar.productions()),
        };
        if reduced.is_some() {
            self.history.push(snapshot);
        }
        reduced
    }

    /// Undo the most recent shift or reduce operation.
    pub fn undo(&mut self) -> bool {
        let Some(prev) = self.history.pop() else {
            return false;
        };
        self.stack = prev.stack;
        self.remaining_text = prev.remaining_text;
        true
    }

    /// Return all productions whose RHS currently matches the top of the stack.
    pub fn reducible_productions(&self) -> Vec<Production> {
        let mut out = Vec::new();
        for prod in self.grammar.productions() {
            let rhs = prod.rhs();
            let rhslen = rhs.len();
            if rhslen == 0 {
                if self.stack.is_empty() {
                    out.push(prod.clone());
                }
            } else if self.stack.len() >= rhslen
                && match_rhs(rhs, &self.stack[self.stack.len() - rhslen..])
            {
                out.push(prod.clone());
            }
        }
        out
    }

    /// Return the completed parse tree if all tokens have been shifted and reduced to the start symbol.
    pub fn parses(&self) -> Vec<Tree<String, String>> {
        if self.remaining_text.is_empty()
            && self.stack.len() == 1
            && let Some(TreeNode::Node(tree)) = self.stack.first()
            && tree.label() == self.grammar.start().symbol()
        {
            return vec![tree.clone()];
        }
        Vec::new()
    }
}

impl ParserI for SteppingShiftReduceParser {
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
                    "SteppingShiftReduceParser exceeded max_steps ({})",
                    self.limits.max_steps
                )));
            }
            if matches!(runner.step(), SrStepOutcome::Done) {
                break;
            }
        }
        Ok(runner.parses())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shift_reduce_and_stepping_parse_and_undo() {
        let grammar = CFG::from_string(
            "
            S -> NP VP
            NP -> Det N
            VP -> V NP
            Det -> 'the'
            N -> 'dog' | 'cat'
            V -> 'chased'
            ",
        )
        .unwrap();
        let tokens = ["the", "dog", "chased", "the", "cat"];
        let sr = ShiftReduceParser::new(grammar.clone());
        let parses = sr.parse(&tokens).unwrap();
        assert_eq!(parses.len(), 1);
        assert_eq!(parses[0].label(), "S");

        let mut step = SteppingShiftReduceParser::new(grammar);
        step.initialize(&tokens).unwrap();
        assert!(matches!(step.step(), SrStepOutcome::Shifted(ref t) if t == "the"));
        assert!(matches!(step.step(), SrStepOutcome::Reduced(_)));
        assert!(step.undo());
        assert_eq!(step.stack().len(), 1);
        let all = step.parse(&tokens).unwrap();
        assert_eq!(all, parses);
    }

    #[test]
    fn shift_reduce_bounds_cyclic_unary_production() {
        let cyclic = CFG::from_string("S -> S\nS -> 'a'").unwrap();
        let sr = ShiftReduceParser::with_limits(cyclic, ParseLimits::default().with_max_steps(200))
            .unwrap();
        let err = sr.parse(&["a"]).unwrap_err();
        assert!(matches!(
            err,
            NltkError::Domain {
                module: "parse",
                ..
            }
        ));
    }
}
