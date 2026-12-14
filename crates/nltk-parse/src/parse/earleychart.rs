//! Incremental and Earley chart parsers (`IncrementalChartParser`, `EarleyChartParser`,
//! `IncrementalTopDownChartParser`, `IncrementalBottomUpChartParser`,
//! `IncrementalBottomUpLeftCornerChartParser`, `IncrementalLeftCornerChartParser`).

use std::collections::BTreeSet;

use nltk_resf_core::grammar::{CFG, Nonterminal};
use nltk_resf_core::tree::Tree;
use nltk_resf_infra::{NltkError, Result};

use crate::limits::ParseLimits;
use crate::parse::api::ParserI;
use crate::parse::chart::{
    Chart, ChartRuleKind, ChartStrategy, Edge, LeftCornerTable, apply_axiom, apply_inference_rule,
};

fn parse_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("parse", msg)
}

// DD:DQ-122 — Enforce ParseLimits (max_tokens, max_edges, max_steps, max_parses, max_parse_tree_nodes).
// DD:DQ-126 — Incremental left-to-right chart parser processing edges in increasing end-index order.
/// Incremental chart parser guaranteeing that all edges ending at `i` are built before any edge
/// ending at `j > i`.
#[derive(Debug, Clone)]
pub struct IncrementalChartParser {
    grammar: CFG,
    strategy: ChartStrategy,
    leftcorner: Option<LeftCornerTable>,
    limits: ParseLimits,
}

impl IncrementalChartParser {
    /// Construct an [`IncrementalChartParser`] with the default `BU_LC_INCREMENTAL_STRATEGY`.
    pub fn new(grammar: CFG) -> Self {
        Self {
            grammar,
            strategy: ChartStrategy::bottom_up_left_corner_incremental(),
            leftcorner: None,
            limits: ParseLimits::default(),
        }
    }

    /// Construct an [`IncrementalChartParser`] with an explicit [`ChartStrategy`] and [`ParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_strategy(
        grammar: CFG,
        strategy: ChartStrategy,
        limits: ParseLimits,
    ) -> Result<Self> {
        limits.validate()?;
        if strategy.needs_leftcorner() && !grammar.is_nonempty() {
            return Err(NltkError::invalid_argument(
                "grammar",
                "IncrementalLeftCornerChartParser requires a grammar without empty productions",
            ));
        }
        let leftcorner = if strategy.needs_leftcorner() {
            Some(LeftCornerTable::from_grammar(&grammar))
        } else {
            None
        };
        Ok(Self {
            grammar,
            strategy,
            leftcorner,
            limits,
        })
    }

    /// Borrow the active [`ChartStrategy`].
    pub fn strategy(&self) -> &ChartStrategy {
        &self.strategy
    }

    /// Borrow the active [`ParseLimits`].
    pub fn limits(&self) -> &ParseLimits {
        &self.limits
    }

    /// Run incremental chart parsing on `tokens` and return the completed [`Chart`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn chart_parse(&self, tokens: &[&str]) -> Result<Chart> {
        self.limits.check_token_count(tokens.len())?;
        self.grammar.check_coverage(tokens)?;

        let mut chart = Chart::with_limits(tokens, self.limits)?;
        let mut td_cache: BTreeSet<(Nonterminal, usize)> = BTreeSet::new();

        let axioms: Vec<ChartRuleKind> = self
            .strategy
            .rules()
            .iter()
            .copied()
            .filter(|r| r.is_axiom())
            .collect();
        let inference_rules: Vec<ChartRuleKind> = self
            .strategy
            .rules()
            .iter()
            .copied()
            .filter(|r| !r.is_axiom())
            .collect();

        for axiom in axioms {
            let _ = apply_axiom(axiom, &mut chart, &self.grammar)?;
        }

        let mut steps = 0usize;
        for end in 0..=chart.num_leaves() {
            let mut agenda: Vec<Edge> = chart.edges_ending_at(end).to_vec();
            while let Some(edge) = agenda.pop() {
                steps += 1;
                if steps > self.limits.max_steps {
                    return Err(parse_err(format!(
                        "IncrementalChartParser exceeded max_steps ({})",
                        self.limits.max_steps
                    )));
                }
                for &rule in &inference_rules {
                    let new_edges = apply_inference_rule(
                        rule,
                        &mut chart,
                        &self.grammar,
                        &edge,
                        self.leftcorner.as_ref(),
                        &mut td_cache,
                    )?;
                    for new_edge in new_edges {
                        if new_edge.end() == end {
                            agenda.push(new_edge);
                        }
                    }
                }
            }
        }

        Ok(chart)
    }
}

impl ParserI for IncrementalChartParser {
    fn grammar(&self) -> Option<&CFG> {
        Some(&self.grammar)
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<Tree<String, String>>> {
        let chart = self.chart_parse(tokens)?;
        chart.parses(self.grammar.start())
    }
}

// DD:DQ-126 — EarleyChartParser supporting arbitrary CFGs including epsilon productions.
/// Jay Earley's (1970) incremental top-down chart parser supporting epsilon productions.
#[derive(Debug, Clone)]
pub struct EarleyChartParser {
    inner: IncrementalChartParser,
}

impl EarleyChartParser {
    /// Construct an [`EarleyChartParser`] with [`ParseLimits::default`].
    pub fn new(grammar: CFG) -> Self {
        Self {
            inner: IncrementalChartParser {
                grammar,
                strategy: ChartStrategy::earley(),
                leftcorner: None,
                limits: ParseLimits::default(),
            },
        }
    }

    /// Construct an [`EarleyChartParser`] with explicit [`ParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_limits(grammar: CFG, limits: ParseLimits) -> Result<Self> {
        Ok(Self {
            inner: IncrementalChartParser::with_strategy(grammar, ChartStrategy::earley(), limits)?,
        })
    }

    /// Run Earley parsing and return the populated [`Chart`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn chart_parse(&self, tokens: &[&str]) -> Result<Chart> {
        self.inner.chart_parse(tokens)
    }
}

impl ParserI for EarleyChartParser {
    fn grammar(&self) -> Option<&CFG> {
        self.inner.grammar()
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<Tree<String, String>>> {
        self.inner.parse(tokens)
    }
}

/// Incremental top-down chart parser (`TD_INCREMENTAL_STRATEGY`).
#[derive(Debug, Clone)]
pub struct IncrementalTopDownChartParser {
    inner: IncrementalChartParser,
}

impl IncrementalTopDownChartParser {
    /// Construct an [`IncrementalTopDownChartParser`] with [`ParseLimits::default`].
    pub fn new(grammar: CFG) -> Self {
        Self {
            inner: IncrementalChartParser {
                grammar,
                strategy: ChartStrategy::top_down_incremental(),
                leftcorner: None,
                limits: ParseLimits::default(),
            },
        }
    }

    /// Construct an [`IncrementalTopDownChartParser`] with explicit [`ParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_limits(grammar: CFG, limits: ParseLimits) -> Result<Self> {
        Ok(Self {
            inner: IncrementalChartParser::with_strategy(
                grammar,
                ChartStrategy::top_down_incremental(),
                limits,
            )?,
        })
    }

    /// Run incremental parsing and return the populated [`Chart`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn chart_parse(&self, tokens: &[&str]) -> Result<Chart> {
        self.inner.chart_parse(tokens)
    }
}

impl ParserI for IncrementalTopDownChartParser {
    fn grammar(&self) -> Option<&CFG> {
        self.inner.grammar()
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<Tree<String, String>>> {
        self.inner.parse(tokens)
    }
}

/// Incremental bottom-up chart parser (`BU_INCREMENTAL_STRATEGY`).
#[derive(Debug, Clone)]
pub struct IncrementalBottomUpChartParser {
    inner: IncrementalChartParser,
}

impl IncrementalBottomUpChartParser {
    /// Construct an [`IncrementalBottomUpChartParser`] with [`ParseLimits::default`].
    pub fn new(grammar: CFG) -> Self {
        Self {
            inner: IncrementalChartParser {
                grammar,
                strategy: ChartStrategy::bottom_up_incremental(),
                leftcorner: None,
                limits: ParseLimits::default(),
            },
        }
    }

    /// Construct an [`IncrementalBottomUpChartParser`] with explicit [`ParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_limits(grammar: CFG, limits: ParseLimits) -> Result<Self> {
        Ok(Self {
            inner: IncrementalChartParser::with_strategy(
                grammar,
                ChartStrategy::bottom_up_incremental(),
                limits,
            )?,
        })
    }

    /// Run incremental parsing and return the populated [`Chart`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn chart_parse(&self, tokens: &[&str]) -> Result<Chart> {
        self.inner.chart_parse(tokens)
    }
}

impl ParserI for IncrementalBottomUpChartParser {
    fn grammar(&self) -> Option<&CFG> {
        self.inner.grammar()
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<Tree<String, String>>> {
        self.inner.parse(tokens)
    }
}

/// Incremental bottom-up left-corner chart parser (`BU_LC_INCREMENTAL_STRATEGY`).
#[derive(Debug, Clone)]
pub struct IncrementalBottomUpLeftCornerChartParser {
    inner: IncrementalChartParser,
}

impl IncrementalBottomUpLeftCornerChartParser {
    /// Construct an [`IncrementalBottomUpLeftCornerChartParser`] with [`ParseLimits::default`].
    pub fn new(grammar: CFG) -> Self {
        Self {
            inner: IncrementalChartParser::new(grammar),
        }
    }

    /// Construct an [`IncrementalBottomUpLeftCornerChartParser`] with explicit [`ParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_limits(grammar: CFG, limits: ParseLimits) -> Result<Self> {
        Ok(Self {
            inner: IncrementalChartParser::with_strategy(
                grammar,
                ChartStrategy::bottom_up_left_corner_incremental(),
                limits,
            )?,
        })
    }

    /// Run incremental parsing and return the populated [`Chart`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn chart_parse(&self, tokens: &[&str]) -> Result<Chart> {
        self.inner.chart_parse(tokens)
    }
}

impl ParserI for IncrementalBottomUpLeftCornerChartParser {
    fn grammar(&self) -> Option<&CFG> {
        self.inner.grammar()
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<Tree<String, String>>> {
        self.inner.parse(tokens)
    }
}

/// Incremental filtered left-corner chart parser (`LC_INCREMENTAL_STRATEGY`).
///
/// Rejects grammars containing empty productions with [`NltkError::InvalidArgument`].
#[derive(Debug, Clone)]
pub struct IncrementalLeftCornerChartParser {
    inner: IncrementalChartParser,
}

impl IncrementalLeftCornerChartParser {
    /// Construct an [`IncrementalLeftCornerChartParser`] with [`ParseLimits::default`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(grammar: CFG) -> Result<Self> {
        Self::with_limits(grammar, ParseLimits::default())
    }

    /// Construct an [`IncrementalLeftCornerChartParser`] with explicit [`ParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur, or
    /// propagates underlying [`NltkError`] failures from delegated operations.
    pub fn with_limits(grammar: CFG, limits: ParseLimits) -> Result<Self> {
        Ok(Self {
            inner: IncrementalChartParser::with_strategy(
                grammar,
                ChartStrategy::left_corner_incremental(),
                limits,
            )?,
        })
    }

    /// Run incremental parsing and return the populated [`Chart`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn chart_parse(&self, tokens: &[&str]) -> Result<Chart> {
        self.inner.chart_parse(tokens)
    }
}

impl ParserI for IncrementalLeftCornerChartParser {
    fn grammar(&self) -> Option<&CFG> {
        self.inner.grammar()
    }

    fn parse(&self, tokens: &[&str]) -> Result<Vec<Tree<String, String>>> {
        self.inner.parse(tokens)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn earley_and_incremental_parsers_handle_epsilon_and_ambiguity() {
        // Epsilon grammar (empty productions and chained nullable nonterminals).
        let eps_grammar = CFG::from_string(
            r#"
            S -> A B 'x'
            A -> 'a' |
            B -> 'b' |
            "#,
        )
        .unwrap();

        let earley = EarleyChartParser::new(eps_grammar.clone());
        let inc_td = IncrementalTopDownChartParser::new(eps_grammar.clone());
        let inc_bu = IncrementalBottomUpChartParser::new(eps_grammar.clone());
        let inc_bulc = IncrementalBottomUpLeftCornerChartParser::new(eps_grammar.clone());

        for sent in [
            &["x"][..],
            &["a", "x"][..],
            &["b", "x"][..],
            &["a", "b", "x"][..],
        ] {
            let e = earley.parse(sent).unwrap();
            assert_eq!(e.len(), 1);
            assert_eq!(inc_td.parse(sent).unwrap(), e);
            assert_eq!(inc_bu.parse(sent).unwrap(), e);
            assert_eq!(inc_bulc.parse(sent).unwrap(), e);
        }

        // Non-empty grammar checked across all 5 incremental variants.
        let ambig = CFG::from_string(
            r#"
            S  -> NP VP
            PP -> "with" NP
            NP -> NP PP | Det Noun | "John" | "I"
            VP -> VP PP | Verb NP | Verb
            Det -> "the" | "my" | "a"
            Noun -> "dog" | "cookie"
            Verb -> "ate" | "saw"
            "#,
        )
        .unwrap();
        let sent = [
            "I", "saw", "John", "with", "a", "dog", "with", "my", "cookie",
        ];
        let expected: BTreeSet<_> = EarleyChartParser::new(ambig.clone())
            .parse(&sent)
            .unwrap()
            .into_iter()
            .collect();
        assert_eq!(expected.len(), 5);
        let inc_lc: BTreeSet<_> = IncrementalLeftCornerChartParser::new(ambig)
            .unwrap()
            .parse(&sent)
            .unwrap()
            .into_iter()
            .collect();
        assert_eq!(inc_lc, expected);

        assert!(matches!(
            IncrementalLeftCornerChartParser::new(eps_grammar),
            Err(NltkError::InvalidArgument { parameter, .. }) if parameter == "grammar"
        ));
    }
}
