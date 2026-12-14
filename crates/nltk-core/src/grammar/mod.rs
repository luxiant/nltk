//! Formal grammar data structures ([`CFG`], [`PCFG`], [`FeatureGrammar`],
//! [`DependencyGrammar`], [`ProbabilisticDependencyGrammar`]), separated plain and feature
//! symbols/productions, [`induce_pcfg`], CNF conversion, and `ResourceDecoder` adapters.
//!
//! Separates plain string symbols from feature-bearing nonterminals at the type level and
//! provides pure `ResourceDecoder` implementations ([`CfgDecoder`], [`PcfgDecoder`],
//! [`FeatureGrammarDecoder`], [`DependencyGrammarDecoder`]) that break Python NLTK's
//! `data <-> grammar` import cycle.
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_core::grammar::{CFG, Nonterminal};
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let cfg = CFG::from_string("S -> NP VP\nNP -> 'dogs'\nVP -> 'bark'")?;
//! assert_eq!(cfg.start(), &Nonterminal::new("S")?);
//! assert_eq!(cfg.productions().len(), 3);
//! # Ok(())
//! # }
//! ```

mod cnf;
mod parser;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use nltk_resf_infra::data::ResourceDecoder;
use nltk_resf_infra::{NltkError, Result};

use crate::featstruct::{FeatStruct, FeatValue};
use crate::probability::{FreqDist, NINF};

// DD:DQ-46 — Publish grammar parser and CNF default bounds as explicit constants.
/// Default padding string inserted into synthetic nonterminals during CNF binarization.
pub const DEFAULT_CNF_PADDING: &str = "@$@";

/// Default maximum number of productions accepted by grammar parsers.
pub const DEFAULT_MAX_GRAMMAR_PRODUCTIONS: usize = 100_000;

/// Default maximum byte length of a single line in grammar text input.
pub const DEFAULT_MAX_GRAMMAR_LINE_LEN: usize = 65_536;

/// Default tolerance around `1.0` when verifying per-LHS probability sums in [`PCFG`].
pub const DEFAULT_PROB_TOLERANCE: f64 = 0.01;

/// Default maximum byte length of a single quoted token in [`DependencyGrammar`] (CWE-407 guard).
pub const DEFAULT_MAX_DEP_TOKEN_LEN: usize = 512;

fn grammar_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("grammar", msg)
}

// DD:DQ-45 — Separate plain CFG nonterminal symbol from feature-based nonterminals.
/// Context-free grammar nonterminal symbol (`S`, `NP`, `VP/NP`, `VP^<TOP>`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Nonterminal(String);

impl Nonterminal {
    /// Construct a validated non-empty [`Nonterminal`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn new(symbol: impl Into<String>) -> Result<Self> {
        let symbol = symbol.into();
        if symbol.is_empty() {
            return Err(NltkError::invalid_argument(
                "symbol",
                "nonterminal symbol must be non-empty",
            ));
        }
        Ok(Self(symbol))
    }

    /// Borrow the nonterminal symbol string.
    pub fn symbol(&self) -> &str {
        &self.0
    }

    pub(crate) fn from_raw(symbol: String) -> Self {
        Self(symbol)
    }

    /// Combine two nonterminals into a slash category (`self/other`).
    pub fn slash(&self, other: &Self) -> Self {
        Self(format!("{}/{}", self.0, other.0))
    }
}

impl fmt::Display for Nonterminal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Split a whitespace- or comma-separated list of symbol names into [`Nonterminal`]s
/// (matching `nltk.grammar.nonterminals`).
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur, or propagates underlying [`NltkError`]
/// failures.
pub fn nonterminals(symbols: &str) -> Result<Vec<Nonterminal>> {
    let mut out = Vec::new();
    for part in symbols.split(|c: char| c.is_ascii_whitespace() || c == ',') {
        if !part.is_empty() {
            out.push(Nonterminal::new(part)?);
        }
    }
    Ok(out)
}

// DD:DQ-16 — Mark extensible Symbol enum #[non_exhaustive].
// DD:DQ-45 — Strongly separate plain nonterminals and terminal strings in CFG/PCFG productions.
/// Right-hand-side symbol of a plain [`Production`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum Symbol {
    /// Nonterminal category symbol.
    Nonterminal(Nonterminal),
    /// Terminal token string.
    Terminal(String),
}

impl Symbol {
    /// Return `true` if this symbol is a nonterminal.
    pub fn is_nonterminal(&self) -> bool {
        matches!(self, Self::Nonterminal(_))
    }

    /// Return `true` if this symbol is a terminal.
    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Terminal(_))
    }

    /// Borrow the inner [`Nonterminal`], if this is [`Symbol::Nonterminal`].
    pub fn as_nonterminal(&self) -> Option<&Nonterminal> {
        match self {
            Self::Nonterminal(nt) => Some(nt),
            Self::Terminal(_) => None,
        }
    }

    /// Borrow the inner terminal string, if this is [`Symbol::Terminal`].
    pub fn as_terminal(&self) -> Option<&str> {
        match self {
            Self::Terminal(t) => Some(t.as_str()),
            Self::Nonterminal(_) => None,
        }
    }

    /// Borrow the underlying text of either variant.
    pub fn as_str(&self) -> &str {
        match self {
            Self::Nonterminal(nt) => nt.symbol(),
            Self::Terminal(t) => t.as_str(),
        }
    }
}

impl fmt::Display for Symbol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nonterminal(nt) => write!(f, "{nt}"),
            Self::Terminal(t) => write!(f, "{}", quote_terminal(t)),
        }
    }
}

fn quote_terminal(s: &str) -> String {
    if s.contains('\'') && !s.contains('"') {
        format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
    } else {
        format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'"))
    }
}

// DD:DQ-45 — Plain context-free production rule (`lhs -> rhs...`).
/// Context-free grammar production rule `lhs -> rhs[0] rhs[1] ...`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Production {
    lhs: Nonterminal,
    rhs: Vec<Symbol>,
}

impl Production {
    /// Construct a new [`Production`] from a left-hand [`Nonterminal`] and right-hand [`Symbol`]s.
    pub fn new(lhs: Nonterminal, rhs: Vec<Symbol>) -> Self {
        Self { lhs, rhs }
    }

    /// Borrow the left-hand side [`Nonterminal`].
    pub fn lhs(&self) -> &Nonterminal {
        &self.lhs
    }

    /// Borrow the right-hand side [`Symbol`] slice.
    pub fn rhs(&self) -> &[Symbol] {
        &self.rhs
    }

    /// Return the number of symbols on the right-hand side.
    pub fn len(&self) -> usize {
        self.rhs.len()
    }

    /// Return `true` if this production has an empty right-hand side (`A ->`).
    pub fn is_empty(&self) -> bool {
        self.rhs.is_empty()
    }

    /// Return `true` if the right-hand side contains at least one terminal symbol.
    pub fn is_lexical(&self) -> bool {
        self.rhs.iter().any(Symbol::is_terminal)
    }

    /// Return `true` if the right-hand side contains only nonterminal symbols (or is empty).
    pub fn is_nonlexical(&self) -> bool {
        self.rhs.iter().all(Symbol::is_nonterminal)
    }
}

impl fmt::Display for Production {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ->", self.lhs)?;
        for sym in &self.rhs {
            write!(f, " {sym}")?;
        }
        Ok(())
    }
}

// DD:DQ-45 — Probabilistic production validating finite [0.0, 1.0] probabilities.
/// Context-free production annotated with a validated probability in `[0.0, 1.0]`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbabilisticProduction {
    production: Production,
    prob: f64,
}

impl ProbabilisticProduction {
    /// Construct a [`ProbabilisticProduction`], rejecting non-finite or out-of-range probabilities.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn new(lhs: Nonterminal, rhs: Vec<Symbol>, prob: f64) -> Result<Self> {
        Self::from_production(Production::new(lhs, rhs), prob)
    }

    /// Wrap an existing [`Production`] with a validated probability in `[0.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn from_production(production: Production, prob: f64) -> Result<Self> {
        if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
            return Err(NltkError::invalid_argument(
                "prob",
                format!("production probability must be finite and in [0.0, 1.0], got {prob}"),
            ));
        }
        Ok(Self { production, prob })
    }

    /// Borrow the underlying [`Production`].
    pub fn production(&self) -> &Production {
        &self.production
    }

    /// Borrow the left-hand side [`Nonterminal`].
    pub fn lhs(&self) -> &Nonterminal {
        self.production.lhs()
    }

    /// Borrow the right-hand side [`Symbol`] slice.
    pub fn rhs(&self) -> &[Symbol] {
        self.production.rhs()
    }

    /// Return the production probability.
    pub fn prob(&self) -> f64 {
        self.prob
    }

    /// Return the base-2 log probability (`NINF` when `prob == 0.0`).
    pub fn logprob(&self) -> f64 {
        if self.prob == 0.0 {
            NINF
        } else {
            self.prob.log2()
        }
    }
}

impl fmt::Display for ProbabilisticProduction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} [{}]", self.production, self.prob)
    }
}

// DD:DQ-16 — Mark extensible FeatureSymbol enum #[non_exhaustive].
// DD:DQ-45 — Separate feature-based grammar symbols carrying FeatStruct nonterminals.
/// Right-hand-side symbol of a [`FeatureProduction`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum FeatureSymbol {
    /// Feature-structure nonterminal category.
    Nonterminal(FeatStruct),
    /// Terminal token string.
    Terminal(String),
}

impl FeatureSymbol {
    /// Return `true` if this symbol is a feature-structure nonterminal.
    pub fn is_nonterminal(&self) -> bool {
        matches!(self, Self::Nonterminal(_))
    }

    /// Return `true` if this symbol is a terminal token.
    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Terminal(_))
    }

    /// Borrow the inner [`FeatStruct`], if this is [`FeatureSymbol::Nonterminal`].
    pub fn as_nonterminal(&self) -> Option<&FeatStruct> {
        match self {
            Self::Nonterminal(fs) => Some(fs),
            Self::Terminal(_) => None,
        }
    }

    /// Borrow the inner terminal string, if this is [`FeatureSymbol::Terminal`].
    pub fn as_terminal(&self) -> Option<&str> {
        match self {
            Self::Terminal(t) => Some(t.as_str()),
            Self::Nonterminal(_) => None,
        }
    }
}

impl fmt::Display for FeatureSymbol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nonterminal(fs) => write!(f, "{fs}"),
            Self::Terminal(t) => write!(f, "{}", quote_terminal(t)),
        }
    }
}

// DD:DQ-45 — Feature-based grammar production rule separating FeatStruct LHS/RHS from plain CFG.
/// Feature-based context-free production rule `FeatStruct -> FeatureSymbol...`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FeatureProduction {
    lhs: FeatStruct,
    rhs: Vec<FeatureSymbol>,
}

impl FeatureProduction {
    /// Construct a new [`FeatureProduction`].
    pub fn new(lhs: FeatStruct, rhs: Vec<FeatureSymbol>) -> Self {
        Self { lhs, rhs }
    }

    /// Borrow the left-hand side [`FeatStruct`].
    pub fn lhs(&self) -> &FeatStruct {
        &self.lhs
    }

    /// Borrow the right-hand side [`FeatureSymbol`] slice.
    pub fn rhs(&self) -> &[FeatureSymbol] {
        &self.rhs
    }

    /// Return the number of right-hand side symbols.
    pub fn len(&self) -> usize {
        self.rhs.len()
    }

    /// Return `true` if the right-hand side is empty.
    pub fn is_empty(&self) -> bool {
        self.rhs.is_empty()
    }
}

impl fmt::Display for FeatureProduction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ->", self.lhs)?;
        for sym in &self.rhs {
            write!(f, " {sym}")?;
        }
        Ok(())
    }
}

// DD:DQ-45 — Dependency production rule `'head' -> 'mod1' 'mod2'...`.
/// Dependency grammar production rule associating a head token with modifier tokens.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DependencyProduction {
    lhs: String,
    rhs: Vec<String>,
}

impl DependencyProduction {
    /// Construct a new [`DependencyProduction`].
    pub fn new(lhs: impl Into<String>, rhs: Vec<String>) -> Self {
        Self {
            lhs: lhs.into(),
            rhs,
        }
    }

    /// Borrow the head word on the left-hand side.
    pub fn lhs(&self) -> &str {
        &self.lhs
    }

    /// Borrow the modifier tokens on the right-hand side.
    pub fn rhs(&self) -> &[String] {
        &self.rhs
    }
}

impl fmt::Display for DependencyProduction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ->", quote_terminal(&self.lhs))?;
        for m in &self.rhs {
            write!(f, " {}", quote_terminal(m))?;
        }
        Ok(())
    }
}

// DD:DQ-16 — Provide Default and builder methods on GrammarParseConfig.
// DD:DQ-46 — Bound grammar production count, line length, and PCFG probability tolerance.
/// Configuration for parsing CFG, PCFG, FeatureGrammar, and DependencyGrammar texts.
#[derive(Debug, Clone, PartialEq)]
pub struct GrammarParseConfig {
    max_productions: usize,
    max_line_len: usize,
    prob_tolerance: f64,
}

impl Default for GrammarParseConfig {
    fn default() -> Self {
        Self {
            max_productions: DEFAULT_MAX_GRAMMAR_PRODUCTIONS,
            max_line_len: DEFAULT_MAX_GRAMMAR_LINE_LEN,
            prob_tolerance: DEFAULT_PROB_TOLERANCE,
        }
    }
}

impl GrammarParseConfig {
    /// Set the maximum number of productions allowed in a parsed grammar.
    pub fn with_max_productions(mut self, max_productions: usize) -> Self {
        self.max_productions = max_productions;
        self
    }

    /// Set the maximum line length (in bytes) allowed during grammar parsing.
    pub fn with_max_line_len(mut self, max_line_len: usize) -> Self {
        self.max_line_len = max_line_len;
        self
    }

    /// Set the probability-sum tolerance used when validating [`PCFG`] left-hand sides.
    pub fn with_prob_tolerance(mut self, prob_tolerance: f64) -> Self {
        self.prob_tolerance = prob_tolerance;
        self
    }

    /// Return the configured maximum production count.
    pub fn max_productions(&self) -> usize {
        self.max_productions
    }

    /// Return the configured maximum line length.
    pub fn max_line_len(&self) -> usize {
        self.max_line_len
    }

    /// Return the configured PCFG probability-sum tolerance.
    pub fn prob_tolerance(&self) -> f64 {
        self.prob_tolerance
    }
}

// DD:DQ-46 — Context-free grammar backed by deterministic BTreeMap indices and CNF forms.
/// Context-Free Grammar (CFG) with deterministic [`BTreeMap`] rule indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CFG {
    start: Nonterminal,
    productions: Vec<Production>,
    lhs_index: BTreeMap<Nonterminal, Vec<usize>>,
    rhs_index: BTreeMap<Symbol, Vec<usize>>,
    lexical_index: BTreeMap<String, Vec<usize>>,
    empty_index: Vec<usize>,
    is_lexical: bool,
    is_nonlexical: bool,
    min_len: usize,
    max_len: usize,
    all_unary_are_lexical: bool,
}

impl CFG {
    /// Construct a [`CFG`] from a start [`Nonterminal`] and a list of [`Production`]s.
    pub fn new(start: Nonterminal, productions: Vec<Production>) -> Self {
        let mut lhs_index: BTreeMap<Nonterminal, Vec<usize>> = BTreeMap::new();
        let mut rhs_index: BTreeMap<Symbol, Vec<usize>> = BTreeMap::new();
        let mut lexical_index: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut empty_index = Vec::new();

        for (idx, prod) in productions.iter().enumerate() {
            lhs_index.entry(prod.lhs().clone()).or_default().push(idx);
            if let Some(first) = prod.rhs().first() {
                rhs_index.entry(first.clone()).or_default().push(idx);
            } else {
                empty_index.push(idx);
            }
            for sym in prod.rhs() {
                if let Symbol::Terminal(term) = sym {
                    lexical_index.entry(term.clone()).or_default().push(idx);
                }
            }
        }

        let is_lexical = productions.iter().all(Production::is_lexical);
        let is_nonlexical = productions
            .iter()
            .filter(|p| p.len() != 1)
            .all(Production::is_nonlexical);
        let min_len = productions.iter().map(Production::len).min().unwrap_or(0);
        let max_len = productions.iter().map(Production::len).max().unwrap_or(0);
        let all_unary_are_lexical = productions
            .iter()
            .filter(|p| p.len() == 1)
            .all(Production::is_lexical);

        Self {
            start,
            productions,
            lhs_index,
            rhs_index,
            lexical_index,
            empty_index,
            is_lexical,
            is_nonlexical,
            min_len,
            max_len,
            all_unary_are_lexical,
        }
    }

    /// Parse a [`CFG`] from string notation using [`GrammarParseConfig::default`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn from_string(input: &str) -> Result<Self> {
        Self::from_string_with_config(input, &GrammarParseConfig::default())
    }

    /// Parse a [`CFG`] from string notation under an explicit [`GrammarParseConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn from_string_with_config(input: &str, config: &GrammarParseConfig) -> Result<Self> {
        let (start, prods) = parser::parse_cfg(input, config)?;
        Ok(Self::new(start, prods))
    }

    /// Borrow the start [`Nonterminal`].
    pub fn start(&self) -> &Nonterminal {
        &self.start
    }

    /// Borrow all [`Production`]s in insertion order.
    pub fn productions(&self) -> &[Production] {
        &self.productions
    }

    /// Return all productions whose left-hand side equals `lhs`.
    pub fn productions_for_lhs(&self, lhs: &Nonterminal) -> Vec<&Production> {
        self.lhs_index
            .get(lhs)
            .map(|indices| indices.iter().map(|&i| &self.productions[i]).collect())
            .unwrap_or_default()
    }

    /// Filter productions by optional `lhs`, optional first `rhs` symbol, or `empty` RHS.
    pub fn productions_filtered(
        &self,
        lhs: Option<&Nonterminal>,
        rhs: Option<&Symbol>,
        empty: bool,
    ) -> Vec<&Production> {
        if empty {
            return self
                .empty_index
                .iter()
                .map(|&i| &self.productions[i])
                .filter(|p| lhs.is_none_or(|l| p.lhs() == l))
                .collect();
        }
        match (lhs, rhs) {
            (Some(l), Some(r)) => self
                .productions_for_lhs(l)
                .into_iter()
                .filter(|p| p.rhs().first() == Some(r))
                .collect(),
            (Some(l), None) => self.productions_for_lhs(l),
            (None, Some(r)) => self
                .rhs_index
                .get(r)
                .map(|indices| indices.iter().map(|&i| &self.productions[i]).collect())
                .unwrap_or_default(),
            (None, None) => self.productions.iter().collect(),
        }
    }

    /// Return the list of tokens not covered by any lexical production in this grammar.
    pub fn missing_tokens<S: AsRef<str>>(&self, tokens: &[S]) -> Vec<String> {
        tokens
            .iter()
            .filter(|t| !self.lexical_index.contains_key(t.as_ref()))
            .map(|t| t.as_ref().to_string())
            .collect()
    }

    /// Verify that every token in `tokens` appears as a terminal in at least one production.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn check_coverage<S: AsRef<str>>(&self, tokens: &[S]) -> Result<()> {
        let missing = self.missing_tokens(tokens);
        if !missing.is_empty() {
            return Err(grammar_err(format!(
                "grammar does not cover input tokens: {}",
                missing.join(", ")
            )));
        }
        Ok(())
    }

    /// Return `true` if every production contains at least one terminal.
    pub fn is_lexical(&self) -> bool {
        self.is_lexical
    }

    /// Return `true` if every non-unary production contains only nonterminals.
    pub fn is_nonlexical(&self) -> bool {
        self.is_nonlexical
    }

    /// Return the shortest right-hand-side length across all productions.
    pub fn min_len(&self) -> usize {
        self.min_len
    }

    /// Return the longest right-hand-side length across all productions.
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// Return `true` if the grammar has no empty productions (`A ->`).
    pub fn is_nonempty(&self) -> bool {
        !self.productions.is_empty() && self.min_len > 0
    }

    /// Return `true` if every production has at most two right-hand-side symbols.
    pub fn is_binarised(&self) -> bool {
        self.max_len <= 2
    }

    /// Return `true` if every production is `A -> B C`, `A -> B`, or `A -> 't'`.
    pub fn is_flexible_chomsky_normal_form(&self) -> bool {
        self.is_nonempty() && self.is_nonlexical() && self.is_binarised()
    }

    /// Return `true` if every production is `A -> B C` or `A -> 't'`.
    pub fn is_chomsky_normal_form(&self) -> bool {
        self.is_flexible_chomsky_normal_form() && self.all_unary_are_lexical
    }

    /// Convert this grammar into Chomsky Normal Form (or flexible CNF when `flexible` is `true`).
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn chomsky_normal_form(&self, new_token_padding: &str, flexible: bool) -> Result<Self> {
        cnf::to_chomsky_normal_form(self, new_token_padding, flexible)
    }
}

impl fmt::Display for CFG {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Grammar with {} productions (start state = {})",
            self.productions.len(),
            self.start
        )?;
        for prod in &self.productions {
            writeln!(f, "    {prod}")?;
        }
        Ok(())
    }
}

// DD:DQ-46 — Probabilistic CFG enforcing finite [0.0, 1.0] probabilities and per-LHS sum tolerance.
/// Probabilistic Context-Free Grammar (PCFG) with deterministic [`BTreeMap`] indexing.
#[derive(Debug, Clone, PartialEq)]
pub struct PCFG {
    start: Nonterminal,
    productions: Vec<ProbabilisticProduction>,
    lhs_index: BTreeMap<Nonterminal, Vec<usize>>,
    lexical_index: BTreeMap<String, Vec<usize>>,
}

impl PCFG {
    /// Upstream NLTK default tolerance for per-LHS probability sums (`0.01`).
    pub const EPSILON: f64 = DEFAULT_PROB_TOLERANCE;

    /// Construct a [`PCFG`] validating per-LHS probability sums against [`PCFG::EPSILON`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn new(start: Nonterminal, productions: Vec<ProbabilisticProduction>) -> Result<Self> {
        Self::new_with_tolerance(start, productions, Self::EPSILON)
    }

    /// Construct a [`PCFG`] validating per-LHS probability sums against an explicit `tolerance`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn new_with_tolerance(
        start: Nonterminal,
        productions: Vec<ProbabilisticProduction>,
        tolerance: f64,
    ) -> Result<Self> {
        if !tolerance.is_finite() || tolerance <= 0.0 {
            return Err(NltkError::invalid_argument(
                "tolerance",
                format!("PCFG probability tolerance must be finite and > 0.0, got {tolerance}"),
            ));
        }

        let mut sums: BTreeMap<Nonterminal, f64> = BTreeMap::new();
        let mut lhs_index: BTreeMap<Nonterminal, Vec<usize>> = BTreeMap::new();
        let mut lexical_index: BTreeMap<String, Vec<usize>> = BTreeMap::new();

        for (idx, prod) in productions.iter().enumerate() {
            *sums.entry(prod.lhs().clone()).or_insert(0.0) += prod.prob();
            lhs_index.entry(prod.lhs().clone()).or_default().push(idx);
            for sym in prod.rhs() {
                if let Symbol::Terminal(term) = sym {
                    lexical_index.entry(term.clone()).or_default().push(idx);
                }
            }
        }

        for (lhs, sum) in sums {
            if !((1.0 - tolerance) < sum && sum < (1.0 + tolerance)) {
                return Err(grammar_err(format!(
                    "PCFG productions for `{lhs}` have probability sum {sum}, outside (1 - {tolerance}, 1 + {tolerance})"
                )));
            }
        }

        Ok(Self {
            start,
            productions,
            lhs_index,
            lexical_index,
        })
    }

    /// Parse a [`PCFG`] from string notation using [`GrammarParseConfig::default`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn from_string(input: &str) -> Result<Self> {
        Self::from_string_with_config(input, &GrammarParseConfig::default())
    }

    /// Parse a [`PCFG`] from string notation under an explicit [`GrammarParseConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn from_string_with_config(input: &str, config: &GrammarParseConfig) -> Result<Self> {
        let (start, prods) = parser::parse_pcfg(input, config)?;
        Self::new_with_tolerance(start, prods, config.prob_tolerance())
    }

    /// Borrow the start [`Nonterminal`].
    pub fn start(&self) -> &Nonterminal {
        &self.start
    }

    /// Borrow all [`ProbabilisticProduction`]s.
    pub fn productions(&self) -> &[ProbabilisticProduction] {
        &self.productions
    }

    /// Return all probabilistic productions for `lhs`.
    pub fn productions_for_lhs(&self, lhs: &Nonterminal) -> Vec<&ProbabilisticProduction> {
        self.lhs_index
            .get(lhs)
            .map(|indices| indices.iter().map(|&i| &self.productions[i]).collect())
            .unwrap_or_default()
    }

    /// Verify that every token in `tokens` is covered by at least one lexical production.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn check_coverage<S: AsRef<str>>(&self, tokens: &[S]) -> Result<()> {
        let missing: Vec<&str> = tokens
            .iter()
            .map(AsRef::as_ref)
            .filter(|t| !self.lexical_index.contains_key(*t))
            .collect();
        if !missing.is_empty() {
            return Err(grammar_err(format!(
                "PCFG does not cover input tokens: {}",
                missing.join(", ")
            )));
        }
        Ok(())
    }
}

impl fmt::Display for PCFG {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Grammar with {} productions (start state = {})",
            self.productions.len(),
            self.start
        )?;
        for prod in &self.productions {
            writeln!(f, "    {prod}")?;
        }
        Ok(())
    }
}

// DD:DQ-46 — Induce maximum-likelihood PCFG from observed productions using FreqDist.
/// Induce a maximum-likelihood [`PCFG`] from a start symbol and a slice of observed
/// [`Production`]s (such as those extracted via `Tree::productions`).
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur, or propagates underlying [`NltkError`]
/// failures.
pub fn induce_pcfg(start: Nonterminal, productions: &[Production]) -> Result<PCFG> {
    let mut lhs_counts: FreqDist<Nonterminal> = FreqDist::new();
    let mut prod_counts: FreqDist<Production> = FreqDist::new();

    for prod in productions {
        lhs_counts.increment(prod.lhs().clone())?;
        prod_counts.increment(prod.clone())?;
    }

    let mut weighted = Vec::with_capacity(prod_counts.b());
    for (prod, count) in prod_counts.iter() {
        let total = lhs_counts.count(prod.lhs());
        let prob = if total == 0 {
            0.0
        } else {
            count as f64 / total as f64
        };
        weighted.push(ProbabilisticProduction::from_production(
            prod.clone(),
            prob,
        )?);
    }

    PCFG::new(start, weighted)
}

// DD:DQ-46 — Feature-based context-free grammar indexed deterministically by `*type*` and terminals.
/// Feature-based Context-Free Grammar supporting `% start` directives and `SEM` logic features.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeatureGrammar {
    start: FeatStruct,
    productions: Vec<FeatureProduction>,
    type_index: BTreeMap<Option<FeatValue>, Vec<usize>>,
    lexical_index: BTreeMap<String, Vec<usize>>,
}

impl FeatureGrammar {
    /// Construct a [`FeatureGrammar`] from a start [`FeatStruct`] and [`FeatureProduction`]s.
    pub fn new(start: FeatStruct, productions: Vec<FeatureProduction>) -> Self {
        let mut type_index: BTreeMap<Option<FeatValue>, Vec<usize>> = BTreeMap::new();
        let mut lexical_index: BTreeMap<String, Vec<usize>> = BTreeMap::new();

        for (idx, prod) in productions.iter().enumerate() {
            let type_key = prod.lhs().type_value().cloned();
            type_index.entry(type_key).or_default().push(idx);
            for sym in prod.rhs() {
                if let FeatureSymbol::Terminal(term) = sym {
                    lexical_index.entry(term.clone()).or_default().push(idx);
                }
            }
        }

        Self {
            start,
            productions,
            type_index,
            lexical_index,
        }
    }

    /// Parse a [`FeatureGrammar`] from string notation using [`GrammarParseConfig::default`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn from_string(input: &str) -> Result<Self> {
        Self::from_string_with_config(input, &GrammarParseConfig::default())
    }

    /// Parse a [`FeatureGrammar`] from string notation under an explicit [`GrammarParseConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn from_string_with_config(input: &str, config: &GrammarParseConfig) -> Result<Self> {
        let (start, prods) = parser::parse_feature_grammar(input, config)?;
        Ok(Self::new(start, prods))
    }

    /// Borrow the start [`FeatStruct`].
    pub fn start(&self) -> &FeatStruct {
        &self.start
    }

    /// Borrow all [`FeatureProduction`]s.
    pub fn productions(&self) -> &[FeatureProduction] {
        &self.productions
    }

    /// Return all productions whose left-hand side `*type*` equals `type_val`.
    pub fn productions_for_type(&self, type_val: Option<&FeatValue>) -> Vec<&FeatureProduction> {
        let key = type_val.cloned();
        self.type_index
            .get(&key)
            .map(|indices| indices.iter().map(|&i| &self.productions[i]).collect())
            .unwrap_or_default()
    }

    /// Verify that every token in `tokens` is covered by at least one lexical production.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn check_coverage<S: AsRef<str>>(&self, tokens: &[S]) -> Result<()> {
        let missing: Vec<&str> = tokens
            .iter()
            .map(AsRef::as_ref)
            .filter(|t| !self.lexical_index.contains_key(*t))
            .collect();
        if !missing.is_empty() {
            return Err(grammar_err(format!(
                "feature grammar does not cover input tokens: {}",
                missing.join(", ")
            )));
        }
        Ok(())
    }
}

impl fmt::Display for FeatureGrammar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Grammar with {} productions (start state = {})",
            self.productions.len(),
            self.start
        )?;
        for prod in &self.productions {
            writeln!(f, "    {prod}")?;
        }
        Ok(())
    }
}

// DD:DQ-46 — Deterministic DependencyGrammar storing head-to-modifier productions.
/// Dependency grammar mapping head words to licensed modifier words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DependencyGrammar {
    productions: Vec<DependencyProduction>,
    head_index: BTreeMap<String, BTreeSet<String>>,
}

impl DependencyGrammar {
    /// Construct a [`DependencyGrammar`] from a list of [`DependencyProduction`]s.
    pub fn new(productions: Vec<DependencyProduction>) -> Self {
        let mut head_index: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for prod in &productions {
            let entry = head_index.entry(prod.lhs().to_string()).or_default();
            for m in prod.rhs() {
                entry.insert(m.clone());
            }
        }
        Self {
            productions,
            head_index,
        }
    }

    /// Parse a [`DependencyGrammar`] from string notation using [`GrammarParseConfig::default`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn from_string(input: &str) -> Result<Self> {
        Self::from_string_with_config(input, &GrammarParseConfig::default())
    }

    /// Parse a [`DependencyGrammar`] from string notation under an explicit [`GrammarParseConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn from_string_with_config(input: &str, config: &GrammarParseConfig) -> Result<Self> {
        let prods = parser::parse_dependency_grammar(input, config)?;
        Ok(Self::new(prods))
    }

    /// Borrow all [`DependencyProduction`]s.
    pub fn productions(&self) -> &[DependencyProduction] {
        &self.productions
    }

    /// Return `true` if `head` licenses `modifier` in any production.
    pub fn contains(&self, head: &str, modifier: &str) -> bool {
        self.head_index
            .get(head)
            .is_some_and(|mods| mods.contains(modifier))
    }

    /// Return all licensed modifiers for `head` in deterministic lexicographical order.
    pub fn modifiers(&self, head: &str) -> Vec<&str> {
        self.head_index
            .get(head)
            .map(|mods| mods.iter().map(String::as_str).collect())
            .unwrap_or_default()
    }
}

impl fmt::Display for DependencyGrammar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Dependency grammar with {} productions",
            self.productions.len()
        )?;
        for prod in &self.productions {
            writeln!(f, "  {prod}")?;
        }
        Ok(())
    }
}

// DD:DQ-46 — Deterministic ProbabilisticDependencyGrammar backed by BTreeMap event probabilities.
/// Probabilistic dependency grammar pairing [`DependencyProduction`]s with validated
/// deterministic rule probabilities.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbabilisticDependencyGrammar {
    productions: Vec<DependencyProduction>,
    events: BTreeMap<DependencyProduction, f64>,
    head_index: BTreeMap<String, BTreeSet<String>>,
}

impl ProbabilisticDependencyGrammar {
    /// Construct a [`ProbabilisticDependencyGrammar`] from productions and a probability map.
    ///
    /// Rejects any non-finite probability or probability outside `[0.0, 1.0]` with
    /// [`NltkError::InvalidArgument`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn new(
        productions: Vec<DependencyProduction>,
        events: BTreeMap<DependencyProduction, f64>,
    ) -> Result<Self> {
        for (prod, &prob) in &events {
            if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
                return Err(NltkError::invalid_argument(
                    "events",
                    format!(
                        "dependency production `{prod}` probability must be finite and in [0.0, 1.0], got {prob}"
                    ),
                ));
            }
        }
        let mut head_index: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for prod in &productions {
            let entry = head_index.entry(prod.lhs().to_string()).or_default();
            for m in prod.rhs() {
                entry.insert(m.clone());
            }
        }
        Ok(Self {
            productions,
            events,
            head_index,
        })
    }

    /// Borrow all [`DependencyProduction`]s.
    pub fn productions(&self) -> &[DependencyProduction] {
        &self.productions
    }

    /// Return `true` if `head` licenses `modifier`.
    pub fn contains(&self, head: &str, modifier: &str) -> bool {
        self.head_index
            .get(head)
            .is_some_and(|mods| mods.contains(modifier))
    }

    /// Return the probability associated with `production`, or `0.0` if absent.
    pub fn prob(&self, production: &DependencyProduction) -> f64 {
        self.events.get(production).copied().unwrap_or(0.0)
    }

    /// Return the underlying deterministic production-to-probability map.
    pub fn events(&self) -> &BTreeMap<DependencyProduction, f64> {
        &self.events
    }
}

impl fmt::Display for ProbabilisticDependencyGrammar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Probabilistic dependency grammar with {} productions",
            self.productions.len()
        )?;
        for prod in &self.productions {
            writeln!(f, "  {prod} [{}]", self.prob(prod))?;
        }
        Ok(())
    }
}

fn decode_utf8<'a>(bytes: &'a [u8], resource_name: &str) -> Result<&'a str> {
    std::str::from_utf8(bytes).map_err(|err| {
        NltkError::serialization(
            "utf-8",
            format!("grammar resource `{resource_name}` is not valid UTF-8: {err}"),
        )
    })
}

// DD:DQ-19 — Plug CFG decoding into layer-0 DataFinder via ResourceDecoder.
// DD:DQ-47 — Provide CfgDecoder enforcing strict UTF-8 validation.
/// [`ResourceDecoder`] adapter that decodes UTF-8 `.cfg` resources into [`CFG`].
#[derive(Debug, Clone, Default)]
pub struct CfgDecoder {
    config: GrammarParseConfig,
}

impl CfgDecoder {
    /// Construct a [`CfgDecoder`] with an explicit [`GrammarParseConfig`].
    pub fn with_config(config: GrammarParseConfig) -> Self {
        Self { config }
    }

    /// Borrow the active [`GrammarParseConfig`].
    pub fn config(&self) -> &GrammarParseConfig {
        &self.config
    }
}

impl ResourceDecoder for CfgDecoder {
    type Output = CFG;

    fn decode(&self, bytes: &[u8], resource_name: &str) -> Result<Self::Output> {
        let text = decode_utf8(bytes, resource_name)?;
        CFG::from_string_with_config(text, &self.config)
    }
}

// DD:DQ-19 — Plug PCFG decoding into layer-0 DataFinder via ResourceDecoder.
// DD:DQ-47 — Provide PcfgDecoder enforcing strict UTF-8 validation.
/// [`ResourceDecoder`] adapter that decodes UTF-8 `.pcfg` resources into [`PCFG`].
#[derive(Debug, Clone, Default)]
pub struct PcfgDecoder {
    config: GrammarParseConfig,
}

impl PcfgDecoder {
    /// Construct a [`PcfgDecoder`] with an explicit [`GrammarParseConfig`].
    pub fn with_config(config: GrammarParseConfig) -> Self {
        Self { config }
    }

    /// Borrow the active [`GrammarParseConfig`].
    pub fn config(&self) -> &GrammarParseConfig {
        &self.config
    }
}

impl ResourceDecoder for PcfgDecoder {
    type Output = PCFG;

    fn decode(&self, bytes: &[u8], resource_name: &str) -> Result<Self::Output> {
        let text = decode_utf8(bytes, resource_name)?;
        PCFG::from_string_with_config(text, &self.config)
    }
}

// DD:DQ-19 — Plug FeatureGrammar decoding into layer-0 DataFinder via ResourceDecoder.
// DD:DQ-47 — Provide FeatureGrammarDecoder enforcing strict UTF-8 validation.
/// [`ResourceDecoder`] adapter that decodes UTF-8 `.fcfg` resources into [`FeatureGrammar`].
#[derive(Debug, Clone, Default)]
pub struct FeatureGrammarDecoder {
    config: GrammarParseConfig,
}

impl FeatureGrammarDecoder {
    /// Construct a [`FeatureGrammarDecoder`] with an explicit [`GrammarParseConfig`].
    pub fn with_config(config: GrammarParseConfig) -> Self {
        Self { config }
    }

    /// Borrow the active [`GrammarParseConfig`].
    pub fn config(&self) -> &GrammarParseConfig {
        &self.config
    }
}

impl ResourceDecoder for FeatureGrammarDecoder {
    type Output = FeatureGrammar;

    fn decode(&self, bytes: &[u8], resource_name: &str) -> Result<Self::Output> {
        let text = decode_utf8(bytes, resource_name)?;
        FeatureGrammar::from_string_with_config(text, &self.config)
    }
}

// DD:DQ-19 — Plug DependencyGrammar decoding into layer-0 DataFinder via ResourceDecoder.
// DD:DQ-47 — Provide DependencyGrammarDecoder enforcing strict UTF-8 validation.
/// [`ResourceDecoder`] adapter that decodes UTF-8 dependency grammar resources into
/// [`DependencyGrammar`].
#[derive(Debug, Clone, Default)]
pub struct DependencyGrammarDecoder {
    config: GrammarParseConfig,
}

impl DependencyGrammarDecoder {
    /// Construct a [`DependencyGrammarDecoder`] with an explicit [`GrammarParseConfig`].
    pub fn with_config(config: GrammarParseConfig) -> Self {
        Self { config }
    }

    /// Borrow the active [`GrammarParseConfig`].
    pub fn config(&self) -> &GrammarParseConfig {
        &self.config
    }
}

impl ResourceDecoder for DependencyGrammarDecoder {
    type Output = DependencyGrammar;

    fn decode(&self, bytes: &[u8], resource_name: &str) -> Result<Self::Output> {
        let text = decode_utf8(bytes, resource_name)?;
        DependencyGrammar::from_string_with_config(text, &self.config)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    use nltk_resf_infra::SecurityErrorKind;
    use nltk_resf_infra::data::DataFinder;

    use super::*;
    use crate::logic::LogicDecoder;
    use crate::tree::Tree;

    fn assert_send_sync_static<T: Send + Sync + 'static>() {}

    #[test]
    fn types_are_send_sync_static() {
        assert_send_sync_static::<Nonterminal>();
        assert_send_sync_static::<Symbol>();
        assert_send_sync_static::<Production>();
        assert_send_sync_static::<ProbabilisticProduction>();
        assert_send_sync_static::<FeatureSymbol>();
        assert_send_sync_static::<FeatureProduction>();
        assert_send_sync_static::<DependencyProduction>();
        assert_send_sync_static::<GrammarParseConfig>();
        assert_send_sync_static::<CFG>();
        assert_send_sync_static::<PCFG>();
        assert_send_sync_static::<FeatureGrammar>();
        assert_send_sync_static::<DependencyGrammar>();
        assert_send_sync_static::<ProbabilisticDependencyGrammar>();
        assert_send_sync_static::<CfgDecoder>();
        assert_send_sync_static::<PcfgDecoder>();
        assert_send_sync_static::<FeatureGrammarDecoder>();
        assert_send_sync_static::<DependencyGrammarDecoder>();
    }

    #[test]
    fn grammar_doctest_toy_cfg_and_empty_distinction() {
        let toy = CFG::from_string(
            "S -> NP VP\n\
             PP -> P NP\n\
             NP -> Det N | NP PP\n\
             VP -> V NP | VP PP\n\
             Det -> 'a' | 'the'\n\
             N -> 'dog' | 'cat'\n\
             V -> 'chased' | 'sat'\n\
             P -> 'on' | 'in'\n",
        )
        .unwrap();
        assert_eq!(toy.start().symbol(), "S");
        assert_eq!(toy.productions().len(), 14);
        assert!(
            toy.check_coverage(&["the", "dog", "chased", "a", "cat"])
                .is_ok()
        );
        assert!(toy.check_coverage(&["unknown"]).is_err());

        // CNF nonterminal characters (bug 474):
        let cnf_nt = CFG::from_string("VP^<TOP> -> VBP NP^<VP-TOP>").unwrap();
        assert_eq!(cnf_nt.productions()[0].lhs().symbol(), "VP^<TOP>");

        // Distinguish empty string terminal `''` vs empty RHS `B -> 'b' |`:
        let with_empty_str = CFG::from_string("S -> A B\nA -> 'a'\nB -> 'b' | ''\n").unwrap();
        assert!(with_empty_str.is_nonempty());
        assert_eq!(
            with_empty_str.productions_for_lhs(&Nonterminal::new("B").unwrap())[1].rhs(),
            &[Symbol::Terminal(String::new())]
        );

        let with_empty_prod = CFG::from_string("S -> A B\nA -> 'a'\nB -> 'b' |\n").unwrap();
        assert!(!with_empty_prod.is_nonempty());
        assert!(with_empty_prod.productions_for_lhs(&Nonterminal::new("B").unwrap())[1].is_empty());
    }

    #[test]
    fn grammar_doctest_chomsky_normal_form_and_unit_cycle_guard() {
        let mixed = CFG::from_string(
            "S -> NP VP\n\
             PP -> P NP\n\
             NP -> NP PP P\n\
             NP -> 'the' Nom | 'a' Nom\n\
             VP -> V NP | VP PP\n\
             Det -> 'a' | 'the'\n\
             Nom -> 'dog' | 'cat'\n\
             V -> 'chased' | 'sat'\n\
             P -> 'on' | 'in'\n",
        )
        .unwrap();
        assert_eq!(mixed.productions().len(), 15);
        let cnf = mixed
            .chomsky_normal_form(DEFAULT_CNF_PADDING, false)
            .unwrap();
        assert_eq!(cnf.productions().len(), 18);
        assert!(cnf.is_chomsky_normal_form());

        // Unit-rule cycle A -> B, B -> A must terminate cleanly (CWE-835 guard).
        let cyclic = CFG::from_string("A -> B\nB -> A\nB -> 'x'\n").unwrap();
        let cyclic_cnf = cyclic
            .chomsky_normal_form(DEFAULT_CNF_PADDING, false)
            .unwrap();
        assert!(cyclic_cnf.is_chomsky_normal_form());
        assert!(cyclic_cnf.check_coverage(&["x"]).is_ok());
    }

    #[test]
    fn pcfg_parsing_validation_and_tree_induce_pcfg() {
        let pcfg = PCFG::from_string(
            "S -> NP VP [1.0]\n\
             NP -> Det N [0.5] | NP PP [0.25] | 'John' [0.1] | 'I' [0.15]\n\
             Det -> 'the' [0.8] | 'my' [0.2]\n\
             N -> 'man' [0.5] | 'telescope' [0.5]\n\
             VP -> VP PP [0.1] | V NP [0.7] | V [0.2]\n\
             V -> 'ate' [0.35] | 'saw' [0.65]\n\
             PP -> P NP [1.0]\n\
             P -> 'with' [0.61] | 'under' [0.39]\n",
        )
        .unwrap();
        assert_eq!(pcfg.start().symbol(), "S");
        assert_eq!(pcfg.productions().len(), 17);

        // Out-of-range probability rejected with InvalidArgument.
        assert!(matches!(
            ProbabilisticProduction::new(Nonterminal::new("S").unwrap(), vec![], 1.5),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(matches!(
            ProbabilisticProduction::new(Nonterminal::new("S").unwrap(), vec![], f64::NAN),
            Err(NltkError::InvalidArgument { .. })
        ));

        // Sum not close to 1.0 rejected with Domain error.
        let bad_sum = PCFG::from_string("S -> 'a' [0.4] | 'b' [0.4]");
        assert!(matches!(
            bad_sum,
            Err(NltkError::Domain {
                module: "grammar",
                ..
            })
        ));

        // Tree::from_string -> Tree::productions -> induce_pcfg pipeline:
        let t1 = Tree::from_string("(S (NP (Det the) (N cat)) (VP (V sat)))").unwrap();
        let t2 = Tree::from_string("(S (NP (Det a) (N dog)) (VP (V ran)))").unwrap();
        let mut all_prods = t1.productions();
        all_prods.extend(t2.productions());
        let induced = induce_pcfg(Nonterminal::new("S").unwrap(), &all_prods).unwrap();
        assert_eq!(
            induced
                .productions_for_lhs(&Nonterminal::new("S").unwrap())
                .len(),
            1
        );
        assert!(
            (induced.productions_for_lhs(&Nonterminal::new("Det").unwrap())[0].prob() - 0.5).abs()
                < 1e-12
        );
    }

    #[test]
    fn feature_grammar_sem3_and_featgram_golden_parity() {
        let sem3 = FeatureGrammar::from_string(
            "# Minimal feature-based grammar\n\
             % start S\n\
             S[sem=?vp] -> NP[sem=?np] VP[subj=?np, sem=?vp]\n\
             VP[sem=?v, subj=?np] -> IV[sem=?v, subj=?np]\n\
             NP[sem=[index='k',name='kim']] -> 'Kim'\n\
             IV[sem=[rel='bark', arg=?i], subj=[sem=[index=?i]]] -> 'barks'\n",
        )
        .unwrap();
        assert_eq!(sem3.start().to_string(), "S[]");
        assert_eq!(sem3.productions().len(), 4);
        assert!(sem3.check_coverage(&["Kim", "barks"]).is_ok());

        let dp = FeatureGrammar::from_string(
            "% start DP\n\
             DP[AGR=?a] -> D[AGR=?a] N[AGR=?a]\n\
             D[AGR=[NUM='pl', PERS=3]] -> 'these' | 'those'\n\
             N[AGR=[NUM='pl', GND='f']] -> 'girls'\n",
        )
        .unwrap();
        assert_eq!(dp.start().to_string(), "DP[]");
        assert_eq!(dp.productions().len(), 4);

        // Unify D and N AGR features to verify golden result from featgram.doctest.
        let d_lhs = dp.productions()[1].lhs();
        let n_lhs = dp.productions()[3].lhs();
        let d_agr = d_lhs
            .unify(
                &FeatStruct::from_string("D[AGR=[GND='f', NUM='pl']]").unwrap(),
                None,
            )
            .unwrap()
            .unwrap();
        assert_eq!(d_agr.to_string(), "D[AGR=[GND='f', NUM='pl', PERS=3]]");
        assert!(n_lhs.to_string().contains("GND='f'"));
    }

    #[test]
    fn dependency_grammar_and_probabilistic_dependency_grammar() {
        let dg = DependencyGrammar::from_string(
            "'scratch' -> 'cats' | 'walls'\n\
             'walls' -> 'the'\n\
             'cats' -> 'the'\n",
        )
        .unwrap();
        assert_eq!(dg.productions().len(), 4);
        assert!(dg.contains("scratch", "cats"));
        assert!(dg.contains("scratch", "walls"));
        assert!(!dg.contains("cats", "walls"));
        assert_eq!(dg.modifiers("scratch"), vec!["cats", "walls"]);

        let mut events = BTreeMap::new();
        events.insert(dg.productions()[0].clone(), 0.6);
        events.insert(dg.productions()[1].clone(), 0.4);
        let pdg = ProbabilisticDependencyGrammar::new(dg.productions().to_vec(), events).unwrap();
        assert!(pdg.contains("scratch", "cats"));
        assert!((pdg.prob(&dg.productions()[0]) - 0.6).abs() < 1e-12);

        // Oversized quoted token rejected (CWE-407).
        let huge = format!("'{}' -> 'b'", "a".repeat(DEFAULT_MAX_DEP_TOKEN_LEN + 1));
        assert!(matches!(
            DependencyGrammar::from_string(&huge),
            Err(NltkError::Domain {
                module: "grammar",
                ..
            })
        ));
    }

    #[test]
    fn data_finder_load_with_five_decoders_and_pickle_block() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("nltk_core2_decoders_{stamp}"));
        fs::create_dir_all(&dir).unwrap();

        fs::write(
            dir.join("toy.cfg"),
            "S -> NP VP\nNP -> 'Kim'\nVP -> 'walks'\n",
        )
        .unwrap();
        fs::write(dir.join("toy.pcfg"), "S -> 'a' [0.7] | 'b' [0.3]\n").unwrap();
        fs::write(
            dir.join("sem.fcfg"),
            "% start S\nS[SEM=<?vp(?np)>] -> NP[SEM=?np] VP[SEM=?vp]\nNP[SEM=<john>] -> 'John'\n",
        )
        .unwrap();
        fs::write(dir.join("dep.cfg"), "'scratch' -> 'cats' | 'walls'\n").unwrap();
        fs::write(dir.join("rules.fol"), "# logic\nexists x.walk(x)\n").unwrap();
        fs::write(dir.join("evil.pickle"), b"not-allowed").unwrap();

        let finder = DataFinder::new(vec![dir.clone()]);

        let cfg = finder.load_with("toy.cfg", &CfgDecoder::default()).unwrap();
        assert_eq!(cfg.productions().len(), 3);

        let pcfg = finder
            .load_with("toy.pcfg", &PcfgDecoder::default())
            .unwrap();
        assert_eq!(pcfg.productions().len(), 2);

        let fcfg = finder
            .load_with("sem.fcfg", &FeatureGrammarDecoder::default())
            .unwrap();
        assert_eq!(fcfg.productions().len(), 2);

        let dg = finder
            .load_with("dep.cfg", &DependencyGrammarDecoder::default())
            .unwrap();
        assert!(dg.contains("scratch", "cats"));

        let fol = finder
            .load_with("rules.fol", &LogicDecoder::default())
            .unwrap();
        assert_eq!(fol.len(), 1);

        // `.pickle` must be blocked even through load_with.
        let pickle_err = finder
            .load_with("evil.pickle", &CfgDecoder::default())
            .unwrap_err();
        assert!(matches!(
            pickle_err,
            NltkError::SecurityViolation {
                kind: SecurityErrorKind::UnsafeDeserialization,
                ..
            }
        ));

        // Invalid UTF-8 bytes must fail strictly with Serialization error.
        assert!(matches!(
            CfgDecoder::default().decode(&[0xff, 0xfe], "bad.cfg"),
            Err(NltkError::Serialization { format, .. }) if format == "utf-8"
        ));

        let _ = fs::remove_dir_all(&dir);
    }
}
