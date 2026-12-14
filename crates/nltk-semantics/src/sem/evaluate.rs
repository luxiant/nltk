//! First-order model-theoretic semantics evaluation (`Valuation`, `Assignment`, `Model`,
//! and `ValuationDecoder`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use nltk_resf_core::logic::{Expression, Variable};
use nltk_resf_infra::data::ResourceDecoder;
use nltk_resf_infra::{NltkError, Result};

use crate::limits::SemanticsLimits;

// DD:DQ-139 — Enforce SemanticsLimits and map semantic evaluation errors to NltkError::Domain.
// DD:DQ-140 — Implement ValuationValue, EvalValue, Valuation, ValuationDecoder, Assignment, and Model.

fn sem_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("sem", msg)
}

/// Value assigned to a non-logical constant in a first-order [`Valuation`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ValuationValue {
    /// Explicitly undefined semantic value.
    Undefined,
    /// Domain individual identifier (e.g. `"b1"`).
    Individual(String),
    /// Nullary propositional truth value.
    Bool(bool),
    /// Uniform-arity set of tuples over domain individuals.
    Relation(BTreeSet<Vec<String>>),
}

impl fmt::Display for ValuationValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Undefined => f.write_str("Undefined"),
            Self::Individual(s) => write!(f, "'{s}'"),
            Self::Bool(b) => write!(f, "{}", if *b { "True" } else { "False" }),
            Self::Relation(tuples) => {
                f.write_str("{")?;
                for (i, tup) in tuples.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    f.write_str("(")?;
                    for (j, elem) in tup.iter().enumerate() {
                        if j > 0 {
                            f.write_str(", ")?;
                        }
                        write!(f, "'{elem}'")?;
                    }
                    if tup.len() == 1 {
                        f.write_str(",")?;
                    }
                    f.write_str(")")?;
                }
                f.write_str("}")
            }
        }
    }
}

/// Three-valued evaluation result returned by [`Model::evaluate`] and [`Model::satisfy`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum EvalValue {
    /// Classical Boolean truth value.
    Bool(bool),
    /// Undefined interpretation (e.g., unbound variable or unknown constant).
    Undefined,
    /// Characteristic function produced by evaluating a lambda abstraction over the model domain.
    Func(BTreeMap<String, EvalValue>),
}

impl fmt::Display for EvalValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bool(true) => f.write_str("True"),
            Self::Bool(false) => f.write_str("False"),
            Self::Undefined => f.write_str("Undefined"),
            Self::Func(map) => {
                f.write_str("{")?;
                for (idx, (k, v)) in map.iter().enumerate() {
                    if idx > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "'{k}': {v}")?;
                }
                f.write_str("}")
            }
        }
    }
}

/// Check whether `rel` is a valid uniform-arity relation (empty relations are valid).
///
/// Returns `Err(NltkError::Domain { module: "sem", .. })` if tuples have inconsistent lengths.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
pub fn is_rel(rel: &BTreeSet<Vec<String>>) -> Result<bool> {
    let mut expected: Option<usize> = None;
    for tuple in rel {
        match expected {
            None => expected = Some(tuple.len()),
            Some(len) if tuple.len() != len => {
                return Err(sem_err(format!(
                    "relation contains tuples of inconsistent lengths ({len} vs {})",
                    tuple.len()
                )));
            }
            Some(_) => {}
        }
    }
    Ok(true)
}

/// Convert an iterable of individual strings into a set of unary tuples `{(x,)}`.
pub fn set2rel<I, S>(items: I) -> BTreeSet<Vec<String>>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    items.into_iter().map(|s| vec![s.into()]).collect()
}

/// Return the arity of a relation (`0` for an empty relation).
pub fn arity(rel: &BTreeSet<Vec<String>>) -> usize {
    rel.iter().next().map_or(0, Vec::len)
}

/// Deterministic, thread-safe mapping from non-logical constants to semantic values.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Valuation {
    entries: BTreeMap<String, ValuationValue>,
}

impl Valuation {
    /// Construct a [`Valuation`] from `(symbol, value)` pairs, validating uniform relation arity.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn new<I, S>(pairs: I) -> Result<Self>
    where
        I: IntoIterator<Item = (S, ValuationValue)>,
        S: Into<String>,
    {
        let mut entries = BTreeMap::new();
        for (sym, val) in pairs {
            if let ValuationValue::Relation(ref rel) = val {
                is_rel(rel)?;
            }
            entries.insert(sym.into(), val);
        }
        Ok(Self { entries })
    }

    /// Parse a valuation string using default [`SemanticsLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Serialization`] or [`NltkError::Domain`] when malformed encoded or
    /// textual formats or domain or algorithmic constraints occur.
    pub fn from_string(input: &str) -> Result<Self> {
        read_valuation(input)
    }

    /// Parse a valuation string using explicit [`SemanticsLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Serialization`] or [`NltkError::Domain`] when malformed encoded or
    /// textual formats or domain or algorithmic constraints occur.
    pub fn from_string_with_limits(input: &str, limits: &SemanticsLimits) -> Result<Self> {
        read_valuation_with_limits(input, limits)
    }

    /// Look up the [`ValuationValue`] assigned to `symbol`.
    pub fn get(&self, symbol: &str) -> Option<&ValuationValue> {
        self.entries.get(symbol)
    }

    /// Insert or update a single `(symbol, value)` mapping after validating relation arity.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn insert(&mut self, symbol: impl Into<String>, value: ValuationValue) -> Result<()> {
        if let ValuationValue::Relation(ref rel) = value {
            is_rel(rel)?;
        }
        self.entries.insert(symbol.into(), value);
        Ok(())
    }

    /// Return the underlying deterministic entry map.
    pub fn entries(&self) -> &BTreeMap<String, ValuationValue> {
        &self.entries
    }

    /// Return the set-theoretic domain induced by all individuals and relation tuples.
    pub fn domain(&self) -> BTreeSet<String> {
        let mut dom = BTreeSet::new();
        for val in self.entries.values() {
            match val {
                ValuationValue::Individual(entity) => {
                    dom.insert(entity.clone());
                }
                ValuationValue::Relation(tuples) => {
                    for tuple in tuples {
                        for elem in tuple {
                            dom.insert(elem.clone());
                        }
                    }
                }
                ValuationValue::Bool(_) | ValuationValue::Undefined => {}
            }
        }
        dom
    }

    /// Return all non-logical constant symbols recognized by this valuation in sorted order.
    pub fn symbols(&self) -> Vec<String> {
        self.entries.keys().cloned().collect()
    }

    /// Return the number of symbol bindings in this valuation.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` if this valuation has no bindings.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl fmt::Display for Valuation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("{")?;
        for (idx, (k, v)) in self.entries.iter().enumerate() {
            if idx > 0 {
                f.write_str(",\n ")?;
            }
            write!(f, "'{k}': {v}")?;
        }
        f.write_str("}")
    }
}

/// Find the first `=+>` delimiter in `line` in strictly linear `O(n)` time (CVE-2026-12890).
fn split_valuation_arrow(line: &str) -> Option<(&str, &str)> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'=' {
            let start = i;
            while i < bytes.len() && bytes[i] == b'=' {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'>' {
                return Some((line[..start].trim(), line[i + 1..].trim()));
            }
        } else {
            i += 1;
        }
    }
    None
}

fn parse_valuation_line(
    line: &str,
    linenum: usize,
    limits: &SemanticsLimits,
) -> Result<(String, ValuationValue)> {
    let Some((symbol, raw_value)) = split_valuation_arrow(line) else {
        return Err(sem_err(format!(
            "unable to parse valuation line {linenum}: missing '=>' delimiter"
        )));
    };
    if symbol.is_empty() || raw_value.is_empty() {
        return Err(sem_err(format!(
            "unable to parse valuation line {linenum}: empty symbol or value"
        )));
    }

    if let Some(rest) = raw_value.strip_prefix('{') {
        let Some(inner) = rest.strip_suffix('}') else {
            return Err(sem_err(format!(
                "unable to parse valuation line {linenum}: unclosed '{{' set literal"
            )));
        };
        let inner = inner.trim();
        if inner.is_empty() {
            return Ok((
                symbol.to_string(),
                ValuationValue::Relation(BTreeSet::new()),
            ));
        }

        if inner.contains('(') || inner.contains(')') {
            let mut tuples = BTreeSet::new();
            let bytes = inner.as_bytes();
            let mut idx = 0usize;
            let max_tuple = limits.max_valuation_tuple_len();
            while idx < bytes.len() {
                while idx < bytes.len() && (bytes[idx].is_ascii_whitespace() || bytes[idx] == b',')
                {
                    idx += 1;
                }
                if idx >= bytes.len() {
                    break;
                }
                if bytes[idx] != b'(' {
                    return Err(sem_err(format!(
                        "unable to parse valuation line {linenum}: expected '(' in tuple relation"
                    )));
                }
                let tuple_start = idx;
                idx += 1;
                let content_start = idx;
                let mut found_close = false;
                while idx < bytes.len() {
                    if bytes[idx] == b'(' {
                        return Err(sem_err(format!(
                            "unable to parse valuation line {linenum}: nested '(' inside tuple expression"
                        )));
                    }
                    if bytes[idx] == b')' {
                        found_close = true;
                        break;
                    }
                    idx += 1;
                }
                if !found_close {
                    return Err(sem_err(format!(
                        "unable to parse valuation line {linenum}: unclosed tuple expression"
                    )));
                }
                let tuple_end = idx;
                let char_len = inner[tuple_start..=tuple_end].chars().count();
                if char_len > max_tuple {
                    return Err(sem_err(format!(
                        "unable to parse valuation line {linenum}: tuple expression exceeds max length ({max_tuple})"
                    )));
                }
                let content = inner[content_start..tuple_end].trim();
                if content.is_empty() {
                    return Err(sem_err(format!(
                        "unable to parse valuation line {linenum}: empty tuple expression"
                    )));
                }
                let elems: Vec<String> = content
                    .split(',')
                    .map(|part| part.trim().to_string())
                    .filter(|part| !part.is_empty())
                    .collect();
                if elems.is_empty() {
                    return Err(sem_err(format!(
                        "unable to parse valuation line {linenum}: empty tuple elements"
                    )));
                }
                tuples.insert(elems);
                idx = tuple_end + 1;
            }
            is_rel(&tuples)?;
            Ok((symbol.to_string(), ValuationValue::Relation(tuples)))
        } else {
            let mut rel = BTreeSet::new();
            for item in inner.split(',') {
                let elem = item.trim();
                if !elem.is_empty() {
                    rel.insert(vec![elem.to_string()]);
                }
            }
            Ok((symbol.to_string(), ValuationValue::Relation(rel)))
        }
    } else {
        Ok((
            symbol.to_string(),
            ValuationValue::Individual(raw_value.to_string()),
        ))
    }
}

/// Parse a valuation string into a [`Valuation`] using default [`SemanticsLimits`].
///
/// # Errors
///
/// Returns [`NltkError::Serialization`] or [`NltkError::Domain`] when malformed encoded or
/// textual formats or domain or algorithmic constraints occur.
pub fn read_valuation(input: &str) -> Result<Valuation> {
    read_valuation_with_limits(input, &SemanticsLimits::default())
}

/// Parse a valuation string into a [`Valuation`] enforcing `limits`.
///
/// # Errors
///
/// Returns [`NltkError::Serialization`] or [`NltkError::Domain`] when malformed encoded or
/// textual formats or domain or algorithmic constraints occur, or propagates underlying
/// [`NltkError`] failures.
pub fn read_valuation_with_limits(input: &str, limits: &SemanticsLimits) -> Result<Valuation> {
    limits.validate()?;
    let mut pairs = Vec::new();
    for (linenum, raw_line) in input.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        pairs.push(parse_valuation_line(line, linenum, limits)?);
    }
    Valuation::new(pairs)
}

/// [`ResourceDecoder`] adapter that loads UTF-8 `.val` files into a [`Valuation`].
#[derive(Debug, Clone, Default)]
pub struct ValuationDecoder {
    limits: SemanticsLimits,
}

impl ValuationDecoder {
    /// Create a [`ValuationDecoder`] with explicit [`SemanticsLimits`].
    pub fn with_limits(limits: SemanticsLimits) -> Self {
        Self { limits }
    }

    /// Borrow the configured [`SemanticsLimits`].
    pub fn limits(&self) -> &SemanticsLimits {
        &self.limits
    }
}

impl ResourceDecoder for ValuationDecoder {
    type Output = Valuation;

    fn decode(&self, bytes: &[u8], _resource_name: &str) -> Result<Self::Output> {
        let text = std::str::from_utf8(bytes).map_err(|err| {
            NltkError::serialization("val", format!("valuation is not valid UTF-8: {err}"))
        })?;
        read_valuation_with_limits(text, &self.limits)
    }
}

/// Variable assignment mapping individual variables to entities within a domain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Assignment {
    domain: BTreeSet<String>,
    bindings: BTreeMap<String, String>,
}

impl Assignment {
    /// Create an [`Assignment`] over `domain` with initial `(variable, entity)` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn new<I, K, V>(domain: BTreeSet<String>, assign: I) -> Result<Self>
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        let mut assignment = Self {
            domain,
            bindings: BTreeMap::new(),
        };
        for (var, val) in assign {
            assignment.add(var, val)?;
        }
        Ok(assignment)
    }

    /// Create an empty [`Assignment`] over `domain`.
    pub fn empty(domain: BTreeSet<String>) -> Self {
        Self {
            domain,
            bindings: BTreeMap::new(),
        }
    }

    /// Borrow the domain of discourse for this assignment.
    pub fn domain(&self) -> &BTreeSet<String> {
        &self.domain
    }

    /// Borrow the deterministic variable-to-entity mapping.
    pub fn bindings(&self) -> &BTreeMap<String, String> {
        &self.bindings
    }

    /// Look up the entity assigned to `var`.
    pub fn get(&self, var: &str) -> Option<&str> {
        self.bindings.get(var).map(String::as_str)
    }

    /// Bind individual variable `var` to domain entity `val`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn add(&mut self, var: impl Into<String>, val: impl Into<String>) -> Result<&mut Self> {
        let var = var.into();
        let val = val.into();
        if !self.domain.contains(&val) {
            return Err(sem_err(format!(
                "entity '{val}' is not in the assignment domain"
            )));
        }
        let parsed = Variable::new(var.clone())?;
        if !parsed.is_indvar() {
            return Err(sem_err(format!(
                "wrong format for an individual variable: '{var}'"
            )));
        }
        self.bindings.insert(var, val);
        Ok(self)
    }

    /// Remove a single variable binding, or clear all bindings when `var` is `None`.
    pub fn purge(&mut self, var: Option<&str>) {
        match var {
            Some(name) => {
                self.bindings.remove(name);
            }
            None => self.bindings.clear(),
        }
    }

    /// Return `(entity, variable)` pairs sorted deterministically (matching `Assignment.variant`).
    pub fn variant(&self) -> Vec<(String, String)> {
        let mut pairs: Vec<(String, String)> = self
            .bindings
            .iter()
            .map(|(var, val)| (val.clone(), var.clone()))
            .collect();
        pairs.sort();
        pairs
    }
}

impl fmt::Display for Assignment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("g")?;
        for (val, var) in self.variant() {
            write!(f, "[{val}/{var}]")?;
        }
        Ok(())
    }
}

/// Compute the greatest number of nested domain-quantifying binders (`all`/`exists`/`iota`/`\`)
/// along any path in `expr` (CVE-2026-12840 / CWE-770).
pub fn max_binder_depth(expr: &Expression) -> usize {
    match expr {
        Expression::All { term, .. }
        | Expression::Exists { term, .. }
        | Expression::Iota { term, .. }
        | Expression::Lambda { term, .. } => 1 + max_binder_depth(term),
        Expression::Application { function, argument } => {
            max_binder_depth(function).max(max_binder_depth(argument))
        }
        Expression::Negated(term) => max_binder_depth(term),
        Expression::And { first, second }
        | Expression::Or { first, second }
        | Expression::Imp { first, second }
        | Expression::Iff { first, second }
        | Expression::Equality { first, second } => {
            max_binder_depth(first).max(max_binder_depth(second))
        }
        _ => 0,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SemValue {
    Individual(String),
    Bool(bool),
    Relation(BTreeSet<Vec<String>>),
    Func(BTreeMap<String, SemValue>),
}

impl SemValue {
    fn into_eval_value(self) -> Result<EvalValue> {
        match self {
            Self::Bool(b) => Ok(EvalValue::Bool(b)),
            Self::Func(map) => {
                let mut out = BTreeMap::new();
                for (k, v) in map {
                    out.insert(k, v.into_eval_value()?);
                }
                Ok(EvalValue::Func(out))
            }
            Self::Individual(entity) => Err(sem_err(format!(
                "expression evaluated to individual '{entity}', not a truth value or characteristic function"
            ))),
            Self::Relation(_) => Err(sem_err(
                "expression evaluated to a bare relation, not a truth value or characteristic function",
            )),
        }
    }
}

/// First-order logic model consisting of a domain `D`, a [`Valuation`] `V`, and [`SemanticsLimits`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Model {
    domain: BTreeSet<String>,
    valuation: Valuation,
    limits: SemanticsLimits,
}

impl Model {
    /// Construct a [`Model`] using default [`SemanticsLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn new(domain: BTreeSet<String>, valuation: Valuation) -> Result<Self> {
        Self::with_limits(domain, valuation, SemanticsLimits::default())
    }

    /// Construct a [`Model`] enforcing explicit [`SemanticsLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn with_limits(
        domain: BTreeSet<String>,
        valuation: Valuation,
        limits: SemanticsLimits,
    ) -> Result<Self> {
        limits.validate()?;
        if domain.len() > limits.max_eval_domain_size() {
            return Err(sem_err(format!(
                "model domain size ({}) exceeds max_eval_domain_size ({})",
                domain.len(),
                limits.max_eval_domain_size()
            )));
        }
        let val_dom = valuation.domain();
        if !val_dom.is_subset(&domain) {
            return Err(sem_err(
                "valuation domain must be a subset of the model domain",
            ));
        }
        Ok(Self {
            domain,
            valuation,
            limits,
        })
    }

    /// Borrow the model domain of discourse.
    pub fn domain(&self) -> &BTreeSet<String> {
        &self.domain
    }

    /// Borrow the model [`Valuation`].
    pub fn valuation(&self) -> &Valuation {
        &self.valuation
    }

    /// Borrow the configured [`SemanticsLimits`].
    pub fn limits(&self) -> &SemanticsLimits {
        &self.limits
    }

    /// Parse `expr_str` and evaluate it under this model and assignment `g`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Serialization`] or [`NltkError::Domain`] when malformed encoded or
    /// textual formats or domain or algorithmic constraints occur, or propagates underlying
    /// [`NltkError`] failures.
    pub fn evaluate(&self, expr_str: &str, g: &Assignment) -> Result<EvalValue> {
        let parsed = Expression::from_string(expr_str)?;
        self.satisfy(&parsed, g)
    }

    /// Evaluate a parsed [`Expression`] under this model and assignment `g`.
    ///
    /// Enforces `|domain| ** max_binder_depth(parsed) <= limits.max_satisfy_operations()`
    /// before recursing (CVE-2026-12840 / CWE-770).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn satisfy(&self, parsed: &Expression, g: &Assignment) -> Result<EvalValue> {
        self.check_satisfy_cost(parsed)?;
        match self.satisfy_inner(parsed, g)? {
            None => Ok(EvalValue::Undefined),
            Some(val) => val.into_eval_value(),
        }
    }

    /// Interpret an atomic [`Expression`] using the model's [`Valuation`] and assignment `g`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn i(&self, parsed: &Expression, g: &Assignment) -> Result<ValuationValue> {
        let Some(var) = parsed.as_variable() else {
            return Ok(ValuationValue::Undefined);
        };
        if let Some(val) = self.valuation.get(var.name()) {
            return Ok(val.clone());
        }
        if matches!(parsed, Expression::IndividualVariable(_))
            && let Some(entity) = g.get(var.name())
        {
            return Ok(ValuationValue::Individual(entity.to_string()));
        }
        Ok(ValuationValue::Undefined)
    }

    /// Return all entities in `self.domain` that satisfy open formula `parsed` for free variable `var`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn satisfiers(
        &self,
        parsed: &Expression,
        var: &Variable,
        g: &Assignment,
    ) -> Result<BTreeSet<String>> {
        if !parsed.free().contains(var) {
            return Err(sem_err(format!(
                "variable '{}' is not free in '{parsed}'",
                var.name()
            )));
        }
        self.check_satisfy_cost(parsed)?;
        let mut results = BTreeSet::new();
        for entity in &self.domain {
            let mut next_g = g.clone();
            next_g.add(var.name(), entity.clone())?;
            if self.satisfy(parsed, &next_g)? == EvalValue::Bool(true) {
                results.insert(entity.clone());
            }
        }
        Ok(results)
    }

    fn check_satisfy_cost(&self, parsed: &Expression) -> Result<()> {
        let size = self.domain.len();
        if size < 2 {
            return Ok(());
        }
        let depth = max_binder_depth(parsed);
        let limit = self.limits.max_satisfy_operations();
        let mut ops: usize = 1;
        for _ in 0..depth {
            match ops.checked_mul(size) {
                Some(next) if next <= limit => ops = next,
                _ => {
                    return Err(sem_err(format!(
                        "refusing to evaluate formula: over domain of size {size}, nested binders of depth {depth} exceed max_satisfy_operations ({limit})"
                    )));
                }
            }
        }
        Ok(())
    }

    fn satisfy_inner(&self, parsed: &Expression, g: &Assignment) -> Result<Option<SemValue>> {
        match parsed {
            Expression::Application { function, argument } => {
                let (base, args) = parsed.uncurry();
                if base.is_variable_expr() {
                    let Some(funval) = self.satisfy_inner(base, g)? else {
                        return Ok(None);
                    };
                    match funval {
                        SemValue::Relation(rel) => {
                            let mut tuple = Vec::with_capacity(args.len());
                            for arg in args {
                                let Some(val) = self.satisfy_inner(arg, g)? else {
                                    return Ok(None);
                                };
                                match val {
                                    SemValue::Individual(entity) => tuple.push(entity),
                                    _ => {
                                        return Err(sem_err(format!(
                                            "predicate argument '{arg}' did not evaluate to a domain individual"
                                        )));
                                    }
                                }
                            }
                            Ok(Some(SemValue::Bool(rel.contains(&tuple))))
                        }
                        SemValue::Func(mut cur_map) => {
                            for (idx, arg) in args.iter().enumerate() {
                                let Some(val) = self.satisfy_inner(arg, g)? else {
                                    return Ok(None);
                                };
                                let SemValue::Individual(entity) = val else {
                                    return Err(sem_err(format!(
                                        "function argument '{arg}' did not evaluate to a domain individual"
                                    )));
                                };
                                let Some(next_val) = cur_map.remove(&entity) else {
                                    return Ok(None);
                                };
                                if idx + 1 == args.len() {
                                    return Ok(Some(next_val));
                                }
                                match next_val {
                                    SemValue::Func(next_map) => cur_map = next_map,
                                    _ => {
                                        return Err(sem_err(
                                            "cannot apply non-function value to remaining arguments",
                                        ));
                                    }
                                }
                            }
                            Ok(Some(SemValue::Func(cur_map)))
                        }
                        _ => Err(sem_err(format!(
                            "predicate '{base}' did not evaluate to a relation or function"
                        ))),
                    }
                } else {
                    let Some(funval) = self.satisfy_inner(function, g)? else {
                        return Ok(None);
                    };
                    let Some(argval) = self.satisfy_inner(argument, g)? else {
                        return Ok(None);
                    };
                    match (funval, argval) {
                        (SemValue::Func(map), SemValue::Individual(entity)) => {
                            Ok(map.get(&entity).cloned())
                        }
                        _ => Err(sem_err(format!(
                            "cannot apply expression '{function}' to '{argument}'"
                        ))),
                    }
                }
            }
            Expression::Negated(term) => match self.satisfy_inner(term, g)? {
                None => Ok(None),
                Some(SemValue::Bool(b)) => Ok(Some(SemValue::Bool(!b))),
                Some(_) => Err(sem_err("negated subformula did not evaluate to a Boolean")),
            },
            Expression::And { first, second } => match self.satisfy_inner(first, g)? {
                None => Ok(None),
                Some(SemValue::Bool(false)) => Ok(Some(SemValue::Bool(false))),
                Some(SemValue::Bool(true)) => match self.satisfy_inner(second, g)? {
                    None => Ok(None),
                    Some(SemValue::Bool(b)) => Ok(Some(SemValue::Bool(b))),
                    Some(_) => Err(sem_err("conjunct did not evaluate to a Boolean")),
                },
                Some(_) => Err(sem_err("conjunct did not evaluate to a Boolean")),
            },
            Expression::Or { first, second } => match self.satisfy_inner(first, g)? {
                None => Ok(None),
                Some(SemValue::Bool(true)) => Ok(Some(SemValue::Bool(true))),
                Some(SemValue::Bool(false)) => match self.satisfy_inner(second, g)? {
                    None => Ok(None),
                    Some(SemValue::Bool(b)) => Ok(Some(SemValue::Bool(b))),
                    Some(_) => Err(sem_err("disjunct did not evaluate to a Boolean")),
                },
                Some(_) => Err(sem_err("disjunct did not evaluate to a Boolean")),
            },
            Expression::Imp { first, second } => match self.satisfy_inner(first, g)? {
                None => Ok(None),
                Some(SemValue::Bool(false)) => Ok(Some(SemValue::Bool(true))),
                Some(SemValue::Bool(true)) => match self.satisfy_inner(second, g)? {
                    None => Ok(None),
                    Some(SemValue::Bool(b)) => Ok(Some(SemValue::Bool(b))),
                    Some(_) => Err(sem_err(
                        "implication consequent did not evaluate to a Boolean",
                    )),
                },
                Some(_) => Err(sem_err(
                    "implication antecedent did not evaluate to a Boolean",
                )),
            },
            Expression::Iff { first, second } => {
                let Some(lhs) = self.satisfy_inner(first, g)? else {
                    return Ok(None);
                };
                let Some(rhs) = self.satisfy_inner(second, g)? else {
                    return Ok(None);
                };
                match (lhs, rhs) {
                    (SemValue::Bool(a), SemValue::Bool(b)) => Ok(Some(SemValue::Bool(a == b))),
                    _ => Err(sem_err("biconditional operands must evaluate to Booleans")),
                }
            }
            Expression::Equality { first, second } => {
                let Some(lhs) = self.satisfy_inner(first, g)? else {
                    return Ok(None);
                };
                let Some(rhs) = self.satisfy_inner(second, g)? else {
                    return Ok(None);
                };
                Ok(Some(SemValue::Bool(lhs == rhs)))
            }
            Expression::All { variable, term } => {
                let mut next_g = g.clone();
                for entity in &self.domain {
                    next_g.add(variable.name(), entity.clone())?;
                    match self.satisfy_inner(term, &next_g)? {
                        None => return Ok(None),
                        Some(SemValue::Bool(false)) => return Ok(Some(SemValue::Bool(false))),
                        Some(SemValue::Bool(true)) => {}
                        Some(_) => {
                            return Err(sem_err(
                                "universally quantified body did not evaluate to a Boolean",
                            ));
                        }
                    }
                }
                Ok(Some(SemValue::Bool(true)))
            }
            Expression::Exists { variable, term } | Expression::Iota { variable, term } => {
                let mut next_g = g.clone();
                for entity in &self.domain {
                    next_g.add(variable.name(), entity.clone())?;
                    match self.satisfy_inner(term, &next_g)? {
                        None => return Ok(None),
                        Some(SemValue::Bool(true)) => return Ok(Some(SemValue::Bool(true))),
                        Some(SemValue::Bool(false)) => {}
                        Some(_) => {
                            return Err(sem_err(
                                "existentially quantified body did not evaluate to a Boolean",
                            ));
                        }
                    }
                }
                Ok(Some(SemValue::Bool(false)))
            }
            Expression::Lambda { variable, term } => {
                let mut cf = BTreeMap::new();
                let mut next_g = g.clone();
                for entity in &self.domain {
                    next_g.add(variable.name(), entity.clone())?;
                    let Some(val) = self.satisfy_inner(term, &next_g)? else {
                        return Ok(None);
                    };
                    cf.insert(entity.clone(), val);
                }
                Ok(Some(SemValue::Func(cf)))
            }
            _ => match self.i(parsed, g)? {
                ValuationValue::Undefined => Ok(None),
                ValuationValue::Individual(entity) => Ok(Some(SemValue::Individual(entity))),
                ValuationValue::Bool(b) => Ok(Some(SemValue::Bool(b))),
                ValuationValue::Relation(rel) => Ok(Some(SemValue::Relation(rel))),
            },
        }
    }
}

impl fmt::Display for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Domain = {:?},\nValuation = \n{}",
            self.domain, self.valuation
        )
    }
}
