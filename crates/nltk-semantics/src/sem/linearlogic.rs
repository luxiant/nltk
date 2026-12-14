//! Linear logic expressions, bindings, unification, and Iddo Lev compilation
//! for Glue Semantics without process-global mutable counters.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use nltk_resf_infra::{NltkError, Result};

// DD:DQ-139 — Eliminate global mutable counters in linear logic compilation and use deterministic BTreeMap bindings.
// DD:DQ-143 — Implement LinearLogicExpression, BindingDict, LinearLogicParser, unify, applyto, and simplify_compiled.

fn sem_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("sem", msg)
}

/// Maximum parsing depth for [`LinearLogicParser`].
pub const DEFAULT_MAX_LINEAR_LOGIC_DEPTH: usize = 200;

/// Newly generated assumption tuple `(var_name, linear_expr, fresh_index)` from compilation.
pub type CompiledAssumption = (String, LinearLogicExpression, usize);

/// Result of positive or negative Iddo Lev linear logic compilation.
pub type CompiledLinearLogic = (LinearLogicExpression, Vec<CompiledAssumption>);

/// Value-owned linear logic AST used by Glue Semantics.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum LinearLogicExpression {
    /// Lowercase atomic resource constant (e.g. `f`, `g`, `subj`).
    Constant {
        /// Constant resource label.
        name: String,
        /// Compiled linear dependency indices attached during negative compilation.
        dependencies: Vec<usize>,
    },
    /// Uppercase linear logic type variable (e.g. `F`, `G`, `H`).
    Variable {
        /// Variable identifier.
        name: String,
        /// Compiled linear dependency indices attached during negative compilation.
        dependencies: Vec<usize>,
    },
    /// Linear implication `(antecedent -o consequent)`.
    Imp {
        /// Antecedent expression.
        antecedent: Box<LinearLogicExpression>,
        /// Consequent expression.
        consequent: Box<LinearLogicExpression>,
    },
    /// Linear modus ponens application `function(argument)` with unified bindings.
    Application {
        /// Applied linear implication expression.
        function: Box<LinearLogicExpression>,
        /// Argument expression.
        argument: Box<LinearLogicExpression>,
        /// Variable bindings established by unifying `function.antecedent` with `argument`.
        bindings: BindingDict,
    },
}

impl LinearLogicExpression {
    /// Construct a constant linear logic atom with empty dependencies.
    pub fn constant(name: impl Into<String>) -> Self {
        Self::Constant {
            name: name.into(),
            dependencies: Vec::new(),
        }
    }

    /// Construct a variable linear logic atom with empty dependencies.
    pub fn variable(name: impl Into<String>) -> Self {
        Self::Variable {
            name: name.into(),
            dependencies: Vec::new(),
        }
    }

    /// Construct an atomic expression classifying uppercase-initial names as [`Self::Variable`]
    /// and all others as [`Self::Constant`].
    pub fn atomic(name: impl Into<String>) -> Self {
        let name = name.into();
        if name.chars().next().is_some_and(char::is_uppercase) {
            Self::variable(name)
        } else {
            Self::constant(name)
        }
    }

    /// Construct a linear implication `(antecedent -o consequent)`.
    pub fn imp(antecedent: Self, consequent: Self) -> Self {
        Self::Imp {
            antecedent: Box::new(antecedent),
            consequent: Box::new(consequent),
        }
    }

    /// Parse a linear logic expression using [`LinearLogicParser`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn from_string(input: &str) -> Result<Self> {
        LinearLogicParser::new().parse(input)
    }

    /// Borrow atomic dependencies if this expression is a [`Self::Constant`] or [`Self::Variable`].
    pub fn dependencies(&self) -> &[usize] {
        match self {
            Self::Constant { dependencies, .. } | Self::Variable { dependencies, .. } => {
                dependencies
            }
            _ => &[],
        }
    }

    /// Return a clone with an additional dependency index attached to the atomic head.
    pub(crate) fn with_added_dependency(&self, dep: usize) -> Result<Self> {
        match self {
            Self::Constant { name, dependencies } => {
                let mut deps = dependencies.clone();
                deps.push(dep);
                Ok(Self::Constant {
                    name: name.clone(),
                    dependencies: deps,
                })
            }
            Self::Variable { name, dependencies } => {
                let mut deps = dependencies.clone();
                deps.push(dep);
                Ok(Self::Variable {
                    name: name.clone(),
                    dependencies: deps,
                })
            }
            _ => Err(sem_err(format!(
                "cannot attach dependency index to non-atomic linear logic expression '{self}'"
            ))),
        }
    }

    /// Return a clone with atomic dependencies cleared.
    pub fn without_dependencies(&self) -> Self {
        match self {
            Self::Constant { name, .. } => Self::constant(name.clone()),
            Self::Variable { name, .. } => Self::variable(name.clone()),
            other => other.clone(),
        }
    }

    /// Apply this linear logic expression to `argument` with optional compiled `argument_indices`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn applyto(
        &self,
        argument: &Self,
        argument_indices: Option<&BTreeSet<usize>>,
    ) -> Result<Self> {
        let func_simp = self.simplify(None)?;
        let arg_simp = argument.simplify(None)?;

        let Self::Imp { antecedent, .. } = &func_simp else {
            return Err(sem_err(format!(
                "cannot apply non-implication linear logic expression '{func_simp}' to '{arg_simp}'"
            )));
        };

        let mut bindings = BindingDict::new();
        if let Self::Application { bindings: fb, .. } = self {
            bindings = bindings.combine(fb)?;
        }
        if let Self::Application { bindings: ab, .. } = argument {
            bindings = bindings.combine(ab)?;
        }
        bindings = antecedent.unify(&arg_simp, &bindings)?;

        if let Some(arg_indices) = argument_indices
            && !arg_indices.is_empty()
        {
            let ant_deps: BTreeSet<usize> = antecedent.dependencies().iter().copied().collect();
            if !ant_deps.is_subset(arg_indices) {
                return Err(sem_err(format!(
                    "dependencies unfulfilled when applying '{func_simp}' to '{arg_simp}'"
                )));
            }
            if &ant_deps == arg_indices {
                return Err(sem_err(format!(
                    "dependencies are not a proper subset of argument indices when applying '{func_simp}' to '{arg_simp}'"
                )));
            }
        }

        Ok(Self::Application {
            function: Box::new(self.clone()),
            argument: Box::new(argument.clone()),
            bindings,
        })
    }

    /// Simplify this linear logic expression under optional `bindings`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn simplify(&self, bindings: Option<&BindingDict>) -> Result<Self> {
        match self {
            Self::Constant { .. } => Ok(self.clone()),
            Self::Variable { name, dependencies } => {
                if let Some(b) = bindings
                    && let Some(bound) = b.resolve(name)?
                {
                    return Ok(match bound {
                        Self::Constant {
                            name: bn,
                            dependencies: bdeps,
                        } => {
                            let mut merged = bdeps;
                            if merged.is_empty() {
                                merged = dependencies.clone();
                            }
                            Self::Constant {
                                name: bn,
                                dependencies: merged,
                            }
                        }
                        Self::Variable {
                            name: bn,
                            dependencies: bdeps,
                        } => {
                            let mut merged = bdeps;
                            if merged.is_empty() {
                                merged = dependencies.clone();
                            }
                            Self::Variable {
                                name: bn,
                                dependencies: merged,
                            }
                        }
                        other => other,
                    });
                }
                Ok(self.clone())
            }
            Self::Imp {
                antecedent,
                consequent,
            } => Ok(Self::Imp {
                antecedent: Box::new(antecedent.simplify(bindings)?),
                consequent: Box::new(consequent.simplify(bindings)?),
            }),
            Self::Application {
                function,
                bindings: app_bindings,
                ..
            } => {
                let active = bindings.unwrap_or(app_bindings);
                let simp_func = function.simplify(Some(active))?;
                match simp_func {
                    Self::Imp { consequent, .. } => Ok(*consequent),
                    other => Err(sem_err(format!(
                        "simplified linear application head '{other}' is not an implication"
                    ))),
                }
            }
        }
    }

    /// Simplify a compiled linear logic expression (alias for [`Self::simplify`] without extra bindings).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn simplify_compiled(&self) -> Result<Self> {
        self.simplify(None)
    }

    /// Unify `self` with `other` consistently with `bindings`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn unify(&self, other: &Self, bindings: &BindingDict) -> Result<BindingDict> {
        match (self, other) {
            (Self::Constant { name: a, .. }, Self::Constant { name: b, .. }) => {
                if a == b {
                    Ok(bindings.clone())
                } else {
                    Err(sem_err(format!(
                        "cannot unify '{self}' with '{other}' given {bindings}"
                    )))
                }
            }
            (Self::Constant { .. }, Self::Variable { name: v, .. }) => {
                let mut single = BindingDict::new();
                single.bind(v.clone(), self.without_dependencies())?;
                bindings.combine(&single)
            }
            (Self::Variable { name: v, .. }, other_expr) => {
                if let Self::Variable { name: ov, .. } = other_expr
                    && v == ov
                {
                    return Ok(bindings.clone());
                }
                let mut single = BindingDict::new();
                single.bind(v.clone(), other_expr.without_dependencies())?;
                bindings.combine(&single)
            }
            (
                Self::Imp {
                    antecedent: a1,
                    consequent: c1,
                },
                Self::Imp {
                    antecedent: a2,
                    consequent: c2,
                },
            ) => {
                let b1 = a1.unify(a2, bindings)?;
                let b2 = c1.unify(c2, &b1)?;
                bindings.combine(&b1)?.combine(&b2)
            }
            _ => Err(sem_err(format!(
                "cannot unify '{self}' with '{other}' given {bindings}"
            ))),
        }
    }

    /// Positive compilation step (Iddo Lev's dissertation, pp. 108-109).
    ///
    /// Returns `(compiled_expr, newly_created_assumptions)` where each newly created assumption
    /// is `(var_name, linear_expr, fresh_index)`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn compile_pos(&self, next_index: &mut usize) -> Result<CompiledLinearLogic> {
        match self {
            Self::Constant { name, .. } => Ok((Self::constant(name.clone()), Vec::new())),
            Self::Variable { name, .. } => Ok((Self::variable(name.clone()), Vec::new())),
            Self::Imp {
                antecedent,
                consequent,
            } => {
                let (a, mut a_new) = antecedent.compile_neg(next_index)?;
                let (c, c_new) = consequent.compile_pos(next_index)?;
                a_new.extend(c_new);
                Ok((Self::imp(a, c), a_new))
            }
            Self::Application { .. } => self.simplify(None)?.compile_pos(next_index),
        }
    }

    /// Negative compilation step (Iddo Lev's dissertation, pp. 108-109).
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn compile_neg(&self, next_index: &mut usize) -> Result<CompiledLinearLogic> {
        match self {
            Self::Constant { name, .. } => Ok((Self::constant(name.clone()), Vec::new())),
            Self::Variable { name, .. } => Ok((Self::variable(name.clone()), Vec::new())),
            Self::Imp {
                antecedent,
                consequent,
            } => {
                let (a, mut a_new) = antecedent.compile_pos(next_index)?;
                let (c, c_new) = consequent.compile_neg(next_index)?;
                *next_index += 1;
                let fresh = *next_index;
                let c_with_dep = c.with_added_dependency(fresh)?;
                a_new.extend(c_new);
                a_new.push((format!("v{fresh}"), a, fresh));
                Ok((c_with_dep, a_new))
            }
            Self::Application { .. } => self.simplify(None)?.compile_neg(next_index),
        }
    }
}

impl fmt::Display for LinearLogicExpression {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Constant { name, dependencies } | Self::Variable { name, dependencies } => {
                f.write_str(name)?;
                if !dependencies.is_empty() {
                    write!(f, "{dependencies:?}")?;
                }
                Ok(())
            }
            Self::Imp {
                antecedent,
                consequent,
            } => write!(f, "({antecedent} -o {consequent})"),
            Self::Application {
                function, argument, ..
            } => write!(f, "{function}({argument})"),
        }
    }
}

/// Deterministic variable binding dictionary for linear logic unification.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct BindingDict {
    map: BTreeMap<String, LinearLogicExpression>,
}

impl BindingDict {
    /// Create an empty [`BindingDict`].
    pub fn new() -> Self {
        Self {
            map: BTreeMap::new(),
        }
    }

    /// Construct a [`BindingDict`] from an iterable of `(var_name, expression)` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn from_pairs<I, S>(pairs: I) -> Result<Self>
    where
        I: IntoIterator<Item = (S, LinearLogicExpression)>,
        S: Into<String>,
    {
        let mut dict = Self::new();
        for (v, expr) in pairs {
            dict.bind(v, expr)?;
        }
        Ok(dict)
    }

    /// Insert a consistent binding `var -> expr`, failing on contradiction.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn bind(&mut self, var: impl Into<String>, expr: LinearLogicExpression) -> Result<()> {
        let var = var.into();
        if !var.chars().next().is_some_and(char::is_uppercase) {
            return Err(sem_err(format!(
                "linear logic binding key '{var}' must start with an uppercase letter"
            )));
        }
        if let LinearLogicExpression::Variable { ref name, .. } = expr
            && name == &var
        {
            return Ok(());
        }
        if let Some(existing) = self.map.get(&var) {
            if existing == &expr {
                return Ok(());
            }
            return Err(sem_err(format!(
                "variable {var} already bound to another value"
            )));
        }
        self.map.insert(var, expr);
        Ok(())
    }

    /// Resolve `var` transitively through chained variable bindings with cycle protection.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
    pub fn resolve(&self, var: &str) -> Result<Option<LinearLogicExpression>> {
        let Some(mut cur) = self.map.get(var).cloned() else {
            return Ok(None);
        };
        let mut visited = BTreeSet::new();
        visited.insert(var.to_string());
        while let LinearLogicExpression::Variable { ref name, .. } = cur {
            if !visited.insert(name.clone()) {
                return Err(sem_err(format!(
                    "cycle detected in linear logic BindingDict involving '{name}'"
                )));
            }
            if let Some(next) = self.map.get(name) {
                cur = next.clone();
            } else {
                break;
            }
        }
        Ok(Some(cur))
    }

    /// Return `true` if `var` is directly bound in this dictionary.
    pub fn contains_key(&self, var: &str) -> bool {
        self.map.contains_key(var)
    }

    /// Borrow the underlying deterministic binding map.
    pub fn as_map(&self) -> &BTreeMap<String, LinearLogicExpression> {
        &self.map
    }

    /// Combine two binding dictionaries, failing if any variable is bound inconsistently.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures from delegated operations.
    pub fn combine(&self, other: &Self) -> Result<Self> {
        let mut combined = self.clone();
        for (k, v) in &other.map {
            combined.bind(k.clone(), v.clone())?;
        }
        Ok(combined)
    }

    /// Return the number of bindings.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Return `true` if empty.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

impl fmt::Display for BindingDict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("{")?;
        for (idx, (k, v)) in self.map.iter().enumerate() {
            if idx > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{k}: {v}")?;
        }
        f.write_str("}")
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LlToken {
    Open,
    Close,
    Imp,
    Ident(String),
}

/// Recursive-descent parser for linear logic formulas (`-o`, right-associative, and application).
#[derive(Debug, Clone)]
pub struct LinearLogicParser {
    max_depth: usize,
}

impl Default for LinearLogicParser {
    fn default() -> Self {
        Self::new()
    }
}

impl LinearLogicParser {
    /// Create a [`LinearLogicParser`] with default nesting depth limit.
    pub fn new() -> Self {
        Self {
            max_depth: DEFAULT_MAX_LINEAR_LOGIC_DEPTH,
        }
    }

    /// Override maximum parse nesting depth.
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Parse `input` into a [`LinearLogicExpression`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn parse(&self, input: &str) -> Result<LinearLogicExpression> {
        if self.max_depth == 0 {
            return Err(NltkError::invalid_argument(
                "max_depth",
                "LinearLogicParser max_depth must be at least 1",
            ));
        }
        let tokens = tokenize_ll(input)?;
        if tokens.is_empty() {
            return Err(sem_err("empty linear logic expression"));
        }
        let mut state = LlParserState {
            tokens,
            pos: 0,
            depth: 0,
            max_depth: self.max_depth,
        };
        let expr = state.parse_imp()?;
        if state.pos < state.tokens.len() {
            return Err(sem_err(format!(
                "unexpected trailing token in linear logic expression at index {}",
                state.pos
            )));
        }
        Ok(expr)
    }
}

fn tokenize_ll(input: &str) -> Result<Vec<LlToken>> {
    let bytes = input.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'(' {
            tokens.push(LlToken::Open);
            i += 1;
            continue;
        }
        if b == b')' {
            tokens.push(LlToken::Close);
            i += 1;
            continue;
        }
        if input[i..].starts_with("-o") {
            tokens.push(LlToken::Imp);
            i += 2;
            continue;
        }
        let start = i;
        while i < bytes.len() {
            let c = bytes[i];
            if c.is_ascii_whitespace() || c == b'(' || c == b')' || input[i..].starts_with("-o") {
                break;
            }
            if let Some(ch) = input[i..].chars().next() {
                i += ch.len_utf8();
            } else {
                break;
            }
        }
        if i == start {
            return Err(sem_err(format!(
                "unexpected character at byte offset {start} in linear logic expression"
            )));
        }
        tokens.push(LlToken::Ident(input[start..i].to_string()));
    }
    Ok(tokens)
}

struct LlParserState {
    tokens: Vec<LlToken>,
    pos: usize,
    depth: usize,
    max_depth: usize,
}

impl LlParserState {
    fn peek(&self) -> Option<&LlToken> {
        self.tokens.get(self.pos)
    }

    fn parse_imp(&mut self) -> Result<LinearLogicExpression> {
        self.depth += 1;
        if self.depth > self.max_depth {
            self.depth -= 1;
            return Err(sem_err(format!(
                "linear logic expression exceeds maximum nesting depth ({})",
                self.max_depth
            )));
        }
        let lhs = self.parse_app()?;
        let res = if matches!(self.peek(), Some(LlToken::Imp)) {
            self.pos += 1;
            // `-o` is right-associative.
            let rhs = self.parse_imp()?;
            Ok(LinearLogicExpression::imp(lhs, rhs))
        } else {
            Ok(lhs)
        };
        self.depth -= 1;
        res
    }

    fn parse_app(&mut self) -> Result<LinearLogicExpression> {
        let mut expr = self.parse_atom()?;
        while matches!(self.peek(), Some(LlToken::Open)) {
            self.pos += 1;
            let arg = self.parse_imp()?;
            match self.tokens.get(self.pos) {
                Some(LlToken::Close) => self.pos += 1,
                _ => {
                    return Err(sem_err(
                        "expected ')' after linear logic application argument",
                    ));
                }
            }
            expr = expr.applyto(&arg, None)?;
        }
        Ok(expr)
    }

    fn parse_atom(&mut self) -> Result<LinearLogicExpression> {
        let Some(tok) = self.tokens.get(self.pos).cloned() else {
            return Err(sem_err("unexpected end of linear logic expression"));
        };
        self.pos += 1;
        match tok {
            LlToken::Ident(name) => Ok(LinearLogicExpression::atomic(name)),
            LlToken::Open => {
                let inner = self.parse_imp()?;
                match self.tokens.get(self.pos) {
                    Some(LlToken::Close) => {
                        self.pos += 1;
                        Ok(inner)
                    }
                    _ => Err(sem_err("expected closing ')' in linear logic expression")),
                }
            }
            LlToken::Close => Err(sem_err("unexpected ')' in linear logic expression")),
            LlToken::Imp => Err(sem_err("unexpected '-o' in linear logic expression")),
        }
    }
}
