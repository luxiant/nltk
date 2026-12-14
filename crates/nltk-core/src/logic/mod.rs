//! Pure first-order predicate logic and simply typed lambda calculus AST, parser,
//! deterministic alpha conversion, bounded beta reduction, type checking, and resource decoder.
//!
//! Mirrors Python `nltk.sem.logic` ([`Expression`], [`Variable`], [`Type`],
//! [`LogicDecoder`]) without global mutable variable counters, bounding parser depth/nodes
//! ([`DEFAULT_MAX_LOGIC_DEPTH`], [`DEFAULT_MAX_LOGIC_NODES`]) and beta-reduction steps
//! ([`DEFAULT_MAX_BETA_STEPS`], [`DEFAULT_MAX_EXPR_NODES`]).
//!
//! # Examples
//!
//! ```rust
//! use nltk_resf_core::logic::Expression;
//!
//! # fn main() -> nltk_resf_infra::Result<()> {
//! let expr = Expression::from_string(r"\x.walk(x)(john)")?;
//! let simplified = expr.simplify()?;
//! assert_eq!(simplified.to_string(), "walk(john)");
//! # Ok(())
//! # }
//! ```

mod parser;

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::hash::{Hash, Hasher};

use nltk_resf_infra::data::ResourceDecoder;
use nltk_resf_infra::{NltkError, Result};

// DD:DQ-42 — Bound logic parser nesting depth and node count to block CWE-674 and CWE-400.
/// Default maximum expression nesting depth accepted by [`Expression::from_string`].
pub const DEFAULT_MAX_LOGIC_DEPTH: usize = 200;

/// Default maximum AST node count accepted by [`Expression::from_string`].
pub const DEFAULT_MAX_LOGIC_NODES: usize = 10_000;

// DD:DQ-42 — Bound beta-reduction steps and intermediate expression size against non-terminating lambdas.
/// Default maximum number of beta-reduction steps performed by [`Expression::simplify`].
pub const DEFAULT_MAX_BETA_STEPS: usize = 1_000;

/// Default maximum AST node count permitted during [`Expression::simplify`].
pub const DEFAULT_MAX_EXPR_NODES: usize = 10_000;

fn logic_err(msg: impl Into<String>) -> NltkError {
    NltkError::domain("logic", msg)
}

// DD:DQ-42 — Value-owned, thread-safe logical variable with upstream 4-way classification helpers.
/// Identifier representing an individual, event, or function variable, or a logical constant.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Variable(String);

impl Variable {
    /// Construct a validated non-empty [`Variable`] identifier without ASCII whitespace.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] when invalid or out-of-range arguments occur.
    pub fn new(name: impl Into<String>) -> Result<Self> {
        let name = name.into();
        if name.is_empty() || name.chars().any(|c| c.is_ascii_whitespace()) {
            return Err(NltkError::invalid_argument(
                "name",
                "variable name must be non-empty and contain no whitespace",
            ));
        }
        Ok(Self(name))
    }

    /// Borrow the raw variable name.
    pub fn name(&self) -> &str {
        &self.0
    }

    /// Return `true` if the identifier matches an individual variable (`^[a-df-z][0-9]*$`).
    pub fn is_indvar(&self) -> bool {
        let mut chars = self.0.chars();
        match chars.next() {
            Some(first @ 'a'..='z') if first != 'e' => chars.all(|c| c.is_ascii_digit()),
            _ => false,
        }
    }

    /// Return `true` if the identifier matches an event variable (`^e[0-9]*$`).
    pub fn is_eventvar(&self) -> bool {
        let mut chars = self.0.chars();
        match chars.next() {
            Some('e') => chars.all(|c| c.is_ascii_digit()),
            _ => false,
        }
    }

    /// Return `true` if the identifier matches a function variable (`^[A-Z][0-9]*$`).
    pub fn is_funcvar(&self) -> bool {
        let mut chars = self.0.chars();
        match chars.next() {
            Some('A'..='Z') => chars.all(|c| c.is_ascii_digit()),
            _ => false,
        }
    }

    /// Return `true` if this identifier is any kind of logical variable (individual, event, or function).
    pub fn is_variable(&self) -> bool {
        self.is_indvar() || self.is_eventvar() || self.is_funcvar()
    }

    /// Return `true` if this identifier is classified as a logical constant.
    pub fn is_constant(&self) -> bool {
        !self.is_variable()
    }

    /// Return `true` if this identifier uses a feature-structure variable prefix (`?` or `@`).
    pub fn is_feature_var(&self) -> bool {
        self.0.starts_with('?') || self.0.starts_with('@')
    }
}

impl fmt::Display for Variable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

// DD:DQ-42 — Deterministic variable generation without global mutable counter state.
/// Deterministically generate a fresh [`Variable`] matching `pattern`'s variable kind
/// while avoiding every variable in `ignore`.
///
/// Unlike Python NLTK's process-global counter, this function always selects the smallest
/// positive suffix index (`1`, `2`, ...) absent from `ignore`, guaranteeing reproducible output
/// across runs and threads.
///
/// # Errors
///
/// Returns [`NltkError::Domain`] when domain or algorithmic constraints occur.
pub fn unique_variable(
    pattern: Option<&Variable>,
    ignore: &BTreeSet<Variable>,
) -> Result<Variable> {
    let prefix = match pattern {
        None => "z",
        Some(v) if v.is_indvar() => "z",
        Some(v) if v.is_funcvar() => "F",
        Some(v) if v.is_eventvar() => "e0",
        Some(v) => {
            return Err(logic_err(format!(
                "cannot generate a unique variable from constant `{v}`"
            )));
        }
    };

    for idx in 1usize.. {
        let candidate = Variable(format!("{prefix}{idx}"));
        if !ignore.contains(&candidate) {
            return Ok(candidate);
        }
    }

    Err(logic_err("exhausted unique variable search space"))
}

// DD:DQ-16 — Mark extensible simple-type enum #[non_exhaustive].
// DD:DQ-42 — Support atomic types e, t, v, ? and complex function types <a,b>.
/// Simple type in the typed lambda calculus (`e`, `t`, `v`, `?`, and `<a,b>`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum Type {
    /// Entity / individual type (`e`).
    Entity,
    /// Truth value / boolean type (`t`).
    Truth,
    /// Event type (`v`).
    Event,
    /// Polymorphic wildcard type (`?`).
    Any,
    /// Function type (`<first,second>`).
    Complex {
        /// Argument type.
        first: Box<Type>,
        /// Return type.
        second: Box<Type>,
    },
}

impl Type {
    /// Construct an entity type (`e`).
    pub fn entity() -> Self {
        Self::Entity
    }

    /// Construct a truth type (`t`).
    pub fn truth() -> Self {
        Self::Truth
    }

    /// Construct an event type (`v`).
    pub fn event() -> Self {
        Self::Event
    }

    /// Construct a wildcard type (`?`).
    pub fn any() -> Self {
        Self::Any
    }

    /// Construct a complex function type (`<first,second>`).
    pub fn complex(first: Self, second: Self) -> Self {
        Self::Complex {
            first: Box::new(first),
            second: Box::new(second),
        }
    }

    /// Parse a type string such as `"e"`, `"t"`, `"v"`, `"?"`, or `"<e,t>"`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn from_string(input: &str) -> Result<Self> {
        parser::parse_type(input)
    }

    /// Return `true` if `self` is compatible with `other` under polymorphic `?` matching.
    pub fn matches(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Any, _) | (_, Self::Any) => true,
            (Self::Entity, Self::Entity)
            | (Self::Truth, Self::Truth)
            | (Self::Event, Self::Event) => true,
            (
                Self::Complex {
                    first: f1,
                    second: s1,
                },
                Self::Complex {
                    first: f2,
                    second: s2,
                },
            ) => f1.matches(f2) && s1.matches(s2),
            _ => false,
        }
    }

    /// Unify two compatible types into their most specific common [`Type`], or return `None`.
    pub fn resolve(&self, other: &Self) -> Option<Self> {
        match (self, other) {
            (Self::Any, rhs) => Some(rhs.clone()),
            (lhs, Self::Any) => Some(lhs.clone()),
            (Self::Entity, Self::Entity) => Some(Self::Entity),
            (Self::Truth, Self::Truth) => Some(Self::Truth),
            (Self::Event, Self::Event) => Some(Self::Event),
            (
                Self::Complex {
                    first: f1,
                    second: s1,
                },
                Self::Complex {
                    first: f2,
                    second: s2,
                },
            ) => Some(Self::Complex {
                first: Box::new(f1.resolve(f2)?),
                second: Box::new(s1.resolve(s2)?),
            }),
            _ => None,
        }
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Entity => f.write_str("e"),
            Self::Truth => f.write_str("t"),
            Self::Event => f.write_str("v"),
            Self::Any => f.write_str("?"),
            Self::Complex { first, second } => write!(f, "<{first},{second}>"),
        }
    }
}

// DD:DQ-16 — Provide Default and builder methods on LogicParseConfig.
// DD:DQ-42 — Configure bounded nesting depth, AST node ceiling, and optional type checking.
/// Configuration for [`Expression::from_string_with_config`] and [`LogicDecoder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogicParseConfig {
    max_depth: usize,
    max_nodes: usize,
    type_check: bool,
}

impl Default for LogicParseConfig {
    fn default() -> Self {
        Self {
            max_depth: DEFAULT_MAX_LOGIC_DEPTH,
            max_nodes: DEFAULT_MAX_LOGIC_NODES,
            type_check: false,
        }
    }
}

impl LogicParseConfig {
    /// Set the maximum allowed expression nesting depth.
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Set the maximum allowed AST node count during parsing.
    pub fn with_max_nodes(mut self, max_nodes: usize) -> Self {
        self.max_nodes = max_nodes;
        self
    }

    /// Enable or disable automatic simple type checking after parsing.
    pub fn with_type_check(mut self, type_check: bool) -> Self {
        self.type_check = type_check;
        self
    }

    /// Return the configured maximum expression nesting depth.
    pub fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// Return the configured maximum AST node count.
    pub fn max_nodes(&self) -> usize {
        self.max_nodes
    }

    /// Return `true` if automatic type checking is enabled.
    pub fn type_check(&self) -> bool {
        self.type_check
    }
}

// DD:DQ-16 — Provide Default and builder methods on ReduceConfig.
// DD:DQ-42 — Bound beta-reduction steps and AST size to prevent CWE-400 exponential blowup.
/// Configuration for bounded beta reduction in [`Expression::simplify_with_config`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReduceConfig {
    max_beta_steps: usize,
    max_expr_nodes: usize,
}

impl Default for ReduceConfig {
    fn default() -> Self {
        Self {
            max_beta_steps: DEFAULT_MAX_BETA_STEPS,
            max_expr_nodes: DEFAULT_MAX_EXPR_NODES,
        }
    }
}

impl ReduceConfig {
    /// Set the maximum number of beta-reduction steps.
    pub fn with_max_beta_steps(mut self, max_beta_steps: usize) -> Self {
        self.max_beta_steps = max_beta_steps;
        self
    }

    /// Set the maximum permitted AST node count during reduction.
    pub fn with_max_expr_nodes(mut self, max_expr_nodes: usize) -> Self {
        self.max_expr_nodes = max_expr_nodes;
        self
    }

    /// Return the configured maximum beta-reduction steps.
    pub fn max_beta_steps(&self) -> usize {
        self.max_beta_steps
    }

    /// Return the configured maximum AST node count during reduction.
    pub fn max_expr_nodes(&self) -> usize {
        self.max_expr_nodes
    }
}

// DD:DQ-16 — Mark extensible AST enum #[non_exhaustive].
// DD:DQ-42 — Pure value-owned first-order logic and lambda calculus AST.
/// First-order predicate logic and lambda calculus expression AST.
///
/// Equality (`PartialEq`, `Eq`), ordering (`PartialOrd`, `Ord`), and hashing (`Hash`)
/// are defined modulo alpha-conversion of bound variables using deterministic canonical
/// de Bruijn normalization.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum Expression {
    /// Individual variable (`x`, `y1`, `z2`).
    IndividualVariable(Variable),
    /// Event variable (`e`, `e01`).
    EventVariable(Variable),
    /// Function variable (`P`, `Q`, `F1`).
    FunctionVariable(Variable),
    /// Logical constant (`john`, `walk`, `?vp`, `@x`, `1`).
    Constant(Variable),
    /// Function application `function(argument)`.
    Application {
        /// Applied function expression.
        function: Box<Expression>,
        /// Argument expression.
        argument: Box<Expression>,
    },
    /// Lambda abstraction `\variable.term`.
    Lambda {
        /// Bound variable.
        variable: Variable,
        /// Abstraction body.
        term: Box<Expression>,
    },
    /// Existential quantification `exists variable.term`.
    Exists {
        /// Bound variable.
        variable: Variable,
        /// Quantified body.
        term: Box<Expression>,
    },
    /// Universal quantification `all variable.term`.
    All {
        /// Bound variable.
        variable: Variable,
        /// Quantified body.
        term: Box<Expression>,
    },
    /// Definite description `iota variable.term`.
    Iota {
        /// Bound variable.
        variable: Variable,
        /// Quantified body.
        term: Box<Expression>,
    },
    /// Logical negation `-term`.
    Negated(Box<Expression>),
    /// Logical conjunction `(first & second)`.
    And {
        /// Left operand.
        first: Box<Expression>,
        /// Right operand.
        second: Box<Expression>,
    },
    /// Logical disjunction `(first | second)`.
    Or {
        /// Left operand.
        first: Box<Expression>,
        /// Right operand.
        second: Box<Expression>,
    },
    /// Material implication `(first -> second)`.
    Imp {
        /// Antecedent.
        first: Box<Expression>,
        /// Consequent.
        second: Box<Expression>,
    },
    /// Biconditional equivalence `(first <-> second)`.
    Iff {
        /// Left operand.
        first: Box<Expression>,
        /// Right operand.
        second: Box<Expression>,
    },
    /// Equality predicate `(first = second)`.
    Equality {
        /// Left operand.
        first: Box<Expression>,
        /// Right operand.
        second: Box<Expression>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum VarKind {
    Individual,
    Event,
    Function,
    Constant,
}

impl VarKind {
    fn of(var: &Variable) -> Self {
        if var.is_indvar() {
            Self::Individual
        } else if var.is_eventvar() {
            Self::Event
        } else if var.is_funcvar() {
            Self::Function
        } else {
            Self::Constant
        }
    }
}

/// Canonical alpha-normalized representation used to provide mutually consistent
/// `Eq`, `Ord`, and `Hash` implementations modulo bound-variable renaming.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum CanonicalExpr<'a> {
    Bound(usize, VarKind),
    Free(&'a str, VarKind),
    Application(Box<CanonicalExpr<'a>>, Box<CanonicalExpr<'a>>),
    Lambda(VarKind, Box<CanonicalExpr<'a>>),
    Exists(VarKind, Box<CanonicalExpr<'a>>),
    All(VarKind, Box<CanonicalExpr<'a>>),
    Iota(VarKind, Box<CanonicalExpr<'a>>),
    Negated(Box<CanonicalExpr<'a>>),
    And(Box<CanonicalExpr<'a>>, Box<CanonicalExpr<'a>>),
    Or(Box<CanonicalExpr<'a>>, Box<CanonicalExpr<'a>>),
    Imp(Box<CanonicalExpr<'a>>, Box<CanonicalExpr<'a>>),
    Iff(Box<CanonicalExpr<'a>>, Box<CanonicalExpr<'a>>),
    Equality(Box<CanonicalExpr<'a>>, Box<CanonicalExpr<'a>>),
}

impl Expression {
    fn to_canonical<'a>(&'a self, binders: &mut Vec<&'a str>) -> CanonicalExpr<'a> {
        match self {
            Self::IndividualVariable(v) => Self::canonical_var(v, VarKind::Individual, binders),
            Self::EventVariable(v) => Self::canonical_var(v, VarKind::Event, binders),
            Self::FunctionVariable(v) => Self::canonical_var(v, VarKind::Function, binders),
            Self::Constant(v) => Self::canonical_var(v, VarKind::Constant, binders),
            Self::Application { function, argument } => CanonicalExpr::Application(
                Box::new(function.to_canonical(binders)),
                Box::new(argument.to_canonical(binders)),
            ),
            Self::Lambda { variable, term } => {
                let kind = VarKind::of(variable);
                binders.push(variable.name());
                let body = term.to_canonical(binders);
                binders.pop();
                CanonicalExpr::Lambda(kind, Box::new(body))
            }
            Self::Exists { variable, term } => {
                let kind = VarKind::of(variable);
                binders.push(variable.name());
                let body = term.to_canonical(binders);
                binders.pop();
                CanonicalExpr::Exists(kind, Box::new(body))
            }
            Self::All { variable, term } => {
                let kind = VarKind::of(variable);
                binders.push(variable.name());
                let body = term.to_canonical(binders);
                binders.pop();
                CanonicalExpr::All(kind, Box::new(body))
            }
            Self::Iota { variable, term } => {
                let kind = VarKind::of(variable);
                binders.push(variable.name());
                let body = term.to_canonical(binders);
                binders.pop();
                CanonicalExpr::Iota(kind, Box::new(body))
            }
            Self::Negated(inner) => CanonicalExpr::Negated(Box::new(inner.to_canonical(binders))),
            Self::And { first, second } => CanonicalExpr::And(
                Box::new(first.to_canonical(binders)),
                Box::new(second.to_canonical(binders)),
            ),
            Self::Or { first, second } => CanonicalExpr::Or(
                Box::new(first.to_canonical(binders)),
                Box::new(second.to_canonical(binders)),
            ),
            Self::Imp { first, second } => CanonicalExpr::Imp(
                Box::new(first.to_canonical(binders)),
                Box::new(second.to_canonical(binders)),
            ),
            Self::Iff { first, second } => CanonicalExpr::Iff(
                Box::new(first.to_canonical(binders)),
                Box::new(second.to_canonical(binders)),
            ),
            Self::Equality { first, second } => CanonicalExpr::Equality(
                Box::new(first.to_canonical(binders)),
                Box::new(second.to_canonical(binders)),
            ),
        }
    }

    fn canonical_var<'a>(
        var: &'a Variable,
        kind: VarKind,
        binders: &[&'a str],
    ) -> CanonicalExpr<'a> {
        for (depth, &bound_name) in binders.iter().rev().enumerate() {
            if bound_name == var.name() {
                return CanonicalExpr::Bound(depth, kind);
            }
        }
        CanonicalExpr::Free(var.name(), kind)
    }

    /// Construct the appropriate variable or constant [`Expression`] variant for `var`.
    pub fn from_variable(var: Variable) -> Self {
        if var.is_indvar() {
            Self::IndividualVariable(var)
        } else if var.is_eventvar() {
            Self::EventVariable(var)
        } else if var.is_funcvar() {
            Self::FunctionVariable(var)
        } else {
            Self::Constant(var)
        }
    }

    /// Construct an [`Expression::Application`] node.
    pub fn apply(function: Self, argument: Self) -> Self {
        Self::Application {
            function: Box::new(function),
            argument: Box::new(argument),
        }
    }

    /// Parse a logical expression using [`LogicParseConfig::default`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn from_string(input: &str) -> Result<Self> {
        Self::from_string_with_config(input, &LogicParseConfig::default())
    }

    /// Parse a logical expression using an explicit [`LogicParseConfig`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`] if input validation, configured limits, or delegated operations
    /// fail.
    pub fn from_string_with_config(input: &str, config: &LogicParseConfig) -> Result<Self> {
        parser::parse_expression(input, config)
    }

    /// Count total AST nodes iteratively so deeply nested inputs never overflow the stack.
    pub fn node_count(&self) -> usize {
        let mut count = 0usize;
        let mut stack = vec![self];
        while let Some(expr) = stack.pop() {
            count += 1;
            match expr {
                Self::IndividualVariable(_)
                | Self::EventVariable(_)
                | Self::FunctionVariable(_)
                | Self::Constant(_) => {}
                Self::Application { function, argument } => {
                    stack.push(function);
                    stack.push(argument);
                }
                Self::Lambda { term, .. }
                | Self::Exists { term, .. }
                | Self::All { term, .. }
                | Self::Iota { term, .. }
                | Self::Negated(term) => stack.push(term),
                Self::And { first, second }
                | Self::Or { first, second }
                | Self::Imp { first, second }
                | Self::Iff { first, second }
                | Self::Equality { first, second } => {
                    stack.push(first);
                    stack.push(second);
                }
            }
        }
        count
    }

    fn exceeds_nodes(&self, limit: usize) -> bool {
        let mut count = 0usize;
        let mut stack = vec![self];
        while let Some(expr) = stack.pop() {
            count += 1;
            if count > limit {
                return true;
            }
            match expr {
                Self::IndividualVariable(_)
                | Self::EventVariable(_)
                | Self::FunctionVariable(_)
                | Self::Constant(_) => {}
                Self::Application { function, argument } => {
                    stack.push(function);
                    stack.push(argument);
                }
                Self::Lambda { term, .. }
                | Self::Exists { term, .. }
                | Self::All { term, .. }
                | Self::Iota { term, .. }
                | Self::Negated(term) => stack.push(term),
                Self::And { first, second }
                | Self::Or { first, second }
                | Self::Imp { first, second }
                | Self::Iff { first, second }
                | Self::Equality { first, second } => {
                    stack.push(first);
                    stack.push(second);
                }
            }
        }
        false
    }

    /// Return `true` if this expression is an atomic variable or constant node.
    pub fn is_variable_expr(&self) -> bool {
        matches!(
            self,
            Self::IndividualVariable(_)
                | Self::EventVariable(_)
                | Self::FunctionVariable(_)
                | Self::Constant(_)
        )
    }

    /// Borrow the underlying [`Variable`] if this is a variable or constant expression.
    pub fn as_variable(&self) -> Option<&Variable> {
        match self {
            Self::IndividualVariable(v)
            | Self::EventVariable(v)
            | Self::FunctionVariable(v)
            | Self::Constant(v) => Some(v),
            _ => None,
        }
    }

    /// Uncurry nested applications `((f(a))(b))` into `(f, vec![a, b])`.
    pub fn uncurry(&self) -> (&Self, Vec<&Self>) {
        let mut func = self;
        let mut args = Vec::new();
        while let Self::Application { function, argument } = func {
            args.push(argument.as_ref());
            func = function.as_ref();
        }
        args.reverse();
        (func, args)
    }

    /// Return `true` if this expression is an application whose uncurried base function
    /// is a variable or constant.
    pub fn is_atom(&self) -> bool {
        matches!(self, Self::Application { .. }) && self.uncurry().0.is_variable_expr()
    }

    /// Collect all free variables in deterministic [`BTreeSet`] order.
    pub fn free(&self) -> BTreeSet<Variable> {
        let mut out = BTreeSet::new();
        self.collect_free(&mut out);
        out
    }

    fn collect_free(&self, out: &mut BTreeSet<Variable>) {
        match self {
            Self::IndividualVariable(v) | Self::EventVariable(v) | Self::FunctionVariable(v) => {
                out.insert(v.clone());
            }
            Self::Constant(_) => {}
            Self::Application { function, argument } => {
                function.collect_free(out);
                argument.collect_free(out);
            }
            Self::Lambda { variable, term }
            | Self::Exists { variable, term }
            | Self::All { variable, term }
            | Self::Iota { variable, term } => {
                let mut inner = BTreeSet::new();
                term.collect_free(&mut inner);
                inner.remove(variable);
                out.extend(inner);
            }
            Self::Negated(term) => term.collect_free(out),
            Self::And { first, second }
            | Self::Or { first, second }
            | Self::Imp { first, second }
            | Self::Iff { first, second }
            | Self::Equality { first, second } => {
                first.collect_free(out);
                second.collect_free(out);
            }
        }
    }

    /// Collect all bound variables introduced by binders in deterministic [`BTreeSet`] order.
    pub fn bound(&self) -> BTreeSet<Variable> {
        let mut out = BTreeSet::new();
        self.collect_bound(&mut out);
        out
    }

    fn collect_bound(&self, out: &mut BTreeSet<Variable>) {
        match self {
            Self::IndividualVariable(_)
            | Self::EventVariable(_)
            | Self::FunctionVariable(_)
            | Self::Constant(_) => {}
            Self::Application { function, argument } => {
                function.collect_bound(out);
                argument.collect_bound(out);
            }
            Self::Lambda { variable, term }
            | Self::Exists { variable, term }
            | Self::All { variable, term }
            | Self::Iota { variable, term } => {
                out.insert(variable.clone());
                term.collect_bound(out);
            }
            Self::Negated(term) => term.collect_bound(out),
            Self::And { first, second }
            | Self::Or { first, second }
            | Self::Imp { first, second }
            | Self::Iff { first, second }
            | Self::Equality { first, second } => {
                first.collect_bound(out);
                second.collect_bound(out);
            }
        }
    }

    /// Collect all non-predicate logical constants in deterministic [`BTreeSet`] order.
    pub fn constants(&self) -> BTreeSet<Variable> {
        let mut out = BTreeSet::new();
        self.collect_constants(&mut out);
        out
    }

    fn collect_constants(&self, out: &mut BTreeSet<Variable>) {
        match self {
            Self::Constant(v) => {
                out.insert(v.clone());
            }
            Self::IndividualVariable(_) | Self::EventVariable(_) | Self::FunctionVariable(_) => {}
            Self::Application { function, argument } => {
                if !function.is_variable_expr() {
                    function.collect_constants(out);
                }
                argument.collect_constants(out);
            }
            Self::Lambda { term, .. }
            | Self::Exists { term, .. }
            | Self::All { term, .. }
            | Self::Iota { term, .. }
            | Self::Negated(term) => term.collect_constants(out),
            Self::And { first, second }
            | Self::Or { first, second }
            | Self::Imp { first, second }
            | Self::Iff { first, second }
            | Self::Equality { first, second } => {
                first.collect_constants(out);
                second.collect_constants(out);
            }
        }
    }

    /// Collect all predicate constants (constants appearing in function position) in
    /// deterministic [`BTreeSet`] order.
    pub fn predicates(&self) -> BTreeSet<Variable> {
        let mut out = BTreeSet::new();
        self.collect_predicates(&mut out);
        out
    }

    fn collect_predicates(&self, out: &mut BTreeSet<Variable>) {
        match self {
            Self::IndividualVariable(_)
            | Self::EventVariable(_)
            | Self::FunctionVariable(_)
            | Self::Constant(_) => {}
            Self::Application { function, argument } => {
                if let Self::Constant(v) = function.as_ref() {
                    out.insert(v.clone());
                } else {
                    function.collect_predicates(out);
                }
                argument.collect_predicates(out);
            }
            Self::Lambda { term, .. }
            | Self::Exists { term, .. }
            | Self::All { term, .. }
            | Self::Iota { term, .. }
            | Self::Negated(term) => term.collect_predicates(out),
            Self::And { first, second }
            | Self::Or { first, second }
            | Self::Imp { first, second }
            | Self::Iff { first, second }
            | Self::Equality { first, second } => {
                first.collect_predicates(out);
                second.collect_predicates(out);
            }
        }
    }

    /// Return all variables eligible for binding substitution: free variables plus any
    /// constant or predicate whose name begins with `?` or `@`.
    pub fn variables(&self) -> BTreeSet<Variable> {
        let mut vars = self.free();
        for c in self.constants() {
            if c.is_feature_var() {
                vars.insert(c);
            }
        }
        for p in self.predicates() {
            if p.is_feature_var() {
                vars.insert(p);
            }
        }
        vars
    }

    fn all_identifiers(&self) -> BTreeSet<Variable> {
        let mut out = BTreeSet::new();
        self.collect_all_identifiers(&mut out);
        out
    }

    fn collect_all_identifiers(&self, out: &mut BTreeSet<Variable>) {
        match self {
            Self::IndividualVariable(v)
            | Self::EventVariable(v)
            | Self::FunctionVariable(v)
            | Self::Constant(v) => {
                out.insert(v.clone());
            }
            Self::Application { function, argument } => {
                function.collect_all_identifiers(out);
                argument.collect_all_identifiers(out);
            }
            Self::Lambda { variable, term }
            | Self::Exists { variable, term }
            | Self::All { variable, term }
            | Self::Iota { variable, term } => {
                out.insert(variable.clone());
                term.collect_all_identifiers(out);
            }
            Self::Negated(term) => term.collect_all_identifiers(out),
            Self::And { first, second }
            | Self::Or { first, second }
            | Self::Imp { first, second }
            | Self::Iff { first, second }
            | Self::Equality { first, second } => {
                first.collect_all_identifiers(out);
                second.collect_all_identifiers(out);
            }
        }
    }

    // DD:DQ-42 — Rename bound variable on a binder expression deterministically.
    /// Alpha-convert a binder expression (`Lambda`, `Exists`, `All`, `Iota`) by renaming
    /// its bound variable to `new_var`.
    ///
    /// Returns `Err(NltkError::Domain { module: "logic", .. })` if `self` is not a binder
    /// expression or if `new_var` is a constant rather than a variable.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn alpha_convert(&self, new_var: Variable) -> Result<Self> {
        if new_var.is_constant() {
            return Err(logic_err(format!(
                "cannot alpha-convert bound variable to constant `{new_var}`"
            )));
        }
        let replacement = Self::from_variable(new_var.clone());
        match self {
            Self::Lambda { variable, term } => Ok(Self::Lambda {
                variable: new_var,
                term: Box::new(term.replace(variable, &replacement, true, true)?),
            }),
            Self::Exists { variable, term } => Ok(Self::Exists {
                variable: new_var,
                term: Box::new(term.replace(variable, &replacement, true, true)?),
            }),
            Self::All { variable, term } => Ok(Self::All {
                variable: new_var,
                term: Box::new(term.replace(variable, &replacement, true, true)?),
            }),
            Self::Iota { variable, term } => Ok(Self::Iota {
                variable: new_var,
                term: Box::new(term.replace(variable, &replacement, true, true)?),
            }),
            _ => Err(logic_err(format!(
                "cannot alpha-convert non-binder expression `{self}`"
            ))),
        }
    }

    // DD:DQ-42 — Capture-avoiding substitution using deterministic unique_variable selection.
    /// Replace occurrences of `variable` with `expression`.
    ///
    /// When `alpha_convert` is `true`, any enclosing binder whose variable appears free in
    /// `expression` is deterministically alpha-converted before substituting into its body.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn replace(
        &self,
        variable: &Variable,
        expression: &Self,
        replace_bound: bool,
        alpha_convert: bool,
    ) -> Result<Self> {
        let expr_free = expression.free();
        self.replace_inner(
            variable,
            expression,
            &expr_free,
            replace_bound,
            alpha_convert,
        )
    }

    fn replace_inner(
        &self,
        variable: &Variable,
        expression: &Self,
        expr_free: &BTreeSet<Variable>,
        replace_bound: bool,
        alpha_convert: bool,
    ) -> Result<Self> {
        match self {
            Self::IndividualVariable(v)
            | Self::EventVariable(v)
            | Self::FunctionVariable(v)
            | Self::Constant(v) => {
                if v == variable {
                    Ok(expression.clone())
                } else {
                    Ok(self.clone())
                }
            }
            Self::Application { function, argument } => Ok(Self::Application {
                function: Box::new(function.replace_inner(
                    variable,
                    expression,
                    expr_free,
                    replace_bound,
                    alpha_convert,
                )?),
                argument: Box::new(argument.replace_inner(
                    variable,
                    expression,
                    expr_free,
                    replace_bound,
                    alpha_convert,
                )?),
            }),
            Self::Lambda {
                variable: bound,
                term,
            } => self.replace_binder(
                bound,
                term,
                variable,
                expression,
                expr_free,
                replace_bound,
                alpha_convert,
                |v, t| Self::Lambda {
                    variable: v,
                    term: Box::new(t),
                },
            ),
            Self::Exists {
                variable: bound,
                term,
            } => self.replace_binder(
                bound,
                term,
                variable,
                expression,
                expr_free,
                replace_bound,
                alpha_convert,
                |v, t| Self::Exists {
                    variable: v,
                    term: Box::new(t),
                },
            ),
            Self::All {
                variable: bound,
                term,
            } => self.replace_binder(
                bound,
                term,
                variable,
                expression,
                expr_free,
                replace_bound,
                alpha_convert,
                |v, t| Self::All {
                    variable: v,
                    term: Box::new(t),
                },
            ),
            Self::Iota {
                variable: bound,
                term,
            } => self.replace_binder(
                bound,
                term,
                variable,
                expression,
                expr_free,
                replace_bound,
                alpha_convert,
                |v, t| Self::Iota {
                    variable: v,
                    term: Box::new(t),
                },
            ),
            Self::Negated(term) => Ok(Self::Negated(Box::new(term.replace_inner(
                variable,
                expression,
                expr_free,
                replace_bound,
                alpha_convert,
            )?))),
            Self::And { first, second } => Ok(Self::And {
                first: Box::new(first.replace_inner(
                    variable,
                    expression,
                    expr_free,
                    replace_bound,
                    alpha_convert,
                )?),
                second: Box::new(second.replace_inner(
                    variable,
                    expression,
                    expr_free,
                    replace_bound,
                    alpha_convert,
                )?),
            }),
            Self::Or { first, second } => Ok(Self::Or {
                first: Box::new(first.replace_inner(
                    variable,
                    expression,
                    expr_free,
                    replace_bound,
                    alpha_convert,
                )?),
                second: Box::new(second.replace_inner(
                    variable,
                    expression,
                    expr_free,
                    replace_bound,
                    alpha_convert,
                )?),
            }),
            Self::Imp { first, second } => Ok(Self::Imp {
                first: Box::new(first.replace_inner(
                    variable,
                    expression,
                    expr_free,
                    replace_bound,
                    alpha_convert,
                )?),
                second: Box::new(second.replace_inner(
                    variable,
                    expression,
                    expr_free,
                    replace_bound,
                    alpha_convert,
                )?),
            }),
            Self::Iff { first, second } => Ok(Self::Iff {
                first: Box::new(first.replace_inner(
                    variable,
                    expression,
                    expr_free,
                    replace_bound,
                    alpha_convert,
                )?),
                second: Box::new(second.replace_inner(
                    variable,
                    expression,
                    expr_free,
                    replace_bound,
                    alpha_convert,
                )?),
            }),
            Self::Equality { first, second } => Ok(Self::Equality {
                first: Box::new(first.replace_inner(
                    variable,
                    expression,
                    expr_free,
                    replace_bound,
                    alpha_convert,
                )?),
                second: Box::new(second.replace_inner(
                    variable,
                    expression,
                    expr_free,
                    replace_bound,
                    alpha_convert,
                )?),
            }),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn replace_binder<F>(
        &self,
        bound: &Variable,
        term: &Self,
        variable: &Variable,
        expression: &Self,
        expr_free: &BTreeSet<Variable>,
        replace_bound: bool,
        alpha_convert: bool,
        ctor: F,
    ) -> Result<Self>
    where
        F: Fn(Variable, Self) -> Self,
    {
        if bound == variable {
            if replace_bound {
                let Some(new_var) = expression.as_variable() else {
                    return Err(logic_err(format!(
                        "cannot replace bound variable `{bound}` with non-variable expression `{expression}`"
                    )));
                };
                if new_var.is_constant() {
                    return Err(logic_err(format!(
                        "cannot replace bound variable `{bound}` with constant `{new_var}`"
                    )));
                }
                let new_term =
                    term.replace_inner(variable, expression, expr_free, true, alpha_convert)?;
                return Ok(ctor(new_var.clone(), new_term));
            }
            return Ok(self.clone());
        }

        let (active_bound, active_term) = if alpha_convert && expr_free.contains(bound) {
            let mut ignore = term.all_identifiers();
            ignore.extend(expr_free.iter().cloned());
            ignore.insert(bound.clone());
            ignore.insert(variable.clone());
            let fresh = unique_variable(Some(bound), &ignore)?;
            let fresh_expr = Self::from_variable(fresh.clone());
            let mut fresh_free = BTreeSet::new();
            fresh_free.insert(fresh.clone());
            let renamed = term.replace_inner(bound, &fresh_expr, &fresh_free, true, true)?;
            (fresh, renamed)
        } else {
            (bound.clone(), term.clone())
        };

        let replaced = active_term.replace_inner(
            variable,
            expression,
            expr_free,
            replace_bound,
            alpha_convert,
        )?;
        Ok(ctor(active_bound, replaced))
    }

    // DD:DQ-42 — Bounded beta reduction protecting callers from non-terminating or exploding lambdas.
    /// Beta-reduce this expression using [`ReduceConfig::default`].
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn simplify(&self) -> Result<Self> {
        self.simplify_with_config(&ReduceConfig::default())
    }

    /// Beta-reduce this expression using explicit step and AST-size bounds in `config`.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur.
    pub fn simplify_with_config(&self, config: &ReduceConfig) -> Result<Self> {
        let mut steps = 0usize;
        self.simplify_inner(config, &mut steps)
    }

    fn simplify_inner(&self, config: &ReduceConfig, steps: &mut usize) -> Result<Self> {
        if self.exceeds_nodes(config.max_expr_nodes()) {
            return Err(logic_err(format!(
                "beta reduction exceeded maximum expression size ({})",
                config.max_expr_nodes()
            )));
        }

        match self {
            Self::IndividualVariable(_)
            | Self::EventVariable(_)
            | Self::FunctionVariable(_)
            | Self::Constant(_) => Ok(self.clone()),
            Self::Application { function, argument } => {
                let mut func = function.simplify_inner(config, steps)?;
                let arg = argument.simplify_inner(config, steps)?;
                let mut current = Self::Application {
                    function: Box::new(func),
                    argument: Box::new(arg),
                };

                loop {
                    if current.exceeds_nodes(config.max_expr_nodes()) {
                        return Err(logic_err(format!(
                            "beta reduction exceeded maximum expression size ({})",
                            config.max_expr_nodes()
                        )));
                    }
                    let Self::Application {
                        function: cur_func,
                        argument: cur_arg,
                    } = current
                    else {
                        return Ok(current);
                    };
                    match *cur_func {
                        Self::Lambda { variable, term } => {
                            *steps += 1;
                            if *steps > config.max_beta_steps() {
                                return Err(logic_err(format!(
                                    "beta reduction exceeded maximum step count ({})",
                                    config.max_beta_steps()
                                )));
                            }
                            let substituted = term.replace(&variable, &cur_arg, false, true)?;
                            if substituted.exceeds_nodes(config.max_expr_nodes()) {
                                return Err(logic_err(format!(
                                    "beta reduction exceeded maximum expression size ({})",
                                    config.max_expr_nodes()
                                )));
                            }
                            current = substituted.simplify_inner(config, steps)?;
                        }
                        other => {
                            func = other;
                            return Ok(Self::Application {
                                function: Box::new(func),
                                argument: cur_arg,
                            });
                        }
                    }
                }
            }
            Self::Lambda { variable, term } => Ok(Self::Lambda {
                variable: variable.clone(),
                term: Box::new(term.simplify_inner(config, steps)?),
            }),
            Self::Exists { variable, term } => Ok(Self::Exists {
                variable: variable.clone(),
                term: Box::new(term.simplify_inner(config, steps)?),
            }),
            Self::All { variable, term } => Ok(Self::All {
                variable: variable.clone(),
                term: Box::new(term.simplify_inner(config, steps)?),
            }),
            Self::Iota { variable, term } => Ok(Self::Iota {
                variable: variable.clone(),
                term: Box::new(term.simplify_inner(config, steps)?),
            }),
            Self::Negated(term) => Ok(Self::Negated(Box::new(term.simplify_inner(config, steps)?))),
            Self::And { first, second } => Ok(Self::And {
                first: Box::new(first.simplify_inner(config, steps)?),
                second: Box::new(second.simplify_inner(config, steps)?),
            }),
            Self::Or { first, second } => Ok(Self::Or {
                first: Box::new(first.simplify_inner(config, steps)?),
                second: Box::new(second.simplify_inner(config, steps)?),
            }),
            Self::Imp { first, second } => Ok(Self::Imp {
                first: Box::new(first.simplify_inner(config, steps)?),
                second: Box::new(second.simplify_inner(config, steps)?),
            }),
            Self::Iff { first, second } => Ok(Self::Iff {
                first: Box::new(first.simplify_inner(config, steps)?),
                second: Box::new(second.simplify_inner(config, steps)?),
            }),
            Self::Equality { first, second } => Ok(Self::Equality {
                first: Box::new(first.simplify_inner(config, steps)?),
                second: Box::new(second.simplify_inner(config, steps)?),
            }),
        }
    }

    // DD:DQ-42 — Simple type inference and consistency checking returning deterministic BTreeMap.
    /// Infer and check simple types across this expression, optionally seeded with `signature`.
    ///
    /// Returns the resolved deterministic type mapping for all symbols appearing in `self`
    /// and `signature`, or `Err(NltkError::Domain { module: "logic", .. })` on type conflict.
    ///
    /// # Errors
    ///
    /// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or
    /// out-of-range arguments or domain or algorithmic constraints occur, or propagates
    /// underlying [`NltkError`] failures.
    pub fn typecheck(
        &self,
        signature: Option<&BTreeMap<String, Type>>,
    ) -> Result<BTreeMap<String, Type>> {
        let mut sig = match signature {
            Some(map) => map.clone(),
            None => BTreeMap::new(),
        };
        self.infer_type(&Type::Any, &mut sig)?;
        Ok(sig)
    }

    fn infer_type(&self, expected: &Type, sig: &mut BTreeMap<String, Type>) -> Result<Type> {
        match self {
            Self::IndividualVariable(v) => {
                let resolved = Self::resolve_symbol_type(v.name(), &Type::Entity, expected, sig)?;
                Ok(resolved)
            }
            Self::EventVariable(v) => {
                let resolved = Self::resolve_symbol_type(v.name(), &Type::Event, expected, sig)?;
                Ok(resolved)
            }
            Self::FunctionVariable(v) => {
                let resolved = Self::resolve_symbol_type(v.name(), &Type::Any, expected, sig)?;
                Ok(resolved)
            }
            Self::Constant(v) => {
                let intrinsic = if matches!(expected, Type::Any) {
                    sig.get(v.name()).cloned().unwrap_or(Type::Entity)
                } else {
                    Type::Any
                };
                let resolved = Self::resolve_symbol_type(v.name(), &intrinsic, expected, sig)?;
                Ok(resolved)
            }
            Self::Application { function, argument } => {
                let arg_ty = argument.infer_type(&Type::Any, sig)?;
                let func_expected = Type::complex(arg_ty.clone(), expected.clone());
                let func_ty = function.infer_type(&func_expected, sig)?;
                match func_ty {
                    Type::Complex { first, second } => {
                        // Propagate refined argument type back into argument expression.
                        let _ = argument.infer_type(&first, sig)?;
                        let result_ty = second.resolve(expected).ok_or_else(|| {
                            logic_err(format!(
                                "application `{self}` return type `{second}` is incompatible with expected `{expected}`"
                            ))
                        })?;
                        Ok(result_ty)
                    }
                    Type::Any => Ok(expected.clone()),
                    other => Err(logic_err(format!(
                        "expression `{function}` has non-function type `{other}` and cannot be applied to `{argument}`"
                    ))),
                }
            }
            Self::Lambda { variable, term } => {
                let (expected_arg, expected_ret) = match expected {
                    Type::Any => (Type::Any, Type::Any),
                    Type::Complex { first, second } => {
                        (first.as_ref().clone(), second.as_ref().clone())
                    }
                    other => {
                        return Err(logic_err(format!(
                            "lambda expression `{self}` cannot have non-function type `{other}`"
                        )));
                    }
                };
                let intrinsic = Self::intrinsic_var_type(variable);
                let bound_ty = intrinsic.resolve(&expected_arg).ok_or_else(|| {
                    logic_err(format!(
                        "bound variable `{variable}` of type `{intrinsic}` is incompatible with expected argument type `{expected_arg}`"
                    ))
                })?;
                let prev = sig.insert(variable.name().to_string(), bound_ty.clone());
                let ret_ty = term.infer_type(&expected_ret, sig)?;
                let final_arg = sig.get(variable.name()).cloned().unwrap_or(bound_ty);
                if let Some(old) = prev {
                    sig.insert(variable.name().to_string(), old);
                }
                let actual = Type::complex(final_arg, ret_ty);
                actual.resolve(expected).ok_or_else(|| {
                    logic_err(format!(
                        "lambda expression `{self}` of type `{actual}` cannot resolve with `{expected}`"
                    ))
                })
            }
            Self::Exists { variable, term }
            | Self::All { variable, term }
            | Self::Iota { variable, term } => {
                if !expected.matches(&Type::Truth) {
                    return Err(logic_err(format!(
                        "quantified expression `{self}` has type `t` and cannot match `{expected}`"
                    )));
                }
                let intrinsic = Self::intrinsic_var_type(variable);
                let _ = Self::resolve_symbol_type(variable.name(), &intrinsic, &Type::Any, sig)?;
                let _ = term.infer_type(&Type::Truth, sig)?;
                Ok(Type::Truth)
            }
            Self::Negated(term) => {
                if !expected.matches(&Type::Truth) {
                    return Err(logic_err(format!(
                        "negated expression `{self}` has type `t` and cannot match `{expected}`"
                    )));
                }
                let _ = term.infer_type(&Type::Truth, sig)?;
                Ok(Type::Truth)
            }
            Self::And { first, second }
            | Self::Or { first, second }
            | Self::Imp { first, second }
            | Self::Iff { first, second } => {
                if !expected.matches(&Type::Truth) {
                    return Err(logic_err(format!(
                        "boolean expression `{self}` has type `t` and cannot match `{expected}`"
                    )));
                }
                let _ = first.infer_type(&Type::Truth, sig)?;
                let _ = second.infer_type(&Type::Truth, sig)?;
                Ok(Type::Truth)
            }
            Self::Equality { first, second } => {
                if !expected.matches(&Type::Truth) {
                    return Err(logic_err(format!(
                        "equality expression `{self}` has type `t` and cannot match `{expected}`"
                    )));
                }
                let lhs_ty = first.infer_type(&Type::Any, sig)?;
                let rhs_ty = second.infer_type(&lhs_ty, sig)?;
                let _ = first.infer_type(&rhs_ty, sig)?;
                Ok(Type::Truth)
            }
        }
    }

    fn intrinsic_var_type(var: &Variable) -> Type {
        if var.is_indvar() {
            Type::Entity
        } else if var.is_eventvar() {
            Type::Event
        } else {
            Type::Any
        }
    }

    fn resolve_symbol_type(
        name: &str,
        intrinsic: &Type,
        expected: &Type,
        sig: &mut BTreeMap<String, Type>,
    ) -> Result<Type> {
        let mut resolved = intrinsic.resolve(expected).ok_or_else(|| {
            logic_err(format!(
                "symbol `{name}` of type `{intrinsic}` is incompatible with expected type `{expected}`"
            ))
        })?;
        if let Some(existing) = sig.get(name) {
            resolved = existing.resolve(&resolved).ok_or_else(|| {
                logic_err(format!(
                    "inconsistent type hierarchy for `{name}`: existing `{existing}` vs `{resolved}`"
                ))
            })?;
        }
        sig.insert(name.to_string(), resolved.clone());
        Ok(resolved)
    }
}

// DD:DQ-42 — Alpha-equivalence equality, ordering, and hashing over canonical bound forms.
impl PartialEq for Expression {
    fn eq(&self, other: &Self) -> bool {
        let mut left_binders = Vec::new();
        let mut right_binders = Vec::new();
        self.to_canonical(&mut left_binders) == other.to_canonical(&mut right_binders)
    }
}

impl Eq for Expression {}

impl PartialOrd for Expression {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Expression {
    fn cmp(&self, other: &Self) -> Ordering {
        let mut left_binders = Vec::new();
        let mut right_binders = Vec::new();
        self.to_canonical(&mut left_binders)
            .cmp(&other.to_canonical(&mut right_binders))
    }
}

impl Hash for Expression {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let mut binders = Vec::new();
        self.to_canonical(&mut binders).hash(state);
    }
}

impl fmt::Display for Expression {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IndividualVariable(v)
            | Self::EventVariable(v)
            | Self::FunctionVariable(v)
            | Self::Constant(v) => write!(f, "{v}"),
            Self::Application { function, argument } => {
                if self.is_atom() {
                    let (base, args) = self.uncurry();
                    write!(f, "{base}(")?;
                    for (idx, arg) in args.iter().enumerate() {
                        if idx > 0 {
                            f.write_str(",")?;
                        }
                        write!(f, "{arg}")?;
                    }
                    f.write_str(")")
                } else {
                    let paren_func = match function.as_ref() {
                        Self::Lambda { term, .. } => match term.as_ref() {
                            Self::Application {
                                function: inner_f, ..
                            } => !inner_f.is_variable_expr(),
                            Self::And { .. }
                            | Self::Or { .. }
                            | Self::Imp { .. }
                            | Self::Iff { .. } => false,
                            _ => true,
                        },
                        Self::Application { .. } => true,
                        _ => false,
                    };
                    if paren_func {
                        write!(f, "({function})({argument})")
                    } else {
                        write!(f, "{function}({argument})")
                    }
                }
            }
            Self::Lambda { variable, term } => {
                let mut vars = vec![variable];
                let mut body = term.as_ref();
                while let Self::Lambda {
                    variable: next_v,
                    term: next_t,
                } = body
                {
                    vars.push(next_v);
                    body = next_t.as_ref();
                }
                f.write_str("\\")?;
                for (idx, v) in vars.iter().enumerate() {
                    if idx > 0 {
                        f.write_str(" ")?;
                    }
                    write!(f, "{v}")?;
                }
                write!(f, ".{body}")
            }
            Self::Exists { variable, term } => {
                write_quantified(f, "exists", variable, term, |e| match e {
                    Self::Exists { variable, term } => Some((variable, term.as_ref())),
                    _ => None,
                })
            }
            Self::All { variable, term } => {
                write_quantified(f, "all", variable, term, |e| match e {
                    Self::All { variable, term } => Some((variable, term.as_ref())),
                    _ => None,
                })
            }
            Self::Iota { variable, term } => {
                write_quantified(f, "iota", variable, term, |e| match e {
                    Self::Iota { variable, term } => Some((variable, term.as_ref())),
                    _ => None,
                })
            }
            Self::Negated(term) => write!(f, "-{term}"),
            Self::And { .. } => {
                let mut parts = Vec::new();
                collect_flat_and(self, &mut parts);
                write_flat_binary(f, &parts, " & ")
            }
            Self::Or { .. } => {
                let mut parts = Vec::new();
                collect_flat_or(self, &mut parts);
                write_flat_binary(f, &parts, " | ")
            }
            Self::Imp { first, second } => write!(f, "({first} -> {second})"),
            Self::Iff { first, second } => write!(f, "({first} <-> {second})"),
            Self::Equality { first, second } => write!(f, "({first} = {second})"),
        }
    }
}

fn write_quantified<'a, F>(
    f: &mut fmt::Formatter<'_>,
    kw: &str,
    first_var: &'a Variable,
    first_term: &'a Expression,
    unpack: F,
) -> fmt::Result
where
    F: Fn(&'a Expression) -> Option<(&'a Variable, &'a Expression)>,
{
    let mut vars = vec![first_var];
    let mut body = first_term;
    while let Some((v, next_body)) = unpack(body) {
        vars.push(v);
        body = next_body;
    }
    write!(f, "{kw} ")?;
    for (idx, v) in vars.iter().enumerate() {
        if idx > 0 {
            f.write_str(" ")?;
        }
        write!(f, "{v}")?;
    }
    write!(f, ".{body}")
}

fn collect_flat_and<'a>(expr: &'a Expression, out: &mut Vec<&'a Expression>) {
    if let Expression::And { first, second } = expr {
        collect_flat_and(first, out);
        collect_flat_and(second, out);
    } else {
        out.push(expr);
    }
}

fn collect_flat_or<'a>(expr: &'a Expression, out: &mut Vec<&'a Expression>) {
    if let Expression::Or { first, second } = expr {
        collect_flat_or(first, out);
        collect_flat_or(second, out);
    } else {
        out.push(expr);
    }
}

fn write_flat_binary(f: &mut fmt::Formatter<'_>, parts: &[&Expression], sep: &str) -> fmt::Result {
    f.write_str("(")?;
    for (idx, part) in parts.iter().enumerate() {
        if idx > 0 {
            f.write_str(sep)?;
        }
        write!(f, "{part}")?;
    }
    f.write_str(")")
}

// DD:DQ-42 — Parse multi-line logic documents ignoring blank lines and `#` comments.
/// Parse a newline-delimited collection of logical expressions, ignoring blank lines and
/// `#`-prefixed comments (matching `nltk.sem.logic.read_logic`).
///
/// # Errors
///
/// Returns [`NltkError::InvalidArgument`] or [`NltkError::Domain`] when invalid or out-of-range
/// arguments or domain or algorithmic constraints occur, or propagates underlying [`NltkError`]
/// failures.
pub fn read_logic(input: &str, config: &LogicParseConfig) -> Result<Vec<Expression>> {
    let mut expressions = Vec::new();
    for (idx, raw_line) in input.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let expr = Expression::from_string_with_config(line, config)
            .map_err(|err| logic_err(format!("unable to parse logic line {}: {err}", idx + 1)))?;
        expressions.push(expr);
    }
    Ok(expressions)
}

// DD:DQ-19 — Plug domain logic decoding into layer-0 DataFinder via ResourceDecoder.
// DD:DQ-47 — Provide LogicDecoder enforcing strict UTF-8 validation and read_logic rules.
/// [`ResourceDecoder`] adapter that decodes UTF-8 `.fol` / `.logic` files into `Vec<Expression>`.
#[derive(Debug, Clone, Default)]
pub struct LogicDecoder {
    config: LogicParseConfig,
}

impl LogicDecoder {
    /// Construct a [`LogicDecoder`] with an explicit [`LogicParseConfig`].
    pub fn with_config(config: LogicParseConfig) -> Self {
        Self { config }
    }

    /// Borrow the active [`LogicParseConfig`].
    pub fn config(&self) -> &LogicParseConfig {
        &self.config
    }
}

impl ResourceDecoder for LogicDecoder {
    type Output = Vec<Expression>;

    fn decode(&self, bytes: &[u8], resource_name: &str) -> Result<Self::Output> {
        let text = std::str::from_utf8(bytes).map_err(|err| {
            NltkError::serialization(
                "utf-8",
                format!("logic resource `{resource_name}` is not valid UTF-8: {err}"),
            )
        })?;
        read_logic(text, &self.config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync_static<T: Send + Sync + 'static>() {}

    #[test]
    fn types_are_send_sync_static() {
        assert_send_sync_static::<Variable>();
        assert_send_sync_static::<Type>();
        assert_send_sync_static::<Expression>();
        assert_send_sync_static::<LogicParseConfig>();
        assert_send_sync_static::<ReduceConfig>();
        assert_send_sync_static::<LogicDecoder>();
    }

    #[test]
    fn variable_four_way_classification_and_deterministic_unique() {
        let x = Variable::new("x").unwrap();
        let e1 = Variable::new("e1").unwrap();
        let p = Variable::new("P").unwrap();
        let john = Variable::new("john").unwrap();
        let qvp = Variable::new("?vp").unwrap();

        assert!(x.is_indvar());
        assert!(e1.is_eventvar());
        assert!(p.is_funcvar());
        assert!(john.is_constant());
        assert!(qvp.is_constant() && qvp.is_feature_var());

        let mut ignore = BTreeSet::new();
        assert_eq!(unique_variable(Some(&x), &ignore).unwrap().name(), "z1");
        ignore.insert(Variable::new("z1").unwrap());
        assert_eq!(unique_variable(Some(&x), &ignore).unwrap().name(), "z2");
        assert_eq!(unique_variable(Some(&p), &ignore).unwrap().name(), "F1");
        assert_eq!(unique_variable(Some(&e1), &ignore).unwrap().name(), "e01");
        assert!(unique_variable(Some(&john), &ignore).is_err());
    }

    #[test]
    fn logic_doctest_alpha_equivalence_and_shadowing() {
        let e1 = Expression::from_string("exists x.P(x)").unwrap();
        assert_eq!(e1.to_string(), "exists x.P(x)");
        let e2 = e1.alpha_convert(Variable::new("z").unwrap()).unwrap();
        assert_eq!(e2.to_string(), "exists z.P(z)");
        assert_eq!(e1, e2);

        // Shadowing reduction: (\X.\X.X(X))(1) -> \X.X(X)
        let shadowed = Expression::from_string(r"\X.\X.X(X)(1)")
            .unwrap()
            .simplify()
            .unwrap();
        let expected = Expression::from_string(r"\X.X(X)").unwrap();
        assert_eq!(shadowed, expected);
    }

    #[test]
    fn logic_doctest_church_numerals_golden_parity() {
        let zero = Expression::from_string(r"\F x.x").unwrap();
        let one = Expression::from_string(r"\F x.F(x)").unwrap();
        let two = Expression::from_string(r"\F x.F(F(x))").unwrap();
        let three = Expression::from_string(r"\F x.F(F(F(x)))").unwrap();
        let four = Expression::from_string(r"\F x.F(F(F(F(x))))").unwrap();
        let succ = Expression::from_string(r"\N F x.F(N(F,x))").unwrap();
        let plus = Expression::from_string(r"\M N F x.M(F,N(F,x))").unwrap();
        let mult = Expression::from_string(r"\M N F.M(N(F))").unwrap();
        let pred = Expression::from_string(r"\N F x.(N(\G H.H(G(F)))(\u.x)(\u.u))").unwrap();

        let v1 = Expression::apply(succ.clone(), zero).simplify().unwrap();
        assert_eq!(v1, one);
        let v2 = Expression::apply(succ, v1.clone()).simplify().unwrap();
        assert_eq!(v2, two);
        let v3 = Expression::apply(Expression::apply(plus, v1), v2.clone())
            .simplify()
            .unwrap();
        assert_eq!(v3, three);
        let v4 = Expression::apply(Expression::apply(mult, v2.clone()), v2)
            .simplify()
            .unwrap();
        assert_eq!(v4, four);
        let v5 = Expression::apply(pred.clone(), Expression::apply(pred, v4))
            .simplify()
            .unwrap();
        assert_eq!(v5, two);
    }

    #[test]
    fn logic_doctest_beta_conversion_test_suite() {
        let cases = [
            (r"\P.P(mia)(\x.walk(x))", r"walk(mia)"),
            (
                r"exists x.(man(x) & ((\P.exists x.(woman(x) & P(x)))(\y.love(x,y))))",
                r"exists x.(man(x) & exists y.(woman(y) & love(x,y)))",
            ),
            (r"\a.sleep(a)(mia)", r"sleep(mia)"),
            (r"\a.\b.like(b,a)(mia)", r"\b.like(b,mia)"),
            (r"\a.(\b.like(b,a)(vincent))", r"\a.like(vincent,a)"),
            (
                r"\a.((\b.like(b,a)(vincent)) & sleep(a))",
                r"\a.(like(vincent,a) & sleep(a))",
            ),
            (r"(\a.\b.like(b,a)(mia)(vincent))", r"like(vincent,mia)"),
            (r"P((\a.sleep(a)(vincent)))", r"P(sleep(vincent))"),
            (r"\A.A((\b.sleep(b)(vincent)))", r"\A.A(sleep(vincent))"),
        ];
        for (lhs, rhs) in cases {
            let reduced = Expression::from_string(lhs).unwrap().simplify().unwrap();
            let expected = Expression::from_string(rhs).unwrap().simplify().unwrap();
            assert_eq!(reduced, expected, "mismatch for `{lhs}` -> `{reduced}`");
        }
    }

    #[test]
    fn operators_iota_neq_and_variable_queries() {
        let neq = Expression::from_string("x != john").unwrap();
        assert_eq!(neq.to_string(), "-(x = john)");

        let iota = Expression::from_string("iota x.king(x)").unwrap();
        assert_eq!(iota.to_string(), "iota x.king(x)");
        assert!(iota.free().is_empty());
        assert_eq!(iota.bound(), BTreeSet::from([Variable::new("x").unwrap()]));

        let sem = Expression::from_string("?vp(?np)").unwrap();
        assert!(sem.free().is_empty());
        assert_eq!(
            sem.variables(),
            BTreeSet::from([Variable::new("?np").unwrap(), Variable::new("?vp").unwrap()])
        );
        assert_eq!(
            sem.predicates(),
            BTreeSet::from([Variable::new("?vp").unwrap()])
        );
        assert_eq!(
            sem.constants(),
            BTreeSet::from([Variable::new("?np").unwrap()])
        );
    }

    #[test]
    fn simple_type_parsing_and_typechecking() {
        assert_eq!(Type::from_string("e").unwrap(), Type::Entity);
        assert_eq!(Type::from_string("t").unwrap(), Type::Truth);
        assert_eq!(Type::from_string("v").unwrap(), Type::Event);
        assert_eq!(Type::from_string("?").unwrap(), Type::Any);
        assert_eq!(
            Type::from_string("<e,<v,t>>").unwrap(),
            Type::complex(Type::Entity, Type::complex(Type::Event, Type::Truth))
        );

        let expr = Expression::from_string("exists x.(man(x) & walk(x))").unwrap();
        let sig = expr.typecheck(None).unwrap();
        assert_eq!(sig.get("x"), Some(&Type::Entity));
        assert_eq!(
            sig.get("man"),
            Some(&Type::complex(Type::Entity, Type::Truth))
        );
        assert_eq!(
            sig.get("walk"),
            Some(&Type::complex(Type::Entity, Type::Truth))
        );

        // Inconsistent arity must fail type checking.
        let bad = Expression::from_string("P(x) & P(x, y)").unwrap();
        assert!(matches!(
            bad.typecheck(None),
            Err(NltkError::Domain {
                module: "logic",
                ..
            })
        ));
    }

    #[test]
    fn security_bounds_block_omega_combinator_and_deep_chains() {
        // Non-terminating Omega combinator (\X.X(X))(\X.X(X)) must fail with Domain error.
        let omega = Expression::from_string(r"(\X.X(X))(\X.X(X))").unwrap();
        let err = omega
            .simplify_with_config(&ReduceConfig::default().with_max_beta_steps(32))
            .unwrap_err();
        assert!(matches!(
            err,
            NltkError::Domain {
                module: "logic",
                ..
            }
        ));

        // Deeply nested negation exceeding max_depth must fail cleanly.
        let deep = format!("{}P(x)", "-".repeat(40));
        let err = Expression::from_string_with_config(
            &deep,
            &LogicParseConfig::default().with_max_depth(16),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            NltkError::Domain {
                module: "logic",
                ..
            }
        ));

        // Flat boolean chain exceeding max_depth must fail cleanly (CWE-674).
        let flat = vec!["P(x)"; 30].join(" & ");
        let err = Expression::from_string_with_config(
            &flat,
            &LogicParseConfig::default().with_max_depth(16),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            NltkError::Domain {
                module: "logic",
                ..
            }
        ));
    }

    #[test]
    fn logic_decoder_parses_utf8_and_rejects_invalid_bytes() {
        let decoder = LogicDecoder::default();
        let payload = b"# comment\n\nexists x.walk(x)\nall y.(man(y) -> mortal(y))\n";
        let exprs = decoder.decode(payload, "sample.fol").unwrap();
        assert_eq!(exprs.len(), 2);
        assert_eq!(
            exprs[0],
            Expression::from_string("exists x.walk(x)").unwrap()
        );

        let invalid = decoder.decode(&[0xff, 0xfe], "bad.fol").unwrap_err();
        assert!(matches!(
            invalid,
            NltkError::Serialization { format, .. } if format == "utf-8"
        ));
    }
}
